//! Static ordered fallback plan + Rust-side per-lane budget counter
//! (WO-FB2-U5, integrated onto the canonical bucket).
//!
//! The embed lane's decision is "which embedding endpoint is up, under its
//! RPM ceiling, and within budget, in priority order" — NOT the router's
//! lexicographic ranking (which needs chat-quality evidence that does not
//! exist for embeddings).
//!
//! INTEGRATION RECONCILIATIONS (see INTEGRATION-LOG.md §3):
//! - U5 shipped its OWN rate-based TokenBucket (rate_per_s/capacity,
//!   `acquire -> Result<StateView>`, `penalize` drain-and-delay). It is
//!   DROPPED: the plan runs on the canonical [`crate::bucket::TokenBucket`]
//!   (exact `nvidia_rpm.py` port). `record_429` therefore uses the
//!   WO-FB2-U3 halving hook ([`crate::providers::record_429`]), not U5's
//!   penalize — halving is the specified tightening mechanism.
//! - U5's plan DATA was wrong and is CORRECTED here: models
//!   "nvidia/embed-qa-4" (not a model) and "gemini/text-embedding-004"
//!   (PROVEN 404, ledger seq 14828) are replaced with the real model ids;
//!   the hardcoded rate 1.0/s cap 60.0 (60 RPM for EVERY provider) is
//!   replaced with the per-provider ceilings (NVIDIA 39 policy, Gemini
//!   embed 45 measured, Mistral 15 seed, Cohere 20 seed).
//! - The plan does NOT consult the budget: [`LaneBudget::check`] is the
//!   CALLER's job before acquiring the NVIDIA step (non-NVIDIA steps
//!   always pass the budget gate, mirroring `budget.py`).
//!
//! Plan order (static, coordinator decision): NVIDIA embed → Gemini embed
//! → Mistral → Cohere. WO-FB6 appends Cloudflare LAST
//! ([`FallbackPlan::with_cloudflare`]).

use crate::bucket::{BucketError, StateView, TokenBucket, NVIDIA_RPM_CEILING};
use crate::providers::{COHERE_SEED_RPM, GEMINI_EMBED_RPM_CEILING, MISTRAL_SEED_RPM};
use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Embed provider identity (canonical — shared by plan, availability, loader)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EmbedProviderId {
    Nvidia,
    Gemini,
    Mistral,
    Cohere,
    /// Cloudflare Workers AI via the lucidota-ai proxy (WO-FB6, LAST step).
    Cloudflare,
}

impl EmbedProviderId {
    pub fn as_str(&self) -> &'static str {
        match self {
            EmbedProviderId::Nvidia => "nvidia",
            EmbedProviderId::Gemini => "gemini",
            EmbedProviderId::Mistral => "mistral",
            EmbedProviderId::Cohere => "cohere",
            EmbedProviderId::Cloudflare => "cloudflare",
        }
    }

    /// The model id this plan step embeds with (the DB identity for rows
    /// produced through this step).
    pub fn model_id(&self) -> &'static str {
        match self {
            EmbedProviderId::Nvidia => "nvidia/nemotron-3.5-embed-1b",
            EmbedProviderId::Gemini => "gemini-embedding-001",
            EmbedProviderId::Mistral => "mistral-embed",
            EmbedProviderId::Cohere => "embed-english-v3.0",
            // Cloudflare is model-gated per chunk (m3 short / qwen3 long);
            // the step's default model is m3. See etl-embed::cf_provider.
            EmbedProviderId::Cloudflare => "@cf/baai/bge-m3",
        }
    }

    /// RPM ceiling for this provider's bucket (policy / measured / seed —
    /// see `providers` for provenance; Cloudflare has no RPM bucket: its
    /// constraint is the neuron budget, so this returns `None`).
    pub fn rpm_ceiling(&self) -> Option<u32> {
        match self {
            EmbedProviderId::Nvidia => Some(NVIDIA_RPM_CEILING),
            EmbedProviderId::Gemini => Some(GEMINI_EMBED_RPM_CEILING),
            EmbedProviderId::Mistral => Some(MISTRAL_SEED_RPM),
            EmbedProviderId::Cohere => Some(COHERE_SEED_RPM),
            EmbedProviderId::Cloudflare => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Plan step + fallback plan
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanStep {
    pub provider: EmbedProviderId,
    pub bucket: TokenBucket,
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FallbackPlan {
    pub steps: Vec<PlanStep>,
}

impl FallbackPlan {
    /// Build the static embed plan. Order is a coordinator decision:
    /// NVIDIA → Gemini → Mistral → Cohere. `lane_estimate` seeds the
    /// per-lane budget counter — it is accepted here for API stability
    /// and MUST be passed unchanged to `LaneBudget::load` by the caller;
    /// the plan itself does not enforce the budget (see module docs).
    /// The lane counter is a forward fence, not a restatement of the
    /// global counter.
    pub fn default_embed_plan(state_dir: &Path, lane_estimate: u64) -> Self {
        let _ = lane_estimate;
        let mk = |provider: EmbedProviderId| {
            let mut p = state_dir.to_path_buf();
            p.push(format!("bucket_{}.json", provider.as_str()));
            let rpm = provider.rpm_ceiling().unwrap_or(60);
            PlanStep {
                provider,
                bucket: TokenBucket::new(p, rpm),
                model: provider.model_id().to_string(),
            }
        };
        FallbackPlan {
            steps: vec![
                mk(EmbedProviderId::Nvidia),
                mk(EmbedProviderId::Gemini),
                mk(EmbedProviderId::Mistral),
                mk(EmbedProviderId::Cohere),
            ],
        }
    }

    /// Append the Cloudflare step LAST (WO-FB6). Cloudflare has no RPM
    /// bucket — its constraint is the neuron budget — so the step's
    /// bucket is a permissive pass-through ceiling (60 RPM, the same
    /// order as the other steps' ceilings, never the binding constraint;
    /// the neuron budget gates CF calls, not this bucket). The caller
    /// MUST check the neuron budget before acquiring this step.
    pub fn with_cloudflare(mut self, state_dir: &Path) -> Self {
        let mut p = state_dir.to_path_buf();
        p.push("bucket_cloudflare.json");
        self.steps.push(PlanStep {
            provider: EmbedProviderId::Cloudflare,
            bucket: TokenBucket::new(p, 60),
            model: EmbedProviderId::Cloudflare.model_id().to_string(),
        });
        self
    }

    /// Try each step in order. First success wins. Empty buckets are
    /// skipped without blocking. Returns None if all buckets are empty.
    /// A bucket IO error skips that step (the failure surfaces in the
    /// availability log via the caller's recording, not here).
    pub fn acquire(&self, now: f64) -> Option<(EmbedProviderId, StateView)> {
        self.acquire_excluding(now, &std::collections::HashSet::new())
    }

    /// Like [`FallbackPlan::acquire`], but steps in `excluded` are never
    /// returned. The plan-aware embed lane (WO-FB4-U1) excludes providers
    /// that hit QuotaExhausted mid-run; exclusion is caller state, not
    /// plan state — the plan itself stays a static ordered list.
    pub fn acquire_excluding(
        &self,
        now: f64,
        excluded: &std::collections::HashSet<EmbedProviderId>,
    ) -> Option<(EmbedProviderId, StateView)> {
        for step in &self.steps {
            if excluded.contains(&step.provider) {
                continue;
            }
            if let Ok((true, view)) = step.bucket.acquire(1.0, now) {
                return Some((step.provider, view));
            }
        }
        None
    }

    /// Tighten only the named provider's bucket (halve the limit, floor
    /// 1 RPM — the WO-FB2-U3 hook; never raises).
    pub fn record_429(
        &self,
        provider: EmbedProviderId,
        now: f64,
    ) -> Result<StateView, BucketError> {
        for step in &self.steps {
            if step.provider == provider {
                return crate::providers::record_429(&step.bucket, now);
            }
        }
        Err(BucketError {
            message: format!("provider {provider:?} not in plan"),
        })
    }

    /// Minimum retry_after_s across all buckets at time `now`.
    pub fn min_retry_after_s(&self, now: f64) -> f64 {
        let mut min = f64::INFINITY;
        for step in &self.steps {
            let v = step.bucket.peek(now);
            if v.retry_after_s < min {
                min = v.retry_after_s;
            }
        }
        if min.is_finite() {
            min
        } else {
            0.0
        }
    }
}

// ---------------------------------------------------------------------------
// Lane budget (forward fence) — verbatim from WO-FB2-U5
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BudgetCategory {
    NormalOperations,
    CatastrophicDebugging,
    FinalArchitecture,
    CapabilityResearch,
}

impl BudgetCategory {
    pub fn ceiling(&self) -> f64 {
        match self {
            BudgetCategory::NormalOperations => 0.60,
            BudgetCategory::CatastrophicDebugging => 0.80,
            BudgetCategory::FinalArchitecture => 0.90,
            BudgetCategory::CapabilityResearch => 1.00,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BudgetError {
    Io(String),
    Corrupt(String),
    Exhausted { used: u64, estimate: u64 },
}

impl std::fmt::Display for BudgetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BudgetError::Io(s) => write!(f, "budget io error: {}", s)?,
            BudgetError::Corrupt(s) => write!(f, "budget corrupt: {}", s)?,
            BudgetError::Exhausted { used, estimate } => {
                write!(f, "budget exhausted: {}/{}", used, estimate)?
            }
        }
        if let Some(s) = self.suggestion() {
            write!(f, " Fix: {s}")?;
        }
        Ok(())
    }
}

impl std::error::Error for BudgetError {}

impl BudgetError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            BudgetError::Io(_) => "check the budget state file path exists and is writable, then re-run",
            BudgetError::Corrupt(_) => "delete the corrupt budget state file to reset the lane budget, then re-run",
            BudgetError::Exhausted { .. } => "raise the lane estimate, or wait for the next lane window before embedding more",
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BudgetFile {
    estimate: u64,
    used: u64,
    updated_at: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaneBudget {
    pub state_path: PathBuf,
    pub estimate: u64,
    pub used: u64,
}

impl LaneBudget {
    /// Load the lane budget. The lane counter starts at used=0 for the
    /// lane: it fences FUTURE embed spend and does NOT re-count the
    /// historical global calls. This is a forward fence, not a
    /// restatement of the global counter.
    ///
    /// NOTE: `check()` fails closed when the state file is missing — a
    /// fresh lane must `record_call` at least once (creating the file)
    /// before `check()` can pass. Seed the file by recording the first
    /// call, then gating subsequent calls on `check()`.
    pub fn load(state_path: &Path, estimate: u64) -> Self {
        let used = match fs::read_to_string(state_path) {
            Ok(s) => match serde_json::from_str::<BudgetFile>(&s) {
                Ok(bf) => bf.used,
                Err(_) => 0,
            },
            Err(_) => 0,
        };
        LaneBudget {
            state_path: state_path.to_path_buf(),
            estimate,
            used,
        }
    }

    fn lock_path(&self) -> PathBuf {
        let mut p = self.state_path.clone();
        let name = p
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "budget".to_string());
        p.set_file_name(format!("{}.lock", name));
        p
    }

    fn read_file(&self) -> Result<BudgetFile, BudgetError> {
        let s = fs::read_to_string(&self.state_path)
            .map_err(|e| BudgetError::Io(e.to_string()))?;
        serde_json::from_str(&s).map_err(|e| BudgetError::Corrupt(e.to_string()))
    }

    fn write_file(&self, bf: &BudgetFile) -> Result<(), BudgetError> {
        if let Some(parent) = self.state_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| BudgetError::Io(e.to_string()))?;
            }
        }
        let s = serde_json::to_string(bf).map_err(|e| BudgetError::Io(e.to_string()))?;
        let tmp = self.state_path.with_extension("tmp");
        {
            let mut f = File::create(&tmp).map_err(|e| BudgetError::Io(e.to_string()))?;
            f.write_all(s.as_bytes())
                .map_err(|e| BudgetError::Io(e.to_string()))?;
            f.sync_all().map_err(|e| BudgetError::Io(e.to_string()))?;
        }
        fs::rename(&tmp, &self.state_path).map_err(|e| BudgetError::Io(e.to_string()))?;
        Ok(())
    }

    /// Check whether the lane is under the category ceiling. Fails
    /// closed when the file is unreadable (mirrors budget.check).
    pub fn check(&self, category: BudgetCategory) -> bool {
        let bf = match self.read_file() {
            Ok(bf) => bf,
            Err(_) => return false,
        };
        if bf.estimate == 0 {
            return false;
        }
        let util = bf.used as f64 / bf.estimate as f64;
        util < category.ceiling()
    }

    /// Increment the lane counter and persist under the file lock.
    pub fn record_call(&mut self) -> Result<(), BudgetError> {
        let _guard = FileLock::acquire(&self.lock_path())
            .map_err(|e| BudgetError::Io(e.to_string()))?;
        let mut bf = match self.read_file() {
            Ok(bf) => bf,
            Err(BudgetError::Io(_)) => BudgetFile {
                estimate: self.estimate,
                used: 0,
                updated_at: 0.0,
            },
            Err(e) => return Err(e),
        };
        if bf.estimate == 0 {
            bf.estimate = self.estimate;
        }
        bf.used = bf.used.saturating_add(1);
        bf.updated_at = 0.0;
        self.write_file(&bf)?;
        self.used = bf.used;
        self.estimate = bf.estimate;
        Ok(())
    }

    pub fn utilization(&self) -> f64 {
        match self.read_file() {
            Ok(bf) => {
                if bf.estimate == 0 {
                    0.0
                } else {
                    bf.used as f64 / bf.estimate as f64
                }
            }
            Err(_) => {
                if self.estimate == 0 {
                    0.0
                } else {
                    self.used as f64 / self.estimate as f64
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// File lock (exclusive, cross-process via create_new)
// ---------------------------------------------------------------------------

struct FileLock {
    path: PathBuf,
}

impl FileLock {
    fn acquire(path: &Path) -> Result<FileLock, BucketError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| BucketError { message: e.to_string() })?;
            }
        }
        // Spin briefly to acquire an exclusive lock file.
        for _ in 0..2000 {
            match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(_) => {
                    return Ok(FileLock {
                        path: path.to_path_buf(),
                    })
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(e) => {
                    return Err(BucketError {
                        message: e.to_string(),
                    })
                }
            }
        }
        Err(BucketError {
            message: "lock timeout".to_string(),
        })
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

// ---------------------------------------------------------------------------
// Organelle
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaticFallbackPlan;

impl Organelle for StaticFallbackPlan {
    fn name(&self) -> &str {
        "static-fallback-plan"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Text")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "StaticFallbackPlan")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let raw = inputs
            .get(0)
            .ok_or_else(|| OrganelleError::MembraneRejected("missing input".into()))?
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        // Input is a JSON object: { "state_dir": "...", "lane_estimate": N }
        let cfg: serde_json::Value = serde_json::from_str(raw)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad config: {}", e)))?;
        let state_dir = cfg
            .get("state_dir")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing state_dir".into()))?;
        let lane_estimate = cfg
            .get("lane_estimate")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing lane_estimate".into()))?;

        let plan = FallbackPlan::default_embed_plan(Path::new(state_dir), lane_estimate);
        let budget_path = Path::new(state_dir).join("embed_lane_budget.json");
        let budget = LaneBudget::load(&budget_path, lane_estimate);

        let order: Vec<&str> = plan.steps.iter().map(|s| s.provider.as_str()).collect();
        let bands: HashMap<&str, f64> = vec![
            ("normal_operations", BudgetCategory::NormalOperations.ceiling()),
            (
                "catastrophic_debugging",
                BudgetCategory::CatastrophicDebugging.ceiling(),
            ),
            (
                "final_architecture",
                BudgetCategory::FinalArchitecture.ceiling(),
            ),
            (
                "capability_research",
                BudgetCategory::CapabilityResearch.ceiling(),
            ),
        ]
        .into_iter()
        .collect();

        let out = serde_json::json!({
            "plan_order": order,
            "band_table": bands,
            "lane_budget": {
                "state_path": budget.state_path.to_string_lossy(),
                "estimate": budget.estimate,
                "used": budget.used,
                "utilization": budget.utilization(),
                "note": "forward fence; does not re-count historical global calls",
            },
            "models": plan.steps.iter().map(|s| s.model.clone()).collect::<Vec<_>>(),
        });

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "StaticFallbackPlan"),
            out,
        )])
    }
}

// ---------------------------------------------------------------------------
// Neuron budget (WO-FB6-U2, integrated + hardened)
// ---------------------------------------------------------------------------

/// Default daily neuron share for the CF embed lane: 2000/day.
/// SEED, not measured: 20% of the shared 10K neurons/day pool (shared
/// with chat), chosen so the embed lane cannot starve chat. Tightened
/// automatically on error 3036 (`record_3036`); raising it is a human
/// decision.
pub const DEFAULT_NEURON_DAILY_SHARE: u64 = 2000;

/// Floor for `record_3036` halving: the share never tightens below 500/day.
pub const NEURON_DAILY_SHARE_FLOOR: u64 = 500;

/// The Cloudflare neuron budget: a daily-spend fence for the CF plan
/// step, persisted to a JSON state file with UTC-day rollover.
///
/// HARDENING vs U2: (1) `load` FAILS CLOSED on a corrupt state file
/// (U2 silently reset used_today to 0 — a corrupt file would have
/// allowed overspend); (2) `record_call`/`record_3036` do a locked
/// read-modify-write (U2 wrote blind, losing concurrent updates);
/// (3) the estimator takes the rate as a parameter — etl-exchange
/// stays independent of etl-embed's `CfEmbedModel` (the driver
/// supplies `neurons_per_m_tokens()`; qwen3 1074.6 measured, m3 1075
/// assumed).
///
/// Single-writer assumption: the FB4 driver owns the one live instance
/// per state file. The lock guards against accidental second writers,
/// not against two drivers sharing a file by design.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuronBudget {
    pub state_path: PathBuf,
    pub daily_share: u64,
    pub used_today: u64,
    pub day_start_utc: i64,
}

impl NeuronBudget {
    fn day_boundary(now_utc: i64) -> i64 {
        (now_utc / 86400) * 86400
    }

    fn lock_path(state_path: &Path) -> PathBuf {
        let mut p = state_path.to_path_buf();
        let name = p
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "neuron_budget".to_string());
        p.set_file_name(format!("{name}.lock"));
        p
    }

    fn read_state(state_path: &Path, now_utc: i64) -> Result<Option<Self>, BudgetError> {
        let raw = match fs::read_to_string(state_path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(BudgetError::Io(e.to_string())),
        };
        let mut budget: NeuronBudget =
            serde_json::from_str(&raw).map_err(|e| BudgetError::Corrupt(e.to_string()))?;
        // Day rollover: a state file from an earlier UTC day resets.
        if budget.day_start_utc < Self::day_boundary(now_utc) {
            budget.used_today = 0;
            budget.day_start_utc = Self::day_boundary(now_utc);
        }
        Ok(Some(budget))
    }

    fn write_state(&self) -> Result<(), BudgetError> {
        if let Some(parent) = self.state_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| BudgetError::Io(e.to_string()))?;
            }
        }
        let s = serde_json::to_string(self).map_err(|e| BudgetError::Io(e.to_string()))?;
        let tmp = self.state_path.with_extension("tmp");
        {
            let mut f = File::create(&tmp).map_err(|e| BudgetError::Io(e.to_string()))?;
            f.write_all(s.as_bytes())
                .map_err(|e| BudgetError::Io(e.to_string()))?;
            f.sync_all().map_err(|e| BudgetError::Io(e.to_string()))?;
        }
        fs::rename(&tmp, &self.state_path).map_err(|e| BudgetError::Io(e.to_string()))?;
        Ok(())
    }

    /// Load the budget, failing closed on a corrupt state file. A
    /// missing file yields a fresh budget at `daily_share`.
    pub fn load(
        state_path: &Path,
        daily_share: u64,
        now_utc: i64,
    ) -> Result<Self, BudgetError> {
        match Self::read_state(state_path, now_utc)? {
            Some(b) => Ok(b),
            None => Ok(Self {
                state_path: state_path.to_path_buf(),
                daily_share,
                used_today: 0,
                day_start_utc: Self::day_boundary(now_utc),
            }),
        }
    }

    /// Estimate the neurons one call will burn: ceil(est_tokens *
    /// rate / 1_000_000). The caller supplies the rate (see
    /// `CfEmbedModel::neurons_per_m_tokens` in etl-embed).
    pub fn estimate_call_neurons(&self, est_tokens: usize, rate_per_m_tokens: f64) -> u64 {
        ((est_tokens as f64 * rate_per_m_tokens) / 1_000_000.0).ceil() as u64
    }

    /// Would a call estimated at `est_neurons` fit in today's share?
    pub fn check(&self, est_neurons: u64) -> bool {
        self.used_today + est_neurons <= self.daily_share
    }

    /// Record a call: measured neurons win when the provider reported
    /// them (ceil to whole neurons); otherwise the estimate is charged.
    /// Locked read-modify-write; day rollover applied on read.
    pub fn record_call(
        &mut self,
        est_neurons: u64,
        measured_neurons: Option<f64>,
    ) -> Result<(), BudgetError> {
        let _guard = FileLock::acquire(&Self::lock_path(&self.state_path))
            .map_err(|e| BudgetError::Io(e.to_string()))?;
        let now_utc = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let mut current = match Self::read_state(&self.state_path, now_utc)? {
            Some(b) => b,
            None => self.clone(),
        };
        let actual = measured_neurons.map(|m| m.ceil() as u64).unwrap_or(est_neurons);
        current.used_today = current.used_today.saturating_add(actual);
        current.write_state()?;
        self.used_today = current.used_today;
        self.day_start_utc = current.day_start_utc;
        self.daily_share = current.daily_share;
        Ok(())
    }

    /// Tighten on error 3036 (neuron cap hit): halve the daily share,
    /// floor 500. Never raises (raising is a human decision).
    pub fn record_3036(&mut self) -> Result<(), BudgetError> {
        let _guard = FileLock::acquire(&Self::lock_path(&self.state_path))
            .map_err(|e| BudgetError::Io(e.to_string()))?;
        let now_utc = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let mut current = match Self::read_state(&self.state_path, now_utc)? {
            Some(b) => b,
            None => self.clone(),
        };
        current.daily_share =
            (current.daily_share / 2).max(NEURON_DAILY_SHARE_FLOOR);
        current.write_state()?;
        self.daily_share = current.daily_share;
        self.used_today = current.used_today;
        self.day_start_utc = current.day_start_utc;
        Ok(())
    }
}

/// Cloudflare plan-step marker (WO-FB6-U2): the static descriptor of
/// the CF step (LAST in plan order, neuron-seed 2000/day = 20% of the
/// shared 10K pool so the embed lane cannot starve chat).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudflarePlanStep;

impl Organelle for CloudflarePlanStep {
    fn name(&self) -> &str {
        "cloudflare-plan-step"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Text")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "CloudflarePlanStep")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let _text = inputs
            .get(0)
            .and_then(|v| v.data.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        let result = serde_json::json!({
            "provider": "Cloudflare",
            "enabled": true,
            "neuron_seed": DEFAULT_NEURON_DAILY_SHARE,
            "reasoning": "20% of 10k shared budget to avoid starving chat"
        });

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "CloudflarePlanStep"),
            result,
        )])
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    fn tmpdir(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        p.push(format!("sfp_{}_{}_{}", tag, pid, nanos));
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn now_utc() -> i64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    }

    #[test]
    fn membrane_smoke() {
        let o = StaticFallbackPlan;
        assert_eq!(o.name(), "static-fallback-plan");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn plan_models_and_ceilings_are_corrected() {
        // Integration regression test: U5 shipped "nvidia/embed-qa-4" and
        // "gemini/text-embedding-004" (PROVEN 404) at 60 RPM everywhere.
        let dir = tmpdir("models");
        let plan = FallbackPlan::default_embed_plan(&dir, 100);
        let models: Vec<&str> =
            plan.steps.iter().map(|s| s.model.as_str()).collect();
        assert_eq!(
            models,
            vec![
                "nvidia/nemotron-3.5-embed-1b",
                "gemini-embedding-001",
                "mistral-embed",
                "embed-english-v3.0",
            ]
        );
        let ceilings: Vec<u32> = plan
            .steps
            .iter()
            .map(|s| s.bucket.peek(0.0).rpm_limit)
            .collect();
        assert_eq!(ceilings, vec![39, 45, 15, 20]);
    }

    #[test]
    fn acquire_order_full_buckets_nvidia() {
        let dir = tmpdir("order_full");
        let plan = FallbackPlan::default_embed_plan(&dir, 100);
        let got = plan.acquire(0.0).unwrap();
        assert_eq!(got.0, EmbedProviderId::Nvidia);
    }

    #[test]
    fn acquire_order_nvidia_empty_falls_to_gemini() {
        let dir = tmpdir("order_gem");
        let plan = FallbackPlan::default_embed_plan(&dir, 100);
        // Drain NVIDIA bucket (39 RPM: 60 attempts empty it regardless).
        let nv = &plan.steps[0];
        for _ in 0..60 {
            let _ = nv.bucket.acquire(1.0, 0.0);
        }
        let got = plan.acquire(0.0).unwrap();
        assert_eq!(got.0, EmbedProviderId::Gemini);
    }

    #[test]
    fn acquire_excluding_skips_named_provider() {
        let dir = tmpdir("order_excl");
        let plan = FallbackPlan::default_embed_plan(&dir, 100);
        let mut excluded = std::collections::HashSet::new();
        excluded.insert(EmbedProviderId::Nvidia);
        let got = plan.acquire_excluding(0.0, &excluded).unwrap();
        assert_eq!(got.0, EmbedProviderId::Gemini);
        // Excluding everything yields None even with full buckets.
        for id in [
            EmbedProviderId::Gemini,
            EmbedProviderId::Mistral,
            EmbedProviderId::Cohere,
        ] {
            excluded.insert(id);
        }
        assert!(plan.acquire_excluding(0.0, &excluded).is_none());
    }

    #[test]
    fn acquire_all_empty_returns_none_and_min_retry() {
        let dir = tmpdir("order_none");
        let plan = FallbackPlan::default_embed_plan(&dir, 100);
        for step in &plan.steps {
            for _ in 0..60 {
                let _ = step.bucket.acquire(1.0, 0.0);
            }
        }
        assert!(plan.acquire(0.0).is_none());
        let min = plan.min_retry_after_s(0.0);
        assert!(min > 0.0 && min.is_finite());
    }

    #[test]
    fn record_429_halves_only_named_provider() {
        // Integration change: U5's penalize (drain + delay) is replaced by
        // the WO-FB2-U3 halving hook. NVIDIA 39 -> 19; Gemini untouched.
        let dir = tmpdir("429");
        let plan = FallbackPlan::default_embed_plan(&dir, 100);
        let view = plan.record_429(EmbedProviderId::Nvidia, 0.0).unwrap();
        assert_eq!(view.rpm_limit, 19);
        assert_eq!(plan.steps[0].bucket.peek(0.0).rpm_limit, 19);
        assert_eq!(plan.steps[1].bucket.peek(0.0).rpm_limit, 45);
        assert!(plan.steps[0].bucket.peek(0.0).tokens_available <= 19.0);
    }

    #[test]
    fn with_cloudflare_appends_last() {
        let dir = tmpdir("cf");
        let plan = FallbackPlan::default_embed_plan(&dir, 100).with_cloudflare(&dir);
        assert_eq!(plan.steps.len(), 5);
        assert_eq!(plan.steps[4].provider, EmbedProviderId::Cloudflare);
        assert_eq!(plan.steps[4].model, "@cf/baai/bge-m3");
    }

    #[test]
    fn budget_check_bands() {
        let dir = tmpdir("bands");
        let path = dir.join("embed_lane_budget.json");
        let mut b = LaneBudget::load(&path, 100);
        for _ in 0..59 {
            b.record_call().unwrap();
        }
        assert!(b.check(BudgetCategory::NormalOperations));
        b.record_call().unwrap(); // 60/100 = 0.60 -> at ceiling
        assert!(!b.check(BudgetCategory::NormalOperations));
        assert!(b.check(BudgetCategory::CatastrophicDebugging));
        for _ in 0..20 {
            b.record_call().unwrap();
        }
        assert!(!b.check(BudgetCategory::CatastrophicDebugging));
        assert!(b.check(BudgetCategory::FinalArchitecture));
        for _ in 0..10 {
            b.record_call().unwrap();
        }
        assert!(!b.check(BudgetCategory::FinalArchitecture));
        assert!(b.check(BudgetCategory::CapabilityResearch));
        for _ in 0..10 {
            b.record_call().unwrap();
        }
        assert!(!b.check(BudgetCategory::CapabilityResearch));
    }

    #[test]
    fn budget_unreadable_fails_closed() {
        let dir = tmpdir("unreadable");
        let path = dir.join("embed_lane_budget.json");
        fs::write(&path, "not json").unwrap();
        let b = LaneBudget::load(&path, 100);
        assert!(!b.check(BudgetCategory::CapabilityResearch));
    }

    #[test]
    fn budget_missing_file_fails_closed() {
        let dir = tmpdir("missing");
        let path = dir.join("embed_lane_budget.json");
        let b = LaneBudget::load(&path, 100);
        assert!(!b.check(BudgetCategory::NormalOperations));
    }

    #[test]
    fn budget_record_call_persists_across_reloads() {
        let dir = tmpdir("persist");
        let path = dir.join("embed_lane_budget.json");
        let mut b = LaneBudget::load(&path, 100);
        b.record_call().unwrap();
        b.record_call().unwrap();
        let b2 = LaneBudget::load(&path, 100);
        assert_eq!(b2.used, 2);
        assert!((b2.utilization() - 0.02).abs() < 1e-9);
    }

    #[test]
    fn budget_concurrent_increments_do_not_lose() {
        let dir = tmpdir("concurrent");
        let path = dir.join("embed_lane_budget.json");
        let mut seed = LaneBudget::load(&path, 1000);
        seed.record_call().unwrap();

        let path_arc = Arc::new(path.clone());
        let mut handles = vec![];
        for _ in 0..4 {
            let p = Arc::clone(&path_arc);
            handles.push(thread::spawn(move || {
                let mut b = LaneBudget::load(&p, 1000);
                for _ in 0..10 {
                    b.record_call().unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let final_b = LaneBudget::load(&path, 1000);
        assert_eq!(final_b.used, 41);
    }

    #[test]
    fn execute_emits_plan_receipt() {
        let dir = tmpdir("exec");
        let cfg = serde_json::json!({
            "state_dir": dir.to_string_lossy(),
            "lane_estimate": 500,
        });
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(cfg.to_string()),
        );
        let out = StaticFallbackPlan.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        let v = &out[0].data;
        let order = v.get("plan_order").unwrap().as_array().unwrap();
        assert_eq!(order[0].as_str().unwrap(), "nvidia");
        assert_eq!(order[1].as_str().unwrap(), "gemini");
        assert_eq!(order[2].as_str().unwrap(), "mistral");
        assert_eq!(order[3].as_str().unwrap(), "cohere");
        let bands = v.get("band_table").unwrap();
        assert!((bands.get("normal_operations").unwrap().as_f64().unwrap() - 0.60).abs() < 1e-9);
        assert!((bands.get("capability_research").unwrap().as_f64().unwrap() - 1.00).abs() < 1e-9);
    }

    #[test]
    fn neuron_estimate_arithmetic() {
        let dir = tmpdir("neuron_arith");
        let b = NeuronBudget::load(&dir.join("n.json"), 2000, now_utc()).unwrap();
        // m3 assumed rate 1075: 500 tokens -> ceil(0.5375) = 1.
        assert_eq!(b.estimate_call_neurons(500, 1075.0), 1);
        // qwen3 measured rate 1074.6: 3728 tokens -> ceil(4.006...) = 5.
        assert_eq!(b.estimate_call_neurons(3728, 1074.6), 5);
        // 21 tokens -> ceil(0.0225...) = 1.
        assert_eq!(b.estimate_call_neurons(21, 1074.6), 1);
    }

    #[test]
    fn neuron_budget_tightening_ladder() {
        let dir = tmpdir("neuron_tight");
        let mut b = NeuronBudget::load(&dir.join("n.json"), 2000, now_utc()).unwrap();
        b.record_3036().unwrap();
        assert_eq!(b.daily_share, 1000);
        b.record_3036().unwrap();
        assert_eq!(b.daily_share, 500);
        b.record_3036().unwrap();
        assert_eq!(b.daily_share, 500, "floor at 500");
        // Persisted: a fresh load sees the tightened share.
        let b2 = NeuronBudget::load(&dir.join("n.json"), 2000, now_utc()).unwrap();
        assert_eq!(b2.daily_share, 500);
    }

    #[test]
    fn neuron_record_prefers_measured_and_persists() {
        let dir = tmpdir("neuron_rec");
        let path = dir.join("n.json");
        let mut b = NeuronBudget::load(&path, 2000, now_utc()).unwrap();
        // Estimate 5, measured 4.006 -> charged ceil(4.006) = 5.
        b.record_call(5, Some(4.006)).unwrap();
        assert_eq!(b.used_today, 5);
        // No measurement -> estimate charged.
        b.record_call(3, None).unwrap();
        assert_eq!(b.used_today, 8);
        assert!(b.check(1992));
        assert!(!b.check(1993));
        let b2 = NeuronBudget::load(&path, 2000, now_utc()).unwrap();
        assert_eq!(b2.used_today, 8);
    }

    #[test]
    fn neuron_day_rollover_resets_used() {
        let dir = tmpdir("neuron_roll");
        let path = dir.join("n.json");
        let day0 = now_utc();
        let mut b = NeuronBudget::load(&path, 2000, day0).unwrap();
        b.record_call(100, None).unwrap();
        assert_eq!(b.used_today, 100);
        // Next UTC day: fresh budget.
        let b2 = NeuronBudget::load(&path, 2000, day0 + 86400).unwrap();
        assert_eq!(b2.used_today, 0);
    }

    #[test]
    fn neuron_corrupt_state_fails_closed() {
        // Hardening vs U2: a corrupt state file is an ERROR, not a
        // silent reset to used=0 (which would allow overspend).
        let dir = tmpdir("neuron_corrupt");
        let path = dir.join("n.json");
        fs::write(&path, "not json").unwrap();
        let err = NeuronBudget::load(&path, 2000, now_utc()).unwrap_err();
        assert!(matches!(err, BudgetError::Corrupt(_)), "{err}");
    }

    #[test]
    fn cloudflare_plan_step_marker() {
        let o = CloudflarePlanStep;
        assert_eq!(o.name(), "cloudflare-plan-step");
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!("cloudflare"),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out[0].data["neuron_seed"], 2000);
        assert_eq!(out[0].data["provider"], "Cloudflare");
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_budget_errors() -> Vec<BudgetError> {
        vec![
            BudgetError::Io("io boom".to_string()),
            BudgetError::Corrupt("corrupt".to_string()),
            BudgetError::Exhausted { used: 10, estimate: 5 },
        ]
    }

    #[test]
    fn budget_error_suggestion_present() {
        for e in all_budget_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn budget_error_display_has_fix() {
        for e in all_budget_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
