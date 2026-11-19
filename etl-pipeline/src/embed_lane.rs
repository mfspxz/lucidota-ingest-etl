//! WO-FB4-U1 — plan-aware embed lane driver (REAL types only).
//!
//! The pipeline's embed lane: `run_embed_lane` runs `etl_embed::run_embed`
//! over a `PlanEmbedProvider` that walks the `etl_exchange::FallbackPlan`
//! (NVIDIA → Gemini → Mistral → Cohere, Cloudflare last when appended),
//! switching providers on `ProviderError::QuotaExhausted` and sealing the
//! run through the flow's QuotaExhausted stop path (WO-FB1-U4) when the
//! whole plan is exhausted.
//!
//! The FB4 assembly's u1.rs is a SELF-CONTAINED SIMULATION (own local
//! `EmbedProviderId`, `FallbackPlan`, `LaneBudget`, `Chunk`,
//! `EmbedProvider` trait). NOTHING from it is imported or copied here —
//! this module is built on the real `etl_embed` / `etl_exchange` /
//! `etl_pipeline` types only. The simulation's *behavior* (switch on
//! quota, plan exhaustion seals, done-set filter, availability log) is
//! what is integrated, re-proven here against the real types.
//!
//! Two-layer resume (WO-FB4-U2):
//! - Provider layer: each real provider keeps a run-scoped skip file
//!   (`FbEmbedProvider` / `NvEmbedProvider` checkpoint state). A crash
//!   mid-run (no sealed receipt) leaves the skip file behind; a fresh
//!   provider instance over the same run-out dir resumes without
//!   re-submitting done chunks. Proven by
//!   `tests/gate_one_embed.rs::crash_resume_via_skip_file`.
//! - DB layer: the lane's done-set filter (`DoneSetSource`) skips chunks
//!   already embedded for the lane's target (model, config) — the
//!   WO-FB3 scoped-seen query, duplicated here (3 lines of SQL) with the
//!   loader crate cited as canonical. The filter covers the
//!   HIGHEST-PRIORITY plan step's (model, config): a chunk already
//!   embedded by a lower-priority provider is still embedded by a
//!   higher-priority one when the plan reaches it (correct per plan
//!   order); the loader dedups same-model dupes at load time.
//!
//! The lane ALSO pre-filters the first acquirable step's skip file
//! (same highest-priority semantics): `FbEmbedProvider` silently drops
//! already-done chunks from its outcomes, which would break the flow's
//! accounting identity (`chunks_in == outcomes + quarantined +
//! rejected + failed`) on a resumed run. Chunks in the skip file are
//! counted as `skipped_already_embedded` up front, so the flow only
//! ever sees chunks the provider will actually serve. `NvEmbedProvider`
//! needs no pre-filter: its strict set-equality check fails LOUD
//! (Permanent) on a missing chunk instead of silently skipping.
//!
//! LaneBudget (WO-FB2-U5) gates the NVIDIA step only: `check()` before
//! acquiring NVIDIA, `record_call()` after each successful NVIDIA batch.
//! A `record_call` failure excludes NVIDIA for the rest of the run
//! (fail closed — uncounted spend must not continue).

use etl_embed::{
    run_embed, BatchOutcome, EmbedConfig, EmbedError, EmbedProvider, EmbedRequest, EmbedRun,
    FbEmbedProvider, FallbackProviderConfig, FallbackProviderKind, NvEmbedProvider, ProviderError,
};
use etl_exchange::{
    AvailabilityEvent, AvailabilityLog, AvailabilityOutcome, BudgetCategory, EmbedProviderId,
    FallbackPlan, LaneBudget,
};
use etl_embed::cf_provider::{CfEmbedModel, CfProxyProvider, CfProxyProviderPair};
use etl_bounded_io::{capped_lines, DEFAULT_MAX_PROVIDER_BYTES};
use organelle_contracts::Chunk;
use organelle_host::{CallContext, Host};
use std::collections::HashSet;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// Provider factory
// ---------------------------------------------------------------------------

/// Builds the real provider for one plan step. `Send + Sync` so the
/// lane driver can hold it behind `Arc`.
pub trait PlanProviderFactory: Send + Sync {
    fn provider_for(
        &self,
        id: EmbedProviderId,
    ) -> Result<Box<dyn EmbedProvider>, String>;

    /// Run-scoped skip file for one plan step, when the provider owns
    /// one (`FbEmbedProvider`: `scratch/fb-run-fb-<provider>-done.jsonl`,
    /// JSONL `{"chunk_id","status"}` with status `embedded`/`rejected`).
    /// The lane pre-filters the first acquirable step's skip file so a
    /// crashed-and-resumed run keeps the flow's accounting identity
    /// (chunks the provider would silently skip must be counted as
    /// `skipped_already_embedded`, never silently dropped from the
    /// run). `None` when the provider owns no lane-visible skip file —
    /// `NvEmbedProvider` has none (its set-equality check fails LOUD on
    /// a missing chunk instead of silently skipping, so its resume
    /// cannot break accounting the same way).
    fn skip_file(&self, _id: EmbedProviderId) -> Option<PathBuf> {
        None
    }
}

/// The production factory: real subprocess providers, live defaults
/// (ledger 14828: gemini batch32/pace4, mistral batch32/pace2, cohere
/// batch96/pace3; NVIDIA batch32/passage; Cloudflare m3+qwen3 pair).
///
/// `run_out_dir` holds one accumulated output per provider
/// (`fb-<provider>.jsonl`); the run id (and therefore the skip file)
/// derives from the output path, so a re-run over the same dir resumes.
pub struct FbEmbedProviderFactory {
    pub fb_embed_bin: PathBuf,
    pub nv_embed_bin: PathBuf,
    pub cf_embed_bin: PathBuf,
    pub scratch_dir: PathBuf,
    pub run_out_dir: PathBuf,
}

impl FbEmbedProviderFactory {
    fn fb_kind(id: EmbedProviderId) -> Option<FallbackProviderKind> {
        match id {
            EmbedProviderId::Gemini => Some(FallbackProviderKind::Gemini),
            EmbedProviderId::Mistral => Some(FallbackProviderKind::Mistral),
            EmbedProviderId::Cohere => Some(FallbackProviderKind::Cohere),
            _ => None,
        }
    }
}

impl PlanProviderFactory for FbEmbedProviderFactory {
    fn skip_file(&self, id: EmbedProviderId) -> Option<PathBuf> {
        match Self::fb_kind(id) {
            // Run id derives from the run-out file stem: run_out_dir /
            // `fb-<provider>.jsonl` -> run id `fb-<provider>` -> skip
            // file `scratch/fb-run-fb-<provider>-done.jsonl`
            // (FbEmbedProvider::new_with_run_id).
            Some(_) => Some(
                self.scratch_dir
                    .join(format!("fb-run-fb-{}-done.jsonl", id.as_str())),
            ),
            None => None,
        }
    }

    fn provider_for(
        &self,
        id: EmbedProviderId,
    ) -> Result<Box<dyn EmbedProvider>, String> {
        match id {
            EmbedProviderId::Nvidia => Ok(Box::new(NvEmbedProvider::new(
                self.nv_embed_bin.clone(),
                self.scratch_dir.clone(),
                "nvidia/nemotron-3.5-embed-1b",
                32,
                "passage",
            ))),
            EmbedProviderId::Cloudflare => {
                let short = CfProxyProvider::new(
                    CfEmbedModel::BgeM3,
                    32,
                    self.scratch_dir.clone(),
                    self.cf_embed_bin.clone(),
                )
                .map_err(|e| e.to_string())?;
                let long = CfProxyProvider::new(
                    CfEmbedModel::Qwen3,
                    32,
                    self.scratch_dir.clone(),
                    self.cf_embed_bin.clone(),
                )
                .map_err(|e| e.to_string())?;
                Ok(Box::new(CfProxyProviderPair::new(short, long)))
            }
            _ => {
                let kind = Self::fb_kind(id).ok_or_else(|| {
                    format!("no fb-embed provider for plan step {id:?}")
                })?;
                let out = self
                    .run_out_dir
                    .join(format!("fb-{}.jsonl", id.as_str()));
                let cfg = FallbackProviderConfig::live_defaults(kind);
                let p = FbEmbedProvider::new(
                    self.fb_embed_bin.clone(),
                    self.scratch_dir.clone(),
                    out,
                    cfg,
                )
                .map_err(|e| e.to_string())?;
                Ok(Box::new(p))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Done-set source
// ---------------------------------------------------------------------------

/// Answers "is this chunk already embedded for (model, config)?".
/// The canonical definition lives in the loader crate
/// (`etl-load-embeddings`, WO-FB3 scoped-seen query
/// `select chunk_id from embeddings where model=? and config=?`);
/// `SqliteDoneSet` duplicates that 3-line query here so the pipeline
/// does not depend on the loader crate.
pub trait DoneSetSource: Send + Sync {
    fn is_embedded(&self, chunk_id: &str, model: &str, config: &str) -> bool;

    fn filter(
        &self,
        chunks: &[Chunk],
        model: &str,
        config: &str,
    ) -> (Vec<Chunk>, usize) {
        let mut todo = Vec::with_capacity(chunks.len());
        let mut skipped = 0usize;
        for c in chunks {
            if self.is_embedded(&c.chunk_id, model, config) {
                skipped += 1;
            } else {
                todo.push(c.clone());
            }
        }
        (todo, skipped)
    }
}

/// In-memory done-set (tests; also usable for a pre-loaded run).
#[derive(Default)]
pub struct MemoryDoneSet {
    pub embedded: HashSet<(String, String, String)>,
}

impl MemoryDoneSet {
    pub fn mark(&mut self, chunk_id: &str, model: &str, config: &str) {
        self.embedded.insert((
            chunk_id.to_string(),
            model.to_string(),
            config.to_string(),
        ));
    }
}

impl DoneSetSource for MemoryDoneSet {
    fn is_embedded(&self, chunk_id: &str, model: &str, config: &str) -> bool {
        self.embedded.contains(&(
            chunk_id.to_string(),
            model.to_string(),
            config.to_string(),
        ))
    }
}

/// SQLite done-set over a working-DB copy. Read-only query; the DB is
/// never written by the lane (the stage owns DB writes).
pub struct SqliteDoneSet {
    conn: Mutex<rusqlite::Connection>,
}

impl SqliteDoneSet {
    pub fn open(db_path: &Path) -> Result<Self, rusqlite::Error> {
        let conn = rusqlite::Connection::open(db_path)?;
        Ok(SqliteDoneSet {
            conn: Mutex::new(conn),
        })
    }
}

impl DoneSetSource for SqliteDoneSet {
    fn is_embedded(&self, chunk_id: &str, model: &str, config: &str) -> bool {
        let conn = match self.conn.lock() {
            Ok(c) => c,
            Err(_) => return false,
        };
        // Canonical query (WO-FB3, loader crate): the embeddings table
        // is authoritative; the queue is advisory.
        let mut stmt = match conn.prepare(
            "select 1 from embeddings where chunk_id = ?1 and model = ?2 and config = ?3 limit 1",
        ) {
            Ok(s) => s,
            Err(_) => return false,
        };
        matches!(
            stmt.exists(rusqlite::params![chunk_id, model, config]),
            Ok(true)
        )
    }
}

// ---------------------------------------------------------------------------
// Plan-aware provider
// ---------------------------------------------------------------------------

struct PlanState {
    plan: FallbackPlan,
    factory: Arc<dyn PlanProviderFactory>,
    excluded: HashSet<EmbedProviderId>,
    current: Option<(EmbedProviderId, Box<dyn EmbedProvider>)>,
    log: Vec<AvailabilityEvent>,
    switches: usize,
    batches: usize,
    lane_budget: Option<LaneBudget>,
    budget_category: BudgetCategory,
    now_fn: Arc<dyn Fn() -> f64 + Send + Sync>,
}

fn wall_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// The plan-aware provider: one `EmbedProvider` over the whole
/// fallback plan. Each `embed_batch` call acquires the first
/// non-excluded step with a token; on `QuotaExhausted` it excludes
/// that provider, records a `RateLimited` event, and tries the next
/// step; when every step is excluded or tokenless it returns
/// `QuotaExhausted` itself, which the flow's stop path turns into a
/// sealed run with the remaining chunks failed (WO-FB1-U4).
///
/// `provider_id()` / `model_id()` report the CURRENT step's static
/// identity (the flow's provenance is keyed on them per batch, so a
/// mixed-model run records one provenance triple per serving
/// provider). Before the first acquisition they report "plan".
pub struct PlanEmbedProvider {
    state: Mutex<PlanState>,
    /// TEST-ONLY crash seam (WO-FB4-U2): after this many successful
    /// batches, the next `embed_batch` returns `Permanent`
    /// ("crash-injected") instead of delegating — simulating a kill
    /// mid-run with no sealed receipt. Production constructors never
    /// set it; it is not reachable from any CLI or config file.
    pub fail_after_batches: Option<usize>,
}

impl PlanEmbedProvider {
    pub fn new(
        plan: FallbackPlan,
        factory: Arc<dyn PlanProviderFactory>,
        lane_budget: Option<LaneBudget>,
        budget_category: BudgetCategory,
    ) -> Self {
        Self::with_clock(plan, factory, lane_budget, budget_category, Arc::new(wall_now))
    }

    pub fn with_clock(
        plan: FallbackPlan,
        factory: Arc<dyn PlanProviderFactory>,
        lane_budget: Option<LaneBudget>,
        budget_category: BudgetCategory,
        now_fn: Arc<dyn Fn() -> f64 + Send + Sync>,
    ) -> Self {
        PlanEmbedProvider {
            state: Mutex::new(PlanState {
                plan,
                factory,
                excluded: HashSet::new(),
                current: None,
                log: Vec::new(),
                switches: 0,
                batches: 0,
                lane_budget,
                budget_category,
                now_fn,
            }),
            fail_after_batches: None,
        }
    }

    fn current_id(&self) -> Option<EmbedProviderId> {
        self.state
            .lock()
            .ok()
            .and_then(|s| s.current.as_ref().map(|(id, _)| *id))
    }

    /// Provider switches so far (quota-driven step changes).
    pub fn switches(&self) -> usize {
        self.state.lock().map(|s| s.switches).unwrap_or(0)
    }

    /// Drain the availability events recorded by this provider.
    pub fn take_log(&self) -> Vec<AvailabilityEvent> {
        self.state
            .lock()
            .map(|mut s| std::mem::take(&mut s.log))
            .unwrap_or_default()
    }

    /// Ensure a current provider, acquiring the first non-excluded
    /// step with a token. Returns the acquired step id, or `None`
    /// when the plan is exhausted. Caller holds the state lock.
    fn ensure_current_locked(
        state: &mut PlanState,
    ) -> Option<EmbedProviderId> {
        if state.current.is_some() {
            return state.current.as_ref().map(|(id, _)| *id);
        }
        let now = (state.now_fn)();
        loop {
            let (id, _view) = state.plan.acquire_excluding(now, &state.excluded)?;
            // LaneBudget gates the NVIDIA step only (WO-FB2-U5).
            if id == EmbedProviderId::Nvidia {
                if let Some(b) = state.lane_budget.as_ref() {
                    if !b.check(state.budget_category) {
                        state.excluded.insert(id);
                        continue;
                    }
                }
            }
            match state.factory.provider_for(id) {
                Ok(p) => {
                    state.current = Some((id, p));
                    return Some(id);
                }
                Err(detail) => {
                    state.log.push(AvailabilityEvent {
                        ts: now,
                        provider: id,
                        model: id.model_id().to_string(),
                        outcome: AvailabilityOutcome::TransportError,
                        latency_ms: None,
                        detail: format!("factory failed to build provider: {detail}"),
                    });
                    state.excluded.insert(id);
                }
            }
        }
    }
}

impl EmbedProvider for PlanEmbedProvider {
    fn provider_id(&self) -> &str {
        match self.current_id() {
            Some(id) => id.as_str(),
            None => "plan",
        }
    }

    fn model_id(&self) -> &str {
        match self.current_id() {
            Some(id) => id.model_id(),
            None => "plan",
        }
    }

    fn embed_batch(
        &self,
        items: &[EmbedRequest],
    ) -> Result<BatchOutcome, ProviderError> {
        // TEST-ONLY crash seam: stop the run without sealing.
        if let Some(n) = self.fail_after_batches {
            let batches = self.state.lock().map(|s| s.batches).unwrap_or(0);
            if batches >= n {
                return Err(ProviderError::Permanent {
                    detail: "crash-injected: simulated kill after N batches (test seam)".into(),
                });
            }
        }
        loop {
            // Acquire (or keep) the current provider.
            let id = {
                let mut state = self.state.lock().map_err(|_| ProviderError::Permanent {
                    detail: "plan provider state poisoned".into(),
                })?;
                match Self::ensure_current_locked(&mut state) {
                    Some(id) => id,
                    None => {
                        return Err(ProviderError::QuotaExhausted {
                            status: None,
                            detail: "fallback plan exhausted: every step excluded or tokenless"
                                .into(),
                            provider: "plan".into(),
                        });
                    }
                }
            };
            // Delegate outside the lock (the provider call blocks).
            let result = {
                let state = self.state.lock().map_err(|_| ProviderError::Permanent {
                    detail: "plan provider state poisoned".into(),
                })?;
                // The lock was released between acquire and use, so
                // another thread can clear `current` in between — a
                // real race (C9), not dead code: a vanished provider
                // is a typed error, never a panic.
                let provider = &state
                    .current
                    .as_ref()
                    .ok_or_else(|| ProviderError::Permanent {
                        detail: "plan provider vanished between acquire and use".into(),
                    })?
                    .1;
                provider.embed_batch(items)
            };
            let now = wall_now();
            match result {
                Ok(out) => {
                    let mut state = self.state.lock().map_err(|_| ProviderError::Permanent {
                        detail: "plan provider state poisoned".into(),
                    })?;
                    state.batches += 1;
                    state.log.push(AvailabilityEvent {
                        ts: now,
                        provider: id,
                        model: id.model_id().to_string(),
                        outcome: AvailabilityOutcome::Success,
                        latency_ms: None,
                        detail: format!("batch of {} embedded", out.embedded.len()),
                    });
                    // LaneBudget: count successful NVIDIA batches.
                    if id == EmbedProviderId::Nvidia {
                        if let Some(b) = state.lane_budget.as_mut() {
                            if b.record_call().is_err() {
                                // Fail closed: uncounted NVIDIA spend must
                                // not continue this run.
                                state.excluded.insert(id);
                                state.current = None;
                            }
                        }
                    }
                    return Ok(out);
                }
                Err(ProviderError::QuotaExhausted { detail, .. }) => {
                    let mut state = self.state.lock().map_err(|_| ProviderError::Permanent {
                        detail: "plan provider state poisoned".into(),
                    })?;
                    state.log.push(AvailabilityEvent {
                        ts: now,
                        provider: id,
                        model: id.model_id().to_string(),
                        outcome: AvailabilityOutcome::RateLimited,
                        latency_ms: None,
                        detail,
                    });
                    state.excluded.insert(id);
                    state.current = None;
                    state.switches += 1;
                    // Record the 429 in the plan's bucket (WO-FB2-U3 hook:
                    // tighten the dead provider's bucket) — best effort.
                    let _ = state.plan.record_429(id, now);
                    continue;
                }
                Err(ProviderError::Retryable { status, detail }) => {
                    let mut state = self.state.lock().map_err(|_| ProviderError::Permanent {
                        detail: "plan provider state poisoned".into(),
                    })?;
                    state.log.push(AvailabilityEvent {
                        ts: now,
                        provider: id,
                        model: id.model_id().to_string(),
                        outcome: AvailabilityOutcome::HttpError(status.unwrap_or(0)),
                        latency_ms: None,
                        detail: detail.clone(),
                    });
                    return Err(ProviderError::Retryable { status, detail });
                }
                Err(ProviderError::Permanent { detail }) => {
                    let mut state = self.state.lock().map_err(|_| ProviderError::Permanent {
                        detail: "plan provider state poisoned".into(),
                    })?;
                    state.log.push(AvailabilityEvent {
                        ts: now,
                        provider: id,
                        model: id.model_id().to_string(),
                        outcome: AvailabilityOutcome::TransportError,
                        latency_ms: None,
                        detail: detail.clone(),
                    });
                    return Err(ProviderError::Permanent { detail });
                }
                // Bounded-read overflow (C2) is a provider-side defect,
                // not a quota event: log it like a permanent transport
                // failure and surface the NAMED error (never retry, never
                // switch providers — the next provider would hit the same
                // oversized output).
                Err(e @ ProviderError::ResponseTooLarge { .. }) => {
                    let mut state = self.state.lock().map_err(|_| ProviderError::Permanent {
                        detail: "plan provider state poisoned".into(),
                    })?;
                    state.log.push(AvailabilityEvent {
                        ts: now,
                        provider: id,
                        model: id.model_id().to_string(),
                        outcome: AvailabilityOutcome::TransportError,
                        latency_ms: None,
                        detail: e.to_string(),
                    });
                    return Err(e);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Lane config + driver
// ---------------------------------------------------------------------------

/// Config for one embed-lane run. `target_model` / `target_config`
/// are the done-set filter's (model, config) — the HIGHEST-PRIORITY
/// plan step's identity (see module docs). `lane_budget` gates the
/// NVIDIA step; `None` means no lane budget (the coordinator's
/// estimate is UNSET — the NVIDIA step is then ungated by the lane,
/// and the plan's own bucket is the only NVIDIA fence).
pub struct EmbedLaneConfig {
    pub plan: FallbackPlan,
    pub factory: Arc<dyn PlanProviderFactory>,
    pub embed_config: EmbedConfig,
    pub done_set: Box<dyn DoneSetSource>,
    pub target_model: String,
    pub target_config: String,
    pub lane_budget: Option<LaneBudget>,
    pub budget_category: BudgetCategory,
    /// Optional availability-log file: events are appended per run.
    pub availability_log_path: Option<PathBuf>,
    /// Clock for bucket acquisition (WO-FB2 doctrine: time is injected,
    /// never read inside decision logic). `None` = wall clock.
    pub now_fn: Option<Arc<dyn Fn() -> f64 + Send + Sync>>,
    /// TEST-ONLY crash seam (WO-FB4-U2): passed through to the
    /// `PlanEmbedProvider` — after this many successful batches the
    /// next call fails `Permanent`, simulating a kill with no sealed
    /// receipt. Production callers never set it.
    pub fail_after_batches: Option<usize>,
}

/// The result of one lane run: the flow's sealed `EmbedRun` plus the
/// lane-level counts the flow does not track.
#[derive(Debug)]
pub struct EmbedLaneRun {
    pub embed: EmbedRun,
    /// Chunks skipped by the done-set filter (already embedded for
    /// the target model/config) — counted separately, never embedded,
    /// never failed.
    pub skipped_already_embedded: usize,
    /// Quota-driven provider switches during the run.
    pub provider_switches: usize,
    /// Availability events recorded this run.
    pub availability_log: Vec<AvailabilityEvent>,
    /// Availability-log file append failures (0 when no log path).
    pub availability_log_errors: usize,
}

/// First plan step with a token at `now` (peek, no consumption) —
/// the step the run will acquire first. `None` when every step is
/// tokenless.
fn first_acquirable_step(plan: &FallbackPlan, now: f64) -> Option<EmbedProviderId> {
    plan.steps
        .iter()
        .find(|s| s.bucket.peek(now).tokens_available >= 1.0)
        .map(|s| s.provider)
}

/// Chunk ids marked done in a run-scoped skip file (JSONL
/// `{"chunk_id","status"}`; status `rejected` means NOT embedded —
/// rejected chunks are re-submitted, never skipped). A missing file
/// means nothing done yet; an unparseable line is ignored here (the
/// provider parses the same file strictly at construction and fails
/// loudly there).
fn read_skip_ids(path: &Path) -> HashSet<String> {
    let mut done = HashSet::new();
    let Ok(f) = std::fs::File::open(path) else {
        return done;
    };
    let reader = BufReader::new(f);
    // Bounded (C2): per-line cap on the skip file. This function is
    // advisory/lenient by contract — on an oversized line, stop and
    // return the set collected so far (the provider parses the same
    // file strictly at construction and fails loudly there).
    for line in capped_lines(reader, DEFAULT_MAX_PROVIDER_BYTES, &path.display().to_string()) {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let status = v.get("status").and_then(|s| s.as_str()).unwrap_or("");
        if status == "rejected" {
            continue;
        }
        if let Some(id) = v.get("chunk_id").and_then(|c| c.as_str()) {
            done.insert(id.to_string());
        }
    }
    done
}

/// Run the embed lane: done-set filter, then `run_embed` over the
/// plan-aware provider. The flow seals the receipt (including the
/// QuotaExhausted stop path); this function adds the lane counts.
pub fn run_embed_lane(
    host: &Arc<Host>,
    ctx: &CallContext,
    lane: EmbedLaneConfig,
    chunks: &[Chunk],
) -> Result<EmbedLaneRun, EmbedError> {
    let now = match &lane.now_fn {
        Some(f) => f(),
        None => wall_now(),
    };
    let (mut todo, mut skipped) = lane
        .done_set
        .filter(chunks, &lane.target_model, &lane.target_config);
    // Skip-file pre-filter: the first acquirable step's provider would
    // silently drop these chunks from its outcomes (breaking the flow's
    // accounting); count them as skipped up front instead.
    if let Some(step) = first_acquirable_step(&lane.plan, now) {
        if let Some(path) = lane.factory.skip_file(step) {
            let done = read_skip_ids(&path);
            if !done.is_empty() {
                let before = todo.len();
                todo.retain(|c| !done.contains(&c.chunk_id));
                skipped += before - todo.len();
            }
        }
    }
    let mut provider = match lane.now_fn {
        Some(now_fn) => PlanEmbedProvider::with_clock(
            lane.plan,
            lane.factory,
            lane.lane_budget,
            lane.budget_category,
            now_fn,
        ),
        None => PlanEmbedProvider::new(
            lane.plan,
            lane.factory,
            lane.lane_budget,
            lane.budget_category,
        ),
    };
    provider.fail_after_batches = lane.fail_after_batches;
    let embed = run_embed(host, &lane.embed_config, ctx, &provider, &todo)?;
    let switches = provider.switches();
    let log = provider.take_log();
    let mut log_errors = 0usize;
    if let Some(path) = &lane.availability_log_path {
        let file_log = AvailabilityLog::new(path.clone());
        for ev in &log {
            if file_log.append(ev).is_err() {
                log_errors += 1;
            }
        }
    }
    Ok(EmbedLaneRun {
        embed,
        skipped_already_embedded: skipped,
        provider_switches: switches,
        availability_log: log,
        availability_log_errors: log_errors,
    })
}

// ---------------------------------------------------------------------------
// Tests (scripted providers against the REAL flow)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use etl_embed::EmbedResponse;
    use std::collections::HashMap;
    use std::collections::VecDeque;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("etl_pipeline_embed_lane_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_host(run_dir: &Path) -> Arc<Host> {
        organelle_core_adapter::build_host(run_dir).expect("build host")
    }

    fn test_config(run_id: &str) -> EmbedConfig {
        EmbedConfig {
            run_id: run_id.to_string(),
            input_type: "passage".to_string(),
            batch_size: 2,
            max_attempts: 1,
            base_backoff_ms: 0,
            max_backoff_ms: 0,
            pace_secs: 0,
            pace_between_batches: false,
            sealed_at: 1_763_000_000,
        }
    }

    fn sample_chunks(n: usize) -> Vec<Chunk> {
        (0..n)
            .map(|i| Chunk {
                chunk_id: format!("c{}", i + 1),
                source_id: "s1".into(),
                text: format!("chunk number {} text here", i + 1),
                byte_range: (0, 10),
                chunk_size: 2000,
            })
            .collect()
    }

    /// Scripted provider: returns scripted outcomes per call and logs
    /// every chunk id it receives. Vectors are deterministic fakes
    /// (sha-free: constant per chunk index) — this provider never backs
    /// a production run.
    struct ScriptedProvider {
        id: &'static str,
        model: &'static str,
        dims: usize,
        script: Mutex<VecDeque<Result<usize, ProviderError>>>,
        calls: Arc<Mutex<Vec<Vec<String>>>>,
    }

    impl ScriptedProvider {
        /// Script entries: Ok(n) embeds the first n items of the batch
        /// (all, when n >= batch len); Err(e) fails the whole call.
        fn new(
            id: &'static str,
            model: &'static str,
            dims: usize,
            script: Vec<Result<usize, ProviderError>>,
        ) -> (Self, Arc<Mutex<Vec<Vec<String>>>>) {
            let calls = Arc::new(Mutex::new(Vec::new()));
            (
                ScriptedProvider {
                    id,
                    model,
                    dims,
                    script: Mutex::new(script.into()),
                    calls: calls.clone(),
                },
                calls,
            )
        }
    }

    impl EmbedProvider for ScriptedProvider {
        fn provider_id(&self) -> &str {
            self.id
        }
        fn model_id(&self) -> &str {
            self.model
        }
        fn embed_batch(
            &self,
            items: &[EmbedRequest],
        ) -> Result<BatchOutcome, ProviderError> {
            self.calls
                .lock()
                .unwrap()
                .push(items.iter().map(|r| r.chunk_id.clone()).collect());
            let next = self
                .script
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(Ok(usize::MAX));
            match next {
                Ok(n) => Ok(BatchOutcome {
                    embedded: items
                        .iter()
                        .take(n.min(items.len()))
                        .enumerate()
                        .map(|(j, r)| EmbedResponse {
                            chunk_id: r.chunk_id.clone(),
                            // Varied deterministic vectors (constant
                            // vectors fail the flow's u3 validator the
                            // same way they would fail a real check).
                            vector: (0..self.dims)
                                .map(|i| {
                                    let h = (i as u64)
                                        .wrapping_mul(2654435761)
                                        .wrapping_add((j as u64).wrapping_mul(40503));
                                    (h % 1000) as f32 / 1000.0 - 0.5
                                })
                                .collect(),
                            dimensions: self.dims,
                            model: self.model.to_string(),
                            prompt_tokens: None,
                            neurons: None,
                        })
                        .collect(),
                    rejected: vec![],
                    routed_away: vec![],
                }),
                Err(e) => Err(e),
            }
        }
    }

    struct ScriptedFactory {
        providers: Mutex<HashMap<EmbedProviderId, Arc<ScriptedProvider>>>,
        skip_file_path: Option<PathBuf>,
    }

    impl ScriptedFactory {
        fn new(
            providers: Vec<(EmbedProviderId, Arc<ScriptedProvider>)>,
        ) -> Self {
            ScriptedFactory {
                providers: Mutex::new(providers.into_iter().collect()),
                skip_file_path: None,
            }
        }

        fn with_skip_file(
            providers: Vec<(EmbedProviderId, Arc<ScriptedProvider>)>,
            skip_file_path: PathBuf,
        ) -> Self {
            ScriptedFactory {
                providers: Mutex::new(providers.into_iter().collect()),
                skip_file_path: Some(skip_file_path),
            }
        }
    }

    impl PlanProviderFactory for ScriptedFactory {
        fn skip_file(&self, _id: EmbedProviderId) -> Option<PathBuf> {
            self.skip_file_path.clone()
        }

        fn provider_for(
            &self,
            id: EmbedProviderId,
        ) -> Result<Box<dyn EmbedProvider>, String> {
            let map = self.providers.lock().unwrap();
            map.get(&id)
                .cloned()
                .map(|p| Box::new(SharedProvider(p)) as Box<dyn EmbedProvider>)
                .ok_or_else(|| format!("no scripted provider for {id:?}"))
        }
    }

    /// Arc-shared wrapper so the factory can hand out the same scripted
    /// provider instance (the wrapper caches one Box per step).
    struct SharedProvider(Arc<ScriptedProvider>);
    impl EmbedProvider for SharedProvider {
        fn provider_id(&self) -> &str {
            self.0.provider_id()
        }
        fn model_id(&self) -> &str {
            self.0.model_id()
        }
        fn embed_batch(
            &self,
            items: &[EmbedRequest],
        ) -> Result<BatchOutcome, ProviderError> {
            self.0.embed_batch(items)
        }
    }

    fn plan_with(state_dir: &Path) -> FallbackPlan {
        // The plan's buckets persist state files under state_dir; the
        // dir must exist or every acquire fails IO and every step is
        // skipped (plan exhaustion).
        std::fs::create_dir_all(state_dir).unwrap();
        FallbackPlan::default_embed_plan(state_dir, 100)
    }

    fn lane_config(
        plan: FallbackPlan,
        factory: Arc<dyn PlanProviderFactory>,
        done: Box<dyn DoneSetSource>,
    ) -> EmbedLaneConfig {
        EmbedLaneConfig {
            plan,
            factory,
            embed_config: test_config("lane-test-1"),
            done_set: done,
            target_model: "gemini-embedding-001".to_string(),
            target_config: "v1".to_string(),
            lane_budget: None,
            budget_category: BudgetCategory::NormalOperations,
            availability_log_path: None,
            // Fixed clock: bucket drains at 0.0 stay drained.
            now_fn: Some(Arc::new(|| 0.0)),
            fail_after_batches: None,
        }
    }

    #[test]
    fn quota_switches_to_next_provider_and_seals() {
        let base = unique_temp_dir("switch");
        let host = test_host(&base.join("run"));
        let ctx = organelle_core_adapter::flow_context();
        let (gemini, gemini_calls) = ScriptedProvider::new(
            "gemini",
            "gemini-embedding-001",
            3072,
            vec![Err(ProviderError::QuotaExhausted {
                status: Some(429),
                detail: "gemini 429".into(),
                provider: "gemini".into(),
            })],
        );
        let (mistral, mistral_calls) = ScriptedProvider::new(
            "mistral",
            "mistral-embed",
            1024,
            vec![Ok(usize::MAX), Ok(usize::MAX), Ok(usize::MAX)],
        );
        let factory: Arc<dyn PlanProviderFactory> = Arc::new(ScriptedFactory::new(vec![
            (EmbedProviderId::Gemini, Arc::new(gemini)),
            (EmbedProviderId::Mistral, Arc::new(mistral)),
        ]));
        // Drain the NVIDIA bucket so the plan starts at Gemini.
        let plan = plan_with(&base.join("state"));
        for _ in 0..60 {
            let _ = plan.steps[0].bucket.acquire(1.0, 0.0);
        }
        let chunks = sample_chunks(5);
        let run = run_embed_lane(
            &host,
            &ctx,
            lane_config(plan, factory, Box::new(MemoryDoneSet::default())),
            &chunks,
        )
        .expect("lane run seals");
        assert!(run.embed.accounting_holds());
        assert_eq!(run.embed.outcomes.len(), 5);
        assert_eq!(run.provider_switches, 1);
        assert_eq!(run.skipped_already_embedded, 0);
        // Gemini was called once (quota) and never again; Mistral served
        // all three batches (batch_size 2 over 5 chunks).
        assert_eq!(gemini_calls.lock().unwrap().len(), 1);
        assert_eq!(mistral_calls.lock().unwrap().len(), 3);
        // Availability log: one RateLimited (gemini) + successes.
        let limited = run
            .availability_log
            .iter()
            .filter(|e| matches!(e.outcome, AvailabilityOutcome::RateLimited))
            .count();
        assert_eq!(limited, 1);
        assert_eq!(
            run.availability_log
                .iter()
                .filter(|e| matches!(e.outcome, AvailabilityOutcome::Success))
                .count(),
            3
        );
        // Provenance: two triples — gemini served nothing, so only the
        // mistral triple appears (the quota'd batch embedded nothing).
        let stage = &run.embed.receipt.receipts[0];
        assert_eq!(stage.stage, "embed");
        let prov = stage.provenance.as_ref().expect("provenance present");
        assert_eq!(prov.len(), 1);
        assert_eq!(prov[0].model, "mistral-embed");
        assert_eq!(prov[0].count, 5);
    }

    #[test]
    fn mixed_model_run_records_two_provenance_triples() {
        let base = unique_temp_dir("mixed");
        let host = test_host(&base.join("run"));
        let ctx = organelle_core_adapter::flow_context();
        // Gemini serves the first batch, then quotas; Mistral serves the
        // rest. batch_size 2 over 6 chunks = 3 batches.
        let (gemini, _) = ScriptedProvider::new(
            "gemini",
            "gemini-embedding-001",
            3072,
            vec![Ok(usize::MAX), Err(ProviderError::QuotaExhausted {
                status: Some(429),
                detail: "gemini 429".into(),
                provider: "gemini".into(),
            })],
        );
        let (mistral, _) = ScriptedProvider::new(
            "mistral",
            "mistral-embed",
            1024,
            vec![Ok(usize::MAX), Ok(usize::MAX)],
        );
        let factory: Arc<dyn PlanProviderFactory> = Arc::new(ScriptedFactory::new(vec![
            (EmbedProviderId::Gemini, Arc::new(gemini)),
            (EmbedProviderId::Mistral, Arc::new(mistral)),
        ]));
        let plan = plan_with(&base.join("state"));
        for _ in 0..60 {
            let _ = plan.steps[0].bucket.acquire(1.0, 0.0);
        }
        let chunks = sample_chunks(6);
        let run = run_embed_lane(
            &host,
            &ctx,
            lane_config(plan, factory, Box::new(MemoryDoneSet::default())),
            &chunks,
        )
        .expect("lane run seals");
        assert!(run.embed.accounting_holds());
        assert_eq!(run.embed.outcomes.len(), 6);
        assert_eq!(run.provider_switches, 1);
        let stage = &run.embed.receipt.receipts[0];
        assert_eq!(stage.stage, "embed");
        let prov = stage.provenance.as_ref().expect("provenance present");
        let mut models: Vec<(String, u64)> = prov
            .iter()
            .map(|p| (p.model.clone(), p.count))
            .collect();
        models.sort();
        assert_eq!(
            models,
            vec![
                ("gemini-embedding-001".to_string(), 2),
                ("mistral-embed".to_string(), 4),
            ]
        );
    }

    #[test]
    fn plan_exhaustion_seals_with_failed_chunks() {
        let base = unique_temp_dir("exhaust");
        let host = test_host(&base.join("run"));
        let ctx = organelle_core_adapter::flow_context();
        let (gemini, _) = ScriptedProvider::new(
            "gemini",
            "gemini-embedding-001",
            3072,
            vec![Err(ProviderError::QuotaExhausted {
                status: Some(429),
                detail: "gemini 429".into(),
                provider: "gemini".into(),
            })],
        );
        let (mistral, _) = ScriptedProvider::new(
            "mistral",
            "mistral-embed",
            1024,
            vec![Err(ProviderError::QuotaExhausted {
                status: Some(429),
                detail: "mistral 429".into(),
                provider: "mistral".into(),
            })],
        );
        let (cohere, _) = ScriptedProvider::new(
            "cohere",
            "embed-english-v3.0",
            1024,
            vec![Err(ProviderError::QuotaExhausted {
                status: Some(429),
                detail: "cohere 429".into(),
                provider: "cohere".into(),
            })],
        );
        let factory: Arc<dyn PlanProviderFactory> = Arc::new(ScriptedFactory::new(vec![
            (EmbedProviderId::Gemini, Arc::new(gemini)),
            (EmbedProviderId::Mistral, Arc::new(mistral)),
            (EmbedProviderId::Cohere, Arc::new(cohere)),
        ]));
        let plan = plan_with(&base.join("state"));
        for _ in 0..60 {
            let _ = plan.steps[0].bucket.acquire(1.0, 0.0);
        }
        let chunks = sample_chunks(3);
        let run = run_embed_lane(
            &host,
            &ctx,
            lane_config(plan, factory, Box::new(MemoryDoneSet::default())),
            &chunks,
        )
        .expect("exhaustion seals, it does not error");
        // WO-FB1-U4 stop path: run seals, chunks failed-with-reason.
        assert!(run.embed.accounting_holds());
        assert_eq!(run.embed.outcomes.len(), 0);
        assert_eq!(run.embed.failed.len(), 3);
        assert_eq!(run.provider_switches, 3);
    }

    #[test]
    fn done_set_filter_skips_embedded_chunks() {
        let base = unique_temp_dir("doneset");
        let host = test_host(&base.join("run"));
        let ctx = organelle_core_adapter::flow_context();
        let (mistral, mistral_calls) = ScriptedProvider::new(
            "mistral",
            "mistral-embed",
            1024,
            vec![Ok(usize::MAX), Ok(usize::MAX)],
        );
        let factory: Arc<dyn PlanProviderFactory> = Arc::new(ScriptedFactory::new(vec![
            (EmbedProviderId::Mistral, Arc::new(mistral)),
        ]));
        let plan = plan_with(&base.join("state"));
        for _ in 0..60 {
            let _ = plan.steps[0].bucket.acquire(1.0, 0.0);
            let _ = plan.steps[1].bucket.acquire(1.0, 0.0);
        }
        let mut done = MemoryDoneSet::default();
        done.mark("c1", "mistral-embed", "v1");
        done.mark("c2", "mistral-embed", "v1");
        // c3 is embedded for a DIFFERENT model — not skipped.
        done.mark("c3", "gemini-embedding-001", "v1");
        let chunks = sample_chunks(5);
        let mut cfg = lane_config(plan, factory, Box::new(done));
        cfg.target_model = "mistral-embed".to_string();
        let run = run_embed_lane(&host, &ctx, cfg, &chunks).expect("lane run seals");
        assert_eq!(run.skipped_already_embedded, 2);
        assert_eq!(run.embed.outcomes.len(), 3);
        let received: Vec<String> = mistral_calls
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .cloned()
            .collect();
        assert_eq!(received, vec!["c3", "c4", "c5"]);
    }

    #[test]
    fn skip_file_prefilter_counts_resume_as_skipped() {
        let base = unique_temp_dir("skipfilter");
        let host = test_host(&base.join("run"));
        let ctx = organelle_core_adapter::flow_context();
        // Skip file: c1 embedded (skip), c2 rejected (re-submit), c3
        // embedded (skip).
        let skip_path = base.join("fb-run-fb-mistral-done.jsonl");
        std::fs::write(
            &skip_path,
            "{\"chunk_id\": \"c1\", \"status\": \"embedded\"}\n\
             {\"chunk_id\": \"c2\", \"status\": \"rejected\"}\n\
             {\"chunk_id\": \"c3\", \"status\": \"embedded\"}\n",
        )
        .unwrap();
        let (mistral, mistral_calls) = ScriptedProvider::new(
            "mistral",
            "mistral-embed",
            1024,
            vec![Ok(usize::MAX), Ok(usize::MAX)],
        );
        let factory: Arc<dyn PlanProviderFactory> =
            Arc::new(ScriptedFactory::with_skip_file(
                vec![(EmbedProviderId::Mistral, Arc::new(mistral))],
                skip_path,
            ));
        let plan = plan_with(&base.join("state"));
        for _ in 0..60 {
            let _ = plan.steps[0].bucket.acquire(1.0, 0.0);
            let _ = plan.steps[1].bucket.acquire(1.0, 0.0);
        }
        let chunks = sample_chunks(5);
        let run = run_embed_lane(
            &host,
            &ctx,
            lane_config(plan, factory, Box::new(MemoryDoneSet::default())),
            &chunks,
        )
        .expect("lane run seals");
        assert!(run.embed.accounting_holds());
        assert_eq!(run.skipped_already_embedded, 2, "c1, c3 via skip file");
        assert_eq!(run.embed.outcomes.len(), 3);
        // c2 (rejected before) IS re-submitted; c1/c3 never reach the
        // provider.
        let received: Vec<String> = mistral_calls
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .cloned()
            .collect();
        assert_eq!(received, vec!["c2", "c4", "c5"]);
    }

    #[test]
    fn crash_seam_aborts_without_sealing() {
        let base = unique_temp_dir("crash");
        let host = test_host(&base.join("run"));
        let ctx = organelle_core_adapter::flow_context();
        let (mistral, mistral_calls) = ScriptedProvider::new(
            "mistral",
            "mistral-embed",
            1024,
            vec![Ok(usize::MAX), Ok(usize::MAX), Ok(usize::MAX)],
        );
        let factory: Arc<dyn PlanProviderFactory> = Arc::new(ScriptedFactory::new(vec![
            (EmbedProviderId::Mistral, Arc::new(mistral)),
        ]));
        let plan = plan_with(&base.join("state"));
        for _ in 0..60 {
            let _ = plan.steps[0].bucket.acquire(1.0, 0.0);
            let _ = plan.steps[1].bucket.acquire(1.0, 0.0);
        }
        let chunks = sample_chunks(5);
        // Build the provider directly so the seam can be set.
        let provider = PlanEmbedProvider::new(
            plan,
            factory,
            None,
            BudgetCategory::NormalOperations,
        );
        let mut provider = provider;
        provider.fail_after_batches = Some(1);
        let err = run_embed(
            &host,
            &test_config("lane-crash-1"),
            &ctx,
            &provider,
            &chunks,
        )
        .expect_err("crash seam must abort the run");
        assert!(matches!(err, EmbedError::Provider(_)));
        // Exactly one batch reached the provider; the rest never did.
        assert_eq!(mistral_calls.lock().unwrap().len(), 1);
    }

    #[test]
    fn empty_input_seals_empty() {
        let base = unique_temp_dir("empty");
        let host = test_host(&base.join("run"));
        let ctx = organelle_core_adapter::flow_context();
        let (mistral, mistral_calls) = ScriptedProvider::new(
            "mistral",
            "mistral-embed",
            1024,
            vec![],
        );
        let factory: Arc<dyn PlanProviderFactory> = Arc::new(ScriptedFactory::new(vec![
            (EmbedProviderId::Mistral, Arc::new(mistral)),
        ]));
        let plan = plan_with(&base.join("state"));
        let run = run_embed_lane(
            &host,
            &ctx,
            lane_config(plan, factory, Box::new(MemoryDoneSet::default())),
            &[],
        )
        .expect("empty input seals empty");
        assert!(run.embed.accounting_holds());
        assert_eq!(run.embed.outcomes.len(), 0);
        assert_eq!(run.skipped_already_embedded, 0);
        assert_eq!(mistral_calls.lock().unwrap().len(), 0);
    }

    #[test]
    fn sqlite_done_set_reads_embeddings_table() {
        let base = unique_temp_dir("sqlitedone");
        let db = base.join("work.sqlite");
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute_batch(
            "create table embeddings(chunk_id text, model text, config text);
             insert into embeddings values('c1','mistral-embed','v1');
             insert into embeddings values('c2','gemini-embedding-001','v1');",
        )
        .unwrap();
        drop(conn);
        let done = SqliteDoneSet::open(&db).unwrap();
        assert!(done.is_embedded("c1", "mistral-embed", "v1"));
        assert!(!done.is_embedded("c1", "gemini-embedding-001", "v1"));
        assert!(!done.is_embedded("c2", "mistral-embed", "v1"));
        assert!(!done.is_embedded("c9", "mistral-embed", "v1"));
    }
}
