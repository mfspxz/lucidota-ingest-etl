//! `CfProxyProvider`: Cloudflare Workers AI embeddings via the
//! lucidota-ai proxy (WO-FB6, integrated).
//!
//! The proxy route is PROVEN (2026-11-18 20:06–20:11 CST):
//! `POST https://lucidota-ai.cutecity.workers.dev/v1/embeddings`,
//! `x-proxy-key` auth, browser UA required, OpenAI-compatible
//! `{input, model}`. bge-m3 1024d is the default; qwen3-embedding-0.6b
//! LIVE 2026-11-19T02:14:37Z, 1024d, 8K context, NO 512 truncation
//! (cos 0.872/0.839). 512-token SILENT truncation on all BGE models.
//! 10K neurons/day shared with chat, resets 00:00 UTC, error 3036 past
//! cap. Neuron budget seed 2000/day (20% of shared 10K — a SEED, not
//! measured). Max 100 inputs/request. Latency 8–16s.
//!
//! The provider shells to the `cf-embed` binary (crate `cf-embed` in
//! this workspace, built at integration — NO binary existed before;
//! the factory assumed one). CLI: `cf-embed <in> <out> <model.json>`
//! (positional, 3 args; the model rides in model.json, which the
//! provider WRITES as input — cf-embed does not write it).
//!
//! INTEGRATION RECONCILIATION (see INTEGRATION-LOG.md §6):
//! - U1's local EmbedChunk/EmbedResponse/ProviderRejection/BatchOutcome/
//!   ProviderError/EmbedProvider are DROPPED; this file uses the REAL
//!   `crate::provider` types. Usage (`prompt_tokens`/`neurons`) rides
//!   on the real `EmbedResponse` (optional fields, None = not reported).
//! - GATES ARE CANONICAL HERE (U1's MARGINED values): m3 at estimate >
//!   448 (512×0.875), route-away at estimate > 7168 (8192×0.875). U2's
//!   raw 512/8192 are DROPPED (unmargined). U2's 3-way `CfRoute`
//!   (M3/Qwen3/AwayFromCf) is kept, re-gated on the margined values.
//! - U1's `neurons_per_m_tokens` returned 1.0 for qwen3 (wrong) and 0.0
//!   for BGE ("unmetered"). CORRECTED: qwen3 1074.6/M MEASURED
//!   (2026-11-19 probe: 3728 tokens → 4.006 neurons); m3 1075.0/M
//!   ASSUMED (≈ qwen3 rate — m3 returns NO usage, so its rate is
//!   unmeasured and flagged as an assumption); base/small/large 0.0
//!   (no measured rate exists — U2's 6058/1841/18582 had no
//!   provenance and are DROPPED; those models are never routed to).
//!   `reports_usage()` is the separate "does this model report usage"
//!   fact (qwen3: yes; m3: no usage at all; base/small/large:
//!   prompt_tokens only, no neurons).
//! - U1's `parse_out_file` silently zeroed non-numeric vector
//!   components (`unwrap_or(0.0)`). FIXED: a non-numeric component is
//!   a broken provider response → Permanent.
//! - U1's `run_out_path` was created but NEVER USED. FIXED: each
//!   successful call's out lines are APPENDED to
//!   `<scratch>/cf_run_<slug>.jsonl` (per-model run artifact, mirrors
//!   fb_provider's run-out accumulation).
//! - U2's fake TokenBucket/PlanStep/FallbackPlan/EmbedProviderId/
//!   CfEmbedModel are DROPPED — the real plan is `etl-exchange::plan`
//!   (`with_cloudflare` appends the CF step LAST). U2's `acquire_for`
//!   (CF routing + budget check inside acquire) is NOT ported to the
//!   plan: the FB4 driver routes per chunk (it knows est_tokens) and
//!   gates on the neuron budget (etl-exchange `NeuronBudget`). The
//!   plan's CF step is a plain step; the driver owns the gate.
//! - U3's loader CF dims live in `etl-load-embeddings` (FB3 crate),
//!   NOT here — see that crate's `config` module.
//! - U5's handover delta ships with signed=false, verified=false: the
//!   factory claimed true/true for CF-FOURTH-PROVIDER.md, a document
//!   that did not exist yet. The handover step flips them when the doc
//!   is written and signed.

use etl_bounded_io::{
    capture_output_bounded, read_file_capped, read_file_to_string_capped, BoundedReadError,
    DEFAULT_MAX_PROVIDER_BYTES,
};
use crate::provider::{
    BatchOutcome, EmbedProvider, EmbedRequest, EmbedResponse, ProviderError,
    ProviderRejection, RoutedAwayChunk,
};
use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

// ---------------------------------------------------------------------------
// Model enum + allowlist + selector + estimator (U1, corrected rates)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CfEmbedModel {
    BgeM3,
    BgeBase,
    BgeSmall,
    BgeLarge,
    Qwen3,
}

impl CfEmbedModel {
    pub fn model_id(&self) -> &'static str {
        match self {
            CfEmbedModel::BgeM3 => "@cf/baai/bge-m3",
            CfEmbedModel::BgeBase => "@cf/baai/bge-base-en-v1.5",
            CfEmbedModel::BgeSmall => "@cf/baai/bge-small-en-v1.5",
            CfEmbedModel::BgeLarge => "@cf/baai/bge-large-en-v1.5",
            CfEmbedModel::Qwen3 => "@cf/qwen/qwen3-embedding-0.6b",
        }
    }

    pub fn expected_dims(&self) -> usize {
        match self {
            CfEmbedModel::BgeM3 => 1024,
            CfEmbedModel::BgeBase => 768,
            CfEmbedModel::BgeSmall => 384,
            CfEmbedModel::BgeLarge => 1024,
            CfEmbedModel::Qwen3 => 1024,
        }
    }

    /// Neurons per million tokens, for BUDGET ESTIMATION.
    /// - qwen3: 1074.6 MEASURED (2026-11-19 probe: 3728 tokens →
    ///   4.006 neurons; 21 tokens → 0.02257 neurons — consistent).
    /// - m3: 1075.0 ASSUMED (≈ qwen3 rate). m3 returns NO usage, so
    ///   its rate is unmeasured; the assumption is flagged, not hidden.
    /// - base/small/large: 0.0 = NO measured rate exists (their usage
    ///   reports prompt_tokens WITHOUT neurons). These models are never
    ///   routed to; 0.0 must never be read as "free".
    pub fn neurons_per_m_tokens(&self) -> f64 {
        match self {
            CfEmbedModel::BgeM3 => 1075.0,
            CfEmbedModel::BgeBase => 0.0,
            CfEmbedModel::BgeSmall => 0.0,
            CfEmbedModel::BgeLarge => 0.0,
            CfEmbedModel::Qwen3 => 1074.6,
        }
    }

    /// Does this model REPORT usage in its responses? qwen3 reports
    /// prompt_tokens + neurons; base/small/large report prompt_tokens
    /// only; m3 reports nothing (usage null).
    pub fn reports_usage(&self) -> bool {
        !matches!(self, CfEmbedModel::BgeM3)
    }

    /// Does this model report NEURONS? Only qwen3 does.
    pub fn reports_neurons(&self) -> bool {
        matches!(self, CfEmbedModel::Qwen3)
    }

    pub fn slug(&self) -> &'static str {
        match self {
            CfEmbedModel::BgeM3 => "m3",
            CfEmbedModel::BgeBase => "base",
            CfEmbedModel::BgeSmall => "small",
            CfEmbedModel::BgeLarge => "large",
            CfEmbedModel::Qwen3 => "qwen3",
        }
    }

    pub fn from_model_id(id: &str) -> Option<CfEmbedModel> {
        match id {
            "@cf/baai/bge-m3" => Some(CfEmbedModel::BgeM3),
            "@cf/baai/bge-base-en-v1.5" => Some(CfEmbedModel::BgeBase),
            "@cf/baai/bge-small-en-v1.5" => Some(CfEmbedModel::BgeSmall),
            "@cf/baai/bge-large-en-v1.5" => Some(CfEmbedModel::BgeLarge),
            "@cf/qwen/qwen3-embedding-0.6b" => Some(CfEmbedModel::Qwen3),
            _ => None,
        }
    }

    pub fn is_allowlisted(&self) -> bool {
        matches!(
            self,
            CfEmbedModel::BgeM3
                | CfEmbedModel::BgeBase
                | CfEmbedModel::BgeSmall
                | CfEmbedModel::BgeLarge
                | CfEmbedModel::Qwen3
        )
    }
}

/// Token gate for BGE models: 512 real tokens. Estimator is chars/4
/// with a 0.875 safety margin (512 * 0.875 = 448). A chunk whose
/// estimate exceeds 448 goes to qwen3, never to a BGE model. The margin
/// exists because chars/4 is a heuristic, not a tokenizer; its error
/// is unknown against the real tokenizers. Cost of the margin is small:
/// qwen3 costs the same per token as m3, so a borderline chunk sent to
/// qwen3 wastes nothing, while a true >512-token chunk sent to m3 would
/// silently truncate.
pub const CF_TOKEN_GATE: usize = 448;

/// Qwen3 8K window with the same 0.875 margin: 8192 * 0.875 = 7168.
pub const CF_QWEN3_GATE: usize = 7168;

/// Cheap token estimator: chars / 4 (standard heuristic). See
/// CF_TOKEN_GATE comment for the margin discipline.
pub fn estimate_tokens(text: &str) -> usize {
    text.chars().count() / 4
}

/// THE shared selector. One function, one place. est_tokens <=
/// CF_TOKEN_GATE -> BgeM3; est_tokens > CF_TOKEN_GATE -> Qwen3.
/// (Chunks over CF_QWEN3_GATE are routed AWAY by the caller — the
/// selector never sees them; `route_cf_chunk` is the 3-way version.)
pub fn select_model_for_chunk(est_tokens: usize) -> CfEmbedModel {
    if est_tokens <= CF_TOKEN_GATE {
        CfEmbedModel::BgeM3
    } else {
        CfEmbedModel::Qwen3
    }
}

/// Three-way CF routing (U2's `CfRoute`, re-gated on the MARGINED
/// constants — U2's raw 512/8192 are dropped). The driver routes per
/// chunk with this; the pair partitions with `select_model_for_chunk`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CfRoute {
    M3,
    Qwen3,
    AwayFromCf,
}

pub fn route_cf_chunk(est_tokens: usize) -> CfRoute {
    if est_tokens <= CF_TOKEN_GATE {
        CfRoute::M3
    } else if est_tokens <= CF_QWEN3_GATE {
        CfRoute::Qwen3
    } else {
        CfRoute::AwayFromCf
    }
}

fn permanent(detail: impl Into<String>) -> ProviderError {
    ProviderError::Permanent { detail: detail.into() }
}

// ---------------------------------------------------------------------------
// CfProxyProvider (subprocess route only; no HTTP client field)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct CfProxyProvider {
    model: CfEmbedModel,
    batch_size: usize,
    scratch_dir: PathBuf,
    call_seq: AtomicU64,
    binary: PathBuf,
    run_out_path: PathBuf,
    /// Max bytes for any single provider-output read (C2). Default
    /// 64 MiB; override with [`CfProxyProvider::with_max_provider_bytes`].
    max_provider_bytes: u64,
}

impl CfProxyProvider {
    pub fn new(
        model: CfEmbedModel,
        batch_size: usize,
        scratch_dir: PathBuf,
        binary: PathBuf,
    ) -> Result<Self, ProviderError> {
        if !model.is_allowlisted() {
            return Err(permanent(format!(
                "model {} is not in the Cloudflare allowlist",
                model.model_id()
            )));
        }
        if batch_size == 0 {
            return Err(permanent("batch_size must be > 0"));
        }
        // Max 100 inputs per proxy request (proven).
        let batch_size = batch_size.min(100);
        let run_out_path = scratch_dir.join(format!("cf_run_{}.jsonl", model.slug()));
        Ok(Self {
            model,
            batch_size,
            scratch_dir,
            call_seq: AtomicU64::new(0),
            binary,
            run_out_path,
            max_provider_bytes: DEFAULT_MAX_PROVIDER_BYTES,
        })
    }

    /// Override the bounded-read cap for provider output files
    /// (default 64 MiB). Primarily for tests; production keeps the
    /// default.
    pub fn with_max_provider_bytes(mut self, limit: u64) -> Self {
        self.max_provider_bytes = limit;
        self
    }

    pub fn from_env(
        model: CfEmbedModel,
        batch_size: usize,
        scratch_dir: PathBuf,
    ) -> Result<Self, ProviderError> {
        let bin = std::env::var("CF_PROXY_EMBED_BIN")
            .map_err(|_| permanent("CF_PROXY_EMBED_BIN is not set"))?;
        if bin.trim().is_empty() {
            return Err(permanent("CF_PROXY_EMBED_BIN is empty"));
        }
        Self::new(model, batch_size, scratch_dir, PathBuf::from(bin))
    }

    pub fn recommended_max_attempts(&self) -> u32 {
        1
    }

    pub fn model(&self) -> CfEmbedModel {
        self.model
    }

    /// The accumulated per-model run output path (for the driver / loader).
    pub fn run_out_path(&self) -> &PathBuf {
        &self.run_out_path
    }

    fn next_call_paths(&self) -> (PathBuf, PathBuf) {
        let seq = self.call_seq.fetch_add(1, Ordering::SeqCst);
        let slug = self.model.slug();
        let in_path = self.scratch_dir.join(format!("cf_in_{slug}_{seq}.jsonl"));
        let out_path = self.scratch_dir.join(format!("cf_out_{slug}_{seq}.jsonl"));
        (in_path, out_path)
    }

    fn write_input(&self, path: &PathBuf, chunks: &[EmbedRequest]) -> Result<(), ProviderError> {
        let mut buf = String::new();
        for c in chunks {
            let line = serde_json::json!({
                "chunk_id": c.chunk_id,
                "text": c.text,
            });
            buf.push_str(&serde_json::to_string(&line).map_err(|e| {
                permanent(format!("serialize input: {e}"))
            })?);
            buf.push('\n');
        }
        std::fs::write(path, buf).map_err(|e| permanent(format!("write input file: {e}")))
    }

    fn write_model_json(&self, path: &PathBuf) -> Result<(), ProviderError> {
        let body = serde_json::json!({
            "model": self.model.model_id(),
            "dims": self.model.expected_dims(),
        });
        std::fs::write(
            path,
            serde_json::to_string(&body)
                .map_err(|e| permanent(format!("serialize model: {e}")))?,
        )
        .map_err(|e| permanent(format!("write model file: {e}")))
    }

    fn classify_stderr(stderr: &str, exit_code: Option<i32>) -> ProviderError {
        // Scrub first (CHIMNEY 10/10 C1): subprocess stderr carries the
        // provider's error body, which can echo a secret; the scrubbed
        // text is what gets classified AND what lands in the error
        // detail. Classification keys on status-code digits, which
        // scrubbing preserves.
        let stderr = etl_scrub::scrub(stderr);
        let stderr = stderr.as_ref();
        let lower = stderr.to_lowercase();
        // Bounded-read failure inside the binary (C2): the proxy
        // returned more than the cap. Permanent, never retried and
        // never bisected — checked FIRST, before the 400 sniff: a
        // byte count in the message could contain those digits.
        if lower.contains("bounded-read limit") {
            return permanent(format!(
                "cf-embed failed (exit {exit_code:?}): {}",
                stderr.trim()
            ));
        }
        if lower.contains("401") || lower.contains("unauthorized") {
            return permanent(
                "cloudflare proxy auth failed (401): check CF_AI_PROXY_KEY".to_string(),
            );
        }
        if lower.contains("3036") {
            return ProviderError::QuotaExhausted {
                status: None,
                detail: "cloudflare neuron budget exhausted (error 3036)".to_string(),
                provider: "cloudflare".to_string(),
            };
        }
        if lower.contains("400") || lower.contains("bad request") {
            // NOTE: the "HTTP 400" prefix is load-bearing — the
            // bisection in embed_single_batch keys on it.
            return permanent(format!("HTTP 400 rejected: {}", stderr.trim()));
        }
        if lower.contains("500")
            || lower.contains("502")
            || lower.contains("503")
            || lower.contains("504")
            || lower.contains("transport")
            || lower.contains("timeout")
        {
            return ProviderError::Retryable {
                status: None,
                detail: format!(
                    "cloudflare transport failure (exit {exit_code:?}): {}",
                    stderr.trim()
                ),
            };
        }
        permanent(format!(
            "cf-embed failed (exit {exit_code:?}): {}",
            stderr.trim()
        ))
    }

    fn parse_out_file(
        &self,
        out_path: &PathBuf,
        expected_ids: &[String],
    ) -> Result<Vec<EmbedResponse>, ProviderError> {
        // Bounded (C2): the output file is provider data; an
        // oversized one fails with `ResponseTooLarge`, never OOMs.
        let raw = read_file_to_string_capped(out_path, self.max_provider_bytes)?;
        let mut parsed: Vec<EmbedResponse> = Vec::new();
        for line in raw.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let v: serde_json::Value = serde_json::from_str(line)
                .map_err(|e| permanent(format!("parse out line: {e}")))?;
            let chunk_id = v
                .get("chunk_id")
                .and_then(|x| x.as_str())
                .ok_or_else(|| permanent("out line missing chunk_id"))?
                .to_string();
            let model = v
                .get("model")
                .and_then(|m| m.as_str())
                .unwrap_or(self.model.model_id())
                .to_string();
            let arr = v
                .get("embedding")
                .and_then(|x| x.as_array())
                .ok_or_else(|| permanent("out line missing embedding"))?;
            // FIXED vs U1: a non-numeric component is a broken provider
            // response, not a 0.0 (U1 silently zeroed it).
            let mut vector: Vec<f32> = Vec::with_capacity(arr.len());
            for (i, n) in arr.iter().enumerate() {
                let f = n.as_f64().ok_or_else(|| {
                    permanent(format!(
                        "out line for chunk {chunk_id}: embedding[{i}] is not a number"
                    ))
                })?;
                vector.push(f as f32);
            }
            if vector.is_empty() {
                return Err(permanent(format!("empty vector for chunk {chunk_id}")));
            }
            let dims = vector.len();
            let expected = self.model.expected_dims();
            if dims != expected {
                return Err(permanent(format!(
                    "dims mismatch: expected {expected}, got {dims}"
                )));
            }
            let prompt_tokens = v
                .get("usage")
                .and_then(|u| u.get("prompt_tokens"))
                .and_then(|x| x.as_u64());
            let neurons = v
                .get("usage")
                .and_then(|u| u.get("neurons"))
                .and_then(|x| x.as_f64());
            parsed.push(EmbedResponse {
                chunk_id,
                vector,
                dimensions: dims,
                model,
                prompt_tokens,
                neurons,
            });
        }

        // Set-equality check.
        let got: std::collections::HashSet<&String> =
            parsed.iter().map(|r| &r.chunk_id).collect();
        let want: std::collections::HashSet<&String> = expected_ids.iter().collect();
        if got != want {
            return Err(permanent(format!(
                "set-equality violation: sent {} chunks, got {} responses",
                expected_ids.len(),
                parsed.len()
            )));
        }

        // Request-order preservation.
        let mut by_id: std::collections::HashMap<String, EmbedResponse> = parsed
            .into_iter()
            .map(|r| (r.chunk_id.clone(), r))
            .collect();
        let mut ordered = Vec::with_capacity(expected_ids.len());
        for id in expected_ids {
            if let Some(r) = by_id.remove(id) {
                ordered.push(r);
            }
        }
        Ok(ordered)
    }

    /// Append the raw lines of `src` to `dst` (byte-preserving).
    /// Bounded (C2): `src` is a per-call provider output file.
    fn append_file(src: &PathBuf, dst: &PathBuf, limit: u64) -> Result<(), ProviderError> {
        use std::io::Write;
        let raw = match read_file_capped(src, limit) {
            Ok(b) => b,
            Err(BoundedReadError::Io { source, .. })
                if source.kind() == std::io::ErrorKind::NotFound =>
            {
                return Ok(())
            }
            Err(e) => return Err(e.into()),
        };
        if raw.is_empty() {
            return Ok(());
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dst)
            .map_err(|e| permanent(format!("cannot append to run output {}: {}", dst.display(), e)))?;
        f.write_all(&raw)
            .map_err(|e| permanent(format!("cannot append to run output {}: {}", dst.display(), e)))?;
        Ok(())
    }

    fn run_subprocess(
        &self,
        chunks: &[EmbedRequest],
    ) -> Result<Vec<EmbedResponse>, ProviderError> {
        let (in_path, out_path) = self.next_call_paths();
        // Shared per model: the provider WRITES model.json as input to
        // cf-embed (content is constant per model; cf-embed never
        // writes it — unlike fb-embed's per-call model file).
        let model_path = self
            .scratch_dir
            .join(format!("cf_model_{}.json", self.model.slug()));
        self.write_input(&in_path, chunks)?;
        self.write_model_json(&model_path)?;

        // Bounded (C2): the child's stdout/stderr are provider output;
        // Command::output() would buffer them unbounded.
        let mut cmd = std::process::Command::new(&self.binary);
        cmd.arg(&in_path).arg(&out_path).arg(&model_path);
        let output = capture_output_bounded(
            &mut cmd,
            self.max_provider_bytes,
            &format!("cf-embed {}", self.binary.display()),
        )
        .map_err(|e| match e {
            BoundedReadError::TooLarge { .. } => ProviderError::from(e),
            other => permanent(format!("spawn cf-embed: {other}")),
        })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            return Err(Self::classify_stderr(&stderr, output.status.code()));
        }

        let expected_ids: Vec<String> = chunks.iter().map(|c| c.chunk_id.clone()).collect();
        let responses = self.parse_out_file(&out_path, &expected_ids)?;
        // Accumulate into the per-model run artifact (U1 never used
        // run_out_path; the integrated provider does — mirrors fb_provider).
        Self::append_file(&out_path, &self.run_out_path, self.max_provider_bytes)?;
        Ok(responses)
    }

    fn embed_single_batch(
        &self,
        chunks: &[EmbedRequest],
    ) -> Result<BatchOutcome, ProviderError> {
        match self.run_subprocess(chunks) {
            Ok(embedded) => Ok(BatchOutcome {
                embedded,
                rejected: Vec::new(),
                routed_away: Vec::new(),
            }),
            Err(ProviderError::Permanent { detail: msg }) if msg.starts_with("HTTP 400") => {
                // Bisect: split recursively; a single that 400s becomes a rejection.
                if chunks.len() == 1 {
                    let reason: String = msg.chars().take(400).collect();
                    Ok(BatchOutcome {
                        embedded: Vec::new(),
                        rejected: vec![ProviderRejection {
                            chunk_id: chunks[0].chunk_id.clone(),
                            reason: format!("HTTP 400 rejected by {}: {}", self.model.model_id(), reason),
                        }],
                        routed_away: Vec::new(),
                    })
                } else {
                    let mid = chunks.len() / 2;
                    let mut left = self.embed_single_batch(&chunks[..mid])?;
                    let right = self.embed_single_batch(&chunks[mid..])?;
                    left.embedded.extend(right.embedded);
                    left.rejected.extend(right.rejected);
                    left.routed_away.extend(right.routed_away);
                    Ok(left)
                }
            }
            Err(e) => Err(e),
        }
    }
}

impl EmbedProvider for CfProxyProvider {
    fn provider_id(&self) -> &str {
        "cloudflare"
    }

    fn model_id(&self) -> &str {
        self.model.model_id()
    }

    fn embed_batch(&self, chunks: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
        if chunks.is_empty() {
            return Ok(BatchOutcome {
                embedded: Vec::new(),
                rejected: Vec::new(),
                routed_away: Vec::new(),
            });
        }

        // Provider-level backstop: route away anything over the qwen3 gate,
        // and (for BGE models) anything over the BGE token gate.
        let mut routed_away: Vec<RoutedAwayChunk> = Vec::new();
        let mut to_embed: Vec<EmbedRequest> = Vec::new();
        for c in chunks {
            let est = estimate_tokens(&c.text);
            if est > CF_QWEN3_GATE {
                routed_away.push(RoutedAwayChunk {
                    chunk_id: c.chunk_id.clone(),
                    reason: format!(
                        "CF_TOO_LONG: estimated {est} tokens > {CF_QWEN3_GATE} (qwen3 gate)"
                    ),
                    suggested: "gemini|mistral|cohere (long-chunk provider)".to_string(),
                });
                continue;
            }
            if self.model != CfEmbedModel::Qwen3 && est > CF_TOKEN_GATE {
                routed_away.push(RoutedAwayChunk {
                    chunk_id: c.chunk_id.clone(),
                    reason: format!(
                        "CF_TOO_LONG: estimated {est} tokens > {CF_TOKEN_GATE} (bge gate)"
                    ),
                    suggested: "gemini|mistral|cohere (long-chunk provider)".to_string(),
                });
                continue;
            }
            to_embed.push(c.clone());
        }

        let mut embedded: Vec<EmbedResponse> = Vec::new();
        let mut rejected: Vec<ProviderRejection> = Vec::new();

        for sub in to_embed.chunks(self.batch_size) {
            let outcome = self.embed_single_batch(sub)?;
            embedded.extend(outcome.embedded);
            rejected.extend(outcome.rejected);
            routed_away.extend(outcome.routed_away);
        }

        // Preserve request order across sub-batches.
        let mut by_id: std::collections::HashMap<String, EmbedResponse> = embedded
            .into_iter()
            .map(|r| (r.chunk_id.clone(), r))
            .collect();
        let mut ordered = Vec::with_capacity(by_id.len());
        for c in chunks {
            if let Some(r) = by_id.remove(&c.chunk_id) {
                ordered.push(r);
            }
        }

        Ok(BatchOutcome {
            embedded: ordered,
            rejected,
            routed_away,
        })
    }
}

// ---------------------------------------------------------------------------
// CfProxyProviderPair: partitions by selector, merges outcomes.
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct CfProxyProviderPair {
    pub short: CfProxyProvider,
    pub long: CfProxyProvider,
}

impl CfProxyProviderPair {
    pub fn new(short: CfProxyProvider, long: CfProxyProvider) -> Self {
        Self { short, long }
    }

    pub fn recommended_max_attempts(&self) -> u32 {
        1
    }

    /// Both per-model run output paths (for the driver / loader).
    pub fn run_out_paths(&self) -> Vec<PathBuf> {
        vec![
            self.short.run_out_path.clone(),
            self.long.run_out_path.clone(),
        ]
    }
}

impl EmbedProvider for CfProxyProviderPair {
    fn provider_id(&self) -> &str {
        "cloudflare"
    }

    /// The pair serves two models; per-response `model` is authoritative.
    /// This id is descriptive only (the flow never routes on it).
    fn model_id(&self) -> &str {
        "cf-pair:m3,qwen3"
    }

    fn embed_batch(&self, chunks: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
        if chunks.is_empty() {
            return Ok(BatchOutcome {
                embedded: Vec::new(),
                rejected: Vec::new(),
                routed_away: Vec::new(),
            });
        }

        let mut short_chunks: Vec<EmbedRequest> = Vec::new();
        let mut long_chunks: Vec<EmbedRequest> = Vec::new();
        let mut routed_away: Vec<RoutedAwayChunk> = Vec::new();

        for c in chunks {
            let est = estimate_tokens(&c.text);
            if est > CF_QWEN3_GATE {
                routed_away.push(RoutedAwayChunk {
                    chunk_id: c.chunk_id.clone(),
                    reason: format!(
                        "CF_TOO_LONG: estimated {est} tokens > {CF_QWEN3_GATE} (qwen3 gate)"
                    ),
                    suggested: "gemini|mistral|cohere (long-chunk provider)".to_string(),
                });
                continue;
            }
            match select_model_for_chunk(est) {
                CfEmbedModel::BgeM3 => short_chunks.push(c.clone()),
                _ => long_chunks.push(c.clone()),
            }
        }

        let mut embedded: Vec<EmbedResponse> = Vec::new();
        let mut rejected: Vec<ProviderRejection> = Vec::new();

        if !short_chunks.is_empty() {
            let o = self.short.embed_batch(&short_chunks)?;
            embedded.extend(o.embedded);
            rejected.extend(o.rejected);
            routed_away.extend(o.routed_away);
        }
        if !long_chunks.is_empty() {
            let o = self.long.embed_batch(&long_chunks)?;
            embedded.extend(o.embedded);
            rejected.extend(o.rejected);
            routed_away.extend(o.routed_away);
        }

        // Preserve request order across both models.
        let mut by_id: std::collections::HashMap<String, EmbedResponse> = embedded
            .into_iter()
            .map(|r| (r.chunk_id.clone(), r))
            .collect();
        let mut ordered = Vec::with_capacity(by_id.len());
        for c in chunks {
            if let Some(r) = by_id.remove(&c.chunk_id) {
                ordered.push(r);
            }
        }

        Ok(BatchOutcome {
            embedded: ordered,
            rejected,
            routed_away,
        })
    }
}

// ---------------------------------------------------------------------------
// Organelles
// ---------------------------------------------------------------------------

/// The organelle marker (WO-FB6-U1). NOTE the reconciliation item (c):
/// `CfProxyProviderOrganelle` (not `CfProxyProvider`) implements
/// `Organelle` — the field-bearing provider owns the bare name.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CfProxyProviderOrganelle;

impl Organelle for CfProxyProviderOrganelle {
    fn name(&self) -> &str {
        "cf-proxy-provider"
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
        vec![TypeRef::new(Layer::Global, "CfProxyProvider")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let text = inputs
            .first()
            .and_then(|v| v.data.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string input".into()))?;
        let est = estimate_tokens(text);
        let model = select_model_for_chunk(est);
        let payload = serde_json::json!({
            "provider": "cloudflare",
            "model": model.model_id(),
            "estimated_tokens": est,
            "selected": model.slug(),
        });
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "CfProxyProvider"),
            payload,
        )])
    }
}

/// CloudflareModelTable (WO-FB6-U4): the CF differential + SMALL live
/// proof orchestrator. The actual live proof runs in the gated test
/// suite (`tests/cf_live_probe.rs`, `CF_LIVE_PROBE=1`); this organelle
/// is the registry/metadata provider for the table. Its verdicts stay
/// PENDING_LIVE_PROBE until the gated probe runs and writes its
/// evidence file — the router split is PROVEN_MOCK (selector tests on
/// stubs), which is what it says.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudflareModelTable;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CfProofReceipt {
    pub run_verdict: String,
    pub differential_verdict: String,
    pub accounting_verdict: String,
    pub router_split_verdict: String,
    pub tails_proof_verdict: String,
    pub evidence_path: String,
}

impl Organelle for CloudflareModelTable {
    fn name(&self) -> &str {
        "cloudflare-model-table"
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
        vec![TypeRef::new(Layer::Global, "CloudflareModelTable")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let _input_text = inputs
            .get(0)
            .ok_or_else(|| {
                OrganelleError::ExecutionFailed("Missing input text for CF proof trigger".into())
            })?
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("Input text must be a string".into()))?;

        let receipt = CfProofReceipt {
            run_verdict: "PENDING_LIVE_PROBE".into(),
            differential_verdict: "PENDING_LIVE_PROBE".into(),
            accounting_verdict: "PENDING_LIVE_PROBE".into(),
            router_split_verdict: "PROVEN_MOCK".into(),
            tails_proof_verdict: "PENDING_LIVE_PROBE".into(),
            evidence_path: "~/workspace/drive-archive-embed/fb-durable/evidence/cf-live-proof-2026-11-18.json"
                .into(),
        };

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "CloudflareModelTable"),
            serde_json::to_value(&receipt)
                .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?,
        )])
    }
}

/// CfDifferentialProof (WO-FB6-U5): handover delta — the CF lane joins
/// the pipeline-owned embed lane.
///
/// HONESTY FIX vs the factory: `signed`/`verified` ship FALSE. The
/// factory asserted true/true for CF-FOURTH-PROVIDER.md, a document
/// that did not exist yet. The handover step flips them when the doc is
/// written and signed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CfDifferentialProof;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Citation {
    claim: String,
    evidence: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HandoverDelta {
    doc_path: String,
    receipt_path: String,
    ledger_seqs: Vec<String>,
    citations: Vec<Citation>,
    unknowns: Vec<String>,
    not_done: Vec<String>,
    signed: bool,
    verified: bool,
}

fn build_delta() -> HandoverDelta {
    let doc_path =
        "~/workspace/drive-archive-embed/fb-durable/CF-FOURTH-PROVIDER.md".to_string();
    let receipt_path =
        "~/workspace/drive-archive-embed/fb-durable/workorders/WO-FB6.receipt.json".to_string();

    let citations = vec![
        Citation {
            claim: "CF route + models + limits (ternary)".to_string(),
            evidence: "probe JSONs under fb-durable/probes/".to_string(),
        },
        Citation {
            claim: "Plan position: 4th, last resort, FULL lane (short->m3, long->qwen3)"
                .to_string(),
            evidence: "WO-FB5 handover plan (named by addendum)".to_string(),
        },
        Citation {
            claim: "Neuron budget seed 2,000/day".to_string(),
            evidence: "record_3036 tightening rule".to_string(),
        },
        Citation {
            claim: "Token-gated model selection: estimator + margin + 8K route-away".to_string(),
            evidence: "U1-U4 receipt lines".to_string(),
        },
        Citation {
            claim: "Transport finding: reqwest/robust stack required, UA required, urllib dead"
                .to_string(),
            evidence: "probe JSONs".to_string(),
        },
        Citation {
            claim: "Registry record: key + verification result from U2, 6/6 PROVEN".to_string(),
            evidence: "registry key + U2 receipt".to_string(),
        },
        Citation {
            claim: "cf.py deploy-worker guardrail (verbatim, worker deploy.py named)".to_string(),
            evidence: "cf.py source".to_string(),
        },
        Citation {
            claim: "qwen3 allowlisted 2026-11-19T02:14Z in worker.js, probed, registered PROVEN — CLOSED"
                .to_string(),
            evidence: "probe + registry evidence refs".to_string(),
        },
        Citation {
            claim: "Wiring points WO-FB4 needs (acquire_for, embed_batch routed_away, NeuronBudget, AvailabilityLog)"
                .to_string(),
            evidence: "U1-U4 receipt lines".to_string(),
        },
    ];

    let unknowns = vec![
        "Exact probe JSON filenames not enumerated in this unit".to_string(),
        "Exact ledger seq numbers assigned at write time".to_string(),
    ];

    let not_done = vec![
        "Does NOT touch bridge fb-embed lanes (3 supervisors + 3 workers, shards 0/3/5 — parent-owned)"
            .to_string(),
        "Does NOT add a 4th provider to fb-embed (CLI stays gemini|mistral|cohere — etl-embed scope only)"
            .to_string(),
        "Does NOT deploy or modify the lucidota-ai worker".to_string(),
        "Does NOT re-register the CF registry record".to_string(),
        "Does NOT change the neuron-budget seed after the fact".to_string(),
    ];

    HandoverDelta {
        doc_path,
        receipt_path,
        ledger_seqs: vec![
            "job-start: WO-FB6 claimed".to_string(),
            "unit-complete: U1-U5 with test counts + U4 live numbers".to_string(),
            "job-completion: cargo test summary + files + commit hash".to_string(),
        ],
        citations,
        unknowns,
        not_done,
        // NOT signed/verified yet: the handover doc does not exist.
        // Flipped by the handover step when it is written + signed.
        signed: false,
        verified: false,
    }
}

impl Organelle for CfDifferentialProof {
    fn name(&self) -> &str {
        "cf-differential-proof"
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
        vec![TypeRef::new(Layer::Global, "CfDifferentialProof")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected 1 input, got {}",
                inputs.len()
            )));
        }
        let _text = inputs[0]
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        let delta = build_delta();

        // Validate: every claim must carry a citation or be marked UNKNOWN.
        for c in &delta.citations {
            if c.evidence.trim().is_empty() {
                return Err(OrganelleError::OutputInvalid(format!(
                    "claim without citation: {}",
                    c.claim
                )));
            }
        }

        let value = serde_json::to_value(&delta)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("serialize: {}", e)))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "CfDifferentialProof"),
            value,
        )])
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;

    fn write_stub(dir: &std::path::Path, body: &str) -> PathBuf {
        let path = dir.join("cf-embed-stub.sh");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(body.as_bytes()).unwrap();
        drop(f);
        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms).unwrap();
        path
    }

    fn scratch() -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "cf_provider_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn echo_stub() -> &'static str {
        r#"#!/bin/sh
IN="$1"; OUT="$2"; MODEL="$3"
DIMS=$(python3 -c "import json,sys; print(json.load(open('$MODEL'))['dims'])")
: > "$OUT"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  CID=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['chunk_id'])" "$line")
  python3 -c "
import json,sys
cid=sys.argv[1]; dims=int(sys.argv[2])
vec=[0.1]*dims
print(json.dumps({'chunk_id':cid,'embedding':vec,'usage':None}))
" "$CID" "$DIMS" >> "$OUT"
done < "$IN"
exit 0
"#
    }

    fn make_provider(dir: &std::path::Path, model: CfEmbedModel, stub: &str) -> CfProxyProvider {
        let bin = write_stub(dir, stub);
        CfProxyProvider::new(model, 32, dir.to_path_buf(), bin).unwrap()
    }

    fn chunks(ids: &[&str]) -> Vec<EmbedRequest> {
        ids.iter()
            .map(|id| EmbedRequest {
                chunk_id: id.to_string(),
                text: "hello".to_string(),
            })
            .collect()
    }

    #[test]
    fn classify_stderr_scrubs_seeded_secrets() {
        let sk = "sk-proj-abcDEF1234567890ABCDEF1234567890abcdef1234567890";
        let stderr = format!("HTTP 400: upstream echoed {sk}");
        let err = CfProxyProvider::classify_stderr(&stderr, Some(1));
        let shown = err.to_string();
        assert!(!shown.contains(sk), "secret survived in {shown:?}");
        assert!(shown.contains(etl_scrub::REDACTED), "no redaction: {shown:?}");
        // The 400 classification (load-bearing for bisection) still fires.
        assert!(shown.contains("HTTP 400 rejected"), "classification lost: {shown:?}");
    }

    #[test]
    fn membrane_smoke() {
        let o = CfProxyProviderOrganelle;
        let _ = (o.name(), o.layer(), o.mutation_class());
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        let t = CloudflareModelTable;
        assert_eq!(t.name(), "cloudflare-model-table");
        let d = CfDifferentialProof;
        assert_eq!(d.name(), "cf-differential-proof");
    }

    #[test]
    fn execute_returns_selected_model() {
        let o = CfProxyProviderOrganelle;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!("hello world"),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "CfProxyProvider");
        assert_eq!(out[0].data["selected"], "m3");
    }

    #[test]
    fn allowlist_accepts_all_five() {
        let dir = scratch();
        for m in [
            CfEmbedModel::BgeM3,
            CfEmbedModel::BgeBase,
            CfEmbedModel::BgeSmall,
            CfEmbedModel::BgeLarge,
            CfEmbedModel::Qwen3,
        ] {
            let p = CfProxyProvider::new(m, 32, dir.clone(), PathBuf::from("/bin/true"));
            assert!(p.is_ok(), "model {m:?} should be allowlisted");
        }
    }

    #[test]
    fn selector_short_to_m3_long_to_qwen3() {
        assert_eq!(select_model_for_chunk(10), CfEmbedModel::BgeM3);
        assert_eq!(select_model_for_chunk(CF_TOKEN_GATE), CfEmbedModel::BgeM3);
        assert_eq!(select_model_for_chunk(CF_TOKEN_GATE + 1), CfEmbedModel::Qwen3);
    }

    #[test]
    fn route_cf_chunk_three_way_margined() {
        // Margined gates: 448 / 7168 (U2's raw 512/8192 are dropped).
        assert_eq!(route_cf_chunk(448), CfRoute::M3);
        assert_eq!(route_cf_chunk(449), CfRoute::Qwen3);
        assert_eq!(route_cf_chunk(512), CfRoute::Qwen3, "512 is over the margined m3 gate");
        assert_eq!(route_cf_chunk(7168), CfRoute::Qwen3);
        assert_eq!(route_cf_chunk(7169), CfRoute::AwayFromCf);
        assert_eq!(route_cf_chunk(8192), CfRoute::AwayFromCf, "8192 is over the margined qwen3 gate");
    }

    #[test]
    fn estimator_and_gates() {
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens("abcdefgh"), 2);
        let boundary = "a".repeat(CF_TOKEN_GATE * 4);
        assert_eq!(estimate_tokens(&boundary), CF_TOKEN_GATE);
        let over = "a".repeat((CF_TOKEN_GATE + 1) * 4);
        assert_eq!(estimate_tokens(&over), CF_TOKEN_GATE + 1);
    }

    #[test]
    fn neuron_rates_corrected() {
        // qwen3 measured 1074.6; m3 assumed 1075; others unmeasured (0.0).
        assert!((CfEmbedModel::Qwen3.neurons_per_m_tokens() - 1074.6).abs() < 1e-9);
        assert!((CfEmbedModel::BgeM3.neurons_per_m_tokens() - 1075.0).abs() < 1e-9);
        assert_eq!(CfEmbedModel::BgeBase.neurons_per_m_tokens(), 0.0);
        assert_eq!(CfEmbedModel::BgeSmall.neurons_per_m_tokens(), 0.0);
        assert_eq!(CfEmbedModel::BgeLarge.neurons_per_m_tokens(), 0.0);
        assert!(CfEmbedModel::Qwen3.reports_neurons());
        assert!(!CfEmbedModel::BgeM3.reports_usage());
        assert!(CfEmbedModel::BgeBase.reports_usage());
        assert!(!CfEmbedModel::BgeBase.reports_neurons());
    }

    #[test]
    fn empty_batch_noop() {
        let dir = scratch();
        let p = make_provider(&dir, CfEmbedModel::BgeM3, echo_stub());
        let out = p.embed_batch(&[]).unwrap();
        assert!(out.embedded.is_empty());
        assert!(out.rejected.is_empty());
        assert!(out.routed_away.is_empty());
    }

    #[test]
    fn stub_round_trip() {
        let dir = scratch();
        let p = make_provider(&dir, CfEmbedModel::BgeM3, echo_stub());
        let out = p.embed_batch(&chunks(&["a", "b"])).unwrap();
        assert_eq!(out.embedded.len(), 2);
        assert_eq!(out.embedded[0].chunk_id, "a");
        assert_eq!(out.embedded[1].chunk_id, "b");
        assert_eq!(out.embedded[0].dimensions, 1024);
        // Run output accumulated.
        let run_out = std::fs::read_to_string(p.run_out_path()).unwrap();
        assert_eq!(run_out.lines().count(), 2);
    }

    #[test]
    fn batch_over_100_splits() {
        let dir = scratch();
        let p = make_provider(&dir, CfEmbedModel::BgeM3, echo_stub());
        let cs: Vec<EmbedRequest> = (0..150)
            .map(|i| EmbedRequest {
                chunk_id: format!("c{i}"),
                text: "x".into(),
            })
            .collect();
        let out = p.embed_batch(&cs).unwrap();
        assert_eq!(out.embedded.len(), 150);
        for (i, r) in out.embedded.iter().enumerate() {
            assert_eq!(r.chunk_id, format!("c{i}"));
        }
    }

    #[test]
    fn too_long_routed_away_no_call() {
        let dir = scratch();
        let p = make_provider(&dir, CfEmbedModel::Qwen3, echo_stub());
        let long_text = "a".repeat((CF_QWEN3_GATE + 1) * 4);
        let out = p
            .embed_batch(&[EmbedRequest {
                chunk_id: "long".into(),
                text: long_text,
            }])
            .unwrap();
        assert!(out.embedded.is_empty());
        assert_eq!(out.routed_away.len(), 1);
        assert!(out.routed_away[0].reason.starts_with("CF_TOO_LONG"));
        assert_eq!(out.routed_away[0].chunk_id, "long");
    }

    #[test]
    fn m3_backstop_routes_long_chunk() {
        let dir = scratch();
        let p = make_provider(&dir, CfEmbedModel::BgeM3, echo_stub());
        let long_text = "a".repeat((CF_TOKEN_GATE + 1) * 4);
        let out = p
            .embed_batch(&[EmbedRequest {
                chunk_id: "long".into(),
                text: long_text,
            }])
            .unwrap();
        assert!(out.embedded.is_empty());
        assert_eq!(out.routed_away.len(), 1);
        assert!(out.routed_away[0].reason.starts_with("CF_TOO_LONG"));
    }

    #[test]
    fn pair_partitions_by_selector() {
        let dir = scratch();
        let short = make_provider(&dir, CfEmbedModel::BgeM3, echo_stub());
        let long = make_provider(&dir, CfEmbedModel::Qwen3, echo_stub());
        let pair = CfProxyProviderPair::new(short, long);
        let cs = vec![
            EmbedRequest { chunk_id: "s".into(), text: "short".into() },
            EmbedRequest {
                chunk_id: "l".into(),
                text: "a".repeat((CF_TOKEN_GATE + 1) * 4),
            },
        ];
        let out = pair.embed_batch(&cs).unwrap();
        assert_eq!(out.embedded.len(), 2);
        assert_eq!(out.embedded[0].chunk_id, "s");
        assert_eq!(out.embedded[1].chunk_id, "l");
        // Each model's run file got exactly its own chunk.
        let m3_out = std::fs::read_to_string(dir.join("cf_run_m3.jsonl")).unwrap();
        assert_eq!(m3_out.lines().count(), 1);
        assert!(m3_out.contains("\"s\""));
        let q_out = std::fs::read_to_string(dir.join("cf_run_qwen3.jsonl")).unwrap();
        assert_eq!(q_out.lines().count(), 1);
        assert!(q_out.contains("\"l\""));
    }

    #[test]
    fn auth_401_permanent_once() {
        let dir = scratch();
        let stub = r#"#!/bin/sh
echo "401 unauthorized" >&2
exit 1
"#;
        let p = make_provider(&dir, CfEmbedModel::BgeM3, stub);
        let err = p.embed_batch(&chunks(&["a"])).unwrap_err();
        match err {
            ProviderError::Permanent { detail } => assert!(detail.contains("401"), "{detail}"),
            other => panic!("expected Permanent, got {other:?}"),
        }
    }

    #[test]
    fn error_3036_quota_exhausted() {
        let dir = scratch();
        let stub = r#"#!/bin/sh
echo "error 3036: neuron budget exhausted" >&2
exit 1
"#;
        let p = make_provider(&dir, CfEmbedModel::Qwen3, stub);
        let err = p.embed_batch(&chunks(&["a"])).unwrap_err();
        match err {
            ProviderError::QuotaExhausted { detail, provider, .. } => {
                assert!(detail.contains("3036"));
                assert_eq!(provider, "cloudflare");
            }
            other => panic!("expected QuotaExhausted, got {other:?}"),
        }
    }

    #[test]
    fn http_400_bisection_isolates_bad_single() {
        let dir = scratch();
        let stub = r#"#!/bin/sh
IN="$1"; OUT="$2"; MODEL="$3"
DIMS=$(python3 -c "import json,sys; print(json.load(open('$MODEL'))['dims'])")
: > "$OUT"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  CID=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['chunk_id'])" "$line")
  if [ "$CID" = "bad" ]; then
    echo "400 bad request: content rejected" >&2
    exit 1
  fi
  python3 -c "
import json,sys
cid=sys.argv[1]; dims=int(sys.argv[2])
print(json.dumps({'chunk_id':cid,'embedding':[0.1]*dims,'usage':None}))
" "$CID" "$DIMS" >> "$OUT"
done < "$IN"
exit 0
"#;
        let p = make_provider(&dir, CfEmbedModel::BgeM3, stub);
        let out = p.embed_batch(&chunks(&["good1", "bad", "good2"])).unwrap();
        assert_eq!(out.embedded.len(), 2);
        assert_eq!(out.rejected.len(), 1);
        assert_eq!(out.rejected[0].chunk_id, "bad");
        assert!(out.rejected[0].reason.starts_with("HTTP 400"));
    }

    #[test]
    fn dims_mismatch_permanent() {
        let dir = scratch();
        let stub = r#"#!/bin/sh
IN="$1"; OUT="$2"; MODEL="$3"
: > "$OUT"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  CID=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['chunk_id'])" "$line")
  python3 -c "
import json,sys
cid=sys.argv[1]
print(json.dumps({'chunk_id':cid,'embedding':[0.1]*7,'usage':None}))
" "$CID" >> "$OUT"
done < "$IN"
exit 0
"#;
        let p = make_provider(&dir, CfEmbedModel::BgeM3, stub);
        let err = p.embed_batch(&chunks(&["a"])).unwrap_err();
        match err {
            ProviderError::Permanent { detail } => assert!(detail.contains("dims mismatch"), "{detail}"),
            other => panic!("expected Permanent, got {other:?}"),
        }
    }

    #[test]
    fn non_numeric_component_permanent_not_zeroed() {
        // Integration fix: U1 silently zeroed non-numeric components.
        let dir = scratch();
        let stub = r#"#!/bin/sh
IN="$1"; OUT="$2"; MODEL="$3"
: > "$OUT"
python3 -c "
import json
vec=[0.1]*1023 + ['not-a-number']
print(json.dumps({'chunk_id':'a','embedding':vec,'usage':None}))
" >> "$OUT"
exit 0
"#;
        let p = make_provider(&dir, CfEmbedModel::BgeM3, stub);
        let err = p.embed_batch(&chunks(&["a"])).unwrap_err();
        match err {
            ProviderError::Permanent { detail } => assert!(detail.contains("not a number"), "{detail}"),
            other => panic!("expected Permanent, got {other:?}"),
        }
    }

    #[test]
    fn set_equality_violation_permanent() {
        let dir = scratch();
        let stub = r#"#!/bin/sh
IN="$1"; OUT="$2"; MODEL="$3"
: > "$OUT"
python3 -c "
import json
print(json.dumps({'chunk_id':'ghost','embedding':[0.1]*1024,'usage':None}))
" >> "$OUT"
exit 0
"#;
        let p = make_provider(&dir, CfEmbedModel::BgeM3, stub);
        let err = p.embed_batch(&chunks(&["a"])).unwrap_err();
        match err {
            ProviderError::Permanent { detail } => assert!(detail.contains("set-equality"), "{detail}"),
            other => panic!("expected Permanent, got {other:?}"),
        }
    }

    #[test]
    fn from_env_fails_without_bin() {
        std::env::remove_var("CF_PROXY_EMBED_BIN");
        let dir = scratch();
        let r = CfProxyProvider::from_env(CfEmbedModel::BgeM3, 32, dir);
        assert!(r.is_err());
    }

    #[test]
    fn m3_usage_null_parses() {
        let dir = scratch();
        let p = make_provider(&dir, CfEmbedModel::BgeM3, echo_stub());
        let out = p.embed_batch(&chunks(&["a"])).unwrap();
        assert_eq!(out.embedded.len(), 1);
        assert!(out.embedded[0].neurons.is_none());
        assert!(out.embedded[0].prompt_tokens.is_none());
    }

    #[test]
    fn qwen3_neurons_captured() {
        let dir = scratch();
        let stub = r#"#!/bin/sh
IN="$1"; OUT="$2"; MODEL="$3"
DIMS=$(python3 -c "import json,sys; print(json.load(open('$MODEL'))['dims'])")
: > "$OUT"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  CID=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['chunk_id'])" "$line")
  python3 -c "
import json,sys
cid=sys.argv[1]; dims=int(sys.argv[2])
print(json.dumps({'chunk_id':cid,'embedding':[0.1]*dims,'usage':{'prompt_tokens':21,'neurons':0.022566345243729295}}))
" "$CID" "$DIMS" >> "$OUT"
done < "$IN"
exit 0
"#;
        let p = make_provider(&dir, CfEmbedModel::Qwen3, stub);
        let out = p.embed_batch(&chunks(&["a"])).unwrap();
        assert_eq!(out.embedded.len(), 1);
        assert_eq!(out.embedded[0].prompt_tokens, Some(21));
        let n = out.embedded[0].neurons.unwrap();
        assert!((n - 0.022566345243729295).abs() < 1e-12);
    }

    #[test]
    fn recommended_max_attempts_is_one() {
        let dir = scratch();
        let p = make_provider(&dir, CfEmbedModel::BgeM3, echo_stub());
        assert_eq!(p.recommended_max_attempts(), 1);
    }

    #[test]
    fn model_table_receipt_pending_live_probe() {
        let o = CloudflareModelTable;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!("trigger proof"),
        );
        let out = o.execute(&[input]).unwrap();
        let receipt: CfProofReceipt = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(receipt.run_verdict, "PENDING_LIVE_PROBE");
        assert_eq!(receipt.router_split_verdict, "PROVEN_MOCK");
        assert!(o.execute(&[]).is_err());
    }

    #[test]
    fn differential_proof_unsigned_until_handover() {
        // Integration honesty fix: the factory claimed signed+verified
        // for a doc that did not exist. Until the handover step writes
        // and signs CF-FOURTH-PROVIDER.md, both are false.
        let o = CfDifferentialProof;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!("go"),
        );
        let out = o.execute(&[input]).unwrap();
        let delta: HandoverDelta = serde_json::from_value(out[0].data.clone()).unwrap();
        assert!(delta.doc_path.contains("CF-FOURTH-PROVIDER.md"));
        assert!(!delta.citations.is_empty());
        assert!(!delta.not_done.is_empty());
        assert!(!delta.signed, "handover doc not written yet");
        assert!(!delta.verified, "handover doc not written yet");
        for c in &delta.citations {
            assert!(!c.evidence.trim().is_empty());
        }
        assert!(o.execute(&[]).is_err());
    }
}
