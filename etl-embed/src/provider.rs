//! The embed provider abstraction: the REAL provider boundary for the
//! embed stage.
//!
//! The phase-9 u1 unit (`EmbeddingProviderAbstraction`, WO-100) defines
//! a provider trait, but its `execute()` runs a `DeterministicProvider`
//! that derives vectors from sha256 — a test double, not a production
//! provider. The stage therefore does NOT call u1's `execute()` in the
//! production flow (see `adapters`); the provider boundary lives here,
//! as an injectable trait:
//!
//! * `EmbedProvider` — the trait. `embed_batch` embeds one batch.
//! * `FakeProvider` — wraps u1's `DeterministicProvider` (genuine reuse
//!   of the unit's test double) with caller-chosen dimensions. Tests
//!   only; its vectors are deterministic fakes, never production data.
//! * `NvEmbedProvider` — composes the `nv-embed` Rust binary
//!   (`~/workspace/ingest-etl/nv-embed/`, a binary-only crate) as a
//!   subprocess: writes `<run>/embed-in.jsonl`, runs
//!   `nv-embed <in> <out> <model.json> <model> <batch> <input_type>`,
//!   parses `<out>.jsonl` + `<out>.rejected.jsonl`. The binary is never
//!   rewritten here; the mapping doc's "no Python subprocess" rule is
//!   honored — the subprocess is the Rust client, not Python.
//! * Test doubles in `#[cfg(test)]` (`FailingProvider`, `PoisonedProvider`,
//!   `FlakyProvider`) drive the outage / 422 / quarantine paths.
//!
//! ## Outage behavior (2026-11-18: NVIDIA endpoint HTTP 503/504)
//!
//! Provider errors are VALUES, never panics. `ProviderError::Retryable`
//! (5xx, transport failure, nonzero binary exit after the binary's own
//! retries) is recorded per chunk as failed-retryable and the run
//! completes with a sealed receipt — the flow never crashes on an
//! outage. `ProviderError::Permanent` (HTTP 422 content rejection, surfaced
//! by nv-embed as `<out>.rejected.jsonl` rows) is recorded per chunk as
//! rejected and never resubmitted. No test in this crate calls the live
//! endpoint: `NvEmbedProvider` is tested against stub scripts that mimic
//! its CLI.
//!
//! ## Retry budgets (WO-103 / WO-120)
//!
//! The flow retries a `Retryable` batch up to `max_attempts` with
//! `backoff_for` (WO-120's math: base × 2^(attempt-1), capped).
//! `NvEmbedProvider` already retries internally (6 attempts with
//! backoff in the binary), so its recommended stage-level budget is 1
//! attempt — the retry budget lives in ONE place per provider, never
//! multiplied across layers.

use etl_bounded_io::{read_file_to_string_capped, DEFAULT_MAX_PROVIDER_BYTES};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use thiserror::Error;

/// One chunk to embed: its id and text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbedRequest {
    pub chunk_id: String,
    pub text: String,
}

/// One embedded chunk: the provider's vector + the model that served it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbedResponse {
    pub chunk_id: String,
    pub vector: Vec<f32>,
    pub dimensions: usize,
    /// Model id as returned by the provider (may differ from the
    /// requested model when the provider resolves an alias).
    pub model: String,
    /// Usage passthrough (WO-FB6-U1): prompt tokens and neurons as
    /// reported by the provider, when the provider reports them.
    /// Cloudflare qwen3 reports both; m3 reports neither (usage null);
    /// base/small/large report prompt_tokens without neurons. `None`
    /// means "not reported", never "zero".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neurons: Option<f64>,
}

/// One chunk the provider permanently refused (HTTP 422 content
/// safety). Never resubmitted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderRejection {
    pub chunk_id: String,
    pub reason: String,
}

/// One chunk the provider routed AWAY without embedding (WO-FB6-U1):
/// the chunk exceeds this provider's window (CF: estimated tokens over
/// the qwen3 gate, or over the BGE gate for a BGE model). `suggested`
/// names where the chunk should go instead. The flow records routed-away
/// chunks as failed (attempts 0, verbatim reason) so the driver can
/// re-route them; they are never silently dropped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutedAwayChunk {
    pub chunk_id: String,
    pub reason: String,
    pub suggested: String,
}

/// The outcome of one provider batch call: embedded chunks plus
/// permanent rejections. A batch-level transient failure is an `Err`,
/// not a partial outcome — the binary either embeds a batch (bisecting
/// out 422s) or fails it whole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchOutcome {
    pub embedded: Vec<EmbedResponse>,
    pub rejected: Vec<ProviderRejection>,
    /// Chunks routed away without embedding (CF gates). Empty for
    /// providers without routing. `serde(default)` so old outcomes
    /// without the field still parse.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub routed_away: Vec<RoutedAwayChunk>,
}

/// Provider failure classes. Retryable failures are recorded and the
/// run continues; permanent failures are recorded per chunk and never
/// retried. A malformed provider response is a hard error at the flow
/// layer (`EmbedError::Provider`), not a per-chunk failure — it means
/// the provider client is broken, not the input.
///
/// `QuotaExhausted` (WO-FB1-U4, G3) is the third class: a plan/rate cap
/// hit (Mistral/Cohere 429 is fatal in fb-embed — retrying INTO a cap
/// burns quota). The flow NEVER retries it: it stops the run, records
/// the remaining chunks as failed-with-reason, and still seals the
/// receipt. It is neither `Retryable` (retried — wrong for a cap) nor
/// `Permanent` (aborts with NO sealed receipt — wrong, the run's
/// completed work must seal).
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum ProviderError {
    /// `status` is the HTTP status when known (503/504 during the
    /// outage). It is a struct field, not part of the Display text —
    /// the flow formats it explicitly ("HTTP 503: ...").
    #[error("retryable provider failure: {detail} Fix: re-run the embed run to retry the failed batch; if the provider stays down, switch to another provider (fb-embed <gemini|mistral|cohere>, nv-embed, or cf-embed)")]
    Retryable {
        /// HTTP status when known (503/504 during the outage).
        status: Option<u16>,
        detail: String,
    },
    #[error("permanent provider failure: {detail} Fix: check the provider setup (FB_EMBED_BIN / NV_EMBED_BIN / CF_EMBED_BIN path, model name, provider binary) and re-run the embed run")]
    Permanent { detail: String },
    /// Plan/rate quota exhausted — stop the run, do not retry.
    /// `provider` names which quota died (for the receipt/flow).
    #[error("quota exhausted for {provider}: {detail} Fix: wait for the quota window to reset, or switch to another provider (fb-embed <gemini|mistral|cohere>, nv-embed, or cf-embed) and re-run the remaining chunks")]
    QuotaExhausted {
        status: Option<u16>,
        detail: String,
        provider: String,
    },
    /// A provider output file (or subprocess stream) exceeded the
    /// bounded-read cap (C2 / R6 W6). Never retried: the same
    /// provider returns the same oversized output. `what` names the
    /// thing read; `limit` is the cap in bytes.
    #[error("{what} exceeds the {limit}-byte bounded-read limit Fix: raise the cap with NV_EMBED_MAX_RESPONSE_BYTES, FB_EMBED_MAX_RESPONSE_BYTES, or CF_EMBED_MAX_RESPONSE_BYTES (default 67108864), or shrink the batch with --batch N")]
    ResponseTooLarge { what: String, limit: u64 },
}

impl ProviderError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            ProviderError::Retryable { .. } => "re-run the embed run to retry the failed batch; if the provider stays down, switch to another provider (fb-embed <gemini|mistral|cohere>, nv-embed, or cf-embed)",
            ProviderError::Permanent { .. } => "check the provider setup (FB_EMBED_BIN / NV_EMBED_BIN / CF_EMBED_BIN path, model name, provider binary) and re-run the embed run",
            ProviderError::QuotaExhausted { .. } => "wait for the quota window to reset, or switch to another provider (fb-embed <gemini|mistral|cohere>, nv-embed, or cf-embed) and re-run the remaining chunks",
            ProviderError::ResponseTooLarge { .. } => "raise the cap with NV_EMBED_MAX_RESPONSE_BYTES, FB_EMBED_MAX_RESPONSE_BYTES, or CF_EMBED_MAX_RESPONSE_BYTES (default 67108864), or shrink the batch with --batch N",
        })
    }
}

impl From<etl_bounded_io::BoundedReadError> for ProviderError {
    fn from(e: etl_bounded_io::BoundedReadError) -> Self {
        match e {
            etl_bounded_io::BoundedReadError::TooLarge { what, limit } => {
                ProviderError::ResponseTooLarge { what, limit }
            }
            // A plain I/O or UTF-8 failure reading provider output is
            // a broken provider client, not a transient failure.
            other => ProviderError::Permanent {
                detail: format!("bounded read failed: {other}"),
            },
        }
    }
}

impl ProviderError {
    fn retryable(detail: impl Into<String>) -> Self {
        ProviderError::Retryable { status: None, detail: detail.into() }
    }
}

/// The injectable provider trait. `Send + Sync` so a future
/// multi-threaded flow can share one provider; the current flow is
/// single-threaded.
pub trait EmbedProvider: Send + Sync {
    /// Human-readable provider identity for receipts
    /// (e.g. "nvidia" / "fake-test").
    fn provider_id(&self) -> &str;
    /// The model this provider serves (as requested, not as returned).
    fn model_id(&self) -> &str;
    /// Embed one batch. `Ok` carries embedded chunks + 422 rejections;
    /// `Err(Retryable)` means the whole batch failed transiently;
    /// `Err(Permanent)` means the call itself is invalid (bad config).
    fn embed_batch(&self, items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError>;
}

/// WO-120 backoff math, mirrored (phase-11 u1 `backoff_for`): attempt 0
/// → 0; otherwise `base_ms × 2^(attempt-1)`, capped at `cap_ms`.
/// `attempt` is 1-based (the attempt that just failed).
pub fn backoff_for(attempt: u32, base_ms: u64, cap_ms: u64) -> u64 {
    if attempt == 0 {
        return 0;
    }
    let shift = attempt.saturating_sub(1).min(32);
    base_ms.saturating_mul(1u64 << shift).min(cap_ms)
}

// ---------------------------------------------------------------------------
// FakeProvider: u1's DeterministicProvider, wrapped (tests only)
// ---------------------------------------------------------------------------

/// Deterministic fake provider for tests: wraps phase-9 u1's
/// `DeterministicProvider` (sha256-expansion vectors) with
/// caller-chosen dimensions. Vectors are fakes — this provider must
/// never back a production run (its `provider_id` says so).
pub struct FakeProvider {
    provider: assembly::u1::DeterministicProvider,
    dimensions: usize,
}

impl FakeProvider {
    pub fn new(dimensions: usize) -> Self {
        let config = assembly::u1::EmbeddingConfig {
            model: "fake-test-model".to_string(),
            dimensions,
            input_type: "passage".to_string(),
        };
        FakeProvider {
            provider: assembly::u1::DeterministicProvider::new(config),
            dimensions,
        }
    }
}

impl EmbedProvider for FakeProvider {
    fn provider_id(&self) -> &str {
        "fake-test"
    }

    fn model_id(&self) -> &str {
        "fake-test-model"
    }

    fn embed_batch(&self, items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
        use assembly::u1::EmbeddingProvider as UnitProvider;
        let mut embedded = Vec::with_capacity(items.len());
        for item in items {
            let req = assembly::u1::EmbeddingRequest {
                model: "fake-test-model".to_string(),
                input_type: "passage".to_string(),
                dimensions: self.dimensions,
                text: item.text.clone(),
                chunk_id: item.chunk_id.clone(),
            };
            let resp = self.provider.embed(&req).map_err(|e| ProviderError::Permanent {
                detail: format!("fake provider failed: {e}"),
            })?;
            embedded.push(EmbedResponse {
                chunk_id: item.chunk_id.clone(),
                vector: resp.vector,
                dimensions: resp.dimensions,
                model: "fake-test-model".to_string(),
                prompt_tokens: None,
                neurons: None,
            });
        }
        Ok(BatchOutcome { embedded, rejected: vec![], routed_away: vec![] })
    }
}

// ---------------------------------------------------------------------------
// NvEmbedProvider: the nv-embed Rust binary as a subprocess
// ---------------------------------------------------------------------------

/// The production provider: shells out to the compiled `nv-embed`
/// binary (never rewritten here). Each `embed_batch` call writes one
/// input file, runs the binary once, and parses its outputs.
///
/// The binary's own contract (see `nv-embed/src/main.rs`):
/// * exit 0 → `<out>.jsonl` holds one `{"chunk_id","embedding","model"}`
///   line per embedded chunk; `<out>.rejected.jsonl` holds 422 rows.
/// * exit nonzero → NO output file (fail-closed); the `.tmp` checkpoint
///   keeps completed batches for a later resume. The stage treats this
///   as `Retryable` — the binary already retried 6× internally, so the
///   stage must NOT multiply retries on top (recommended stage-level
///   `max_attempts` = 1; see `recommended_max_attempts`).
/// * Empty/whitespace-only texts are sent as `" "` by the binary.
/// * `NV_EMBED_WORKERS` env controls the binary's worker count
///   (default 6); the stage passes its environment through unchanged.
pub struct NvEmbedProvider {
    binary: PathBuf,
    model: String,
    batch_size: usize,
    input_type: String,
    /// Scratch dir for per-call in/out files. Must exist; files are
    /// named per call (`embed-<n>-in.jsonl`, ...) so concurrent calls
    /// never collide (the flow is single-threaded, but the naming is
    /// collision-proof regardless).
    scratch_dir: PathBuf,
    call_seq: std::sync::atomic::AtomicU64,
    /// Max bytes for any single provider-output read (C2). Default
    /// 64 MiB; override with [`NvEmbedProvider::with_max_provider_bytes`].
    max_provider_bytes: u64,
}

impl NvEmbedProvider {
    /// `binary` is the path to the compiled `nv-embed` binary
    /// (e.g. `~/workspace/ingest-etl/target/debug/nv-embed`).
    /// `model` is passed verbatim to the binary (`auto` probes
    /// `/v1/models`; an explicit model id skips the probe).
    pub fn new(
        binary: PathBuf,
        scratch_dir: PathBuf,
        model: &str,
        batch_size: usize,
        input_type: &str,
    ) -> Self {
        NvEmbedProvider {
            binary,
            model: model.to_string(),
            batch_size,
            input_type: input_type.to_string(),
            scratch_dir,
            call_seq: std::sync::atomic::AtomicU64::new(0),
            max_provider_bytes: DEFAULT_MAX_PROVIDER_BYTES,
        }
    }

    /// Override the bounded-read cap for provider output files
    /// (default 64 MiB). Primarily for tests; production keeps the
    /// default.
    pub fn with_max_provider_bytes(mut self, limit: u64) -> Self {
        self.max_provider_bytes = limit;
        self
    }

    /// Build from the environment: `NV_EMBED_BIN` must name the binary.
    /// There is no implicit default path — a missing binary is a
    /// configuration error, never a silent fallback to fake vectors.
    pub fn from_env(
        scratch_dir: PathBuf,
        model: &str,
        batch_size: usize,
        input_type: &str,
    ) -> Result<Self, String> {
        let bin = std::env::var("NV_EMBED_BIN")
            .map_err(|_| "NV_EMBED_BIN is not set; refusing to guess the nv-embed binary path".to_string())?;
        Ok(Self::new(PathBuf::from(bin), scratch_dir, model, batch_size, input_type))
    }

    /// Recommended stage-level retry budget for this provider: 1. The
    /// binary retries internally (6 attempts, exponential backoff); a
    /// stage-level retry would multiply attempts, not add resilience.
    pub fn recommended_max_attempts(&self) -> u32 {
        1
    }
}

impl EmbedProvider for NvEmbedProvider {
    fn provider_id(&self) -> &str {
        "nvidia"
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn embed_batch(&self, items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
        if items.is_empty() {
            return Ok(BatchOutcome { embedded: vec![], rejected: vec![], routed_away: vec![] });
        }
        let seq = self.call_seq.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let tag = format!("embed-{seq}");
        let in_path = self.scratch_dir.join(format!("{tag}-in.jsonl"));
        let out_path = self.scratch_dir.join(format!("{tag}-out.jsonl"));
        let model_path = self.scratch_dir.join(format!("{tag}-model.json"));
        let rejects_path = format!("{}.rejected.jsonl", out_path.display());

        // Input file: one {"chunk_id","text"} line per item.
        let mut input_text = String::new();
        for item in items {
            input_text.push_str(
                &serde_json::to_string(&serde_json::json!({
                    "chunk_id": item.chunk_id,
                    "text": item.text,
                }))
                .map_err(|e| ProviderError::Permanent {
                    detail: format!("input serialization failed: {e}"),
                })?,
            );
            input_text.push('\n');
        }
        std::fs::write(&in_path, &input_text).map_err(|e| ProviderError::Permanent {
            detail: format!("cannot write {}: {e}", in_path.display()),
        })?;

        let status = Command::new(&self.binary)
            .arg(&in_path)
            .arg(&out_path)
            .arg(&model_path)
            .arg(&self.model)
            .arg(self.batch_size.to_string())
            .arg(&self.input_type)
            .status()
            .map_err(|e| ProviderError::retryable(format!("cannot spawn nv-embed: {e}")))?;
        if !status.success() {
            return Err(ProviderError::retryable(format!(
                "nv-embed exited {} (outage or transport failure after the binary's own retries); no output file",
                status
            )));
        }

        // Output file: one line per embedded chunk. Bounded (C2):
        // the binary's output is provider data; a malfunctioning
        // binary must not OOM the stage.
        let out_text = read_file_to_string_capped(&out_path, self.max_provider_bytes)?;
        let mut embedded = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for line in out_text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let v: serde_json::Value =
                serde_json::from_str(line).map_err(|e| ProviderError::Permanent {
                    detail: format!("nv-embed output line is not JSON: {e}"),
                })?;
            let chunk_id = v
                .get("chunk_id")
                .and_then(|c| c.as_str())
                .ok_or_else(|| ProviderError::Permanent {
                    detail: "nv-embed output line has no chunk_id".to_string(),
                })?
                .to_string();
            let vector: Vec<f32> =
                serde_json::from_value(v.get("embedding").cloned().unwrap_or_default())
                    .map_err(|e| ProviderError::Permanent {
                        detail: format!("chunk {chunk_id}: bad embedding vector: {e}"),
                    })?;
            let model = v
                .get("model")
                .and_then(|m| m.as_str())
                .unwrap_or(&self.model)
                .to_string();
            let dimensions = vector.len();
            seen.insert(chunk_id.clone());
            embedded.push(EmbedResponse { chunk_id, vector, dimensions, model, prompt_tokens: None, neurons: None });
        }

        // Rejects file: 422 rows (may not exist when nothing rejected).
        // Bounded (C2) like the output file; a missing file still
        // means "no rejections", but an oversized one fails loudly.
        let mut rejected = Vec::new();
        match read_file_to_string_capped(Path::new(&rejects_path), self.max_provider_bytes) {
            Ok(rej_text) => {
                for line in rej_text.lines() {
                    let line = line.trim();
                    if line.is_empty() {
                        continue;
                    }
                    let v: serde_json::Value =
                        serde_json::from_str(line).map_err(|e| ProviderError::Permanent {
                            detail: format!("nv-embed rejects line is not JSON: {e}"),
                        })?;
                    let chunk_id = v
                        .get("chunk_id")
                        .and_then(|c| c.as_str())
                        .unwrap_or("")
                        .to_string();
                    let reason = v
                        .get("reason")
                        .and_then(|r| r.as_str())
                        .unwrap_or("HTTP 422 content safety screening")
                        .to_string();
                    seen.insert(chunk_id.clone());
                    rejected.push(ProviderRejection { chunk_id, reason });
                }
            }
            Err(e) if e.is_too_large() => return Err(e.into()),
            // A missing (or otherwise unreadable) rejects file still
            // means "no rejections" — only an oversized one is fatal.
            Err(_) => {}
        }

        // Set-equality check: every requested chunk must be embedded or
        // rejected, and no unrequested chunk may appear. A mismatch is a
        // broken provider client, not a per-chunk failure.
        let requested: HashSet<&str> = items.iter().map(|i| i.chunk_id.as_str()).collect();
        let unexpected: Vec<&String> =
            seen.iter().filter(|s| !requested.contains(s.as_str())).collect();
        if !unexpected.is_empty() {
            return Err(ProviderError::Permanent {
                detail: format!("nv-embed returned unrequested chunk(s): {unexpected:?}"),
            });
        }
        let missing: Vec<&str> =
            requested.iter().filter(|c| !seen.contains(**c)).copied().collect();
        if !missing.is_empty() {
            return Err(ProviderError::Permanent {
                detail: format!("nv-embed returned no result for chunk(s): {missing:?}"),
            });
        }

        // Preserve request order in the embedded list (downstream
        // receipt hashing is order-sensitive).
        let order: HashMap<&str, usize> =
            items.iter().enumerate().map(|(i, it)| (it.chunk_id.as_str(), i)).collect();
        embedded.sort_by_key(|e| order[e.chunk_id.as_str()]);

        Ok(BatchOutcome { embedded, rejected, routed_away: vec![] })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("etl_embed_prov_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Write a stub "nv-embed" script (python3) that mimics the binary's
    /// CLI: reads in.jsonl, writes out.jsonl with deterministic vectors
    /// + model.json, optionally writes a rejects file / exits nonzero.
    /// `behavior` is embedded in the script: "ok", "reject-c2", "fail".
    fn write_stub(dir: &PathBuf, behavior: &str) -> PathBuf {
        let path = dir.join("stub-nv-embed");
        let script = format!(
            r#"#!/usr/bin/env python3
import json, sys, hashlib
inp, outp, modelp, model, batch, itype = sys.argv[1:7]
if "{behavior}" == "fail":
    sys.exit(1)
items = [json.loads(l) for l in open(inp) if l.strip()]
lines, rejects = [], []
for it in items:
    if "{behavior}" == "reject-c2" and it["chunk_id"] == "c2":
        rejects.append({{"chunk_id": "c2", "reason": "HTTP 422 content safety screening: test", "model": model}})
        continue
    h = hashlib.sha256(it["text"].encode()).digest()
    vec = [((b / 127.5) - 1.0) for b in h[:4]]
    lines.append(json.dumps({{"chunk_id": it["chunk_id"], "embedding": vec, "model": model, "model_version": model}}))
open(outp, "w").write("\n".join(lines) + ("\n" if lines else ""))
open(modelp, "w").write(json.dumps({{"model": model, "dims": 4, "texts": len(items)}}))
if rejects:
    open(outp + ".rejected.jsonl", "w").write("\n".join(json.dumps(r) for r in rejects) + "\n")
"#,
            behavior = behavior
        );
        std::fs::write(&path, script).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let _ = std::io::stdout().flush();
        path
    }

    #[test]
    fn backoff_matches_wo120_math() {
        // WO-120 defaults: base 100ms, cap 10_000ms.
        assert_eq!(backoff_for(0, 100, 10_000), 0);
        assert_eq!(backoff_for(1, 100, 10_000), 100);
        assert_eq!(backoff_for(2, 100, 10_000), 200);
        assert_eq!(backoff_for(3, 100, 10_000), 400);
        assert_eq!(backoff_for(100, 100, 10_000), 10_000);
    }

    #[test]
    fn fake_provider_is_deterministic() {
        let p = FakeProvider::new(8);
        let items = vec![
            EmbedRequest { chunk_id: "c1".into(), text: "hello".into() },
            EmbedRequest { chunk_id: "c2".into(), text: "world".into() },
        ];
        let a = p.embed_batch(&items).unwrap();
        let b = p.embed_batch(&items).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.embedded.len(), 2);
        assert_eq!(a.embedded[0].dimensions, 8);
        assert_eq!(a.embedded[0].vector.len(), 8);
        assert!(a.rejected.is_empty());
        assert_ne!(a.embedded[0].vector, a.embedded[1].vector);
        assert_eq!(p.provider_id(), "fake-test");
    }

    #[test]
    fn fake_provider_rejects_zero_dimensions_as_permanent() {
        let p = FakeProvider::new(0);
        let items = vec![EmbedRequest { chunk_id: "c1".into(), text: "x".into() }];
        let err = p.embed_batch(&items).unwrap_err();
        assert!(matches!(err, ProviderError::Permanent { .. }), "{err}");
    }

    #[test]
    fn nv_embed_stub_round_trip() {
        let dir = unique_temp_dir("stub-ok");
        let stub = write_stub(&dir, "ok");
        let p = NvEmbedProvider::new(
            stub,
            dir.clone(),
            "stub-model",
            24,
            "passage",
        );
        assert_eq!(p.provider_id(), "nvidia");
        assert_eq!(p.recommended_max_attempts(), 1);
        let items = vec![
            EmbedRequest { chunk_id: "c1".into(), text: "hello".into() },
            EmbedRequest { chunk_id: "c2".into(), text: "world".into() },
        ];
        let out = p.embed_batch(&items).unwrap();
        assert_eq!(out.embedded.len(), 2);
        assert!(out.rejected.is_empty());
        assert_eq!(out.embedded[0].chunk_id, "c1");
        assert_eq!(out.embedded[1].chunk_id, "c2");
        assert_eq!(out.embedded[0].dimensions, 4);
        assert_eq!(out.embedded[0].model, "stub-model");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nv_embed_stub_rejection_surfaces_as_permanent() {
        let dir = unique_temp_dir("stub-rej");
        let stub = write_stub(&dir, "reject-c2");
        let p = NvEmbedProvider::new(stub, dir.clone(), "stub-model", 24, "passage");
        let items = vec![
            EmbedRequest { chunk_id: "c1".into(), text: "hello".into() },
            EmbedRequest { chunk_id: "c2".into(), text: "bad".into() },
        ];
        let out = p.embed_batch(&items).unwrap();
        assert_eq!(out.embedded.len(), 1);
        assert_eq!(out.embedded[0].chunk_id, "c1");
        assert_eq!(out.rejected.len(), 1);
        assert_eq!(out.rejected[0].chunk_id, "c2");
        assert!(out.rejected[0].reason.contains("422"), "{}", out.rejected[0].reason);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nv_embed_stub_failure_is_retryable_not_crash() {
        let dir = unique_temp_dir("stub-fail");
        let stub = write_stub(&dir, "fail");
        let p = NvEmbedProvider::new(stub, dir.clone(), "stub-model", 24, "passage");
        let items = vec![EmbedRequest { chunk_id: "c1".into(), text: "hello".into() }];
        let err = p.embed_batch(&items).unwrap_err();
        assert!(matches!(err, ProviderError::Retryable { .. }), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nv_embed_empty_batch_is_noop() {
        let dir = unique_temp_dir("stub-empty");
        let stub = write_stub(&dir, "ok");
        let p = NvEmbedProvider::new(stub, dir.clone(), "stub-model", 24, "passage");
        let out = p.embed_batch(&[]).unwrap();
        assert!(out.embedded.is_empty() && out.rejected.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nv_embed_from_env_requires_bin() {
        let dir = unique_temp_dir("stub-env");
        // SAFETY: single-threaded test process for this crate's tests;
        // env mutation is scoped and restored.
        let prev = std::env::var("NV_EMBED_BIN").ok();
        std::env::remove_var("NV_EMBED_BIN");
        let err = NvEmbedProvider::from_env(dir.clone(), "m", 24, "passage").err().unwrap();
        assert!(err.contains("NV_EMBED_BIN"), "{err}");
        if let Some(v) = prev {
            std::env::set_var("NV_EMBED_BIN", v);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_provider_errors() -> Vec<ProviderError> {
        vec![
            ProviderError::Retryable { status: Some(503), detail: "upstream 503".to_string() },
            ProviderError::Permanent { detail: "bad config".to_string() },
            ProviderError::QuotaExhausted {
                status: Some(429),
                detail: "cap hit".to_string(),
                provider: "mistral".to_string(),
            },
            ProviderError::ResponseTooLarge { what: "response".to_string(), limit: 1024 },
        ]
    }

    #[test]
    fn provider_error_suggestion_present() {
        for e in all_provider_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn provider_error_display_has_fix() {
        for e in all_provider_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
