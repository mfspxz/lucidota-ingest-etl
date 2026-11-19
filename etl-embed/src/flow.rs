//! The embed flow: chunks → provider → identity → validation →
//! index gates, with a sealed run receipt.
//!
//! Flow per chunk:
//! `provider.embed_batch → mapper (D21 vector_id) → u2 identity → u3
//! validation → u5 FTS gate → local shape check → outcome`.
//! u1 is adapted but NOT in this path (fake vectors — see `adapters`);
//! u4/u6/u8 were REMOVED from the production surface (C3, 2026-11-19:
//! simulated retry / simulated sqlite-vec check / simulated eval);
//! u7 is owned by etl-stage (it needs post-write index sets).
//!
//! Accounting identity (run level):
//! `chunks_in = embedded + quarantined + rejected + failed_retryable`.
//! Every input chunk lands in exactly one bucket, with its reason
//! recorded. A hard error (provider client broken, unit contract
//! violation, duplicate input chunk ids) aborts the RUN with an Err —
//! no partial run is ever returned as success.
//!
//! C7 input gate (`validate_embed_request`): every chunk's embed
//! request is validated BEFORE any provider call — non-empty chunk id,
//! non-blank text, text within `MAX_JSON_BYTES`. An invalid request
//! quarantines with a typed reason naming the `embed-input` boundary
//! (existing `QuarantineRecord` mechanism, dimensions 0 — no vector
//! was ever produced) and never reaches the provider.
//!
//! Outage behavior: a `Retryable` provider failure exhausts the
//! configured retry budget (WO-120 backoff) and then records the whole
//! batch's chunks as failed-retryable. The run still completes and
//! seals its receipt. A failed run is resumable: re-running the same
//! chunks re-embeds only what failed (the caller filters on the failed
//! list; the flow itself is stateless).
//!
//! Quota behavior (WO-FB1-U4, G3): a `QuotaExhausted` provider failure
//! is NEVER retried — the run stops, the current batch's chunks are
//! recorded as failed ("quota exhausted (<provider>): <detail>"), the
//! remaining unattempted chunks are recorded as failed ("not attempted:
//! run stopped on quota exhaustion (<provider>)"), and the receipt
//! still seals. Quota failures fold into `failed` (the reason prefix
//! distinguishes them); `accounting_holds()` is unchanged.
//!
//! Pacing (WO-FB1-U3): `pace_between_batches` + `pace_secs` sleep
//! between provider calls when enabled. OFF by default (the
//! subprocess provider paces internally; direct providers are paced
//! by the exchange buckets).
//!
//! Provenance (WO-FB1-U6): the "embed" stage receipt carries the
//! (provider, model, dims) triples OBSERVED in the run, counted from
//! actual responses — never from config claims.
//!
//! No CWD requirement: no phase-9 unit touches the filesystem (verified
//! by grep 2026-11-18), so unlike etl-custody this flow has no
//! `CwdMismatch` guard and no `CwdGuard` in tests.

use crate::adapters::{adapted_phase9, call_unit};
use crate::mappers::{
    chunk_to_embed_request, parse_quarantine_detail, response_to_embedding, sha256_hex,
    vector_id_for, QuarantineRecord,
};
use crate::provider::{
    backoff_for, BatchOutcome, EmbedProvider, EmbedRequest, ProviderError,
    ProviderRejection,
};
use crate::receipt::{EmbedReceipt, ProviderProvenance, StageReceipt};
use organelle_contracts::limits::MAX_JSON_BYTES;
use organelle_contracts::{Chunk, Embedding};
use organelle_host::{CallContext, Host, OrganelleError};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;
use thiserror::Error;

/// Hard errors: abort the run. Per-chunk faults are quarantines,
/// rejections, or retryable failures — not errors (see `EmbedRun`).
#[derive(Debug, Error)]
pub enum EmbedError {
    #[error("organelle error in {unit}: {detail} Fix: re-run the embed run; if the unit keeps failing, check the unit inputs under the run dir")]
    Organelle {
        unit: &'static str,
        /// Debug-formatted at construction: OrganelleError does not
        /// implement std::error::Error, so thiserror cannot hold it
        /// as a #[source].
        detail: String,
    },
    #[error("provider client failure: {0} Fix: fix the provider error named in the detail (config, key, quota), then re-run the embed run")]
    Provider(String),
    #[error("duplicate chunk_id in embed input: {0} Fix: remove the duplicate chunk_id from the embed input file, or re-run custody/parse to regenerate chunk ids, then re-run")]
    DuplicateChunkId(String),
    #[error("json error: {0} Fix: fix the malformed JSON in the embed input/output file, then re-run")]
    Json(String),
}

impl EmbedError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            EmbedError::Organelle { .. } => "re-run the embed run; if the unit keeps failing, check the unit inputs under the run dir",
            EmbedError::Provider(_) => "fix the provider error named in the detail (config, key, quota), then re-run the embed run",
            EmbedError::DuplicateChunkId(_) => "remove the duplicate chunk_id from the embed input file, or re-run custody/parse to regenerate chunk ids, then re-run",
            EmbedError::Json(_) => "fix the malformed JSON in the embed input/output file, then re-run",
        })
    }
}

fn org_err(unit: &'static str, e: OrganelleError) -> EmbedError {
    // Display, NOT Debug: Debug escapes the inner JSON (\"...\"), which
    // would break quarantine-record parsing downstream. Display is
    // "[code] message" with the message verbatim.
    EmbedError::Organelle { unit, detail: format!("{e}") }
}

/// Configuration for one embed run. The run timestamp is
/// caller-supplied (deterministic replay — the flow never reads the
/// wall clock).
#[derive(Debug, Clone)]
pub struct EmbedConfig {
    pub run_id: String,
    /// Provider input type (D21 slot; "passage" for chunk text).
    pub input_type: String,
    /// Chunks per provider call.
    pub batch_size: usize,
    /// Stage-level retry budget for `Retryable` provider failures.
    /// Use 1 with `NvEmbedProvider` (it retries internally); higher
    /// for direct providers.
    pub max_attempts: u32,
    /// WO-120 backoff base / cap in milliseconds.
    pub base_backoff_ms: u64,
    pub max_backoff_ms: u64,
    /// Seconds to sleep between provider calls when
    /// `pace_between_batches` is set. Default 1 (matches fb-embed's
    /// `--pace` default). Ignored when pacing is off.
    pub pace_secs: u64,
    /// Pace between batches (sleep `pace_secs` before each batch after
    /// the first). Default false/OFF: the subprocess provider paces
    /// internally and direct providers are paced by exchange buckets.
    pub pace_between_batches: bool,
    /// Run timestamp (unix seconds), used as `sealed_at`.
    pub sealed_at: i64,
}

impl Default for EmbedConfig {
    fn default() -> Self {
        EmbedConfig {
            run_id: "embed-run".to_string(),
            input_type: "passage".to_string(),
            batch_size: 24,
            max_attempts: 3,
            base_backoff_ms: 100,
            max_backoff_ms: 10_000,
            pace_secs: 1,
            pace_between_batches: false,
            sealed_at: 0,
        }
    }
}

/// One fully embedded chunk.
#[derive(Debug, Clone)]
pub struct EmbedOutcome {
    pub chunk_id: String,
    pub embedding: Embedding,
}

/// One chunk that exhausted its retry budget on a transient provider
/// failure. Resumable: re-run these chunks later.
#[derive(Debug, Clone)]
pub struct FailedChunk {
    pub chunk_id: String,
    pub reason: String,
    pub attempts: u32,
}

/// The result of one embed run.
#[derive(Debug)]
pub struct EmbedRun {
    pub outcomes: Vec<EmbedOutcome>,
    pub quarantined: Vec<QuarantineRecord>,
    pub rejected: Vec<ProviderRejection>,
    pub failed: Vec<FailedChunk>,
    pub receipt: EmbedReceipt,
    pub chunks_in: u64,
}

impl EmbedRun {
    /// Accounting identity: every input chunk is embedded, quarantined,
    /// rejected, or failed-retryable.
    pub fn accounting_holds(&self) -> bool {
        self.chunks_in as usize
            == self.outcomes.len()
                + self.quarantined.len()
                + self.rejected.len()
                + self.failed.len()
    }
}

// ---------------------------------------------------------------------------
// C7: embed-input boundary validation (BENCHMARK.md §5 steal #6).
//
// The embed stage's input boundary is the `EmbedRequest` built from
// each input chunk. Every request is validated before any provider
// call: the chunk id must be non-empty, the text must be non-blank
// (the provider substitutes `" "` for empty/whitespace-only text —
// the stage refuses to send degenerate input at all), and the text
// must fit `MAX_JSON_BYTES`. A violation quarantines the chunk with
// the typed reason below, via the stage's existing `QuarantineRecord`
// mechanism — never a panic, never a silent drop, never sent to the
// provider. Missing-field / wrong-type shapes are impossible at this
// typed boundary by construction (requests are built from typed
// `Chunk`s); serde enforces them where JSON is deserialized.
// ---------------------------------------------------------------------------

/// A typed reason a request failed the `embed-input` boundary gate.
/// The Display form always names the boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundaryViolation {
    /// A required string field is empty or blank.
    EmptyString { field: &'static str },
    /// A field's bytes exceed a C4 limit.
    Oversize { field: &'static str, bytes: usize, max: usize },
}

impl fmt::Display for BoundaryViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BoundaryViolation::EmptyString { field } => {
                write!(f, "embed-input: field `{field}` is empty or blank")
            }
            BoundaryViolation::Oversize { field, bytes, max } => {
                write!(
                    f,
                    "embed-input: field `{field}` is {bytes} bytes, exceeds limit of {max}"
                )
            }
        }
    }
}

impl std::error::Error for BoundaryViolation {}

/// Validate an `EmbedRequest` at the embed-input boundary: non-empty
/// chunk id, non-blank text, text within `MAX_JSON_BYTES`. Pure and
/// unit-testable.
pub fn validate_embed_request(req: &EmbedRequest) -> Result<(), BoundaryViolation> {
    if req.chunk_id.is_empty() {
        return Err(BoundaryViolation::EmptyString { field: "chunk_id" });
    }
    if req.text.trim().is_empty() {
        return Err(BoundaryViolation::EmptyString { field: "text" });
    }
    if req.text.len() > MAX_JSON_BYTES {
        return Err(BoundaryViolation::Oversize {
            field: "text",
            bytes: req.text.len(),
            max: MAX_JSON_BYTES,
        });
    }
    Ok(())
}

/// Run the full embed flow over `chunks` with the given provider.
pub fn run_embed(
    host: &Arc<Host>,
    config: &EmbedConfig,
    ctx: &CallContext,
    provider: &dyn EmbedProvider,
    chunks: &[Chunk],
) -> Result<EmbedRun, EmbedError> {
    // Fail closed on duplicate chunk ids: the response↔chunk join is
    // keyed on chunk_id, so a duplicate would silently conflate two
    // chunks' outcomes.
    let mut seen_ids: HashSet<&str> = HashSet::new();
    for c in chunks {
        if !seen_ids.insert(c.chunk_id.as_str()) {
            return Err(EmbedError::DuplicateChunkId(c.chunk_id.clone()));
        }
    }
    let by_id: HashMap<&str, &Chunk> =
        chunks.iter().map(|c| (c.chunk_id.as_str(), c)).collect();

    let adapters = adapted_phase9();
    let mut outcomes: Vec<EmbedOutcome> = Vec::new();
    let mut quarantined: Vec<QuarantineRecord> = Vec::new();
    let mut rejected: Vec<ProviderRejection> = Vec::new();
    let mut failed: Vec<FailedChunk> = Vec::new();
    let mut embedded_ids: Vec<String> = Vec::new();
    let mut validated_ids: Vec<String> = Vec::new();
    // Observed provenance: (provider, model, dims) -> (count, samples).
    let mut provenance: HashMap<(String, String, usize), (u64, Vec<String>)> =
        HashMap::new();

    let batch_size = config.batch_size.max(1);
    // C7 input gate: validate every chunk's embed request BEFORE any
    // provider call. Invalid requests quarantine with the typed reason
    // (vector id computable from the chunk + provider identity even
    // with no vector; dimensions 0 — nothing was ever embedded) and
    // never reach the provider. Only valid chunks are batched.
    let mut valid_chunks: Vec<Chunk> = Vec::with_capacity(chunks.len());
    for c in chunks {
        let req = chunk_to_embed_request(c);
        match validate_embed_request(&req) {
            Ok(()) => valid_chunks.push(c.clone()),
            Err(v) => quarantined.push(QuarantineRecord {
                chunk_id: c.chunk_id.clone(),
                vector_id: vector_id_for(
                    provider.model_id(),
                    provider.provider_id(),
                    &config.input_type,
                    c,
                )
                .map_err(|e| EmbedError::Json(e.to_string()))?,
                dimensions: 0,
                reason: v.to_string(),
            }),
        }
    }
    let batches: Vec<&[Chunk]> = valid_chunks.chunks(batch_size).collect();
    for (batch_idx, batch) in batches.iter().enumerate() {
        // Pacing (WO-FB1-U3): sleep before every batch after the first,
        // only when explicitly enabled.
        if config.pace_between_batches && batch_idx > 0 && config.pace_secs > 0 {
            std::thread::sleep(std::time::Duration::from_secs(config.pace_secs));
        }
        let requests: Vec<EmbedRequest> =
            batch.iter().map(chunk_to_embed_request).collect();
        match embed_with_retries(provider, config, &requests) {
            Ok(BatchOutcome { embedded, rejected: batch_rejected, routed_away }) => {
                rejected.extend(batch_rejected);
                // Routed-away chunks (CF gates) were NOT embedded: record
                // them as failed with the verbatim reason (attempts 0) so
                // the driver can re-route them and accounting holds.
                for r in routed_away {
                    failed.push(FailedChunk {
                        chunk_id: r.chunk_id,
                        reason: r.reason,
                        attempts: 0,
                    });
                }
                for resp in embedded {
                    // Provenance from OBSERVED responses (WO-FB1-U6).
                    let key = (
                        provider.provider_id().to_string(),
                        resp.model.clone(),
                        resp.dimensions,
                    );
                    let entry = provenance.entry(key).or_insert((0, Vec::new()));
                    entry.0 += 1;
                    if entry.1.len() < 3 {
                        entry.1.push(resp.chunk_id.clone());
                    }
                    let chunk = by_id[resp.chunk_id.as_str()];
                    embedded_ids.push(resp.chunk_id.clone());
                    match response_to_embedding(
                        chunk,
                        &resp,
                        provider.provider_id(),
                        &config.input_type,
                    ) {
                        Ok(emb) => {
                            match process_embedding(
                                host,
                                ctx,
                                &adapters,
                                emb,
                                &mut validated_ids,
                            ) {
                                Ok(embedding) => outcomes.push(EmbedOutcome {
                                    chunk_id: embedding.chunk_id.clone(),
                                    embedding,
                                }),
                                Err(ProcessOutcome::Quarantined(rec)) => {
                                    quarantined.push(rec);
                                }
                                Err(ProcessOutcome::Hard(e)) => return Err(e),
                            }
                        }
                        Err(reason) => {
                            // Mapper failure: quarantine with the
                            // would-be vector id (computable even
                            // when the vector itself is malformed).
                            quarantined.push(QuarantineRecord {
                                chunk_id: chunk.chunk_id.clone(),
                                vector_id: vector_id_for(
                                    &resp.model,
                                    provider.provider_id(),
                                    &config.input_type,
                                    chunk,
                                )
                                .map_err(|e| EmbedError::Json(e.to_string()))?,
                                dimensions: resp.dimensions,
                                reason,
                            });
                        }
                    }
                }
            }
            Err(RetryOutcome::Failed(failed_batch)) => {
                for req in &requests {
                    failed.push(FailedChunk {
                        chunk_id: req.chunk_id.clone(),
                        reason: failed_batch.reason.clone(),
                        attempts: failed_batch.attempts,
                    });
                }
            }
            Err(RetryOutcome::Permanent(detail)) => {
                // A broken client must not masquerade as an outage:
                // abort the run loudly.
                return Err(EmbedError::Provider(detail));
            }
            Err(RetryOutcome::QuotaExhausted { provider: quota_provider, detail }) => {
                // Quota (WO-FB1-U4, G3): NEVER retry. The current
                // batch's chunks fail with the quota reason; every
                // remaining unattempted chunk fails as "not attempted";
                // the run stops and still seals its receipt.
                for req in &requests {
                    failed.push(FailedChunk {
                        chunk_id: req.chunk_id.clone(),
                        reason: format!("quota exhausted ({quota_provider}): {detail}"),
                        attempts: 1,
                    });
                }
                for later in &batches[batch_idx + 1..] {
                    for c in later.iter() {
                        failed.push(FailedChunk {
                            chunk_id: c.chunk_id.clone(),
                            reason: format!(
                                "not attempted: run stopped on quota exhaustion ({quota_provider})"
                            ),
                            attempts: 0,
                        });
                    }
                }
                break;
            }
        }
    }

    // Stage receipts: each stage's output hash is sha256 of the JSON
    // list of chunk ids that passed that stage (real stage data, not
    // invented). Chain links hold by construction.
    let embed_hash = sha256_hex(
        serde_json::to_string(&embedded_ids)
            .map_err(|e| EmbedError::Json(e.to_string()))?
            .as_bytes(),
    );
    let validated_hash = sha256_hex(
        serde_json::to_string(&validated_ids)
            .map_err(|e| EmbedError::Json(e.to_string()))?
            .as_bytes(),
    );
    // Provenance: distinct observed triples, sorted for determinism.
    let mut provenance: Vec<ProviderProvenance> = provenance
        .into_iter()
        .map(|((provider, model, dimensions), (count, sample_chunk_ids))| {
            ProviderProvenance {
                provider,
                model,
                dimensions,
                count,
                sample_chunk_ids,
            }
        })
        .collect();
    provenance.sort_by(|a, b| {
        (&a.provider, &a.model, a.dimensions).cmp(&(&b.provider, &b.model, b.dimensions))
    });
    let receipts = vec![
        StageReceipt::new("embed", "genesis", &embed_hash, chunks.len() as u64, embedded_ids.len() as u64)
            .with_provenance(provenance),
        StageReceipt::new(
            "validate",
            &embed_hash,
            &validated_hash,
            embedded_ids.len() as u64,
            validated_ids.len() as u64,
        ),
        StageReceipt::new(
            "index-gate",
            &validated_hash,
            &validated_hash,
            validated_ids.len() as u64,
            validated_ids.len() as u64,
        ),
    ];
    let receipt = EmbedReceipt::seal(&config.run_id, receipts, config.sealed_at);
    Ok(EmbedRun {
        outcomes,
        quarantined,
        rejected,
        failed,
        receipt,
        chunks_in: chunks.len() as u64,
    })
}

struct FailedBatch {
    reason: String,
    attempts: u32,
}

/// The three ways the retry loop can end without an outcome: the batch
/// exhausted its retry budget (`Failed`, recorded per chunk), the
/// provider client is broken (`Permanent`, aborts the run — a broken
/// client must never masquerade as an outage), or a quota died
/// (`QuotaExhausted`, stops the run WITHOUT retrying — retrying into
/// a cap burns quota; the run still seals its receipt).
enum RetryOutcome {
    Failed(FailedBatch),
    Permanent(String),
    QuotaExhausted { provider: String, detail: String },
}

/// Call the provider with the WO-120 retry loop. `Retryable` failures
/// retry with backoff; `Permanent` failures are a hard run error (the
/// provider client is broken, not the input); `QuotaExhausted` is
/// returned immediately, NEVER retried (WO-FB1-U4, G3);
/// `ResponseTooLarge` is likewise never retried — the same provider
/// returns the same oversized output (C2).
fn embed_with_retries(
    provider: &dyn EmbedProvider,
    config: &EmbedConfig,
    requests: &[EmbedRequest],
) -> Result<BatchOutcome, RetryOutcome> {
    let max_attempts = config.max_attempts.max(1);
    let mut last_detail = String::new();
    for attempt in 1..=max_attempts {
        match provider.embed_batch(requests) {
            Ok(outcome) => return Ok(outcome),
            Err(ProviderError::Retryable { status, detail }) => {
                last_detail = match status {
                    Some(s) => format!("HTTP {s}: {detail}"),
                    None => detail,
                };
                if attempt < max_attempts {
                    let backoff = backoff_for(attempt, config.base_backoff_ms, config.max_backoff_ms);
                    if backoff > 0 {
                        std::thread::sleep(std::time::Duration::from_millis(backoff));
                    }
                }
            }
            Err(ProviderError::Permanent { detail }) => {
                // Permanent at the BATCH level is a broken client, not
                // a content rejection (content rejections arrive as
                // `rejected` rows inside Ok). Abort the run loudly.
                return Err(RetryOutcome::Permanent(detail));
            }
            Err(ProviderError::ResponseTooLarge { what, limit }) => {
                // Never retried: the same provider returns the same
                // oversized output. A broken provider client, not a
                // transient failure — abort the run loudly.
                return Err(RetryOutcome::Permanent(format!(
                    "{what} exceeds the {limit}-byte bounded-read limit"
                )));
            }
            Err(ProviderError::QuotaExhausted { provider, detail, .. }) => {
                // Never retried: a dead quota stays dead for the run.
                return Err(RetryOutcome::QuotaExhausted { provider, detail });
            }
        }
    }
    Err(RetryOutcome::Failed(FailedBatch { reason: last_detail, attempts: max_attempts }))
}

/// The outcome of pushing one embedding through u2 → u3 → u5 → the
/// local shape check. A u3 validation failure is a quarantine;
/// anything else is a hard run error.
enum ProcessOutcome {
    Quarantined(QuarantineRecord),
    Hard(EmbedError),
}

fn process_embedding(
    host: &Arc<Host>,
    ctx: &CallContext,
    adapters: &crate::adapters::AdaptedPhase9,
    emb: Embedding,
    validated_ids: &mut Vec<String>,
) -> Result<Embedding, ProcessOutcome> {
    let hard = |e: EmbedError| ProcessOutcome::Hard(e);
    // Finite pre-screen (D9): NaN/Infinity CANNOT survive serde_json
    // serialization (they become `null`), so a non-finite vector would
    // die in u2's deserialization as a malformed Embedding instead of
    // reaching u3's validator. The stage therefore applies u3's finite
    // rule directly here and quarantines with the same record shape
    // (identity + dimensions + reason, never raw values). u3 remains
    // the validator for everything JSON CAN transport (dimension
    // mismatch, "NaN"/"Infinity" strings, null components).
    if let Some(i) = emb.vector.iter().position(|v| !v.is_finite()) {
        return Err(ProcessOutcome::Quarantined(QuarantineRecord {
            chunk_id: emb.chunk_id.clone(),
            vector_id: emb.vector_id.clone(),
            dimensions: emb.dimensions,
            reason: format!("non-finite component at index {i}"),
        }));
    }
    // u2 identity (passthrough attestation).
    let v = call_unit(
        &adapters.identity,
        ctx,
        host.as_ref(),
        serde_json::to_value(&emb).map_err(|e| hard(EmbedError::Json(e.to_string())))?,
    )
    .map_err(|e| hard(org_err("u2-identity", e)))?;
    let emb: Embedding =
        serde_json::from_value(v).map_err(|e| {
            hard(EmbedError::Json(format!("u2 output is not an Embedding: {e}")))
        })?;
    // u3 validation: failure → quarantine (D9).
    let v = match call_unit(
        &adapters.validation,
        ctx,
        host.as_ref(),
        serde_json::to_value(&emb).map_err(|e| hard(EmbedError::Json(e.to_string())))?,
    ) {
        Ok(v) => v,
        Err(e) => {
            // The raw message (unescaped) — the quarantine record JSON
            // parses out of it; the Debug format would escape it.
            let detail = e.message.clone();
            let rec = parse_quarantine_detail(&detail).unwrap_or(QuarantineRecord {
                chunk_id: emb.chunk_id.clone(),
                vector_id: emb.vector_id.clone(),
                dimensions: emb.dimensions,
                reason: format!("u3 validation failed (unparsed detail): {detail}"),
            });
            return Err(ProcessOutcome::Quarantined(rec));
        }
    };
    let emb: Embedding =
        serde_json::from_value(v).map_err(|e| {
            hard(EmbedError::Json(format!("u3 output is not an Embedding: {e}")))
        })?;
    validated_ids.push(emb.chunk_id.clone());
    // u5 FTS shape gate (its in-memory index is NOT the FTS store).
    let v = call_unit(
        &adapters.fts_indexing,
        ctx,
        host.as_ref(),
        serde_json::to_value(&emb).map_err(|e| hard(EmbedError::Json(e.to_string())))?,
    )
    .map_err(|e| hard(org_err("u5-fts", e)))?;
    let emb: Embedding =
        serde_json::from_value(v).map_err(|e| {
            hard(EmbedError::Json(format!("u5 output is not an Embedding: {e}")))
        })?;
    // Local shape check — replaces the u6 vector-adapter call (C3,
    // 2026-11-19). u6's sqlite-vec compatibility check was simulated
    // (always passed); the flow used it only as a deserialize /
    // serialize shape gate, so the gate is now this pure check with
    // the same real effect and no fake unit on the path. A real
    // sqlite-vec check is a Phase C rebuild.
    check_embedding_shape(&emb).map_err(|e| hard(EmbedError::Json(e)))?;
    Ok(emb)
}

/// The shape gate u6 used to provide, as a pure local check: the
/// embedding must carry a non-empty chunk id and vector id, and its
/// declared dimensions must equal its vector length. u3 already
/// validates dimensions/finiteness on the JSON-transportable form;
/// this is the final typed-struct gate before the outcome is sealed.
fn check_embedding_shape(emb: &Embedding) -> Result<(), String> {
    if emb.chunk_id.is_empty() {
        return Err("embedding shape check failed: empty chunk_id".to_string());
    }
    if emb.vector_id.is_empty() {
        return Err("embedding shape check failed: empty vector_id".to_string());
    }
    if emb.dimensions != emb.vector.len() {
        return Err(format!(
            "embedding shape check failed: dimensions {} != vector length {} (chunk {})",
            emb.dimensions,
            emb.vector.len(),
            emb.chunk_id
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::FakeProvider;

    fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("etl_embed_flow_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_host(run_dir: &std::path::Path) -> Arc<Host> {
        organelle_core_adapter::build_host(run_dir).expect("build host")
    }

    fn test_config(run_id: &str) -> EmbedConfig {
        EmbedConfig {
            run_id: run_id.to_string(),
            input_type: "passage".to_string(),
            batch_size: 24,
            max_attempts: 3,
            base_backoff_ms: 0,
            max_backoff_ms: 0,
            pace_secs: 1,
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

    /// Always fails retryable (outage simulation).
    struct FailingProvider {
        status: Option<u16>,
    }
    impl EmbedProvider for FailingProvider {
        fn provider_id(&self) -> &str {
            "failing-test"
        }
        fn model_id(&self) -> &str {
            "failing-test-model"
        }
        fn embed_batch(&self, _items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
            Err(ProviderError::Retryable {
                status: self.status,
                detail: "upstream 503".to_string(),
            })
        }
    }

    /// Fails retryable `fails_left` times, then delegates to FakeProvider.
    struct FlakyProvider {
        fails_left: std::sync::Mutex<u32>,
        inner: FakeProvider,
    }
    impl EmbedProvider for FlakyProvider {
        fn provider_id(&self) -> &str {
            "fake-test"
        }
        fn model_id(&self) -> &str {
            "fake-test-model"
        }
        fn embed_batch(&self, items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
            let mut left = self.fails_left.lock().unwrap();
            if *left > 0 {
                *left -= 1;
                return Err(ProviderError::Retryable {
                    status: Some(503),
                    detail: "flaky outage".to_string(),
                });
            }
            drop(left);
            self.inner.embed_batch(items)
        }
    }

    /// Rejects listed chunk ids (422 simulation), embeds the rest.
    struct RejectingProvider {
        reject: HashSet<String>,
        inner: FakeProvider,
    }
    impl EmbedProvider for RejectingProvider {
        fn provider_id(&self) -> &str {
            "fake-test"
        }
        fn model_id(&self) -> &str {
            "fake-test-model"
        }
        fn embed_batch(&self, items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
            let ok_owned: Vec<EmbedRequest> = items
                .iter()
                .filter(|i| !self.reject.contains(&i.chunk_id))
                .cloned()
                .collect();
            let mut out = self.inner.embed_batch(&ok_owned)?;
            for r in items.iter().filter(|i| self.reject.contains(&i.chunk_id)) {
                out.rejected.push(ProviderRejection {
                    chunk_id: r.chunk_id.clone(),
                    reason: "HTTP 422 content safety screening: test".to_string(),
                });
            }
            Ok(out)
        }
    }

    /// Returns a NaN vector for listed chunk ids (quarantine simulation).
    struct PoisonedProvider {
        poison: HashSet<String>,
        inner: FakeProvider,
    }
    impl EmbedProvider for PoisonedProvider {
        fn provider_id(&self) -> &str {
            "fake-test"
        }
        fn model_id(&self) -> &str {
            "fake-test-model"
        }
        fn embed_batch(&self, items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
            let mut out = self.inner.embed_batch(items)?;
            for e in &mut out.embedded {
                if self.poison.contains(&e.chunk_id) {
                    e.vector = vec![f32::NAN; e.dimensions];
                }
            }
            Ok(out)
        }
    }

    /// Batch-level permanent failure (broken client simulation).
    struct BrokenProvider;
    impl EmbedProvider for BrokenProvider {
        fn provider_id(&self) -> &str {
            "broken-test"
        }
        fn model_id(&self) -> &str {
            "broken-test-model"
        }
        fn embed_batch(&self, _items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
            Err(ProviderError::Permanent { detail: "config is nonsense".to_string() })
        }
    }

    #[test]
    fn fake_provider_end_to_end() {
        let run_dir = unique_temp_dir("e2e");
        let host = test_host(&run_dir);
        let chunks = sample_chunks(3);
        let run = run_embed(
            &host,
            &test_config("run-e2e-1"),
            &organelle_core_adapter::flow_context(),
            &FakeProvider::new(8),
            &chunks,
        )
        .expect("flow runs");
        assert_eq!(run.chunks_in, 3);
        assert_eq!(run.outcomes.len(), 3);
        assert!(run.quarantined.is_empty());
        assert!(run.rejected.is_empty());
        assert!(run.failed.is_empty());
        assert!(run.accounting_holds());
        assert!(run.receipt.verify(), "run receipt verifies");
        assert_eq!(run.receipt.receipts.len(), 3);
        for o in &run.outcomes {
            assert_eq!(o.embedding.dimensions, 8);
            assert_eq!(o.embedding.vector.len(), 8);
            assert!(
                o.embedding.vector_id.starts_with("fake-test-model/fake-test/passage/float32:"),
                "{}",
                o.embedding.vector_id
            );
        }
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn outage_records_retryable_failures_without_crashing() {
        let run_dir = unique_temp_dir("outage");
        let host = test_host(&run_dir);
        let chunks = sample_chunks(3);
        let mut cfg = test_config("run-outage-1");
        cfg.max_attempts = 2;
        let run = run_embed(
            &host,
            &cfg,
            &organelle_core_adapter::flow_context(),
            &FailingProvider { status: Some(503) },
            &chunks,
        )
        .expect("outage run still completes");
        assert_eq!(run.outcomes.len(), 0);
        assert_eq!(run.failed.len(), 3);
        assert!(run.failed.iter().all(|f| f.attempts == 2));
        assert!(run.failed.iter().all(|f| f.reason.contains("503")), "{:?}", run.failed);
        assert!(run.accounting_holds());
        assert!(run.receipt.verify(), "outage receipt still seals + verifies");
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn flaky_provider_recovers_within_budget() {
        let run_dir = unique_temp_dir("flaky");
        let host = test_host(&run_dir);
        let chunks = sample_chunks(2);
        let provider = FlakyProvider {
            fails_left: std::sync::Mutex::new(1),
            inner: FakeProvider::new(4),
        };
        let run = run_embed(
            &host,
            &test_config("run-flaky-1"),
            &organelle_core_adapter::flow_context(),
            &provider,
            &chunks,
        )
        .expect("flaky run recovers");
        assert_eq!(run.outcomes.len(), 2);
        assert!(run.failed.is_empty());
        assert!(run.accounting_holds());
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn rejection_is_recorded_and_rest_embeds() {
        let run_dir = unique_temp_dir("reject");
        let host = test_host(&run_dir);
        let chunks = sample_chunks(3);
        let provider = RejectingProvider {
            reject: HashSet::from(["c2".to_string()]),
            inner: FakeProvider::new(4),
        };
        let run = run_embed(
            &host,
            &test_config("run-reject-1"),
            &organelle_core_adapter::flow_context(),
            &provider,
            &chunks,
        )
        .expect("rejection run completes");
        assert_eq!(run.outcomes.len(), 2);
        assert_eq!(run.rejected.len(), 1);
        assert_eq!(run.rejected[0].chunk_id, "c2");
        assert!(run.rejected[0].reason.contains("422"));
        assert!(run.accounting_holds());
        assert!(run.receipt.verify());
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn non_finite_vector_quarantines_per_d9() {
        let run_dir = unique_temp_dir("poison");
        let host = test_host(&run_dir);
        let chunks = sample_chunks(3);
        let provider = PoisonedProvider {
            poison: HashSet::from(["c2".to_string()]),
            inner: FakeProvider::new(4),
        };
        let run = run_embed(
            &host,
            &test_config("run-poison-1"),
            &organelle_core_adapter::flow_context(),
            &provider,
            &chunks,
        )
        .expect("poison run completes");
        assert_eq!(run.outcomes.len(), 2);
        assert_eq!(run.quarantined.len(), 1);
        assert_eq!(run.quarantined[0].chunk_id, "c2");
        // The flow's finite pre-screen catches NaN before JSON
        // transport (serde_json would turn it into null and u2 would
        // reject the Embedding as malformed instead).
        assert!(run.quarantined[0].reason.contains("non-finite"), "{}", run.quarantined[0].reason);
        assert!(run.accounting_holds());
        assert!(run.receipt.verify());
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn duplicate_chunk_ids_abort_the_run() {
        let run_dir = unique_temp_dir("dupe");
        let host = test_host(&run_dir);
        let mut chunks = sample_chunks(2);
        chunks[1].chunk_id = chunks[0].chunk_id.clone();
        let err = run_embed(
            &host,
            &test_config("run-dupe-1"),
            &organelle_core_adapter::flow_context(),
            &FakeProvider::new(4),
            &chunks,
        )
        .unwrap_err();
        assert!(matches!(err, EmbedError::DuplicateChunkId(_)), "{err}");
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn batch_level_permanent_error_is_not_recorded_as_retryable() {
        // A broken client must not masquerade as an outage: the run
        // aborts with a hard Provider error.
        let run_dir = unique_temp_dir("broken");
        let host = test_host(&run_dir);
        let chunks = sample_chunks(1);
        let err = run_embed(
            &host,
            &test_config("run-broken-1"),
            &organelle_core_adapter::flow_context(),
            &BrokenProvider,
            &chunks,
        )
        .unwrap_err();
        assert!(matches!(err, EmbedError::Provider(_)), "{err}");
        assert!(format!("{err}").contains("config is nonsense"), "{err}");
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn empty_input_seals_an_empty_receipt() {
        let run_dir = unique_temp_dir("empty");
        let host = test_host(&run_dir);
        let run = run_embed(
            &host,
            &test_config("run-empty-1"),
            &organelle_core_adapter::flow_context(),
            &FakeProvider::new(4),
            &[],
        )
        .expect("empty run completes");
        assert_eq!(run.chunks_in, 0);
        assert!(run.accounting_holds());
        assert!(run.receipt.verify());
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    /// Quota dies on the Nth call: first batch embeds, second hits
    /// QuotaExhausted, the rest is never attempted.
    struct QuotaProvider {
        calls: std::sync::Mutex<u32>,
        inner: FakeProvider,
    }
    impl EmbedProvider for QuotaProvider {
        fn provider_id(&self) -> &str {
            "fake-test"
        }
        fn model_id(&self) -> &str {
            "fake-test-model"
        }
        fn embed_batch(&self, items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
            let mut calls = self.calls.lock().unwrap();
            *calls += 1;
            if *calls >= 2 {
                return Err(ProviderError::QuotaExhausted {
                    status: Some(429),
                    detail: "plan cap reached".to_string(),
                    provider: "mistral".to_string(),
                });
            }
            drop(calls);
            self.inner.embed_batch(items)
        }
    }

    #[test]
    fn quota_exhausted_stops_run_without_retry_and_still_seals() {
        let run_dir = unique_temp_dir("quota");
        let host = test_host(&run_dir);
        let chunks = sample_chunks(6);
        let mut cfg = test_config("run-quota-1");
        cfg.batch_size = 2; // 3 batches: 1 ok, 1 quota, 1 never attempted
        cfg.max_attempts = 3; // must NOT be spent on the quota failure
        let provider = QuotaProvider {
            calls: std::sync::Mutex::new(0),
            inner: FakeProvider::new(4),
        };
        let run = run_embed(
            &host,
            &cfg,
            &organelle_core_adapter::flow_context(),
            &provider,
            &chunks,
        )
        .expect("quota run still completes and seals");
        assert_eq!(run.outcomes.len(), 2, "first batch embedded");
        assert_eq!(run.failed.len(), 4, "quota batch + unattempted batch");
        assert_eq!(*provider.calls.lock().unwrap(), 2, "quota never retried");
        let quota_failed: Vec<&FailedChunk> = run
            .failed
            .iter()
            .filter(|f| f.reason.contains("quota exhausted"))
            .collect();
        assert_eq!(quota_failed.len(), 2);
        assert!(quota_failed.iter().all(|f| f.attempts == 1));
        let not_attempted: Vec<&FailedChunk> = run
            .failed
            .iter()
            .filter(|f| f.reason.contains("not attempted"))
            .collect();
        assert_eq!(not_attempted.len(), 2);
        assert!(not_attempted.iter().all(|f| f.attempts == 0));
        assert!(run.accounting_holds());
        assert!(run.receipt.verify(), "quota receipt seals + verifies");
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn provenance_records_observed_triples() {
        let run_dir = unique_temp_dir("prov");
        let host = test_host(&run_dir);
        let chunks = sample_chunks(3);
        let run = run_embed(
            &host,
            &test_config("run-prov-1"),
            &organelle_core_adapter::flow_context(),
            &FakeProvider::new(8),
            &chunks,
        )
        .expect("flow runs");
        let embed_receipt = &run.receipt.receipts[0];
        assert_eq!(embed_receipt.stage, "embed");
        let prov = embed_receipt.provenance.as_ref().expect("provenance present");
        assert_eq!(prov.len(), 1);
        assert_eq!(prov[0].provider, "fake-test");
        assert_eq!(prov[0].model, "fake-test-model");
        assert_eq!(prov[0].dimensions, 8);
        assert_eq!(prov[0].count, 3);
        assert_eq!(prov[0].sample_chunk_ids.len(), 3);
        assert!(run.receipt.verify());
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn shape_check_replaces_u6_gate() {
        // C3: the local shape check (u6's replacement) accepts a
        // well-formed embedding and rejects empty ids and dimension
        // mismatches — the whole real effect u6's passthrough had.
        let good = Embedding {
            chunk_id: "c1".into(),
            vector_id: "v1".into(),
            dimensions: 2,
            vector: vec![0.1, 0.2],
        };
        assert!(check_embedding_shape(&good).is_ok());
        let mut bad = good.clone();
        bad.chunk_id.clear();
        assert!(check_embedding_shape(&bad).unwrap_err().contains("empty chunk_id"));
        let mut bad = good.clone();
        bad.vector_id.clear();
        assert!(check_embedding_shape(&bad).unwrap_err().contains("empty vector_id"));
        let mut bad = good.clone();
        bad.dimensions = 3;
        let err = check_embedding_shape(&bad).unwrap_err();
        assert!(err.contains("dimensions 3 != vector length 2"), "{err}");
    }

    // C7 input-gate tests.

    fn valid_request() -> EmbedRequest {
        EmbedRequest { chunk_id: "c1".into(), text: "hello world".into() }
    }

    #[test]
    fn c7_valid_request_passes_unchanged() {
        let req = valid_request();
        assert!(validate_embed_request(&req).is_ok());
        assert_eq!(req, valid_request(), "validation is pure: input unchanged");
    }

    #[test]
    fn c7_empty_chunk_id_rejected() {
        let req = EmbedRequest { chunk_id: String::new(), ..valid_request() };
        let err = validate_embed_request(&req).unwrap_err();
        assert_eq!(err, BoundaryViolation::EmptyString { field: "chunk_id" });
        assert!(err.to_string().starts_with("embed-input:"), "{err}");
    }

    #[test]
    fn c7_empty_and_blank_text_rejected() {
        for text in ["", "   ", "\n\t "] {
            let req = EmbedRequest { text: text.into(), ..valid_request() };
            let err = validate_embed_request(&req).unwrap_err();
            assert_eq!(err, BoundaryViolation::EmptyString { field: "text" });
            assert!(err.to_string().starts_with("embed-input:"), "{err}");
        }
    }

    #[test]
    fn c7_oversize_text_rejected() {
        let req = EmbedRequest {
            text: "x".repeat(MAX_JSON_BYTES + 1),
            ..valid_request()
        };
        let err = validate_embed_request(&req).unwrap_err();
        assert_eq!(
            err,
            BoundaryViolation::Oversize {
                field: "text",
                bytes: MAX_JSON_BYTES + 1,
                max: MAX_JSON_BYTES
            }
        );
        assert!(err.to_string().contains("embed-input"), "{err}");
    }

    /// Records every chunk id it receives, then delegates to FakeProvider.
    struct RecordingProvider {
        inner: FakeProvider,
        seen: std::sync::Mutex<Vec<String>>,
    }
    impl EmbedProvider for RecordingProvider {
        fn provider_id(&self) -> &str {
            "fake-test"
        }
        fn model_id(&self) -> &str {
            "fake-test-model"
        }
        fn embed_batch(&self, items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
            self.seen
                .lock()
                .unwrap()
                .extend(items.iter().map(|r| r.chunk_id.clone()));
            self.inner.embed_batch(items)
        }
    }

    #[test]
    fn c7_invalid_requests_quarantine_and_never_reach_provider() {
        let run_dir = unique_temp_dir("c7gate");
        let host = test_host(&run_dir);
        let chunks = vec![
            Chunk {
                chunk_id: "good".into(),
                source_id: "s1".into(),
                text: "real chunk text".into(),
                byte_range: (0, 10),
                chunk_size: 2000,
            },
            Chunk {
                chunk_id: "empty-text".into(),
                source_id: "s1".into(),
                text: String::new(),
                byte_range: (0, 0),
                chunk_size: 2000,
            },
            Chunk {
                chunk_id: "blank-text".into(),
                source_id: "s1".into(),
                text: "   ".into(),
                byte_range: (0, 3),
                chunk_size: 2000,
            },
            Chunk {
                chunk_id: "huge-text".into(),
                source_id: "s1".into(),
                text: "x".repeat(MAX_JSON_BYTES + 1),
                byte_range: (0, 10),
                chunk_size: 2000,
            },
            Chunk {
                chunk_id: String::new(),
                source_id: "s1".into(),
                text: "no id at all".into(),
                byte_range: (0, 10),
                chunk_size: 2000,
            },
        ];
        let provider = RecordingProvider {
            inner: FakeProvider::new(4),
            seen: std::sync::Mutex::new(Vec::new()),
        };
        let run = run_embed(
            &host,
            &test_config("run-c7-gate-1"),
            &organelle_core_adapter::flow_context(),
            &provider,
            &chunks,
        )
        .expect("gated run completes");
        assert_eq!(run.chunks_in, 5);
        assert_eq!(run.outcomes.len(), 1, "only the valid chunk embeds");
        assert_eq!(run.outcomes[0].chunk_id, "good");
        assert_eq!(run.quarantined.len(), 4, "all four invalid chunks quarantine");
        assert!(run.rejected.is_empty());
        assert!(run.failed.is_empty());
        assert!(run.accounting_holds());
        assert!(run.receipt.verify());
        for q in &run.quarantined {
            assert!(q.reason.starts_with("embed-input:"), "{}", q.reason);
            assert_eq!(q.dimensions, 0, "no vector was ever produced");
            assert!(!q.vector_id.is_empty(), "quarantine carries the D21 vector id");
        }
        let reasons: Vec<&str> =
            run.quarantined.iter().map(|q| q.reason.as_str()).collect();
        assert!(reasons.iter().any(|r| r.contains("`text`")), "{reasons:?}");
        assert!(reasons.iter().any(|r| r.contains("`chunk_id`")), "{reasons:?}");
        assert!(reasons.iter().any(|r| r.contains("exceeds limit")), "{reasons:?}");
        // The provider saw ONLY the valid chunk — invalid requests
        // never crossed the boundary.
        assert_eq!(*provider.seen.lock().unwrap(), vec!["good".to_string()]);
        let _ = std::fs::remove_dir_all(&run_dir);
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_embed_errors() -> Vec<EmbedError> {
        vec![
            EmbedError::Organelle { unit: "u1", detail: "boom".to_string() },
            EmbedError::Provider("provider down".to_string()),
            EmbedError::DuplicateChunkId("chunk-1".to_string()),
            EmbedError::Json("bad json".to_string()),
        ]
    }

    #[test]
    fn embed_error_suggestion_present() {
        for e in all_embed_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn embed_error_display_has_fix() {
        for e in all_embed_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
