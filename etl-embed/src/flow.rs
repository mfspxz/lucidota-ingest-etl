//! The embed flow: chunks → provider → identity → validation →
//! index gates, with a sealed run receipt.
//!
//! Flow per chunk:
//! `provider.embed_batch → mapper (D21 vector_id) → u2 identity → u3
//! validation → u5 FTS gate → u6 vector-adapter gate → outcome`.
//! u1/u4/u8 are NOT in this path (see `adapters`); u7 is owned by
//! etl-stage (it needs post-write index sets).
//!
//! Accounting identity (run level):
//! `chunks_in = embedded + quarantined + rejected + failed_retryable`.
//! Every input chunk lands in exactly one bucket, with its reason
//! recorded. A hard error (provider client broken, unit contract
//! violation, duplicate input chunk ids) aborts the RUN with an Err —
//! no partial run is ever returned as success.
//!
//! Outage behavior: a `Retryable` provider failure exhausts the
//! configured retry budget (WO-120 backoff) and then records the whole
//! batch's chunks as failed-retryable. The run still completes and
//! seals its receipt. A failed run is resumable: re-running the same
//! chunks re-embeds only what failed (the caller filters on the failed
//! list; the flow itself is stateless).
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
use crate::receipt::{EmbedReceipt, StageReceipt};
use organelle_contracts::{Chunk, Embedding};
use organelle_host::{CallContext, Host, OrganelleError};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use thiserror::Error;

/// Hard errors: abort the run. Per-chunk faults are quarantines,
/// rejections, or retryable failures — not errors (see `EmbedRun`).
#[derive(Debug, Error)]
pub enum EmbedError {
    #[error("organelle error in {unit}: {detail}")]
    Organelle {
        unit: &'static str,
        /// Debug-formatted at construction: OrganelleError does not
        /// implement std::error::Error, so thiserror cannot hold it
        /// as a #[source].
        detail: String,
    },
    #[error("provider client failure: {0}")]
    Provider(String),
    #[error("duplicate chunk_id in embed input: {0}")]
    DuplicateChunkId(String),
    #[error("json error: {0}")]
    Json(String),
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

    let batch_size = config.batch_size.max(1);
    for batch in chunks.chunks(batch_size) {
        let requests: Vec<EmbedRequest> =
            batch.iter().map(chunk_to_embed_request).collect();
        match embed_with_retries(provider, config, &requests) {
            Ok(BatchOutcome { embedded, rejected: batch_rejected }) => {
                rejected.extend(batch_rejected);
                for resp in embedded {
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
                                ),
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
    let receipts = vec![
        StageReceipt::new("embed", "genesis", &embed_hash, chunks.len() as u64, embedded_ids.len() as u64),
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

/// The two ways the retry loop can end without an outcome: the batch
/// exhausted its retry budget (`Failed`, recorded per chunk), or the
/// provider client is broken (`Permanent`, aborts the run — a broken
/// client must never masquerade as an outage).
enum RetryOutcome {
    Failed(FailedBatch),
    Permanent(String),
}

/// Call the provider with the WO-120 retry loop. `Retryable` failures
/// retry with backoff; `Permanent` failures are a hard run error (the
/// provider client is broken, not the input).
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
        }
    }
    Err(RetryOutcome::Failed(FailedBatch { reason: last_detail, attempts: max_attempts }))
}

/// The outcome of pushing one embedding through u2 → u3 → u5 → u6.
/// A u3 validation failure is a quarantine; anything else is a hard
/// run error.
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
    // u6 vector-adapter shape gate (its compat check is simulated).
    let v = call_unit(
        &adapters.vector_adapter,
        ctx,
        host.as_ref(),
        serde_json::to_value(&emb).map_err(|e| hard(EmbedError::Json(e.to_string())))?,
    )
    .map_err(|e| hard(org_err("u6-vector-adapter", e)))?;
    let emb: Embedding =
        serde_json::from_value(v).map_err(|e| {
            hard(EmbedError::Json(format!("u6 output is not an Embedding: {e}")))
        })?;
    Ok(emb)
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
        etl_host::build_host(run_dir).expect("build host")
    }

    fn test_config(run_id: &str) -> EmbedConfig {
        EmbedConfig {
            run_id: run_id.to_string(),
            input_type: "passage".to_string(),
            batch_size: 24,
            max_attempts: 3,
            base_backoff_ms: 0,
            max_backoff_ms: 0,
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
            &etl_host::flow_context(),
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
            &etl_host::flow_context(),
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
            &etl_host::flow_context(),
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
            &etl_host::flow_context(),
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
            &etl_host::flow_context(),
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
            &etl_host::flow_context(),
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
            &etl_host::flow_context(),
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
            &etl_host::flow_context(),
            &FakeProvider::new(4),
            &[],
        )
        .expect("empty run completes");
        assert_eq!(run.chunks_in, 0);
        assert!(run.accounting_holds());
        assert!(run.receipt.verify());
        let _ = std::fs::remove_dir_all(&run_dir);
    }
}
