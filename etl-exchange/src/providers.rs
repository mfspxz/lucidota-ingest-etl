//! Per-provider buckets (WO-FB2-U2 + U3, integrated onto the canonical
//! [`crate::bucket::TokenBucket`]).
//!
//! INTEGRATION RECONCILIATION (see INTEGRATION-LOG.md §3): the factory
//! shipped a different TokenBucket in every unit. U2's bucket used
//! wall-clock `consume()` with no locking, no injectable time, and no
//! `set_limit`; U3's "bucket" stored only a limit record with no token
//! accounting at all. Both are DROPPED. Every constructor here returns
//! the canonical bucket (exact `nvidia_rpm.py` port); only the ceiling,
//! state file, and provenance label differ per provider.
//!
//! Ceiling table:
//!
//! | Bucket        | Ceiling | Provenance | State file |
//! |---------------|---------|------------|------------|
//! | Gemini embed  | 45 RPM  | measured 2026-11-18 (ledger 14828), 45 RPM aggregate | gemini_embed_rpm_state.json |
//! | Gemini chat   | 10 RPM  | measured: 5 rapid calls @2s → 4×200 then 503 | gemini_chat_rpm_state.json |
//! | Mistral embed | 15 RPM  | CONSERVATIVE SEED (status UNKNOWN; see `MISTRAL_SEED_RPM`) | mistral_embed_rpm_state.json |
//! | Cohere embed  | 20 RPM  | CONSERVATIVE SEED (status UNKNOWN; see `COHERE_SEED_RPM`) | cohere_embed_rpm_state.json |
//! | NVIDIA embed  | 39 RPM  | POLICY ceiling (see `bucket::NVIDIA_RPM_CEILING`) | caller-chosen |
//!
//! The Gemini CHAT bucket (10 RPM) and the Gemini EMBED bucket (45 RPM)
//! are DIFFERENT limits for different endpoints — never conflate them,
//! never share a state file between them. The embed bucket's 45 RPM is
//! AGGREGATE across all embed callers on the box: the bucket is the
//! cross-process backstop, per-lane pacing is the per-lane control.

use crate::bucket::{BucketError, StateView, TokenBucket};
use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Gemini EMBED ceiling: 45 RPM aggregate.
/// Provenance: measured 2026-11-18 (ledger 14828).
pub const GEMINI_EMBED_RPM_CEILING: u32 = 45;

/// Gemini CHAT ceiling: 10 RPM.
/// Provenance: measured (5 rapid calls @2s → 4×200 then 503; the
/// brochure 15 RPM was disproven on the wire).
pub const GEMINI_CHAT_RPM_CEILING: u32 = 10;

/// Mistral seed RPM.
///
/// Measured evidence (live lane):
///   * The live lane paces batch32 / pace2 — i.e. one batch every 2 seconds
///     per worker. That is 60 s / 2 s = 30 batches/min per worker IF a single
///     worker runs and no failures occur.
///   * The first 3 workers died at ~1 batch/s = 60 batches/min aggregate.
///     Therefore the true aggregate ceiling is BELOW 60 req/min.
///
/// Arithmetic (working shown):
///   observed kill rate  = 60 req/min (aggregate, 3 workers, ~1 batch/s)
///   proven-sustainable  = 30 req/min (single worker, pace 2 s/batch)
///   safety factor       = 1/2 of proven-sustainable
///   seed                = 30 / 2 = 15 req/min
///
/// 15 RPM sits well under the observed kill rate (60) and at half the
/// single-worker proven-sustainable rate (30). This is a CONSERVATIVE SEED;
/// the true ceiling is UNKNOWN and will be tightened via `record_429`.
pub const MISTRAL_SEED_RPM: u32 = 15;

/// Cohere seed RPM.
///
/// Measured evidence (live lane):
///   * The live lane paces batch96 / pace3 — i.e. one batch every 3 seconds
///     per worker. That is 60 s / 3 s = 20 batches/min per worker.
///
/// Arithmetic (working shown):
///   proven-sustainable  = 20 req/min (single worker, pace 3 s/batch)
///   seed                = 20 req/min (at, not above, the proven rate)
///
/// The seed sits AT the live lane's proven-sustainable rate. This is a
/// CONSERVATIVE STARTING GUESS — the true ceiling is UNKNOWN (the "20 RPM +
/// 1,000 calls/mo" figure is NOT in the ledger or skill and is NEVER baked
/// here as measured). It will be tightened via `set_limit` on the first
/// observed 429.
pub const COHERE_SEED_RPM: u32 = 20;

/// Gemini EMBED bucket: 45 RPM, own state file.
/// Provenance: "measured 2026-11-18 (ledger 14828), 45 RPM aggregate".
pub fn gemini_embed_bucket(state_dir: &Path) -> TokenBucket {
    TokenBucket::new(
        state_dir.join("gemini_embed_rpm_state.json"),
        GEMINI_EMBED_RPM_CEILING,
    )
}

/// Gemini CHAT bucket: 10 RPM, own state file.
/// Provenance: "measured: 5 rapid calls @2s -> 4x200 then 503".
pub fn gemini_chat_bucket(state_dir: &Path) -> TokenBucket {
    TokenBucket::new(
        state_dir.join("gemini_chat_rpm_state.json"),
        GEMINI_CHAT_RPM_CEILING,
    )
}

/// Mistral EMBED bucket, seeded conservatively (15 RPM, status UNKNOWN).
pub fn mistral_embed_bucket(state_dir: &Path) -> TokenBucket {
    TokenBucket::new(
        state_dir.join("mistral_embed_rpm_state.json"),
        MISTRAL_SEED_RPM,
    )
}

/// Cohere EMBED bucket, seeded conservatively (20 RPM, status UNKNOWN).
pub fn cohere_embed_bucket(state_dir: &Path) -> TokenBucket {
    TokenBucket::new(
        state_dir.join("cohere_embed_rpm_state.json"),
        COHERE_SEED_RPM,
    )
}

/// Record an observed 429 against `bucket`, halving the limit (floor 1 RPM).
///
/// ASYMMETRY POLICY: this hook NEVER raises a limit. Raising is a human
/// decision made after a clean observation window; automated code may only
/// tighten. The reason string records the observation and the halving.
pub fn record_429(bucket: &TokenBucket, now: f64) -> Result<StateView, BucketError> {
    let old = bucket.peek(now).rpm_limit;
    let new = (old / 2).max(1);
    let reason = format!("observed 429 at {now}, halved {old} -> {new}");
    bucket.set_limit(new, &reason, now)
}

/// Gemini embed bucket organelle (WO-FB2-U2 membrane).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeminiEmbedBucket;

impl Organelle for GeminiEmbedBucket {
    fn name(&self) -> &str {
        "gemini-embed-bucket"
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
        vec![TypeRef::new(Layer::Global, "GeminiEmbedBucket")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let _text = inputs[0]
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        let state_dir = PathBuf::from("/tmp/organelle_state");
        if !state_dir.exists() {
            std::fs::create_dir_all(&state_dir)
                .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;
        }

        let bucket = gemini_embed_bucket(&state_dir);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        let (allowed, _) = bucket
            .acquire(1.0, now)
            .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;

        if !allowed {
            return Err(OrganelleError::ExecutionFailed(
                "Rate limit exceeded: Gemini Embed 45 RPM".into(),
            ));
        }

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "GeminiEmbedBucket"),
            serde_json::json!("allowed"),
        )])
    }
}

/// Mistral + Cohere buckets organelle (WO-FB2-U3 membrane).
///
/// NO Mistral/Cohere limiter exists anywhere in the estate (zero provider
/// code — the only mentions are provider-name strings in three test
/// wordlists). NO measured RPM ceiling exists for either. This unit seeds
/// both buckets CONSERVATIVELY and relies on `set_limit` tightening on
/// observed 429s.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MistralCohereBuckets;

impl Organelle for MistralCohereBuckets {
    fn name(&self) -> &str {
        "mistral-cohere-buckets"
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
        vec![TypeRef::new(Layer::Global, "MistralCohereBuckets")]
    }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected 1 input, got {}",
                inputs.len()
            )));
        }
        let state_dir_str = inputs[0]
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;
        let state_dir = Path::new(state_dir_str);

        let mistral = mistral_embed_bucket(state_dir);
        let cohere = cohere_embed_bucket(state_dir);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();

        let payload = serde_json::json!({
            "mistral": {
                "provider": "mistral",
                "limit_rpm": mistral.peek(now).rpm_limit,
                "seed_rpm": MISTRAL_SEED_RPM,
            },
            "cohere": {
                "provider": "cohere",
                "limit_rpm": cohere.peek(now).rpm_limit,
                "seed_rpm": COHERE_SEED_RPM,
            },
        });

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "MistralCohereBuckets"),
            payload,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn tmp_dir(tag: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir()
            .join(format!("etl_exchange_providers_{tag}_{}_{}", std::process::id(), n));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn limit_reason_of(bucket: &TokenBucket) -> Option<String> {
        let raw = std::fs::read_to_string(&bucket.state_path).ok()?;
        let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
        v.get("limit_reason").and_then(|r| r.as_str()).map(|s| s.to_string())
    }

    #[test]
    fn membrane_smoke() {
        let g = GeminiEmbedBucket;
        let _ = (g.name(), g.layer(), g.mutation_class());
        let m = MistralCohereBuckets;
        assert_eq!(m.name(), "mistral-cohere-buckets");
        assert!(matches!(m.layer(), Layer::Global));
        assert!(matches!(m.mutation_class(), MutationClass::ReadOnly));
        assert_eq!(m.inputs().len(), 1);
        assert_eq!(m.outputs().len(), 1);
        assert_eq!(m.inputs()[0].name, "Text");
        assert_eq!(m.outputs()[0].name, "MistralCohereBuckets");
    }

    #[test]
    fn gemini_buckets_independent_ceilings() {
        let dir = tmp_dir("gemini");
        let embed = gemini_embed_bucket(&dir);
        let chat = gemini_chat_bucket(&dir);
        assert_ne!(embed.state_path, chat.state_path);

        // Embed: 45 allowed, 46th denied.
        for i in 0..45 {
            let (ok, _) = embed.acquire(1.0, 1000.0).unwrap();
            assert!(ok, "embed call {} should be allowed", i + 1);
        }
        let (ok, _) = embed.acquire(1.0, 1000.0).unwrap();
        assert!(!ok, "embed call 46 should be denied");

        // Chat is independent: still full at 10.
        for i in 0..10 {
            let (ok, _) = chat.acquire(1.0, 1000.0).unwrap();
            assert!(ok, "chat call {} should be allowed", i + 1);
        }
        let (ok, _) = chat.acquire(1.0, 1000.0).unwrap();
        assert!(!ok, "chat call 11 should be denied");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gemini_embed_refills_after_a_minute() {
        let dir = tmp_dir("refill");
        let bucket = gemini_embed_bucket(&dir);
        for _ in 0..45 {
            assert!(bucket.acquire(1.0, 0.0).unwrap().0);
        }
        assert!(!bucket.acquire(1.0, 0.0).unwrap().0);
        // 60 s later the bucket is full again.
        let view = bucket.peek(60.0);
        assert_eq!(view.tokens_available, 45.0);
        for _ in 0..45 {
            assert!(bucket.acquire(1.0, 60.0).unwrap().0);
        }
        assert!(!bucket.acquire(1.0, 60.0).unwrap().0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn seeds_are_documented_constants() {
        assert_eq!(MISTRAL_SEED_RPM, 15);
        assert_eq!(COHERE_SEED_RPM, 20);
        assert_eq!(GEMINI_EMBED_RPM_CEILING, 45);
        assert_eq!(GEMINI_CHAT_RPM_CEILING, 10);
    }

    #[test]
    fn mistral_cohere_buckets_seeded_with_constants() {
        let dir = tmp_dir("seeds");
        let m = mistral_embed_bucket(&dir);
        let c = cohere_embed_bucket(&dir);
        assert_ne!(m.state_path, c.state_path);
        assert_eq!(m.peek(0.0).rpm_limit, MISTRAL_SEED_RPM);
        assert_eq!(c.peek(0.0).rpm_limit, COHERE_SEED_RPM);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_429_halves_ladder() {
        let dir = tmp_dir("halving");
        let b = cohere_embed_bucket(&dir);
        assert_eq!(b.peek(0.0).rpm_limit, 20);

        let v = record_429(&b, 1.0).unwrap();
        assert_eq!(v.rpm_limit, 10);
        assert!(limit_reason_of(&b).unwrap().contains("halved 20 -> 10"));

        let v = record_429(&b, 2.0).unwrap();
        assert_eq!(v.rpm_limit, 5);
        assert!(limit_reason_of(&b).unwrap().contains("halved 10 -> 5"));

        let v = record_429(&b, 3.0).unwrap();
        assert_eq!(v.rpm_limit, 2);
        assert!(limit_reason_of(&b).unwrap().contains("halved 5 -> 2"));

        let v = record_429(&b, 4.0).unwrap();
        assert_eq!(v.rpm_limit, 1);
        assert!(limit_reason_of(&b).unwrap().contains("halved 2 -> 1"));

        // Floor at 1.
        let v = record_429(&b, 5.0).unwrap();
        assert_eq!(v.rpm_limit, 1);
        assert!(limit_reason_of(&b).unwrap().contains("halved 1 -> 1"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_429_never_raises() {
        let dir = tmp_dir("never_raise");
        let b = mistral_embed_bucket(&dir);
        let start = b.peek(0.0).rpm_limit;
        let mut prev = start;
        for i in 0..10 {
            let v = record_429(&b, i as f64).unwrap();
            assert!(v.rpm_limit <= prev, "record_429 raised limit");
            prev = v.rpm_limit;
        }
        assert!(prev <= start);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn buckets_are_independent() {
        let dir = tmp_dir("independent");
        let mistral = mistral_embed_bucket(&dir);
        let cohere = cohere_embed_bucket(&dir);

        assert_eq!(mistral.peek(0.0).rpm_limit, MISTRAL_SEED_RPM);
        assert_eq!(cohere.peek(0.0).rpm_limit, COHERE_SEED_RPM);

        // Tighten mistral only.
        record_429(&mistral, 1.0).unwrap();
        assert_eq!(mistral.peek(1.0).rpm_limit, MISTRAL_SEED_RPM / 2);

        // Cohere on disk is unchanged.
        let cohere_reloaded = cohere_embed_bucket(&dir);
        assert_eq!(cohere_reloaded.peek(1.0).rpm_limit, COHERE_SEED_RPM);

        // And mistral reload reflects the tightened value.
        let mistral_reloaded = mistral_embed_bucket(&dir);
        assert_eq!(mistral_reloaded.peek(1.0).rpm_limit, MISTRAL_SEED_RPM / 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn execute_emits_bucket_state() {
        let dir = tmp_dir("execute");
        let o = MistralCohereBuckets;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(dir.to_string_lossy()),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "MistralCohereBuckets");
        let v = &out[0].data;
        assert_eq!(v["mistral"]["limit_rpm"], MISTRAL_SEED_RPM);
        assert_eq!(v["cohere"]["limit_rpm"], COHERE_SEED_RPM);
        assert_eq!(v["mistral"]["seed_rpm"], MISTRAL_SEED_RPM);
        assert_eq!(v["cohere"]["seed_rpm"], COHERE_SEED_RPM);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn execute_rejects_non_string() {
        let o = MistralCohereBuckets;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(42),
        );
        let err = o.execute(&[input]).unwrap_err();
        assert!(matches!(err, OrganelleError::ExecutionFailed(_)));
    }
}
