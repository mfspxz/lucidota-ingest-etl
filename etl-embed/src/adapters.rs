//! Adapted phase-9 units: the eight wiring units (WO-100–107) wrapped in
//! `CoreAdapter` for the organelle-host production path.
//!
//! Mutation class is EXPLICIT per unit. All eight units declare ReadOnly
//! and a grep of every unit's source (2026-11-18) found NO filesystem or
//! DB writes — no mutation lie in phase 9 (see INTEGRATION-NOTE.md §5).
//! Every adapter is therefore ReadOnly with no capability gate.
//!
//! Flow roles (the important part — adaptation is NOT endorsement):
//!
//! * u1 EmbeddingProviderAbstraction (WO-100) — adapted, NOT called by
//!   the flow. Its `execute()` runs a `DeterministicProvider` (sha256
//!   fake vectors, provider slot "deterministic", default dims 1024 vs
//!   production 2048). Real embedding goes through the stage's
//!   injectable `EmbedProvider` (`provider.rs`); u1's test double is
//!   reused only inside `FakeProvider` for tests.
//! * u2 EmbeddingIdentity (WO-101) — called. Real passthrough (D21
//!   identity attestation).
//! * u3 EmbeddingValidation (WO-102) — called. Real validation
//!   (dimensions, finite floats); failures quarantine per D9.
//! * u4 EmbeddingRetries (WO-103) — adapted, NOT called by the flow.
//!   Its retry loop is SIMULATED against mock rules keyed on chunk_id
//!   substrings ("422" → permanent failure, "transient" → exhausted
//!   retries). Calling it would spuriously fail real chunks whose ids
//!   contain those substrings. Real retry policy lives in the stage
//!   (`provider::backoff_for` + the flow's retry loop).
//! * u5 Fts5Indexing (WO-104) — called as a shape gate (non-empty
//!   chunk_id, dimensions == vector length). Its in-memory `FtsIndex`
//!   is discarded per call and its derived text (`"chunk:<id>"`) is NOT
//!   real chunk text — the real FTS5 write is etl-stage's DB work.
//! * u6 VectorAdapter (WO-105) — called as a passthrough shape gate.
//!   Its sqlite-vec compatibility check is SIMULATED (always passes);
//!   the real check is a Phase C rebuild (Child D). The flow treats u6
//!   as a type check only and claims no compatibility verification.
//! * u7 IndexConsistencyChecks (WO-106) — adapted here, called by
//!   etl-stage with real post-write index sets. The embed flow cannot
//!   call it meaningfully: FTS/vector sets do not exist until etl-stage
//!   writes them (a bare call is trivially consistent — noise, not a
//!   check). etl-stage adapts phase-9 u7 separately for its own flow.
//! * u8 RetrievalEvaluation (WO-107) — adapted, NOT called by the flow.
//!   Its evaluation is SIMULATED and its `Batch` carries the literal
//!   `manifest_hash: "simulated-manifest-hash"`. A fake batch must never
//!   enter a receipt chain. Real retrieval evaluation is a Phase C
//!   rebuild (Child D); the stage's real batch/receipt is `receipt.rs`.
//!
//! Codons are 2 lowercase alphanumeric chars, unique within this crate.

use organelle_core::{MutationClass as CoreMutation, Organelle as CoreOrganelle};
use organelle_core_adapter::{CoreAdapter, OP_EXECUTE};
use organelle_host::{CallContext, HostRef, Organelle as HostOrganelle, OrganelleError};
use serde_json::Value;

/// The eight adapted phase-9 units, by role (not a Vec — the flow calls
/// each by name, and a positional mix-up would be silent).
pub struct AdaptedPhase9 {
    pub provider_abstraction: CoreAdapter,
    pub identity: CoreAdapter,
    pub validation: CoreAdapter,
    pub retries: CoreAdapter,
    pub fts_indexing: CoreAdapter,
    pub vector_adapter: CoreAdapter,
    pub consistency: CoreAdapter,
    pub retrieval_eval: CoreAdapter,
}

fn adapt(unit: Box<dyn CoreOrganelle>, codon: &str) -> CoreAdapter {
    CoreAdapter::from_unit(unit, codon, CoreMutation::ReadOnly, None)
}

/// Wrap the eight real phase-9 units, all ReadOnly (verified: no unit
/// writes — see module docs).
pub fn adapted_phase9() -> AdaptedPhase9 {
    AdaptedPhase9 {
        provider_abstraction: adapt(Box::new(assembly::u1::EmbeddingProviderAbstraction), "ep"),
        identity: adapt(Box::new(assembly::u2::EmbeddingIdentity), "ei"),
        validation: adapt(Box::new(assembly::u3::EmbeddingValidation), "ev"),
        retries: adapt(Box::new(assembly::u4::EmbeddingRetries), "er"),
        fts_indexing: adapt(Box::new(assembly::u5::Fts5Indexing), "ft"),
        vector_adapter: adapt(Box::new(assembly::u6::VectorAdapter), "va"),
        consistency: adapt(Box::new(assembly::u7::IndexConsistencyChecks), "ic"),
        retrieval_eval: adapt(Box::new(assembly::u8::RetrievalEvaluation), "re"),
    }
}

/// Call one adapted unit's `execute` op under the given context, with
/// the real host as the HostRef (adapted units are pure and must never
/// need a host service — the host is passed for protocol uniformity).
pub fn call_unit(
    adapter: &CoreAdapter,
    ctx: &CallContext,
    host: &dyn HostRef,
    input: Value,
) -> Result<Value, OrganelleError> {
    adapter.handle(ctx, host, OP_EXECUTE, input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Embedding;
    use organelle_manifest::{validate_manifest_json, MutationClass as ManifestMutation};

    fn all_adapters(a: &AdaptedPhase9) -> Vec<&CoreAdapter> {
        vec![
            &a.provider_abstraction,
            &a.identity,
            &a.validation,
            &a.retries,
            &a.fts_indexing,
            &a.vector_adapter,
            &a.consistency,
            &a.retrieval_eval,
        ]
    }

    fn sample_embedding(chunk_id: &str) -> Embedding {
        Embedding {
            chunk_id: chunk_id.to_string(),
            vector_id: "m/nvidia/passage/float32:abc".to_string(),
            dimensions: 3,
            vector: vec![0.1, 0.2, 0.3],
        }
    }

    #[test]
    fn all_eight_manifests_validate() {
        let a = adapted_phase9();
        for adapter in all_adapters(&a) {
            let v = serde_json::to_value(adapter.manifest()).unwrap();
            validate_manifest_json(&v).expect("adapter manifest validates");
        }
    }

    #[test]
    fn all_eight_adapted_as_readonly_with_no_gate() {
        // Pinned: no phase-9 unit writes (grep-verified 2026-11-18).
        // If a unit ever gains a write, this test names the change and
        // the adapter must be corrected like u4 in etl-custody.
        let a = adapted_phase9();
        for adapter in all_adapters(&a) {
            let m = adapter.manifest();
            assert_eq!(
                m.authority.mutation_class,
                ManifestMutation::ReadOnly,
                "{} must stay ReadOnly",
                m.name
            );
            assert_eq!(m.authority.required_capability, None, "{}", m.name);
        }
    }

    #[test]
    fn codons_are_unique() {
        let a = adapted_phase9();
        let mut codons: Vec<String> =
            all_adapters(&a).iter().map(|x| x.manifest().codon).collect();
        codons.sort();
        codons.dedup();
        assert_eq!(codons.len(), 8);
    }

    /// Pin: u1's execute produces DETERMINISTIC FAKE vectors (provider
    /// slot "deterministic", 1024 dims). This is why the flow never
    /// calls u1 for real embeddings.
    #[test]
    fn u1_executes_deterministic_fake_vectors() {
        use organelle_core::{Organelle as CoreOrganelle, TypedValue};
        let unit = assembly::u1::EmbeddingProviderAbstraction;
        let chunk = organelle_contracts::Chunk {
            chunk_id: "c1".into(),
            source_id: "s1".into(),
            text: "hello".into(),
            byte_range: (0, 5),
            chunk_size: 2000,
        };
        let tv = TypedValue::new(
            organelle_core::TypeRef::new(organelle_core::Layer::Global, "Chunk"),
            serde_json::to_value(&chunk).unwrap(),
        );
        let out = unit.execute(std::slice::from_ref(&tv)).unwrap();
        let emb: Embedding = serde_json::from_value(out[0].data.clone()).unwrap();
        assert!(emb.vector_id.contains("/deterministic/"), "{}", emb.vector_id);
        assert_eq!(emb.dimensions, 1024, "u1 default dims are 1024, NOT production 2048");
    }

    /// Pin: u4's mock fails chunks whose ids contain "422"/"transient".
    /// This is why the flow never calls u4: real chunk ids are hashes
    /// and unknowable substrings must not decide retries.
    #[test]
    fn u4_mock_fails_on_chunk_id_substrings() {
        use organelle_core::{Organelle as CoreOrganelle, TypedValue};
        let unit = assembly::u4::EmbeddingRetries;
        for (id, needle) in [("chunk_422", "Permanent"), ("chunk_transient", "Retries exhausted")] {
            let emb = sample_embedding(id);
            let tv = TypedValue::new(
                organelle_core::TypeRef::new(organelle_core::Layer::Global, "Embedding"),
                serde_json::to_value(&emb).unwrap(),
            );
            let err = unit.execute(std::slice::from_ref(&tv)).unwrap_err();
            assert!(format!("{err}").contains(needle), "{err}");
        }
        // And a clean id passes — the mock keys ONLY on substrings.
        let emb = sample_embedding("clean-chunk");
        let tv = TypedValue::new(
            organelle_core::TypeRef::new(organelle_core::Layer::Global, "Embedding"),
            serde_json::to_value(&emb).unwrap(),
        );
        assert!(unit.execute(std::slice::from_ref(&tv)).is_ok());
    }

    /// Pin: u8's Batch carries a literal simulated manifest hash. This
    /// is why the flow never calls u8: a fake batch must never enter a
    /// receipt chain.
    #[test]
    fn u8_batch_carries_simulated_manifest_hash() {
        use organelle_core::{Organelle as CoreOrganelle, TypedValue};
        let unit = assembly::u8::RetrievalEvaluation;
        let emb = sample_embedding("c1");
        let tv = TypedValue::new(
            organelle_core::TypeRef::new(organelle_core::Layer::Global, "Embedding"),
            serde_json::to_value(&emb).unwrap(),
        );
        let out = unit.execute(std::slice::from_ref(&tv)).unwrap();
        let batch: organelle_contracts::Batch =
            serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(batch.manifest_hash, "simulated-manifest-hash");
    }

    /// Pin: u3 quarantines a "NaN"-string component through the ADAPTER
    /// (not just the raw unit) — the flow's quarantine path depends on
    /// the adapter surfacing the unit's OutputInvalid detail.
    #[test]
    fn u3_quarantine_surfaces_through_adapter() {
        let a = adapted_phase9();
        let run_dir = std::env::temp_dir()
            .join(format!("etl_embed_u3_{}", std::process::id()));
        let host = organelle_core_adapter::build_host(&run_dir).unwrap();
        let input = serde_json::json!({
            "chunk_id": "c1",
            "vector_id": "v1",
            "dimensions": 2,
            "vector": [0.1, "NaN"]
        });
        let err = call_unit(
            &a.validation,
            &organelle_core_adapter::flow_context(),
            host.as_ref(),
            input,
        )
        .unwrap_err();
        // The raw message (unescaped JSON) — the Debug format would
        // escape the quotes and break record parsing.
        let detail = err.message.clone();
        assert!(detail.contains("non-finite"), "{detail}");
        assert!(detail.contains("\"chunk_id\":\"c1\""), "{detail}");
        // And the mapper parses it back into a record.
        let rec = crate::mappers::parse_quarantine_detail(&detail).expect("parses");
        assert_eq!(rec.chunk_id, "c1");
        assert_eq!(rec.dimensions, 2);
        let _ = std::fs::remove_dir_all(&run_dir);
    }
}
