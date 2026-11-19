//! Mapper functions: explicit, tested shape translation for the embed
//! stage.
//!
//! The wiring units are factory-generated ("Do not hand-edit") and are
//! NEVER edited. Translation lives here, in the stage.
//!
//! ## Shapes
//!
//! * `Chunk` (organelle-contracts) → `EmbedRequest` (provider input).
//! * `EmbedResponse` (provider output) + `Chunk` → `Embedding`
//!   (organelle-contracts), with the D21 `vector_id`.
//! * u3's quarantine signal: the unit fails with `OutputInvalid` carrying
//!   a `QuarantineRecord` JSON body; the adapter surfaces it inside a
//!   `failed` error's detail string. The flow extracts the record with
//!   `parse_quarantine_detail` (with a raw-detail fallback — a quarantine
//!   is never lost to a parse failure).
//!
//! ## Divergences (recorded, not fixed)
//!
//! 1. **u1's default dimensions are wrong for production.** u1's
//!    `EmbeddingConfig::default` says `dimensions: 1024`, but the model
//!    actually serving in the working DB
//!    (`nvidia/nemotron-3.5-embed-1b`, config
//!    `nemotron-3.5-embed-1b/passage/float32`) returns 2048-dimensional
//!    vectors (8192-byte f32-LE BLOBs, verified 2026-11-18 against
//!    `work/state-2026-11-18.sqlite`). The stage NEVER uses u1's
//!    default: dimensions come from the provider response, and
//!    `response_to_embedding` fails closed on any mismatch between the
//!    declared dimensions and the vector length.
//! 2. **u1's `vector_id` provider slot says "deterministic".** The stage
//!    mapper takes the provider identity as a parameter (`nvidia` for
//!    the real provider, `fake-test` for tests) instead of copying u1's
//!    hard-coded slot. The FORMAT is u1's verbatim:
//!    `{model}/{provider}/{input_type}/float32:{stable_id(chunk)}`
//!    (D21 boundary; `stable_id` is the contracts JSON-hash of the
//!    whole `Chunk`).

use crate::provider::{EmbedRequest, EmbedResponse};
use organelle_contracts::{try_stable_id, Chunk, Embedding, StableIdError};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// sha256 hex of raw bytes (D1).
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Mapper 1 — chunk to provider request. The text goes verbatim; the
/// provider owns whitespace handling (nv-embed sends `" "` for
/// empty/whitespace-only texts — see `provider.rs`).
pub fn chunk_to_embed_request(chunk: &Chunk) -> EmbedRequest {
    EmbedRequest { chunk_id: chunk.chunk_id.clone(), text: chunk.text.clone() }
}

/// D21 vector id, u1's format verbatim with the provider slot
/// parameterized: `{model}/{provider}/{input_type}/float32:{stable_id(chunk)}`.
/// Fallible (C9): the chunk hash goes through `try_stable_id`, so a
/// serialization failure is a typed [`StableIdError`], never a panic.
pub fn vector_id_for(
    model: &str,
    provider_id: &str,
    input_type: &str,
    chunk: &Chunk,
) -> Result<String, StableIdError> {
    let id = try_stable_id(chunk)?;
    Ok(format!("{model}/{provider_id}/{input_type}/float32:{id}"))
}

/// Mapper 2 — provider response + the chunk it was requested for → a
/// contract `Embedding`. Fail-closed: zero dimensions, a vector whose
/// length disagrees with the declared dimensions, or a response for the
/// wrong chunk is a mapper error (the flow quarantines the chunk, it
/// does not proceed with a malformed embedding).
pub fn response_to_embedding(
    chunk: &Chunk,
    response: &EmbedResponse,
    provider_id: &str,
    input_type: &str,
) -> Result<Embedding, String> {
    if response.chunk_id != chunk.chunk_id {
        return Err(format!(
            "provider response is for chunk {}, expected {}",
            response.chunk_id, chunk.chunk_id
        ));
    }
    if response.dimensions == 0 {
        return Err(format!("chunk {}: provider returned zero dimensions", chunk.chunk_id));
    }
    if response.vector.len() != response.dimensions {
        return Err(format!(
            "chunk {}: provider vector length {} != declared dimensions {}",
            chunk.chunk_id,
            response.vector.len(),
            response.dimensions
        ));
    }
    Ok(Embedding {
        chunk_id: chunk.chunk_id.clone(),
        vector_id: vector_id_for(&response.model, provider_id, input_type, chunk)
            .map_err(|e| e.to_string())?,
        dimensions: response.dimensions,
        vector: response.vector.clone(),
    })
}

/// u3's quarantine record (D9: identity + dimensions + reason, never raw
/// values). Mirrors `assembly::u3::QuarantineRecord` field-for-field so
/// the stage can parse the unit's failure body without depending on the
/// unit's error type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantineRecord {
    pub chunk_id: String,
    pub vector_id: String,
    pub dimensions: usize,
    pub reason: String,
}

/// Mapper 3 — extract u3's quarantine record from an adapter error
/// detail string. The detail looks like:
/// `execute: output validation failed: {"chunk_id":"c1",...}`.
/// The record is the JSON object spanning the first `{` to the last
/// `}`. Returns `None` when no parseable record is present (the caller
/// falls back to recording the raw detail as the reason).
pub fn parse_quarantine_detail(detail: &str) -> Option<QuarantineRecord> {
    let start = detail.find('{')?;
    let end = detail.rfind('}')?;
    if end < start {
        return None;
    }
    serde_json::from_str(&detail[start..=end]).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_chunk() -> Chunk {
        Chunk {
            chunk_id: "c1".into(),
            source_id: "s1".into(),
            text: "hello world".into(),
            byte_range: (0, 11),
            chunk_size: 2000,
        }
    }

    #[test]
    fn chunk_to_request_is_verbatim() {
        let c = sample_chunk();
        let r = chunk_to_embed_request(&c);
        assert_eq!(r.chunk_id, "c1");
        assert_eq!(r.text, "hello world");
    }

    #[test]
    fn vector_id_format_matches_u1() {
        let c = sample_chunk();
        let id =
            vector_id_for("nemotron-3.5-embed-1b", "deterministic", "passage", &c).unwrap();
        // u1's build_embedding produces exactly this string for the
        // same chunk + default config (pinned against the real unit
        // in adapters.rs::u1_vector_id_format_is_pinned).
        assert!(id.starts_with("nemotron-3.5-embed-1b/deterministic/passage/float32:"));
        assert_eq!(id.rsplit(':').next().unwrap().len(), 64);
    }

    #[test]
    fn response_to_embedding_fields() {
        let c = sample_chunk();
        let resp = EmbedResponse {
            chunk_id: "c1".into(),
            vector: vec![0.1, 0.2, 0.3],
            dimensions: 3,
            model: "stub-model".into(),
            prompt_tokens: None,
            neurons: None,
        };
        let e = response_to_embedding(&c, &resp, "nvidia", "passage").unwrap();
        assert_eq!(e.chunk_id, "c1");
        assert_eq!(e.dimensions, 3);
        assert_eq!(e.vector, vec![0.1, 0.2, 0.3]);
        assert!(e.vector_id.starts_with("stub-model/nvidia/passage/float32:"));
    }

    #[test]
    fn response_to_embedding_rejects_wrong_chunk() {
        let c = sample_chunk();
        let resp = EmbedResponse {
            chunk_id: "other".into(),
            vector: vec![0.1],
            dimensions: 1,
            model: "m".into(),
            prompt_tokens: None,
            neurons: None,
        };
        let err = response_to_embedding(&c, &resp, "nvidia", "passage").unwrap_err();
        assert!(err.contains("wrong chunk") || err.contains("expected c1"), "{err}");
    }

    #[test]
    fn response_to_embedding_rejects_dimension_mismatch() {
        let c = sample_chunk();
        let resp = EmbedResponse {
            chunk_id: "c1".into(),
            vector: vec![0.1, 0.2],
            dimensions: 3,
            model: "m".into(),
            prompt_tokens: None,
            neurons: None,
        };
        let err = response_to_embedding(&c, &resp, "nvidia", "passage").unwrap_err();
        assert!(err.contains("!= declared dimensions"), "{err}");
    }

    #[test]
    fn response_to_embedding_rejects_zero_dimensions() {
        let c = sample_chunk();
        let resp =
            EmbedResponse { chunk_id: "c1".into(), vector: vec![], dimensions: 0, model: "m".into(), prompt_tokens: None, neurons: None };
        assert!(response_to_embedding(&c, &resp, "nvidia", "passage").is_err());
    }

    #[test]
    fn parse_quarantine_detail_extracts_record() {
        let detail = "execute: output validation failed: {\"chunk_id\":\"c1\",\"vector_id\":\"v1\",\"dimensions\":3,\"reason\":\"non-finite component at index 2\"}";
        let rec = parse_quarantine_detail(detail).unwrap();
        assert_eq!(
            rec,
            QuarantineRecord {
                chunk_id: "c1".into(),
                vector_id: "v1".into(),
                dimensions: 3,
                reason: "non-finite component at index 2".into(),
            }
        );
    }

    #[test]
    fn parse_quarantine_detail_returns_none_without_json() {
        assert!(parse_quarantine_detail("execute: something broke").is_none());
        assert!(parse_quarantine_detail("").is_none());
        assert!(parse_quarantine_detail("{\"not\": \"a record\"}").is_none());
    }

    /// The mapper's vector_id for a FakeProvider response equals what
    /// u1's own `build_embedding` path would produce for the same
    /// chunk/config, except for the provider slot (which u1 hard-codes
    /// to "deterministic" and the mapper parameterizes). Proves the
    /// format mirror, not just the shape.
    #[test]
    fn mapper_vector_id_mirrors_u1_format() {
        let c = sample_chunk();
        // Same model/provider/input_type as u1's default config; the
        // vector itself is irrelevant (vector_id hashes the chunk,
        // not the vector).
        let resp = EmbedResponse {
            chunk_id: "c1".into(),
            vector: vec![0.1, 0.2, 0.3, 0.4],
            dimensions: 4,
            model: "nemotron-3.5-embed-1b".into(),
            prompt_tokens: None,
            neurons: None,
        };
        let e = response_to_embedding(&c, &resp, "deterministic", "passage").unwrap();
        // u1's execute() on the same chunk produces the same vector_id
        // (its DeterministicProvider uses the same sha256 expansion and
        // the same default config, modulo dimensions).
        use organelle_core::{Organelle as CoreOrganelle, TypedValue};
        let unit = assembly::u1::EmbeddingProviderAbstraction;
        let tv = TypedValue::new(
            organelle_core::TypeRef::new(organelle_core::Layer::Global, "Chunk"),
            serde_json::to_value(&c).unwrap(),
        );
        let unit_out = unit.execute(std::slice::from_ref(&tv)).unwrap();
        let unit_emb: Embedding =
            serde_json::from_value(unit_out[0].data.clone()).unwrap();
        // Same model + provider + input_type + chunk → same vector_id
        // (dimensions differ: u1 defaults to 1024, the fake used 4 —
        // vector_id does not encode dimensions).
        assert_eq!(e.vector_id, unit_emb.vector_id);
        assert_eq!(unit_emb.dimensions, 1024, "u1 default dims pinned: 1024, NOT production 2048");
    }
}
