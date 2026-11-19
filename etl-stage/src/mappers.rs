//! Mapper functions: explicit, tested shape translation for the
//! staging stage.
//!
//! The wiring units are factory-generated ("Do not hand-edit") and are
//! NEVER edited. Translation lives here, in the stage.
//!
//! ## Shapes
//!
//! * `Embedding` + chunk text + source identity → `DbEmbeddingRow`
//!   (f32-LE vector BLOB, caller-supplied `source_hash`).
//! * Staged `Embedding`s → krx-etl `Record`s (WO-111 library adoption:
//!   `id = chunk_id`, payload = the embedding JSON), evaluated by the
//!   REAL `krx_etl::checks::Check::evaluate` — not a re-implementation.
//! * `Batch` + changed sources/artifacts → u7 invalidation envelope;
//!   `Batch` + deletion events → u9 propagation envelope;
//!   `Embedding` + index sets → phase-9 u7 consistency payload.
//!
//! ## The krx-etl Record mapping (WO-111, read the source first)
//!
//! krx-etl's `Check::evaluate` runs over `&[Record]` where `Record` is
//! `{id, payload}`. `Record::new` derives `id` as the blake2b hash of
//! the canonical payload — two embeddings with the SAME chunk_id but
//! different vectors would get DIFFERENT ids, so `NoDuplicateIds` over
//! `Record::new` values would NOT catch a chunk_id collision. The stage
//! therefore constructs `Record`s directly (`id = chunk_id`, payload =
//! embedding JSON — both fields are `pub`), so `NoDuplicateIds` means
//! "no duplicate chunk ids" and `RequiredFields` checks the embedding
//! payload's top-level fields. The check LOGIC is krx-etl's; only the
//! record construction is ETL-side. Verified against
//! `~/workspace/krampus-express/krx-etl/src/checks.rs` 2026-11-18
//! (Phase B, WO-111).

use crate::db::DbEmbeddingRow;
use krx_etl::checks::{Check, CheckResult};
use krx_etl::stage::Record;
use organelle_contracts::{Batch, Embedding};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// sha256 hex of raw bytes (D1).
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Encode f32s as little-endian bytes (the production vector BLOB
/// format: 2048 dims → 8192 bytes, verified 2026-11-18).
pub fn f32_le_bytes(vector: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vector.len() * 4);
    for v in vector {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Decode a little-endian f32 BLOB. Fails closed on a length that is
/// not a multiple of 4 (a truncated or corrupt BLOB is never silently
/// truncated to fit).
pub fn bytes_to_f32_le(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "vector BLOB length {} is not a multiple of 4",
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Mapper 1 — staged embedding → DB row. `source_hash` is
/// caller-supplied (custody's `SourceDoc.content_hash`, sha256 of the
/// SOURCE bytes — NOT the chunk sha256; see `db.rs`). `created_at` is
/// caller-supplied (deterministic replay — the mapper never reads the
/// wall clock).
#[allow(clippy::too_many_arguments)]
pub fn embedding_to_db_row(
    emb: &Embedding,
    model: &str,
    config: &str,
    source_hash: &str,
    created_at: &str,
) -> Result<DbEmbeddingRow, String> {
    if emb.dimensions != emb.vector.len() {
        return Err(format!(
            "chunk {}: dimensions {} != vector length {}",
            emb.chunk_id,
            emb.dimensions,
            emb.vector.len()
        ));
    }
    if emb.vector.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "chunk {}: non-finite vector component (should have quarantined in etl-embed)",
            emb.chunk_id
        ));
    }
    Ok(DbEmbeddingRow {
        chunk_id: emb.chunk_id.clone(),
        model: model.to_string(),
        dimensions: emb.dimensions,
        config: config.to_string(),
        source_hash: source_hash.to_string(),
        vector_blob: f32_le_bytes(&emb.vector),
        created_at: created_at.to_string(),
    })
}

/// Mapper 2 — staged embeddings → krx-etl records for WO-111 checks.
/// `id = chunk_id` (NOT `Record::new`'s payload hash — see module
/// docs); payload = the embedding JSON.
pub fn embeddings_to_krx_records(embeddings: &[Embedding]) -> Result<Vec<Record>, String> {
    let mut out = Vec::with_capacity(embeddings.len());
    for e in embeddings {
        let payload = serde_json::to_value(e)
            .map_err(|err| format!("embedding {} does not serialize: {err}", e.chunk_id))?;
        out.push(Record { id: e.chunk_id.clone(), payload });
    }
    Ok(out)
}

/// Mapper 3 — run the REAL krx-etl checks over staged records
/// (WO-111, adopted as a library): row-count bounds, no duplicate ids,
/// required embedding fields. Returns the per-check results; the caller
/// fails closed when any result has `passed == false`.
pub fn run_krx_checks(
    records: &[Record],
    min_rows: usize,
    max_rows: usize,
) -> Vec<CheckResult> {
    let checks = vec![
        Check::RowCountBounds { min: min_rows, max: max_rows },
        Check::NoDuplicateIds,
        Check::RequiredFields(vec![
            "chunk_id".to_string(),
            "vector_id".to_string(),
            "dimensions".to_string(),
            "vector".to_string(),
        ]),
    ];
    checks.iter().map(|c| c.evaluate(records)).collect()
}

/// One artifact reference for u7 selective invalidation (mirrors
/// `assembly_phase10::u7::ArtifactRef` field-for-field).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ArtifactRef {
    pub kind: String,
    pub id: String,
    pub source_id: String,
}

/// Mapper 4 — batch + changed sources + artifact inventory → u7's
/// envelope input (the contract `Batch` fields plus `changed_sources`
/// and `artifacts`, which u7 reads from the raw payload).
pub fn invalidation_envelope(
    batch: &Batch,
    changed_sources: &[String],
    artifacts: &[ArtifactRef],
) -> Result<Value, String> {
    let mut v = serde_json::to_value(batch)
        .map_err(|e| format!("batch does not serialize: {e}"))?;
    let obj = v.as_object_mut().ok_or("batch JSON is not an object")?;
    obj.insert(
        "changed_sources".to_string(),
        serde_json::to_value(changed_sources)
            .map_err(|e| format!("changed sources do not serialize: {e}"))?,
    );
    obj.insert(
        "artifacts".to_string(),
        serde_json::to_value(artifacts)
            .map_err(|e| format!("artifacts do not serialize: {e}"))?,
    );
    Ok(v)
}

/// One deletion event for u9 deletion propagation (mirrors
/// `assembly_phase10::u9::DeletionEvent` field-for-field).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DeletionEvent {
    pub source_id: String,
    pub chunk_ids: Vec<String>,
    pub triple_keys: Vec<String>,
    pub vector_ids: Vec<String>,
    pub index_keys: Vec<String>,
}

/// Mapper 5 — batch + deletion events → u9's envelope input (the
/// contract `Batch` fields plus a `deletions` array, which u9 reads
/// from the raw payload).
pub fn deletion_envelope(batch: &Batch, events: &[DeletionEvent]) -> Result<Value, String> {
    let mut v = serde_json::to_value(batch)
        .map_err(|e| format!("batch does not serialize: {e}"))?;
    let obj = v.as_object_mut().ok_or("batch JSON is not an object")?;
    obj.insert(
        "deletions".to_string(),
        serde_json::to_value(events).map_err(|e| format!("events do not serialize: {e}"))?,
    );
    Ok(v)
}

/// Mapper 6 — embedding + real index sets → phase-9 u7's consistency
/// payload (`{embedding, batch: {chunk_ids, fts_chunk_ids,
/// vector_chunk_ids}}`). The sets come from DB read-back (see
/// `db::read_index_sets`), never from the stage's own intentions.
pub fn consistency_payload(
    embedding: &Embedding,
    chunk_ids: &[String],
    fts_chunk_ids: &[String],
    vector_chunk_ids: &[String],
) -> Result<Value, String> {
    let emb = serde_json::to_value(embedding)
        .map_err(|e| format!("embedding does not serialize: {e}"))?;
    Ok(json!({
        "embedding": emb,
        "batch": {
            "chunk_ids": chunk_ids,
            "fts_chunk_ids": fts_chunk_ids,
            "vector_chunk_ids": vector_chunk_ids,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Stage;

    fn sample_embedding(chunk_id: &str) -> Embedding {
        Embedding {
            chunk_id: chunk_id.to_string(),
            vector_id: format!("m/nvidia/passage/float32:{chunk_id}"),
            dimensions: 3,
            vector: vec![0.1, 0.2, 0.3],
        }
    }

    fn sample_batch() -> Batch {
        Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        }
    }

    #[test]
    fn f32_le_round_trip() {
        let v = vec![0.1f32, -0.2, 3.5, 0.0, -0.0];
        let b = f32_le_bytes(&v);
        assert_eq!(b.len(), 20);
        assert_eq!(bytes_to_f32_le(&b).unwrap(), v);
    }

    #[test]
    fn bytes_to_f32_rejects_odd_length() {
        assert!(bytes_to_f32_le(&[0, 0, 0]).is_err());
        assert!(bytes_to_f32_le(&[0, 0, 0, 0, 0]).is_err());
        assert!(bytes_to_f32_le(&[]).unwrap().is_empty());
    }

    #[test]
    fn embedding_to_db_row_fields() {
        let e = sample_embedding("c1");
        let row = embedding_to_db_row(
            &e,
            "nvidia/nemotron-3.5-embed-1b",
            "nemotron-3.5-embed-1b/passage/float32",
            "s".repeat(64).as_str(),
            "2026-11-18T00:00:00Z",
        )
        .unwrap();
        assert_eq!(row.chunk_id, "c1");
        assert_eq!(row.dimensions, 3);
        assert_eq!(row.vector_blob.len(), 12);
        assert_eq!(bytes_to_f32_le(&row.vector_blob).unwrap(), vec![0.1f32, 0.2, 0.3]);
    }

    #[test]
    fn embedding_to_db_row_rejects_mismatch_and_nonfinite() {
        let mut e = sample_embedding("c1");
        e.dimensions = 5;
        assert!(embedding_to_db_row(&e, "m", "c", "h", "t").is_err());
        let mut e = sample_embedding("c1");
        e.vector[0] = f32::NAN;
        let err = embedding_to_db_row(&e, "m", "c", "h", "t").unwrap_err();
        assert!(err.contains("non-finite"), "{err}");
    }

    #[test]
    fn krx_checks_pass_on_clean_batch() {
        let embs = vec![sample_embedding("c1"), sample_embedding("c2")];
        let recs = embeddings_to_krx_records(&embs).unwrap();
        let results = run_krx_checks(&recs, 1, 10_000);
        assert_eq!(results.len(), 3);
        for r in &results {
            assert!(r.passed, "{}: {}", r.check, r.detail);
        }
        assert_eq!(results[0].check, "row_count_bounds[1,10000]");
        assert_eq!(results[1].check, "no_duplicate_ids");
        assert!(results[2].check.starts_with("required_fields["));
    }

    #[test]
    fn krx_checks_catch_duplicate_chunk_ids() {
        // The mapping's whole point: two embeddings with the SAME
        // chunk_id but DIFFERENT vectors must still fail
        // NoDuplicateIds (Record::new's payload-hash id would miss it).
        let mut a = sample_embedding("c1");
        let mut b = sample_embedding("c1");
        a.vector = vec![0.1, 0.2, 0.3];
        b.vector = vec![0.9, 0.8, 0.7];
        let recs = embeddings_to_krx_records(&[a, b]).unwrap();
        let results = run_krx_checks(&recs, 1, 10_000);
        let dupes = results.iter().find(|r| r.check == "no_duplicate_ids").unwrap();
        assert!(!dupes.passed, "duplicate chunk ids must fail");
        assert!(dupes.detail.contains("duplicate_ids=1"), "{}", dupes.detail);
    }

    #[test]
    fn krx_checks_catch_empty_batch() {
        let results = run_krx_checks(&[], 1, 10_000);
        let bounds = results.iter().find(|r| r.check.starts_with("row_count_bounds")).unwrap();
        assert!(!bounds.passed);
    }

    #[test]
    fn krx_checks_catch_missing_required_field() {
        let mut recs = embeddings_to_krx_records(&[sample_embedding("c1")]).unwrap();
        recs[0].payload.as_object_mut().unwrap().remove("vector_id");
        let results = run_krx_checks(&recs, 1, 10_000);
        let req = results.iter().find(|r| r.check.starts_with("required_fields")).unwrap();
        assert!(!req.passed, "missing vector_id must fail");
        assert!(req.detail.contains("vector_id"), "{}", req.detail);
    }

    #[test]
    fn invalidation_envelope_shape() {
        let env = invalidation_envelope(
            &sample_batch(),
            &["s1".to_string()],
            &[ArtifactRef { kind: "chunk".into(), id: "c1".into(), source_id: "s1".into() }],
        )
        .unwrap();
        assert_eq!(env["batch_id"], "b1");
        assert_eq!(env["changed_sources"], json!(["s1"]));
        assert_eq!(env["artifacts"][0]["kind"], "chunk");
    }

    #[test]
    fn deletion_envelope_shape() {
        let env = deletion_envelope(
            &sample_batch(),
            &[DeletionEvent {
                source_id: "s1".into(),
                chunk_ids: vec!["c1".into()],
                triple_keys: vec![],
                vector_ids: vec![],
                index_keys: vec![],
            }],
        )
        .unwrap();
        assert_eq!(env["batch_id"], "b1");
        assert_eq!(env["deletions"][0]["source_id"], "s1");
    }

    #[test]
    fn consistency_payload_shape() {
        let p = consistency_payload(
            &sample_embedding("c1"),
            &["c1".to_string()],
            &["c1".to_string()],
            &["c1".to_string()],
        )
        .unwrap();
        assert_eq!(p["embedding"]["chunk_id"], "c1");
        assert_eq!(p["batch"]["chunk_ids"], json!(["c1"]));
    }
}
