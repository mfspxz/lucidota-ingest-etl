//! Scoped post-load checks (FB3-U4, fixed).
//!
//! Python's post-load checks are GLOBAL (wrong_blob_bytes / wrong_dims over
//! ALL rows). The Rust checks are SCOPED to the (model, config) pairs this
//! run loaded (H9's fix — a Gemini load must not fail because a pre-existing
//! NVIDIA row is corrupt, and vice versa); the global counts
//! (embeddings_after, orphan_embeddings, distinct_chunk_ids,
//! empty/blank_text_chunks) are unchanged.
//!
//! RECONCILIATION vs the factory U4:
//!   - The orphan join was `embeddings.chunk_id = chunks.chunk_id` — the real
//!     chunks PK is `id`. Fixed to Python's join (`ch.id = e.chunk_id`).
//!   - `blank_text_chunks` was missing `text IS NULL OR`. Fixed to Python's
//!     `text is null or trim(text)='' `.
//!   - `execute()` opened an EMPTY in-memory DB with a WRONG schema (chunks
//!     `chunk_id` PK, embeddings `id INTEGER PRIMARY KEY`) and ran the checks
//!     on it — always zeros, a simulation. The integrated organelle opens the
//!     REAL db_path from its JSON input.
//!   - `perform_checks` took ONE (model, config, dims) triple. Mixed-mode
//!     loads have several; the integrated version takes a list and SUMS the
//!     scoped counts.
//!   - The norm Option fields serialize with `skip_serializing_if` — Python
//!     OMITS norm_min/max/mean when there are no norms (it does not emit
//!     nulls).

use crate::config::LoadError;
use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};

/// Post-load check results (same keys as the Python `checks` dict).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostLoadChecks {
    pub embeddings_after: i64,
    pub wrong_blob_bytes: i64,
    pub orphan_embeddings: i64,
    pub wrong_dims: i64,
    pub distinct_chunk_ids: i64,
    pub empty_text_chunks: i64,
    pub blank_text_chunks: i64,
    pub norm_sample_n: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub norm_min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub norm_max: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub norm_mean: Option<f64>,
}

impl PostLoadChecks {
    /// Do the scoped checks pass (no wrong-sized blobs, no wrong dims, no
    /// orphan embeddings)? The global text counts are informational (they
    /// describe the chunks table, not this load).
    pub fn passes(&self) -> bool {
        self.wrong_blob_bytes == 0 && self.wrong_dims == 0 && self.orphan_embeddings == 0
    }
}

/// Run the post-load checks. `pairs` are the (model, config, dims) triples
/// this run loaded; the scoped counts are summed over them. `norms` are the
/// sampled L2 norms from the load loop.
pub fn perform_checks(
    conn: &Connection,
    pairs: &[(String, String, usize)],
    norms: &[f64],
) -> Result<PostLoadChecks, LoadError> {
    let embeddings_after: i64 =
        conn.query_row("SELECT count(*) FROM embeddings", [], |r| r.get(0))?;

    let mut wrong_blob_bytes: i64 = 0;
    let mut wrong_dims: i64 = 0;
    for (model, config, dims) in pairs {
        let expected_blob_size = (*dims as i64) * 4;
        let wbb: i64 = conn.query_row(
            "SELECT count(*) FROM embeddings WHERE model=? AND config=? AND length(vector)!=?",
            params![model, config, expected_blob_size],
            |r| r.get(0),
        )?;
        wrong_blob_bytes += wbb;
        let wd: i64 = conn.query_row(
            "SELECT count(*) FROM embeddings WHERE model=? AND config=? AND dimensions!=?",
            params![model, config, *dims as i64],
            |r| r.get(0),
        )?;
        wrong_dims += wd;
    }

    // Python's join: ch.id = e.chunk_id (the chunks PK is `id`).
    let orphan_embeddings: i64 = conn.query_row(
        "SELECT count(*) FROM embeddings e LEFT JOIN chunks ch ON ch.id=e.chunk_id WHERE ch.id IS NULL",
        [],
        |r| r.get(0),
    )?;

    let distinct_chunk_ids: i64 =
        conn.query_row("SELECT count(DISTINCT chunk_id) FROM embeddings", [], |r| {
            r.get(0)
        })?;

    let empty_text_chunks: i64 = conn.query_row(
        "SELECT count(*) FROM chunks WHERE text IS NULL OR text = ''",
        [],
        |r| r.get(0),
    )?;

    // Python: text is null or trim(text)=''.
    let blank_text_chunks: i64 = conn.query_row(
        "SELECT count(*) FROM chunks WHERE text IS NULL OR trim(text) = ''",
        [],
        |r| r.get(0),
    )?;

    let norm_sample_n = norms.len();
    let (norm_min, norm_max, norm_mean) = if norms.is_empty() {
        (None, None, None)
    } else {
        let min = norms.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let max = norms.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let mean = norms.iter().sum::<f64>() / norm_sample_n as f64;
        (Some(min), Some(max), Some(mean))
    };

    Ok(PostLoadChecks {
        embeddings_after,
        wrong_blob_bytes,
        orphan_embeddings,
        wrong_dims,
        distinct_chunk_ids,
        empty_text_chunks,
        blank_text_chunks,
        norm_sample_n,
        norm_min,
        norm_max,
        norm_mean,
    })
}

/// ScopedPostLoadChecks organelle (FB3-U4). ReadOnly (correct — checks only
/// read). Input JSON: { "db_path": "...", "pairs": [[model, config, dims],
/// ...], "norms": [...] }. Opens the REAL db.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScopedPostLoadChecks;

impl Organelle for ScopedPostLoadChecks {
    fn name(&self) -> &str {
        "scoped-post-load-checks"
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
        vec![TypeRef::new(Layer::Global, "ScopedPostLoadChecks")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let input_text = inputs
            .first()
            .and_then(|v| v.data.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;
        let context: serde_json::Value = serde_json::from_str(input_text)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Invalid context JSON: {e}")))?;
        let db_path = context["db_path"]
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing db_path".into()))?;
        let mut pairs: Vec<(String, String, usize)> = Vec::new();
        if let Some(arr) = context["pairs"].as_array() {
            for p in arr {
                let model = p[0]
                    .as_str()
                    .ok_or_else(|| OrganelleError::ExecutionFailed("bad pair model".into()))?;
                let config = p[1]
                    .as_str()
                    .ok_or_else(|| OrganelleError::ExecutionFailed("bad pair config".into()))?;
                let dims = p[2].as_u64().ok_or_else(|| {
                    OrganelleError::ExecutionFailed("bad pair dims".into())
                })? as usize;
                pairs.push((model.to_string(), config.to_string(), dims));
            }
        }
        let norms: Vec<f64> = serde_json::from_value(context["norms"].clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Invalid norms array: {e}")))?;
        let conn = Connection::open(db_path)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("open db: {e}")))?;
        let checks = perform_checks(&conn, &pairs, &norms)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("checks: {e}")))?;
        // `checks` is a concrete serializable struct, so to_value
        // cannot fail in practice — but a violated invariant is a
        // typed error (C9), never a panic.
        let checks_json = serde_json::to_value(checks)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("serialize checks: {e}")))?;
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "ScopedPostLoadChecks"),
            checks_json,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The REAL schema (catalogue.py), not the factory's wrong fixture schema.
    fn setup_db() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE chunks (id TEXT PRIMARY KEY, source_id TEXT, source_hash TEXT, heading_json TEXT, line_start INTEGER, line_end INTEGER, text TEXT, sha256 TEXT);
             CREATE TABLE embeddings (chunk_id TEXT, model TEXT, dimensions INTEGER, config TEXT, source_hash TEXT, vector BLOB, created_at TEXT, PRIMARY KEY(chunk_id, model, config));",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks (id, source_hash, text) VALUES ('c1', 'sh', 'hello')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks (id, source_hash, text) VALUES ('c2', 'sh', 'world')",
            [],
        )
        .unwrap();
        conn
    }

    fn insert_emb(conn: &Connection, cid: &str, model: &str, config: &str, dims: i64, blob_len: usize) {
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES (?1, ?2, ?3, ?4, 'sh', ?5, 't')",
            params![cid, model, dims, config, vec![0u8; blob_len]],
        )
        .unwrap();
    }

    #[test]
    fn scoped_checks_mixed_model() {
        let conn = setup_db();
        insert_emb(&conn, "c1", "nvidia/nemotron-3.5-embed-1b", "nemotron-3.5-embed-1b/passage/float32", 2048, 8192);
        insert_emb(&conn, "c2", "gemini-embedding-001", "gemini-embedding-001/passage/float32", 3072, 12288);
        let res = perform_checks(
            &conn,
            &[
                (
                    "gemini-embedding-001".to_string(),
                    "gemini-embedding-001/passage/float32".to_string(),
                    3072,
                ),
            ],
            &[1.0, 0.9, 1.1],
        )
        .unwrap();
        assert_eq!(res.wrong_blob_bytes, 0);
        assert_eq!(res.wrong_dims, 0);
        assert_eq!(res.embeddings_after, 2);
        assert_eq!(res.orphan_embeddings, 0);
        assert!(res.passes());
        assert_eq!(res.norm_sample_n, 3);
        assert!(res.norm_min.is_some());
    }

    #[test]
    fn scoped_checks_ignore_other_model_corruption() {
        // A corrupt NVIDIA row must NOT fail a Gemini-scoped check (H9).
        let conn = setup_db();
        insert_emb(&conn, "c1", "nvidia/nemotron-3.5-embed-1b", "nemotron-3.5-embed-1b/passage/float32", 2048, 100);
        insert_emb(&conn, "c2", "gemini-embedding-001", "gemini-embedding-001/passage/float32", 3072, 12288);
        let res = perform_checks(
            &conn,
            &[(
                "gemini-embedding-001".to_string(),
                "gemini-embedding-001/passage/float32".to_string(),
                3072,
            )],
            &[],
        )
        .unwrap();
        assert_eq!(res.wrong_blob_bytes, 0);
        // ... but the NVIDIA-scoped check sees it.
        let res2 = perform_checks(
            &conn,
            &[(
                "nvidia/nemotron-3.5-embed-1b".to_string(),
                "nemotron-3.5-embed-1b/passage/float32".to_string(),
                2048,
            )],
            &[],
        )
        .unwrap();
        assert_eq!(res2.wrong_blob_bytes, 1);
        assert!(!res2.passes());
    }

    #[test]
    fn orphan_join_uses_real_chunks_pk() {
        let conn = setup_db();
        // c-orphan has no chunks row.
        insert_emb(&conn, "c-orphan", "mistral-embed", "mistral-embed/passage/float32", 1024, 4096);
        let res = perform_checks(
            &conn,
            &[(
                "mistral-embed".to_string(),
                "mistral-embed/passage/float32".to_string(),
                1024,
            )],
            &[],
        )
        .unwrap();
        assert_eq!(res.orphan_embeddings, 1);
    }

    #[test]
    fn blank_text_counts_null() {
        let conn = setup_db();
        conn.execute(
            "INSERT INTO chunks (id, source_hash, text) VALUES ('c-null', 'sh', NULL)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks (id, source_hash, text) VALUES ('c-blank', 'sh', '   ')",
            [],
        )
        .unwrap();
        let res = perform_checks(&conn, &[], &[]).unwrap();
        assert_eq!(res.empty_text_chunks, 1); // only the NULL row
        assert_eq!(res.blank_text_chunks, 2); // NULL + whitespace-only
        // Norm keys are OMITTED (not null) when there are no norms.
        let v = serde_json::to_value(&res).unwrap();
        assert!(v.get("norm_min").is_none());
        assert!(v.get("norm_max").is_none());
        assert!(v.get("norm_mean").is_none());
    }

    #[test]
    fn membrane_smoke() {
        let o = ScopedPostLoadChecks;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }
}
