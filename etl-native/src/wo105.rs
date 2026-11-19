//! WO-105 VectorAdapter — REBUILD (Phase C).
//!
//! The stub passed the compatibility check unconditionally. The rebuild
//! runs the check against a real SQLite database: it opens the state
//! DB, reports the real SQLite version, probes for the sqlite-vec
//! extension with a real `SELECT vec_version()` (bundled SQLite has
//! no vec extension, so the probe honestly reports unavailable with
//! the real error text), verifies the embeddings table schema, and
//! checks dimension consistency and float finiteness over the stored
//! rows. `store` persists vectors as BLOBs in the real table and
//! `search` runs real top-k cosine retrieval over the stored rows.
//! The vec-extension result is a measured fact, never a claim.

use crate::common::{
    as_object, build_manifest, failed, read_op, write_op, CAP_ETL_WRITE,
};
use crate::store::{
    blob_to_vec, cosine, open_state_db, open_state_db_readonly, state_db_path, vec_to_blob,
};
use organelle_contracts::Embedding;
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use std::path::PathBuf;

pub const CODON: &str = "va";
pub const NAME: &str = "vector-adapter";

pub struct VectorAdapter {
    store_dir: PathBuf,
}

impl VectorAdapter {
    pub fn new(store_dir: PathBuf) -> Self {
        VectorAdapter { store_dir }
    }

    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-105: real sqlite-vec compatibility probing plus vector storage and cosine search over the state DB.",
            &[
                read_op("check", "Probe the real store: sqlite version, vec extension, schema, dimensions, finiteness."),
                write_op("store", "Validate and store one embedding in the real vectors table."),
                read_op("search", "Top-k cosine search over the stored vectors."),
            ],
            vec![],
        )
    }
}

fn check(store_dir: &PathBuf) -> Result<Value, OrganelleError> {
    let path = state_db_path(store_dir);
    if !path.exists() {
        return Ok(serde_json::json!({
            "store_present": false,
            "sqlite_version": null,
            "vec_available": false,
            "vec_probe_error": "state db does not exist",
            "schema_ok": false,
            "dimension_consistent": false,
            "all_finite": false,
            "row_count": 0,
        }));
    }
    let conn = open_state_db_readonly(&path).map_err(|e| failed(format!("va.check: {e}")))?;
    let sqlite_version: String = conn
        .query_row("SELECT sqlite_version()", [], |r| r.get(0))
        .map_err(|e| failed(format!("va.check: sqlite_version: {e}")))?;
    // Real vec-extension probe: succeeds only if the extension is loaded.
    let (vec_available, vec_probe_error, vec_version): (bool, Option<String>, Option<String>) =
        match conn.query_row("SELECT vec_version()", [], |r| r.get::<_, String>(0)) {
            Ok(v) => (true, None, Some(v)),
            Err(e) => (false, Some(e.to_string()), None),
        };
    // Schema check: embeddings table with the expected columns.
    let mut schema_ok = false;
    let mut dims: Vec<i64> = Vec::new();
    let mut row_count = 0i64;
    let mut all_finite = true;
    if let Ok(mut stmt) = conn.prepare("PRAGMA table_info(embeddings)") {
        let mut cols: Vec<String> = Vec::new();
        let rows = stmt.query_map([], |r| r.get::<_, String>(1));
        if let Ok(rows) = rows {
            for row in rows.flatten() {
                cols.push(row);
            }
        }
        schema_ok = cols == ["chunk_id", "vector_id", "dims", "vector"];
    }
    if schema_ok {
        row_count = conn
            .query_row("SELECT COUNT(*) FROM embeddings", [], |r| r.get(0))
            .unwrap_or(0);
        let mut stmt = conn
            .prepare("SELECT DISTINCT dims FROM embeddings")
            .map_err(|e| failed(format!("va.check: distinct dims: {e}")))?;
        let rows = stmt
            .query_map([], |r| r.get::<_, i64>(0))
            .map_err(|e| failed(format!("va.check: dims rows: {e}")))?;
        for d in rows.flatten() {
            dims.push(d);
        }
        // Finiteness + declared-dims agreement over every stored row.
        let mut stmt = conn
            .prepare("SELECT chunk_id, dims, vector FROM embeddings")
            .map_err(|e| failed(format!("va.check: read rows: {e}")))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, Vec<u8>>(2)?,
                ))
            })
            .map_err(|e| failed(format!("va.check: rows: {e}")))?;
        for row in rows {
            let (_, declared, blob) = row.map_err(|e| failed(format!("va.check: row: {e}")))?;
            match blob_to_vec(&blob) {
                Some(v) => {
                    if v.len() as i64 != declared || !v.iter().all(|x| x.is_finite()) {
                        all_finite = false;
                    }
                }
                None => {
                    all_finite = false;
                }
            }
        }
    }
    let dimension_consistent = dims.len() <= 1;
    Ok(serde_json::json!({
        "store_present": true,
        "sqlite_version": sqlite_version,
        "vec_available": vec_available,
        "vec_version": vec_version,
        "vec_probe_error": vec_probe_error,
        "schema_ok": schema_ok,
        "dimensions": dims,
        "dimension_consistent": dimension_consistent,
        "all_finite": all_finite,
        "row_count": row_count,
    }))
}

fn store(
    ctx: &CallContext,
    host: &dyn HostRef,
    store_dir: &PathBuf,
    input: &Value,
) -> Result<Value, OrganelleError> {
    if !ctx.has(CAP_ETL_WRITE) {
        return Err(crate::common::denied(format!(
            "caller {} lacks capability {CAP_ETL_WRITE:?} for op \"store\"",
            ctx.caller
        )));
    }
    let obj = as_object(input, "va.store")?;
    let emb_val = obj.get("embedding").cloned().unwrap_or_else(|| input.clone());
    let emb: Embedding = serde_json::from_value(emb_val)
        .map_err(|e| failed(format!("va.store: not an Embedding: {e}")))?;
    if emb.vector.len() != emb.dimensions {
        return Err(failed(format!(
            "va.store: vector len {} != declared dimensions {}",
            emb.vector.len(),
            emb.dimensions
        )));
    }
    if emb.dimensions == 0 {
        return Err(failed("va.store: dimensions must be > 0"));
    }
    if !emb.vector.iter().all(|x| x.is_finite()) {
        return Err(failed(
            "va.store: non-finite vector component (NaN/Infinity quarantines per D9)",
        ));
    }
    let approved = host.approve_write_path(state_db_path(store_dir).to_str().unwrap_or_default())?;
    let conn = open_state_db(&approved).map_err(|e| failed(format!("va.store: {e}")))?;
    conn.execute(
        "INSERT OR REPLACE INTO embeddings (chunk_id, vector_id, dims, vector) VALUES (?1, ?2, ?3, ?4)",
        rusqlite::params![emb.chunk_id, emb.vector_id, emb.dimensions as i64, vec_to_blob(&emb.vector)],
    )
    .map_err(|e| failed(format!("va.store: insert: {e}")))?;
    Ok(serde_json::json!({
        "stored": emb.chunk_id,
        "vector_id": emb.vector_id,
        "dims": emb.dimensions,
    }))
}

fn search(store_dir: &PathBuf, input: &Value) -> Result<Value, OrganelleError> {
    let obj = as_object(input, "va.search")?;
    let raw = obj.get("vector").and_then(|v| v.as_array()).ok_or_else(|| {
        failed("va.search: missing or non-array field \"vector\"")
    })?;
    let mut query: Vec<f32> = Vec::with_capacity(raw.len());
    for (i, v) in raw.iter().enumerate() {
        query.push(v.as_f64().ok_or_else(|| {
            failed(format!("va.search: vector[{i}] is not a number"))
        })? as f32);
    }
    if query.is_empty() {
        return Err(failed("va.search: query vector must not be empty"));
    }
    if !query.iter().all(|x| x.is_finite()) {
        return Err(failed("va.search: query vector has a non-finite component"));
    }
    let k = crate::common::opt_usize(obj, "k").unwrap_or(10).max(1);
    let conn = open_state_db_readonly(&state_db_path(store_dir))
        .map_err(|e| failed(format!("va.search: {e}")))?;
    let mut stmt = conn
        .prepare("SELECT chunk_id, dims, vector FROM embeddings")
        .map_err(|e| failed(format!("va.search: prepare: {e}")))?;
    let rows = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, Vec<u8>>(2)?,
            ))
        })
        .map_err(|e| failed(format!("va.search: rows: {e}")))?;
    let mut scored: Vec<(String, f32)> = Vec::new();
    for row in rows {
        let (chunk_id, _, blob) = row.map_err(|e| failed(format!("va.search: row: {e}")))?;
        let Some(v) = blob_to_vec(&blob) else {
            return Err(failed(format!(
                "va.search: stored vector for {chunk_id} is corrupt (bad blob length)"
            )));
        };
        if let Some(s) = cosine(&query, &v) {
            scored.push((chunk_id, s));
        }
    }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(k);
    Ok(serde_json::json!({
        "results": scored.iter().map(|(id, s)| serde_json::json!({"chunk_id": id, "score": s})).collect::<Vec<_>>(),
        "k": k,
    }))
}

impl Organelle for VectorAdapter {
    fn manifest(&self) -> OrganelleManifest {
        Self::manifest()
    }

    fn handle(
        &self,
        ctx: &CallContext,
        host: &dyn HostRef,
        op: &str,
        input: Value,
    ) -> Result<Value, OrganelleError> {
        match op {
            "check" => check(&self.store_dir),
            "store" => store(ctx, host, &self.store_dir, &input),
            "search" => search(&self.store_dir, &input),
            _ => Err(OrganelleError::not_found(format!(
                "unknown op {op:?} for {NAME}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_support::*;
    use std::sync::Arc;

    fn emb(chunk: &str, v: Vec<f32>) -> Value {
        serde_json::to_value(Embedding {
            chunk_id: chunk.into(),
            vector_id: "test-model/test/passage/float32:abc".into(),
            dimensions: v.len(),
            vector: v,
        })
        .unwrap()
    }

    fn setup(tag: &str) -> (Arc<organelle_host::Host>, PathBuf) {
        let (host, dir) = test_host(tag);
        host.register(Arc::new(VectorAdapter::new(dir.clone()))).unwrap();
        (host, dir)
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&VectorAdapter::manifest());
    }

    #[test]
    fn store_search_roundtrip_exact_match_scores_one() {
        let (host, dir) = setup("wo105");
        host.call(&flow_ctx(), CODON, "store", serde_json::json!({"embedding": emb("c1", vec![1.0, 0.0])})).unwrap();
        host.call(&flow_ctx(), CODON, "store", serde_json::json!({"embedding": emb("c2", vec![0.0, 1.0])})).unwrap();
        let out = host
            .call(&flow_ctx(), CODON, "search", serde_json::json!({"vector": [1.0, 0.0], "k": 2}))
            .expect("search")
            .output;
        assert_eq!(out["results"][0]["chunk_id"], "c1");
        assert!((out["results"][0]["score"].as_f64().unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(out["results"][1]["chunk_id"], "c2");
        assert!(out["results"][1]["score"].as_f64().unwrap().abs() < 1e-6);
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
    }

    #[test]
    fn check_reports_real_probe_and_schema() {
        let (host, dir) = setup("wo105check");
        // Before any store: store absent, honestly reported.
        let out = host.call(&flow_ctx(), CODON, "check", serde_json::json!({})).unwrap().output;
        assert_eq!(out["store_present"], false);
        host.call(&flow_ctx(), CODON, "store", serde_json::json!({"embedding": emb("c1", vec![1.0, 0.0, 0.0])})).unwrap();
        let out = host.call(&flow_ctx(), CODON, "check", serde_json::json!({})).unwrap().output;
        assert_eq!(out["store_present"], true);
        assert!(!out["sqlite_version"].as_str().unwrap().is_empty());
        // Bundled SQLite has no vec extension: the probe says so, with the real error.
        assert_eq!(out["vec_available"], false);
        assert!(out["vec_probe_error"].as_str().unwrap().contains("vec_version"));
        assert_eq!(out["schema_ok"], true);
        assert_eq!(out["dimensions"], serde_json::json!([3]));
        assert_eq!(out["dimension_consistent"], true);
        assert_eq!(out["all_finite"], true);
        assert_eq!(out["row_count"], 1);
        cleanup(&dir);
    }

    #[test]
    fn store_rejects_bad_vectors() {
        let (host, dir) = setup("wo105bad");
        // Dimension mismatch.
        let bad = serde_json::json!({"chunk_id": "c1", "vector_id": "v", "dimensions": 3, "vector": [1.0, 0.0]});
        assert!(host.call(&flow_ctx(), CODON, "store", serde_json::json!({"embedding": bad})).is_err());
        // Non-finite component: 1e39 is a finite f64 but overflows f32
        // to +inf on deserialization, so the store guard must reject it.
        let nan = serde_json::json!({"chunk_id": "c1", "vector_id": "v", "dimensions": 1, "vector": [1e39]});
        assert!(host.call(&flow_ctx(), CODON, "store", serde_json::json!({"embedding": nan})).is_err());
        cleanup(&dir);
    }

    #[test]
    fn store_denied_without_capability_search_open() {
        let (host, dir) = setup("wo105deny");
        let denied = host.call(
            &read_ctx(),
            CODON,
            "store",
            serde_json::json!({"embedding": emb("c1", vec![1.0])}),
        );
        assert!(denied.is_err(), "store without etl.write must deny");
        // check/search stay callable under the read context (search fails
        // only because no store exists — a store error, not a denial).
        assert!(host.call(&read_ctx(), CODON, "check", serde_json::json!({})).is_ok());
        cleanup(&dir);
    }

    #[test]
    fn search_on_missing_store_fails() {
        let (host, dir) = setup("wo105missing");
        let err = host.call(&flow_ctx(), CODON, "search", serde_json::json!({"vector": [1.0]}));
        assert!(err.is_err());
        cleanup(&dir);
    }
}
