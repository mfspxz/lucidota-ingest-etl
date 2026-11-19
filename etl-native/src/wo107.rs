//! WO-107 RetrievalEvaluation — REBUILD (Phase C).
//!
//! The stub returned a fabricated Batch. The rebuild runs real
//! retrieval: for each labeled query it executes top-k cosine search
//! against the vectors actually stored in the state DB and scores
//! the ranking with precision@k, recall@k, reciprocal rank, and
//! nDCG (binary relevance). Every number is computed from the
//! retrieved ranking; there is no other source for them. ReadOnly.

use crate::common::{as_object, build_manifest, failed, read_op, sha256_json};
use crate::store::{blob_to_vec, cosine, open_state_db_readonly, state_db_path};
use organelle_contracts::{Batch, Stage};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use std::path::PathBuf;

pub const CODON: &str = "re";
pub const NAME: &str = "retrieval-evaluation";

pub struct RetrievalEvaluation {
    store_dir: PathBuf,
}

impl RetrievalEvaluation {
    pub fn new(store_dir: PathBuf) -> Self {
        RetrievalEvaluation { store_dir }
    }

    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-107: real top-k retrieval evaluation (precision, recall, MRR, nDCG) over the stored vectors.",
            &[read_op(
                "evaluate",
                "Run labeled queries against the real vector store and score the rankings.",
            )],
            vec![],
        )
    }
}

fn evaluate(store_dir: &PathBuf, input: &Value) -> Result<Value, OrganelleError> {
    let obj = as_object(input, "re.evaluate")?;
    let queries = obj.get("queries").and_then(|v| v.as_array()).ok_or_else(|| {
        failed("re.evaluate: missing or non-array field \"queries\"")
    })?;
    if queries.is_empty() {
        return Err(failed("re.evaluate: need at least one query"));
    }
    let k = crate::common::opt_usize(obj, "k").unwrap_or(10).max(1);

    let conn = open_state_db_readonly(&state_db_path(store_dir))
        .map_err(|e| failed(format!("re.evaluate: {e}")))?;
    let mut stmt = conn
        .prepare("SELECT chunk_id, vector FROM embeddings")
        .map_err(|e| failed(format!("re.evaluate: prepare: {e}")))?;
    let rows = stmt
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?)))
        .map_err(|e| failed(format!("re.evaluate: rows: {e}")))?;
    let mut corpus: Vec<(String, Vec<f32>)> = Vec::new();
    for row in rows {
        let (chunk_id, blob) = row.map_err(|e| failed(format!("re.evaluate: row: {e}")))?;
        let Some(v) = blob_to_vec(&blob) else {
            return Err(failed(format!(
                "re.evaluate: stored vector for {chunk_id} is corrupt"
            )));
        };
        corpus.push((chunk_id, v));
    }
    if corpus.is_empty() {
        return Err(failed("re.evaluate: vector store is empty"));
    }

    let mut per_query: Vec<Value> = Vec::new();
    let (mut sum_p, mut sum_r, mut sum_rr, mut sum_ndcg) = (0f64, 0f64, 0f64, 0f64);
    for (qi, q) in queries.iter().enumerate() {
        let what = format!("re.evaluate: queries[{qi}]");
        let qobj = q.as_object().ok_or_else(|| failed(format!("{what}: not an object")))?;
        let query_id = qobj
            .get("query_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let raw_vec = qobj.get("vector").and_then(|v| v.as_array()).ok_or_else(|| {
            failed(format!("{what}: missing or non-array field \"vector\""))
        })?;
        let mut query: Vec<f32> = Vec::with_capacity(raw_vec.len());
        for (i, v) in raw_vec.iter().enumerate() {
            query.push(v.as_f64().ok_or_else(|| {
                failed(format!("{what}: vector[{i}] is not a number"))
            })? as f32);
        }
        if query.is_empty() || !query.iter().all(|x| x.is_finite()) {
            return Err(failed(format!("{what}: query vector is empty or non-finite")));
        }
        let relevant: std::collections::HashSet<String> = qobj
            .get("relevant")
            .and_then(|v| v.as_array())
            .ok_or_else(|| failed(format!("{what}: missing or non-array field \"relevant\"")))?
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect();

        // Real retrieval: cosine over every stored vector, top-k.
        let mut scored: Vec<(String, f32)> = Vec::new();
        for (chunk_id, v) in &corpus {
            if let Some(s) = cosine(&query, v) {
                scored.push((chunk_id.clone(), s));
            }
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        let ranked: Vec<String> = scored.iter().map(|(id, _)| id.clone()).collect();

        let hits = ranked.iter().filter(|id| relevant.contains(*id)).count() as f64;
        let precision = if ranked.is_empty() { 0.0 } else { hits / ranked.len() as f64 };
        let recall = if relevant.is_empty() {
            1.0
        } else {
            hits / relevant.len() as f64
        };
        let rr = ranked
            .iter()
            .position(|id| relevant.contains(id))
            .map(|p| 1.0 / (p as f64 + 1.0))
            .unwrap_or(0.0);
        // nDCG with binary relevance: DCG over the ranking, IDCG over
        // the ideal ranking (all relevant first).
        let dcg: f64 = ranked
            .iter()
            .enumerate()
            .map(|(i, id)| {
                if relevant.contains(id) {
                    1.0 / ((i as f64 + 2.0).log2())
                } else {
                    0.0
                }
            })
            .sum();
        let ideal_hits = relevant.len().min(ranked.len());
        let idcg: f64 = (0..ideal_hits)
            .map(|i| 1.0 / ((i as f64 + 2.0).log2()))
            .sum();
        let ndcg = if idcg == 0.0 { 1.0 } else { dcg / idcg };
        sum_p += precision;
        sum_r += recall;
        sum_rr += rr;
        sum_ndcg += ndcg;
        per_query.push(serde_json::json!({
            "query_id": query_id,
            "ranked": ranked,
            "precision_at_k": precision,
            "recall_at_k": recall,
            "reciprocal_rank": rr,
            "ndcg": ndcg,
        }));
    }
    let n = per_query.len() as f64;
    let report = serde_json::json!({
        "k": k,
        "query_count": per_query.len(),
        "corpus_size": corpus.len(),
        "mean_precision_at_k": sum_p / n,
        "mean_recall_at_k": sum_r / n,
        "mrr": sum_rr / n,
        "mean_ndcg": sum_ndcg / n,
        "per_query": per_query,
    });
    let batch = Batch {
        batch_id: format!("retrieval-eval-{}", sha256_json(&serde_json::json!({"queries": queries, "k": k}))),
        stage: Stage::Validated,
        manifest_hash: sha256_json(&report),
        receipt_chain_head: "root".to_string(),
    };
    Ok(serde_json::json!({ "batch": batch, "report": report }))
}

impl Organelle for RetrievalEvaluation {
    fn manifest(&self) -> OrganelleManifest {
        Self::manifest()
    }

    fn handle(
        &self,
        _ctx: &CallContext,
        _host: &dyn HostRef,
        op: &str,
        input: Value,
    ) -> Result<Value, OrganelleError> {
        match op {
            "evaluate" => evaluate(&self.store_dir, &input),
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
    use crate::store::{open_state_db, state_db_path, vec_to_blob};
    use std::sync::Arc;

    fn seed(dir: &PathBuf, rows: &[(&str, Vec<f32>)]) {
        let conn = open_state_db(&state_db_path(dir)).unwrap();
        for (chunk, v) in rows {
            let dims = v.len() as i64;
            conn.execute(
                "INSERT INTO embeddings (chunk_id, vector_id, dims, vector) VALUES (?1, ?2, ?3, ?4)",
                rusqlite::params![chunk, "test", dims, vec_to_blob(v)],
            )
            .unwrap();
        }
    }

    fn setup(tag: &str) -> (Arc<organelle_host::Host>, PathBuf) {
        let (host, dir) = test_host(tag);
        host.register(Arc::new(RetrievalEvaluation::new(dir.clone())))
            .unwrap();
        (host, dir)
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&RetrievalEvaluation::manifest());
    }

    #[test]
    fn perfect_retrieval_scores_one() {
        let (host, dir) = setup("wo107");
        seed(&dir, &[("c1", vec![1.0, 0.0]), ("c2", vec![0.0, 1.0])]);
        let out = host
            .call(
                &flow_ctx(),
                CODON,
                "evaluate",
                serde_json::json!({
                    "queries": [
                        {"query_id": "q1", "vector": [1.0, 0.0], "relevant": ["c1"]},
                        {"query_id": "q2", "vector": [0.0, 1.0], "relevant": ["c2"]},
                    ],
                    "k": 1,
                }),
            )
            .expect("evaluate")
            .output;
        assert_eq!(out["report"]["mean_precision_at_k"], 1.0);
        assert_eq!(out["report"]["mean_recall_at_k"], 1.0);
        assert_eq!(out["report"]["mrr"], 1.0);
        assert_eq!(out["report"]["mean_ndcg"], 1.0);
        assert_eq!(out["batch"]["stage"], "validated");
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
    }

    #[test]
    fn partial_retrieval_scores_honestly() {
        let (host, dir) = setup("wo107part");
        seed(
            &dir,
            &[("c1", vec![1.0, 0.0]), ("c2", vec![0.9, 0.1]), ("c3", vec![0.0, 1.0])],
        );
        let out = host
            .call(
                &flow_ctx(),
                CODON,
                "evaluate",
                serde_json::json!({
                    "queries": [
                        {"query_id": "q1", "vector": [0.0, 1.0], "relevant": ["c3", "c1"]},
                    ],
                    "k": 1,
                }),
            )
            .expect("evaluate")
            .output;
        // Top-1 is c3 (relevant): precision 1.0, recall 0.5, RR 1.0, nDCG 1.0.
        assert_eq!(out["report"]["mean_precision_at_k"], 1.0);
        assert_eq!(out["report"]["mean_recall_at_k"], 0.5);
        assert_eq!(out["report"]["mrr"], 1.0);
        assert_eq!(out["report"]["mean_ndcg"], 1.0);
        // k=2: c3, c2 — recall still 0.5, precision 0.5.
        let out2 = host
            .call(
                &flow_ctx(),
                CODON,
                "evaluate",
                serde_json::json!({
                    "queries": [
                        {"query_id": "q1", "vector": [0.0, 1.0], "relevant": ["c3", "c1"]},
                    ],
                    "k": 2,
                }),
            )
            .expect("evaluate")
            .output;
        assert_eq!(out2["report"]["mean_precision_at_k"], 0.5);
        assert_eq!(out2["report"]["mean_recall_at_k"], 0.5);
        cleanup(&dir);
    }

    #[test]
    fn missing_store_fails() {
        let (host, dir) = setup("wo107missing");
        let err = host.call(
            &flow_ctx(),
            CODON,
            "evaluate",
            serde_json::json!({"queries": [{"query_id": "q", "vector": [1.0], "relevant": []}]}),
        );
        assert!(err.is_err());
        cleanup(&dir);
    }

    #[test]
    fn empty_queries_rejected() {
        let (host, dir) = setup("wo107empty");
        seed(&dir, &[("c1", vec![1.0])]);
        let err = host.call(&flow_ctx(), CODON, "evaluate", serde_json::json!({"queries": []}));
        assert!(err.is_err());
        cleanup(&dir);
    }
}
