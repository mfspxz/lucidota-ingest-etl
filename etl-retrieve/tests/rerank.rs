//! Rerank integration tests (E4).
//!
//! All tests run against TEMP file DBs built from the loader
//! schema (`chunks` + `embeddings`) — never the working DB, never
//! the canonical DB — and against the SYNTHETIC reranker fixture
//! from `etl-rerank` (no model present).
//!
//! The fixture DB is the same 4-chunk deliberate fixture as
//! `tests/hybrid.rs` (same ids, texts, vectors), so the RRF
//! order is known: c_both, c_fts, c_vec, c_neither.
//!
//! The rerank scores on this fixture are the deterministic
//! output of the synthetic 1-layer checkpoint (fixed-seed
//! weights, pinned candle — see the determinism test in
//! etl-rerank). Observed 2026-11-20, query "zqxj":
//!
//! - c_both "zqxj common": -1.255170
//! - c_fts "zqxj florp": -1.242867
//! - c_vec "ordinary words here": -1.339183
//! - c_neither "unrelated filler": -1.266212
//!
//! Rerank order: c_fts, c_both, c_neither, c_vec — a genuine
//! reorder of the RRF order, which is what the test pins. The
//! scores carry no relevance meaning (random weights); they pin
//! the plumbing, not the quality.

use etl_rerank::fixture::write_synthetic_model;
use etl_rerank::RerankError;
use etl_retrieve::search::{retrieve, RerankOptions, RetrieveOptions};
use etl_retrieve::RetrieveError;
use rusqlite::{params, Connection};
use std::path::PathBuf;

const QUERY: &str = "zqxj";
const QVEC: [f32; 4] = [1.0, 0.0, 0.0, 0.0];

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "etl_retrieve_rerank_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn pack(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn insert_chunk(conn: &Connection, id: &str, text: &str, vec: &[f32]) {
    conn.execute(
        "INSERT INTO chunks(id, text) VALUES (?1, ?2)",
        params![id, text],
    )
    .unwrap();
    conn.execute(
        "INSERT INTO embeddings(chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES (?1, 'm', 4, 'c', 'h', ?2, 't')",
        params![id, pack(vec)],
    )
    .unwrap();
}

/// Temp file DB with the 4-chunk deliberate fixture (identical to
/// tests/hybrid.rs `fixture_db`).
fn fixture_db(tag: &str) -> PathBuf {
    etl_retrieve::load_vec_extension();
    let dir = tmpdir(tag);
    let db = dir.join("state.sqlite");
    let conn = Connection::open(&db).unwrap();
    conn.execute_batch(
        "CREATE TABLE chunks (id TEXT PRIMARY KEY, text TEXT);
         CREATE TABLE embeddings (chunk_id TEXT, model TEXT, dimensions INTEGER, config TEXT, source_hash TEXT, vector BLOB, created_at TEXT, PRIMARY KEY(chunk_id, model, config));",
    )
    .unwrap();
    insert_chunk(&conn, "c_fts", "zqxj florp", &[-1.0, 0.0, 0.0, 0.0]);
    insert_chunk(&conn, "c_vec", "ordinary words here", &[1.0, 0.0, 0.0, 0.0]);
    insert_chunk(&conn, "c_both", "zqxj common", &[0.9, 0.1, 0.0, 0.0]);
    insert_chunk(
        &conn,
        "c_neither",
        "unrelated filler",
        &[-0.9, 0.0, 0.0, 0.0],
    );
    db
}

fn opts() -> RetrieveOptions {
    RetrieveOptions {
        query: QUERY.to_string(),
        query_vector: Some(QVEC.to_vec()),
        limit: 10,
        candidates: 10,
        model: None,
        config: None,
        rebuild: false,
        force_fallback: false,
        rerank: None,
    }
}

fn synthetic_model(tag: &str) -> PathBuf {
    let dir = tmpdir(tag);
    write_synthetic_model(&dir).unwrap()
}

fn ids(result: &etl_retrieve::HybridResult) -> Vec<&str> {
    result.results.iter().map(|h| h.chunk_id.as_str()).collect()
}

#[test]
fn unreranked_output_is_byte_identical_to_e1() {
    // The golden file was captured from the BASE (pre-E4) chimney
    // binary on the identical fixture DB (same chunk ids, texts,
    // vectors; query "zqxj", vector [1,0,0,0], limit 10,
    // candidates 10, no rebuild). See the capture note in
    // tests/fixtures/golden-unreranked.json. If E4 changed any
    // byte of the unreranked path, this fails.
    let db = fixture_db("golden");
    let result = retrieve(&db, &opts()).unwrap();
    let json = serde_json::to_string_pretty(&result).unwrap();
    let golden_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/golden-unreranked.json");
    let golden = std::fs::read_to_string(&golden_path)
        .expect("golden file missing — see tests/fixtures/README.md");
    assert_eq!(
        json,
        golden.trim_end_matches('\n'),
        "unreranked output drifted from the E1 golden"
    );
    // Defense in depth: no rerank key may appear anywhere in the
    // unreranked output (all rerank fields are skip-if-None).
    assert!(
        !json.contains("rerank"),
        "unreranked output must not mention reranking"
    );
}

#[test]
fn rerank_reorders_and_attaches_scores() {
    let db = fixture_db("reorder");
    let model = synthetic_model("reorder-model");
    let mut o = opts();
    o.rerank = Some(RerankOptions {
        model_path: model,
        top_n: 50,
        max_len: 512,
    });
    let reranked = retrieve(&db, &o).unwrap();

    // Rerank order is the predicted one (see the file header).
    assert_eq!(
        ids(&reranked),
        vec!["c_fts", "c_both", "c_neither", "c_vec"]
    );
    // Every hit carries its rerank score; the RRF score survives
    // alongside for audit.
    for h in &reranked.results {
        assert!(
            h.rerank_score.is_some(),
            "{} has no rerank score",
            h.chunk_id
        );
        assert!(h.rrf_score > 0.0);
    }
    // Scores are the observed fixture values (tolerance covers
    // the 6-decimal print rounding; the margins between ranks
    // are ~0.011, an order of magnitude wider).
    let by_id = |id: &str| {
        reranked
            .results
            .iter()
            .find(|h| h.chunk_id == id)
            .unwrap()
            .rerank_score
            .unwrap()
    };
    assert!((by_id("c_fts") - -1.242867).abs() < 1e-4);
    assert!((by_id("c_both") - -1.255170).abs() < 1e-4);
    assert!((by_id("c_neither") - -1.266212).abs() < 1e-4);
    assert!((by_id("c_vec") - -1.339183).abs() < 1e-4);

    // Meta carries the model id + provenance + timings.
    let meta = &reranked.meta;
    assert!(meta
        .reranker_model
        .as_deref()
        .unwrap_or("")
        .starts_with("local:model.safetensors@sha256:"));
    assert_eq!(meta.reranker_sha256.as_deref().unwrap_or("").len(), 64);
    assert_eq!(meta.rerank_top, Some(50));
    assert_eq!(meta.rerank_pairs, Some(4));
    assert!(meta.rerank_infer_ms.unwrap_or(0.0) >= 0.0);

    // And the unreranked order on the same DB is different —
    // the stage genuinely reorders, it does not echo RRF.
    let plain = retrieve(&db, &opts()).unwrap();
    assert_eq!(ids(&plain), vec!["c_both", "c_fts", "c_vec", "c_neither"]);
    assert_ne!(ids(&reranked), ids(&plain));
}

#[test]
fn rerank_top_bounds_the_candidate_set() {
    let db = fixture_db("topn");
    let model = synthetic_model("topn-model");
    // top_n = 1: only the top RRF hit is scored, so the result is
    // that one hit (the reranked set IS the result; limit caps
    // within it, it does not pull unranked candidates back in).
    let mut o = opts();
    o.rerank = Some(RerankOptions {
        model_path: model.clone(),
        top_n: 1,
        max_len: 512,
    });
    let r1 = retrieve(&db, &o).unwrap();
    assert_eq!(r1.meta.rerank_pairs, Some(1));
    assert_eq!(ids(&r1), vec!["c_both"]);
    assert!(r1.results[0].rerank_score.is_some());

    // top_n larger than the candidate set scores everything.
    let mut o2 = opts();
    o2.rerank = Some(RerankOptions {
        model_path: model,
        top_n: 200,
        max_len: 512,
    });
    let r200 = retrieve(&db, &o2).unwrap();
    assert_eq!(r200.meta.rerank_pairs, Some(4));
    assert_eq!(r200.results.len(), 4);
}

#[test]
fn rerank_of_empty_candidates_is_empty_not_an_error() {
    let db = fixture_db("empty-rerank");
    let model = synthetic_model("empty-model");
    let mut o = opts();
    o.query = "zzzznomatch".to_string();
    o.query_vector = None; // FTS-only, and nothing matches.
    o.rerank = Some(RerankOptions {
        model_path: model,
        top_n: 50,
        max_len: 512,
    });
    let r = retrieve(&db, &o).unwrap();
    assert!(r.results.is_empty());
    assert_eq!(r.meta.rerank_pairs, Some(0));
}

#[test]
fn rerank_with_missing_model_fails_closed() {
    let db = fixture_db("missing-model");
    let mut o = opts();
    o.rerank = Some(RerankOptions {
        model_path: tmpdir("missing-model").join("no-such-model-dir"),
        top_n: 50,
        max_len: 512,
    });
    let err = retrieve(&db, &o).unwrap_err();
    match &err {
        RetrieveError::Rerank(RerankError::ModelMissing(_)) => {}
        other => panic!("unexpected error: {other}"),
    }
    let fix = err.fix();
    assert!(fix.contains("huggingface-cli download"), "fix: {fix}");
    assert!(
        fix.contains("BAAI/bge-reranker-v2-m3"),
        "fix: {fix}"
    );
    assert!(
        fix.contains("953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
        "fix: {fix}"
    );
}

#[test]
fn reranked_output_serializes_with_scores_and_model() {
    let db = fixture_db("serde");
    let model = synthetic_model("serde-model");
    let mut o = opts();
    o.rerank = Some(RerankOptions {
        model_path: model,
        top_n: 50,
        max_len: 512,
    });
    let r = retrieve(&db, &o).unwrap();
    let json = serde_json::to_string_pretty(&r).unwrap();
    assert!(
        json.contains("rerank_score"),
        "json must carry rerank_score"
    );
    assert!(
        json.contains("reranker_model"),
        "json must carry reranker_model"
    );
    assert!(
        json.contains("reranker_sha256"),
        "json must carry reranker_sha256"
    );
    // And it round-trips through serde_json::Value.
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["results"].as_array().unwrap().len(), 4);
    assert!(v["results"][0]["rerank_score"].is_number());
}
