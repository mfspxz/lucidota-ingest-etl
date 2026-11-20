//! Golden capture for the E1 byte-identity test (E4 lane).
//!
//! Captures `tests/fixtures/golden-unreranked.json` from the
//! UNMODIFIED E1 base: run ONLY with `etl-retrieve/src/`
//! byte-identical to the E1 merge (979eee7) — verified by the
//! lane with `git diff 979eee7 HEAD -- etl-retrieve/src/`
//! (empty) before this run. The original capture script
//! (/tmp/capture_golden.py) was lost in the daemon restart and
//! the golden file was never committed, so this Rust test
//! replaces it (100% Rust lane rule).
//!
//! Run by the coordinator's central verify (per-worktree builds
//! are blocked on the duckdb recompile): check out the E4 base,
//! run this test, commit the golden, then delete this file — it
//! is a capture tool, not part of the suite.
//!
//! Fixture DB + options are copied verbatim from
//! `tests/hybrid.rs` (same ids, texts, vectors; query "zqxj",
//! vector [1,0,0,0], limit 10, candidates 10, no rebuild).

use etl_retrieve::search::{retrieve, RetrieveOptions};
use rusqlite::{params, Connection};
use std::path::PathBuf;

const QUERY: &str = "zqxj";
const QVEC: [f32; 4] = [1.0, 0.0, 0.0, 0.0];

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "etl_retrieve_{tag}_{}_{}",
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

#[test]
fn capture_golden_unreranked() {
    let db = fixture_db("golden-capture");
    let opts = RetrieveOptions {
        query: QUERY.to_string(),
        query_vector: Some(QVEC.to_vec()),
        limit: 10,
        candidates: 10,
        model: None,
        config: None,
        rebuild: false,
        force_fallback: false,
        rerank: None,
    };
    let result = retrieve(&db, &opts).unwrap();
    let json = serde_json::to_string_pretty(&result).unwrap();
    assert!(
        !json.contains("rerank"),
        "base output must not mention reranking"
    );
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/golden-unreranked.json");
    std::fs::write(&out, format!("{json}\n")).unwrap();
    eprintln!(
        "E4 GOLDEN CAPTURED: {} bytes -> {}",
        json.len(),
        out.display()
    );
}
