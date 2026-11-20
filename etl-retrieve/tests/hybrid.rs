//! Hybrid retrieval integration tests (E1).
//!
//! All tests run against TEMP file DBs built from the loader schema
//! (`chunks` + `embeddings`) — never the working DB, never the
//! canonical DB.
//!
//! The fixture is deliberately constructed so each leg alone misses
//! what the other catches:
//!
//! - `c_fts`: text contains the rare token `zqxj`, embedding FAR
//!   from the query (L2 2.0) — FTS finds it, vector ranks it last.
//! - `c_vec`: text has no rare token, embedding IS the query
//!   (L2 0.0) — vector ranks it first, FTS never sees it.
//! - `c_both`: rare token AND near embedding — both legs find it.
//! - `c_neither`: neither — both legs rank it low.
//!
//! Query text `zqxj`, query vector `[1, 0, 0, 0]` (dims 4).
//! FTS ranks: c_both 1, c_fts 2. Vector ranks: c_vec 1, c_both 2,
//! c_neither 3, c_fts 4. RRF sums over EVERY list a chunk appears
//! in, so with candidates >= 4 the hybrid order is c_both
//! (1/61+1/62), c_fts (1/62+1/64), c_vec (1/61), c_neither (1/63).
//! With candidates = 2 per leg the fusion is the clean
//! demonstration: FTS returns [c_both, c_fts], vector returns
//! [c_vec, c_both], hybrid is c_both, c_vec, c_fts — each leg
//! alone misses one of the top 3.

use etl_retrieve::index::{rebuild_all, resolve_selection, VecIndexStatus};
use etl_retrieve::search::{
    retrieve, search_fts, search_vec_bruteforce, search_vec_index, RetrieveOptions, VecVia,
};
use etl_retrieve::RetrieveError;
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

/// Temp file DB with the 4-chunk deliberate fixture. Returns the DB
/// path; indexes are NOT built (the test decides when to build).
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
    insert_chunk(&conn, "c_neither", "unrelated filler", &[-0.9, 0.0, 0.0, 0.0]);
    db
}

fn opts(vector: bool) -> RetrieveOptions {
    RetrieveOptions {
        query: QUERY.to_string(),
        query_vector: vector.then(|| QVEC.to_vec()),
        limit: 10,
        candidates: 10,
        model: None,
        config: None,
        rebuild: false,
        force_fallback: false,
        // E1 hybrid tests never rerank (the E4 rerank suite is
        // tests/rerank.rs).
        rerank: None,
    }
}

fn ids(result: &etl_retrieve::HybridResult) -> Vec<&str> {
    result
        .results
        .iter()
        .map(|h| h.chunk_id.as_str())
        .collect()
}

#[test]
fn hybrid_beats_either_leg_alone() {
    let db = fixture_db("hybrid");
    // Build the indexes first (explicit rebuild path).
    let mut o = opts(true);
    o.rebuild = true;
    let built = retrieve(&db, &o).unwrap();
    assert_eq!(built.meta.vec_via, VecVia::Index);
    assert!(built.meta.rebuilt);

    // Hybrid with 2 candidates per leg: FTS returns [c_both,
    // c_fts], vector returns [c_vec, c_both] — the fusion's top 3
    // contains what each leg alone misses.
    let mut o2 = opts(true);
    o2.candidates = 2;
    let hybrid = retrieve(&db, &o2).unwrap();
    assert_eq!(hybrid.meta.vec_via, VecVia::Index);
    assert_eq!(ids(&hybrid), vec!["c_both", "c_vec", "c_fts"]);
    assert_eq!(hybrid.results[0].chunk_id, "c_both");
    assert_eq!(hybrid.results[0].sources, vec!["fts", "vec"]);
    let top3 = ids(&hybrid);
    assert!(top3.contains(&"c_vec"), "hybrid top 3 must include c_vec");
    assert!(top3.contains(&"c_fts"), "hybrid top 3 must include c_fts");

    // Each leg alone, top 2, misses one of them.
    let conn = Connection::open(&db).unwrap();
    let fts = search_fts(&conn, QUERY, 2).unwrap();
    let fts_ids: Vec<&str> = fts.iter().map(|h| h.chunk_id.as_str()).collect();
    assert_eq!(fts_ids, vec!["c_both", "c_fts"]);
    assert!(!fts_ids.contains(&"c_vec"), "FTS alone misses c_vec");
    let vec = search_vec_index(&conn, &QVEC, 2).unwrap();
    let vec_ids: Vec<&str> = vec.iter().map(|h| h.chunk_id.as_str()).collect();
    assert_eq!(vec_ids, vec!["c_vec", "c_both"]);
    assert!(!vec_ids.contains(&"c_fts"), "vector alone misses c_fts");
}

#[test]
fn fallback_equals_index_results() {
    let db = fixture_db("fallback");
    let mut o = opts(true);
    o.rebuild = true;
    retrieve(&db, &o).unwrap();

    let via_index = retrieve(&db, &opts(true)).unwrap();
    assert_eq!(via_index.meta.vec_via, VecVia::Index);
    let mut o2 = opts(true);
    o2.force_fallback = true;
    let via_fallback = retrieve(&db, &o2).unwrap();
    assert_eq!(via_fallback.meta.vec_via, VecVia::BruteForce);

    // Identical ordered chunk lists, identical RRF scores (same
    // ranks), distances within float tolerance (f32 accumulation
    // in C vs Rust may differ in the last bits).
    assert_eq!(ids(&via_index), ids(&via_fallback));
    for (a, b) in via_index.results.iter().zip(via_fallback.results.iter()) {
        assert_eq!(a.chunk_id, b.chunk_id);
        assert_eq!(a.rrf_score, b.rrf_score);
        assert_eq!(a.fts_rank, b.fts_rank);
        assert_eq!(a.vec_rank, b.vec_rank);
        match (a.vec_distance, b.vec_distance) {
            (Some(x), Some(y)) => {
                assert!((x - y).abs() < 1e-4, "{x} vs {y} for {}", a.chunk_id)
            }
            _ => panic!("both runs must report vec_distance"),
        }
    }

    // Leg-level equality too: index KNN vs brute-force scan.
    let conn = Connection::open(&db).unwrap();
    let sel = resolve_selection(&conn, None, None).unwrap();
    let idx = search_vec_index(&conn, &QVEC, 10).unwrap();
    let bf = search_vec_bruteforce(&conn, &sel, &QVEC, 10).unwrap();
    assert_eq!(
        idx.iter().map(|h| &h.chunk_id).collect::<Vec<_>>(),
        bf.iter().map(|h| &h.chunk_id).collect::<Vec<_>>()
    );
}

#[test]
fn stale_index_falls_back_to_brute_force_and_sees_new_rows() {
    let db = fixture_db("stale");
    let mut o = opts(true);
    o.rebuild = true;
    retrieve(&db, &o).unwrap();

    // Insert a new chunk AFTER the index was built: the index is
    // now stale. The new chunk is an exact vector match for the
    // query — the stale index cannot see it, the fallback can.
    {
        let conn = Connection::open(&db).unwrap();
        insert_chunk(&conn, "c_new", "brand new words", &[1.0, 0.0, 0.0, 0.0]);
    }
    let conn = Connection::open(&db).unwrap();
    let sel = resolve_selection(&conn, None, None).unwrap();
    assert_eq!(
        etl_retrieve::index::vec_index_status(&conn, &sel).unwrap(),
        VecIndexStatus::Stale
    );

    let r = retrieve(&db, &opts(true)).unwrap();
    assert_eq!(r.meta.vec_via, VecVia::BruteForce);
    assert!(r.meta.vec_index_stale);
    // c_new ties c_vec at distance 0.0; tie-break is chunk_id, so
    // c_new is vec rank 1. Full fallback order, pinned: c_both
    // (1/61+1/63), c_fts (1/62+1/65), c_new (1/61), c_vec (1/62),
    // c_neither (1/64).
    assert_eq!(
        ids(&r),
        vec!["c_both", "c_fts", "c_new", "c_vec", "c_neither"]
    );
    let c_new = r.results.iter().find(|h| h.chunk_id == "c_new").unwrap();
    assert_eq!(c_new.vec_rank, Some(1));
}

#[test]
fn rebuild_from_source_reproduces_the_index() {
    let db = fixture_db("rebuild");
    let mut o = opts(true);
    o.rebuild = true;
    let first = retrieve(&db, &o).unwrap();
    let count_before: i64 = {
        let conn = Connection::open(&db).unwrap();
        conn.query_row("SELECT count(*) FROM chunks_vec", [], |r| r.get(0))
            .unwrap()
    };
    assert_eq!(count_before, 4);

    // Destroy every shadow table + the meta, then rebuild.
    {
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            "DROP TABLE chunks_fts; DROP TABLE chunks_vec; DROP TABLE retrieve_index_meta;",
        )
        .unwrap();
    }
    let second = retrieve(&db, &o).unwrap();
    let count_after: i64 = {
        let conn = Connection::open(&db).unwrap();
        conn.query_row("SELECT count(*) FROM chunks_vec", [], |r| r.get(0))
            .unwrap()
    };
    assert_eq!(count_after, count_before);
    assert_eq!(ids(&first), ids(&second));
    for (a, b) in first.results.iter().zip(second.results.iter()) {
        assert_eq!(a.rrf_score, b.rrf_score);
    }
    // Fingerprints stored for both indexes.
    let conn = Connection::open(&db).unwrap();
    let meta_rows: i64 = conn
        .query_row("SELECT count(*) FROM retrieve_index_meta", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(meta_rows, 2);
    // Rebuild is also directly callable and idempotent.
    let mut conn = Connection::open(&db).unwrap();
    let sel = resolve_selection(&conn, None, None).unwrap();
    let (fts_fp, vec_fp) = rebuild_all(&mut conn, Some(&sel)).unwrap();
    assert_eq!(fts_fp.chunks_count, 4);
    assert_eq!(vec_fp.unwrap().emb_count, 4);
}

#[test]
fn missing_index_falls_back_without_rebuild() {
    // No --rebuild ever run: the vec index does not exist, so the
    // first retrieve serves the vector leg by brute force — and
    // still returns the full hybrid order.
    let db = fixture_db("missing");
    let r = retrieve(&db, &opts(true)).unwrap();
    assert_eq!(r.meta.vec_via, VecVia::BruteForce);
    assert!(!r.meta.vec_index_stale);
    // Full RRF order with all 4 chunks in the vector leg: c_both
    // (1/61+1/62), c_fts (1/62+1/64), c_vec (1/61), c_neither (1/63).
    assert_eq!(ids(&r), vec!["c_both", "c_fts", "c_vec", "c_neither"]);
    // The FTS index, by contrast, was auto-built (it has no
    // brute-force fallback).
    let conn = Connection::open(&db).unwrap();
    let fts_rows: i64 = conn
        .query_row("SELECT count(*) FROM chunks_fts", [], |r| r.get(0))
        .unwrap();
    assert_eq!(fts_rows, 4);
}

#[test]
fn no_vector_file_is_fts_only() {
    let db = fixture_db("fts-only");
    let r = retrieve(&db, &opts(false)).unwrap();
    assert_eq!(r.meta.vec_via, VecVia::Unavailable);
    assert_eq!(r.meta.vec_hits, 0);
    assert_eq!(ids(&r), vec!["c_both", "c_fts"]);
    assert!(r.results.iter().all(|h| h.sources == vec!["fts"]));
}

#[test]
fn stale_fts_index_rebuilds_automatically() {
    let db = fixture_db("fts-stale");
    let mut o = opts(false);
    o.rebuild = true;
    retrieve(&db, &o).unwrap();
    // New chunk with the rare token, far vector: findable only via
    // FTS, and only if the stale FTS index was rebuilt.
    {
        let conn = Connection::open(&db).unwrap();
        insert_chunk(&conn, "c_late", "zqxj late arrival", &[-1.0, 0.0, 0.0, 0.0]);
    }
    let r = retrieve(&db, &opts(false)).unwrap();
    assert!(ids(&r).contains(&"c_late"), "FTS must see the new row");
}

#[test]
fn dimension_mismatch_fails_closed() {
    let db = fixture_db("dims");
    let mut o = opts(true);
    o.query_vector = Some(vec![1.0, 0.0]); // 2 dims, index is 4
    let err = retrieve(&db, &o).unwrap_err();
    assert!(
        matches!(err, RetrieveError::DimensionMismatch { got: 2, expected: 4, .. }),
        "unexpected error: {err}"
    );
}

#[test]
fn missing_db_and_empty_db_fail_closed() {
    let missing = tmpdir("missing-db").join("nope.sqlite");
    let err = retrieve(&missing, &opts(true)).unwrap_err();
    assert!(matches!(err, RetrieveError::DbMissing(_)));

    let dir = tmpdir("empty-db");
    let db = dir.join("empty.sqlite");
    {
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            "CREATE TABLE chunks (id TEXT PRIMARY KEY, text TEXT);
             CREATE TABLE embeddings (chunk_id TEXT, model TEXT, dimensions INTEGER, config TEXT, source_hash TEXT, vector BLOB, created_at TEXT, PRIMARY KEY(chunk_id, model, config));",
        )
        .unwrap();
    }
    let err = retrieve(&db, &opts(false)).unwrap_err();
    assert!(matches!(err, RetrieveError::NoChunks { .. }));
}

#[test]
fn retrieve_never_writes_source_tables() {
    let db = fixture_db("readonly-source");
    let before: (String, Vec<u8>) = {
        let conn = Connection::open(&db).unwrap();
        conn.query_row(
            "SELECT c.text, e.vector FROM chunks c JOIN embeddings e ON e.chunk_id = c.id WHERE c.id = 'c_both'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap()
    };
    let mut o = opts(true);
    o.rebuild = true;
    retrieve(&db, &o).unwrap();
    retrieve(&db, &opts(true)).unwrap();
    let after: (String, Vec<u8>) = {
        let conn = Connection::open(&db).unwrap();
        conn.query_row(
            "SELECT c.text, e.vector FROM chunks c JOIN embeddings e ON e.chunk_id = c.id WHERE c.id = 'c_both'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap()
    };
    assert_eq!(before, after);
    // ...and the source row counts are unchanged.
    let conn = Connection::open(&db).unwrap();
    let (c, e): (i64, i64) = conn
        .query_row(
            "SELECT (SELECT count(*) FROM chunks), (SELECT count(*) FROM embeddings)",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!((c, e), (4, 4));
}

#[test]
fn text_excerpts_are_attached() {
    let db = fixture_db("excerpts");
    let r = retrieve(&db, &opts(false)).unwrap();
    let top = &r.results[0];
    assert_eq!(top.chunk_id, "c_both");
    assert_eq!(top.text_excerpt.as_deref(), Some("zqxj common"));
    assert_eq!(top.text_len, Some(11));
}
