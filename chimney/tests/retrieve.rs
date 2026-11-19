//! `chimney retrieve` tests (CHIMNEY 10/10 Wave E, E1): hybrid
//! retrieval end to end through the built binary.
//!
//! - `--help` / `--version` exit 0; no args exits 2
//! - retrieve on a temp fixture DB (same 4-chunk deliberate fixture
//!   as `etl-retrieve`'s hybrid tests): `--rebuild` serves via the
//!   index, the second run reuses it, a post-index insert flips
//!   the vector leg to brute force — all visible in `meta.vec_via`
//! - FTS-only (no vector file), dimension mismatch (exit 1 with a
//!   `Fix:` line), missing DB (exit 1 with a `Fix:` line)
//!
//! Temp DBs only; the working DB and the canonical DB are never
//! touched.

use rusqlite::{params, Connection};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

fn chimney() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_chimney"))
}

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "chimney_retrieve_{tag}_{}_{}",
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

/// Temp fixture DB + query-vector file. Returns (db path, vec path).
fn fixture(base: &Path) -> (PathBuf, PathBuf) {
    let db = base.join("state.sqlite");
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
    let vec_file = base.join("query.json");
    std::fs::write(&vec_file, "[1, 0, 0, 0]").unwrap();
    (db, vec_file)
}

fn retrieve_cmd(db: &Path, vec_file: &Path) -> Command {
    let mut cmd = Command::new(chimney());
    cmd.arg("retrieve")
        .arg("--db")
        .arg(db)
        .arg("--query")
        .arg("zqxj")
        .arg("--vector-file")
        .arg(vec_file);
    cmd
}

fn run_json(cmd: &mut Command) -> Value {
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "retrieve failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "retrieve stdout is not JSON ({e}): {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn result_ids(v: &Value) -> Vec<&str> {
    v["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["chunk_id"].as_str().unwrap())
        .collect()
}

#[test]
fn retrieve_help_version_and_usage() {
    for flag in ["--help", "--version"] {
        let out = Command::new(chimney())
            .arg("retrieve")
            .arg(flag)
            .output()
            .unwrap();
        assert!(out.status.success(), "retrieve {flag}: exit {}", out.status);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(!stdout.trim().is_empty(), "retrieve {flag}: empty stdout");
        if flag == "--version" {
            assert!(stdout.contains("0.1.0"), "version must print 0.1.0");
        }
        if flag == "--help" {
            assert!(stdout.contains("Example"), "help must include an example");
        }
    }
    let out = Command::new(chimney()).arg("retrieve").output().unwrap();
    assert_eq!(out.status.code(), Some(2), "retrieve with no args must exit 2");
}

#[test]
fn retrieve_end_to_end_index_then_fallback() {
    let base = tmpdir("e2e");
    let (db, vec_file) = fixture(&base);

    // --rebuild: indexes built, vector leg via the index.
    let mut cmd = retrieve_cmd(&db, &vec_file);
    cmd.arg("--rebuild");
    let first = run_json(&mut cmd);
    assert_eq!(first["meta"]["vec_via"], "index");
    assert_eq!(first["meta"]["rebuilt"], true);
    assert_eq!(first["meta"]["vec_version"], "v0.1.9");
    assert_eq!(first["meta"]["rrf_k"], 60.0);
    assert_eq!(
        result_ids(&first),
        vec!["c_both", "c_fts", "c_vec", "c_neither"]
    );

    // Second run, no rebuild: index still fresh, still via index.
    let second = run_json(retrieve_cmd(&db, &vec_file).arg("--limit").arg("2"));
    assert_eq!(second["meta"]["vec_via"], "index");
    assert_eq!(result_ids(&second), vec!["c_both", "c_fts"]);

    // Post-index insert: the vector leg falls back to brute force
    // and the new row is visible.
    {
        let conn = Connection::open(&db).unwrap();
        insert_chunk(&conn, "c_new", "brand new words", &[1.0, 0.0, 0.0, 0.0]);
    }
    let third = run_json(&mut retrieve_cmd(&db, &vec_file));
    assert_eq!(third["meta"]["vec_via"], "brute-force");
    assert_eq!(third["meta"]["vec_index_stale"], true);
    assert!(result_ids(&third).contains(&"c_new"));
}

#[test]
fn retrieve_fts_only_and_failures() {
    let base = tmpdir("fts");
    let (db, vec_file) = fixture(&base);

    // No vector file: FTS-only.
    let out = Command::new(chimney())
        .arg("retrieve")
        .arg("--db")
        .arg(&db)
        .arg("--query")
        .arg("zqxj")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["meta"]["vec_via"], "unavailable");
    assert_eq!(result_ids(&v), vec!["c_both", "c_fts"]);

    // Wrong-dimension vector: exit 1 with a Fix line.
    let bad_vec = base.join("bad.json");
    std::fs::write(&bad_vec, "[1, 0]").unwrap();
    let out = Command::new(chimney())
        .arg("retrieve")
        .arg("--db")
        .arg(&db)
        .arg("--query")
        .arg("zqxj")
        .arg("--vector-file")
        .arg(&bad_vec)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("dimensions"), "stderr: {stderr}");
    assert!(stderr.contains("Fix:"), "stderr must name a fix: {stderr}");

    // Missing DB: exit 1 with a Fix line.
    let out = Command::new(chimney())
        .arg("retrieve")
        .arg("--db")
        .arg(base.join("nope.sqlite"))
        .arg("--query")
        .arg("zqxj")
        .arg("--vector-file")
        .arg(&vec_file)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("Fix:"), "stderr must name a fix: {stderr}");
}
