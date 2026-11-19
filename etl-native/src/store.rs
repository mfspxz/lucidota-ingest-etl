//! The real state store shared by the stateful rebuilds: one SQLite
//! database per run dir (`etl-native-state.db`, WAL mode), opened through
//! rusqlite. Tables mirror the organelle-contracts types the pipeline
//! stages; counts read from here are real reads, never fabricated.
//!
//! Write paths are approved by the host (`approve_write_path`) in each
//! organelle's `handle` BEFORE this module is called — this module never
//! invents a path, it only opens the approved one.

use rusqlite::{Connection, OpenFlags};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// File name of the state DB inside a run/store dir.
pub const STATE_DB_FILE: &str = "etl-native-state.db";

/// Tables the store owns, in creation order.
pub const KNOWN_TABLES: &[&str] = &[
    "chunks",
    "entities",
    "triples",
    "embeddings",
    "batches",
    "kv",
    "receipts",
    "queue",
];

pub fn state_db_path(store_dir: &Path) -> PathBuf {
    store_dir.join(STATE_DB_FILE)
}

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    text TEXT NOT NULL,
    start_off INTEGER NOT NULL,
    end_off INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY,
    canonical_name TEXT NOT NULL,
    aliases_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS triples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject TEXT NOT NULL,
    verb TEXT NOT NULL,
    object TEXT NOT NULL,
    state TEXT NOT NULL,
    valid_from INTEGER NOT NULL,
    valid_to INTEGER NOT NULL,
    chunk_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id TEXT PRIMARY KEY,
    vector_id TEXT NOT NULL,
    dims INTEGER NOT NULL,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS batches (
    batch_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    manifest_hash TEXT NOT NULL,
    receipt_chain_head TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS receipts (
    seq INTEGER PRIMARY KEY,
    input_hash TEXT NOT NULL,
    output_hash TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    op TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
"#;

/// Open (creating) the state DB at an already host-approved path:
/// WAL journal mode, foreign keys on, schema created.
pub fn open_state_db(path: &Path) -> Result<Connection, String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create store dir: {e}"))?;
    }
    let conn = Connection::open(path).map_err(|e| format!("open state db: {e}"))?;
    conn.pragma_update(None, "journal_mode", "WAL")
        .map_err(|e| format!("journal_mode WAL: {e}"))?;
    conn.pragma_update(None, "foreign_keys", "ON")
        .map_err(|e| format!("foreign_keys: {e}"))?;
    conn.execute_batch(SCHEMA)
        .map_err(|e| format!("create schema: {e}"))?;
    Ok(conn)
}

/// Open the state DB read-only. Fails if the file does not exist — a
/// read op must never create state as a side effect.
pub fn open_state_db_readonly(path: &Path) -> Result<Connection, String> {
    if !path.exists() {
        return Err(format!("state db {} does not exist", path.display()));
    }
    Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| format!("open state db read-only: {e}"))
}

/// Row counts for every known table that exists. Tables that do not
/// exist are absent from the map (never reported as zero — absent
/// means absent).
pub fn table_counts(conn: &Connection) -> Result<BTreeMap<String, i64>, String> {
    let mut out = BTreeMap::new();
    for table in KNOWN_TABLES {
        let exists: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?1",
                [table],
                |r| r.get(0),
            )
            .map_err(|e| format!("sqlite_master check {table}: {e}"))?;
        if exists == 0 {
            continue;
        }
        let n: i64 = conn
            .query_row(&format!("SELECT COUNT(*) FROM \"{table}\""), [], |r| r.get(0))
            .map_err(|e| format!("count {table}: {e}"))?;
        out.insert(table.to_string(), n);
    }
    Ok(out)
}

/// Queue depth grouped by status (empty map when the queue table is
/// absent or empty).
pub fn queue_by_status(conn: &Connection) -> Result<BTreeMap<String, i64>, String> {
    let mut out = BTreeMap::new();
    let mut stmt = match conn.prepare("SELECT status, COUNT(*) FROM queue GROUP BY status") {
        Ok(s) => s,
        Err(_) => return Ok(out),
    };
    let rows = stmt
        .query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
        })
        .map_err(|e| format!("queue by status: {e}"))?;
    for row in rows {
        let (status, n) = row.map_err(|e| format!("queue row: {e}"))?;
        out.insert(status, n);
    }
    Ok(out)
}

/// Encode an f32 vector as little-endian bytes for the BLOB column.
pub fn vec_to_blob(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Decode a BLOB back to f32s. `None` when the length is not a
/// multiple of 4 (corrupt row — the caller fails closed).
pub fn blob_to_vec(b: &[u8]) -> Option<Vec<f32>> {
    if b.len() % 4 != 0 {
        return None;
    }
    Some(
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

/// Cosine similarity. `None` on dimension mismatch or a zero-norm
/// vector (undefined, not zero — the caller decides how to report it).
pub fn cosine(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64) * (*x as f64);
        nb += (*y as f64) * (*y as f64);
    }
    let denom = (na * nb).sqrt();
    if denom == 0.0 {
        return None;
    }
    Some((dot / denom) as f32)
}
