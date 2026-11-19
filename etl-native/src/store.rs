//! The real state store shared by the stateful rebuilds: one SQLite
//! database per run dir (`etl-native-state.db`, WAL mode), opened through
//! rusqlite. Tables mirror the organelle-contracts types the pipeline
//! stages; counts read from here are real reads, never fabricated.
//!
//! Write paths are approved by the host (`approve_write_path`) in each
//! organelle's `handle` BEFORE this module is called — this module never
//! invents a path, it only opens the approved one.
//!
//! Least privilege (CHIMNEY 10/10 D7): this module is the crate's
//! designated DB module — the ONLY place that holds a rusqlite
//! `Connection`. The work-order units never open a database or run
//! SQL: each unit calls ONE narrow path-taking function per
//! operation (inspect / store / search the vector store, replay a
//! receipt chain, read kv state, WAL status / checkpoint, metrics,
//! pipeline status, backup inspect / restore, acceptance persist /
//! verify / batch). Every function opens its own connection, runs
//! its queries, and closes it — no handle escapes. `open_state_db`
//! / `open_state_db_readonly` stay public for test seeding only;
//! `table_counts` / `queue_by_status` stay public as the building
//! blocks of `collect_metrics_at` / `pipeline_status_at`.

use rusqlite::backup::Backup;
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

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

// ---------------------------------------------------------------------------
// Narrow path-taking operations (CHIMNEY 10/10 D7)
// ---------------------------------------------------------------------------
//
// Each function below opens its own connection, runs exactly the
// queries one unit operation needs, and closes it. Error strings
// keep the stage context the units used before D7 ("prepare: ...",
// "rows: ...", "row: ...", "insert chunk: ...") so the units' error
// text is unchanged — they only add their op prefix.

// --- Vector store (wo105 check/store/search, wo107 evaluate) ---

/// One stored embedding row: chunk id, declared dims, raw BLOB.
#[derive(Debug, Clone)]
pub struct StoredEmbedding {
    pub chunk_id: String,
    pub dims: i64,
    pub vector_blob: Vec<u8>,
}

/// Expected `embeddings` columns, in order (the schema check).
const EXPECTED_EMBEDDING_COLUMNS: [&str; 4] = ["chunk_id", "vector_id", "dims", "vector"];

/// Everything `va.check` reports about the vector store, read in one
/// connection (snapshot-consistent). The finiteness /
/// dimension-consistency verdicts are computed by the caller from
/// `rows` + `dims` — this struct carries only measured facts.
#[derive(Debug)]
pub struct VectorStoreInspection {
    pub sqlite_version: String,
    pub vec_available: bool,
    pub vec_version: Option<String>,
    pub vec_probe_error: Option<String>,
    pub schema_ok: bool,
    pub row_count: i64,
    pub dims: Vec<i64>,
    pub rows: Vec<StoredEmbedding>,
}

/// Probe the vector store at `path` (read-only): SQLite version,
/// real `vec_version()` probe, schema check, row count, distinct
/// dims, every stored row. Dims/rows are read only when the schema
/// checks out (as before D7 — a wrong schema reports `schema_ok:
/// false` with no rows, never an error).
pub fn inspect_vector_store(path: &Path) -> Result<VectorStoreInspection, String> {
    let conn = open_state_db_readonly(path)?;
    let sqlite_version: String = conn
        .query_row("SELECT sqlite_version()", [], |r| r.get(0))
        .map_err(|e| format!("sqlite_version: {e}"))?;
    // Real vec-extension probe: succeeds only if the extension is loaded.
    let (vec_available, vec_probe_error, vec_version): (bool, Option<String>, Option<String>) =
        match conn.query_row("SELECT vec_version()", [], |r| r.get::<_, String>(0)) {
            Ok(v) => (true, None, Some(v)),
            Err(e) => (false, Some(e.to_string()), None),
        };
    let mut cols: Vec<String> = Vec::new();
    if let Ok(mut stmt) = conn.prepare("PRAGMA table_info(embeddings)") {
        if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(1)) {
            for row in rows.flatten() {
                cols.push(row);
            }
        }
    }
    let schema_ok = cols.iter().map(|c| c.as_str()).collect::<Vec<_>>() == EXPECTED_EMBEDDING_COLUMNS;
    let (mut row_count, mut dims, mut rows) = (0i64, Vec::new(), Vec::new());
    if schema_ok {
        row_count = conn
            .query_row("SELECT COUNT(*) FROM embeddings", [], |r| r.get(0))
            .unwrap_or(0);
        let mut stmt = conn
            .prepare("SELECT DISTINCT dims FROM embeddings")
            .map_err(|e| format!("distinct dims: {e}"))?;
        let dim_rows = stmt
            .query_map([], |r| r.get::<_, i64>(0))
            .map_err(|e| format!("dims rows: {e}"))?;
        for d in dim_rows.flatten() {
            dims.push(d);
        }
        rows = read_all_embeddings(&conn, "read rows")?;
    }
    Ok(VectorStoreInspection {
        sqlite_version,
        vec_available,
        vec_version,
        vec_probe_error,
        schema_ok,
        row_count,
        dims,
        rows,
    })
}

/// Read every stored embedding row (shared by the inspection and the
/// search/evaluate paths). `prepare_ctx` keeps the caller's exact
/// error context: the inspection used "read rows", search/evaluate
/// used "prepare" — the units' error text is unchanged.
fn read_all_embeddings(
    conn: &Connection,
    prepare_ctx: &str,
) -> Result<Vec<StoredEmbedding>, String> {
    let mut stmt = conn
        .prepare("SELECT chunk_id, dims, vector FROM embeddings")
        .map_err(|e| format!("{prepare_ctx}: {e}"))?;
    let rows = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, Vec<u8>>(2)?,
            ))
        })
        .map_err(|e| format!("rows: {e}"))?;
    let mut out = Vec::new();
    for row in rows {
        let (chunk_id, dims, vector_blob) =
            row.map_err(|e| format!("row: {e}"))?;
        out.push(StoredEmbedding {
            chunk_id,
            dims,
            vector_blob,
        });
    }
    Ok(out)
}

/// All stored embeddings at `path` (read-only) — the search
/// (wo105) and evaluate (wo107) input.
pub fn all_embeddings_at(path: &Path) -> Result<Vec<StoredEmbedding>, String> {
    let conn = open_state_db_readonly(path)?;
    read_all_embeddings(&conn, "prepare")
}

/// Store one embedding at `path` (creates the schema when absent —
/// `open_state_db`, as before D7). INSERT OR REPLACE on the chunk
/// id primary key.
pub fn store_embedding_at(
    path: &Path,
    chunk_id: &str,
    vector_id: &str,
    dims: i64,
    vector_blob: &[u8],
) -> Result<(), String> {
    let conn = open_state_db(path)?;
    conn.execute(
        "INSERT OR REPLACE INTO embeddings (chunk_id, vector_id, dims, vector) VALUES (?1, ?2, ?3, ?4)",
        rusqlite::params![chunk_id, vector_id, dims, vector_blob],
    )
    .map_err(|e| format!("insert: {e}"))?;
    Ok(())
}

// --- Receipt-chain replay (wo117) ---

/// One verified receipt, ready to apply. The chain verification
/// (hash recompute, link check, contiguity) stays in the unit —
/// this struct carries only the verified facts.
#[derive(Debug, Clone)]
pub struct ReplayReceipt {
    pub seq: i64,
    pub input_hash: String,
    pub output_hash: String,
    pub payload: Value,
}

/// Replay verified receipts into the kv store at `path`: every
/// payload operation (`put`/`delete`) plus the receipt records, in
/// ONE transaction (all or nothing). The caller verifies the chain
/// and validates every payload shape BEFORE calling — this function
/// still fails closed on a malformed payload, it just never sees
/// one in correct operation.
pub fn replay_receipts(path: &Path, receipts: &[ReplayReceipt]) -> Result<(), String> {
    let mut conn = open_state_db(path)?;
    let tx = conn
        .transaction()
        .map_err(|e| format!("begin transaction: {e}"))?;
    for r in receipts {
        apply_receipt_payload(&tx, &r.payload, r.seq)?;
        tx.execute(
            "INSERT OR REPLACE INTO receipts (seq, input_hash, output_hash, payload) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![
                r.seq,
                r.input_hash,
                r.output_hash,
                serde_json::to_string(&r.payload).unwrap_or_default(),
            ],
        )
        .map_err(|e| format!("record receipt {}: {e}", r.seq))?;
    }
    tx.commit().map_err(|e| format!("commit: {e}"))?;
    Ok(())
}

/// Apply one receipt payload's kv operation inside the transaction.
fn apply_receipt_payload(
    tx: &rusqlite::Transaction<'_>,
    payload: &Value,
    seq: i64,
) -> Result<(), String> {
    let what = format!("payload of receipt seq {seq}");
    let o = payload
        .as_object()
        .ok_or_else(|| format!("{what}: not an object"))?;
    let op = o
        .get("op")
        .and_then(|x| x.as_str())
        .ok_or_else(|| format!("{what}: missing or non-string field \"op\""))?;
    let key = o
        .get("key")
        .and_then(|x| x.as_str())
        .ok_or_else(|| format!("{what}: missing or non-string field \"key\""))?;
    match op {
        "put" => {
            let value = o
                .get("value")
                .ok_or_else(|| format!("{what}: put is missing field \"value\""))?;
            let value_str = match value {
                Value::String(s) => s.clone(),
                other => serde_json::to_string(other)
                    .map_err(|e| format!("{what}: value does not serialize: {e}"))?,
            };
            tx.execute(
                "INSERT OR REPLACE INTO kv (key, value) VALUES (?1, ?2)",
                rusqlite::params![key, value_str],
            )
            .map_err(|e| format!("{what}: kv put: {e}"))?;
        }
        "delete" => {
            tx.execute("DELETE FROM kv WHERE key = ?1", rusqlite::params![key])
                .map_err(|e| format!("{what}: kv delete: {e}"))?;
        }
        other => {
            return Err(format!(
                "{what}: unknown operation {other:?} (want \"put\" or \"delete\")"
            ));
        }
    }
    Ok(())
}

/// The rebuilt kv state at `path` (read-only), key-ordered.
pub fn read_kv_state(path: &Path) -> Result<BTreeMap<String, String>, String> {
    let conn = open_state_db_readonly(path)?;
    let mut stmt = conn
        .prepare("SELECT key, value FROM kv ORDER BY key")
        .map_err(|e| format!("prepare: {e}"))?;
    let rows = stmt
        .query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })
        .map_err(|e| format!("rows: {e}"))?;
    let mut out = BTreeMap::new();
    for row in rows {
        let (k, v) = row.map_err(|e| format!("row: {e}"))?;
        out.insert(k, v);
    }
    Ok(out)
}

// --- WAL management (wo125) ---

/// Live journal/WAL state: the four PRAGMA readings `wm.status`
/// reports. File sizes (`db_bytes`, `wal_bytes`) are the unit's
/// filesystem reads, not DB reads.
#[derive(Debug, Clone)]
pub struct WalStatus {
    pub journal_mode: String,
    pub page_count: i64,
    pub page_size: i64,
    pub freelist_count: i64,
}

/// Read the live WAL state at `path` (read-only).
pub fn wal_status(path: &Path) -> Result<WalStatus, String> {
    let conn = open_state_db_readonly(path)?;
    let journal_mode: String = conn
        .query_row("PRAGMA journal_mode", [], |r| r.get(0))
        .map_err(|e| format!("journal_mode: {e}"))?;
    let page_count: i64 = conn
        .query_row("PRAGMA page_count", [], |r| r.get(0))
        .map_err(|e| format!("page_count: {e}"))?;
    let page_size: i64 = conn
        .query_row("PRAGMA page_size", [], |r| r.get(0))
        .map_err(|e| format!("page_size: {e}"))?;
    let freelist_count: i64 = conn
        .query_row("PRAGMA freelist_count", [], |r| r.get(0))
        .map_err(|e| format!("freelist_count: {e}"))?;
    Ok(WalStatus {
        journal_mode,
        page_count,
        page_size,
        freelist_count,
    })
}

/// Checkpoint the WAL at `path`: two passes, PASSIVE then TRUNCATE.
/// Returns the PASSIVE pass's `(busy, log_frames,
/// checkpointed_frames)` — a single TRUNCATE would report
/// post-operation state (0/0), true but useless. Opens the file
/// directly (plain `Connection::open`, as before D7 — no schema
/// creation, no WAL pragma: the DB already exists).
pub fn checkpoint_wal(path: &Path) -> Result<(i64, i64, i64), String> {
    let conn = Connection::open(path).map_err(|e| format!("open: {e}"))?;
    let out: (i64, i64, i64) = conn
        .query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .map_err(|e| format!("wal_checkpoint PASSIVE: {e}"))?;
    let _: (i64, i64, i64) = conn
        .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .map_err(|e| format!("wal_checkpoint TRUNCATE: {e}"))?;
    Ok(out)
}

// --- Metrics / pipeline status (wo127, wo161) ---

/// Table counts + queue depth at `path` (read-only, one open) —
/// the `mt.collect` input.
pub fn collect_metrics_at(
    path: &Path,
) -> Result<(BTreeMap<String, i64>, BTreeMap<String, i64>), String> {
    let conn = open_state_db_readonly(path)?;
    let counts = table_counts(&conn)?;
    let queue = queue_by_status(&conn)?;
    Ok((counts, queue))
}

/// One `batches` row, with the stage as its stored string. The
/// string→`Stage` mapping is the unit's logic (wo161), not the
/// store's.
#[derive(Debug, Clone)]
pub struct BatchRow {
    pub batch_id: String,
    pub stage: String,
    pub manifest_hash: String,
    pub receipt_chain_head: String,
}

/// Live pipeline status at `path` (read-only, one open): table
/// counts, queue depth, journal mode, latest batch row. The
/// journal-mode and latest-batch reads are tolerant (unknown / None
/// on failure), as before D7 — a status read never fails on them.
#[derive(Debug)]
pub struct PipelineStatus {
    pub counts: BTreeMap<String, i64>,
    pub queue: BTreeMap<String, i64>,
    pub journal_mode: String,
    pub latest_batch: Option<BatchRow>,
}

pub fn pipeline_status_at(path: &Path) -> Result<PipelineStatus, String> {
    let conn = open_state_db_readonly(path)?;
    let counts = table_counts(&conn)?;
    let queue = queue_by_status(&conn)?;
    let journal_mode: String = conn
        .query_row("PRAGMA journal_mode", [], |r| r.get(0))
        .unwrap_or_else(|_| "unknown".to_string());
    let latest_batch: Option<BatchRow> = conn
        .query_row(
            "SELECT batch_id, stage, manifest_hash, receipt_chain_head FROM batches ORDER BY rowid DESC LIMIT 1",
            [],
            |r| {
                Ok(BatchRow {
                    batch_id: r.get(0)?,
                    stage: r.get(1)?,
                    manifest_hash: r.get(2)?,
                    receipt_chain_head: r.get(3)?,
                })
            },
        )
        .ok();
    Ok(PipelineStatus {
        counts,
        queue,
        journal_mode,
        latest_batch,
    })
}

// --- Backup inspect / restore (wo143) ---

/// The `integrity_check` verdict for one DB file: ok + messages +
/// table names. A file that is not a database reports ok=false with
/// the real SQLite error as its message — a verification verdict,
/// not an operator error.
#[derive(Debug, Clone)]
pub struct DbInspection {
    pub integrity_ok: bool,
    pub messages: Vec<String>,
    pub tables: Vec<String>,
}

/// Inspect one open connection (shared by the read-only inspect
/// and the post-restore inspect).
fn inspect_conn(conn: &Connection) -> Result<DbInspection, String> {
    let mut stmt = match conn.prepare("PRAGMA integrity_check") {
        Ok(s) => s,
        Err(e) => {
            return Ok(DbInspection {
                integrity_ok: false,
                messages: vec![format!("integrity_check failed: {e}")],
                tables: vec![],
            });
        }
    };
    let rows = match stmt.query_map([], |r| r.get::<_, String>(0)) {
        Ok(r) => r,
        Err(e) => {
            return Ok(DbInspection {
                integrity_ok: false,
                messages: vec![format!("integrity_check failed: {e}")],
                tables: vec![],
            });
        }
    };
    let mut messages = Vec::new();
    for row in rows {
        messages.push(row.map_err(|e| format!("integrity row: {e}"))?);
    }
    let integrity_ok = messages.len() == 1 && messages[0] == "ok";
    let mut tables: Vec<String> = Vec::new();
    let mut stmt = conn
        .prepare("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        .map_err(|e| format!("list tables: {e}"))?;
    let rows = stmt
        .query_map([], |r| r.get::<_, String>(0))
        .map_err(|e| format!("tables: {e}"))?;
    for row in rows {
        tables.push(row.map_err(|e| format!("table row: {e}"))?);
    }
    Ok(DbInspection {
        integrity_ok,
        messages,
        tables,
    })
}

/// Integrity-check the DB file at `path` without writing (read-only
/// open). Fails if the file does not exist.
pub fn inspect_db_at(path: &Path) -> Result<DbInspection, String> {
    if !path.exists() {
        return Err(format!("backup {} does not exist", path.display()));
    }
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| format!("open backup {}: {e}", path.display()))?;
    inspect_conn(&conn)
}

/// The post-restore verification report: integrity verdict +
/// messages + tables + per-table row counts (a count that fails to
/// read reports -1, as before D7).
#[derive(Debug)]
pub struct RestoreReport {
    pub integrity_ok: bool,
    pub integrity: Vec<String>,
    pub tables: Vec<String>,
    pub row_counts: BTreeMap<String, i64>,
}

/// Restore the backup at `backup_path` into `target_path` via the
/// rusqlite online backup API (`sqlite3_backup_step` to
/// completion), then integrity-check the restored DB and count its
/// tables. The caller verifies the backup BEFORE calling (a corrupt
/// backup must fail before the target is touched) and approves the
/// target path via the host.
pub fn restore_db_from_backup(
    backup_path: &Path,
    target_path: &Path,
) -> Result<RestoreReport, String> {
    if !backup_path.exists() {
        return Err(format!(
            "backup {} does not exist",
            backup_path.display()
        ));
    }
    let src = Connection::open_with_flags(backup_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| format!("open backup {}: {e}", backup_path.display()))?;
    let mut dst = Connection::open(target_path)
        .map_err(|e| format!("open target {}: {e}", target_path.display()))?;
    {
        let backup = Backup::new(&src, &mut dst).map_err(|e| format!("backup init: {e}"))?;
        backup
            .run_to_completion(100, Duration::from_millis(0), None)
            .map_err(|e| format!("backup run: {e}"))?;
    }
    drop(src);
    let inspection = inspect_conn(&dst)?;
    let mut row_counts = BTreeMap::new();
    for table in &inspection.tables {
        if table.starts_with("sqlite_") {
            continue;
        }
        let n: i64 = dst
            .query_row(&format!("SELECT COUNT(*) FROM \"{table}\""), [], |r| r.get(0))
            .unwrap_or(-1);
        row_counts.insert(table.clone(), n);
    }
    Ok(RestoreReport {
        integrity_ok: inspection.integrity_ok,
        integrity: inspection.messages,
        tables: inspection.tables,
        row_counts,
    })
}

// --- End-to-end acceptance (wo159) ---

/// One chunk row to persist (borrowed — the unit extracts these
/// from its computed `Chunk`s; the store stays decoupled from the
/// organelle-contracts types).
#[derive(Debug, Clone, Copy)]
pub struct ChunkRow<'a> {
    pub chunk_id: &'a str,
    pub source_id: &'a str,
    pub text: &'a str,
    pub start_off: i64,
    pub end_off: i64,
}

/// One entity row to persist. `aliases_json` is serialized by the
/// unit (its error context stays the unit's).
#[derive(Debug, Clone, Copy)]
pub struct EntityRow<'a> {
    pub entity_id: &'a str,
    pub canonical_name: &'a str,
    pub aliases_json: &'a str,
}

/// One triple row to persist. `state` is the unit's formatted state
/// string; `chunk_id` is the provenance anchor the unit extracted.
#[derive(Debug, Clone, Copy)]
pub struct TripleRow<'a> {
    pub subject: &'a str,
    pub verb: &'a str,
    pub object: &'a str,
    pub state: &'a str,
    pub valid_from: i64,
    pub valid_to: i64,
    pub chunk_id: &'a str,
}

/// Persist the acceptance run's chunks, entities, and triples at
/// `path` in ONE transaction (creates the schema when absent).
pub fn persist_acceptance(
    path: &Path,
    chunks: &[ChunkRow<'_>],
    entities: &[EntityRow<'_>],
    triples: &[TripleRow<'_>],
) -> Result<(), String> {
    let mut conn = open_state_db(path)?;
    let tx = conn
        .transaction()
        .map_err(|e| format!("begin transaction: {e}"))?;
    for c in chunks {
        tx.execute(
            "INSERT OR REPLACE INTO chunks (chunk_id, source_id, text, start_off, end_off) VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![c.chunk_id, c.source_id, c.text, c.start_off, c.end_off],
        )
        .map_err(|e| format!("insert chunk: {e}"))?;
    }
    for e in entities {
        tx.execute(
            "INSERT OR REPLACE INTO entities (entity_id, canonical_name, aliases_json) VALUES (?1, ?2, ?3)",
            rusqlite::params![e.entity_id, e.canonical_name, e.aliases_json],
        )
        .map_err(|e| format!("insert entity: {e}"))?;
    }
    for t in triples {
        tx.execute(
            "INSERT INTO triples (subject, verb, object, state, valid_from, valid_to, chunk_id) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![
                t.subject, t.verb, t.object,
                t.state,
                t.valid_from, t.valid_to,
                t.chunk_id,
            ],
        )
        .map_err(|e| format!("insert triple: {e}"))?;
    }
    tx.commit().map_err(|e| format!("commit: {e}"))?;
    Ok(())
}

/// Fresh-read verification counts: row counts per table + orphan
/// triples (triples whose chunk is absent). A count that fails to
/// read reports -1, as before D7.
#[derive(Debug, Clone, Copy)]
pub struct AcceptanceCounts {
    pub chunks: i64,
    pub entities: i64,
    pub triples: i64,
    pub orphan_triples: i64,
}

/// Verify from a FRESH read of the store at `path` (read-only open
/// — separate from the persist connection, as before D7).
pub fn verify_acceptance_counts(path: &Path) -> Result<AcceptanceCounts, String> {
    let conn = open_state_db_readonly(path)?;
    let chunks: i64 = conn
        .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))
        .unwrap_or(-1);
    let entities: i64 = conn
        .query_row("SELECT COUNT(*) FROM entities", [], |r| r.get(0))
        .unwrap_or(-1);
    let triples: i64 = conn
        .query_row("SELECT COUNT(*) FROM triples", [], |r| r.get(0))
        .unwrap_or(-1);
    let orphan_triples: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM triples WHERE chunk_id NOT IN (SELECT chunk_id FROM chunks)",
            [],
            |r| r.get(0),
        )
        .unwrap_or(-1);
    Ok(AcceptanceCounts {
        chunks,
        entities,
        triples,
        orphan_triples,
    })
}

/// Record the run's batch row at `path` (a second approved write,
/// same run). `stage` is the unit's formatted stage string.
pub fn record_batch(
    path: &Path,
    batch_id: &str,
    stage: &str,
    manifest_hash: &str,
    receipt_chain_head: &str,
) -> Result<(), String> {
    let conn = open_state_db(path)?;
    conn.execute(
        "INSERT OR REPLACE INTO batches (batch_id, stage, manifest_hash, receipt_chain_head) VALUES (?1, ?2, ?3, ?4)",
        rusqlite::params![batch_id, stage, manifest_hash, receipt_chain_head],
    )
    .map_err(|e| format!("insert batch: {e}"))?;
    Ok(())
}
