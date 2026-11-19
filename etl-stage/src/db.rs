//! SQLite state for the staging stage: the WORKING DB copy ONLY.
//!
//! ## The fail-closed path guard (HARD RULE)
//!
//! `StageDb::open` REFUSES the canonical DB
//! (`~/workspace/drive-archive-embed/extracted/drive-run/state.sqlite`)
//! and anything under `extracted/drive-run/`, by canonical-path
//! comparison. The production target is the working copy
//! (`~/workspace/drive-archive-embed/work/state-2026-11-18.sqlite`);
//! tests use temp DBs. A path that cannot be canonicalized (missing
//! file) is refused — the DB must exist; this stage never creates a
//! database file from nothing. Tests create their own DBs via the
//! `#[cfg(test)]` helper `create_test_db`; production code never calls
//! it.
//!
//! ## Single-writer discipline (WO-124, real enforcement)
//!
//! The phase-11 u5 unit proves the single-writer logic in memory; the
//! REAL enforcement is here: a process-wide `Mutex` held for the whole
//! run (`StageDb` owns the guard), ONE connection, and ONE transaction
//! for all of a run's writes. SQLite's own file locking covers
//! cross-process writers. Never run two `StageDb` opens concurrently in
//! one process — the second blocks on the mutex until the first drops.
//!
//! ## WAL policy (WO-125, real counterpart)
//!
//! The phase-11 u6 unit's WAL management is simulated; the real policy
//! is here: when `wal_mode` is set, the stage issues
//! `PRAGMA journal_mode=WAL` + `PRAGMA synchronous=NORMAL` on open and
//! `PRAGMA wal_checkpoint(TRUNCATE)` after commit. The dry-run path
//! leaves the journal mode untouched (zero-impact proof runs).
//!
//! ## Schema (production DDL, copied verbatim)
//!
//! * `embeddings(chunk_id, model, dimensions, config, source_hash,
//!   vector BLOB, created_at; PK(chunk_id, model, config))` — vector is
//!   f32 little-endian (verified 2026-11-18: 2048 dims → 8192-byte
//!   BLOB, first values small finite floats).
//! * `fulltext` — FTS5 virtual table `(chunk_id UNINDEXED, source_id
//!   UNINDEXED, text)`. No unique constraint, so upsert =
//!   delete-by-chunk_id then insert (mirrors u5's `FtsIndex::upsert`
//!   replace-by-chunk_id semantics).
//! * `fts_source_rows(fts_rowid INTEGER PK, source_id TEXT NOT NULL)` —
//!   maps a fulltext rowid to its source. Maintained on every FTS
//!   write: stale mappings for deleted rows are removed, the new
//!   rowid is inserted.
//!
//! `source_hash` is caller-supplied (the custody stage's
//! `SourceDoc.content_hash` — sha256 of the SOURCE bytes). It is NOT
//! the chunk sha256 (verified: `embeddings.source_hash !=
//! chunks.sha256` in production) and the stage never invents it.
//!
//! ## Least privilege (CHIMNEY 10/10 D7)
//!
//! This module is the stage's designated DB module: it is the ONLY
//! place in the crate that holds a rusqlite `Connection` or
//! `Transaction`. Callers get narrow surfaces only — [`StageDb`]
//! methods for reads (`stored_source_hashes`, `read_index_sets`,
//! `read_vector`) and [`StageTx`] for the run's single write
//! transaction (upsert embedding / FTS batch / in-transaction
//! read-back / commit / rollback). The free functions that used to
//! take `&Connection`/`&Transaction` are private here; the flow
//! (`flow.rs`) and the pipeline (`etl-pipeline`) never see a raw
//! handle. `StageDb::conn` survives ONLY as a `#[cfg(test)]`
//! escape hatch for test assertions (raw COUNT / MATCH queries) —
//! production code cannot call it.

use rusqlite::{params, Connection, Transaction};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};
use thiserror::Error;

/// The canonical DB path (relative to $HOME). `StageDb::open` refuses
/// this exact canonical path and anything under its directory.
const CANONICAL_DB_SUFFIX: &str = "drive-archive-embed/extracted/drive-run/state.sqlite";
const CANONICAL_DIR_SUFFIX: &str = "drive-archive-embed/extracted/drive-run";

/// Process-wide single-writer lock. Held by every open `StageDb` for
/// the whole run.
static DB_WRITE_LOCK: Mutex<()> = Mutex::new(());

#[derive(Debug, Error)]
pub enum DbError {
    #[error("refusing to open the canonical DB (working copy only): {0} Fix: copy the canonical DB to a working path outside ~/drive-archive-embed/extracted/drive-run/ and pass that --db path")]
    CanonicalDb(String),
    #[error("db path does not exist: {0} Fix: create the DB file first, or pass an existing --db path")]
    MissingDb(String),
    #[error("sqlite error: {0} Fix: check the --db path is a valid SQLite file with the stage schema; re-run ensure_schema on a fresh copy")]
    Sqlite(String),
    #[error("io error: {0} Fix: check the file path exists and is readable, then re-run")]
    Io(String),
}

impl DbError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            DbError::CanonicalDb(_) => "copy the canonical DB to a working path outside ~/drive-archive-embed/extracted/drive-run/ and pass that --db path",
            DbError::MissingDb(_) => "create the DB file first, or pass an existing --db path",
            DbError::Sqlite(_) => "check the --db path is a valid SQLite file with the stage schema; re-run ensure_schema on a fresh copy",
            DbError::Io(_) => "check the file path exists and is readable, then re-run",
        })
    }
}

fn sql_err(e: rusqlite::Error) -> DbError {
    DbError::Sqlite(e.to_string())
}

impl From<rusqlite::Error> for DbError {
    fn from(e: rusqlite::Error) -> Self {
        sql_err(e)
    }
}

/// One staged embedding row, ready for the DB.
#[derive(Debug, Clone)]
pub struct DbEmbeddingRow {
    pub chunk_id: String,
    pub model: String,
    pub dimensions: usize,
    pub config: String,
    pub source_hash: String,
    pub vector_blob: Vec<u8>,
    pub created_at: String,
}

/// Counts for one transaction's writes (real measured numbers for the
/// receipt — never fabricated).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WriteCounts {
    pub embeddings_upserted: u64,
    pub fts_deleted: u64,
    pub fts_inserted: u64,
    pub fts_mappings_deleted: u64,
    pub fts_mappings_inserted: u64,
}

/// An open staging DB: one connection + the process-wide write lock.
/// Dropping it releases the lock.
pub struct StageDb {
    conn: Connection,
    #[allow(dead_code)]
    _write_guard: MutexGuard<'static, ()>,
    wal_mode: bool,
}

/// The production DDL for the tables this stage writes, verbatim.
/// Used by `ensure_schema` (no-op on the production working DB, which
/// already has these tables; creates them in fresh test DBs).
pub const SCHEMA_SQL: &str = "
CREATE TABLE IF NOT EXISTS embeddings(chunk_id TEXT,model TEXT,dimensions INTEGER,config TEXT,source_hash TEXT,vector BLOB,created_at TEXT,PRIMARY KEY(chunk_id,model,config));
CREATE VIRTUAL TABLE IF NOT EXISTS fulltext USING fts5(chunk_id UNINDEXED,source_id UNINDEXED,text);
CREATE TABLE IF NOT EXISTS fts_source_rows(fts_rowid INTEGER PRIMARY KEY,source_id TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS fts_source_rows_source ON fts_source_rows(source_id);
";

impl StageDb {
    /// Open the staging DB at `path` with the fail-closed guards:
    /// refuses the canonical DB, refuses missing files, takes the
    /// process-wide write lock, and (when `wal_mode`) applies the real
    /// WAL policy. `ensure_schema` is NOT called here — production
    /// callers use the existing schema; tests call it explicitly.
    pub fn open(path: &Path, wal_mode: bool) -> Result<Self, DbError> {
        let canon = path
            .canonicalize()
            .map_err(|_| DbError::MissingDb(path.display().to_string()))?;
        let canon_str = canon.to_string_lossy();
        if canon_str.ends_with(CANONICAL_DB_SUFFIX)
            || canon_str.contains(&format!("{CANONICAL_DIR_SUFFIX}/"))
            || canon_str.ends_with(CANONICAL_DIR_SUFFIX)
        {
            return Err(DbError::CanonicalDb(canon.display().to_string()));
        }
        if !canon.is_file() {
            return Err(DbError::MissingDb(canon.display().to_string()));
        }
        // The lock is taken BEFORE opening the connection so no two
        // StageDbs can interleave even at open time.
        let guard = DB_WRITE_LOCK.lock().map_err(|e| {
            DbError::Sqlite(format!("write lock poisoned: {e}"))
        })?;
        let conn = Connection::open(&canon).map_err(sql_err)?;
        // Busy timeout: a concurrent READER (or another process's
        // writer) waits briefly instead of failing instantly. The
        // stage is the only writer by discipline; this is belt and
        // braces, not a second writer.
        conn.busy_timeout(std::time::Duration::from_secs(30)).map_err(sql_err)?;
        if wal_mode {
            let mode: String = conn
                .query_row("PRAGMA journal_mode=WAL", [], |r| r.get(0))
                .map_err(sql_err)?;
            if mode.to_lowercase() != "wal" {
                return Err(DbError::Sqlite(format!(
                    "journal_mode=WAL refused (got {mode}); refusing to proceed without the WAL policy"
                )));
            }
            conn.execute_batch("PRAGMA synchronous=NORMAL").map_err(sql_err)?;
        }
        Ok(StageDb { conn, _write_guard: guard, wal_mode })
    }

    /// Create the stage's tables if missing (test DBs + fresh DBs).
    /// A no-op on the production working DB.
    pub fn ensure_schema(&self) -> Result<(), DbError> {
        self.conn.execute_batch(SCHEMA_SQL).map_err(sql_err)
    }

    /// The journal mode currently in effect (for receipts/tests).
    pub fn journal_mode(&self) -> Result<String, DbError> {
        self.conn
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .map_err(sql_err)
    }

    /// Test-only escape hatch for raw assertions (COUNT / MATCH
    /// queries in tests). Production code cannot call it — the
    /// least-privilege boundary (D7) routes all production reads
    /// through the methods below.
    #[cfg(test)]
    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    /// Begin the run's single write transaction. All writes happen
    /// inside it; the caller commits or rolls back. Returns a
    /// [`StageTx`] — the caller never sees the raw `Transaction`.
    pub fn transaction(&mut self) -> Result<StageTx<'_>, DbError> {
        Ok(StageTx {
            tx: self.conn.transaction().map_err(sql_err)?,
        })
    }

    /// Read the stored `(chunk_id, source_hash)` pairs for `chunk_ids`
    /// (change detection input). Chunks absent from the embeddings
    /// table are simply missing from the result.
    pub fn stored_source_hashes(
        &self,
        chunk_ids: &[String],
    ) -> Result<Vec<(String, String)>, DbError> {
        stored_source_hashes(&self.conn, chunk_ids)
    }

    /// Read the chunk ids present in the FTS index and in the vector
    /// (embeddings) table, restricted to `chunk_ids` (u7
    /// reconciliation input). Post-commit read-back; for the
    /// pre-commit read-back (sees uncommitted writes) use
    /// [`StageTx::read_index_sets`].
    pub fn read_index_sets(
        &self,
        chunk_ids: &[String],
    ) -> Result<(Vec<String>, Vec<String>), DbError> {
        read_index_sets(&self.conn, chunk_ids)
    }

    /// Read one stored embedding vector back as f32s (read-back
    /// verification). Returns None when the row is absent.
    pub fn read_vector(
        &self,
        chunk_id: &str,
        model: &str,
        config: &str,
    ) -> Result<Option<Vec<f32>>, DbError> {
        read_vector(&self.conn, chunk_id, model, config)
    }

    /// Checkpoint the WAL (TRUNCATE) after a commit. Only when
    /// `wal_mode` is set; a no-op otherwise. Returns the raw
    /// `(busy, log_frames, checkpointed_frames)` triple for the receipt.
    pub fn checkpoint(&self) -> Result<(i64, i64, i64), DbError> {
        if !self.wal_mode {
            return Ok((0, 0, 0));
        }
        let (busy, log, ckpt) = self
            .conn
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })
            .map_err(sql_err)?;
        Ok((busy, log, ckpt))
    }
}

/// The run's single write transaction, behind a narrow API
/// (CHIMNEY 10/10 D7). The flow writes through these five methods
/// only — upsert embedding, upsert FTS (single + batch), the
/// in-transaction read-back, commit, rollback. Dropping a `StageTx`
/// without committing rolls back, exactly as rusqlite's `Transaction`
/// does (the inner transaction is dropped uncommitted).
pub struct StageTx<'t> {
    tx: Transaction<'t>,
}

impl<'t> StageTx<'t> {
    /// Upsert one embedding row (INSERT OR REPLACE on the
    /// `(chunk_id, model, config)` primary key). Returns 1.
    pub fn upsert_embedding(&self, row: &DbEmbeddingRow) -> Result<u64, DbError> {
        upsert_embedding(&self.tx, row)
    }

    /// Upsert one FTS row. See the `upsert_fts` warning: never call
    /// in a per-chunk loop over a real batch — use
    /// `upsert_fts_batch`.
    pub fn upsert_fts(
        &self,
        chunk_id: &str,
        source_id: &str,
        text: &str,
    ) -> Result<WriteCounts, DbError> {
        upsert_fts(&self.tx, chunk_id, source_id, text)
    }

    /// Upsert a whole batch of FTS rows with ONE full-table scan for
    /// the deletes.
    pub fn upsert_fts_batch(
        &self,
        items: &[(&str, &str, &str)],
    ) -> Result<WriteCounts, DbError> {
        upsert_fts_batch(&self.tx, items)
    }

    /// Read the FTS/vector index sets INSIDE the transaction (sees
    /// uncommitted writes — exactly what the flow's pre-commit
    /// consistency check needs).
    pub fn read_index_sets(
        &self,
        chunk_ids: &[String],
    ) -> Result<(Vec<String>, Vec<String>), DbError> {
        read_index_sets(&self.tx, chunk_ids)
    }

    /// Commit the transaction.
    pub fn commit(self) -> Result<(), DbError> {
        self.tx.commit().map_err(sql_err)
    }

    /// Roll the transaction back explicitly.
    pub fn rollback(self) -> Result<(), DbError> {
        self.tx.rollback().map_err(sql_err)
    }
}

/// Upsert one embedding row inside `tx` (INSERT OR REPLACE on the
/// `(chunk_id, model, config)` primary key). Returns 1 (one row
/// written — REPLACE counts as one upsert, whether insert or replace).
fn upsert_embedding(tx: &Transaction<'_>, row: &DbEmbeddingRow) -> Result<u64, DbError> {
    let n = tx
        .execute(
            "INSERT OR REPLACE INTO embeddings(chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                row.chunk_id,
                row.model,
                row.dimensions as i64,
                row.config,
                row.source_hash,
                row.vector_blob,
                row.created_at,
            ],
        )
        .map_err(sql_err)?;
    Ok(n as u64)
}

/// Upsert one FTS row inside `tx`: delete any existing rows for the
/// chunk (and their `fts_source_rows` mappings), insert the new row,
/// insert its mapping. Mirrors u5's replace-by-chunk_id semantics.
///
/// WARNING — full-table scans: `fulltext.chunk_id` is UNINDEXED, so
/// every chunk_id lookup is a `SCAN fulltext` over ~1.1M rows
/// (verified 2026-11-18 via EXPLAIN QUERY PLAN). NEVER call this in a
/// per-chunk loop over a real batch — use `upsert_fts_batch`, which
/// does ONE scan for the whole batch. This single-row form exists for
/// unit tests only.
fn upsert_fts(
    tx: &Transaction<'_>,
    chunk_id: &str,
    source_id: &str,
    text: &str,
) -> Result<WriteCounts, DbError> {
    upsert_fts_batch(tx, &[(chunk_id, source_id, text)])
}

/// Upsert a whole batch of FTS rows inside `tx` with ONE full-table
/// scan for the deletes (see the `upsert_fts` warning): select the
/// stale rowids for all chunk ids at once, delete their mappings,
/// delete all stale rows at once, then insert each new row + mapping.
/// Items are processed in input order; duplicate chunk ids within one
/// batch are the caller's bug (the flow rejects them before opening
/// the transaction).
fn upsert_fts_batch(
    tx: &Transaction<'_>,
    items: &[(&str, &str, &str)],
) -> Result<WriteCounts, DbError> {
    let mut counts = WriteCounts::default();
    if items.is_empty() {
        return Ok(counts);
    }
    let chunk_ids: Vec<&str> = items.iter().map(|(c, _, _)| *c).collect();
    let placeholders = std::iter::repeat_n("?", chunk_ids.len()).collect::<Vec<_>>().join(",");
    let params: Vec<&dyn rusqlite::types::ToSql> =
        chunk_ids.iter().map(|c| c as &dyn rusqlite::types::ToSql).collect();
    // ONE scan: rowids of all stale rows for the batch.
    let stale_rowids: Vec<i64> = {
        let mut stmt = tx
            .prepare(&format!(
                "SELECT rowid FROM fulltext WHERE chunk_id IN ({placeholders})"
            ))
            .map_err(sql_err)?;
        let rows = stmt.query_map(&*params, |r| r.get::<_, i64>(0)).map_err(sql_err)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(sql_err)?);
        }
        out
    };
    for rowid in &stale_rowids {
        counts.fts_mappings_deleted += tx
            .execute("DELETE FROM fts_source_rows WHERE fts_rowid = ?1", params![rowid])
            .map_err(sql_err)? as u64;
    }
    counts.fts_deleted += tx
        .execute(
            &format!("DELETE FROM fulltext WHERE chunk_id IN ({placeholders})"),
            &*params,
        )
        .map_err(sql_err)? as u64;
    for (chunk_id, source_id, text) in items {
        counts.fts_inserted += tx
            .execute(
                "INSERT INTO fulltext(chunk_id, source_id, text) VALUES (?1, ?2, ?3)",
                params![chunk_id, source_id, text],
            )
            .map_err(sql_err)? as u64;
        let new_rowid = tx.last_insert_rowid();
        counts.fts_mappings_inserted += tx
            .execute(
                "INSERT INTO fts_source_rows(fts_rowid, source_id) VALUES (?1, ?2)",
                params![new_rowid, source_id],
            )
            .map_err(sql_err)? as u64;
    }
    Ok(counts)
}

/// Read the stored `(chunk_id, source_hash)` pairs for `chunk_ids`
/// (change detection input). Chunks absent from the embeddings table
/// are simply missing from the result.
fn stored_source_hashes(
    conn: &Connection,
    chunk_ids: &[String],
) -> Result<Vec<(String, String)>, DbError> {
    let mut out = Vec::new();
    // Chunked IN queries keep the SQL short on large batches.
    for chunk in chunk_ids.chunks(500) {
        if chunk.is_empty() {
            continue;
        }
        let placeholders = std::iter::repeat_n("?", chunk.len()).collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT chunk_id, source_hash FROM embeddings WHERE chunk_id IN ({placeholders})"
        );
        let mut stmt = conn.prepare(&sql).map_err(sql_err)?;
        let params: Vec<&dyn rusqlite::types::ToSql> =
            chunk.iter().map(|c| c as &dyn rusqlite::types::ToSql).collect();
        let rows = stmt.query_map(&*params, |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })
        .map_err(sql_err)?;
        for r in rows {
            out.push(r.map_err(sql_err)?);
        }
    }
    Ok(out)
}

/// Read the chunk ids present in the FTS index and in the vector
/// (embeddings) table, restricted to `chunk_ids` (u7 reconciliation
/// input). Both queries run against the given connection — inside a
/// transaction they see uncommitted writes, which is exactly what the
/// flow's pre-commit consistency check needs.
fn read_index_sets(
    conn: &Connection,
    chunk_ids: &[String],
) -> Result<(Vec<String>, Vec<String>), DbError> {
    let mut fts = Vec::new();
    let mut vecs = Vec::new();
    for chunk in chunk_ids.chunks(500) {
        if chunk.is_empty() {
            continue;
        }
        let placeholders = std::iter::repeat_n("?", chunk.len()).collect::<Vec<_>>().join(",");
        let params: Vec<&dyn rusqlite::types::ToSql> =
            chunk.iter().map(|c| c as &dyn rusqlite::types::ToSql).collect();
        let mut stmt = conn
            .prepare(&format!(
                "SELECT DISTINCT chunk_id FROM fulltext WHERE chunk_id IN ({placeholders})"
            ))
            .map_err(sql_err)?;
        let rows = stmt
            .query_map(&*params, |r| r.get::<_, String>(0))
            .map_err(sql_err)?;
        for r in rows {
            fts.push(r.map_err(sql_err)?);
        }
        let mut stmt = conn
            .prepare(&format!(
                "SELECT chunk_id FROM embeddings WHERE chunk_id IN ({placeholders})"
            ))
            .map_err(sql_err)?;
        let rows = stmt
            .query_map(&*params, |r| r.get::<_, String>(0))
            .map_err(sql_err)?;
        for r in rows {
            vecs.push(r.map_err(sql_err)?);
        }
    }
    fts.sort();
    vecs.sort();
    Ok((fts, vecs))
}

/// Read one stored embedding vector back as f32s (read-back
/// verification). Returns None when the row is absent.
fn read_vector(
    conn: &Connection,
    chunk_id: &str,
    model: &str,
    config: &str,
) -> Result<Option<Vec<f32>>, DbError> {
    let blob: Vec<u8> = match conn.query_row(
        "SELECT vector FROM embeddings WHERE chunk_id = ?1 AND model = ?2 AND config = ?3",
        params![chunk_id, model, config],
        |r| r.get(0),
    ) {
        Ok(b) => b,
        // Absent row is None; any other sqlite error is a real error,
        // never silently mapped to "absent".
        Err(rusqlite::Error::QueryReturnedNoRows) => return Ok(None),
        Err(e) => return Err(sql_err(e)),
    };
    Ok(Some(
        crate::mappers::bytes_to_f32_le(&blob).map_err(DbError::Sqlite)?,
    ))
}

/// Create a fresh test DB file at `path` (parent dir must exist) with
/// the stage schema. Test helper — production code never calls it.
/// Returns the open `StageDb` (write lock held).
#[cfg(test)]
pub fn create_test_db(path: &Path, wal_mode: bool) -> Result<StageDb, DbError> {
    if path.exists() {
        std::fs::remove_file(path)
            .map_err(|e| DbError::Io(format!("remove stale test db: {e}")))?;
    }
    // Create the file first so open()'s existence guard passes.
    Connection::open(path).map_err(sql_err)?;
    let db = StageDb::open(path, wal_mode)?;
    db.ensure_schema()?;
    Ok(db)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("etl_stage_db_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample_row(chunk_id: &str) -> DbEmbeddingRow {
        DbEmbeddingRow {
            chunk_id: chunk_id.to_string(),
            model: "nvidia/nemotron-3.5-embed-1b".to_string(),
            dimensions: 3,
            config: "nemotron-3.5-embed-1b/passage/float32".to_string(),
            source_hash: "a".repeat(64),
            vector_blob: crate::mappers::f32_le_bytes(&[0.1, 0.2, 0.3]),
            created_at: "2026-11-18T00:00:00Z".to_string(),
        }
    }

    #[test]
    fn canonical_db_is_refused() {
        let home = std::env::var("HOME").unwrap();
        let canon = PathBuf::from(home)
            .join("workspace/drive-archive-embed/extracted/drive-run/state.sqlite");
        // Only meaningful when the canonical DB exists; when it does
        // not exist the guard must refuse with MissingDb (still a
        // refusal — never an open).
        let err = StageDb::open(&canon, false).err().unwrap();
        assert!(
            matches!(err, DbError::CanonicalDb(_) | DbError::MissingDb(_)),
            "{err}"
        );
        if canon.exists() {
            assert!(matches!(err, DbError::CanonicalDb(_)), "{err}");
        }
    }

    #[test]
    fn missing_db_is_refused() {
        let dir = unique_temp_dir("missing");
        let err = StageDb::open(&dir.join("nope.sqlite"), false).err().unwrap();
        assert!(matches!(err, DbError::MissingDb(_)), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_mode_sets_journal_and_checkpoints() {
        let dir = unique_temp_dir("wal");
        let db_path = dir.join("t.sqlite");
        let db = create_test_db(&db_path, true).unwrap();
        assert_eq!(db.journal_mode().unwrap(), "wal");
        let (busy, _log, _ckpt) = db.checkpoint().unwrap();
        assert_eq!(busy, 0);
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn upsert_embedding_round_trips_f32_le() {
        let dir = unique_temp_dir("emb");
        let db_path = dir.join("t.sqlite");
        let mut db = create_test_db(&db_path, false).unwrap();
        {
            let tx = db.transaction().unwrap();
            let n = tx.upsert_embedding(&sample_row("c1")).unwrap();
            assert_eq!(n, 1);
            tx.commit().unwrap();
        }
        let back = db.read_vector(
            "c1",
            "nvidia/nemotron-3.5-embed-1b",
            "nemotron-3.5-embed-1b/passage/float32",
        )
        .unwrap()
        .unwrap();
        assert_eq!(back, vec![0.1f32, 0.2, 0.3]);
        // Re-upsert replaces (same PK).
        {
            let tx = db.transaction().unwrap();
            let mut row = sample_row("c1");
            row.vector_blob = crate::mappers::f32_le_bytes(&[0.9, 0.8, 0.7]);
            tx.upsert_embedding(&row).unwrap();
            tx.commit().unwrap();
        }
        let back2 = db.read_vector(
            "c1",
            "nvidia/nemotron-3.5-embed-1b",
            "nemotron-3.5-embed-1b/passage/float32",
        )
        .unwrap()
        .unwrap();
        assert_eq!(back2, vec![0.9f32, 0.8, 0.7]);
        let count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM embeddings", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1, "replace, not duplicate");
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn upsert_fts_replaces_and_maintains_mappings() {
        let dir = unique_temp_dir("fts");
        let db_path = dir.join("t.sqlite");
        let mut db = create_test_db(&db_path, false).unwrap();
        {
            let tx = db.transaction().unwrap();
            let c1 = tx.upsert_fts("c1", "s1", "hello world").unwrap();
            assert_eq!(c1.fts_deleted, 0);
            assert_eq!(c1.fts_inserted, 1);
            assert_eq!(c1.fts_mappings_inserted, 1);
            // Re-upsert replaces: old row + mapping removed, new added.
            let c2 = tx.upsert_fts("c1", "s1", "hello changed world").unwrap();
            assert_eq!(c2.fts_deleted, 1);
            assert_eq!(c2.fts_inserted, 1);
            assert_eq!(c2.fts_mappings_deleted, 1);
            assert_eq!(c2.fts_mappings_inserted, 1);
            tx.commit().unwrap();
        }
        let count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM fulltext WHERE chunk_id = 'c1'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1);
        let maps: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM fts_source_rows", [], |r| r.get(0))
            .unwrap();
        assert_eq!(maps, 1, "one mapping per live FTS row");
        // BM25 search finds the new text, not the old.
        let found: Vec<String> = {
            let mut stmt = db
                .conn()
                .prepare("SELECT chunk_id FROM fulltext WHERE fulltext MATCH 'changed'")
                .unwrap();
            let rows = stmt.query_map([], |r| r.get::<_, String>(0)).unwrap();
            rows.map(|r| r.unwrap()).collect()
        };
        assert_eq!(found, vec!["c1".to_string()]);
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fts_batch_upsert_replaces_and_maintains_mappings() {
        let dir = unique_temp_dir("ftsb");
        let db_path = dir.join("t.sqlite");
        let mut db = create_test_db(&db_path, false).unwrap();
        {
            let tx = db.transaction().unwrap();
            let first = tx.upsert_fts_batch(
                &[("c1", "s1", "first text"), ("c2", "s1", "second text")],
            )
            .unwrap();
            assert_eq!(first.fts_inserted, 2);
            assert_eq!(first.fts_mappings_inserted, 2);
            assert_eq!(first.fts_deleted, 0);
            // Re-upsert c1 only: its old row + mapping are replaced; c2 untouched.
            let second =
                tx.upsert_fts_batch(&[("c1", "s9", "replacement text")]).unwrap();
            assert_eq!(second.fts_deleted, 1);
            assert_eq!(second.fts_mappings_deleted, 1);
            assert_eq!(second.fts_inserted, 1);
            assert_eq!(second.fts_mappings_inserted, 1);
            tx.commit().unwrap();
        }
        let n: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM fulltext", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 2);
        let n: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM fts_source_rows", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 2);
        let (fts, _vecs) =
            db.read_index_sets(&["c1".to_string(), "c2".to_string()]).unwrap();
        assert_eq!(fts, vec!["c1".to_string(), "c2".to_string()]);
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stored_hashes_and_index_sets_read_back() {
        let dir = unique_temp_dir("sets");
        let db_path = dir.join("t.sqlite");
        let mut db = create_test_db(&db_path, false).unwrap();
        {
            let tx = db.transaction().unwrap();
            tx.upsert_embedding(&sample_row("c1")).unwrap();
            tx.upsert_fts("c1", "s1", "text one").unwrap();
            tx.upsert_embedding(&sample_row("c2")).unwrap();
            // c2 has a vector but NO fts row — the sets must disagree.
            tx.commit().unwrap();
        }
        let hashes = db.stored_source_hashes(
            &["c1".to_string(), "c2".to_string(), "c3".to_string()],
        )
        .unwrap();
        assert_eq!(hashes.len(), 2, "c3 absent");
        let (fts, vecs) = db.read_index_sets(
            &["c1".to_string(), "c2".to_string()],
        )
        .unwrap();
        assert_eq!(fts, vec!["c1".to_string()]);
        assert_eq!(vecs, vec!["c1".to_string(), "c2".to_string()]);
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rollback_undoes_writes() {
        let dir = unique_temp_dir("rollback");
        let db_path = dir.join("t.sqlite");
        let mut db = create_test_db(&db_path, false).unwrap();
        {
            let tx = db.transaction().unwrap();
            tx.upsert_embedding(&sample_row("c1")).unwrap();
            tx.upsert_fts("c1", "s1", "text").unwrap();
            tx.rollback().unwrap();
        }
        let count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM embeddings", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
        let fcount: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM fulltext", [], |r| r.get(0))
            .unwrap();
        assert_eq!(fcount, 0);
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_db_errors() -> Vec<DbError> {
        vec![
            DbError::CanonicalDb("/home/x/drive-archive-embed/extracted/drive-run/state.sqlite".to_string()),
            DbError::MissingDb("/no/db.sqlite".to_string()),
            DbError::Sqlite("sqlite boom".to_string()),
            DbError::Io("io boom".to_string()),
        ]
    }

    #[test]
    fn db_error_suggestion_present() {
        for e in all_db_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn db_error_display_has_fix() {
        for e in all_db_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
