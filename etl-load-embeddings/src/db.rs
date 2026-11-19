//! Narrow DB APIs for the loader's helper workers (CHIMNEY 10/10 D7).
//!
//! The least-privilege boundary: the loader's main flow (`load.rs`)
//! IS the DB writer and keeps its `Connection`; the helper workers
//! (audit, checks, drain, receipt) never see a raw session. Each
//! worker gets a trait exposing ONLY the operations its logic needs,
//! enumerated from the code — no `SELECT *`, no arbitrary SQL, no
//! handle to smuggle a query through:
//!
//! * [`AuditDb`] (read-only): embedding rows + shapes for a chunk set,
//!   duplicate (chunk_id, model) detection per plan step.
//! * [`ChecksDb`] (read-only): the seven post-load counts.
//! * [`DrainDb`] (read + write): queue counts, blocked-task count, and
//!   ONE transactional method draining every pair + verifying tasks.
//! * [`ReceiptDb`] (write): a single receipt-row insert.
//!
//! The SQLite implementation lives here and ONLY here (plus the main
//! flow): [`SqliteLoadDb`] (borrowed or owned read handle) and
//! [`SqliteLoadDbMut`] (borrowed or owned write handle). The
//! organelles open through [`SqliteLoadDb::open`] /
//! [`SqliteLoadDbMut::open`] and pass the adapter to the logic — the
//! worker modules name no rusqlite type at all (pinned by the
//! `etl-lint` guard test `no_raw_db_in_workers`).
//!
//! SQL fidelity: every query below is verbatim the query its worker
//! ran before D7 (same text, same chunking, same parameter binding) —
//! the boundary moved the SQL, it did not change it.

use crate::config::LoadError;
use rusqlite::{params, Connection};
use std::collections::HashMap;
use std::path::Path;

/// Chunk size for IN (...) queries (SQLite's variable limit).
const IN_CHUNK: usize = 500;

// ---------------------------------------------------------------------------
// AuditDb — read-only (audit.rs)
// ---------------------------------------------------------------------------

/// The audit's whole DB surface: three read operations over the
/// `embeddings` table, each chunked internally (500 ids per query).
pub trait AuditDb {
    /// `(chunk_id, model, config)` rows for `chunk_ids` (both audits'
    /// per-model aggregation input).
    fn embedding_rows_for_chunks(
        &self,
        chunk_ids: &[String],
    ) -> Result<Vec<(String, String, String)>, LoadError>;

    /// `(dimensions, length(vector))` per row for `chunk_ids` (the
    /// mixed audit's shape check: 2048 dims, 8192-byte vectors).
    fn embedding_shapes_for_chunks(
        &self,
        chunk_ids: &[String],
    ) -> Result<Vec<(i64, i64)>, LoadError>;

    /// Chunk ids with a duplicate (chunk_id, model) pair — the same
    /// model twice under different configs — restricted to `models`
    /// (one plan step's models). A duplicate's rows share a chunk_id,
    /// so chunking by chunk_id never splits a pair.
    fn duplicate_chunk_ids(
        &self,
        chunk_ids: &[String],
        models: &[String],
    ) -> Result<Vec<String>, LoadError>;
}

// ---------------------------------------------------------------------------
// ChecksDb — read-only (checks.rs)
// ---------------------------------------------------------------------------

/// The post-load checks' whole DB surface: seven counts. The scoped
/// counts take the (model, config, dims) triple the run loaded; the
/// global counts are Python-exact (unchanged by the H9 scoping fix).
pub trait ChecksDb {
    /// `count(*) FROM embeddings`.
    fn embeddings_count(&self) -> Result<i64, LoadError>;
    /// Rows for (model, config) whose blob length != dims * 4.
    fn wrong_blob_bytes_for_pair(
        &self,
        model: &str,
        config: &str,
        dims: usize,
    ) -> Result<i64, LoadError>;
    /// Rows for (model, config) whose `dimensions` != dims.
    fn wrong_dims_for_pair(
        &self,
        model: &str,
        config: &str,
        dims: usize,
    ) -> Result<i64, LoadError>;
    /// Embeddings with no matching `chunks` row (`ch.id = e.chunk_id`).
    fn orphan_embeddings_count(&self) -> Result<i64, LoadError>;
    /// `count(DISTINCT chunk_id) FROM embeddings`.
    fn distinct_chunk_ids_count(&self) -> Result<i64, LoadError>;
    /// Chunks with `text IS NULL OR text = ''`.
    fn empty_text_chunks_count(&self) -> Result<i64, LoadError>;
    /// Chunks with `text IS NULL OR trim(text) = ''`.
    fn blank_text_chunks_count(&self) -> Result<i64, LoadError>;
}

// ---------------------------------------------------------------------------
// DrainDb — read + write (drain.rs)
// ---------------------------------------------------------------------------

/// The queue drain's whole DB surface. The reads bracket the write;
/// the write is ONE transactional method — every pair drain plus the
/// tasks verify commit together (Python's `with c:`), exactly as the
/// drain ran before D7. Returns `(queue_drained, embed_tasks_verified)`.
pub trait DrainDb {
    /// `state -> count` over `embedding_queue`.
    fn queue_counts_by_state(&self) -> Result<HashMap<String, i64>, LoadError>;
    /// Embed tasks in state `blocked`.
    fn blocked_embed_tasks_count(&self) -> Result<i64, LoadError>;
    /// Drain every (model, config, reason) triple in drain order, then
    /// verify embed tasks once. One transaction; returns
    /// `(queue_drained, embed_tasks_verified)`.
    fn drain_pairs_and_verify(
        &mut self,
        drains: &[(String, String, String)],
    ) -> Result<(i64, i64), LoadError>;
}

// ---------------------------------------------------------------------------
// ReceiptDb — write (receipt.rs)
// ---------------------------------------------------------------------------

/// The receipt writer's whole DB surface: one row insert. The
/// operation (`embedding_load`) and status (`verified`) are constants
/// of the operation, baked into the adapter — the caller supplies
/// only the computed key, times, and evidence.
pub trait ReceiptDb {
    /// `INSERT OR REPLACE` one row into `receipts`.
    fn insert_receipt(
        &mut self,
        receipt_id: &str,
        started_at: &str,
        ended_at: &str,
        evidence_path: &str,
        evidence_sha256: &str,
    ) -> Result<(), LoadError>;
}

// ---------------------------------------------------------------------------
// SQLite adapters
// ---------------------------------------------------------------------------

/// A read handle: borrowed (the main flow's live connection, shared
/// with the load loop) or owned (an organelle opening its own DB).
/// Either way the worker sees only [`AuditDb`] + [`ChecksDb`].
pub struct SqliteLoadDb<'c> {
    conn: LoadDbRef<'c>,
}

enum LoadDbRef<'c> {
    Borrowed(&'c Connection),
    Owned(Connection),
}

impl<'c> SqliteLoadDb<'c> {
    /// Borrow the main flow's connection (read-only use; the caller
    /// keeps the writer).
    pub fn borrowed(conn: &'c Connection) -> Self {
        SqliteLoadDb {
            conn: LoadDbRef::Borrowed(conn),
        }
    }

    /// Open a DB for a worker that owns its connection (organelle
    /// entry points). The worker still sees only the traits.
    pub fn open(path: &Path) -> Result<SqliteLoadDb<'static>, LoadError> {
        Ok(SqliteLoadDb {
            conn: LoadDbRef::Owned(Connection::open(path)?),
        })
    }

    fn conn(&self) -> &Connection {
        match &self.conn {
            LoadDbRef::Borrowed(c) => c,
            LoadDbRef::Owned(c) => c,
        }
    }
}

/// A write handle: borrowed (the main flow's live connection) or
/// owned (an organelle opening its own DB). The worker sees only
/// [`DrainDb`] + [`ReceiptDb`].
pub struct SqliteLoadDbMut<'c> {
    conn: LoadDbMutRef<'c>,
}

enum LoadDbMutRef<'c> {
    Borrowed(&'c mut Connection),
    Owned(Connection),
}

impl<'c> SqliteLoadDbMut<'c> {
    /// Borrow the main flow's connection for the write step.
    pub fn borrowed(conn: &'c mut Connection) -> Self {
        SqliteLoadDbMut {
            conn: LoadDbMutRef::Borrowed(conn),
        }
    }

    /// Open a DB for a worker that owns its connection (organelle
    /// entry points). The worker still sees only the traits.
    pub fn open(path: &Path) -> Result<SqliteLoadDbMut<'static>, LoadError> {
        Ok(SqliteLoadDbMut {
            conn: LoadDbMutRef::Owned(Connection::open(path)?),
        })
    }

    fn conn(&self) -> &Connection {
        match &self.conn {
            LoadDbMutRef::Borrowed(c) => c,
            LoadDbMutRef::Owned(c) => c,
        }
    }

    fn conn_mut(&mut self) -> &mut Connection {
        match &mut self.conn {
            LoadDbMutRef::Borrowed(c) => c,
            LoadDbMutRef::Owned(c) => c,
        }
    }
}

/// Run a parameterized IN query in chunks, collecting (chunk_id,
/// model, config) rows. `sql_template` contains `{}` for the
/// placeholders list; the query must return (chunk_id, model,
/// config) columns.
fn query_rows_for_chunks(
    conn: &Connection,
    chunk_ids: &[String],
    sql_template: &str,
) -> Result<Vec<(String, String, String)>, LoadError> {
    let mut out = Vec::new();
    for chunk in chunk_ids.chunks(IN_CHUNK) {
        if chunk.is_empty() {
            continue;
        }
        let placeholders = std::iter::repeat("?")
            .take(chunk.len())
            .collect::<Vec<_>>()
            .join(",");
        let sql = sql_template.replace("{}", &placeholders);
        let mut stmt = conn.prepare(&sql)?;
        let params: Vec<&dyn rusqlite::ToSql> =
            chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let rows = stmt.query_map(params.as_slice(), |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        for row in rows {
            out.push(row?);
        }
    }
    Ok(out)
}

/// Run a parameterized IN query in chunks, collecting (i64, i64)
/// rows. Same chunking contract as [`query_rows_for_chunks`].
fn query_pairs_for_chunks(
    conn: &Connection,
    chunk_ids: &[String],
    sql_template: &str,
) -> Result<Vec<(i64, i64)>, LoadError> {
    let mut out = Vec::new();
    for chunk in chunk_ids.chunks(IN_CHUNK) {
        if chunk.is_empty() {
            continue;
        }
        let placeholders = std::iter::repeat("?")
            .take(chunk.len())
            .collect::<Vec<_>>()
            .join(",");
        let sql = sql_template.replace("{}", &placeholders);
        let mut stmt = conn.prepare(&sql)?;
        let params: Vec<&dyn rusqlite::ToSql> =
            chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let rows = stmt.query_map(params.as_slice(), |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
        })?;
        for row in rows {
            out.push(row?);
        }
    }
    Ok(out)
}

impl AuditDb for SqliteLoadDb<'_> {
    fn embedding_rows_for_chunks(
        &self,
        chunk_ids: &[String],
    ) -> Result<Vec<(String, String, String)>, LoadError> {
        query_rows_for_chunks(
            self.conn(),
            chunk_ids,
            "SELECT chunk_id, model, config FROM embeddings WHERE chunk_id IN ({})",
        )
    }

    fn embedding_shapes_for_chunks(
        &self,
        chunk_ids: &[String],
    ) -> Result<Vec<(i64, i64)>, LoadError> {
        query_pairs_for_chunks(
            self.conn(),
            chunk_ids,
            "SELECT dimensions, length(vector) FROM embeddings WHERE chunk_id IN ({})",
        )
    }

    fn duplicate_chunk_ids(
        &self,
        chunk_ids: &[String],
        models: &[String],
    ) -> Result<Vec<String>, LoadError> {
        let conn = self.conn();
        let mut out = Vec::new();
        for chunk in chunk_ids.chunks(IN_CHUNK) {
            if chunk.is_empty() {
                continue;
            }
            let placeholders = std::iter::repeat("?")
                .take(chunk.len())
                .collect::<Vec<_>>()
                .join(",");
            let model_placeholders = std::iter::repeat("?")
                .take(models.len())
                .collect::<Vec<_>>()
                .join(",");
            let sql = format!(
                "SELECT chunk_id, model, COUNT(*) AS c FROM embeddings \
                 WHERE chunk_id IN ({}) AND model IN ({}) \
                 GROUP BY chunk_id, model HAVING c > 1",
                placeholders, model_placeholders
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut params: Vec<&dyn rusqlite::ToSql> = chunk
                .iter()
                .map(|s| s as &dyn rusqlite::ToSql)
                .collect();
            for m in models {
                params.push(m as &dyn rusqlite::ToSql);
            }
            let rows = stmt.query_map(params.as_slice(), |row| {
                let chunk_id: String = row.get(0)?;
                Ok(chunk_id)
            })?;
            for r in rows {
                out.push(r?);
            }
        }
        Ok(out)
    }
}

impl ChecksDb for SqliteLoadDb<'_> {
    fn embeddings_count(&self) -> Result<i64, LoadError> {
        Ok(self
            .conn()
            .query_row("SELECT count(*) FROM embeddings", [], |r| r.get(0))?)
    }

    fn wrong_blob_bytes_for_pair(
        &self,
        model: &str,
        config: &str,
        dims: usize,
    ) -> Result<i64, LoadError> {
        let expected_blob_size = (dims as i64) * 4;
        Ok(self.conn().query_row(
            "SELECT count(*) FROM embeddings WHERE model=? AND config=? AND length(vector)!=?",
            params![model, config, expected_blob_size],
            |r| r.get(0),
        )?)
    }

    fn wrong_dims_for_pair(
        &self,
        model: &str,
        config: &str,
        dims: usize,
    ) -> Result<i64, LoadError> {
        Ok(self.conn().query_row(
            "SELECT count(*) FROM embeddings WHERE model=? AND config=? AND dimensions!=?",
            params![model, config, dims as i64],
            |r| r.get(0),
        )?)
    }

    fn orphan_embeddings_count(&self) -> Result<i64, LoadError> {
        Ok(self.conn().query_row(
            "SELECT count(*) FROM embeddings e LEFT JOIN chunks ch ON ch.id=e.chunk_id WHERE ch.id IS NULL",
            [],
            |r| r.get(0),
        )?)
    }

    fn distinct_chunk_ids_count(&self) -> Result<i64, LoadError> {
        Ok(self.conn().query_row(
            "SELECT count(DISTINCT chunk_id) FROM embeddings",
            [],
            |r| r.get(0),
        )?)
    }

    fn empty_text_chunks_count(&self) -> Result<i64, LoadError> {
        Ok(self.conn().query_row(
            "SELECT count(*) FROM chunks WHERE text IS NULL OR text = ''",
            [],
            |r| r.get(0),
        )?)
    }

    fn blank_text_chunks_count(&self) -> Result<i64, LoadError> {
        Ok(self.conn().query_row(
            "SELECT count(*) FROM chunks WHERE text IS NULL OR trim(text) = ''",
            [],
            |r| r.get(0),
        )?)
    }
}

impl DrainDb for SqliteLoadDbMut<'_> {
    fn queue_counts_by_state(&self) -> Result<HashMap<String, i64>, LoadError> {
        let mut stmt = self
            .conn()
            .prepare("select state, count(*) from embedding_queue group by state")?;
        let rows = stmt.query_map([], |r| {
            let s: String = r.get(0)?;
            let c: i64 = r.get(1)?;
            Ok((s, c))
        })?;
        let mut out = HashMap::new();
        for row in rows {
            let (s, c) = row?;
            out.insert(s, c);
        }
        Ok(out)
    }

    fn blocked_embed_tasks_count(&self) -> Result<i64, LoadError> {
        Ok(self.conn().query_row(
            "select count(*) from tasks where operation='embed' and state='blocked'",
            [],
            |r| r.get(0),
        )?)
    }

    fn drain_pairs_and_verify(
        &mut self,
        drains: &[(String, String, String)],
    ) -> Result<(i64, i64), LoadError> {
        let tx = self.conn_mut().transaction()?;
        let mut drained: i64 = 0;
        for (model, config, reason) in drains {
            // Drain UPDATE (model+config scoped) PLUS the config-column
            // write. Python sets state+reason only; the Rust port also
            // writes config (the ONE intentional DB divergence, FB3-U7).
            let n = tx.execute(
                "update embedding_queue set state='embedded', reason=?, config=? \
                 where chunk_id in (select chunk_id from embeddings where model=? and config=?)",
                params![reason, config, model, config],
            )? as i64;
            drained += n;
        }
        // Tasks verify (UNCHANGED, unscoped by design — once ANY model
        // embeds a chunk, its embed task becomes `verified`). Run ONCE:
        // an already-verified task still matches the UPDATE and would
        // be double-counted if this ran per pair.
        let verified = tx.execute(
            "update tasks set state='verified', error=NULL \
             where operation='embed' and id in \
             (select task_id from embedding_queue where state='embedded')",
            [],
        )? as i64;
        tx.commit()?;
        Ok((drained, verified))
    }
}

impl ReceiptDb for SqliteLoadDbMut<'_> {
    fn insert_receipt(
        &mut self,
        receipt_id: &str,
        started_at: &str,
        ended_at: &str,
        evidence_path: &str,
        evidence_sha256: &str,
    ) -> Result<(), LoadError> {
        self.conn_mut().execute(
            "INSERT OR REPLACE INTO receipts (id, operation, started_at, ended_at, status, evidence_path, evidence_sha256) VALUES (?, ?, ?, ?, ?, ?, ?)",
            params![
                receipt_id,
                "embedding_load",
                started_at,
                ended_at,
                "verified",
                evidence_path,
                evidence_sha256
            ],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup_db() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE chunks (id TEXT PRIMARY KEY, text TEXT);
             CREATE TABLE embeddings (chunk_id TEXT, model TEXT, dimensions INTEGER, config TEXT, source_hash TEXT, vector BLOB, created_at TEXT, PRIMARY KEY(chunk_id, model, config));
             CREATE TABLE embedding_queue (chunk_id TEXT PRIMARY KEY, task_id TEXT, config TEXT, state TEXT, reason TEXT);
             CREATE TABLE tasks (id TEXT PRIMARY KEY, operation TEXT, state TEXT, error TEXT);
             CREATE TABLE receipts (id TEXT PRIMARY KEY, operation TEXT, started_at TEXT, ended_at TEXT, status TEXT, evidence_path TEXT, evidence_sha256 TEXT);",
        )
        .unwrap();
        conn
    }

    #[test]
    fn borrowed_and_owned_adapters_agree() {
        // Both constructions expose the same trait surface; the owned
        // form is what organelles use, the borrowed form what the
        // main flow shares. (Owned here opens a temp file DB.)
        let dir = std::env::temp_dir().join(format!("etl_load_db_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.sqlite");
        let owned = SqliteLoadDbMut::open(&path).expect("owned open");
        drop(owned);
        let owned = SqliteLoadDb::open(&path).expect("owned read open");
        // The file has no embeddings table: the query errors (it ran
        // against the real file), it does not silently return zero.
        assert!(owned.embeddings_count().is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trait_ops_read_and_write_through_the_adapter() {
        let mut conn = setup_db();
        conn.execute(
            "INSERT INTO chunks (id, text) VALUES ('c1', 'hello'), ('c2', 'world')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES ('c1', 'm', 2, 'cfg', 'sh', x'0000000000000000', 't')",
            [],
        )
        .unwrap();
        let db = SqliteLoadDb::borrowed(&conn);
        assert_eq!(db.embeddings_count().unwrap(), 1);
        assert_eq!(db.distinct_chunk_ids_count().unwrap(), 1);
        assert_eq!(db.orphan_embeddings_count().unwrap(), 0);
        assert_eq!(
            db.embedding_rows_for_chunks(&["c1".to_string(), "c9".to_string()])
                .unwrap(),
            vec![("c1".to_string(), "m".to_string(), "cfg".to_string())]
        );
        assert_eq!(
            db.embedding_shapes_for_chunks(&["c1".to_string()]).unwrap(),
            vec![(2, 8)]
        );
        assert!(db
            .duplicate_chunk_ids(&["c1".to_string()], &["m".to_string()])
            .unwrap()
            .is_empty());
        drop(db);
        let mut w = SqliteLoadDbMut::borrowed(&mut conn);
        w.insert_receipt("r1", "t1", "t2", "ev/path", "sha").unwrap();
        let (drained, verified) = w.drain_pairs_and_verify(&[]).unwrap();
        assert_eq!((drained, verified), (0, 0));
        assert_eq!(w.blocked_embed_tasks_count().unwrap(), 0);
    }
}
