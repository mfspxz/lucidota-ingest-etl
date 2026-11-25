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
//! * [`StateDb`] (read + write, CHIMNEY 10/10 D4): the `chimney_state`
//!   watermark table — schema ensure, one watermark read, ONE
//!   transactional batch write, and the two rebuild lookups over
//!   `chunks` (by chunk id, by source id).
//! * [`PromotionDb`] (read + write, CHIMNEY 10/10 E8): the
//!   `chimney_promotions` ledger — schema ensure, one promotion
//!   read (a missing table reads as "not promoted", never an
//!   error, so the idempotency gate never writes to prod), one
//!   idempotent row write, and the promotion counts (embeddings
//!   rows + watermark rows, 0 when `chimney_state` is absent).
//!   Its read half is [`PromotionDbRead`] (one promotion read,
//!   the promotion counts, and the ledger listing), implemented
//!   for the read handle too — the plan / verify / list read
//!   side opens prod `SQLITE_OPEN_READ_ONLY` through
//!   [`SqliteLoadDb::open_read_only`], so a read can never
//!   mutate prod's bytes (no schema ensure, no journal
//!   recovery writes).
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
use crate::promotion::PromotionRecord;
use crate::state::Watermark;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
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
// StateDb — read + write (state.rs, CHIMNEY 10/10 D4)
// ---------------------------------------------------------------------------

/// DDL for the D4 watermark table. It lives in the destination DB
/// next to the queue/receipt tables it extends — no sidecar state
/// file is authoritative; the DB is. No FK to `receipts`: the
/// watermark must survive in DBs where the receipts table is absent
/// (e.g. stage DBs); `run_id` references the sealing receipt
/// logically, not by constraint. `manifest_id` is NULL when the
/// sealing run had no boundary manifest.
pub const CHIMNEY_STATE_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS chimney_state (
    source_id TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    last_mtime INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    content_set_hash TEXT NOT NULL,
    run_id TEXT NOT NULL,
    manifest_id TEXT,
    updated_at TEXT NOT NULL
);";

/// The watermark state's whole DB surface. The write is ONE
/// transactional batch method — a run's seal commits together or
/// not at all (Meltano's state-on-clean-exit, at the row level).
/// The rebuild lookups read `chunks` only: the watermark is
/// derivable from the target's own contents.
pub trait StateDb {
    /// `CREATE TABLE IF NOT EXISTS chimney_state` (idempotent).
    fn ensure_state_schema(&mut self) -> Result<(), LoadError>;
    /// The stored watermark for `source_id`, if any.
    fn read_watermark(&self, source_id: &str) -> Result<Option<Watermark>, LoadError>;
    /// `INSERT OR REPLACE` every watermark in one transaction.
    fn write_watermarks(&mut self, watermarks: &[Watermark]) -> Result<(), LoadError>;
    /// `(chunk_id, sha256)` for the ids present in `chunks`
    /// (chunked IN queries, 500 ids per query, like the audit
    /// helpers). A NULL `sha256` reads as `""`.
    fn chunk_sha256s_for_ids(
        &self,
        chunk_ids: &[String],
    ) -> Result<Vec<(String, String)>, LoadError>;
    /// `(chunk_id, sha256)` for every chunk with this `source_id`.
    fn chunk_sha256s_for_source(
        &self,
        source_id: &str,
    ) -> Result<Vec<(String, String)>, LoadError>;
}

// ---------------------------------------------------------------------------
// PromotionDb — read + write (promotion.rs, CHIMNEY 10/10 E8)
// ---------------------------------------------------------------------------

/// DDL for the E8 promotion ledger. It lives in the destination DB
/// next to the watermark/receipt tables it extends — the ledger row
/// travels WITH the promoted data (written into staging before the
/// swap), so a rollback removes it together with the run's
/// watermark and receipt. No FK to `receipts`: the ledger must be
/// readable in DBs where the receipts table is absent (e.g. a
/// staging copy taken before any receipt was written — the same
/// precedent as `chimney_state`'s lack of FK).
pub const CHIMNEY_PROMOTIONS_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS chimney_promotions (
    run_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    prev_prod_sha256 TEXT NOT NULL,
    embeddings_count INTEGER NOT NULL,
    watermark_count INTEGER NOT NULL,
    promoted_at TEXT NOT NULL
);";

/// The promotion ledger's whole DB surface. The read is
/// fail-closed in the non-writing direction: a DB without the
/// ledger table reads as "not promoted" (`Ok(None)`), never an
/// error — the idempotency gate in `promote()` must be able to
/// read prod WITHOUT writing to it (creating the table there
/// would mutate prod's bytes before the promotion decision).
/// The write is `INSERT OR REPLACE`: a retry after a crash
/// between the staging ledger write and the rename rewrites the
/// same row — run-level idempotency is enforced by the prod
/// ledger gate, not by this write.
///
/// The read half is [`PromotionDbRead`], implemented for the
/// read handle ([`SqliteLoadDb`]) as well as the write handle:
/// the plan / verify / list read side (`promotion.rs`) opens
/// prod read-only and sees only reads.
pub trait PromotionDbRead {
    /// The stored promotion record for `run_id`, if any. A missing
    /// ledger table reads as `None`, never an error.
    fn read_promotion(&self, run_id: &str) -> Result<Option<PromotionRecord>, LoadError>;
    /// `(embeddings rows, chimney_state rows)` in this DB — the
    /// promotion's evidence counts. A missing `chimney_state`
    /// table counts as 0 (a pre-D4 DB); a missing `embeddings`
    /// table is an error (not a loader DB).
    fn promotion_counts(&self) -> Result<(i64, i64), LoadError>;
    /// Every ledger row, in `(promoted_at, run_id)` order. A
    /// missing ledger table reads as an empty list, never an
    /// error (a DB with no promotion ever recorded).
    fn list_promotions(&self) -> Result<Vec<PromotionRecord>, LoadError>;
}

/// The promotion ledger's read + write surface: [`PromotionDbRead`]
/// plus the schema ensure and the idempotent row write. Only the
/// write handle ([`SqliteLoadDbMut`]) implements this — the read
/// handle cannot write by construction.
pub trait PromotionDb: PromotionDbRead {
    /// `CREATE TABLE IF NOT EXISTS chimney_promotions` (idempotent).
    fn ensure_promotion_schema(&mut self) -> Result<(), LoadError>;
    /// `INSERT OR REPLACE` one promotion record.
    fn write_promotion(&mut self, record: &PromotionRecord) -> Result<(), LoadError>;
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

    /// Open an EXISTING DB read-only for a worker that owns its
    /// connection — fail-closed: a missing file is an error, never
    /// a silently created empty DB (`SQLITE_OPEN_READ_ONLY` never
    /// creates). The promotion read side (`promotion.rs`) opens
    /// prod and staging through this: a plan / verify / list can
    /// never mutate prod's bytes — no schema ensure, and no
    /// journal-recovery write is possible on a read-only open
    /// (a hot journal fails the open instead of being replayed).
    pub fn open_read_only(path: &Path) -> Result<SqliteLoadDb<'static>, LoadError> {
        Ok(SqliteLoadDb {
            conn: LoadDbRef::Owned(Connection::open_with_flags(
                path,
                OpenFlags::SQLITE_OPEN_READ_ONLY,
            )?),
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
/// [`DrainDb`] + [`ReceiptDb`] + [`StateDb`] + [`PromotionDb`].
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

    /// Open an EXISTING DB for a worker that owns its connection —
    /// fail-closed: a missing file is an error, never a silently
    /// created empty DB. Promotion (`promotion.rs`) opens prod and
    /// staging through this: a promotion must never create the
    /// database it is about to read.
    pub fn open_existing(path: &Path) -> Result<SqliteLoadDbMut<'static>, LoadError> {
        Ok(SqliteLoadDbMut {
            conn: LoadDbMutRef::Owned(Connection::open_with_flags(
                path,
                OpenFlags::SQLITE_OPEN_READ_WRITE,
            )?),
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

/// Run a parameterized IN query in chunks, collecting (String,
/// String) rows. Same chunking contract as
/// [`query_rows_for_chunks`]; the query must return two TEXT
/// columns (a NULL second column reads as `""`).
fn query_string_pairs_for_chunks(
    conn: &Connection,
    chunk_ids: &[String],
    sql_template: &str,
) -> Result<Vec<(String, String)>, LoadError> {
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
            let a: String = r.get(0)?;
            let b: Option<String> = r.get(1)?;
            Ok((a, b.unwrap_or_default()))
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

impl StateDb for SqliteLoadDbMut<'_> {
    fn ensure_state_schema(&mut self) -> Result<(), LoadError> {
        Ok(self.conn_mut().execute_batch(CHIMNEY_STATE_SCHEMA)?)
    }

    fn read_watermark(&self, source_id: &str) -> Result<Option<Watermark>, LoadError> {
        Ok(self
            .conn()
            .query_row(
                "SELECT source_id, content_hash, last_mtime, chunk_count, content_set_hash, run_id, manifest_id, updated_at FROM chimney_state WHERE source_id=?1",
                params![source_id],
                |r| {
                    Ok(Watermark {
                        source_id: r.get(0)?,
                        content_hash: r.get(1)?,
                        last_mtime: r.get(2)?,
                        chunk_count: r.get(3)?,
                        content_set_hash: r.get(4)?,
                        run_id: r.get(5)?,
                        manifest_id: r.get(6)?,
                        updated_at: r.get(7)?,
                    })
                },
            )
            .optional()?)
    }

    fn write_watermarks(&mut self, watermarks: &[Watermark]) -> Result<(), LoadError> {
        let tx = self.conn_mut().transaction()?;
        for wm in watermarks {
            tx.execute(
                "INSERT OR REPLACE INTO chimney_state (source_id, content_hash, last_mtime, chunk_count, content_set_hash, run_id, manifest_id, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    wm.source_id,
                    wm.content_hash,
                    wm.last_mtime,
                    wm.chunk_count,
                    wm.content_set_hash,
                    wm.run_id,
                    wm.manifest_id,
                    wm.updated_at
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    fn chunk_sha256s_for_ids(
        &self,
        chunk_ids: &[String],
    ) -> Result<Vec<(String, String)>, LoadError> {
        query_string_pairs_for_chunks(
            self.conn(),
            chunk_ids,
            "SELECT id, sha256 FROM chunks WHERE id IN ({})",
        )
    }

    fn chunk_sha256s_for_source(
        &self,
        source_id: &str,
    ) -> Result<Vec<(String, String)>, LoadError> {
        let mut stmt = self
            .conn()
            .prepare("SELECT id, sha256 FROM chunks WHERE source_id=?1")?;
        let rows = stmt.query_map(params![source_id], |r| {
            let id: String = r.get(0)?;
            let sha: Option<String> = r.get(1)?;
            Ok((id, sha.unwrap_or_default()))
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }
}

/// The promotion-ledger reads, shared by the read and write
/// handles: the SQL is written once, both [`PromotionDbRead`]
/// impls delegate. The read query is verbatim the query
/// `read_promotion` ran before the split; the listing is
/// verbatim the factory unit u3 query (job
/// `chimney-e8-promotion`, `list_promotions`).
fn read_promotion_from(
    conn: &Connection,
    run_id: &str,
) -> Result<Option<PromotionRecord>, LoadError> {
    // A missing ledger table reads as "not promoted" — the
    // idempotency gate must read prod without writing to it.
    let tables: i64 = conn.query_row(
        "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='chimney_promotions'",
        [],
        |r| r.get(0),
    )?;
    if tables == 0 {
        return Ok(None);
    }
    Ok(conn
        .query_row(
            "SELECT run_id, status, prev_prod_sha256, embeddings_count, watermark_count, promoted_at FROM chimney_promotions WHERE run_id=?1",
            params![run_id],
            |r| {
                Ok(PromotionRecord {
                    run_id: r.get(0)?,
                    status: r.get(1)?,
                    prev_prod_sha256: r.get(2)?,
                    embeddings_count: r.get(3)?,
                    watermark_count: r.get(4)?,
                    promoted_at: r.get(5)?,
                })
            },
        )
        .optional()?)
}

/// `(embeddings rows, chimney_state rows)` in `conn` — the
/// promotion's evidence counts. A missing `chimney_state` table
/// counts as 0 (a pre-D4 DB); a missing `embeddings` table is an
/// error (not a loader DB).
fn promotion_counts_from(conn: &Connection) -> Result<(i64, i64), LoadError> {
    let embeddings: i64 = conn.query_row(
        "SELECT count(*) FROM embeddings",
        [],
        |r| r.get(0),
    )?;
    let tables: i64 = conn.query_row(
        "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='chimney_state'",
        [],
        |r| r.get(0),
    )?;
    let watermarks: i64 = if tables == 0 {
        0
    } else {
        conn.query_row("SELECT count(*) FROM chimney_state", [], |r| r.get(0))?
    };
    Ok((embeddings, watermarks))
}

/// Every ledger row in `conn`, in `(promoted_at, run_id)` order.
/// A missing ledger table reads as an empty list, never an error.
fn list_promotions_from(conn: &Connection) -> Result<Vec<PromotionRecord>, LoadError> {
    let tables: i64 = conn.query_row(
        "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='chimney_promotions'",
        [],
        |r| r.get(0),
    )?;
    if tables == 0 {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare(
        "SELECT run_id, status, prev_prod_sha256, embeddings_count, watermark_count, promoted_at FROM chimney_promotions ORDER BY promoted_at ASC, run_id ASC",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok(PromotionRecord {
            run_id: r.get(0)?,
            status: r.get(1)?,
            prev_prod_sha256: r.get(2)?,
            embeddings_count: r.get(3)?,
            watermark_count: r.get(4)?,
            promoted_at: r.get(5)?,
        })
    })?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row?);
    }
    Ok(out)
}

impl PromotionDbRead for SqliteLoadDb<'_> {
    fn read_promotion(&self, run_id: &str) -> Result<Option<PromotionRecord>, LoadError> {
        read_promotion_from(self.conn(), run_id)
    }

    fn promotion_counts(&self) -> Result<(i64, i64), LoadError> {
        promotion_counts_from(self.conn())
    }

    fn list_promotions(&self) -> Result<Vec<PromotionRecord>, LoadError> {
        list_promotions_from(self.conn())
    }
}

impl PromotionDbRead for SqliteLoadDbMut<'_> {
    fn read_promotion(&self, run_id: &str) -> Result<Option<PromotionRecord>, LoadError> {
        read_promotion_from(self.conn(), run_id)
    }

    fn promotion_counts(&self) -> Result<(i64, i64), LoadError> {
        promotion_counts_from(self.conn())
    }

    fn list_promotions(&self) -> Result<Vec<PromotionRecord>, LoadError> {
        list_promotions_from(self.conn())
    }
}

impl PromotionDb for SqliteLoadDbMut<'_> {
    fn ensure_promotion_schema(&mut self) -> Result<(), LoadError> {
        Ok(self
            .conn_mut()
            .execute_batch(CHIMNEY_PROMOTIONS_SCHEMA)?)
    }

    fn write_promotion(&mut self, record: &PromotionRecord) -> Result<(), LoadError> {
        self.conn_mut().execute(
            "INSERT OR REPLACE INTO chimney_promotions (run_id, status, prev_prod_sha256, embeddings_count, watermark_count, promoted_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                record.run_id,
                record.status,
                record.prev_prod_sha256,
                record.embeddings_count,
                record.watermark_count,
                record.promoted_at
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

    #[test]
    fn state_ops_round_trip_through_the_adapter() {
        // D4: the watermark table + rebuild lookups, all through the
        // narrow StateDb surface. (This fixture's chunks table has no
        // sha256/source_id columns, so the rebuild lookups error —
        // they run against the real schema, they do not fake a row.)
        let mut conn = setup_db();
        let mut w = SqliteLoadDbMut::borrowed(&mut conn);
        w.ensure_state_schema().unwrap();
        // Idempotent: a second ensure is a no-op, not an error.
        w.ensure_state_schema().unwrap();
        assert!(w.read_watermark("file:x.jsonl").unwrap().is_none());
        let wm = Watermark {
            source_id: "file:x.jsonl".to_string(),
            content_hash: "h1".to_string(),
            last_mtime: 42,
            chunk_count: 2,
            content_set_hash: "s1".to_string(),
            run_id: "run-1".to_string(),
            manifest_id: Some("m1".to_string()),
            updated_at: "2026-11-19T00:00:00+00:00".to_string(),
        };
        w.write_watermarks(std::slice::from_ref(&wm)).unwrap();
        assert_eq!(w.read_watermark("file:x.jsonl").unwrap().unwrap(), wm);
        // INSERT OR REPLACE: a reseal overwrites the row.
        let mut wm2 = wm.clone();
        wm2.content_hash = "h2".to_string();
        wm2.manifest_id = None;
        w.write_watermarks(std::slice::from_ref(&wm2)).unwrap();
        let back = w.read_watermark("file:x.jsonl").unwrap().unwrap();
        assert_eq!(back.content_hash, "h2");
        assert_eq!(back.manifest_id, None);
        // Empty batch: a no-op commit, not an error.
        w.write_watermarks(&[]).unwrap();
        // The rebuild lookups need the real chunks columns.
        assert!(w
            .chunk_sha256s_for_ids(&["c1".to_string()])
            .is_err());
        assert!(w.chunk_sha256s_for_source("doc-a").is_err());
    }

    #[test]
    fn promotion_ops_round_trip_through_the_adapter() {
        // E8: the promotion ledger, all through the narrow
        // PromotionDb surface. A missing ledger table reads as
        // "not promoted" (None), never an error — the
        // idempotency gate reads prod without writing to it.
        let mut conn = setup_db();
        // Borrow-scope repair (2026-11-25, Lane D waves 53-54): as
        // written, `w` held &mut conn across the direct conn.execute
        // inserts below — E0502, the crate's lib tests did not compile
        // at HEAD (the E8 commits are marked VERIFY PENDING/untested).
        // Same operations, same order of observable effects; the
        // adapter is scoped so each direct insert happens while no
        // adapter borrow is live.
        {
            let mut w = SqliteLoadDbMut::borrowed(&mut conn);
            assert!(w.read_promotion("run-1").unwrap().is_none());
            w.ensure_promotion_schema().unwrap();
            // Idempotent: a second ensure is a no-op, not an error.
            w.ensure_promotion_schema().unwrap();
            assert!(w.read_promotion("run-1").unwrap().is_none());
            let rec = PromotionRecord {
                run_id: "run-1".to_string(),
                status: crate::promotion::PROMOTION_STATUS_PROMOTED.to_string(),
                prev_prod_sha256: "prev-sha".to_string(),
                embeddings_count: 2,
                watermark_count: 1,
                promoted_at: "2026-11-19T00:00:00+00:00".to_string(),
            };
            w.write_promotion(&rec).unwrap();
            assert_eq!(w.read_promotion("run-1").unwrap().unwrap(), rec);
            // INSERT OR REPLACE: a rewrite overwrites the row (the
            // crash-retry path in promote()).
            let mut rec2 = rec.clone();
            rec2.embeddings_count = 3;
            w.write_promotion(&rec2).unwrap();
            assert_eq!(
                w.read_promotion("run-1").unwrap().unwrap().embeddings_count,
                3
            );
            // Counts: this fixture's embeddings table is empty and
            // chimney_state is absent — (0, 0), not an error.
            assert_eq!(w.promotion_counts().unwrap(), (0, 0));
        }
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES ('c1', 'm', 2, 'cfg', 'sh', x'0000000000000000', 't')",
            [],
        )
        .unwrap();
        {
            let mut w = SqliteLoadDbMut::borrowed(&mut conn);
            w.ensure_state_schema().unwrap();
        }
        conn.execute(
            "INSERT INTO chimney_state (source_id, content_hash, last_mtime, chunk_count, content_set_hash, run_id, manifest_id, updated_at) VALUES ('file:x', 'h', 1, 1, 's', 'r', NULL, 't')",
            [],
        )
        .unwrap();
        {
            let mut w = SqliteLoadDbMut::borrowed(&mut conn);
            assert_eq!(w.promotion_counts().unwrap(), (1, 1));
        }
    }

    #[test]
    fn promotion_list_round_trip_through_the_read_adapter() {
        // E8 read side: list_promotions through the narrow
        // PromotionDbRead surface, on the READ handle — the same
        // surface plan / verify / list use over a read-only open.
        let mut conn = setup_db();
        // No ledger table: an empty list, never an error.
        {
            let r = SqliteLoadDb::borrowed(&conn);
            assert!(r.list_promotions().unwrap().is_empty());
        }
        let mut w = SqliteLoadDbMut::borrowed(&mut conn);
        w.ensure_promotion_schema().unwrap();
        // An empty table: still an empty list.
        assert!(w.list_promotions().unwrap().is_empty());
        // Three rows inserted out of promoted_at order come back
        // in (promoted_at, run_id) order, counts intact.
        for (run, at, emb, wm) in [
            ("run-c", "2026-11-19T00:02:00Z", 3, 30),
            ("run-a", "2026-11-19T00:00:00Z", 1, 10),
            ("run-b", "2026-11-19T00:01:00Z", 2, 20),
        ] {
            w.write_promotion(&PromotionRecord {
                run_id: run.to_string(),
                status: crate::promotion::PROMOTION_STATUS_PROMOTED.to_string(),
                prev_prod_sha256: format!("prev-{run}"),
                embeddings_count: emb,
                watermark_count: wm,
                promoted_at: at.to_string(),
            })
            .unwrap();
        }
        let rows = w.list_promotions().unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].run_id, "run-a");
        assert_eq!(rows[1].run_id, "run-b");
        assert_eq!(rows[2].run_id, "run-c");
        assert_eq!(rows[0].embeddings_count, 1);
        assert_eq!(rows[1].embeddings_count, 2);
        assert_eq!(rows[2].embeddings_count, 3);
        assert_eq!(rows[0].watermark_count, 10);
        assert_eq!(rows[2].watermark_count, 30);
        drop(w);
        // The read handle sees the same rows.
        let r = SqliteLoadDb::borrowed(&conn);
        assert_eq!(r.list_promotions().unwrap().len(), 3);
        assert_eq!(
            r.read_promotion("run-b").unwrap().unwrap().promoted_at,
            "2026-11-19T00:01:00Z"
        );
    }

    #[test]
    fn open_read_only_refuses_to_create_and_leaves_bytes_untouched() {
        // The promotion read side opens prod read-only: a missing
        // file errors (never created), and reading an existing
        // file leaves its bytes untouched.
        let dir = std::env::temp_dir().join(format!(
            "etl_load_db_open_read_only_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ro.sqlite");
        assert!(SqliteLoadDb::open_read_only(&path).is_err());
        assert!(!path.exists(), "open_read_only must not create the file");
        // Create a DB with a ledger row, then read it read-only.
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(CHIMNEY_PROMOTIONS_SCHEMA).unwrap();
            conn.execute(
                "INSERT INTO chimney_promotions (run_id, status, prev_prod_sha256, embeddings_count, watermark_count, promoted_at) VALUES ('run-1', 'promoted', 'p', 1, 1, 't')",
                [],
            )
            .unwrap();
        }
        let before = crate::config::sha256_file(&path).unwrap();
        let r = SqliteLoadDb::open_read_only(&path).unwrap();
        assert_eq!(r.list_promotions().unwrap().len(), 1);
        assert!(r.read_promotion("run-1").unwrap().is_some());
        drop(r);
        assert_eq!(
            crate::config::sha256_file(&path).unwrap(),
            before,
            "a read-only open + reads must not change the file's bytes"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_existing_refuses_to_create() {
        // E8 fail-closed open: a missing file errors and is NOT
        // created (Connection::open would create an empty DB).
        let dir = std::env::temp_dir().join(format!(
            "etl_load_db_open_existing_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("missing.sqlite");
        assert!(SqliteLoadDbMut::open_existing(&path).is_err());
        assert!(!path.exists(), "open_existing must not create the file");
        // An existing file opens fine.
        let conn = Connection::open(&path).unwrap();
        drop(conn);
        assert!(SqliteLoadDbMut::open_existing(&path).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
