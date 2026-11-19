//! Embedding history — History Mode (SCD2) for the loader
//! (CHIMNEY 10/10 E9, R1 §1 steal #1 — Fivetran's History Mode:
//! keep every row version, point-in-time reconstruction free).
//!
//! The `embeddings` table holds the CURRENT row per
//! (chunk_id, model, config) — its schema is FIXED (no ALTER, see
//! the crate docs). History lives beside it in a NEW table,
//! `embedding_history`, created idempotently by
//! [`ensure_history_schema`] (same precedent as D4's `chimney_state`:
//! a new table, never an ALTER of an existing one).
//!
//! Every version row carries a validity interval measured in RUN
//! ids (the loader's `load-<sha16>` run id — see `loader_run_id` in
//! `load.rs`, unique per load):
//! - `valid_from` — the run that opened this version.
//! - `valid_to` — the run that superseded it, or NULL for the current
//!   version. The current view is `valid_to IS NULL`
//!   ([`current_versions`]).
//! - Every version traces to its sealing run: `valid_from` is the run
//!   that loaded it, `valid_to` the run that replaced it. No version
//!   is ever overwritten or deleted — supersede means close + open.
//!
//! The loader maintains the invariant **current view == `embeddings`
//! table** (for rows loaded by an E9-or-later loader):
//! - every successful INSERT into `embeddings` opens a version
//!   ([`open_version`], same transaction as the insert);
//! - every dedup-replace DELETE closes the replaced rows' open
//!   versions ([`close_versions`]) BEFORE the DELETE.
//!
//! Rows loaded BEFORE E9 have no history (the loader never backfills
//! automatically — a backfill would invent an opening run for rows
//! whose true opening run is unknown). [`rebuild_embeddings_from_history`]
//! REFUSES to rebuild while any `embeddings` row lacks an open
//! history version, so a rebuild can never silently lose pre-E9 rows.
//! A backfill primitive is deliberately NOT provided this round (see
//! the E9 lane report): the operator decision (which run id a
//! backfilled version traces to) belongs to the coordinator, not to
//! a silent default.
//!
//! [`rebuild_embeddings_from_history`] is a verification / recovery
//! primitive, NOT part of the load flow: it rewrites the `embeddings`
//! table from history's current view, in one transaction. The SCD2
//! test proves rebuild-from-history reproduces the current view on a
//! temp DB.

use crate::config::LoadError;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};

/// The history table. `valid_from` is the opening run id;
/// `valid_to` the superseding run id, NULL when current. The primary
/// key is (chunk_id, model, config, valid_from): one version per key
/// per opening run (a run inserts a key at most once — the loader's
/// seen gate + `insert or ignore` guarantee it — and run ids are
/// unique per load, so the key can never collide across runs).
pub const EMBEDDING_HISTORY_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS embedding_history (
    chunk_id TEXT NOT NULL,
    model TEXT NOT NULL,
    config TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    source_hash TEXT,
    vector BLOB NOT NULL,
    valid_from TEXT NOT NULL,
    valid_to TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY(chunk_id, model, config, valid_from)
);";

/// One version row in `embedding_history`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryRow {
    pub chunk_id: String,
    pub model: String,
    pub config: String,
    pub dimensions: i64,
    pub source_hash: Option<String>,
    pub vector: Vec<u8>,
    /// The run that opened this version.
    pub valid_from: String,
    /// The run that superseded it, or `None` for the current version.
    pub valid_to: Option<String>,
    pub created_at: String,
}

impl HistoryRow {
    /// True when this is the current version (`valid_to IS NULL`).
    pub fn is_current(&self) -> bool {
        self.valid_to.is_none()
    }
}

/// A new version to open: the row's content; [`open_version`] stamps
/// `valid_from = run_id` and `valid_to = NULL`.
#[derive(Debug, Clone)]
pub struct NewVersion<'a> {
    pub chunk_id: &'a str,
    pub model: &'a str,
    pub config: &'a str,
    pub dimensions: i64,
    pub source_hash: &'a str,
    pub vector: &'a [u8],
    pub created_at: &'a str,
}

/// What one run did to history, for the load report.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HistorySummary {
    /// Versions opened by this run (one per inserted row).
    pub versions_opened: u64,
    /// Versions closed by this run (one per dedup-replaced row that
    /// had an open version).
    pub versions_closed: u64,
}

/// Create the history table if it does not exist (idempotent).
/// Called during load setup, next to the `chimney_state` ensure.
pub fn ensure_history_schema(conn: &Connection) -> Result<(), LoadError> {
    conn.execute_batch(EMBEDDING_HISTORY_SCHEMA)?;
    Ok(())
}

/// Open a new version for `run_id`: `valid_from = run_id`,
/// `valid_to = NULL`. Call in the same transaction as the
/// `embeddings` INSERT it versions, so the two can never diverge
/// (a rolled-back insert rolls back its version too). A duplicate
/// (same key opened twice by one run) fails closed with a PK
/// violation — it indicates a loader bug, never a retry.
pub fn open_version(
    conn: &Connection,
    run_id: &str,
    row: &NewVersion<'_>,
) -> Result<(), LoadError> {
    conn.execute(
        "INSERT INTO embedding_history \
         (chunk_id, model, dimensions, config, source_hash, vector, valid_from, valid_to, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, NULL, ?8)",
        rusqlite::params![
            row.chunk_id,
            row.model,
            row.dimensions,
            row.config,
            row.source_hash,
            row.vector,
            run_id,
            row.created_at,
        ],
    )?;
    Ok(())
}

/// Close the open version(s) of one (chunk_id, model, config) key:
/// `valid_to = run_id` where `valid_to IS NULL`. Returns how many
/// versions were closed (0 when the row predates history or was
/// already closed — never an error). Call BEFORE the DELETE that
/// supersedes the row, in the same transaction.
pub fn close_versions(
    conn: &Connection,
    run_id: &str,
    chunk_id: &str,
    model: &str,
    config: &str,
) -> Result<u64, LoadError> {
    let n = conn.execute(
        "UPDATE embedding_history SET valid_to = ?1 \
         WHERE chunk_id = ?2 AND model = ?3 AND config = ?4 AND valid_to IS NULL",
        rusqlite::params![run_id, chunk_id, model, config],
    )?;
    Ok(n as u64)
}

/// The current view: every version with `valid_to IS NULL`, ordered
/// by (chunk_id, model, config). For E9-loaded rows this equals the
/// `embeddings` table, row for row.
pub fn current_versions(conn: &Connection) -> Result<Vec<HistoryRow>, LoadError> {
    let mut stmt = conn.prepare(
        "SELECT chunk_id, model, config, dimensions, source_hash, vector, \
         valid_from, valid_to, created_at FROM embedding_history \
         WHERE valid_to IS NULL ORDER BY chunk_id, model, config",
    )?;
    let rows = stmt.query_map([], row_from_row)?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

/// Every version of one chunk, oldest first (by opening run, then
/// model/config — run ids are hashes, so the order is the
/// insertion-adjacent order the table preserves only via valid_from;
/// callers that need true chronological order join on the receipts
/// table's started_at through the run id).
pub fn versions_for_chunk(
    conn: &Connection,
    chunk_id: &str,
) -> Result<Vec<HistoryRow>, LoadError> {
    let mut stmt = conn.prepare(
        "SELECT chunk_id, model, config, dimensions, source_hash, vector, \
         valid_from, valid_to, created_at FROM embedding_history \
         WHERE chunk_id = ?1 ORDER BY valid_from, model, config",
    )?;
    let rows = stmt.query_map(rusqlite::params![chunk_id], row_from_row)?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

/// Total version rows (current + superseded).
pub fn history_count(conn: &Connection) -> Result<i64, LoadError> {
    Ok(conn.query_row("SELECT count(*) FROM embedding_history", [], |r| r.get(0))?)
}

/// Current-version rows (`valid_to IS NULL`).
pub fn current_count(conn: &Connection) -> Result<i64, LoadError> {
    Ok(conn.query_row(
        "SELECT count(*) FROM embedding_history WHERE valid_to IS NULL",
        [],
        |r| r.get(0),
    )?)
}

/// `embeddings` rows with NO open history version (pre-E9 rows, or
/// rows whose history was never recorded). A rebuild refuses while
/// this is non-zero.
pub fn unversioned_embeddings_count(conn: &Connection) -> Result<i64, LoadError> {
    Ok(conn.query_row(
        "SELECT count(*) FROM embeddings e WHERE NOT EXISTS \
         (SELECT 1 FROM embedding_history h \
          WHERE h.chunk_id = e.chunk_id AND h.model = e.model AND h.config = e.config \
          AND h.valid_to IS NULL)",
        [],
        |r| r.get(0),
    )?)
}

fn row_from_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<HistoryRow> {
    Ok(HistoryRow {
        chunk_id: r.get(0)?,
        model: r.get(1)?,
        config: r.get(2)?,
        dimensions: r.get(3)?,
        source_hash: r.get(4)?,
        vector: r.get(5)?,
        valid_from: r.get(6)?,
        valid_to: r.get(7)?,
        created_at: r.get(8)?,
    })
}

/// Rebuild the `embeddings` table from history's current view
/// (verification / recovery primitive — NOT part of the load flow).
///
/// Refuses (returns [`LoadError::History`]) while any `embeddings`
/// row lacks an open history version: rebuilding then would silently
/// drop pre-E9 rows. On success, deletes all `embeddings` rows and
/// re-inserts the current view, in ONE transaction — a failure
/// mid-rebuild rolls back, leaving `embeddings` untouched. Returns
/// the number of rows rebuilt.
///
/// WARNING: this rewrites the `embeddings` table. Run it on a copy
/// first, or not at all, unless the rebuild is the point.
pub fn rebuild_embeddings_from_history(conn: &Connection) -> Result<u64, LoadError> {
    let unversioned = unversioned_embeddings_count(conn)?;
    if unversioned > 0 {
        return Err(LoadError::History(format!(
            "refusing rebuild: {unversioned} embeddings row(s) have no open history version (pre-E9 rows) — rebuilding would drop them"
        )));
    }
    let current = current_versions(conn)?;
    conn.execute_batch("BEGIN IMMEDIATE;")?;
    let result = (|| -> Result<u64, LoadError> {
        conn.execute("DELETE FROM embeddings", [])?;
        let mut inserted: u64 = 0;
        {
            let mut stmt = conn.prepare(
                "INSERT INTO embeddings \
                 (chunk_id, model, dimensions, config, source_hash, vector, created_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            for row in &current {
                stmt.execute(rusqlite::params![
                    row.chunk_id,
                    row.model,
                    row.dimensions,
                    row.config,
                    row.source_hash,
                    row.vector,
                    row.created_at,
                ])?;
                inserted += 1;
            }
        }
        Ok(inserted)
    })();
    match result {
        Ok(n) => {
            conn.execute_batch("COMMIT;")?;
            Ok(n)
        }
        Err(e) => {
            // Best-effort rollback; the original error is the one reported.
            let _ = conn.execute_batch("ROLLBACK;");
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::Connection;

    fn setup() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE embeddings (chunk_id TEXT, model TEXT, dimensions INTEGER, config TEXT, source_hash TEXT, vector BLOB, created_at TEXT, PRIMARY KEY(chunk_id, model, config));",
        )
        .unwrap();
        ensure_history_schema(&conn).unwrap();
        conn
    }

    fn version<'a>(
        chunk_id: &'a str,
        model: &'a str,
        config: &'a str,
        vector: &'a [u8],
    ) -> NewVersion<'a> {
        NewVersion {
            chunk_id,
            model,
            config,
            dimensions: 2,
            source_hash: "sh-c1",
            vector,
            created_at: "2026-11-19T00:00:00+00:00",
        }
    }

    fn insert_embeddings(conn: &Connection, chunk_id: &str, model: &str, vector: &[u8]) {
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES (?1, ?2, 2, 'cfg', 'sh-c1', ?3, 't')",
            rusqlite::params![chunk_id, model, vector],
        )
        .unwrap();
    }

    #[test]
    fn ensure_schema_is_idempotent() {
        let conn = setup();
        ensure_history_schema(&conn).unwrap();
        ensure_history_schema(&conn).unwrap();
        assert_eq!(history_count(&conn).unwrap(), 0);
    }

    #[test]
    fn open_close_current_view() {
        let conn = setup();
        // Run 1 opens a mistral version.
        open_version(&conn, "run-1", &version("c1", "mistral-embed", "cfg", &[1, 0, 0, 0]))
            .unwrap();
        assert_eq!(history_count(&conn).unwrap(), 1);
        assert_eq!(current_count(&conn).unwrap(), 1);
        let current = current_versions(&conn).unwrap();
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].model, "mistral-embed");
        assert_eq!(current[0].valid_from, "run-1");
        assert!(current[0].is_current());
        // Run 2 supersedes it: close + open.
        let closed = close_versions(&conn, "run-2", "c1", "mistral-embed", "cfg").unwrap();
        assert_eq!(closed, 1);
        open_version(
            &conn,
            "run-2",
            &version("c1", "nvidia/nemotron-3.5-embed-1b", "cfg2", &[2, 0, 0, 0]),
        )
        .unwrap();
        assert_eq!(history_count(&conn).unwrap(), 2);
        assert_eq!(current_count(&conn).unwrap(), 1);
        // Current view shows the NEW version only.
        let current = current_versions(&conn).unwrap();
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].model, "nvidia/nemotron-3.5-embed-1b");
        assert_eq!(current[0].valid_from, "run-2");
        assert!(current[0].is_current());
        // History shows BOTH, with correct intervals.
        let all = versions_for_chunk(&conn, "c1").unwrap();
        assert_eq!(all.len(), 2);
        let old = all.iter().find(|r| r.model == "mistral-embed").unwrap();
        assert_eq!(old.valid_from, "run-1");
        assert_eq!(old.valid_to.as_deref(), Some("run-2"));
        assert!(!old.is_current());
        let new = all
            .iter()
            .find(|r| r.model == "nvidia/nemotron-3.5-embed-1b")
            .unwrap();
        assert_eq!(new.valid_from, "run-2");
        assert_eq!(new.valid_to, None);
    }

    #[test]
    fn close_versions_is_a_noop_for_unknown_keys() {
        let conn = setup();
        // No history at all: closing closes 0, errors never.
        assert_eq!(
            close_versions(&conn, "run-9", "cX", "mistral-embed", "cfg").unwrap(),
            0
        );
        // Closing twice: the second close finds nothing open.
        open_version(&conn, "run-1", &version("c1", "mistral-embed", "cfg", &[1])).unwrap();
        assert_eq!(
            close_versions(&conn, "run-2", "c1", "mistral-embed", "cfg").unwrap(),
            1
        );
        assert_eq!(
            close_versions(&conn, "run-3", "c1", "mistral-embed", "cfg").unwrap(),
            0
        );
        // The version still traces to run-2 (the run that closed it),
        // not run-3.
        let all = versions_for_chunk(&conn, "c1").unwrap();
        assert_eq!(all[0].valid_to.as_deref(), Some("run-2"));
    }

    #[test]
    fn same_key_same_run_twice_fails_closed() {
        let conn = setup();
        open_version(&conn, "run-1", &version("c1", "mistral-embed", "cfg", &[1])).unwrap();
        // One run opens a key at most once — a second open is a PK
        // violation (a loader bug), never a silent overwrite.
        assert!(open_version(
            &conn,
            "run-1",
            &version("c1", "mistral-embed", "cfg", &[2])
        )
        .is_err());
        assert_eq!(history_count(&conn).unwrap(), 1);
    }

    #[test]
    fn rebuild_from_history_reproduces_the_current_view() {
        let conn = setup();
        // Two chunks, one superseded: embeddings holds the current rows.
        insert_embeddings(&conn, "c1", "mistral-embed", &[1, 0, 0, 0]);
        insert_embeddings(&conn, "c2", "mistral-embed", &[3, 0, 0, 0]);
        open_version(&conn, "run-1", &version("c1", "mistral-embed", "cfg", &[1, 0, 0, 0]))
            .unwrap();
        open_version(&conn, "run-1", &version("c2", "mistral-embed", "cfg", &[3, 0, 0, 0]))
            .unwrap();
        // c1 is re-embedded by run-2 under a new model: close + open,
        // and the embeddings table follows (DELETE + INSERT, as the
        // loader's dedup-replace does).
        close_versions(&conn, "run-2", "c1", "mistral-embed", "cfg").unwrap();
        open_version(
            &conn,
            "run-2",
            &version("c1", "nvidia/nemotron-3.5-embed-1b", "cfg2", &[2, 0, 0, 0]),
        )
        .unwrap();
        conn.execute(
            "DELETE FROM embeddings WHERE chunk_id = 'c1' AND model = 'mistral-embed'",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES ('c1', 'nvidia/nemotron-3.5-embed-1b', 2, 'cfg2', 'sh-c1', x'02000000', 't')",
            [],
        )
        .unwrap();
        // Snapshot the current view before the rebuild.
        let before: Vec<(String, String, String, Vec<u8>)> = {
            let mut stmt = conn
                .prepare("SELECT chunk_id, model, config, vector FROM embeddings ORDER BY chunk_id")
                .unwrap();
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, Vec<u8>>(3)?,
                    ))
                })
                .unwrap();
            rows.map(|r| r.unwrap()).collect()
        };
        assert_eq!(before.len(), 2);
        assert_eq!(before[0].1, "nvidia/nemotron-3.5-embed-1b");
        // Rebuild from history reproduces it exactly.
        let rebuilt = rebuild_embeddings_from_history(&conn).unwrap();
        assert_eq!(rebuilt, 2);
        let after: Vec<(String, String, String, Vec<u8>)> = {
            let mut stmt = conn
                .prepare("SELECT chunk_id, model, config, vector FROM embeddings ORDER BY chunk_id")
                .unwrap();
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, Vec<u8>>(3)?,
                    ))
                })
                .unwrap();
            rows.map(|r| r.unwrap()).collect()
        };
        assert_eq!(before, after, "rebuild must reproduce the current view");
        // History itself is untouched by the rebuild (3 versions: c1
        // old + c1 new + c2).
        assert_eq!(history_count(&conn).unwrap(), 3);
    }

    #[test]
    fn rebuild_refuses_when_pre_e9_rows_have_no_history() {
        let conn = setup();
        // A pre-E9 row: in embeddings, no history version.
        insert_embeddings(&conn, "c1", "mistral-embed", &[1, 0, 0, 0]);
        assert_eq!(unversioned_embeddings_count(&conn).unwrap(), 1);
        let err = rebuild_embeddings_from_history(&conn).unwrap_err();
        assert!(matches!(err, LoadError::History(_)), "{err:?}");
        assert!(err.to_string().contains("refusing rebuild"));
        // And the embeddings table is untouched by the refusal.
        let n: i64 = conn
            .query_row("SELECT count(*) FROM embeddings", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 1);
    }
}
