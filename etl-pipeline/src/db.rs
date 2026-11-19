//! The pipeline's designated DB module (CHIMNEY 10/10 D7).
//!
//! Least privilege: the embed lane never holds a raw `Connection` —
//! it talks to the done-set through the narrow [`DoneSetSource`]
//! trait (`is_embedded` only, defined in `embed_lane.rs`). The
//! SQLite implementation lives here and ONLY here in this crate:
//! [`SqliteDoneSet`] opens the DB, answers the one read query, and
//! never writes (the stage owns DB writes). The lane holds a
//! `Box<dyn DoneSetSource>`; it cannot smuggle arbitrary SQL through
//! the trait.
//!
//! The query is the canonical WO-FB3 scoped-seen query (the loader
//! crate's `select chunk_id from embeddings where model=? and
//! config=?`), duplicated here so the pipeline does not depend on
//! the loader crate.

use crate::embed_lane::DoneSetSource;
use std::path::Path;
use std::sync::Mutex;

/// SQLite done-set over a working-DB copy. Read-only query; the DB is
/// never written by the lane (the stage owns DB writes).
pub struct SqliteDoneSet {
    conn: Mutex<rusqlite::Connection>,
}

impl SqliteDoneSet {
    pub fn open(db_path: &Path) -> Result<Self, rusqlite::Error> {
        let conn = rusqlite::Connection::open(db_path)?;
        Ok(SqliteDoneSet {
            conn: Mutex::new(conn),
        })
    }
}

impl DoneSetSource for SqliteDoneSet {
    fn is_embedded(&self, chunk_id: &str, model: &str, config: &str) -> bool {
        let conn = match self.conn.lock() {
            Ok(c) => c,
            Err(_) => return false,
        };
        // Canonical query (WO-FB3, loader crate): the embeddings table
        // is authoritative; the queue is advisory.
        let mut stmt = match conn.prepare(
            "select 1 from embeddings where chunk_id = ?1 and model = ?2 and config = ?3 limit 1",
        ) {
            Ok(s) => s,
            Err(_) => return false,
        };
        matches!(
            stmt.exists(rusqlite::params![chunk_id, model, config]),
            Ok(true)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "etl_pipeline_db_{}_{}_{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn sqlite_done_set_reads_embeddings_table() {
        let base = unique_temp_dir("sqlitedone");
        let db = base.join("work.sqlite");
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute_batch(
            "create table embeddings(chunk_id text, model text, config text);
             insert into embeddings values('c1','mistral-embed','v1');
             insert into embeddings values('c2','gemini-embedding-001','v1');",
        )
        .unwrap();
        drop(conn);
        let done = SqliteDoneSet::open(&db).unwrap();
        assert!(done.is_embedded("c1", "mistral-embed", "v1"));
        assert!(!done.is_embedded("c1", "gemini-embedding-001", "v1"));
        assert!(!done.is_embedded("c2", "mistral-embed", "v1"));
        assert!(!done.is_embedded("c9", "mistral-embed", "v1"));
    }
}
