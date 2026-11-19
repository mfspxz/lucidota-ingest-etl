//! Per-source watermarks living IN the destination DB (CHIMNEY 10/10 D4).
//!
//! Steal #8 (R2 §1, §3): dlt's `_dlt_pipeline_state` pattern — cursors
//! live with the data, so a wiped laptop (or a deleted sidecar file)
//! does not reset the cursor — plus Sling's target-as-bookmark:
//! the incremental watermark is derivable FROM the target's own
//! contents, so a deleted state row can be rebuilt from the data.
//! Meltano's rule governs failure: state is saved only on a clean
//! exit — a failed run writes NO watermark.
//!
//! The table is [`CHIMNEY_STATE_SCHEMA`] (`chimney_state`, in `db.rs`
//! next to the queue/receipt tables it extends — no parallel state
//! system, no sidecar state file is authoritative; the DB is). One
//! row per source, keyed by a namespaced `source_id`:
//!
//! * `file:<basename>` — a loader input file (the basename matches
//!   the receipt's `file_hashes` convention, same collision caveat:
//!   two input files with the same basename in different dirs share
//!   a watermark; loader inputs are conventionally distinct names).
//! * `doc:<source_id>` — an ingest-pipeline source document, keyed
//!   by the `chunks.source_id` it writes (the ingest writer adopts
//!   this table with the same row shape; only the loader is wired
//!   end-to-end in this lane — no Rust ingest writer exists in-tree
//!   yet to wire).
//!
//! Each row records the last-seen input (`content_hash`, the file /
//! document sha256; `last_mtime`, unix seconds — metadata only, the
//! hash is authoritative because mtime is unreliable across copies
//! and restores), the target-derived fields (`chunk_count`,
//! `content_set_hash` — sha256 over the sorted chunk sha256s the
//! source has in the target), and the seal (`run_id` = the sealing
//! run's receipt id, `manifest_id` = the boundary-manifest sha256
//! when the run had one, `updated_at`).
//!
//! Skip rule (loader): a file is unchanged iff its current content
//! hash equals the stored watermark's — it is then excluded from
//! every later step (manifest, preflight, load, receipt), so a
//! no-change rerun processes zero files. A first run (no watermark)
//! processes everything and seals the watermarks at the end — the
//! seal is the last fallible step before the report, so any error
//! return leaves no watermark behind.
//!
//! Target-as-bookmark: the derived fields are a pure function of
//! (source, target). For a file source: the chunk ids named in the
//! file, joined to `chunks.sha256` in the target. For a doc source:
//! `chunks WHERE source_id = ?` directly. [`rebuild_file_watermark`]
//! / [`rebuild_doc_watermark`] recompute them; [`verify_file_watermark`]
//! / [`verify_doc_watermark`] compare against the stored row. The
//! input-side fields (`content_hash`, `last_mtime`) are NOT
//! target-derivable — rebuild covers the derived fields only, which
//! is what "rebuilt from the data" means here: a deleted row's
//! target-derived half is recoverable, its history (`run_id`,
//! `manifest_id`) is not, and the rebuild does not pretend otherwise.
//!
//! Least privilege (D7): this module names no rusqlite type — all DB
//! access runs through the narrow [`StateDb`] trait (`crate::db`).
//! The SQL lives in `db.rs`, verbatim the queries this module needs
//! and nothing more.

use crate::arrow_rows::embedding_rows;
use crate::config::{now_iso, sha256_file, sha256_hex, LoadError};
use crate::db::StateDb;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// `source_id` namespace for loader input files.
pub const FILE_SOURCE_PREFIX: &str = "file:";
/// `source_id` namespace for ingest-pipeline source documents.
pub const DOC_SOURCE_PREFIX: &str = "doc:";

/// The `source_id` for a loader input file: `file:<basename>`.
pub fn file_source_id(path: &Path) -> String {
    let base = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string());
    format!("{FILE_SOURCE_PREFIX}{base}")
}

/// The `source_id` for an ingest source document: `doc:<source_id>`.
pub fn doc_source_id(source_id: &str) -> String {
    format!("{DOC_SOURCE_PREFIX}{source_id}")
}

/// One watermark row in `chimney_state` (D4). The `run_id` /
/// `manifest_id` REFERENCE the sealing run's receipt + manifest —
/// they do not redefine any seal (D7 owns receipt shapes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Watermark {
    /// Namespaced source id (`file:<basename>` or `doc:<source_id>`).
    pub source_id: String,
    /// Last-seen input content hash (file sha256 for loader sources).
    pub content_hash: String,
    /// Last-seen input mtime, unix seconds (0 when unavailable).
    /// Metadata only — the skip decision uses `content_hash`.
    pub last_mtime: i64,
    /// Target-derived: chunks of this source present in the target.
    pub chunk_count: i64,
    /// Target-derived: [`content_set_hash`] over those chunks'
    /// `chunks.sha256` values.
    pub content_set_hash: String,
    /// The sealing run's receipt id (the run's unique key).
    pub run_id: String,
    /// The boundary-manifest sha256 when the run had one.
    pub manifest_id: Option<String>,
    /// ISO timestamp of the seal.
    pub updated_at: String,
}

impl Watermark {
    /// The target-derived half of this row — what rebuild recomputes.
    pub fn derived(&self) -> DerivedWatermark {
        DerivedWatermark {
            chunk_count: self.chunk_count,
            content_set_hash: self.content_set_hash.clone(),
        }
    }
}

/// The target-derived half of a watermark: everything rebuild can
/// recompute from the target alone (given the source's identity).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivedWatermark {
    pub chunk_count: i64,
    pub content_set_hash: String,
}

/// Order-independent set hash: sha256 over the sorted values, each
/// NUL-separated (the separator keeps `["ab", "c"]` distinct from
/// `["a", "bc"]`). The empty set hashes the empty input.
pub fn content_set_hash(sha256s: &[String]) -> String {
    let mut sorted: Vec<&String> = sha256s.iter().collect();
    sorted.sort();
    let mut hasher = Sha256::new();
    for s in sorted {
        hasher.update(s.as_bytes());
        hasher.update([0u8]);
    }
    sha256_hex(&hasher.finalize())
}

/// Derive the target half from `(chunk_id, sha256)` rows read from
/// the target. The count is the rows present; the set hash is over
/// their sha256 values (a NULL sha256 reads as `""` — deterministic
/// on both the seal and rebuild sides).
fn derive_from_rows(rows: &[(String, String)]) -> DerivedWatermark {
    let hashes: Vec<String> = rows.iter().map(|(_, h)| h.clone()).collect();
    DerivedWatermark {
        chunk_count: rows.len() as i64,
        content_set_hash: content_set_hash(&hashes),
    }
}

/// One input file as observed right now: its path, namespaced
/// source id, current content hash, and current mtime.
#[derive(Debug, Clone)]
pub struct FileObservation {
    pub path: PathBuf,
    pub source_id: String,
    pub content_hash: String,
    pub last_mtime: i64,
}

/// The incremental plan: files to process vs files skipped as
/// unchanged. A first run (no watermarks) has everything active.
#[derive(Debug)]
pub struct IncrementalPlan {
    /// Changed/new files, in input order, with their observations
    /// (kept so the seal does not re-hash).
    pub active: Vec<FileObservation>,
    /// Basenames skipped: stored `content_hash` == current hash.
    pub skipped: Vec<String>,
}

/// Unix-seconds mtime of a file, or 0 when unavailable (mtime is
/// metadata only — a missing mtime must not fail the run).
fn file_mtime_secs(path: &Path) -> i64 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Plan the incremental run: ensure the state table exists, then for
/// each input file compare its current content hash against the
/// stored watermark. Unchanged files are skipped; new or modified
/// files are active. Read-only apart from the `CREATE TABLE IF NOT
/// EXISTS` — planning never writes a watermark.
pub fn plan_incremental(
    db: &mut dyn StateDb,
    files: &[PathBuf],
) -> Result<IncrementalPlan, LoadError> {
    db.ensure_state_schema()?;
    let mut active = Vec::new();
    let mut skipped = Vec::new();
    for path in files {
        let source_id = file_source_id(path);
        // Fail-closed: an unreadable input file errors the run here,
        // before any step processes it.
        let content_hash = sha256_file(path)?;
        let last_mtime = file_mtime_secs(path);
        let unchanged = matches!(db.read_watermark(&source_id)?, Some(wm) if wm.content_hash == content_hash);
        if unchanged {
            skipped.push(
                path.file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| path.display().to_string()),
            );
        } else {
            active.push(FileObservation {
                path: path.clone(),
                source_id,
                content_hash,
                last_mtime,
            });
        }
    }
    Ok(IncrementalPlan { active, skipped })
}

/// Chunk ids named in one input file (JSONL leg or Arrow leg — the
/// D6 row source), deduped and sorted. Malformed rows (no parsed
/// value, no `chunk_id`) contribute nothing, exactly as the load
/// loop counts them.
pub fn file_chunk_ids(path: &Path, max_bytes: u64) -> Result<BTreeSet<String>, LoadError> {
    let mut ids = BTreeSet::new();
    for row in embedding_rows(path, max_bytes)? {
        let row = row?;
        if let Some(v) = row.value {
            if let Some(cid) = v.get("chunk_id").and_then(|x| x.as_str()) {
                ids.insert(cid.to_string());
            }
        }
    }
    Ok(ids)
}

/// Recompute a file source's derived fields from the target: the
/// chunk ids the file names, joined to `chunks.sha256`. Chunk ids
/// with no `chunks` row (orphans) are absent on both the seal and
/// rebuild sides, so the two agree.
pub fn rebuild_file_watermark(
    db: &dyn StateDb,
    path: &Path,
    max_bytes: u64,
) -> Result<DerivedWatermark, LoadError> {
    let ids: Vec<String> = file_chunk_ids(path, max_bytes)?.into_iter().collect();
    let rows = db.chunk_sha256s_for_ids(&ids)?;
    Ok(derive_from_rows(&rows))
}

/// Recompute a doc source's derived fields from the target alone:
/// every `chunks` row with this `source_id`. This is the ingest
/// pipeline's rebuild primitive (its chunks carry the source id).
pub fn rebuild_doc_watermark(
    db: &dyn StateDb,
    source_id: &str,
) -> Result<DerivedWatermark, LoadError> {
    let rows = db.chunk_sha256s_for_source(source_id)?;
    Ok(derive_from_rows(&rows))
}

/// True iff the stored file watermark's derived fields match what
/// the target holds now. A changed chunk set (re-chunked text, a
/// deleted chunk) fails the verify — the watermark is stale.
pub fn verify_file_watermark(
    db: &dyn StateDb,
    stored: &Watermark,
    path: &Path,
    max_bytes: u64,
) -> Result<bool, LoadError> {
    Ok(rebuild_file_watermark(db, path, max_bytes)? == stored.derived())
}

/// True iff the stored doc watermark's derived fields match what
/// the target holds now. The `doc:` prefix is stripped before the
/// `chunks.source_id` lookup.
pub fn verify_doc_watermark(
    db: &dyn StateDb,
    stored: &Watermark,
) -> Result<bool, LoadError> {
    let doc_id = stored
        .source_id
        .strip_prefix(DOC_SOURCE_PREFIX)
        .unwrap_or(stored.source_id.as_str());
    Ok(rebuild_doc_watermark(db, doc_id)? == stored.derived())
}

/// Seal watermarks for the files this run processed — call ONLY on
/// success, as the last fallible step before the report seals. Each
/// file's derived fields are recomputed from the target (same
/// function the rebuild uses, so seal and rebuild agree by
/// construction); all rows commit in one transaction via
/// [`StateDb::write_watermarks`]. Returns the sealed rows.
pub fn seal_file_watermarks(
    db: &mut dyn StateDb,
    files: &[FileObservation],
    run_id: &str,
    manifest_id: Option<&str>,
    max_bytes: u64,
) -> Result<Vec<Watermark>, LoadError> {
    let updated_at = now_iso();
    let mut out = Vec::with_capacity(files.len());
    for f in files {
        let derived = rebuild_file_watermark(db, &f.path, max_bytes)?;
        out.push(Watermark {
            source_id: f.source_id.clone(),
            content_hash: f.content_hash.clone(),
            last_mtime: f.last_mtime,
            chunk_count: derived.chunk_count,
            content_set_hash: derived.content_set_hash,
            run_id: run_id.to_string(),
            manifest_id: manifest_id.map(str::to_string),
            updated_at: updated_at.clone(),
        });
    }
    db.write_watermarks(&out)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests (temp DBs only; rusqlite appears here for seeding, never in the
// production code above — the D7 worker boundary).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::SqliteLoadDbMut;
    use etl_bounded_io::DEFAULT_MAX_PROVIDER_BYTES;
    use rusqlite::Connection;

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "etl_state_{}_{}_{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    /// Temp DB with the loader's `chunks` table (the rebuild's target).
    fn setup_db(path: &Path) -> Connection {
        let conn = Connection::open(path).unwrap();
        conn.execute_batch(
            "CREATE TABLE chunks (id TEXT PRIMARY KEY, source_id TEXT, source_hash TEXT, heading_json TEXT, line_start INTEGER, line_end INTEGER, text TEXT, sha256 TEXT);",
        )
        .unwrap();
        conn
    }

    fn insert_chunk(conn: &Connection, id: &str, source_id: &str, sha: &str) {
        conn.execute(
            "INSERT INTO chunks (id, source_id, source_hash, text, sha256) VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![id, source_id, format!("sh-{id}"), format!("text-{id}"), sha],
        )
        .unwrap();
    }

    fn write_file(path: &Path, content: &str) {
        std::fs::write(path, content).unwrap();
    }

    #[test]
    fn set_hash_order_independent_and_empty_stable() {
        let a = content_set_hash(&["b".to_string(), "a".to_string(), "c".to_string()]);
        let b = content_set_hash(&["c".to_string(), "a".to_string(), "b".to_string()]);
        assert_eq!(a, b);
        // The separator keeps different partitions distinct.
        let c = content_set_hash(&["ab".to_string(), "c".to_string()]);
        let d = content_set_hash(&["a".to_string(), "bc".to_string()]);
        assert_ne!(c, d);
        // Empty set: sha256 of the empty input, deterministic.
        let e1 = content_set_hash(&[]);
        let e2 = content_set_hash(&[]);
        assert_eq!(e1, e2);
        assert_eq!(
            e1,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn plan_skips_unchanged_processes_new_and_modified() {
        let dir = tmpdir("plan");
        let db_path = dir.join("db.sqlite");
        let mut conn = setup_db(&db_path);
        let file = dir.join("in.jsonl");
        write_file(&file, "{\"chunk_id\":\"c1\"}\n");
        {
            let mut db = SqliteLoadDbMut::borrowed(&mut conn);
            // No watermark yet: the file is active.
            let plan = plan_incremental(&mut db, std::slice::from_ref(&file)).unwrap();
            assert_eq!(plan.active.len(), 1);
            assert!(plan.skipped.is_empty());
            // Seal it, then plan again: unchanged, skipped.
            let sealed = seal_file_watermarks(
                &mut db,
                &plan.active,
                "run-1",
                None,
                DEFAULT_MAX_PROVIDER_BYTES,
            )
            .unwrap();
            assert_eq!(sealed.len(), 1);
            assert_eq!(sealed[0].source_id, "file:in.jsonl");
            assert_eq!(sealed[0].run_id, "run-1");
            assert_eq!(sealed[0].manifest_id, None);
            let plan2 = plan_incremental(&mut db, std::slice::from_ref(&file)).unwrap();
            assert!(plan2.active.is_empty());
            assert_eq!(plan2.skipped, vec!["in.jsonl"]);
        }
        // Modify the file: active again (hash changed, mtime irrelevant).
        write_file(&file, "{\"chunk_id\":\"c1\"}\n{\"chunk_id\":\"c2\"}\n");
        {
            let mut db = SqliteLoadDbMut::borrowed(&mut conn);
            let plan3 = plan_incremental(&mut db, std::slice::from_ref(&file)).unwrap();
            assert_eq!(plan3.active.len(), 1);
            assert!(plan3.skipped.is_empty());
        }
        drop(conn);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rebuild_doc_matches_stored_and_survives_row_delete() {
        let dir = tmpdir("rebuild-doc");
        let db_path = dir.join("db.sqlite");
        let mut conn = setup_db(&db_path);
        insert_chunk(&conn, "c1", "doc-a", "sha-1");
        insert_chunk(&conn, "c2", "doc-a", "sha-2");
        insert_chunk(&conn, "c3", "doc-b", "sha-3");
        // Expected derived fields, computed from the fixture directly.
        let expected = DerivedWatermark {
            chunk_count: 2,
            content_set_hash: content_set_hash(&["sha-1".to_string(), "sha-2".to_string()]),
        };
        let wm = Watermark {
            source_id: doc_source_id("doc-a"),
            content_hash: "doc-hash".to_string(),
            last_mtime: 0,
            chunk_count: expected.chunk_count,
            content_set_hash: expected.content_set_hash.clone(),
            run_id: "run-1".to_string(),
            manifest_id: None,
            updated_at: "2026-11-19T00:00:00+00:00".to_string(),
        };
        {
            let mut db = SqliteLoadDbMut::borrowed(&mut conn);
            db.ensure_state_schema().unwrap();
            assert_eq!(rebuild_doc_watermark(&db, "doc-a").unwrap(), expected);
            // Store a watermark with those fields; verify passes.
            db.write_watermarks(std::slice::from_ref(&wm)).unwrap();
            let stored = db.read_watermark(&wm.source_id).unwrap().unwrap();
            assert_eq!(stored, wm);
            assert!(verify_doc_watermark(&db, &stored).unwrap());
        }
        // Delete the row: rebuild still recomputes the same fields
        // from the target alone — the data IS the bookmark.
        conn.execute(
            "DELETE FROM chimney_state WHERE source_id=?1",
            rusqlite::params![wm.source_id],
        )
        .unwrap();
        {
            let mut db = SqliteLoadDbMut::borrowed(&mut conn);
            assert!(db.read_watermark(&wm.source_id).unwrap().is_none());
            assert_eq!(rebuild_doc_watermark(&db, "doc-a").unwrap(), expected);
        }
        drop(conn);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_detects_target_drift() {
        let dir = tmpdir("drift");
        let db_path = dir.join("db.sqlite");
        let mut conn = setup_db(&db_path);
        insert_chunk(&conn, "c1", "doc-a", "sha-1");
        let wm = Watermark {
            source_id: doc_source_id("doc-a"),
            content_hash: "doc-hash".to_string(),
            last_mtime: 0,
            chunk_count: 1,
            content_set_hash: content_set_hash(&["sha-1".to_string()]),
            run_id: "run-1".to_string(),
            manifest_id: None,
            updated_at: "2026-11-19T00:00:00+00:00".to_string(),
        };
        {
            let mut db = SqliteLoadDbMut::borrowed(&mut conn);
            db.ensure_state_schema().unwrap();
            db.write_watermarks(std::slice::from_ref(&wm)).unwrap();
            assert!(verify_doc_watermark(&db, &wm).unwrap());
        }
        // Re-chunked text: the chunk's sha changes in the target.
        conn.execute("UPDATE chunks SET sha256='sha-1-new' WHERE id='c1'", [])
            .unwrap();
        {
            let mut db = SqliteLoadDbMut::borrowed(&mut conn);
            assert!(!verify_doc_watermark(&db, &wm).unwrap());
        }
        drop(conn);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn watermark_survives_reopen() {
        // The watermark lives in the DB, not in memory: close the
        // connection, reopen, the row is still there.
        let dir = tmpdir("reopen");
        let db_path = dir.join("db.sqlite");
        {
            let mut conn = setup_db(&db_path);
            let mut db = SqliteLoadDbMut::borrowed(&mut conn);
            db.ensure_state_schema().unwrap();
            let wm = Watermark {
                source_id: file_source_id(Path::new("in.jsonl")),
                content_hash: "abc".to_string(),
                last_mtime: 1_700_000_000,
                chunk_count: 3,
                content_set_hash: "set".to_string(),
                run_id: "run-9".to_string(),
                manifest_id: Some("manifest-sha".to_string()),
                updated_at: "2026-11-19T00:00:00+00:00".to_string(),
            };
            db.write_watermarks(std::slice::from_ref(&wm)).unwrap();
        }
        let db2 = SqliteLoadDbMut::open(&db_path).unwrap();
        let back = db2
            .read_watermark("file:in.jsonl")
            .unwrap()
            .expect("watermark survived the reopen");
        assert_eq!(back.content_hash, "abc");
        assert_eq!(back.run_id, "run-9");
        assert_eq!(back.manifest_id.as_deref(), Some("manifest-sha"));
        assert_eq!(back.chunk_count, 3);
        drop(db2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
