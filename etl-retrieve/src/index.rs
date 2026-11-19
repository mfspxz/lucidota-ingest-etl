//! Shadow indexes: FTS5 + vec0 tables rebuilt from source, never
//! authoritative.
//!
//! The source of truth is `chunks` (text) and `embeddings` (float32
//! BLOBs). The indexes live alongside them in the same DB:
//!
//! - `chunks_fts` — FTS5 virtual table (`chunk_id` UNINDEXED,
//!   `text`), rebuilt by `INSERT ... SELECT` from `chunks`.
//! - `chunks_vec` — vec0 virtual table (`chunk_id` TEXT, `embedding`
//!   float[N]), rebuilt row by row from `embeddings` for one
//!   (model, config) selection.
//! - `retrieve_index_meta` — key/value store holding one
//!   fingerprint per index, so staleness is detectable without a
//!   full comparison.
//!
//! Rebuild is DROP + recreate + repopulate + store the fingerprint,
//! in one transaction. A rebuild from the same source reproduces the
//! same index (pinned by test). NOTHING in this module ever writes
//! to `chunks` or `embeddings` — the indexes are derived state, and
//! dropping them loses nothing.
//!
//! Staleness is a fingerprint mismatch: row count + total byte
//! length of the source. It catches inserts, deletes, and
//! length-changing edits. It does NOT catch a same-length text swap
//! (documented limit); `--rebuild` is the explicit repair for that,
//! and the vector leg falls back to an exact brute-force scan over
//! source whenever the index is absent or stale — so a stale index
//! costs speed, never correctness.

use crate::error::RetrieveError;
use crate::vector::unpack_f32_le;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

/// FTS5 shadow table over `chunks`.
pub const FTS_TABLE: &str = "chunks_fts";
/// vec0 shadow table over `embeddings`.
pub const VEC_TABLE: &str = "chunks_vec";
/// Key/value meta table holding index fingerprints.
pub const META_TABLE: &str = "retrieve_index_meta";

const FTS_FINGERPRINT_KEY: &str = "fts_fingerprint";
const VEC_FINGERPRINT_KEY: &str = "vec_fingerprint";

/// The sqlite-vec version this crate is pinned to (Cargo.toml
/// `=0.1.9`). Checked live via `vec_version()` at every retrieve —
/// a wrong loaded version fails closed instead of silently serving
/// another extension's ranking.
pub const SQLITE_VEC_EXPECTED_VERSION: &str = "v0.1.9";

/// Which (model, config) embedding rows an index covers, and their
/// dimension. One (model, config) = one dimension, enforced at
/// resolution time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingSelection {
    pub model: String,
    pub config: String,
    pub dimensions: usize,
}

/// Fingerprint of the FTS source (`chunks`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FtsFingerprint {
    pub chunks_count: i64,
    pub chunks_text_bytes: i64,
}

/// Fingerprint of the vector source (`embeddings` for one selection).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VecFingerprint {
    pub emb_count: i64,
    pub emb_bytes: i64,
    pub model: String,
    pub config: String,
    pub dimensions: i64,
}

/// State of the vec0 index against its source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecIndexStatus {
    /// Present, fingerprint matches, row count matches.
    Ready,
    /// Table missing, or no fingerprint stored.
    Missing,
    /// Fingerprint or row count disagrees with source.
    Stale,
}

/// Resolve which embeddings to index. With no filters, the largest
/// (model, config, dimensions) group wins; ties break by model,
/// then config, then dimensions — deterministic. Filters narrow the
/// candidates; a filter matching nothing is an error, not a silent
/// fallthrough to another model.
pub fn resolve_selection(
    conn: &Connection,
    model_filter: Option<&str>,
    config_filter: Option<&str>,
) -> Result<EmbeddingSelection, RetrieveError> {
    // NULL filter = no constraint on that column (Option<&str>
    // binds None as NULL).
    let row = conn
        .query_row(
            "SELECT model, config, dimensions, count(*) AS c FROM embeddings \
             WHERE (?1 IS NULL OR model = ?1) AND (?2 IS NULL OR config = ?2) \
             GROUP BY model, config, dimensions \
             ORDER BY c DESC, model ASC, config ASC, dimensions ASC LIMIT 1",
            params![model_filter, config_filter],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                ))
            },
        )
        .optional()?;
    let Some((model, config, dimensions)) = row else {
        return Err(RetrieveError::NoEmbeddings {
            model: model_filter.map(str::to_string),
            config: config_filter.map(str::to_string),
        });
    };
    // One (model, config) = one dimension: fail closed if the DB
    // disagrees, instead of indexing a silent subset.
    let dims: Vec<i64> = conn
        .prepare(
            "SELECT DISTINCT dimensions FROM embeddings WHERE model = ?1 AND config = ?2",
        )?
        .query_map(params![model, config], |r| r.get(0))?
        .collect::<Result<_, _>>()?;
    if dims.len() > 1 {
        return Err(RetrieveError::MixedDimensions {
            model,
            config,
            found: dims,
        });
    }
    Ok(EmbeddingSelection {
        model,
        config,
        dimensions: dimensions as usize,
    })
}

/// `SELECT vec_version()` — proves the statically linked extension
/// actually loaded, and that it is the pinned 0.1.9.
pub fn check_vec_version(conn: &Connection) -> Result<String, RetrieveError> {
    let v: String = conn
        .query_row("SELECT vec_version()", [], |r| r.get(0))
        .map_err(|e| RetrieveError::VecExtensionMissing(e.to_string()))?;
    if !v.starts_with(SQLITE_VEC_EXPECTED_VERSION) {
        return Err(RetrieveError::VecVersionMismatch {
            expected: SQLITE_VEC_EXPECTED_VERSION.to_string(),
            got: v,
        });
    }
    Ok(v)
}

fn ensure_meta_table(conn: &Connection) -> Result<(), RetrieveError> {
    conn.execute_batch(&format!(
        "CREATE TABLE IF NOT EXISTS {META_TABLE}(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    ))?;
    Ok(())
}

fn store_fingerprint(
    conn: &Connection,
    key: &str,
    value: &str,
) -> Result<(), RetrieveError> {
    conn.execute(
        &format!("INSERT OR REPLACE INTO {META_TABLE}(key, value) VALUES (?1, ?2)"),
        params![key, value],
    )?;
    Ok(())
}

fn load_fingerprint(conn: &Connection, key: &str) -> Result<Option<String>, RetrieveError> {
    Ok(conn
        .query_row(
            &format!("SELECT value FROM {META_TABLE} WHERE key = ?1"),
            params![key],
            |r| r.get(0),
        )
        .optional()?)
}

fn table_exists(conn: &Connection, name: &str) -> Result<bool, RetrieveError> {
    Ok(conn.query_row(
        "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
        params![name],
        |r| r.get::<_, i64>(0),
    )? > 0)
}

fn table_row_count(conn: &Connection, name: &str) -> Result<i64, RetrieveError> {
    // `name` is always one of our own constants, never user input.
    Ok(conn.query_row(&format!("SELECT count(*) FROM {name}"), [], |r| {
        r.get(0)
    })?)
}

fn compute_fts_fingerprint(conn: &Connection) -> Result<FtsFingerprint, RetrieveError> {
    let (chunks_count, chunks_text_bytes) = conn.query_row(
        "SELECT count(*), coalesce(sum(length(text)), 0) FROM chunks",
        [],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;
    Ok(FtsFingerprint {
        chunks_count,
        chunks_text_bytes,
    })
}

fn compute_vec_fingerprint(
    conn: &Connection,
    sel: &EmbeddingSelection,
) -> Result<VecFingerprint, RetrieveError> {
    let (emb_count, emb_bytes) = conn.query_row(
        "SELECT count(*), coalesce(sum(length(vector)), 0) FROM embeddings WHERE model = ?1 AND config = ?2",
        params![sel.model, sel.config],
        |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)),
    )?;
    Ok(VecFingerprint {
        emb_count,
        emb_bytes,
        model: sel.model.clone(),
        config: sel.config.clone(),
        dimensions: sel.dimensions as i64,
    })
}

/// Rebuild the FTS5 shadow index from `chunks`, in one transaction.
/// The fingerprint is stored last, so a crash mid-rebuild leaves a
/// stale fingerprint and the next ensure rebuilds again.
pub fn rebuild_fts_index(conn: &mut Connection) -> Result<FtsFingerprint, RetrieveError> {
    let fp = compute_fts_fingerprint(conn)?;
    let tx = conn.transaction()?;
    tx.execute_batch(&format!(
        "DROP TABLE IF EXISTS {FTS_TABLE};
         CREATE VIRTUAL TABLE {FTS_TABLE} USING fts5(chunk_id UNINDEXED, text);
         INSERT INTO {FTS_TABLE}(chunk_id, text) SELECT id, text FROM chunks;"
    ))?;
    ensure_meta_table(&tx)?;
    store_fingerprint(&tx, FTS_FINGERPRINT_KEY, &serde_json::to_string(&fp)?)?;
    tx.commit()?;
    Ok(fp)
}

/// Rebuild the vec0 shadow index from `embeddings` for one
/// selection, in one transaction. Every stored blob is unpacked and
/// validated (length + finite) before insert — a corrupt stored
/// vector aborts the rebuild naming the chunk, instead of poisoning
/// the index. Insert order is `chunk_id` ascending, so a rebuild
/// from the same source is byte-for-byte the same index.
pub fn rebuild_vec_index(
    conn: &mut Connection,
    sel: &EmbeddingSelection,
) -> Result<VecFingerprint, RetrieveError> {
    let fp = compute_vec_fingerprint(conn, sel)?;
    let tx = conn.transaction()?;
    tx.execute_batch(&format!(
        "DROP TABLE IF EXISTS {VEC_TABLE};
         CREATE VIRTUAL TABLE {VEC_TABLE} USING vec0(chunk_id TEXT, embedding float[{}]);",
        sel.dimensions
    ))?;
    {
        let mut select = tx.prepare(
            "SELECT chunk_id, vector FROM embeddings WHERE model = ?1 AND config = ?2 ORDER BY chunk_id ASC",
        )?;
        let mut insert = tx.prepare(&format!(
            "INSERT INTO {VEC_TABLE}(chunk_id, embedding) VALUES (?1, ?2)"
        ))?;
        let rows = select.query_map(params![sel.model, sel.config], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
        })?;
        for row in rows {
            let (chunk_id, blob) = row?;
            // Validate before insert: length + finite. The original
            // blob bytes go into the index unchanged.
            let _ = unpack_f32_le(&blob, sel.dimensions, &chunk_id)?;
            insert.execute(params![chunk_id, blob])?;
        }
    }
    ensure_meta_table(&tx)?;
    store_fingerprint(&tx, VEC_FINGERPRINT_KEY, &serde_json::to_string(&fp)?)?;
    tx.commit()?;
    Ok(fp)
}

/// Rebuild both shadow indexes. With no selection (`None`), only
/// the FTS index is rebuilt — there are no embeddings to index.
pub fn rebuild_all(
    conn: &mut Connection,
    sel: Option<&EmbeddingSelection>,
) -> Result<(FtsFingerprint, Option<VecFingerprint>), RetrieveError> {
    let fts = rebuild_fts_index(conn)?;
    let vec = match sel {
        Some(s) => Some(rebuild_vec_index(conn, s)?),
        None => None,
    };
    Ok((fts, vec))
}

/// FTS index state: rebuild when missing or stale. FTS has no exact
/// brute-force fallback (a LIKE scan is not BM25), so the defined
/// repair for a stale FTS index is a rebuild — it is fast (one
/// INSERT ... SELECT) and the fingerprint makes the check cheap.
/// Returns true when a rebuild happened.
pub fn ensure_fts_index(conn: &mut Connection) -> Result<bool, RetrieveError> {
    let fp = compute_fts_fingerprint(conn)?;
    ensure_meta_table(conn)?;
    let fresh = table_exists(conn, FTS_TABLE)?
        && load_fingerprint(conn, FTS_FINGERPRINT_KEY)?
            .and_then(|v| serde_json::from_str::<FtsFingerprint>(&v).ok())
            .is_some_and(|stored| stored == fp)
        && table_row_count(conn, FTS_TABLE)? == fp.chunks_count;
    if fresh {
        return Ok(false);
    }
    rebuild_fts_index(conn)?;
    Ok(true)
}

/// Vector index state against its source. Missing or stale does NOT
/// trigger a rebuild here — the caller falls back to the exact
/// brute-force scan (correctness over speed). Rebuild is explicit
/// (`--rebuild` / [`rebuild_vec_index`]).
pub fn vec_index_status(
    conn: &Connection,
    sel: &EmbeddingSelection,
) -> Result<VecIndexStatus, RetrieveError> {
    if !table_exists(conn, VEC_TABLE)? {
        return Ok(VecIndexStatus::Missing);
    }
    ensure_meta_table(conn)?;
    let fp = compute_vec_fingerprint(conn, sel)?;
    let stored = load_fingerprint(conn, VEC_FINGERPRINT_KEY)?
        .and_then(|v| serde_json::from_str::<VecFingerprint>(&v).ok());
    match stored {
        None => Ok(VecIndexStatus::Missing),
        Some(s) if s != fp => Ok(VecIndexStatus::Stale),
        Some(_) => {
            if table_row_count(conn, VEC_TABLE)? == fp.emb_count {
                Ok(VecIndexStatus::Ready)
            } else {
                Ok(VecIndexStatus::Stale)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::pack_f32_le;

    /// In-memory loader-schema fixture: chunks + embeddings.
    pub(crate) fn fixture_db() -> Connection {
        crate::load_vec_extension();
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE chunks (id TEXT PRIMARY KEY, text TEXT);
             CREATE TABLE embeddings (chunk_id TEXT, model TEXT, dimensions INTEGER, config TEXT, source_hash TEXT, vector BLOB, created_at TEXT, PRIMARY KEY(chunk_id, model, config));",
        )
        .unwrap();
        conn
    }

    pub(crate) fn insert_chunk(
        conn: &Connection,
        id: &str,
        text: &str,
        vec: &[f32],
        model: &str,
        config: &str,
    ) {
        conn.execute(
            "INSERT INTO chunks(id, text) VALUES (?1, ?2)",
            params![id, text],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO embeddings(chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES (?1, ?2, ?3, ?4, 'h', ?5, 't')",
            params![id, model, vec.len() as i64, config, pack_f32_le(vec)],
        )
        .unwrap();
    }

    #[test]
    fn selection_picks_largest_group_deterministically() {
        let conn = fixture_db();
        insert_chunk(&conn, "a", "x", &[1.0, 0.0], "m1", "c1");
        insert_chunk(&conn, "b", "y", &[0.0, 1.0], "m1", "c1");
        insert_chunk(&conn, "c", "z", &[0.0, 0.0, 1.0], "m2", "c2");
        let sel = resolve_selection(&conn, None, None).unwrap();
        assert_eq!(sel.model, "m1");
        assert_eq!(sel.dimensions, 2);
        let sel = resolve_selection(&conn, Some("m2"), None).unwrap();
        assert_eq!(sel.dimensions, 3);
        assert!(matches!(
            resolve_selection(&conn, Some("nope"), None).unwrap_err(),
            RetrieveError::NoEmbeddings { .. }
        ));
    }

    #[test]
    fn selection_rejects_mixed_dimensions() {
        let conn = fixture_db();
        insert_chunk(&conn, "a", "x", &[1.0, 0.0], "m1", "c1");
        insert_chunk(&conn, "b", "y", &[0.0, 0.0, 1.0], "m1", "c1");
        let err = resolve_selection(&conn, Some("m1"), Some("c1")).unwrap_err();
        assert!(matches!(err, RetrieveError::MixedDimensions { .. }));
    }

    #[test]
    fn vec_version_is_pinned() {
        let conn = fixture_db();
        assert_eq!(check_vec_version(&conn).unwrap(), "v0.1.9");
    }

    #[test]
    fn stale_detection_catches_insert_and_rebuild_repairs() {
        let mut conn = fixture_db();
        insert_chunk(&conn, "a", "hello world", &[1.0, 0.0], "m", "c");
        let sel = resolve_selection(&conn, None, None).unwrap();
        assert_eq!(
            vec_index_status(&conn, &sel).unwrap(),
            VecIndexStatus::Missing
        );
        rebuild_vec_index(&mut conn, &sel).unwrap();
        assert_eq!(
            vec_index_status(&conn, &sel).unwrap(),
            VecIndexStatus::Ready
        );
        insert_chunk(&conn, "b", "hello again", &[0.0, 1.0], "m", "c");
        assert_eq!(
            vec_index_status(&conn, &sel).unwrap(),
            VecIndexStatus::Stale
        );
        rebuild_vec_index(&mut conn, &sel).unwrap();
        assert_eq!(
            vec_index_status(&conn, &sel).unwrap(),
            VecIndexStatus::Ready
        );
        assert_eq!(table_row_count(&conn, VEC_TABLE).unwrap(), 2);
    }

    #[test]
    fn rebuild_rejects_corrupt_stored_vector() {
        let mut conn = fixture_db();
        insert_chunk(&conn, "a", "x", &[1.0, f32::NAN], "m", "c");
        let sel = resolve_selection(&conn, None, None).unwrap();
        let err = rebuild_vec_index(&mut conn, &sel).unwrap_err();
        assert!(matches!(
            err,
            RetrieveError::NonFiniteStoredVector { .. }
        ));
        // The failed rebuild rolled back: no vec table left behind.
        assert!(!table_exists(&conn, VEC_TABLE).unwrap());
    }
}
