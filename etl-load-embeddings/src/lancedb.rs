//! LanceDB mirror hook for the loader (CHIMNEY 10/10 Wave E, E3).
//!
//! The load loop buffers every inserted row (and every dedup
//! replacement) in a [`LanceMirror`] and flushes it at each SQLite
//! batch commit — deletes first, then adds grouped by dims,
//! `optimize()` + version tag per touched table (the R5 §3 standing
//! rules, enforced by `etl-lancedb`).
//!
//! # Wiring (the whole hook is five call sites in `load.rs`)
//!
//! * `LanceMirror::open(cfg)` once per run, before planning.
//! * `record_insert` after each SQLite insert.
//! * `record_delete` after each dedup-replacement DELETE.
//! * `flush_batch(run_id, batch_index)` at the two batch-commit
//!   points — BEFORE the SQLite `do_commit`, so a mirror failure
//!   aborts the batch before SQLite commits it (the open
//!   transaction rolls back with the error return, exactly like
//!   every other mid-load error).
//!
//! # Disabled = no-op
//!
//! With no `lancedb_path` configured (`LoadConfig::lancedb_path`
//! `None` and `CHIMNEY_LANCEDB_PATH` unset), the mirror is disabled:
//! `open` succeeds, `record_*` buffer into the void, `flush_batch`
//! returns immediately, and the loader behaves exactly as if this
//! module did not exist (proven by the no-op test in `load.rs` and
//! by the whole loader suite running unconfigured).
//!
//! # Feature gate
//!
//! The mirror store lives behind the crate's `lancedb` feature
//! (default off — see `etl-lancedb/MEASUREMENT.md` for the
//! binary-size numbers behind the decision). A path configured on a
//! binary built WITHOUT the feature fails the load closed at
//! `open` — a configured mirror must never silently not happen.
//! The fix is in the error: rebuild with `--features lancedb`.
//!
//! # Env note for tests
//!
//! `resolve_defaults` fills `lancedb_path` from
//! `CHIMNEY_LANCEDB_PATH`. The loader suite assumes that variable is
//! unset in the ambient environment (a set var + a feature-off
//! binary fails every load test closed, by design — the operator
//! asked for a mirror the binary cannot provide). The env-fallback
//! behavior itself is tested in `tests/lancedb_env.rs`, a separate
//! test process, so no unit test mutates process env.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::config::{lookup_provider_by_model, LoadConfig, LoadError};

/// One flushed dims group, as printed to the loader's stdout (one
/// JSON line per touched table, next to the per-file progress
/// lines).
#[derive(Debug, Clone, Serialize)]
pub struct MirrorReceipt {
    pub table: String,
    pub version: u64,
    pub tag: String,
    pub rows_written: usize,
    pub rows_deleted: usize,
}

/// One buffered insert: the SQLite row identity + its vector.
///
/// `dead_code` is allowed: in a feature-off build the stub
/// `flush_dims_group` never reads these fields (the mirror is never
/// enabled there), and the grouping code only reads `dims`.
#[allow(dead_code)]
#[derive(Debug, Clone)]
struct PendingInsert {
    chunk_id: String,
    model: String,
    config: String,
    dims: usize,
    vector: Vec<f32>,
}

/// One buffered delete: the replaced SQLite row's identity. Dims
/// resolve at flush from the provider table (the replaced row's
/// model was dedup-ranked, so it is always a table model).
///
/// `dead_code` is allowed: same stub-build reason as
/// [`PendingInsert`] (only `model` is read when the feature is off).
#[allow(dead_code)]
#[derive(Debug, Clone)]
struct PendingDelete {
    chunk_id: String,
    model: String,
    config: String,
}

/// The per-run LanceDB mirror: buffers one SQLite batch, flushes it
/// at the batch commit. Disabled (no path configured) instances are
/// pure no-ops.
pub struct LanceMirror {
    #[cfg(feature = "lancedb")]
    store: Option<etl_lancedb::LanceStore>,
    pending_inserts: Vec<PendingInsert>,
    pending_deletes: Vec<PendingDelete>,
    enabled: bool,
    batches_flushed: u64,
    optimize_runs: u64,
    rows_mirrored: u64,
}

impl LanceMirror {
    fn empty(enabled: bool) -> Self {
        Self {
            #[cfg(feature = "lancedb")]
            store: None,
            pending_inserts: Vec::new(),
            pending_deletes: Vec::new(),
            enabled,
            batches_flushed: 0,
            optimize_runs: 0,
            rows_mirrored: 0,
        }
    }

    /// Open the mirror for this run. `Ok(disabled)` when no path is
    /// configured. Errors when a path IS configured but the binary
    /// lacks the `lancedb` feature, or when the store cannot be
    /// opened.
    #[cfg(feature = "lancedb")]
    pub fn open(cfg: &LoadConfig) -> Result<Self, LoadError> {
        match &cfg.lancedb_path {
            None => Ok(Self::empty(false)),
            Some(path) => {
                let store = etl_lancedb::LanceStore::open(path)
                    .map_err(|e| LoadError::LanceDb(e.to_string()))?;
                let mut mirror = Self::empty(true);
                mirror.store = Some(store);
                Ok(mirror)
            }
        }
    }

    /// Open the mirror for this run (feature-off build: disabled
    /// unless a path is configured, in which case fail closed).
    #[cfg(not(feature = "lancedb"))]
    pub fn open(cfg: &LoadConfig) -> Result<Self, LoadError> {
        if let Some(path) = &cfg.lancedb_path {
            return Err(LoadError::LanceDb(format!(
                "LanceDB mirror path {} is configured but this binary was built without the `lancedb` feature — rebuild with --features lancedb, or unset CHIMNEY_LANCEDB_PATH / lancedb_path to load SQLite-only",
                path.display()
            )));
        }
        Ok(Self::empty(false))
    }

    /// True when a store is configured and open.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Buffer one inserted row for the current batch. Infallible:
    /// validation happens at flush, against the store.
    pub fn record_insert(
        &mut self,
        chunk_id: &str,
        model: &str,
        config: &str,
        dims: usize,
        vector: &[f32],
    ) {
        self.pending_inserts.push(PendingInsert {
            chunk_id: chunk_id.to_string(),
            model: model.to_string(),
            config: config.to_string(),
            dims,
            vector: vector.to_vec(),
        });
    }

    /// Buffer one dedup-replaced row for the current batch.
    pub fn record_delete(&mut self, chunk_id: &str, model: &str, config: &str) {
        self.pending_deletes.push(PendingDelete {
            chunk_id: chunk_id.to_string(),
            model: model.to_string(),
            config: config.to_string(),
        });
    }

    /// Flush the current batch: deletes first, then adds grouped by
    /// dims, `optimize()` + version tag per touched table. No-op
    /// when disabled or when nothing is pending. Prints one JSON
    /// line per touched table. A flush failure aborts the load —
    /// the caller runs this BEFORE the SQLite commit.
    pub fn flush_batch(&mut self, run_id: &str, batch_index: u64) -> Result<(), LoadError> {
        if !self.enabled {
            return Ok(());
        }
        if self.pending_inserts.is_empty() && self.pending_deletes.is_empty() {
            return Ok(());
        }
        let inserts = std::mem::take(&mut self.pending_inserts);
        let deletes = std::mem::take(&mut self.pending_deletes);
        // Group by dims (BTreeMap: deterministic table order). A
        // delete's dims resolve from the provider table; an unknown
        // model fails closed (unreachable in practice — dedup
        // ranked the replaced row's model before the DELETE ran).
        let mut by_dims: BTreeMap<usize, (Vec<PendingInsert>, Vec<PendingDelete>)> =
            BTreeMap::new();
        for ins in inserts {
            by_dims.entry(ins.dims).or_default().0.push(ins);
        }
        for del in deletes {
            let dims = match lookup_provider_by_model(&del.model) {
                Some(entry) => entry.dims,
                None => {
                    return Err(LoadError::LanceDb(format!(
                        "cannot mirror the dedup replacement of chunk {}: model {} is not in the provider table, so its dims (and LanceDB table) are unknown",
                        del.chunk_id, del.model
                    )));
                }
            };
            by_dims.entry(dims).or_default().1.push(del);
        }
        let mut touched = false;
        for (dims, (group_inserts, group_deletes)) in &by_dims {
            if let Some(receipt) =
                self.flush_dims_group(run_id, batch_index, *dims, group_inserts, group_deletes)?
            {
                println!(
                    "{}",
                    serde_json::json!({ "lancedb": {
                        "batch": batch_index,
                        "table": receipt.table,
                        "version": receipt.version,
                        "tag": receipt.tag,
                        "rows_written": receipt.rows_written,
                        "rows_deleted": receipt.rows_deleted,
                    } })
                );
                self.optimize_runs += 1;
                self.rows_mirrored += receipt.rows_written as u64;
                touched = true;
            }
        }
        if touched {
            self.batches_flushed += 1;
        }
        Ok(())
    }

    /// Flush one dims group: deletes, then adds (or optimize+tag
    /// when deletes-only). Returns `None` when the group changed
    /// nothing (no inserts and no rows deleted).
    #[cfg(feature = "lancedb")]
    fn flush_dims_group(
        &self,
        run_id: &str,
        batch_index: u64,
        dims: usize,
        inserts: &[PendingInsert],
        deletes: &[PendingDelete],
    ) -> Result<Option<MirrorReceipt>, LoadError> {
        let store = match &self.store {
            Some(store) => store,
            // Unreachable when enabled (open() sets the store), but
            // typed, never a panic.
            None => return Ok(None),
        };
        let mut rows_deleted = 0usize;
        if !deletes.is_empty() {
            let keys: Vec<etl_lancedb::DeleteKey> = deletes
                .iter()
                .map(|d| etl_lancedb::DeleteKey {
                    chunk_id: d.chunk_id.clone(),
                    model: d.model.clone(),
                    config: d.config.clone(),
                })
                .collect();
            rows_deleted = store
                .delete_rows(dims, &keys)
                .map_err(|e| LoadError::LanceDb(e.to_string()))?
                as usize;
        }
        let tag = etl_lancedb::BatchTag {
            run_id: run_id.to_string(),
            batch_index,
            dims,
        };
        if !inserts.is_empty() {
            let rows: Vec<etl_lancedb::LanceRow> = inserts
                .iter()
                .map(|r| etl_lancedb::LanceRow {
                    chunk_id: r.chunk_id.clone(),
                    vector: r.vector.clone(),
                    model: r.model.clone(),
                    config: r.config.clone(),
                })
                .collect();
            let receipt = store
                .load_batch(&tag, &rows)
                .map_err(|e| LoadError::LanceDb(e.to_string()))?;
            Ok(receipt.map(|r| MirrorReceipt {
                table: r.table,
                version: r.version,
                tag: r.tag,
                rows_written: r.rows_written,
                rows_deleted,
            }))
        } else if rows_deleted > 0 {
            // Deletes-only flush: the table changed, so it still
            // gets its optimize + tag.
            let receipt = store
                .optimize_and_tag(&tag)
                .map_err(|e| LoadError::LanceDb(e.to_string()))?;
            Ok(receipt.map(|r| MirrorReceipt {
                table: r.table,
                version: r.version,
                tag: r.tag,
                rows_written: 0,
                rows_deleted,
            }))
        } else {
            Ok(None)
        }
    }

    /// Flush one dims group (feature-off build: never reached —
    /// `flush_batch` returns before grouping when disabled).
    #[cfg(not(feature = "lancedb"))]
    fn flush_dims_group(
        &self,
        _run_id: &str,
        _batch_index: u64,
        _dims: usize,
        _inserts: &[PendingInsert],
        _deletes: &[PendingDelete],
    ) -> Result<Option<MirrorReceipt>, LoadError> {
        Ok(None)
    }

    /// Batches flushed so far (test seam): flushes that touched at
    /// least one table.
    pub fn batches_flushed(&self) -> u64 {
        self.batches_flushed
    }

    /// Optimize passes run so far (test seam): one per touched
    /// table per flush.
    pub fn optimize_runs(&self) -> u64 {
        self.optimize_runs
    }

    /// Rows mirrored so far (test seam).
    pub fn rows_mirrored(&self) -> u64 {
        self.rows_mirrored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "etl_load_lance_{}_{}_{}",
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

    #[test]
    fn mirror_disabled_without_path_is_noop() {
        // No path configured (and the suite assumes
        // CHIMNEY_LANCEDB_PATH unset): open succeeds, disabled,
        // records + flushes are silent no-ops, counters stay zero.
        let cfg = LoadConfig::mixed();
        assert!(cfg.lancedb_path.is_none());
        let mut mirror = LanceMirror::open(&cfg).unwrap();
        assert!(!mirror.is_enabled());
        mirror.record_insert("c1", "mistral-embed", "mistral-embed/passage/float32", 1024, &[1.0; 4]);
        mirror.record_delete("c0", "mistral-embed", "mistral-embed/passage/float32");
        mirror.flush_batch("load-test", 0).unwrap();
        assert_eq!(mirror.batches_flushed(), 0);
        assert_eq!(mirror.optimize_runs(), 0);
        assert_eq!(mirror.rows_mirrored(), 0);
    }

    #[test]
    #[cfg(not(feature = "lancedb"))]
    fn mirror_with_path_but_no_feature_errors() {
        let dir = tmpdir("nofeature");
        let mut cfg = LoadConfig::mixed();
        cfg.lancedb_path = Some(dir.join("store"));
        let err = LanceMirror::open(&cfg).unwrap_err();
        let shown = err.to_string();
        assert!(shown.contains("without the `lancedb` feature"), "{shown}");
        assert!(shown.contains("Fix: "), "{shown}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg(feature = "lancedb")]
    fn mirror_with_path_round_trips() {
        let dir = tmpdir("roundtrip");
        let store_dir = dir.join("store");
        let mut cfg = LoadConfig::mixed();
        cfg.lancedb_path = Some(store_dir.clone());
        let mut mirror = LanceMirror::open(&cfg).unwrap();
        assert!(mirror.is_enabled());
        // Two mistral rows (real provider dims, 1024) + one
        // bge-small row (384): two dims groups, one flush.
        mirror.record_insert(
            "c1",
            "mistral-embed",
            "mistral-embed/passage/float32",
            1024,
            &vec![1.0; 1024],
        );
        mirror.record_insert(
            "c2",
            "mistral-embed",
            "mistral-embed/passage/float32",
            1024,
            &vec![2.0; 1024],
        );
        mirror.record_insert(
            "s1",
            "@cf/baai/bge-small-en-v1.5",
            "@cf/baai/bge-small-en-v1.5/passage/float32",
            384,
            &vec![3.0; 384],
        );
        mirror.flush_batch("load-mirror-test", 0).unwrap();
        assert_eq!(mirror.batches_flushed(), 1);
        assert_eq!(mirror.optimize_runs(), 2);
        assert_eq!(mirror.rows_mirrored(), 3);
        // An empty flush touches nothing.
        mirror.flush_batch("load-mirror-test", 1).unwrap();
        assert_eq!(mirror.batches_flushed(), 1);
        assert_eq!(mirror.optimize_runs(), 2);
        drop(mirror);
        // Verify through a fresh store handle: rows + tags land.
        let store = etl_lancedb::LanceStore::open(&store_dir).unwrap();
        assert_eq!(store.count_rows(1024).unwrap(), 2);
        assert_eq!(store.count_rows(384).unwrap(), 1);
        let tags = store.list_tags(1024).unwrap();
        assert_eq!(tags.len(), 1);
        assert_eq!(tags[0].0, "load-mirror-test-b0");
        let scanned = store.scan_all(1024).unwrap();
        assert_eq!(scanned.len(), 2);
        for row in &scanned {
            assert_eq!(row.run_id, "load-mirror-test");
            assert_eq!(row.batch_index, 0);
            assert_eq!(row.model, "mistral-embed");
            assert_eq!(row.dims, 1024);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg(feature = "lancedb")]
    fn mirror_delete_flushes_replacements() {
        let dir = tmpdir("delete");
        let store_dir = dir.join("store");
        let mut cfg = LoadConfig::mixed();
        cfg.lancedb_path = Some(store_dir.clone());
        let mut mirror = LanceMirror::open(&cfg).unwrap();
        mirror.record_insert(
            "c1",
            "mistral-embed",
            "mistral-embed/passage/float32",
            1024,
            &vec![1.0; 1024],
        );
        mirror.record_insert(
            "c2",
            "mistral-embed",
            "mistral-embed/passage/float32",
            1024,
            &vec![2.0; 1024],
        );
        mirror.flush_batch("load-del-test", 0).unwrap();
        // Deletes-only flush: c1 replaced, nothing inserted.
        mirror.record_delete("c1", "mistral-embed", "mistral-embed/passage/float32");
        mirror.flush_batch("load-del-test", 1).unwrap();
        assert_eq!(mirror.batches_flushed(), 2);
        assert_eq!(mirror.optimize_runs(), 2);
        drop(mirror);
        let store = etl_lancedb::LanceStore::open(&store_dir).unwrap();
        assert_eq!(store.count_rows(1024).unwrap(), 1);
        let scanned = store.scan_all(1024).unwrap();
        assert_eq!(scanned[0].chunk_id, "c2");
        assert_eq!(store.list_tags(1024).unwrap().len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
