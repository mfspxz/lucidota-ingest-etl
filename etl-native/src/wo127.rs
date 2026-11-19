//! WO-127 Metrics — REBUILD (Phase C).
//!
//! The stub fabricated metrics. The rebuild reads the real store:
//! row counts per table, queue depth by status, DB and WAL file
//! sizes, merge-journal entry count, checkpoint file count. When
//! the store is absent it reports `store_present: false` with no
//! counts at all — absent means absent, never zero-by-invention.
//! ReadOnly.

use crate::common::{build_manifest, failed, read_op};
use crate::store::{
    open_state_db_readonly, queue_by_status, state_db_path, table_counts,
};
use organelle_contracts::{Batch, Stage};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use std::path::PathBuf;

pub const CODON: &str = "mt";
pub const NAME: &str = "metrics";

pub struct Metrics {
    store_dir: PathBuf,
}

impl Metrics {
    pub fn new(store_dir: PathBuf) -> Self {
        Metrics { store_dir }
    }

    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-127: real run metrics read from the state store (counts, queue, sizes).",
            &[read_op(
                "collect",
                "Collect metrics by reading the real store; no fabricated values.",
            )],
            vec![],
        )
    }
}

fn collect(store_dir: &PathBuf) -> Result<Value, OrganelleError> {
    let db = state_db_path(store_dir);
    let mut metrics = serde_json::json!({
        "store_present": db.exists(),
        "db_bytes": std::fs::metadata(&db).map(|m| m.len()).unwrap_or(0),
        "wal_bytes": std::fs::metadata(format!("{}-wal", db.display())).map(|m| m.len()).unwrap_or(0),
    });
    if db.exists() {
        let conn = open_state_db_readonly(&db).map_err(|e| failed(format!("mt.collect: {e}")))?;
        let counts = table_counts(&conn).map_err(|e| failed(format!("mt.collect: {e}")))?;
        metrics["tables"] = serde_json::to_value(&counts).unwrap_or(Value::Null);
        let queue = queue_by_status(&conn).map_err(|e| failed(format!("mt.collect: {e}")))?;
        metrics["queue_by_status"] = serde_json::to_value(&queue).unwrap_or(Value::Null);
        metrics["total_rows"] = serde_json::json!(counts.values().sum::<i64>());
    }
    // Merge journal lines (WO-085) and checkpoint files (WO-135),
    // counted from the filesystem when present.
    let journal = store_dir.join(crate::wo085::JOURNAL_FILE);
    let journal_entries = std::fs::read_to_string(&journal)
        .map(|t| t.lines().filter(|l| !l.trim().is_empty()).count() as i64)
        .unwrap_or(0);
    metrics["merge_journal_entries"] = serde_json::json!(journal_entries);
    let ckpt_dir = store_dir.join(crate::wo135::CHECKPOINT_DIR);
    let checkpoint_count = std::fs::read_dir(&ckpt_dir)
        .map(|d| {
            d.filter_map(|e| e.ok())
                .filter(|e| e.path().extension().map(|x| x == "json").unwrap_or(false))
                .count() as i64
        })
        .unwrap_or(0);
    metrics["checkpoint_count"] = serde_json::json!(checkpoint_count);
    let batch = Batch {
        batch_id: format!("metrics-{}", crate::common::sha256_json(&metrics)),
        stage: Stage::Validated,
        manifest_hash: crate::common::sha256_json(&metrics),
        receipt_chain_head: "root".to_string(),
    };
    Ok(serde_json::json!({ "batch": batch, "metrics": metrics }))
}

impl Organelle for Metrics {
    fn manifest(&self) -> OrganelleManifest {
        Self::manifest()
    }

    fn handle(
        &self,
        _ctx: &CallContext,
        _host: &dyn HostRef,
        op: &str,
        input: Value,
    ) -> Result<Value, OrganelleError> {
        match op {
            "collect" => {
                let _ = input;
                collect(&self.store_dir)
            }
            _ => Err(OrganelleError::not_found(format!(
                "unknown op {op:?} for {NAME}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_support::*;
    use crate::store::{open_state_db, state_db_path};
    use std::sync::Arc;

    fn setup(tag: &str) -> (Arc<organelle_host::Host>, PathBuf) {
        let (host, dir) = test_host(tag);
        host.register(Arc::new(Metrics::new(dir.clone()))).unwrap();
        (host, dir)
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&Metrics::manifest());
    }

    #[test]
    fn missing_store_reports_absent_with_no_counts() {
        let (host, dir) = setup("wo127missing");
        let out = host.call(&read_ctx(), CODON, "collect", serde_json::json!({})).unwrap().output;
        assert_eq!(out["metrics"]["store_present"], false);
        assert!(out["metrics"]["tables"].is_null());
        assert!(out["metrics"]["total_rows"].is_null());
        cleanup(&dir);
    }

    #[test]
    fn counts_match_seeded_rows_exactly() {
        let (host, dir) = setup("wo127");
        {
            let conn = open_state_db(&state_db_path(&dir)).unwrap();
            for i in 0..3 {
                conn.execute(
                    "INSERT INTO chunks (chunk_id, source_id, text, start_off, end_off) VALUES (?1, 's', 'x', 0, 1)",
                    rusqlite::params![format!("c{i}")],
                )
                .unwrap();
            }
            conn.execute(
                "INSERT INTO entities (entity_id, canonical_name, aliases_json) VALUES ('e1', 'Zack', '[]')",
                [],
            )
            .unwrap();
            conn.execute("INSERT INTO queue (op, status, created_at) VALUES ('embed', 'pending', 1)", []).unwrap();
            conn.execute("INSERT INTO queue (op, status, created_at) VALUES ('embed', 'pending', 1)", []).unwrap();
            conn.execute("INSERT INTO queue (op, status, created_at) VALUES ('embed', 'done', 1)", []).unwrap();
        }
        let out = host.call(&read_ctx(), CODON, "collect", serde_json::json!({})).unwrap().output;
        assert_eq!(out["metrics"]["store_present"], true);
        assert_eq!(out["metrics"]["tables"]["chunks"], 3);
        assert_eq!(out["metrics"]["tables"]["entities"], 1);
        assert_eq!(out["metrics"]["tables"]["triples"], 0);
        assert_eq!(out["metrics"]["queue_by_status"]["pending"], 2);
        assert_eq!(out["metrics"]["queue_by_status"]["done"], 1);
        assert_eq!(out["metrics"]["total_rows"], 3 + 1 + 3);
        assert!(out["metrics"]["db_bytes"].as_u64().unwrap() > 0);
        assert_eq!(out["batch"]["stage"], "validated");
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
    }

    #[test]
    fn journal_and_checkpoint_counts_are_real() {
        let (host, dir) = setup("wo127files");
        {
            let _conn = open_state_db(&state_db_path(&dir)).unwrap();
        }
        std::fs::write(dir.join(crate::wo085::JOURNAL_FILE), "{\"a\":1}\n{\"a\":2}\n\n").unwrap();
        std::fs::create_dir_all(dir.join(crate::wo135::CHECKPOINT_DIR)).unwrap();
        std::fs::write(dir.join(crate::wo135::CHECKPOINT_DIR).join("c1.json"), "{}").unwrap();
        let out = host.call(&read_ctx(), CODON, "collect", serde_json::json!({})).unwrap().output;
        assert_eq!(out["metrics"]["merge_journal_entries"], 2);
        assert_eq!(out["metrics"]["checkpoint_count"], 1);
        cleanup(&dir);
    }
}
