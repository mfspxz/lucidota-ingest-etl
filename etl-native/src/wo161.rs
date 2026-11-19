//! WO-161 PipelineStatusCommand — REBUILD (Phase C).
//!
//! The stub returned a fabricated status batch. The rebuild reads
//! the live store: table counts, queue depth by status, WAL/journal
//! state, the latest real batch row, merge-journal entries, and
//! checkpoint files. When the store is absent it reports
//! `store_present: false` and no latest batch — never a fabricated
//! status. ReadOnly.

use crate::common::{build_manifest, failed, read_op};
use crate::store::{pipeline_status_at, state_db_path};
use organelle_contracts::{Batch, Stage};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use std::path::PathBuf;

pub const CODON: &str = "ps";
pub const NAME: &str = "pipeline-status-command";

pub struct PipelineStatusCommand {
    store_dir: PathBuf,
}

impl PipelineStatusCommand {
    pub fn new(store_dir: PathBuf) -> Self {
        PipelineStatusCommand { store_dir }
    }

    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-161: live pipeline status read from the real store (counts, queues, WAL, latest batch).",
            &[read_op(
                "status",
                "Read live status from the state store; no fabricated values.",
            )],
            vec![],
        )
    }
}

fn status(store_dir: &PathBuf) -> Result<Value, OrganelleError> {
    let db = state_db_path(store_dir);
    let mut st = serde_json::json!({
        "store_present": db.exists(),
        "db_bytes": std::fs::metadata(&db).map(|m| m.len()).unwrap_or(0),
        "wal_bytes": std::fs::metadata(format!("{}-wal", db.display())).map(|m| m.len()).unwrap_or(0),
        "latest_batch": Value::Null,
    });
    if db.exists() {
        // Least privilege (D7): one narrow store call reads counts +
        // queue + journal mode + latest batch in a single open —
        // this unit never holds a DB handle. The stage-string →
        // `Stage` mapping below is the unit's logic, not the store's.
        let ps = pipeline_status_at(&db).map_err(|e| failed(format!("ps.status: {e}")))?;
        st["tables"] = serde_json::to_value(&ps.counts).unwrap_or(Value::Null);
        st["queue_by_status"] = serde_json::to_value(&ps.queue).unwrap_or(Value::Null);
        st["journal_mode"] = serde_json::json!(ps.journal_mode);
        // Latest batch row by insertion order.
        let latest: Option<Batch> = ps.latest_batch.map(|b| {
            let stage = match b.stage.as_str() {
                "staged" => Stage::Staged,
                "validated" => Stage::Validated,
                "published" => Stage::Published,
                "quarantined" => Stage::Quarantined,
                _ => Stage::Staged,
            };
            Batch {
                batch_id: b.batch_id,
                stage,
                manifest_hash: b.manifest_hash,
                receipt_chain_head: b.receipt_chain_head,
            }
        });
        st["latest_batch"] = match latest {
            Some(b) => serde_json::to_value(b).unwrap_or(Value::Null),
            None => Value::Null,
        };
    }
    let journal = store_dir.join(crate::wo085::JOURNAL_FILE);
    let journal_entries = std::fs::read_to_string(&journal)
        .map(|t| t.lines().filter(|l| !l.trim().is_empty()).count() as i64)
        .unwrap_or(0);
    st["merge_journal_entries"] = serde_json::json!(journal_entries);
    let ckpt_dir = store_dir.join(crate::wo135::CHECKPOINT_DIR);
    let checkpoint_count = std::fs::read_dir(&ckpt_dir)
        .map(|d| {
            d.filter_map(|e| e.ok())
                .filter(|e| e.path().extension().map(|x| x == "json").unwrap_or(false))
                .count() as i64
        })
        .unwrap_or(0);
    st["checkpoint_count"] = serde_json::json!(checkpoint_count);
    Ok(serde_json::json!({ "status": st }))
}

impl Organelle for PipelineStatusCommand {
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
            "status" => {
                let _ = input;
                status(&self.store_dir)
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
        host.register(Arc::new(PipelineStatusCommand::new(dir.clone())))
            .unwrap();
        (host, dir)
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&PipelineStatusCommand::manifest());
    }

    #[test]
    fn missing_store_reports_absent_not_fabricated() {
        let (host, dir) = setup("wo161missing");
        let out = host.call(&read_ctx(), CODON, "status", serde_json::json!({})).unwrap().output;
        assert_eq!(out["status"]["store_present"], false);
        assert!(out["status"]["latest_batch"].is_null());
        assert!(out["status"]["tables"].is_null());
        cleanup(&dir);
    }

    #[test]
    fn status_reads_live_counts_and_latest_batch() {
        let (host, dir) = setup("wo161");
        {
            let conn = open_state_db(&state_db_path(&dir)).unwrap();
            conn.execute(
                "INSERT INTO chunks (chunk_id, source_id, text, start_off, end_off) VALUES ('c1', 's', 'x', 0, 1)",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO batches (batch_id, stage, manifest_hash, receipt_chain_head) VALUES ('b-old', 'staged', 'h1', 'r1')",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO batches (batch_id, stage, manifest_hash, receipt_chain_head) VALUES ('b-new', 'validated', 'h2', 'r2')",
                [],
            )
            .unwrap();
            conn.execute("INSERT INTO queue (op, status, created_at) VALUES ('embed', 'pending', 1)", []).unwrap();
        }
        let out = host.call(&read_ctx(), CODON, "status", serde_json::json!({})).unwrap().output;
        assert_eq!(out["status"]["store_present"], true);
        assert_eq!(out["status"]["tables"]["chunks"], 1);
        assert_eq!(out["status"]["tables"]["batches"], 2);
        assert_eq!(out["status"]["queue_by_status"]["pending"], 1);
        assert_eq!(out["status"]["journal_mode"], "wal");
        assert_eq!(out["status"]["latest_batch"]["batch_id"], "b-new");
        assert_eq!(out["status"]["latest_batch"]["stage"], "validated");
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
    }
}
