//! WO-125 WalManagement — REBUILD (Phase C).
//!
//! The stub passed the batch through. The rebuild enforces a real
//! WAL policy over the real state DB: `status` reads the live
//! journal mode, page counts, freelist, and WAL file size;
//! `checkpoint` runs a real `PRAGMA wal_checkpoint(TRUNCATE)` when
//! the WAL exceeds its bound (or unconditionally when no bound is
//! given) and reports the real checkpoint counters SQLite returns.
//! Every number comes from the database or the filesystem.

use crate::common::{
    as_object, build_manifest, failed, read_op, write_op, CAP_ETL_WRITE,
};
use crate::store::{open_state_db_readonly, state_db_path};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use std::path::PathBuf;

pub const CODON: &str = "wm";
pub const NAME: &str = "wal-management";

pub struct WalManagement {
    store_dir: PathBuf,
}

impl WalManagement {
    pub fn new(store_dir: PathBuf) -> Self {
        WalManagement { store_dir }
    }

    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-125: real SQLite WAL policy — live status plus bound-enforced checkpointing.",
            &[
                read_op("status", "Read live WAL/journal state from the state DB."),
                write_op("checkpoint", "Checkpoint the WAL when it exceeds its size bound."),
            ],
            vec![],
        )
    }
}

fn wal_path(db: &PathBuf) -> PathBuf {
    let mut s = db.as_os_str().to_owned();
    s.push("-wal");
    PathBuf::from(s)
}

fn file_bytes(p: &PathBuf) -> u64 {
    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

fn status(store_dir: &PathBuf) -> Result<Value, OrganelleError> {
    let db = state_db_path(store_dir);
    if !db.exists() {
        return Ok(serde_json::json!({
            "store_present": false,
            "journal_mode": null,
            "page_count": null,
            "page_size": null,
            "freelist_count": null,
            "db_bytes": 0,
            "wal_bytes": 0,
        }));
    }
    let conn = open_state_db_readonly(&db).map_err(|e| failed(format!("wm.status: {e}")))?;
    let journal_mode: String = conn
        .query_row("PRAGMA journal_mode", [], |r| r.get(0))
        .map_err(|e| failed(format!("wm.status: journal_mode: {e}")))?;
    let page_count: i64 = conn
        .query_row("PRAGMA page_count", [], |r| r.get(0))
        .map_err(|e| failed(format!("wm.status: page_count: {e}")))?;
    let page_size: i64 = conn
        .query_row("PRAGMA page_size", [], |r| r.get(0))
        .map_err(|e| failed(format!("wm.status: page_size: {e}")))?;
    let freelist_count: i64 = conn
        .query_row("PRAGMA freelist_count", [], |r| r.get(0))
        .map_err(|e| failed(format!("wm.status: freelist_count: {e}")))?;
    Ok(serde_json::json!({
        "store_present": true,
        "journal_mode": journal_mode,
        "page_count": page_count,
        "page_size": page_size,
        "freelist_count": freelist_count,
        "db_bytes": file_bytes(&db),
        "wal_bytes": file_bytes(&wal_path(&db)),
    }))
}

fn checkpoint(
    ctx: &CallContext,
    host: &dyn HostRef,
    store_dir: &PathBuf,
    input: &Value,
) -> Result<Value, OrganelleError> {
    if !ctx.has(CAP_ETL_WRITE) {
        return Err(crate::common::denied(format!(
            "caller {} lacks capability {CAP_ETL_WRITE:?} for op \"checkpoint\"",
            ctx.caller
        )));
    }
    let obj = as_object(input, "wm.checkpoint")?;
    let max_wal_bytes = crate::common::opt_usize(obj, "max_wal_bytes").map(|n| n as u64);
    let db = state_db_path(store_dir);
    if !db.exists() {
        return Err(failed("wm.checkpoint: state db does not exist"));
    }
    let wal_before = file_bytes(&wal_path(&db));
    if let Some(max) = max_wal_bytes {
        if wal_before <= max {
            return Ok(serde_json::json!({
                "action": "skipped_under_bound",
                "wal_bytes_before": wal_before,
                "wal_bytes_after": wal_before,
                "max_wal_bytes": max,
                "busy": null,
                "log_frames": null,
                "checkpointed_frames": null,
            }));
        }
    }
    let approved = host.approve_write_path(db.to_str().unwrap_or_default())?;
    let conn = rusqlite::Connection::open(&approved)
        .map_err(|e| failed(format!("wm.checkpoint: open: {e}")))?;
    // Two passes: PASSIVE checkpoints frames and reports the real
    // counts (log frames present / frames checkpointed); TRUNCATE
    // then resets the WAL file to zero bytes. A single TRUNCATE
    // would report post-operation state (0/0) — true but useless —
    // so the counters below come from the PASSIVE pass.
    // wal_checkpoint returns (busy, log_frames, checkpointed).
    let (busy, log_frames, checkpointed): (i64, i64, i64) = conn
        .query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .map_err(|e| failed(format!("wm.checkpoint: wal_checkpoint PASSIVE: {e}")))?;
    let _: (i64, i64, i64) = conn
        .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .map_err(|e| failed(format!("wm.checkpoint: wal_checkpoint TRUNCATE: {e}")))?;
    drop(conn);
    let wal_after = file_bytes(&wal_path(&db));
    Ok(serde_json::json!({
        "action": "checkpointed",
        "wal_bytes_before": wal_before,
        "wal_bytes_after": wal_after,
        "max_wal_bytes": max_wal_bytes,
        "busy": busy,
        "log_frames": log_frames,
        "checkpointed_frames": checkpointed,
    }))
}

impl Organelle for WalManagement {
    fn manifest(&self) -> OrganelleManifest {
        Self::manifest()
    }

    fn handle(
        &self,
        ctx: &CallContext,
        host: &dyn HostRef,
        op: &str,
        input: Value,
    ) -> Result<Value, OrganelleError> {
        match op {
            "status" => status(&self.store_dir),
            "checkpoint" => checkpoint(ctx, host, &self.store_dir, &input),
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
        host.register(Arc::new(WalManagement::new(dir.clone()))).unwrap();
        (host, dir)
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&WalManagement::manifest());
    }

    #[test]
    fn status_on_missing_store_reports_absent() {
        let (host, dir) = setup("wo125missing");
        let out = host.call(&read_ctx(), CODON, "status", serde_json::json!({})).unwrap().output;
        assert_eq!(out["store_present"], false);
        assert_eq!(out["wal_bytes"], 0);
        cleanup(&dir);
    }

    #[test]
    fn status_reads_real_wal_mode_and_counts() {
        let (host, dir) = setup("wo125status");
        {
            let conn = open_state_db(&state_db_path(&dir)).unwrap();
            conn.execute("INSERT INTO kv (key, value) VALUES ('a', '1')", []).unwrap();
        }
        let out = host.call(&read_ctx(), CODON, "status", serde_json::json!({})).unwrap().output;
        assert_eq!(out["store_present"], true);
        assert_eq!(out["journal_mode"], "wal");
        assert!(out["page_count"].as_i64().unwrap() > 0);
        assert!(out["page_size"].as_i64().unwrap() > 0);
        assert!(out["db_bytes"].as_u64().unwrap() > 0);
        cleanup(&dir);
    }

    #[test]
    fn checkpoint_truncates_live_wal() {
        let (host, dir) = setup("wo125ckpt");
        // Hold a connection open with un-checkpointed writes so the
        // -wal file exists with content while we observe it.
        let conn = open_state_db(&state_db_path(&dir)).unwrap();
        for i in 0..200 {
            conn.execute(
                "INSERT INTO kv (key, value) VALUES (?1, ?2)",
                rusqlite::params![format!("k{i}"), "x".repeat(200)],
            )
            .unwrap();
        }
        let before = host.call(&read_ctx(), CODON, "status", serde_json::json!({})).unwrap().output;
        assert!(
            before["wal_bytes"].as_u64().unwrap() > 0,
            "wal must hold frames before checkpoint: {before}"
        );
        let out = host
            .call(&flow_ctx(), CODON, "checkpoint", serde_json::json!({}))
            .expect("checkpoint")
            .output;
        assert_eq!(out["action"], "checkpointed");
        assert!(out["checkpointed_frames"].as_i64().unwrap() > 0);
        assert_eq!(out["wal_bytes_after"], 0);
        drop(conn);
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
    }

    #[test]
    fn checkpoint_skips_when_under_bound() {
        let (host, dir) = setup("wo125bound");
        {
            let conn = open_state_db(&state_db_path(&dir)).unwrap();
            conn.execute("INSERT INTO kv (key, value) VALUES ('a', '1')", []).unwrap();
        }
        let out = host
            .call(
                &flow_ctx(),
                CODON,
                "checkpoint",
                serde_json::json!({"max_wal_bytes": 1_000_000_000usize}),
            )
            .expect("checkpoint")
            .output;
        assert_eq!(out["action"], "skipped_under_bound");
        cleanup(&dir);
    }

    #[test]
    fn checkpoint_denied_without_capability() {
        let (host, dir) = setup("wo125deny");
        {
            let _conn = open_state_db(&state_db_path(&dir)).unwrap();
        }
        let denied = host.call(&read_ctx(), CODON, "checkpoint", serde_json::json!({}));
        assert!(denied.is_err(), "checkpoint without etl.write must deny");
        assert!(host.call(&read_ctx(), CODON, "status", serde_json::json!({})).is_ok());
        cleanup(&dir);
    }
}
