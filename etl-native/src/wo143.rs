//! WO-143 RestoreCommand — REBUILD (Phase C).
//!
//! The stub returned the batch untouched. The rebuild performs a
//! real restore: the backup is opened read-only and must pass
//! `PRAGMA integrity_check` (plus an optional expected-SHA-256
//! check) before anything is written; the restore itself uses the
//! rusqlite online backup API (`sqlite3_backup_step` to
//! completion) into a host-approved target file under the run dir;
//! the restored DB is then integrity-checked again and its tables
//! counted. A corrupt backup fails before the target is touched.
//! `verify_backup` runs the read-only checks without writing.

use crate::common::{
    as_object, build_manifest, check_file_name, failed, read_op, sha256_hex, write_op,
    CAP_ETL_WRITE,
};
// Least privilege (CHIMNEY 10/10 D7): the backup inspect + restore
// mechanics live in the store (`inspect_db_at`,
// `restore_db_from_backup`) — this unit holds no DB handle. The
// capability check, path approval, sha check, and the
// verify-before-write ordering stay here: they are the unit's logic.
use crate::store::{inspect_db_at, restore_db_from_backup};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use std::path::{Path, PathBuf};

pub const CODON: &str = "rs";
pub const NAME: &str = "restore-command";

pub struct RestoreCommand {
    store_dir: PathBuf,
}

impl RestoreCommand {
    pub fn new(store_dir: PathBuf) -> Self {
        RestoreCommand { store_dir }
    }

    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-143: real restore over the rusqlite backup API, with integrity verification before and after.",
            &[
                write_op("restore", "Restore a verified backup into a live DB file."),
                read_op("verify_backup", "Integrity-check a backup without writing."),
            ],
            vec![],
        )
    }
}

fn verify_backup(input: &Value) -> Result<Value, OrganelleError> {
    let obj = as_object(input, "rs.verify_backup")?;
    let backup_path = obj
        .get("backup_path")
        .and_then(|v| v.as_str())
        .ok_or_else(|| failed("rs.verify_backup: missing or non-string field \"backup_path\""))?;
    let expected = obj.get("expected_sha256").and_then(|v| v.as_str());
    let bytes = std::fs::read(backup_path)
        .map_err(|e| failed(format!("rs.verify_backup: read {backup_path}: {e}")))?;
    let sha256 = sha256_hex(&bytes);
    if let Some(want) = expected {
        if want != sha256 {
            return Ok(serde_json::json!({
                "valid": false,
                "sha256": sha256,
                "expected_sha256": want,
                "integrity": ["sha256 mismatch"],
                "tables": [],
            }));
        }
    }
    let insp = inspect_db_at(Path::new(backup_path))
        .map_err(|e| failed(format!("rs.verify_backup: {e}")))?;
    Ok(serde_json::json!({
        "valid": insp.integrity_ok,
        "sha256": sha256,
        "integrity": insp.messages,
        "tables": insp.tables,
    }))
}

fn restore(
    ctx: &CallContext,
    host: &dyn HostRef,
    store_dir: &PathBuf,
    input: &Value,
) -> Result<Value, OrganelleError> {
    if !ctx.has(CAP_ETL_WRITE) {
        return Err(crate::common::denied(format!(
            "caller {} lacks capability {CAP_ETL_WRITE:?} for op \"restore\"",
            ctx.caller
        )));
    }
    let obj = as_object(input, "rs.restore")?;
    let backup_path = obj
        .get("backup_path")
        .and_then(|v| v.as_str())
        .ok_or_else(|| failed("rs.restore: missing or non-string field \"backup_path\""))?;
    let target_name = obj
        .get("target")
        .and_then(|v| v.as_str())
        .ok_or_else(|| failed("rs.restore: missing or non-string field \"target\""))?;
    check_file_name(target_name, "rs.restore: target")?;
    // Verify the backup BEFORE touching the target.
    let check = verify_backup(&serde_json::json!({"backup_path": backup_path}))?;
    if check["valid"] != true {
        return Err(failed(format!(
            "rs.restore: backup failed verification: {}",
            check["integrity"]
        )));
    }
    let target = store_dir.join(target_name);
    let approved = host.approve_write_path(target.to_str().unwrap_or_default())?;
    if let Some(parent) = approved.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| failed(format!("rs.restore: create store dir: {e}")))?;
    }
    // Least privilege (D7): the backup-API copy + post-restore
    // inspect + counts run in the store — this unit never holds a DB
    // handle. The backup was already verified above (before the
    // target was touched); the restored DB's integrity verdict is
    // checked here, in the unit.
    let report = restore_db_from_backup(Path::new(backup_path), &approved)
        .map_err(|e| failed(format!("rs.restore: {e}")))?;
    if !report.integrity_ok {
        return Err(failed(format!(
            "rs.restore: restored DB failed integrity_check: {:?}",
            report.integrity
        )));
    }
    Ok(serde_json::json!({
        "restored": approved.to_string_lossy(),
        "integrity": report.integrity,
        "tables": report.tables,
        "row_counts": report.row_counts,
    }))
}

impl Organelle for RestoreCommand {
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
            "restore" => restore(ctx, host, &self.store_dir, &input),
            "verify_backup" => verify_backup(&input),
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
    use rusqlite::Connection;
    use std::sync::Arc;

    fn setup(tag: &str) -> (Arc<organelle_host::Host>, PathBuf) {
        let (host, dir) = test_host(tag);
        host.register(Arc::new(RestoreCommand::new(dir.clone()))).unwrap();
        (host, dir)
    }

    /// Build a small backup DB with known rows, outside the store dir.
    fn make_backup(dir: &PathBuf, name: &str) -> PathBuf {
        let path = dir.join(name);
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT);
             INSERT INTO t (v) VALUES ('one'), ('two'), ('three');",
        )
        .unwrap();
        drop(conn);
        path
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&RestoreCommand::manifest());
    }

    #[test]
    fn verify_then_restore_roundtrip() {
        let (host, dir) = setup("wo143");
        let backup = make_backup(&dir, "backup.db");
        let v = host
            .call(&read_ctx(), CODON, "verify_backup", serde_json::json!({"backup_path": backup.to_string_lossy()}))
            .expect("verify")
            .output;
        assert_eq!(v["valid"], true);
        assert_eq!(v["integrity"], serde_json::json!(["ok"]));
        assert_eq!(v["tables"], serde_json::json!(["t"]));
        let out = host
            .call(
                &flow_ctx(),
                CODON,
                "restore",
                serde_json::json!({"backup_path": backup.to_string_lossy(), "target": "live.db"}),
            )
            .expect("restore")
            .output;
        assert_eq!(out["row_counts"]["t"], 3);
        // The restored file is a live, queryable DB with the same rows.
        let conn = Connection::open(dir.join("live.db")).unwrap();
        let n: i64 = conn.query_row("SELECT COUNT(*) FROM t", [], |r| r.get(0)).unwrap();
        assert_eq!(n, 3);
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
    }

    #[test]
    fn corrupt_backup_fails_verify_and_restore() {
        let (host, dir) = setup("wo143corrupt");
        let bad = dir.join("bad.db");
        std::fs::write(&bad, b"this is not a sqlite database at all, just bytes").unwrap();
        let v = host
            .call(&read_ctx(), CODON, "verify_backup", serde_json::json!({"backup_path": bad.to_string_lossy()}))
            .expect("verify runs")
            .output;
        assert_eq!(v["valid"], false);
        let r = host.call(
            &flow_ctx(),
            CODON,
            "restore",
            serde_json::json!({"backup_path": bad.to_string_lossy(), "target": "live.db"}),
        );
        assert!(r.is_err());
        assert!(!dir.join("live.db").exists(), "failed restore must not create a target");
        cleanup(&dir);
    }

    #[test]
    fn sha256_mismatch_fails_verify() {
        let (host, dir) = setup("wo143sha");
        let backup = make_backup(&dir, "backup.db");
        let v = host
            .call(
                &read_ctx(),
                CODON,
                "verify_backup",
                serde_json::json!({"backup_path": backup.to_string_lossy(), "expected_sha256": "00".repeat(32)}),
            )
            .expect("verify runs")
            .output;
        assert_eq!(v["valid"], false);
        cleanup(&dir);
    }

    #[test]
    fn restore_denied_without_capability_and_traversal_rejected() {
        let (host, dir) = setup("wo143deny");
        let backup = make_backup(&dir, "backup.db");
        let denied = host.call(
            &read_ctx(),
            CODON,
            "restore",
            serde_json::json!({"backup_path": backup.to_string_lossy(), "target": "live.db"}),
        );
        assert!(denied.is_err(), "restore without etl.write must deny");
        let traversal = host.call(
            &flow_ctx(),
            CODON,
            "restore",
            serde_json::json!({"backup_path": backup.to_string_lossy(), "target": "../escape.db"}),
        );
        assert!(traversal.is_err());
        cleanup(&dir);
    }
}
