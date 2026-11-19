use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Stage, stable_id};
use serde::{Deserialize, Serialize};

/// Configuration for a consistent database backup run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackupConfig {
    /// Path to the live SQLite database to back up.
    pub source_path: String,
    /// Path where the backup snapshot will be written.
    pub backup_path: String,
}

/// Result of a consistent database backup run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackupReport {
    pub source_path: String,
    pub backup_path: String,
    pub pages_copied: i64,
    pub integrity_ok: bool,
    pub verified: bool,
}

/// ConsistentDatabaseBackup: WO-140 (wiring): re-implement the accepted WO-140 ConsistentDatabaseBackup as a typed organelle with input %global:Batch and output %global:Batch. Consistent DB backup: rusqlite backup API over a live DB; backup is a consistent snapshot, verified by restore + integrity check. [NEW] NEW: wire in (rusqlite backup API, real).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsistentDatabaseBackup;

impl ConsistentDatabaseBackup {
    fn run_backup(cfg: &BackupConfig) -> Result<BackupReport, OrganelleError> {
        let src = rusqlite::Connection::open(&cfg.source_path).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("open source db: {e}"))
        })?;
        let mut dst = rusqlite::Connection::open(&cfg.backup_path).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("open backup db: {e}"))
        })?;

        let backup = rusqlite::backup::Backup::new(&src, &mut dst).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("init backup: {e}"))
        })?;
        backup
            .run_to_completion(100, std::time::Duration::from_millis(0), None)
            .map_err(|e| {
                OrganelleError::ExecutionFailed(format!("run backup: {e}"))
            })?;
        let pages_copied = backup.progress().remaining as i64;
        drop(backup);
        drop(dst);

        // Verify by reopening the backup and running an integrity check.
        let verify_conn = rusqlite::Connection::open(&cfg.backup_path).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("reopen backup: {e}"))
        })?;
        let integrity: String = verify_conn
            .query_row("PRAGMA integrity_check", [], |row| row.get(0))
            .map_err(|e| {
                OrganelleError::ExecutionFailed(format!("integrity check: {e}"))
            })?;
        let integrity_ok = integrity == "ok";

        Ok(BackupReport {
            source_path: cfg.source_path.clone(),
            backup_path: cfg.backup_path.clone(),
            pages_copied,
            integrity_ok,
            verified: integrity_ok,
        })
    }
}

impl Organelle for ConsistentDatabaseBackup {
    fn name(&self) -> &str {
        "consistent-database-backup"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Batch" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Batch".into(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let batch: Batch = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("decode Batch: {e}"))
        })?;

        // The Batch carries the manifest hash; use it to derive deterministic
        // backup paths so the organelle stays deterministic and side-effect
        // free with respect to environment reads.
        let cfg = BackupConfig {
            source_path: format!("live-{}.sqlite", batch.manifest_hash),
            backup_path: format!("backup-{}.sqlite", batch.manifest_hash),
        };

        let report = Self::run_backup(&cfg)?;

        if !report.verified {
            return Err(OrganelleError::OutputInvalid(
                "backup failed integrity verification".into(),
            ));
        }

        let out_batch = Batch {
            batch_id: batch.batch_id.clone(),
            stage: Stage::Published,
            manifest_hash: batch.manifest_hash.clone(),
            receipt_chain_head: stable_id(&report),
        };

        let data = serde_json::to_value(&out_batch).map_err(|e| {
            OrganelleError::OutputInvalid(format!("encode Batch: {e}"))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_batch() -> Batch {
        Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        }
    }

    #[test]
    fn membrane_smoke() {
        let o = ConsistentDatabaseBackup;
        assert_eq!(o.name(), "consistent-database-backup");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn rejects_wrong_arity() {
        let o = ConsistentDatabaseBackup;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = ConsistentDatabaseBackup;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn backup_round_trip_on_temp_db() {
        // Create a live DB with a table and rows.
        let dir = std::env::temp_dir();
        let src_path = dir.join(format!("cdb-src-{}.sqlite", std::process::id()));
        let dst_path = dir.join(format!("cdb-dst-{}.sqlite", std::process::id()));
        let _ = std::fs::remove_file(&src_path);
        let _ = std::fs::remove_file(&dst_path);

        {
            let conn = rusqlite::Connection::open(&src_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT);
                 INSERT INTO t (v) VALUES ('a'), ('b'), ('c');",
            )
            .unwrap();
        }

        let cfg = BackupConfig {
            source_path: src_path.to_string_lossy().into_owned(),
            backup_path: dst_path.to_string_lossy().into_owned(),
        };
        let report = ConsistentDatabaseBackup::run_backup(&cfg).unwrap();
        assert!(report.integrity_ok);
        assert!(report.verified);

        // Verify restored data.
        let conn = rusqlite::Connection::open(&dst_path).unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM t", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 3);

        let _ = std::fs::remove_file(&src_path);
        let _ = std::fs::remove_file(&dst_path);
    }

    #[test]
    fn execute_produces_batch_output() {
        // Build a live DB at the deterministic path derived from manifest_hash.
        let batch = sample_batch();
        let src_path = format!("live-{}.sqlite", batch.manifest_hash);
        let dst_path = format!("backup-{}.sqlite", batch.manifest_hash);
        let _ = std::fs::remove_file(&src_path);
        let _ = std::fs::remove_file(&dst_path);
        {
            let conn = rusqlite::Connection::open(&src_path).unwrap();
            conn.execute_batch("CREATE TABLE t (id INTEGER PRIMARY KEY);")
                .unwrap();
        }

        let o = ConsistentDatabaseBackup;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );
        let out = o.execute(&[tv]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");
        let out_batch: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(out_batch.batch_id, batch.batch_id);
        assert_eq!(out_batch.stage, Stage::Published);

        let _ = std::fs::remove_file(&src_path);
        let _ = std::fs::remove_file(&dst_path);
    }
}