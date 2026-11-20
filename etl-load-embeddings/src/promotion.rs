//! Staged promotion: a bad run cannot corrupt prod (CHIMNEY 10/10 E8).
//!
//! SQLMesh's virtual environments (R2 §4, steal #2) adapted to a
//! SQLite single-file store: the load lands in a STAGING COPY of
//! prod, and promotion swaps the staging file into prod's place.
//! The structural guarantee is the same as SQLMesh's view swap —
//! promotion is a metadata operation, never a recompute, and a bad
//! run has no write path to prod at all.
//!
//! # Why a staging file, not versioned tables + views
//!
//! SQLMesh versions physical tables and swaps views. That shape
//! needs the writer to address versioned table names — but the
//! loader's writer (`load.rs`) addresses the `embeddings` table by
//! name, and `load.rs` belongs to the E3 lane this round. The
//! staging file achieves the identical guarantee at the db/cli
//! boundary, with zero writer changes: the load runs against the
//! staging copy exactly as it would run against prod (same schema,
//! same D4 watermarks, same receipts — the staging copy starts as
//! prod's bytes, so the incremental skip rule still applies), and
//! promotion is one atomic rename. The versioned-tables + views
//! shape is the documented follow-up once the loader's table names
//! become a parameter (coordinator decision, not taken here).
//!
//! # The mechanism
//!
//! * [`begin_stage`] copies prod to a sibling staging file
//!   (`<base>.staging-<run-id>.sqlite`). The load runs against the
//!   staging file only; prod is never opened for writing by a
//!   staged run.
//! * [`promote`] swaps staging into prod's place. Order: (1) prod's
//!   ledger is read — an already-promoted run is a typed error,
//!   never a double-write; (2) prod is copied to a sibling backup
//!   file (`<base>.backup-<run-id>.sqlite`); (3) the promotion
//!   ledger row is written INTO staging (so it travels with the
//!   data it describes); (4) staging is renamed over prod — one
//!   atomic `rename(2)`, so prod is never missing and never
//!   half-promoted. Every step before the rename leaves prod
//!   untouched; a failure anywhere before it is a no-op on prod.
//! * [`rollback`] restores a promoted run: it verifies the backup's
//!   hash against the ledger row's `prev_prod_sha256` (fail-closed
//!   on a tampered backup), preserves the bad prod as a sibling
//!   superseded file (`<base>.superseded-<run-id>.sqlite`), then
//!   installs a copy of the backup over prod by atomic rename. The
//!   restored prod is byte-identical to the pre-promotion prod —
//!   the rolled-back run's watermark and receipt are gone with it,
//!   because they only ever existed in the promoted file.
//! * [`discard_stage`] removes a staging file (the failure path:
//!   a failed load's staging copy is discarded, prod untouched).
//!
//! # Consistency: watermark + receipt + ledger travel together
//!
//! The D4 watermark (`chimney_state`) and the receipt are written
//! by the load into the STAGING database. Promotion moves the whole
//! file, so the watermark, the receipt, the embeddings, and the
//! promotion ledger row arrive in prod as one atomic unit — there
//! is no state in which prod has the rows but not the watermark,
//! or the watermark but not the rows. A failed run writes its
//! watermark and receipt only into staging, which is discarded:
//! prod keeps no claim about the failed run. A rolled-back run's
//! ledger row is in the superseded file only: the restored prod
//! contains no record of the run at all.
//!
//! # Files
//!
//! Every promotion file is a SIBLING of prod (same directory, same
//! filesystem — that is what makes the renames atomic):
//!
//! | File | Purpose |
//! |---|---|
//! | `<base>.staging-<run-id>.sqlite` | the load's working copy |
//! | `<base>.backup-<run-id>.sqlite` | prod's bytes before the swap (rollback source) |
//! | `<base>.superseded-<run-id>.sqlite` | the bad prod, preserved by rollback |
//! | `<base>.promotion-<run-id>.json` | promotion receipt (best-effort convenience copy) |
//! | `<base>.rollback-<run-id>.json` | rollback receipt (best-effort convenience copy) |
//!
//! The JSON receipts are convenience copies for the operator; the
//! AUTHORITATIVE record is the `chimney_promotions` ledger row
//! inside the database itself. A failed receipt write warns on
//! stderr and never fails a promotion or rollback that already
//! happened.
//!
//! # Least privilege (D7)
//!
//! This module names no raw DB session type — all database access
//! runs through the narrow [`PromotionDb`] trait (`crate::db`).
//! The file operations (copy / rename / hash) are plain `std::fs`.
//!
//! # What this does NOT do
//!
//! * No concurrent-run locking: two staged runs against the same
//!   prod with different run ids both stage from the same prod
//!   bytes; the second promotion overwrites the first's rows
//!   (last-writer-wins at the file level). Run locking is a
//!   coordinator decision (Meltano's missing lock is the
//!   anti-pattern, R2 §2); this lane refuses to invent a lockfile
//!   protocol unilaterally. Operators: one staged load per prod DB
//!   at a time.
//! * No WAL-mode staging: the loader runs `journal_mode=DELETE`,
//!   so a healthy prod has no `-wal` sidecar. [`begin_stage`]
//!   refuses a prod with a non-empty `-wal` / `-shm` sidecar
//!   rather than copying a file whose frames live elsewhere.
//! * No `--status` command: the ledger is queryable with any
//!   SQLite client (`SELECT * FROM chimney_promotions`).

use crate::config::{now_iso, sha256_file, LoadError};
use crate::db::{PromotionDb, SqliteLoadDbMut};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// The only promotion status written today: the run's staging file
/// was swapped into prod. The column exists so a future `pending`
/// state has somewhere to live; no code writes it yet.
pub const PROMOTION_STATUS_PROMOTED: &str = "promoted";

/// Maximum run-id length (characters). Run ids ride in sibling
/// filenames, so they stay short; 128 leaves room for any
/// reasonable stem under the 255-byte filename limit.
pub const MAX_RUN_ID_LEN: usize = 128;

/// One row of the `chimney_promotions` ledger (schema in `db.rs`).
/// The row lives IN the promoted database: it travels with the data
/// it describes, and a rollback removes it together with the run's
/// watermark and receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotionRecord {
    /// The promotion run id (CLI `--run-id`, or generated).
    pub run_id: String,
    /// Always [`PROMOTION_STATUS_PROMOTED`] today.
    pub status: String,
    /// sha256 of prod's bytes BEFORE the swap — the rollback
    /// anchor: the backup must hash to this before it is restored.
    pub prev_prod_sha256: String,
    /// Rows in `embeddings` at promotion time.
    pub embeddings_count: i64,
    /// Rows in `chimney_state` at promotion time (0 when the table
    /// is absent — a pre-D4 staging DB).
    pub watermark_count: i64,
    /// ISO timestamp of the promotion.
    pub promoted_at: String,
}

/// The outcome of a successful [`promote`], also the content of
/// the `<base>.promotion-<run-id>.json` receipt (under a `kind` +
/// `outcome` wrapper).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotionOutcome {
    pub run_id: String,
    pub prod_path: PathBuf,
    pub backup_path: PathBuf,
    /// sha256 of prod's bytes BEFORE the swap.
    pub prev_prod_sha256: String,
    /// sha256 of prod's bytes AFTER the swap.
    pub promoted_sha256: String,
    pub embeddings_count: i64,
    pub watermark_count: i64,
    pub promoted_at: String,
    /// Where the JSON receipt was written (best-effort: the file
    /// may be absent if the write failed — the ledger row in the
    /// DB is the authoritative record either way).
    pub receipt_path: PathBuf,
}

/// The outcome of a successful [`rollback`], also the content of
/// the `<base>.rollback-<run-id>.json` receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RollbackOutcome {
    pub run_id: String,
    pub prod_path: PathBuf,
    /// sha256 of prod's bytes after the restore (equal to the
    /// ledger row's `prev_prod_sha256` when the restore is exact).
    pub restored_sha256: String,
    /// The bad prod, preserved for forensics.
    pub superseded_path: PathBuf,
    /// The backup the restore came from (preserved, not consumed).
    pub backup_path: PathBuf,
    /// Where the JSON receipt was written (best-effort, as in
    /// [`PromotionOutcome`]).
    pub receipt_path: PathBuf,
}

/// Promotion errors (B3: every variant carries a `Fix:` line in
/// its Display and a [`PromotionError::suggestion`]).
#[derive(Debug, thiserror::Error)]
pub enum PromotionError {
    #[error("invalid run id: '{run_id}' Fix: use 1-128 characters of letters, digits, '.', '_' or '-' (e.g. run-2026-11-19-01)")]
    InvalidRunId { run_id: String },
    #[error("prod DB does not exist: {0} Fix: pass an existing --db path, or create the DB first")]
    ProdMissing(String),
    #[error("staging file does not exist: {0} Fix: run the staged load first (it creates the staging file), or check the --run-id")]
    StagingMissing(String),
    #[error("staging file already exists: {0} Fix: remove the stale staging file (a crashed run left it), or re-run with a new --run-id")]
    StagingExists(String),
    #[error("run '{run_id}' is already promoted Fix: the run's rows are already in prod — use a new --run-id for a fresh load, or --rollback-run {run_id} to revert it first")]
    AlreadyPromoted { run_id: String },
    #[error("run '{run_id}' is not promoted (no ledger row in prod) Fix: check the run id; promotion receipts live next to the DB as <db>.promotion-<run-id>.json")]
    NotPromoted { run_id: String },
    #[error("backup for run '{run_id}' does not exist: {path} Fix: the run cannot be rolled back without its backup file — check the run id and that the backup was not deleted")]
    BackupMissing { run_id: String, path: String },
    #[error("backup for run '{run_id}' does not match the ledger (hash mismatch) Fix: do NOT roll back — the backup was modified after promotion; investigate before touching prod")]
    BackupMismatch { run_id: String },
    #[error("prod DB has a non-empty sidecar file: {0} Fix: checkpoint the DB first (sqlite3 <db> 'PRAGMA wal_checkpoint(TRUNCATE);') so all frames are in the main file, then retry")]
    SidecarPresent(String),
    #[error("promotion I/O error: {0} Fix: check the paths exist, the directory is writable, and there is free disk, then retry")]
    Io(String),
    #[error("{0}")]
    Load(#[from] LoadError),
}

impl PromotionError {
    /// Concrete next action for the user (B3). Every variant
    /// carries one; the same text is appended to the Display as
    /// `Fix: ...`, except `Load`, which delegates to the inner
    /// error (its Display already carries the inner `Fix: ...`).
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            PromotionError::InvalidRunId { .. } => {
                "use 1-128 characters of letters, digits, '.', '_' or '-' (e.g. run-2026-11-19-01)"
            }
            PromotionError::ProdMissing(_) => {
                "pass an existing --db path, or create the DB first"
            }
            PromotionError::StagingMissing(_) => {
                "run the staged load first (it creates the staging file), or check the --run-id"
            }
            PromotionError::StagingExists(_) => {
                "remove the stale staging file (a crashed run left it), or re-run with a new --run-id"
            }
            PromotionError::AlreadyPromoted { .. } => {
                "the run's rows are already in prod — use a new --run-id for a fresh load, or --rollback-run <id> to revert it first"
            }
            PromotionError::NotPromoted { .. } => {
                "check the run id; promotion receipts live next to the DB as <db>.promotion-<run-id>.json"
            }
            PromotionError::BackupMissing { .. } => {
                "the run cannot be rolled back without its backup file — check the run id and that the backup was not deleted"
            }
            PromotionError::BackupMismatch { .. } => {
                "do NOT roll back — the backup was modified after promotion; investigate before touching prod"
            }
            PromotionError::SidecarPresent(_) => {
                "checkpoint the DB first (sqlite3 <db> 'PRAGMA wal_checkpoint(TRUNCATE);') so all frames are in the main file, then retry"
            }
            PromotionError::Io(_) => {
                "check the paths exist, the directory is writable, and there is free disk, then retry"
            }
            PromotionError::Load(e) => return e.suggestion(),
        })
    }
}

impl From<std::io::Error> for PromotionError {
    fn from(e: std::io::Error) -> Self {
        PromotionError::Io(e.to_string())
    }
}

/// Run ids ride in sibling filenames: 1–128 chars of letters,
/// digits, `.`, `_`, `-`. Anything else (slashes, spaces, NUL,
/// `.` / `..`) is rejected — a run id must never escape the prod
/// directory.
pub fn validate_run_id(run_id: &str) -> Result<(), PromotionError> {
    let ok_len = !run_id.is_empty() && run_id.chars().count() <= MAX_RUN_ID_LEN;
    let ok_chars = run_id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-');
    let ok_name = run_id != "." && run_id != "..";
    if ok_len && ok_chars && ok_name {
        Ok(())
    } else {
        Err(PromotionError::InvalidRunId {
            run_id: run_id.to_string(),
        })
    }
}

/// A generated run id: `run-<pid>-<nanos-since-epoch>`. Unique per
/// process invocation in practice (pid + nanosecond clock); a
/// collision with an already-promoted run surfaces as
/// [`PromotionError::AlreadyPromoted`], never as a double-write.
pub fn generate_run_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("run-{}-{}", std::process::id(), nanos)
}

/// A sibling of `prod` with the extension replaced by
/// `<kind>-<run_id>.<ext>`: `state.sqlite` ->
/// `state.staging-<run_id>.sqlite`. Sibling placement is load
/// bearing: renames between siblings are same-filesystem, hence
/// atomic.
fn sibling_path(prod: &Path, kind: &str, run_id: &str, ext: &str) -> PathBuf {
    prod.with_extension(format!("{kind}-{run_id}.{ext}"))
}

/// The staging file for a run: `<base>.staging-<run-id>.sqlite`.
pub fn staging_path(prod: &Path, run_id: &str) -> PathBuf {
    sibling_path(prod, "staging", run_id, "sqlite")
}

/// The pre-promotion backup for a run: `<base>.backup-<run-id>.sqlite`.
pub fn backup_path(prod: &Path, run_id: &str) -> PathBuf {
    sibling_path(prod, "backup", run_id, "sqlite")
}

/// The preserved bad prod after a rollback:
/// `<base>.superseded-<run-id>.sqlite`.
pub fn superseded_path(prod: &Path, run_id: &str) -> PathBuf {
    sibling_path(prod, "superseded", run_id, "sqlite")
}

/// The promotion receipt for a run: `<base>.promotion-<run-id>.json`.
pub fn promotion_receipt_path(prod: &Path, run_id: &str) -> PathBuf {
    sibling_path(prod, "promotion", run_id, "json")
}

/// The rollback receipt for a run: `<base>.rollback-<run-id>.json`.
pub fn rollback_receipt_path(prod: &Path, run_id: &str) -> PathBuf {
    sibling_path(prod, "rollback", run_id, "json")
}

/// The rollback temp file: `<base>.rollback-<run-id>.tmp` (a
/// same-directory copy of the backup, renamed over prod).
fn rollback_tmp_path(prod: &Path, run_id: &str) -> PathBuf {
    sibling_path(prod, "rollback", run_id, "tmp")
}

/// sha256 of a file's bytes (streaming — the DB is never read
/// whole into memory).
fn file_sha256(path: &Path) -> Result<String, PromotionError> {
    sha256_file(path).map_err(|e| {
        PromotionError::Io(format!("cannot hash {}: {e}", path.display()))
    })
}

/// A sidecar path: `<prod>-wal` / `<prod>-shm` (SQLite's
/// sidecar naming is a suffix, not an extension).
fn sidecar_path(prod: &Path, suffix: &str) -> PathBuf {
    let mut s = prod.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// Best-effort directory fsync (durability hardening for the
/// renames: the directory entry survives a power cut). Failures
/// are ignored — durability is hardening, not correctness for
/// the rename itself.
fn sync_dir_best_effort(dir: &Path) {
    if let Ok(f) = std::fs::File::open(dir) {
        let _ = f.sync_all();
    }
}

/// Best-effort JSON receipt write: serialize `value` under a
/// `kind` + `outcome` wrapper and write it to `path`. A failure
/// warns on stderr and returns `false` — the caller keeps going,
/// because the ledger row in the DB is the authoritative record
/// and the JSON is only a convenience copy.
fn write_receipt_best_effort<T: Serialize>(kind: &str, path: &Path, value: &T) -> bool {
    let wrapped = serde_json::json!({ "kind": kind, "outcome": value });
    let written = (|| -> Result<(), PromotionError> {
        let json = serde_json::to_string_pretty(&wrapped)
            .map_err(|e| PromotionError::Io(format!("cannot serialize receipt: {e}")))?;
        std::fs::write(path, json)?;
        Ok(())
    })();
    match written {
        Ok(()) => true,
        Err(e) => {
            eprintln!(
                "warning: could not write {} receipt {}: {}",
                kind,
                path.display(),
                e
            );
            false
        }
    }
}

/// Copy prod to its staging file for `run_id`. Prod is never
/// opened: the copy is a plain file copy, so staging creation
/// cannot modify prod's bytes (not even journal recovery — there
/// is no SQLite open on this path). Refuses a prod with a
/// non-empty `-wal` / `-shm` sidecar (frames outside the main
/// file would not be copied) and refuses to overwrite an existing
/// staging file (a crashed run's leftover — the operator removes
/// it or picks a new run id).
pub fn begin_stage(prod: &Path, run_id: &str) -> Result<PathBuf, PromotionError> {
    validate_run_id(run_id)?;
    if !prod.is_file() {
        return Err(PromotionError::ProdMissing(prod.display().to_string()));
    }
    for suffix in ["-wal", "-shm"] {
        let sidecar = sidecar_path(prod, suffix);
        if let Ok(meta) = std::fs::metadata(&sidecar) {
            if meta.len() > 0 {
                return Err(PromotionError::SidecarPresent(
                    sidecar.display().to_string(),
                ));
            }
        }
    }
    let staging = staging_path(prod, run_id);
    if staging.exists() {
        return Err(PromotionError::StagingExists(
            staging.display().to_string(),
        ));
    }
    std::fs::copy(prod, &staging).map_err(|e| {
        PromotionError::Io(format!(
            "cannot copy {} to {}: {e}",
            prod.display(),
            staging.display()
        ))
    })?;
    Ok(staging)
}

/// Remove a staging file. Idempotent: a missing file is Ok (the
/// run may already have promoted it, or never have created it).
/// The failure path calls this after a failed load; a removal
/// failure is reported to the caller, which warns — it must never
/// mask the load error itself.
pub fn discard_stage(staging: &Path) -> Result<(), PromotionError> {
    match std::fs::remove_file(staging) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(PromotionError::Io(format!(
            "cannot remove staging file {}: {e}",
            staging.display()
        ))),
    }
}

/// Promote a staged run into prod. Atomic-or-nothing: the ONLY
/// prod mutation is the final rename, so every failure before it
/// leaves prod byte-identical. The ledger row is written into
/// STAGING before the rename, so it arrives in prod together with
/// the rows, watermark, and receipt it describes.
///
/// Idempotency: prod's ledger is read first — a run id already
/// recorded as promoted is [`PromotionError::AlreadyPromoted`],
/// never a double-write. (A crash between the staging ledger
/// write and the rename leaves a staging file WITH the row; a
/// retry re-promotes the same staging file — the staging write is
/// `INSERT OR REPLACE`, so the retry is clean.)
pub fn promote(prod: &Path, run_id: &str) -> Result<PromotionOutcome, PromotionError> {
    validate_run_id(run_id)?;
    if !prod.is_file() {
        return Err(PromotionError::ProdMissing(prod.display().to_string()));
    }
    let staging = staging_path(prod, run_id);
    if !staging.is_file() {
        return Err(PromotionError::StagingMissing(
            staging.display().to_string(),
        ));
    }

    // Idempotency gate: read prod's ledger WITHOUT writing to
    // prod. `read_promotion` tolerates a missing ledger table
    // (no table = no promotion ever recorded = not promoted), so
    // this step never mutates prod's bytes. The connection is
    // dropped before any later step.
    {
        let db = SqliteLoadDbMut::open_existing(prod)?;
        if let Some(record) = db.read_promotion(run_id)? {
            if record.status == PROMOTION_STATUS_PROMOTED {
                return Err(PromotionError::AlreadyPromoted {
                    run_id: run_id.to_string(),
                });
            }
        }
    }

    // Hash prod BEFORE the backup copy: this hash is the rollback
    // anchor (the backup must hash to it) and the outcome's
    // `prev_prod_sha256`.
    let prev_prod_sha256 = file_sha256(prod)?;
    let backup = backup_path(prod, run_id);
    std::fs::copy(prod, &backup).map_err(|e| {
        PromotionError::Io(format!(
            "cannot copy {} to backup {}: {e}",
            prod.display(),
            backup.display()
        ))
    })?;

    // The ledger row goes INTO staging, before the swap: it
    // travels with the data. Counts are read from staging (the
    // database being promoted), not from prod.
    let promoted_at = now_iso();
    let (embeddings_count, watermark_count) = {
        let mut db = SqliteLoadDbMut::open_existing(&staging)?;
        db.ensure_promotion_schema()?;
        let counts = db.promotion_counts()?;
        db.write_promotion(&PromotionRecord {
            run_id: run_id.to_string(),
            status: PROMOTION_STATUS_PROMOTED.to_string(),
            prev_prod_sha256: prev_prod_sha256.clone(),
            embeddings_count: counts.0,
            watermark_count: counts.1,
            promoted_at: promoted_at.clone(),
        })?;
        counts
    };
    // The staging connection is dropped here: the rename below
    // must not run against an open handle.

    // THE swap: one atomic rename of the staging file over prod.
    // Either the old prod or the new prod is at the path — never
    // a half-promoted state, never a missing prod. On failure
    // prod is untouched and the backup + staging files remain
    // for the operator.
    std::fs::rename(&staging, prod).map_err(|e| {
        PromotionError::Io(format!(
            "cannot promote {} over {}: {e} (prod untouched; backup at {})",
            staging.display(),
            prod.display(),
            backup.display()
        ))
    })?;
    if let Some(parent) = prod.parent() {
        sync_dir_best_effort(parent);
    }

    let promoted_sha256 = file_sha256(prod)?;
    let receipt_path = promotion_receipt_path(prod, run_id);
    let outcome = PromotionOutcome {
        run_id: run_id.to_string(),
        prod_path: prod.to_path_buf(),
        backup_path: backup,
        prev_prod_sha256,
        promoted_sha256,
        embeddings_count,
        watermark_count,
        promoted_at,
        receipt_path: receipt_path.clone(),
    };
    write_receipt_best_effort("promotion", &receipt_path, &outcome);
    Ok(outcome)
}

/// Roll back a promoted run: restore prod to its pre-promotion
/// bytes. Fail-closed order: the backup must exist, prod's ledger
/// must name the run as promoted, and the backup's hash must
/// equal the ledger row's `prev_prod_sha256` — any failure leaves
/// prod untouched. The bad prod is preserved as the superseded
/// file (forensics); the backup is preserved, not consumed; the
/// restore itself is a same-directory copy + atomic rename, so
/// prod is never missing and never torn.
///
/// After a rollback, prod contains NO record of the run: the
/// ledger row, the watermark, and the receipt all lived in the
/// promoted file, which is now the superseded file. A second
/// rollback of the same run is [`PromotionError::NotPromoted`]
/// (the ledger row is gone) — rollback is single-shot by
/// construction.
pub fn rollback(prod: &Path, run_id: &str) -> Result<RollbackOutcome, PromotionError> {
    validate_run_id(run_id)?;
    if !prod.is_file() {
        return Err(PromotionError::ProdMissing(prod.display().to_string()));
    }
    let backup = backup_path(prod, run_id);
    if !backup.is_file() {
        return Err(PromotionError::BackupMissing {
            run_id: run_id.to_string(),
            path: backup.display().to_string(),
        });
    }

    // The ledger row is the rollback's authority: it names the run
    // as promoted AND anchors the backup's expected hash.
    let record = {
        let db = SqliteLoadDbMut::open_existing(prod)?;
        match db.read_promotion(run_id)? {
            Some(r) if r.status == PROMOTION_STATUS_PROMOTED => r,
            _ => {
                return Err(PromotionError::NotPromoted {
                    run_id: run_id.to_string(),
                });
            }
        }
    };

    // Fail-closed on a tampered backup: the bytes we are about to
    // install must be exactly the bytes promotion saved.
    let backup_sha = file_sha256(&backup)?;
    if backup_sha != record.prev_prod_sha256 {
        return Err(PromotionError::BackupMismatch {
            run_id: run_id.to_string(),
        });
    }

    // Preserve the bad prod for forensics before replacing it.
    let superseded = superseded_path(prod, run_id);
    std::fs::copy(prod, &superseded).map_err(|e| {
        PromotionError::Io(format!(
            "cannot preserve bad prod {} as {}: {e}",
            prod.display(),
            superseded.display()
        ))
    })?;

    // Install the backup via a same-directory temp copy + atomic
    // rename: prod is never missing, never torn. The backup file
    // itself is preserved (copied from, not moved).
    let tmp = rollback_tmp_path(prod, run_id);
    std::fs::copy(&backup, &tmp).map_err(|e| {
        PromotionError::Io(format!(
            "cannot stage rollback from {} to {}: {e}",
            backup.display(),
            tmp.display()
        ))
    })?;
    std::fs::rename(&tmp, prod).map_err(|e| {
        PromotionError::Io(format!(
            "cannot restore {} over {}: {e} (prod untouched; temp file at {})",
            tmp.display(),
            prod.display(),
            tmp.display()
        ))
    })?;
    if let Some(parent) = prod.parent() {
        sync_dir_best_effort(parent);
    }

    let restored_sha256 = file_sha256(prod)?;
    if restored_sha256 != record.prev_prod_sha256 {
        // Practically unreachable (the backup was hash-verified
        // before the copy), but a mismatch must never be silent.
        eprintln!(
            "warning: restored prod {} hashes to {restored_sha256}, not the ledger's {}",
            prod.display(),
            record.prev_prod_sha256
        );
    }
    let receipt_path = rollback_receipt_path(prod, run_id);
    let outcome = RollbackOutcome {
        run_id: run_id.to_string(),
        prod_path: prod.to_path_buf(),
        restored_sha256,
        superseded_path: superseded,
        backup_path: backup,
        receipt_path: receipt_path.clone(),
    };
    write_receipt_best_effort("rollback", &receipt_path, &outcome);
    Ok(outcome)
}

// ---------------------------------------------------------------------------
// Tests (temp DBs only; rusqlite appears here for seeding, never in the
// production code above — the D7 worker boundary).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::CHIMNEY_STATE_SCHEMA;
    use rusqlite::Connection;

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "etl_promotion_{}_{}_{}",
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

    /// The REAL loader schema (same tables `load.rs` tests use),
    /// plus the D4 watermark table.
    fn setup_db(path: &Path) -> Connection {
        let conn = Connection::open(path).unwrap();
        conn.execute_batch(
            "CREATE TABLE chunks (id TEXT PRIMARY KEY, source_id TEXT, source_hash TEXT, heading_json TEXT, line_start INTEGER, line_end INTEGER, text TEXT, sha256 TEXT);
             CREATE TABLE embeddings (chunk_id TEXT, model TEXT, dimensions INTEGER, config TEXT, source_hash TEXT, vector BLOB, created_at TEXT, PRIMARY KEY(chunk_id, model, config));
             CREATE TABLE receipts (id TEXT PRIMARY KEY, operation TEXT, started_at TEXT, ended_at TEXT, status TEXT, evidence_path TEXT, evidence_sha256 TEXT);
             CREATE TABLE tasks (id TEXT PRIMARY KEY, source_id TEXT, version TEXT, operation TEXT, config TEXT, state TEXT DEFAULT 'pending', attempts INTEGER DEFAULT 0, lease_owner TEXT, lease_until TEXT, next_retry TEXT, error TEXT);
             CREATE TABLE embedding_queue (chunk_id TEXT PRIMARY KEY, source_id TEXT, source_hash TEXT, task_id TEXT, config TEXT, state TEXT, reason TEXT);",
        )
        .unwrap();
        conn.execute_batch(CHIMNEY_STATE_SCHEMA).unwrap();
        conn
    }

    fn insert_chunk(conn: &Connection, id: &str) {
        conn.execute(
            "INSERT INTO chunks (id, source_id, source_hash, text, sha256) VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![id, "doc-a", format!("sh-{id}"), format!("text-{id}"), format!("sha-{id}")],
        )
        .unwrap();
    }

    fn insert_embedding(conn: &Connection, chunk_id: &str, model: &str, config: &str) {
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES (?1, ?2, 2, ?3, ?4, x'0000000000000000', 't')",
            rusqlite::params![chunk_id, model, config, format!("sh-{chunk_id}")],
        )
        .unwrap();
    }

    fn insert_receipt(conn: &Connection, id: &str) {
        conn.execute(
            "INSERT INTO receipts (id, operation, started_at, ended_at, status, evidence_path, evidence_sha256) VALUES (?1, 'embedding_load', 't1', 't2', 'verified', 'ev', 'sha')",
            rusqlite::params![id],
        )
        .unwrap();
    }

    fn insert_watermark(conn: &Connection, source_id: &str, run_id: &str) {
        conn.execute(
            "INSERT INTO chimney_state (source_id, content_hash, last_mtime, chunk_count, content_set_hash, run_id, manifest_id, updated_at) VALUES (?1, 'h', 1, 1, 's', ?2, NULL, 't')",
            rusqlite::params![source_id, run_id],
        )
        .unwrap();
    }

    fn count(conn: &Connection, table: &str) -> i64 {
        conn.query_row(
            &format!("SELECT count(*) FROM {table}"),
            [],
            |r| r.get(0),
        )
        .unwrap()
    }

    fn has_table(conn: &Connection, table: &str) -> bool {
        conn.query_row(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name=?1",
            rusqlite::params![table],
            |r| r.get::<_, i64>(0),
        )
        .unwrap()
            > 0
    }

    /// A seeded prod: 1 chunk, 1 embedding, 1 receipt, 1 watermark.
    /// Returns the prod path (connection closed — the file is at rest).
    fn seeded_prod(dir: &Path) -> PathBuf {
        let prod = dir.join("prod.sqlite");
        let conn = setup_db(&prod);
        insert_chunk(&conn, "c1");
        insert_embedding(&conn, "c1", "mistral-embed", "mistral-embed/passage/float32");
        insert_receipt(&conn, "receipt-0");
        insert_watermark(&conn, "file:old.jsonl", "receipt-0");
        drop(conn);
        prod
    }

    /// The staged-run mutation: what a successful load adds to the
    /// staging copy — a new embedding + its receipt + its watermark.
    fn mutate_staging(staging: &Path) {
        let conn = Connection::open(staging).unwrap();
        insert_chunk(&conn, "c2");
        insert_embedding(&conn, "c2", "mistral-embed", "mistral-embed/passage/float32");
        insert_receipt(&conn, "receipt-1");
        insert_watermark(&conn, "file:new.jsonl", "receipt-1");
        drop(conn);
    }

    #[test]
    fn run_id_validation_accepts_sane_rejects_escaping() {
        assert!(validate_run_id("run-1").is_ok());
        assert!(validate_run_id("run-2026-11-19-01").is_ok());
        assert!(validate_run_id("a.b_c-d").is_ok());
        assert!(validate_run_id("").is_err());
        assert!(validate_run_id(".").is_err());
        assert!(validate_run_id("..").is_err());
        assert!(validate_run_id("../escape").is_err());
        assert!(validate_run_id("a/b").is_err());
        assert!(validate_run_id("has space").is_err());
        assert!(validate_run_id("has:colon").is_err());
        assert!(validate_run_id(&"x".repeat(129)).is_err());
        assert!(validate_run_id(&"x".repeat(128)).is_ok());
        // The error names the fix.
        let e = validate_run_id("../x").unwrap_err();
        assert!(matches!(e, PromotionError::InvalidRunId { .. }));
        assert!(e.to_string().contains("Fix: "), "{e}");
    }

    #[test]
    fn generated_run_ids_are_valid_and_distinct() {
        let a = generate_run_id();
        let b = generate_run_id();
        assert!(validate_run_id(&a).is_ok(), "{a}");
        assert!(validate_run_id(&b).is_ok(), "{b}");
        // Nanos clock: two consecutive generations differ (flaky
        // only if the clock has worse than nanosecond resolution
        // AND the pid collides — impossible in one process).
        assert_ne!(a, b, "generated run ids must differ");
    }

    #[test]
    fn path_helpers_are_siblings_and_distinct() {
        let prod = Path::new("/tmp/some/dir/prod.sqlite");
        let run = "run-1";
        let staging = staging_path(prod, run);
        let backup = backup_path(prod, run);
        let superseded = superseded_path(prod, run);
        let preceipt = promotion_receipt_path(prod, run);
        let rreceipt = rollback_receipt_path(prod, run);
        for p in [&staging, &backup, &superseded, &preceipt, &rreceipt] {
            assert_eq!(p.parent().unwrap(), Path::new("/tmp/some/dir"));
        }
        assert_eq!(staging.file_name().unwrap(), "prod.staging-run-1.sqlite");
        assert_eq!(backup.file_name().unwrap(), "prod.backup-run-1.sqlite");
        assert_eq!(
            superseded.file_name().unwrap(),
            "prod.superseded-run-1.sqlite"
        );
        assert_eq!(
            preceipt.file_name().unwrap(),
            "prod.promotion-run-1.json"
        );
        assert_eq!(rreceipt.file_name().unwrap(), "prod.rollback-run-1.json");
        // Distinct run ids -> distinct files.
        assert_ne!(staging_path(prod, "run-1"), staging_path(prod, "run-2"));
    }

    #[test]
    fn begin_stage_copies_prod_and_refuses_twice() {
        let dir = tmpdir("begin");
        let prod = seeded_prod(&dir);
        let before = file_sha256(&prod).unwrap();
        let staging = begin_stage(&prod, "run-1").unwrap();
        assert!(staging.is_file());
        // The staging copy is byte-identical to prod at stage time.
        assert_eq!(file_sha256(&staging).unwrap(), before);
        // Prod untouched by staging.
        assert_eq!(file_sha256(&prod).unwrap(), before);
        // A second stage with the same run id refuses (stale file).
        let e = begin_stage(&prod, "run-1").unwrap_err();
        assert!(matches!(e, PromotionError::StagingExists(_)), "{e:?}");
        // A different run id stages fine (separate file).
        let staging2 = begin_stage(&prod, "run-2").unwrap();
        assert_ne!(staging, staging2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn begin_stage_refuses_missing_prod_and_nonempty_wal() {
        let dir = tmpdir("begin-err");
        let missing = dir.join("nope.sqlite");
        let e = begin_stage(&missing, "run-1").unwrap_err();
        assert!(matches!(e, PromotionError::ProdMissing(_)), "{e:?}");

        // A non-empty -wal sidecar refuses (frames outside the file).
        let prod = seeded_prod(&dir);
        let wal = sidecar_path(&prod, "-wal");
        std::fs::write(&wal, b"uncheckpointed frames").unwrap();
        let e = begin_stage(&prod, "run-1").unwrap_err();
        assert!(matches!(e, PromotionError::SidecarPresent(_)), "{e:?}");
        // An EMPTY sidecar is harmless (zero frames to lose).
        std::fs::write(&wal, b"").unwrap();
        let staging = begin_stage(&prod, "run-1").unwrap();
        assert!(staging.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn promote_moves_staged_rows_ledger_and_receipt() {
        let dir = tmpdir("promote");
        let prod = seeded_prod(&dir);
        let before = file_sha256(&prod).unwrap();
        let staging = begin_stage(&prod, "run-1").unwrap();
        mutate_staging(&staging);

        let outcome = promote(&prod, "run-1").unwrap();
        assert_eq!(outcome.run_id, "run-1");
        assert_eq!(outcome.prev_prod_sha256, before);
        assert_eq!(outcome.embeddings_count, 2);
        assert_eq!(outcome.watermark_count, 2);
        assert_ne!(outcome.promoted_sha256, before);
        assert_eq!(file_sha256(&prod).unwrap(), outcome.promoted_sha256);
        // The staging file was consumed by the rename.
        assert!(!staging.exists());
        // The backup holds the pre-promotion bytes exactly.
        assert!(outcome.backup_path.is_file());
        assert_eq!(file_sha256(&outcome.backup_path).unwrap(), before);
        // The promotion receipt JSON exists and parses.
        assert!(outcome.receipt_path.is_file());
        let receipt: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&outcome.receipt_path).unwrap())
                .unwrap();
        assert_eq!(receipt["kind"], "promotion");
        assert_eq!(receipt["outcome"]["run_id"], "run-1");

        // Prod now holds the staged rows + watermark + receipt +
        // ledger row, all together.
        let conn = Connection::open(&prod).unwrap();
        assert_eq!(count(&conn, "embeddings"), 2);
        assert_eq!(count(&conn, "receipts"), 2);
        assert_eq!(count(&conn, "chimney_state"), 2);
        assert!(has_table(&conn, "chimney_promotions"));
        let (status, prev): (String, String) = conn
            .query_row(
                "SELECT status, prev_prod_sha256 FROM chimney_promotions WHERE run_id='run-1'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(status, PROMOTION_STATUS_PROMOTED);
        assert_eq!(prev, before);
        drop(conn);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn promote_is_idempotent_never_a_double_write() {
        let dir = tmpdir("idem");
        let prod = seeded_prod(&dir);
        let staging = begin_stage(&prod, "run-1").unwrap();
        mutate_staging(&staging);
        let first = promote(&prod, "run-1").unwrap();
        let after_first = file_sha256(&prod).unwrap();

        // A second promotion needs a staging file to exist — stage
        // again from the (now promoted) prod, diverge it with a NEW
        // chunk, and retry: the ledger gate refuses before any
        // write, so the divergent staging can never double-write.
        let staging2 = begin_stage(&prod, "run-1").unwrap();
        {
            let conn = Connection::open(&staging2).unwrap();
            insert_chunk(&conn, "c3");
            insert_embedding(&conn, "c3", "mistral-embed", "mistral-embed/passage/float32");
        }
        let e = promote(&prod, "run-1").unwrap_err();
        assert!(matches!(e, PromotionError::AlreadyPromoted { .. }), "{e:?}");
        assert!(e.to_string().contains("Fix: "), "{e}");
        // Prod is byte-identical to the post-first-promotion state:
        // no double-write, no second ledger row, no new rows.
        assert_eq!(file_sha256(&prod).unwrap(), after_first);
        assert_eq!(first.promoted_sha256, after_first);
        let conn = Connection::open(&prod).unwrap();
        assert_eq!(count(&conn, "embeddings"), 2);
        assert_eq!(count(&conn, "chimney_promotions"), 1);
        drop(conn);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_run_leaves_prod_byte_identical() {
        // The core E8 guarantee, at the mechanism level: a run
        // writes rows + receipt + watermark into staging, then
        // FAILS (simulated here by discarding instead of
        // promoting — the CLI test proves the same with a real
        // failing load). Prod must be untouched.
        let dir = tmpdir("bad-run");
        let prod = seeded_prod(&dir);
        let before = file_sha256(&prod).unwrap();
        let staging = begin_stage(&prod, "run-1").unwrap();
        mutate_staging(&staging);
        // The staging copy diverged (the load really wrote).
        assert_ne!(file_sha256(&staging).unwrap(), before);
        discard_stage(&staging).unwrap();
        assert!(!staging.exists());
        assert_eq!(file_sha256(&prod).unwrap(), before);
        // No ledger row, no new rows, no new watermark/receipt.
        let conn = Connection::open(&prod).unwrap();
        assert_eq!(count(&conn, "embeddings"), 1);
        assert_eq!(count(&conn, "receipts"), 1);
        assert_eq!(count(&conn, "chimney_state"), 1);
        assert!(!has_table(&conn, "chimney_promotions"));
        drop(conn);
        // Discard is idempotent (a missing staging file is Ok).
        discard_stage(&staging).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn promote_refuses_missing_staging_and_prod_untouched() {
        let dir = tmpdir("promote-missing");
        let prod = seeded_prod(&dir);
        let before = file_sha256(&prod).unwrap();
        let e = promote(&prod, "run-1").unwrap_err();
        assert!(matches!(e, PromotionError::StagingMissing(_)), "{e:?}");
        assert_eq!(file_sha256(&prod).unwrap(), before);
        // And a missing prod refuses before touching anything.
        let missing = dir.join("nope.sqlite");
        let e = promote(&missing, "run-1").unwrap_err();
        assert!(matches!(e, PromotionError::ProdMissing(_)), "{e:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rollback_restores_pre_promotion_bytes() {
        let dir = tmpdir("rollback");
        let prod = seeded_prod(&dir);
        let before = file_sha256(&prod).unwrap();
        let staging = begin_stage(&prod, "run-1").unwrap();
        mutate_staging(&staging);
        let promoted = promote(&prod, "run-1").unwrap();
        assert_ne!(file_sha256(&prod).unwrap(), before);

        let outcome = rollback(&prod, "run-1").unwrap();
        assert_eq!(outcome.run_id, "run-1");
        assert_eq!(outcome.restored_sha256, before);
        // Prod is byte-identical to the pre-promotion file.
        assert_eq!(file_sha256(&prod).unwrap(), before);
        // The bad prod is preserved for forensics, with the
        // promoted bytes.
        assert!(outcome.superseded_path.is_file());
        assert_eq!(
            file_sha256(&outcome.superseded_path).unwrap(),
            promoted.promoted_sha256
        );
        // The backup is preserved, not consumed.
        assert!(outcome.backup_path.is_file());
        assert_eq!(file_sha256(&outcome.backup_path).unwrap(), before);
        // The rollback receipt JSON exists and parses.
        assert!(outcome.receipt_path.is_file());
        let receipt: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&outcome.receipt_path).unwrap())
                .unwrap();
        assert_eq!(receipt["kind"], "rollback");
        assert_eq!(receipt["outcome"]["run_id"], "run-1");

        // The rolled-back run left NO watermark / receipt / ledger
        // row claiming success: prod is the pre-promotion file.
        let conn = Connection::open(&prod).unwrap();
        assert_eq!(count(&conn, "embeddings"), 1);
        assert_eq!(count(&conn, "receipts"), 1);
        assert_eq!(count(&conn, "chimney_state"), 1);
        assert!(!has_table(&conn, "chimney_promotions"));
        drop(conn);

        // Rollback is single-shot: the ledger row is gone, so a
        // second rollback is NotPromoted (the backup still exists
        // — the ledger absence is what refuses, not the backup).
        let e = rollback(&prod, "run-1").unwrap_err();
        assert!(matches!(e, PromotionError::NotPromoted { .. }), "{e:?}");
        assert_eq!(file_sha256(&prod).unwrap(), before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rollback_refuses_without_promotion_and_tampered_backup() {
        let dir = tmpdir("rollback-err");
        let prod = seeded_prod(&dir);
        let before = file_sha256(&prod).unwrap();
        // Never promoted, no backup: BackupMissing (checked first).
        let e = rollback(&prod, "run-1").unwrap_err();
        assert!(matches!(e, PromotionError::BackupMissing { .. }), "{e:?}");
        assert_eq!(file_sha256(&prod).unwrap(), before);

        // Promote, then tamper with the backup: the hash anchor
        // refuses the rollback, prod untouched.
        let staging = begin_stage(&prod, "run-1").unwrap();
        mutate_staging(&staging);
        promote(&prod, "run-1").unwrap();
        let promoted_sha = file_sha256(&prod).unwrap();
        let backup = backup_path(&prod, "run-1");
        std::fs::write(&backup, b"tampered bytes, not a database").unwrap();
        let e = rollback(&prod, "run-1").unwrap_err();
        assert!(matches!(e, PromotionError::BackupMismatch { .. }), "{e:?}");
        assert_eq!(file_sha256(&prod).unwrap(), promoted_sha);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn promotion_error_suggestions_present_and_display_has_fix() {
        // Mirror of config.rs's suggestion_tests: every variant
        // carries a suggestion, and the Display contains both the
        // `Fix: ` marker and the suggestion text — except Load,
        // whose Display delegates to the inner error (which
        // carries its own Fix line).
        let sqlite_err = Connection::open_in_memory()
            .unwrap()
            .execute_batch("this is not sql")
            .unwrap_err();
        let errs: Vec<PromotionError> = vec![
            PromotionError::InvalidRunId {
                run_id: "../x".to_string(),
            },
            PromotionError::ProdMissing("/no/db.sqlite".to_string()),
            PromotionError::StagingMissing("/no/staging.sqlite".to_string()),
            PromotionError::StagingExists("/tmp/staging.sqlite".to_string()),
            PromotionError::AlreadyPromoted {
                run_id: "run-1".to_string(),
            },
            PromotionError::NotPromoted {
                run_id: "run-1".to_string(),
            },
            PromotionError::BackupMissing {
                run_id: "run-1".to_string(),
                path: "/no/backup.sqlite".to_string(),
            },
            PromotionError::BackupMismatch {
                run_id: "run-1".to_string(),
            },
            PromotionError::SidecarPresent("/tmp/prod.sqlite-wal".to_string()),
            PromotionError::Io("disk full".to_string()),
            PromotionError::Load(LoadError::Sqlite(sqlite_err)),
        ];
        for e in errs {
            assert!(
                e.suggestion().is_some_and(|s| !s.is_empty()),
                "{e:?} has no suggestion"
            );
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
