//! The guard flow: threat model → content safety → path safety →
//! access control (stub) → receipt verification → signed checkpoints
//! (etl-native WO-135: real Merkle tree + Ed25519, sign + verify
//! round-trip) → completeness reconciliation → DB backup → raw archive
//! backup → extension checks (unavailable as wired) → restore
//! (simulated) → restore drills → recovery objectives (stub), with a
//! sealed run receipt.
//!
//! Every step yields a `CheckOutcome` with an honest status. A check
//! that RUNS and fails (unsafe content, broken receipt chain,
//! unreconciled counts) is a Failed check — the run continues so the
//! receipt covers every step, and the verdict is Fail. A step that
//! CANNOT run (CWD mismatch, missing live DB, unit execution error,
//! malformed unit output) is a hard error that aborts the RUN — no
//! partial run is ever returned as success.
//!
//! The WO-140 backup step fail-closes on a missing live DB: the unit's
//! `Connection::open` would CREATE an empty source DB and then
//! "successfully" back up nothing. The caller stages the live DB at
//! `<run_dir>/live-<manifest_hash>.sqlite` before calling `run_guard`
//! (the unit derives that path from the batch; the stage mirrors the
//! formula in `mappers::live_db_path`).

use crate::adapters::{adapted_phase12, adapted_phase13, call_unit, AdaptedPhase12, AdaptedPhase13};
use crate::mappers::{
    backup_db_path, bytes_to_safety_input, counts_to_reconciliation_input, live_db_path,
    parse_path_check, parse_reconciliation_report, parse_safety_verdict, parse_threat_model,
    parse_verification_report, path_safety_input, receipts_to_verification_input, sha256_hex,
    threat_model_input, Receipt, ReconciliationCounts,
};
use crate::receipt::{GuardReceipt, StageReceipt};
use organelle_contracts::Batch;
use organelle_host::{CallContext, Host, OrganelleError};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;
use thiserror::Error;

/// Hard errors: abort the run. Per-check failures are `CheckOutcome`s,
/// not errors (see `CheckStatus::Failed`).
#[derive(Debug, Error)]
pub enum GuardError {
    #[error("CWD mismatch: the pipeline must run with CWD = run dir {expected}, current CWD is {actual} Fix: cd to the run dir shown as expected, then re-run the guard from there")]
    CwdMismatch { expected: String, actual: String },
    #[error("organelle error in {unit}: {detail} Fix: re-run the guard; if the unit keeps failing, check the unit inputs under the run dir")]
    Organelle {
        unit: &'static str,
        /// Debug-formatted at construction: OrganelleError does not
        /// implement std::error::Error, so thiserror cannot hold it
        /// as a #[source].
        detail: String,
    },
    #[error("host call failed (sc.{op}): {detail} Fix: check the host call inputs in the run dir, then re-run the guard")]
    HostCall { op: &'static str, detail: String },
    #[error("live DB missing for backup (WO-140 would create an empty one and back up nothing): {0} Fix: run the pipeline stages first so the live DB exists at <run_dir>/live-<manifest_hash>.sqlite, then re-run the guard")]
    LiveDbMissing(String),
    #[error("backup file missing after WO-140 reported success: {0} Fix: re-run the guard; if WO-140 keeps reporting success without a file, check the run dir permissions")]
    BackupMissing(String),
    #[error("malformed unit output ({unit}): {detail} Fix: re-run the guard; if the unit keeps emitting malformed output, check the unit inputs under the run dir")]
    MalformedOutput { unit: &'static str, detail: String },
    #[error("io error: {0} Fix: check the file path exists and is readable, then re-run the guard")]
    Io(String),
    #[error("json error: {0} Fix: fix the malformed JSON in the guard input file, then re-run the guard")]
    Json(String),
}

impl GuardError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            GuardError::CwdMismatch { .. } => "cd to the run dir shown as expected, then re-run the guard from there",
            GuardError::Organelle { .. } => "re-run the guard; if the unit keeps failing, check the unit inputs under the run dir",
            GuardError::HostCall { .. } => "check the host call inputs in the run dir, then re-run the guard",
            GuardError::LiveDbMissing(_) => "run the pipeline stages first so the live DB exists at <run_dir>/live-<manifest_hash>.sqlite, then re-run the guard",
            GuardError::BackupMissing(_) => "re-run the guard; if WO-140 keeps reporting success without a file, check the run dir permissions",
            GuardError::MalformedOutput { .. } => "re-run the guard; if the unit keeps emitting malformed output, check the unit inputs under the run dir",
            GuardError::Io(_) => "check the file path exists and is readable, then re-run the guard",
            GuardError::Json(_) => "fix the malformed JSON in the guard input file, then re-run the guard",
        })
    }
}

fn org_err(unit: &'static str, e: OrganelleError) -> GuardError {
    GuardError::Organelle { unit, detail: format!("{e:?}") }
}

/// Configuration for one guard run. All paths absolute; the run
/// timestamp is caller-supplied (deterministic replay — the flow never
/// reads the wall clock).
#[derive(Debug, Clone)]
pub struct GuardConfig {
    /// Run directory. CWD MUST equal this (WO-140's DB paths are
    /// process-relative). Created by `organelle_core_adapter::build_host`.
    pub run_dir: PathBuf,
    pub run_id: String,
    /// Run timestamp (unix seconds), used as `sealed_at`.
    pub sealed_at: i64,
    /// Named byte blobs for content safety (WO-132).
    pub contents: Vec<(String, Vec<u8>)>,
    /// Relative paths to validate (WO-131). Absolute paths are
    /// rejected by the unit itself (layer-1 rule).
    pub paths: Vec<String>,
    /// The receipt chain to verify (WO-134).
    pub receipts: Vec<Receipt>,
    /// Completeness counts (WO-136).
    pub counts: ReconciliationCounts,
    /// The batch to back up / drill (phase 13). The live DB must exist
    /// at `<run_dir>/live-<manifest_hash>.sqlite`.
    pub batch: Batch,
}

/// The honest status of one guard check. Only `Passed` asserts
/// anything; every other status names exactly why it does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CheckStatus {
    /// The check ran and passed.
    Passed,
    /// The check ran and failed (unsafe content, broken chain, gap).
    Failed,
    /// The unit is a Phase C rebuild stub (WO-133 echo, WO-145
    /// pass-through): composed as a typed interface, asserting nothing.
    Stub,
    /// The unit simulates (WO-143 restore): composed, asserting nothing.
    Simulated,
    /// The unit cannot run as wired (WO-142: execute hardcodes null
    /// extension versions and always fails loudly).
    Unavailable,
}

/// One guard check's outcome, sealed into the run receipt.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CheckOutcome {
    pub name: &'static str,
    pub wo: &'static str,
    pub status: CheckStatus,
    pub detail: String,
}

/// The guard run's verdict. `Pass` requires every check Passed —
/// unreachable while any stub/simulated/unavailable step is in the
/// path, by design: a guard that cannot check everything does not
/// claim a pass. (The WO-135 hole is closed — the checkpoint step is
/// real since the etl-native wiring; the remaining gaps are the
/// phase-13 stubs/simulations.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardVerdict {
    Pass,
    Fail,
    Incomplete,
}

/// The result of one guard run.
#[derive(Debug)]
pub struct GuardRun {
    pub checks: Vec<CheckOutcome>,
    pub verdict: GuardVerdict,
    pub receipt: GuardReceipt,
    /// WO-140's output batch (stage Published, receipt head = backup
    /// report id), when the backup step ran.
    pub backup_batch: Option<Batch>,
    /// WO-144's drill batch, when the drills step ran.
    pub drill_batch: Option<Batch>,
}

impl GuardRun {
    pub fn failed(&self) -> Vec<&CheckOutcome> {
        self.checks.iter().filter(|c| c.status == CheckStatus::Failed).collect()
    }
    pub fn gaps(&self) -> Vec<&CheckOutcome> {
        self.checks
            .iter()
            .filter(|c| {
                matches!(
                    c.status,
                    CheckStatus::Unavailable | CheckStatus::Simulated | CheckStatus::Stub
                )
            })
            .collect()
    }
}

fn verdict_of(checks: &[CheckOutcome]) -> GuardVerdict {
    if checks.iter().any(|c| c.status == CheckStatus::Failed) {
        return GuardVerdict::Fail;
    }
    if checks.iter().any(|c| {
        matches!(
            c.status,
            CheckStatus::Unavailable | CheckStatus::Simulated | CheckStatus::Stub
        )
    }) {
        return GuardVerdict::Incomplete;
    }
    GuardVerdict::Pass
}

/// Accumulates checks + their chained receipts.
struct RunAcc {
    checks: Vec<CheckOutcome>,
    receipts: Vec<StageReceipt>,
    prev_hash: String,
}

impl RunAcc {
    fn new() -> Self {
        RunAcc { checks: vec![], receipts: vec![], prev_hash: "genesis".to_string() }
    }

    fn push(
        &mut self,
        name: &'static str,
        wo: &'static str,
        status: CheckStatus,
        detail: String,
        records_in: u64,
        records_out: u64,
    ) {
        let output_hash = sha256_hex(
            serde_json::to_string(&serde_json::json!({
                "name": name,
                "status": format!("{status:?}"),
                "detail": detail,
            }))
            .unwrap_or_default()
            .as_bytes(),
        );
        self.receipts.push(StageReceipt::new(
            name,
            &self.prev_hash.clone(),
            &output_hash,
            records_in,
            records_out,
        ));
        self.prev_hash = output_hash;
        self.checks.push(CheckOutcome { name, wo, status, detail });
    }
}

fn text_of(unit: &'static str, v: &Value) -> Result<String, GuardError> {
    v.as_str().map(str::to_string).ok_or_else(|| GuardError::MalformedOutput {
        unit,
        detail: format!("expected Text output, got {v}"),
    })
}

fn batch_of(unit: &'static str, v: &Value) -> Result<Batch, GuardError> {
    serde_json::from_value(v.clone()).map_err(|e| GuardError::MalformedOutput {
        unit,
        detail: format!("expected Batch output: {e}"),
    })
}

/// Run the full guard flow: every check in assembly order, then seal
/// the run receipt.
pub fn run_guard(
    host: &Arc<Host>,
    config: &GuardConfig,
    ctx: &CallContext,
) -> Result<GuardRun, GuardError> {
    // Fail-closed CWD guard (INTEGRATION-NOTE.md §4, extended to WO-140).
    let cwd = std::env::current_dir()
        .map_err(|e| GuardError::Io(format!("current_dir: {e}")))?;
    let run_dir = config
        .run_dir
        .canonicalize()
        .map_err(|e| GuardError::Io(format!("run_dir canonicalize: {e}")))?;
    let cwd_canon = cwd
        .canonicalize()
        .map_err(|e| GuardError::Io(format!("cwd canonicalize: {e}")))?;
    if cwd_canon != run_dir {
        return Err(GuardError::CwdMismatch {
            expected: run_dir.display().to_string(),
            actual: cwd_canon.display().to_string(),
        });
    }

    let p12 = adapted_phase12();
    let p13 = adapted_phase13();
    let mut acc = RunAcc::new();

    step_threat_model(host, &p12, ctx, &mut acc)?;
    step_content_safety(host, &p12, ctx, config, &mut acc)?;
    step_path_safety(host, &p12, ctx, config, &mut acc)?;
    step_access_control(host, &p12, ctx, &mut acc)?;
    step_receipt_verification(host, &p12, ctx, config, &mut acc)?;
    step_checkpoint(host, ctx, config, &mut acc)?;
    step_completeness(host, &p12, ctx, config, &mut acc)?;

    let (backup_batch, drill_batch) =
        step_backup_chain(host, &p13, ctx, config, &mut acc)?;

    let verdict = verdict_of(&acc.checks);
    let receipt = GuardReceipt::seal(&config.run_id, acc.receipts, config.sealed_at);
    Ok(GuardRun { checks: acc.checks, verdict, receipt, backup_batch, drill_batch })
}

fn step_threat_model(
    host: &Arc<Host>,
    p12: &AdaptedPhase12,
    ctx: &CallContext,
    acc: &mut RunAcc,
) -> Result<(), GuardError> {
    let out = call_unit(&p12.threat_model, ctx, host.as_ref(), threat_model_input())
        .map_err(|e| org_err("wo130-threat-model", e))?;
    let text = text_of("wo130-threat-model", &out)?;
    let model = parse_threat_model(&text)
        .map_err(|e| GuardError::MalformedOutput { unit: "wo130-threat-model", detail: e })?;
    acc.push(
        "threat-model",
        "WO-130",
        CheckStatus::Passed,
        format!(
            "threat model loaded: {} assets, {} threats, {} mitigations",
            model.assets.len(),
            model.threats.len(),
            model.mitigations.len()
        ),
        0,
        1,
    );
    Ok(())
}

fn step_content_safety(
    host: &Arc<Host>,
    p12: &AdaptedPhase12,
    ctx: &CallContext,
    config: &GuardConfig,
    acc: &mut RunAcc,
) -> Result<(), GuardError> {
    let mut safe_count = 0u64;
    let mut failures: Vec<String> = Vec::new();
    for (name, bytes) in &config.contents {
        let out = call_unit(&p12.content_safety, ctx, host.as_ref(), bytes_to_safety_input(bytes))
            .map_err(|e| org_err("wo132-content-safety", e))?;
        let text = text_of("wo132-content-safety", &out)?;
        let verdict = parse_safety_verdict(&text)
            .map_err(|e| GuardError::MalformedOutput { unit: "wo132-content-safety", detail: e })?;
        if verdict.safe {
            safe_count += 1;
        } else {
            failures.push(format!(
                "{name}: unsafe ({} bytes, format {:?}, reasons: {})",
                verdict.byte_len,
                verdict.detected_format,
                verdict.reasons.join("; ")
            ));
        }
    }
    let status = if failures.is_empty() { CheckStatus::Passed } else { CheckStatus::Failed };
    let detail = if failures.is_empty() {
        format!("all {} content blobs safe", config.contents.len())
    } else {
        failures.join(" | ")
    };
    acc.push(
        "content-safety",
        "WO-132",
        status,
        detail,
        config.contents.len() as u64,
        safe_count,
    );
    Ok(())
}

fn step_path_safety(
    host: &Arc<Host>,
    p12: &AdaptedPhase12,
    ctx: &CallContext,
    config: &GuardConfig,
    acc: &mut RunAcc,
) -> Result<(), GuardError> {
    let mut ok_count = 0u64;
    let mut failures: Vec<String> = Vec::new();
    for path in &config.paths {
        let out = call_unit(&p12.path_safety, ctx, host.as_ref(), path_safety_input(path))
            .map_err(|e| org_err("wo131-path-safety", e))?;
        let check = parse_path_check(&out)
            .map_err(|e| GuardError::MalformedOutput { unit: "wo131-path-safety", detail: e })?;
        if check.ok {
            ok_count += 1;
        } else {
            failures.push(format!("{path}: {}", check.reason));
        }
    }
    let status = if failures.is_empty() { CheckStatus::Passed } else { CheckStatus::Failed };
    let detail = if failures.is_empty() {
        format!("all {} paths safe", config.paths.len())
    } else {
        failures.join(" | ")
    };
    acc.push("path-safety", "WO-131", status, detail, config.paths.len() as u64, ok_count);
    Ok(())
}

fn step_access_control(
    host: &Arc<Host>,
    p12: &AdaptedPhase12,
    ctx: &CallContext,
    acc: &mut RunAcc,
) -> Result<(), GuardError> {
    // WO-133 is an echo stub (Phase C rebuild). The flow calls it so
    // the typed interface stays exercised, and records the echo as a
    // stub — never as enforcement.
    let input = Value::String("etl.write,cas.write,ke.write".to_string());
    let out = call_unit(&p12.access_control, ctx, host.as_ref(), input)
        .map_err(|e| org_err("wo133-access-control", e))?;
    let echoed = text_of("wo133-access-control", &out)?;
    acc.push(
        "access-control",
        "WO-133",
        CheckStatus::Stub,
        format!("stub echo (Phase C rebuild pending): {echoed:?} — NOT enforcement"),
        1,
        1,
    );
    Ok(())
}

fn step_receipt_verification(
    host: &Arc<Host>,
    p12: &AdaptedPhase12,
    ctx: &CallContext,
    config: &GuardConfig,
    acc: &mut RunAcc,
) -> Result<(), GuardError> {
    let input = receipts_to_verification_input(&config.receipts)
        .map_err(|e| GuardError::Json(e))?;
    let out = call_unit(&p12.receipt_verification, ctx, host.as_ref(), input)
        .map_err(|e| org_err("wo134-receipt-verification", e))?;
    let text = text_of("wo134-receipt-verification", &out)?;
    let report = parse_verification_report(&text)
        .map_err(|e| GuardError::MalformedOutput { unit: "wo134-receipt-verification", detail: e })?;
    let status = if report.ok { CheckStatus::Passed } else { CheckStatus::Failed };
    let detail = if report.ok {
        format!("receipt chain verified: {} receipts", report.count)
    } else {
        format!(
            "receipt chain BROKEN at index {}: {}",
            report.count,
            report.reason.unwrap_or_default()
        )
    };
    acc.push(
        "receipt-verification",
        "WO-134",
        status,
        detail,
        config.receipts.len() as u64,
        report.count as u64,
    );
    Ok(())
}

/// Checkpoint ids become file names (`<store>/checkpoints/<id>.json`);
/// keep only file-name-safe characters.
fn sanitize_checkpoint_id(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

/// The signed-checkpoints step (WO-135, etl-native rebuild): build a
/// Merkle checkpoint over the guard's own check records accumulated
/// so far (one JSON leaf per check), sign it with the real Ed25519
/// wsign key via `sc.sign`, then verify it in the same step via
/// `sc.verify` (root recomputation + inclusion proof + detached
/// signature). A signed-but-unverifiable checkpoint is a Failed
/// check; a host that lacks `sc` is a hard error (fail-closed — the
/// caller must register checkpoints via
/// `adapters::register_checkpoints` before running the guard).
fn step_checkpoint(
    host: &Arc<Host>,
    ctx: &CallContext,
    config: &GuardConfig,
    acc: &mut RunAcc,
) -> Result<(), GuardError> {
    if acc.checks.is_empty() {
        return Err(GuardError::HostCall {
            op: "sign",
            detail: "no checks recorded before checkpoint step".to_string(),
        });
    }
    let leaves: Vec<String> = acc
        .checks
        .iter()
        .map(|c| serde_json::to_string(c).unwrap_or_default())
        .collect();
    let leaf_count = leaves.len() as u64;
    let checkpoint_id = sanitize_checkpoint_id(&format!("guard-{}", config.run_id));
    let out = host
        .call(
            ctx,
            "sc",
            "sign",
            serde_json::json!({
                "checkpoint_id": checkpoint_id,
                "leaves": leaves,
                "leaf_encoding": "text",
            }),
        )
        .map_err(|e| GuardError::HostCall { op: "sign", detail: format!("{e:?}") })?
        .output;
    let root = out["root"].as_str().unwrap_or("").to_string();
    let key_id = out["key_id"].as_str().unwrap_or("").to_string();
    let sig_hex = out["sig_hex"].as_str().unwrap_or("").to_string();
    let verify = host
        .call(
            ctx,
            "sc",
            "verify",
            serde_json::json!({ "checkpoint_id": checkpoint_id }),
        )
        .map_err(|e| GuardError::HostCall { op: "verify", detail: format!("{e:?}") })?
        .output;
    if verify["verified"].as_bool() != Some(true) {
        acc.push(
            "signed-checkpoints",
            "WO-135",
            CheckStatus::Failed,
            format!(
                "checkpoint {checkpoint_id} signed but failed verification: root_valid={} proof_valid={} signature_valid={}",
                verify["root_valid"], verify["proof_valid"], verify["signature_valid"]
            ),
            leaf_count,
            0,
        );
        return Ok(());
    }
    acc.push(
        "signed-checkpoints",
        "WO-135",
        CheckStatus::Passed,
        format!(
            "checkpoint {checkpoint_id}: root={root} leaves={leaf_count} key={key_id} sig={}... (verified)",
            sig_hex.chars().take(16).collect::<String>()
        ),
        leaf_count,
        leaf_count,
    );
    Ok(())
}

fn step_completeness(
    host: &Arc<Host>,
    p12: &AdaptedPhase12,
    ctx: &CallContext,
    config: &GuardConfig,
    acc: &mut RunAcc,
) -> Result<(), GuardError> {
    let input = counts_to_reconciliation_input(&config.counts).map_err(GuardError::Json)?;
    let out = call_unit(&p12.completeness, ctx, host.as_ref(), input)
        .map_err(|e| org_err("wo136-completeness", e))?;
    let text = text_of("wo136-completeness", &out)?;
    let report = parse_reconciliation_report(&text)
        .map_err(|e| GuardError::MalformedOutput { unit: "wo136-completeness", detail: e })?;
    let status = if report.reconciled { CheckStatus::Passed } else { CheckStatus::Failed };
    acc.push(
        "completeness",
        "WO-136",
        status,
        report.summary.clone(),
        report.discovered,
        report.accounted,
    );
    Ok(())
}

/// The phase-13 batch chain: backup → raw archive → extension checks →
/// restore → drills → recovery objectives. Returns the backup batch and
/// the drill batch for the run record.
fn step_backup_chain(
    host: &Arc<Host>,
    p13: &AdaptedPhase13,
    ctx: &CallContext,
    config: &GuardConfig,
    acc: &mut RunAcc,
) -> Result<(Option<Batch>, Option<Batch>), GuardError> {
    // WO-140 pre-check: fail closed on a missing live DB (the unit
    // would create an empty one and "back up" nothing).
    let live = live_db_path(&config.run_dir, &config.batch);
    if !live.exists() {
        return Err(GuardError::LiveDbMissing(live.display().to_string()));
    }
    let batch_v = serde_json::to_value(&config.batch).map_err(|e| GuardError::Json(e.to_string()))?;
    let out = call_unit(&p13.db_backup, ctx, host.as_ref(), batch_v)
        .map_err(|e| org_err("wo140-db-backup", e))?;
    let backup_batch = batch_of("wo140-db-backup", &out)?;
    let backup_path = backup_db_path(&config.run_dir, &config.batch);
    if !backup_path.exists() {
        return Err(GuardError::BackupMissing(backup_path.display().to_string()));
    }
    acc.push(
        "db-backup",
        "WO-140",
        CheckStatus::Passed,
        format!(
            "backup written to {} (stage {:?}, report head {})",
            backup_path.display(),
            backup_batch.stage,
            backup_batch.receipt_chain_head
        ),
        1,
        1,
    );

    // WO-141 raw archive backup (identity pass-through as wired).
    let batch_v =
        serde_json::to_value(&backup_batch).map_err(|e| GuardError::Json(e.to_string()))?;
    let out = call_unit(&p13.raw_archive_backup, ctx, host.as_ref(), batch_v)
        .map_err(|e| org_err("wo141-raw-archive", e))?;
    let archived = batch_of("wo141-raw-archive", &out)?;
    acc.push(
        "raw-archive-backup",
        "WO-141",
        CheckStatus::Passed,
        "batch reconciled (pass-through as wired; no CAS interaction in the unit)".to_string(),
        1,
        1,
    );

    // WO-142 extension checks: execute ALWAYS fails as wired (null
    // versions hardcoded). The attempt is recorded as Unavailable —
    // the run does not abort on a unit that cannot run.
    let batch_v = serde_json::to_value(&archived).map_err(|e| GuardError::Json(e.to_string()))?;
    match call_unit(&p13.extension_checks, ctx, host.as_ref(), batch_v) {
        Ok(_) => acc.push(
            "extension-compatibility",
            "WO-142",
            CheckStatus::Passed,
            "extension check passed (unit changed: it no longer fails loudly — see adapters test)".to_string(),
            1,
            1,
        ),
        Err(e) => acc.push(
            "extension-compatibility",
            "WO-142",
            CheckStatus::Unavailable,
            format!("unit cannot run as wired (execute hardcodes null extension versions): {e:?}"),
            1,
            0,
        ),
    }

    // WO-143 restore command (simulated = identity pass-through).
    let batch_v = serde_json::to_value(&archived).map_err(|e| GuardError::Json(e.to_string()))?;
    let out = call_unit(&p13.restore_command, ctx, host.as_ref(), batch_v)
        .map_err(|e| org_err("wo143-restore", e))?;
    let restored = batch_of("wo143-restore", &out)?;
    acc.push(
        "restore-command",
        "WO-143",
        CheckStatus::Simulated,
        "restore simulated (Phase C rebuild pending): batch returned unchanged".to_string(),
        1,
        1,
    );

    // WO-144 restore drills (legitimate COMPOSE harness).
    let batch_v = serde_json::to_value(&restored).map_err(|e| GuardError::Json(e.to_string()))?;
    let out = call_unit(&p13.restore_drills, ctx, host.as_ref(), batch_v)
        .map_err(|e| org_err("wo144-restore-drills", e))?;
    let drill_batch = batch_of("wo144-restore-drills", &out)?;
    acc.push(
        "restore-drills",
        "WO-144",
        CheckStatus::Passed,
        format!(
            "drill plan batch {} (3 scenarios: full/partial/publish restore)",
            drill_batch.batch_id
        ),
        1,
        1,
    );

    // WO-145 recovery objectives (pass-through stub; keyword sniffing
    // deferred to Phase C).
    let batch_v =
        serde_json::to_value(&drill_batch).map_err(|e| GuardError::Json(e.to_string()))?;
    let _out = call_unit(&p13.recovery_objectives, ctx, host.as_ref(), batch_v)
        .map_err(|e| org_err("wo145-recovery-objectives", e))?;
    acc.push(
        "recovery-objectives",
        "WO-145",
        CheckStatus::Stub,
        "pass-through (Phase C rebuild pending: keyword sniffing is not a parser)".to_string(),
        1,
        1,
    );

    Ok((Some(backup_batch), Some(drill_batch)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{adapted_phase13, register_checkpoints};
    use std::path::PathBuf;
    use std::sync::Mutex;

    /// Serial guard for tests that change the process working
    /// directory (CWD is process-global; WO-140 writes relative paths).
    static CWD_LOCK: Mutex<()> = Mutex::new(());

    struct CwdGuard {
        prev: PathBuf,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl CwdGuard {
        fn enter(dir: &PathBuf) -> Self {
            let lock = CWD_LOCK.lock().unwrap();
            let prev = std::env::current_dir().unwrap();
            std::env::set_current_dir(dir).unwrap();
            CwdGuard { prev, _lock: lock }
        }
    }

    impl Drop for CwdGuard {
        fn drop(&mut self) {
            let _ = std::env::set_current_dir(&self.prev);
        }
    }

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("etl_guard_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_batch() -> Batch {
        Batch {
            batch_id: "guard-b1".into(),
            stage: organelle_contracts::Stage::Staged,
            manifest_hash: "guardmanifest".into(),
            receipt_chain_head: "rh".into(),
        }
    }

    /// Create a real live DB with one table + rows at the WO-140 path.
    fn stage_live_db(run_dir: &PathBuf, batch: &Batch) {
        let path = live_db_path(run_dir, batch);
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT);
             INSERT INTO t (v) VALUES ('a'), ('b'), ('c');",
        )
        .unwrap();
    }

    fn test_config(run_dir: &PathBuf, batch: Batch) -> GuardConfig {
        // A valid 3-receipt chain (r0 -> r1 -> r2).
        let r0 = Receipt::new("r0", "a", "");
        let r1 = Receipt::new("r1", "b", &r0.hash);
        let r2 = Receipt::new("r2", "c", &r1.hash);
        GuardConfig {
            run_dir: run_dir.clone(),
            run_id: "run-guard-1".to_string(),
            sealed_at: 1_763_000_000,
            contents: vec![
                ("hello.txt".to_string(), b"hello guard\n".to_vec()),
                ("notes.txt".to_string(), b"second file\n".to_vec()),
            ],
            paths: vec!["cas/ab/cd".to_string(), "staging/db.sqlite".to_string()],
            receipts: vec![r0, r1, r2],
            counts: ReconciliationCounts {
                discovered: 10,
                indexed: 4,
                pending: 2,
                blocked: 1,
                skipped: 1,
                quarantined: 1,
                failed: 1,
                missing_records: vec![],
            },
            batch,
        }
    }

    fn test_host(run_dir: &PathBuf) -> Arc<Host> {
        let host = organelle_core_adapter::build_host(run_dir).expect("build host");
        register_checkpoints(&host, run_dir).expect("register sc");
        host
    }

    #[test]
    fn guard_run_end_to_end_incomplete_with_stubs() {
        let run_dir = unique_temp_dir("flow");
        let batch = test_batch();
        stage_live_db(&run_dir, &batch);
        let config = test_config(&run_dir, batch);
        let host = test_host(&run_dir);
        let _guard = CwdGuard::enter(&run_dir);
        let run = run_guard(&host, &config, &organelle_core_adapter::flow_context()).expect("guard runs");
        // 13 checks: 12 units + the WO-135 signed checkpoint (real).
        assert_eq!(run.checks.len(), 13);
        assert!(run.failed().is_empty(), "no check failed: {:?}", run.failed());
        // Verdict is Incomplete (stubs + simulated + unavailable) —
        // the WO-135 hole is closed, but the phase-13 stubs remain.
        assert_eq!(run.verdict, GuardVerdict::Incomplete);
        assert!(run.receipt.verify(), "run receipt verifies");
        assert_eq!(run.receipt.receipts.len(), 13);
        // The checkpoint is real: Passed, with a Merkle root + key id
        // in the detail, and the checkpoint file exists on disk.
        let ckpt = run
            .checks
            .iter()
            .find(|c| c.wo == "WO-135")
            .expect("WO-135 checkpoint check present");
        assert_eq!(ckpt.status, CheckStatus::Passed);
        assert!(ckpt.detail.contains("root="), "{}", ckpt.detail);
        assert!(ckpt.detail.contains("(verified)"), "{}", ckpt.detail);
        let ckpt_path = run_dir.join("checkpoints").join("guard-run-guard-1.json");
        assert!(ckpt_path.exists(), "checkpoint file written");
        assert!(
            run_dir.join("checkpoints").join("guard-run-guard-1.json.sig").exists(),
            "detached Ed25519 signature written"
        );
        // The backup file exists and holds the fixture rows.
        let backup_path = backup_db_path(&run_dir, &config.batch);
        assert!(backup_path.exists());
        let conn = rusqlite::Connection::open(&backup_path).unwrap();
        let count: i64 =
            conn.query_row("SELECT COUNT(*) FROM t", [], |r| r.get(0)).unwrap();
        assert_eq!(count, 3);
        // Backup batch is Published; drill batch carries the plan.
        let bb = run.backup_batch.as_ref().expect("backup batch");
        assert_eq!(bb.stage, organelle_contracts::Stage::Published);
        assert_eq!(bb.receipt_chain_head.len(), 64);
        let db = run.drill_batch.as_ref().expect("drill batch");
        assert!(db.batch_id.ends_with("-drills"), "{}", db.batch_id);
        // Extension checks recorded Unavailable (WO-142 always fails).
        let xc = run.checks.iter().find(|c| c.wo == "WO-142").unwrap();
        assert_eq!(xc.status, CheckStatus::Unavailable);
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn checkpoint_fails_closed_without_sc_registered() {
        let run_dir = unique_temp_dir("nosc");
        let batch = test_batch();
        stage_live_db(&run_dir, &batch);
        let config = test_config(&run_dir, batch);
        // Host WITHOUT sc registered: the checkpoint step must fail
        // the run (hard error), never silently skip the checkpoint.
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let _guard = CwdGuard::enter(&run_dir);
        let err = run_guard(&host, &config, &organelle_core_adapter::flow_context()).unwrap_err();
        assert!(
            matches!(err, GuardError::HostCall { op: "sign", .. }),
            "expected HostCall(sign) hard error, got {err}"
        );
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn unsafe_content_and_broken_chain_fail_the_run() {
        let run_dir = unique_temp_dir("fail");
        let batch = test_batch();
        stage_live_db(&run_dir, &batch);
        let mut config = test_config(&run_dir, batch);
        // NUL byte → unsafe.
        config.contents.push(("bad.bin".to_string(), b"ab\0cd".to_vec()));
        // Traversal → unsafe path.
        config.paths.push("../etc/passwd".to_string());
        // Tamper the chain: change r1's payload without re-hashing.
        config.receipts[1].payload = "tampered".to_string();
        // Break the counts: discovered 10, accounted 9.
        config.counts.failed = 0;
        let host = test_host(&run_dir);
        let _guard = CwdGuard::enter(&run_dir);
        let run = run_guard(&host, &config, &organelle_core_adapter::flow_context()).expect("guard runs");
        assert_eq!(run.verdict, GuardVerdict::Fail);
        let failed_wos: Vec<&str> = run.failed().iter().map(|c| c.wo).collect();
        assert!(failed_wos.contains(&"WO-132"), "{failed_wos:?}");
        assert!(failed_wos.contains(&"WO-131"), "{failed_wos:?}");
        assert!(failed_wos.contains(&"WO-134"), "{failed_wos:?}");
        assert!(failed_wos.contains(&"WO-136"), "{failed_wos:?}");
        assert!(run.receipt.verify(), "receipt verifies even on a failed run");
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn cwd_guard_rejects_wrong_directory() {
        let run_dir = unique_temp_dir("cwd");
        let batch = test_batch();
        stage_live_db(&run_dir, &batch);
        let config = test_config(&run_dir, batch);
        let host = test_host(&run_dir);
        // No CwdGuard: CWD is the cargo test working dir, not run_dir.
        let err = run_guard(&host, &config, &organelle_core_adapter::flow_context()).unwrap_err();
        assert!(matches!(err, GuardError::CwdMismatch { .. }), "got {err}");
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn missing_live_db_fails_closed() {
        let run_dir = unique_temp_dir("nolivedb");
        let batch = test_batch();
        // Deliberately NOT staging the live DB: WO-140 would create an
        // empty one and back up nothing — the flow must refuse.
        let config = test_config(&run_dir, batch);
        let host = test_host(&run_dir);
        let _guard = CwdGuard::enter(&run_dir);
        let err = run_guard(&host, &config, &organelle_core_adapter::flow_context()).unwrap_err();
        assert!(matches!(err, GuardError::LiveDbMissing(_)), "got {err}");
        // And no empty live DB was created by the refusal path.
        assert!(!live_db_path(&run_dir, &config.batch).exists());
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn wo140_denies_without_etl_write_and_executes_with_it() {
        let run_dir = unique_temp_dir("wo140auth");
        let batch = test_batch();
        stage_live_db(&run_dir, &batch);
        let _guard = CwdGuard::enter(&run_dir);
        let adapters = adapted_phase13();
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let batch_v = serde_json::to_value(&batch).unwrap();
        let denied = call_unit(
            &adapters.db_backup,
            &organelle_core_adapter::read_context(),
            host.as_ref(),
            batch_v.clone(),
        );
        assert!(denied.is_err(), "WO-140 without etl.write must deny");
        let ok = call_unit(&adapters.db_backup, &organelle_core_adapter::flow_context(), host.as_ref(), batch_v);
        assert!(ok.is_ok(), "WO-140 with etl.write executes: {ok:?}");
        assert!(backup_db_path(&run_dir, &batch).exists());
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_guard_errors() -> Vec<GuardError> {
        vec![
            GuardError::CwdMismatch {
                expected: "/run".to_string(),
                actual: "/elsewhere".to_string(),
            },
            GuardError::Organelle { unit: "u1", detail: "boom".to_string() },
            GuardError::HostCall { op: "sign", detail: "boom".to_string() },
            GuardError::LiveDbMissing("/run/live-x.sqlite".to_string()),
            GuardError::BackupMissing("/run/backup.sqlite".to_string()),
            GuardError::MalformedOutput { unit: "u1", detail: "boom".to_string() },
            GuardError::Io("io boom".to_string()),
            GuardError::Json("json boom".to_string()),
        ]
    }

    #[test]
    fn guard_error_suggestion_present() {
        for e in all_guard_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn guard_error_display_has_fix() {
        for e in all_guard_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
