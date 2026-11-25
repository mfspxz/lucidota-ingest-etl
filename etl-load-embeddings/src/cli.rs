//! `etl-load-embeddings` CLI — thin clap wrapper over the loader library.
//!
//! This module is the single implementation behind both the
//! `etl-load-embeddings` shim binary and the `chimney
//! etl-load-embeddings` subcommand: same [`Args`], same [`run`], so
//! the two invocations cannot drift apart.
//!
//! - `--max-provider-bytes` caps any single provider-output read
//!   (whole manifest/model file, or one line of a provider output
//!   file). Default 64 MiB (67108864); an oversized read fails
//!   cleanly with a bounded-read error, never OOMs (C2).
//! - No `--provider`/`--model` = mixed mode: per-row model governs
//!   (manifest cross-check or row field; FB7).
//! - `--provider` selects the canonical table row by provider key
//!   (`gemini`, `mistral`, `cohere`, `nvidia`, `cloudflare`, ...);
//!   `--model` selects by exact model string (the only way to select
//!   nemotron-3 or a non-default CF model as the configured model).
//! - `--config` / `--dims` override the table values and must still agree
//!   with the table (validate fails closed on mismatch).
//! - NO DEFAULT_FILES (H6): zero positional inputs is a usage error
//!   (exit 2). The canonical DB is DENYLISTED (exit 2, refusing).
//! - Staged promotion (CHIMNEY 10/10 E8, the DEFAULT): the load
//!   runs against a staging copy of `--db` and promotes by atomic
//!   rename only on success — a bad run cannot corrupt prod.
//!   `--direct` runs the legacy direct load against prod.
//!   `--no-promote` stages + loads but stops before promotion (the
//!   staging file is kept for inspection; promote later with
//!   `--promote-run`). `--promote-run <RUN_ID>` / `--rollback-run
//!   <RUN_ID>` promote / roll back without loading (no inputs).
//!   `--run-id` names the promotion run (default: generated).
//!   Read-only modes (no inputs, no mutation): `--plan-run
//!   <RUN_ID>` prints the dry-run promotion plan for a staged
//!   run; `--verify-run <RUN_ID>` prints the post-promotion
//!   audit and exits 1 when it fails; `--list-promotions`
//!   prints the ledger's run ids in promotion order.

use crate::{
    begin_stage, discard_stage, generate_run_id, is_canonical_db, list_promotion_run_ids,
    load_embeddings, plan_promotion, promote, rollback, validate_run_id, verify_promotion,
    ConfigError, LoadConfig, LoadError, LoadReport,
};
use clap::Parser;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Load pre-computed embeddings into the working-copy SQLite DB
/// (FB3 + FB6-U3 CF dims + FB7 per-row model identity + FB8
/// cross-model dedup).
#[derive(Debug, Parser)]
#[command(
    name = "etl-load-embeddings",
    version,
    about,
    after_help = "Example:\n  etl-load-embeddings --db state.sqlite --provider nvidia out1.jsonl out2.jsonl\n  etl-load-embeddings --db state.sqlite --promote-run run-2026-11-19-01\n  etl-load-embeddings --db state.sqlite --rollback-run run-2026-11-19-01\n  etl-load-embeddings --db state.sqlite --plan-run run-2026-11-19-01\n  etl-load-embeddings --db state.sqlite --verify-run run-2026-11-19-01\n  etl-load-embeddings --db state.sqlite --list-promotions"
)]
pub struct Args {
    /// Working-copy SQLite DB to load into (the canonical DB is refused).
    #[arg(long)]
    pub db: PathBuf,

    /// Select the canonical table row by provider key
    /// (gemini, mistral, cohere, nvidia, cloudflare, ...).
    #[arg(long, conflicts_with = "model")]
    pub provider: Option<String>,

    /// Select by exact model string (the only way to select
    /// nemotron-3 or a non-default CF model as the configured model).
    #[arg(long)]
    pub model: Option<String>,

    /// Override the table's config value (must still agree with the table).
    #[arg(long)]
    pub config: Option<String>,

    /// Override the table's dims value (must still agree with the table).
    #[arg(long)]
    pub dims: Option<usize>,

    /// Input-text file(s) for the input-text proof (repeatable).
    #[arg(long)]
    pub input_text: Vec<PathBuf>,

    /// Created-at timestamp recorded on the load.
    #[arg(long)]
    pub created_at: Option<String>,

    /// Boundary manifest (FB7 cross-check) path.
    #[arg(long)]
    pub manifest: Option<PathBuf>,

    /// Directory for rejected rows.
    #[arg(long)]
    pub rejected_dir: Option<PathBuf>,

    /// Rows per DB batch.
    #[arg(long)]
    pub batch_size: Option<usize>,

    /// Cap (bytes) for any single provider-output read; default 67108864.
    #[arg(long)]
    pub max_provider_bytes: Option<u64>,

    /// Schema-drift mode override for one contract (repeatable):
    /// `--drift-mode embedding=warn`. Modes: `freeze` (reject, the
    /// default), `warn` (accept + record the drift in the run's drift
    /// report), `absorb` (accept + record + write a contract-bump
    /// proposal — a written artifact, never an auto-bump). An
    /// unknown contract name or mode is a usage error.
    #[arg(long, value_name = "CONTRACT=MODE")]
    pub drift_mode: Vec<String>,

    /// Integrity gate (KPX-193): halt the load when the post-load
    /// orphan-embeddings delta exceeds N. Default 0 (strictest).
    #[arg(long)]
    pub max_orphan_embeddings: Option<i64>,

    /// Integrity gate (KPX-193): halt the load when the post-load
    /// wrong-dims provenance delta exceeds N. Default 0 (strictest).
    #[arg(long)]
    pub max_wrong_dims: Option<i64>,

    /// Integrity gate (KPX-193): halt the load when the post-load
    /// wrong-blob-bytes provenance delta exceeds N. Default 0.
    #[arg(long)]
    pub max_wrong_blob_bytes: Option<i64>,

    /// Load directly against prod, bypassing staging (legacy
    /// behavior). Conflicts with --run-id and --no-promote.
    #[arg(long)]
    pub direct: bool,

    /// Name the promotion run (1-128 chars of letters, digits, '.',
    /// '_' or '-'). Default: generated (`run-<pid>-<nanos>`).
    /// Only for staged loads; conflicts with --direct.
    #[arg(long, value_name = "RUN_ID")]
    pub run_id: Option<String>,

    /// Stage + load, but stop before promotion: the staging file
    /// is kept for inspection; promote later with --promote-run.
    /// Only for staged loads; conflicts with --direct,
    /// --promote-run, and --rollback-run.
    #[arg(long)]
    pub no_promote: bool,

    /// Promote an existing staging file for RUN_ID, without
    /// loading. Takes no input files. Conflicts with
    /// --rollback-run and --no-promote.
    #[arg(long, value_name = "RUN_ID")]
    pub promote_run: Option<String>,

    /// Roll back a promoted run RUN_ID, without loading: restore
    /// prod to its pre-promotion bytes. Takes no input files.
    /// Conflicts with --promote-run and --no-promote.
    #[arg(long, value_name = "RUN_ID")]
    pub rollback_run: Option<String>,

    /// Print the dry-run promotion plan for a staged run RUN_ID,
    /// without loading and without mutating anything: staging
    /// divergence, counts, backup presence. Takes no input
    /// files. Conflicts with the other no-input modes and with
    /// --no-promote.
    #[arg(long, value_name = "RUN_ID")]
    pub plan_run: Option<String>,

    /// Print the post-promotion audit for RUN_ID, without loading
    /// and without mutating anything: ledger row, backup hash,
    /// live-vs-ledger counts. Exits 1 when the audit fails (the
    /// JSON report is still printed). Takes no input files.
    /// Conflicts with the other no-input modes and with
    /// --no-promote.
    #[arg(long, value_name = "RUN_ID")]
    pub verify_run: Option<String>,

    /// Print the promotion ledger's run ids in promotion order
    /// (JSON array), without loading and without mutating
    /// anything. Takes no input files. Conflicts with the other
    /// no-input modes and with --no-promote.
    #[arg(long)]
    pub list_promotions: bool,

    /// Provider output JSONL files to load (at least one, unless
    /// a no-input mode is given: --promote-run / --rollback-run /
    /// --plan-run / --verify-run / --list-promotions, which take
    /// none). Required-ness is enforced in run(), not by clap,
    /// because the no-input modes take no inputs.
    pub inputs: Vec<PathBuf>,
}

fn usage_error(msg: &str) -> ExitCode {
    eprintln!("error: {msg}");
    ExitCode::from(2)
}

/// Pick the base load config from --provider / --model. Both set is a
/// usage error (C9: clap's conflicts_with enforces it on the CLI path,
/// but run() is also callable as a library fn — a conflict is a typed
/// error, never a panic).
fn select_config(provider: &Option<String>, model: &Option<String>) -> Result<LoadConfig, ConfigError> {
    match (provider, model) {
        (Some(p), None) => LoadConfig::for_provider(p),
        (None, Some(m)) => LoadConfig::for_model(m),
        (None, None) => Ok(LoadConfig::mixed()),
        (Some(_), Some(_)) => Err(ConfigError::Usage(
            "--provider and --model conflict: pass at most one".to_string(),
        )),
    }
}

/// Print the full report JSON + elapsed seconds (the final print:
/// Python rounds seconds to 1 decimal; the report itself carries
/// every count). Shared by the direct and staged load paths so the
/// two cannot drift apart.
fn print_report(report: LoadReport, started: std::time::Instant) -> ExitCode {
    let seconds = started.elapsed().as_secs_f64();
    match serde_json::to_string(&report) {
        Ok(json) => {
            // The final report quotes provenance reasons and
            // file paths: scrubbed before print (C1).
            println!("{}", etl_scrub::scrub(&json));
            eprintln!("seconds: {:.1}", (seconds * 10.0).round() / 10.0);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: cannot serialize report: {e}");
            ExitCode::from(1)
        }
    }
}

/// Map a load error to its exit code (the pre-E8 mapping,
/// unchanged): config errors are usage errors (exit 2),
/// everything else is a run failure (exit 1).
fn load_error_exit(e: LoadError) -> ExitCode {
    match e {
        LoadError::Config(msg) => {
            eprintln!("error: config: {}", etl_scrub::scrub(&msg));
            ExitCode::from(2)
        }
        e => {
            eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
            ExitCode::from(1)
        }
    }
}

/// The legacy direct load: open prod and load into it. Only
/// reachable via `--direct` (E8 made staged the default).
fn run_direct(cfg: &LoadConfig) -> ExitCode {
    let mut conn = match rusqlite::Connection::open(&cfg.db_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!(
                "error: cannot open db {}: {}",
                etl_scrub::scrub(&cfg.db_path.display().to_string()),
                etl_scrub::scrub(&e.to_string())
            );
            return ExitCode::from(1);
        }
    };
    let started = std::time::Instant::now();
    match load_embeddings(cfg, &mut conn) {
        Ok(report) => print_report(report, started),
        Err(e) => load_error_exit(e),
    }
}

/// The staged load (E8 default): stage prod, load into staging,
/// promote on success. A failed load discards staging — prod is
/// untouched. A failed promotion keeps staging for the operator
/// (inspect / retry with --promote-run) — the load already
/// succeeded, so discarding its work would destroy evidence.
fn run_staged(
    cfg: &LoadConfig,
    prod_path: &Path,
    run_id_arg: Option<String>,
    no_promote: bool,
) -> ExitCode {
    let run_id = run_id_arg.unwrap_or_else(generate_run_id);
    let staging = match begin_stage(prod_path, &run_id) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
            return ExitCode::from(1);
        }
    };
    let mut staged_cfg = cfg.clone();
    staged_cfg.db_path = staging.clone();
    // Re-validate against the staging path (practically
    // unreachable — the prod config validated and the staging
    // file exists — but fail closed, and discard staging first).
    if let Err(e) = staged_cfg.validate() {
        let _ = discard_stage(&staging);
        eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
        return ExitCode::from(2);
    }
    let mut conn = match rusqlite::Connection::open(&staging) {
        Ok(c) => c,
        Err(e) => {
            let _ = discard_stage(&staging);
            eprintln!(
                "error: cannot open staging db {}: {}",
                etl_scrub::scrub(&staging.display().to_string()),
                etl_scrub::scrub(&e.to_string())
            );
            return ExitCode::from(1);
        }
    };
    let started = std::time::Instant::now();
    match load_embeddings(&staged_cfg, &mut conn) {
        Ok(report) => {
            // Close the staging connection before any rename.
            drop(conn);
            if no_promote {
                eprintln!(
                    "staged load complete (not promoted): staging file at {}",
                    etl_scrub::scrub(&staging.display().to_string())
                );
                eprintln!(
                    "promote with: etl-load-embeddings --db {} --promote-run {}",
                    etl_scrub::scrub(&prod_path.display().to_string()),
                    run_id
                );
                return print_report(report, started);
            }
            match promote(prod_path, &run_id) {
                Ok(outcome) => {
                    eprintln!(
                        "promoted run {} ({} embeddings, {} watermarks); backup at {}",
                        outcome.run_id,
                        outcome.embeddings_count,
                        outcome.watermark_count,
                        etl_scrub::scrub(&outcome.backup_path.display().to_string())
                    );
                    print_report(report, started)
                }
                Err(e) => {
                    eprintln!(
                        "error: load succeeded but promotion failed: {}",
                        etl_scrub::scrub(&e.to_string())
                    );
                    eprintln!(
                        "staging file kept at {} for inspection; retry with --promote-run {}",
                        etl_scrub::scrub(&staging.display().to_string()),
                        run_id
                    );
                    ExitCode::from(1)
                }
            }
        }
        Err(e) => {
            drop(conn);
            // Discard staging: the failed run leaves prod
            // byte-identical. A discard failure warns — it must
            // never mask the load error itself.
            if let Err(d) = discard_stage(&staging) {
                eprintln!(
                    "warning: could not discard staging file {}: {}",
                    etl_scrub::scrub(&staging.display().to_string()),
                    etl_scrub::scrub(&d.to_string())
                );
            }
            load_error_exit(e)
        }
    }
}

pub fn run(args: Args) -> ExitCode {
    let Args {
        db: db_path,
        provider,
        model,
        config: config_override,
        dims: dims_override,
        input_text,
        created_at,
        manifest,
        rejected_dir,
        batch_size,
        max_provider_bytes,
        drift_mode,
        max_orphan_embeddings,
        max_wrong_dims,
        max_wrong_blob_bytes,
        direct,
        run_id: run_id_arg,
        no_promote,
        promote_run,
        rollback_run,
        plan_run,
        verify_run,
        list_promotions,
        inputs,
    } = args;

    if let Some(n) = max_provider_bytes {
        if n == 0 {
            return usage_error(
                "--max-provider-bytes requires a positive integer value (bytes; default 67108864)",
            );
        }
    }

    // Mode validation (E8): usage errors, exit 2. run() is also
    // callable as a library fn, so these are enforced here, not
    // only by clap's conflicts_with.
    //
    // The no-input modes (promote / rollback / plan / verify /
    // list) are mutually exclusive: at most one per invocation.
    let no_input_mode = promote_run.is_some()
        || rollback_run.is_some()
        || plan_run.is_some()
        || verify_run.is_some()
        || list_promotions;
    let mode_count = [
        promote_run.is_some(),
        rollback_run.is_some(),
        plan_run.is_some(),
        verify_run.is_some(),
        list_promotions,
    ]
    .iter()
    .filter(|b| **b)
    .count();
    if mode_count > 1 {
        return usage_error(
            "--promote-run, --rollback-run, --plan-run, --verify-run, and --list-promotions conflict: pass at most one",
        );
    }
    if direct && no_promote {
        return usage_error(
            "--direct and --no-promote conflict: --no-promote only applies to staged loads",
        );
    }
    if direct && run_id_arg.is_some() {
        return usage_error(
            "--direct and --run-id conflict: --run-id only applies to staged loads",
        );
    }
    if no_promote && no_input_mode {
        return usage_error(
            "--no-promote conflicts with --promote-run / --rollback-run / --plan-run / --verify-run / --list-promotions: it only applies to a staged load",
        );
    }
    if let Some(id) = promote_run
        .as_ref()
        .or(rollback_run.as_ref())
        .or(plan_run.as_ref())
        .or(verify_run.as_ref())
    {
        if let Err(e) = validate_run_id(id) {
            return usage_error(&e.to_string());
        }
    }
    if no_input_mode && !inputs.is_empty() {
        return usage_error(
            "--promote-run / --rollback-run / --plan-run / --verify-run / --list-promotions take no input files: they operate on an existing staging file / backup / ledger, not a load",
        );
    }
    if let Some(id) = run_id_arg.as_ref() {
        if let Err(e) = validate_run_id(id) {
            return usage_error(&e.to_string());
        }
    }
    if !no_input_mode && inputs.is_empty() {
        return usage_error("no input files supplied (zero positional inputs is a usage error)");
    }

    // Canonical-DB denylist (WO-FB3): refuse before opening anything.
    // Applies to promote/rollback too — neither may touch canonical.
    // The read-only modes go through the same gate: a plan/verify/
    // list against the canonical DB is refused outright, not
    // silently allowed past the denylist.
    if is_canonical_db(&db_path) {
        eprintln!(
            "error: refusing to write the canonical DB: {}",
            etl_scrub::scrub(&db_path.display().to_string())
        );
        return ExitCode::from(2);
    }

    // Promote-only mode: no load, no config needed.
    if let Some(run_id) = promote_run {
        return match promote(&db_path, &run_id) {
            Ok(outcome) => match serde_json::to_string(&outcome) {
                Ok(json) => {
                    println!("{}", etl_scrub::scrub(&json));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: cannot serialize promotion outcome: {e}");
                    ExitCode::from(1)
                }
            },
            Err(e) => {
                eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
                ExitCode::from(1)
            }
        };
    }

    // Rollback-only mode: no load, no config needed.
    if let Some(run_id) = rollback_run {
        return match rollback(&db_path, &run_id) {
            Ok(outcome) => match serde_json::to_string(&outcome) {
                Ok(json) => {
                    println!("{}", etl_scrub::scrub(&json));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: cannot serialize rollback outcome: {e}");
                    ExitCode::from(1)
                }
            },
            Err(e) => {
                eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
                ExitCode::from(1)
            }
        };
    }

    // Plan-only mode: dry-run preflight, no load, no config, no
    // mutation. Prints the plan JSON; a refusal (already
    // promoted, no staging file, non-empty sidecar) is a run
    // failure, exit 1.
    if let Some(run_id) = plan_run {
        return match plan_promotion(&db_path, &run_id) {
            Ok(report) => match serde_json::to_string(&report) {
                Ok(json) => {
                    println!("{}", etl_scrub::scrub(&json));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: cannot serialize promotion plan: {e}");
                    ExitCode::from(1)
                }
            },
            Err(e) => {
                eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
                ExitCode::from(1)
            }
        };
    }

    // Verify-only mode: post-promotion audit, no load, no config,
    // no mutation. Prints the verification JSON either way; a
    // FAILED audit is exit 1 (the report is the evidence), an
    // infra failure (missing prod, unreadable DB) is exit 1 too.
    if let Some(run_id) = verify_run {
        return match verify_promotion(&db_path, &run_id) {
            Ok(verification) => {
                let passed = verification.passed;
                match serde_json::to_string(&verification) {
                    Ok(json) => {
                        println!("{}", etl_scrub::scrub(&json));
                        if passed {
                            ExitCode::SUCCESS
                        } else {
                            eprintln!(
                                "error: promotion verification failed for run {run_id} (see the report above)"
                            );
                            ExitCode::from(1)
                        }
                    }
                    Err(e) => {
                        eprintln!("error: cannot serialize promotion verification: {e}");
                        ExitCode::from(1)
                    }
                }
            }
            Err(e) => {
                eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
                ExitCode::from(1)
            }
        };
    }

    // List-only mode: the ledger's run ids in promotion order,
    // no load, no config, no mutation. Prints a JSON array.
    if list_promotions {
        return match list_promotion_run_ids(&db_path) {
            Ok(run_ids) => match serde_json::to_string(&run_ids) {
                Ok(json) => {
                    println!("{}", etl_scrub::scrub(&json));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: cannot serialize promotion list: {e}");
                    ExitCode::from(1)
                }
            },
            Err(e) => {
                eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
                ExitCode::from(1)
            }
        };
    }

    let mut cfg: LoadConfig = match select_config(&provider, &model) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
            return ExitCode::from(2);
        }
    };
    if let Some(c) = config_override {
        cfg.config = Some(c);
    }
    if let Some(d) = dims_override {
        cfg.dims = d;
    }
    let prod_path = db_path.clone();
    cfg.db_path = db_path;
    cfg.input_files = inputs;
    cfg.input_text_files = input_text;
    if let Some(ts) = created_at {
        cfg.created_at = ts;
    }
    cfg.manifest_path = manifest;
    if let Some(dir) = rejected_dir {
        cfg.rejected_dir = dir;
    }
    if let Some(n) = batch_size {
        cfg.batch_size = n;
    }
    if let Some(n) = max_provider_bytes {
        cfg.max_provider_bytes = n;
    }
    // Integrity-gate thresholds (KPX-193): caller-set, no presets —
    // an unset flag leaves the strictest default (0) in force.
    if let Some(n) = max_orphan_embeddings {
        cfg.integrity_thresholds.max_orphan_embeddings = n;
    }
    if let Some(n) = max_wrong_dims {
        cfg.integrity_thresholds.max_wrong_dims = n;
    }
    if let Some(n) = max_wrong_blob_bytes {
        cfg.integrity_thresholds.max_wrong_blob_bytes = n;
    }
    // Drift-mode overrides (E9): `CONTRACT=MODE`, repeatable; a
    // duplicate contract takes the LAST value. A malformed entry or
    // an unknown mode is a usage error (exit 2); an unknown contract
    // name fails the run closed inside load_embeddings.
    for spec in &drift_mode {
        let Some((name, mode)) = spec.split_once('=') else {
            return usage_error(&format!(
                "--drift-mode expects CONTRACT=MODE (e.g. embedding=warn), got '{spec}'"
            ));
        };
        let mode: etl_schema::DriftMode = match mode.parse() {
            Ok(m) => m,
            Err(e) => return usage_error(&format!("--drift-mode: {e}")),
        };
        cfg.drift_overrides.insert(name.to_string(), mode);
    }
    cfg.resolve_defaults();
    if let Err(e) = cfg.validate() {
        eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
        return ExitCode::from(2);
    }

    if direct {
        run_direct(&cfg)
    } else {
        run_staged(&cfg, &prod_path, run_id_arg, no_promote)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::promotion::{backup_path, staging_path};
    use rusqlite::Connection;
    use std::path::Path;

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "etl_cli_e8_{}_{}_{}",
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

    /// The REAL loader schema (same tables `load.rs` tests use).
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
            "INSERT INTO embeddings (chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES (?1, ?2, 1024, ?3, ?4, zeroblob(4096), 't')",
            rusqlite::params![chunk_id, model, config, format!("sh-{chunk_id}")],
        )
        .unwrap();
    }

    fn vec_json(dims: usize, first: f32, val: f32) -> String {
        let mut s = String::with_capacity(dims * 4);
        s.push('[');
        s.push_str(&first.to_string());
        for _ in 1..dims {
            s.push(',');
            s.push_str(&val.to_string());
        }
        s.push(']');
        s
    }

    fn row_json(cid: &str, dims: usize, first: f32) -> String {
        format!(
            "{{\"chunk_id\":\"{}\",\"embedding\":{}}}",
            cid,
            vec_json(dims, first, 0.0)
        )
    }

    fn write_jsonl(path: &Path, lines: &[String]) {
        use std::io::Write;
        let mut f = std::fs::File::create(path).unwrap();
        for l in lines {
            writeln!(f, "{l}").unwrap();
        }
    }

    fn count(conn: &Connection, sql: &str) -> i64 {
        conn.query_row(sql, [], |r| r.get(0)).unwrap()
    }

    fn prod_sha(path: &Path) -> String {
        crate::config::sha256_file(path).unwrap()
    }

    /// A default Args for a staged load of `inputs` into `db`
    /// (mistral configured mode, fixed created_at).
    fn load_args(db: &Path, inputs: Vec<PathBuf>) -> Args {
        Args {
            db: db.to_path_buf(),
            provider: Some("mistral".to_string()),
            model: None,
            config: None,
            dims: None,
            input_text: vec![],
            created_at: Some("2026-11-19T00:00:00+00:00".to_string()),
            manifest: None,
            rejected_dir: None,
            batch_size: None,
            max_provider_bytes: None,
            drift_mode: vec![],
            max_orphan_embeddings: None,
            max_wrong_dims: None,
            max_wrong_blob_bytes: None,
            direct: false,
            run_id: None,
            no_promote: false,
            promote_run: None,
            rollback_run: None,
            plan_run: None,
            verify_run: None,
            list_promotions: false,
            inputs,
        }
    }

    #[test]
    fn select_config_conflict_is_a_typed_error_not_a_panic() {
        // C9: passing both --provider and --model was unreachable!()
        // (clap enforces it on the CLI path, but run() is also a
        // library fn). It is a Usage error with a Fix line now.
        let e = select_config(&Some("nvidia".to_string()), &Some("m".to_string())).unwrap_err();
        assert!(matches!(e, ConfigError::Usage(_)), "{e:?}");
        assert!(e.to_string().contains("--provider and --model conflict"), "{e}");
        assert!(e.to_string().contains("Fix: "), "{e}");
    }

    #[test]
    fn select_config_single_sides_still_work() {
        let c = select_config(&Some("nvidia".to_string()), &None).unwrap();
        assert_eq!(c.model.as_deref(), Some("nvidia/nemotron-3.5-embed-1b"));
        let c = select_config(&None, &Some("nvidia/nemotron-3-embed-1b".to_string())).unwrap();
        assert_eq!(c.dims, 2048);
        let c = select_config(&None, &None).unwrap();
        assert!(c.model.is_none(), "mixed mode has no configured model");
        assert_eq!(c.dims, 0);
    }

    #[test]
    fn run_with_both_provider_and_model_exits_2_not_a_panic() {
        // C9 end-to-end: the conflict reaches run() as a library call
        // and exits 2 (usage error) instead of panicking.
        let args = Args {
            db: std::env::temp_dir().join("etl_load_cli_conflict_test.sqlite"),
            provider: Some("nvidia".to_string()),
            model: Some("nvidia/nemotron-3.5-embed-1b".to_string()),
            config: None,
            dims: None,
            input_text: vec![],
            created_at: None,
            manifest: None,
            rejected_dir: None,
            batch_size: None,
            max_provider_bytes: None,
            drift_mode: vec![],
            max_orphan_embeddings: None,
            max_wrong_dims: None,
            max_wrong_blob_bytes: None,
            direct: false,
            run_id: None,
            no_promote: false,
            promote_run: None,
            rollback_run: None,
            plan_run: None,
            verify_run: None,
            list_promotions: false,
            inputs: vec![std::env::temp_dir().join("does-not-exist.jsonl")],
        };
        assert_eq!(run(args), ExitCode::from(2));
    }

    #[test]
    fn drift_mode_flag_parses_contract_equals_mode() {
        // E9: --drift-mode is repeatable CONTRACT=MODE; a malformed
        // entry or an unknown mode is a usage error (exit 2), and a
        // well-formed flag reaches the config (proven here through
        // Args parsing — the load itself is covered by the load.rs
        // drift tests).
        use clap::Parser;
        let args = Args::try_parse_from([
            "etl-load-embeddings",
            "--db",
            "/tmp/x.sqlite",
            "--drift-mode",
            "embedding=warn",
            "--drift-mode",
            "embedding=absorb",
            "in.jsonl",
        ])
        .expect("parses");
        assert_eq!(args.drift_mode, vec!["embedding=warn", "embedding=absorb"]);
        assert!(Args::try_parse_from([
            "etl-load-embeddings",
            "--db",
            "/tmp/x.sqlite",
            "--drift-mode",
            "embedding",
            "in.jsonl",
        ])
        .is_ok(), "clap accepts the raw value; run() rejects the shape");
        let bad = Args {
            db: std::env::temp_dir().join("etl_load_cli_drift_test.sqlite"),
            provider: None,
            model: None,
            config: None,
            dims: None,
            input_text: vec![],
            created_at: None,
            manifest: None,
            rejected_dir: None,
            batch_size: None,
            max_provider_bytes: None,
            drift_mode: vec!["embedding".to_string()],
            max_orphan_embeddings: None,
            max_wrong_dims: None,
            max_wrong_blob_bytes: None,
            direct: false,
            run_id: None,
            no_promote: false,
            promote_run: None,
            rollback_run: None,
            plan_run: None,
            verify_run: None,
            list_promotions: false,
            inputs: vec![std::env::temp_dir().join("does-not-exist.jsonl")],
        };
        assert_eq!(run(bad), ExitCode::from(2));
        let bad_mode = Args {
            db: std::env::temp_dir().join("etl_load_cli_drift_test.sqlite"),
            provider: None,
            model: None,
            config: None,
            dims: None,
            input_text: vec![],
            created_at: None,
            manifest: None,
            rejected_dir: None,
            batch_size: None,
            max_provider_bytes: None,
            drift_mode: vec!["embedding=yolo".to_string()],
            max_orphan_embeddings: None,
            max_wrong_dims: None,
            max_wrong_blob_bytes: None,
            direct: false,
            run_id: None,
            no_promote: false,
            promote_run: None,
            rollback_run: None,
            plan_run: None,
            verify_run: None,
            list_promotions: false,
            inputs: vec![std::env::temp_dir().join("does-not-exist.jsonl")],
        };
        assert_eq!(run(bad_mode), ExitCode::from(2));
    }

    #[test]
    fn staged_load_promotes_good_run() {
        // E8 end-to-end: the default staged load inserts, seals
        // the receipt + watermark, and promotes — prod holds the
        // rows, the backup holds the pre-promotion bytes, the
        // staging file is consumed.
        let dir = tmpdir("good");
        let db = dir.join("prod.sqlite");
        let conn = setup_db(&db);
        insert_chunk(&conn, "c1");
        drop(conn);
        let before = prod_sha(&db);
        let input = dir.join("in.jsonl");
        write_jsonl(&input, &[row_json("c1", 1024, 1.0)]);
        let mut args = load_args(&db, vec![input]);
        args.run_id = Some("run-good".to_string());
        assert_eq!(run(args), ExitCode::SUCCESS);

        // Staging consumed, backup + receipt present.
        assert!(!staging_path(&db, "run-good").exists());
        assert!(backup_path(&db, "run-good").is_file());
        assert_eq!(prod_sha(&backup_path(&db, "run-good")), before);
        assert!(crate::promotion::promotion_receipt_path(&db, "run-good").is_file());

        // Prod holds the load: embedding + receipt + watermark +
        // ledger row, all together.
        let conn = Connection::open(&db).unwrap();
        assert_eq!(count(&conn, "SELECT count(*) FROM embeddings"), 1);
        assert_eq!(count(&conn, "SELECT count(*) FROM receipts"), 1);
        assert_eq!(count(&conn, "SELECT count(*) FROM chimney_state"), 1);
        assert_eq!(
            count(
                &conn,
                "SELECT count(*) FROM chimney_promotions WHERE run_id='run-good'"
            ),
            1
        );
        drop(conn);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_failure_inserts_then_errors_mid_run() {
        // The mid-way failure trigger, pinned at the load level:
        // prod already holds (c1, mistral-embed, WRONG-config); the
        // incoming row for c1 resolves the TABLE config, so it is
        // not in the scoped seen set and IS inserted — then the
        // dedup audit finds two rows for (c1, mistral-embed) and
        // errors the run AFTER the insert, BEFORE the receipt /
        // watermark seal. (Proves the CLI bad-run test below fails
        // mid-way, not at preflight.)
        let dir = tmpdir("audit-trigger");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1");
        insert_chunk(&conn, "c2");
        insert_embedding(&conn, "c1", "mistral-embed", "mistral-embed/WRONG/float32");
        let input = dir.join("in.jsonl");
        write_jsonl(
            &input,
            &[row_json("c1", 1024, 1.0), row_json("c2", 1024, 2.0)],
        );
        let mut cfg = crate::LoadConfig::for_model("mistral-embed").unwrap();
        cfg.db_path = db.clone();
        cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
        cfg.input_files = vec![input];
        cfg.resolve_defaults();
        let err = load_embeddings(&cfg, &mut conn).unwrap_err();
        assert!(
            err.to_string().contains("dedup audit failed"),
            "expected the dedup-audit failure, got: {err}"
        );
        // Both rows were inserted before the audit failed (the
        // failure is mid-way, after the per-line loop).
        assert_eq!(count(&conn, "SELECT count(*) FROM embeddings"), 3);
        // But no receipt and no watermark were sealed (the audit
        // failure returns before both).
        assert_eq!(count(&conn, "SELECT count(*) FROM receipts"), 0);
        assert_eq!(count(&conn, "SELECT count(*) FROM chimney_state"), 0);
        drop(conn);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn staged_load_failure_leaves_prod_byte_identical() {
        // E8 end-to-end bad run: the load inserts rows into
        // staging, then fails mid-way at the dedup audit (see
        // audit_failure_inserts_then_errors_mid_run). The CLI
        // exits 1, discards staging, and prod is byte-identical
        // to before the run — no new rows, no receipt, no
        // watermark, no ledger row.
        let dir = tmpdir("bad");
        let db = dir.join("prod.sqlite");
        let conn = setup_db(&db);
        insert_chunk(&conn, "c1");
        insert_chunk(&conn, "c2");
        insert_embedding(&conn, "c1", "mistral-embed", "mistral-embed/WRONG/float32");
        drop(conn);
        let before = prod_sha(&db);
        let input = dir.join("in.jsonl");
        write_jsonl(
            &input,
            &[row_json("c1", 1024, 1.0), row_json("c2", 1024, 2.0)],
        );
        let mut args = load_args(&db, vec![input]);
        args.run_id = Some("run-bad".to_string());
        assert_eq!(run(args), ExitCode::from(1));

        // No staging file left, no backup (promotion never ran),
        // no promotion receipt.
        assert!(!staging_path(&db, "run-bad").exists());
        assert!(!backup_path(&db, "run-bad").exists());
        assert!(!crate::promotion::promotion_receipt_path(&db, "run-bad").exists());
        // Prod byte-identical.
        assert_eq!(prod_sha(&db), before);
        let conn = Connection::open(&db).unwrap();
        assert_eq!(count(&conn, "SELECT count(*) FROM embeddings"), 1);
        assert_eq!(count(&conn, "SELECT count(*) FROM receipts"), 0);
        assert_eq!(
            count(
                &conn,
                "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='chimney_promotions'"
            ),
            0
        );
        drop(conn);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn no_promote_then_promote_run_then_rollback_round_trip() {
        // E8 operator flow: --no-promote stages + loads without
        // touching prod; --promote-run promotes the kept staging
        // file; --rollback-run restores the pre-promotion bytes.
        let dir = tmpdir("roundtrip");
        let db = dir.join("prod.sqlite");
        let conn = setup_db(&db);
        insert_chunk(&conn, "c1");
        drop(conn);
        let before = prod_sha(&db);
        let input = dir.join("in.jsonl");
        write_jsonl(&input, &[row_json("c1", 1024, 1.0)]);

        // Stage + load, no promotion: prod untouched, staging kept.
        let mut args = load_args(&db, vec![input]);
        args.run_id = Some("run-rt".to_string());
        args.no_promote = true;
        assert_eq!(run(args), ExitCode::SUCCESS);
        assert_eq!(prod_sha(&db), before);
        assert!(staging_path(&db, "run-rt").is_file());
        assert!(!backup_path(&db, "run-rt").exists());

        // Promote the kept staging file (no inputs).
        let mut args = load_args(&db, vec![]);
        args.promote_run = Some("run-rt".to_string());
        assert_eq!(run(args), ExitCode::SUCCESS);
        assert!(!staging_path(&db, "run-rt").exists());
        assert!(backup_path(&db, "run-rt").is_file());
        let conn = Connection::open(&db).unwrap();
        assert_eq!(count(&conn, "SELECT count(*) FROM embeddings"), 1);
        drop(conn);

        // Roll it back: prod byte-identical to before the run.
        let mut args = load_args(&db, vec![]);
        args.rollback_run = Some("run-rt".to_string());
        assert_eq!(run(args), ExitCode::SUCCESS);
        assert_eq!(prod_sha(&db), before);
        let conn = Connection::open(&db).unwrap();
        assert_eq!(count(&conn, "SELECT count(*) FROM embeddings"), 0);
        drop(conn);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn repromote_same_run_id_is_typed_error_not_double_write() {
        // E8 idempotency at the CLI: the same --run-id twice —
        // the second run exits 1 (AlreadyPromoted) and prod is
        // byte-identical to the post-first-promotion state.
        let dir = tmpdir("repromote");
        let db = dir.join("prod.sqlite");
        let conn = setup_db(&db);
        insert_chunk(&conn, "c1");
        drop(conn);
        let input = dir.join("in.jsonl");
        write_jsonl(&input, &[row_json("c1", 1024, 1.0)]);
        let mut args = load_args(&db, vec![input.clone()]);
        args.run_id = Some("run-once".to_string());
        assert_eq!(run(args), ExitCode::SUCCESS);
        let after_first = prod_sha(&db);

        let mut args = load_args(&db, vec![input]);
        args.run_id = Some("run-once".to_string());
        assert_eq!(run(args), ExitCode::from(1));
        assert_eq!(prod_sha(&db), after_first);
        // The exit-1 came from the promotion gate, not the load:
        // the second run's load was a no-change no-op (D4 skips
        // the unchanged file — see d4_watermark_survives_loader_restart
        // in load.rs), so run_staged kept the staging file for the
        // operator instead of discarding it as a failed load would.
        assert!(staging_path(&db, "run-once").is_file());
        let conn = Connection::open(&db).unwrap();
        assert_eq!(count(&conn, "SELECT count(*) FROM embeddings"), 1);
        assert_eq!(count(&conn, "SELECT count(*) FROM chimney_promotions"), 1);
        drop(conn);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn direct_load_skips_staging() {
        // --direct is the legacy path: the load writes prod
        // directly, and no staging / backup / promotion files
        // are created.
        let dir = tmpdir("direct");
        let db = dir.join("prod.sqlite");
        let conn = setup_db(&db);
        insert_chunk(&conn, "c1");
        drop(conn);
        let input = dir.join("in.jsonl");
        write_jsonl(&input, &[row_json("c1", 1024, 1.0)]);
        let mut args = load_args(&db, vec![input]);
        args.direct = true;
        assert_eq!(run(args), ExitCode::SUCCESS);
        let conn = Connection::open(&db).unwrap();
        assert_eq!(count(&conn, "SELECT count(*) FROM embeddings"), 1);
        assert_eq!(
            count(
                &conn,
                "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='chimney_promotions'"
            ),
            0,
            "a direct load writes no promotion ledger"
        );
        drop(conn);
        // No promotion sidecar files at all.
        let mut promotion_files = vec![];
        for entry in std::fs::read_dir(&dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            if name.contains("staging-")
                || name.contains("backup-")
                || name.contains("promotion-")
                || name.contains("superseded-")
            {
                promotion_files.push(name);
            }
        }
        assert!(promotion_files.is_empty(), "{promotion_files:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mode_validation_usage_errors() {
        // E8 mode conflicts and missing inputs are usage errors
        // (exit 2), enforced in run() for library callers too.
        let dir = tmpdir("modes");
        let db = dir.join("prod.sqlite");
        let conn = setup_db(&db);
        drop(conn);

        // Zero inputs, load mode: usage error.
        let args = load_args(&db, vec![]);
        assert_eq!(run(args), ExitCode::from(2));

        // promote + rollback together.
        let mut args = load_args(&db, vec![]);
        args.promote_run = Some("run-1".to_string());
        args.rollback_run = Some("run-1".to_string());
        assert_eq!(run(args), ExitCode::from(2));

        // direct + no_promote.
        let mut args = load_args(&db, vec![dir.join("in.jsonl")]);
        args.direct = true;
        args.no_promote = true;
        assert_eq!(run(args), ExitCode::from(2));

        // direct + run-id.
        let mut args = load_args(&db, vec![dir.join("in.jsonl")]);
        args.direct = true;
        args.run_id = Some("run-1".to_string());
        assert_eq!(run(args), ExitCode::from(2));

        // no_promote + promote-run.
        let mut args = load_args(&db, vec![]);
        args.no_promote = true;
        args.promote_run = Some("run-1".to_string());
        assert_eq!(run(args), ExitCode::from(2));

        // promote-run with inputs.
        let mut args = load_args(&db, vec![dir.join("in.jsonl")]);
        args.promote_run = Some("run-1".to_string());
        assert_eq!(run(args), ExitCode::from(2));

        // Invalid run-id charset (--run-id and --promote-run).
        let mut args = load_args(&db, vec![dir.join("in.jsonl")]);
        args.run_id = Some("../escape".to_string());
        assert_eq!(run(args), ExitCode::from(2));
        let mut args = load_args(&db, vec![]);
        args.promote_run = Some("../escape".to_string());
        assert_eq!(run(args), ExitCode::from(2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn promote_and_rollback_missing_state_exit_1_not_2() {
        // Operational failures (no staging file, no backup) are
        // run failures (exit 1), not usage errors (exit 2).
        let dir = tmpdir("missing-state");
        let db = dir.join("prod.sqlite");
        let conn = setup_db(&db);
        drop(conn);
        let mut args = load_args(&db, vec![]);
        args.promote_run = Some("run-1".to_string());
        assert_eq!(run(args), ExitCode::from(1));
        let mut args = load_args(&db, vec![]);
        args.rollback_run = Some("run-1".to_string());
        assert_eq!(run(args), ExitCode::from(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_verify_list_round_trip_through_run() {
        // E8 read modes end-to-end through run(): plan the staged
        // run, promote it, verify it, list it, roll it back —
        // then verify fails (exit 1) and the list is empty again.
        // Every read mode leaves prod byte-identical.
        let dir = tmpdir("read-modes");
        let db = dir.join("prod.sqlite");
        let conn = setup_db(&db);
        insert_chunk(&conn, "c1");
        drop(conn);
        let before = prod_sha(&db);
        let input = dir.join("in.jsonl");
        write_jsonl(&input, &[row_json("c1", 1024, 1.0)]);

        // Stage + load, no promotion.
        let mut args = load_args(&db, vec![input]);
        args.run_id = Some("run-rm".to_string());
        args.no_promote = true;
        assert_eq!(run(args), ExitCode::SUCCESS);
        assert_eq!(prod_sha(&db), before);
        assert!(staging_path(&db, "run-rm").is_file());

        // Plan: exit 0, staging kept, prod untouched.
        let mut args = load_args(&db, vec![]);
        args.plan_run = Some("run-rm".to_string());
        assert_eq!(run(args), ExitCode::SUCCESS);
        assert_eq!(prod_sha(&db), before);
        assert!(staging_path(&db, "run-rm").is_file());

        // Promote, then verify + list.
        let mut args = load_args(&db, vec![]);
        args.promote_run = Some("run-rm".to_string());
        assert_eq!(run(args), ExitCode::SUCCESS);
        let promoted_sha = prod_sha(&db);
        assert_ne!(promoted_sha, before);
        let mut args = load_args(&db, vec![]);
        args.verify_run = Some("run-rm".to_string());
        assert_eq!(run(args), ExitCode::SUCCESS);
        assert_eq!(prod_sha(&db), promoted_sha);
        let mut args = load_args(&db, vec![]);
        args.list_promotions = true;
        assert_eq!(run(args), ExitCode::SUCCESS);
        assert_eq!(prod_sha(&db), promoted_sha);

        // A plan for the already-promoted run refuses (exit 1,
        // not a usage error): the staging file is gone, and the
        // ledger gate would refuse anyway.
        let mut args = load_args(&db, vec![]);
        args.plan_run = Some("run-rm".to_string());
        assert_eq!(run(args), ExitCode::from(1));

        // Roll back: prod byte-identical to before the run.
        let mut args = load_args(&db, vec![]);
        args.rollback_run = Some("run-rm".to_string());
        assert_eq!(run(args), ExitCode::SUCCESS);
        assert_eq!(prod_sha(&db), before);

        // Verify now FAILS (exit 1): the rolled-back run has no
        // success record in prod. The list is empty again (exit
        // 0 — an empty ledger is not an error).
        let mut args = load_args(&db, vec![]);
        args.verify_run = Some("run-rm".to_string());
        assert_eq!(run(args), ExitCode::from(1));
        assert_eq!(prod_sha(&db), before);
        let mut args = load_args(&db, vec![]);
        args.list_promotions = true;
        assert_eq!(run(args), ExitCode::SUCCESS);
        assert_eq!(prod_sha(&db), before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_mode_failures_exit_1_not_2() {
        // Operational failures of the read modes are run failures
        // (exit 1), not usage errors (exit 2).
        let dir = tmpdir("read-modes-err");
        let db = dir.join("prod.sqlite");
        let conn = setup_db(&db);
        drop(conn);

        // Verify on a never-promoted run: the audit fails, exit 1.
        let mut args = load_args(&db, vec![]);
        args.verify_run = Some("run-1".to_string());
        assert_eq!(run(args), ExitCode::from(1));

        // Plan with no staging file: exit 1.
        let mut args = load_args(&db, vec![]);
        args.plan_run = Some("run-1".to_string());
        assert_eq!(run(args), ExitCode::from(1));

        // List on an existing prod with no ledger: exit 0 (empty).
        let mut args = load_args(&db, vec![]);
        args.list_promotions = true;
        assert_eq!(run(args), ExitCode::SUCCESS);

        // List on a missing prod: exit 1.
        let missing = dir.join("nope.sqlite");
        let mut args = load_args(&missing, vec![]);
        args.list_promotions = true;
        assert_eq!(run(args), ExitCode::from(1));

        // Verify on a missing prod: exit 1.
        let mut args = load_args(&missing, vec![]);
        args.verify_run = Some("run-1".to_string());
        assert_eq!(run(args), ExitCode::from(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_mode_conflicts_are_usage_errors() {
        // The read modes are mutually exclusive with each other
        // and with the other no-input modes, take no inputs, and
        // validate their run ids — all usage errors (exit 2).
        let dir = tmpdir("read-modes-conflict");
        let db = dir.join("prod.sqlite");
        let conn = setup_db(&db);
        drop(conn);

        // plan + verify together.
        let mut args = load_args(&db, vec![]);
        args.plan_run = Some("run-1".to_string());
        args.verify_run = Some("run-1".to_string());
        assert_eq!(run(args), ExitCode::from(2));

        // list + promote together.
        let mut args = load_args(&db, vec![]);
        args.list_promotions = true;
        args.promote_run = Some("run-1".to_string());
        assert_eq!(run(args), ExitCode::from(2));

        // plan with inputs.
        let mut args = load_args(&db, vec![dir.join("in.jsonl")]);
        args.plan_run = Some("run-1".to_string());
        assert_eq!(run(args), ExitCode::from(2));

        // list with inputs.
        let mut args = load_args(&db, vec![dir.join("in.jsonl")]);
        args.list_promotions = true;
        assert_eq!(run(args), ExitCode::from(2));

        // no_promote + plan.
        let mut args = load_args(&db, vec![]);
        args.no_promote = true;
        args.plan_run = Some("run-1".to_string());
        assert_eq!(run(args), ExitCode::from(2));

        // Invalid run-id charset (--plan-run and --verify-run).
        let mut args = load_args(&db, vec![]);
        args.plan_run = Some("../escape".to_string());
        assert_eq!(run(args), ExitCode::from(2));
        let mut args = load_args(&db, vec![]);
        args.verify_run = Some("../escape".to_string());
        assert_eq!(run(args), ExitCode::from(2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn promotion_flags_parse_through_clap() {
        // The new flags parse (clap shape) — behavior is covered
        // by the run() tests above.
        use clap::Parser;
        let args = Args::try_parse_from([
            "etl-load-embeddings",
            "--db",
            "/tmp/x.sqlite",
            "--run-id",
            "run-1",
            "--no-promote",
            "in.jsonl",
        ])
        .expect("parses");
        assert_eq!(args.run_id.as_deref(), Some("run-1"));
        assert!(args.no_promote);
        assert!(!args.direct);
        let args = Args::try_parse_from([
            "etl-load-embeddings",
            "--db",
            "/tmp/x.sqlite",
            "--promote-run",
            "run-1",
        ])
        .expect("promote-run parses with no inputs");
        assert_eq!(args.promote_run.as_deref(), Some("run-1"));
        assert!(args.inputs.is_empty());
        let args = Args::try_parse_from([
            "etl-load-embeddings",
            "--db",
            "/tmp/x.sqlite",
            "--direct",
            "in.jsonl",
        ])
        .expect("parses");
        assert!(args.direct);
        let args = Args::try_parse_from([
            "etl-load-embeddings",
            "--db",
            "/tmp/x.sqlite",
            "--plan-run",
            "run-1",
        ])
        .expect("plan-run parses with no inputs");
        assert_eq!(args.plan_run.as_deref(), Some("run-1"));
        assert!(args.inputs.is_empty());
        let args = Args::try_parse_from([
            "etl-load-embeddings",
            "--db",
            "/tmp/x.sqlite",
            "--verify-run",
            "run-1",
        ])
        .expect("verify-run parses with no inputs");
        assert_eq!(args.verify_run.as_deref(), Some("run-1"));
        let args = Args::try_parse_from([
            "etl-load-embeddings",
            "--db",
            "/tmp/x.sqlite",
            "--list-promotions",
        ])
        .expect("list-promotions parses with no inputs");
        assert!(args.list_promotions);
        assert!(args.inputs.is_empty());
    }
}
