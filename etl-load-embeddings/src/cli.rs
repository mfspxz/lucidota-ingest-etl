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

use crate::{is_canonical_db, load_embeddings, ConfigError, LoadConfig, LoadError};
use clap::Parser;
use std::path::PathBuf;
use std::process::ExitCode;

/// Load pre-computed embeddings into the working-copy SQLite DB
/// (FB3 + FB6-U3 CF dims + FB7 per-row model identity + FB8
/// cross-model dedup).
#[derive(Debug, Parser)]
#[command(
    name = "etl-load-embeddings",
    version,
    about,
    after_help = "Example:\n  etl-load-embeddings --db state.sqlite --provider nvidia out1.jsonl out2.jsonl"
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

    /// Provider output JSONL files to load (at least one).
    #[arg(required = true)]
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
        inputs,
    } = args;

    if let Some(n) = max_provider_bytes {
        if n == 0 {
            return usage_error(
                "--max-provider-bytes requires a positive integer value (bytes; default 67108864)",
            );
        }
    }

    // Canonical-DB denylist (WO-FB3): refuse before opening anything.
    if is_canonical_db(&db_path) {
        eprintln!(
            "error: refusing to write the canonical DB: {}",
            etl_scrub::scrub(&db_path.display().to_string())
        );
        return ExitCode::from(2);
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
    match load_embeddings(&cfg, &mut conn) {
        Ok(report) => {
            let seconds = started.elapsed().as_secs_f64();
            // Final print: the full report JSON + elapsed (Python rounds
            // seconds to 1 decimal; the report itself carries every count).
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
        Err(LoadError::Config(msg)) => {
            eprintln!("error: config: {}", etl_scrub::scrub(&msg));
            ExitCode::from(2)
        }
        Err(e) => {
            eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            inputs: vec![std::env::temp_dir().join("does-not-exist.jsonl")],
        };
        assert_eq!(run(bad_mode), ExitCode::from(2));
    }
}
