//! `etl-load-embeddings` — thin CLI wrapper over the loader library.
//!
//! Usage:
//! ```text
//! etl-load-embeddings --db <working-copy.sqlite>
//!   [--provider <name> | --model <model>] [--config <cfg>] [--dims <N>]
//!   [--input-text <in.jsonl>...] [--created-at <ts>]
//!   [--manifest <boundary-manifest.json>] [--rejected-dir <dir>]
//!   [--batch-size <N>] [--max-provider-bytes <N>]
//!   <out1.jsonl> [out2.jsonl ...]
//! ```
//!
//! - `--max-provider-bytes` caps any single provider-output read
//!   (whole manifest/model file, or one line of a provider output
//!   file). Default 64 MiB (67108864); an oversized read fails
//!   cleanly with a bounded-read error, never OOMs (C2).
//!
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

use etl_load_embeddings::{
    is_canonical_db, load_embeddings, LoadConfig, LoadError,
};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: etl-load-embeddings --db <working-copy.sqlite> [--provider <name> | --model <model>] [--config <cfg>] [--dims <N>] [--input-text <f>...] [--created-at <ts>] [--manifest <path>] [--rejected-dir <dir>] [--batch-size <N>] [--max-provider-bytes <N>] <out1.jsonl> [out2.jsonl ...]";

fn usage_error(msg: &str) -> ExitCode {
    eprintln!("error: {msg}\n{USAGE}");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut db: Option<PathBuf> = None;
    let mut provider: Option<String> = None;
    let mut model: Option<String> = None;
    let mut config_override: Option<String> = None;
    let mut dims_override: Option<usize> = None;
    let mut input_text: Vec<PathBuf> = Vec::new();
    let mut created_at: Option<String> = None;
    let mut manifest: Option<PathBuf> = None;
    let mut rejected_dir: Option<PathBuf> = None;
    let mut batch_size: Option<usize> = None;
    let mut max_provider_bytes: Option<u64> = None;
    let mut inputs: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        // Flags taking a value: --flag <value>.
        let take = |i: &mut usize| -> Option<String> {
            *i += 1;
            args.get(*i).cloned()
        };
        match arg.as_str() {
            "--db" => db = take(&mut i).map(PathBuf::from),
            "--provider" => provider = take(&mut i),
            "--model" => model = take(&mut i),
            "--config" => config_override = take(&mut i),
            "--dims" => match take(&mut i).and_then(|v| v.parse().ok()) {
                Some(n) => dims_override = Some(n),
                None => return usage_error("--dims requires an integer value"),
            },
            "--input-text" => match take(&mut i) {
                Some(v) => input_text.push(PathBuf::from(v)),
                None => return usage_error("--input-text requires a value"),
            },
            "--created-at" => created_at = take(&mut i),
            "--manifest" => manifest = take(&mut i).map(PathBuf::from),
            "--rejected-dir" => rejected_dir = take(&mut i).map(PathBuf::from),
            "--batch-size" => match take(&mut i).and_then(|v| v.parse().ok()) {
                Some(n) => batch_size = Some(n),
                None => return usage_error("--batch-size requires an integer value"),
            },
            "--max-provider-bytes" => match take(&mut i).and_then(|v| v.parse().ok()) {
                Some(n) if n > 0 => max_provider_bytes = Some(n),
                _ => {
                    return usage_error(
                        "--max-provider-bytes requires a positive integer value (bytes; default 67108864)",
                    )
                }
            },
            "--help" | "-h" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            other if other.starts_with('-') => {
                return usage_error(&format!("unknown flag: {other}"));
            }
            other => inputs.push(PathBuf::from(other)),
        }
        i += 1;
    }

    let Some(db_path) = db else {
        return usage_error("--db is required");
    };
    if inputs.is_empty() {
        return usage_error("no input files supplied (zero positional inputs is a usage error)");
    }
    if provider.is_some() && model.is_some() {
        return usage_error("--provider and --model are mutually exclusive");
    }

    // Canonical-DB denylist (WO-FB3): refuse before opening anything.
    if is_canonical_db(&db_path) {
        eprintln!(
            "error: refusing to write the canonical DB: {}",
            etl_scrub::scrub(&db_path.display().to_string())
        );
        return ExitCode::from(2);
    }

    let mut cfg: LoadConfig = match (&provider, &model) {
        (Some(p), None) => match LoadConfig::for_provider(p) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
                return ExitCode::from(2);
            }
        },
        (None, Some(m)) => match LoadConfig::for_model(m) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
                return ExitCode::from(2);
            }
        },
        (None, None) => LoadConfig::mixed(),
        (Some(_), Some(_)) => unreachable!("mutual exclusion checked above"),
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
