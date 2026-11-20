//! `chimney retrieve` CLI — thin clap wrapper over the hybrid
//! retrieval library.
//!
//! This module is the single implementation behind the `chimney
//! retrieve` subcommand (chimney-only, like `plan` and
//! `determinism-proof` — no shim binary; retrieval is a read path,
//! not a pipeline stage).
//!
//! - `--db` is the working-copy chunks/embeddings SQLite DB. The
//!   canonical DB is refused (exit 2, denylist — retrieval writes
//!   shadow indexes, so it refuses exactly as the loader does).
//! - `--query` is free text for the FTS5 BM25 leg. Multi-term
//!   queries are OR (recall-oriented; RRF re-ranks).
//! - `--vector-file` is a JSON array of numbers: the query
//!   embedding, embedded out of band with the indexed model.
//!   Retrieval is local-only and never calls a provider — the file
//!   is the only way a query vector enters.
//! - `--limit` caps returned hits (default 10, max 1000);
//!   `--candidates` caps each leg's list before fusion (default 50,
//!   max 10000).
//! - `--model` / `--config` select which embeddings to search.
//!   Default: the largest (model, config) group, deterministically.
//! - `--rebuild` rebuilds both shadow indexes from source before
//!   searching. `--force-fallback` serves the vector leg by exact
//!   brute-force scan even when the index is Ready.
//! - `--rerank` re-scores the fused top-N with the local
//!   cross-encoder (E4): `--rerank-top` caps the scored pairs
//!   (default 50, clamped 1..=200), `--model-path` points at the
//!   local model directory (or set `CHIMNEY_RERANKER_MODEL`).
//!   `--rerank` with no model fails closed with a fix line
//!   naming the fetch command for the pinned artifact.
//!   `--rerank-top` / `--model-path` without `--rerank` are
//!   ignored. Without `--rerank` the output is byte-identical
//!   to E1.
//! - Output is one JSON object on stdout: `{meta, results}`.
//!   Errors go to stderr as `Error: ...` + `Fix: ...` (B3).
//!   Exit codes follow the contract: 0 ok / 1 failure / 2 usage.

use crate::error::RetrieveError;
use crate::search::{retrieve, RerankOptions, RetrieveOptions};
use crate::vector::load_query_vector;
use clap::Parser;
use etl_rerank::clamp_rerank_top;
use std::path::PathBuf;
use std::process::ExitCode;

/// Hybrid retrieval over a chunks/embeddings SQLite DB: FTS5 BM25 +
/// sqlite-vec KNN fused by RRF (k=60). Local-only: the query
/// embedding comes from a file, never a live embed call.
#[derive(Debug, Parser)]
#[command(
    name = "retrieve",
    version,
    about,
    after_help = "Example:\n  chimney retrieve --db state.sqlite --query \"licence number\" --vector-file query.json --limit 10"
)]
pub struct Args {
    /// Working-copy SQLite DB with chunks + embeddings tables (the
    /// canonical DB is refused).
    #[arg(long)]
    pub db: PathBuf,

    /// Query text for the FTS5 BM25 leg.
    #[arg(long)]
    pub query: String,

    /// JSON file holding the query embedding as an array of numbers
    /// (embedded out of band with the indexed model). Without it
    /// the result is FTS-only.
    #[arg(long)]
    pub vector_file: Option<PathBuf>,

    /// Hits to return (default 10, max 1000).
    #[arg(long, default_value_t = 10)]
    pub limit: usize,

    /// Candidates per leg before RRF fusion (default 50, max 10000).
    #[arg(long, default_value_t = 50)]
    pub candidates: usize,

    /// Embedding model to search (default: largest group).
    #[arg(long)]
    pub model: Option<String>,

    /// Embedding config to search (default: largest group).
    #[arg(long)]
    pub config: Option<String>,

    /// Rebuild both shadow indexes from source before searching.
    #[arg(long)]
    pub rebuild: bool,

    /// Serve the vector leg by exact brute-force scan even when the
    /// vec index is Ready (verification path).
    #[arg(long)]
    pub force_fallback: bool,

    /// Re-score the fused top-N with the local cross-encoder
    /// (bge-reranker-v2-m3, CPU). Requires a model: pass
    /// `--model-path` or set `CHIMNEY_RERANKER_MODEL`, else the
    /// run fails closed with the fetch command.
    #[arg(long)]
    pub rerank: bool,

    /// Candidates to re-score (default 50, clamped 1..=200).
    /// Ignored without `--rerank`.
    #[arg(long, default_value_t = etl_rerank::DEFAULT_RERANK_TOP)]
    pub rerank_top: usize,

    /// Local reranker model directory (`config.json` +
    /// `model.safetensors` + `tokenizer.json`). Overrides
    /// `CHIMNEY_RERANKER_MODEL`. Ignored without `--rerank`.
    #[arg(long)]
    pub model_path: Option<PathBuf>,
}

/// Maximum `--limit` (bounded output).
pub const MAX_LIMIT: usize = 1000;
/// Maximum `--candidates` (bounded leg lists).
pub const MAX_CANDIDATES: usize = 10_000;

/// Usage error (exit 2): message to stderr, no JSON.
fn usage_error(msg: &str) -> ExitCode {
    eprintln!("Error: {msg}");
    ExitCode::from(2)
}

pub fn run(args: Args) -> ExitCode {
    if args.query.trim().is_empty() {
        return usage_error("query text is empty after trimming (pass a non-empty --query)");
    }
    if args.limit == 0 || args.limit > MAX_LIMIT {
        return usage_error(&format!(
            "--limit must be 1..={MAX_LIMIT} (got {})",
            args.limit
        ));
    }
    if args.candidates == 0 || args.candidates > MAX_CANDIDATES {
        return usage_error(&format!(
            "--candidates must be 1..={MAX_CANDIDATES} (got {})",
            args.candidates
        ));
    }
    let query_vector = match &args.vector_file {
        Some(path) => match load_query_vector(path) {
            Ok(v) => Some(v),
            Err(e) => {
                eprintln!("Error: {e}\nFix: {}", e.fix());
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    // --rerank needs a model on disk before any DB work: fail
    // closed here, with the fix line naming the fetch command
    // for the pinned artifact.
    let rerank = if args.rerank {
        match etl_rerank::resolve_model_path(args.model_path.clone()) {
            Some(model_path) => Some(RerankOptions {
                model_path,
                top_n: clamp_rerank_top(args.rerank_top),
                max_len: etl_rerank::DEFAULT_MAX_LEN,
            }),
            None => {
                let e = etl_rerank::RerankError::ModelNotConfigured;
                eprintln!("Error: {e}\nFix: {}", e.fix());
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    let opts = RetrieveOptions {
        query: args.query.clone(),
        query_vector,
        limit: args.limit,
        candidates: args.candidates,
        model: args.model.clone(),
        config: args.config.clone(),
        rebuild: args.rebuild,
        force_fallback: args.force_fallback,
        rerank,
    };
    match retrieve(&args.db, &opts) {
        Ok(result) => {
            match serde_json::to_string_pretty(&result) {
                Ok(json) => println!("{json}"),
                Err(e) => {
                    eprintln!("Error: failed to serialize result: {e}");
                    return ExitCode::FAILURE;
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Error: {e}\nFix: {}", e.fix());
            // Canonical-DB refusal and empty query are usage
            // errors (exit 2), like the loader's denylist refusal;
            // everything else is a failure (exit 1).
            match e {
                RetrieveError::CanonicalDbRefused(_) | RetrieveError::EmptyQuery => {
                    ExitCode::from(2)
                }
                _ => ExitCode::FAILURE,
            }
        }
    }
}
