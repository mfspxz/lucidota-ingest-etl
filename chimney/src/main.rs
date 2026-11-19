//! `chimney` — the single CHIMNEY binary (CHIMNEY 10/10 B2).
//!
//! One binary, ten subcommands, one clap arg style:
//! `ingest`, `nv-embed`, `fb-embed`, `cf-embed`,
//! `merge-embeddings`, `etl-load-embeddings`, `etl-rpm-rs`, `plan`,
//! `determinism-proof`, `retrieve`.
//! `--help` / `--version` work on the binary and on every
//! subcommand; exit codes follow the contract (0 ok / 1 failure /
//! 2 usage).
//!
//! Each subcommand except `plan`, `determinism-proof`, and
//! `retrieve` is also available as its own thin shim binary of the
//! same name. A shim and its subcommand run the SAME library code
//! (same `Args`, same `run`), so they cannot drift apart — every
//! existing invocation keeps working unchanged.
//! `plan`, `determinism-proof`, and `retrieve` are chimney-only
//! (no shim): a dry-run preview, a double-ingest proof, and a
//! hybrid-retrieval read path — not pipeline stages.

use clap::{Parser, Subcommand};
use std::process::ExitCode;

mod determinism;
mod plan;

/// CHIMNEY: the Lucidota / Krampus Express ETL pipeline — one binary,
/// ten subcommands.
#[derive(Parser)]
#[command(
    name = "chimney",
    version,
    about,
    after_help = "Each subcommand except `plan`, `determinism-proof`, and `retrieve` is also available as its own thin shim binary\n(ingest, nv-embed, fb-embed, cf-embed, merge-embeddings,\netl-load-embeddings, etl-rpm-rs) — same code, same flags.\n\nExample:\n  chimney ingest --corpus diogenes --root ./corpus --out ./out --no-embed"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Deterministic ingest ETL: walk, normalize, chunk, embed, graph,
    /// validate, load.
    ///
    /// Example: chimney ingest --corpus diogenes --root ./corpus --out ./out --no-embed
    #[command(name = "ingest", version)]
    Ingest(ingest::Args),

    /// Batch-embed chunk texts via NVIDIA NIM.
    ///
    /// Example: chimney nv-embed in.jsonl out.jsonl model.json auto 24 passage
    #[command(name = "nv-embed", version)]
    NvEmbed(nv_embed::Args),

    /// Fallback batch-embed client: Gemini / Mistral / Cohere.
    ///
    /// Example: chimney fb-embed mistral in.jsonl out.jsonl model.json --batch 8
    #[command(name = "fb-embed", version)]
    FbEmbed(fb_embed::Args),

    /// Batch-embed chunk texts via the lucidota-ai Cloudflare Workers
    /// AI proxy.
    ///
    /// Example: chimney cf-embed in.jsonl out.jsonl model.json
    #[command(name = "cf-embed", version)]
    CfEmbed(cf_embed::Args),

    /// Merge embeddings into chained chunks.jsonl via an offset index.
    ///
    /// Example: chimney merge-embeddings ./noembed ./emb.jsonl ./out nvidia/nemotron-3-embed
    #[command(name = "merge-embeddings", version)]
    MergeEmbeddings(merge_embeddings::Args),

    /// Load pre-computed embeddings into the working-copy SQLite DB.
    ///
    /// Example: chimney etl-load-embeddings --db state.sqlite --provider nvidia out1.jsonl
    #[command(name = "etl-load-embeddings", version)]
    LoadEmbeddings(etl_load_embeddings::cli::Args),

    /// JSONL op-protocol server over the canonical TokenBucket
    /// (stdin in, stdout out).
    ///
    /// Example: echo '{"op":"peek","state":"./rpm.json","rpm":39,"now":0}' | chimney etl-rpm-rs
    #[command(name = "etl-rpm-rs", version)]
    Rpm(etl_exchange::rpm::Args),

    /// Dry-run preview of an ingest run: files, chunks, provider,
    /// egress, contracts, state — zero writes, zero network.
    ///
    /// Example: chimney plan --corpus diogenes --root ./corpus --out ./out --provider nvidia
    #[command(name = "plan", version)]
    Plan(plan::PlanArgs),

    /// Re-runnable G1.3 double-ingest proof: ingest twice, second
    /// run makes zero provider calls and dumps byte-identical.
    /// Offline, keyless (deterministic fake provider).
    ///
    /// Example: chimney determinism-proof --synthetic --work ./proof-work
    #[command(name = "determinism-proof", version)]
    DeterminismProof(determinism::DeterminismProofArgs),

    /// Hybrid retrieval over a chunks/embeddings SQLite DB: FTS5
    /// BM25 + sqlite-vec KNN fused by RRF (k=60). Local-only: the
    /// query embedding comes from a file, never a live embed call.
    ///
    /// Example: chimney retrieve --db state.sqlite --query "licence number" --vector-file query.json --limit 10
    #[command(name = "retrieve", version)]
    Retrieve(etl_retrieve::cli::Args),
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::Ingest(args) => ingest::run(args),
        Commands::NvEmbed(args) => nv_embed::run_cli(args),
        Commands::FbEmbed(args) => fb_embed::run_cli(args),
        Commands::CfEmbed(args) => cf_embed::run_cli(args),
        Commands::MergeEmbeddings(args) => merge_embeddings::run_cli(args),
        Commands::LoadEmbeddings(args) => etl_load_embeddings::cli::run(args),
        Commands::Rpm(_args) => {
            etl_exchange::rpm::run_stdin_loop();
            ExitCode::SUCCESS
        }
        Commands::Plan(args) => plan::run_plan(args),
        Commands::DeterminismProof(args) => determinism::run_determinism_proof(args),
        Commands::Retrieve(args) => etl_retrieve::cli::run(args),
    }
}
