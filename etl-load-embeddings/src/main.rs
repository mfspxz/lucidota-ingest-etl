//! Thin shim: `etl-load-embeddings` forwards to the
//! `etl-load-embeddings` subcommand implementation in the crate
//! library — the same code `chimney etl-load-embeddings` runs. Kept
//! so every existing invocation keeps working.
use clap::Parser;

fn main() -> std::process::ExitCode {
    etl_load_embeddings::cli::run(etl_load_embeddings::cli::Args::parse())
}
