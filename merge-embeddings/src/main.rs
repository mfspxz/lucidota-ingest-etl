//! Thin shim: `merge-embeddings` forwards to the `merge-embeddings`
//! subcommand implementation in the crate library — the same code
//! `chimney merge-embeddings` runs. Kept so every existing invocation
//! keeps working.
use clap::Parser;

fn main() -> std::process::ExitCode {
    merge_embeddings::run_cli(merge_embeddings::Args::parse())
}
