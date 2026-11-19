//! Thin shim: `nv-embed` forwards to the `nv-embed` subcommand
//! implementation in the crate library — the same code `chimney
//! nv-embed` runs. Kept so every existing invocation keeps working,
//! including `ingest`'s embed-binary resolution (A2 contract).
use clap::Parser;

fn main() -> std::process::ExitCode {
    nv_embed::run_cli(nv_embed::Args::parse())
}
