//! Thin shim: `ingest` forwards to the `ingest` subcommand
//! implementation in the crate library — the same code `chimney
//! ingest` runs. Kept so every existing invocation keeps working.
use clap::Parser;

fn main() -> std::process::ExitCode {
    ingest::run(ingest::Args::parse())
}
