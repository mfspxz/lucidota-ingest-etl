//! Thin shim: `cf-embed` forwards to the `cf-embed` subcommand
//! implementation in the crate library — the same code `chimney
//! cf-embed` runs. Kept so every existing invocation keeps working.
use clap::Parser;

fn main() -> std::process::ExitCode {
    cf_embed::run_cli(cf_embed::Args::parse())
}
