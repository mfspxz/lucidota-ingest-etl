//! Thin shim: `fb-embed` forwards to the `fb-embed` subcommand
//! implementation in the crate library — the same code `chimney
//! fb-embed` runs. Kept so every existing invocation keeps working.
use clap::Parser;

fn main() -> std::process::ExitCode {
    fb_embed::run_cli(fb_embed::Args::parse())
}
