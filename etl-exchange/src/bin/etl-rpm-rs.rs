//! Thin shim: `etl-rpm-rs` forwards to the `etl-rpm-rs` subcommand
//! implementation in the etl-exchange library — the same code
//! `chimney etl-rpm-rs` runs. Kept so every existing invocation keeps
//! working.
use clap::Parser;

fn main() {
    let _args = etl_exchange::rpm::Args::parse();
    etl_exchange::rpm::run_stdin_loop();
}
