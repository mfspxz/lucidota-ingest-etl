//! etl-rpm-rs: JSONL op-protocol over the canonical TokenBucket
//! (WO-FB2-U1; same protocol as the `NvidiaTokenBucket` organelle).
//!
//! Reads one JSON op per line on stdin, writes one JSON result line per
//! op on stdout. Op shape:
//! `{"op": "acquire"|"peek"|"set_limit"|"reset"|"corrupt",
//!   "state": "<path>", "rpm": <u32>, "n": <f64>, "now": <f64>,
//!   "reason": "<str>"}`
//! `acquire` yields `{"granted": bool, ...view}`; `peek`/`set_limit`
//! yield the StateView; `reset`/`corrupt` yield `{"ok": true}`.
//! Follows the proven `gemini-rpm-rs` template (stdin JSONL loop).
//!
//! This module is the single implementation behind both the
//! `etl-rpm-rs` shim binary and the `chimney etl-rpm-rs` subcommand:
//! same [`Args`], same [`run_stdin_loop`], so the two invocations
//! cannot drift apart. The binary takes no flags: the protocol is
//! stdin JSONL, and argv is only `--help` / `--version`.

use crate::{StateView, TokenBucket, NVIDIA_RPM_CEILING};
use clap::Parser;
use std::io::{BufRead, Write};
use std::path::PathBuf;

/// JSONL op-protocol server over the canonical TokenBucket: one JSON
/// op per stdin line, one JSON result per stdout line.
#[derive(Debug, Parser)]
#[command(
    name = "etl-rpm-rs",
    version,
    about,
    after_help = "Example:\n  echo '{\"op\":\"peek\",\"state\":\"./rpm.json\",\"rpm\":39,\"now\":0}' | etl-rpm-rs"
)]
pub struct Args {}

fn view_json(view: &StateView) -> serde_json::Value {
    serde_json::json!({
        "rpm_limit": view.rpm_limit,
        "tokens_available": view.tokens_available,
        "retry_after_s": view.retry_after_s,
        "observed_at": view.observed_at,
    })
}

fn run_op(op: &serde_json::Value) -> Result<serde_json::Value, String> {
    let op_name = op
        .get("op")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing op".to_string())?;
    let state_path = op
        .get("state")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing state".to_string())?;
    let rpm = op
        .get("rpm")
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .unwrap_or(NVIDIA_RPM_CEILING);
    let now = op.get("now").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let bucket = TokenBucket::new(PathBuf::from(state_path), rpm);

    match op_name {
        "acquire" => {
            let n = op.get("n").and_then(|v| v.as_f64()).unwrap_or(1.0);
            let (granted, view) =
                bucket.acquire(n, now).map_err(|e| e.to_string())?;
            let mut v = view_json(&view);
            // view_json always builds a json! object, so the object
            // arm always matches — but a non-object here is a typed
            // error (C9), never a panic.
            match v.as_object_mut() {
                Some(obj) => {
                    obj.insert("granted".to_string(), serde_json::json!(granted));
                }
                None => return Err("internal: view_json did not return an object".to_string()),
            }
            Ok(v)
        }
        "peek" => Ok(view_json(&bucket.peek(now))),
        "set_limit" => {
            let reason = op.get("reason").and_then(|v| v.as_str()).unwrap_or("");
            let view = bucket
                .set_limit(rpm, reason, now)
                .map_err(|e| e.to_string())?;
            Ok(view_json(&view))
        }
        "reset" => {
            bucket.reset_for_tests();
            Ok(serde_json::json!({"ok": true}))
        }
        "corrupt" => {
            let _ = std::fs::write(state_path, b"not-json{{{");
            Ok(serde_json::json!({"ok": true}))
        }
        other => Err(format!("unknown op: {other}")),
    }
}

/// The stdin JSONL loop. Runs until stdin closes; every line gets
/// exactly one JSON line on stdout (an error op yields `{"error": ...}`).
pub fn run_stdin_loop() {
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }
        let result = match serde_json::from_str::<serde_json::Value>(&line) {
            Ok(op) => run_op(&op),
            Err(e) => Err(format!("bad json: {e}")),
        };
        let payload = match result {
            Ok(v) => v,
            Err(e) => serde_json::json!({"error": e}),
        };
        let _ = writeln!(out, "{}", serde_json::to_string(&payload).unwrap_or_default());
        let _ = out.flush();
    }
}
