//! Egress-gate integration tests (CHIMNEY 10/10 D5): the real
//! `nv-embed` shim fails closed without a per-run opt-in and proceeds
//! with one — with ZERO network in every case.
//!
//! Zero-network proof: every opt-in case uses a FIXED model (no
//! `/v1/models` probe) and an EMPTY input file (zero batches, zero
//! provider calls). A gated case never gets past the gate, so it
//! cannot dial either. No live key, no authd, no proxy traffic.
//!
//! Env is controlled per child process (`.env_remove` / `.env`), so
//! these tests are hermetic regardless of the ambient environment.

use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_nv-embed"))
}

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "nv_embed_gate_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// Empty input + fixed model + the given extra args/env, run with the
/// egress env var removed unless the caller sets it.
fn run_case(
    dir: &PathBuf,
    extra_args: &[&str],
    egress_env: Option<&str>,
) -> std::process::Output {
    let input = dir.join("in.jsonl");
    std::fs::write(&input, "").unwrap();
    let mut cmd = Command::new(bin());
    cmd.args([
        input.to_str().unwrap(),
        dir.join("out.jsonl").to_str().unwrap(),
        dir.join("model.json").to_str().unwrap(),
        "nvidia/nemotron-3.5-embed-1b",
    ])
    .args(extra_args)
    .env_remove("CHIMNEY_ALLOW_EGRESS");
    if let Some(v) = egress_env {
        cmd.env("CHIMNEY_ALLOW_EGRESS", v);
    }
    cmd.output().expect("spawn nv-embed")
}

#[test]
fn no_opt_in_fails_closed_before_any_network() {
    let dir = tmpdir("denied");
    // model=auto on the CLI (not the fixed model): the run WOULD probe
    // /v1/models first — the gate must fire before that probe.
    let input = dir.join("in.jsonl");
    std::fs::write(&input, "{\"chunk_id\":\"c0\",\"text\":\"hello\"}\n").unwrap();
    let out = Command::new(bin())
        .args([
            input.to_str().unwrap(),
            dir.join("out.jsonl").to_str().unwrap(),
            dir.join("model.json").to_str().unwrap(),
            "auto",
        ])
        .env_remove("CHIMNEY_ALLOW_EGRESS")
        .output()
        .expect("spawn nv-embed");
    assert_eq!(out.status.code(), Some(1), "gate denial must exit 1");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("egress not allowed"), "{stderr:?}");
    assert!(stderr.contains("Fix: "), "{stderr:?}");
    assert!(stderr.contains("--allow-egress"), "{stderr:?}");
    // Not a transport/auth error: the gate fired first, so no network
    // call was attempted (a probe would have failed differently).
    assert!(!stderr.contains("authd"), "{stderr:?}");
    assert!(!stderr.contains("transport"), "{stderr:?}");
    // Zero side effects.
    assert!(!dir.join("out.jsonl").exists());
    assert!(!dir.join("out.jsonl.tmp").exists());
    assert!(!dir.join("out.jsonl.batches.jsonl").exists());
    assert!(!dir.join("model.json").exists());
}

#[test]
fn env_value_other_than_1_does_not_opt_in() {
    for v in ["true", "yes", "0", ""] {
        let dir = tmpdir("badenv");
        let out = run_case(&dir, &[], Some(v));
        assert_eq!(
            out.status.code(),
            Some(1),
            "CHIMNEY_ALLOW_EGRESS={v:?} must not opt in"
        );
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("egress not allowed"),
            "CHIMNEY_ALLOW_EGRESS={v:?}"
        );
    }
}

#[test]
fn flag_opt_in_proceeds_and_receipts_the_run() {
    let dir = tmpdir("flag");
    let out = run_case(&dir, &["--allow-egress"], None);
    assert!(
        out.status.success(),
        "opt-in empty run must succeed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let model: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("model.json")).unwrap()).unwrap();
    assert_eq!(model["egress_opt_in"], "flag");
    assert_eq!(model["egress_batches"], serde_json::json!([]));
    assert_eq!(model["texts"], 0);
    // The batches checkpoint exists (empty — zero batches sent).
    assert!(dir.join("out.jsonl.batches.jsonl").exists());
    assert_eq!(
        std::fs::read_to_string(dir.join("out.jsonl.batches.jsonl")).unwrap(),
        ""
    );
}

#[test]
fn env_opt_in_proceeds_and_receipts_the_run() {
    let dir = tmpdir("env");
    let out = run_case(&dir, &[], Some("1"));
    assert!(
        out.status.success(),
        "env opt-in empty run must succeed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let model: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("model.json")).unwrap()).unwrap();
    assert_eq!(model["egress_opt_in"], "env");
    assert_eq!(model["egress_batches"], serde_json::json!([]));
}
