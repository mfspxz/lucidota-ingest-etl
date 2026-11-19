//! Egress-gate integration tests (CHIMNEY 10/10 D5): the real
//! `fb-embed` shim fails closed without a per-run opt-in and proceeds
//! with one — with ZERO network in every case.
//!
//! Zero-network proof: every opt-in case uses an EMPTY input file
//! (zero batches, zero provider calls). A gated case never gets past
//! the gate, so it cannot dial either. The key file is a dummy in a
//! temp HOME — never a live key.
//!
//! Env is controlled per child process (`.env_remove` / `.env`), so
//! these tests are hermetic regardless of the ambient environment.

use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_fb-embed"))
}

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "fb_embed_gate_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// A temp HOME holding a dummy MISTRAL_KEY (fb-embed reads the key
/// file at startup; the value is never used — zero batches are sent).
fn home_with_dummy_key(dir: &PathBuf) -> PathBuf {
    let home = dir.join("home");
    std::fs::create_dir_all(home.join("workspace/keys")).unwrap();
    std::fs::write(home.join("workspace/keys/MISTRAL_KEY"), "test-dummy-key\n").unwrap();
    home
}

fn run_case(
    dir: &PathBuf,
    extra_args: &[&str],
    egress_env: Option<&str>,
    home: Option<&PathBuf>,
) -> std::process::Output {
    let input = dir.join("in.jsonl");
    std::fs::write(&input, "").unwrap();
    let mut cmd = Command::new(bin());
    cmd.args([
        "mistral",
        input.to_str().unwrap(),
        dir.join("out.jsonl").to_str().unwrap(),
        dir.join("model.json").to_str().unwrap(),
    ])
    .args(extra_args)
    .env_remove("CHIMNEY_ALLOW_EGRESS");
    if let Some(v) = egress_env {
        cmd.env("CHIMNEY_ALLOW_EGRESS", v);
    }
    if let Some(h) = home {
        cmd.env("HOME", h);
    }
    cmd.output().expect("spawn fb-embed")
}

#[test]
fn no_opt_in_fails_closed_before_key_read_or_network() {
    let dir = tmpdir("denied");
    // No HOME override, no key file needed: the gate fires before the
    // provider key is even read. Point HOME at an empty temp dir to
    // prove it — a missing key must NOT be the error.
    let empty_home = dir.join("empty-home");
    std::fs::create_dir_all(&empty_home).unwrap();
    let input = dir.join("in.jsonl");
    std::fs::write(&input, "{\"chunk_id\":\"c0\",\"text\":\"hello\"}\n").unwrap();
    let out = Command::new(bin())
        .args([
            "mistral",
            input.to_str().unwrap(),
            dir.join("out.jsonl").to_str().unwrap(),
            dir.join("model.json").to_str().unwrap(),
        ])
        .env_remove("CHIMNEY_ALLOW_EGRESS")
        .env("HOME", &empty_home)
        .output()
        .expect("spawn fb-embed");
    assert_eq!(out.status.code(), Some(1), "gate denial must exit 1");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("egress not allowed"), "{stderr:?}");
    assert!(stderr.contains("Fix: "), "{stderr:?}");
    assert!(stderr.contains("--allow-egress"), "{stderr:?}");
    // Not an auth error: the gate fired before the key read.
    assert!(!stderr.contains("cannot read MISTRAL_KEY"), "{stderr:?}");
    assert!(!stderr.contains("auth"), "{stderr:?}");
    // Zero side effects.
    assert!(!dir.join("out.jsonl").exists());
    assert!(!dir.join("out.jsonl.tmp").exists());
    assert!(!dir.join("out.jsonl.batches.jsonl").exists());
    assert!(!dir.join("model.json").exists());
}

#[test]
fn flag_opt_in_proceeds_and_receipts_the_run() {
    let dir = tmpdir("flag");
    let home = home_with_dummy_key(&dir);
    let out = run_case(&dir, &["--allow-egress"], None, Some(&home));
    assert!(
        out.status.success(),
        "opt-in empty run must succeed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let model: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("model.json")).unwrap()).unwrap();
    assert_eq!(model["provider"], "mistral");
    assert_eq!(model["model"], "mistral-embed");
    assert_eq!(model["egress_opt_in"], "flag");
    assert_eq!(model["egress_batches"], serde_json::json!([]));
    assert!(dir.join("out.jsonl.batches.jsonl").exists());
}

#[test]
fn env_opt_in_proceeds_and_receipts_the_run() {
    let dir = tmpdir("env");
    let home = home_with_dummy_key(&dir);
    let out = run_case(&dir, &[], Some("1"), Some(&home));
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
