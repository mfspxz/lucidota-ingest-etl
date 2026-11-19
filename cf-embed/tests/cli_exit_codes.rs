//! Binary-path exit-code pins (CHIMNEY 10/10 B1-residue): the real
//! `cf-embed` shim exits 0 ok / 1 failure / 2 usage. Every failure
//! case here fails BEFORE any network call (config/input/output
//! errors), so a dummy `CF_AI_PROXY_KEY` is enough — no live key,
//! no proxy traffic.

use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_cf-embed"))
}

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "cf_embed_cli_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn write_model(dir: &PathBuf, model: &str, dims: usize) -> PathBuf {
    let p = dir.join("model.json");
    std::fs::write(
        &p,
        serde_json::to_string(&serde_json::json!({"model": model, "dims": dims})).unwrap(),
    )
    .unwrap();
    p
}

fn write_input(dir: &PathBuf) -> PathBuf {
    let p = dir.join("in.jsonl");
    std::fs::write(&p, "{\"chunk_id\":\"c0\",\"text\":\"hello\"}\n").unwrap();
    p
}

/// Run the shim with a dummy key (load_key accepts any non-empty
/// env value; every case below fails before any POST).
fn run(args: &[&str]) -> std::process::Output {
    Command::new(bin())
        .args(args)
        .env("CF_AI_PROXY_KEY", "test-dummy-key")
        .output()
        .expect("spawn cf-embed")
}

#[test]
fn no_args_exits_2() {
    let out = Command::new(bin()).output().expect("spawn cf-embed");
    assert_eq!(out.status.code(), Some(2), "no args must exit 2");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("Usage"), "{stderr:?}");
}

#[test]
fn unknown_model_exits_2() {
    let dir = tmpdir("badmodel");
    let model = write_model(&dir, "@cf/baai/bge-nope", 1024);
    let input = write_input(&dir);
    let out_path = dir.join("out.jsonl");
    let out = run(&[
        input.to_str().unwrap(),
        out_path.to_str().unwrap(),
        model.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(2), "unknown model must exit 2");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("not in the Cloudflare allowlist"),
        "{stderr:?}"
    );
    assert!(
        !stderr.contains("400"),
        "config error must not trigger bisection: {stderr:?}"
    );
}

#[test]
fn missing_model_file_exits_2() {
    let dir = tmpdir("nomodel");
    let input = write_input(&dir);
    let out_path = dir.join("out.jsonl");
    let out = run(&[
        input.to_str().unwrap(),
        out_path.to_str().unwrap(),
        dir.join("nope.json").to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(2), "missing model.json must exit 2");
}

#[test]
fn missing_input_file_exits_2() {
    let dir = tmpdir("noinput");
    let model = write_model(&dir, "@cf/baai/bge-m3", 1024);
    let out_path = dir.join("out.jsonl");
    let out = run(&[
        dir.join("nope.jsonl").to_str().unwrap(),
        out_path.to_str().unwrap(),
        model.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(2), "missing input must exit 2");
}

#[test]
fn bad_input_json_exits_1() {
    let dir = tmpdir("badjson");
    let model = write_model(&dir, "@cf/baai/bge-m3", 1024);
    let input = dir.join("in.jsonl");
    std::fs::write(&input, "{not json\n").unwrap();
    let out_path = dir.join("out.jsonl");
    let out = run(&[
        input.to_str().unwrap(),
        out_path.to_str().unwrap(),
        model.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(1), "bad input JSON must exit 1");
}

#[test]
fn unwritable_output_exits_1() {
    let dir = tmpdir("noout");
    let model = write_model(&dir, "@cf/baai/bge-m3", 1024);
    let input = write_input(&dir);
    let out_path = dir.join("missing-dir").join("out.jsonl");
    let out = run(&[
        input.to_str().unwrap(),
        out_path.to_str().unwrap(),
        model.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(1), "unwritable output must exit 1");
}

#[test]
fn egress_gate_denies_without_opt_in() {
    // D5: valid model + input + dummy key, no --allow-egress →
    // exit 2 (usage) with the gate message — before any POST (the
    // dummy key would 401 if a POST were attempted, so a 401 here
    // would prove the gate did NOT fire). The output file is created
    // but stays empty; no batches file is created.
    let dir = tmpdir("gate");
    let model = write_model(&dir, "@cf/baai/bge-m3", 1024);
    let input = write_input(&dir);
    let out_path = dir.join("out.jsonl");
    let out = Command::new(bin())
        .args([
            input.to_str().unwrap(),
            out_path.to_str().unwrap(),
            model.to_str().unwrap(),
        ])
        .env("CF_AI_PROXY_KEY", "test-dummy-key")
        .env_remove("CHIMNEY_ALLOW_EGRESS")
        .output()
        .expect("spawn cf-embed");
    assert_eq!(out.status.code(), Some(2), "gate denial must exit 2");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("egress not allowed"), "{stderr:?}");
    assert!(stderr.contains("Fix: "), "{stderr:?}");
    assert!(stderr.contains("--allow-egress"), "{stderr:?}");
    assert!(
        !stderr.contains("400"),
        "gate message must not trigger bisection: {stderr:?}"
    );
    assert!(
        !stderr.contains("401"),
        "a 401 would mean a POST was attempted: {stderr:?}"
    );
    assert_eq!(std::fs::read_to_string(&out_path).unwrap(), "");
    assert!(!dir.join("out.jsonl.batches.jsonl").exists());
}
