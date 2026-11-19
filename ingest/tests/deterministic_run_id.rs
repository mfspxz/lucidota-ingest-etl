//! Deterministic run-id CLI tests (CHIMNEY 10/10 D1).
//!
//! Runs the real `ingest` binary over small fixtures and asserts:
//! - the same corpus twice (different out dirs) → the same
//!   default run-id, and byte-identical data files;
//! - a different corpus → a different default run-id;
//! - an explicit --run-id is honored verbatim;
//! - --seed changes the run-id; the same seed reproduces it;
//! - run-params.json records the seed and the derivation.
//!
//! The derivation formula itself is unit-tested in
//! `ingest/src/lib.rs` (`derive_run_id_*`); these tests prove the
//! CLI wires it (default path, no --run-id given).
//!
//! Run `cargo build --workspace` before `cargo test --workspace`
//! (the documented verify flow).

use std::path::PathBuf;
use std::process::Command;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ingest_runid_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn fixture_corpus(base: &PathBuf, name: &str, extra: &str) -> PathBuf {
    let corpus = base.join(name);
    std::fs::create_dir_all(&corpus).unwrap();
    std::fs::write(corpus.join("hello.txt"), "hello pipeline\nworld of graphs\n").unwrap();
    std::fs::write(
        corpus.join("notes.md"),
        format!("# Notes\n\nSome text about Rust and graphs.{extra}\n"),
    )
    .unwrap();
    corpus
}

fn run_ingest(corpus: &PathBuf, out: &PathBuf, extra_args: &[&str]) -> serde_json::Value {
    let bin = env!("CARGO_BIN_EXE_ingest");
    let mut cmd = Command::new(bin);
    cmd.args([
        "--corpus",
        "runid-test",
        "--root",
        corpus.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--no-embed",
    ]);
    cmd.args(extra_args);
    let output = cmd.output().expect("run ingest binary");
    assert!(
        output.status.success(),
        "ingest failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_str(
        &std::fs::read_to_string(out.join("run-summary.json")).expect("run-summary.json written"),
    )
    .expect("run-summary.json parses")
}

#[test]
fn same_corpus_twice_yields_the_same_run_id_and_identical_data() {
    let base = unique_temp_dir("same");
    let corpus = fixture_corpus(&base, "corpus", "");
    let out1 = base.join("out1");
    let out2 = base.join("out2");
    let s1 = run_ingest(&corpus, &out1, &[]);
    let s2 = run_ingest(&corpus, &out2, &[]);
    let id1 = s1["run_id"].as_str().unwrap();
    let id2 = s2["run_id"].as_str().unwrap();
    assert_eq!(id1, id2, "same corpus must derive the same run-id");
    assert!(id1.starts_with("ingest-runid-test-"), "{id1}");
    // Data files byte-identical across the two runs (the README
    // determinism claim, pinned by a test, not just re-verified).
    for name in ["files.jsonl", "chunks.jsonl", "entities.jsonl", "edges.jsonl"] {
        let a = std::fs::read(out1.join(name)).unwrap();
        let b = std::fs::read(out2.join(name)).unwrap();
        assert_eq!(a, b, "{name} must be byte-identical across runs");
    }
    // run-params records the seed (default 0) and the derivation.
    let rp: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out1.join("run-params.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(rp["seed"], 0);
    assert!(
        rp["run_id_derivation"].as_str().unwrap_or("").contains("chimney-run-id/1"),
        "run-params must record the derivation: {rp}"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn different_corpus_yields_a_different_run_id() {
    let base = unique_temp_dir("diff");
    let corpus_a = fixture_corpus(&base, "corpus-a", "");
    let corpus_b = fixture_corpus(&base, "corpus-b", " Extra sentence, different size.");
    let id_a = run_ingest(&corpus_a, &base.join("out-a"), &[])["run_id"]
        .as_str()
        .unwrap()
        .to_string();
    let id_b = run_ingest(&corpus_b, &base.join("out-b"), &[])["run_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_ne!(id_a, id_b, "different corpora must derive different run-ids");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn explicit_run_id_is_honored_and_seed_changes_the_default() {
    let base = unique_temp_dir("explicit");
    let corpus = fixture_corpus(&base, "corpus", "");
    let explicit = run_ingest(&corpus, &base.join("out-x"), &["--run-id", "my-run-42"])["run_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(explicit, "my-run-42", "explicit --run-id must be honored verbatim");
    let default = run_ingest(&corpus, &base.join("out-d"), &[])["run_id"]
        .as_str()
        .unwrap()
        .to_string();
    let seeded = run_ingest(&corpus, &base.join("out-s"), &["--seed", "7"])["run_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_ne!(default, seeded, "--seed must change the derived run-id");
    let seeded_again = run_ingest(&corpus, &base.join("out-s2"), &["--seed", "7"])["run_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(seeded, seeded_again, "the same seed must reproduce the run-id");
    let rp: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(base.join("out-s").join("run-params.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(rp["seed"], 7, "run-params must record the seed given");
    let _ = std::fs::remove_dir_all(&base);
}
