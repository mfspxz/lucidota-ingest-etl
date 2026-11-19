//! `chimney determinism-proof` integration tests (CHIMNEY 10/10
//! D1): the G1.3 double-ingest proof as a binary command.
//!
//! - PASS on the standard synthetic fixture (29-file gate corpus);
//! - PASS on a small real corpus via --root;
//! - FAIL honestly when the input mutates between runs
//!   (--mutate-between), proving the command can fail;
//! - FAIL closed on a stale work dir (a previous state.sqlite
//!   would make run 1 vacuous), and --clean re-runs it;
//! - --help / --version behave like every other subcommand.
//!
//! Run `cargo build --workspace` before `cargo test --workspace`
//! (the documented verify flow) — the tests resolve the `chimney`
//! binary from the target dir.

use std::path::PathBuf;
use std::process::Command;

fn chimney() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_chimney"))
}

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "chimney_proof_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn run_proof(args: &[&str]) -> std::process::Output {
    Command::new(chimney())
        .arg("determinism-proof")
        .args(args)
        .output()
        .expect("spawn chimney determinism-proof")
}

/// The two `dump sha256=` values printed by the proof.
fn dump_hashes(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .filter_map(|l| l.split("dump sha256=").nth(1))
        .map(|h| h.trim().to_string())
        .collect()
}

#[test]
fn proof_passes_on_the_synthetic_gate_corpus() {
    let base = tmpdir("synthetic");
    let work = base.join("work");
    let out = run_proof(&["--synthetic", "--work", work.to_str().unwrap()]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "proof must PASS on the synthetic fixture: exit {} stdout={stdout} stderr={stderr}",
        out.status
    );
    assert!(stdout.contains("PASS"), "{stdout}");
    assert!(stdout.contains("run 2: 0 provider calls"), "{stdout}");
    let hashes = dump_hashes(&stdout);
    assert_eq!(hashes.len(), 2, "two dump hashes must be printed: {stdout}");
    assert_eq!(hashes[0], hashes[1], "run dumps must be byte-identical: {stdout}");
    assert!(work.join("state.sqlite").is_file(), "state DB kept for inspection");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn proof_passes_on_a_real_corpus() {
    let base = tmpdir("real");
    let corpus = base.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    // Long enough to clear the WO-066 quality ledger (≥120 chars)
    // and carrying a `# ` heading (WO-051 format detection).
    std::fs::write(
        corpus.join("one.md"),
        "# One\n\nReal corpus text about graphs and pipelines. The proof must pass on ordinary markdown, not only on the synthetic fixture.\n",
    )
    .unwrap();
    std::fs::write(
        corpus.join("two.md"),
        "# Two\n\nMore real corpus text about determinism and receipts. Two files are enough: run 1 embeds, run 2 must not.\n",
    )
    .unwrap();
    let work = base.join("work");
    let out = run_proof(&[
        "--root",
        corpus.to_str().unwrap(),
        "--work",
        work.to_str().unwrap(),
    ]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "proof must PASS on a real corpus: exit {} stdout={stdout} stderr={stderr}",
        out.status
    );
    assert!(stdout.contains("PASS"), "{stdout}");
    let hashes = dump_hashes(&stdout);
    assert_eq!(hashes.len(), 2, "{stdout}");
    assert_eq!(hashes[0], hashes[1], "{stdout}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn proof_fails_honestly_when_the_input_mutates_between_runs() {
    let base = tmpdir("mutated");
    let work = base.join("work");
    let out = run_proof(&[
        "--synthetic",
        "--work",
        work.to_str().unwrap(),
        "--mutate-between",
        "a01.md",
    ]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "a mutated input must FAIL the proof (exit 1): stdout={stdout} stderr={stderr}"
    );
    assert!(stdout.contains("FAIL"), "{stdout}");
    // The failure must be the honest one: run 2 saw a new chunk
    // and called the provider for it.
    assert!(
        stdout.contains("provider calls (must be 0)"),
        "failure must name the second-run provider calls: {stdout}"
    );
    let hashes = dump_hashes(&stdout);
    assert_eq!(hashes.len(), 2, "{stdout}");
    assert_ne!(hashes[0], hashes[1], "mutated dumps must differ: {stdout}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn proof_refuses_a_stale_work_dir_and_clean_reruns_it() {
    let base = tmpdir("stale");
    let work = base.join("work");
    let first = run_proof(&["--synthetic", "--work", work.to_str().unwrap()]);
    assert!(first.status.success(), "first proof run must pass");
    let second = run_proof(&["--synthetic", "--work", work.to_str().unwrap()]);
    assert_eq!(
        second.status.code(),
        Some(1),
        "a stale work dir must fail closed: {}",
        String::from_utf8_lossy(&second.stdout)
    );
    assert!(
        String::from_utf8_lossy(&second.stderr).contains("state.sqlite"),
        "stale-dir failure must name state.sqlite: stdout={} stderr={}",
        String::from_utf8_lossy(&second.stdout),
        String::from_utf8_lossy(&second.stderr)
    );
    let cleaned = run_proof(&["--synthetic", "--work", work.to_str().unwrap(), "--clean"]);
    assert!(
        cleaned.status.success(),
        "--clean must re-run the proof: {}",
        String::from_utf8_lossy(&cleaned.stdout)
    );
    assert!(
        String::from_utf8_lossy(&cleaned.stdout).contains("PASS"),
        "{}",
        String::from_utf8_lossy(&cleaned.stdout)
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn proof_usage_errors_are_exit_2() {
    // No corpus at all.
    let out = run_proof(&["--work", tmpdir("usage").join("w").to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2), "no corpus must be a usage error");
    // --mutate-between with a real root is refused (it writes).
    let base = tmpdir("usage2");
    let corpus = base.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    let out = run_proof(&[
        "--root",
        corpus.to_str().unwrap(),
        "--work",
        base.join("w").to_str().unwrap(),
        "--mutate-between",
        "a.md",
    ]);
    assert_eq!(
        out.status.code(),
        Some(2),
        "--mutate-between with --root must be a usage error"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn proof_help_and_version() {
    for flag in ["--help", "--version"] {
        let out = Command::new(chimney())
            .args(["determinism-proof", flag])
            .output()
            .unwrap();
        assert!(out.status.success(), "determinism-proof {flag}: exit {}", out.status);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(!stdout.trim().is_empty(), "determinism-proof {flag}: empty stdout");
        if flag == "--help" {
            assert!(stdout.contains("Example"), "{stdout}");
        }
        if flag == "--version" {
            assert!(stdout.contains("0.1.0"), "{stdout}");
        }
    }
}
