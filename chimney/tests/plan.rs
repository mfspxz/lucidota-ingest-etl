//! `chimney plan` tests (CHIMNEY 10/10 B4): dry-run preview.
//!
//! - plan on the standard e2e fixture (the same 2-file corpus the
//!   `chimney ingest` equivalence test in `cli_smoke.rs` uses),
//!   with every reported number pinned
//! - plan counts agree with a REAL `chimney ingest --no-embed` run
//!   on a fixture with excluded dirs, a too-large file, a non-UTF8
//!   file, and a multi-chunk file (walk/chunk drift guard)
//! - bad config fails closed (exit 1) with a `Fix:` line; a valid
//!   config passes with 0 findings
//! - zero-write proof: corpus + out dir + DB byte-identical after
//!   plan; the out dir is NOT created
//! - zero-network proof: plan succeeds with the endpoint pointed at
//!   127.0.0.1:1 (nothing listens there — a dial would fail), plus a
//!   static grep proof that `src/plan.rs` has no network/write calls
//! - exit codes: 0 valid plan, 1 plan failed, 2 usage

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn chimney() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_chimney"))
}

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "chimney_plan_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// The standard e2e fixture: the same 2-file corpus as the ingest
/// equivalence test in `cli_smoke.rs`.
fn e2e_fixture(base: &Path) -> PathBuf {
    let corpus = base.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    std::fs::write(corpus.join("a.md"), "# A\n\nHello world.\n").unwrap();
    std::fs::write(corpus.join("b.md"), "# B\n\nSecond file here.\n").unwrap();
    corpus
}

fn plan_cmd(corpus: &Path, out: &Path) -> Command {
    let mut cmd = Command::new(chimney());
    cmd.args([
        "plan",
        "--corpus",
        "e2e",
        "--root",
        corpus.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    cmd
}

/// Recursive snapshot: rel path -> file bytes.
fn snapshot(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        if !d.is_dir() {
            continue;
        }
        for e in std::fs::read_dir(&d).unwrap() {
            let e = e.unwrap().path();
            if e.is_dir() {
                stack.push(e);
            } else if e.is_file() {
                let rel = e.strip_prefix(dir).unwrap().to_string_lossy().into_owned();
                out.insert(rel, std::fs::read(&e).unwrap());
            }
        }
    }
    out
}

#[test]
fn plan_help_and_version() {
    for flag in ["--help", "--version"] {
        let out = Command::new(chimney())
            .args(["plan", flag])
            .output()
            .unwrap();
        assert!(out.status.success(), "chimney plan {flag}: exit {}", out.status);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(!stdout.trim().is_empty(), "chimney plan {flag}: empty stdout");
        if flag == "--version" {
            assert!(stdout.contains("0.1.0"), "plan --version: {stdout:?}");
        }
        if flag == "--help" {
            assert!(stdout.contains("Example"), "plan --help must include an example: {stdout:?}");
            assert!(stdout.contains("--endpoint-override"), "plan --help must document --endpoint-override: {stdout:?}");
        }
    }
    // Top-level help lists plan.
    let out = Command::new(chimney()).arg("--help").output().unwrap();
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("plan"),
        "chimney --help must list plan"
    );
}

#[test]
fn plan_on_standard_e2e_fixture() {
    let base = tmpdir("e2e");
    let corpus = e2e_fixture(&base);
    let out_dir = base.join("out");
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--run-id", "plan-e2e-1"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "plan failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    // Files: "# A\n\nHello world.\n" (18 bytes) + "# B\n\nSecond file
    // here.\n" (23 bytes) = 41 bytes total.
    assert!(stdout.contains("files: 2 to ingest (41 bytes total); skipped: 0 too_large, 0 non_utf8"), "{stdout}");
    // Chunks: one per file (both fit in a single 2000-char chunk).
    assert!(stdout.contains("chunks: 2 (estimate"), "{stdout}");
    // Provider/model/dims/config from the loader's provider table
    // (nvidia default row).
    assert!(stdout.contains("provider nvidia, model nvidia/nemotron-3.5-embed-1b"), "{stdout}");
    assert!(stdout.contains("dims 2048"), "{stdout}");
    assert!(stdout.contains("config nemotron-3.5-embed-1b/passage/float32"), "{stdout}");
    // Egress: chunk texts are "# A\n\nHello world." (17 bytes) +
    // "# B\n\nSecond file here." (22 bytes) = 39 bytes.
    assert!(
        stdout.contains("egress: 39 bytes of chunk text would leave the box -> integrate.api.nvidia.com"),
        "{stdout}"
    );
    // Contracts from etl-schema's shipped YAMLs (D2: the full
    // ingest-run set, derived from the registry in-test so a version
    // bump cannot drift the test — the plan must print exactly what
    // the registry holds).
    let expected_contracts = etl_schema::ingest_run_contracts()
        .expect("ingest-run contracts parse")
        .iter()
        .map(|c| {
            format!(
                "{} v{} ({})",
                c.name,
                c.version,
                if c.freeze { "frozen" } else { "not frozen" }
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    assert_eq!(expected_contracts.matches(" v").count(), 11);
    assert!(
        stdout.contains(&format!("contracts: {expected_contracts}")),
        "{stdout}"
    );
    // The run-id that would be used.
    assert!(stdout.contains("run-id: plan-e2e-1"), "{stdout}");
    // Default run-id (D1): derived deterministically from the run
    // inputs — ingest-<corpus>-<16 hex>, stable across runs.
    let out2 = plan_cmd(&corpus, &out_dir).output().unwrap();
    assert!(out2.status.success());
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    let run_id2 = stdout2
        .lines()
        .find(|l| l.starts_with("run-id: "))
        .expect("plan prints a run-id")
        .trim_start_matches("run-id: ")
        .trim()
        .to_string();
    assert!(
        run_id2.starts_with("ingest-e2e-") && run_id2.len() == "ingest-e2e-".len() + 16,
        "default run-id must be ingest-e2e-<16 hex>: {run_id2}"
    );
    assert!(
        run_id2["ingest-e2e-".len()..].chars().all(|c| c.is_ascii_hexdigit()),
        "run-id suffix must be hex: {run_id2}"
    );
    let out3 = plan_cmd(&corpus, &out_dir).output().unwrap();
    assert!(out3.status.success());
    let stdout3 = String::from_utf8_lossy(&out3.stdout);
    let run_id3 = stdout3
        .lines()
        .find(|l| l.starts_with("run-id: "))
        .expect("plan prints a run-id")
        .trim_start_matches("run-id: ")
        .trim()
        .to_string();
    assert_eq!(run_id2, run_id3, "plan run-id must be stable across runs");
}

#[test]
fn plan_run_id_agrees_with_real_ingest_run() {
    // D1: plan's predicted default run-id must EQUAL the run-id a
    // real `chimney ingest` run derives over the same inputs
    // (same corpus, same flags: --no-embed, default model/seed).
    let base = tmpdir("runid-agree");
    let corpus = e2e_fixture(&base);
    let out_dir = base.join("out");
    let plan_out = plan_cmd(&corpus, &out_dir)
        .arg("--no-embed")
        .output()
        .unwrap();
    assert!(plan_out.status.success(), "plan failed");
    let plan_stdout = String::from_utf8_lossy(&plan_out.stdout);
    let plan_id = plan_stdout
        .lines()
        .find(|l| l.starts_with("run-id: "))
        .expect("plan prints a run-id")
        .trim_start_matches("run-id: ")
        .trim()
        .to_string();
    let ingest_out = Command::new(chimney())
        .args([
            "ingest",
            "--corpus",
            "e2e",
            "--root",
            corpus.to_str().unwrap(),
            "--out",
            out_dir.to_str().unwrap(),
            "--no-embed",
        ])
        .output()
        .unwrap();
    assert!(
        ingest_out.status.success(),
        "ingest failed: {}",
        String::from_utf8_lossy(&ingest_out.stderr)
    );
    let summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_dir.join("run-summary.json")).unwrap(),
    )
    .unwrap();
    let ingest_id = summary["run_id"].as_str().unwrap();
    assert_eq!(
        plan_id, ingest_id,
        "plan's predicted run-id must equal the real run's derived run-id"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn plan_counts_agree_with_real_run() {
    let base = tmpdir("agree");
    let corpus = base.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    // Ingestible files.
    std::fs::write(corpus.join("small.md"), "# Small\n\nTiny.\n").unwrap();
    // Multi-chunk file: one 5000-char paragraph -> 3 hard-split
    // chunks (2000 + 2000 + 1000, plus overlap carries).
    std::fs::write(corpus.join("big.md"), "x".repeat(5000)).unwrap();
    // Excluded dirs (walk must not descend): .git, target,
    // node_modules, plus an extra-excluded dir.
    for d in [".git", "target", "node_modules", "vendored"] {
        let dir = corpus.join(d);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("hidden.md"), "# Hidden\n\nMust not count.\n").unwrap();
    }
    // Non-UTF8 file: skipped by both plan and the real run.
    std::fs::write(corpus.join("binary.bin"), [0xff, 0xfe, 0x00, 0x01]).unwrap();
    // Too-large file (C7fix): 20,000 bytes against a 10,000-byte cap
    // (big.md at 5,000 bytes stays under it). Before the C7fix the
    // REAL run failed closed on this — WalkStage's `too_large`
    // record carries no `sha256_raw`, so NormalizeStage's C7 output
    // gate rejected it — and this fixture had no too-large file.
    // The gate now treats `sha256_raw` as optional on skips, so the
    // run completes and plan/run agreement covers the skip too.
    std::fs::write(corpus.join("huge.md"), "z".repeat(20_000)).unwrap();

    // Real run first (same --exclude-dir, same --max-file-bytes).
    let real_out = base.join("real-out");
    let real = Command::new(chimney())
        .args([
            "ingest",
            "--corpus",
            "agree",
            "--root",
            corpus.to_str().unwrap(),
            "--out",
            real_out.to_str().unwrap(),
            "--no-embed",
            "--run-id",
            "agree-1",
            "--exclude-dir",
            "vendored",
            "--max-file-bytes",
            "10000",
        ])
        .output()
        .unwrap();
    assert!(
        real.status.success(),
        "real ingest failed: {}",
        String::from_utf8_lossy(&real.stderr)
    );
    let real_files = std::fs::read_to_string(real_out.join("files.jsonl"))
        .unwrap()
        .lines()
        .count();
    let real_chunks = std::fs::read_to_string(real_out.join("chunks.jsonl"))
        .unwrap()
        .lines()
        .count();

    // Plan with the same args.
    let plan_out = base.join("plan-out");
    let planned = plan_cmd(&corpus, &plan_out)
        .args(["--exclude-dir", "vendored", "--max-file-bytes", "10000"])
        .output()
        .unwrap();
    assert!(
        planned.status.success(),
        "plan failed: {}",
        String::from_utf8_lossy(&planned.stderr)
    );
    let stdout = String::from_utf8_lossy(&planned.stdout);
    // small.md + big.md ingested; huge.md too_large, binary.bin
    // non_utf8; hidden files in excluded dirs never seen.
    assert!(
        stdout.contains(&format!("files: {real_files} to ingest")),
        "plan files must match real run ({real_files}): {stdout}"
    );
    assert!(
        stdout.contains(&format!("chunks: {real_chunks} (estimate")),
        "plan chunks must match real run ({real_chunks}): {stdout}"
    );
    assert!(stdout.contains("skipped: 1 too_large, 1 non_utf8"), "{stdout}");
    assert_eq!(real_files, 2, "small.md + big.md only");
    assert_eq!(real_chunks, 4, "1 (small) + 3 (big, hard-split)");
}

#[test]
fn plan_reports_skipped_files() {
    // A too-large file (via --max-file-bytes) and a non-UTF8 file
    // are both reported as skipped by plan — and (C7fix) the REAL
    // run now completes over the same fixture instead of failing
    // closed on the hash-less `too_large` record: the big file is
    // skipped, not failed, and the manifest seals.
    let base = tmpdir("skipped");
    let corpus = base.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    std::fs::write(corpus.join("ok.md"), "# Ok\n\nFine.\n").unwrap();
    std::fs::write(corpus.join("large.md"), "y".repeat(500)).unwrap();
    std::fs::write(corpus.join("binary.bin"), [0xff, 0xfe, 0x00, 0x01]).unwrap();
    let out_dir = base.join("out");
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--max-file-bytes", "100"])
        .output()
        .unwrap();
    assert!(out.status.success(), "plan failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("files: 1 to ingest"), "{stdout}");
    assert!(stdout.contains("skipped: 1 too_large, 1 non_utf8"), "{stdout}");

    // The real run over the same fixture, same cap: completes, the
    // manifest seals, and only ok.md lands in files.jsonl.
    let real_out = base.join("real-out");
    let real = Command::new(chimney())
        .args([
            "ingest",
            "--corpus",
            "skipped",
            "--root",
            corpus.to_str().unwrap(),
            "--out",
            real_out.to_str().unwrap(),
            "--no-embed",
            "--run-id",
            "skipped-1",
            "--max-file-bytes",
            "100",
        ])
        .output()
        .unwrap();
    assert!(
        real.status.success(),
        "real ingest with a too-large file must complete: {}",
        String::from_utf8_lossy(&real.stderr)
    );
    assert!(
        real_out.join("manifest.json").is_file(),
        "manifest must seal on a run with skipped files"
    );
    let files = std::fs::read_to_string(real_out.join("files.jsonl")).unwrap();
    assert_eq!(files.lines().count(), 1, "only ok.md lands: {files}");
    assert!(files.contains("ok.md"), "{files}");
    assert!(!files.contains("large.md"), "too_large file must not land: {files}");
    assert!(!files.contains("binary.bin"), "non_utf8 file must not land: {files}");
    let chunks = std::fs::read_to_string(real_out.join("chunks.jsonl")).unwrap();
    assert_eq!(chunks.lines().count(), 1, "one chunk from ok.md: {chunks}");
}

#[test]
fn bad_config_fails_closed_with_fix_line() {
    let base = tmpdir("badcfg");
    let corpus = e2e_fixture(&base);
    let out_dir = base.join("out");
    // Unknown key + missing required fields.
    let bad = base.join("bad.toml");
    std::fs::write(&bad, "[load]\ndbpath = \"x\"\n").unwrap();
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--config", bad.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "bad config must exit 1");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("unknown-key"), "{stderr}");
    assert!(stderr.contains("Fix:"), "bad config must print a Fix line: {stderr}");
    // Unparseable config also fails closed with a Fix line.
    let broken = base.join("broken.toml");
    std::fs::write(&broken, "[load\nthis is not toml = =\n").unwrap();
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--config", broken.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "unparseable config must exit 1");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("parse-error"), "{stderr}");
    assert!(stderr.contains("Fix:"), "{stderr}");
    // Missing config file fails closed too.
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--config", base.join("nope.toml").to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "missing config must exit 1");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("Fix:"),
        "missing config must print a Fix line"
    );
}

#[test]
fn valid_config_passes_with_zero_findings() {
    let base = tmpdir("goodcfg");
    let corpus = e2e_fixture(&base);
    let out_dir = base.join("out");
    let db = corpus.join("a.md");
    // Valid TOML config (same shape as etl-lint's own valid-config
    // test): paths must exist on disk.
    let good = base.join("good.toml");
    std::fs::write(
        &good,
        format!(
            "[load]\ndb_path = \"{db}\"\ninput_files = [\"{db}\"]\ninput_text_files = []\nbatch_size = 500\ndims = 0\ncreated_at = \"\"\nrejected_dir = \"\"\n\n[fallback]\nprovider = \"cohere\"\nbatch_size = 96\npace_secs = 3\nworkers = 1\ninput_type = \"search_document\"\n\n[pipeline]\nrun_dir = \"{dir}\"\nsource_root = \"{dir}\"\ninclude_extensions = [\"md\"]\nexclude_dirs = []\nmax_depth = 8\ndiscovered_at = 0\nrun_id = \"run-001\"\ndb_path = \"{db}\"\nmodel = \"@cf/baai/bge-m3\"\nmodel_config = \"@cf/baai/bge-m3/passage/float32\"\ncreated_at = \"\"\nembed_batch_size = 24\nembed_max_attempts = 3\nbase_backoff_ms = 100\nmax_backoff_ms = 10000\nmax_items = 10000\n",
            db = db.display(),
            dir = corpus.display(),
        ),
    )
    .unwrap();
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--config", good.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "valid config must pass: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("config: ") &&
        String::from_utf8_lossy(&out.stdout).contains("OK (0 findings)"),
        "valid config must report OK: {}",
        String::from_utf8_lossy(&out.stdout)
    );
}

#[test]
fn zero_write_proof() {
    let base = tmpdir("zerowrite");
    let corpus = e2e_fixture(&base);
    let out_dir = base.join("out");
    let db_path = base.join("state.sqlite");
    build_state_db(&db_path, 3, 2);
    let corpus_before = snapshot(&corpus);
    let db_before = std::fs::read(&db_path).unwrap();
    let base_before = snapshot(&base);
    assert!(!out_dir.exists(), "out dir must not exist before plan");

    let out = plan_cmd(&corpus, &out_dir)
        .args(["--db", db_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success(), "plan failed: {}", String::from_utf8_lossy(&out.stderr));

    // The out dir is NOT created.
    assert!(!out_dir.exists(), "plan must not create the out dir");
    // The corpus is byte-identical.
    assert_eq!(snapshot(&corpus), corpus_before, "plan must not touch the corpus");
    // The DB file is byte-identical (read-only open).
    assert_eq!(std::fs::read(&db_path).unwrap(), db_before, "plan must not touch the DB");
    // Nothing new anywhere under the base dir (no -wal/-shm, no
    // stray files).
    assert_eq!(snapshot(&base), base_before, "plan must create no files anywhere");
    // And the state summary was still produced.
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("state: db ") &&
        String::from_utf8_lossy(&out.stdout).contains("embedded 3, blocked 2"),
        "state summary missing: {}",
        String::from_utf8_lossy(&out.stdout)
    );
}

#[test]
fn zero_network_proof() {
    let base = tmpdir("zeronet");
    let corpus = e2e_fixture(&base);
    let out_dir = base.join("out");
    // Point the reported endpoint at 127.0.0.1:1 — nothing listens
    // there, so any dial would fail (connection refused). Plan must
    // still succeed: it never dials.
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--endpoint-override", "http://127.0.0.1:1/embeddings"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "plan with a dead endpoint must still succeed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout)
            .contains("egress: 39 bytes of chunk text would leave the box -> 127.0.0.1:1"),
        "override host must be the displayed destination: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    // An override with no host part is a usage error.
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--endpoint-override", "http://"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2), "unparseable override must exit 2");
}

#[test]
fn plan_source_has_no_network_or_write_calls() {
    // Grep-level proof (same shape as etl-lint's no_network test):
    // src/plan.rs must contain no network client, socket, process
    // spawn, or filesystem-write token. Reads (read_dir, metadata,
    // read, rusqlite read-only open) are allowed.
    let src = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/plan.rs"),
    )
    .expect("read src/plan.rs");
    for token in [
        "reqwest", "hyper", "ureq", "std::net", "TcpStream", "TcpListener", "UdpSocket",
        "SocketAddr", "tokio", "Command::new",
    ] {
        assert!(!src.contains(token), "plan.rs: forbidden network token {token:?}");
    }
    for token in [
        "fs::write", "File::create", "create_dir", "remove_file", "remove_dir", "fs::rename",
        "OpenOptions", "write_all", "set_permissions",
    ] {
        assert!(!src.contains(token), "plan.rs: forbidden write token {token:?}");
    }
}

#[test]
fn db_summary_counts_and_fail_closed() {
    let base = tmpdir("dbstate");
    let corpus = e2e_fixture(&base);
    let out_dir = base.join("out");
    let db_path = base.join("state.sqlite");
    build_state_db(&db_path, 5, 1);
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--db", db_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success(), "plan --db failed: {}", String::from_utf8_lossy(&out.stderr));
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("embedded 5, blocked 1"),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    // A DB without the loader schema fails closed (exit 1), not
    // silently omitted.
    let empty_db = base.join("empty.sqlite");
    {
        let conn = rusqlite::Connection::open(&empty_db).unwrap();
        conn.execute_batch("CREATE TABLE unrelated (x TEXT);").unwrap();
    }
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--db", empty_db.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "schema-less DB must exit 1");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("Fix:"),
        "schema-less DB must print a Fix line: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // A missing DB fails closed.
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--db", base.join("missing.sqlite").to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "missing DB must exit 1");
}

/// Scratch loader-schema DB: `embedded` rows in `embeddings`,
/// `blocked` embed tasks in state 'blocked' (plus one pending task
/// that must NOT count).
fn build_state_db(path: &Path, embedded: i64, blocked: i64) {
    let conn = rusqlite::Connection::open(path).unwrap();
    conn.execute_batch(
        "CREATE TABLE chunks (id TEXT PRIMARY KEY, source_hash TEXT, text TEXT);
         CREATE TABLE embeddings (chunk_id TEXT, model TEXT, dimensions INTEGER, config TEXT, source_hash TEXT, vector BLOB, created_at TEXT, PRIMARY KEY(chunk_id, model, config));
         CREATE TABLE tasks (id TEXT PRIMARY KEY, source_id TEXT, version TEXT, operation TEXT, config TEXT, state TEXT DEFAULT 'pending', attempts INTEGER DEFAULT 0, lease_owner TEXT, lease_until TEXT, next_retry TEXT, error TEXT);",
    )
    .unwrap();
    for i in 0..embedded {
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES (?1, 'nvidia/nemotron-3.5-embed-1b', 2048, 'nemotron-3.5-embed-1b/passage/float32', 'sh', ?2, 't')",
            rusqlite::params![format!("c{i}"), vec![0u8; 8]],
        )
        .unwrap();
    }
    for i in 0..blocked {
        conn.execute(
            "INSERT INTO tasks (id, operation, state) VALUES (?1, 'embed', 'blocked')",
            rusqlite::params![format!("t{i}")],
        )
        .unwrap();
    }
    conn.execute(
        "INSERT INTO tasks (id, operation, state) VALUES ('pending-1', 'embed', 'pending')",
        [],
    )
    .unwrap();
}

#[test]
fn bad_corpus_fails_closed() {
    let base = tmpdir("badcorpus");
    let out_dir = base.join("out");
    // Root does not exist.
    let out = plan_cmd(&base.join("nope"), &out_dir).output().unwrap();
    assert_eq!(out.status.code(), Some(1), "missing root must exit 1");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("Fix:"),
        "missing root must print a Fix line"
    );
    // Root is a file, not a directory.
    let f = base.join("afile");
    std::fs::write(&f, "x").unwrap();
    let out = plan_cmd(&f, &out_dir).output().unwrap();
    assert_eq!(out.status.code(), Some(1), "file root must exit 1");
    // Empty corpus: the real run's walk check (min 1) would fail.
    let empty = base.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let out = plan_cmd(&empty, &out_dir).output().unwrap();
    assert_eq!(out.status.code(), Some(1), "empty corpus must exit 1");
}

#[test]
fn usage_errors_exit_2() {
    let base = tmpdir("usage");
    let corpus = e2e_fixture(&base);
    let out_dir = base.join("out");
    // Missing required args: clap usage error.
    let out = Command::new(chimney()).args(["plan"]).output().unwrap();
    assert_eq!(out.status.code(), Some(2), "bare plan must exit 2");
    // Unknown provider / model: usage error with a Fix line (same
    // rule as the fb-embed shim's unknown-provider exit 2).
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--provider", "nope"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2), "unknown provider must exit 2");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("Fix:"),
        "unknown provider must print a Fix line"
    );
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--model", "no-such-model"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2), "unknown model must exit 2");
    // --provider + --model together: clap conflict, exit 2.
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--provider", "nvidia", "--model", "mistral-embed"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2), "--provider + --model must exit 2");
}

#[test]
fn provider_and_model_selection() {
    let base = tmpdir("select");
    let corpus = e2e_fixture(&base);
    let out_dir = base.join("out");
    // --provider mistral: first mistral row, its dims/config/host.
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--provider", "mistral"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("provider mistral, model mistral-embed"), "{stdout}");
    assert!(stdout.contains("dims 1024"), "{stdout}");
    assert!(stdout.contains("config mistral-embed/passage/float32"), "{stdout}");
    assert!(stdout.contains("-> api.mistral.ai"), "{stdout}");
    // --model by exact string (the only way to pick a non-default
    // row): CF bge-small, 384 dims.
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--model", "@cf/baai/bge-small-en-v1.5"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("provider cloudflare, model @cf/baai/bge-small-en-v1.5"), "{stdout}");
    assert!(stdout.contains("dims 384"), "{stdout}");
    assert!(stdout.contains("-> lucidota-ai.cutecity.workers.dev"), "{stdout}");
    // --model auto is explicit about the assumption.
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--model", "auto"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("requested: auto"), "{stdout}");
}

#[test]
fn no_embed_and_embeddings_file_mean_zero_egress() {
    let base = tmpdir("noegress");
    let corpus = e2e_fixture(&base);
    let out_dir = base.join("out");
    let out = plan_cmd(&corpus, &out_dir).args(["--no-embed"]).output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("embed: disabled (--no-embed)"), "{stdout}");
    assert!(stdout.contains("egress: 0 bytes (no embedding)"), "{stdout}");
    let emb = base.join("emb.jsonl");
    std::fs::write(&emb, "{}\n").unwrap();
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--embeddings-file", emb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("pre-computed embeddings from"), "{stdout}");
    assert!(stdout.contains("egress: 0 bytes (no embedding)"), "{stdout}");
}

#[test]
fn plan_reports_egress_gate_requirement() {
    // D5: the gate and the plan agree by construction — the plan
    // shows what WOULD leave, the gate asks permission. Embed
    // enabled => gate REQUIRED (names the flag); --no-embed /
    // --embeddings-file => gate not required.
    let base = tmpdir("gate");
    let corpus = e2e_fixture(&base);
    let out_dir = base.join("out");
    let out = plan_cmd(&corpus, &out_dir).output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("egress gate: REQUIRED"),
        "embed-enabled plan must report the gate: {stdout}"
    );
    assert!(stdout.contains("--allow-egress"), "{stdout}");
    assert!(stdout.contains("CHIMNEY_ALLOW_EGRESS=1"), "{stdout}");

    let out = plan_cmd(&corpus, &out_dir)
        .args(["--no-embed"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("egress gate: not required"),
        "--no-embed plan must report no gate: {stdout}"
    );

    let emb = base.join("emb.jsonl");
    std::fs::write(&emb, "{}\n").unwrap();
    let out = plan_cmd(&corpus, &out_dir)
        .args(["--embeddings-file", emb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("egress gate: not required"),
        "--embeddings-file plan must report no gate: {stdout}"
    );
}
