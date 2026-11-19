//! `chimney determinism-proof` — the G1.3 double-ingest proof as a
//! re-runnable binary command (CHIMNEY 10/10 D1).
//!
//! Promotes `etl-pipeline/tests/gate1.rs::g1_3_double_ingest_is_idempotent`
//! to a CLI command: ingest a corpus TWICE into the same state DB
//! with a counting deterministic provider; the second run must make
//! ZERO provider calls and produce byte-identical structural dumps.
//! Prints PASS/FAIL with the hashes; exit 0/1 (2 for usage errors).
//!
//! Offline, keyless: the provider is `etl-embed`'s `FakeProvider`
//! (deterministic vectors, no network, no credentials), so CI runs
//! this with no keys and no network. The proof runs the
//! `etl-pipeline` driver (custody → parse → extract → embed →
//! stage → guard) — the same driver G1.3 tests, not the `ingest`
//! JSONL path. The ingest path's byte-identity is covered
//! separately (README "Determinism proof", re-verified D1 with two
//! `chimney ingest --no-embed` runs, byte-compared).
//!
//! Honesty guards (a proof that cannot fail proves nothing):
//! - run 1 MUST make > 0 provider calls, else the proof is
//!   vacuous (a corpus with no embeddable chunks) and FAILS;
//! - the work dir MUST NOT already contain a state DB (a stale DB
//!   would make run 1 idempotent too) unless `--clean` wipes it;
//! - `--mutate-between` (with `--synthetic` only) appends a line
//!   to one corpus file between the runs, so the negative test can
//!   prove the command FAILS when the second run diverges.
//!
//! The work dir is kept after the run for inspection (state DB,
//! dumps, receipts); pass `--clean` to re-run over the same dir.
//!
//! Dump-hash scope (inherited from G1.3, not introduced here):
//! the structural dump embeds `source_id`s derived from absolute
//! paths, so hashes are comparable WITHIN one work dir (run 1 vs
//! run 2 — what the proof checks) and reproducible across `--clean`
//! re-runs of the same work dir, but differ across work dirs.
//! Do not compare hashes from different work dirs.

use clap::Parser;
use etl_embed::{BatchOutcome, EmbedProvider, EmbedRequest, FakeProvider, ProviderError};
use etl_pipeline::{run_pipeline, PipelineConfig};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Fixed run timestamps, copied from the G1.3 test: the proof's
/// receipts carry these, never the wall clock, so two proof runs
/// over the same corpus produce comparable evidence.
const DISCOVERED_AT: i64 = 1_763_000_000;
const CREATED_AT: &str = "2026-11-18T00:00:00Z";
/// Fake-provider vector width, same as G1.3.
const FAKE_DIMENSIONS: usize = 8;

/// Re-runnable G1.3 double-ingest proof: ingest twice, second run
/// makes zero provider calls and dumps byte-identical.
///
/// Example: chimney determinism-proof --synthetic --work ./proof-work
#[derive(Debug, Parser)]
#[command(
    name = "determinism-proof",
    version,
    about,
    after_help = "Example:\n  chimney determinism-proof --synthetic --work ./proof-work\n\nOffline and keyless: the provider is a deterministic fake, so CI\nruns this with no credentials and no network. The work dir is kept\nafter the run; re-run with --clean to wipe it first."
)]
pub struct DeterminismProofArgs {
    /// Corpus root directory to ingest twice. Conflicts with
    /// --synthetic; one of the two is required.
    #[arg(long, conflicts_with = "synthetic")]
    pub root: Option<PathBuf>,

    /// Build the 29-file G1.3 gate corpus in the work dir instead
    /// of ingesting a real directory (the standard fixture).
    #[arg(long)]
    pub synthetic: bool,

    /// Work directory: run dir + state DB live here. Created if
    /// missing; must NOT already contain a state.sqlite (a stale
    /// DB would make run 1 vacuous) unless --clean wipes it first.
    #[arg(long)]
    pub work: PathBuf,

    /// Wipe the work dir first (removes an existing state.sqlite
    /// and any previous proof evidence).
    #[arg(long)]
    pub clean: bool,

    /// File extensions to ingest, comma-separated (default
    /// "md,bin" — the G1.3 set).
    #[arg(long, default_value = "md,bin")]
    pub extensions: String,

    /// Max walk depth (default 8; G1.3 used 2 for its flat
    /// fixture — 8 makes the command useful on real corpora).
    #[arg(long, default_value_t = 8)]
    pub max_depth: usize,

    /// TEST HOOK, --synthetic only: relative path (under the
    /// synthetic corpus) to mutate between run 1 and run 2 — one
    /// line is appended, so run 2 sees a changed file and the
    /// proof MUST fail. Exists so the negative test (and any
    /// operator) can prove the command fails honestly instead of
    /// always passing. Refused with a real --root: the hook
    /// modifies the file in place, and a real corpus is not
    /// something this command should ever write to.
    #[arg(long)]
    pub mutate_between: Option<String>,
}

fn fail(msg: &str) -> ExitCode {
    eprintln!("[determinism-proof] FAIL — {msg}");
    ExitCode::from(1)
}

fn usage(msg: &str) -> ExitCode {
    eprintln!("[determinism-proof] error: {msg}");
    ExitCode::from(2)
}

/// Counts provider calls (G1.3: run 2 must call zero times).
/// Ported from `etl-pipeline/tests/gate1.rs` (`CountingProvider`).
struct CountingProvider {
    inner: FakeProvider,
    calls: AtomicUsize,
}

impl CountingProvider {
    fn new(dimensions: usize) -> Self {
        CountingProvider { inner: FakeProvider::new(dimensions), calls: AtomicUsize::new(0) }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl EmbedProvider for CountingProvider {
    fn provider_id(&self) -> &str {
        self.inner.provider_id()
    }

    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn embed_batch(&self, items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.embed_batch(items)
    }
}

/// Byte-comparable structural dump of the staged state: sorted
/// embedding rows (chunk_id | model | source_hash | dimensions) +
/// sorted FTS rows (chunk_id | source_id).
/// Ported from `etl-pipeline/tests/gate1.rs` (`dump_structure`),
/// with errors returned instead of unwrapped (C9: no panics on
/// the run path).
fn dump_structure(db_path: &Path) -> Result<String, String> {
    let conn = rusqlite::Connection::open(db_path).map_err(|e| format!("open {db_path:?}: {e}"))?;
    let mut emb: Vec<String> = conn
        .prepare("SELECT chunk_id, model, source_hash, dimensions FROM embeddings ORDER BY chunk_id")
        .map_err(|e| format!("prepare embeddings dump: {e}"))?
        .query_map([], |r| {
            Ok(format!(
                "{}|{}|{}|{}",
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)?
            ))
        })
        .map_err(|e| format!("query embeddings dump: {e}"))?
        .map(|r| r.map_err(|e| format!("read embeddings dump: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    emb.sort();
    let mut fts: Vec<String> = conn
        .prepare("SELECT chunk_id, source_id FROM fulltext ORDER BY chunk_id")
        .map_err(|e| format!("prepare fts dump: {e}"))?
        .query_map([], |r| Ok(format!("{}|{}", r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        .map_err(|e| format!("query fts dump: {e}"))?
        .map(|r| r.map_err(|e| format!("read fts dump: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    fts.sort();
    Ok(format!("embeddings:\n{}\nfts:\n{}\n", emb.join("\n"), fts.join("\n")))
}

fn count_rows(db_path: &Path, table: &str) -> Result<u64, String> {
    let conn = rusqlite::Connection::open(db_path).map_err(|e| format!("open {db_path:?}: {e}"))?;
    let n: i64 = conn
        .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0))
        .map_err(|e| format!("count {table}: {e}"))?;
    Ok(n as u64)
}

fn sha256_hex(text: &str) -> String {
    let mut h = Sha256::new();
    h.update(text.as_bytes());
    format!("{:x}", h.finalize())
}

/// Build the 29-file synthetic gate corpus (G1.3's fixture: 20
/// markdown + 3 byte-duplicates + 2 multi-source + 2 binary + 2
/// contradictory). Ported from `etl-pipeline/tests/gate1.rs`
/// (`gate_corpus`), with errors returned instead of unwrapped.
/// Returns the source root (`work/sources`).
fn gate_corpus(work_dir: &Path) -> std::io::Result<PathBuf> {
    let src = work_dir.join("sources");
    std::fs::create_dir_all(&src)?;
    let write = |name: &str, body: &[u8]| std::fs::write(src.join(name), body);
    // 20 markdown files (18 distinct + empty + whitespace-only).
    // Every text file carries a `# ` heading (WO-051 marks
    // marker-less plain text `unknown`) and is long enough to
    // clear the WO-066 quality ledger (≥120 chars).
    write("a01.md", b"# Fox\n\nThe quick brown fox jumps over the lazy dog. The fox runs through the forest every morning and hunts for food in the tall grass near the river.\n")?;
    write("a02.md", b"# Title\n\nSome markdown content about graphs and networks. Graphs connect nodes with edges and reveal patterns in data that tables cannot show clearly.\n")?;
    for n in 3..=18 {
        write(
            &format!("a{n:02}.md"),
            format!("# Document {n}\n\nUnique content about topic {n} and Rust graphs. This document describes patterns, systems, and ideas in detail for the record.\n").as_bytes(),
        )?;
    }
    write("empty.md", b"")?;
    write("spaces.md", b"   \n\t  \n")?;
    // 3 byte-duplicates (1 distinct content).
    let dup = b"# Shared\n\nShared duplicate content for dedup testing. This text appears in three files so the pipeline can prove content dedup works.\n";
    write("dup-a.md", dup)?;
    write("dup-b.md", dup)?;
    write("dup-c.md", dup)?;
    // 2 multi-source (same bytes as a01 / a02; sort after them).
    write("z-multi-1.md", b"# Fox\n\nThe quick brown fox jumps over the lazy dog. The fox runs through the forest every morning and hunts for food in the tall grass near the river.\n")?;
    write("z-multi-2.md", b"# Title\n\nSome markdown content about graphs and networks. Graphs connect nodes with edges and reveal patterns in data that tables cannot show clearly.\n")?;
    // 2 binary (non-UTF-8).
    write("bin-a.bin", &[0u8, 1, 2, 255, 254, 0, 137, 80, 78, 71])?;
    write("bin-b.bin", &[255u8, 216, 255, 0, 16, 74, 70, 73, 70, 0])?;
    // 2 contradictory (both long enough to clear the quality ledger).
    write("contra-1.md", b"# Sky\n\nThe sky is blue. Water is wet. The ocean stretches to the horizon and the sun shines brightly over the calm morning sea.\n")?;
    write("contra-2.md", b"# Sky\n\nThe sky is green. Water is dry. The desert stretches to the horizon and the sun beats down on the cracked afternoon earth.\n")?;
    Ok(src)
}

fn proof_config(
    work_dir: &Path,
    src: &Path,
    run_id: &str,
    extensions: &[String],
    max_depth: usize,
) -> PipelineConfig {
    // Mirrors the G1.3 test's `gate_config`, with the caller-chosen
    // extensions / max_depth. Fixed timestamps (never wall clock)
    // so the proof's receipts are comparable across runs.
    PipelineConfig {
        run_dir: work_dir.to_path_buf(),
        source_root: src.to_path_buf(),
        include_extensions: extensions.to_vec(),
        exclude_dirs: vec![],
        max_depth,
        discovered_at: DISCOVERED_AT,
        run_id: run_id.to_string(),
        db_path: work_dir.join("state.sqlite"),
        model: "fake-test-model".to_string(),
        model_config: "fake-test-model/passage/float32".to_string(),
        created_at: CREATED_AT.to_string(),
        embed_batch_size: 24,
        embed_max_attempts: 1,
        base_backoff_ms: 0,
        max_backoff_ms: 0,
        max_items: 10_000,
        fail_after_stage: None,
    }
}

pub fn run_determinism_proof(args: DeterminismProofArgs) -> ExitCode {
    let DeterminismProofArgs {
        root,
        synthetic,
        work,
        clean,
        extensions,
        max_depth,
        mutate_between,
    } = args;

    let extensions: Vec<String> = extensions
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if extensions.is_empty() {
        return usage(
            "--extensions must name at least one extension (e.g. md,bin) Fix: pass --extensions md,bin",
        );
    }
    if max_depth == 0 {
        return usage("--max-depth must be at least 1 Fix: pass --max-depth 8");
    }
    if mutate_between.is_some() && !synthetic {
        return usage(
            "--mutate-between requires --synthetic (it modifies a corpus file in place, and a real corpus is never written to) Fix: use --synthetic, or drop --mutate-between",
        );
    }

    // Resolve the corpus root BEFORE touching the work dir or the
    // CWD: every path below must be absolute, because the pipeline
    // requires CWD == run dir and this command chdirs there.
    let root_canon = match &root {
        Some(r) => match std::fs::canonicalize(r) {
            Ok(p) if p.is_dir() => Some(p),
            Ok(p) => {
                return usage(&format!(
                    "root is not a directory: {} Fix: point --root at a corpus directory",
                    p.display()
                ));
            }
            Err(e) => {
                return usage(&format!(
                    "cannot resolve --root {}: {e} Fix: point --root at an existing corpus directory",
                    r.display()
                ));
            }
        },
        None => None,
    };
    if root_canon.is_none() && !synthetic {
        return usage(
            "no corpus given Fix: pass --root <dir> or --synthetic (the 29-file G1.3 gate corpus)",
        );
    }

    // Work dir: wipe first with --clean, else refuse a stale DB.
    // (A stale DB would make run 1 idempotent too and the proof
    // vacuous — the same honesty guard as the calls1 > 0 check.)
    if clean {
        if work.exists() {
            if let Err(e) = std::fs::remove_dir_all(&work) {
                return fail(&format!("cannot wipe work dir {}: {e}", work.display()));
            }
        }
    }
    if let Err(e) = std::fs::create_dir_all(&work) {
        return fail(&format!("cannot create work dir {}: {e}", work.display()));
    }
    let work_canon = match std::fs::canonicalize(&work) {
        Ok(p) => p,
        Err(e) => return fail(&format!("cannot resolve work dir {}: {e}", work.display())),
    };
    let db_path = work_canon.join("state.sqlite");
    if db_path.exists() {
        return fail(&format!(
            "work dir {} already contains state.sqlite from a previous run — run 1 would be vacuous Fix: use a fresh --work dir or pass --clean",
            work_canon.display()
        ));
    }

    // Source root: the real corpus, or the synthetic gate corpus
    // built inside the work dir. The work dir must not sit inside
    // a real corpus root: the pipeline's write root is the work
    // dir, and a corpus scan must never see proof artifacts.
    let src = match &root_canon {
        Some(r) => {
            if work_canon.starts_with(r) {
                return usage(&format!(
                    "work dir {} sits inside corpus root {} Fix: put --work outside the corpus",
                    work_canon.display(),
                    r.display()
                ));
            }
            r.clone()
        }
        None => match gate_corpus(&work_canon) {
            Ok(s) => s,
            Err(e) => {
                return fail(&format!(
                    "cannot build synthetic gate corpus in {}: {e}",
                    work_canon.display()
                ));
            }
        },
    };
    let corpus_label = if synthetic {
        "synthetic 29-file G1.3 gate corpus".to_string()
    } else {
        format!("corpus {}", src.display())
    };

    // The pipeline requires CWD == run dir (custody + guard use
    // relative paths). Everything is absolute from here on.
    if let Err(e) = std::env::set_current_dir(&work_canon) {
        return fail(&format!("cannot chdir to work dir {}: {e}", work_canon.display()));
    }

    let host = match organelle_core_adapter::build_host(&work_canon) {
        Ok(h) => h,
        Err(e) => return fail(&format!("cannot build pipeline host: {e}")),
    };
    let ctx = organelle_core_adapter::flow_context();
    let provider = CountingProvider::new(FAKE_DIMENSIONS);

    println!("[determinism-proof] corpus: {corpus_label}");
    println!("[determinism-proof] work: {}", work_canon.display());

    // Run 1: must embed (calls > 0) — else the proof is vacuous.
    let run1 = match run_pipeline(
        &host,
        &proof_config(&work_canon, &src, "determinism-proof-1", &extensions, max_depth),
        &ctx,
        &provider,
    ) {
        Ok(r) => r,
        Err(e) => return fail(&format!("run 1 failed: {e}")),
    };
    let calls1 = provider.calls();
    if calls1 == 0 {
        return fail(
            "run 1 made zero provider calls — the corpus has no embeddable chunks, so the proof would be vacuous Fix: ingest a corpus with embeddable text (or --synthetic)",
        );
    }
    let dump1 = match dump_structure(&db_path) {
        Ok(d) => d,
        Err(e) => return fail(&format!("run 1 dump failed: {e}")),
    };
    let hash1 = sha256_hex(&dump1);
    let emb1 = match count_rows(&db_path, "embeddings") {
        Ok(n) => n,
        Err(e) => return fail(&format!("run 1 count failed: {e}")),
    };
    println!("[determinism-proof] run 1: {calls1} provider calls, {emb1} embeddings, dump sha256={hash1}");

    // Test hook: mutate one corpus file between the runs, so run 2
    // sees a changed input and the proof must fail.
    if let Some(rel) = &mutate_between {
        let target = src.join(rel);
        let mut body = match std::fs::read(&target) {
            Ok(b) => b,
            Err(e) => {
                return fail(&format!(
                    "cannot read --mutate-between target {}: {e}",
                    target.display()
                ));
            }
        };
        body.extend_from_slice(b"\n# Mutated between proof runs.\n");
        if let Err(e) = std::fs::write(&target, body) {
            return fail(&format!(
                "cannot mutate --mutate-between target {}: {e}",
                target.display()
            ));
        }
        println!("[determinism-proof] mutated between runs: {rel}");
    }

    // Run 2: must make ZERO provider calls and dump identically.
    let run2 = match run_pipeline(
        &host,
        &proof_config(&work_canon, &src, "determinism-proof-2", &extensions, max_depth),
        &ctx,
        &provider,
    ) {
        Ok(r) => r,
        Err(e) => return fail(&format!("run 2 failed: {e}")),
    };
    let calls2 = provider.calls() - calls1;
    let dump2 = match dump_structure(&db_path) {
        Ok(d) => d,
        Err(e) => return fail(&format!("run 2 dump failed: {e}")),
    };
    let hash2 = sha256_hex(&dump2);
    let emb2 = match count_rows(&db_path, "embeddings") {
        Ok(n) => n,
        Err(e) => return fail(&format!("run 2 count failed: {e}")),
    };
    println!("[determinism-proof] run 2: {calls2} provider calls, {emb2} embeddings, dump sha256={hash2}");

    // The G1.3 assertions, as printed failures (not panics): every
    // check is reported, so a failing proof names ALL divergences.
    let mut failures: Vec<String> = Vec::new();
    if calls2 != 0 {
        failures.push(format!("second run made {calls2} provider calls (must be 0)"));
    }
    if hash2 != hash1 {
        failures.push("structural dumps differ between runs".to_string());
    }
    if emb2 != emb1 {
        failures.push(format!("embedding row count changed: {emb1} -> {emb2}"));
    }
    if !run2.embed.outcomes.is_empty() {
        failures.push(format!(
            "second run embedded {} chunks (must be 0)",
            run2.embed.outcomes.len()
        ));
    }
    if run2.custody.discovered != run1.custody.discovered {
        failures.push(format!(
            "discovered count changed: {} -> {}",
            run1.custody.discovered, run2.custody.discovered
        ));
    }
    if !run2.custody.outcomes.iter().all(|o| o.already_present) {
        failures.push("not every second-run outcome is already_present".to_string());
    }
    if !run2.accounting_holds() {
        failures.push("second run's accounting does not hold".to_string());
    }
    if !run2.receipt.verify() {
        failures.push("second run's receipt does not verify".to_string());
    }

    if failures.is_empty() {
        println!(
            "[determinism-proof] PASS — second run made zero provider calls and dumps are byte-identical (sha256={hash1})"
        );
        ExitCode::SUCCESS
    } else {
        for f in &failures {
            println!("[determinism-proof] FAIL — {f}");
        }
        ExitCode::from(1)
    }
}
