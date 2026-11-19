//! Gate 1 (G1.2–G1.9) acceptance tests for the integrated ETL
//! pipeline. G1.1 (workspace build + tests green) is the workspace
//! test run itself, not a test in this file.
//!
//! The synthetic corpus is 29 files / 25 distinct readable contents
//! (GATE-1-PLAN.md §2, adjusted twice — both deviations are unit
//! behavior, not gate shortcuts):
//! * 20 markdown files: 18 with distinct content, 1 empty, 1
//!   whitespace-only. Markdown, not plain text: WO-051's content
//!   detection marks marker-less plain text `unknown` and the parse
//!   flow quarantines it (specified behavior — plain text has no
//!   parser). Every text file carries a `# ` heading.
//! * 3 byte-duplicates (1 distinct content)
//! * 2 multi-source files (same bytes as 2 of the text files)
//! * 2 binary (non-UTF-8) files
//! * 2 contradictory files ("The sky is blue." / "The sky is green.")
//! Dropped from the plan: the `revoked:`-URI file (the custody
//! mapper always builds `file://` URIs — unrepresentable through
//! the file scan; the revoked policy stays covered by the phase-3
//! unit tests) and the unreadable file (tests run as root, uid 0 —
//! chmod 000 cannot make a file unreadable; the path is covered by
//! etl-custody's `unreadable_source_quarantines_with_reason` unit
//! test via `process_sources` on a nonexistent path).
//!
//! Expected first-run facts: discovered 29; custody quarantined 0;
//! distinct content hashes 25; already_present 4 (dup-b, dup-c,
//! z-multi-1, z-multi-2); parse quarantined 4 (2 binary via the u1
//! registry, empty + whitespace-only via u2 `unknown`); 25 parsed
//! docs, ≥25 chunks; both contradictory triples preserved.

use etl_embed::{BatchOutcome, EmbedProvider, EmbedRequest, FakeProvider, ProviderError};
use etl_pipeline::{run_pipeline, PipelineConfig, PipelineError, PipelineRun};
use rusqlite::Connection;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

static CWD_LOCK: Mutex<()> = Mutex::new(());

struct CwdGuard {
    prev: PathBuf,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl CwdGuard {
    fn enter(dir: &PathBuf) -> Self {
        // Tolerate a poisoned lock (an earlier test panicked while
        // holding it): the CWD is still serialised by the mutex.
        let lock = CWD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::current_dir().unwrap();
        std::env::set_current_dir(dir).unwrap();
        CwdGuard { prev, _lock: lock }
    }
}

impl Drop for CwdGuard {
    fn drop(&mut self) {
        let _ = std::env::set_current_dir(&self.prev);
    }
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("etl_gate1_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run dir on real disk (NOT /tmp — a 512MB tmpfs). G1.5 only: the
/// working-DB copy is ~7GB.
fn unique_workspace_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from("/home/hatch/workspace/drive-archive-embed/work")
        .join(format!("gate1_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Build the 29-file synthetic corpus. Returns the source root.
/// Every text file is markdown with a `# ` heading (WO-051 marks
/// marker-less plain text `unknown`) AND long enough to clear the
/// WO-066 quality ledger (quality = 0.5·non-ws-ratio +
/// 0.5·min(chars/200,1), accepted iff ≥ 0.5 — short chunks
/// quarantine; every file here is ≥120 chars).
fn gate_corpus(run_dir: &PathBuf) -> PathBuf {
    let src = run_dir.join("sources");
    std::fs::create_dir_all(&src).unwrap();
    // 20 markdown files (18 distinct + empty + whitespace-only).
    std::fs::write(src.join("a01.md"), "# Fox\n\nThe quick brown fox jumps over the lazy dog. The fox runs through the forest every morning and hunts for food in the tall grass near the river.\n").unwrap();
    std::fs::write(src.join("a02.md"), "# Title\n\nSome markdown content about graphs and networks. Graphs connect nodes with edges and reveal patterns in data that tables cannot show clearly.\n").unwrap();
    for n in 3..=18 {
        std::fs::write(
            src.join(format!("a{n:02}.md")),
            format!("# Document {n}\n\nUnique content about topic {n} and Rust graphs. This document describes patterns, systems, and ideas in detail for the record.\n"),
        )
        .unwrap();
    }
    std::fs::write(src.join("empty.md"), "").unwrap();
    std::fs::write(src.join("spaces.md"), "   \n\t  \n").unwrap();
    // 3 byte-duplicates (1 distinct content).
    let dup = "# Shared\n\nShared duplicate content for dedup testing. This text appears in three files so the pipeline can prove content dedup works.\n";
    std::fs::write(src.join("dup-a.md"), dup).unwrap();
    std::fs::write(src.join("dup-b.md"), dup).unwrap();
    std::fs::write(src.join("dup-c.md"), dup).unwrap();
    // 2 multi-source (same bytes as a01 / a02; sort after them).
    std::fs::write(src.join("z-multi-1.md"), "# Fox\n\nThe quick brown fox jumps over the lazy dog. The fox runs through the forest every morning and hunts for food in the tall grass near the river.\n")
        .unwrap();
    std::fs::write(src.join("z-multi-2.md"), "# Title\n\nSome markdown content about graphs and networks. Graphs connect nodes with edges and reveal patterns in data that tables cannot show clearly.\n")
        .unwrap();
    // 2 binary (non-UTF-8).
    std::fs::write(src.join("bin-a.bin"), [0u8, 1, 2, 255, 254, 0, 137, 80, 78, 71]).unwrap();
    std::fs::write(src.join("bin-b.bin"), [255u8, 216, 255, 0, 16, 74, 70, 73, 70, 0]).unwrap();
    // 2 contradictory (both long enough to clear the quality ledger).
    std::fs::write(src.join("contra-1.md"), "# Sky\n\nThe sky is blue. Water is wet. The ocean stretches to the horizon and the sun shines brightly over the calm morning sea.\n").unwrap();
    std::fs::write(src.join("contra-2.md"), "# Sky\n\nThe sky is green. Water is dry. The desert stretches to the horizon and the sun beats down on the cracked afternoon earth.\n").unwrap();
    src
}

/// Accepted chunks: the chunks that reached extract/embed/stage.
/// `parse.chunks_total` also counts chunk-level quarantines, so it
/// is NOT the right denominator for embed/stage counts.
fn accepted_chunks(run: &PipelineRun) -> u64 {
    run.parse.outcomes.iter().map(|o| o.chunks.len() as u64).sum()
}

fn gate_config(run_dir: &PathBuf, src: &PathBuf, run_id: &str) -> PipelineConfig {
    PipelineConfig {
        run_dir: run_dir.clone(),
        source_root: src.clone(),
        include_extensions: vec!["md".to_string(), "bin".to_string()],
        exclude_dirs: vec![],
        max_depth: 2,
        discovered_at: 1_763_000_000,
        run_id: run_id.to_string(),
        db_path: run_dir.join("state.sqlite"),
        model: "fake-test-model".to_string(),
        model_config: "fake-test-model/passage/float32".to_string(),
        created_at: "2026-11-18T00:00:00Z".to_string(),
        embed_batch_size: 24,
        embed_max_attempts: 1,
        base_backoff_ms: 0,
        max_backoff_ms: 0,
        max_items: 10_000,
        fail_after_stage: None,
    }
}

/// Byte-comparable structural dump of the staged state: sorted
/// embedding rows (chunk_id | model | source_hash | dimensions) +
/// sorted FTS rows (chunk_id | source_id).
fn dump_structure(db_path: &PathBuf) -> String {
    let conn = Connection::open(db_path).unwrap();
    let mut emb: Vec<String> = conn
        .prepare("SELECT chunk_id, model, source_hash, dimensions FROM embeddings ORDER BY chunk_id")
        .unwrap()
        .query_map([], |r| {
            Ok(format!(
                "{}|{}|{}|{}",
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)?
            ))
        })
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    emb.sort();
    let mut fts: Vec<String> = conn
        .prepare("SELECT chunk_id, source_id FROM fulltext ORDER BY chunk_id")
        .unwrap()
        .query_map([], |r| {
            Ok(format!("{}|{}", r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    fts.sort();
    format!("embeddings:\n{}\nfts:\n{}\n", emb.join("\n"), fts.join("\n"))
}

fn count_rows(db_path: &PathBuf, table: &str) -> u64 {
    let conn = Connection::open(db_path).unwrap();
    let n: i64 = conn
        .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0))
        .unwrap();
    n as u64
}

// ---------------------------------------------------------------------------
// Provider wrappers (counting / flaky / outage)
// ---------------------------------------------------------------------------

/// Counts provider calls (G1.3: run 2 must call zero times).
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

/// Fails the first attempt of every batch, then succeeds (G1.8
/// partial-failure recovery).
struct FlakyProvider {
    inner: FakeProvider,
    failed_once: Mutex<HashSet<String>>,
}

impl FlakyProvider {
    fn new(dimensions: usize) -> Self {
        FlakyProvider { inner: FakeProvider::new(dimensions), failed_once: Mutex::new(HashSet::new()) }
    }
}

impl EmbedProvider for FlakyProvider {
    fn provider_id(&self) -> &str {
        self.inner.provider_id()
    }
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }
    fn embed_batch(&self, items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
        let key = items.iter().map(|i| i.chunk_id.as_str()).collect::<Vec<_>>().join(",");
        let mut seen = self.failed_once.lock().unwrap();
        if seen.insert(key) {
            return Err(ProviderError::Retryable {
                status: Some(503),
                detail: "injected flaky failure (first attempt)".to_string(),
            });
        }
        drop(seen);
        self.inner.embed_batch(items)
    }
}

/// Always fails retryably (G1.8 total outage → resumable failures).
struct OutageProvider;

impl EmbedProvider for OutageProvider {
    fn provider_id(&self) -> &str {
        "fake-outage"
    }
    fn model_id(&self) -> &str {
        "fake-outage-model"
    }
    fn embed_batch(&self, _items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
        Err(ProviderError::Retryable { status: Some(503), detail: "injected outage".to_string() })
    }
}

// ---------------------------------------------------------------------------
// G1.2 — end-to-end synthetic corpus
// ---------------------------------------------------------------------------

#[test]
fn g1_2_synthetic_corpus_end_to_end() {
    let run_dir = unique_temp_dir("g12");
    let src = gate_corpus(&run_dir);
    let config = gate_config(&run_dir, &src, "gate1-g12");
    let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
    let provider = FakeProvider::new(8);
    let _guard = CwdGuard::enter(&run_dir);
    let run = run_pipeline(&host, &config, &organelle_core_adapter::flow_context(), &provider)
        .expect("pipeline runs");
    // Accounting identity (pipeline + every stage).
    assert!(run.accounting_holds(), "pipeline accounting holds");
    assert!(run.receipt.verify(), "pipeline receipt verifies");
    assert_eq!(run.receipt.receipts.len(), 6);
    // Corpus facts.
    assert_eq!(run.custody.discovered, 29, "29 files discovered");
    assert!(run.custody.quarantined.is_empty(), "nothing quarantined at custody");
    assert_eq!(run.custody.outcomes.len(), 29);
    let distinct_contents: HashSet<&str> = run
        .custody
        .outcomes
        .iter()
        .map(|o| o.doc.content_hash.as_str())
        .collect();
    assert_eq!(distinct_contents.len(), 25, "25 distinct readable contents");
    assert_eq!(
        run.custody.outcomes.iter().filter(|o| o.already_present).count(),
        4,
        "4 already-present (2 byte-dups + 2 multi-source)"
    );
    assert_eq!(
        run.parse.quarantined_docs.len(),
        4,
        "4 quarantined at parse (2 binary + empty + whitespace-only)"
    );
    assert_eq!(run.parse.outcomes.len(), 25, "25 docs parsed");
    assert_eq!(run.parse.chunks_total, 25, "25 chunks (1 per parsed doc)");
    assert_eq!(accepted_chunks(&run), 25, "all 25 chunks accepted (no chunk quarantines)");
    // Embed + stage: everything embedded is staged on the first run.
    assert_eq!(run.embed.outcomes.len() as u64, accepted_chunks(&run));
    assert_eq!(run.stage.outcomes.len(), run.embed.outcomes.len());
    assert!(run.stage.unchanged_skipped.is_empty());
    // Contradictions preserved as assertions: both contradictory
    // chunks reach extract as DISTINCT extraction records (different
    // chunk ids, different extraction ids), each with triples —
    // neither dropped nor merged. KNOWN EXTRACTOR LIMITATION: the
    // rule-based extractor (capitalized mentions + rule verbs) takes
    // the next CAPITALIZED mention as the object, so the lowercase
    // adjectives blue/green never appear as triple objects — the
    // distinction lives in the extraction records + evidence spans,
    // not in the triples. A triple-level contradiction check would
    // need an extractor that sees adjectives.
    let contra_chunks: Vec<&str> = run
        .parse
        .outcomes
        .iter()
        .filter(|o| o.uri.ends_with("contra-1.md") || o.uri.ends_with("contra-2.md"))
        .flat_map(|o| o.chunks.iter().map(|c| c.chunk_id.as_str()))
        .collect();
    assert_eq!(contra_chunks.len(), 2, "both contra chunks accepted");
    let contra_extractions: Vec<_> = run
        .extract
        .extractions
        .iter()
        .filter(|e| contra_chunks.contains(&e.chunk_id.as_str()))
        .collect();
    assert_eq!(contra_extractions.len(), 2, "both contra chunks extracted");
    assert_ne!(
        contra_extractions[0].extraction_id, contra_extractions[1].extraction_id,
        "contra extractions are distinct records"
    );
    assert!(
        contra_extractions.iter().all(|e| !e.triples.is_empty()),
        "both contra extractions carry triples"
    );
    // And the run's triple set is non-empty overall.
    assert!(!run.extract.triples.is_empty(), "extract produced triples");
    // Guard: no check failed.
    assert!(run.guard.failed().is_empty(), "guard failures: {:?}", run.guard.failed());
    assert!(host.verify_chain().is_ok(), "host receipt chain verifies");
    drop(_guard);
    let _ = std::fs::remove_dir_all(&run_dir);
}

// ---------------------------------------------------------------------------
// G1.3 — double-ingest (KEY acceptance)
// ---------------------------------------------------------------------------

#[test]
fn g1_3_double_ingest_is_idempotent() {
    let run_dir = unique_temp_dir("g13");
    let src = gate_corpus(&run_dir);
    let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
    let ctx = organelle_core_adapter::flow_context();
    let provider = CountingProvider::new(8);
    let _guard = CwdGuard::enter(&run_dir);
    let run1 = run_pipeline(&host, &gate_config(&run_dir, &src, "gate1-g13-1"), &ctx, &provider)
        .expect("first run");
    let calls1 = provider.calls();
    assert!(calls1 > 0, "first run calls the provider");
    let dump1 = dump_structure(&run_dir.join("state.sqlite"));
    let emb1 = count_rows(&run_dir.join("state.sqlite"), "embeddings");
    let run2 = run_pipeline(&host, &gate_config(&run_dir, &src, "gate1-g13-2"), &ctx, &provider)
        .expect("second run");
    let calls2 = provider.calls() - calls1;
    // ZERO provider calls on run 2.
    assert_eq!(calls2, 0, "second run must not call the provider");
    assert_eq!(run2.embed.outcomes.len(), 0);
    assert_eq!(run2.chunks_skipped_already_staged, accepted_chunks(&run2));
    // Second-run counts identical (discovered, outcomes, staged totals).
    assert_eq!(run2.custody.discovered, run1.custody.discovered);
    assert_eq!(run2.custody.outcomes.len(), run1.custody.outcomes.len());
    assert_eq!(run2.parse.chunks_total, run1.parse.chunks_total);
    // Receipts record already_present on every second-run outcome.
    assert!(
        run2.custody.outcomes.iter().all(|o| o.already_present),
        "every second-run outcome is already_present"
    );
    // No duplicates: row counts unchanged, structural dumps byte-identical.
    let emb2 = count_rows(&run_dir.join("state.sqlite"), "embeddings");
    assert_eq!(emb2, emb1, "embedding row count unchanged on second run");
    let dump2 = dump_structure(&run_dir.join("state.sqlite"));
    assert_eq!(dump2, dump1, "structural dumps byte-identical");
    assert!(run2.accounting_holds());
    assert!(run2.receipt.verify());
    drop(_guard);
    let _ = std::fs::remove_dir_all(&run_dir);
}

// ---------------------------------------------------------------------------
// G1.4 — crash / restart
// ---------------------------------------------------------------------------

#[test]
fn g1_4_crash_restart_recovers_cleanly() {
    let run_dir = unique_temp_dir("g14");
    let src = gate_corpus(&run_dir);
    let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
    let ctx = organelle_core_adapter::flow_context();
    let provider = FakeProvider::new(8);
    let _guard = CwdGuard::enter(&run_dir);
    // Crash after stage (DB rows written, guard never ran).
    let mut crashed = gate_config(&run_dir, &src, "gate1-g14-crash");
    crashed.fail_after_stage = Some("stage".to_string());
    let err = run_pipeline(&host, &crashed, &ctx, &provider).unwrap_err();
    assert!(
        matches!(err, PipelineError::InjectedCrash(ref s) if s == "stage"),
        "expected InjectedCrash(stage), got {err}"
    );
    // Recovery: clean re-run on the same run dir + DB.
    let recovered =
        run_pipeline(&host, &gate_config(&run_dir, &src, "gate1-g14-recover"), &ctx, &provider)
            .expect("recovery run succeeds");
    assert_eq!(recovered.custody.discovered, 29);
    assert!(recovered.accounting_holds());
    assert!(recovered.receipt.verify());
    assert!(recovered.guard.failed().is_empty(), "guard failures: {:?}", recovered.guard.failed());
    // No double-staging from the crash: every staged chunk appears
    // exactly once in the DB (PK enforces it; assert the count).
    let emb = count_rows(&run_dir.join("state.sqlite"), "embeddings");
    assert_eq!(emb, accepted_chunks(&recovered), "one row per chunk, no duplicates");
    let dump = dump_structure(&run_dir.join("state.sqlite"));
    let emb_lines = dump.lines().filter(|l| l.contains('|')).count();
    assert_eq!(emb_lines as u64, emb * 2, "dump has one embeddings + one FTS line per chunk");
    drop(_guard);
    let _ = std::fs::remove_dir_all(&run_dir);
}

// ---------------------------------------------------------------------------
// G1.5 — migration on a COPY of the working DB (heavy; explicit run)
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn g1_5_migration_on_working_db_copy() {
    // Disk guard: the copy + live copy + backup need ~11 GB.
    let out = std::process::Command::new("df")
        .args(["-k", "/home/hatch"])
        .output()
        .expect("df runs");
    let text = String::from_utf8_lossy(&out.stdout);
    let avail_kb: u64 = text
        .lines()
        .nth(1)
        .and_then(|l| l.split_whitespace().nth(3))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    assert!(
        avail_kb > 14_000_000,
        "G1.5 needs >14GB free (have {}KB); refusing to copy the working DB",
        avail_kb
    );
    let working = PathBuf::from(
        "/home/hatch/workspace/drive-archive-embed/work/state-2026-11-18.sqlite",
    );
    assert!(working.exists(), "working DB copy source missing");
    let run_dir = unique_workspace_dir("g15");
    let db_copy = run_dir.join("state.sqlite");
    std::fs::copy(&working, &db_copy).expect("copy working DB");
    let emb_before = count_rows(&db_copy, "embeddings");
    let fts_before = count_rows(&db_copy, "fulltext");
    assert!(emb_before > 0, "working copy has pre-existing embeddings");
    let src = gate_corpus(&run_dir);
    let mut config = gate_config(&run_dir, &src, "gate1-g15");
    config.db_path = db_copy.clone();
    let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
    let provider = FakeProvider::new(8);
    let _guard = CwdGuard::enter(&run_dir);
    let run = run_pipeline(&host, &config, &organelle_core_adapter::flow_context(), &provider)
        .expect("pipeline runs against the working copy");
    assert!(run.accounting_holds());
    // Row counts preserved: pre-existing rows + exactly the new ones.
    let emb_after = count_rows(&db_copy, "embeddings");
    assert_eq!(
        emb_after,
        emb_before + run.stage.outcomes.len() as u64,
        "pre-existing rows preserved, new rows added exactly"
    );
    let fts_after = count_rows(&db_copy, "fulltext");
    assert_eq!(
        fts_after,
        fts_before + run.stage.outcomes.len() as u64,
        "FTS rows preserved + new exactly"
    );
    // FKs validate (empty violation list, whatever the schema declares).
    let conn = Connection::open(&db_copy).unwrap();
    let violations: Vec<String> = conn
        .prepare("PRAGMA foreign_key_check")
        .unwrap()
        .query_map([], |r| {
            Ok(format!("{}|{}|{}", r.get::<_, String>(0)?, r.get::<_, i64>(1)?, r.get::<_, String>(2)?))
        })
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    assert!(violations.is_empty(), "FK violations: {:?}", violations);
    // Rollback demonstrated: a dry-run stage run changes nothing.
    let dry_items: Vec<etl_stage::StageItem> = run
        .embed
        .outcomes
        .iter()
        .map(|o| etl_stage::StageItem {
            embedding: o.embedding.clone(),
            text: String::new(),
            source_id: String::new(),
            source_hash: String::new(),
        })
        .collect();
    let dry = etl_stage::run_stage(
        &host,
        &etl_stage::StageConfig {
            db_path: db_copy.clone(),
            run_id: "gate1-g15-dry".to_string(),
            model: "fake-test-model".to_string(),
            config: "fake-test-model/passage/float32".to_string(),
            created_at: "2026-11-18T00:00:00Z".to_string(),
            sealed_at: 1_763_000_000,
            max_items: 10_000,
            wal_mode: false,
            dry_run: true,
        },
        &organelle_core_adapter::flow_context(),
        &dry_items,
    )
    .expect("dry run");
    assert!(dry.dry_run);
    assert_eq!(count_rows(&db_copy, "embeddings"), emb_after, "dry run: 0 net writes");
    drop(_guard);
    let _ = std::fs::remove_dir_all(&run_dir);
}

// ---------------------------------------------------------------------------
// G1.6 — provenance (25 sampled records, complete chains)
// ---------------------------------------------------------------------------

#[test]
fn g1_6_provenance_chains_complete() {
    let run_dir = unique_temp_dir("g16");
    let src = gate_corpus(&run_dir);
    let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
    let provider = FakeProvider::new(8);
    let _guard = CwdGuard::enter(&run_dir);
    let run = run_pipeline(
        &host,
        &gate_config(&run_dir, &src, "gate1-g16"),
        &organelle_core_adapter::flow_context(),
        &provider,
    )
    .expect("pipeline runs");
    // Sample: the first 25 staged chunk ids (sorted). The corpus
    // produces ≥25 chunks (25 text docs × ≥1 chunk each).
    let mut staged: Vec<&str> =
        run.stage.outcomes.iter().map(|o| o.chunk_id.as_str()).collect();
    staged.sort();
    assert!(staged.len() >= 25, "need ≥25 staged chunks, have {}", staged.len());
    let sample = &staged[..25];
    let chunk_by_id: std::collections::HashMap<&str, &etl_parse::ParseOutcome> =
        run.parse.outcomes.iter().flat_map(|o| o.chunks.iter().map(move |c| (c.chunk_id.as_str(), o))).collect();
    let doc_by_source: std::collections::HashMap<&str, &etl_custody::CustodyOutcome> = run
        .custody
        .outcomes
        .iter()
        .map(|o| (o.source_id.as_str(), o))
        .collect();
    let conn = Connection::open(run_dir.join("state.sqlite")).unwrap();
    let mut complete = 0u32;
    for chunk_id in sample {
        // (a) DB row exists with a source_hash.
        let stored_hash: String = conn
            .query_row(
                "SELECT source_hash FROM embeddings WHERE chunk_id = ?1",
                [chunk_id],
                |r| r.get(0),
            )
            .unwrap_or_else(|_| panic!("no DB row for {chunk_id}"));
        // (b) Chunk exists in the parse output with a source_id.
        let outcome = chunk_by_id[chunk_id];
        let chunk = outcome.chunks.iter().find(|c| c.chunk_id == *chunk_id).unwrap();
        // (c) Source exists in custody with a matching content_hash.
        let doc = doc_by_source[chunk.source_id.as_str()];
        assert_eq!(stored_hash, doc.doc.content_hash, "source_hash chain for {chunk_id}");
        // (d) The pipeline receipt (which chains all six stage
        // manifests) verifies — the chain terminates at a sealed
        // receipt.
        assert!(run.receipt.verify());
        complete += 1;
    }
    assert_eq!(complete, 25, "25/25 provenance chains complete");
    drop(_guard);
    let _ = std::fs::remove_dir_all(&run_dir);
}

// ---------------------------------------------------------------------------
// G1.7 — FTS / vector / graph consistency
// ---------------------------------------------------------------------------

#[test]
fn g1_7_fts_vector_graph_consistent() {
    let run_dir = unique_temp_dir("g17");
    let src = gate_corpus(&run_dir);
    let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
    let provider = FakeProvider::new(8);
    let _guard = CwdGuard::enter(&run_dir);
    let run = run_pipeline(
        &host,
        &gate_config(&run_dir, &src, "gate1-g17"),
        &organelle_core_adapter::flow_context(),
        &provider,
    )
    .expect("pipeline runs");
    let staged: HashSet<&str> =
        run.stage.outcomes.iter().map(|o| o.chunk_id.as_str()).collect();
    let conn = Connection::open(run_dir.join("state.sqlite")).unwrap();
    let emb_ids: HashSet<String> = conn
        .prepare("SELECT chunk_id FROM embeddings")
        .unwrap()
        .query_map([], |r| r.get::<_, String>(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    let fts_ids: HashSet<String> = conn
        .prepare("SELECT chunk_id FROM fulltext")
        .unwrap()
        .query_map([], |r| r.get::<_, String>(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    let staged_owned: HashSet<String> = staged.iter().map(|s| s.to_string()).collect();
    assert_eq!(emb_ids, staged_owned, "embeddings == staged set exactly");
    assert_eq!(fts_ids, staged_owned, "FTS == staged set exactly");
    // Graph (in-memory — the stage persists embeddings + FTS only;
    // triples live in the extract run): every triple is well-formed
    // (non-empty subject/verb/object) and the run's triple
    // accounting holds.
    assert!(!run.extract.triples.is_empty(), "extract produced triples");
    assert!(
        run.extract.triples.iter().all(|t| !t.subject.is_empty() && !t.verb.is_empty() && !t.object.is_empty()),
        "all triples well-formed"
    );
    assert!(run.extract.accounting_holds());
    drop(_guard);
    let _ = std::fs::remove_dir_all(&run_dir);
}

// ---------------------------------------------------------------------------
// G1.8 — partial embedding failure recovery
// ---------------------------------------------------------------------------

#[test]
fn g1_8_partial_embedding_failure_recovers() {
    let run_dir = unique_temp_dir("g18");
    let src = gate_corpus(&run_dir);
    let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
    let ctx = organelle_core_adapter::flow_context();
    let _guard = CwdGuard::enter(&run_dir);
    // Flaky provider: first attempt of each batch fails, retry succeeds.
    let flaky = FlakyProvider::new(8);
    let mut config = gate_config(&run_dir, &src, "gate1-g18-flaky");
    config.embed_max_attempts = 3;
    let run = run_pipeline(&host, &config, &ctx, &flaky).expect("flaky run completes");
    assert!(run.embed.failed.is_empty(), "no chunk failed after retries");
    assert_eq!(run.embed.outcomes.len() as u64, accepted_chunks(&run));
    assert!(run.accounting_holds());
    drop(_guard);
    let _ = std::fs::remove_dir_all(&run_dir);

    // Total outage: every chunk lands in failed (resumable), the run
    // still completes with accounting holding, and a re-run with a
    // good provider embeds + stages everything.
    let run_dir = unique_temp_dir("g18b");
    let src = gate_corpus(&run_dir);
    let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
    let ctx = organelle_core_adapter::flow_context();
    let _guard = CwdGuard::enter(&run_dir);
    let mut config = gate_config(&run_dir, &src, "gate1-g18-outage");
    config.embed_max_attempts = 1;
    let outage = OutageProvider;
    let failed_run = run_pipeline(&host, &config, &ctx, &outage).expect("outage run completes");
    assert_eq!(failed_run.embed.failed.len() as u64, accepted_chunks(&failed_run));
    assert!(failed_run.embed.outcomes.is_empty());
    assert!(failed_run.stage.outcomes.is_empty());
    assert!(failed_run.accounting_holds());
    let good = FakeProvider::new(8);
    let recovered = run_pipeline(&host, &gate_config(&run_dir, &src, "gate1-g18-recover"), &ctx, &good)
        .expect("recovery run succeeds");
    assert_eq!(recovered.embed.outcomes.len() as u64, accepted_chunks(&recovered));
    assert_eq!(recovered.stage.outcomes.len(), recovered.embed.outcomes.len());
    assert!(recovered.accounting_holds());
    drop(_guard);
    let _ = std::fs::remove_dir_all(&run_dir);
}

// ---------------------------------------------------------------------------
// G1.9 — terminal-state reconciliation
// ---------------------------------------------------------------------------

#[test]
fn g1_9_terminal_state_reconciles() {
    let run_dir = unique_temp_dir("g19");
    let src = gate_corpus(&run_dir);
    let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
    let provider = FakeProvider::new(8);
    let _guard = CwdGuard::enter(&run_dir);
    let run = run_pipeline(
        &host,
        &gate_config(&run_dir, &src, "gate1-g19"),
        &organelle_core_adapter::flow_context(),
        &provider,
    )
    .expect("pipeline runs");
    // (a) The doc partition covers every discovered doc exactly.
    assert!(run.accounting_holds());
    // (b) Every embeddings row's source_hash matches its source's
    // content hash; (c) no orphan embeddings; (d) no orphan FTS rows.
    let chunks: std::collections::HashMap<&str, &str> = run
        .parse
        .outcomes
        .iter()
        .flat_map(|o| o.chunks.iter().map(move |c| (c.chunk_id.as_str(), c.source_id.as_str())))
        .collect();
    let doc_hash: std::collections::HashMap<&str, &str> = run
        .custody
        .outcomes
        .iter()
        .map(|o| (o.source_id.as_str(), o.doc.content_hash.as_str()))
        .collect();
    let conn = Connection::open(run_dir.join("state.sqlite")).unwrap();
    let emb_rows: Vec<(String, String)> = conn
        .prepare("SELECT chunk_id, source_hash FROM embeddings")
        .unwrap()
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(emb_rows.len(), run.stage.outcomes.len());
    for (chunk_id, stored_hash) in &emb_rows {
        let source_id = chunks.get(chunk_id.as_str()).unwrap_or_else(|| {
            panic!("orphan embedding row: {chunk_id} has no chunk in the run")
        });
        let want = doc_hash[source_id];
        assert_eq!(stored_hash, want, "source_hash mismatch for {chunk_id}");
    }
    let fts_ids: Vec<String> = conn
        .prepare("SELECT chunk_id FROM fulltext")
        .unwrap()
        .query_map([], |r| r.get::<_, String>(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    for chunk_id in &fts_ids {
        assert!(chunks.contains_key(chunk_id.as_str()), "orphan FTS row: {chunk_id}");
    }
    // (e) FTS count == embeddings count == staged count.
    assert_eq!(fts_ids.len(), emb_rows.len());
    assert_eq!(count_rows(&run_dir.join("state.sqlite"), "embeddings"), run.stage.outcomes.len() as u64);
    drop(_guard);
    let _ = std::fs::remove_dir_all(&run_dir);
}
