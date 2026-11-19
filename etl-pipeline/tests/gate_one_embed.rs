//! Gate-1 embed-lane extension (WO-FB4-U4): the plan-aware provider
//! through the FULL pipeline, plus the provider-layer crash resume.
//!
//! G1.3 (double-ingest idempotency) and G1.4 (crash after a stage)
//! already live in `gate1.rs`; these tests add what they do not cover:
//!
//! * `g1_6_mixed_model_full_pipeline_double_ingest` — the pipeline
//!   over a `PlanEmbedProvider` that switches Gemini → Mistral mid-run:
//!   the embed receipt carries TWO provenance triples, FTS ==
//!   embeddings == staged, and run 2 makes ZERO provider calls.
//! * `g1_7_crash_resume_via_skip_file` — the REAL `FbEmbedProvider`
//!   against a stub fb-embed binary: a crash after batch 1 leaves the
//!   skip file behind; the re-run submits ONLY the remaining chunks
//!   (no chunk embedded twice, none lost). The resume comes from the
//!   provider's skip file, not the DB done-set (which is empty here).

use etl_embed::{
    BatchOutcome, EmbedConfig, EmbedError, EmbedProvider, EmbedRequest, EmbedResponse,
    ProviderError,
};
use etl_exchange::{BudgetCategory, EmbedProviderId, FallbackPlan};
use etl_pipeline::{
    run_embed_lane, EmbedLaneConfig, FbEmbedProviderFactory, MemoryDoneSet,
    PlanEmbedProvider, PlanProviderFactory,
};
use etl_pipeline::{run_pipeline, PipelineConfig};
use organelle_contracts::Chunk;
use rusqlite::Connection;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// Harness (mirrors gate1.rs — integration test files cannot import it)
// ---------------------------------------------------------------------------

static CWD_LOCK: Mutex<()> = Mutex::new(());

struct CwdGuard {
    prev: PathBuf,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl CwdGuard {
    fn enter(dir: &PathBuf) -> Self {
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
    let dir = std::env::temp_dir().join(format!("etl_gate1e_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The 29-file synthetic corpus (same as gate1.rs `gate_corpus`).
fn gate_corpus(run_dir: &PathBuf) -> PathBuf {
    let src = run_dir.join("sources");
    std::fs::create_dir_all(&src).unwrap();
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
    let dup = "# Shared\n\nShared duplicate content for dedup testing. This text appears in three files so the pipeline can prove content dedup works.\n";
    std::fs::write(src.join("dup-a.md"), dup).unwrap();
    std::fs::write(src.join("dup-b.md"), dup).unwrap();
    std::fs::write(src.join("dup-c.md"), dup).unwrap();
    std::fs::write(src.join("z-multi-1.md"), "# Fox\n\nThe quick brown fox jumps over the lazy dog. The fox runs through the forest every morning and hunts for food in the tall grass near the river.\n").unwrap();
    std::fs::write(src.join("z-multi-2.md"), "# Title\n\nSome markdown content about graphs and networks. Graphs connect nodes with edges and reveal patterns in data that tables cannot show clearly.\n").unwrap();
    std::fs::write(src.join("bin-a.bin"), [0u8, 1, 2, 255, 254, 0, 137, 80, 78, 71]).unwrap();
    std::fs::write(src.join("bin-b.bin"), [255u8, 216, 255, 0, 16, 74, 70, 73, 70, 0]).unwrap();
    std::fs::write(src.join("contra-1.md"), "# Sky\n\nThe sky is blue. Water is wet. The ocean stretches to the horizon and the sun shines brightly over the calm morning sea.\n").unwrap();
    std::fs::write(src.join("contra-2.md"), "# Sky\n\nThe sky is green. Water is dry. The desert stretches to the horizon and the sun beats down on the cracked afternoon earth.\n").unwrap();
    src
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

fn accepted_chunks(run: &etl_pipeline::PipelineRun) -> u64 {
    run.parse.outcomes.iter().map(|o| o.chunks.len() as u64).sum()
}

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
// Scripted providers (same shape as embed_lane's unit-test stubs)
// ---------------------------------------------------------------------------

struct ScriptedProvider {
    id: &'static str,
    model: &'static str,
    dims: usize,
    script: Mutex<VecDeque<Result<usize, ProviderError>>>,
}

impl ScriptedProvider {
    fn new(
        id: &'static str,
        model: &'static str,
        dims: usize,
        script: Vec<Result<usize, ProviderError>>,
    ) -> Arc<Self> {
        Arc::new(ScriptedProvider {
            id,
            model,
            dims,
            script: Mutex::new(script.into()),
        })
    }
}

impl EmbedProvider for ScriptedProvider {
    fn provider_id(&self) -> &str {
        self.id
    }
    fn model_id(&self) -> &str {
        self.model
    }
    fn embed_batch(
        &self,
        items: &[EmbedRequest],
    ) -> Result<BatchOutcome, ProviderError> {
        let next = self
            .script
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(Ok(usize::MAX));
        match next {
            Ok(n) => Ok(BatchOutcome {
                embedded: items
                    .iter()
                    .take(n.min(items.len()))
                    .enumerate()
                    .map(|(j, r)| EmbedResponse {
                        chunk_id: r.chunk_id.clone(),
                        vector: (0..self.dims)
                            .map(|i| {
                                let h = (i as u64)
                                    .wrapping_mul(2654435761)
                                    .wrapping_add((j as u64).wrapping_mul(40503));
                                (h % 1000) as f32 / 1000.0 - 0.5
                            })
                            .collect(),
                        dimensions: self.dims,
                        model: self.model.to_string(),
                        prompt_tokens: None,
                        neurons: None,
                    })
                    .collect(),
                rejected: vec![],
                routed_away: vec![],
            }),
            Err(e) => Err(e),
        }
    }
}

struct ScriptedFactory {
    providers: Mutex<HashMap<EmbedProviderId, Arc<ScriptedProvider>>>,
}

impl ScriptedFactory {
    fn new(providers: Vec<(EmbedProviderId, Arc<ScriptedProvider>)>) -> Self {
        ScriptedFactory {
            providers: Mutex::new(providers.into_iter().collect()),
        }
    }
}

impl PlanProviderFactory for ScriptedFactory {
    fn provider_for(
        &self,
        id: EmbedProviderId,
    ) -> Result<Box<dyn EmbedProvider>, String> {
        let map = self.providers.lock().unwrap();
        map.get(&id)
            .cloned()
            .map(|p| Box::new(SharedProvider(p)) as Box<dyn EmbedProvider>)
            .ok_or_else(|| format!("no scripted provider for {id:?}"))
    }
}

struct SharedProvider(Arc<ScriptedProvider>);
impl EmbedProvider for SharedProvider {
    fn provider_id(&self) -> &str {
        self.0.provider_id()
    }
    fn model_id(&self) -> &str {
        self.0.model_id()
    }
    fn embed_batch(
        &self,
        items: &[EmbedRequest],
    ) -> Result<BatchOutcome, ProviderError> {
        self.0.embed_batch(items)
    }
}

/// Counts embed_batch calls on a wrapped provider.
struct CountingProvider<P: EmbedProvider> {
    inner: P,
    calls: std::sync::atomic::AtomicUsize,
}

impl<P: EmbedProvider> CountingProvider<P> {
    fn new(inner: P) -> Self {
        CountingProvider {
            inner,
            calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }
    fn calls(&self) -> usize {
        self.calls.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl<P: EmbedProvider> EmbedProvider for CountingProvider<P> {
    fn provider_id(&self) -> &str {
        self.inner.provider_id()
    }
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }
    fn embed_batch(
        &self,
        items: &[EmbedRequest],
    ) -> Result<BatchOutcome, ProviderError> {
        self.calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.embed_batch(items)
    }
}

fn plan_with(state_dir: &Path) -> FallbackPlan {
    std::fs::create_dir_all(state_dir).unwrap();
    FallbackPlan::default_embed_plan(state_dir, 100)
}

/// Drain a plan step's bucket at fixed time 0.0 (the tests run on a
/// fixed 0.0 clock, so drained buckets stay drained).
fn drain(plan: &FallbackPlan, step: usize) {
    for _ in 0..60 {
        let _ = plan.steps[step].bucket.acquire(1.0, 0.0);
    }
}

// ---------------------------------------------------------------------------
// G1.6 — mixed-model full pipeline + double-ingest
// ---------------------------------------------------------------------------

#[test]
fn g1_6_mixed_model_full_pipeline_double_ingest() {
    let run_dir = unique_temp_dir("g16");
    let src = gate_corpus(&run_dir);
    let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
    let ctx = organelle_core_adapter::flow_context();
    let _guard = CwdGuard::enter(&run_dir);
    let state_dir = run_dir.join("exchange-state");

    // Gemini serves batch 1 (24 chunks), then quotas; Mistral serves
    // batch 2 (1 chunk). batch_size 24 over 25 chunks = 2 batches.
    let factory: Arc<dyn PlanProviderFactory> = Arc::new(ScriptedFactory::new(vec![
        (
            EmbedProviderId::Gemini,
            ScriptedProvider::new(
                "gemini",
                "gemini-embedding-001",
                3072,
                vec![
                    Ok(usize::MAX),
                    Err(ProviderError::QuotaExhausted {
                        status: Some(429),
                        detail: "gemini 429".into(),
                        provider: "gemini".into(),
                    }),
                ],
            ),
        ),
        (
            EmbedProviderId::Mistral,
            ScriptedProvider::new("mistral", "mistral-embed", 1024, vec![Ok(usize::MAX)]),
        ),
    ]));
    let plan = plan_with(&state_dir);
    drain(&plan, 0); // NVIDIA out of the way.
    let plan_provider = PlanEmbedProvider::with_clock(
        plan,
        factory,
        None,
        BudgetCategory::NormalOperations,
        Arc::new(|| 0.0),
    );
    let counting = CountingProvider::new(plan_provider);
    let run1 = run_pipeline(
        &host,
        &gate_config(&run_dir, &src, "gate1e-g16-1"),
        &ctx,
        &counting,
    )
    .expect("first run");
    assert!(run1.accounting_holds());
    assert!(run1.receipt.verify());
    assert_eq!(accepted_chunks(&run1), 25);
    assert_eq!(run1.embed.outcomes.len(), 25);
    assert_eq!(run1.stage.outcomes.len(), 25);
    assert!(run1.guard.failed().is_empty());
    // TWO provenance triples: gemini 24 + mistral 1.
    let stage = &run1.embed.receipt.receipts[0];
    assert_eq!(stage.stage, "embed");
    let prov = stage.provenance.as_ref().expect("provenance present");
    assert_eq!(prov.len(), 2, "two serving providers: {prov:?}");
    let mut models: Vec<(String, usize, u64)> = prov
        .iter()
        .map(|p| (p.model.clone(), p.dimensions, p.count))
        .collect();
    models.sort();
    assert_eq!(
        models,
        vec![
            ("gemini-embedding-001".to_string(), 3072, 24),
            ("mistral-embed".to_string(), 1024, 1),
        ]
    );
    // Provenance chain: counts sum to outcomes; every sample id is an
    // embedded chunk.
    let embedded: HashSet<&str> = run1
        .embed
        .outcomes
        .iter()
        .map(|o| o.chunk_id.as_str())
        .collect();
    assert_eq!(
        prov.iter().map(|p| p.count).sum::<u64>(),
        run1.embed.outcomes.len() as u64
    );
    for p in prov {
        for s in &p.sample_chunk_ids {
            assert!(embedded.contains(s.as_str()), "sample {s} is embedded");
        }
    }
    // FTS == embeddings == staged.
    let db = run_dir.join("state.sqlite");
    assert_eq!(count_rows(&db, "embeddings"), 25);
    assert_eq!(count_rows(&db, "fulltext"), 25);
    let dump1 = dump_structure(&db);
    let calls1 = counting.calls();
    assert!(calls1 > 0);

    // Run 2: same DB, fresh plan provider — ZERO provider calls.
    let factory2: Arc<dyn PlanProviderFactory> = Arc::new(ScriptedFactory::new(vec![
        (
            EmbedProviderId::Gemini,
            ScriptedProvider::new("gemini", "gemini-embedding-001", 3072, vec![]),
        ),
        (
            EmbedProviderId::Mistral,
            ScriptedProvider::new("mistral", "mistral-embed", 1024, vec![]),
        ),
    ]));
    let plan2 = plan_with(&state_dir);
    drain(&plan2, 0);
    let plan_provider2 = PlanEmbedProvider::with_clock(
        plan2,
        factory2,
        None,
        BudgetCategory::NormalOperations,
        Arc::new(|| 0.0),
    );
    let counting2 = CountingProvider::new(plan_provider2);
    let run2 = run_pipeline(
        &host,
        &gate_config(&run_dir, &src, "gate1e-g16-2"),
        &ctx,
        &counting2,
    )
    .expect("second run");
    assert_eq!(counting2.calls(), 0, "second run must not call the provider");
    assert_eq!(run2.embed.outcomes.len(), 0);
    assert_eq!(run2.chunks_skipped_already_staged, 25);
    assert_eq!(dump_structure(&db), dump1, "structural dumps byte-identical");
    assert!(run2.accounting_holds());
    assert!(run2.receipt.verify());
    drop(_guard);
    let _ = std::fs::remove_dir_all(&run_dir);
}

// ---------------------------------------------------------------------------
// G1.7 — crash resume via the provider skip file (real FbEmbedProvider)
// ---------------------------------------------------------------------------

/// Stub fb-embed binary (test-only, python): honors the real CLI
/// contract `stub <provider> <in> <out> <model.json> --skip <f>
/// --batch N --pace S`. Reads the skip file (JSONL SkipEntry),
/// embeds every non-skipped input line with deterministic 1024d
/// vectors, writes out.jsonl + model.json + an empty rejected file,
/// and logs the received chunk ids to `<out>.calls.jsonl` so the test
/// can observe exactly what was submitted per call.
const STUB_FB_EMBED: &str = r#"#!/usr/bin/env python3
import json, sys
provider, in_path, out_path, model_path = sys.argv[1:5]
args = sys.argv[5:]
skip_path = None
for i, a in enumerate(args):
    if a == "--skip" and i + 1 < len(args):
        skip_path = args[i + 1]
done = set()
if skip_path:
    try:
        with open(skip_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["chunk_id"])
                except Exception:
                    pass
    except FileNotFoundError:
        pass
received = []
with open(in_path) as f:
    items = [json.loads(l) for l in f if l.strip()]
with open(out_path, "w") as out:
    for j, item in enumerate(items):
        cid = item["chunk_id"]
        received.append(cid)
        if cid in done:
            continue
        vec = [((i * 2654435761 + j * 40503) % 1000) / 1000.0 - 0.5 for i in range(1024)]
        out.write(json.dumps({"chunk_id": cid, "embedding": vec, "model": "mistral-embed"}) + "\n")
with open(model_path, "w") as f:
    json.dump({"model": "mistral-embed", "dims": 1024}, f)
open(out_path + ".rejected.jsonl", "w").close()
with open(out_path + ".calls.jsonl", "w") as f:
    for cid in received:
        f.write(json.dumps({"chunk_id": cid}) + "\n")
"#;

fn sample_chunks(n: usize) -> Vec<Chunk> {
    (0..n)
        .map(|i| Chunk {
            chunk_id: format!("c{}", i + 1),
            source_id: "s1".into(),
            text: format!("chunk number {} text here", i + 1),
            byte_range: (0, 10),
            chunk_size: 2000,
        })
        .collect()
}

fn test_embed_config(run_id: &str) -> EmbedConfig {
    EmbedConfig {
        run_id: run_id.to_string(),
        input_type: "passage".to_string(),
        batch_size: 2,
        max_attempts: 1,
        base_backoff_ms: 0,
        max_backoff_ms: 0,
        pace_secs: 0,
        pace_between_batches: false,
        sealed_at: 1_763_000_000,
    }
}

/// Chunk ids the stub binary received across all per-call logs in a
/// scratch dir (snapshot AFTER a run: per-call files are reused by
/// the next provider instance's call_seq).
fn stub_received(scratch: &Path) -> Vec<String> {
    let mut ids = Vec::new();
    if let Ok(entries) = std::fs::read_dir(scratch) {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.ends_with(".calls.jsonl") {
                if let Ok(text) = std::fs::read_to_string(e.path()) {
                    for line in text.lines() {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                            if let Some(c) = v.get("chunk_id").and_then(|c| c.as_str()) {
                                ids.push(c.to_string());
                            }
                        }
                    }
                }
            }
        }
    }
    ids.sort();
    ids
}

#[test]
fn g1_7_crash_resume_via_skip_file() {
    let base = unique_temp_dir("g17");
    let host = organelle_core_adapter::build_host(&base.join("run")).expect("build host");
    let ctx = organelle_core_adapter::flow_context();
    let stub = base.join("stub-fb-embed.py");
    std::fs::write(&stub, STUB_FB_EMBED).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let scratch = base.join("scratch");
    let run_out_dir = base.join("runout");
    std::fs::create_dir_all(&scratch).unwrap();
    std::fs::create_dir_all(&run_out_dir).unwrap();
    let chunks = sample_chunks(5);

    let lane = |crash: Option<usize>| EmbedLaneConfig {
        plan: plan_with(&base.join("state")),
        factory: Arc::new(FbEmbedProviderFactory {
            fb_embed_bin: stub.clone(),
            nv_embed_bin: stub.clone(),
            cf_embed_bin: stub.clone(),
            scratch_dir: scratch.clone(),
            run_out_dir: run_out_dir.clone(),
        }),
        embed_config: test_embed_config("lane-g17"),
        done_set: Box::new(MemoryDoneSet::default()),
        target_model: "mistral-embed".to_string(),
        target_config: "v1".to_string(),
        lane_budget: None,
        budget_category: BudgetCategory::NormalOperations,
        availability_log_path: None,
        now_fn: Some(Arc::new(|| 0.0)),
        fail_after_batches: crash,
    };
    // Drain NVIDIA + Gemini + Cohere at 0.0 so the plan acquires
    // Mistral (the stub serves mistral-embed). The lane closure
    // rebuilds the plan each call, so drain inside a helper: rebuild
    // here and drain the plan the FIRST lane call will use is not
    // possible — instead drain by constructing the plan once and
    // reusing its state dir: plan_with on the same dir reloads the
    // bucket files, so drain them first.
    {
        let p = plan_with(&base.join("state"));
        drain(&p, 0);
        drain(&p, 1);
        drain(&p, 3);
    }

    // Run 1: crash after 1 batch (2 chunks). No sealed receipt.
    let err = run_embed_lane(&host, &ctx, lane(Some(1)), &chunks)
        .expect_err("crash seam must abort run 1");
    assert!(
        matches!(err, EmbedError::Provider(_)),
        "expected EmbedError::Provider, got {err}"
    );
    let received1 = stub_received(&scratch);
    assert_eq!(received1, vec!["c1", "c2"], "run 1 submitted batch 1 only");
    // The skip file holds c1, c2 as embedded.
    let skip = scratch.join("fb-run-fb-mistral-done.jsonl");
    let skip_text = std::fs::read_to_string(&skip).expect("skip file exists");
    assert!(skip_text.contains("\"chunk_id\": \"c1\"") || skip_text.contains("\"chunk_id\":\"c1\""));
    assert!(skip_text.contains("c2"));

    // Run 2: same dirs, no crash — resumes via the skip file.
    let run2 = run_embed_lane(&host, &ctx, lane(None), &chunks).expect("run 2 seals");
    assert!(run2.embed.accounting_holds());
    assert!(run2.embed.receipt.verify());
    // The resume came from the skip file, not the DB done-set (which
    // is empty): c1, c2 are counted as skipped, not re-embedded.
    assert_eq!(run2.skipped_already_embedded, 2, "c1, c2 skipped via skip file");
    let received2 = stub_received(&scratch);
    // Run 2's provider instance reuses call_seq 0.. so its logs
    // overwrite run 1's; run 2 submitted only the remaining chunks.
    assert_eq!(received2, vec!["c3", "c4", "c5"], "run 2 submitted only the remainder");
    // Union across both runs: every chunk exactly once, none lost.
    let mut all = received1.clone();
    all.extend(received2.iter().cloned());
    all.sort();
    assert_eq!(all, vec!["c1", "c2", "c3", "c4", "c5"]);
    // The accumulated run output holds all 5 lines (loader input).
    let run_out = run_out_dir.join("fb-mistral.jsonl");
    let out_lines: Vec<String> = std::fs::read_to_string(&run_out)
        .expect("run out exists")
        .lines()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(out_lines.len(), 5, "accumulated output has all 5 chunks");
    let _ = std::fs::remove_dir_all(&base);
}
