//! WO-FB5 differential: pipeline embed lane vs fb-embed outputs.
//!
//! Two legs over the same 200-chunk fixture
//! (`tests/fixtures/differential_200.jsonl`, sha256 pinned):
//! - REFERENCE leg: the real `fb-embed` binary, run directly (paced,
//!   live defaults). Its job is to produce fb-embed outputs, not to
//!   test the plan — the bucket is NOT in the reference leg's path.
//! - PIPELINE leg: the same fixture through `run_embed_lane` with the
//!   SAME provider, stub-free (real fb-embed binary via
//!   `FbEmbedProvider`), same batch/pace.
//!
//! Comparison is by COSINE SIMILARITY, never byte-identity (no provider
//! contract guarantees byte-identical vectors across two API calls).
//! Rules (WO-FB5-U1): same chunk_ids embedded (set equality); same
//! rejected sets; dims per model (gemini 3072, mistral 1024, cohere
//! 1024); NO duplicate chunk_ids in either leg; cosine > 0.9999 per
//! chunk — cosine < 0.9999 on >1% of chunks FAILS the differential,
//! <=1% is recorded with the chunk ids; provenance values match
//! (provider, model, dims).
//!
//! The STUB variant (both legs driven by a deterministic stub binary)
//! runs UNGATED and asserts the comparison logic itself. The LIVE
//! variant spends real quota (3 providers x 200 chunks x 2 legs) and is
//! `#[ignore]` + gated on `FB_LIVE_PROBE=1`; run with
//! `FB_LIVE_PROBE=1 cargo test -p etl-pipeline --test
//! differential_pipeline_vs_fb -- --ignored`. Reports land in
//! `~/workspace/drive-archive-embed/fb-durable/differential/<provider>/`.

use etl_embed::receipt::ProviderProvenance;
use etl_embed::{EmbedConfig, FallbackProviderConfig, FallbackProviderKind};
use etl_exchange::{BudgetCategory, EmbedProviderId, FallbackPlan};
use etl_pipeline::{
    run_embed_lane, EmbedLaneConfig, FbEmbedProviderFactory, MemoryDoneSet,
};
use organelle_contracts::Chunk;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const FIXTURE_SHA256: &str =
    "3c60ff723866d282c678fc974f73a616eb34c3324fd7a931b675d79afdb7fdaa";
const COSINE_THRESHOLD: f64 = 0.9999;
const MAX_BELOW_FRACTION: f64 = 0.01;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("etl_diff_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/differential_200.jsonl")
}

/// Load the fixture as pipeline chunks, verifying the pinned sha256.
fn load_fixture() -> Vec<Chunk> {
    let path = fixture_path();
    let bytes = std::fs::read(&path).expect("fixture readable");
    let digest = sha256_hex(&bytes);
    assert_eq!(digest, FIXTURE_SHA256, "fixture sha256 pinned");
    let text = String::from_utf8(bytes).expect("fixture is UTF-8");
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).expect("fixture line is JSON");
            let chunk_id = v["chunk_id"].as_str().expect("chunk_id").to_string();
            let text = v["text"].as_str().expect("text").to_string();
            let len = text.len();
            Chunk {
                chunk_id,
                source_id: "differential-200".into(),
                text,
                byte_range: (0, len),
                chunk_size: len,
            }
        })
        .collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, serde::Serialize)]
pub struct DifferentialReport {
    pub provider: String,
    pub inputs: u64,
    pub ref_embedded: u64,
    pub pipe_embedded: u64,
    pub chunk_ids_match: bool,
    pub rejected_match: bool,
    pub dims_match: bool,
    pub dupes_ref: u64,
    pub dupes_pipe: u64,
    pub min_cosine: f64,
    pub cosine_below_threshold: Vec<String>,
    pub provenance_match: bool,
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "cosine needs equal-length vectors");
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut nb = 0f64;
    for i in 0..a.len() {
        let (x, y) = (a[i] as f64, b[i] as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn parse_out(path: &Path) -> (HashMap<String, (Vec<f32>, String)>, u64) {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let mut map: HashMap<String, (Vec<f32>, String)> = HashMap::new();
    let mut dupes = 0u64;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line).expect("out line is JSON");
        let id = v["chunk_id"].as_str().expect("chunk_id").to_string();
        let model = v
            .get("model")
            .and_then(|m| m.as_str())
            .unwrap_or("")
            .to_string();
        let vec: Vec<f32> = v["embedding"]
            .as_array()
            .expect("embedding array")
            .iter()
            .map(|x| x.as_f64().expect("number") as f32)
            .collect();
        if map.insert(id, (vec, model)).is_some() {
            dupes += 1;
        }
    }
    (map, dupes)
}

fn parse_rejected(out_path: &Path) -> HashSet<String> {
    let rej_path = PathBuf::from(format!("{}.rejected.jsonl", out_path.display()));
    let Ok(text) = std::fs::read_to_string(&rej_path) else {
        return HashSet::new();
    };
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| {
            serde_json::from_str::<serde_json::Value>(l)
                .ok()
                .and_then(|v| {
                    v.get("chunk_id")
                        .and_then(|c| c.as_str())
                        .map(|s| s.to_string())
                })
        })
        .collect()
}

fn parse_model_dims(path: &Path) -> Option<usize> {
    let text = std::fs::read_to_string(path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    v.get("dims").and_then(|d| d.as_u64()).map(|d| d as usize)
}

/// Compare the two legs. `expected_dims` is the per-model dims
/// contract (gemini 3072, mistral 1024, cohere 1024).
pub fn compare_legs(
    provider: &str,
    ref_out: &Path,
    pipe_out: &Path,
    ref_model: &Path,
    pipe_provenance: &[ProviderProvenance],
    expected_dims: usize,
    expected_model: &str,
) -> DifferentialReport {
    let (ref_map, dupes_ref) = parse_out(ref_out);
    let (pipe_map, dupes_pipe) = parse_out(pipe_out);
    let ref_ids: HashSet<&str> = ref_map.keys().map(|s| s.as_str()).collect();
    let pipe_ids: HashSet<&str> = pipe_map.keys().map(|s| s.as_str()).collect();
    let chunk_ids_match = ref_ids == pipe_ids;
    let rejected_match = parse_rejected(ref_out) == parse_rejected(pipe_out);
    let dims_match = ref_map.values().all(|(v, _)| v.len() == expected_dims)
        && pipe_map.values().all(|(v, _)| v.len() == expected_dims)
        && parse_model_dims(ref_model) == Some(expected_dims)
        && ref_map.values().all(|(_, m)| m == expected_model || m.is_empty())
        && pipe_map.values().all(|(_, m)| m == expected_model || m.is_empty());
    let mut min_cosine = f64::INFINITY;
    let mut below = Vec::new();
    for id in ref_ids.intersection(&pipe_ids) {
        let (rv, _) = &ref_map[*id];
        let (pv, _) = &pipe_map[*id];
        let c = cosine(rv, pv);
        if c < min_cosine {
            min_cosine = c;
        }
        if c < COSINE_THRESHOLD {
            below.push(id.to_string());
        }
    }
    if min_cosine == f64::INFINITY {
        min_cosine = 0.0;
    }
    below.sort();
    let provenance_match = pipe_provenance.len() == 1
        && pipe_provenance[0].model == expected_model
        && pipe_provenance[0].dimensions == expected_dims
        && pipe_provenance[0].count as usize == pipe_map.len();
    DifferentialReport {
        provider: provider.to_string(),
        inputs: ref_map.len().max(pipe_map.len()) as u64,
        ref_embedded: ref_map.len() as u64,
        pipe_embedded: pipe_map.len() as u64,
        chunk_ids_match,
        rejected_match,
        dims_match,
        dupes_ref,
        dupes_pipe,
        min_cosine,
        cosine_below_threshold: below,
        provenance_match,
    }
}

// ---------------------------------------------------------------------------
// Stub binary (deterministic, chunk-id-seeded vectors)
// ---------------------------------------------------------------------------

/// Stub fb-embed binary (test-only, python): same CLI contract as the
/// real binary, but vectors are sha256(chunk_id)-seeded — identical for
/// a chunk regardless of batch position, so the two legs agree exactly.
const STUB_FB_EMBED: &str = r#"#!/usr/bin/env python3
import hashlib, json, sys
provider, in_path, out_path, model_path = sys.argv[1:5]
args = sys.argv[5:]
skip_path = None
for i, a in enumerate(args):
    if a == "--skip" and i + 1 < len(args):
        skip_path = args[i + 1]
dims = {"gemini": 3072, "mistral": 1024, "cohere": 1024}[provider]
model = {"gemini": "gemini-embedding-001", "mistral": "mistral-embed", "cohere": "embed-english-v3.0"}[provider]
done = set()
if skip_path:
    try:
        with open(skip_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        done.add(json.loads(line)["chunk_id"])
                    except Exception:
                        pass
    except FileNotFoundError:
        pass
with open(in_path) as f:
    items = [json.loads(l) for l in f if l.strip()]
with open(out_path, "w") as out:
    for item in items:
        cid = item["chunk_id"]
        if cid in done:
            continue
        h = hashlib.sha256(cid.encode()).digest()
        vec = [((h[i % 32] + i * 7) % 200) / 100.0 - 1.0 for i in range(dims)]
        out.write(json.dumps({"chunk_id": cid, "embedding": vec, "model": model}) + "\n")
with open(model_path, "w") as f:
    json.dump({"model": model, "dims": dims}, f)
open(out_path + ".rejected.jsonl", "w").close()
"#;

fn write_stub(dir: &Path) -> PathBuf {
    let stub = dir.join("stub-fb-embed.py");
    std::fs::write(&stub, STUB_FB_EMBED).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    stub
}

fn plan_with(state_dir: &Path) -> FallbackPlan {
    std::fs::create_dir_all(state_dir).unwrap();
    FallbackPlan::default_embed_plan(state_dir, 100)
}

fn drain(plan: &FallbackPlan, step: usize) {
    for _ in 0..60 {
        let _ = plan.steps[step].bucket.acquire(1.0, 0.0);
    }
}

fn test_embed_config(run_id: &str, batch_size: usize) -> EmbedConfig {
    EmbedConfig {
        run_id: run_id.to_string(),
        input_type: "passage".to_string(),
        batch_size,
        max_attempts: 1,
        base_backoff_ms: 0,
        max_backoff_ms: 0,
        pace_secs: 0,
        pace_between_batches: false,
        sealed_at: 1_763_000_000,
    }
}

// ---------------------------------------------------------------------------
// Stub variant (UNGATED): asserts the comparison logic itself
// ---------------------------------------------------------------------------

#[test]
fn stub_variant_mistral_both_legs_agree() {
    let base = unique_temp_dir("stubvar");
    let stub = write_stub(&base);
    let chunks = load_fixture();
    assert_eq!(chunks.len(), 200);

    // REFERENCE leg: stub binary directly.
    let ref_dir = base.join("ref");
    std::fs::create_dir_all(&ref_dir).unwrap();
    let in_path = ref_dir.join("in.jsonl");
    let mut in_text = String::new();
    for c in &chunks {
        in_text.push_str(
            &serde_json::to_string(&serde_json::json!({
                "chunk_id": c.chunk_id, "text": c.text
            }))
            .unwrap(),
        );
        in_text.push('\n');
    }
    std::fs::write(&in_path, &in_text).unwrap();
    let ref_out = ref_dir.join("out.jsonl");
    let ref_model = ref_dir.join("model.json");
    let skip = ref_dir.join("skip.jsonl");
    std::fs::write(&skip, b"").unwrap();
    let status = std::process::Command::new(&stub)
        .args([
            "mistral",
            &in_path.display().to_string(),
            &ref_out.display().to_string(),
            &ref_model.display().to_string(),
            "--skip",
            &skip.display().to_string(),
            "--batch",
            "32",
            "--pace",
            "0",
        ])
        .env("FB_EMBED_WORKERS", "1")
        .status()
        .expect("stub runs");
    assert!(status.success(), "reference leg exits 0");

    // PIPELINE leg: same fixture through run_embed_lane, same stub.
    let scratch = base.join("scratch");
    let run_out_dir = base.join("runout");
    std::fs::create_dir_all(&scratch).unwrap();
    std::fs::create_dir_all(&run_out_dir).unwrap();
    let plan = plan_with(&base.join("state"));
    drain(&plan, 0); // NVIDIA
    drain(&plan, 1); // Gemini
    drain(&plan, 3); // Cohere
    let host = organelle_core_adapter::build_host(&base.join("run")).expect("build host");
    let ctx = organelle_core_adapter::flow_context();
    let lane = EmbedLaneConfig {
        plan,
        factory: Arc::new(FbEmbedProviderFactory {
            fb_embed_bin: stub.clone(),
            nv_embed_bin: stub.clone(),
            cf_embed_bin: stub.clone(),
            scratch_dir: scratch.clone(),
            run_out_dir: run_out_dir.clone(),
        }),
        embed_config: test_embed_config("diff-stub", 32),
        done_set: Box::new(MemoryDoneSet::default()),
        target_model: "mistral-embed".to_string(),
        target_config: "v1".to_string(),
        lane_budget: None,
        budget_category: BudgetCategory::NormalOperations,
        availability_log_path: None,
        now_fn: Some(Arc::new(|| 0.0)),
        fail_after_batches: None,
    };
    let run = run_embed_lane(&host, &ctx, lane, &chunks).expect("pipeline leg seals");
    assert!(run.embed.accounting_holds());
    assert_eq!(run.embed.outcomes.len(), 200);
    let pipe_out = run_out_dir.join("fb-mistral.jsonl");
    let prov = run.embed.receipt.receipts[0]
        .provenance
        .clone()
        .unwrap_or_default();

    let report = compare_legs(
        "mistral",
        &ref_out,
        &pipe_out,
        &ref_model,
        &prov,
        1024,
        "mistral-embed",
    );
    assert!(report.chunk_ids_match, "chunk ids match");
    assert!(report.rejected_match, "rejected sets match");
    assert!(report.dims_match, "dims match");
    assert_eq!(report.dupes_ref, 0);
    assert_eq!(report.dupes_pipe, 0);
    assert!(
        (report.min_cosine - 1.0).abs() < 1e-6,
        "stub legs agree exactly: min_cosine {}",
        report.min_cosine
    );
    assert!(report.cosine_below_threshold.is_empty());
    assert!(report.provenance_match, "provenance matches");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn cosine_threshold_boundary_classifies_correctly() {
    let base = unique_temp_dir("boundary");
    // 100 chunks: 99 identical (cosine 1.0), 1 at cosine ~0.9998.
    let mut ref_lines = String::new();
    let mut pipe_lines = String::new();
    for i in 0..100 {
        let id = format!("b-{i:03}");
        let vec: Vec<f32> = (0..8).map(|k| ((i * 7 + k * 13) % 17) as f32 / 17.0).collect();
        let mut pvec = vec.clone();
        if i == 42 {
            // Rotate the first two components to cosine ~0.9998.
            let (x, y) = (vec[0] as f64, vec[1] as f64);
            let theta: f64 = 0.11; // cos drop ~2.2e-4 on this vector -> ~0.99978
            let (nx, ny) = (
                x * theta.cos() - y * theta.sin(),
                x * theta.sin() + y * theta.cos(),
            );
            pvec[0] = nx as f32;
            pvec[1] = ny as f32;
        }
        ref_lines.push_str(
            &serde_json::to_string(&serde_json::json!({
                "chunk_id": id, "embedding": vec, "model": "mistral-embed"
            }))
            .unwrap(),
        );
        ref_lines.push('\n');
        pipe_lines.push_str(
            &serde_json::to_string(&serde_json::json!({
                "chunk_id": id, "embedding": pvec, "model": "mistral-embed"
            }))
            .unwrap(),
        );
        pipe_lines.push('\n');
    }
    let ref_out = base.join("ref.jsonl");
    let pipe_out = base.join("pipe.jsonl");
    let ref_model = base.join("model.json");
    std::fs::write(&ref_out, &ref_lines).unwrap();
    std::fs::write(&pipe_out, &pipe_lines).unwrap();
    std::fs::write(&ref_model, r#"{"model": "mistral-embed", "dims": 8}"#).unwrap();
    let prov = vec![ProviderProvenance {
        provider: "mistral".to_string(),
        model: "mistral-embed".to_string(),
        dimensions: 8,
        count: 100,
        sample_chunk_ids: vec!["b-000".to_string()],
    }];
    let report = compare_legs(
        "mistral",
        &ref_out,
        &pipe_out,
        &ref_model,
        &prov,
        8,
        "mistral-embed",
    );
    assert!(report.chunk_ids_match);
    assert!(report.dims_match);
    assert_eq!(report.cosine_below_threshold, vec!["b-042".to_string()]);
    assert!(report.min_cosine > 0.9997 && report.min_cosine < 0.9999);
    assert!(report.provenance_match);
    // Exactly 1% below threshold: recorded, not failed (the WO rule).
    assert_eq!(
        report.cosine_below_threshold.len() as f64 / 100.0,
        MAX_BELOW_FRACTION
    );
    let _ = std::fs::remove_dir_all(&base);
}

// ---------------------------------------------------------------------------
// LIVE variant (#[ignore] + FB_LIVE_PROBE=1): real providers, real quota
// ---------------------------------------------------------------------------

fn live_probe_enabled() -> bool {
    std::env::var("FB_LIVE_PROBE").as_deref() == Ok("1")
}

fn kind_for(id: EmbedProviderId) -> FallbackProviderKind {
    match id {
        EmbedProviderId::Gemini => FallbackProviderKind::Gemini,
        EmbedProviderId::Mistral => FallbackProviderKind::Mistral,
        EmbedProviderId::Cohere => FallbackProviderKind::Cohere,
        _ => panic!("live differential covers gemini/mistral/cohere only"),
    }
}

fn live_differential(id: EmbedProviderId) {
    assert!(live_probe_enabled(), "FB_LIVE_PROBE=1 required");
    let kind = kind_for(id);
    let cfg = FallbackProviderConfig::live_defaults(kind);
    let provider_arg = id.as_str();
    let model = id.model_id();
    let dims = match id {
        EmbedProviderId::Gemini => 3072,
        _ => 1024,
    };
    let chunks = load_fixture();
    let base = unique_temp_dir(&format!("live_{provider_arg}"));
    // Release binary from THIS worktree's target dir (branch-relative).
    let fb_bin =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/release/fb-embed");
    assert!(fb_bin.exists(), "fb-embed binary built");

    // REFERENCE leg: real binary, direct, paced live defaults.
    let ref_dir = base.join("ref");
    std::fs::create_dir_all(&ref_dir).unwrap();
    let in_path = ref_dir.join("in.jsonl");
    let mut in_text = String::new();
    for c in &chunks {
        in_text.push_str(
            &serde_json::to_string(&serde_json::json!({
                "chunk_id": c.chunk_id, "text": c.text
            }))
            .unwrap(),
        );
        in_text.push('\n');
    }
    std::fs::write(&in_path, &in_text).unwrap();
    let ref_out = ref_dir.join("out.jsonl");
    let ref_model = ref_dir.join("model.json");
    let skip = ref_dir.join("skip.jsonl");
    std::fs::write(&skip, b"").unwrap();
    let out = std::process::Command::new(&fb_bin)
        .args([
            provider_arg,
            &in_path.display().to_string(),
            &ref_out.display().to_string(),
            &ref_model.display().to_string(),
            "--skip",
            &skip.display().to_string(),
            "--batch",
            &cfg.batch_size.to_string(),
            "--pace",
            &cfg.pace_secs.to_string(),
        ])
        .env("FB_EMBED_WORKERS", "1")
        .output()
        .expect("fb-embed runs");
    assert!(
        out.status.success(),
        "reference leg failed for {provider_arg}: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // PIPELINE leg: same fixture through run_embed_lane, real binary.
    let scratch = base.join("scratch");
    let run_out_dir = base.join("runout");
    std::fs::create_dir_all(&scratch).unwrap();
    std::fs::create_dir_all(&run_out_dir).unwrap();
    let plan = plan_with(&base.join("state"));
    for (i, step) in plan.steps.iter().enumerate() {
        if step.provider != id {
            drain(&plan, i);
        }
    }
    let host = organelle_core_adapter::build_host(&base.join("run")).expect("build host");
    let ctx = organelle_core_adapter::flow_context();
    let lane = EmbedLaneConfig {
        plan,
        factory: Arc::new(FbEmbedProviderFactory {
            fb_embed_bin: fb_bin.clone(),
            nv_embed_bin: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../target/release/nv-embed"),
            cf_embed_bin: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../target/release/cf-embed"),
            scratch_dir: scratch.clone(),
            run_out_dir: run_out_dir.clone(),
        }),
        embed_config: test_embed_config(&format!("diff-live-{provider_arg}"), cfg.batch_size),
        done_set: Box::new(MemoryDoneSet::default()),
        target_model: model.to_string(),
        target_config: "v1".to_string(),
        lane_budget: None,
        budget_category: BudgetCategory::NormalOperations,
        availability_log_path: None,
        now_fn: Some(Arc::new(|| 0.0)),
        fail_after_batches: None,
    };
    let run = run_embed_lane(&host, &ctx, lane, &chunks).expect("pipeline leg seals");
    assert!(run.embed.accounting_holds());
    let pipe_out = run_out_dir.join(format!("fb-{provider_arg}.jsonl"));
    let prov = run.embed.receipt.receipts[0]
        .provenance
        .clone()
        .unwrap_or_default();

    let report = compare_legs(provider_arg, &ref_out, &pipe_out, &ref_model, &prov, dims, model);
    // Persist the report + both legs under fb-durable/differential/.
    let art = PathBuf::from("/home/hatch/workspace/drive-archive-embed/fb-durable/differential")
        .join(provider_arg);
    std::fs::create_dir_all(&art).unwrap();
    std::fs::copy(&ref_out, art.join("ref-out.jsonl")).unwrap();
    std::fs::copy(&pipe_out, art.join("pipe-out.jsonl")).unwrap();
    std::fs::copy(&ref_model, art.join("ref-model.json")).unwrap();
    std::fs::write(
        art.join("differential-report.json"),
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
    // WO-FB5-U1 assertions: set equality, dims, no dupes, provenance;
    // cosine < 0.9999 on >1% of chunks FAILS, <=1% is recorded.
    assert!(report.chunk_ids_match, "chunk ids match: {report:?}");
    assert!(report.rejected_match, "rejected sets match");
    assert!(report.dims_match, "dims match");
    assert_eq!(report.dupes_ref, 0, "no dupes in reference leg");
    assert_eq!(report.dupes_pipe, 0, "no dupes in pipeline leg");
    assert!(report.provenance_match, "provenance matches");
    let below_frac = report.cosine_below_threshold.len() as f64 / 200.0;
    assert!(
        below_frac <= MAX_BELOW_FRACTION,
        "cosine < 0.9999 on {:.1}% of chunks (>{:.0}%): {:?}",
        below_frac * 100.0,
        MAX_BELOW_FRACTION * 100.0,
        report.cosine_below_threshold
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
#[ignore]
fn live_differential_gemini() {
    live_differential(EmbedProviderId::Gemini);
}

#[test]
#[ignore]
fn live_differential_mistral() {
    live_differential(EmbedProviderId::Mistral);
}

#[test]
#[ignore]
fn live_differential_cohere() {
    live_differential(EmbedProviderId::Cohere);
}
