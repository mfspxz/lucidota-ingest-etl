//! `ingest` — deterministic ingest ETL.
//!
//! Usage:
//!   ingest --corpus <name> --root <path> --out <dir> [--no-embed]
//!          [--embed-bin <path>] [--model <nvidia-model|auto>]
//!          [--max-file-bytes N] [--run-id ID]
//!          [--exclude-dir <a,b>] [--embeddings-file <path>]
//!
//! Embed binary resolution (when embedding is on): --embed-bin, else
//! NV_EMBED_BIN, else `nv-embed` on PATH, else `nv-embed` next to this
//! binary. The embed step spawns the Rust `nv-embed` binary — no
//! Python anywhere on this path.
//!
//! Pipeline: walk -> normalize -> chunk -> embed -> graph -> validate -> load.
//! Writes <out>/{files,chunks,entities,edges}.jsonl (hash-chained),
//! run-params.json, manifest.json, run-summary.json, and the signed run
//! digest (B5): digest.txt + digest.json, printed to stdout at the end.
//!
//! This library is the single implementation behind both the `ingest`
//! shim binary and the `chimney ingest` subcommand: same [`Args`],
//! same [`run`], so the two invocations cannot drift apart.

use clap::Parser;
use ingest_etl::ingest_stages::{
    resolve_nv_embed_bin, ChunkStage, EmbedStage, GraphStage, LoadStage, NormalizeStage,
    ValidateStage, WalkStage, CHUNK_OVERLAP, CHUNK_SIZE, MAX_FILE_BYTES,
};
use ingest_etl::{Pipeline, RunManifest};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

/// Deterministic ingest ETL: walk, normalize, chunk, embed, graph-extract,
/// validate, load. Same input -> same bytes, always.
#[derive(Debug, Parser)]
#[command(
    name = "ingest",
    version,
    about,
    after_help = "Example:\n  ingest --corpus diogenes --root ./corpus --out ./out --no-embed"
)]
pub struct Args {
    /// Corpus name (recorded in receipts and run-params).
    #[arg(long)]
    pub corpus: String,

    /// Corpus root directory to walk.
    #[arg(long)]
    pub root: PathBuf,

    /// Output directory for files/chunks/entities/edges.jsonl + receipts.
    #[arg(long)]
    pub out: PathBuf,

    /// Skip the embed stage entirely.
    #[arg(long)]
    pub no_embed: bool,

    /// Path to the nv-embed binary. Default: NV_EMBED_BIN, else
    /// `nv-embed` on PATH, else `nv-embed` next to this binary.
    #[arg(long)]
    pub embed_bin: Option<PathBuf>,

    /// Embedding model name, or `auto` to probe for a servable model.
    #[arg(long, default_value = "auto")]
    pub model: String,

    /// Max file bytes ingested per file (larger files are skipped).
    #[arg(long, default_value_t = MAX_FILE_BYTES)]
    pub max_file_bytes: u64,

    /// Run id (default: ingest-<corpus>-<UTC timestamp>).
    #[arg(long)]
    pub run_id: Option<String>,

    /// Extra directories to exclude from the walk, comma-separated.
    #[arg(long)]
    pub exclude_dir: Option<String>,

    /// Pre-computed embeddings file to attach instead of embedding.
    #[arg(long)]
    pub embeddings_file: Option<PathBuf>,
}

pub fn run(args: Args) -> ExitCode {
    let Args {
        corpus,
        root,
        out,
        no_embed,
        embed_bin: embed_bin_arg,
        model,
        max_file_bytes,
        run_id: run_id_arg,
        exclude_dir,
        embeddings_file,
    } = args;
    // The embed binary is resolved only when embedding is on: a
    // --no-embed run must not fail for want of nv-embed. An explicit
    // --embed-bin must be an existing file (same fail-closed rule as
    // NV_EMBED_BIN); PATH lookup is the no-flag default's job.
    let embed_bin = if no_embed {
        PathBuf::new()
    } else if let Some(p) = embed_bin_arg {
        if !p.is_file() {
            eprintln!(
                "--embed-bin {} does not exist or is not a file",
                p.display()
            );
            return ExitCode::from(2);
        }
        p
    } else {
        match resolve_nv_embed_bin() {
            Ok(p) => p,
            Err(e) => {
                eprintln!("cannot resolve nv-embed binary: {e}");
                return ExitCode::from(2);
            }
        }
    };
    let run_id = run_id_arg.unwrap_or_else(|| {
        format!(
            "ingest-{}-{}",
            corpus,
            chrono::Utc::now().format("%Y%m%dT%H%M%SZ")
        )
    });

    if !root.is_dir() {
        eprintln!(
            "root is not a directory: {}",
            etl_scrub::scrub(&root.display().to_string())
        );
        return ExitCode::from(2);
    }

    let extra_exclude: Vec<String> = exclude_dir
        .as_deref()
        .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
        .unwrap_or_default();

    let t0 = Instant::now();

    // Five-pillar monitor (C8ing): built at run start with the stage
    // order this run executes; the pipeline feeds it the rest — input
    // mtimes from the walk output (freshness), per-stage counts
    // (volume), quarantine events (quality), the contracts the stages
    // record (schema), and the receipt-chain check (lineage). Same
    // shape as etl-pipeline's flow.rs driver, with the feeding done
    // by the Pipeline's monitor hook (the ingest driver IS
    // Pipeline::run, not this function). Freshness ages are measured
    // against the run start, captured here.
    let mut monitor = etl_monitor::Monitor::new(&run_id, chrono::Utc::now().timestamp());
    monitor.set_expected_order(&[
        "walk", "normalize", "chunk", "graph", "embed", "validate", "load",
    ]);
    let pipeline = Pipeline::new(&run_id)
        .monitored(monitor)
        .add(WalkStage {
            root: root.clone(),
            corpus: corpus.clone(),
            max_file_bytes,
            extra_exclude: extra_exclude.clone(),
        })
        .add(NormalizeStage)
        .add(ChunkStage {
            size: CHUNK_SIZE,
            overlap: CHUNK_OVERLAP,
        })
        // Embed AFTER Graph: GraphStage clones records; doing it before
        // embeddings are attached keeps peak memory low on large corpora.
        .add(GraphStage)
        .add(EmbedStage {
            embed_bin: embed_bin.clone(),
            model: model.clone(),
            enabled: !no_embed,
            embeddings_file,
        })
        .add(ValidateStage {
            embed_enabled: !no_embed,
        })
        .add(LoadStage {
            out_dir: out.clone(),
        });

    // Genesis: hash of (corpus, root canonical-ish, params) — deterministic
    // lineage anchor for the first stage.
    let genesis = {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(corpus.as_bytes());
        h.update(b"\x00");
        h.update(root.to_string_lossy().as_bytes());
        h.update(b"\x00");
        h.update(format!("{CHUNK_SIZE}/{CHUNK_OVERLAP}/{max_file_bytes}").as_bytes());
        format!("{:x}", h.finalize())
    };

    let manifest: RunManifest = match pipeline.run(&genesis) {
        Ok(m) => m,
        Err(e) => {
            eprintln!(
                "PIPELINE FAILED (fail-closed, no manifest sealed): {}",
                etl_scrub::scrub(&e.to_string())
            );
            return ExitCode::from(1);
        }
    };
    assert!(manifest.verify(), "sealed manifest must verify");

    // manifest.json + run-summary.json — both scrubbed at write time
    // (CHIMNEY 10/10 C1): run ids, corpus names, and paths are
    // operator-supplied strings and can carry a secret.
    fs::write(
        out.join("manifest.json"),
        etl_scrub::scrub(&serde_json::to_string_pretty(&manifest).unwrap()).into_owned(),
    )
    .expect("write manifest.json");

    let count = |kind: &str| -> usize {
        manifest
            .receipts
            .iter()
            .find(|r| r.stage_id == "load")
            .map(|_| count_kind(&out, kind))
            .unwrap_or(0)
    };

    // Record corpus-specific exclusions in run-params.json (LoadStage wrote it;
    // patch it here where the CLI arg is in scope).
    {
        let rp = out.join("run-params.json");
        let mut v: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&rp).unwrap()).unwrap();
        v["extra_exclude_dirs"] = json!(extra_exclude);
        v["extra_exclude_reason"] = json!(
            "corpus-specific vendored/third-party dirs excluded from walk; \
             diogenes 01_REPOS = llama.cpp + claudecode + needle clones (not Zackary's work)"
        );
        fs::write(
            &rp,
            etl_scrub::scrub(&serde_json::to_string_pretty(&v).unwrap()).into_owned(),
        )
        .unwrap();
    }

    let summary = json!({
        "run_id": run_id,
        "corpus": corpus,
        "root": root.to_string_lossy(),
        "out": out.to_string_lossy(),
        "extra_exclude_dirs": extra_exclude,
        "manifest_id": manifest.manifest_id,
        "manifest_valid": manifest.verify(),
        "embed_enabled": !no_embed,
        "embed_model_requested": model,
        "files": count("files"),
        "chunks": count("chunks"),
        "entities": count("entities"),
        "edges": count("edges"),
        "wall_clock_ms": t0.elapsed().as_millis() as u64,
        "stages": manifest.receipts.iter().map(|r| json!({
            "stage": r.stage_id, "kind": r.stage_kind,
            "records_in": r.records_in, "records_out": r.records_out,
            "receipt_id": r.receipt_id,
        })).collect::<Vec<_>>(),
    });
    fs::write(
        out.join("run-summary.json"),
        etl_scrub::scrub(&serde_json::to_string_pretty(&summary).unwrap()).into_owned(),
    )
    .expect("write run-summary.json");

    // Signed run digest (B5): digest.txt + digest.json next to
    // run-summary.json. Inputs are scrubbed BEFORE sealing (C1) — the
    // seal covers the values as given, so the sealed files are written
    // verbatim, never scrubbed after the fact.
    let digest = build_run_digest(&run_id, &manifest, &out, &count);
    etl_digest::write_digest(&out, &digest).expect("write digest.txt/digest.json");

    println!(
        "{}",
        etl_scrub::scrub(&serde_json::to_string_pretty(&summary).unwrap())
    );
    print!("{}", digest.to_text());
    ExitCode::SUCCESS
}

/// Build the signed run digest (B5) from the sealed manifest and the
/// load stage's outputs. Operator-supplied strings (run id) and
/// quarantine reasons are scrubbed here, before sealing (C1).
/// Monitors ride along from the sealed manifest (`manifest.monitors`,
/// attached by the Pipeline's monitor — C8ing wires a real one, so
/// the digest carries five-pillar verdicts; an unmonitored run would
/// still render "not recorded" honestly). The monitor's run id is
/// scrubbed too (same operator-supplied string); its other fields
/// carry only stage ids, contract refs, counts, and violation
/// displays (field/type names, never record values).
fn build_run_digest(
    run_id: &str,
    manifest: &RunManifest,
    out: &std::path::Path,
    count: &dyn Fn(&str) -> usize,
) -> etl_digest::RunDigest {
    use etl_digest::{DigestInput, LandedCount, StageCount};
    let stages: Vec<StageCount> = manifest
        .receipts
        .iter()
        .map(|r| StageCount {
            stage: r.stage_id.clone(),
            records_in: r.records_in as u64,
            records_out: r.records_out as u64,
            // Typed stages all pass Records — same unit in and out
            // (pipeline.rs monitor hook).
            comparable: true,
        })
        .collect();
    let landed = vec![
        LandedCount { label: "files".to_string(), count: count("files") as u64 },
        LandedCount { label: "chunks".to_string(), count: count("chunks") as u64 },
        LandedCount { label: "entities".to_string(), count: count("entities") as u64 },
        LandedCount { label: "edges".to_string(), count: count("edges") as u64 },
    ];
    let (rejected_total, rejections, rejects_file) = quarantine_rejections(out);
    // Scrub the monitor's run id before sealing (C1) — it is the
    // same operator-supplied string as the digest's run id (the
    // manifest.json write scrubs the same field, so the two stay
    // consistent).
    let mut monitors = manifest.monitors.clone();
    if let Some(m) = monitors.as_mut() {
        m.run_id = etl_scrub::scrub(&m.run_id).into_owned();
    }
    etl_digest::RunDigest::seal(DigestInput {
        run_id: etl_scrub::scrub(run_id).into_owned(),
        manifest_id: manifest.manifest_id.clone(),
        manifest_valid: manifest.verify(),
        stages,
        landed,
        rejected_total,
        rejections,
        rejects_file,
        monitors,
    })
}

/// Quarantine counts + reasons from the load stage's `quarantine.jsonl`
/// (hash-chained; each line's `payload` is a `QuarantinedRecord` with
/// a `reason` and a `violation_kind`). Returns (total, reasons,
/// rejects file). The file is always written, even when empty — if it
/// is missing anyway, fall back to run-params.json's
/// `quarantined_records` count with no reasons rather than claiming
/// zero.
fn quarantine_rejections(out: &std::path::Path) -> (u64, Vec<etl_digest::Rejection>, Option<String>) {
    use etl_digest::Rejection;
    use std::collections::BTreeMap;
    let path = out.join("quarantine.jsonl");
    let Ok(text) = fs::read_to_string(&path) else {
        let total = fs::read_to_string(out.join("run-params.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v["quarantined_records"].as_u64())
            .unwrap_or(0);
        return (total, Vec::new(), None);
    };
    let mut by_reason: BTreeMap<String, u64> = BTreeMap::new();
    let mut total = 0u64;
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        total += 1;
        let reason = v["payload"]["reason"]
            .as_str()
            .or_else(|| v["payload"]["violation_kind"].as_str())
            .unwrap_or("unknown quarantine reason");
        // Scrub before sealing (C1): reasons name fields, but a
        // pathological payload could smuggle a secret into one.
        *by_reason
            .entry(etl_scrub::scrub(reason).into_owned())
            .or_default() += 1;
    }
    let rejections = by_reason
        .into_iter()
        .map(|(reason, count)| Rejection { reason, count })
        .collect();
    (total, rejections, Some("quarantine.jsonl".to_string()))
}

/// Count data lines in a chained JSONL output file.
fn count_kind(out: &std::path::Path, kind: &str) -> usize {
    let name = match kind {
        "files" => "files.jsonl",
        "chunks" => "chunks.jsonl",
        "entities" => "entities.jsonl",
        "edges" => "edges.jsonl",
        _ => return 0,
    };
    fs::read_to_string(out.join(name))
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0)
}
