//! `ingest` — deterministic ingest ETL binary.
//!
//! Usage:
//!   ingest --corpus <name> --root <path> --out <dir> [--no-embed]
//!          [--embed-bin <path>] [--model <nvidia-model|auto>]
//!          [--max-file-bytes N] [--run-id ID]
//!
//! Embed binary resolution (when embedding is on): --embed-bin, else
//! NV_EMBED_BIN, else `nv-embed` on PATH, else `nv-embed` next to this
//! binary. The embed step spawns the Rust `nv-embed` binary — no
//! Python anywhere on this path.
//!
//! Pipeline: walk -> normalize -> chunk -> embed -> graph -> validate -> load.
//! Writes <out>/{files,chunks,entities,edges}.jsonl (hash-chained),
//! run-params.json, manifest.json, run-summary.json.

use ingest_etl::ingest_stages::{
    resolve_nv_embed_bin, ChunkStage, EmbedStage, GraphStage, LoadStage, NormalizeStage,
    ValidateStage, WalkStage, CHUNK_OVERLAP, CHUNK_SIZE, MAX_FILE_BYTES,
};
use ingest_etl::{Pipeline, RunManifest};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

fn arg(args: &[String], name: &str) -> Option<String> {
    let mut it = args.iter().peekable();
    while let Some(a) = it.next() {
        if a == name {
            return it.next().cloned();
        }
        if let Some(v) = a.strip_prefix(&format!("{name}=")) {
            return Some(v.to_string());
        }
    }
    None
}

fn has(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let corpus = arg(&args, "--corpus").unwrap_or_else(|| {
        eprintln!("missing --corpus");
        std::process::exit(2);
    });
    let root = PathBuf::from(arg(&args, "--root").unwrap_or_else(|| {
        eprintln!("missing --root");
        std::process::exit(2);
    }));
    let out = PathBuf::from(arg(&args, "--out").unwrap_or_else(|| {
        eprintln!("missing --out");
        std::process::exit(2);
    }));
    let no_embed = has(&args, "--no-embed");
    // The embed binary is resolved only when embedding is on: a
    // --no-embed run must not fail for want of nv-embed. An explicit
    // --embed-bin must be an existing file (same fail-closed rule as
    // NV_EMBED_BIN); PATH lookup is the no-flag default's job.
    let embed_bin = if no_embed {
        PathBuf::new()
    } else if let Some(p) = arg(&args, "--embed-bin").map(PathBuf::from) {
        if !p.is_file() {
            eprintln!(
                "--embed-bin {} does not exist or is not a file",
                p.display()
            );
            std::process::exit(2);
        }
        p
    } else {
        match resolve_nv_embed_bin() {
            Ok(p) => p,
            Err(e) => {
                eprintln!("cannot resolve nv-embed binary: {e}");
                std::process::exit(2);
            }
        }
    };
    let model = arg(&args, "--model").unwrap_or_else(|| "auto".to_string());
    let max_file_bytes: u64 = arg(&args, "--max-file-bytes")
        .and_then(|v| v.parse().ok())
        .unwrap_or(MAX_FILE_BYTES);
    let run_id = arg(&args, "--run-id").unwrap_or_else(|| {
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
        std::process::exit(2);
    }

    let t0 = Instant::now();
    let pipeline = Pipeline::new(&run_id)
        .add(WalkStage {
            root: root.clone(),
            corpus: corpus.clone(),
            max_file_bytes,
            extra_exclude: arg(&args, "--exclude-dir")
                .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
                .unwrap_or_default(),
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
            embeddings_file: arg(&args, "--embeddings-file").map(PathBuf::from),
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
            std::process::exit(1);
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
    let extra_exclude: Vec<String> = arg(&args, "--exclude-dir")
        .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
        .unwrap_or_default();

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

    println!(
        "{}",
        etl_scrub::scrub(&serde_json::to_string_pretty(&summary).unwrap())
    );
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
