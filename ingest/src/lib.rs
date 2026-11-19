//! `ingest` — deterministic ingest ETL.
//!
//! Usage:
//!   ingest --corpus <name> --root <path> --out <dir> [--no-embed]
//!          [--embed-bin <path>] [--model <nvidia-model|auto>]
//!          [--max-file-bytes N] [--run-id ID] [--seed N]
//!          [--exclude-dir <a,b>] [--embeddings-file <path>]
//!          [--allow-egress]
//!
//! Egress gate (CHIMNEY 10/10 D5): embedding sends chunk text to
//! NVIDIA, so an embed-enabled run requires an explicit per-run
//! opt-in — `--allow-egress`, or `CHIMNEY_ALLOW_EGRESS=1` in the
//! environment. Without either, the run fails closed before the
//! pipeline starts (exit 2, with a `Fix:` line naming the flag).
//! `--no-embed` runs and `--embeddings-file` runs send nothing
//! off-box and never need the gate. The opt-in is forwarded to the
//! spawned `nv-embed` as `--allow-egress` (its own gate would fail
//! the run otherwise), and the per-batch provenance tuples the child
//! reports land in `run-summary.json` (`egress_batches` +
//! `egress_opt_in`, run-summary contract v1.1.0).
//!
//! Deterministic run-ids (CHIMNEY 10/10 D1): with no `--run-id`,
//! the run-id is derived from the run inputs — canonical corpus
//! path + sorted input file list (the REAL walk rules, via
//! `ingest_etl::ingest_stages::collect_files`) + per-file mtime +
//! size + config hash (chunk params, max-file-bytes, embed mode,
//! model, exclusions, embeddings-file identity, seed). Same inputs
//! → same run-id; an explicit `--run-id` overrides. `--seed`
//! (default 0) is the fixed knob for any future nondeterminism:
//! no RNG exists on the run path today, so the seed currently
//! only binds the run-id/genesis — it exists so a future
//! nondeterministic stage has a deterministic input to take.
//!
//! Wall-clock audit (D1): the ONLY wall-clock inputs left on the
//! run path are EVIDENCE, never identity — manifest `sealed_at`
//! and stage started/finished timestamps (`ingest-etl` manifest +
//! pipeline), the monitor's run-start anchor (freshness ages),
//! and `wall_clock_ms` in run-summary.json (elapsed time). None
//! of them feeds the run-id, the genesis hash, any content id,
//! or any output bytes. Receipts therefore still differ per run
//! by design; data files are byte-identical.
//!
//! Embed binary resolution (when embedding is on): --embed-bin, else
//! NV_EMBED_BIN, else `nv-embed` on PATH, else `nv-embed` next to this
//! binary. The embed step spawns the Rust `nv-embed` binary — no
//! Python anywhere on this path.
//!
//! Pipeline: walk -> normalize -> chunk -> embed -> graph -> validate -> load.
//! Writes <out>/{files,chunks,entities,edges}.jsonl (hash-chained),
//! run-params.json, manifest.json, run-summary.json, drift.json (E9 —
//! the run's schema-drift report, always written, empty when no drift
//! was observed), and the signed run digest (B5): digest.txt +
//! digest.json, printed to stdout at the end. Absorb-mode contract
//! bump proposals (E9) land under <out>/contract-proposals/ as
//! written artifacts, never auto-applied.
//!
//! This library is the single implementation behind both the `ingest`
//! shim binary and the `chimney ingest` subcommand: same [`Args`],
//! same [`run`], so the two invocations cannot drift apart.

use clap::Parser;
use etl_schema::EgressBatch;
use ingest_etl::ingest_stages::{
    resolve_nv_embed_bin, ChunkStage, EmbedStage, GraphStage, LoadStage, NormalizeStage,
    ValidateStage, WalkStage, CHUNK_OVERLAP, CHUNK_SIZE, MAX_FILE_BYTES,
};
use ingest_etl::{Pipeline, RunManifest};
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use thiserror::Error;

/// Errors from the post-pipeline finish step (C9): a sealed manifest
/// that fails verification, or a write/parse failure while emitting
/// the run outputs. Formerly `assert!` / `.expect("write …")` panics.
#[derive(Debug, Error)]
pub enum IngestError {
    #[error("sealed manifest failed verification Fix: re-run the ingest; if the manifest keeps failing verification, the run dir may be corrupt — check the stage receipts under the run dir")]
    ManifestVerify,
    #[error("io error: {0} Fix: check the output directory exists and is writable, then re-run the ingest")]
    Io(String),
    #[error("json error: {0} Fix: check run-params.json under the output directory is valid JSON, then re-run the ingest")]
    Json(String),
    #[error("schema contract violation: {0} Fix: the run's own outputs failed their shipped ODCS contract — this is a code bug, not bad input; check the named field against the contract in etl-schema/contracts and re-run")]
    Contract(String),
}

impl IngestError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            IngestError::ManifestVerify => "re-run the ingest; if the manifest keeps failing verification, the run dir may be corrupt — check the stage receipts under the run dir",
            IngestError::Io(_) => "check the output directory exists and is writable, then re-run the ingest",
            IngestError::Json(_) => "check run-params.json under the output directory is valid JSON, then re-run the ingest",
            IngestError::Contract(_) => "the run's own outputs failed their shipped ODCS contract — this is a code bug, not bad input; check the named field against the contract in etl-schema/contracts and re-run",
        })
    }
}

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

    /// Run id. Default: derived deterministically from the run
    /// inputs (see [`derive_run_id`]) — same inputs → same run-id.
    /// An explicit value overrides.
    #[arg(long)]
    pub run_id: Option<String>,

    /// Seed for any nondeterminism on the run path. No RNG exists
    /// on the run path today, so the seed currently binds only the
    /// run-id and the genesis hash (and is recorded in
    /// run-params.json); it exists so a future nondeterministic
    /// stage has a fixed, recorded knob to take. Default 0.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,

    /// Extra directories to exclude from the walk, comma-separated.
    #[arg(long)]
    pub exclude_dir: Option<String>,

    /// Pre-computed embeddings file to attach instead of embedding.
    #[arg(long)]
    pub embeddings_file: Option<PathBuf>,

    /// Per-run opt-in to send chunk text off-box (CHIMNEY 10/10 D5).
    /// Required when embedding is enabled (unless
    /// CHIMNEY_ALLOW_EGRESS=1 is set); without either, the run fails
    /// closed before the pipeline starts. `--no-embed` and
    /// `--embeddings-file` runs never need it. There is no persistent
    /// allow.
    #[arg(long)]
    pub allow_egress: bool,
}

/// Inputs to the deterministic run-id derivation (CHIMNEY 10/10
/// D1). Every field is either a run input or a config knob that
/// changes the run's outputs; nothing here reads the wall clock.
pub struct RunIdInputs<'a> {
    pub corpus: &'a str,
    pub root: &'a Path,
    pub extra_exclude: &'a [String],
    pub max_file_bytes: u64,
    pub no_embed: bool,
    pub model: &'a str,
    pub embeddings_file: Option<&'a Path>,
    pub seed: u64,
}

/// Derive the default run-id deterministically from the run inputs.
///
/// Formula (v1, pinned by unit tests + the CLI tests in
/// `ingest/tests/deterministic_run_id.rs`):
///
/// ```text
/// run-id = "ingest-{corpus}-{sha256(canonical_lines)[..16]}"
/// ```
///
/// where `canonical_lines` is the NUL-separated concatenation of,
/// in order:
/// 1. `"chimney-run-id/1"` (domain separator / version)
/// 2. the corpus name
/// 3. the canonicalized corpus root (`fs::canonicalize`)
/// 4. one line per walked file, in `collect_files` order
///    (lexicographic byte order on the relative path):
///    `rel_path \0 mtime_secs \0 mtime_nanos \0 size_bytes`
///    — the walk is the REAL one (`WalkStage`'s), including files
///    the run will record as skipped (too large / non-UTF-8): they
///    are run inputs, so they are run identity
/// 5. the config: `CHUNK_SIZE/CHUNK_OVERLAP`, `max_file_bytes`,
///    `no_embed`, `model`, the sorted extra-exclude dir names,
///    the `seed`, and the embeddings file's identity (canonical
///    path + mtime + size, or `<none>`)
///
/// Same inputs → same run-id, across processes, machines (same
/// canonical path), and debug/release builds. An explicit
/// `--run-id` bypasses this entirely.
///
/// Known limitation, stated not hidden: identity is mtime+size,
/// not content hash — a rewrite that preserves both mtime and
/// size (same length, `touch -r` the old mtime) keeps the run-id
/// while changing the bytes. Content addressing still lives where
/// it belongs (content_id/chunk_id are content hashes); the
/// run-id identifies the RUN (inputs as observed), not the bytes.
/// Hashing every file's content here would double the run's read
/// cost for no pipeline benefit — the walk already reads them.
///
/// Errors fail closed (`Err` with the IO cause): a run-id that
/// cannot be derived from its inputs must not silently fall back
/// to a timestamp — that would reintroduce the wall-clock default
/// this function exists to remove.
pub fn derive_run_id(inputs: &RunIdInputs) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    let canonical_root = fs::canonicalize(inputs.root)?;
    let mut files = Vec::new();
    ingest_etl::ingest_stages::collect_files(
        &canonical_root,
        &mut files,
        inputs.extra_exclude,
    )?;
    let mut h = Sha256::new();
    h.update(b"chimney-run-id/1");
    h.update(b"\x00");
    h.update(inputs.corpus.as_bytes());
    h.update(b"\x00");
    h.update(canonical_root.to_string_lossy().as_bytes());
    h.update(b"\x00");
    for f in &files {
        let rel = f.strip_prefix(&canonical_root).unwrap_or(f);
        let meta = fs::metadata(f)?;
        let mtime = meta.modified()?;
        let since_epoch = mtime
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        h.update(rel.to_string_lossy().as_bytes());
        h.update(b"\x00");
        h.update(since_epoch.as_secs().to_string().as_bytes());
        h.update(b"\x00");
        h.update(since_epoch.subsec_nanos().to_string().as_bytes());
        h.update(b"\x00");
        h.update(meta.len().to_string().as_bytes());
        h.update(b"\x00");
    }
    h.update(
        format!(
            "{CHUNK_SIZE}/{CHUNK_OVERLAP}/{}/{}",
            inputs.max_file_bytes,
            if inputs.no_embed { "no-embed" } else { "embed" }
        )
        .as_bytes(),
    );
    h.update(b"\x00");
    h.update(inputs.model.as_bytes());
    h.update(b"\x00");
    let mut exclude_sorted: Vec<&str> =
        inputs.extra_exclude.iter().map(|s| s.as_str()).collect();
    exclude_sorted.sort_unstable();
    h.update(exclude_sorted.join(",").as_bytes());
    h.update(b"\x00");
    h.update(inputs.seed.to_string().as_bytes());
    h.update(b"\x00");
    match inputs.embeddings_file {
        Some(p) => {
            let canon = fs::canonicalize(p)?;
            let meta = fs::metadata(&canon)?;
            let mtime = meta.modified()?;
            let since_epoch = mtime
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            h.update(canon.to_string_lossy().as_bytes());
            h.update(b"\x00");
            h.update(since_epoch.as_secs().to_string().as_bytes());
            h.update(b"\x00");
            h.update(since_epoch.subsec_nanos().to_string().as_bytes());
            h.update(b"\x00");
            h.update(meta.len().to_string().as_bytes());
        }
        None => h.update(b"<none>"),
    }
    let digest = format!("{:x}", h.finalize());
    Ok(format!("ingest-{}-{}", inputs.corpus, &digest[..16]))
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
        seed,
        exclude_dir,
        embeddings_file,
        allow_egress,
    } = args;
    // The egress gate (D5) is the FIRST check: an embed-enabled run
    // sends chunk text to NVIDIA, so it needs a per-run opt-in —
    // `--allow-egress` or `CHIMNEY_ALLOW_EGRESS=1` — before the
    // pipeline starts, before any file is touched. `--no-embed` runs
    // and `--embeddings-file` runs send nothing off-box and never
    // need the gate. The destination host is pinned to nv-embed's
    // `BASE` (same rule as `chimney plan`'s endpoint table).
    let needs_egress = !no_embed && embeddings_file.is_none();
    let egress_opt_in = etl_schema::egress::egress_opt_in_source(allow_egress);
    if needs_egress && egress_opt_in.is_none() {
        eprintln!(
            "{}",
            etl_schema::egress::egress_denied_message(
                "ingest",
                "nvidia",
                "integrate.api.nvidia.com"
            )
        );
        return ExitCode::from(2);
    }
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
    // The root check comes BEFORE run-id derivation: the default
    // run-id is derived from the walked corpus (D1), so a missing
    // root is a usage error here, not a derivation failure.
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

    // Default run-id: derived deterministically from the run
    // inputs (D1) — same inputs → same run-id. Explicit --run-id
    // overrides. A derivation failure is a usage error (exit 2),
    // never a silent timestamp fallback.
    let run_id = match run_id_arg {
        Some(id) => id,
        None => match derive_run_id(&RunIdInputs {
            corpus: &corpus,
            root: &root,
            extra_exclude: &extra_exclude,
            max_file_bytes,
            no_embed,
            model: &model,
            embeddings_file: embeddings_file.as_deref(),
            seed,
        }) {
            Ok(id) => id,
            Err(e) => {
                eprintln!(
                    "cannot derive run-id from corpus {}: {e} Fix: check the corpus directory is readable, or pass an explicit --run-id",
                    etl_scrub::scrub(&root.display().to_string())
                );
                return ExitCode::from(2);
            }
        },
    };

    let t0 = Instant::now();

    // OpenLineage events (D3): START now, COMPLETE in finish(), FAIL
    // on either error path below. The emitter never fails the run: a
    // START write failure warns and continues; a FAIL write is
    // best-effort and never masks the original error. The START
    // carries no contracts or monitors — the stages have not run yet,
    // so neither exists; COMPLETE carries both from the sealed
    // manifest.
    let lineage_started_unix = chrono::Utc::now().timestamp();
    let lineage = etl_lineage::LineageEmitter::new(&out);
    let lineage_ctx = etl_lineage::RunContext::new(
        "ingest",
        &run_id,
        None,
        etl_schema::RunVersion::current(),
    );
    let lineage_inputs = vec![etl_lineage::Dataset::file(&root)];
    let lineage_outputs = ingest_output_datasets(&out);
    if let Err(e) = lineage.emit(&etl_lineage::RunEvent::new(
        etl_lineage::EventType::Start,
        &lineage_ctx,
        etl_lineage::EventSpec {
            event_time_unix: lineage_started_unix,
            nominal_start_unix: lineage_started_unix,
            inputs: lineage_inputs.clone(),
            outputs: lineage_outputs.clone(),
            ..Default::default()
        },
    )) {
        eprintln!("warning: could not write lineage START event: {e}");
    }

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
    // D5: the per-batch egress tuples the embed stage collects from
    // the child nv-embed's model.json, read after the pipeline and
    // recorded in run-summary.json.
    let egress_sink = Arc::new(Mutex::new(Vec::new()));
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
            // The driver's gate decision, forwarded to the child as
            // --allow-egress (D5). False on --no-embed /
            // --embeddings-file runs — but the child is never spawned
            // there anyway.
            allow_egress: egress_opt_in.is_some(),
            egress_sink: Some(Arc::clone(&egress_sink)),
        })
        .add(ValidateStage {
            embed_enabled: !no_embed,
        })
        .add(LoadStage {
            out_dir: out.clone(),
        });

    // Genesis: hash of (corpus, root canonical-ish, params, seed) —
    // deterministic lineage anchor for the first stage. The seed
    // binds here (D1) so a future seeded stage's lineage differs
    // per seed even when every other input is identical.
    let genesis = {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(corpus.as_bytes());
        h.update(b"\x00");
        h.update(root.to_string_lossy().as_bytes());
        h.update(b"\x00");
        h.update(format!("{CHUNK_SIZE}/{CHUNK_OVERLAP}/{max_file_bytes}").as_bytes());
        h.update(b"\x00");
        h.update(seed.to_string().as_bytes());
        format!("{:x}", h.finalize())
    };

    // Schema-drift sink (E9): drain any stale drift from a previous
    // run in this process (the binary runs one pipeline per process,
    // but a library caller may run several) so this run's drift.json
    // holds only this run's drift. The quarantine sink needs no
    // equivalent: LoadStage drains it every run.
    let _ = ingest_etl::drift::drain_drift();

    let manifest: RunManifest = match pipeline.run(&genesis) {
        Ok(m) => m,
        Err(e) => {
            // FAIL event first, best-effort — the FAIL event is the
            // most important one, but a failed write must never mask
            // the pipeline error. No manifest id, contracts, or
            // monitors: a failed run seals nothing.
            let failed_unix = chrono::Utc::now().timestamp();
            lineage.emit_best_effort(&etl_lineage::RunEvent::new(
                etl_lineage::EventType::Fail,
                &lineage_ctx,
                etl_lineage::EventSpec {
                    event_time_unix: failed_unix,
                    nominal_start_unix: lineage_started_unix,
                    nominal_end_unix: Some(failed_unix),
                    inputs: lineage_inputs.clone(),
                    outputs: lineage_outputs.clone(),
                    error_message: Some(&e.to_string()),
                    ..Default::default()
                },
            ));
            eprintln!(
                "PIPELINE FAILED (fail-closed, no manifest sealed): {}",
                etl_scrub::scrub(&e.to_string())
            );
            return ExitCode::from(1);
        }
    };
    // D5: the per-batch egress tuples the embed stage collected (empty
    // when embedding was off or the resume path ran). A poisoned lock
    // means a stage panicked while holding it — the pipeline would
    // have failed already, so this is unreachable in practice; an
    // empty receipt is the honest fallback, never a panic.
    let egress_batches = egress_sink
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    // Post-pipeline outputs (manifest.json, run-params patch,
    // run-summary.json, signed digest, stdout): every failure here is
    // a typed IngestError (C9), never a panic, and exits 1.
    match finish(
        &run_id,
        &corpus,
        &root,
        &out,
        &manifest,
        &extra_exclude,
        no_embed,
        &model,
        seed,
        &egress_batches,
        egress_opt_in,
        t0,
        &lineage,
        lineage_started_unix,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            // FAIL event, best-effort: the pipeline sealed a manifest
            // but finishing failed, so which sealed artifacts landed
            // is unknown — the event claims only the failure (plus the
            // code version, which is a property of the binary, not of
            // the run's outputs).
            let failed_unix = chrono::Utc::now().timestamp();
            let fail_ctx = etl_lineage::RunContext::new(
                "ingest",
                &run_id,
                None,
                manifest.run_version.clone(),
            );
            lineage.emit_best_effort(&etl_lineage::RunEvent::new(
                etl_lineage::EventType::Fail,
                &fail_ctx,
                etl_lineage::EventSpec {
                    event_time_unix: failed_unix,
                    nominal_start_unix: lineage_started_unix,
                    nominal_end_unix: Some(failed_unix),
                    inputs: lineage_inputs,
                    outputs: lineage_outputs,
                    error_message: Some(&e.to_string()),
                    ..Default::default()
                },
            ));
            eprintln!("error: {}", etl_scrub::scrub(&e.to_string()));
            ExitCode::from(1)
        }
    }
}

/// The ingest run's output datasets, each with its governing
/// contract facet. Parse-or-empty, same precedent as the stages'
/// `contracts()`: a broken shipped contract fails the run closed in
/// the stages, so a sealed run never sees a missing facet here — but
/// START precedes the stages, so a missing contract degrades to no
/// facet rather than failing the run. `digest.txt` has no dataset:
/// it is the text twin of `digest.json`, which carries the digest
/// contract.
fn ingest_output_datasets(out: &Path) -> Vec<etl_lineage::Dataset> {
    let version = etl_schema::RunVersion::current();
    let specs: [(
        &str,
        fn() -> Result<etl_schema::Contract, etl_schema::ContractError>,
    ); 9] = [
        ("files.jsonl", etl_schema::file_contract),
        ("chunks.jsonl", etl_schema::chunk_contract),
        ("entities.jsonl", etl_schema::entity_contract),
        ("edges.jsonl", etl_schema::edge_contract),
        ("quarantine.jsonl", etl_schema::quarantine_contract),
        ("run-params.json", etl_schema::run_params_contract),
        ("run-summary.json", etl_schema::run_summary_contract),
        ("manifest.json", etl_schema::manifest_contract),
        ("digest.json", etl_schema::digest_contract),
    ];
    specs
        .iter()
        .map(|(name, load)| {
            let ds = etl_lineage::Dataset::file(&out.join(name));
            match load() {
                Ok(c) => ds.with_contract(&c.reference(), &version),
                Err(_) => ds,
            }
        })
        .collect()
}

/// Post-pipeline outputs: verify the sealed manifest, write
/// manifest.json, patch run-params.json with the corpus exclusions,
/// write run-summary.json, seal and write the run digest, emit the
/// OpenLineage COMPLETE event (D3), and print the summary + digest
/// to stdout. Every failure is a typed [`IngestError`] (C9) — the
/// old code `assert!`ed the manifest and `.expect("write …")`ed
/// every write. The COMPLETE event is the last output, after the
/// digest: it references the sealed manifest id. A lineage write
/// failure warns and continues — the manifest and digest are already
/// sealed, and a lineage failure must not fail a sealed run.
#[allow(clippy::too_many_arguments)]
fn finish(
    run_id: &str,
    corpus: &str,
    root: &Path,
    out: &Path,
    manifest: &RunManifest,
    extra_exclude: &[String],
    no_embed: bool,
    model: &str,
    seed: u64,
    egress_batches: &[EgressBatch],
    egress_opt_in: Option<&str>,
    t0: Instant,
    lineage: &etl_lineage::LineageEmitter,
    lineage_started_unix: i64,
) -> Result<(), IngestError> {
    if !manifest.verify() {
        return Err(IngestError::ManifestVerify);
    }

    // Schema-contract gates (CHIMNEY 10/10 D2): the manifest and the
    // run summary validate against their shipped ODCS contracts
    // BEFORE anything is written — a drifted struct fails the run
    // here, never a bad file on disk. Validated pre-scrub: scrubbing
    // only replaces secret-looking substrings with [REDACTED], which
    // keeps every JSON type intact. run-params is NOT re-validated
    // here — LoadStage gated it at write time, and finish() only
    // appends two known-typed optionals.
    let manifest_contract = etl_schema::manifest_contract().map_err(|e| {
        IngestError::Contract(format!("shipped manifest contract unusable: {e}"))
    })?;
    let manifest_value = serde_json::to_value(manifest)
        .map_err(|e| IngestError::Json(format!("serialize manifest.json: {e}")))?;
    if let Err(v) = manifest_contract.validate(&manifest_value) {
        return Err(IngestError::Contract(format!(
            "manifest violates {} v{}: {}",
            manifest_contract.name, manifest_contract.version, v
        )));
    }
    let summary_contract = etl_schema::run_summary_contract().map_err(|e| {
        IngestError::Contract(format!("shipped run-summary contract unusable: {e}"))
    })?;

    // manifest.json + run-summary.json — both scrubbed at write time
    // (CHIMNEY 10/10 C1): run ids, corpus names, and paths are
    // operator-supplied strings and can carry a secret.
    let manifest_json = serde_json::to_string_pretty(manifest)
        .map_err(|e| IngestError::Json(format!("serialize manifest.json: {e}")))?;
    fs::write(
        out.join("manifest.json"),
        etl_scrub::scrub(&manifest_json).into_owned(),
    )
    .map_err(|e| IngestError::Io(format!("write manifest.json: {e}")))?;

    let count = |kind: &str| -> usize {
        manifest
            .receipts
            .iter()
            .find(|r| r.stage_id == "load")
            .map(|_| count_kind(out, kind))
            .unwrap_or(0)
    };

    // Record corpus-specific exclusions in run-params.json (LoadStage wrote it;
    // patch it here where the CLI arg is in scope).
    {
        let rp = out.join("run-params.json");
        let rp_text = fs::read_to_string(&rp)
            .map_err(|e| IngestError::Io(format!("read run-params.json: {e}")))?;
        let mut v: serde_json::Value = serde_json::from_str(&rp_text)
            .map_err(|e| IngestError::Json(format!("parse run-params.json: {e}")))?;
        v["extra_exclude_dirs"] = json!(extra_exclude);
        v["extra_exclude_reason"] = json!(
            "corpus-specific vendored/third-party dirs excluded from walk; \
             diogenes 01_REPOS = llama.cpp + claudecode + needle clones (not Zackary's work)"
        );
        // D1: the seed and the run-id derivation are determinism
        // parameters, so they are recorded with the rest. The
        // run-id itself is already in run-summary.json / the
        // manifest / the digest; what run-params adds is HOW it
        // was chosen.
        v["seed"] = json!(seed);
        v["run_id_derivation"] = json!(
            "default: ingest-{corpus}-{sha256(canonical corpus path + sorted input file list + mtimes + sizes + config hash)[..16]} (chimney-run-id/1); explicit --run-id overrides; see ingest::derive_run_id"
        );
        let v_json = serde_json::to_string_pretty(&v)
            .map_err(|e| IngestError::Json(format!("serialize run-params.json: {e}")))?;
        fs::write(&rp, etl_scrub::scrub(&v_json).into_owned())
            .map_err(|e| IngestError::Io(format!("write run-params.json: {e}")))?;
    }

    let summary = json!({
        "run_id": run_id,
        "corpus": corpus,
        "root": root.to_string_lossy(),
        "out": out.to_string_lossy(),
        "extra_exclude_dirs": extra_exclude,
        "manifest_id": &manifest.manifest_id,
        "manifest_valid": manifest.verify(),
        "embed_enabled": !no_embed,
        "embed_model_requested": model,
        // D5: how this run opted into egress ("flag" / "env" / null
        // when nothing was sent), and one provenance tuple per batch
        // of chunk text sent to the provider (run-summary v1.1.0).
        "egress_opt_in": egress_opt_in,
        "egress_batches": egress_batches,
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
    if let Err(v) = summary_contract.validate(&summary) {
        return Err(IngestError::Contract(format!(
            "run-summary violates {} v{}: {}",
            summary_contract.name, summary_contract.version, v
        )));
    }
    let summary_json = serde_json::to_string_pretty(&summary)
        .map_err(|e| IngestError::Json(format!("serialize run-summary.json: {e}")))?;
    fs::write(
        out.join("run-summary.json"),
        etl_scrub::scrub(&summary_json).into_owned(),
    )
    .map_err(|e| IngestError::Io(format!("write run-summary.json: {e}")))?;

    // Signed run digest (B5): digest.txt + digest.json next to
    // run-summary.json. Inputs are scrubbed BEFORE sealing (C1) — the
    // seal covers the values as given, so the sealed files are written
    // verbatim, never scrubbed after the fact.
    let digest = build_run_digest(run_id, manifest, out, &count);
    etl_digest::write_digest(out, &digest)
        .map_err(|e| IngestError::Io(format!("write digest.txt/digest.json: {e}")))?;

    // Schema-drift report (E9): drain the thread-local drift sink the
    // stages fed, write drift.json (ALWAYS — an empty report proves
    // the gate ran, same rationale as quarantine.jsonl), and write
    // absorb-mode bump proposals (written artifacts, never
    // auto-applied — `from_report` returns None unless the report's
    // mode is Absorb). Written AFTER the digest: the digest counts
    // landed datasets only, so drift.json is not a digest input and
    // cannot disturb the seal. A failed drift.json write fails the
    // run (it is a run output, as run-summary.json is); a failed
    // proposal write warns and continues — the drift is already
    // recorded in drift.json, and the proposal can be regenerated
    // from it.
    let drift = ingest_etl::drift::drain_drift();
    let drift_json = serde_json::to_string_pretty(&drift)
        .map_err(|e| IngestError::Json(format!("serialize drift.json: {e}")))?;
    fs::write(out.join("drift.json"), etl_scrub::scrub(&drift_json).into_owned())
        .map_err(|e| IngestError::Io(format!("write drift.json: {e}")))?;
    for report in drift.contracts.values() {
        if let Some(proposal) =
            etl_schema::ContractBumpProposal::from_report(report, run_id)
        {
            let dir = out.join("contract-proposals");
            let path = dir.join(proposal.file_name());
            let write = (|| -> Result<(), IngestError> {
                std::fs::create_dir_all(&dir).map_err(|e| {
                    IngestError::Io(format!("mkdir contract-proposals: {e}"))
                })?;
                let json = serde_json::to_string_pretty(&proposal).map_err(|e| {
                    IngestError::Json(format!("serialize proposal: {e}"))
                })?;
                fs::write(&path, etl_scrub::scrub(&json).into_owned())
                    .map_err(|e| IngestError::Io(format!("write proposal: {e}")))?;
                Ok(())
            })();
            if let Err(e) = write {
                eprintln!(
                    "warning: could not write drift proposal {}: {e}",
                    path.display()
                );
            }
        }
    }

    // OpenLineage COMPLETE (D3): the last output, after the digest.
    // Contracts + monitors come from the sealed manifest (real data);
    // the run version is the sealed receipt's version.
    let completed_unix = chrono::Utc::now().timestamp();
    let complete_ctx = etl_lineage::RunContext::new(
        "ingest",
        run_id,
        None,
        manifest.run_version.clone(),
    );
    if let Err(e) = lineage.emit(&etl_lineage::RunEvent::new(
        etl_lineage::EventType::Complete,
        &complete_ctx,
        etl_lineage::EventSpec {
            event_time_unix: completed_unix,
            nominal_start_unix: lineage_started_unix,
            nominal_end_unix: Some(completed_unix),
            inputs: vec![etl_lineage::Dataset::file(root)],
            outputs: ingest_output_datasets(out),
            manifest_id: Some(&manifest.manifest_id),
            contracts: &manifest.contracts,
            monitors: manifest.monitors.as_ref(),
            error_message: None,
        },
    )) {
        eprintln!("warning: could not write lineage COMPLETE event: {e}");
    }

    println!("{}", etl_scrub::scrub(&summary_json));
    print!("{}", digest.to_text());
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ingest_c9_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sealed_manifest() -> RunManifest {
        // An empty-receipts sealed manifest verifies true.
        RunManifest::seal("run", vec![])
    }

    #[test]
    fn finish_writes_all_outputs_on_success() {
        let dir = unique_temp_dir("ok");
        std::fs::write(dir.join("run-params.json"), "{}").unwrap();
        let manifest = sealed_manifest();
        let lineage = etl_lineage::LineageEmitter::new(&dir);
        let out = finish(
            "run",
            "corpus",
            Path::new("/root"),
            &dir,
            &manifest,
            &["vendor".to_string()],
            true,
            "auto",
            0,
            &[],
            None,
            Instant::now(),
            &lineage,
            1_763_000_000,
        );
        assert!(out.is_ok(), "{out:?}");
        assert!(dir.join("manifest.json").is_file());
        assert!(dir.join("run-summary.json").is_file());
        assert!(dir.join("digest.json").is_file());
        assert!(dir.join("digest.txt").is_file());
        // E9: drift.json is ALWAYS written — an empty report proves
        // the gate ran. (This direct finish() call ran no stages, so
        // the sink is empty and the report has no contracts.)
        let drift: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("drift.json")).unwrap())
                .unwrap();
        assert_eq!(drift["contracts"], json!({}));
        // D3: finish() emits the COMPLETE event (START is run()'s
        // job, so this direct call yields exactly one event).
        let events = etl_lineage::read_events(&dir.join("openlineage.jsonl"))
            .expect("lineage file written");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["eventType"], "COMPLETE");
        assert_eq!(events[0]["job"]["name"], "ingest");
        assert_eq!(
            events[0]["runFacets"]["lucidota_run"]["manifest_id"],
            manifest.manifest_id
        );
        assert!(
            etl_lineage::validate_event_json(&events[0]).is_ok(),
            "COMPLETE event must validate: {}",
            events[0]
        );
        let rp: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("run-params.json")).unwrap())
                .unwrap();
        assert_eq!(rp["extra_exclude_dirs"], json!(["vendor"]));
        // D1: seed + run-id derivation are recorded run-params.
        assert_eq!(rp["seed"], 0);
        assert!(
            rp["run_id_derivation"].as_str().unwrap_or("").contains("chimney-run-id/1"),
            "run-params must record the run-id derivation: {rp}"
        );
        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("run-summary.json")).unwrap())
                .unwrap();
        assert_eq!(summary["manifest_valid"], true);
        assert_eq!(summary["run_id"], "run");
        // D5: a --no-embed run sends nothing — null opt-in, no batches.
        assert!(summary["egress_opt_in"].is_null(), "{summary}");
        assert_eq!(summary["egress_batches"], json!([]), "{summary}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finish_records_egress_batches_in_run_summary() {
        // D5: an embed-enabled run's per-batch tuples land in
        // run-summary.json — and finish()'s own contract gate
        // (run-summary v1.1.0) accepts them, or this errors.
        let dir = unique_temp_dir("egress");
        std::fs::write(dir.join("run-params.json"), "{}").unwrap();
        let manifest = sealed_manifest();
        let batches = vec![etl_schema::EgressBatch {
            batch_index: 0,
            chunks: 2,
            provenance: etl_schema::BatchProvenance::for_batch(
                "nvidia",
                "nvidia/nemotron-3.5-embed-1b",
                "passage",
                &["hello".to_string(), "world".to_string()],
            ),
        }];
        let lineage = etl_lineage::LineageEmitter::new(&dir);
        let out = finish(
            "run",
            "corpus",
            Path::new("/root"),
            &dir,
            &manifest,
            &[],
            false,
            "auto",
            0,
            &batches,
            Some("flag"),
            Instant::now(),
            &lineage,
            1_763_000_000,
        );
        assert!(out.is_ok(), "{out:?}");
        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("run-summary.json")).unwrap())
                .unwrap();
        assert_eq!(summary["egress_opt_in"], "flag");
        assert_eq!(summary["embed_enabled"], true);
        let eb = summary["egress_batches"].as_array().unwrap();
        assert_eq!(eb.len(), 1);
        assert_eq!(eb[0]["batch_index"], 0);
        assert_eq!(eb[0]["chunks"], 2);
        assert_eq!(eb[0]["provenance"]["provider"], "nvidia");
        assert_eq!(eb[0]["provenance"]["model"], "nvidia/nemotron-3.5-embed-1b");
        assert_eq!(eb[0]["provenance"]["config"], "nemotron-3.5-embed-1b/passage/float32");
        assert_eq!(
            eb[0]["provenance"]["content_hash"],
            etl_schema::egress::batch_content_hash(&["hello", "world"])
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finish_writes_drift_json_and_absorb_proposals() {
        // E9: a run whose drift sink holds an absorb-mode report gets
        // drift.json AND a written bump proposal under
        // contract-proposals/ — and the shipped contract is untouched
        // (a proposal is a written artifact, never an auto-bump).
        let dir = unique_temp_dir("drift");
        std::fs::write(dir.join("run-params.json"), "{}").unwrap();
        let manifest = sealed_manifest();
        let _ = ingest_etl::drift::drain_drift();
        let mut report = etl_schema::DriftReport::new(
            "embedding",
            "1.1.0",
            etl_schema::DriftMode::Absorb,
        );
        report.records_checked = 2;
        report.records_with_drift = 2;
        report.entries.push(etl_schema::DriftEntry {
            field: "provider_note".to_string(),
            kind: etl_schema::DriftKind::Added,
            expected: None,
            found: Some("string".to_string()),
            count: 2,
        });
        ingest_etl::drift::record_drift(report);
        let lineage = etl_lineage::LineageEmitter::new(&dir);
        let out = finish(
            "run",
            "corpus",
            Path::new("/root"),
            &dir,
            &manifest,
            &[],
            true,
            "auto",
            0,
            &[],
            None,
            Instant::now(),
            &lineage,
            1_763_000_000,
        );
        assert!(out.is_ok(), "{out:?}");
        let drift: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("drift.json")).unwrap())
                .unwrap();
        assert_eq!(drift["contracts"]["embedding"]["mode"], "absorb");
        assert_eq!(drift["contracts"]["embedding"]["records_checked"], 2);
        assert_eq!(
            drift["contracts"]["embedding"]["entries"][0]["field"],
            "provider_note"
        );
        assert_eq!(
            drift["contracts"]["embedding"]["entries"][0]["kind"],
            "added"
        );
        // The proposal: added-only drift is a minor bump, 1.1.0 -> 1.2.0.
        let proposals: Vec<PathBuf> = std::fs::read_dir(dir.join("contract-proposals"))
            .expect("contract-proposals dir written")
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(proposals.len(), 1, "one proposal: {proposals:?}");
        assert_eq!(
            proposals[0].file_name().unwrap().to_str().unwrap(),
            "embedding-1.1.0-to-1.2.0.proposal.json"
        );
        let proposal: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&proposals[0]).unwrap()).unwrap();
        assert_eq!(proposal["contract"], "embedding");
        assert_eq!(proposal["from_version"], "1.1.0");
        assert_eq!(proposal["proposed_version"], "1.2.0");
        assert_eq!(proposal["bump"], "minor");
        assert_eq!(proposal["generated_by_run"], "run");
        assert_eq!(proposal["added_fields"][0]["path"], "provider_note");
        assert_eq!(proposal["added_fields"][0]["logical_type"], "string");
        assert!(
            proposal["note"].as_str().unwrap_or("").contains("PROPOSAL ONLY"),
            "every proposal carries the caveat: {proposal}"
        );
        // The shipped contract is untouched: still v1.1.0, no
        // provider_note anywhere in the YAML.
        let yaml = std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../etl-schema/contracts/embedding-v1.yaml"),
        )
        .unwrap();
        assert!(yaml.contains("version: 1.1.0"), "{yaml}");
        assert!(!yaml.contains("provider_note"), "{yaml}");
        // finish() drained the sink — a second run in this process
        // starts clean.
        assert!(ingest_etl::drift::drift_snapshot().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finish_rejects_a_corrupt_manifest_as_a_typed_error_not_a_panic() {
        // C9: the old code assert!(manifest.verify()).
        let dir = unique_temp_dir("badmanifest");
        std::fs::write(dir.join("run-params.json"), "{}").unwrap();
        let mut manifest = sealed_manifest();
        manifest.manifest_id = "deadbeef".to_string();
        assert!(!manifest.verify());
        let lineage = etl_lineage::LineageEmitter::new(&dir);
        let e = finish(
            "run",
            "corpus",
            Path::new("/root"),
            &dir,
            &manifest,
            &[],
            true,
            "auto",
            0,
            &[],
            None,
            Instant::now(),
            &lineage,
            1_763_000_000,
        )
        .unwrap_err();
        assert!(matches!(e, IngestError::ManifestVerify), "{e:?}");
        assert!(e.to_string().contains("Fix: "), "{e}");
        assert!(!dir.join("manifest.json").exists(), "no outputs on failure");
        // D3: no COMPLETE on a failed finish (run() emits the FAIL).
        assert!(!dir.join("openlineage.jsonl").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finish_io_failure_is_a_typed_error_not_a_panic() {
        // C9: the old code .expect("write manifest.json").
        let dir = unique_temp_dir("iofail");
        let blocker = dir.join("not-a-dir");
        std::fs::write(&blocker, b"x").unwrap();
        let manifest = sealed_manifest();
        let lineage = etl_lineage::LineageEmitter::new(&blocker);
        let e = finish(
            "run",
            "corpus",
            Path::new("/root"),
            &blocker,
            &manifest,
            &[],
            true,
            "auto",
            0,
            &[],
            None,
            Instant::now(),
            &lineage,
            1_763_000_000,
        )
        .unwrap_err();
        assert!(matches!(e, IngestError::Io(_)), "{e:?}");
        assert!(e.to_string().contains("write manifest.json"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finish_bad_run_params_json_is_a_typed_error_not_a_panic() {
        // C9: the old code unwrapped both the read and the parse.
        let dir = unique_temp_dir("badjson");
        std::fs::write(dir.join("run-params.json"), "{not json").unwrap();
        let manifest = sealed_manifest();
        let lineage = etl_lineage::LineageEmitter::new(&dir);
        let e = finish(
            "run",
            "corpus",
            Path::new("/root"),
            &dir,
            &manifest,
            &[],
            true,
            "auto",
            0,
            &[],
            None,
            Instant::now(),
            &lineage,
            1_763_000_000,
        )
        .unwrap_err();
        assert!(matches!(e, IngestError::Json(_)), "{e:?}");
        assert!(e.to_string().contains("parse run-params.json"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -- D1: deterministic run-id derivation ----------------------

    fn corpus_dir(tag: &str, files: &[(&str, &str)]) -> PathBuf {
        let dir = unique_temp_dir(tag);
        for (name, body) in files {
            let p = dir.join(name);
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(&p, body).unwrap();
        }
        dir
    }

    fn inputs_for<'a>(
        corpus: &'a str,
        root: &'a Path,
        seed: u64,
    ) -> RunIdInputs<'a> {
        RunIdInputs {
            corpus,
            root,
            extra_exclude: &[],
            max_file_bytes: MAX_FILE_BYTES,
            no_embed: true,
            model: "auto",
            embeddings_file: None,
            seed,
        }
    }

    #[test]
    fn derive_run_id_is_stable_for_the_same_corpus() {
        let dir = corpus_dir(
            "runid-same",
            &[("a.md", "# A\n\nAlpha.\n"), ("sub/b.md", "# B\n\nBeta.\n")],
        );
        let id1 = derive_run_id(&inputs_for("c", &dir, 0)).unwrap();
        let id2 = derive_run_id(&inputs_for("c", &dir, 0)).unwrap();
        assert_eq!(id1, id2, "same inputs must derive the same run-id");
        assert!(id1.starts_with("ingest-c-"), "{id1}");
        let suffix = id1.strip_prefix("ingest-c-").unwrap();
        assert_eq!(suffix.len(), 16, "{id1}");
        assert!(suffix.chars().all(|c| c.is_ascii_hexdigit()), "{id1}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn derive_run_id_changes_when_the_corpus_changes() {
        let dir_a =
            corpus_dir("runid-diff-a", &[("a.md", "# A\n\nAlpha.\n")]);
        let dir_b =
            corpus_dir("runid-diff-b", &[("a.md", "# A\n\nAlpha, but longer.\n")]);
        let id_a = derive_run_id(&inputs_for("c", &dir_a, 0)).unwrap();
        let id_b = derive_run_id(&inputs_for("c", &dir_b, 0)).unwrap();
        assert_ne!(id_a, id_b, "different file sizes must change the run-id");
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }

    #[test]
    fn derive_run_id_changes_with_seed_model_and_exclusions() {
        let dir = corpus_dir("runid-knobs", &[("a.md", "# A\n\nAlpha.\n")]);
        let base = derive_run_id(&inputs_for("c", &dir, 0)).unwrap();
        let seeded = derive_run_id(&inputs_for("c", &dir, 7)).unwrap();
        assert_ne!(base, seeded, "seed must change the run-id");
        let mut other_model = inputs_for("c", &dir, 0);
        other_model.model = "nvidia/nemotron-3-embed-1b";
        assert_ne!(
            base,
            derive_run_id(&other_model).unwrap(),
            "model must change the run-id"
        );
        let vendor = vec!["vendor".to_string()];
        let mut excluded = inputs_for("c", &dir, 0);
        excluded.extra_exclude = &vendor;
        assert_ne!(
            base,
            derive_run_id(&excluded).unwrap(),
            "exclusions must change the run-id"
        );
        let mut embedded = inputs_for("c", &dir, 0);
        embedded.no_embed = false;
        assert_ne!(
            base,
            derive_run_id(&embedded).unwrap(),
            "embed mode must change the run-id"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn derive_run_id_fails_closed_on_a_missing_root() {
        let missing = std::env::temp_dir().join(format!(
            "ingest_c9_runid-missing_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&missing);
        let err = derive_run_id(&inputs_for("c", &missing, 0)).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound, "{err}");
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_ingest_errors() -> Vec<IngestError> {
        vec![
            IngestError::ManifestVerify,
            IngestError::Io("io boom".to_string()),
            IngestError::Json("json boom".to_string()),
        ]
    }

    #[test]
    fn ingest_error_suggestion_present() {
        for e in all_ingest_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn ingest_error_display_has_fix() {
        for e in all_ingest_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
