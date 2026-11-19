//! The pipeline driver: custody → parse → extract → embed → stage →
//! guard, with a sealed pipeline receipt.
//!
//! Cross-stage concerns owned here (see lib.rs): the idempotency
//! filter (G1.3), guard evidence assembly, crash injection (G1.4),
//! and organelle registration (register-if-absent).
//!
//! The driver never touches the canonical DB: the stage's `StageDb`
//! refuses it (fail-closed guard, tested in etl-stage), and the
//! driver only ever opens `config.db_path` (the caller's working-DB
//! copy) plus the guard's live-DB copy under the run dir.

use crate::receipt::{PipelineReceipt, StageReceipt};
use etl_custody::{run_custody, CustodyConfig, CustodyError, CustodyRun};
use etl_embed::{run_embed, EmbedConfig, EmbedError, EmbedProvider, EmbedRun};
use etl_extract::{run_extract, ExtractConfig, ExtractError, ExtractRun};
use etl_guard::{
    mappers::{live_db_path, Receipt, ReconciliationCounts},
    run_guard, GuardConfig, GuardError, GuardRun,
};
use etl_monitor::{Monitor, MonitorReport};
use etl_parse::{run_parse, ParseConfig, ParseError, ParseRun};
use etl_stage::{
    db::{stored_source_hashes, StageDb},
    run_stage, StageConfig, StageError, StageItem, StageRun,
};
use organelle_contracts::{Batch, Chunk, Stage as ContractStage};
use organelle_host::{CallContext, Host};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use thiserror::Error;

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Hard errors: abort the run. Per-item faults are quarantines /
/// failures inside the stage runs, not errors here.
#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("custody failed: {0}")]
    Custody(#[from] CustodyError),
    #[error("parse failed: {0}")]
    Parse(#[from] ParseError),
    #[error("extract failed: {0}")]
    Extract(#[from] ExtractError),
    #[error("embed failed: {0}")]
    Embed(#[from] EmbedError),
    #[error("stage failed: {0}")]
    Stage(#[from] StageError),
    #[error("guard failed: {0}")]
    Guard(#[from] GuardError),
    #[error("db failed: {0}")]
    Db(#[from] etl_stage::DbError),
    #[error("host call failed ({op}): {detail}")]
    HostCall { op: &'static str, detail: String },
    #[error("io error: {0}")]
    Io(String),
    #[error("injected crash after stage {0} (G1.4 hook)")]
    InjectedCrash(String),
    #[error("pipeline accounting mismatch: {0}")]
    AccountingMismatch(String),
}

/// Configuration for one pipeline run. All paths absolute; the run
/// timestamp is caller-supplied (deterministic replay — the driver
/// never reads the wall clock, except through `sc.sign`'s
/// `created_at`, which is checkpoint metadata, not pipeline state).
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// Run directory. CWD MUST equal this (custody + guard relative
    /// paths). Created by `organelle_core_adapter::build_host`.
    pub run_dir: PathBuf,
    /// u1 scan root (absolute).
    pub source_root: PathBuf,
    /// u1 extension filter. EMPTY MEANS ZERO SOURCES (u1 semantics).
    pub include_extensions: Vec<String>,
    pub exclude_dirs: Vec<String>,
    pub max_depth: usize,
    /// Run timestamp (unix seconds), used as `discovered_at` and
    /// `sealed_at` across all stages.
    pub discovered_at: i64,
    pub run_id: String,
    /// The working DB copy (guarded: the canonical DB is refused by
    /// StageDb). Created with the stage schema when missing.
    pub db_path: PathBuf,
    /// Model + config recorded on embedding rows.
    pub model: String,
    pub model_config: String,
    /// ISO timestamp recorded as `created_at` on rows.
    pub created_at: String,
    /// Chunks per provider call.
    pub embed_batch_size: usize,
    /// Stage-level retry budget for retryable provider failures.
    pub embed_max_attempts: u32,
    /// WO-120 backoff base / cap in milliseconds.
    pub base_backoff_ms: u64,
    pub max_backoff_ms: u64,
    /// Resource limit (WO-122): max items per staging run.
    pub max_items: usize,
    /// G1.4 crash injection: abort after this stage completes
    /// ("custody" | "parse" | "extract" | "embed" | "stage").
    pub fail_after_stage: Option<String>,
}

/// The result of one pipeline run.
#[derive(Debug)]
pub struct PipelineRun {
    pub custody: CustodyRun,
    pub parse: ParseRun,
    pub extract: ExtractRun,
    pub embed: EmbedRun,
    pub stage: StageRun,
    pub guard: GuardRun,
    pub receipt: PipelineReceipt,
    /// Chunks excluded from embedding because they were already
    /// staged with a matching source hash (G1.3 idempotency).
    pub chunks_skipped_already_staged: u64,
    /// Doc-level partition (guard counts): every discovered doc in
    /// exactly one bucket.
    pub docs_indexed: u64,
    pub docs_skipped: u64,
    pub docs_quarantined: u64,
    pub docs_failed: u64,
    /// Five-pillar monitor report (C8): freshness / quality / volume /
    /// schema / lineage, computed from this run's own receipts and
    /// counts. Local-only assessment — no network, no telemetry.
    /// Rendered as the `monitors` section of `run_summary`.
    pub monitors: MonitorReport,
}

impl PipelineRun {
    /// Pipeline accounting: discovered docs partition exactly.
    pub fn accounting_holds(&self) -> bool {
        self.custody.discovered
            == self.docs_indexed + self.docs_skipped + self.docs_quarantined + self.docs_failed
            && self.custody.accounting_holds()
            && self.parse.accounting_holds()
            && self.extract.accounting_holds()
            && self.embed.accounting_holds()
            && self.stage.accounting_holds()
    }
}

/// Register `codon` on the host only if it is not already registered
/// (double-ingest on one host must not fail on duplicate registration).
fn ensure_registered(
    host: &Arc<Host>,
    codon: &str,
    register: impl FnOnce(&Arc<Host>) -> Result<(), String>,
) -> Result<(), PipelineError> {
    if host.list_manifests().iter().any(|m| m.codon == codon) {
        return Ok(());
    }
    register(host).map_err(|detail| PipelineError::HostCall { op: "register", detail })
}

/// Run the full pipeline: custody → parse → extract → embed → stage
/// → guard, then seal the pipeline receipt.
pub fn run_pipeline(
    host: &Arc<Host>,
    config: &PipelineConfig,
    ctx: &CallContext,
    provider: &dyn EmbedProvider,
) -> Result<PipelineRun, PipelineError> {
    // Organelles the stages need through the host: `fc` (custody text
    // landing) and `sc` (guard checkpoints). Register-if-absent.
    let cas_dir = etl_custody::flow::cas_root(&config.run_dir);
    ensure_registered(host, "fc", |h| {
        organelle_core_adapter::register_etl_organelles(h, cas_dir.to_str().unwrap_or_default())
            .map(|_| ())
    })?;
    ensure_registered(host, "sc", |h| {
        etl_guard::register_checkpoints(h, &config.run_dir)
    })?;

    // Five-pillar monitor (C8): run start. The driver never reads the
    // wall clock — the run timestamp is caller-supplied
    // (config.discovered_at), so freshness ages are deterministic.
    let mut monitor = Monitor::new(&config.run_id, config.discovered_at);
    monitor.set_expected_order(&["custody", "parse", "extract", "embed", "stage", "guard"]);

    // Stage 1: custody.
    let custody = run_custody(
        host,
        &CustodyConfig {
            run_dir: config.run_dir.clone(),
            source_root: config.source_root.clone(),
            include_extensions: config.include_extensions.clone(),
            exclude_dirs: config.exclude_dirs.clone(),
            max_depth: config.max_depth,
            discovered_at: config.discovered_at,
            run_id: format!("{}-custody", config.run_id),
        },
        ctx,
    )?;
    crash_check(config, "custody")?;
    // Run inputs: every discovered doc, with its source-file mtime for
    // the freshness pillar. The custody URI is the source path (u1
    // scan); a relative URI resolves against the scan root. A file
    // that cannot be stat'ed records no mtime (freshness says so)
    // instead of failing the run. Quarantined docs are inputs too —
    // they were discovered, and their quarantine reasons come from
    // the partition below (single source, no double count).
    monitor.set_input_records(custody.discovered);
    for outcome in &custody.outcomes {
        monitor.record_input(&outcome.uri, source_mtime(config, &outcome.uri));
    }
    for q in &custody.quarantined {
        monitor.record_input(&q.uri, source_mtime(config, &q.uri));
    }
    // Custody in/out is not comparable: the input is the filesystem,
    // not records.
    monitor.record_stage("custody", 0, custody.discovered, false);
    let docs: Vec<organelle_contracts::SourceDoc> =
        custody.outcomes.iter().map(|o| o.doc.clone()).collect();
    let doc_by_id: HashMap<&str, &organelle_contracts::SourceDoc> =
        docs.iter().map(|d| (d.source_id.as_str(), d)).collect();

    // Stage 2: parse.
    let parse = run_parse(
        host,
        &ParseConfig {
            run_dir: config.run_dir.clone(),
            run_id: format!("{}-parse", config.run_id),
            parsed_at: config.discovered_at,
        },
        ctx,
        &docs,
    )?;
    crash_check(config, "parse")?;
    // Parse turns docs into chunks: a unit change, not comparable.
    monitor.record_stage("parse", custody.discovered, parse.chunks_total, false);
    // Chunk-level quarantines: reasons only — they do not feed the
    // doc-level quality rate. Doc-level parse quarantines come from
    // the partition below (single source).
    for q in &parse.quarantined_chunks {
        monitor.record_quarantine_event(&q.reason, 1);
    }
    let chunks: Vec<Chunk> = parse
        .outcomes
        .iter()
        .flat_map(|o| o.chunks.iter().cloned())
        .collect();
    let chunk_by_id: HashMap<&str, &Chunk> =
        chunks.iter().map(|c| (c.chunk_id.as_str(), c)).collect();

    // Stage 3: extract.
    let extract = run_extract(
        host,
        &ExtractConfig {
            run_dir: config.run_dir.clone(),
            run_id: format!("{}-extract", config.run_id),
            extracted_at: config.discovered_at,
            split_entity_ids: vec![],
        },
        ctx,
        &chunks,
    )?;
    crash_check(config, "extract")?;
    // Extract turns chunks into triples: a unit change, not comparable.
    monitor.record_stage("extract", extract.chunks_in, extract.triples.len() as u64, false);

    // Idempotency filter (G1.3): exclude chunks already staged with a
    // matching source hash. The DB may not exist yet (first run) —
    // then nothing is staged and the filter is a no-op.
    let (chunks_to_embed, chunks_skipped_already_staged) =
        filter_already_staged(config, &chunks, &doc_by_id)?;

    // Stage 4: embed (only un-staged chunks reach the provider).
    let embed = run_embed(
        host,
        &EmbedConfig {
            run_id: format!("{}-embed", config.run_id),
            input_type: "passage".to_string(),
            batch_size: config.embed_batch_size,
            max_attempts: config.embed_max_attempts,
            base_backoff_ms: config.base_backoff_ms,
            max_backoff_ms: config.max_backoff_ms,
            // Pacing off: the pipeline paces via the provider / buckets,
            // not the flow-level sleep (WO-FB1-U3 default).
            pace_secs: 1,
            pace_between_batches: false,
            sealed_at: config.discovered_at,
        },
        ctx,
        provider,
        &chunks_to_embed,
    )?;
    crash_check(config, "embed")?;
    // Embed is chunk-in / chunk-out: comparable, so the volume drop
    // rule applies. Chunk-level quarantines are reasons only;
    // provider rejections surface as doc-level quarantines via the
    // partition below (a rejected doc is quarantined, not skipped).
    monitor.record_stage("embed", embed.chunks_in, embed.outcomes.len() as u64, true);
    for q in &embed.quarantined {
        monitor.record_quarantine_event(&q.reason, 1);
    }

    // Stage 5: stage the newly embedded items. The DB may not exist
    // yet (first run on a fresh copy) — initialize it with the
    // stage's own schema before run_stage opens it.
    ensure_db(&config.db_path)?;
    let items: Vec<StageItem> = embed
        .outcomes
        .iter()
        .map(|o| {
            let chunk = chunk_by_id[o.chunk_id.as_str()];
            let source_hash = doc_by_id
                .get(chunk.source_id.as_str())
                .map(|d| d.content_hash.clone())
                .unwrap_or_default();
            StageItem {
                embedding: o.embedding.clone(),
                text: chunk.text.clone(),
                source_id: chunk.source_id.clone(),
                source_hash,
            }
        })
        .collect();
    let stage = run_stage(
        host,
        &StageConfig {
            db_path: config.db_path.clone(),
            run_id: format!("{}-stage", config.run_id),
            model: config.model.clone(),
            config: config.model_config.clone(),
            created_at: config.created_at.clone(),
            sealed_at: config.discovered_at,
            max_items: config.max_items,
            wal_mode: true,
            dry_run: false,
        },
        ctx,
        &items,
    )?;
    crash_check(config, "stage")?;
    // Stage is item-in / item-out: comparable.
    monitor.record_stage("stage", stage.items_in, stage.outcomes.len() as u64, true);

    // Doc-level partition (guard counts): computed BEFORE the guard
    // runs and asserted to cover exactly — the guard's WO-136 checks
    // the same identity, so a partition bug fails the run twice over.
    // The partition also returns one quarantine reason per quarantined
    // doc: it owns the classification, so it is the single source for
    // the quality pillar — the quarantine numerator equals
    // docs_quarantined exactly, by construction.
    let ((docs_indexed, docs_skipped, docs_quarantined, docs_failed), quarantine_reasons) =
        partition_docs(&custody, &parse, &embed, &stage, &chunks);
    let partition_sum = docs_indexed + docs_skipped + docs_quarantined + docs_failed;
    if partition_sum != custody.discovered {
        return Err(PipelineError::AccountingMismatch(format!(
            "doc partition {partition_sum} != discovered {}",
            custody.discovered
        )));
    }
    for reason in &quarantine_reasons {
        monitor.record_quarantine(reason);
    }

    // Stage 6: guard over the pipeline evidence.
    let guard = run_guard_stage(
        host,
        config,
        ctx,
        &custody,
        &parse,
        &extract,
        &embed,
        &stage,
        (docs_indexed, docs_skipped, docs_quarantined, docs_failed),
    )?;
    monitor.record_stage("guard", guard.checks.len() as u64, guard.checks.len() as u64, true);

    // Seal the pipeline receipt over the six stage manifests.
    let stages: [(&str, &str, u64, u64); 6] = [
        ("custody", &custody.receipt.manifest_id, 0, custody.discovered),
        ("parse", &parse.receipt.manifest_id, custody.discovered, parse.outcomes.len() as u64),
        ("extract", &extract.receipt.manifest_id, extract.chunks_in, extract.triples.len() as u64),
        ("embed", &embed.receipt.manifest_id, embed.chunks_in, embed.outcomes.len() as u64),
        ("stage", &stage.receipt.manifest_id, stage.items_in, stage.outcomes.len() as u64),
        ("guard", &guard.receipt.manifest_id, guard.checks.len() as u64, guard.checks.len() as u64),
    ];
    let mut receipts = Vec::with_capacity(6);
    let mut prev = "genesis".to_string();
    for (name, manifest, rin, rout) in stages {
        receipts.push(StageReceipt::new(name, &prev, manifest, rin, rout));
        prev = manifest.to_string();
    }
    let receipt = PipelineReceipt::seal(&config.run_id, receipts, config.discovered_at);

    // Monitor finish (C8): the receipt chain verifies here, so the
    // lineage pillar judges the chain this run actually sealed. The
    // finish time is the caller-supplied run timestamp — the driver
    // never reads the wall clock, so start and finish share it.
    monitor.set_chain_verified(receipt.verify());
    monitor.finish(config.discovered_at);
    let monitors = monitor.report();

    Ok(PipelineRun {
        custody,
        parse,
        extract,
        embed,
        stage,
        guard,
        receipt,
        chunks_skipped_already_staged,
        docs_indexed,
        docs_skipped,
        docs_quarantined,
        docs_failed,
        monitors,
    })
}

/// Initialize a missing DB with the stage's own schema (production
/// path — `create_test_db` is `#[cfg(test)]` in etl-stage). Existing
/// DBs are untouched (schema is the caller's responsibility for
/// copies of the working DB, which already carry it).
fn ensure_db(path: &PathBuf) -> Result<(), PipelineError> {
    if path.exists() {
        return Ok(());
    }
    std::fs::File::create(path)
        .map_err(|e| PipelineError::Io(format!("create DB {}: {e}", path.display())))?;
    let db = StageDb::open(path, false)?;
    db.ensure_schema()?;
    Ok(())
}

fn crash_check(config: &PipelineConfig, stage: &str) -> Result<(), PipelineError> {
    if config.fail_after_stage.as_deref() == Some(stage) {
        return Err(PipelineError::InjectedCrash(stage.to_string()));
    }
    Ok(())
}

/// Source-file mtime (unix seconds) for the freshness pillar.
/// The custody URI is a `file://` URI (etl-custody `uri_for_path`),
/// so the scheme is stripped before stat'ing; a relative path
/// resolves against the scan root. `None` when the file cannot be
/// stat'ed (moved, deleted, or a non-file URI) — the monitor reports
/// unassessed freshness instead of failing the run.
fn source_mtime(config: &PipelineConfig, uri: &str) -> Option<i64> {
    let stripped = uri.strip_prefix("file://").unwrap_or(uri);
    let path = PathBuf::from(stripped);
    let meta = std::fs::metadata(&path).ok().or_else(|| {
        if path.is_relative() {
            std::fs::metadata(config.source_root.join(&path)).ok()
        } else {
            None
        }
    })?;
    meta.modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs() as i64)
}

/// The G1.3 idempotency filter: chunks whose id is already in the
/// embeddings table WITH a matching source hash are excluded from
/// embedding (their vectors are accepted). A missing DB means nothing
/// is staged. Returns (chunks to embed, skipped count).
fn filter_already_staged(
    config: &PipelineConfig,
    chunks: &[Chunk],
    doc_by_id: &HashMap<&str, &organelle_contracts::SourceDoc>,
) -> Result<(Vec<Chunk>, u64), PipelineError> {
    if !config.db_path.exists() {
        return Ok((chunks.to_vec(), 0));
    }
    let db = StageDb::open(&config.db_path, false)?;
    let ids: Vec<String> = chunks.iter().map(|c| c.chunk_id.clone()).collect();
    let stored = stored_source_hashes(db.conn(), &ids)?;
    drop(db);
    let stored_map: HashMap<&str, &str> = stored
        .iter()
        .map(|(id, hash)| (id.as_str(), hash.as_str()))
        .collect();
    let mut to_embed = Vec::new();
    let mut skipped = 0u64;
    for chunk in chunks {
        let want = doc_by_id
            .get(chunk.source_id.as_str())
            .map(|d| d.content_hash.as_str())
            .unwrap_or("");
        match stored_map.get(chunk.chunk_id.as_str()) {
            Some(got) if *got == want => skipped += 1,
            _ => to_embed.push(chunk.clone()),
        }
    }
    Ok((to_embed, skipped))
}

/// Build the guard's inputs from the pipeline evidence and run it.
fn run_guard_stage(
    host: &Arc<Host>,
    config: &PipelineConfig,
    ctx: &CallContext,
    custody: &CustodyRun,
    parse: &ParseRun,
    extract: &ExtractRun,
    embed: &EmbedRun,
    stage: &StageRun,
    partition: (u64, u64, u64, u64),
) -> Result<GuardRun, PipelineError> {
    // Contents: the PARSED text per successfully parsed doc (content
    // safety input). Raw landed bytes are the wrong input: binary
    // files are quarantined at parse and never enter the text path —
    // feeding their bytes to a text safety check flags NUL bytes as
    // "unsafe" for content the pipeline never ingested. Quarantined
    // docs contribute no content-safety input (the quarantine IS the
    // verdict on them).
    let mut contents = Vec::new();
    for outcome in &parse.outcomes {
        let name = outcome
            .uri
            .rsplit('/')
            .next()
            .unwrap_or(&outcome.uri)
            .to_string();
        contents.push((name, outcome.parsed.text.as_bytes().to_vec()));
    }
    // Paths: CAS-relative landed paths (always inside the run dir by
    // construction — the paths the pipeline actually reads).
    let paths: Vec<String> = custody
        .outcomes
        .iter()
        .filter_map(|o| {
            std::path::Path::new(&o.landed_path)
                .strip_prefix(&config.run_dir)
                .ok()
                .map(|p| p.to_string_lossy().to_string())
        })
        .collect();
    // Receipt chain: one receipt per pre-guard stage, chained by
    // manifest id (Receipt::new computes the hash with the unit's
    // formula, so WO-134 verifies the chain).
    let receipts = build_receipt_chain(custody, parse, extract, embed, stage);

    // The pipeline batch: manifest = sha256 of the concatenated
    // pre-guard stage manifest ids + run id. The guard's live DB is a
    // copy of the working DB at the WO-140 path for this batch.
    let pre_guard = format!(
        "{}{}{}{}{}{}",
        custody.receipt.manifest_id,
        parse.receipt.manifest_id,
        extract.receipt.manifest_id,
        embed.receipt.manifest_id,
        stage.receipt.manifest_id,
        config.run_id,
    );
    let manifest_hash = sha256_hex(pre_guard.as_bytes());
    let batch = Batch {
        batch_id: config.run_id.clone(),
        stage: ContractStage::Staged,
        manifest_hash: manifest_hash.clone(),
        receipt_chain_head: manifest_hash.clone(),
    };
    let live_path = live_db_path(&config.run_dir, &batch);
    if config.db_path.exists() {
        std::fs::copy(&config.db_path, &live_path)
            .map_err(|e| PipelineError::Io(format!("copy live DB: {e}")))?;
    } else {
        // Empty run: no DB was staged. Create an empty live DB so the
        // backup step backs up an (honest) empty database.
        ensure_db(&live_path)?;
    }

    // Counts: the doc partition, computed + asserted by the caller.
    let (docs_indexed, docs_skipped, docs_quarantined, docs_failed) = partition;
    let guard_config = GuardConfig {
        run_dir: config.run_dir.clone(),
        run_id: format!("{}-guard", config.run_id),
        sealed_at: config.discovered_at,
        contents,
        paths,
        receipts,
        counts: ReconciliationCounts {
            discovered: custody.discovered,
            indexed: docs_indexed,
            pending: 0,
            blocked: 0,
            skipped: docs_skipped,
            quarantined: docs_quarantined,
            failed: docs_failed,
            missing_records: vec![],
        },
        batch,
    };
    Ok(run_guard(host, &guard_config, ctx)?)
}

/// Chain the five pre-guard stage manifests into guard receipts.
fn build_receipt_chain(
    custody: &CustodyRun,
    parse: &ParseRun,
    extract: &ExtractRun,
    embed: &EmbedRun,
    stage: &StageRun,
) -> Vec<Receipt> {
    let mut receipts = Vec::new();
    // WO-134's genesis is the EMPTY string (its verify_chain starts
    // prev at String::new()) — not "genesis".
    let mut prev = String::new();
    for (id, payload) in [
        ("custody", custody.receipt.manifest_id.clone()),
        ("parse", parse.receipt.manifest_id.clone()),
        ("extract", extract.receipt.manifest_id.clone()),
        ("embed", embed.receipt.manifest_id.clone()),
        ("stage", stage.receipt.manifest_id.clone()),
    ] {
        let r = Receipt::new(id, &payload, &prev);
        prev = r.hash.clone();
        receipts.push(r);
    }
    receipts
}

/// Full doc partition: every discovered doc in exactly one bucket.
/// Priority: failed (any chunk failed at embed) > quarantined
/// (custody/parse doc-level, or zero chunks and not indexed) >
/// skipped (all chunks already staged) > indexed (≥1 staged chunk).
/// Returns the counts plus one quarantine reason per quarantined doc
/// (the quality pillar's single source — see `run_pipeline`).
fn partition_docs(
    custody: &CustodyRun,
    parse: &ParseRun,
    embed: &EmbedRun,
    stage: &StageRun,
    chunks: &[Chunk],
) -> ((u64, u64, u64, u64), Vec<String>) {
    let chunk_doc: HashMap<&str, &str> = chunks
        .iter()
        .map(|c| (c.chunk_id.as_str(), c.source_id.as_str()))
        .collect();
    let failed_docs: HashSet<&str> = embed
        .failed
        .iter()
        .filter_map(|f| chunk_doc.get(f.chunk_id.as_str()).copied())
        .collect();
    // Provider-rejected chunks (422 content safety) are terminal for
    // this run — the doc counts as quarantined, not skipped. One
    // reason per doc (first rejection wins when a doc has several).
    let rejected_docs: HashMap<&str, &str> = embed
        .rejected
        .iter()
        .filter_map(|r| {
            chunk_doc
                .get(r.chunk_id.as_str())
                .map(|sid| (*sid, r.reason.as_str()))
        })
        .collect();
    let quarantined_custody: HashSet<&str> = custody
        .quarantined
        .iter()
        .map(|q| q.uri.as_str())
        .collect();
    let quarantined_parse: HashMap<&str, &str> = parse
        .quarantined_docs
        .iter()
        .map(|q| (q.uri.as_str(), q.reason.as_str()))
        .collect();
    let staged_docs: HashSet<&str> = stage
        .outcomes
        .iter()
        .filter_map(|o| chunk_doc.get(o.chunk_id.as_str()).copied())
        .collect();
    let chunks_by_doc: HashMap<&str, usize> = {
        let mut m: HashMap<&str, usize> = HashMap::new();
        for c in chunks {
            *m.entry(c.source_id.as_str()).or_default() += 1;
        }
        m
    };
    let mut indexed = 0u64;
    let mut skipped = 0u64;
    let mut quarantined = 0u64;
    let mut failed = 0u64;
    let mut quarantine_reasons: Vec<String> = Vec::new();
    // Every discovered doc: custody outcomes + custody quarantines.
    // (Parse quarantines are a subset of custody outcomes.)
    for outcome in &custody.outcomes {
        let sid = outcome.source_id.as_str();
        if failed_docs.contains(sid) {
            failed += 1;
        } else if let Some(reason) = quarantined_parse.get(outcome.uri.as_str()) {
            quarantined += 1;
            quarantine_reasons.push((*reason).to_string());
        } else if let Some(reason) = rejected_docs.get(sid) {
            quarantined += 1;
            quarantine_reasons.push((*reason).to_string());
        } else if staged_docs.contains(sid) {
            indexed += 1;
        } else if chunks_by_doc.get(sid).copied().unwrap_or(0) == 0 {
            // Produced no chunks and nothing staged: quarantined
            // (empty/whitespace-only docs land here).
            quarantined += 1;
            quarantine_reasons.push("produced no chunks".to_string());
        } else {
            // Has chunks, none failed/rejected/quarantined, none
            // staged: all were already staged (G1.3 second run).
            skipped += 1;
        }
    }
    quarantined += quarantined_custody.len() as u64;
    for q in &custody.quarantined {
        quarantine_reasons.push(q.reason.clone());
    }
    debug_assert_eq!(
        quarantine_reasons.len() as u64,
        quarantined,
        "one quarantine reason per quarantined doc"
    );
    ((indexed, skipped, quarantined, failed), quarantine_reasons)
}

/// A JSON summary of one pipeline run (queryable, numbers only).
pub fn run_summary(run: &PipelineRun) -> Value {
    let mut summary = serde_json::json!({
        "run_id": run.receipt.run_id,
        "manifest_id": run.receipt.manifest_id,
        "receipt_verifies": run.receipt.verify(),
        "accounting_holds": run.accounting_holds(),
        "discovered": run.custody.discovered,
        "custody_outcomes": run.custody.outcomes.len(),
        "custody_quarantined": run.custody.quarantined.len(),
        "already_present": run.custody.outcomes.iter().filter(|o| o.already_present).count(),
        "parse_outcomes": run.parse.outcomes.len(),
        "chunks_total": run.parse.chunks_total,
        "chunks_skipped_already_staged": run.chunks_skipped_already_staged,
        "extractions": run.extract.extractions.len(),
        "entities": run.extract.entities.len(),
        "triples": run.extract.triples.len(),
        "embedded": run.embed.outcomes.len(),
        "embed_failed": run.embed.failed.len(),
        "embed_quarantined": run.embed.quarantined.len(),
        "embed_rejected": run.embed.rejected.len(),
        "staged": run.stage.outcomes.len(),
        "stage_skipped": run.stage.unchanged_skipped.len(),
        "guard_verdict": format!("{:?}", run.guard.verdict),
        "guard_checks": run.guard.checks.len(),
        "guard_failed": run.guard.failed().len(),
        "docs_indexed": run.docs_indexed,
        "docs_skipped": run.docs_skipped,
        "docs_quarantined": run.docs_quarantined,
        "docs_failed": run.docs_failed,
    });
    // Five-pillar monitors (C8): the whole report, computed from this
    // run's own receipts and counts — no second summary file.
    summary["monitors"] = serde_json::to_value(&run.monitors).unwrap_or(Value::Null);
    summary
}

#[cfg(test)]
mod tests {
    use super::*;
    use etl_embed::FakeProvider;
    use std::path::PathBuf;
    use std::sync::Mutex;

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
        let dir = std::env::temp_dir().join(format!("etl_pipeline_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn fixture_corpus(run_dir: &PathBuf) -> PathBuf {
        let src = run_dir.join("sources");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("hello.txt"), "hello pipeline\nworld of graphs\n").unwrap();
        std::fs::write(src.join("notes.md"), "# Notes\n\nSome text about Rust and graphs.\n").unwrap();
        src
    }

    /// A corpus with zero quarantines: both docs are markdown with
    /// headers, so u2 format detection accepts them. (The standard
    /// fixture's hello.txt quarantines — "unknown (no content
    /// markers)" — which is the quality-FAIL test's input, not this
    /// one's.)
    fn fixture_clean_corpus(run_dir: &PathBuf) -> PathBuf {
        let src = run_dir.join("sources");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("notes.md"), "# Notes\n\nSome text about Rust and graphs.\n").unwrap();
        std::fs::write(src.join("more.md"), "# More\n\nFurther text about pipelines and evidence.\n").unwrap();
        src
    }

    fn test_config(run_dir: &PathBuf, src: &PathBuf, run_id: &str) -> PipelineConfig {
        PipelineConfig {
            run_dir: run_dir.clone(),
            source_root: src.clone(),
            include_extensions: vec!["txt".to_string(), "md".to_string()],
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

    #[test]
    fn pipeline_runs_end_to_end_on_tiny_corpus() {
        let run_dir = unique_temp_dir("e2e");
        let src = fixture_corpus(&run_dir);
        let config = test_config(&run_dir, &src, "pipe-e2e-1");
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let provider = FakeProvider::new(8);
        let _guard = CwdGuard::enter(&run_dir);
        let run = run_pipeline(&host, &config, &organelle_core_adapter::flow_context(), &provider)
            .expect("pipeline runs");
        assert_eq!(run.custody.discovered, 2);
        assert!(run.accounting_holds(), "pipeline accounting holds");
        assert!(run.receipt.verify(), "pipeline receipt verifies");
        assert_eq!(run.receipt.receipts.len(), 6);
        assert!(run.parse.chunks_total > 0, "chunks produced");
        assert_eq!(run.chunks_skipped_already_staged, 0, "first run: nothing skipped");
        assert!(!run.embed.outcomes.is_empty(), "embeddings produced");
        assert!(!run.stage.outcomes.is_empty(), "rows staged");
        assert!(run.guard.failed().is_empty(), "no guard check failed: {:?}", run.guard.failed());
        assert!(host.verify_chain().is_ok(), "host receipt chain verifies");
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn double_run_skips_already_staged_chunks() {
        let run_dir = unique_temp_dir("double");
        let src = fixture_corpus(&run_dir);
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let provider = FakeProvider::new(8);
        let ctx = organelle_core_adapter::flow_context();
        let _guard = CwdGuard::enter(&run_dir);
        let run1 = run_pipeline(&host, &test_config(&run_dir, &src, "pipe-dbl-1"), &ctx, &provider)
            .expect("first run");
        let embedded1 = run1.embed.outcomes.len();
        assert!(embedded1 > 0);
        let run2 = run_pipeline(&host, &test_config(&run_dir, &src, "pipe-dbl-2"), &ctx, &provider)
            .expect("second run");
        assert_eq!(run2.embed.outcomes.len(), 0, "second run embeds nothing new");
        assert_eq!(
            run2.chunks_skipped_already_staged, run2.parse.chunks_total,
            "second run skips every chunk as already staged"
        );
        assert!(run2.accounting_holds());
        assert!(run2.receipt.verify());
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn injected_crash_aborts_after_named_stage() {
        let run_dir = unique_temp_dir("crash");
        let src = fixture_corpus(&run_dir);
        let mut config = test_config(&run_dir, &src, "pipe-crash-1");
        config.fail_after_stage = Some("parse".to_string());
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let provider = FakeProvider::new(8);
        let _guard = CwdGuard::enter(&run_dir);
        let err = run_pipeline(&host, &config, &organelle_core_adapter::flow_context(), &provider)
            .unwrap_err();
        assert!(
            matches!(err, PipelineError::InjectedCrash(ref s) if s == "parse"),
            "expected InjectedCrash(parse), got {err}"
        );
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn run_summary_carries_monitors_section() {
        let run_dir = unique_temp_dir("monitors");
        let src = fixture_clean_corpus(&run_dir);
        let config = test_config(&run_dir, &src, "pipe-mon-1");
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let provider = FakeProvider::new(8);
        let _guard = CwdGuard::enter(&run_dir);
        let run = run_pipeline(&host, &config, &organelle_core_adapter::flow_context(), &provider)
            .expect("pipeline runs");
        // Typed report on the run: fresh fixture files, full volume,
        // six stages in order with a verified chain, no quarantines.
        assert_eq!(run.monitors.pillars.freshness.status, etl_monitor::Status::Ok);
        assert_eq!(run.monitors.pillars.volume.status, etl_monitor::Status::Ok);
        assert_eq!(run.monitors.pillars.lineage.status, etl_monitor::Status::Ok);
        assert_eq!(run.monitors.pillars.quality.status, etl_monitor::Status::Ok);
        // No contract in force yet (C5): schema WARNs, so worst is WARN.
        assert_eq!(run.monitors.pillars.schema.status, etl_monitor::Status::Warn);
        assert_eq!(run.monitors.worst, etl_monitor::Status::Warn);
        // The quality numerator equals the doc partition, by construction.
        assert_eq!(
            run.monitors.pillars.quality.details["quarantined_records"],
            run.docs_quarantined
        );
        // And the JSON summary carries the same section under "monitors".
        let summary = run_summary(&run);
        assert_eq!(summary["monitors"]["worst"], "warn");
        assert_eq!(summary["monitors"]["pillars"]["volume"]["status"], "ok");
        assert_eq!(summary["monitors"]["pillars"]["freshness"]["status"], "ok");
        assert_eq!(summary["monitors"]["pillars"]["lineage"]["status"], "ok");
        assert_eq!(
            summary["monitors"]["pillars"]["lineage"]["details"]["stages_executed"]
                .as_array()
                .expect("stage list")
                .len(),
            6
        );
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn standard_fixture_run_flags_quality_fail() {
        // The standard fixture quarantines hello.txt at parse (u2
        // format detection: no content markers) — 1 of 2 docs, a 50%
        // quarantine rate, which crosses the FAIL threshold. The
        // monitor reports the run honestly; the fixture is the dirty
        // input, not a broken monitor.
        let run_dir = unique_temp_dir("monitors-dirty");
        let src = fixture_corpus(&run_dir);
        let config = test_config(&run_dir, &src, "pipe-mon-dirty");
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let provider = FakeProvider::new(8);
        let _guard = CwdGuard::enter(&run_dir);
        let run = run_pipeline(&host, &config, &organelle_core_adapter::flow_context(), &provider)
            .expect("pipeline runs");
        assert_eq!(run.docs_quarantined, 1);
        assert_eq!(run.monitors.pillars.quality.status, etl_monitor::Status::Fail);
        assert_eq!(run.monitors.worst, etl_monitor::Status::Fail);
        assert_eq!(
            run.monitors.pillars.quality.details["quarantined_records"],
            run.docs_quarantined
        );
        assert_eq!(
            run.monitors.pillars.quality.details["quarantine_rate_pct"].as_f64(),
            Some(50.0)
        );
        assert!(
            run.monitors.pillars.quality.reason.contains("no content markers"),
            "reason carries the quarantine reason: {}",
            run.monitors.pillars.quality.reason
        );
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn empty_corpus_run_flags_volume_fail() {
        let run_dir = unique_temp_dir("monitors-empty");
        let src = run_dir.join("sources");
        std::fs::create_dir_all(&src).unwrap();
        let config = test_config(&run_dir, &src, "pipe-mon-empty");
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let provider = FakeProvider::new(8);
        let _guard = CwdGuard::enter(&run_dir);
        let run = run_pipeline(&host, &config, &organelle_core_adapter::flow_context(), &provider)
            .expect("empty run completes");
        assert_eq!(run.custody.discovered, 0);
        assert_eq!(run.monitors.pillars.volume.status, etl_monitor::Status::Fail);
        assert_eq!(run.monitors.worst, etl_monitor::Status::Fail);
        let summary = run_summary(&run);
        assert_eq!(summary["monitors"]["pillars"]["volume"]["status"], "fail");
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }
}
