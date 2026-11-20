//! The pipeline driver: custody → parse → extract → embed → stage →
//! guard, with a sealed pipeline receipt.
//!
//! Cross-stage concerns owned here (see lib.rs): the idempotency
//! filter (G1.3), guard evidence assembly, crash injection (G1.4),
//! and organelle registration (register-if-absent).
//!
//! C7 stage-transition validation: the driver re-validates every
//! record at each handoff it performs — custody→parse (`SourceDoc`),
//! parse→extract and parse→embed (`Chunk`), embed→stage (`StageItem`).
//! The stages already validate their own outputs, so a transition
//! failure means a stage lied about its output: the run aborts with
//! `PipelineError::BoundaryViolation` naming the transition (the
//! pipeline has no per-item quarantine bucket — the hard error IS its
//! existing fail-closed channel, same as `AccountingMismatch`).
//!
//! The driver never touches the canonical DB: the stage's `StageDb`
//! refuses it (fail-closed guard, tested in etl-stage), and the
//! driver only ever opens `config.db_path` (the caller's working-DB
//! copy) plus the guard's live-DB copy under the run dir.
//!
//! E10 `[sources]` wiring: [`run_pipeline_with_sources`] builds the
//! custody scan from etl-sources manifests when they are configured
//! (exactly one `directory` manifest drives a run); with no manifests
//! configured it is exactly [`run_pipeline`] on the code-constructed
//! config — the fallback, with no behavior change for existing
//! callers.

use crate::receipt::{PipelineReceipt, StageReceipt};
use etl_custody::{run_custody, CustodyConfig, CustodyError, CustodyRun};
use etl_digest::{DigestInput, LandedCount, Rejection, RunDigest};
use etl_embed::{run_embed, EmbedConfig, EmbedError, EmbedProvider, EmbedRun};
use etl_extract::{run_extract, ExtractConfig, ExtractError, ExtractRun};
use etl_guard::{
    mappers::{live_db_path, Receipt, ReconciliationCounts},
    run_guard, GuardConfig, GuardError, GuardRun,
};
use etl_monitor::{Monitor, MonitorReport, StageCount};
use etl_parse::{run_parse, ParseConfig, ParseError, ParseRun};
use etl_stage::{
    db::StageDb, run_stage, StageConfig, StageError, StageItem, StageRun,
};
use organelle_contracts::{Batch, Chunk, Stage as ContractStage};
use organelle_contracts::limits::MAX_JSON_BYTES;
use organelle_host::{CallContext, Host};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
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
    #[error("host call failed ({op}): {detail} Fix: check the host call inputs in the run dir, then re-run the pipeline")]
    HostCall { op: &'static str, detail: String },
    #[error("io error: {0} Fix: check the file path exists and is readable, then re-run the pipeline")]
    Io(String),
    #[error("injected crash after stage {0} (G1.4 hook) Fix: clear the fail_after_stage injection (set fail_after_stage to None) and re-run")]
    InjectedCrash(String),
    #[error("pipeline accounting mismatch: {0} Fix: re-run the pipeline; if the mismatch persists, compare the stage receipts in the run dir")]
    AccountingMismatch(String),
    /// C7: a record failed validation at a stage transition. The
    /// pipeline has no per-item quarantine bucket, so a transition
    /// failure aborts the run — a stage that emits an invalid record
    /// is a bug, and the run must fail loudly, never pass the record
    /// downstream.
    #[error("boundary validation failed at {boundary}: {reason} Fix: inspect the record that failed at the named boundary, fix the source record or the emitting stage, then re-run the pipeline")]
    BoundaryViolation { boundary: &'static str, reason: String },
    /// E10: the `[sources]` manifests failed to load, or do not
    /// describe a scan the driver can run (exactly one `directory`
    /// manifest drives a run). The detail names the failing
    /// manifest / reason.
    #[error("source manifests failed: {0} Fix: check the [sources] manifests listed in the pipeline config (exactly one directory manifest drives a run), then re-run")]
    Sources(String),
}

impl PipelineError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one. The stage-wrapper variants (Custody/Parse/Extract/Embed/
    /// Stage/Guard/Db) delegate to the inner error's suggestion — the
    /// inner Display already carries its own `Fix: ...`, so no second
    /// Fix line is appended for those. All other variants append the
    /// same text to Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            PipelineError::HostCall { .. } => "check the host call inputs in the run dir, then re-run the pipeline",
            PipelineError::Io(_) => "check the file path exists and is readable, then re-run the pipeline",
            PipelineError::InjectedCrash(_) => "clear the fail_after_stage injection (set fail_after_stage to None) and re-run",
            PipelineError::AccountingMismatch(_) => "re-run the pipeline; if the mismatch persists, compare the stage receipts in the run dir",
            PipelineError::BoundaryViolation { .. } => "inspect the record that failed at the named boundary, fix the source record or the emitting stage, then re-run the pipeline",
            PipelineError::Sources(_) => "check the [sources] manifests listed in the pipeline config (exactly one directory manifest drives a run), then re-run",
            PipelineError::Custody(e) => return e.suggestion(),
            PipelineError::Parse(e) => return e.suggestion(),
            PipelineError::Extract(e) => return e.suggestion(),
            PipelineError::Embed(e) => return e.suggestion(),
            PipelineError::Stage(e) => return e.suggestion(),
            PipelineError::Guard(e) => return e.suggestion(),
            PipelineError::Db(e) => return e.suggestion(),
        })
    }
}

/// Configuration for one pipeline run. All paths absolute; the run
/// timestamp is caller-supplied (deterministic replay — the driver
/// never reads the wall clock, except through `sc.sign`'s
/// `created_at`, which is checkpoint metadata, not pipeline state).
///
/// Strict parsing (C6): this struct is `Deserialize` so a run config
/// file can be parsed into it, and `deny_unknown_fields` so a config
/// typo errors at parse time instead of being silently ignored.
/// (The `etl-lint` crate validates the same shape before parsing.)
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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

// ---------------------------------------------------------------------------
// C7: stage-transition validation (BENCHMARK.md §5 steal #6).
//
// One `validate_*` gate per handoff the driver performs, each naming
// its transition. All pure and unit-testable; all share the C4 limits
// (chunk text within `MAX_JSON_BYTES`). Missing-field / wrong-type
// shapes are impossible at these typed boundaries by construction
// (serde enforces them where JSON is deserialized); the gates cover
// empty required strings, oversize text, and invalid ranges/shapes.
// ---------------------------------------------------------------------------

/// A typed reason a record failed a stage-transition gate. The Display
/// form always names the transition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundaryViolation {
    /// A required string field is empty.
    EmptyString { boundary: &'static str, field: &'static str },
    /// A field's bytes exceed a C4 limit.
    Oversize { boundary: &'static str, field: &'static str, bytes: usize, max: usize },
    /// A numeric range or shape is invalid (start > end, zero chunk
    /// size, dimension mismatch, empty or non-finite vector).
    InvalidRange { boundary: &'static str, field: &'static str, detail: String },
}

impl BoundaryViolation {
    /// The transition this violation was raised at.
    pub fn boundary(&self) -> &'static str {
        match self {
            BoundaryViolation::EmptyString { boundary, .. }
            | BoundaryViolation::Oversize { boundary, .. }
            | BoundaryViolation::InvalidRange { boundary, .. } => boundary,
        }
    }
}

impl fmt::Display for BoundaryViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BoundaryViolation::EmptyString { boundary, field } => {
                write!(f, "{boundary}: field `{field}` is empty")
            }
            BoundaryViolation::Oversize { boundary, field, bytes, max } => {
                write!(
                    f,
                    "{boundary}: field `{field}` is {bytes} bytes, exceeds limit of {max}"
                )
            }
            BoundaryViolation::InvalidRange { boundary, field, detail } => {
                write!(f, "{boundary}: field `{field}` has an invalid range: {detail}")
            }
        }
    }
}

impl std::error::Error for BoundaryViolation {}

impl From<BoundaryViolation> for PipelineError {
    fn from(v: BoundaryViolation) -> Self {
        PipelineError::BoundaryViolation { boundary: v.boundary(), reason: v.to_string() }
    }
}

/// Validate a custody `SourceDoc` at the custody→parse transition:
/// every identity field non-empty. Pure and unit-testable.
pub fn validate_source_doc_for_parse(
    doc: &organelle_contracts::SourceDoc,
) -> Result<(), BoundaryViolation> {
    const B: &'static str = "pipeline:custody-parse";
    if doc.source_id.is_empty() {
        return Err(BoundaryViolation::EmptyString { boundary: B, field: "source_id" });
    }
    if doc.uri.is_empty() {
        return Err(BoundaryViolation::EmptyString { boundary: B, field: "uri" });
    }
    if doc.content_hash.is_empty() {
        return Err(BoundaryViolation::EmptyString { boundary: B, field: "content_hash" });
    }
    if doc.landed_path.is_empty() {
        return Err(BoundaryViolation::EmptyString { boundary: B, field: "landed_path" });
    }
    Ok(())
}

/// Shared chunk-shape check for the two parse-output transitions.
/// The caller supplies the transition name, so the reason names the
/// exact handoff that rejected the chunk.
fn validate_chunk_shape(
    chunk: &Chunk,
    boundary: &'static str,
) -> Result<(), BoundaryViolation> {
    if chunk.chunk_id.is_empty() {
        return Err(BoundaryViolation::EmptyString { boundary, field: "chunk_id" });
    }
    if chunk.source_id.is_empty() {
        return Err(BoundaryViolation::EmptyString { boundary, field: "source_id" });
    }
    if chunk.text.is_empty() {
        return Err(BoundaryViolation::EmptyString { boundary, field: "text" });
    }
    if chunk.text.len() > MAX_JSON_BYTES {
        return Err(BoundaryViolation::Oversize {
            boundary,
            field: "text",
            bytes: chunk.text.len(),
            max: MAX_JSON_BYTES,
        });
    }
    if chunk.chunk_size == 0 {
        return Err(BoundaryViolation::InvalidRange {
            boundary,
            field: "chunk_size",
            detail: "must be > 0".to_string(),
        });
    }
    let (start, end) = chunk.byte_range;
    if start > end {
        return Err(BoundaryViolation::InvalidRange {
            boundary,
            field: "byte_range",
            detail: format!("start {start} > end {end}"),
        });
    }
    Ok(())
}

/// Validate a parse `Chunk` at the parse→extract transition.
/// Pure and unit-testable.
pub fn validate_chunk_for_extract(chunk: &Chunk) -> Result<(), BoundaryViolation> {
    validate_chunk_shape(chunk, "pipeline:parse-extract")
}

/// Validate a parse `Chunk` at the parse→embed transition.
/// Pure and unit-testable.
pub fn validate_chunk_for_embed(chunk: &Chunk) -> Result<(), BoundaryViolation> {
    validate_chunk_shape(chunk, "pipeline:parse-embed")
}

/// Validate a `StageItem` at the embed→stage transition: the embedding
/// must be well-formed (non-empty ids, declared dimensions equal to
/// the vector length, non-empty finite vector) and the item's text,
/// source id, and source hash non-empty. Pure and unit-testable.
pub fn validate_stage_item_for_stage(item: &StageItem) -> Result<(), BoundaryViolation> {
    const B: &'static str = "pipeline:embed-stage";
    let emb = &item.embedding;
    if emb.chunk_id.is_empty() {
        return Err(BoundaryViolation::EmptyString { boundary: B, field: "embedding.chunk_id" });
    }
    if emb.vector_id.is_empty() {
        return Err(BoundaryViolation::EmptyString { boundary: B, field: "embedding.vector_id" });
    }
    if emb.vector.is_empty() {
        return Err(BoundaryViolation::InvalidRange {
            boundary: B,
            field: "embedding.vector",
            detail: "empty vector".to_string(),
        });
    }
    if emb.dimensions != emb.vector.len() {
        return Err(BoundaryViolation::InvalidRange {
            boundary: B,
            field: "embedding.dimensions",
            detail: format!(
                "dimensions {} != vector length {}",
                emb.dimensions,
                emb.vector.len()
            ),
        });
    }
    if let Some(i) = emb.vector.iter().position(|v| !v.is_finite()) {
        return Err(BoundaryViolation::InvalidRange {
            boundary: B,
            field: "embedding.vector",
            detail: format!("non-finite component at index {i}"),
        });
    }
    if item.text.is_empty() {
        return Err(BoundaryViolation::EmptyString { boundary: B, field: "text" });
    }
    if item.source_id.is_empty() {
        return Err(BoundaryViolation::EmptyString { boundary: B, field: "source_id" });
    }
    if item.source_hash.is_empty() {
        return Err(BoundaryViolation::EmptyString { boundary: B, field: "source_hash" });
    }
    Ok(())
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
///
/// OpenLineage events (D3): START before the first stage, COMPLETE
/// after the receipt seals, FAIL on any error — all appended to
/// `openlineage.jsonl` in the run dir, next to the digest. The
/// lineage write never fails the run (START/COMPLETE warn and
/// continue; FAIL is best-effort and never masks the pipeline
/// error). Event times are the run's logical time
/// (`config.discovered_at`) — the driver never reads the wall clock,
/// and neither does the lineage it emits.
pub fn run_pipeline(
    host: &Arc<Host>,
    config: &PipelineConfig,
    ctx: &CallContext,
    provider: &dyn EmbedProvider,
) -> Result<PipelineRun, PipelineError> {
    // Five-pillar monitor (C8): run start. Created here (not in the
    // inner run) so a failed run still reports its partial verdicts
    // on the FAIL event — the monitor outlives the error.
    let mut monitor = Monitor::new(&config.run_id, config.discovered_at);
    monitor.set_expected_order(&["custody", "parse", "extract", "embed", "stage", "guard"]);

    let lineage = etl_lineage::LineageEmitter::new(&config.run_dir);
    let lineage_ctx = etl_lineage::RunContext::new(
        "etl-pipeline",
        &config.run_id,
        None,
        etl_schema::RunVersion::current(),
    );
    let inputs = vec![etl_lineage::Dataset::file(&config.source_root)];
    let outputs = vec![etl_lineage::Dataset::sqlite(&config.db_path)];
    if let Err(e) = lineage.emit(&etl_lineage::RunEvent::new(
        etl_lineage::EventType::Start,
        &lineage_ctx,
        etl_lineage::EventSpec {
            event_time_unix: config.discovered_at,
            nominal_start_unix: config.discovered_at,
            inputs: inputs.clone(),
            outputs: outputs.clone(),
            ..Default::default()
        },
    )) {
        eprintln!("warning: could not write lineage START event: {e}");
    }

    match run_pipeline_inner(host, config, ctx, provider, &mut monitor) {
        Ok(run) => {
            // COMPLETE: the sealed receipt's manifest id + run
            // version, the monitor report verbatim. No contracts: the
            // pipeline receipt carries none (the monitor's schema
            // pillar says uncontracted), so the facet is omitted
            // rather than invented.
            let complete_ctx = etl_lineage::RunContext::new(
                "etl-pipeline",
                &config.run_id,
                None,
                run.receipt.run_version.clone(),
            );
            if let Err(e) = lineage.emit(&etl_lineage::RunEvent::new(
                etl_lineage::EventType::Complete,
                &complete_ctx,
                etl_lineage::EventSpec {
                    event_time_unix: config.discovered_at,
                    nominal_start_unix: config.discovered_at,
                    nominal_end_unix: Some(config.discovered_at),
                    inputs,
                    outputs,
                    manifest_id: Some(&run.receipt.manifest_id),
                    monitors: Some(&run.monitors),
                    ..Default::default()
                },
            )) {
                eprintln!("warning: could not write lineage COMPLETE event: {e}");
            }
            Ok(run)
        }
        Err(e) => {
            // FAIL, best-effort: the partial monitor report is real
            // data (the stages that completed), so it rides along.
            let partial = monitor.report();
            lineage.emit_best_effort(&etl_lineage::RunEvent::new(
                etl_lineage::EventType::Fail,
                &lineage_ctx,
                etl_lineage::EventSpec {
                    event_time_unix: config.discovered_at,
                    nominal_start_unix: config.discovered_at,
                    nominal_end_unix: Some(config.discovered_at),
                    inputs,
                    outputs,
                    monitors: Some(&partial),
                    error_message: Some(&e.to_string()),
                    ..Default::default()
                },
            ));
            Err(e)
        }
    }
}

/// Scan parameters resolved from `[sources]` manifests (E10): the
/// driver builds its custody ScanConfig from these instead of the
/// code-constructed [`PipelineConfig`] scan fields.
#[derive(Debug, Clone)]
pub struct SourceScan {
    /// Resolved scan root (the manifest's `location`, resolved
    /// against the manifest file's parent).
    pub root: PathBuf,
    pub include_extensions: Vec<String>,
    pub exclude_dirs: Vec<String>,
    pub max_depth: usize,
    /// The source manifest's name.
    pub source_name: String,
    /// The dataset the source feeds.
    pub dataset: String,
    /// The contract governing the dataset's records.
    pub contract: etl_sources::ContractRef,
}

/// Resolve `[sources]` manifests into scan parameters, or `None`
/// when no manifests are configured (the fallback: the caller keeps
/// its code-constructed config).
///
/// The driver runs one directory scan per run, so exactly one
/// manifest of kind `directory` is required: zero manifests is the
/// fallback, two or more is an error, and a `file`/`http` manifest
/// is an error — those kinds need a fetch-then-land path the driver
/// does not have yet (fetch the manifest with `etl-sources` and land
/// the items under a directory the driver scans, or wait for the
/// fetch-lane follow-up). Every manifest is lint-gated on load
/// (see [`etl_sources::load_sources`]), so an invalid manifest
/// fails the run before any stage starts.
pub fn resolve_source_scan(
    sources: &etl_sources::SourcesConfig,
    config_dir: &Path,
) -> Result<Option<SourceScan>, PipelineError> {
    if sources.manifests.is_empty() {
        return Ok(None);
    }
    let loaded = etl_sources::load_sources(sources, config_dir)
        .map_err(|e| PipelineError::Sources(e.to_string()))?;
    if loaded.len() != 1 {
        let names: Vec<String> = loaded.iter().map(|l| l.manifest.name.clone()).collect();
        return Err(PipelineError::Sources(format!(
            "{} manifests configured ({}); a run is driven by exactly one directory manifest",
            loaded.len(),
            names.join(", ")
        )));
    }
    let only = match loaded.into_iter().next() {
        Some(l) => l,
        None => {
            return Err(PipelineError::Sources(
                "no manifests loaded".to_string(),
            ));
        }
    };
    let manifest = &only.manifest;
    if manifest.kind != etl_sources::SourceKind::Directory {
        return Err(PipelineError::Sources(format!(
            "manifest \"{}\" is kind \"{}\" (only kind \"directory\" drives a run)",
            manifest.name,
            manifest.kind.as_str()
        )));
    }
    let location = PathBuf::from(&manifest.location);
    let root = if location.is_absolute() {
        location
    } else {
        only.dir.join(location)
    };
    Ok(Some(SourceScan {
        root,
        include_extensions: manifest.options.include_extensions.clone(),
        exclude_dirs: manifest.options.exclude_dirs.clone(),
        max_depth: manifest
            .options
            .max_depth
            .unwrap_or(etl_sources::DEFAULT_MAX_DEPTH),
        source_name: manifest.name.clone(),
        dataset: manifest.output.dataset.clone(),
        contract: manifest.output.contract.clone(),
    }))
}

/// Run the pipeline driven by `[sources]` manifests (E10): when
/// `sources` lists manifests, the custody scan comes from them
/// ([`resolve_source_scan`]); when it lists none, this is exactly
/// [`run_pipeline`] on the code-constructed config — no behavior
/// change for existing callers.
///
/// `config_dir` is the directory the config file lives in: relative
/// manifest paths resolve against it (absolute paths pass through).
/// The manifest's scan replaces only the scan fields
/// (`source_root`, `include_extensions`, `exclude_dirs`,
/// `max_depth`); every other field (run dir, DB, model, batching)
/// still comes from `config`.
pub fn run_pipeline_with_sources(
    host: &Arc<Host>,
    config: &PipelineConfig,
    ctx: &CallContext,
    provider: &dyn EmbedProvider,
    sources: &etl_sources::SourcesConfig,
    config_dir: &Path,
) -> Result<PipelineRun, PipelineError> {
    match resolve_source_scan(sources, config_dir)? {
        None => run_pipeline(host, config, ctx, provider),
        Some(scan) => {
            let mut effective = config.clone();
            effective.source_root = scan.root;
            effective.include_extensions = scan.include_extensions;
            effective.exclude_dirs = scan.exclude_dirs;
            effective.max_depth = scan.max_depth;
            run_pipeline(host, &effective, ctx, provider)
        }
    }
}

/// The stage driver: custody → parse → extract → embed → stage →
/// guard, then seal the pipeline receipt. The monitor is
/// caller-owned ([`run_pipeline`] keeps it so a failed run still
/// reports its partial verdicts); the driver feeds it and finishes
/// it on success.
fn run_pipeline_inner(
    host: &Arc<Host>,
    config: &PipelineConfig,
    ctx: &CallContext,
    provider: &dyn EmbedProvider,
    monitor: &mut Monitor,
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
    // C7 transition gate: custody→parse. A doc that fails the shape
    // check aborts the run — custody lied about its output.
    for d in &docs {
        validate_source_doc_for_parse(d)?;
    }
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
    // C7 transition gate: parse→extract.
    for c in &chunks {
        validate_chunk_for_extract(c)?;
    }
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
    // C7 transition gate: parse→embed (the idempotency filter does not
    // mutate chunks, but the handoff is validated at its own boundary
    // regardless — the gate names the transition that rejected it).
    for c in &chunks_to_embed {
        validate_chunk_for_embed(c)?;
    }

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
    // C7 transition gate: embed→stage. An ill-formed item aborts the
    // run before any DB write — bad data never lands (Checkpoint-halt
    // behavior at the driver's last handoff).
    for item in &items {
        validate_stage_item_for_stage(item)?;
    }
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
        partition_docs(&custody, &parse, &embed, &stage, &chunks)?;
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

    let run = PipelineRun {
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
    };
    // Signed run digest (B5): digest.txt + digest.json in the run
    // dir, next to the run's other outputs. Written at run completion,
    // after the receipt is sealed — the digest binds to the sealed
    // manifest id, so it must come last.
    write_run_digest(&config.run_dir, &run)?;
    Ok(run)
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
    // Least privilege (D7): read through the StageDb method — the
    // pipeline never sees a raw Connection.
    let stored = db.stored_source_hashes(&ids)?;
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
) -> Result<((u64, u64, u64, u64), Vec<String>), PipelineError> {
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
    // One quarantine reason per quarantined doc. This IS triggerable
    // (C9): `quarantined` counts the deduped HashSet, but reasons push
    // one per custody entry, so duplicate-URI quarantines mismatch —
    // a typed AccountingMismatch, never a debug_assert panic.
    if quarantine_reasons.len() as u64 != quarantined {
        return Err(PipelineError::AccountingMismatch(format!(
            "quarantine reasons {} != quarantined docs {quarantined}",
            quarantine_reasons.len()
        )));
    }
    Ok(((indexed, skipped, quarantined, failed), quarantine_reasons))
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

/// The signed run digest (B5): what landed, what was rejected, and
/// what to do next — built from the run's own sealed receipts and its
/// five-pillar monitor report (reused as-is, never recomputed).
/// Sealed by the run's EXISTING seal: the digest binds to the sealed
/// pipeline receipt's `manifest_id` and carries its own receipt-style
/// content hash (`digest_id`, see `etl-digest`).
///
/// Rejections are doc-level, matching the partition and the quality
/// pillar by construction: quarantined docs (reasons from the
/// monitor's quality details — one per quarantined doc, the single
/// source) plus failed docs (most common embed-failure reason).
/// This path writes no quarantine file — the reasons in the digest
/// are the audit trail — so `rejects_file` is `None`. Chunk-level
/// embed quarantines stay in `run_summary` (`embed_quarantined`);
/// folding chunk counts into a doc-level total would misstate it.
pub fn run_digest(run: &PipelineRun) -> RunDigest {
    let stages: Vec<StageCount> = run
        .receipt
        .receipts
        .iter()
        .map(|r| StageCount {
            stage: r.stage.clone(),
            records_in: r.records_in,
            records_out: r.records_out,
            // Custody's input is the filesystem, not records (in 0);
            // every other stage's in/out are the same unit.
            comparable: r.records_in > 0,
        })
        .collect();
    let landed = vec![
        LandedCount { label: "docs discovered".to_string(), count: run.custody.discovered },
        LandedCount { label: "docs indexed".to_string(), count: run.docs_indexed },
        LandedCount { label: "docs skipped".to_string(), count: run.docs_skipped },
        LandedCount { label: "chunks".to_string(), count: run.parse.chunks_total },
        LandedCount { label: "entities".to_string(), count: run.extract.entities.len() as u64 },
        LandedCount { label: "triples".to_string(), count: run.extract.triples.len() as u64 },
        LandedCount { label: "embedded".to_string(), count: run.embed.outcomes.len() as u64 },
        LandedCount { label: "staged".to_string(), count: run.stage.outcomes.len() as u64 },
    ];
    // Quarantine reasons: the monitor's quality details, one per
    // quarantined doc (partition_docs is the single source — the
    // counts sum to docs_quarantined exactly).
    let mut rejections: Vec<Rejection> = Vec::new();
    if let Some(reasons) = run.monitors.pillars.quality.details.get("reasons") {
        if let Some(map) = reasons.as_object() {
            for (reason, count) in map {
                if let Some(n) = count.as_u64() {
                    rejections.push(Rejection { reason: reason.clone(), count: n });
                }
            }
        }
    }
    // Failed docs: the most common embed-failure reason, counted in
    // docs (the partition's unit), not chunks.
    if run.docs_failed > 0 {
        let mut by_reason: HashMap<&str, u64> = HashMap::new();
        for f in &run.embed.failed {
            *by_reason.entry(f.reason.as_str()).or_default() += 1;
        }
        let top = by_reason
            .iter()
            .max_by(|(ra, ca), (rb, cb)| ca.cmp(cb).then(rb.cmp(ra)))
            .map(|(r, _)| *r)
            .unwrap_or("unknown embed failure");
        rejections.push(Rejection {
            reason: format!("embed failed: {top}"),
            count: run.docs_failed,
        });
    }
    RunDigest::seal(DigestInput {
        run_id: run.receipt.run_id.clone(),
        manifest_id: run.receipt.manifest_id.clone(),
        manifest_valid: run.receipt.verify(),
        stages,
        landed,
        rejected_total: run.docs_quarantined + run.docs_failed,
        rejections,
        rejects_file: None,
        monitors: Some(run.monitors.clone()),
    })
}

/// Write the digest twins (`digest.txt` + `digest.json`) into `dir`
/// and return the sealed digest.
pub fn write_run_digest(
    dir: &std::path::Path,
    run: &PipelineRun,
) -> Result<RunDigest, PipelineError> {
    let digest = run_digest(run);
    etl_digest::write_digest(dir, &digest)
        .map_err(|e| PipelineError::Io(format!("write digest in {}: {e}", dir.display())))?;
    Ok(digest)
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

    // Strict parsing (C6): PipelineConfig is Deserialize so a run
    // config file parses into it; unknown keys error at parse time
    // and missing required fields error.

    fn valid_pipeline_json() -> serde_json::Value {
        serde_json::json!({
            "run_dir": "/tmp/r",
            "source_root": "/tmp/s",
            "include_extensions": ["md"],
            "exclude_dirs": [],
            "max_depth": 8,
            "discovered_at": 0,
            "run_id": "run-001",
            "db_path": "/tmp/x.sqlite",
            "model": "nvidia/nemotron-3.5-embed-1b",
            "model_config": "nemotron-3.5-embed-1b/passage/float32",
            "created_at": "",
            "embed_batch_size": 24,
            "embed_max_attempts": 3,
            "base_backoff_ms": 100,
            "max_backoff_ms": 10000,
            "max_items": 100
        })
    }

    #[test]
    fn pipeline_config_strict_parse() {
        let cfg: PipelineConfig =
            serde_json::from_value(valid_pipeline_json()).expect("valid config parses");
        assert_eq!(cfg.run_id, "run-001");
        assert_eq!(cfg.model, "nvidia/nemotron-3.5-embed-1b");
        assert!(cfg.fail_after_stage.is_none());
    }

    #[test]
    fn pipeline_config_rejects_unknown_key() {
        let mut v = valid_pipeline_json();
        v["modle"] = serde_json::json!("x");
        let err = serde_json::from_value::<PipelineConfig>(v).unwrap_err();
        assert!(err.to_string().contains("unknown field"), "got: {err}");
    }

    #[test]
    fn pipeline_config_rejects_missing_field() {
        let mut v = valid_pipeline_json();
        v.as_object_mut().unwrap().remove("max_items");
        let err = serde_json::from_value::<PipelineConfig>(v).unwrap_err();
        assert!(err.to_string().contains("missing field"), "got: {err}");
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

    // E10 [sources] driver wiring: resolve_source_scan +
    // run_pipeline_with_sources. The proof manifest is E7's
    // etl-sources/manifests/corpus-md.yaml (a directory source over
    // the in-tree corpus-inputs, one .jsonl file).

    fn proof_manifest_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../etl-sources/manifests/corpus-md.yaml")
    }

    fn sources_with(manifests: Vec<PathBuf>) -> etl_sources::SourcesConfig {
        etl_sources::SourcesConfig { manifests }
    }

    #[test]
    fn resolve_source_scan_reads_the_proof_manifest() {
        let scan = resolve_source_scan(
            &sources_with(vec![proof_manifest_path()]),
            Path::new("."),
        )
        .expect("proof manifest resolves")
        .expect("one manifest configured, so Some");
        assert_eq!(scan.source_name, "corpus-inputs");
        assert_eq!(scan.dataset, "chimney-corpus");
        assert_eq!(scan.contract.name, "file");
        assert_eq!(scan.contract.version, "1.0.0");
        assert_eq!(scan.include_extensions, vec!["jsonl".to_string()]);
        assert!(scan.exclude_dirs.is_empty());
        assert_eq!(scan.max_depth, 8);
        // The root is the manifest's location resolved against the
        // manifest file's parent: the in-tree corpus-inputs dir.
        assert!(scan.root.is_dir(), "scan root exists: {}", scan.root.display());
        assert!(
            scan.root.join("hypertimeline-sample.jsonl").is_file(),
            "scan root holds the sample corpus: {}",
            scan.root.display()
        );
    }

    #[test]
    fn resolve_source_scan_empty_is_the_fallback() {
        let scan = resolve_source_scan(&sources_with(vec![]), Path::new("."))
            .expect("empty sources resolve");
        assert!(scan.is_none(), "no manifests configured means fallback");
    }

    #[test]
    fn resolve_source_scan_rejects_multi_file_and_missing() {
        // Two manifests: the driver runs one scan per run.
        let dir = unique_temp_dir("sources-multi");
        let corpus = dir.join("corpus");
        std::fs::create_dir_all(&corpus).unwrap();
        std::fs::write(corpus.join("a.md"), b"# a\n").unwrap();
        let yaml = |name: &str| {
            format!(
                "version: 1\nname: {name}\nkind: directory\nlocation: corpus\nschedule: once\noptions:\n  include_extensions: [md]\noutput:\n  dataset: d-{name}\n  contract:\n    name: file\n    version: 1.0.0\n"
            )
        };
        std::fs::write(dir.join("one.yaml"), yaml("one")).unwrap();
        std::fs::write(dir.join("two.yaml"), yaml("two")).unwrap();
        let err = resolve_source_scan(
            &sources_with(vec![dir.join("one.yaml"), dir.join("two.yaml")]),
            Path::new("."),
        )
        .unwrap_err();
        assert!(matches!(err, PipelineError::Sources(_)), "{err:?}");
        assert!(err.to_string().contains("2 manifests"), "{err}");
        assert!(err.to_string().contains("Fix:"), "{err}");

        // A file-kind manifest: no fetch-then-land path in the driver.
        let file_yaml = "version: 1\nname: single\nkind: file\nlocation: corpus/a.md\nschedule: once\noutput:\n  dataset: d-single\n  contract:\n    name: file\n    version: 1.0.0\n";
        std::fs::write(dir.join("file.yaml"), file_yaml).unwrap();
        let err = resolve_source_scan(
            &sources_with(vec![dir.join("file.yaml")]),
            Path::new("."),
        )
        .unwrap_err();
        assert!(matches!(err, PipelineError::Sources(_)), "{err:?}");
        assert!(err.to_string().contains("kind \"file\""), "{err}");

        // A missing manifest file fails before any stage starts.
        let err = resolve_source_scan(
            &sources_with(vec![dir.join("no-such.yaml")]),
            Path::new("."),
        )
        .unwrap_err();
        assert!(matches!(err, PipelineError::Sources(_)), "{err:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_driven_run_end_to_end_with_proof_manifest() {
        // The config points at the 2-file fixture; the proof manifest
        // points at corpus-inputs (1 .jsonl file). discovered == 1
        // proves the manifest — not the code config — drove the scan.
        //
        // Honest outcome: the sample JSONL quarantines at parse — the
        // u1 format registry has no 'jsonl' format, so the doc
        // quarantines before u2 format detection even runs
        // ("unregistered format 'jsonl'"). So this run stages
        // nothing: the wiring is proven by the scan, the receipt,
        // the digest, and the lineage — and the staged-outputs path
        // is proven by the markdown-manifest test below.
        let run_dir = unique_temp_dir("sources-e2e");
        let src = fixture_corpus(&run_dir);
        let config = test_config(&run_dir, &src, "pipe-src-1");
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let provider = FakeProvider::new(8);
        let _guard = CwdGuard::enter(&run_dir);
        let run = run_pipeline_with_sources(
            &host,
            &config,
            &organelle_core_adapter::flow_context(),
            &provider,
            &sources_with(vec![proof_manifest_path()]),
            Path::new("."),
        )
        .expect("manifest-driven pipeline runs");
        assert_eq!(run.custody.discovered, 1, "the manifest's corpus has one file");
        assert_eq!(run.docs_quarantined, 1, "the JSONL quarantines at parse (u1: unregistered format)");
        assert_eq!(run.parse.quarantined_docs.len(), 1);
        assert!(
            run.parse.quarantined_docs[0].reason.contains("unregistered format 'jsonl'"),
            "quarantine reason: {}",
            run.parse.quarantined_docs[0].reason
        );
        assert_eq!(run.parse.chunks_total, 0, "a quarantined doc yields no chunks");
        assert!(run.stage.outcomes.is_empty(), "nothing staged from a quarantined doc");
        assert!(run.accounting_holds(), "pipeline accounting holds");
        assert!(run.receipt.verify(), "pipeline receipt verifies");
        assert_eq!(run.receipt.receipts.len(), 6);
        assert!(run.guard.failed().is_empty(), "no guard check failed: {:?}", run.guard.failed());
        drop(_guard);
        // The digest twins exist in the run dir, and the lineage
        // input names the manifest's corpus, not the code config's.
        assert!(run_dir.join("digest.json").is_file(), "digest written");
        let digest: Value = serde_json::from_str(
            &std::fs::read_to_string(run_dir.join("digest.json")).expect("digest.json reads"),
        )
        .expect("digest.json parses");
        assert_eq!(digest["rejected_total"], 1, "the digest reports the quarantine");
        let events = etl_lineage::read_events(&run_dir.join("openlineage.jsonl"))
            .expect("lineage file written");
        assert_eq!(events.len(), 2, "one START + one COMPLETE");
        let input_name = events[0]["inputs"][0]["name"].as_str().unwrap_or("");
        assert!(
            input_name.contains("corpus-inputs"),
            "lineage input names the manifest corpus: {input_name}"
        );
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn manifest_driven_run_stages_outputs_from_markdown_manifest() {
        // The staged-outputs half of the e2e: a manifest written as
        // YAML only (no Rust) over a markdown corpus drives a run
        // that embeds and stages rows. The config's code scan points
        // at an empty dir, so every discovered doc came from the
        // manifest.
        let run_dir = unique_temp_dir("sources-md-e2e");
        let corpus = run_dir.join("corpus");
        std::fs::create_dir_all(&corpus).unwrap();
        // Long enough to clear the u7 quality bar (score =
        // 0.5*non-ws-ratio + 0.5*min(chars/200, 1) >= 0.5): the
        // 34-char version of these texts scored 0.495 and
        // quarantined every chunk. Same content shape as the clean
        // fixture, with real prose length.
        std::fs::write(
            corpus.join("one.md"),
            "# One\n\nText about Rust and graphs and pipelines and evidence, with enough words to clear the quality bar.\n",
        )
        .unwrap();
        std::fs::write(
            corpus.join("two.md"),
            "# Two\n\nMore text about pipelines and evidence and deterministic receipts, long enough to pass quality.\n",
        )
        .unwrap();
        let yaml = "version: 1\nname: md-corpus\nkind: directory\nlocation: corpus\nschedule: once\noptions:\n  include_extensions: [md]\n  max_depth: 1\noutput:\n  dataset: md-dataset\n  contract:\n    name: file\n    version: 1.0.0\n";
        let manifest_path = run_dir.join("md.yaml");
        std::fs::write(&manifest_path, yaml).unwrap();
        // Empty code-config corpus: the run must find nothing from it.
        let empty = run_dir.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        let config = test_config(&run_dir, &empty, "pipe-src-md");
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let provider = FakeProvider::new(8);
        let _guard = CwdGuard::enter(&run_dir);
        let run = run_pipeline_with_sources(
            &host,
            &config,
            &organelle_core_adapter::flow_context(),
            &provider,
            &sources_with(vec![manifest_path]),
            Path::new("."),
        )
        .expect("manifest-driven pipeline runs");
        assert_eq!(run.custody.discovered, 2, "both markdown docs came from the manifest");
        assert_eq!(run.docs_quarantined, 0, "markdown parses clean");
        assert!(run.parse.chunks_total > 0, "chunks produced");
        assert!(!run.embed.outcomes.is_empty(), "embeddings produced");
        assert!(!run.stage.outcomes.is_empty(), "rows staged");
        assert!(run.accounting_holds(), "pipeline accounting holds");
        assert!(run.receipt.verify(), "pipeline receipt verifies");
        assert!(run.guard.failed().is_empty(), "no guard check failed: {:?}", run.guard.failed());
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn no_manifests_falls_back_to_code_config() {
        // run_pipeline_with_sources with an empty [sources] section
        // is exactly run_pipeline: the 2-file fixture is discovered
        // from the code-constructed config.
        let run_dir = unique_temp_dir("sources-fallback");
        let src = fixture_corpus(&run_dir);
        let config = test_config(&run_dir, &src, "pipe-src-fb");
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let provider = FakeProvider::new(8);
        let _guard = CwdGuard::enter(&run_dir);
        let run = run_pipeline_with_sources(
            &host,
            &config,
            &organelle_core_adapter::flow_context(),
            &provider,
            &sources_with(vec![]),
            Path::new("."),
        )
        .expect("fallback pipeline runs");
        assert_eq!(run.custody.discovered, 2, "code config discovers the fixture");
        assert!(run.accounting_holds());
        assert!(run.receipt.verify());
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    // D3 lineage tests: a fixture run emits START + COMPLETE with a
    // matching runId; a failing run emits START + FAIL. The events
    // land in openlineage.jsonl next to the digest, and validate
    // against the OpenLineage shape.

    #[test]
    fn lineage_start_complete_on_success() {
        let run_dir = unique_temp_dir("lineage-ok");
        let src = fixture_clean_corpus(&run_dir);
        let config = test_config(&run_dir, &src, "pipe-lin-1");
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let provider = FakeProvider::new(8);
        let _guard = CwdGuard::enter(&run_dir);
        let run = run_pipeline(&host, &config, &organelle_core_adapter::flow_context(), &provider)
            .expect("pipeline runs");
        drop(_guard);
        let events = etl_lineage::read_events(&run_dir.join("openlineage.jsonl"))
            .expect("lineage file written");
        assert_eq!(events.len(), 2, "one START + one COMPLETE");
        assert_eq!(events[0]["eventType"], "START");
        assert_eq!(events[1]["eventType"], "COMPLETE");
        assert_eq!(events[0]["run"]["runId"], events[1]["run"]["runId"]);
        assert_eq!(
            events[0]["run"]["runId"],
            etl_lineage::run_uuid("pipe-lin-1")
        );
        assert_eq!(events[1]["job"]["name"], "etl-pipeline");
        // COMPLETE references the sealed receipt + its run version,
        // and reuses the monitor report verbatim.
        assert_eq!(
            events[1]["runFacets"]["lucidota_run"]["manifest_id"],
            run.receipt.manifest_id
        );
        assert_eq!(
            events[1]["runFacets"]["lucidota_run_version"]["run_version"]["commit"],
            run.receipt.run_version.commit
        );
        assert_eq!(
            events[1]["runFacets"]["lucidota_monitors"]["worst"],
            match run.monitors.worst {
                etl_monitor::Status::Ok => "ok",
                etl_monitor::Status::Warn => "warn",
                etl_monitor::Status::Fail => "fail",
            }
        );
        // No contracts facet: the pipeline run carries none.
        assert!(events[1]["runFacets"]["lucidota_contracts"].is_null());
        // Datasets: the corpus in, the working DB out.
        assert_eq!(events[1]["inputs"][0]["namespace"], "file");
        assert_eq!(events[1]["outputs"][0]["namespace"], "sqlite");
        for e in &events {
            assert!(etl_lineage::validate_event_json(e).is_ok(), "{e}");
        }
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn lineage_start_fail_on_injected_crash() {
        let run_dir = unique_temp_dir("lineage-fail");
        let src = fixture_corpus(&run_dir);
        let mut config = test_config(&run_dir, &src, "pipe-lin-2");
        config.fail_after_stage = Some("parse".to_string());
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let provider = FakeProvider::new(8);
        let _guard = CwdGuard::enter(&run_dir);
        let err = run_pipeline(&host, &config, &organelle_core_adapter::flow_context(), &provider)
            .unwrap_err();
        assert!(matches!(err, PipelineError::InjectedCrash(_)), "{err}");
        drop(_guard);
        let events = etl_lineage::read_events(&run_dir.join("openlineage.jsonl"))
            .expect("lineage file written");
        assert_eq!(events.len(), 2, "one START + one FAIL");
        assert_eq!(events[0]["eventType"], "START");
        assert_eq!(events[1]["eventType"], "FAIL");
        assert_eq!(events[0]["run"]["runId"], events[1]["run"]["runId"]);
        // The FAIL names the crash, and carries the partial monitor
        // report (custody recorded; parse crashed before its stage
        // was recorded — crash_check runs before record_stage).
        let msg = events[1]["runFacets"]["errorMessage"]["message"]
            .as_str()
            .expect("FAIL carries an error message");
        assert!(msg.contains("parse"), "{msg}");
        let stages = events[1]["runFacets"]["lucidota_monitors"]["pillars"]["lineage"]
            ["details"]["stages_executed"]
            .as_array()
            .expect("partial monitor report rides on FAIL");
        assert_eq!(stages, &vec!["custody"]);
        // A failed run seals nothing: no manifest id.
        assert!(events[1]["runFacets"]["lucidota_run"]["manifest_id"].is_null());
        for e in &events {
            assert!(etl_lineage::validate_event_json(e).is_ok(), "{e}");
        }
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    // C7 transition-gate tests: the validators are pure, so every
    // invalid shape is asserted directly against them (an invalid
    // record can only arise from a stage lying about its output, which
    // the driver cannot inject — the gate wiring is exercised by the
    // e2e tests above, which still pass with the gates live).

    fn valid_doc() -> organelle_contracts::SourceDoc {
        organelle_contracts::SourceDoc {
            source_id: "s1".into(),
            uri: "file:///x.md".into(),
            content_hash: "ab".repeat(32),
            landed_path: "/cas/x.md".into(),
            discovered_at: 1_763_000_000,
        }
    }

    fn valid_chunk() -> Chunk {
        Chunk {
            chunk_id: "c1".into(),
            source_id: "s1".into(),
            text: "hello world".into(),
            byte_range: (0, 11),
            chunk_size: 2000,
        }
    }

    fn valid_item() -> StageItem {
        StageItem {
            embedding: organelle_contracts::Embedding {
                chunk_id: "c1".into(),
                vector_id: "m/p/passage/float32:abcd".into(),
                dimensions: 2,
                vector: vec![0.1, 0.2],
            },
            text: "hello world".into(),
            source_id: "s1".into(),
            source_hash: "ab".repeat(32),
        }
    }

    #[test]
    fn c7_valid_records_pass_every_transition() {
        assert!(validate_source_doc_for_parse(&valid_doc()).is_ok());
        assert!(validate_chunk_for_extract(&valid_chunk()).is_ok());
        assert!(validate_chunk_for_embed(&valid_chunk()).is_ok());
        assert!(validate_stage_item_for_stage(&valid_item()).is_ok());
    }

    #[test]
    fn c7_empty_source_doc_fields_rejected_at_custody_parse() {
        for (field, doc) in [
            (
                "source_id",
                organelle_contracts::SourceDoc { source_id: String::new(), ..valid_doc() },
            ),
            ("uri", organelle_contracts::SourceDoc { uri: String::new(), ..valid_doc() }),
            (
                "content_hash",
                organelle_contracts::SourceDoc {
                    content_hash: String::new(),
                    ..valid_doc()
                },
            ),
            (
                "landed_path",
                organelle_contracts::SourceDoc {
                    landed_path: String::new(),
                    ..valid_doc()
                },
            ),
        ] {
            let err = validate_source_doc_for_parse(&doc).unwrap_err();
            assert_eq!(
                err,
                BoundaryViolation::EmptyString { boundary: "pipeline:custody-parse", field }
            );
            assert_eq!(err.boundary(), "pipeline:custody-parse");
            assert!(err.to_string().starts_with("pipeline:custody-parse:"), "{err}");
            // The violation converts to the pipeline's hard error.
            let perr = PipelineError::from(err);
            assert!(
                matches!(perr, PipelineError::BoundaryViolation { boundary, .. }
                    if boundary == "pipeline:custody-parse"),
                "{perr}"
            );
        }
    }

    #[test]
    fn c7_invalid_chunks_rejected_at_both_parse_transitions() {
        let cases: Vec<(Chunk, &str)> = vec![
            (Chunk { chunk_id: String::new(), ..valid_chunk() }, "chunk_id"),
            (Chunk { source_id: String::new(), ..valid_chunk() }, "source_id"),
            (Chunk { text: String::new(), ..valid_chunk() }, "text"),
            (Chunk { chunk_size: 0, ..valid_chunk() }, "chunk_size"),
            (Chunk { byte_range: (11, 0), ..valid_chunk() }, "byte_range"),
        ];
        for (chunk, field) in cases {
            for (name, gate) in [
                (
                    "pipeline:parse-extract",
                    validate_chunk_for_extract as fn(&Chunk) -> Result<(), BoundaryViolation>,
                ),
                ("pipeline:parse-embed", validate_chunk_for_embed as fn(&Chunk) -> Result<(), BoundaryViolation>),
            ] {
                let err = gate(&chunk).unwrap_err();
                assert_eq!(err.boundary(), name);
                assert!(err.to_string().starts_with(name), "{err}");
                assert!(err.to_string().contains(field), "{err}");
            }
        }
        // Oversize text at the embed transition.
        let big = Chunk { text: "x".repeat(MAX_JSON_BYTES + 1), ..valid_chunk() };
        let err = validate_chunk_for_embed(&big).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::Oversize {
                boundary: "pipeline:parse-embed",
                field: "text",
                max: MAX_JSON_BYTES,
                ..
            }
        ));
    }

    #[test]
    fn c7_invalid_stage_items_rejected_at_embed_stage() {
        let mut bad = valid_item();
        bad.embedding.chunk_id.clear();
        let err = validate_stage_item_for_stage(&bad).unwrap_err();
        assert!(err.to_string().contains("embedding.chunk_id"), "{err}");
        assert!(err.to_string().starts_with("pipeline:embed-stage:"), "{err}");

        let mut bad = valid_item();
        bad.embedding.vector_id.clear();
        assert!(validate_stage_item_for_stage(&bad)
            .unwrap_err()
            .to_string()
            .contains("embedding.vector_id"));

        let mut bad = valid_item();
        bad.embedding.vector.clear();
        bad.embedding.dimensions = 0;
        let err = validate_stage_item_for_stage(&bad).unwrap_err();
        assert!(err.to_string().contains("empty vector"), "{err}");

        let mut bad = valid_item();
        bad.embedding.dimensions = 3;
        let err = validate_stage_item_for_stage(&bad).unwrap_err();
        assert!(err.to_string().contains("dimensions 3 != vector length 2"), "{err}");

        let mut bad = valid_item();
        bad.embedding.vector[0] = f32::NAN;
        let err = validate_stage_item_for_stage(&bad).unwrap_err();
        assert!(err.to_string().contains("non-finite"), "{err}");

        for (field, mut bad) in [
            ("text", valid_item()),
            ("source_id", valid_item()),
            ("source_hash", valid_item()),
        ] {
            match field {
                "text" => bad.text.clear(),
                "source_id" => bad.source_id.clear(),
                _ => bad.source_hash.clear(),
            }
            let err = validate_stage_item_for_stage(&bad).unwrap_err();
            assert_eq!(
                err,
                BoundaryViolation::EmptyString { boundary: "pipeline:embed-stage", field }
            );
        }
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

    // B5 signed digest: run_pipeline writes digest.txt + digest.json
    // into the run dir at completion; the digest shows the quarantine
    // the standard fixture genuinely produces, seals, and agrees
    // between its text and JSON twins.

    #[test]
    fn digest_on_standard_fixture_shows_the_quarantine() {
        let run_dir = unique_temp_dir("digest-dirty");
        let src = fixture_corpus(&run_dir);
        let config = test_config(&run_dir, &src, "pipe-digest-dirty");
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let provider = FakeProvider::new(8);
        let _guard = CwdGuard::enter(&run_dir);
        let run = run_pipeline(&host, &config, &organelle_core_adapter::flow_context(), &provider)
            .expect("pipeline runs");
        assert_eq!(run.docs_quarantined, 1, "fixture quarantines 1 of 2 docs");
        // The twins exist in the run dir.
        let text = std::fs::read_to_string(run_dir.join("digest.txt"))
            .expect("digest.txt written at run completion");
        let json_text = std::fs::read_to_string(run_dir.join("digest.json"))
            .expect("digest.json written at run completion");
        let json: Value = serde_json::from_str(&json_text).expect("digest.json parses");
        // The quarantine is in the digest, with its real reason.
        assert_eq!(json["rejected_total"], 1);
        assert_eq!(json["rejections"].as_array().expect("reasons").len(), 1);
        assert!(
            json["rejections"][0]["reason"]
                .as_str()
                .unwrap_or("")
                .contains("no content markers"),
            "reason: {}",
            json["rejections"][0]["reason"]
        );
        assert_eq!(json["rejections"][0]["count"], 1);
        assert_eq!(json["landed"][0]["label"], "docs discovered");
        assert_eq!(json["landed"][0]["count"], 2);
        assert_eq!(json["landed"][1]["label"], "docs indexed");
        assert_eq!(json["landed"][1]["count"], 1);
        // The digest is sealed by the run's seal: bound to the sealed
        // manifest id, and its own content hash verifies.
        assert_eq!(json["manifest_id"], run.receipt.manifest_id);
        assert_eq!(json["manifest_valid"], true);
        assert!(RunDigest::verify_json(&json), "digest seal verifies");
        assert_eq!(json["worst"], "fail");
        assert_eq!(json["monitors"]["pillars"]["quality"]["status"], "fail");
        // The text twin shows the same quarantine, and the twins agree.
        assert!(text.contains("total rejected: 1"), "{text}");
        assert!(text.contains("unknown (no content markers) (x1)"), "{text}");
        assert!(text.contains("docs discovered: 2"), "{text}");
        assert!(text.contains("docs indexed: 1"), "{text}");
        assert!(
            etl_digest::verify_twins(&text, &json),
            "text and JSON twins must carry the same numbers:\n{text}"
        );
        // Next steps name the quarantine.
        assert!(
            json["next_steps"]
                .as_array()
                .expect("next steps")
                .iter()
                .any(|s| s.as_str().unwrap_or("").contains("1 record rejected")),
            "next steps: {}",
            json["next_steps"]
        );
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn digest_on_clean_run_shows_zero_rejections() {
        let run_dir = unique_temp_dir("digest-clean");
        let src = fixture_clean_corpus(&run_dir);
        let config = test_config(&run_dir, &src, "pipe-digest-clean");
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let provider = FakeProvider::new(8);
        let _guard = CwdGuard::enter(&run_dir);
        let run = run_pipeline(&host, &config, &organelle_core_adapter::flow_context(), &provider)
            .expect("pipeline runs");
        assert_eq!(run.docs_quarantined, 0, "clean fixture quarantines nothing");
        let text = std::fs::read_to_string(run_dir.join("digest.txt")).expect("digest.txt");
        let json: Value = serde_json::from_str(
            &std::fs::read_to_string(run_dir.join("digest.json")).expect("digest.json"),
        )
        .expect("digest.json parses");
        assert_eq!(json["rejected_total"], 0);
        assert_eq!(json["rejections"].as_array().expect("reasons").len(), 0);
        assert_eq!(json["landed"][1]["count"], 2, "both docs indexed");
        assert!(RunDigest::verify_json(&json), "clean digest seal verifies");
        assert!(text.contains("total rejected: 0"), "{text}");
        assert!(
            text.contains("none — nothing was rejected or quarantined"),
            "{text}"
        );
        assert!(
            etl_digest::verify_twins(&text, &json),
            "clean twins must agree:\n{text}"
        );
        // No quarantine next step on a clean run (the schema WARN step
        // is still there — no contract in force — which is honest).
        assert!(
            !json["next_steps"]
                .as_array()
                .expect("next steps")
                .iter()
                .any(|s| s
                    .as_str()
                    .unwrap_or("")
                    .contains("quarantined")),
            "next steps: {}",
            json["next_steps"]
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

    // C9 partition fixtures: partition_docs only reads the outcome /
    // quarantine vectors, so the runs are empty except for the
    // quarantine records under test. Receipts are sealed empty.
    fn partition_custody(
        quarantined: Vec<etl_custody::flow::QuarantineRecord>,
    ) -> CustodyRun {
        CustodyRun {
            outcomes: vec![],
            quarantined,
            receipt: etl_custody::CustodyReceipt::seal("t", vec![], 0),
            discovered: 0,
        }
    }

    fn partition_parse() -> ParseRun {
        ParseRun {
            outcomes: vec![],
            quarantined_docs: vec![],
            quarantined_chunks: vec![],
            receipt: etl_parse::ParseReceipt::seal("t", vec![], 0),
            docs_in: 0,
            chunks_total: 0,
        }
    }

    fn partition_embed() -> EmbedRun {
        EmbedRun {
            outcomes: vec![],
            quarantined: vec![],
            rejected: vec![],
            failed: vec![],
            receipt: etl_embed::EmbedReceipt::seal("t", vec![], 0),
            chunks_in: 0,
        }
    }

    fn partition_stage() -> StageRun {
        StageRun {
            outcomes: vec![],
            unchanged_skipped: vec![],
            write_counts: etl_stage::WriteCounts {
                embeddings_upserted: 0,
                fts_deleted: 0,
                fts_inserted: 0,
                fts_mappings_deleted: 0,
                fts_mappings_inserted: 0,
            },
            health: Value::Null,
            receipt: etl_stage::StageRunReceipt::seal("t", vec![], 0),
            items_in: 0,
            dry_run: false,
            checkpoint: (0, 0, 0),
        }
    }

    #[test]
    fn partition_balanced_quarantine_counts_ok() {
        let custody = partition_custody(vec![etl_custody::flow::QuarantineRecord {
            uri: "u1".to_string(),
            reason: "too big".to_string(),
        }]);
        let ((indexed, skipped, quarantined, failed), reasons) =
            partition_docs(&custody, &partition_parse(), &partition_embed(), &partition_stage(), &[])
                .expect("balanced partition");
        assert_eq!((indexed, skipped, quarantined, failed), (0, 0, 1, 0));
        assert_eq!(reasons, vec!["too big".to_string()]);
    }

    #[test]
    fn partition_duplicate_uri_quarantine_is_a_typed_error_not_a_panic() {
        // C9: the same URI quarantined twice counts once in the
        // deduped set but pushes two reasons — the old debug_assert_eq!
        // fired; now it is an AccountingMismatch.
        let custody = partition_custody(vec![
            etl_custody::flow::QuarantineRecord {
                uri: "u1".to_string(),
                reason: "too big".to_string(),
            },
            etl_custody::flow::QuarantineRecord {
                uri: "u1".to_string(),
                reason: "bad format".to_string(),
            },
        ]);
        let e = partition_docs(&custody, &partition_parse(), &partition_embed(), &partition_stage(), &[])
            .unwrap_err();
        assert!(matches!(e, PipelineError::AccountingMismatch(_)), "{e:?}");
        assert!(e.to_string().contains("quarantine reasons 2 != quarantined docs 1"), "{e}");
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_pipeline_errors() -> Vec<PipelineError> {
        vec![
            PipelineError::Custody(CustodyError::Io("io boom".to_string())),
            PipelineError::Parse(ParseError::Json("json boom".to_string())),
            PipelineError::Extract(ExtractError::Json("json boom".to_string())),
            PipelineError::Embed(EmbedError::Json("json boom".to_string())),
            PipelineError::Stage(StageError::Json("json boom".to_string())),
            PipelineError::Guard(GuardError::Json("json boom".to_string())),
            PipelineError::Db(etl_stage::DbError::Io("io boom".to_string())),
            PipelineError::HostCall { op: "sc.sign", detail: "boom".to_string() },
            PipelineError::Io("io boom".to_string()),
            PipelineError::InjectedCrash("parse".to_string()),
            PipelineError::AccountingMismatch("mismatch".to_string()),
            PipelineError::BoundaryViolation { boundary: "pipeline:parse-embed", reason: "empty chunk text".to_string() },
            PipelineError::Sources("2 manifests configured (a, b); a run is driven by exactly one directory manifest".to_string()),
        ]
    }

    #[test]
    fn pipeline_error_suggestion_present() {
        for e in all_pipeline_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn pipeline_error_display_has_fix() {
        for e in all_pipeline_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
