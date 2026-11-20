//! etl-pipeline: the integrated pipeline driver (Phase F).
//!
//! Wires custody → parse → extract → embed → stage → guard over one
//! run dir + one working-DB copy, and seals a pipeline receipt over
//! the six stage receipts. Owns the cross-stage concerns no single
//! stage can:
//!
//! * **Idempotency filter (G1.3):** before embedding, the driver
//!   reads the staged `source_hash` per chunk id from the DB and
//!   EXCLUDES chunks already staged with a matching hash. Accepted
//!   vectors are never re-embedded (provider call count on a second
//!   run is zero). The filter count is recorded in the pipeline
//!   receipt — skipped work is accounted, not silent.
//! * **Guard evidence assembly:** the receipt chain (one receipt per
//!   stage, chained by manifest id), the doc-level partition counts
//!   (every discovered doc lands in exactly one bucket), the pipeline
//!   Batch, and the live-DB copy for the WO-140 backup step.
//! * **Crash injection (G1.4):** `fail_after_stage` aborts the run
//!   after a named stage (simulated crash for the restart gate).
//! * **Organelle registration:** `fc` (custody text landing) and
//!   `sc` (guard checkpoints) are registered register-if-absent, so
//!   a second run on the same host (double-ingest) does not fail on
//!   duplicate registration.
//!
//! Known gap (recorded, not hidden): if a source's content changes,
//! its new chunks get new ids (WO-061 includes source + text +
//! offsets) and the OLD chunk rows stay in the DB — stale-chunk
//! cleanup (applying u6 invalidation Batches to the DB) is future
//! work. Gate 1's corpus does not mutate between runs, so the gap
//! does not affect the gates.
//!
//! HARD RULE (INTEGRATION-NOTE.md §4): the pipeline binary MUST run
//! with CWD = the run directory (custody's `cas/` + `dedup_store.db`,
//! guard's WO-140 paths). `run_pipeline` fail-closes via custody's
//! CWD check on the first stage.

pub mod db;
pub mod embed_lane;
pub mod flow;
pub mod receipt;

pub use db::SqliteDoneSet;
pub use embed_lane::{
    run_embed_lane, DoneSetSource, EmbedLaneConfig, EmbedLaneRun,
    FbEmbedProviderFactory, MemoryDoneSet, PlanEmbedProvider, PlanProviderFactory,
};
pub use flow::{
    resolve_source_scan, run_digest, run_pipeline, run_pipeline_with_sources,
    validate_chunk_for_embed, validate_chunk_for_extract, validate_source_doc_for_parse,
    validate_stage_item_for_stage, write_run_digest, BoundaryViolation, PipelineConfig,
    PipelineError, PipelineRun, SourceScan,
};
pub use etl_digest::{verify_twins, RunDigest};
pub use etl_monitor::{Monitor, MonitorReport, Status as MonitorStatus};
pub use receipt::{PipelineReceipt, StageReceipt};
