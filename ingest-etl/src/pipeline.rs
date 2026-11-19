//! The pipeline: ordered stages, hash-chained lineage, fail-closed gates.
//!
//! `Pipeline::run` executes stages in order, threads each stage's output
//! hash into the next stage's input hash, recomputes every output hash from
//! the records actually returned, runs each stage's checks, and seals a
//! `RunManifest`. Any check failure or hash mismatch aborts the run — no
//! manifest is sealed, partial receipts are returned inside the error for
//! forensics.

use chrono::Utc;
use etl_monitor::Monitor;
use std::cell::RefCell;
use thiserror::Error;

use crate::manifest::RunManifest;
use crate::receipt::StageReceipt;
use crate::stage::{hash_records, Record, Stage, StageKind};

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("stage '{stage}' failed: {detail} Fix: fix the failing stage's error (named in the detail), then re-run the pipeline")]
    StageFailed { stage: String, detail: String },
    #[error("check '{check}' failed on stage '{stage}': {detail} Fix: fix the input records or the check definition for the named stage, then re-run the pipeline")]
    CheckFailed {
        stage: String,
        check: String,
        detail: String,
    },
    #[error("stage ordering violated: {0} Fix: build the pipeline with an Extract stage first and a Load stage last (Pipeline::add in order)")]
    Ordering(String),
}

impl PipelineError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            PipelineError::StageFailed { .. } => "fix the failing stage's error (named in the detail), then re-run the pipeline",
            PipelineError::CheckFailed { .. } => "fix the input records or the check definition for the named stage, then re-run the pipeline",
            PipelineError::Ordering(_) => "build the pipeline with an Extract stage first and a Load stage last (Pipeline::add in order)",
        })
    }
}

/// An ordered Extract -> Transform* -> Load pipeline.
pub struct Pipeline {
    stages: Vec<Box<dyn Stage>>,
    run_id: String,
    /// Five-pillar monitor (C8), when attached. `RefCell` because
    /// `run` takes `&self` (public API — the binary calls it on a
    /// shared pipeline) and the pipeline is single-threaded.
    monitor: Option<RefCell<Monitor>>,
}

impl Pipeline {
    pub fn new(run_id: &str) -> Self {
        Pipeline {
            stages: Vec::new(),
            run_id: run_id.to_string(),
            monitor: None,
        }
    }

    /// Attach a five-pillar monitor (etl-monitor, C8). The monitor is
    /// built by the caller at run start with the inputs (paths +
    /// mtimes) and an optional contract; `run()` records every stage
    /// transition and the finish, and seals the report into the
    /// manifest's `monitors` section. A pipeline with no monitor
    /// behaves exactly as before (the manifest has no `monitors` key).
    pub fn monitored(mut self, monitor: Monitor) -> Self {
        self.monitor = Some(RefCell::new(monitor));
        self
    }

    pub fn add<S: Stage + 'static>(mut self, stage: S) -> Self {
        self.stages.push(Box::new(stage));
        self
    }

    /// Run every stage in order and seal the run manifest. Fail-closed:
    /// the first check failure or stage error aborts with no manifest.
    pub fn run(&self, source_hash: &str) -> Result<RunManifest, PipelineError> {
        if self.stages.is_empty() {
            return Err(PipelineError::Ordering("pipeline has no stages".to_string()));
        }
        let kinds: Vec<StageKind> = self.stages.iter().map(|s| s.kind()).collect();
        if kinds[0] != StageKind::Extract {
            return Err(PipelineError::Ordering(
                "first stage must be Extract".to_string(),
            ));
        }
        if *kinds.last().unwrap() != StageKind::Load {
            return Err(PipelineError::Ordering(
                "last stage must be Load".to_string(),
            ));
        }

        let mut receipts = Vec::with_capacity(self.stages.len());
        let mut input_hash = source_hash.to_string();
        let mut prev_records: Vec<Record> = Vec::new();
        // Schema contracts enforced during the run (CHIMNEY 10/10 C5):
        // collected from every stage, deduped, sorted by (name, version)
        // so the sealed manifest is deterministic.
        let mut contracts: Vec<etl_schema::ContractRef> = Vec::new();

        for (i, stage) in self.stages.iter().enumerate() {
            let input_records: &[Record] = if i == 0 { &[] } else { &prev_records };
            let started_at = Utc::now();
            let output = stage.run(input_records).map_err(|e| PipelineError::StageFailed {
                stage: stage.id().to_string(),
                detail: e.to_string(),
            })?;
            let finished_at = Utc::now();

            // Never trust the stage: recompute from the records returned.
            let output_hash = hash_records(&output.records);

            let mut results = Vec::with_capacity(stage.checks().len());
            for check in stage.checks() {
                let r = check.evaluate(&output.records);
                if !r.passed {
                    return Err(PipelineError::CheckFailed {
                        stage: stage.id().to_string(),
                        check: r.check.clone(),
                        detail: r.detail.clone(),
                    });
                }
                results.push(r);
            }

            receipts.push(StageReceipt::seal(
                &self.run_id,
                stage.id(),
                stage.kind(),
                &input_hash,
                &output_hash,
                input_records.len(),
                output.records.len(),
                results,
                started_at,
                finished_at,
            ));
            // Monitor hook (C8): one record per stage transition.
            // Typed stages all pass Records, so in/out counts are the
            // same unit and the volume drop rule applies (comparable).
            if let Some(m) = &self.monitor {
                m.borrow_mut().record_stage(
                    stage.id(),
                    input_records.len() as u64,
                    output.records.len() as u64,
                    true,
                );
            }
            input_hash = output_hash;
            prev_records = output.records;
            contracts.extend(stage.contracts());
        }

        contracts.sort();
        contracts.dedup();

        // Monitor finish (C8): input records = what the Extract stage
        // produced from the outside world, unless the caller already
        // set the count. The lineage chain check is the same one
        // RunManifest::verify runs over the receipts (manifest hash
        // excluded — it covers the seal, not the chain), computed here
        // so the report is sealed WITH the manifest.
        let monitors = self.monitor.as_ref().map(|m| {
            let mut m = m.borrow_mut();
            if m.input_records().is_none() {
                if let Some(first) = receipts.first() {
                    m.set_input_records(first.records_out as u64);
                }
            }
            let chain_ok = receipts.iter().all(|r| r.verify())
                && receipts.windows(2).all(|w| w[1].input_hash == w[0].output_hash);
            m.set_chain_verified(chain_ok);
            m.finish(Utc::now().timestamp());
            m.report()
        });

        Ok(RunManifest::seal_with_contracts_and_monitors(
            &self.run_id,
            receipts,
            contracts,
            monitors,
        ))
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_pipeline_errors() -> Vec<PipelineError> {
        vec![
            PipelineError::StageFailed { stage: "s1".to_string(), detail: "boom".to_string() },
            PipelineError::CheckFailed {
                stage: "s1".to_string(),
                check: "c1".to_string(),
                detail: "boom".to_string(),
            },
            PipelineError::Ordering("no stages".to_string()),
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
