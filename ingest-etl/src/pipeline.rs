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
    /// built by the caller at run start (run id, start timestamp,
    /// expected stage order, and optionally pre-recorded inputs);
    /// `run()` feeds it the rest — every stage transition (volume),
    /// the Extract stage's output records as run inputs with their
    /// mtimes when the caller recorded none (freshness), quarantine
    /// events from the thread-local sink (quality), the contracts
    /// the stages record (schema), and the receipt-chain check
    /// (lineage) — then seals the report into the manifest's
    /// `monitors` section. A pipeline with no monitor behaves
    /// exactly as before (the manifest has no `monitors` key). The
    /// collected contracts replace any contract the caller pre-set:
    /// the pipeline is the authority on what the run actually
    /// enforced.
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
        // The empty case returned above, so `last()` is Some here — but
        // a missing last stage is an Ordering error (C9), never a panic.
        if !matches!(kinds.last(), Some(StageKind::Load)) {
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
        // Quarantine events already fed to the monitor (C8ing): the
        // thread-local quarantine sink grows as stages run and is
        // drained by the Load stage, so the hook diffs its length per
        // stage and records only the new events — never re-records,
        // and never mistakes a drained sink for new events.
        let mut quarantine_seen = 0usize;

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
                let mut m = m.borrow_mut();
                m.record_stage(
                    stage.id(),
                    input_records.len() as u64,
                    output.records.len() as u64,
                    true,
                );
                // Freshness (C8ing): the Extract stage's output
                // records ARE the run's inputs — each carries its
                // source file's rel_path + mtime_unix (WalkStage) —
                // so the first stage's outputs feed the freshness
                // pillar when the caller recorded no inputs itself
                // (caller-provided inputs win, the hook fills in).
                // Later stages inherit the same fields on derived
                // records (filemeta, chunks); recording those would
                // double-count the inputs. Records without a
                // rel_path are not file inputs and are skipped,
                // never guessed at.
                if i == 0 && !m.has_inputs() {
                    for r in &output.records {
                        if let Some(rel) =
                            r.payload.get("rel_path").and_then(|v| v.as_str())
                        {
                            let mtime = r
                                .payload
                                .get("mtime_unix")
                                .and_then(|v| v.as_u64())
                                .map(|t| t as i64);
                            m.record_input(rel, mtime);
                        }
                    }
                }
                // Quality (C8ing): chunk-level quarantines land in
                // the thread-local sink (ChunkStage's contract gate);
                // each new event is fed to the monitor as a
                // sub-record event — it surfaces in the reasons map
                // without feeding the doc-level quality rate (a chunk
                // rate over a doc denominator would be meaningless;
                // same rule as etl-pipeline's parse/embed chunk
                // quarantines). The count check first avoids cloning
                // the snapshot on the common zero-quarantine run.
                let qcount = crate::quarantine::quarantine_count();
                if qcount > quarantine_seen {
                    let snap = crate::quarantine::quarantine_snapshot();
                    for q in snap.iter().skip(quarantine_seen) {
                        m.record_quarantine_event(&q.reason, 1);
                    }
                    quarantine_seen = qcount;
                }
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
            // Schema (C8ing): the contracts the stages recorded
            // (Stage::contracts, collected above) are the schema
            // pillar's evidence — a contracted run reports OK with
            // the refs, an uncontracted run WARNs honestly. Set here,
            // at finish, so the pillar judges the contracts this run
            // actually sealed, not a claim made before the run. This
            // replaces any contract the caller pre-set: the pipeline
            // is the authority on which contracts the stages
            // enforced.
            let refs: Vec<(&str, &str)> = contracts
                .iter()
                .map(|c| (c.name.as_str(), c.version.as_str()))
                .collect();
            m.set_contracts(&refs);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage::{Metrics, StageError, StageOutput};

    struct StubStage {
        id: &'static str,
        kind: StageKind,
    }

    impl Stage for StubStage {
        fn id(&self) -> &str {
            self.id
        }
        fn kind(&self) -> StageKind {
            self.kind
        }
        fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
            Ok(StageOutput {
                records: input.to_vec(),
                metrics: Metrics {
                    records_read: input.len(),
                    records_written: input.len(),
                    bytes_read: 0,
                    duration_ms: 0,
                },
            })
        }
    }

    #[test]
    fn empty_pipeline_is_an_ordering_error_not_a_panic() {
        let p = Pipeline::new("t");
        let e = p.run("genesis").unwrap_err();
        assert!(matches!(e, PipelineError::Ordering(_)), "{e:?}");
        assert!(e.to_string().contains("no stages"), "{e}");
    }

    #[test]
    fn extract_only_pipeline_is_an_ordering_error_not_a_panic() {
        // C9: the last-stage check used `kinds.last().unwrap()`; a
        // pipeline whose last stage is not Load is a typed error now.
        let p = Pipeline::new("t").add(StubStage {
            id: "walk",
            kind: StageKind::Extract,
        });
        let e = p.run("genesis").unwrap_err();
        assert!(matches!(e, PipelineError::Ordering(_)), "{e:?}");
        assert!(e.to_string().contains("last stage must be Load"), "{e}");
    }

    #[test]
    fn non_extract_first_is_an_ordering_error() {
        let p = Pipeline::new("t").add(StubStage {
            id: "load",
            kind: StageKind::Load,
        });
        let e = p.run("genesis").unwrap_err();
        assert!(e.to_string().contains("first stage must be Extract"), "{e}");
    }
}
