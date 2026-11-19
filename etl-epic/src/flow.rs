//! The epic flow: event texts → canonical event triples → timestamp
//! provenance → evidence filter → exclusion propagation → cross-export
//! dedup → timeline reconciliation (stub) → build-manifest consistency
//! → chronological QA (stub) → historical reconstruction evaluation,
//! with a sealed run receipt.
//!
//! ROUTING RULE (event triples vs agent facts): WO-171's canonical
//! event triples carry NO provenance anchors (identity derived
//! deterministically from the text itself — there is no source/chunk
//! to anchor to, and inventing one would fabricate evidence). WO-174's
//! filter applies to AGENT-EXTRACTED facts ("agent-extracted facts
//! become triples only with evidence anchors"). Event-identity triples
//! are not agent extractions, so they BYPASS the evidence filter; only
//! the caller-supplied triples (the export/agent facts) go through
//! WO-174. The bypass is recorded in the evidence step's detail —
//! never silent.
//!
//! A step that RUNS and fails (WO-177 inconsistency) is a Failed step
//! — the run continues so the receipt covers every step, and the
//! verdict is Blocked. A step that CANNOT run (unit execution error,
//! malformed output, corrupt dedup store) is a hard error that aborts
//! the RUN — no partial run is ever returned as success. WO-178 is
//! Skipped when WO-177 failed (no verified build batch to QA); WO-179
//! is Skipped when no benchmark was supplied.
//!
//! The dedup seen-set (`<run_dir>/epic_seen.jsonl`) persists across
//! runs: a second run over the same triples sees them as already-seen
//! and emits none of them again. A corrupt seen-set (any non-64-hex
//! line) fails the run closed at load — see `dedup.rs`.

use crate::adapters::{adapted_epic, call_unit, is_drop_error};
use crate::dedup::{DedupError, TripleDedupStore};
use crate::mappers::{
    evaluation_batch, event_text_input, merge_triples, parse_batch, parse_evaluation_report,
    parse_triple, sha256_hex, verify_request_triple, Artifact, DedupKey, EvaluationInput,
    EvaluationReport, VerifyRequest,
};
use crate::receipt::{EpicReceipt, StageReceipt};
use organelle_contracts::{Batch, State, Triple};
use organelle_host::{CallContext, Host, OrganelleError};
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use thiserror::Error;

/// The dedup seen-set file, relative to the run dir (absolute path at
/// runtime — no CWD dependence).
pub const SEEN_SET_FILE: &str = "epic_seen.jsonl";

/// Hard errors: abort the run. Per-step failures are `StepOutcome`s,
/// not errors (see `StepStatus::Failed`).
#[derive(Debug, Error)]
pub enum EpicError {
    #[error("organelle error in {unit}: {detail} Fix: re-run the epic; if the unit keeps failing, check the unit inputs under the run dir")]
    Organelle {
        unit: &'static str,
        /// Debug-formatted at construction: OrganelleError does not
        /// implement std::error::Error, so thiserror cannot hold it
        /// as a #[source].
        detail: String,
    },
    #[error("malformed unit output ({unit}): {detail} Fix: re-run the epic; if the unit keeps emitting malformed output, check the unit inputs under the run dir")]
    MalformedOutput { unit: &'static str, detail: String },
    #[error("dedup store error: {0}")]
    Dedup(#[from] DedupError),
    #[error("io error: {0} Fix: check the file path exists and is readable, then re-run the epic")]
    Io(String),
    #[error("json error: {0} Fix: fix the malformed JSON in the epic input file, then re-run the epic")]
    Json(String),
}

impl EpicError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one. `Dedup` delegates to the inner [`DedupError::suggestion`]
    /// — its Display already carries the inner `Fix: ...`, so no
    /// second Fix line is appended here. All other variants append the
    /// same text to Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            EpicError::Organelle { .. } => "re-run the epic; if the unit keeps failing, check the unit inputs under the run dir",
            EpicError::MalformedOutput { .. } => "re-run the epic; if the unit keeps emitting malformed output, check the unit inputs under the run dir",
            EpicError::Io(_) => "check the file path exists and is readable, then re-run the epic",
            EpicError::Json(_) => "fix the malformed JSON in the epic input file, then re-run the epic",
            EpicError::Dedup(e) => return e.suggestion(),
        })
    }
}

fn org_err(unit: &'static str, e: OrganelleError) -> EpicError {
    EpicError::Organelle { unit, detail: format!("{e:?}") }
}

/// Configuration for one epic run. All paths absolute; the run
/// timestamp is caller-supplied (deterministic replay — the flow never
/// reads the wall clock).
#[derive(Debug, Clone)]
pub struct EpicConfig {
    /// Run directory. Owns the dedup seen-set file. Created if missing.
    pub run_dir: PathBuf,
    pub run_id: String,
    /// Run timestamp (unix seconds), used as `sealed_at`.
    pub sealed_at: i64,
    /// Event texts to canonicalize (WO-171). Their triples bypass the
    /// evidence filter (identity records, not agent facts).
    pub event_texts: Vec<String>,
    /// Triples from exports / agent extraction. These go through the
    /// evidence filter (WO-174) and the full chain.
    pub triples: Vec<Triple>,
    /// Build artifacts to verify (WO-177).
    pub artifacts: Vec<Artifact>,
    /// Optional benchmark for WO-179. None → the evaluation step is
    /// Skipped.
    pub evaluation: Option<EvaluationInput>,
}

/// The honest status of one epic step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum StepStatus {
    /// The step ran and passed.
    Passed,
    /// The step ran and failed (WO-177 inconsistency).
    Failed,
    /// The unit asserts nothing as wired (WO-172's classification is
    /// computed and discarded; WO-176/WO-178 are Phase C rebuild
    /// pass-throughs).
    Stub,
    /// The step did not run (WO-178 without a verified build batch;
    /// WO-179 without a benchmark).
    Skipped,
}

/// One epic step's outcome, sealed into the run receipt.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StepOutcome {
    pub name: &'static str,
    pub wo: &'static str,
    pub status: StepStatus,
    pub detail: String,
}

/// The epic run's verdict. `Complete` requires every step Passed —
/// unreachable while the WO-172/176/178 stubs are in the path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpicVerdict {
    Complete,
    Incomplete,
    Blocked,
}

/// The result of one epic run.
#[derive(Debug)]
pub struct EpicRun {
    pub steps: Vec<StepOutcome>,
    pub verdict: EpicVerdict,
    pub receipt: EpicReceipt,
    /// The merged, deduped triples this run emitted.
    pub triples_out: Vec<Triple>,
    pub dropped_no_evidence: u64,
    pub excluded: u64,
    pub duplicates_merged: u64,
    pub already_seen: u64,
    pub manifest_verified: bool,
    /// WO-177's output batch, when the manifest verified.
    pub manifest_batch: Option<Batch>,
    /// WO-179's report, when a benchmark was supplied.
    pub evaluation_report: Option<EvaluationReport>,
}

fn verdict_of(steps: &[StepOutcome]) -> EpicVerdict {
    if steps.iter().any(|s| s.status == StepStatus::Failed) {
        return EpicVerdict::Blocked;
    }
    if steps.iter().any(|s| matches!(s.status, StepStatus::Stub | StepStatus::Skipped)) {
        return EpicVerdict::Incomplete;
    }
    EpicVerdict::Complete
}

/// Accumulates steps + their chained receipts.
struct RunAcc {
    steps: Vec<StepOutcome>,
    receipts: Vec<StageReceipt>,
    prev_hash: String,
}

impl RunAcc {
    fn new() -> Self {
        RunAcc { steps: vec![], receipts: vec![], prev_hash: "genesis".to_string() }
    }

    fn push(
        &mut self,
        name: &'static str,
        wo: &'static str,
        status: StepStatus,
        detail: String,
        records_in: u64,
        records_out: u64,
    ) {
        let output_hash = sha256_hex(
            serde_json::to_string(&serde_json::json!({
                "name": name,
                "status": format!("{status:?}"),
                "detail": detail,
            }))
            .unwrap_or_default()
            .as_bytes(),
        );
        self.receipts.push(StageReceipt::new(
            name,
            &self.prev_hash.clone(),
            &output_hash,
            records_in,
            records_out,
        ));
        self.prev_hash = output_hash;
        self.steps.push(StepOutcome { name, wo, status, detail });
    }
}

fn triple_value(t: &Triple) -> Result<Value, EpicError> {
    serde_json::to_value(t).map_err(|e| EpicError::Json(e.to_string()))
}

fn triple_out(unit: &'static str, v: &Value) -> Result<Triple, EpicError> {
    parse_triple(unit, v).map_err(|e| EpicError::MalformedOutput { unit, detail: e })
}

fn batch_value(b: &Batch) -> Result<Value, EpicError> {
    serde_json::to_value(b).map_err(|e| EpicError::Json(e.to_string()))
}

fn batch_out(unit: &'static str, v: &Value) -> Result<Batch, EpicError> {
    parse_batch(unit, v).map_err(|e| EpicError::MalformedOutput { unit, detail: e })
}

/// Run the full epic flow, then seal the run receipt.
pub fn run_epic(
    host: &Arc<Host>,
    config: &EpicConfig,
    ctx: &CallContext,
) -> Result<EpicRun, EpicError> {
    std::fs::create_dir_all(&config.run_dir)
        .map_err(|e| EpicError::Io(format!("run dir {}: {e}", config.run_dir.display())))?;
    // Fail-closed load: any malformed seen-set line aborts the run.
    let mut store = TripleDedupStore::load(&config.run_dir.join(SEEN_SET_FILE))?;

    let adapters = adapted_epic();
    let mut acc = RunAcc::new();

    // WO-171: event texts → canonical event triples.
    let mut event_triples = Vec::with_capacity(config.event_texts.len());
    for text in &config.event_texts {
        let out = call_unit(&adapters.event_identity, ctx, host.as_ref(), event_text_input(text))
            .map_err(|e| org_err("wo171-event-identity", e))?;
        event_triples.push(triple_out("wo171-event-identity", &out)?);
    }
    acc.push(
        "event-identity",
        "WO-171",
        StepStatus::Passed,
        format!("{} event texts canonicalized (stable sha256 ids)", event_triples.len()),
        config.event_texts.len() as u64,
        event_triples.len() as u64,
    );

    // WO-172: timestamp provenance over every triple (event + supplied).
    // The unit's output is effectively the input triple (classification
    // computed and discarded) — recorded as a Stub, not a pass.
    let mut all: Vec<Triple> = Vec::with_capacity(event_triples.len() + config.triples.len());
    for t in event_triples.iter().chain(config.triples.iter()) {
        let out = call_unit(&adapters.timestamp_provenance, ctx, host.as_ref(), triple_value(t)?)
            .map_err(|e| org_err("wo172-timestamp-provenance", e))?;
        all.push(triple_out("wo172-timestamp-provenance", &out)?);
    }
    let n_event = event_triples.len();
    acc.push(
        "timestamp-provenance",
        "WO-172",
        StepStatus::Stub,
        "pass-through as wired (provenance classification computed and discarded; date parser dead code)".to_string(),
        all.len() as u64,
        all.len() as u64,
    );

    // WO-174: evidence filter over the SUPPLIED triples only. Event
    // triples bypass (identity records, not agent facts — see module
    // docs). A drop surfaces as Ok(Null) from the adapter (zero
    // outputs map to Null) and is counted, never raised.
    let mut kept: Vec<Triple> = Vec::new();
    let mut dropped_no_evidence = 0u64;
    for t in all.iter().skip(n_event) {
        match call_unit(&adapters.evidence_filter, ctx, host.as_ref(), triple_value(t)?) {
            // DROP PROTOCOL (current): the adapter's fan-out validation
            // maps zero outputs to Ok(Null) — a Null output from the
            // evidence filter IS the drop signal.
            Ok(Value::Null) => dropped_no_evidence += 1,
            Ok(out) => kept.push(triple_out("wo174-evidence-filter", &out)?),
            // Legacy drop signal (pre-fan-out adapter): kept so the
            // flow still maps the old error to a drop if the adapter
            // ever reverts to strict validation.
            Err(e) if is_drop_error(&e) => dropped_no_evidence += 1,
            Err(e) => return Err(org_err("wo174-evidence-filter", e)),
        }
    }
    let mut filtered: Vec<Triple> = all[..n_event].to_vec();
    filtered.extend(kept);
    acc.push(
        "evidence-filter",
        "WO-174",
        StepStatus::Passed,
        format!(
            "{} supplied triples filtered ({} dropped for lack of evidence); {} event-identity triples bypassed (identity records, not agent facts)",
            config.triples.len(),
            dropped_no_evidence,
            n_event
        ),
        config.triples.len() as u64,
        filtered.len() as u64 - n_event as u64,
    );

    // WO-175: exclusion propagation. Excluded = state became Unknown
    // (the unit only ever demotes to Unknown when the triple matches
    // the exclusion metric).
    let mut excluded = 0u64;
    let mut propagated: Vec<Triple> = Vec::with_capacity(filtered.len());
    for t in &filtered {
        let out = call_unit(&adapters.exclusion, ctx, host.as_ref(), triple_value(t)?)
            .map_err(|e| org_err("wo175-exclusion", e))?;
        let out_t = triple_out("wo175-exclusion", &out)?;
        if out_t.state == State::Unknown && t.state != State::Unknown {
            excluded += 1;
        }
        propagated.push(out_t);
    }
    acc.push(
        "exclusion",
        "WO-175",
        StepStatus::Passed,
        format!("{excluded} of {} triples excluded (demoted to Unknown)", propagated.len()),
        filtered.len() as u64,
        propagated.len() as u64,
    );

    // WO-173: cross-export dedup. Each triple is validated through the
    // unit's execute (pass-through), then deduped via the krx-dedup
    // pattern store + the unit's merge_pair.
    let mut merged_map: HashMap<String, Triple> = HashMap::new();
    let mut duplicates_merged = 0u64;
    let mut already_seen = 0u64;
    for t in &propagated {
        let out = call_unit(&adapters.cross_export_dedup, ctx, host.as_ref(), triple_value(t)?)
            .map_err(|e| org_err("wo173-dedup", e))?;
        let validated = triple_out("wo173-dedup", &out)?;
        let key_id = DedupKey::from_triple(&validated).key_id()?;
        if let Some(existing) = merged_map.get(&key_id) {
            let merged = merge_triples(existing, &validated);
            merged_map.insert(key_id, merged);
            duplicates_merged += 1;
        } else if store.check_new(&validated)? {
            merged_map.insert(key_id, validated);
        } else {
            // Seen in a prior run (in the store, not in this run's map):
            // already ingested, emit nothing.
            already_seen += 1;
        }
    }
    let triples_out: Vec<Triple> = merged_map.into_values().collect();
    // Deterministic order: sort by dedup key id. Keys are precomputed
    // (C9): key_id() is fallible, so it cannot run inside sort_by_key;
    // sort_by is stable, like sort_by_key, so the order is unchanged.
    let mut keyed: Vec<(String, Triple)> = Vec::with_capacity(triples_out.len());
    for t in triples_out {
        let key = DedupKey::from_triple(&t).key_id()?;
        keyed.push((key, t));
    }
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    let mut triples_out: Vec<Triple> = keyed.into_iter().map(|(_, t)| t).collect();
    acc.push(
        "cross-export-dedup",
        "WO-173",
        StepStatus::Passed,
        format!(
            "{} in → {} out ({} same-run duplicates merged, {} already seen in prior runs)",
            propagated.len(),
            triples_out.len(),
            duplicates_merged,
            already_seen
        ),
        propagated.len() as u64,
        triples_out.len() as u64,
    );

    // WO-176: timeline reconciliation over TYPED triples only (identity
    // path). The comma-string stub path is never invoked (it fabricates
    // a Proven triple — see adapters.rs).
    let mut reconciled: Vec<Triple> = Vec::with_capacity(triples_out.len());
    for t in &triples_out {
        let out =
            call_unit(&adapters.timeline_reconciliation, ctx, host.as_ref(), triple_value(t)?)
                .map_err(|e| org_err("wo176-timeline-reconciliation", e))?;
        reconciled.push(triple_out("wo176-timeline-reconciliation", &out)?);
    }
    acc.push(
        "timeline-reconciliation",
        "WO-176",
        StepStatus::Stub,
        "pass-through as wired (PORT+R rebuild pending; typed-triple path only — the comma-string stub path is never invoked)".to_string(),
        triples_out.len() as u64,
        reconciled.len() as u64,
    );
    triples_out = reconciled;

    // WO-177: build-manifest consistency. The Err IS the outcome
    // (inconsistency), recorded as Failed, not raised.
    let request = VerifyRequest { artifacts: config.artifacts.clone() };
    let carrier = verify_request_triple(&request).map_err(EpicError::Json)?;
    let (manifest_verified, manifest_batch) =
        match call_unit(&adapters.build_manifest, ctx, host.as_ref(), triple_value(&carrier)?) {
            Ok(out) => {
                let batch = batch_out("wo177-build-manifest", &out)?;
                acc.push(
                    "build-manifest",
                    "WO-177",
                    StepStatus::Passed,
                    format!(
                        "build artifacts consistent ({} artifacts, batch {})",
                        config.artifacts.len(),
                        batch.batch_id
                    ),
                    config.artifacts.len() as u64,
                    1,
                );
                (true, Some(batch))
            }
            Err(e) => {
                acc.push(
                    "build-manifest",
                    "WO-177",
                    StepStatus::Failed,
                    format!("build-manifest verification failed: {e:?}"),
                    config.artifacts.len() as u64,
                    0,
                );
                (false, None)
            }
        };

    // WO-178: chronological QA on the verified build batch (Skipped
    // without one). Pass-through stub as wired.
    if let Some(batch) = &manifest_batch {
        let out = call_unit(&adapters.temporal_qa, ctx, host.as_ref(), batch_value(batch)?)
            .map_err(|e| org_err("wo178-temporal-qa", e))?;
        let _ = batch_out("wo178-temporal-qa", &out)?;
        acc.push(
            "chronological-temporal-qa",
            "WO-178",
            StepStatus::Stub,
            "pass-through as wired (EXTEND+R rebuild pending: keyword QA deferred)".to_string(),
            1,
            1,
        );
    } else {
        acc.push(
            "chronological-temporal-qa",
            "WO-178",
            StepStatus::Skipped,
            "no verified build batch (WO-177 failed)".to_string(),
            0,
            0,
        );
    }

    // WO-179: historical reconstruction evaluation (Skipped without a
    // benchmark).
    let evaluation_report = match &config.evaluation {
        Some(input) => {
            let anchor = sha256_hex(
                serde_json::to_string(&triples_out)
                    .map_err(|e| EpicError::Json(e.to_string()))?
                    .as_bytes(),
            );
            let eval_batch = evaluation_batch(
                &format!("{}-eval", config.run_id),
                input,
                &anchor,
            )
            .map_err(EpicError::Json)?;
            let out =
                call_unit(&adapters.evaluation, ctx, host.as_ref(), batch_value(&eval_batch)?)
                    .map_err(|e| org_err("wo179-evaluation", e))?;
            let out_batch = batch_out("wo179-evaluation", &out)?;
            let report = parse_evaluation_report(&out_batch).map_err(|e| {
                EpicError::MalformedOutput { unit: "wo179-evaluation", detail: e }
            })?;
            acc.push(
                "historical-reconstruction-evaluation",
                "WO-179",
                StepStatus::Passed,
                format!(
                    "benchmark scored: {} questions, answer {:.2}, evidence {:.2}, uncertainty {:.2}, overall {:.2}",
                    report.total_questions,
                    report.answer_accuracy,
                    report.evidence_accuracy,
                    report.uncertainty_accuracy,
                    report.overall_score
                ),
                report.total_questions as u64,
                report.total_questions as u64,
            );
            Some(report)
        }
        None => {
            acc.push(
                "historical-reconstruction-evaluation",
                "WO-179",
                StepStatus::Skipped,
                "no benchmark supplied".to_string(),
                0,
                0,
            );
            None
        }
    };

    let verdict = verdict_of(&acc.steps);
    let receipt = EpicReceipt::seal(&config.run_id, acc.receipts, config.sealed_at);
    Ok(EpicRun {
        steps: acc.steps,
        verdict,
        receipt,
        triples_out,
        dropped_no_evidence,
        excluded,
        duplicates_merged,
        already_seen,
        manifest_verified,
        manifest_batch,
        evaluation_report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mappers::{BenchmarkQuestion, CandidateAnswer, ExpectedEvidence};
    use organelle_contracts::{EvidenceAnchor, State};
    use std::sync::Arc;

    // Unique per CALL (tag), not per process: the old pid-only dir was
    // shared by every test in the binary, and concurrent remove_dir_all
    // + build_host calls raced (a remove landing between another test's
    // create_dir_all and set_write_roots' canonicalize fails the build
    // — the G1.1 workspace-run flake, 2026-11-18).
    fn test_host(tag: &str) -> Arc<Host> {
        let dir = std::env::temp_dir()
            .join(format!("etl_epic_host_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        organelle_core_adapter::build_host(&dir).expect("build host")
    }

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("etl_epic_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn anchor(source: &str, chunk: &str) -> EvidenceAnchor {
        EvidenceAnchor { source_id: source.into(), chunk_id: chunk.into(), span: (0, 5) }
    }

    fn triple(
        subject: &str,
        verb: &str,
        object: &str,
        state: State,
        prov: Vec<EvidenceAnchor>,
    ) -> Triple {
        Triple {
            subject: subject.into(),
            verb: verb.into(),
            object: object.into(),
            state,
            valid_from: 0,
            valid_to: i64::MAX,
            provenance: prov,
        }
    }

    fn consistent_artifacts() -> Vec<Artifact> {
        vec![
            Artifact {
                name: "manifest.json".into(),
                content: r#"{"build_id": "b-1", "config_fingerprint": "fp-1"}"#.into(),
                is_readme: false,
            },
            Artifact {
                name: "statistics.json".into(),
                content: "build_id: b-1\nconfig_fingerprint: fp-1\n".into(),
                is_readme: false,
            },
            Artifact {
                name: "README.md".into(),
                content: "Build: b-1\nFingerprint: fp-1\n".into(),
                is_readme: true,
            },
        ]
    }

    fn good_evaluation() -> EvaluationInput {
        EvaluationInput {
            questions: vec![BenchmarkQuestion {
                question_id: "q1".into(),
                question: "What was the boot sequence on Feb 19?".into(),
                expected_evidence: vec![ExpectedEvidence {
                    source_id: "s1".into(),
                    chunk_id: "c1".into(),
                    span: (0, 10),
                }],
                unresolved: false,
                expected_answer: Some("boot".into()),
            }],
            candidates: vec![CandidateAnswer {
                question_id: "q1".into(),
                answer: Some("boot".into()),
                cited_evidence: vec![ExpectedEvidence {
                    source_id: "s1".into(),
                    chunk_id: "c1".into(),
                    span: (0, 10),
                }],
                uncertainty_preserved: false,
            }],
        }
    }

    fn test_config(run_dir: &PathBuf) -> EpicConfig {
        // Two identical triples from different "exports" (same key,
        // different provenance/state) → merge to one.
        let dup_a = triple("zack", "owns", "trike", State::Claimed, vec![anchor("s1", "c1")]);
        let dup_b = triple("zack", "owns", "trike", State::Proven, vec![anchor("s2", "c9")]);
        // No provenance → dropped by WO-174.
        let dropped = triple("agent", "observed", "event", State::Claimed, vec![]);
        // Excluded (Meagen-authored marker) → demoted to Unknown.
        let excluded = triple(
            "meagen",
            "authored",
            "doc-1",
            State::Proven,
            vec![anchor("excluded:meagen", "c1")],
        );
        EpicConfig {
            run_dir: run_dir.clone(),
            run_id: "run-epic-1".to_string(),
            sealed_at: 1_763_000_000,
            event_texts: vec![
                "boot sequence Feb 19".to_string(),
                "CCTC state May 1".to_string(),
            ],
            triples: vec![dup_a, dup_b, dropped, excluded],
            artifacts: consistent_artifacts(),
            evaluation: Some(good_evaluation()),
        }
    }

    #[test]
    fn epic_run_end_to_end_incomplete() {
        let run_dir = unique_temp_dir("flow");
        let config = test_config(&run_dir);
        let host = test_host("flow");
        let run = run_epic(&host, &config, &organelle_core_adapter::flow_context()).expect("epic runs");
        assert_eq!(run.steps.len(), 9);
        assert_eq!(run.verdict, EpicVerdict::Incomplete);
        assert!(run.receipt.verify(), "run receipt verifies");
        assert_eq!(run.receipt.receipts.len(), 9);
        // Counts: 1 dropped, 1 excluded, 1 merged, 0 already seen.
        assert_eq!(run.dropped_no_evidence, 1);
        assert_eq!(run.excluded, 1);
        assert_eq!(run.duplicates_merged, 1);
        assert_eq!(run.already_seen, 0);
        // Triples out: 2 events + 1 merged + 1 excluded = 4.
        assert_eq!(run.triples_out.len(), 4);
        // The merged triple carries both provenances and the stronger state.
        let merged = run
            .triples_out
            .iter()
            .find(|t| t.subject == "zack" && t.verb == "owns")
            .expect("merged triple");
        assert_eq!(merged.state, State::Proven);
        assert_eq!(merged.provenance.len(), 2);
        // The excluded triple is Unknown.
        let excl = run.triples_out.iter().find(|t| t.subject == "meagen").expect("excluded triple");
        assert_eq!(excl.state, State::Unknown);
        // Manifest verified; evaluation scored 1.0.
        assert!(run.manifest_verified);
        let mb = run.manifest_batch.as_ref().expect("manifest batch");
        assert_eq!(mb.stage, organelle_contracts::Stage::Validated);
        let report = run.evaluation_report.as_ref().expect("evaluation report");
        assert!((report.overall_score - 1.0).abs() < 1e-9);
        // The seen-set file persists 4 ids.
        let seen = std::fs::read_to_string(run_dir.join(SEEN_SET_FILE)).unwrap();
        assert_eq!(seen.lines().count(), 4);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn stale_statistics_blocks_release() {
        let run_dir = unique_temp_dir("stale");
        let mut config = test_config(&run_dir);
        config.artifacts[1].content = r#"{"build_id": "b-OLD", "config_fingerprint": "fp-1"}"#.into();
        let host = test_host("stale");
        let run = run_epic(&host, &config, &organelle_core_adapter::flow_context()).expect("epic runs");
        assert_eq!(run.verdict, EpicVerdict::Blocked);
        assert!(!run.manifest_verified);
        let manifest = run.steps.iter().find(|s| s.wo == "WO-177").unwrap();
        assert_eq!(manifest.status, StepStatus::Failed);
        assert!(manifest.detail.contains("build_id mismatch"), "{}", manifest.detail);
        let qa = run.steps.iter().find(|s| s.wo == "WO-178").unwrap();
        assert_eq!(qa.status, StepStatus::Skipped);
        assert!(run.receipt.verify());
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn second_run_sees_prior_run_triples() {
        let run_dir = unique_temp_dir("rerun");
        let config = test_config(&run_dir);
        let host = test_host("rerun");
        let run1 = run_epic(&host, &config, &organelle_core_adapter::flow_context()).expect("run 1");
        assert_eq!(run1.triples_out.len(), 4);
        assert_eq!(run1.already_seen, 0);
        let run2 = run_epic(&host, &config, &organelle_core_adapter::flow_context()).expect("run 2");
        // All 5 post-filter triples were already seen in run 1.
        assert_eq!(run2.already_seen, 5);
        assert_eq!(run2.duplicates_merged, 0);
        assert_eq!(run2.triples_out.len(), 0);
        assert!(run2.receipt.verify());
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn corrupt_seen_set_fails_closed() {
        let run_dir = unique_temp_dir("corrupt");
        std::fs::write(
            run_dir.join(SEEN_SET_FILE),
            format!("{}\nGARBAGE\n", "a".repeat(64)),
        )
        .unwrap();
        let config = test_config(&run_dir);
        let host = test_host("corrupt");
        let err = run_epic(&host, &config, &organelle_core_adapter::flow_context()).unwrap_err();
        assert!(matches!(err, EpicError::Dedup(_)), "got {err}");
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn epic_needs_no_capabilities() {
        // All epic units are ReadOnly and ungated: the whole run works
        // under the read-only context.
        let run_dir = unique_temp_dir("nocaps");
        let config = test_config(&run_dir);
        let host = test_host("nocaps");
        let run = run_epic(&host, &config, &organelle_core_adapter::read_context()).expect("epic runs");
        assert_eq!(run.steps.len(), 9);
        let _ = std::fs::remove_dir_all(&run_dir);
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_epic_errors() -> Vec<EpicError> {
        vec![
            EpicError::Organelle { unit: "u1", detail: "boom".to_string() },
            EpicError::MalformedOutput { unit: "u1", detail: "boom".to_string() },
            EpicError::Dedup(DedupError::Load {
                path: "/run/epic_seen.jsonl".to_string(),
                detail: "boom".to_string(),
            }),
            EpicError::Io("io boom".to_string()),
            EpicError::Json("json boom".to_string()),
        ]
    }

    #[test]
    fn epic_error_suggestion_present() {
        for e in all_epic_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn epic_error_display_has_fix() {
        for e in all_epic_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
