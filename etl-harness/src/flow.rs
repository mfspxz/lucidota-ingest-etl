//! The harness flow: generate a deterministic synthetic corpus, run
//! every phase-14 suite against it independently, then run the
//! phase-15 migration/release chain, and seal the run receipt.
//!
//! Suites run INDEPENDENTLY against the corpus batch: the units mutate
//! batch fields incompatibly (WO-154 rewrites `manifest_hash` to a
//! non-64-hex value, WO-155 renames the batch, WO-164 puts a verdict
//! JSON string in `receipt_chain_head`), so linear chaining would
//! corrupt the batch. Each suite's outcome is recorded with an honest
//! status and a `gating` flag:
//!
//! * GATING suites (their failure blocks release): deletion (WO-154),
//!   temporal (WO-156), release verification (WO-164), final gate
//!   (WO-166).
//! * NON-GATING suites: pass-through stubs (WO-151/153/155/163/165),
//!   simulations (WO-152 legitimate harness, WO-157, WO-159),
//!   fabricated status (WO-161), and benchmarks (WO-158 — recorded but
//!   non-gating because its synthetic measurement cannot pass by
//!   construction; see `adapters.rs`).
//!
//! A suite that RUNS and fails is a Failed outcome — the run continues
//! so the receipt covers every suite, and the verdict is Blocked if any
//! gating suite failed. A suite that CANNOT run (unit execution error,
//! malformed output) is a hard error that aborts the RUN — except
//! benchmarks (WO-158) and the final gate (WO-166), whose Err IS the
//! outcome (regression / blocked) and is recorded, not raised.
//!
//! The final gate runs on a gate batch derived from the corpus batch +
//! the gating suites' verdict (stage Validated iff the gating suites
//! passed, else Quarantined — gate 3 then blocks, correctly).

use crate::adapters::{adapted_phase14, adapted_phase15, call_unit, AdaptedPhase14, AdaptedPhase15};
use crate::mappers::{
    corpus_seed_input, gate_batch, is_fabricated_status, parse_batch, parse_release_verdict,
    parse_temporal_output, release_manifest_batch, sha256_hex, temporal_fixture_input,
    ReleaseManifest, ReleaseVerdict, TemporalQuery, TemporalRecord,
};
use crate::receipt::{HarnessReceipt, StageReceipt};
use organelle_contracts::{Batch, Stage};
use organelle_host::{CallContext, Host, OrganelleError};
use serde_json::Value;
use std::sync::Arc;
use thiserror::Error;

/// Hard errors: abort the run. Per-suite failures are `SuiteOutcome`s,
/// not errors (see `SuiteStatus::Failed`).
#[derive(Debug, Error)]
pub enum HarnessError {
    #[error("organelle error in {unit}: {detail} Fix: re-run the harness; if the unit keeps failing, check the unit inputs under the run dir")]
    Organelle {
        unit: &'static str,
        /// Debug-formatted at construction: OrganelleError does not
        /// implement std::error::Error, so thiserror cannot hold it
        /// as a #[source].
        detail: String,
    },
    #[error("malformed unit output ({unit}): {detail} Fix: re-run the harness; if the unit keeps emitting malformed output, check the unit inputs under the run dir")]
    MalformedOutput { unit: &'static str, detail: String },
    #[error("json error: {0} Fix: fix the malformed JSON in the harness input file, then re-run the harness")]
    Json(String),
}

impl HarnessError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            HarnessError::Organelle { .. } => "re-run the harness; if the unit keeps failing, check the unit inputs under the run dir",
            HarnessError::MalformedOutput { .. } => "re-run the harness; if the unit keeps emitting malformed output, check the unit inputs under the run dir",
            HarnessError::Json(_) => "fix the malformed JSON in the harness input file, then re-run the harness",
        })
    }
}

fn org_err(unit: &'static str, e: OrganelleError) -> HarnessError {
    HarnessError::Organelle { unit, detail: format!("{e:?}") }
}

/// Configuration for one harness run. The run timestamp is
/// caller-supplied (deterministic replay — the flow never reads the
/// wall clock).
#[derive(Debug, Clone)]
pub struct HarnessConfig {
    pub run_id: String,
    /// Run timestamp (unix seconds), used as `sealed_at`.
    pub sealed_at: i64,
    /// Seed for the deterministic synthetic corpus (WO-150).
    pub corpus_seed: String,
    /// Temporal fixture records for WO-156.
    pub temporal_records: Vec<TemporalRecord>,
    /// Temporal fixture queries for WO-156.
    pub temporal_queries: Vec<TemporalQuery>,
    /// The release manifest for WO-164 (gates, expected/actual counts,
    /// expected/actual hashes).
    pub release_manifest: ReleaseManifest,
}

/// The honest status of one harness suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SuiteStatus {
    /// The suite ran and passed.
    Passed,
    /// The suite ran and failed.
    Failed,
    /// The unit is a pass-through stub asserting nothing (WO-151/153/
    /// 155/163/165).
    Stub,
    /// The unit simulates where a real run is required (WO-157
    /// retrieval, WO-159 end-to-end). WO-152's crash injection is NOT
    /// Simulated — it is a legitimate simulation harness by design, and
    /// records Passed.
    Simulated,
    /// The unit's output is fabricated (WO-161 status).
    Fabricated,
}

/// One harness suite's outcome, sealed into the run receipt.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SuiteOutcome {
    pub name: &'static str,
    pub wo: &'static str,
    pub status: SuiteStatus,
    /// Whether this suite's failure blocks release. Only the deletion,
    /// temporal, release-verification, and final-gate suites gate.
    pub gating: bool,
    pub detail: String,
}

/// The harness run's verdict. `Released` requires every gating suite
/// Passed AND no stub/simulated/fabricated gaps — unreachable while
/// WO-159/161 (Phase C rebuilds) are in the path, by design.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarnessVerdict {
    Released,
    Blocked,
    Incomplete,
}

/// The result of one harness run.
#[derive(Debug)]
pub struct HarnessRun {
    pub suites: Vec<SuiteOutcome>,
    pub verdict: HarnessVerdict,
    pub receipt: HarnessReceipt,
    /// The corpus batch WO-150 generated (all suites ran against it).
    pub corpus_batch: Batch,
    /// WO-164's release verdict, when the release step ran.
    pub release_verdict: Option<ReleaseVerdict>,
}

impl HarnessRun {
    pub fn gating_failures(&self) -> Vec<&SuiteOutcome> {
        self.suites
            .iter()
            .filter(|s| s.gating && s.status == SuiteStatus::Failed)
            .collect()
    }
    pub fn gaps(&self) -> Vec<&SuiteOutcome> {
        self.suites
            .iter()
            .filter(|s| {
                matches!(s.status, SuiteStatus::Stub | SuiteStatus::Simulated | SuiteStatus::Fabricated)
            })
            .collect()
    }
}

fn verdict_of(suites: &[SuiteOutcome]) -> HarnessVerdict {
    if suites.iter().any(|s| s.gating && s.status == SuiteStatus::Failed) {
        return HarnessVerdict::Blocked;
    }
    if suites.iter().any(|s| {
        matches!(s.status, SuiteStatus::Stub | SuiteStatus::Simulated | SuiteStatus::Fabricated)
    }) {
        return HarnessVerdict::Incomplete;
    }
    HarnessVerdict::Released
}

/// Accumulates suites + their chained receipts.
struct RunAcc {
    suites: Vec<SuiteOutcome>,
    receipts: Vec<StageReceipt>,
    prev_hash: String,
}

impl RunAcc {
    fn new() -> Self {
        RunAcc { suites: vec![], receipts: vec![], prev_hash: "genesis".to_string() }
    }

    fn push(
        &mut self,
        name: &'static str,
        wo: &'static str,
        status: SuiteStatus,
        gating: bool,
        detail: String,
        records_in: u64,
        records_out: u64,
    ) {
        let output_hash = sha256_hex(
            serde_json::to_string(&serde_json::json!({
                "name": name,
                "status": format!("{status:?}"),
                "gating": gating,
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
        self.suites.push(SuiteOutcome { name, wo, status, gating, detail });
    }
}

fn batch_value(batch: &Batch) -> Result<Value, HarnessError> {
    serde_json::to_value(batch).map_err(|e| HarnessError::Json(e.to_string()))
}

fn batch_out(unit: &'static str, v: &Value) -> Result<Batch, HarnessError> {
    parse_batch(unit, v).map_err(|e| HarnessError::MalformedOutput { unit, detail: e })
}

/// WO-161's output must be the fabricated status batch (the unit is a
/// known fabrication until the Phase C rebuild lands). A non-fabricated
/// batch is a typed error (C9: this was a `debug_assert!`, which
/// panicked in debug builds and silently mis-recorded in release).
fn require_fabricated_status(batch: &Batch) -> Result<(), HarnessError> {
    if is_fabricated_status(batch) {
        Ok(())
    } else {
        Err(HarnessError::MalformedOutput {
            unit: "wo161-pipeline-status",
            detail: format!(
                "expected the fabricated status batch, got batch_id {}",
                batch.batch_id
            ),
        })
    }
}

/// Run the full harness flow: corpus → suites → release chain, then
/// seal the run receipt.
pub fn run_harness(
    host: &Arc<Host>,
    config: &HarnessConfig,
    ctx: &CallContext,
) -> Result<HarnessRun, HarnessError> {
    let p14 = adapted_phase14();
    let p15 = adapted_phase15();
    let mut acc = RunAcc::new();

    // WO-150: the corpus everything else runs against. A failure here
    // is a hard error — no suite can run without a corpus.
    let out = call_unit(
        &p14.corpus_generator,
        ctx,
        host.as_ref(),
        corpus_seed_input(&config.corpus_seed),
    )
    .map_err(|e| org_err("wo150-corpus", e))?;
    let corpus_batch = batch_out("wo150-corpus", &out)?;
    acc.push(
        "synthetic-corpus",
        "WO-150",
        SuiteStatus::Passed,
        false,
        format!(
            "corpus generated from seed {:?}: batch {} (3-6 docs, multilingual, no 'en')",
            config.corpus_seed, corpus_batch.batch_id
        ),
        0,
        1,
    );

    step_suites(host, &p14, ctx, config, &corpus_batch, &mut acc)?;
    let release_verdict =
        step_release_chain(host, &p15, ctx, config, &corpus_batch, &mut acc)?;

    let verdict = verdict_of(&acc.suites);
    let receipt = HarnessReceipt::seal(&config.run_id, acc.receipts, config.sealed_at);
    Ok(HarnessRun { suites: acc.suites, verdict, receipt, corpus_batch, release_verdict })
}

fn step_suites(
    host: &Arc<Host>,
    p14: &AdaptedPhase14,
    ctx: &CallContext,
    config: &HarnessConfig,
    corpus: &Batch,
    acc: &mut RunAcc,
) -> Result<(), HarnessError> {
    // WO-151 idempotency: pass-through stub (no double ingest is
    // performed here; the real G1.3 proof is custody's double-ingest).
    let out = call_unit(&p14.idempotency, ctx, host.as_ref(), batch_value(corpus)?)
        .map_err(|e| org_err("wo151-idempotency", e))?;
    let _ = batch_out("wo151-idempotency", &out)?;
    acc.push(
        "idempotency",
        "WO-151",
        SuiteStatus::Stub,
        false,
        "pass-through (no double ingest performed; real G1.3 proof is the custody double-ingest test)"
            .to_string(),
        1,
        1,
    );

    // WO-152 crash injection: legitimate COMPOSE simulation harness.
    let out = call_unit(&p14.crash_injection, ctx, host.as_ref(), batch_value(corpus)?)
        .map_err(|e| org_err("wo152-crash-injection", e))?;
    let crash_batch = batch_out("wo152-crash-injection", &out)?;
    acc.push(
        "crash-injection",
        "WO-152",
        SuiteStatus::Passed,
        false,
        format!(
            "simulated crash at 3 stage boundaries, all recovered (report head {})",
            crash_batch.receipt_chain_head
        ),
        1,
        1,
    );

    // WO-153 differential reproducibility: pass-through (no second run
    // is compared).
    let out = call_unit(&p14.differential, ctx, host.as_ref(), batch_value(corpus)?)
        .map_err(|e| org_err("wo153-differential", e))?;
    let _ = batch_out("wo153-differential", &out)?;
    acc.push(
        "differential-reproducibility",
        "WO-153",
        SuiteStatus::Stub,
        false,
        "pass-through (no second run compared)".to_string(),
        1,
        1,
    );

    // WO-154 deletion tests: real in-memory checks. GATING.
    let out = call_unit(&p14.deletion, ctx, host.as_ref(), batch_value(corpus)?)
        .map_err(|e| org_err("wo154-deletion", e))?;
    let deletion_batch = batch_out("wo154-deletion", &out)?;
    let (status, detail) = if deletion_batch.stage == Stage::Validated {
        (
            SuiteStatus::Passed,
            "4 deletion checks passed (propagation, absence, survivors, identity)".to_string(),
        )
    } else {
        (
            SuiteStatus::Failed,
            format!("deletion checks failed (stage {:?})", deletion_batch.stage),
        )
    };
    acc.push("deletion", "WO-154", status, true, detail, 1, 1);

    // WO-155 ER adversarial: the 11 krx-redteam fixture cases are
    // present as metadata, but the pass criterion is trivial
    // (non-empty manifest hash) and input_entities are empty.
    let out = call_unit(&p14.er_adversarial, ctx, host.as_ref(), batch_value(corpus)?)
        .map_err(|e| org_err("wo155-er-adversarial", e))?;
    let er_batch = batch_out("wo155-er-adversarial", &out)?;
    acc.push(
        "er-adversarial",
        "WO-155",
        SuiteStatus::Stub,
        false,
        format!(
            "11 krx-redteam fixture cases present as metadata; pass criterion trivial (non-empty manifest hash), input_entities empty — evaluation not real (batch {})",
            er_batch.batch_id
        ),
        1,
        1,
    );

    // WO-156 temporal tests: real. GATING.
    let fixture = temporal_fixture_input(corpus, &config.temporal_records, &config.temporal_queries)
        .map_err(HarnessError::Json)?;
    let out = call_unit(&p14.temporal, ctx, host.as_ref(), fixture)
        .map_err(|e| org_err("wo156-temporal", e))?;
    let (_temporal_batch, report) = parse_temporal_output(&out)
        .map_err(|e| HarnessError::MalformedOutput { unit: "wo156-temporal", detail: e })?;
    let (status, detail) = if report.all_ok() {
        (
            SuiteStatus::Passed,
            format!(
                "temporal checks passed: {} queries, validity/supersession/late-arriving/future/boundary all ok",
                report.results.len()
            ),
        )
    } else {
        (
            SuiteStatus::Failed,
            format!("temporal checks failed: {}", report.failed_flags().join(", ")),
        )
    };
    acc.push(
        "temporal",
        "WO-156",
        status,
        true,
        detail,
        config.temporal_queries.len() as u64,
        report.results.len() as u64,
    );

    // WO-157 retrieval correctness: pass-through (simulated — no
    // vector-store access in the unit).
    let out = call_unit(&p14.retrieval, ctx, host.as_ref(), batch_value(corpus)?)
        .map_err(|e| org_err("wo157-retrieval", e))?;
    let _ = batch_out("wo157-retrieval", &out)?;
    acc.push(
        "retrieval-correctness",
        "WO-157",
        SuiteStatus::Simulated,
        false,
        "simulated (no vector-store access in the unit; no labeled query was actually run)"
            .to_string(),
        1,
        1,
    );

    // WO-158 benchmarks: the Err IS the outcome (synthetic regression).
    // Recorded but NON-GATING (cannot pass by construction).
    match call_unit(&p14.benchmarks, ctx, host.as_ref(), batch_value(corpus)?) {
        Ok(out) => {
            let _ = batch_out("wo158-benchmarks", &out)?;
            acc.push(
                "performance-benchmarks",
                "WO-158",
                SuiteStatus::Passed,
                false,
                "benchmarks passed (unit changed: the synthetic measurement can pass now — see adapters test)".to_string(),
                1,
                1,
            );
        }
        Err(e) => acc.push(
            "performance-benchmarks",
            "WO-158",
            SuiteStatus::Failed,
            false,
            format!(
                "synthetic regression (non-gating: the measurement cannot pass by construction — throughput and latency bounds jointly require frac == 0.5 exactly): {e:?}"
            ),
            1,
            0,
        ),
    }

    // WO-159 end-to-end acceptance: simulated verification (only checks
    // batch_id non-empty); a real pipeline run is Phase C.
    let out = call_unit(&p14.end_to_end, ctx, host.as_ref(), batch_value(corpus)?)
        .map_err(|e| org_err("wo159-end-to-end", e))?;
    let _ = batch_out("wo159-end-to-end", &out)?;
    acc.push(
        "end-to-end-acceptance",
        "WO-159",
        SuiteStatus::Simulated,
        false,
        "verification simulated (Phase C rebuild pending: must run a real pipeline)".to_string(),
        1,
        1,
    );

    Ok(())
}

fn step_release_chain(
    host: &Arc<Host>,
    p15: &AdaptedPhase15,
    ctx: &CallContext,
    config: &HarnessConfig,
    corpus: &Batch,
    acc: &mut RunAcc,
) -> Result<Option<ReleaseVerdict>, HarnessError> {
    // WO-160 DB upgrade: real plan (migrations, copy-first, restore
    // point, logged). Plans only — nothing is migrated.
    let out = call_unit(&p15.db_upgrade, ctx, host.as_ref(), batch_value(corpus)?)
        .map_err(|e| org_err("wo160-db-upgrade", e))?;
    let upgrade_batch = batch_out("wo160-db-upgrade", &out)?;
    acc.push(
        "db-upgrade",
        "WO-160",
        SuiteStatus::Passed,
        false,
        format!(
            "upgrade plan {} (baseline migration, copy-first, restore point, logged)",
            upgrade_batch.batch_id
        ),
        1,
        1,
    );

    // WO-161 pipeline status: FABRICATED output. Recorded, never
    // chained forward.
    let out = call_unit(&p15.pipeline_status, ctx, host.as_ref(), batch_value(corpus)?)
        .map_err(|e| org_err("wo161-pipeline-status", e))?;
    let status_batch = batch_out("wo161-pipeline-status", &out)?;
    require_fabricated_status(&status_batch)?;
    acc.push(
        "pipeline-status",
        "WO-161",
        SuiteStatus::Fabricated,
        false,
        format!(
            "status is fabricated (batch {}, Phase C rebuild pending: read the real store)",
            status_batch.batch_id
        ),
        1,
        1,
    );

    // WO-162 dry run: real deterministic plan, no writes performed.
    let out = call_unit(&p15.dry_run, ctx, host.as_ref(), batch_value(corpus)?)
        .map_err(|e| org_err("wo162-dry-run", e))?;
    let dry_batch = batch_out("wo162-dry-run", &out)?;
    acc.push(
        "dry-run",
        "WO-162",
        SuiteStatus::Passed,
        false,
        format!(
            "dry-run plan (stage {:?} unchanged, plan hash {})",
            dry_batch.stage, dry_batch.manifest_hash
        ),
        1,
        1,
    );

    // WO-163 explicit execution: pass-through (the explicit flag is
    // never actually checked as wired).
    let out = call_unit(&p15.explicit_execution, ctx, host.as_ref(), batch_value(corpus)?)
        .map_err(|e| org_err("wo163-explicit-execution", e))?;
    let _ = batch_out("wo163-explicit-execution", &out)?;
    acc.push(
        "explicit-execution",
        "WO-163",
        SuiteStatus::Stub,
        false,
        "pass-through (the explicit flag is never checked as wired; default mode never destroys by construction of the flow, not by this unit)".to_string(),
        1,
        1,
    );

    // WO-164 release verification: real. GATING.
    let manifest_batch = release_manifest_batch(
        &corpus.batch_id,
        &config.release_manifest,
        &corpus.receipt_chain_head,
    )
    .map_err(HarnessError::Json)?;
    let out = call_unit(&p15.release_verification, ctx, host.as_ref(), batch_value(&manifest_batch)?)
        .map_err(|e| org_err("wo164-release-verification", e))?;
    let verified_batch = batch_out("wo164-release-verification", &out)?;
    let verdict = parse_release_verdict(&verified_batch)
        .map_err(|e| HarnessError::MalformedOutput { unit: "wo164-release-verification", detail: e })?;
    let (status, detail) = if verdict.verified {
        (
            SuiteStatus::Passed,
            format!(
                "release verified: {}/{} gates, counts match, hashes match",
                verdict.gates_passed, verdict.gates_total
            ),
        )
    } else {
        (
            SuiteStatus::Failed,
            format!("release NOT verified: {}", verdict.reasons.join("; ")),
        )
    };
    acc.push("release-verification", "WO-164", status, true, detail, 1, 1);

    // WO-165 production docs: pass-through (docs generated then
    // discarded — the Batch has no docs field to carry them).
    let out = call_unit(&p15.production_docs, ctx, host.as_ref(), batch_value(corpus)?)
        .map_err(|e| org_err("wo165-production-docs", e))?;
    let _ = batch_out("wo165-production-docs", &out)?;
    acc.push(
        "production-documentation",
        "WO-165",
        SuiteStatus::Stub,
        false,
        "pass-through (docs generated then discarded; Batch has no docs field)".to_string(),
        1,
        1,
    );

    // WO-166 final release gate: real 4-gate evaluation. GATING. The
    // Err IS the outcome (blocked), recorded not raised.
    let gating_passed = acc
        .suites
        .iter()
        .filter(|s| s.gating)
        .all(|s| s.status == SuiteStatus::Passed);
    let gate = gate_batch(corpus, gating_passed);
    match call_unit(&p15.final_gate, ctx, host.as_ref(), batch_value(&gate)?) {
        Ok(out) => {
            let _ = batch_out("wo166-final-gate", &out)?;
            acc.push(
                "final-release-gate",
                "WO-166",
                SuiteStatus::Passed,
                true,
                "all 4 gates passed (batch identity, manifest hash, receipt head, releasable stage)"
                    .to_string(),
                1,
                1,
            );
        }
        Err(e) => acc.push(
            "final-release-gate",
            "WO-166",
            SuiteStatus::Failed,
            true,
            format!("release blocked: {e:?}"),
            1,
            0,
        ),
    }

    Ok(Some(verdict))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mappers::GateResult;
    use std::sync::Arc;

    // Unique per CALL (tag), not per process: the old pid-only dir was
    // shared by every test in the binary, and concurrent remove_dir_all
    // + build_host calls raced (same G1.1 workspace-run flake as
    // etl-epic, 2026-11-18).
    fn test_host(tag: &str) -> Arc<Host> {
        let dir = std::env::temp_dir()
            .join(format!("etl_harness_host_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        organelle_core_adapter::build_host(&dir).expect("build host")
    }

    /// The unit's own temporal fixture (phase-14 u7 tests): all five
    /// flags true.
    fn good_temporal() -> (Vec<TemporalRecord>, Vec<TemporalQuery>) {
        let records = vec![
            TemporalRecord {
                record_id: "r1".into(),
                subject: "zack".into(),
                verb: "owns".into(),
                object: "trike".into(),
                valid_from: 100,
                valid_to: 200,
                recorded_at: 100,
                supersedes: None,
            },
            TemporalRecord {
                record_id: "r2".into(),
                subject: "zack".into(),
                verb: "owns".into(),
                object: "bike".into(),
                valid_from: 200,
                valid_to: 300,
                recorded_at: 250,
                supersedes: Some("r1".into()),
            },
            TemporalRecord {
                record_id: "r3".into(),
                subject: "zack".into(),
                verb: "owns".into(),
                object: "car".into(),
                valid_from: 500,
                valid_to: 600,
                recorded_at: 500,
                supersedes: None,
            },
        ];
        let queries = vec![
            TemporalQuery { query_id: "q1".into(), subject: "zack".into(), verb: "owns".into(), at: 150 },
            TemporalQuery { query_id: "q2".into(), subject: "zack".into(), verb: "owns".into(), at: 200 },
            TemporalQuery { query_id: "q3".into(), subject: "zack".into(), verb: "owns".into(), at: 400 },
        ];
        (records, queries)
    }

    fn good_manifest() -> ReleaseManifest {
        ReleaseManifest {
            batch_id: "harness-b1".into(),
            gates: vec![
                GateResult { name: "schema".into(), passed: true, detail: "ok".into() },
                GateResult { name: "counts".into(), passed: true, detail: "ok".into() },
            ],
            expected_counts: serde_json::json!({"chunks": 3, "triples": 7}),
            actual_counts: serde_json::json!({"chunks": 3, "triples": 7}),
            expected_hashes: vec!["h1".into(), "h2".into()],
            actual_hashes: vec!["h1".into(), "h2".into()],
        }
    }

    fn test_config() -> HarnessConfig {
        let (records, queries) = good_temporal();
        HarnessConfig {
            run_id: "run-harness-1".to_string(),
            sealed_at: 1_763_000_000,
            corpus_seed: "harness-seed-1".to_string(),
            temporal_records: records,
            temporal_queries: queries,
            release_manifest: good_manifest(),
        }
    }

    #[test]
    fn harness_run_end_to_end_incomplete_no_gating_failures() {
        let host = test_host("harness_run_end_to_end_incomplete_no_gating_failures");
        let config = test_config();
        let run = run_harness(&host, &config, &organelle_core_adapter::flow_context()).expect("harness runs");
        // 17 suites: corpus + 9 phase-14 + 7 phase-15.
        assert_eq!(run.suites.len(), 17);
        assert!(run.gating_failures().is_empty(), "gating failures: {:?}", run.gating_failures());
        // Verdict Incomplete: stubs + simulated + fabricated gaps
        // remain (WO-159/161 are Phase C rebuilds).
        assert_eq!(run.verdict, HarnessVerdict::Incomplete);
        assert!(run.receipt.verify(), "run receipt verifies");
        assert_eq!(run.receipt.receipts.len(), 17);
        // Corpus batch: all three ids are the 64-hex corpus hash.
        assert_eq!(run.corpus_batch.batch_id.len(), 64);
        assert_eq!(run.corpus_batch.manifest_hash, run.corpus_batch.batch_id);
        assert_eq!(run.corpus_batch.receipt_chain_head, run.corpus_batch.batch_id);
        // Release verified; final gate passed.
        let rv = run.release_verdict.as_ref().expect("release verdict");
        assert!(rv.verified);
        let gate = run.suites.iter().find(|s| s.wo == "WO-166").unwrap();
        assert_eq!(gate.status, SuiteStatus::Passed);
        // Benchmarks Failed but non-gating (cannot pass by construction).
        let bench = run.suites.iter().find(|s| s.wo == "WO-158").unwrap();
        assert_eq!(bench.status, SuiteStatus::Failed);
        assert!(!bench.gating);
        // Status recorded Fabricated.
        let status = run.suites.iter().find(|s| s.wo == "WO-161").unwrap();
        assert_eq!(status.status, SuiteStatus::Fabricated);
        // Crash injection Passed (legitimate simulation harness).
        let crash = run.suites.iter().find(|s| s.wo == "WO-152").unwrap();
        assert_eq!(crash.status, SuiteStatus::Passed);
    }

    #[test]
    fn failed_release_manifest_blocks_release() {
        let host = test_host("failed_release_manifest_blocks_release");
        let mut config = test_config();
        config.release_manifest.actual_counts = serde_json::json!({"chunks": 3, "triples": 8});
        let run = run_harness(&host, &config, &organelle_core_adapter::flow_context()).expect("harness runs");
        assert_eq!(run.verdict, HarnessVerdict::Blocked);
        let rv = run.release_verdict.as_ref().expect("release verdict");
        assert!(!rv.verified);
        assert!(!rv.counts_match);
        let gate = run.suites.iter().find(|s| s.wo == "WO-166").unwrap();
        assert_eq!(gate.status, SuiteStatus::Failed);
        assert!(gate.detail.contains("gate 3"), "{}", gate.detail);
        assert!(run.receipt.verify());
    }

    #[test]
    fn invalid_temporal_interval_blocks_release() {
        let host = test_host("invalid_temporal_interval_blocks_release");
        let mut config = test_config();
        // Collapse r1's interval: valid_from == valid_to.
        config.temporal_records[0].valid_to = config.temporal_records[0].valid_from;
        let run = run_harness(&host, &config, &organelle_core_adapter::flow_context()).expect("harness runs");
        assert_eq!(run.verdict, HarnessVerdict::Blocked);
        let temporal = run.suites.iter().find(|s| s.wo == "WO-156").unwrap();
        assert_eq!(temporal.status, SuiteStatus::Failed);
        assert!(temporal.detail.contains("validity"), "{}", temporal.detail);
    }

    #[test]
    fn corpus_is_deterministic_for_a_seed() {
        let host = test_host("corpus_is_deterministic_for_a_seed");
        let config = test_config();
        let run1 = run_harness(&host, &config, &organelle_core_adapter::flow_context()).expect("run 1");
        let run2 = run_harness(&host, &config, &organelle_core_adapter::flow_context()).expect("run 2");
        assert_eq!(run1.corpus_batch, run2.corpus_batch);
        assert_eq!(run1.receipt.receipts.len(), run2.receipt.receipts.len());
    }

    #[test]
    fn harness_needs_no_capabilities() {
        // All harness units are ReadOnly and ungated: the whole run
        // works under the read-only context.
        let host = test_host("harness_needs_no_capabilities");
        let config = test_config();
        let run = run_harness(&host, &config, &organelle_core_adapter::read_context()).expect("harness runs");
        assert_eq!(run.suites.len(), 17);
    }

    #[test]
    fn fabricated_status_check_is_a_typed_error_not_a_panic() {
        // C9: the WO-161 check was a debug_assert!. The fabricated
        // batch passes; anything else is a MalformedOutput error.
        let fabricated = Batch {
            batch_id: crate::mappers::FABRICATED_STATUS_BATCH_ID.to_string(),
            stage: Stage::Validated,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        };
        assert!(require_fabricated_status(&fabricated).is_ok());
        let real = Batch { batch_id: "real-batch".into(), ..fabricated };
        let e = require_fabricated_status(&real).unwrap_err();
        assert!(
            matches!(e, HarnessError::MalformedOutput { unit: "wo161-pipeline-status", .. }),
            "{e:?}"
        );
        assert!(e.to_string().contains("expected the fabricated status batch"), "{e}");
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_harness_errors() -> Vec<HarnessError> {
        vec![
            HarnessError::Organelle { unit: "u1", detail: "boom".to_string() },
            HarnessError::MalformedOutput { unit: "u1", detail: "boom".to_string() },
            HarnessError::Json("json boom".to_string()),
        ]
    }

    #[test]
    fn harness_error_suggestion_present() {
        for e in all_harness_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn harness_error_display_has_fix() {
        for e in all_harness_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
