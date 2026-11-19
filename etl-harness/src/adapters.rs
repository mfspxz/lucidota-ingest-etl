//! Adapted phase-14/15 units: the seventeen wired harness units
//! wrapped in `CoreAdapter` for the organelle-host production path.
//!
//! Every unit declares ReadOnly and every declaration is ACCURATE — the
//! write grep over phases 14–15 found no filesystem/DB writes in any
//! unit (all pure: pass-throughs, in-memory simulations, deterministic
//! derivations). No lie correction in this crate.
//!
//! The honest-behavior notes (what each unit actually does, read from
//! source — the flow records these as statuses, never as stronger
//! claims than the unit supports):
//!
//! Phase 14 (suites):
//! * WO-150 SyntheticCorpusGenerator — real deterministic generator
//!   (seed → corpus hash batch; docs stay inside the unit).
//! * WO-151 IdempotencyTestSuite — pass-through (no double ingest is
//!   performed; the real G1.3 proof is the custody double-ingest test).
//! * WO-152 CrashInjectionSuite — legitimate COMPOSE simulation:
//!   deterministic crash-at-every-boundary + recovery derivation.
//! * WO-153 DifferentialReproducibilityTests — pass-through (no second
//!   run is compared).
//! * WO-154 DeletionTests — real in-memory checks (simulated store:
//!   propagation, absence, survivors, identity stability).
//! * WO-155 ErAdversarialTests — the 11 krx-redteam fixture cases are
//!   present as metadata, but the pass criterion is trivial
//!   (non-empty manifest hash) and `input_entities` are empty: the
//!   fixtures are adopted, the evaluation is not real.
//! * WO-156 TemporalTests — real (half-open interval rule, supersession,
//!   late-arriving, future-scheduled, boundary checks).
//! * WO-157 RetrievalCorrectnessTests — pass-through (simulated: no
//!   vector-store access in the unit).
//! * WO-158 PerformanceBenchmarks — deterministic SYNTHETIC measurements
//!   derived from the batch hash. **Cannot pass by construction:**
//!   throughput = min·(0.5+frac) and latency = max·(0.5+frac) with the
//!   same frac, so passing needs frac ≥ 0.5 (throughput) AND frac ≤ 0.5
//!   (latency) — frac == 0.5 exactly, a 1/1000 shot per stage, all four
//!   stages jointly ~1e-12. The flow records the outcome but does NOT
//!   gate on it (see `flow.rs`).
//! * WO-159 EndToEndAcceptanceTest — simulated verification (only checks
//!   batch_id non-empty); real pipeline run is Phase C. Recorded as
//!   Simulated, never as acceptance.
//!
//! Phase 15 (migration/release):
//! * WO-160 DatabaseUpgradeCommand — real plan builder (migrations,
//!   copy-first, restore point, logged); plans, does not execute.
//! * WO-161 PipelineStatusCommand — FABRICATED output (batch_id
//!   `status-report-fabricated`, hardcoded hashes); real reads are
//!   Phase C. The flow records it as Fabricated and never chains it
//!   forward (see `mappers::is_fabricated_status`).
//! * WO-162 DryRunMode — real deterministic plan (planned writes, no
//!   writes performed).
//! * WO-163 ExplicitExecutionMode — pass-through (the explicit flag is
//!   never actually checked as wired).
//! * WO-164 ReleaseVerification — real (gate/count/hash comparison).
//!   Phase B verdict: MISCLASSIFIED → NEW (the proof ledger verifies
//!   HS256-signed `lucidota-receipt/1` envelopes and Ed25519 file
//!   signatures — neither compares release-manifest gates/counts/hashes).
//! * WO-165 ProductionDocumentation — pass-through (docs are generated
//!   then discarded; the Batch has no docs field to carry them).
//! * WO-166 FinalReleaseGate — real 4-gate evaluation (batch id,
//!   64-hex manifest hash, 64-hex receipt head, releasable stage).
//!
//! Codons are 2 lowercase alphanumeric chars, distinct from custody's
//! (sd/rl/rv/dd/ii/sl) and guard's so no two adapted units share an
//! identity.

use organelle_core::{MutationClass as CoreMutation, Organelle as CoreOrganelle};
use organelle_core_adapter::{CoreAdapter, OP_EXECUTE};
use organelle_host::{CallContext, HostRef, Organelle as HostOrganelle, OrganelleError};
use serde_json::Value;

/// The ten adapted phase-14 units, by role.
pub struct AdaptedPhase14 {
    pub corpus_generator: CoreAdapter,
    pub idempotency: CoreAdapter,
    pub crash_injection: CoreAdapter,
    pub differential: CoreAdapter,
    pub deletion: CoreAdapter,
    pub er_adversarial: CoreAdapter,
    pub temporal: CoreAdapter,
    pub retrieval: CoreAdapter,
    pub benchmarks: CoreAdapter,
    pub end_to_end: CoreAdapter,
}

/// The seven adapted phase-15 units, by role.
pub struct AdaptedPhase15 {
    pub db_upgrade: CoreAdapter,
    pub pipeline_status: CoreAdapter,
    pub dry_run: CoreAdapter,
    pub explicit_execution: CoreAdapter,
    pub release_verification: CoreAdapter,
    pub production_docs: CoreAdapter,
    pub final_gate: CoreAdapter,
}

fn adapt(unit: Box<dyn CoreOrganelle>, codon: &str) -> CoreAdapter {
    CoreAdapter::from_unit(unit, codon, CoreMutation::ReadOnly, None)
}

/// Wrap the ten real phase-14 units. All ReadOnly, accurately.
pub fn adapted_phase14() -> AdaptedPhase14 {
    AdaptedPhase14 {
        corpus_generator: adapt(Box::new(assembly_phase_14::u1::SyntheticCorpusGenerator), "sg"),
        idempotency: adapt(Box::new(assembly_phase_14::u2::IdempotencyTestSuite), "it"),
        crash_injection: adapt(Box::new(assembly_phase_14::u3::CrashInjectionSuite), "ci"),
        differential: adapt(
            Box::new(assembly_phase_14::u4::DifferentialReproducibilityTests),
            "dr",
        ),
        deletion: adapt(Box::new(assembly_phase_14::u5::DeletionTests), "dt"),
        er_adversarial: adapt(Box::new(assembly_phase_14::u6::ErAdversarialTests), "ea"),
        temporal: adapt(Box::new(assembly_phase_14::u7::TemporalTests), "tt"),
        retrieval: adapt(Box::new(assembly_phase_14::u8::RetrievalCorrectnessTests), "rt"),
        benchmarks: adapt(Box::new(assembly_phase_14::u9::PerformanceBenchmarks), "pb"),
        end_to_end: adapt(Box::new(assembly_phase_14::u10::EndToEndAcceptanceTest), "ee"),
    }
}

/// Wrap the seven real phase-15 units. All ReadOnly, accurately.
pub fn adapted_phase15() -> AdaptedPhase15 {
    AdaptedPhase15 {
        db_upgrade: adapt(Box::new(assembly_phase_15::u1::DatabaseUpgradeCommand), "du"),
        pipeline_status: adapt(Box::new(assembly_phase_15::u2::PipelineStatusCommand), "st"),
        dry_run: adapt(Box::new(assembly_phase_15::u3::DryRunMode), "dy"),
        explicit_execution: adapt(
            Box::new(assembly_phase_15::u4::ExplicitExecutionMode),
            "ex",
        ),
        release_verification: adapt(
            Box::new(assembly_phase_15::u5::ReleaseVerification),
            "vr",
        ),
        production_docs: adapt(Box::new(assembly_phase_15::u6::ProductionDocumentation), "pd"),
        final_gate: adapt(Box::new(assembly_phase_15::u7::FinalReleaseGate), "fg"),
    }
}

/// Call one adapted unit's `execute` op under the given context, with
/// the real host as the HostRef (adapted units are pure and must never
/// need a host service — the host is passed for protocol uniformity,
/// and any host call they attempted would go through the real gates).
pub fn call_unit(
    adapter: &CoreAdapter,
    ctx: &CallContext,
    host: &dyn HostRef,
    input: Value,
) -> Result<Value, OrganelleError> {
    adapter.handle(ctx, host, OP_EXECUTE, input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_manifest::{validate_manifest_json, MutationClass as ManifestMutation};

    #[test]
    fn all_seventeen_manifests_validate() {
        let p14 = adapted_phase14();
        let p15 = adapted_phase15();
        for adapter in [
            &p14.corpus_generator,
            &p14.idempotency,
            &p14.crash_injection,
            &p14.differential,
            &p14.deletion,
            &p14.er_adversarial,
            &p14.temporal,
            &p14.retrieval,
            &p14.benchmarks,
            &p14.end_to_end,
            &p15.db_upgrade,
            &p15.pipeline_status,
            &p15.dry_run,
            &p15.explicit_execution,
            &p15.release_verification,
            &p15.production_docs,
            &p15.final_gate,
        ] {
            let v = serde_json::to_value(adapter.manifest()).unwrap();
            validate_manifest_json(&v).expect("adapter manifest validates");
        }
    }

    #[test]
    fn all_units_readonly_and_ungated() {
        let p14 = adapted_phase14();
        let p15 = adapted_phase15();
        for adapter in [
            &p14.corpus_generator,
            &p14.idempotency,
            &p14.crash_injection,
            &p14.differential,
            &p14.deletion,
            &p14.er_adversarial,
            &p14.temporal,
            &p14.retrieval,
            &p14.benchmarks,
            &p14.end_to_end,
            &p15.db_upgrade,
            &p15.pipeline_status,
            &p15.dry_run,
            &p15.explicit_execution,
            &p15.release_verification,
            &p15.production_docs,
            &p15.final_gate,
        ] {
            let m = adapter.manifest();
            assert_eq!(m.authority.mutation_class, ManifestMutation::ReadOnly);
            assert_eq!(m.authority.required_capability, None);
        }
    }

    #[test]
    fn wo158_cannot_pass_by_construction() {
        // The synthetic measurement uses ONE frac for both bounds:
        // throughput = min·(0.5+frac) needs frac ≥ 0.5, latency =
        // max·(0.5+frac) needs frac ≤ 0.5. Passing needs frac == 0.5
        // exactly on all four stages. Verify empirically: over 200
        // deterministic batches, the unit must fail (near-)always —
        // and record the exact pass count so a future fix is visible.
        use organelle_core::{Organelle as _, TypedValue, TypeRef, Layer};
        let unit = assembly_phase_14::u9::PerformanceBenchmarks;
        let mut passed = 0usize;
        for i in 0..200 {
            let batch = organelle_contracts::Batch {
                batch_id: format!("bench-probe-{i}"),
                stage: organelle_contracts::Stage::Staged,
                manifest_hash: format!("mh-{i}"),
                receipt_chain_head: format!("rh-{i}"),
            };
            let tv = TypedValue::new(
                TypeRef::new(Layer::Global, "Batch"),
                serde_json::to_value(&batch).unwrap(),
            );
            if unit.execute(std::slice::from_ref(&tv)).is_ok() {
                passed += 1;
            }
        }
        // Expect 0; allow at most 1 (a 1/1000^4 coincidence would be a
        // miracle, but the test must not be flaky by construction).
        assert!(passed <= 1, "WO-158 passed {passed}/200 — the measurement changed");
    }

    #[test]
    fn wo161_output_is_fabricated() {
        // Pinned: WO-161 returns a hardcoded fabricated batch. The
        // flow must never chain it forward.
        use organelle_core::{Organelle as _, TypedValue, TypeRef, Layer};
        let unit = assembly_phase_15::u2::PipelineStatusCommand;
        let batch = organelle_contracts::Batch {
            batch_id: "real-batch".into(),
            stage: organelle_contracts::Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        };
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );
        let out = unit.execute(std::slice::from_ref(&tv)).unwrap();
        let out_batch: organelle_contracts::Batch =
            serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(out_batch.batch_id, "status-report-fabricated");
        assert_eq!(out_batch.manifest_hash, "fabricated-status-hash-001");
    }
}
