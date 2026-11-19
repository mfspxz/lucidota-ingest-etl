//! Adapted phase-10, phase-11, and phase-9-u7 units: the wiring units
//! (WO-110–118, WO-120–128, plus WO-106 for post-write consistency)
//! wrapped in `CoreAdapter` for the organelle-host production path.
//!
//! Mutation class is EXPLICIT per unit. All nineteen units declare
//! ReadOnly and a grep of every unit's source (2026-11-18) found NO
//! filesystem or DB writes — no mutation lie in phases 9/10/11 (see
//! INTEGRATION-NOTE.md §5). Every adapter is therefore ReadOnly with
//! no capability gate. The stage's REAL writes happen in `db.rs`
//! (rusqlite, behind the working-copy guard + single-writer lock), NOT
//! through any adapted unit.
//!
//! Flow roles (adaptation is NOT endorsement):
//!
//! Phase 10 — batch staging:
//! * u1 BatchStaging (WO-110) — called. Real sealed receipt chain
//!   (per-embedding batch; the stage chains the per-embedding batches
//!   in its own receipt).
//! * u2 BatchValidation (WO-111) — called. Real fail-closed checks
//!   (staged + non-empty hashes) → Validated. The unit's thin checks
//!   are supplemented by the REAL krx-etl checks (`mappers::
//!   run_krx_checks`, WO-111 library adoption), which run first and
//!   fail the run closed before any DB write.
//! * u3 AtomicPublication (WO-112) — called. Real seal + publish.
//! * u4 PublicationManifest (WO-113) — adapted, NOT called by the flow.
//!   Its manifest "verification" is VACUOUS: it builds the manifest
//!   from the batch itself (`receipt_head = batch.receipt_chain_head`,
//!   hard-coded `build_id: "build-123"`, invented counts
//!   `{"entities": 100, "triples": 500}`), so `verify()` always passes.
//!   The real manifest is the stage receipt (`receipt.rs`), which
//!   adopts the krx-etl `RunManifest` DESIGN with SHA-256 (WO-113).
//! * u5 CrashRecovery (WO-114) — adapted, NOT called in the publish
//!   path. It is a legitimate simulation harness, but `execute()`
//!   REWRITES the batch's `manifest_hash`/`receipt_chain_head` with
//!   simulated values — calling it would corrupt the seal chain. It is
//!   exercised in tests only (harness proof), never on a live batch.
//! * u6 IncrementalChangeDetection (WO-115) — called as a passthrough
//!   shape gate. The REAL change detection is the stage's DB comparison
//!   (stored vs supplied `source_hash`); the unit preserves batch
//!   identity and the stage does the detecting.
//! * u7 SelectiveInvalidation (WO-116) — called ONLY by the
//!   `plan_invalidation` entry point (real plan logic over caller-
//!   supplied changed sources/artifacts). NOT in the main publish path:
//!   it advances `receipt_chain_head` to the plan id, which would break
//!   the u1 seal chain on batches that need no invalidation.
//! * u8 BatchReplay (WO-117) — adapted, NOT called by the flow. Its
//!   replay is SIMULATED (pure passthrough); real replay needs the
//!   state store and is a Phase C rebuild (Child D) / etl-harness work.
//! * u9 DeletionPropagation (WO-118) — called (real plan logic). Main
//!   flow calls it with zero deletions (documented no-op plan);
//!   `plan_deletion` calls it with real events.
//!
//! Phase 11 — retry policy / operations:
//! * u1 RetryPolicy (WO-120) — called as a policy gate (fresh-batch
//!   passthrough; `execute()` hard-codes `attempts_used = 0`). Real
//!   retry decisions with attempt counts live in etl-embed's provider
//!   layer, which mirrors this unit's backoff math.
//! * u2 DeadLetterHandling (WO-121) — called as a passthrough gate.
//!   Real dead-letter persistence is the run receipt (failures recorded
//!   with full context, never dropped); no DLQ table is invented.
//! * u3 ResourceLimits (WO-122) — called as a budget gate. Real
//!   enforcement is the stage's batch-size cap (`max_items`).
//! * u4 Backpressure (WO-123) — called as a passthrough gate. Its AIMD
//!   signal is pseudo (derived from `batch_id.len()`); real
//!   backpressure is the stage's batch caps + single transaction.
//! * u5 SingleWriterDiscipline (WO-124) — called as a harness gate
//!   (its in-memory proof runs per batch). REAL enforcement is the
//!   stage's mutex + single connection + single transaction (`db.rs`).
//! * u6 WalManagement (WO-125) — adapted, NOT called by the flow. Its
//!   WAL management is SIMULATED (pure passthrough); the real WAL
//!   policy is `db.rs` (`journal_mode=WAL` + checkpoint). A Phase C
//!   rebuild (Child D).
//! * u7 StructuredLogging (WO-126) — called. Real deterministic log
//!   records, attached to the run receipt.
//! * u8 Metrics (WO-127) — adapted, NOT called by the flow. Its metrics
//!   are FABRICATED (passthrough, "conceptually reporting"); the real
//!   metrics are the stage's measured counts (rows written, durations)
//!   in the receipt. A Phase C rebuild (Child D).
//! * u9 OperationalHealthChecks (WO-128) — called as a typed gate
//!   (attaches its report; all-live by construction — its evaluation
//!   is a stub). REAL health is `health.rs` (krx-health design: 5
//!   failures → auto-disable, operator re-enable), reported separately
//!   in the receipt.
//!
//! Phase 9 — consistency:
//! * u7 IndexConsistencyChecks (WO-106) — called with REAL post-write
//!   index sets read back from the DB inside the transaction (before
//!   commit — a failed check rolls the transaction back). The bare-
//!   embedding call is trivially consistent and is never used.
//!
//! Codons are 2 lowercase alphanumeric chars, unique within this crate
//! (phase-9 u7 takes "ix" because phase-10 u6 already holds "ic").

use organelle_core::{MutationClass as CoreMutation, Organelle as CoreOrganelle};
use organelle_core_adapter::{CoreAdapter, OP_EXECUTE};
use organelle_host::{CallContext, HostRef, Organelle as HostOrganelle, OrganelleError};
use serde_json::Value;

/// The nine adapted phase-10 units, by role.
pub struct AdaptedPhase10 {
    pub staging: CoreAdapter,
    pub validation: CoreAdapter,
    pub publication: CoreAdapter,
    pub manifest: CoreAdapter,
    pub crash_recovery: CoreAdapter,
    pub change_detection: CoreAdapter,
    pub invalidation: CoreAdapter,
    pub replay: CoreAdapter,
    pub deletion: CoreAdapter,
}

/// The nine adapted phase-11 units, by role.
pub struct AdaptedPhase11 {
    pub retry_policy: CoreAdapter,
    pub dead_letter: CoreAdapter,
    pub resource_limits: CoreAdapter,
    pub backpressure: CoreAdapter,
    pub single_writer: CoreAdapter,
    pub wal: CoreAdapter,
    pub logging: CoreAdapter,
    pub metrics: CoreAdapter,
    pub health_checks: CoreAdapter,
}

fn adapt(unit: Box<dyn CoreOrganelle>, codon: &str) -> CoreAdapter {
    CoreAdapter::from_unit(unit, codon, CoreMutation::ReadOnly, None)
}

pub fn adapted_phase10() -> AdaptedPhase10 {
    AdaptedPhase10 {
        staging: adapt(Box::new(assembly_phase10::u1::BatchStaging), "bs"),
        validation: adapt(Box::new(assembly_phase10::u2::BatchValidation), "bv"),
        publication: adapt(Box::new(assembly_phase10::u3::AtomicPublication), "ap"),
        manifest: adapt(Box::new(assembly_phase10::u4::PublicationManifest), "pm"),
        crash_recovery: adapt(Box::new(assembly_phase10::u5::CrashRecovery), "cr"),
        change_detection: adapt(
            Box::new(assembly_phase10::u6::IncrementalChangeDetection),
            "ic",
        ),
        invalidation: adapt(Box::new(assembly_phase10::u7::SelectiveInvalidation), "si"),
        replay: adapt(Box::new(assembly_phase10::u8::BatchReplay), "br"),
        deletion: adapt(Box::new(assembly_phase10::u9::DeletionPropagation), "dp"),
    }
}

pub fn adapted_phase11() -> AdaptedPhase11 {
    AdaptedPhase11 {
        retry_policy: adapt(Box::new(assembly_phase11::u1::RetryPolicy), "rp"),
        dead_letter: adapt(Box::new(assembly_phase11::u2::DeadLetterHandling), "dl"),
        resource_limits: adapt(Box::new(assembly_phase11::u3::ResourceLimits), "rl"),
        backpressure: adapt(Box::new(assembly_phase11::u4::Backpressure), "bp"),
        single_writer: adapt(Box::new(assembly_phase11::u5::SingleWriterDiscipline), "sw"),
        wal: adapt(Box::new(assembly_phase11::u6::WalManagement), "wm"),
        logging: adapt(Box::new(assembly_phase11::u7::StructuredLogging), "sl"),
        metrics: adapt(Box::new(assembly_phase11::u8::Metrics), "mt"),
        health_checks: adapt(Box::new(assembly_phase11::u9::OperationalHealthChecks), "oh"),
    }
}

/// Phase-9 u7 (WO-106), adapted for the stage's post-write consistency
/// check. Codon "ix" (phase-10 u6 holds "ic").
pub fn adapted_consistency() -> CoreAdapter {
    adapt(Box::new(assembly_phase9::u7::IndexConsistencyChecks), "ix")
}

/// Call one adapted unit's `execute` op under the given context, with
/// the real host as the HostRef (adapted units are pure and must never
/// need a host service — the host is passed for protocol uniformity).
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
    use organelle_contracts::{Batch, Stage};
    use organelle_manifest::{validate_manifest_json, MutationClass as ManifestMutation};

    fn all_adapters<'a>(
        p10: &'a AdaptedPhase10,
        p11: &'a AdaptedPhase11,
        c: &'a CoreAdapter,
    ) -> Vec<&'a CoreAdapter> {
        vec![
            &p10.staging,
            &p10.validation,
            &p10.publication,
            &p10.manifest,
            &p10.crash_recovery,
            &p10.change_detection,
            &p10.invalidation,
            &p10.replay,
            &p10.deletion,
            &p11.retry_policy,
            &p11.dead_letter,
            &p11.resource_limits,
            &p11.backpressure,
            &p11.single_writer,
            &p11.wal,
            &p11.logging,
            &p11.metrics,
            &p11.health_checks,
            c,
        ]
    }

    fn sample_batch() -> Batch {
        Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        }
    }

    #[test]
    fn all_nineteen_manifests_validate() {
        let p10 = adapted_phase10();
        let p11 = adapted_phase11();
        let c = adapted_consistency();
        for adapter in all_adapters(&p10, &p11, &c) {
            let v = serde_json::to_value(adapter.manifest()).unwrap();
            validate_manifest_json(&v).expect("adapter manifest validates");
        }
    }

    #[test]
    fn all_nineteen_adapted_as_readonly_with_no_gate() {
        // Pinned: no phase-10/11 unit writes (grep-verified
        // 2026-11-18). Real writes live in db.rs, not in any unit.
        let p10 = adapted_phase10();
        let p11 = adapted_phase11();
        let c = adapted_consistency();
        for adapter in all_adapters(&p10, &p11, &c) {
            let m = adapter.manifest();
            assert_eq!(
                m.authority.mutation_class,
                ManifestMutation::ReadOnly,
                "{} must stay ReadOnly",
                m.name
            );
            assert_eq!(m.authority.required_capability, None, "{}", m.name);
        }
    }

    #[test]
    fn codons_are_unique() {
        let p10 = adapted_phase10();
        let p11 = adapted_phase11();
        let c = adapted_consistency();
        let mut codons: Vec<String> =
            all_adapters(&p10, &p11, &c).iter().map(|x| x.manifest().codon).collect();
        codons.sort();
        codons.dedup();
        assert_eq!(codons.len(), 19);
    }

    /// Pin: u4 (WO-113) "verifies" a manifest it builds from the batch
    /// itself — its verify ALWAYS passes, even for an arbitrary receipt
    /// head. This is why the flow never calls u4: the real manifest is
    /// the stage receipt.
    #[test]
    fn u4_manifest_verify_is_vacuous() {
        use organelle_core::{Organelle as CoreOrganelle, TypedValue};
        let unit = assembly_phase10::u4::PublicationManifest;
        let batch = Batch {
            batch_id: "b1".into(),
            stage: Stage::Validated,
            manifest_hash: "arbitrary-hash-nobody-issued".into(),
            receipt_chain_head: "arbitrary-head".into(),
        };
        let tv = TypedValue::new(
            organelle_core::TypeRef::new(organelle_core::Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );
        let out = unit.execute(std::slice::from_ref(&tv)).unwrap();
        let published: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(published.stage, Stage::Published);
        // The unit's own RunManifest::verify is real logic (head
        // equality) — but the unit constructs the manifest FROM the
        // batch, so the check can never fail. Pin the construction:
        let m = assembly_phase10::u4::RunManifest {
            build_id: "build-123".into(),
            config_fingerprint: "cfg-abc".into(),
            counts: serde_json::json!({"entities": 100, "triples": 500}),
            receipt_head: "arbitrary-head".into(),
        };
        assert!(m.verify(&batch), "self-built manifest always verifies");
        let stale = Batch { receipt_chain_head: "different".into(), ..batch };
        assert!(!m.verify(&stale), "the verify LOGIC is real — only the lookup is fake");
    }

    /// Pin: u5 (WO-114) REWRITES the batch's manifest_hash and
    /// receipt_chain_head with simulated values. This is why the flow
    /// never calls it in the publish path: it would corrupt the seal.
    #[test]
    fn u5_crash_recovery_rewrites_batch_identity() {
        use organelle_core::{Organelle as CoreOrganelle, TypedValue};
        let unit = assembly_phase10::u5::CrashRecovery;
        let batch = sample_batch();
        let tv = TypedValue::new(
            organelle_core::TypeRef::new(organelle_core::Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );
        let out = unit.execute(std::slice::from_ref(&tv)).unwrap();
        let recovered: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(recovered.batch_id, batch.batch_id);
        assert_ne!(recovered.manifest_hash, batch.manifest_hash);
        assert_ne!(recovered.receipt_chain_head, batch.receipt_chain_head);
    }

    /// Pin: u8 (WO-117) replay, u6 (WO-125) WAL, and u8 (WO-127)
    /// metrics are pure passthroughs — simulated/fabricated behavior
    /// that adds nothing. This is why the flow never calls them.
    #[test]
    fn simulated_units_are_pure_passthroughs() {
        use organelle_core::{Organelle as CoreOrganelle, TypedValue};
        let batch = sample_batch();
        let mk = || {
            TypedValue::new(
                organelle_core::TypeRef::new(organelle_core::Layer::Global, "Batch"),
                serde_json::to_value(&batch).unwrap(),
            )
        };
        let replay = assembly_phase10::u8::BatchReplay
            .execute(std::slice::from_ref(&mk()))
            .unwrap();
        assert_eq!(replay[0].data, serde_json::to_value(&batch).unwrap());
        let wal = assembly_phase11::u6::WalManagement
            .execute(std::slice::from_ref(&mk()))
            .unwrap();
        assert_eq!(wal[0].data, serde_json::to_value(&batch).unwrap());
        let metrics = assembly_phase11::u8::Metrics
            .execute(std::slice::from_ref(&mk()))
            .unwrap();
        assert_eq!(metrics[0].data, serde_json::to_value(&batch).unwrap());
        // Metrics attaches NO metrics payload at all.
        assert!(metrics[0].data.get("metrics").is_none());
    }

    /// Pin: u9 (WO-128) reports all-live by construction (its
    /// evaluation only fails on an empty component name). The flow
    /// records its report as typed-interface output; real health is
    /// `health.rs`.
    #[test]
    fn u9_health_report_is_all_live_by_construction() {
        use organelle_core::{Organelle as CoreOrganelle, TypedValue};
        let unit = assembly_phase11::u9::OperationalHealthChecks;
        let tv = TypedValue::new(
            organelle_core::TypeRef::new(organelle_core::Layer::Global, "Batch"),
            serde_json::to_value(&sample_batch()).unwrap(),
        );
        let out = unit.execute(std::slice::from_ref(&tv)).unwrap();
        let report = &out[0].data["health_report"];
        assert_eq!(report["all_live"], true);
        assert_eq!(report["disabled_components"].as_array().unwrap().len(), 0);
    }

    /// Pin: phase-9 u7 fails a genuinely inconsistent batch through the
    /// ADAPTER (the flow's pre-commit check depends on this surfacing
    /// as an error, not a passthrough).
    #[test]
    fn u7_inconsistency_fails_through_adapter() {
        let c = adapted_consistency();
        let run_dir =
            std::env::temp_dir().join(format!("etl_stage_u7_{}", std::process::id()));
        let host = organelle_core_adapter::build_host(&run_dir).unwrap();
        let emb = organelle_contracts::Embedding {
            chunk_id: "c1".into(),
            vector_id: "v1".into(),
            dimensions: 3,
            vector: vec![0.1, 0.2, 0.3],
        };
        let payload = serde_json::json!({
            "embedding": serde_json::to_value(&emb).unwrap(),
            "batch": {
                "chunk_ids": ["c1", "c2"],
                "fts_chunk_ids": ["c1"],
                "vector_chunk_ids": ["c1"],
            }
        });
        let err = call_unit(&c, &organelle_core_adapter::flow_context(), host.as_ref(), payload).unwrap_err();
        assert!(format!("{err:?}").contains("c2"), "{err:?}");
        let _ = std::fs::remove_dir_all(&run_dir);
    }
}
