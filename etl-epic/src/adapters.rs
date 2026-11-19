//! Adapted epic units: the nine wired epic units wrapped in
//! `CoreAdapter` for the organelle-host production path.
//!
//! Every unit declares ReadOnly and every declaration is ACCURATE — the
//! write grep over the epic assembly found no filesystem/DB writes in
//! any unit. No lie correction in this crate.
//!
//! The honest-behavior notes (what each unit actually does, read from
//! source):
//!
//! * WO-171 CanonicalSourceEventIdentity — real (event_id =
//!   stable_id(text), verb `canonical_source_event`, Proven).
//! * WO-172 TimestampProvenance — the state→provenance mapping is
//!   computed internally and DISCARDED: execute only ever writes
//!   Unknown when the input is already Unknown, so its output is
//!   effectively the input triple unchanged. The hand-rolled date
//!   parser (`parse_provenance`) is dead code, never called. PORT
//!   verdict: PARTIAL (see lib.rs).
//! * WO-173 CrossExportDeduplication — execute is a single-triple
//!   pass-through; the real merge is the public `merge_pair`, which the
//!   stage's dedup flow calls. REUSE verdict: ADOPTED (pattern —
//!   krx-dedup algorithm in `dedup.rs`).
//! * WO-174 EvidenceBackedAgentExtraction — real filter: drops triples
//!   without provenance by returning ZERO outputs. Through the adapter
//!   (fan-out validation: single-output units may emit 0..N) that
//!   surfaces as `Ok(Value::Null)` — the DROP PROTOCOL (see
//!   `is_drop_error` for the legacy error form): the flow maps a Null
//!   output to a drop, never to a failure.
//! * WO-175 ExclusionPropagation — real metric (marker-based exclusion
//!   → Unknown). PORT verdict: DIVERGENT from the hypertimeline model
//!   (regex mention-match + drop) — recorded in lib.rs, not papered
//!   over.
//! * WO-176 TimelineReconciliation — stub (PORT+R, Phase C rebuild):
//!   the typed-triple path is identity; the comma-string stub path
//!   fabricates a Proven `reconciled_timeline` triple. The flow feeds
//!   it typed triples ONLY.
//! * WO-177 BuildManifestConsistency — real (field extraction in three
//!   forms + README labels, missing-field rule, cross-artifact
//!   consistency). REUSE verdict: ADOPTED (design — RunManifest
//!   seal/verify design, SHA-256 here).
//! * WO-178 ChronologicalTemporalQa — pass-through stub (EXTEND+R,
//!   Phase C rebuild: keyword QA deferred).
//! * WO-179 HistoricalReconstructionEvaluation — real scoring (answer
//!   + evidence + uncertainty, unresolved handling).
//!
//! Codons are 2 lowercase alphanumeric chars, distinct from custody's
//! (sd/rl/rv/dd/ii/sl), guard's, and harness's so no two adapted units
//! share an identity.

use organelle_core::{MutationClass as CoreMutation, Organelle as CoreOrganelle};
use organelle_core_adapter::{CoreAdapter, OP_EXECUTE};
use organelle_host::{CallContext, HostRef, Organelle as HostOrganelle, OrganelleError};
use serde_json::Value;

/// The WO-174 drop protocol, LEGACY form: before the adapter's fan-out
/// fix, zero outputs surfaced as organelle-core's strict
/// `validate_outputs` error ("expected 1 outputs, got 0"). The current
/// adapter maps zero outputs to `Ok(Value::Null)` (see the flow's
/// WO-174 arm), and the Null form is the live drop signal. This
/// predicate + fragment are kept as a fallback pin: if the adapter
/// ever reverts to strict validation, the flow still maps the error
/// to a drop. The string is pinned by `adapters` tests; if the
/// core/adapter wording ever changes, the pin names it.
pub const DROP_ERROR_FRAGMENT: &str = "expected 1 outputs, got 0";

/// True iff this adapter error is WO-174's drop signal (zero outputs),
/// not a real failure.
pub fn is_drop_error(e: &OrganelleError) -> bool {
    format!("{e:?}").contains(DROP_ERROR_FRAGMENT)
}

/// The nine adapted epic units, by role.
pub struct AdaptedEpic {
    pub event_identity: CoreAdapter,
    pub timestamp_provenance: CoreAdapter,
    pub cross_export_dedup: CoreAdapter,
    pub evidence_filter: CoreAdapter,
    pub exclusion: CoreAdapter,
    pub timeline_reconciliation: CoreAdapter,
    pub build_manifest: CoreAdapter,
    pub temporal_qa: CoreAdapter,
    pub evaluation: CoreAdapter,
}

fn adapt(unit: Box<dyn CoreOrganelle>, codon: &str) -> CoreAdapter {
    CoreAdapter::from_unit(unit, codon, CoreMutation::ReadOnly, None)
}

/// Wrap the nine real epic units. All ReadOnly, accurately.
pub fn adapted_epic() -> AdaptedEpic {
    AdaptedEpic {
        event_identity: adapt(
            Box::new(assembly_epic::u1::CanonicalSourceEventIdentity),
            "ce",
        ),
        timestamp_provenance: adapt(Box::new(assembly_epic::u2::TimestampProvenance), "tp"),
        cross_export_dedup: adapt(
            Box::new(assembly_epic::u3::CrossExportDeduplication),
            "xd",
        ),
        evidence_filter: adapt(
            Box::new(assembly_epic::u4::EvidenceBackedAgentExtraction),
            "eb",
        ),
        exclusion: adapt(Box::new(assembly_epic::u5::ExclusionPropagation), "xp"),
        timeline_reconciliation: adapt(
            Box::new(assembly_epic::u6::TimelineReconciliation),
            "tr",
        ),
        build_manifest: adapt(Box::new(assembly_epic::u7::BuildManifestConsistency), "bm"),
        temporal_qa: adapt(Box::new(assembly_epic::u8::ChronologicalTemporalQa), "tq"),
        evaluation: adapt(
            Box::new(assembly_epic::u9::HistoricalReconstructionEvaluation),
            "he",
        ),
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
    use organelle_contracts::{EvidenceAnchor, State, Triple};
    use organelle_manifest::{validate_manifest_json, MutationClass as ManifestMutation};

    #[test]
    fn all_nine_manifests_validate() {
        let a = adapted_epic();
        for adapter in [
            &a.event_identity,
            &a.timestamp_provenance,
            &a.cross_export_dedup,
            &a.evidence_filter,
            &a.exclusion,
            &a.timeline_reconciliation,
            &a.build_manifest,
            &a.temporal_qa,
            &a.evaluation,
        ] {
            let v = serde_json::to_value(adapter.manifest()).unwrap();
            validate_manifest_json(&v).expect("adapter manifest validates");
        }
    }

    #[test]
    fn all_units_readonly_and_ungated() {
        let a = adapted_epic();
        for adapter in [
            &a.event_identity,
            &a.timestamp_provenance,
            &a.cross_export_dedup,
            &a.evidence_filter,
            &a.exclusion,
            &a.timeline_reconciliation,
            &a.build_manifest,
            &a.temporal_qa,
            &a.evaluation,
        ] {
            let m = adapter.manifest();
            assert_eq!(m.authority.mutation_class, ManifestMutation::ReadOnly);
            assert_eq!(m.authority.required_capability, None);
        }
    }

    #[test]
    fn wo174_drop_surfaces_as_null() {
        // Pin the drop protocol (current form): an evidence-less triple
        // through the ADAPTER returns Ok(Null) — the unit emits zero
        // outputs and the adapter's fan-out validation maps that to
        // Null. The flow maps Null to a drop. (Pre-fan-out, this was
        // the "expected 1 outputs, got 0" error; the legacy predicate
        // is kept in is_drop_error as a fallback pin.)
        let a = adapted_epic();
        let host = {
            let dir = std::env::temp_dir()
                .join(format!("etl_epic_drop_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            organelle_core_adapter::build_host(&dir).expect("build host")
        };
        let no_evidence = Triple {
            subject: "Agent".into(),
            verb: "observed".into(),
            object: "Event".into(),
            state: State::Claimed,
            valid_from: 0,
            valid_to: 100,
            provenance: vec![],
        };
        let out = call_unit(
            &a.evidence_filter,
            &organelle_core_adapter::flow_context(),
            host.as_ref(),
            serde_json::to_value(&no_evidence).unwrap(),
        )
        .expect("drop surfaces as Ok, not Err");
        assert_eq!(out, Value::Null, "zero outputs map to Null (the drop signal)");
        // And a triple WITH evidence passes through.
        let with_evidence = Triple {
            provenance: vec![EvidenceAnchor {
                source_id: "s1".into(),
                chunk_id: "c1".into(),
                span: (0, 10),
            }],
            ..no_evidence
        };
        let out = call_unit(
            &a.evidence_filter,
            &organelle_core_adapter::flow_context(),
            host.as_ref(),
            serde_json::to_value(&with_evidence).unwrap(),
        )
        .expect("evidence-bearing triple passes");
        let back: Triple = serde_json::from_value(out).unwrap();
        assert_eq!(back.provenance.len(), 1);
    }

    #[test]
    fn wo176_stub_path_fabricates_proven_triple() {
        // Pinned so the flow's typed-only rule stays honest: feeding
        // the comma-string stub would fabricate a Proven triple out of
        // a string. The flow NEVER takes this path.
        use organelle_core::{Organelle as _, TypedValue, TypeRef, Layer};
        let unit = assembly_epic::u6::TimelineReconciliation;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            serde_json::json!("count=1,span=0-10,dupes=0"),
        );
        let out = unit.execute(std::slice::from_ref(&tv)).unwrap();
        let t: Triple = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(t.subject, "reconciled_timeline");
        assert_eq!(t.state, State::Proven);
    }

    #[test]
    fn wo172_output_is_effectively_identity() {
        // Pinned: WO-172's execute never changes a triple's state
        // (Proven stays Proven, Claimed stays Claimed, Unknown stays
        // Unknown) — the provenance classification is computed and
        // discarded. The flow records the step as a pass-through.
        use organelle_core::{Organelle as _, TypedValue, TypeRef, Layer};
        let unit = assembly_epic::u2::TimestampProvenance;
        for state in [State::Proven, State::Claimed, State::Unknown] {
            let t = Triple {
                subject: "a".into(),
                verb: "b".into(),
                object: "c".into(),
                state,
                valid_from: 0,
                valid_to: 100,
                provenance: vec![],
            };
            let tv = TypedValue::new(
                TypeRef::new(Layer::Global, "Triple"),
                serde_json::to_value(&t).unwrap(),
            );
            let out = unit.execute(std::slice::from_ref(&tv)).unwrap();
            let back: Triple = serde_json::from_value(out[0].data.clone()).unwrap();
            assert_eq!(back, t, "WO-172 must not change state {state:?}");
        }
    }
}
