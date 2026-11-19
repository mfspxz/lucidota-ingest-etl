//! Adapted phase-6, phase-7 and phase-8 units: the twenty-two wiring
//! units (WO-070–077, WO-080–087, WO-090–095) wrapped in `CoreAdapter`
//! for the organelle-host production path.
//!
//! Mutation class is EXPLICIT per unit. All twenty-two units declare
//! ReadOnly, and the declaration is TRUE for all of them: a grep sweep
//! of every unit (2026-11-18) found no `std::fs`, `File`, rusqlite,
//! `Command`, network, or static-mutation call in any phase-6, phase-7
//! or phase-8 unit. The sweep is recorded in INTEGRATION-NOTE.md §5.
//! There is no lie to correct here; the adapters keep each unit's
//! declared class, and the tests below pin that the units still declare
//! ReadOnly (if a unit is ever fixed to write, the pin names the
//! change).
//!
//! Codons are 2 lowercase alphanumeric chars (manifest rule), unique
//! within this crate: ec/ev/de/ea/ch/cd/er/cm (phase 6),
//! en/bk/cs/mt/ca/rm/es/eq (phase 7), bs/ss/sa/tp/pv/gc (phase 8).
//!
//! Two adapted units are NOT on the main production wire:
//! * `split` (u7 phase 7, WO-086) is a repair op — it errors for any
//!   entity with empty `merged_from`. The flow calls it only for
//!   entity ids listed in `ExtractConfig.split_entity_ids`.
//! * `cross_chunk` has no counterpart here; see etl-parse.

use organelle_core::{MutationClass as CoreMutation, Organelle as CoreOrganelle};
use organelle_core_adapter::{CoreAdapter, OP_EXECUTE};
use organelle_host::{CallContext, HostRef, Organelle as HostOrganelle, OrganelleError};
use serde_json::Value;

/// The eight adapted phase-6 units, by role (not a Vec — the flow
/// calls each by name, and a positional mix-up would be silent).
pub struct AdaptedPhase6 {
    pub contract: CoreAdapter,
    pub versioning: CoreAdapter,
    pub deterministic: CoreAdapter,
    pub anchoring: CoreAdapter,
    pub confidence: CoreAdapter,
    pub contradiction: CoreAdapter,
    pub reconciliation: CoreAdapter,
    pub coverage: CoreAdapter,
}

/// The eight adapted phase-7 units, by role.
pub struct AdaptedPhase7 {
    pub normalization: CoreAdapter,
    pub blocking: CoreAdapter,
    pub scoring: CoreAdapter,
    pub thresholds: CoreAdapter,
    pub canonical: CoreAdapter,
    pub merges: CoreAdapter,
    pub split: CoreAdapter,
    pub quality: CoreAdapter,
}

/// The six adapted phase-8 units, by role.
pub struct AdaptedPhase8 {
    pub bitemporal: CoreAdapter,
    pub supersession: CoreAdapter,
    pub authority: CoreAdapter,
    pub provenance: CoreAdapter,
    pub verification: CoreAdapter,
    pub consistency: CoreAdapter,
}

fn adapt(unit: Box<dyn CoreOrganelle>, codon: &str) -> CoreAdapter {
    CoreAdapter::from_unit(unit, codon, CoreMutation::ReadOnly, None)
}

/// Wrap the eight real phase-6 units. All ReadOnly, no capability
/// gate (verified truthful — see module docs).
pub fn adapted_phase6() -> AdaptedPhase6 {
    AdaptedPhase6 {
        contract: adapt(Box::new(assembly_phase_6::u1::ExtractionContract), "ec"),
        versioning: adapt(Box::new(assembly_phase_6::u2::ExtractorVersioning), "ev"),
        deterministic: adapt(Box::new(assembly_phase_6::u3::DeterministicExtraction), "de"),
        anchoring: adapt(Box::new(assembly_phase_6::u4::EvidenceAnchoring), "ea"),
        confidence: adapt(Box::new(assembly_phase_6::u5::ConfidenceHandling), "ch"),
        contradiction: adapt(Box::new(assembly_phase_6::u6::ContradictionDetection), "cd"),
        reconciliation: adapt(Box::new(assembly_phase_6::u7::ExtractionReconciliation), "er"),
        coverage: adapt(Box::new(assembly_phase_6::u8::ExtractionCoverageMetrics), "cm"),
    }
}

/// Wrap the eight real phase-7 units. All ReadOnly, no capability
/// gate (verified truthful — see module docs).
pub fn adapted_phase7() -> AdaptedPhase7 {
    AdaptedPhase7 {
        normalization: adapt(Box::new(assembly_phase_7::u1::EntityNormalization), "en"),
        blocking: adapt(Box::new(assembly_phase_7::u2::BlockingKeys), "bk"),
        scoring: adapt(Box::new(assembly_phase_7::u3::CandidateScoring), "cs"),
        thresholds: adapt(Box::new(assembly_phase_7::u4::MergeThresholds), "mt"),
        canonical: adapt(Box::new(assembly_phase_7::u5::CanonicalEntityAssignment), "ca"),
        merges: adapt(Box::new(assembly_phase_7::u6::ReversibleMerges), "rm"),
        split: adapt(Box::new(assembly_phase_7::u7::EntitySplit), "es"),
        quality: adapt(Box::new(assembly_phase_7::u8::ErQualityEvaluation), "eq"),
    }
}

/// Wrap the six real phase-8 units. All ReadOnly, no capability gate
/// (verified truthful — see module docs).
pub fn adapted_phase8() -> AdaptedPhase8 {
    AdaptedPhase8 {
        bitemporal: adapt(Box::new(assembly_phase_8::u1::BitemporalSemantics), "bs"),
        supersession: adapt(Box::new(assembly_phase_8::u2::Supersession), "ss"),
        authority: adapt(Box::new(assembly_phase_8::u3::SourceAuthority), "sa"),
        provenance: adapt(Box::new(assembly_phase_8::u4::TripleProvenance), "tp"),
        verification: adapt(Box::new(assembly_phase_8::u5::ProvenanceVerification), "pv"),
        consistency: adapt(Box::new(assembly_phase_8::u6::GraphConsistencyTests), "gc"),
    }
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

/// Call a fan-out unit and normalize the adapter's output shape:
/// null → empty vec, bare value → one-element vec, array → the vec.
/// (The adapter returns a bare value for one output, an array for many,
/// null for zero.)
pub fn call_unit_many(
    adapter: &CoreAdapter,
    ctx: &CallContext,
    host: &dyn HostRef,
    input: Value,
) -> Result<Vec<Value>, OrganelleError> {
    let out = call_unit(adapter, ctx, host, input)?;
    match out {
        Value::Null => Ok(vec![]),
        Value::Array(items) => Ok(items),
        single => Ok(vec![single]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_manifest::{validate_manifest_json, MutationClass as ManifestMutation};

    fn all_adapters<'a>(
        a6: &'a AdaptedPhase6,
        a7: &'a AdaptedPhase7,
        a8: &'a AdaptedPhase8,
    ) -> Vec<&'a CoreAdapter> {
        vec![
            &a6.contract,
            &a6.versioning,
            &a6.deterministic,
            &a6.anchoring,
            &a6.confidence,
            &a6.contradiction,
            &a6.reconciliation,
            &a6.coverage,
            &a7.normalization,
            &a7.blocking,
            &a7.scoring,
            &a7.thresholds,
            &a7.canonical,
            &a7.merges,
            &a7.split,
            &a7.quality,
            &a8.bitemporal,
            &a8.supersession,
            &a8.authority,
            &a8.provenance,
            &a8.verification,
            &a8.consistency,
        ]
    }

    #[test]
    fn all_twenty_two_manifests_validate() {
        let a6 = adapted_phase6();
        let a7 = adapted_phase7();
        let a8 = adapted_phase8();
        for adapter in all_adapters(&a6, &a7, &a8) {
            let v = serde_json::to_value(adapter.manifest()).unwrap();
            validate_manifest_json(&v).expect("adapter manifest validates");
        }
    }

    #[test]
    fn all_adapted_readonly_with_no_capability_gate() {
        let a6 = adapted_phase6();
        let a7 = adapted_phase7();
        let a8 = adapted_phase8();
        for adapter in all_adapters(&a6, &a7, &a8) {
            let m = adapter.manifest();
            assert_eq!(
                m.authority.mutation_class,
                ManifestMutation::ReadOnly,
                "codon {} must adapt ReadOnly",
                m.codon
            );
            assert_eq!(m.authority.required_capability, None, "codon {}", m.codon);
        }
    }

    #[test]
    fn codons_are_two_chars_and_unique() {
        let a6 = adapted_phase6();
        let a7 = adapted_phase7();
        let a8 = adapted_phase8();
        let mut codons: Vec<String> = all_adapters(&a6, &a7, &a8)
            .into_iter()
            .map(|a| a.manifest().codon)
            .collect();
        assert_eq!(codons.len(), 22);
        for c in &codons {
            assert_eq!(c.len(), 2, "codon {c}");
            assert!(c.chars().all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit()));
        }
        codons.sort();
        codons.dedup();
        assert_eq!(codons.len(), 22, "codons must be unique");
    }

    #[test]
    fn units_still_declare_readonly_no_lie() {
        // Pin: every phase-6/7/8 unit declares ReadOnly, and the grep
        // sweep (INTEGRATION-NOTE.md §5) found no writes behind the
        // declaration. If a unit ever starts writing, this pin names
        // the change and the adapter must be corrected, not the unit.
        let units: Vec<Box<dyn CoreOrganelle>> = vec![
            Box::new(assembly_phase_6::u1::ExtractionContract),
            Box::new(assembly_phase_6::u2::ExtractorVersioning),
            Box::new(assembly_phase_6::u3::DeterministicExtraction),
            Box::new(assembly_phase_6::u4::EvidenceAnchoring),
            Box::new(assembly_phase_6::u5::ConfidenceHandling),
            Box::new(assembly_phase_6::u6::ContradictionDetection),
            Box::new(assembly_phase_6::u7::ExtractionReconciliation),
            Box::new(assembly_phase_6::u8::ExtractionCoverageMetrics),
            Box::new(assembly_phase_7::u1::EntityNormalization),
            Box::new(assembly_phase_7::u2::BlockingKeys),
            Box::new(assembly_phase_7::u3::CandidateScoring),
            Box::new(assembly_phase_7::u4::MergeThresholds),
            Box::new(assembly_phase_7::u5::CanonicalEntityAssignment),
            Box::new(assembly_phase_7::u6::ReversibleMerges),
            Box::new(assembly_phase_7::u7::EntitySplit),
            Box::new(assembly_phase_7::u8::ErQualityEvaluation),
            Box::new(assembly_phase_8::u1::BitemporalSemantics),
            Box::new(assembly_phase_8::u2::Supersession),
            Box::new(assembly_phase_8::u3::SourceAuthority),
            Box::new(assembly_phase_8::u4::TripleProvenance),
            Box::new(assembly_phase_8::u5::ProvenanceVerification),
            Box::new(assembly_phase_8::u6::GraphConsistencyTests),
        ];
        assert_eq!(units.len(), 22);
        for u in &units {
            assert_eq!(
                u.mutation_class(),
                CoreMutation::ReadOnly,
                "unit {} must still declare ReadOnly",
                u.name()
            );
        }
    }
}
