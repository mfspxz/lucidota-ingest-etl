//! Adapted phase-4 and phase-5 units: the thirteen wiring units
//! (WO-050–055, WO-060–066) wrapped in `CoreAdapter` for the
//! organelle-host production path.
//!
//! Mutation class is EXPLICIT per unit. All thirteen units declare
//! ReadOnly, and the declaration is TRUE for all of them: a grep sweep
//! of every unit (2026-11-18) found no `std::fs`, `File`, rusqlite,
//! `Command`, network, or static-mutation call in any phase-4 or
//! phase-5 unit — the only `static` hit is a comment in u6 phase 4.
//! The sweep is recorded in INTEGRATION-NOTE.md §5. There is no lie to
//! correct here; the adapters keep each unit's declared class, and the
//! tests below pin that the units still declare ReadOnly (if a unit is
//! ever fixed to write, the pin names the change).
//!
//! Codons are 2 lowercase alphanumeric chars (manifest rule), unique
//! within this crate: pr/fd/bp/tn/pe/pg (phase 4), cs/dc/so/oh/cc/cr/cq
//! (phase 5).
//!
//! Two adapted units are NOT on the production wire:
//! * `golden` (u6 phase 4, WO-055) errors for any source outside its
//!   two-case golden corpus — a test harness, exercised directly in
//!   tests, never called by the flow.
//! * `cross_chunk` (u5 phase 5, WO-064) returns a report, not a Chunk —
//!   the flow calls it as a side channel and passes the original chunk
//!   on (see `mappers::parse_cross_chunk_report`).

use organelle_core::{MutationClass as CoreMutation, Organelle as CoreOrganelle};
use organelle_core_adapter::{CoreAdapter, OP_EXECUTE};
use organelle_host::{CallContext, HostRef, Organelle as HostOrganelle, OrganelleError};
use serde_json::Value;

/// The six adapted phase-4 units, by role (not a Vec — the flow calls
/// each by name, and a positional mix-up would be silent).
pub struct AdaptedPhase4 {
    pub registry: CoreAdapter,
    pub format_detection: CoreAdapter,
    pub bounded_parsing: CoreAdapter,
    pub normalization: CoreAdapter,
    pub error_taxonomy: CoreAdapter,
    pub golden: CoreAdapter,
}

/// The seven adapted phase-5 units, by role.
pub struct AdaptedPhase5 {
    pub chunking: CoreAdapter,
    pub chunk_ids: CoreAdapter,
    pub offsets: CoreAdapter,
    pub overlap: CoreAdapter,
    pub cross_chunk: CoreAdapter,
    pub reconciliation: CoreAdapter,
    pub quality_ledger: CoreAdapter,
}

fn adapt(unit: Box<dyn CoreOrganelle>, codon: &str) -> CoreAdapter {
    CoreAdapter::from_unit(unit, codon, CoreMutation::ReadOnly, None)
}

/// Wrap the six real phase-4 units. All ReadOnly, no capability gate
/// (verified truthful — see module docs).
pub fn adapted_phase4() -> AdaptedPhase4 {
    AdaptedPhase4 {
        registry: adapt(Box::new(assembly_phase_4::u1::ParserRegistry), "pr"),
        format_detection: adapt(Box::new(assembly_phase_4::u2::FormatDetection), "fd"),
        bounded_parsing: adapt(Box::new(assembly_phase_4::u3::BoundedParsing), "bp"),
        normalization: adapt(Box::new(assembly_phase_4::u4::TextNormalization), "tn"),
        error_taxonomy: adapt(Box::new(assembly_phase_4::u5::ParserErrorTaxonomy), "pe"),
        golden: adapt(Box::new(assembly_phase_4::u6::ParserGoldenTests), "pg"),
    }
}

/// Wrap the seven real phase-5 units. All ReadOnly, no capability gate
/// (verified truthful — see module docs).
pub fn adapted_phase5() -> AdaptedPhase5 {
    AdaptedPhase5 {
        chunking: adapt(Box::new(assembly_phase_5::u1::ChunkingSpec), "cs"),
        chunk_ids: adapt(Box::new(assembly_phase_5::u2::DeterministicChunkIds), "dc"),
        offsets: adapt(Box::new(assembly_phase_5::u3::SourceOffsets), "so"),
        overlap: adapt(Box::new(assembly_phase_5::u4::OverlapHandling), "oh"),
        cross_chunk: adapt(Box::new(assembly_phase_5::u5::CrossChunkContext), "cc"),
        reconciliation: adapt(Box::new(assembly_phase_5::u6::ChunkReconciliation), "cr"),
        quality_ledger: adapt(Box::new(assembly_phase_5::u7::ChunkQualityLedger), "cq"),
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

    fn all_adapters4(a: &AdaptedPhase4) -> Vec<&CoreAdapter> {
        vec![
            &a.registry,
            &a.format_detection,
            &a.bounded_parsing,
            &a.normalization,
            &a.error_taxonomy,
            &a.golden,
        ]
    }

    fn all_adapters5(a: &AdaptedPhase5) -> Vec<&CoreAdapter> {
        vec![
            &a.chunking,
            &a.chunk_ids,
            &a.offsets,
            &a.overlap,
            &a.cross_chunk,
            &a.reconciliation,
            &a.quality_ledger,
        ]
    }

    #[test]
    fn all_thirteen_manifests_validate() {
        let a4 = adapted_phase4();
        let a5 = adapted_phase5();
        for adapter in all_adapters4(&a4).into_iter().chain(all_adapters5(&a5)) {
            let v = serde_json::to_value(adapter.manifest()).unwrap();
            validate_manifest_json(&v).expect("adapter manifest validates");
        }
    }

    #[test]
    fn all_adapted_readonly_with_no_capability_gate() {
        let a4 = adapted_phase4();
        let a5 = adapted_phase5();
        for adapter in all_adapters4(&a4).into_iter().chain(all_adapters5(&a5)) {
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
        let a4 = adapted_phase4();
        let a5 = adapted_phase5();
        let mut codons: Vec<String> = all_adapters4(&a4)
            .into_iter()
            .chain(all_adapters5(&a5))
            .map(|a| a.manifest().codon)
            .collect();
        assert_eq!(codons.len(), 13);
        for c in &codons {
            assert_eq!(c.len(), 2, "codon {c}");
            assert!(c.chars().all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit()));
        }
        codons.sort();
        codons.dedup();
        assert_eq!(codons.len(), 13, "codons must be unique");
    }

    #[test]
    fn units_still_declare_readonly_no_lie() {
        // Pin: every phase-4/5 unit declares ReadOnly, and the grep
        // sweep (INTEGRATION-NOTE.md §5) found no writes behind the
        // declaration. If a unit ever starts writing, this pin names
        // the change and the adapter must be corrected, not the unit.
        let units: Vec<Box<dyn CoreOrganelle>> = vec![
            Box::new(assembly_phase_4::u1::ParserRegistry),
            Box::new(assembly_phase_4::u2::FormatDetection),
            Box::new(assembly_phase_4::u3::BoundedParsing),
            Box::new(assembly_phase_4::u4::TextNormalization),
            Box::new(assembly_phase_4::u5::ParserErrorTaxonomy),
            Box::new(assembly_phase_4::u6::ParserGoldenTests),
            Box::new(assembly_phase_5::u1::ChunkingSpec),
            Box::new(assembly_phase_5::u2::DeterministicChunkIds),
            Box::new(assembly_phase_5::u3::SourceOffsets),
            Box::new(assembly_phase_5::u4::OverlapHandling),
            Box::new(assembly_phase_5::u5::CrossChunkContext),
            Box::new(assembly_phase_5::u6::ChunkReconciliation),
            Box::new(assembly_phase_5::u7::ChunkQualityLedger),
        ];
        assert_eq!(units.len(), 13);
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
