//! Adapted phase-3 units: the six wiring units (WO-040–045) wrapped in
//! `CoreAdapter` for the organelle-host production path.
//!
//! Mutation class is EXPLICIT per unit (the adapter's `from_unit`
//! parameter exists so the adapter layer can correct a unit's lie):
//!
//! * u1 SourceDiscovery — ReadOnly (walks, does not write).
//! * u2 RawLanding — Write + `etl.write` (lands bytes under `cas/`).
//!   The unit itself declares Write in the wiring version.
//! * u3 RawVerification — ReadOnly (hashes bytes, writes nothing).
//! * u4 DuplicateDetection — **Write + `etl.write`, CORRECTED AT THIS
//!   LAYER.** The unit declares ReadOnly but WRITES to a SQLite file
//!   (`dedup_store.db`) — the second ReadOnly lie (see
//!   INTEGRATION-NOTE.md §5). The unit is not edited; the adapter
//!   declares the truth and gates it.
//! * u5 IdempotentIngestion — ReadOnly (in-memory ledger only).
//! * u6 SourceDeletion — ReadOnly (emits a Batch; deletes nothing —
//!   the batch is an invalidation record, not a filesystem delete).
//!
//! Codons match the Phase A proof
//! (`organelle-core-adapter/tests/phase_a_proof.rs`: sd/rl/rv/dd/ii/sl)
//! so the two harnesses agree on unit identity.

use organelle_core::{MutationClass as CoreMutation, Organelle as CoreOrganelle};
use organelle_core_adapter::{CoreAdapter, OP_EXECUTE};
use organelle_host::{CallContext, HostRef, Organelle as HostOrganelle, OrganelleError};
use serde_json::Value;

/// The six adapted phase-3 units, by role (not a Vec — the flow calls
/// each by name, and a positional mix-up would be silent).
pub struct AdaptedPhase3 {
    pub discovery: CoreAdapter,
    pub landing: CoreAdapter,
    pub verification: CoreAdapter,
    pub dedup: CoreAdapter,
    pub idempotency: CoreAdapter,
    pub deletion: CoreAdapter,
}

fn adapt(
    unit: Box<dyn CoreOrganelle>,
    codon: &str,
    mutation: CoreMutation,
    capability: Option<&str>,
) -> CoreAdapter {
    CoreAdapter::from_unit(unit, codon, mutation, capability.map(str::to_string))
}

/// Wrap the six real phase-3 units. u4 is adapted as Write (lie
/// correction — see module docs); all other units keep their own
/// declared class.
pub fn adapted_phase3() -> AdaptedPhase3 {
    AdaptedPhase3 {
        discovery: adapt(
            Box::new(assembly::u1::SourceDiscovery),
            "sd",
            CoreMutation::ReadOnly,
            None,
        ),
        landing: adapt(
            Box::new(assembly::u2::RawLanding),
            "rl",
            CoreMutation::Write,
            Some(organelle_core_adapter::CAP_ETL_WRITE),
        ),
        verification: adapt(
            Box::new(assembly::u3::RawVerification),
            "rv",
            CoreMutation::ReadOnly,
            None,
        ),
        dedup: adapt(
            Box::new(assembly::u4::DuplicateDetection),
            "dd",
            CoreMutation::Write,
            Some(organelle_core_adapter::CAP_ETL_WRITE),
        ),
        idempotency: adapt(
            Box::new(assembly::u5::IdempotentIngestion),
            "ii",
            CoreMutation::ReadOnly,
            None,
        ),
        deletion: adapt(
            Box::new(assembly::u6::SourceDeletion),
            "sl",
            CoreMutation::ReadOnly,
            None,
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
    use organelle_manifest::{validate_manifest_json, MutationClass as ManifestMutation};

    #[test]
    fn all_six_manifests_validate() {
        let a = adapted_phase3();
        for adapter in [
            &a.discovery,
            &a.landing,
            &a.verification,
            &a.dedup,
            &a.idempotency,
            &a.deletion,
        ] {
            let v = serde_json::to_value(adapter.manifest()).unwrap();
            validate_manifest_json(&v).expect("adapter manifest validates");
        }
    }

    #[test]
    fn u4_adapted_as_write_gated_on_etl_write() {
        let a = adapted_phase3();
        let m = a.dedup.manifest();
        assert_eq!(m.codon, "dd");
        assert_eq!(m.authority.mutation_class, ManifestMutation::Write);
        assert_eq!(
            m.authority.required_capability.as_deref(),
            Some(organelle_core_adapter::CAP_ETL_WRITE)
        );
        // And the UNIT still declares ReadOnly — the lie is in the
        // unit, the truth is in the adapter. If the unit is ever
        // fixed, this test names the change.
        let unit = assembly::u4::DuplicateDetection;
        assert_eq!(
            unit.mutation_class(),
            CoreMutation::ReadOnly,
            "unit still declares ReadOnly (the lie); adapter corrects it"
        );
    }

    #[test]
    fn u2_adapted_as_write_gated_on_etl_write() {
        let a = adapted_phase3();
        let m = a.landing.manifest();
        assert_eq!(m.authority.mutation_class, ManifestMutation::Write);
        assert_eq!(
            m.authority.required_capability.as_deref(),
            Some(organelle_core_adapter::CAP_ETL_WRITE)
        );
    }

    #[test]
    fn readonly_units_have_no_capability_gate() {
        let a = adapted_phase3();
        for adapter in [&a.discovery, &a.verification, &a.idempotency, &a.deletion] {
            let m = adapter.manifest();
            assert_eq!(m.authority.mutation_class, ManifestMutation::ReadOnly);
            assert_eq!(m.authority.required_capability, None);
        }
    }
}
