//! Adapted phase-12/13 units: the twelve wired guard units wrapped in
//! `CoreAdapter` for the organelle-host production path.
//!
//! Mutation class is EXPLICIT per unit (the adapter's `from_unit`
//! parameter exists so the adapter layer can correct a unit's lie):
//!
//! Phase 12 (receipts + validation):
//! * WO-132 ContentSafety — ReadOnly (inspects bytes, writes nothing).
//! * WO-130 ThreatModel — ReadOnly (returns the static model).
//! * WO-131 PathSafety — ReadOnly (layer-1 checks; cap-std is the
//!   enforcement at integration, per the mapping).
//! * WO-133 AccessControlPropagation — ReadOnly (echo stub; real
//!   enforcement is Phase C, etl-native — the adapter composes the
//!   typed interface, the flow records it as a stub, never as
//!   enforcement).
//! * WO-134 ReceiptVerification — ReadOnly (recomputes hashes).
//!   Phase B verdict: MISCLASSIFIED → NEW (the proof ledger verifies
//!   HS256-signed `lucidota-receipt/1` envelopes and Ed25519 file
//!   signatures — neither verifies bare ETL receipt hash chains).
//! * WO-135 SignedCheckpoints — **COMPOSED FROM etl-native (Phase C
//!   rebuild).** The wired phase-12 u6 unit is a FAKE (SHA256-as-
//!   signature, hardcoded "verified", empty inclusion proof) and is
//!   NEVER composed. The rebuild (`etl_native::SignedCheckpoints`,
//!   codon `sc`) builds a real Merkle tree over leaves and signs the
//!   checkpoint file with the real Ed25519 wsign key; it is registered
//!   on the host by `register_checkpoints` below and called by the
//!   flow's checkpoint step (sign + verify round-trip). The WO-135
//!   hole is closed (TASK 4 integration, 2026-11-18).
//! * WO-136 CompletenessReconciliation — ReadOnly (counts only).
//!
//! Phase 13 (backup):
//! * WO-140 ConsistentDatabaseBackup — **Write + `etl.write`,
//!   CORRECTED AT THIS LAYER.** The unit declares ReadOnly but WRITES
//!   a SQLite backup file (`rusqlite::backup::Backup` over
//!   `Connection::open` of the backup path — and `Connection::open`
//!   creates the source file if missing). The third ReadOnly lie (see
//!   INTEGRATION-NOTE.md §5). The unit is not edited; the adapter
//!   declares the truth and gates it. Its paths are process-relative
//!   (`live-<hash>.sqlite`, `backup-<hash>.sqlite`) — the flow runs
//!   with CWD = run dir.
//! * WO-141 RawArchiveBackup — ReadOnly (identity pass-through as
//!   wired; the CAS interaction its comment describes does not exist
//!   in the unit — recorded, not invented).
//! * WO-142 ExtensionCompatibilityChecks — ReadOnly (pure). NOTE: its
//!   `execute` hardcodes both extension versions to null and therefore
//!   ALWAYS fails loudly. The adapter composes it; the flow records the
//!   attempt as Unavailable rather than letting it abort the run.
//! * WO-143 RestoreCommand — ReadOnly (simulated restore = identity
//!   pass-through; real restore is Phase C — the flow records it as
//!   Simulated).
//! * WO-144 RestoreDrills — ReadOnly (legitimate COMPOSE harness:
//!   deterministic scenario definitions, real).
//! * WO-145 RecoveryObjectives — ReadOnly (pass-through; keyword
//!   sniffing deferred to Phase C — the flow records it as a stub).
//!
//! Codons are 2 lowercase alphanumeric chars, distinct from custody's
//! (sd/rl/rv/dd/ii/sl) so no two adapted units share an identity.

use organelle_core::{MutationClass as CoreMutation, Organelle as CoreOrganelle};
use organelle_core_adapter::{CoreAdapter, OP_EXECUTE};
use organelle_host::{CallContext, Host, HostRef, Organelle as HostOrganelle, OrganelleError};
use serde_json::Value;
use std::path::Path;
use std::sync::Arc;

/// Register the Phase C SignedCheckpoints rebuild (`sc`) on the host.
///
/// The guard flow's checkpoint step calls `sc.sign` + `sc.verify`
/// through the host; a run whose host lacks `sc` fails closed at the
/// checkpoint step (hard error, not a silent skip). `store_dir` is
/// the run dir — checkpoints land under `<store_dir>/checkpoints/`,
/// inside the host's write root.
pub fn register_checkpoints(host: &Arc<Host>, store_dir: &Path) -> Result<(), String> {
    host.register(Arc::new(etl_native::SignedCheckpoints::new(
        store_dir.to_path_buf(),
    )))
    .map_err(|e| format!("sc registration failed: {e:?}"))
}

/// The six adapted phase-12 units, by role (not a Vec — the flow calls
/// each by name, and a positional mix-up would be silent). There is
/// deliberately NO seventh (checkpoint) field: WO-135 comes from
/// etl-native (`sc`, registered by `register_checkpoints`), never from
/// the wired phase-12 u6 fake.
pub struct AdaptedPhase12 {
    pub content_safety: CoreAdapter,
    pub threat_model: CoreAdapter,
    pub path_safety: CoreAdapter,
    pub access_control: CoreAdapter,
    pub receipt_verification: CoreAdapter,
    pub completeness: CoreAdapter,
}

/// The six adapted phase-13 units, by role.
pub struct AdaptedPhase13 {
    pub db_backup: CoreAdapter,
    pub raw_archive_backup: CoreAdapter,
    pub extension_checks: CoreAdapter,
    pub restore_command: CoreAdapter,
    pub restore_drills: CoreAdapter,
    pub recovery_objectives: CoreAdapter,
}

fn adapt(
    unit: Box<dyn CoreOrganelle>,
    codon: &str,
    mutation: CoreMutation,
    capability: Option<&str>,
) -> CoreAdapter {
    CoreAdapter::from_unit(unit, codon, mutation, capability.map(str::to_string))
}

/// Wrap the six real phase-12 units. WO-135 is NOT wrapped (the wired
/// u6 is a fake — the checkpoint comes from etl-native `sc`).
pub fn adapted_phase12() -> AdaptedPhase12 {
    AdaptedPhase12 {
        content_safety: adapt(
            Box::new(assembly_phase_12::u1::ContentSafety),
            "cs",
            CoreMutation::ReadOnly,
            None,
        ),
        threat_model: adapt(
            Box::new(assembly_phase_12::u2::ThreatModel),
            "tm",
            CoreMutation::ReadOnly,
            None,
        ),
        path_safety: adapt(
            Box::new(assembly_phase_12::u3::PathSafety),
            "ps",
            CoreMutation::ReadOnly,
            None,
        ),
        access_control: adapt(
            Box::new(assembly_phase_12::u4::AccessControlPropagation),
            "ac",
            CoreMutation::ReadOnly,
            None,
        ),
        receipt_verification: adapt(
            Box::new(assembly_phase_12::u5::ReceiptVerification),
            "rc",
            CoreMutation::ReadOnly,
            None,
        ),
        completeness: adapt(
            Box::new(assembly_phase_12::u7::CompletenessReconciliation),
            "cr",
            CoreMutation::ReadOnly,
            None,
        ),
    }
}

/// Wrap the six real phase-13 units. WO-140 is adapted as Write (lie
/// correction — see module docs); all other units keep their own
/// declared class.
pub fn adapted_phase13() -> AdaptedPhase13 {
    AdaptedPhase13 {
        db_backup: adapt(
            Box::new(assembly_phase_13::u1::ConsistentDatabaseBackup),
            "bk",
            CoreMutation::Write,
            Some(organelle_core_adapter::CAP_ETL_WRITE),
        ),
        raw_archive_backup: adapt(
            Box::new(assembly_phase_13::u2::RawArchiveBackup),
            "ab",
            CoreMutation::ReadOnly,
            None,
        ),
        extension_checks: adapt(
            Box::new(assembly_phase_13::u3::ExtensionCompatibilityChecks),
            "xc",
            CoreMutation::ReadOnly,
            None,
        ),
        restore_command: adapt(
            Box::new(assembly_phase_13::u4::RestoreCommand),
            "rs",
            CoreMutation::ReadOnly,
            None,
        ),
        restore_drills: adapt(
            Box::new(assembly_phase_13::u5::RestoreDrills),
            "rd",
            CoreMutation::ReadOnly,
            None,
        ),
        recovery_objectives: adapt(
            Box::new(assembly_phase_13::u6::RecoveryObjectives),
            "ro",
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
    fn all_twelve_manifests_validate() {
        let p12 = adapted_phase12();
        let p13 = adapted_phase13();
        for adapter in [
            &p12.content_safety,
            &p12.threat_model,
            &p12.path_safety,
            &p12.access_control,
            &p12.receipt_verification,
            &p12.completeness,
            &p13.db_backup,
            &p13.raw_archive_backup,
            &p13.extension_checks,
            &p13.restore_command,
            &p13.restore_drills,
            &p13.recovery_objectives,
        ] {
            let v = serde_json::to_value(adapter.manifest()).unwrap();
            validate_manifest_json(&v).expect("adapter manifest validates");
        }
    }

    #[test]
    fn wo140_adapted_as_write_gated_on_etl_write() {
        let a = adapted_phase13();
        let m = a.db_backup.manifest();
        assert_eq!(m.codon, "bk");
        assert_eq!(m.authority.mutation_class, ManifestMutation::Write);
        assert_eq!(
            m.authority.required_capability.as_deref(),
            Some(organelle_core_adapter::CAP_ETL_WRITE)
        );
        // And the UNIT still declares ReadOnly — the lie is in the
        // unit, the truth is in the adapter. If the unit is ever
        // fixed, this test names the change.
        let unit = assembly_phase_13::u1::ConsistentDatabaseBackup;
        assert_eq!(
            unit.mutation_class(),
            CoreMutation::ReadOnly,
            "unit still declares ReadOnly (the lie); adapter corrects it"
        );
    }

    #[test]
    fn readonly_units_have_no_capability_gate() {
        let p12 = adapted_phase12();
        let p13 = adapted_phase13();
        for adapter in [
            &p12.content_safety,
            &p12.threat_model,
            &p12.path_safety,
            &p12.access_control,
            &p12.receipt_verification,
            &p12.completeness,
            &p13.raw_archive_backup,
            &p13.extension_checks,
            &p13.restore_command,
            &p13.restore_drills,
            &p13.recovery_objectives,
        ] {
            let m = adapter.manifest();
            assert_eq!(m.authority.mutation_class, ManifestMutation::ReadOnly);
            assert_eq!(m.authority.required_capability, None);
        }
    }

    #[test]
    fn wo135_comes_from_etl_native_not_the_wired_fake() {
        // Structural: AdaptedPhase12 has no checkpoint field (the
        // wired u6 fake is never adapted), and `sc` registers on a
        // real host through register_checkpoints.
        let p12 = adapted_phase12();
        let _ = (
            &p12.content_safety,
            &p12.threat_model,
            &p12.path_safety,
            &p12.access_control,
            &p12.receipt_verification,
            &p12.completeness,
        );
        let dir = std::env::temp_dir().join(format!("etl_guard_sc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let host = organelle_core_adapter::build_host(&dir).expect("build host");
        register_checkpoints(&host, &dir).expect("register sc");
        assert!(host.list_manifests().iter().any(|m| m.codon == "sc"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wo142_execute_fails_loudly_as_wired() {
        // WO-142 hardcodes both extension versions to null, so its
        // execute ALWAYS errors. Pinned here so the flow's Unavailable
        // handling stays honest: if the unit ever changes, this test
        // names the change.
        use organelle_core::{Organelle as _, TypedValue, TypeRef, Layer};
        let unit = assembly_phase_13::u3::ExtensionCompatibilityChecks;
        let batch = organelle_contracts::Batch {
            batch_id: "b1".into(),
            stage: organelle_contracts::Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        };
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );
        let err = unit.execute(std::slice::from_ref(&tv)).unwrap_err();
        let msg = format!("{err:?}");
        assert!(msg.contains("sqlite-vec"), "{msg}");
        assert!(msg.contains("fts5"), "{msg}");
    }
}
