//! Thread-local schema-drift sink + drift-mode overrides
//! (CHIMNEY 10/10 E9).
//!
//! Mirrors `quarantine.rs`: stages carry no shared state (their struct
//! literals are built by the binary, so no new fields can be added)
//! and the pipeline runs stages sequentially on one thread. Same
//! pattern as the loader's thread-local commit counter
//! (`etl-load-embeddings` `COMMIT_COUNT`).
//!
//! Two thread-locals:
//! - the DRIFT sink: the run's [`RunDriftReport`], fed by the
//!   mode-aware gates ([`gate`]). Every gated record merges in —
//!   empty reports too, so `records_checked` proves the gate ran.
//!   `finish()` drains it once and writes `drift.json`.
//! - the OVERRIDES map: contract name -> [`DriftMode`], set by the
//!   caller (tests today; a CLI flag later) and applied by
//!   [`apply_override`] when a stage loads its shipped contract.
//!   Shipped contracts are all `freeze`; an override is the only way
//!   a stage runs `warn`/`absorb` without a contract YAML change
//!   (which needs a version bump by the contract rules).
//!
//! The gate ([`gate`]) is the single entry point stages use: it runs
//! [`Contract::validate_gated`], merges the drift into the sink on
//! BOTH outcomes (rejected rows drift too — the report shows what
//! drifted even under `freeze`), and returns the accept/reject
//! verdict as a `Result` so call sites read like the old
//! `.validate()` calls.

use etl_schema::{Contract, ContractViolation, DriftMode, DriftReport, GateOutcome, RunDriftReport};
use serde_json::Value;
use std::cell::RefCell;
use std::collections::HashMap;

thread_local! {
    static DRIFT: RefCell<RunDriftReport> = const {
        RefCell::new(RunDriftReport {
            contracts: std::collections::BTreeMap::new(),
        })
    };
    // Lazy (not `const`): HashMap::new is not a const fn — the map's
    // RandomState needs runtime randomness. The DRIFT initializer
    // above is const because BTreeMap::new IS const.
    static DRIFT_OVERRIDES: RefCell<HashMap<String, DriftMode>> =
        RefCell::new(HashMap::new());
}

/// Validate one record through the mode-aware gate: `Ok(())` when
/// the record is accepted, `Err(violation)` when rejected — the same
/// first violation [`Contract::validate`] reports under `freeze`.
/// The drift merges into the run sink on both outcomes.
pub fn gate(contract: &Contract, record: &Value) -> Result<(), ContractViolation> {
    match contract.validate_gated(record) {
        GateOutcome::Accepted { drift } => {
            record_drift(drift);
            Ok(())
        }
        GateOutcome::Rejected { violation, drift } => {
            record_drift(drift);
            Err(violation)
        }
    }
}

/// Merge one per-record drift report into the run sink.
pub fn record_drift(report: DriftReport) {
    DRIFT.with(|d| d.borrow_mut().record(report));
}

/// Drain the run sink, returning the aggregated report (`finish()`
/// calls this once, at the end of the run; `run()` also drains at
/// the start, so a previous run in the same process cannot leak in).
pub fn drain_drift() -> RunDriftReport {
    DRIFT.with(|d| std::mem::take(&mut *d.borrow_mut()))
}

/// Snapshot the run sink without draining it.
pub fn drift_snapshot() -> RunDriftReport {
    DRIFT.with(|d| d.borrow().clone())
}

/// True when the sink holds any drift.
pub fn drift_observed() -> bool {
    DRIFT.with(|d| !d.borrow().is_empty())
}

/// Set a thread-local drift-mode override for one contract (by
/// contract name, e.g. `"chunk"`). The override applies to every
/// stage gate for that contract until cleared.
pub fn set_drift_mode_override(contract: &str, mode: DriftMode) {
    DRIFT_OVERRIDES.with(|o| {
        o.borrow_mut().insert(contract.to_string(), mode);
    });
}

/// Clear all thread-local drift-mode overrides.
pub fn clear_drift_mode_overrides() {
    DRIFT_OVERRIDES.with(|o| o.borrow_mut().clear());
}

/// The thread-local override for one contract, if set.
pub fn drift_mode_override(contract: &str) -> Option<DriftMode> {
    DRIFT_OVERRIDES.with(|o| o.borrow().get(contract).copied())
}

/// Apply any thread-local override to a loaded contract (a clone —
/// the shipped contract is never mutated). Stages call this on every
/// contract they load for gating.
pub fn apply_override(contract: Contract) -> Contract {
    match drift_mode_override(&contract.name) {
        Some(mode) => contract.with_drift_mode(mode),
        None => contract,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sink_records_drains_and_snapshots() {
        let _ = drain_drift();
        clear_drift_mode_overrides();
        assert!(!drift_observed());
        let contract = etl_schema::chunk_contract().expect("chunk contract parses");
        let clean = json!({
            "kind": "chunk", "corpus": "test", "rel_path": "a.md",
            "content_id": "abc", "chunk_id": "def", "chunk_idx": 0,
            "body_start": 0, "body_end": 10, "overlap_chars": 0,
            "text": "hello", "mtime_unix": 0,
            "source_created": null, "source_published": "2026-01-01",
        });
        // A clean record merges an empty report: the contract appears
        // (proving the gate ran) with records_checked == 1.
        assert!(gate(&contract, &clean).is_ok());
        let snap = drift_snapshot();
        assert!(!drift_observed(), "clean records are not drift");
        assert_eq!(snap.contracts["chunk"].records_checked, 1);
        assert_eq!(snap.contracts["chunk"].records_with_drift, 0);
        // A drifted record under freeze: rejected AND recorded.
        let mut drifted = clean.clone();
        drifted["bogus"] = json!(1);
        let err = gate(&contract, &drifted).unwrap_err();
        assert_eq!(err.kind(), "unknown_field");
        let snap = drift_snapshot();
        assert!(drift_observed());
        assert_eq!(snap.contracts["chunk"].records_checked, 2);
        assert_eq!(snap.contracts["chunk"].records_with_drift, 1);
        assert_eq!(snap.contracts["chunk"].added_count(), 1);
        // Drain returns everything and clears the sink.
        let drained = drain_drift();
        assert_eq!(drained.contracts["chunk"].records_checked, 2);
        assert!(!drift_observed());
        assert!(drift_snapshot().contracts.is_empty());
    }

    #[test]
    fn override_applies_to_loaded_contracts_and_gate_accepts_under_warn() {
        let _ = drain_drift();
        clear_drift_mode_overrides();
        set_drift_mode_override("chunk", DriftMode::Warn);
        assert_eq!(drift_mode_override("chunk"), Some(DriftMode::Warn));
        assert_eq!(drift_mode_override("file"), None);
        let contract =
            apply_override(etl_schema::chunk_contract().expect("chunk contract parses"));
        assert_eq!(contract.drift_mode, DriftMode::Warn);
        // The shipped contract itself is untouched by the override.
        let shipped = etl_schema::chunk_contract().expect("chunk contract parses");
        assert_eq!(shipped.drift_mode, DriftMode::Freeze);
        // Under warn, the drifted record is ACCEPTED and recorded.
        let mut drifted = json!({
            "kind": "chunk", "corpus": "test", "rel_path": "a.md",
            "content_id": "abc", "chunk_id": "def", "chunk_idx": 0,
            "body_start": 0, "body_end": 10, "overlap_chars": 0,
            "text": "hello", "mtime_unix": 0,
            "source_created": null, "source_published": "2026-01-01",
        });
        drifted["bogus"] = json!(1);
        assert!(gate(&contract, &drifted).is_ok(), "warn accepts drift");
        let snap = drift_snapshot();
        assert_eq!(snap.contracts["chunk"].added_count(), 1);
        assert_eq!(snap.contracts["chunk"].mode, DriftMode::Warn);
        // Clearing the override restores freeze.
        clear_drift_mode_overrides();
        assert_eq!(drift_mode_override("chunk"), None);
        let contract2 =
            apply_override(etl_schema::chunk_contract().expect("chunk contract parses"));
        assert_eq!(contract2.drift_mode, DriftMode::Freeze);
        assert!(gate(&contract2, &drifted).is_err());
        let _ = drain_drift();
    }
}
