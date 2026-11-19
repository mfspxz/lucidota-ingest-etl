//! Thread-local quarantine for records that fail schema-contract
//! validation (CHIMNEY 10/10 C5).
//!
//! A record that violates its contract is quarantined, never dropped
//! silently and never panicked over: the chunk stage holds it here with
//! the typed violation reason, the validate stage skips coverage for its
//! file (the file is provably incomplete by design — the quarantine file
//! is the audit trail), and the load stage drains the quarantine into
//! `quarantine.jsonl` and counts it in run-params.json.
//!
//! Thread-local because stages carry no shared state (their struct
//! literals are built by the binary, so no new fields can be added) and
//! the pipeline runs stages sequentially on one thread. Same pattern as
//! the loader's thread-local commit counter (`etl-load-embeddings`
//! `COMMIT_COUNT`).

use etl_schema::ContractViolation;
use serde::{Deserialize, Serialize};

/// One quarantined record: the payload, where it failed, and the typed
/// reason. Serialized verbatim into `quarantine.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuarantinedRecord {
    /// The record's content-addressed id (blake2b-256 of its payload).
    pub record_id: String,
    /// Stage that quarantined it (e.g. `"chunk"`).
    pub stage: String,
    /// Contract name (e.g. `"chunk"`).
    pub contract: String,
    /// Contract version (e.g. `"1.1.0"` — the version of the violated
    /// contract, not of the quarantine contract itself).
    pub contract_version: String,
    /// Stable machine-readable violation kind (`missing_field`,
    /// `wrong_type`, `unknown_field`, `version_mismatch`, `not_an_object`).
    pub violation_kind: String,
    /// Human-readable reason (the violation's Display).
    pub reason: String,
    /// The record's payload, as it failed validation.
    pub payload: serde_json::Value,
}

impl QuarantinedRecord {
    pub fn new(
        record_id: &str,
        stage: &str,
        contract: &etl_schema::Contract,
        violation: &ContractViolation,
        payload: serde_json::Value,
    ) -> Self {
        QuarantinedRecord {
            record_id: record_id.to_string(),
            stage: stage.to_string(),
            contract: contract.name.clone(),
            contract_version: contract.version.clone(),
            violation_kind: violation.kind().to_string(),
            reason: violation.to_string(),
            payload,
        }
    }
}

thread_local! {
    static QUARANTINE: std::cell::RefCell<Vec<QuarantinedRecord>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Hold a record in the quarantine.
pub fn quarantine_record(record: QuarantinedRecord) {
    QUARANTINE.with(|q| q.borrow_mut().push(record));
}

/// Snapshot the quarantine without draining it (the validate stage peeks
/// so it can skip coverage for files that lost a chunk).
pub fn quarantine_snapshot() -> Vec<QuarantinedRecord> {
    QUARANTINE.with(|q| q.borrow().clone())
}

/// Drain the quarantine, returning everything held (the load stage calls
/// this once, at the end of the run).
pub fn drain_quarantine() -> Vec<QuarantinedRecord> {
    QUARANTINE.with(|q| std::mem::take(&mut *q.borrow_mut()))
}

/// How many records are currently quarantined.
pub fn quarantine_count() -> usize {
    QUARANTINE.with(|q| q.borrow().len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarantine_round_trips() {
        let _ = drain_quarantine();
        assert_eq!(quarantine_count(), 0);
        let contract = etl_schema::chunk_contract().expect("chunk contract parses");
        quarantine_record(QuarantinedRecord::new(
            "rec-1",
            "chunk",
            &contract,
            &ContractViolation::MissingField {
                field: "text".to_string(),
            },
            serde_json::json!({"kind": "chunk"}),
        ));
        assert_eq!(quarantine_count(), 1);
        assert_eq!(quarantine_snapshot().len(), 1);
        assert_eq!(quarantine_snapshot()[0].violation_kind, "missing_field");
        assert_eq!(quarantine_snapshot()[0].contract_version, "1.1.0");
        let drained = drain_quarantine();
        assert_eq!(drained.len(), 1);
        assert_eq!(quarantine_count(), 0);
    }
}
