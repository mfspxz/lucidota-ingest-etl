//! Typed pipeline stages: Extract -> Transform -> Load.
//!
//! A stage is a deterministic function of its input records: same input
//! records, same output records. No network, no clock, no randomness inside
//! `run`. (Extract stages read from the outside world; their *output* is
//! still a pure function of what was fetched, and the fetch itself is
//! recorded in the stage receipt.)

use crate::checks::Check;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// What a stage does. The pipeline enforces Extract-first / Load-last
/// ordering; everything between is Transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StageKind {
    Extract,
    Transform,
    Load,
}

/// The unit of data flowing between stages. Content-addressed: `id` is the
/// blake2b-256 of the canonical payload, so identical records collapse to
/// one id no matter which stage produced them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    pub id: String,
    pub payload: serde_json::Value,
}

impl Record {
    pub fn new(payload: serde_json::Value) -> Self {
        // serde_json::Map is a BTreeMap (preserve_order off): keys sort,
        // so to_string is canonical for a given Value.
        let canonical = serde_json::to_string(&payload).unwrap_or_default();
        let id = crate::hash::content_hash(canonical.as_bytes());
        Record { id, payload }
    }
}

/// What a stage hands back to the pipeline. Note there is no claimed hash
/// here on purpose: the pipeline recomputes the output hash from the
/// returned records. Stages never assert their own integrity.
#[derive(Debug, Clone)]
pub struct StageOutput {
    pub records: Vec<Record>,
    pub metrics: Metrics,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Metrics {
    pub records_read: usize,
    pub records_written: usize,
    pub bytes_read: u64,
    pub duration_ms: u64,
}

/// Content hash of a stage's full output. Order-dependent: a stage that
/// silently reorders records changes the hash. Covers id AND payload, so a
/// stage that mutates a payload without touching the id is still caught.
pub fn hash_records(records: &[Record]) -> String {
    let canonical = serde_json::to_string(records).unwrap_or_default();
    crate::hash::content_hash(canonical.as_bytes())
}

#[derive(Debug, Error)]
pub enum StageError {
    #[error("stage '{0}' failed: {1} Fix: fix the stage failure named in the detail, then re-run the pipeline")]
    Failed(String, String),
}

impl StageError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            StageError::Failed(_, _) => "fix the stage failure named in the detail, then re-run the pipeline",
        })
    }
}

/// A deterministic pipeline stage.
pub trait Stage {
    fn id(&self) -> &str;
    fn kind(&self) -> StageKind;
    /// Checks evaluated against this stage's output. Fail-closed: any
    /// failure aborts the whole run — no manifest is sealed.
    fn checks(&self) -> Vec<Check> {
        Vec::new()
    }
    /// Schema contracts this stage enforces, as `{name, version}` refs.
    /// The pipeline collects them into the run manifest so a run is
    /// auditable against its contracts. Default: none.
    fn contracts(&self) -> Vec<etl_schema::ContractRef> {
        Vec::new()
    }
    fn run(&self, input: &[Record]) -> Result<StageOutput, StageError>;
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    #[test]
    fn stage_error_suggestion_present() {
        let e = StageError::Failed("s1".to_string(), "boom".to_string());
        assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
    }

    #[test]
    fn stage_error_display_has_fix() {
        let e = StageError::Failed("s1".to_string(), "boom".to_string());
        let shown = e.to_string();
        assert!(shown.contains("Fix: "), "{shown}");
        assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
    }
}
