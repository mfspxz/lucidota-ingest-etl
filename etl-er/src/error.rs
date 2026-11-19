//! Fail-closed errors for `etl-er`. Every validation failure names
//! the offending value; nothing here panics on bad input.

use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum ErError {
    #[error("invalid field spec for '{0}': {1}")]
    InvalidField(String, String),

    #[error("invalid thresholds: match ({match_threshold}) must exceed review ({review_threshold})")]
    InvalidThresholds {
        match_threshold: f64,
        review_threshold: f64,
    },

    #[error("invalid prior {0}: must be in (0, 1)")]
    InvalidPrior(f64),

    #[error("model has no fields")]
    NoFields,

    #[error("duplicate field name '{0}'")]
    DuplicateField(String),

    #[error("duplicate record id '{0}'")]
    DuplicateRecordId(String),

    #[error("empty record id")]
    EmptyRecordId,

    #[error("members {0:?} are already a single entity; nothing to merge")]
    AlreadyMerged(Vec<String>),

    #[error("unknown merge id '{0}'")]
    UnknownMerge(String),

    #[error(
        "merge '{0}' is entangled with a later merge; unmerge the later merge first"
    )]
    MergeEntangled(String),

    #[error("merge provenance failed verification: {0}")]
    ProvenanceInvalid(String),

    #[error("merge members {0:?} are not all present in the store")]
    UnknownMembers(Vec<String>),
}
