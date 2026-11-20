//! Error type for `etl-lancedb`.
//!
//! Every variant carries a suggested fix (B3): the Display ends with
//! `Fix: ...`, and [`LanceError::suggestion`] returns the same text
//! for programmatic use. LanceDB's own error is kept as a String —
//! the snafu chain is preserved verbatim in the message, and no
//! lancedb error type leaks into this crate's public API. No error
//! text ever embeds a vector (only chunk ids, dims, and counts).

use std::path::PathBuf;
use thiserror::Error;

/// Failures of the LanceDB vector mirror. All fail closed: a bad
/// vector, a dimension mismatch, or a failed optimize/tag is an
/// error, never a silently degraded mirror — except the documented
/// read conveniences ([`LanceStore::query_nearest`](crate::LanceStore::query_nearest),
/// [`LanceStore::scan_all`](crate::LanceStore::scan_all),
/// [`LanceStore::count_rows`](crate::LanceStore::count_rows)), which
/// answer empty on a never-written dims table.
#[derive(Debug, Error)]
pub enum LanceError {
    #[error("cannot build the tokio runtime for the LanceDB store: {0} Fix: retry the load; if it repeats, the box is out of threads or file descriptors — free some and retry")]
    Runtime(String),

    #[error("LanceDB sync API called from inside a tokio runtime Fix: call the sync API (LanceStore) only from sync code; async callers must use the lancedb crate directly, not this wrapper")]
    NestedRuntime,

    #[error("cannot connect to the LanceDB store at {dir}: {source} Fix: check the directory exists and is writable, and that no other process holds the store open (LanceDB is single-process)")]
    Connect { dir: PathBuf, source: String },

    #[error("cannot list tables in the LanceDB store at {dir}: {source} Fix: check the store directory is a LanceDB store (not an empty or foreign directory) and retry")]
    ListTables { dir: PathBuf, source: String },

    #[error("cannot open LanceDB table {table}: {source} Fix: check the table exists in the store (list the store directory) and retry; a missing table means no batch for those dims ever loaded")]
    OpenTable { table: String, source: String },

    #[error("LanceDB table {table} does not exist in the store Fix: load a batch for those dims first — the table is created by the first batch, never ahead of time")]
    TableMissing { table: String },

    #[error("cannot create LanceDB table {table}: {source} Fix: check the store directory is writable and retry; if the table already exists, open it instead of creating it")]
    CreateTable { table: String, source: String },

    #[error("cannot add a batch to LanceDB table {table}: {source} Fix: check the store directory is writable and has free space, then retry the load (merge_insert makes a retry safe — rows re-tag instead of duplicating)")]
    Add { table: String, source: String },

    #[error("cannot upsert a batch into LanceDB table {table}: {source} Fix: check the store directory is writable and has free space, then retry the load (a retry re-tags the same rows instead of duplicating them)")]
    Merge { table: String, source: String },

    #[error("cannot delete rows from LanceDB table {table}: {source} Fix: check the store directory is writable, then retry the load")]
    Delete { table: String, source: String },

    #[error("cannot optimize LanceDB table {table} after the batch load: {source} Fix: check the store directory is writable and has free space, then retry the load; the batch rows are written but unoptimized until optimize succeeds")]
    Optimize { table: String, source: String },

    #[error("cannot tag version {version} of LanceDB table {table} as {tag}: {source} Fix: check the store directory is writable, then retry the load; until the tag lands, the batch version is subject to the 7-day default prune")]
    Tag {
        table: String,
        tag: String,
        version: u64,
        source: String,
    },

    #[error("cannot read the version of LanceDB table {table}: {source} Fix: check the store directory is readable, then retry")]
    Version { table: String, source: String },

    #[error("cannot list tags of LanceDB table {table}: {source} Fix: check the store directory is readable, then retry")]
    ListTags { table: String, source: String },

    #[error("cannot query LanceDB table {table}: {source} Fix: check the store directory is readable and the query vector has the table dims, then retry")]
    Query { table: String, source: String },

    #[error("cannot count rows in LanceDB table {table}: {source} Fix: check the store directory is readable, then retry")]
    Count { table: String, source: String },

    #[error("cannot create the vector index on LanceDB table {table}: {source} Fix: load more rows first (an ANN index needs training data) or keep flat search — queries still answer exactly without an index")]
    CreateIndex { table: String, source: String },

    #[error(
        "batch version tag needs a non-empty run id Fix: pass the loader run id (e.g. load-<hex>)"
    )]
    EmptyRunId,

    #[error("invalid dims {dims} for the LanceDB mirror (must be 1..={max}) Fix: pass the model dims from the provider table (e.g. 1024 for mistral-embed)")]
    InvalidDims { dims: usize, max: usize },

    #[error("vector for chunk {chunk_id} has {got} components, expected {expected} (model {model}) Fix: re-embed the chunk with the model the batch claims, or load it under the model whose dims match the vector")]
    DimsMismatch {
        chunk_id: String,
        got: usize,
        expected: usize,
        model: String,
    },

    #[error("vector for chunk {chunk_id} contains a non-finite value at position {position} (model {model}) Fix: re-embed the chunk — a NaN/Inf vector is corrupt evidence and is never mirrored")]
    NonFiniteVector {
        chunk_id: String,
        position: usize,
        model: String,
    },

    #[error("query vector has {got} components, expected {expected} for table {table} Fix: embed the query with the model whose dims match the table, or query the table for the query vector's dims")]
    QueryDimsMismatch {
        got: usize,
        expected: usize,
        table: String,
    },

    #[error("query vector contains a non-finite value at position {position} Fix: re-embed the query — the query vector must be all finite floats")]
    QueryNonFinite { position: usize },

    #[error("cannot build the Arrow batch for LanceDB table {table}: {source} Fix: retry the load; if it repeats, the batch rows disagree on dims or shape — check the input file")]
    BatchBuild { table: String, source: String },

    #[error("cannot read back a row from LanceDB table {table}: {source} Fix: the stored row is corrupt or was written by a foreign writer — rebuild the mirror from SQLite (SQLite is authoritative)")]
    ReadBack { table: String, source: String },
}

impl LanceError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            LanceError::Runtime(_) => "retry the load; if it repeats, the box is out of threads or file descriptors — free some and retry",
            LanceError::NestedRuntime => "call the sync API (LanceStore) only from sync code; async callers must use the lancedb crate directly, not this wrapper",
            LanceError::Connect { .. } => "check the directory exists and is writable, and that no other process holds the store open (LanceDB is single-process)",
            LanceError::ListTables { .. } => "check the store directory is a LanceDB store (not an empty or foreign directory) and retry",
            LanceError::OpenTable { .. } => "check the table exists in the store (list the store directory) and retry; a missing table means no batch for those dims ever loaded",
            LanceError::TableMissing { .. } => "load a batch for those dims first — the table is created by the first batch, never ahead of time",
            LanceError::CreateTable { .. } => "check the store directory is writable and retry; if the table already exists, open it instead of creating it",
            LanceError::Add { .. } => "check the store directory is writable and has free space, then retry the load (merge_insert makes a retry safe — rows re-tag instead of duplicating)",
            LanceError::Merge { .. } => "check the store directory is writable and has free space, then retry the load (a retry re-tags the same rows instead of duplicating them)",
            LanceError::Delete { .. } => "check the store directory is writable, then retry the load",
            LanceError::Optimize { .. } => "check the store directory is writable and has free space, then retry the load; the batch rows are written but unoptimized until optimize succeeds",
            LanceError::Tag { .. } => "check the store directory is writable, then retry the load; until the tag lands, the batch version is subject to the 7-day default prune",
            LanceError::Version { .. } => "check the store directory is readable, then retry",
            LanceError::ListTags { .. } => "check the store directory is readable, then retry",
            LanceError::Query { .. } => "check the store directory is readable and the query vector has the table dims, then retry",
            LanceError::Count { .. } => "check the store directory is readable, then retry",
            LanceError::CreateIndex { .. } => "load more rows first (an ANN index needs training data) or keep flat search — queries still answer exactly without an index",
            LanceError::EmptyRunId => "pass the loader run id (e.g. load-<hex>)",
            LanceError::InvalidDims { .. } => "pass the model dims from the provider table (e.g. 1024 for mistral-embed)",
            LanceError::DimsMismatch { .. } => "re-embed the chunk with the model the batch claims, or load it under the model whose dims match the vector",
            LanceError::NonFiniteVector { .. } => "re-embed the chunk — a NaN/Inf vector is corrupt evidence and is never mirrored",
            LanceError::QueryDimsMismatch { .. } => "embed the query with the model whose dims match the table, or query the table for the query vector's dims",
            LanceError::QueryNonFinite { .. } => "re-embed the query — the query vector must be all finite floats",
            LanceError::BatchBuild { .. } => "retry the load; if it repeats, the batch rows disagree on dims or shape — check the input file",
            LanceError::ReadBack { .. } => "the stored row is corrupt or was written by a foreign writer — rebuild the mirror from SQLite (SQLite is authoritative)",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_errors() -> Vec<LanceError> {
        vec![
            LanceError::Runtime("boom".to_string()),
            LanceError::NestedRuntime,
            LanceError::Connect {
                dir: PathBuf::from("/no/store"),
                source: "boom".to_string(),
            },
            LanceError::ListTables {
                dir: PathBuf::from("/no/store"),
                source: "boom".to_string(),
            },
            LanceError::OpenTable {
                table: "t".to_string(),
                source: "boom".to_string(),
            },
            LanceError::TableMissing {
                table: "t".to_string(),
            },
            LanceError::CreateTable {
                table: "t".to_string(),
                source: "boom".to_string(),
            },
            LanceError::Add {
                table: "t".to_string(),
                source: "boom".to_string(),
            },
            LanceError::Merge {
                table: "t".to_string(),
                source: "boom".to_string(),
            },
            LanceError::Delete {
                table: "t".to_string(),
                source: "boom".to_string(),
            },
            LanceError::Optimize {
                table: "t".to_string(),
                source: "boom".to_string(),
            },
            LanceError::Tag {
                table: "t".to_string(),
                tag: "g".to_string(),
                version: 1,
                source: "boom".to_string(),
            },
            LanceError::Version {
                table: "t".to_string(),
                source: "boom".to_string(),
            },
            LanceError::ListTags {
                table: "t".to_string(),
                source: "boom".to_string(),
            },
            LanceError::Query {
                table: "t".to_string(),
                source: "boom".to_string(),
            },
            LanceError::Count {
                table: "t".to_string(),
                source: "boom".to_string(),
            },
            LanceError::CreateIndex {
                table: "t".to_string(),
                source: "boom".to_string(),
            },
            LanceError::EmptyRunId,
            LanceError::InvalidDims { dims: 0, max: 1024 },
            LanceError::DimsMismatch {
                chunk_id: "c".to_string(),
                got: 3,
                expected: 4,
                model: "m".to_string(),
            },
            LanceError::NonFiniteVector {
                chunk_id: "c".to_string(),
                position: 2,
                model: "m".to_string(),
            },
            LanceError::QueryDimsMismatch {
                got: 3,
                expected: 4,
                table: "t".to_string(),
            },
            LanceError::QueryNonFinite { position: 1 },
            LanceError::BatchBuild {
                table: "t".to_string(),
                source: "boom".to_string(),
            },
            LanceError::ReadBack {
                table: "t".to_string(),
                source: "boom".to_string(),
            },
        ]
    }

    #[test]
    fn every_variant_has_suggestion_and_fix_line() {
        for e in all_errors() {
            let s = e.suggestion();
            assert!(s.is_some_and(|t| !t.is_empty()), "{e:?} has no suggestion");
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(s.unwrap()), "{shown}");
        }
    }
}
