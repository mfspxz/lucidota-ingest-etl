//! Error type for `etl-graph`: every failure names what broke and the
//! fix, in the workspace's `Fix:` style (B3). No error path panics —
//! in particular, failures crossing the LadybugDB C++ FFI surface as
//! [`GraphError::Ladybug`], never as a panic (see
//! `tests/ffi_boundary.rs`).

use thiserror::Error;

/// A graph-store failure. Variants carry the context needed to act:
/// the file + line for load failures, the edge + endpoint for
/// referential failures, the backend's own message for engine
/// failures.
#[derive(Debug, Error)]
pub enum GraphError {
    /// A chained-JSONL input file could not be opened or read.
    #[error("cannot read {path}: {source} Fix: check the file exists and is readable, then re-run")]
    Read {
        path: String,
        #[source]
        source: std::io::Error,
    },

    /// A chained-JSONL input file could not be written (fixture writer
    /// only — production files are written by LoadStage, never here).
    #[error("cannot write {path}: {source} Fix: check the directory exists and is writable, then re-run")]
    Write {
        path: String,
        #[source]
        source: std::io::Error,
    },

    /// One JSONL line exceeded the per-line byte cap: bomb defence
    /// (C4). The stream position is mid-line after this error, so the
    /// load aborts — it never resumes past an oversized line.
    #[error("line {line} of {path} exceeds the {limit}-byte line cap Fix: the line is not a well-formed chained-JSONL record; re-run the pipeline stage that wrote this file, or raise MAX_JSONL_LINE_BYTES if the record is legitimately that large")]
    LineTooLong {
        path: String,
        line: usize,
        limit: u64,
    },

    /// A JSONL line is not valid JSON.
    #[error("invalid JSON on line {line} of {path}: {detail} Fix: re-run the pipeline stage that wrote this file; do not hand-edit chained JSONL")]
    BadJson {
        path: String,
        line: usize,
        detail: String,
    },

    /// The hash chain does not verify: broken `seq`, `prev_hash`,
    /// `line_hash`, or `record_id` link. The file was truncated,
    /// reordered, or tampered with — loading it would build a graph
    /// from untrusted records, so the load fails closed.
    #[error("chain break in {path} at line {line}: {detail} Fix: re-run the pipeline stage that wrote this file; a chained file that fails verification is never loaded")]
    Chain {
        path: String,
        line: usize,
        detail: String,
    },

    /// A record (envelope or payload) violates its etl-schema
    /// contract.
    #[error("contract violation in {path} line {line} ({contract} v{version}): {detail} Fix: re-run the pipeline stage that wrote this file; the contract is the schema, not a suggestion")]
    Contract {
        path: String,
        line: usize,
        contract: String,
        version: String,
        detail: String,
    },

    /// A record parsed but is malformed in a way the contract does not
    /// pin (wrong `kind`, wrong field type after contract validation).
    #[error("malformed record {record} in {path} line {line}: {detail} Fix: re-run the pipeline stage that wrote this file")]
    Record {
        path: String,
        line: usize,
        record: String,
        detail: String,
    },

    /// An edge references an entity id that is not in the loaded
    /// entity set. Loading it would create a dangling edge; the load
    /// fails closed instead.
    #[error("edge {edge_id} references unknown entity {entity_id} Fix: re-run the pipeline stage that wrote these files — entities.jsonl and edges.jsonl from the same run always agree on entity ids")]
    DanglingEdge {
        edge_id: String,
        entity_id: String,
    },

    /// The SQLite backend failed (schema, load, or query).
    #[error("SQLite error: {0} Fix: check the query and the loaded data; for a corrupt database file, delete it and re-load from entities.jsonl/edges.jsonl")]
    Sqlite(#[from] rusqlite::Error),

    /// The LadybugDB backend failed. The message is the engine's own
    /// (a C++ exception surfaced through cxx as `lbug::Error`, or a
    /// failed-query message) — it crosses the FFI as a `Result`, never
    /// as a panic or an unwind.
    #[cfg(feature = "ladybug")]
    #[error("LadybugDB error: {0} Fix: check the query and the loaded data; for a corrupt .lbug file, delete it and re-load from entities.jsonl/edges.jsonl")]
    Ladybug(String),

    /// A query returned a row shape the caller did not ask for (wrong
    /// column count or wrong value type). This is a bug in etl-graph's
    /// query/result mapping, not in the caller's data.
    #[error("query returned an unexpected value: {detail} Fix: this is a bug in etl-graph's query/result mapping; report it with the query text")]
    BadResult {
        detail: String,
    },

    /// A LadybugDB-backed operation was requested without the
    /// `ladybug` feature enabled.
    #[error("LadybugDB backend requested but the `ladybug` feature is not enabled Fix: rebuild with --features ladybug (requires LBUG_BUILD_FROM_SOURCE=1 and a C++ toolchain + CMake + OpenSSL 3; see etl-graph/src/lib.rs)")]
    LadybugDisabled,

    /// An invalid argument to a public API (hop bound out of range,
    /// empty fixture spec, ...).
    #[error("invalid argument: {detail}")]
    InvalidArg {
        detail: String,
    },
}

#[cfg(feature = "ladybug")]
impl From<lbug::Error> for GraphError {
    fn from(err: lbug::Error) -> Self {
        GraphError::Ladybug(err.to_string())
    }
}
