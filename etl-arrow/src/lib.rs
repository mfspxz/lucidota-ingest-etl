//! Arrow (arrow-rs) interchange for the CHIMNEY pipeline.
//!
//! CHIMNEY 10/10 Wave D, backlog D6 (R3 §3): arrow-rs between Rust
//! components. This crate is the interchange layer: [`RecordBatch`]
//! schemas mirroring the pipeline's record shapes, lossless
//! conversions to/from the existing `serde_json::Value` record
//! representation, and bounded Arrow IPC (streaming + file) read/write
//! helpers.
//!
//! # Schemas (mirror the contracts)
//!
//! - [`chunk_schema`] — the chunk record, field-for-field from
//!   `etl-schema/contracts/chunk-v1.yaml` (contract `chunk` v1.0.0).
//! - [`embedding_schema`] — the embedding row, field-for-field from
//!   `etl-schema/contracts/embedding-v1.yaml` (contract `embedding`
//!   v1.0.0).
//! - [`filemeta_schema`] — the filemeta record, field-for-field from
//!   the `ChunkStage` `json!` block (`ingest-etl/src/ingest_stages.rs`,
//!   `ChunkStage::run`). Filemeta has NO contract in etl-schema (the
//!   stage's own comment says so); this schema mirrors the producer.
//!   If D2 (or a later lane) ships a filemeta contract, this schema
//!   must be re-pinned against it.
//!
//! Every schema carries its contract name + version in its metadata
//! (`chimney.contract`, `chimney.contract_version`).
//!
//! # Lossless round-trip — and its three documented edges
//!
//! `Value -> Batch -> Value` is byte-identical JSON
//! (`serde_json::to_string` of the input Value equals that of the
//! output Value) for every contract-valid record, with two edges:
//!
//! 1. **Integer-spelled embedding components resurface as `N.0`.**
//!    JSON numbers in an embedding vector ride as Arrow `Float64`
//!    (the contract's `number` type is f64-wide; the loader's own
//!    `extract_vec` reads them as f64 too). A component spelled `2`
//!    in JSON comes back spelled `2.0` — numerically equal, different
//!    spelling. Real provider output never spells a vector component
//!    as a bare integer (float encoders always emit a decimal point
//!    or exponent), and the loader cannot tell the difference
//!    (`extract_vec` does `as_f64` either way). The behaviour is
//!    pinned by a test, not hidden. All other integers (chunk_idx,
//!    mtime_unix, size_bytes, ...) ride as `Int64` and round-trip
//!    exactly.
//! 2. **Foreign nonfinite floats become prescan sentinels.** Our
//!    writer stores the loader's sentinel strings (`"__NAN__"`,
//!    `"__POS_INF__"`, `"__NEG_INF__"`) as strings, so they round-trip
//!    exactly. A foreign batch carrying a literal f64 NaN/±inf in the
//!    numeric slot has no JSON spelling (serde_json cannot hold it),
//!    so the reader maps it to the matching sentinel string — the
//!    loader's existing nonfinite vocabulary, handled downstream
//!    exactly like the JSONL prescan path.
//!
//! A third edge concerns the JSONL leg, not the Arrow leg:
//!
//! 3. **The JSONL leg's float parse is approximate; the Arrow leg's
//!    is bit-exact.** This workspace's serde_json runs with default
//!    features — `float_roundtrip` is enabled by no crate — so
//!    parsing a JSON float may shift it by 1 ulp. The Arrow leg
//!    preserves f64 bits exactly, so JSONL-vs-Arrow output can differ
//!    by ≤1 ulp per embedding component on arbitrary floats (measured
//!    in the timings test, which counts the shifted components). The
//!    loader's `extract_vec` casts to f32, making a 1-ulp f64 shift
//!    unobservable downstream — and the Arrow leg is, on this axis,
//!    strictly more precise than the leg it replaces.
//!
//! The embedding vector's union type (`[number, string]` in the
//! contract — numbers plus prescan sentinel strings) rides as
//! `list<struct<num: double, text: utf8>>`: each element carries
//! exactly one of `num` / `text`. A both-set or both-null element is
//! a per-row conversion error, never a guess.
//!
//! Nullability maps the contract's required/optional + nullable
//! grid: a required+nullable field (e.g. `source_created`) round-trips
//! as an explicit JSON null; an optional non-nullable field absent
//! from the input stays absent (null in Arrow means "absent" on the
//! way back — emitting null would trip the contract's freeze gate,
//! which rejects null on a non-nullable field). The one
//! optional+nullable field in the corpus, embedding `usage`, gets a
//! `usage_present: bool` presence column so absent-vs-null survives
//! the round-trip exactly.
//!
//! # Bounds — reused, never invented (C4/C2)
//!
//! - IPC reads enforce a **per-message** byte cap, default
//!   [`etl_bounded_io::DEFAULT_MAX_PROVIDER_BYTES`] (64 MiB, the C2
//!   "one cap"). A single IPC message larger than the cap fails with
//!   the typed [`EtlArrowError::TooLarge`]. This is the Arrow analogue
//!   of the JSONL leg's per-line cap: a multi-GB file streams fine
//!   (many small messages), a single bloated message does not.
//! - `Value -> Batch` conversion enforces the C4 JSON depth floor
//!   ([`organelle_contracts::limits::MAX_JSON_DEPTH`], 64) on every
//!   record before conversion.
//! - Embedded JSON strings (the embedding `usage` object) are parsed
//!   with the C4 bounded parse (1 MiB / 64 depth).
//!
//! # The wired path (loader embedding-file read)
//!
//! `etl-load-embeddings` reads embedding rows through
//! [`crate::ipc::IpcBatchStream`] when the input file ends in
//! `.arrow` (IPC file) or `.arrows` (IPC stream); `.jsonl` inputs
//! keep the existing capped-lines leg untouched. The Arrow leg
//! replaces JSONL parsing on that leg only — JSONL stays as the
//! fallback/compat leg everywhere.
//!
//! # Polars — N/A, with evidence
//!
//! BENCHMARK.md §5 D6 says "Polars components get a measured
//! conversion step (polars-arrow fork caveat)". There is NO Polars
//! component in this repo: `grep -rn -i polars --include='*.rs'
//! --include='*.toml' --include='*.md' . --exclude-dir=target`
//! returns 0 hits at base `072bd1e`, and `Cargo.lock` has 0 Polars
//! entries. R3 §1's fork caveat (Polars uses its own `polars-arrow`
//! fork, not arrow-rs — conversion cost must be measured, not
//! assumed) therefore has nothing to attach to. The measured
//! conversion step is recorded N/A; if a Polars component ever
//! lands, it must be measured then, against this crate's schemas.
//! Deliberately NOT adopted here: DataFusion (R3 §3: adopt only if
//! CHIMNEY needs to embed a SQL engine — it does not), Flight/ADBC
//! (R3 §3 hype-to-skip for single-process interchange; the ADBC Rust
//! shim downloads a binary at build time, incompatible with offline
//! deterministic builds), Parquet (not needed for in-process
//! interchange; the IPC bytes are the interchange).
//!
//! # Timings (measured, one box)
//!
//! See [`ipc::leg_timings_note`] for the measured Arrow-vs-JSONL
//! numbers on the shared fixture (recorded by the `timings` tests,
//! not estimated).

pub mod convert;
pub mod ipc;
pub mod schema;

pub use convert::{batch_row_keys, batch_to_values, values_to_batch, SchemaKind};
pub use ipc::{
    count_ipc_rows, is_arrow_path, read_ipc_file_bytes, read_ipc_stream_bytes,
    sample_ipc_row_keys, write_ipc_file_bytes, write_ipc_stream_bytes, IpcBatchStream,
    IpcFormat, SampledRowKeys,
};
pub use schema::{chunk_schema, embedding_schema, filemeta_schema};

use arrow::record_batch::RecordBatch;

/// A typed failure of the Arrow interchange layer. Every variant
/// carries a concrete next action (B3); `Display` appends it as
/// `Fix: ...`.
#[derive(Debug, thiserror::Error)]
pub enum EtlArrowError {
    /// One IPC message (or one whole byte buffer) exceeded the cap.
    /// The Arrow analogue of [`etl_bounded_io::BoundedReadError::TooLarge`].
    #[error("arrow IPC input {what} exceeds the {limit}-byte per-message limit ({bytes} bytes) Fix: split the input into smaller IPC batches (fewer rows per batch) or raise the cap (--max-provider-bytes; default 67108864)")]
    TooLarge {
        what: String,
        bytes: u64,
        limit: u64,
    },
    /// The arrow-rs library failed (bad magic, corrupt IPC, bad batch).
    #[error("arrow IPC error: {0} Fix: regenerate the .arrow/.arrows file from the JSONL source with the same etl-arrow version, or fall back to the JSONL leg")]
    Ipc(#[from] arrow::error::ArrowError),
    /// A batch's schema is not the schema this conversion expects.
    #[error("arrow schema mismatch: expected the {expected} schema, found {found} Fix: regenerate the file with the matching etl-arrow schema (chunk / embedding / filemeta), or fall back to the JSONL leg")]
    SchemaMismatch { expected: String, found: String },
    /// One record failed conversion (strict direction) or one row
    /// failed conversion (lenient per-row direction). `row` is the
    /// 0-based row index within the batch/input.
    #[error("arrow conversion failed at row {row}, field '{field}': {reason} Fix: fix the record against the etl-schema contract (chunk / embedding / filemeta) and re-run; unknown fields are rejected under freeze")]
    Conversion {
        row: usize,
        field: String,
        reason: String,
    },
    /// A record or embedded JSON string tripped the C4 JSON limits
    /// (depth 64 / 1 MiB).
    #[error("arrow JSON limit: {0}")]
    JsonLimit(#[from] organelle_contracts::limits::JsonLimitError),
    /// An underlying I/O failure (open/read on an IPC file).
    #[error("io error reading {what}: {source} Fix: check the file path exists and is readable, then re-run")]
    Io {
        what: String,
        #[source]
        source: std::io::Error,
    },
    /// The input path's extension does not select an IPC format.
    #[error("not an arrow IPC path: '{path}' (expected .arrow for IPC file or .arrows for IPC stream) Fix: pass a .arrow or .arrows file for the Arrow leg, or a .jsonl file for the JSONL leg")]
    NotArrowPath { path: String },
}

impl EtlArrowError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; `JsonLimit` delegates to the inner
    /// [`organelle_contracts::limits::JsonLimitError::suggestion`].
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            EtlArrowError::TooLarge { .. } => {
                "split the input into smaller IPC batches (fewer rows per batch) or raise the cap (--max-provider-bytes; default 67108864)"
            }
            EtlArrowError::Ipc(_) => {
                "regenerate the .arrow/.arrows file from the JSONL source with the same etl-arrow version, or fall back to the JSONL leg"
            }
            EtlArrowError::SchemaMismatch { .. } => {
                "regenerate the file with the matching etl-arrow schema (chunk / embedding / filemeta), or fall back to the JSONL leg"
            }
            EtlArrowError::Conversion { .. } => {
                "fix the record against the etl-schema contract (chunk / embedding / filemeta) and re-run; unknown fields are rejected under freeze"
            }
            EtlArrowError::JsonLimit(e) => return e.suggestion(),
            EtlArrowError::Io { .. } => {
                "check the file path exists and is readable, then re-run"
            }
            EtlArrowError::NotArrowPath { .. } => {
                "pass a .arrow or .arrows file for the Arrow leg, or a .jsonl file for the JSONL leg"
            }
        })
    }
}

/// Assert a batch's row count (tiny helper for tests/callers that
/// want the count without importing arrow's API surface).
pub fn batch_num_rows(batch: &RecordBatch) -> usize {
    batch.num_rows()
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_etl_arrow_errors() -> Vec<EtlArrowError> {
        vec![
            EtlArrowError::TooLarge {
                what: "IPC stream".to_string(),
                bytes: 2,
                limit: 1,
            },
            EtlArrowError::Ipc(arrow::error::ArrowError::IpcError("boom".to_string())),
            EtlArrowError::SchemaMismatch {
                expected: "embedding".to_string(),
                found: "chunk".to_string(),
            },
            EtlArrowError::Conversion {
                row: 0,
                field: "chunk_id".to_string(),
                reason: "missing required field".to_string(),
            },
            EtlArrowError::JsonLimit(
                organelle_contracts::limits::JsonLimitError::TooLarge {
                    bytes: 2,
                    max: 1,
                },
            ),
            EtlArrowError::Io {
                what: "f.arrow".to_string(),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
            },
            EtlArrowError::NotArrowPath {
                path: "f.jsonl".to_string(),
            },
        ]
    }

    #[test]
    fn etl_arrow_error_suggestion_present() {
        for e in all_etl_arrow_errors() {
            assert!(
                e.suggestion().is_some_and(|s| !s.is_empty()),
                "{e:?} has no suggestion"
            );
        }
    }

    #[test]
    fn etl_arrow_error_display_has_fix() {
        for e in all_etl_arrow_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
