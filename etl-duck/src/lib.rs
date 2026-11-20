//! DuckDB 2.0 LTS transform core for the CHIMNEY pipeline.
//!
//! CHIMNEY 10/10 Wave E, lane E2 (R3 §2): DuckDB is the transform /
//! compute core — SQL over pipeline records, VARIANT for messy JSON.
//! This crate loads pipeline records (chunks / embeddings as JSONL
//! values, or Arrow batches from [`etl_arrow`]) into DuckDB, runs SQL
//! transforms, and emits records back out as `serde_json::Value`.
//!
//! # The pin
//!
//! `duckdb = "=1.20000.2"` (workspace dependency). The crate version
//! encodes the engine version: 1.20000.2 targets DuckDB **v2.0.0**,
//! the LTS release ("Cinnamon Teal", Oct 21, 2026; supported to at
//! least Oct 2027). The pin is proven two ways, both tested
//! (`tests/version_pin.rs`): the running engine reports
//! `SELECT version()` = `v2.0.0`, and the workspace `Cargo.lock`
//! resolves `duckdb` and `libduckdb-sys` to exactly `1.20000.2`.
//!
//! Features, all load-bearing:
//! - `bundled` — compile DuckDB from the vendored `duckdb.tar.gz`
//!   inside `libduckdb-sys`. Fully offline after `cargo fetch`; no
//!   build-time download. The default `download-lib` path (fetch a
//!   prebuilt binary from install.duckdb.org at build time) is
//!   disabled via `default-features = false` — a build-time network
//!   fetch is incompatible with deterministic offline builds
//!   (R3 §5 finding 5).
//! - `json` — statically link the JSON extension so JSON/VARIANT
//!   functions never trigger a runtime extension download.
//! - Every connection additionally sets
//!   `autoinstall_known_extensions=false` and
//!   `autoload_known_extensions=false`: the core never touches the
//!   network at run time either.
//!
//! # VARIANT — messy JSON, never dropped, never silently coerced
//!
//! Pipeline inputs are heterogeneous scraped JSON: differently-shaped
//! rows, mixed scalar types, nested objects. The schema-less landing
//! table stores each record whole in a `VARIANT` column
//! ([`records::load_values`]); extraction into typed columns is a SQL
//! step the caller writes, and anything untyped stays in VARIANT.
//! The round-trip is pinned by `tests/variant_roundtrip.rs`: messy
//! JSON in, identical JSON out (structural identity as
//! `serde_json::Value`; see the documented spelling edge below).
//!
//! `duckdb-rs` has no `Value::Variant` variant, so VARIANT crosses
//! the Rust boundary as JSON text: in via `CAST(? AS VARIANT)` with
//! the record's canonical JSON string, out via
//! `CAST(v AS VARCHAR)`. That is a deliberate, documented
//! boundary — not a silent coercion: the SQL spells the conversion
//! out, and the round-trip test pins it. (There is no
//! `variant_to_json` function in DuckDB 2.0 — `CAST(v AS VARCHAR)`
//! is the read path, measured byte-identical by the E2 probe
//! 2026-11-19; `CAST(v AS JSON)::VARCHAR` double-encodes and must
//! not be used.)
//!
//! **Spelling (measured, not assumed):** the E2 probe fed VARIANT
//! key-order permutations, `1e2`, big ints, unicode escapes,
//! scalars, and null, and `CAST(v AS VARCHAR)` returned every one
//! byte-identical. The round-trip test pins byte identity for the
//! whole messy fixture, plus structural identity as
//! `serde_json::Value`. Callers that need byte identity across
//! engines (not just this one) should still keep the source bytes
//! (the loader's `source_hash` pattern) — the byte identity is a
//! measured property of DuckDB 2.0's VARIANT, not a cross-engine
//! promise.
//!
//! # The wired transform step — cross-model dedup (FB8)
//!
//! The one real transform step wired end-to-end this lane is the
//! loader's cross-model dedup winner selection
//! (`etl-load-embeddings/src/dedup.rs`, `select_winners`): for each
//! chunk_id, the winning plan-step rank across all incoming +
//! pre-existing rows, the winning models, and the pre-existing rows
//! to replace. It is the clearest win because it is a pure function
//! over (chunk_id, model) pairs with a rank table — exactly what SQL
//! does best (`MIN(rank)` per chunk, one join per rule) — and it is
//! load-bearing (dedup is ALWAYS ON for fallback loads).
//!
//! [`dedup::dedup_winners`] is the DuckDB leg. It runs ALONGSIDE the
//! Rust leg in the loader's dedup pre-pass (`load.rs`
//! `dedup_pre_pass`): both legs run on the same inputs, the outputs
//! are compared, and any divergence fails the load (fail-closed).
//! The Rust leg's output is the one the load applies; the DuckDB leg
//! is the shadow verification leg. Identical outputs are pinned by
//! the differential test (`tests/differential_dedup.rs`, D6's proof
//! pattern: two legs over one sha256-pinned fixture, byte-identical
//! canonical JSON). Per-row decisions (`decide_row`) stay Rust-only:
//! a lookup over the winners map, not a transform.
//!
//! # The v69 one-way migration
//!
//! DuckDB 2.0 writes storage format **v69**. Files written by 2.0
//! are unreadable by DuckDB <2.0 — a one-way migration, planned as a
//! step, not a surprise. The plan is
//! [`docs/v69-migration-plan.md`](crate::migration::MIGRATION_PLAN_PATH)
//! (read it: backup → read-only verify → checkpoint → verify →
//! receipt; rollback is restore-from-backup ONLY, there is no
//! v69→v68 downgrade). CHIMNEY has zero DuckDB files in production
//! today (the evidence DB is SQLite), so the plan is prospective —
//! the migration is a no-op until the first DuckDB file is written.
//! [`migration::open_existing_file`] is the plan's step-3/4
//! implementation (open + integrity check), and
//! `tests/migration.rs` proves the core opens a v69 file: a file
//! written by this engine (v2.0.x ⇒ v69) round-trips through
//! close/reopen with its rows intact.
//!
//! # Bounds — reused, never invented (C4/C2)
//!
//! - Every record loaded through [`records`] is depth-checked
//!   against the C4 JSON depth floor
//!   ([`organelle_contracts::limits::MAX_JSON_DEPTH`], 64) before
//!   it reaches DuckDB.
//! - Connections carry `SET memory_limit='1GiB'`: a runaway query
//!   fails instead of OOMing the shared box (five other lanes build
//!   concurrently).
//! - Every query this crate runs ends in an explicit `ORDER BY`:
//!   DuckDB parallel execution does not promise row order, and
//!   CHIMNEY output must be reproducible (R3 §5 finding 1).
//!
//! # Deliberately NOT adopted here
//!
//! - **DuckLake** (R3 §2: adopt when output outgrows one file —
//!   CHIMNEY has no DuckDB file at all yet; the escape hatch stays
//!   shut until the trigger fires).
//! - **Quack server mode** (R3 §2 hype-to-skip: a single-process
//!   batch pipeline has no multi-process serving need).
//! - **DuckDB VSS** (R3 §2: experimental HNSW, persistence
//!   unsafe; sqlite-vec is the embedding store — lane E1).
//! - **Zero-copy Arrow → DuckDB** via the C Data Interface
//!   (`vtab-arrow` / `appender-arrow`): [`records::load_batch`]
//!   converts batches through etl-arrow's `batch_to_values`
//!   (row-wise, proven) instead. The zero-copy path needs the
//!   vtab-arrow feature plus arrow-version coupling across
//!   duckdb-rs / arrow-rs; it is future work, measured then.
//! - **DataFusion** (R3 §3: adopt only if CHIMNEY needs to embed a
//!   SQL engine — DuckDB covers the transform workload).

pub mod core;
pub mod dedup;
pub mod migration;
pub mod records;

pub use core::DuckCore;
pub use dedup::{dedup_winners, DuckChunkWinners, DuckExistingRow, DuckReplace, PLAN_RANKS};
pub use migration::{open_existing_file, FileOpenReport, STORAGE_FORMAT_VERSION};
pub use records::{load_batch, load_values, query_values, read_values};

/// A typed failure of the DuckDB transform core. Every variant
/// carries a concrete next action (B3); `Display` appends it as
/// `Fix: ...`.
#[derive(Debug, thiserror::Error)]
pub enum EtlDuckError {
    /// The DuckDB engine failed (bad SQL, bad cast, IO on a file DB).
    #[error("duckdb error: {0} Fix: check the SQL and the input records against the etl-duck docs (VARIANT columns must be projected through CAST(v AS VARCHAR) in SQL); for a file DB, check the path exists and is writable")]
    Duck(#[from] duckdb::Error),
    /// A record tripped the C4 JSON limits (depth 64).
    #[error("duck JSON limit: {0}")]
    JsonLimit(#[from] organelle_contracts::limits::JsonLimitError),
    /// An Arrow batch failed conversion (schema mismatch / bad row).
    #[error("duck arrow error: {0}")]
    Arrow(#[from] etl_arrow::EtlArrowError),
    /// A JSON value could not be serialised / parsed at the boundary.
    #[error("duck JSON error: {0} Fix: check the record is valid JSON (no NaN/Infinity — serde_json cannot spell them); non-finite floats must use the loader's sentinel strings")]
    Json(#[from] serde_json::Error),
    /// A model string is not in the canonical provider table — the
    /// dedup cannot rank it. Fail-closed, never guessed.
    #[error("duck dedup: unknown model string '{model}' in {origin} (not in the provider table) Fix: use a model from the provider table (e.g. nvidia/nemotron-3.5-embed-1b, gemini-embedding-001, mistral-embed, embed-english-v3.0, @cf/baai/bge-m3)")]
    UnknownModel { model: String, origin: String },
    /// A table name failed validation (identifiers are allow-listed).
    #[error("duck: invalid table name '{0}' (only ASCII letters, digits and '_' allowed) Fix: rename the table to match [A-Za-z0-9_]+")]
    BadTableName(String),
    /// A query result held a value with no JSON spelling (BLOB,
    /// non-finite float, timestamp, ...). No silent coercion.
    #[error("duck: query result value has no JSON spelling: {0} Fix: CAST the column to VARCHAR (or a JSON-native type) in the SQL")]
    Unrepresentable(String),
    /// The running engine is not the pinned 2.0 LTS line.
    #[error("duck: engine version '{0}' is not the pinned 2.0 LTS line Fix: rebuild against duckdb =1.20000.2 (workspace pin); do not run the transform core on another engine version")]
    WrongEngineVersion(String),
    /// An underlying I/O failure (open/read on a DuckDB file).
    #[error("io error with {what}: {source} Fix: check the file path exists and is readable, then re-run")]
    Io {
        what: String,
        #[source]
        source: std::io::Error,
    },
}

impl EtlDuckError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; `JsonLimit` and `Arrow` delegate to the inner suggestion.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            EtlDuckError::Duck(_) => "check the SQL and the input records against the etl-duck docs (VARIANT columns must be projected through CAST(v AS VARCHAR) in SQL); for a file DB, check the path exists and is writable",
            EtlDuckError::JsonLimit(e) => return e.suggestion(),
            EtlDuckError::Arrow(e) => return e.suggestion(),
            EtlDuckError::Json(_) => "check the record is valid JSON (no NaN/Infinity — serde_json cannot spell them); non-finite floats must use the loader's sentinel strings",
            EtlDuckError::UnknownModel { .. } => "use a model from the provider table (e.g. nvidia/nemotron-3.5-embed-1b, gemini-embedding-001, mistral-embed, embed-english-v3.0, @cf/baai/bge-m3)",
            EtlDuckError::BadTableName(_) => "rename the table to match [A-Za-z0-9_]+",
            EtlDuckError::Unrepresentable(_) => "CAST the column to VARCHAR (or a JSON-native type) in the SQL",
            EtlDuckError::WrongEngineVersion(_) => "rebuild against duckdb =1.20000.2 (workspace pin); do not run the transform core on another engine version",
            EtlDuckError::Io { .. } => "check the file path exists and is readable, then re-run",
        })
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_etl_duck_errors() -> Vec<EtlDuckError> {
        vec![
            EtlDuckError::Duck(duckdb::Error::QueryReturnedNoRows),
            EtlDuckError::JsonLimit(organelle_contracts::limits::JsonLimitError::TooLarge {
                bytes: 2,
                max: 1,
            }),
            EtlDuckError::Arrow(etl_arrow::EtlArrowError::NotArrowPath {
                path: "f.jsonl".to_string(),
            }),
            EtlDuckError::Json(serde_json::from_str::<serde_json::Value>("{").unwrap_err()),
            EtlDuckError::UnknownModel {
                model: "nope-model".to_string(),
                origin: "incoming".to_string(),
            },
            EtlDuckError::BadTableName("drop table".to_string()),
            EtlDuckError::Unrepresentable("BLOB".to_string()),
            EtlDuckError::WrongEngineVersion("v1.4.0".to_string()),
            EtlDuckError::Io {
                what: "f.duckdb".to_string(),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
            },
        ]
    }

    #[test]
    fn etl_duck_error_suggestion_present() {
        for e in all_etl_duck_errors() {
            assert!(
                e.suggestion().is_some_and(|s| !s.is_empty()),
                "{e:?} has no suggestion"
            );
        }
    }

    #[test]
    fn etl_duck_error_display_has_fix() {
        for e in all_etl_duck_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
