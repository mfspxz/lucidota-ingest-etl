//! `etl-lancedb` — LanceDB as the vector store beside SQLite
//! (CHIMNEY 10/10 Wave E, backlog E3; R5 §3, steal #13).
//!
//! CHIMNEY is the ETL pipeline inside the Lucidota system / Krampus
//! Express (TINSEL scrapers → CHIMNEY → evidence DB → LUMP_OF_COAL
//! scoring → Lever Ledger / Pressure Model). This crate is the
//! vector-store leg: a **derived mirror** of the loader's embeddings
//! in LanceDB, beside (never instead of) the authoritative SQLite
//! `embeddings` table. SQLite stays the source of truth; the mirror
//! is rebuildable from it, exactly like E1's shadow indexes.
//!
//! # Pin
//!
//! `lancedb =0.41.0`, exact — the latest stable on crates.io,
//! verified 2026-11-19 (`cargo search lancedb`; 0.42.0 exists only
//! as `-beta.x` pre-releases). R5 cited 0.41.0 (2026-10-29); the pin
//! record (version + date + verification) lives in `Cargo.toml` and
//! is enforced by `tests/pin.rs` (the lockfile must resolve lancedb
//! to exactly 0.41.0). Never float it.
//!
//! Arrow note: lancedb 0.41.0 is built on arrow **58** while the
//! workspace pins arrow **=60.1.0** (D6). The two lines coexist in
//! the lock (different semver minors). This crate builds its
//! `RecordBatch`es against lancedb's own re-exported arrow
//! (`lancedb::arrow::*` — the exact line lancedb compiled against,
//! per the re-export's own doc) and declares NO direct arrow
//! dependency, so no third arrow line can sneak in. The workspace's
//! arrow-60 IPC path (`etl-arrow`) and this crate's arrow-58
//! LanceDB path never share a `RecordBatch` type.
//!
//! # Schema: one table per dims
//!
//! LanceDB vector search needs a `FixedSizeList<Float32, dims>`
//! column, and dims is part of the schema — so one table per dims
//! value: `embeddings_d384`, `embeddings_d1024`, …
//! ([`table_name_for_dims`]). Every row carries the full version
//! tag (R5 §3 standing rule — the 7-day default version prune
//! silently rots untagged batch history):
//!
//! | column | type | meaning |
//! |---|---|---|
//! | `chunk_id` | Utf8 | the chunk, as in SQLite |
//! | `vector` | FixedSizeList<Float32, dims> | the embedding, f32-exact |
//! | `run_id` | Utf8 | the loader run that wrote the row |
//! | `batch_index` | UInt64 | the loader batch within the run |
//! | `model` | Utf8 | the embedding model (DB identity) |
//! | `config` | Utf8 | the provider config string |
//! | `dims` | UInt32 | the vector width (redundant with the schema, required by E3) |
//!
//! On top of the row-level tags, every batch load also creates a
//! **native LanceDB version tag** (`{run_id}-b{batch_index}`) on the
//! post-optimize version, via the `Tags` API — so the version
//! survives the prune and `checkout_tag` time-travels to the batch.
//!
//! # Write path ([`LanceStore::load_batch`])
//!
//! 1. Validate (dims in range, every vector exactly `dims` wide,
//!    every component finite — a NaN/Inf vector is corrupt evidence
//!    and fails the batch closed, never a silent skip).
//! 2. First batch for a dims value: `create_table` with the data.
//!    Later batches: `merge_insert` keyed on
//!    `(chunk_id, model, config)` — upsert, so a retried run
//!    re-tags rows instead of duplicating them.
//! 3. `optimize(OptimizeAction::All)` — the R5 standing rule,
//!    after EVERY batch load (compaction + index refresh + prune;
//!    tagged versions survive the prune).
//! 4. Tag the post-optimize version. An already-present tag is
//!    updated, never a duplicate-create error.
//!
//! Deletes ([`LanceStore::delete_rows`]) run as one OR-combined
//! filter per dims group (one version per flush, not one per row).
//! The loader flushes deletes BEFORE adds within a batch, so a
//! dedup replacement never leaves the stale row behind.
//!
//! # Sync API, async engine
//!
//! LanceDB's Rust SDK is async-only; the loader is sync. `LanceStore`
//! owns one tokio multi-thread runtime and `block_on`s every call.
//! Calling the sync API from inside a tokio runtime is a typed
//! error ([`LanceError::NestedRuntime`]), never a panic.
//!
//! # What this crate deliberately does NOT do
//!
//! * **No ANN index by default.** [`LanceStore::create_vector_index`]
//!   (`Index::Auto`) is explicit and operator-driven: IVF_PQ needs
//!   training rows, and an index built on a 3-row test table is
//!   meaningless. Without an index LanceDB answers exact (flat)
//!   search — same answers, slower at scale. The sqlite-vec wall
//!   (F1) is what the index answers; building it belongs to the
//!   deployment step that knows the corpus size, not to every batch.
//! * **No FTS / hybrid index.** Hybrid needs a text column; the
//!   loader's rows carry no chunk text (text lives in the `chunks`
//!   table). Adding a `text` column + FTS index is a follow-up lane
//!   once the mirror carries text. `optimize()` still runs per
//!   batch (compaction + prune), as R5 requires.
//! * **No remote/cloud.** Default features are empty upstream; no
//!   `remote`, `aws`, `openai`, or embedding-function feature is
//!   enabled. The store is a local directory, full stop.
//!
//! # Binary-size gate
//!
//! The E3 gate is the Rust-SDK binary-size cost (R5: unknown — the
//! ~120 MB figure is a macOS arm64 native binary, not the Rust link
//! cost). Measured numbers + the default-vs-feature-gated decision
//! live in `MEASUREMENT.md` in this crate dir. The loader wiring
//! (`etl-load-embeddings`, feature `lancedb`, default off) follows
//! that decision.

//! # Wired modules (factory units, Wave E-b)
//!
//! `tag_policy` (u1) is the single source of truth for batch
//! version tags: [`BatchTag::tag_name`](store::BatchTag::tag_name)
//! delegates to it, and [`LanceStore::load_batch`] /
//! [`LanceStore::optimize_and_tag`] validate through
//! [`validate_tag`] first (an empty run id fails the load closed).
//! `query` (u3) validates every
//! [`LanceStore::query_nearest`] call through [`validate_query`]
//! and post-orders the hits through [`order_hits`] (distance, then
//! chunk id; duplicate chunk ids keep the minimum distance only).
//! `audit` (u2) has no in-crate caller — the expected row set lives
//! in SQLite, outside this crate — so it is exposed as the crate's
//! public verification API: [`audit::audit`] compares a SQLite row
//! set against [`LanceStore::scan_all`] output and reports the
//! exact diff.

pub mod audit;
pub mod error;
pub mod query;
pub mod store;
pub mod tag_policy;

pub use audit::{AuditReport, MirrorRow};
pub use error::LanceError;
pub use query::{order_hits, validate_query, Hit, QueryShapeError};
pub use store::{
    table_name_for_dims, BatchReceipt, BatchTag, DeleteKey, LanceRow, LanceStore, NearestHit,
    StoredRow,
};
pub use tag_policy::{
    parse_tag_name, tag_name, validate_tag, TagPolicyError, MAX_DIMS, MAX_RUN_ID_CHARS,
};
