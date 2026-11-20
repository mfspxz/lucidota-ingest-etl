//! `etl-retrieve` — hybrid retrieval over the CHIMNEY
//! chunks/embeddings SQLite DB (CHIMNEY 10/10 Wave E, E1).
//!
//! FTS5 BM25 + sqlite-vec KNN, fused by Reciprocal Rank Fusion
//! (k=60, [`search::RRF_K`]). R5 §6 is the evidence; R3 §5 is the
//! adoption pattern (shadow index + brute-force fallback + pinned
//! version).
//!
//! # Architecture
//!
//! - **Source of truth:** `chunks` (text) and `embeddings` (f32
//!   BLOBs). Retrieval NEVER writes to them.
//! - **Shadow indexes** ([`index`]): `chunks_fts` (FTS5) and
//!   `chunks_vec` (vec0) are derived tables alongside the source,
//!   rebuilt from source, with a fingerprint each so staleness is
//!   detectable. Dropping them loses nothing.
//! - **Fallback** ([`search`]): when the vector index is absent or
//!   stale, the vector leg runs an exact brute-force scan over
//!   `embeddings` — same metric (L2), same ordering — so a stale
//!   index costs speed, never correctness. The result meta always
//!   says which path served the run.
//! - **Local-only:** retrieval never calls a provider. The query
//!   embedding comes from a FILE (`--vector-file`, JSON array of
//!   numbers); there is no embed call anywhere in this crate. The
//!   `tests/no_network.rs` grep test pins that (C6 pattern).
//! - **Rerank** ([`search::RerankOptions`], E4): with `--rerank`,
//!   the fused top-N is re-scored by the local cross-encoder
//!   (`etl-rerank`, bge-reranker-v2-m3 on CPU) and the reranked
//!   set IS the result. Without `--rerank` the output is
//!   byte-identical to E1.
//!
//! # sqlite-vec loading (pinned 0.1.9)
//!
//! The `sqlite-vec` crate (=0.1.9, exact pin) statically links the
//! vec0 C extension (`SQLITE_CORE` build) into this binary — there
//! is no runtime `.so` to find, load, or version-skew.
//! [`load_vec_extension`] registers `sqlite3_vec_init` via
//! `sqlite3_auto_extension` (once per process, before any
//! connection is opened); [`index::check_vec_version`] then proves
//! the loaded extension reports `v0.1.9` on every retrieve. The
//! alpha line (0.1.10-alpha.x) is never used.

pub mod cli;
pub mod error;
pub mod index;
pub mod search;
pub mod vector;

pub use error::RetrieveError;
pub use search::{
    fuse, retrieve, rrf_score, HybridResult, RerankOptions, RetrieveOptions, VecVia, RRF_K,
};

/// Register the statically linked sqlite-vec extension with SQLite
/// (once per process). Must be called BEFORE opening any connection
/// that needs vec0 — `sqlite3_auto_extension` applies to
/// connections opened after registration. [`search::retrieve`]
/// calls this itself; direct users of the `index`/`search` leg
/// functions must call it first.
pub fn load_vec_extension() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        // Same registration the sqlite-vec crate's own test uses:
        // the statically linked sqlite3_vec_init as an auto
        // extension, so every later connection has vec0.
        rusqlite::ffi::sqlite3_auto_extension(Some(std::mem::transmute(
            sqlite_vec::sqlite3_vec_init as *const (),
        )));
    });
}
