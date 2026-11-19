//! Graph store for the Lucidota system / Krampus Express CHIMNEY
//! pipeline (CHIMNEY 10/10 Wave E, backlog E6 / R5 §1).
//!
//! The pipeline's entity/edge graph — `entities.jsonl` / `edges.jsonl`
//! as written by LoadStage — is queryable through one trait,
//! [`GraphStore`], with two backends:
//!
//! - **SQLite recursive CTEs** ([`cte::CteGraphStore`], always
//!   available, the default): depth-bounded `WITH RECURSIVE`
//!   traversals over a materialised adjacency table.
//! - **LadybugDB** ([`ladybug::LadybugGraphStore`], behind the
//!   `ladybug` feature, default off): the embedded MIT graph engine,
//!   queried in Cypher, bulk-loaded via `COPY FROM CSV`.
//!
//! Which backend is the default is decided by the measure-first eval
//! ([`eval`], recorded in `EVAL.md`), not by hype: if SQLite CTEs win
//! or tie, LadybugDB stays an optional backend. The eval runs both
//! backends plus a pure-Rust BFS oracle over the same deterministic
//! fixtures and compares timings *and* exact results.
//!
//! # The 100%-Rust exception (documented, R5-sanctioned)
//!
//! The programme rule is 100% Rust production. LadybugDB's core is
//! C++ (the `lbug` crate binds it through cxx FFI and builds it with
//! CMake). This crate is the sanctioned exception — R5 §1 and
//! BENCHMARK.md §5 (E6 gate) both record it as the same class of
//! compromise as sqlite-vec's C extension — and the exception is
//! fenced, not open-ended:
//!
//! - The C++ surface is confined to the `lbug` crate (pinned
//!   `=0.22.3`) plus its cxx bridge. No other C/C++ code exists in
//!   this crate, and no other new external dependency was added for
//!   E6: `rusqlite` was already in the workspace lock, and
//!   `blake2` / `sha2` / `serde` / `serde_json` / `thiserror` /
//!   `chrono` are workspace dependencies.
//! - All FFI failures surface as `Result`s ([`GraphError::Ladybug`]),
//!   never as panics or unwinding across the boundary — pinned by
//!   `tests/ffi_boundary.rs` (bad Cypher, bad paths, bad CSVs all
//!   return `Err`).
//! - The build is hermetic and pinned: `LBUG_BUILD_FROM_SOURCE=1`
//!   (repo-wide in `.cargo/config.toml`, fail-closed in `build.rs`)
//!   forces a source build from the crate-bundled C++ sources, so
//!   the `lbug` default — downloading an unpinned "latest" prebuilt
//!   archive from GitHub releases at build time — can never run.
//!   The smoke test asserts `lbug::get_library_source() == "source"`
//!   at runtime.
//! - No LadybugDB extensions are used (see `vendor/README.md`): the
//!   traversal proof needs none, and the backend issues no `INSTALL`
//!   statement (tripwired by a test), so no extension is ever
//!   downloaded at runtime either.
//! - The engine runs single-threaded with an explicit 256 MiB buffer
//!   pool (its default auto-sizes the pool from host RAM — ~6 GiB on
//!   a 15 GiB host — which would starve the other lanes on this box).
//!
//! # Wired path (the proof)
//!
//! `entities.jsonl` + `edges.jsonl` → [`load::load_graph_data`]
//! (chain verification + contract validation + referential
//! integrity) → [`GraphStore::load`] →
//! [`GraphStore::neighborhood`] / [`GraphStore::shortest_path`].
//! The differential test (`tests/differential.rs`) runs that whole
//! path end-to-end on fixture files and asserts both backends agree
//! exactly with the BFS oracle.

pub mod cte;
pub mod error;
pub mod eval;
pub mod fixture;
#[cfg(feature = "ladybug")]
pub mod ladybug;
pub mod load;
pub mod model;

pub use error::GraphError;
pub use model::{Edge, Entity, EntityState, GraphData};

use std::collections::BTreeSet;

/// Maximum hop bound any traversal accepts. Cypher variable-length
/// patterns and recursive CTEs both need a finite bound; 64 is far
/// beyond any Krampus query (the eval's deepest probe is 12) while
/// keeping a runaway depth from turning a query into an unbounded
/// traversal. Bounds outside `1..=MAX_HOPS` are
/// [`GraphError::InvalidArg`], never clamped silently.
pub const MAX_HOPS: u32 = 64;

/// Validate a caller-supplied hop bound.
pub fn validate_hops(max_hops: u32) -> Result<(), GraphError> {
    if max_hops == 0 || max_hops > MAX_HOPS {
        return Err(GraphError::InvalidArg {
            detail: format!("hop bound {max_hops} is outside 1..={MAX_HOPS}"),
        });
    }
    Ok(())
}

/// What a bulk load landed, and how long it took.
#[derive(Clone, Copy, Debug)]
pub struct LoadStats {
    pub entities: usize,
    pub edges: usize,
    /// Wall time for the whole load (schema + staging + COPY /
    /// INSERT), milliseconds.
    pub load_ms: f64,
}

/// One graph query path, implemented by every backend. The two
/// queries are the Krampus network-mapping primitives: the
/// neighbourhood (who is connected to X within k hops, optionally
/// proven-only) and the shortest path (how close are A and B).
///
/// Semantics (identical across backends — the differential test pins
/// them against the BFS oracle):
///
/// - `neighborhood(seed, k, proven_only)`: nodes *other than the
///   seed* reachable within 1..=k hops. `proven_only` traverses only
///   edges with state `Some(Proven)`; edges with state `None`
///   (contract-loaded, state not established) are never traversed by
///   a proven-only query. An unknown seed yields the empty set.
/// - `shortest_path(a, b, max_hops)`: fewest hops from `a` to `b`, or
///   `None` when unreachable within the bound (or when either
///   endpoint is unknown).
pub trait GraphStore {
    /// `"sqlite-cte"` or `"ladybugdb"` — the backend label used in
    /// the eval report.
    fn backend_name(&self) -> &'static str;

    /// Bulk-load a graph, replacing nothing: stores are created
    /// empty, and a second `load` on the same store is an error (the
    /// schema already exists), not a merge.
    fn load(&mut self, data: &GraphData) -> Result<LoadStats, GraphError>;

    /// k-hop neighbourhood of `seed` (see the trait docs).
    fn neighborhood(
        &self,
        seed: &str,
        max_hops: u32,
        proven_only: bool,
    ) -> Result<BTreeSet<String>, GraphError>;

    /// Shortest path in hops (see the trait docs).
    fn shortest_path(
        &self,
        a: &str,
        b: &str,
        max_hops: u32,
    ) -> Result<Option<u64>, GraphError>;
}

/// Create a fresh unique temp dir for this process (the workspace's
/// std `temp_dir` + process-id pattern — no `tempfile` dependency).
/// The caller owns cleanup. Used for COPY staging files and test
/// fixtures; never for the working DB.
pub fn temp_dir(prefix: &str) -> Result<std::path::PathBuf, GraphError> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "{prefix}-{}-{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).map_err(|source| GraphError::Write {
        path: dir.display().to_string(),
        source,
    })?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hop_bounds_are_validated_not_clamped() {
        assert!(validate_hops(1).is_ok());
        assert!(validate_hops(64).is_ok());
        assert!(validate_hops(0).is_err());
        assert!(validate_hops(65).is_err());
    }
}
