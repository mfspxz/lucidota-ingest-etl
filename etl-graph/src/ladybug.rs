//! LadybugDB backend: the graph-engine arm of the eval.
//!
//! Compiled only with the `ladybug` feature. See `src/lib.rs` for the
//! documented 100%-Rust exception (C++ core via cxx FFI) and the
//! pinning story (`lbug =0.22.3`, built from source).
//!
//! # Shape
//!
//! - **Schema**: one node table `Entity` (PK `id`, the entity_id),
//!   one rel table `Cooccurs` (FROM Entity TO Entity, carrying
//!   `edge_id`, `chunk_id`, `corpus`, `state`). State is a nullable
//!   STRING property: contract-loaded edges (state not established)
//!   land as NULL.
//! - **Load**: bulk `COPY ... FROM '<csv>'`, per the `lbug` crate's
//!   own guidance — one CREATE/MERGE per row costs tens of
//!   milliseconds of CPU each, so loading hundreds of thousands of
//!   rows that way takes hours. CSVs are staged in the store's temp
//!   dir and removed with it.
//! - **Queries**: prepared Cypher with `$param` binding (never string
//!   interpolation of ids). The hop bound `k` is the one interpolated
//!   value — Cypher has no parameter form for `*1..$k` — and it is a
//!   `u32` validated to `1..=MAX_HOPS` before formatting, so the
//!   interpolated text is digits only.
//! - **Connections**: one fresh `Connection` per operation. A
//!   `Connection` borrows its `Database`, so holding one in the
//!   struct would need a self-referential struct (unsafe) or a
//!   leaked box; a fresh connection per query is the safe shape, and
//!   the eval measures the connection-creation overhead separately
//!   (see `crate::eval`) so it is a known quantity, not a hidden one.
//! - **Threads / memory**: single-threaded (`max_num_threads = 1`,
//!   fair against single-threaded SQLite and polite on a shared box)
//!   with an explicit 256 MiB buffer pool. The engine default (0)
//!   auto-sizes the pool from host RAM — about 6 GiB resident on a
//!   15 GiB host for a 200k-edge graph, per the `lbug` docs — which
//!   would starve the five other lanes sharing this box.
//! - **Timeout**: every connection gets a 120 s query timeout, so a
//!   pathological query fails closed instead of hanging the suite.
//!
//! # Query shapes (verified against the bundled grammar, not Neo4j lore)
//!
//! LadybugDB is a Kuzu fork; its Cypher dialect differs from Neo4j's
//! in the places that matter here. All three shapes below were
//! verified against `lbug-0.22.3/lbug-src/src/antlr4/Cypher.g4`
//! before the engine was built:
//!
//! - **No `shortestPath()` function exists.** The shortest-path form
//!   is the `SHORTEST` recursive type *inside* the brackets:
//!   `[:Cooccurs* SHORTEST 1..12]` (`iC_RecursiveType` in the
//!   grammar; there is no path-level `p = SHORTEST (...)` rule).
//! - **Neighbourhoods use `SHORTEST`, not WALK.** The plain
//!   variable-length form `-[*1..k]-` is WALK semantics: it
//!   enumerates *paths*, which explodes combinatorially from a hub
//!   at depth 5–8. `SHORTEST` is BFS-based (one shortest path per
//!   destination), so the neighbourhood query costs O(nodes +
//!   edges), not O(paths). Using WALK for a reachability query
//!   would measure the engine's path enumerator, not its traversal.
//! - **Proven-only uses the recursive comprehension**, the
//!   per-step rel filter: `* SHORTEST 1..k (r, m | WHERE r.state =
//!   'proven')` (`iC_RecursiveComprehension`: rel variable, node
//!   variable, `| WHERE <predicate>`). The predicate prunes during
//!   expansion — unknown/claimed edges are never traversed — instead
//!   of enumerating all paths and filtering afterwards (the Neo4j
//!   `ALL(r IN relationships(p) WHERE ...)` form, which exists in
//!   this engine but would pay the WALK enumeration cost).
//!
//! If a future LadybugDB version drops any of these forms, the
//! smoke test (`tests/smoke_ladybug.rs`) fails loudly at the
//! prepare step — the query shapes are pinned by tests, not by
//! hope. (The fallback shape, if ever needed, is a separate
//! `CooccursProven` rel table loaded with proven edges only.)

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

use crate::error::GraphError;
use crate::model::GraphData;
use crate::{GraphStore, LoadStats};

/// The pinned `lbug` crate version. Asserted equal to
/// `lbug::VERSION` by the build smoke test.
pub const LADYBUG_PIN: &str = "0.22.3";

/// Buffer pool for the embedded engine: 256 MiB. See the module docs
/// for why the default (auto-size from host RAM) is never used here.
pub const LADYBUG_BUFFER_POOL_BYTES: u64 = 256 * 1024 * 1024;

/// Single-threaded execution: fair vs single-threaded SQLite, polite
/// on a shared box.
pub const LADYBUG_MAX_THREADS: u64 = 1;

/// Per-query timeout (ms). A query that runs past this fails closed
/// with an engine error instead of hanging the caller.
pub const LADYBUG_QUERY_TIMEOUT_MS: u64 = 120_000;

/// Every Cypher statement this backend issues, in one place. The
/// smoke test scans this list for `INSTALL` — the backend must never
/// install (download) an extension; see `vendor/README.md`.
pub const QUERIES: &[&str] = &[
    CREATE_ENTITY_TABLE,
    CREATE_COOCCURS_TABLE,
    COPY_ENTITY,
    COPY_COOCCURS,
    NEIGHBORHOOD_CYPHER,
    NEIGHBORHOOD_PROVEN_CYPHER,
    SHORTEST_PATH_CYPHER,
];

const CREATE_ENTITY_TABLE: &str = "CREATE NODE TABLE Entity(id STRING, kind STRING, value STRING, chunk_id STRING, corpus STRING, PRIMARY KEY(id))";
const CREATE_COOCCURS_TABLE: &str = "CREATE REL TABLE Cooccurs(FROM Entity TO Entity, edge_id STRING, chunk_id STRING, corpus STRING, state STRING)";
/// `{PATH}` is replaced with the staged CSV path (single-quote
/// escaped). COPY maps CSV columns positionally onto the declared
/// property order — no header row is written.
const COPY_ENTITY: &str = "COPY Entity FROM '{PATH}'";
const COPY_COOCCURS: &str = "COPY Cooccurs FROM '{PATH}'";
/// `{K}` is the validated hop bound (digits only). `SHORTEST` is
/// the BFS form — the plain WALK form would enumerate paths, not
/// destinations (see the module docs). Undirected; the seed itself
/// is excluded (`n.id <> $seed`) so a cycle back to the seed does
/// not re-add it — the same semantics as the CTE backend and the
/// BFS oracle.
const NEIGHBORHOOD_CYPHER: &str =
    "MATCH (s:Entity {id: $seed})-[:Cooccurs* SHORTEST 1..{K}]-(n:Entity) WHERE n.id <> $seed RETURN DISTINCT n.id";
/// Proven-only: the recursive comprehension filters each step's
/// relationship during expansion (`r.state = 'proven'`), so only
/// proven edges are ever traversed. NULL-state edges
/// (contract-loaded, state not established) fail the predicate —
/// unknown is not proven. `m` is the comprehension's per-step node
/// variable, deliberately not `n` (the outer destination).
const NEIGHBORHOOD_PROVEN_CYPHER: &str =
    "MATCH (s:Entity {id: $seed})-[:Cooccurs* SHORTEST 1..{K} (r, m | WHERE r.state = 'proven')]-(n:Entity) WHERE n.id <> $seed RETURN DISTINCT n.id";
/// `{K}` is the validated max depth. `SHORTEST` is the in-bracket
/// recursive type — there is no `shortestPath()` function in this
/// engine (see the module docs). Exactly one row (the shortest
/// path) or no rows when unreachable within the bound.
const SHORTEST_PATH_CYPHER: &str =
    "MATCH (a:Entity {id: $a}), (b:Entity {id: $b}), p = (a)-[:Cooccurs* SHORTEST 1..{K}]-(b) RETURN length(p)";

/// The LadybugDB graph store: an in-memory database plus a temp dir
/// for COPY staging files. The temp dir is removed on drop
/// (best-effort).
pub struct LadybugGraphStore {
    db: lbug::Database,
    dir: PathBuf,
}

/// The engine-reported execution time of the last query run through
/// this handle, in milliseconds (excludes compile/planning time —
/// `QueryResult::get_execution_time`). The eval records it alongside
/// wall time so planning cost and traversal cost stay separable.
#[derive(Clone, Copy, Debug, Default)]
pub struct LastQueryStats {
    pub engine_exec_ms: f64,
    pub compiling_ms: f64,
}

impl LadybugGraphStore {
    /// Open an in-memory store with the eval's bounded config
    /// (256 MiB buffer pool, 1 thread).
    pub fn open_in_memory() -> Result<Self, GraphError> {
        let config = lbug::SystemConfig::default()
            .buffer_pool_size(LADYBUG_BUFFER_POOL_BYTES)
            .max_num_threads(LADYBUG_MAX_THREADS);
        let db = lbug::Database::in_memory(config)?;
        let dir = crate::temp_dir("etl-graph-ladybug")?;
        Ok(LadybugGraphStore { db, dir })
    }

    /// The pinned version this backend was built against, as reported
    /// by the linked `lbug` crate.
    pub fn linked_version() -> &'static str {
        lbug::VERSION
    }

    /// How the linked C++ core was obtained: `"source"` for a source
    /// build, `release:...` / `run:...` for a downloaded prebuilt
    /// archive. The smoke test asserts this is `"source"`.
    pub fn library_source() -> &'static str {
        lbug::get_library_source()
    }

    /// The storage-format version of the linked engine (R5 §1: formats
    /// churn across minors — recorded in the eval report as provenance).
    pub fn storage_version() -> u64 {
        lbug::get_storage_version()
    }

    /// One fresh connection per operation (see the module docs), with
    /// the query timeout applied.
    fn connection(&self) -> Result<lbug::Connection<'_>, GraphError> {
        let conn = lbug::Connection::new(&self.db)?;
        conn.set_query_timeout(LADYBUG_QUERY_TIMEOUT_MS);
        Ok(conn)
    }

    /// Run a no-parameter statement (DDL, COPY) and discard the result.
    fn exec(&self, cypher: &str) -> Result<LastQueryStats, GraphError> {
        let conn = self.connection()?;
        let result = conn.query(cypher)?;
        Ok(stats_of(&result))
    }

    /// Run a neighbourhood query and collect the id set, plus the
    /// engine's own timing split.
    fn neighborhood_inner(
        &self,
        seed: &str,
        max_hops: u32,
        proven_only: bool,
    ) -> Result<(BTreeSet<String>, LastQueryStats), GraphError> {
        crate::validate_hops(max_hops)?;
        let template = if proven_only {
            NEIGHBORHOOD_PROVEN_CYPHER
        } else {
            NEIGHBORHOOD_CYPHER
        };
        let cypher = template.replace("{K}", &max_hops.to_string());
        let conn = self.connection()?;
        let mut stmt = conn.prepare(&cypher)?;
        let mut result = conn.execute(
            &mut stmt,
            vec![("seed", lbug::Value::String(seed.to_string()))],
        )?;
        let mut out = BTreeSet::new();
        for row in result.by_ref() {
            match row.as_slice() {
                [lbug::Value::String(id)] => {
                    out.insert(id.clone());
                }
                other => {
                    return Err(GraphError::BadResult {
                        detail: format!(
                            "neighbourhood query returned a row with {} columns / unexpected types (expected one STRING): {other:?}",
                            other.len()
                        ),
                    });
                }
            }
        }
        // Read the engine timings AFTER consuming the iterator:
        // execution may be interleaved with iteration, so the
        // execution time is only final once the last tuple is read.
        Ok((out, stats_of(&result)))
    }

    /// Run a shortest-path query and return the hop count (or `None`
    /// when unreachable within the bound), plus engine timings.
    fn shortest_path_inner(
        &self,
        a: &str,
        b: &str,
        max_hops: u32,
    ) -> Result<(Option<u64>, LastQueryStats), GraphError> {
        crate::validate_hops(max_hops)?;
        // A node is zero hops from itself. The SHORTEST pattern has
        // lower bound 1, so without this the engine would return the
        // shortest *cycle* (or no row) instead of 0 — disagreeing
        // with the CTE backend and the BFS oracle.
        if a == b {
            return Ok((Some(0), LastQueryStats::default()));
        }
        let cypher = SHORTEST_PATH_CYPHER.replace("{K}", &max_hops.to_string());
        let conn = self.connection()?;
        let mut stmt = conn.prepare(&cypher)?;
        let mut result = conn.execute(
            &mut stmt,
            vec![
                ("a", lbug::Value::String(a.to_string())),
                ("b", lbug::Value::String(b.to_string())),
            ],
        )?;
        let mut found = None;
        for row in result.by_ref() {
            match row.as_slice() {
                [lbug::Value::Int64(len)] => {
                    if *len < 0 {
                        return Err(GraphError::BadResult {
                            detail: format!(
                                "SHORTEST query returned a negative length: {len}"
                            ),
                        });
                    }
                    found = Some(*len as u64);
                }
                other => {
                    return Err(GraphError::BadResult {
                        detail: format!(
                            "SHORTEST query returned a row with {} columns / unexpected types (expected one INT64): {other:?}",
                            other.len()
                        ),
                    });
                }
            }
        }
        // Engine timings after consuming the iterator (see
        // neighborhood_inner).
        Ok((found, stats_of(&result)))
    }

    /// The engine timings of the last neighbourhood query run through
    /// [`LadybugGraphStore::neighborhood_with_stats`]. Stored on the
    /// handle so the [`GraphStore`] trait methods (which return only
    /// the result) stay simple while the eval still gets the timing
    /// split. (Interior mutability: the store is single-threaded by
    /// construction — one connection per operation, no sharing.)
    pub fn neighborhood_with_stats(
        &self,
        seed: &str,
        max_hops: u32,
        proven_only: bool,
    ) -> Result<(BTreeSet<String>, LastQueryStats), GraphError> {
        self.neighborhood_inner(seed, max_hops, proven_only)
    }

    /// Shortest path with engine timings (see
    /// [`LadybugGraphStore::neighborhood_with_stats`]).
    pub fn shortest_path_with_stats(
        &self,
        a: &str,
        b: &str,
        max_hops: u32,
    ) -> Result<(Option<u64>, LastQueryStats), GraphError> {
        self.shortest_path_inner(a, b, max_hops)
    }
}

impl GraphStore for LadybugGraphStore {
    fn backend_name(&self) -> &'static str {
        "ladybugdb"
    }

    fn load(&mut self, data: &GraphData) -> Result<LoadStats, GraphError> {
        let start = Instant::now();
        self.exec(CREATE_ENTITY_TABLE)?;
        self.exec(CREATE_COOCCURS_TABLE)?;
        // Stage CSVs (positional columns, no header) and COPY them in.
        let nodes_csv = self.dir.join("nodes.csv");
        let edges_csv = self.dir.join("edges.csv");
        write_csv(
            &nodes_csv,
            data.entities.iter().map(|e| {
                [
                    e.entity_id.as_str(),
                    e.entity_kind.as_str(),
                    e.value.as_str(),
                    e.chunk_id.as_str(),
                    e.corpus.as_str(),
                ]
            }),
        )?;
        write_csv(
            &edges_csv,
            data.edges.iter().map(|e| {
                [
                    e.a.as_str(),
                    e.b.as_str(),
                    e.edge_id.as_str(),
                    e.chunk_id.as_str(),
                    e.corpus.as_str(),
                    e.state.map(|s| s.as_str()).unwrap_or(""),
                ]
            }),
        )?;
        // COPY maps rel CSV columns as (from, to, then properties in
        // declared order). A from/to id with no matching node fails
        // the COPY — fail-closed, mirroring the loader's
        // dangling-edge check.
        //
        // COPY of an empty file is skipped outright: zero rows is a
        // no-op, and skipping keeps an empty load robust regardless
        // of how the engine handles an empty CSV.
        if !data.entities.is_empty() {
            let copy_nodes = COPY_ENTITY.replace("{PATH}", &escape_cypher_string(&nodes_csv));
            self.exec(&copy_nodes)?;
        }
        if !data.edges.is_empty() {
            let copy_edges = COPY_COOCCURS.replace("{PATH}", &escape_cypher_string(&edges_csv));
            self.exec(&copy_edges)?;
        }
        Ok(LoadStats {
            entities: data.entities.len(),
            edges: data.edges.len(),
            load_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn neighborhood(
        &self,
        seed: &str,
        max_hops: u32,
        proven_only: bool,
    ) -> Result<BTreeSet<String>, GraphError> {
        Ok(self.neighborhood_inner(seed, max_hops, proven_only)?.0)
    }

    fn shortest_path(
        &self,
        a: &str,
        b: &str,
        max_hops: u32,
    ) -> Result<Option<u64>, GraphError> {
        Ok(self.shortest_path_inner(a, b, max_hops)?.0)
    }
}

impl Drop for LadybugGraphStore {
    fn drop(&mut self) {
        // Best-effort cleanup of the CSV staging dir; a failure here
        // must never panic out of drop.
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn stats_of(result: &lbug::QueryResult<'_>) -> LastQueryStats {
    LastQueryStats {
        engine_exec_ms: result.get_execution_time(),
        compiling_ms: result.get_compiling_time(),
    }
}

/// Escape a filesystem path for embedding in a single-quoted Cypher
/// string literal: backslash the backslashes, double the quotes.
/// (Temp paths never contain quotes in practice; this is defence in
/// depth, one line.)
fn escape_cypher_string(path: &std::path::Path) -> String {
    path.display()
        .to_string()
        .replace('\\', "\\\\")
        .replace('\'', "''")
}

/// Write rows as CSV (RFC 4180 field escaping: quote fields containing
/// a comma, quote, or newline; double internal quotes). No `csv`
/// dependency for fifteen lines. `None`-state edges write an empty
/// field, which COPY reads as NULL.
fn write_csv<'a, I, const N: usize>(path: &std::path::Path, rows: I) -> Result<(), GraphError>
where
    I: Iterator<Item = [&'a str; N]>,
{
    use std::io::Write as _;
    let mut out = std::io::BufWriter::new(std::fs::File::create(path).map_err(|source| {
        GraphError::Write {
            path: path.display().to_string(),
            source,
        }
    })?);
    for row in rows {
        let mut line = String::new();
        for (i, field) in row.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            line.push_str(&csv_field(field));
        }
        line.push('\n');
        out.write_all(line.as_bytes()).map_err(|source| {
            GraphError::Write {
                path: path.display().to_string(),
                source,
            }
        })?;
    }
    out.flush().map_err(|source| GraphError::Write {
        path: path.display().to_string(),
        source,
    })?;
    Ok(())
}

/// One CSV field, escaped. Empty stays empty (COPY reads it as NULL).
fn csv_field(field: &str) -> String {
    if field.contains(',') || field.contains('"') || field.contains('\n') || field.contains('\r')
    {
        let mut out = String::with_capacity(field.len() + 2);
        out.push('"');
        for c in field.chars() {
            if c == '"' {
                out.push('"');
            }
            out.push(c);
        }
        out.push('"');
        out
    } else {
        field.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_field_escapes_quotes_commas_newlines() {
        assert_eq!(csv_field("plain"), "plain");
        assert_eq!(csv_field(""), "");
        assert_eq!(csv_field("a,b"), "\"a,b\"");
        assert_eq!(csv_field("say \"hi\""), "\"say \"\"hi\"\"\"");
        assert_eq!(csv_field("line1\nline2"), "\"line1\nline2\"");
    }

    #[test]
    fn no_query_installs_an_extension() {
        // Tripwire: the backend must never issue INSTALL (which would
        // download an extension over the network on first use). See
        // vendor/README.md.
        for q in QUERIES {
            assert!(
                !q.to_lowercase().contains("install"),
                "query issues INSTALL: {q}"
            );
        }
    }

    #[test]
    fn pin_matches_the_linked_crate() {
        assert_eq!(LADYBUG_PIN, lbug::VERSION);
    }

    #[test]
    fn library_is_source_built() {
        // The runtime proof that the build gate held: lbug reports
        // "source" only when the bundled C++ sources were compiled
        // (a downloaded prebuilt reports release:... / run:...).
        assert_eq!(lbug::get_library_source(), "source");
        assert_eq!(lbug::get_library_dir(), None);
    }
}
