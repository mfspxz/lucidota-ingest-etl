//! The measure-first eval: SQLite CTEs vs LadybugDB on the same
//! fixture graphs, same queries, same oracle.
//!
//! The eval exists to answer the E6 gate question with numbers, not
//! hype: does Krampus's deep-traversal workload need a graph engine
//! beyond SQLite recursive CTEs? It runs three implementations of
//! every query — the pure-Rust BFS oracle ([`BfsOracle`]), the CTE
//! backend, and (with the `ladybug` feature) the LadybugDB backend —
//! and records timings + exact-result agreement for each.
//!
//! Methodology (fixed, so runs are comparable):
//!
//! - Fixtures: [`FIXTURE_SMALL`] (500 nodes) by default, plus
//!   [`FIXTURE_MEDIUM`] (5,000) and [`FIXTURE_LARGE`] (50,000) when
//!   asked for. Same spec, same graph, every run. The suite default
//!   is S only: the CTE arm at M takes ~6 minutes (the recursive
//!   CTE enumerates O(nodes × depths) rows — that cost is itself an
//!   eval finding), so M/L are recorded runs, not suite runs.
//! - Queries per size per backend: k-hop neighbourhoods at depths
//!   1/2/3/5/8 × 4 seeds (three chain heads + the hub) × proven
//!   on/off, shortest paths for 4 pairs at max 12 hops, and one bulk
//!   load. 45 cases per size per backend.
//! - Timing: 1 untimed warmup + 3 timed runs; the median is the
//!   reported number, min/max bound it. Wall time via `Instant`.
//!   LadybugDB additionally records the engine's own execution time
//!   (`get_execution_time`, which excludes compile/planning) so the
//!   planning cost and the traversal cost stay separable.
//! - Correctness: every case's result is compared exactly against the
//!   BFS oracle (`matches_oracle`). A mismatch fails the eval test —
//!   a faster wrong answer is not a win.
//!
//! The report is JSON ([`EvalReport`], written by the eval test when
//! `ETL_GRAPH_EVAL_OUT` is set) plus the human-readable `EVAL.md` in
//! the crate root, which records the verdict the numbers support.

use std::time::Instant;

use serde::Serialize;

use crate::cte::CteGraphStore;
use crate::error::GraphError;
use crate::fixture::{
    generate, BfsOracle, FixtureSpec, FIXTURE_LARGE, FIXTURE_MEDIUM, FIXTURE_SMALL,
};
use crate::GraphStore;

/// Neighbourhood depths probed by the eval.
pub const EVAL_DEPTHS: &[u32] = &[1, 2, 3, 5, 8];

/// Max hops for the shortest-path probes (chain head → tail is 11
/// hops by construction, so 12 covers it with one hop of slack).
pub const EVAL_SHORTEST_PATH_MAX_HOPS: u32 = 12;

/// Timed runs per case (after 1 untimed warmup).
pub const EVAL_REPEATS: usize = 3;

/// One measured case: one query, one backend, one size.
#[derive(Clone, Debug, Serialize)]
pub struct EvalCase {
    /// Fixture label (`"S"`, `"M"`, `"L"`).
    pub size: String,
    pub nodes: usize,
    pub edges: usize,
    /// E.g. `"neighborhood k=5 seed=chain0 proven=false"`,
    /// `"shortest_path"`, `"load"`.
    pub query: String,
    /// `"sqlite-cte"` or `"ladybugdb"`.
    pub backend: String,
    /// Median wall time over the timed runs, milliseconds.
    pub median_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    /// LadybugDB engine-reported execution time (median), excluding
    /// compile/planning. `None` for the CTE backend and for load
    /// cases (load is staged through COPY, whose per-statement
    /// timings are not attributed here).
    pub engine_exec_ms: Option<f64>,
    /// LadybugDB engine-reported compile time (median). `None` for
    /// the CTE backend and for load cases.
    pub engine_compile_ms: Option<f64>,
    /// Result size: neighbourhood cardinality, shortest-path hops
    /// (0 when unreachable — see `matches_oracle`), or records
    /// loaded for the load case.
    pub result_count: usize,
    /// True when the backend's result exactly equals the BFS
    /// oracle's (set equality for neighbourhoods, hop equality for
    /// shortest paths, counts for loads).
    pub matches_oracle: bool,
}

/// The full eval report: provenance + cases.
#[derive(Clone, Debug, Serialize)]
pub struct EvalReport {
    /// UTC ISO-8601 timestamp of the run.
    pub generated_at: String,
    /// The linked `lbug` crate version (`None` when the eval ran
    /// without the `ladybug` feature).
    pub lbug_version: Option<String>,
    /// How the linked C++ core was obtained (`"source"` expected).
    pub lbug_library_source: Option<String>,
    /// The engine's storage-format version (R5 §1: formats churn
    /// across minors — recorded as provenance).
    pub lbug_storage_version: Option<u64>,
    /// Median cost of creating one LadybugDB `Connection`
    /// (microseconds), measured over 50 creations. The backend
    /// creates one connection per operation, so this is the
    /// per-query overhead of that design choice.
    pub connection_overhead_us: Option<f64>,
    pub cases: Vec<EvalCase>,
}

/// Eval configuration: which sizes to run.
#[derive(Clone, Debug)]
pub struct EvalConfig {
    pub sizes: Vec<FixtureSpec>,
    /// Run the LadybugDB arm. The caller passes
    /// `cfg!(feature = "ladybug")`; requesting it without the feature
    /// is a [`GraphError::LadybugDisabled`] error, not a silent skip.
    pub include_ladybug: bool,
}

impl EvalConfig {
    /// S only by default (fast enough for the suite). `medium` adds
    /// M, `large` adds L — the recorded runs use both.
    pub fn standard(medium: bool, large: bool) -> Self {
        let mut sizes = vec![FIXTURE_SMALL];
        if medium {
            sizes.push(FIXTURE_MEDIUM);
        }
        if large {
            sizes.push(FIXTURE_LARGE);
        }
        EvalConfig {
            sizes,
            include_ladybug: cfg!(feature = "ladybug"),
        }
    }
}

/// Run the eval. Returns the report; the caller writes it out
/// ([`write_report`]) and asserts `matches_oracle` on every case.
pub fn run_eval(config: &EvalConfig) -> Result<EvalReport, GraphError> {
    if config.include_ladybug && !cfg!(feature = "ladybug") {
        return Err(GraphError::LadybugDisabled);
    }
    let mut cases = Vec::new();
    // `mut` only when the ladybug arm can assign it (otherwise the
    // binding is never mutated and `mut` would warn).
    #[cfg(feature = "ladybug")]
    let mut connection_overhead_us = None;
    #[cfg(not(feature = "ladybug"))]
    let connection_overhead_us = None;
    for spec in &config.sizes {
        let fixture = generate(spec)?;
        let oracle = BfsOracle::new(&fixture.data);

        // --- SQLite CTE arm (always available) ---
        let mut cte = CteGraphStore::open_in_memory()?;
        run_backend_cases(&mut cte, &fixture, &oracle, &mut cases)?;

        // --- LadybugDB arm (feature-gated) ---
        #[cfg(feature = "ladybug")]
        if config.include_ladybug {
            let mut lb = crate::ladybug::LadybugGraphStore::open_in_memory()?;
            if connection_overhead_us.is_none() {
                connection_overhead_us = Some(measure_connection_overhead_us()?);
            }
            run_ladybug_cases(&mut lb, &fixture, &oracle, &mut cases)?;
        }
    }

    Ok(EvalReport {
        generated_at: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        #[cfg(feature = "ladybug")]
        lbug_version: Some(crate::ladybug::LadybugGraphStore::linked_version().to_string()),
        #[cfg(not(feature = "ladybug"))]
        lbug_version: None,
        #[cfg(feature = "ladybug")]
        lbug_library_source: Some(crate::ladybug::LadybugGraphStore::library_source().to_string()),
        #[cfg(not(feature = "ladybug"))]
        lbug_library_source: None,
        #[cfg(feature = "ladybug")]
        lbug_storage_version: Some(crate::ladybug::LadybugGraphStore::storage_version()),
        #[cfg(not(feature = "ladybug"))]
        lbug_storage_version: None,
        connection_overhead_us,
        cases,
    })
}

/// The full case set for one backend over one fixture, through the
/// [`GraphStore`] trait (wall time only).
fn run_backend_cases<S: GraphStore>(
    store: &mut S,
    fixture: &crate::fixture::Fixture,
    oracle: &BfsOracle,
    cases: &mut Vec<EvalCase>,
) -> Result<(), GraphError> {
    let size = fixture.spec_label;
    let nodes = fixture.data.entities.len();
    let edges = fixture.data.edges.len();

    // Load (timed once — a load is not repeatable on the same store).
    let stats = store.load(&fixture.data)?;
    cases.push(EvalCase {
        size: size.to_string(),
        nodes,
        edges,
        query: "load".to_string(),
        backend: store.backend_name().to_string(),
        median_ms: stats.load_ms,
        min_ms: stats.load_ms,
        max_ms: stats.load_ms,
        engine_exec_ms: None,
        engine_compile_ms: None,
        result_count: stats.entities + stats.edges,
        matches_oracle: stats.entities == nodes && stats.edges == edges,
    });

    // Neighbourhoods: every depth × every seed × proven on/off.
    for &k in EVAL_DEPTHS {
        for (seed_idx, seed) in fixture.seeds.iter().enumerate() {
            for proven in [false, true] {
                let expected = oracle.neighborhood(seed, k, proven);
                let (median_ms, min_ms, max_ms, got) = time_repeats(EVAL_REPEATS, || {
                    store.neighborhood(seed, k, proven)
                })?;
                cases.push(EvalCase {
                    size: size.to_string(),
                    nodes,
                    edges,
                    query: format!(
                        "neighborhood k={k} seed={} proven={proven}",
                        seed_label(seed_idx, fixture)
                    ),
                    backend: store.backend_name().to_string(),
                    median_ms,
                    min_ms,
                    max_ms,
                    engine_exec_ms: None,
                    engine_compile_ms: None,
                    result_count: got.len(),
                    matches_oracle: got == expected,
                });
            }
        }
    }

    // Shortest paths: the fixture's probe pairs at max 12 hops.
    for (a, b) in fixture.shortest_path_pairs() {
        let expected = oracle.shortest_path(&a, &b, EVAL_SHORTEST_PATH_MAX_HOPS);
        let (median_ms, min_ms, max_ms, got) = time_repeats(EVAL_REPEATS, || {
            store.shortest_path(&a, &b, EVAL_SHORTEST_PATH_MAX_HOPS)
        })?;
        cases.push(EvalCase {
            size: size.to_string(),
            nodes,
            edges,
            query: "shortest_path".to_string(),
            backend: store.backend_name().to_string(),
            median_ms,
            min_ms,
            max_ms,
            engine_exec_ms: None,
            engine_compile_ms: None,
            result_count: got.map(|d| d as usize).unwrap_or(0),
            matches_oracle: got == expected,
        });
    }
    Ok(())
}

/// The LadybugDB case set: same queries as [`run_backend_cases`], but
/// through the `*_with_stats` methods so the engine's own
/// execution/compile split is recorded per case.
#[cfg(feature = "ladybug")]
fn run_ladybug_cases(
    store: &mut crate::ladybug::LadybugGraphStore,
    fixture: &crate::fixture::Fixture,
    oracle: &BfsOracle,
    cases: &mut Vec<EvalCase>,
) -> Result<(), GraphError> {
    let size = fixture.spec_label;
    let nodes = fixture.data.entities.len();
    let edges = fixture.data.edges.len();

    let stats = store.load(&fixture.data)?;
    cases.push(EvalCase {
        size: size.to_string(),
        nodes,
        edges,
        query: "load".to_string(),
        backend: store.backend_name().to_string(),
        median_ms: stats.load_ms,
        min_ms: stats.load_ms,
        max_ms: stats.load_ms,
        engine_exec_ms: None,
        engine_compile_ms: None,
        result_count: stats.entities + stats.edges,
        matches_oracle: stats.entities == nodes && stats.edges == edges,
    });

    for &k in EVAL_DEPTHS {
        for (seed_idx, seed) in fixture.seeds.iter().enumerate() {
            for proven in [false, true] {
                let expected = oracle.neighborhood(seed, k, proven);
                let (median_ms, min_ms, max_ms, exec_ms, compile_ms, got) =
                    time_repeats_stats(EVAL_REPEATS, || {
                        store.neighborhood_with_stats(seed, k, proven)
                    })?;
                cases.push(EvalCase {
                    size: size.to_string(),
                    nodes,
                    edges,
                    query: format!(
                        "neighborhood k={k} seed={} proven={proven}",
                        seed_label(seed_idx, fixture)
                    ),
                    backend: store.backend_name().to_string(),
                    median_ms,
                    min_ms,
                    max_ms,
                    engine_exec_ms: Some(exec_ms),
                    engine_compile_ms: Some(compile_ms),
                    result_count: got.len(),
                    matches_oracle: got == expected,
                });
            }
        }
    }

    for (a, b) in fixture.shortest_path_pairs() {
        let expected = oracle.shortest_path(&a, &b, EVAL_SHORTEST_PATH_MAX_HOPS);
        let (median_ms, min_ms, max_ms, exec_ms, compile_ms, got) =
            time_repeats_stats(EVAL_REPEATS, || {
                store.shortest_path_with_stats(&a, &b, EVAL_SHORTEST_PATH_MAX_HOPS)
            })?;
        cases.push(EvalCase {
            size: size.to_string(),
            nodes,
            edges,
            query: "shortest_path".to_string(),
            backend: store.backend_name().to_string(),
            median_ms,
            min_ms,
            max_ms,
            engine_exec_ms: Some(exec_ms),
            engine_compile_ms: Some(compile_ms),
            result_count: got.map(|d| d as usize).unwrap_or(0),
            matches_oracle: got == expected,
        });
    }
    Ok(())
}

fn seed_label(seed_idx: usize, fixture: &crate::fixture::Fixture) -> String {
    if seed_idx < fixture.chains.len() {
        format!("chain{seed_idx}")
    } else {
        "hub".to_string()
    }
}

/// 1 untimed warmup + `repeats` timed runs. Returns
/// (median_ms, min_ms, max_ms, last result).
fn time_repeats<T, F: FnMut() -> Result<T, GraphError>>(
    repeats: usize,
    mut f: F,
) -> Result<(f64, f64, f64, T), GraphError> {
    // Warmup: untimed, but its errors still fail the eval — a query
    // that errors on warmup is broken, not slow.
    let mut last = f()?;
    let mut times: Vec<f64> = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        last = f()?;
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    Ok((median(&times), times_min(&times), times_max(&times), last))
}

/// Like [`time_repeats`], but the closure also returns the engine's
/// timing split; returns (wall median/min/max, engine-exec median,
/// engine-compile median, last result).
#[cfg(feature = "ladybug")]
fn time_repeats_stats<T, F>(
    repeats: usize,
    mut f: F,
) -> Result<(f64, f64, f64, f64, f64, T), GraphError>
where
    F: FnMut() -> Result<(T, crate::ladybug::LastQueryStats), GraphError>,
{
    let (mut last, _) = f()?;
    let mut wall: Vec<f64> = Vec::with_capacity(repeats);
    let mut exec: Vec<f64> = Vec::with_capacity(repeats);
    let mut compile: Vec<f64> = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        let (value, stats) = f()?;
        wall.push(start.elapsed().as_secs_f64() * 1000.0);
        exec.push(stats.engine_exec_ms);
        compile.push(stats.compiling_ms);
        last = value;
    }
    Ok((
        median(&wall),
        times_min(&wall),
        times_max(&wall),
        median(&exec),
        median(&compile),
        last,
    ))
}

fn median(times: &[f64]) -> f64 {
    let mut sorted = times.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    sorted[sorted.len() / 2]
}

fn times_min(times: &[f64]) -> f64 {
    times
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
}

fn times_max(times: &[f64]) -> f64 {
    times.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

/// Median cost of one `lbug::Connection::new` + drop, in
/// microseconds, over 50 creations on a throwaway in-memory DB with
/// the eval's config. Connection creation cost is a property of the
/// engine, not of the data, so a throwaway DB measures it exactly.
#[cfg(feature = "ladybug")]
fn measure_connection_overhead_us() -> Result<f64, GraphError> {
    let config = lbug::SystemConfig::default()
        .buffer_pool_size(crate::ladybug::LADYBUG_BUFFER_POOL_BYTES)
        .max_num_threads(crate::ladybug::LADYBUG_MAX_THREADS);
    let db = lbug::Database::in_memory(config)?;
    let mut times: Vec<f64> = Vec::with_capacity(50);
    for _ in 0..50 {
        let start = Instant::now();
        let conn = lbug::Connection::new(&db)?;
        drop(conn);
        times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
    }
    Ok(median(&times))
}

/// Serialize the report as pretty JSON to `path`.
pub fn write_report(report: &EvalReport, path: &std::path::Path) -> Result<(), GraphError> {
    let json = serde_json::to_string_pretty(report).map_err(|e| GraphError::BadResult {
        detail: format!("cannot serialise the eval report: {e}"),
    })?;
    std::fs::write(path, json).map_err(|source| GraphError::Write {
        path: path.display().to_string(),
        source,
    })?;
    Ok(())
}
