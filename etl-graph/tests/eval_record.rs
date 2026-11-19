//! The eval, as a test: runs the measure-first comparison, asserts
//! every case agrees exactly with the BFS oracle, prints the summary
//! table, and — when `ETL_GRAPH_EVAL_OUT` is set — writes the JSON
//! report there (that is how `EVAL-2026-11-19.json` was produced).
//!
//! Sizes: S only by default (fast enough for the suite). Set
//! `ETL_GRAPH_EVAL_MEDIUM=1` to add M and `ETL_GRAPH_EVAL_LARGE=1`
//! to add L (the deep-traversal stress size; the CTE side at depth 8
//! over 250k edges is seconds per query, so M/L are recorded runs,
//! not suite runs).
//!
//! The LadybugDB arm runs only with `--features ladybug`; without
//! the feature the report covers the CTE arm alone (and still
//! asserts oracle agreement).

use etl_graph::eval::{run_eval, write_report, EvalConfig};

#[test]
fn eval_backends_match_oracle_and_record() {
    let medium = std::env::var("ETL_GRAPH_EVAL_MEDIUM")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let large = std::env::var("ETL_GRAPH_EVAL_LARGE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let config = EvalConfig::standard(medium, large);
    let report = run_eval(&config).unwrap();

    // Record FIRST, then gate: the JSON is written before the
    // oracle assertion, so a mismatch in a long M/L run still
    // leaves the numbers for diagnosis instead of discarding them.
    if let Ok(out) = std::env::var("ETL_GRAPH_EVAL_OUT") {
        let path = std::path::PathBuf::from(&out);
        write_report(&report, &path).unwrap();
        println!("eval report written to {}", path.display());
    }

    // Every case must agree exactly with the BFS oracle. A faster
    // wrong answer is not a win — collect all mismatches and fail
    // with the list.
    let mismatches: Vec<&etl_graph::eval::EvalCase> = report
        .cases
        .iter()
        .filter(|c| !c.matches_oracle)
        .collect();
    assert!(
        mismatches.is_empty(),
        "{} eval case(s) disagree with the BFS oracle: {:?}",
        mismatches.len(),
        mismatches
            .iter()
            .map(|c| format!("{} {} {}", c.size, c.backend, c.query))
            .collect::<Vec<_>>()
    );

    // Summary table to stdout (visible with --nocapture; the JSON
    // report is the machine-readable record).
    println!();
    println!(
        "EVAL {} (medium={medium} large={large})",
        report.generated_at
    );
    if let Some(v) = &report.lbug_version {
        println!(
            "lbug {v} source={:?} storage v{:?} conn_overhead={:.1}us",
            report.lbug_library_source,
            report.lbug_storage_version,
            report.connection_overhead_us.unwrap_or(-1.0)
        );
    } else {
        println!("lbug arm not run (build with --features ladybug for it)");
    }
    println!(
        "{:>4} {:>6} {:>10} {:>42} {:>10} {:>10} {:>8}",
        "size", "nodes", "edges", "query", "backend", "median_ms", "result"
    );
    for c in &report.cases {
        println!(
            "{:>4} {:>6} {:>10} {:>42} {:>10} {:>10.3} {:>8}",
            c.size, c.nodes, c.edges, c.query, c.backend, c.median_ms, c.result_count
        );
    }
}
