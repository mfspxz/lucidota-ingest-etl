//! Differential test: both backends == the BFS oracle, end-to-end.
//!
//! The wired proof path: fixture → chained-JSONL files (the exact
//! format LoadStage writes) → [`load_graph_data`] (chain + contract
//! + referential verification) → backend load → traversal queries.
//! Every query result is compared exactly against the pure-Rust BFS
//! oracle built from the same records.
//!
//! Note: the JSONL round-trip drops edge state — the edge contract
//! has no state field, so state is not serialised. The JSONL leg
//! therefore proves the unfiltered + shortest-path shapes; the
//! proven-only shape is proven by the direct-load leg (fixture data
//! straight into the stores, state intact) and by the eval.

use etl_graph::cte::CteGraphStore;
use etl_graph::fixture::{
    generate, write_fixture_jsonl, BfsOracle, FIXTURE_SMALL,
};
use etl_graph::load::load_graph_data;
use etl_graph::{GraphData, GraphStore};

/// All neighbourhood queries (depths × seeds × proven flags) +
/// shortest paths for one backend against one oracle.
fn assert_backend_matches_oracle<S: GraphStore>(
    store: &S,
    fixture: &etl_graph::fixture::Fixture,
    oracle: &BfsOracle,
    proven_cases: bool,
) {
    for &k in etl_graph::eval::EVAL_DEPTHS {
        for seed in &fixture.seeds {
            let flags: &[bool] = if proven_cases { &[false, true] } else { &[false] };
            for &proven in flags {
                assert_eq!(
                    store.neighborhood(seed, k, proven).unwrap(),
                    oracle.neighborhood(seed, k, proven),
                    "backend={} k={k} seed={seed} proven={proven}",
                    store.backend_name()
                );
            }
        }
    }
    for (a, b) in fixture.shortest_path_pairs() {
        assert_eq!(
            store
                .shortest_path(&a, &b, etl_graph::eval::EVAL_SHORTEST_PATH_MAX_HOPS)
                .unwrap(),
            oracle.shortest_path(&a, &b, etl_graph::eval::EVAL_SHORTEST_PATH_MAX_HOPS),
            "backend={} shortest path {a} -> {b}",
            store.backend_name()
        );
    }
}

#[test]
fn cte_end_to_end_via_jsonl_matches_oracle() {
    let fixture = generate(&FIXTURE_SMALL).unwrap();
    let dir = etl_graph::temp_dir("etl-graph-diff-cte").unwrap();
    let (entities_path, edges_path) = write_fixture_jsonl(&dir, &fixture).unwrap();
    let loaded: GraphData = load_graph_data(&entities_path, &edges_path).unwrap();
    assert_eq!(loaded.entities.len(), fixture.data.entities.len());
    assert_eq!(loaded.edges.len(), fixture.data.edges.len());
    // The oracle is built from the LOADED data: the JSONL leg drops
    // state, so the oracle must see the same records the store did.
    let oracle = BfsOracle::new(&loaded);
    let mut store = CteGraphStore::open_in_memory().unwrap();
    store.load(&loaded).unwrap();
    assert_backend_matches_oracle(&store, &fixture, &oracle, false);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cte_direct_load_with_state_matches_oracle() {
    let fixture = generate(&FIXTURE_SMALL).unwrap();
    let oracle = BfsOracle::new(&fixture.data);
    let mut store = CteGraphStore::open_in_memory().unwrap();
    store.load(&fixture.data).unwrap();
    assert_backend_matches_oracle(&store, &fixture, &oracle, true);
}

#[cfg(feature = "ladybug")]
#[test]
fn ladybug_end_to_end_via_jsonl_matches_oracle() {
    use etl_graph::ladybug::LadybugGraphStore;
    let fixture = generate(&FIXTURE_SMALL).unwrap();
    let dir = etl_graph::temp_dir("etl-graph-diff-lb").unwrap();
    let (entities_path, edges_path) = write_fixture_jsonl(&dir, &fixture).unwrap();
    let loaded: GraphData = load_graph_data(&entities_path, &edges_path).unwrap();
    let oracle = BfsOracle::new(&loaded);
    let mut store = LadybugGraphStore::open_in_memory().unwrap();
    store.load(&loaded).unwrap();
    assert_backend_matches_oracle(&store, &fixture, &oracle, false);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "ladybug")]
#[test]
fn ladybug_direct_load_with_state_matches_oracle() {
    use etl_graph::ladybug::LadybugGraphStore;
    let fixture = generate(&FIXTURE_SMALL).unwrap();
    let oracle = BfsOracle::new(&fixture.data);
    let mut store = LadybugGraphStore::open_in_memory().unwrap();
    store.load(&fixture.data).unwrap();
    assert_backend_matches_oracle(&store, &fixture, &oracle, true);
}

#[test]
fn chain_tamper_fails_closed() {
    // Flip one character in a line_hash: the loader must refuse the
    // file, not load a graph from tampered records.
    let fixture = generate(&FIXTURE_SMALL).unwrap();
    let dir = etl_graph::temp_dir("etl-graph-diff-tamper").unwrap();
    let (entities_path, edges_path) = write_fixture_jsonl(&dir, &fixture).unwrap();
    let text = std::fs::read_to_string(&entities_path).unwrap();
    let mut lines: Vec<String> = text.lines().map(|s| s.to_string()).collect();
    let mid = lines.len() / 2;
    let mut v: serde_json::Value = serde_json::from_str(&lines[mid]).unwrap();
    let hash = v["line_hash"].as_str().unwrap().to_string();
    let flipped = if hash.starts_with('a') {
        format!("b{}", &hash[1..])
    } else {
        format!("a{}", &hash[1..])
    };
    v["line_hash"] = serde_json::Value::String(flipped);
    lines[mid] = serde_json::to_string(&v).unwrap();
    std::fs::write(&entities_path, lines.join("\n") + "\n").unwrap();
    let err = load_graph_data(&entities_path, &edges_path).unwrap_err();
    assert!(
        matches!(err, etl_graph::GraphError::Chain { .. }),
        "expected a Chain error, got: {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dangling_edge_fails_closed() {
    // An edge whose endpoint is not in entities.jsonl: the loader
    // must refuse the pair of files.
    let mut fixture = generate(&FIXTURE_SMALL).unwrap();
    let mut bad = fixture.data.edges[0].clone();
    bad.b = "missing-entity-id".to_string();
    bad.edge_id = "bad-edge".to_string();
    fixture.data.edges.push(bad);
    let dir = etl_graph::temp_dir("etl-graph-diff-dangling").unwrap();
    let (entities_path, edges_path) = write_fixture_jsonl(&dir, &fixture).unwrap();
    let err = load_graph_data(&entities_path, &edges_path).unwrap_err();
    assert!(
        matches!(err, etl_graph::GraphError::DanglingEdge { .. }),
        "expected a DanglingEdge error, got: {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn contract_violation_fails_closed() {
    // A payload missing a required field, inside a VALID chain (the
    // writer computes the chain over whatever payload it is given):
    // the chain verifies, so the contract check must be the one that
    // fires.
    let fixture = generate(&FIXTURE_SMALL).unwrap();
    let dir = etl_graph::temp_dir("etl-graph-diff-contract").unwrap();
    let (entities_path, edges_path) = write_fixture_jsonl(&dir, &fixture).unwrap();
    let text = std::fs::read_to_string(&entities_path).unwrap();
    let mut lines: Vec<String> = text.lines().map(|s| s.to_string()).collect();
    // Rebuild line 0 with a payload missing "value", recomputing the
    // chain links so only the contract check can fire.
    let mut payload = fixture.data.entities[0].to_payload();
    payload.as_object_mut().unwrap().remove("value");
    let rid = etl_graph::load::record_id_for(&payload);
    let line_hash = etl_graph::load::line_hash_for("GENESIS", &payload);
    let line = serde_json::json!({
        "seq": 0, "prev_hash": "GENESIS", "record_id": rid,
        "payload": payload, "line_hash": line_hash,
    });
    lines[0] = serde_json::to_string(&line).unwrap();
    // Line 1's prev_hash now mismatches — so truncate the file to the
    // single bad line: the contract check fires on line 0 first.
    std::fs::write(&entities_path, lines[0].clone() + "\n").unwrap();
    let err = load_graph_data(&entities_path, &edges_path).unwrap_err();
    assert!(
        matches!(err, etl_graph::GraphError::Contract { .. }),
        "expected a Contract error, got: {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
