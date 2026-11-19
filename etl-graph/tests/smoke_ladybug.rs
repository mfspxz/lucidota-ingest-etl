//! Build smoke test for the LadybugDB backend (E6 gate).
//!
//! This file only compiles with the `ladybug` feature. It proves, at
//! runtime, the three things the pin requires:
//!
//! 1. The linked `lbug` crate is exactly the pinned version
//!    (`=0.22.3`).
//! 2. The C++ core was built from the bundled sources, not downloaded
//!    as a prebuilt archive (`get_library_source() == "source"`).
//! 3. The engine actually works end-to-end through this crate's
//!    backend: DDL + COPY bulk load + Cypher traversal, with results
//!    matching the BFS oracle — including the two query shapes whose
//!    syntax was verified against the bundled grammar before the
//!    build (the `SHORTEST` recursive type and the recursive
//!    comprehension filter) and is confirmed empirically here.

#![cfg(feature = "ladybug")]

use etl_graph::fixture::{generate, BfsOracle, FIXTURE_SMALL};
use etl_graph::ladybug::{
    LadybugGraphStore, QUERIES, LADYBUG_BUFFER_POOL_BYTES, LADYBUG_MAX_THREADS, LADYBUG_PIN,
};
use etl_graph::model::{Edge, Entity, EntityState, GraphData};
use etl_graph::GraphStore;

#[test]
fn pin_and_source_build() {
    // The pin: the linked crate version is exactly the pinned one.
    assert_eq!(lbug::VERSION, LADYBUG_PIN);
    assert_eq!(LadybugGraphStore::linked_version(), LADYBUG_PIN);
    // The source build: "source" is reported only when the bundled
    // C++ sources were compiled; a downloaded prebuilt reports
    // release:... / run:... and a non-empty library dir.
    assert_eq!(lbug::get_library_source(), "source");
    assert_eq!(LadybugGraphStore::library_source(), "source");
    assert_eq!(lbug::get_library_dir(), None);
    // Storage-format version, recorded as provenance (R5 §1: formats
    // churn across minors — the eval report carries this number).
    println!(
        "lbug {} source-built, storage version {}",
        lbug::VERSION,
        lbug::get_storage_version()
    );
}

#[test]
fn no_install_statements() {
    // Tripwire: the backend must never issue INSTALL (which would
    // download an extension over the network on first use).
    for q in QUERIES {
        assert!(
            !q.to_lowercase().contains("install"),
            "LadybugDB backend query issues INSTALL: {q}"
        );
    }
}

#[test]
fn open_ddl_copy_query_roundtrip() {
    // Hand graph: a-b-c chain + a-d, one duplicate pair (a-b in a
    // second chunk — multi-edge), one edge with no state.
    let mk = |id: &str| Entity {
        entity_id: id.to_string(),
        entity_kind: "email".into(),
        value: id.to_string(),
        chunk_id: "c".into(),
        corpus: "t".into(),
    };
    let edge = |a: &str, b: &str, chunk: &str, s: Option<EntityState>| Edge {
        edge_id: format!("{a}-{b}-{chunk}"),
        a: a.to_string(),
        b: b.to_string(),
        chunk_id: chunk.to_string(),
        corpus: "t".into(),
        state: s,
    };
    let data = GraphData::new(
        ["a", "b", "c", "d"].iter().map(|s| mk(s)).collect(),
        vec![
            edge("a", "b", "c1", Some(EntityState::Proven)),
            edge("b", "c", "c1", Some(EntityState::Claimed)),
            edge("a", "d", "c1", Some(EntityState::Proven)),
            edge("a", "b", "c2", Some(EntityState::Proven)),
            edge("c", "d", "c1", None),
        ],
    );
    let oracle = BfsOracle::new(&data);
    let mut store = LadybugGraphStore::open_in_memory().unwrap();
    let stats = store.load(&data).unwrap();
    assert_eq!(stats.entities, 4);
    assert_eq!(stats.edges, 5);

    for k in [1, 2, 3, 5] {
        for proven in [false, true] {
            assert_eq!(
                store.neighborhood("a", k, proven).unwrap(),
                oracle.neighborhood("a", k, proven),
                "k={k} proven={proven}"
            );
        }
    }
    assert_eq!(
        store.shortest_path("a", "c", 12).unwrap(),
        oracle.shortest_path("a", "c", 12)
    );
    assert_eq!(
        store.shortest_path("a", "zzz", 12).unwrap(),
        oracle.shortest_path("a", "zzz", 12)
    );
    assert_eq!(
        store.neighborhood("zzz", 3, false).unwrap(),
        oracle.neighborhood("zzz", 3, false)
    );
}

#[test]
fn fixture_roundtrip_matches_oracle() {
    // The S fixture through the real backend, all depths × seeds ×
    // proven flags + shortest paths — the smoke test's traversal
    // proof at eval scale (the eval test repeats this at M/L).
    let fixture = generate(&FIXTURE_SMALL).unwrap();
    let oracle = BfsOracle::new(&fixture.data);
    let mut store = LadybugGraphStore::open_in_memory().unwrap();
    store.load(&fixture.data).unwrap();
    for &k in etl_graph::eval::EVAL_DEPTHS {
        for seed in &fixture.seeds {
            for proven in [false, true] {
                assert_eq!(
                    store.neighborhood(seed, k, proven).unwrap(),
                    oracle.neighborhood(seed, k, proven),
                    "k={k} seed={seed} proven={proven}"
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
            "shortest path {a} -> {b}"
        );
    }
}

#[test]
fn copy_null_state_observed() {
    // Documentary: what does COPY store for an empty state field —
    // NULL or the empty string? The store never reads state back, so
    // either is correct for the store; the observed behaviour is
    // recorded in EVAL.md. This test reads it through raw lbug calls.
    let dir = etl_graph::temp_dir("etl-graph-smoke-null").unwrap();
    let csv = dir.join("one.csv");
    std::fs::write(&csv, "a,b,e1,c1,t,\n").unwrap();
    let config = lbug::SystemConfig::default()
        .buffer_pool_size(LADYBUG_BUFFER_POOL_BYTES)
        .max_num_threads(LADYBUG_MAX_THREADS);
    let db = lbug::Database::in_memory(config).unwrap();
    let conn = lbug::Connection::new(&db).unwrap();
    conn.query(
        "CREATE NODE TABLE Entity(id STRING, kind STRING, value STRING, chunk_id STRING, corpus STRING, PRIMARY KEY(id))",
    )
    .unwrap();
    conn.query(
        "CREATE REL TABLE Cooccurs(FROM Entity TO Entity, edge_id STRING, chunk_id STRING, corpus STRING, state STRING)",
    )
    .unwrap();
    conn.query("CREATE (:Entity {id: 'a', kind: 'email', value: 'a', chunk_id: 'c', corpus: 't'})")
        .unwrap();
    conn.query("CREATE (:Entity {id: 'b', kind: 'email', value: 'b', chunk_id: 'c', corpus: 't'})")
        .unwrap();
    conn.query(&format!(
        "COPY Cooccurs FROM '{}'",
        csv.display().to_string().replace('\'', "''")
    ))
    .unwrap();
    let mut result = conn
        .query("MATCH ()-[r:Cooccurs]->() WHERE r.edge_id = 'e1' RETURN r.state")
        .unwrap();
    let rows: Vec<Vec<lbug::Value>> = result.by_ref().collect();
    assert_eq!(rows.len(), 1, "expected exactly one edge row");
    // Record the observed behaviour; do not assert a specific one —
    // the store treats NULL and "" identically (neither is 'proven').
    println!("COPY empty state field lands as: {:?}", rows[0][0]);
    let _ = std::fs::remove_dir_all(&dir);
}
