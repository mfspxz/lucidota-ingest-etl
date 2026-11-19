//! FFI boundary test (C9): no panics across the LadybugDB FFI.
//!
//! Every failure the C++ engine can report — bad Cypher, unknown
//! tables, bad paths, missing files — must surface as a Rust `Err`
//! through `lbug::Error` / [`GraphError::Ladybug`], never as a panic,
//! an unwind across the FFI boundary, or an abort. A panic in any of
//! these tests fails the test, which is the assertion: the test
//! passing means the error path returned normally.
//!
//! Note on the one unwrap this crate cannot remove: `lbug`'s own
//! `QueryResult` iterator unwraps the FFI value conversion
//! (`value.try_into().unwrap()` in the crate's `query_result.rs`).
//! This crate only ever projects scalar STRING / INT64 columns it
//! defined itself, so that conversion cannot fail on any query this
//! backend issues — and the queries below exercise the error paths
//! where a failure *can* occur. The upstream unwrap is out of scope
//! for E6 (fixing it means forking `lbug`); it is recorded here so a
//! future lane knows where the residual risk sits.

#![cfg(feature = "ladybug")]

use etl_graph::ladybug::{LadybugGraphStore, LADYBUG_BUFFER_POOL_BYTES, LADYBUG_MAX_THREADS};
use etl_graph::GraphStore;

fn test_config() -> lbug::SystemConfig {
    lbug::SystemConfig::default()
        .buffer_pool_size(LADYBUG_BUFFER_POOL_BYTES)
        .max_num_threads(LADYBUG_MAX_THREADS)
}

#[test]
fn bad_cypher_is_error_not_panic() {
    let db = lbug::Database::in_memory(test_config()).unwrap();
    let conn = lbug::Connection::new(&db).unwrap();
    assert!(conn.query("MATCH (").is_err());
    assert!(conn.prepare("MATCH (").is_err());
    assert!(conn.query("THIS IS NOT CYPHER AT ALL").is_err());
    assert!(conn.query("").is_err());
}

#[test]
fn unknown_table_is_error_not_panic() {
    let db = lbug::Database::in_memory(test_config()).unwrap();
    let conn = lbug::Connection::new(&db).unwrap();
    assert!(conn.query("MATCH (n:NoSuchTable) RETURN n").is_err());
    assert!(conn
        .query("CREATE (:NoSuchTable {id: 'x'})")
        .is_err());
}

#[test]
fn bad_database_path_is_error_not_panic() {
    // A database path where a regular file already sits: the engine
    // cannot create its directory there and must fail, not panic.
    let dir = etl_graph::temp_dir("etl-graph-ffi-path").unwrap();
    let blocker = dir.join("blocker");
    std::fs::write(&blocker, b"not a directory").unwrap();
    assert!(lbug::Database::new(&blocker, test_config()).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn copy_from_missing_file_is_error_not_panic() {
    let db = lbug::Database::in_memory(test_config()).unwrap();
    let conn = lbug::Connection::new(&db).unwrap();
    conn.query(
        "CREATE NODE TABLE Entity(id STRING, kind STRING, value STRING, chunk_id STRING, corpus STRING, PRIMARY KEY(id))",
    )
    .unwrap();
    assert!(conn
        .query("COPY Entity FROM '/definitely/not/here/missing.csv'")
        .is_err());
}

#[test]
fn invalid_hop_bounds_are_errors_not_panics() {
    let store = LadybugGraphStore::open_in_memory().unwrap();
    assert!(store.neighborhood("x", 0, false).is_err());
    assert!(store.neighborhood("x", 65, false).is_err());
    assert!(store.shortest_path("x", "y", 0).is_err());
    assert!(store.shortest_path("x", "y", 1000).is_err());
}

#[test]
fn empty_and_unknown_seeds_return_empty_not_panic() {
    use etl_graph::fixture::{generate, FIXTURE_SMALL};
    use etl_graph::model::GraphData;

    // Querying before any load is a clean error (the tables do not
    // exist yet — load() creates them), not a panic: fail-closed,
    // FFI boundary held.
    let store = LadybugGraphStore::open_in_memory().unwrap();
    assert!(store.neighborhood("", 3, false).is_err());
    assert!(store.neighborhood("no-such-entity", 3, false).is_err());
    assert!(store.shortest_path("", "y", 5).is_err());

    // An empty load succeeds (COPY of zero rows is skipped), and on
    // it empty/unknown seeds return empty results, not errors.
    let mut store = LadybugGraphStore::open_in_memory().unwrap();
    store.load(&GraphData::default()).unwrap();
    assert_eq!(
        store.neighborhood("", 3, false).unwrap().len(),
        0,
        "empty seed on an empty store"
    );
    assert_eq!(
        store.neighborhood("no-such-entity", 3, false).unwrap().len(),
        0,
        "unknown seed on an empty store"
    );
    assert_eq!(
        store.shortest_path("", "y", 5).unwrap(),
        None,
        "empty source"
    );
    // Self-distance is zero even for unknown nodes — agrees with the
    // CTE backend and the BFS oracle (a node is zero hops from
    // itself, whether or not it is in the graph).
    assert_eq!(
        store.shortest_path("a", "a", 5).unwrap(),
        Some(0),
        "self distance"
    );

    // Same expectations on a loaded store.
    let fixture = generate(&FIXTURE_SMALL).unwrap();
    let mut store = LadybugGraphStore::open_in_memory().unwrap();
    store.load(&fixture.data).unwrap();
    assert_eq!(
        store.neighborhood("", 3, false).unwrap().len(),
        0,
        "empty seed on a loaded store"
    );
    assert_eq!(
        store.neighborhood("no-such-entity", 3, false).unwrap().len(),
        0,
        "unknown seed on a loaded store"
    );
    assert_eq!(
        store.shortest_path("", "y", 5).unwrap(),
        None,
        "empty source on a loaded store"
    );
    assert_eq!(
        store.shortest_path("a", "b", 5).unwrap(),
        None,
        "unknown pair on a loaded store"
    );
}

#[test]
fn duplicate_primary_key_load_is_error_not_panic() {
    // Loading the same graph twice must fail (the store is
    // load-once by contract: the second load's DDL finds the tables
    // already there), not panic or corrupt.
    use etl_graph::fixture::{generate, FIXTURE_SMALL};
    let fixture = generate(&FIXTURE_SMALL).unwrap();
    let mut store = LadybugGraphStore::open_in_memory().unwrap();
    store.load(&fixture.data).unwrap();
    assert!(store.load(&fixture.data).is_err());
}
