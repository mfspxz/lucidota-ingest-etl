//! SQLite recursive-CTE backend: the default graph store and the
//! eval's control arm.
//!
//! Schema: `entity` and `edge` tables mirror the contracts, plus a
//! materialised undirected adjacency table `adj(src, dst, state)` —
//! two rows per edge, indexed on `(src, state)`. Materialising the
//! adjacency is the honest "how a competent DBA would do it" shape:
//! the recursive CTE then joins on an indexed column instead of
//! re-deriving both directions per step.
//!
//! Traversal is a depth-bounded recursive CTE with `UNION` (not
//! `UNION ALL`): `UNION` dedupes `(node, depth)` pairs per step, so
//! the CTE enumerates *node-depth pairs*, not paths — the difference
//! between a worklist algorithm and a combinatorial explosion on a
//! cyclic graph. That is the strongest fair form of the SQLite side:
//! the eval measures a competent CTE implementation, not a strawman.
//! (`UNION ALL` + `DISTINCT` at the end would be correct for the
//! neighbourhood *set* but would enumerate every path up to the depth
//! bound — exponentially more rows on a graph with cycles.)
//!
//! State filtering composes in the recursive term
//! (`AND adj.state = 'proven'`): edges with `state IS NULL`
//! (contract-loaded, state not established) are never traversed by a
//! proven-only query — unknown is not proven.

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

use rusqlite::{params, Connection};

use crate::error::GraphError;
use crate::model::GraphData;
use crate::{GraphStore, LoadStats};

/// DDL for the CTE backend. `adj` is the materialised undirected
/// adjacency; the composite index serves both the unfiltered join
/// (`src` prefix) and the proven-only join (`src, state`).
const SCHEMA: &str = "
CREATE TABLE entity(
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    value TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    corpus TEXT NOT NULL
);
CREATE TABLE edge(
    edge_id TEXT PRIMARY KEY,
    a TEXT NOT NULL,
    b TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    corpus TEXT NOT NULL,
    state TEXT
);
CREATE TABLE adj(src TEXT NOT NULL, dst TEXT NOT NULL, state TEXT);
CREATE INDEX adj_src_state ON adj(src, state);
";

/// k-hop neighbourhood, depth-bounded, `UNION`-deduped. `?1` is the
/// seed id, `?2` the max depth. The seed itself is excluded
/// (`node <> ?1`): a cycle back to the seed does not re-add it.
/// The `{STATE_FILTER}` slot takes either the empty string or
/// `AND adj.state = 'proven'`.
const NEIGHBORHOOD_CTE: &str = "
WITH RECURSIVE hop(node, depth) AS (
    SELECT ?1, 0
    UNION
    SELECT adj.dst, hop.depth + 1
    FROM hop JOIN adj ON adj.src = hop.node
    WHERE hop.depth < ?2 {STATE_FILTER}
)
SELECT DISTINCT node FROM hop WHERE depth > 0 AND node <> ?1
";

/// Shortest path as the minimum depth at which the target appears.
/// `?1` is the source id, `?2` the target id, `?3` the max depth.
/// Returns one row with NULL when the target is unreachable within
/// the bound (or unknown). `UNION` deduping keeps this correct: each
/// (node, depth) pair is produced once, so MIN(depth) is the true
/// shortest distance as long as the bound covers it.
const SHORTEST_PATH_CTE: &str = "
WITH RECURSIVE hop(node, depth) AS (
    SELECT ?1, 0
    UNION
    SELECT adj.dst, hop.depth + 1
    FROM hop JOIN adj ON adj.src = hop.node
    WHERE hop.depth < ?3 {STATE_FILTER}
)
SELECT MIN(depth) FROM hop WHERE node = ?2
";

/// The SQLite CTE graph store. In-memory by default
/// ([`CteGraphStore::open_in_memory`]); file-backed via
/// [`CteGraphStore::open`]. Single connection, single-threaded — the
/// same shape as the LadybugDB backend's single-threaded eval config.
pub struct CteGraphStore {
    conn: Connection,
}

impl CteGraphStore {
    /// Open an in-memory store. Used by the eval and the tests; the
    /// working DB is never touched (tests use temp DBs only).
    pub fn open_in_memory() -> Result<Self, GraphError> {
        let conn = Connection::open_in_memory()?;
        let mut store = CteGraphStore { conn };
        store.create_schema()?;
        Ok(store)
    }

    /// Open a file-backed store at `path` (created if missing).
    pub fn open(path: &Path) -> Result<Self, GraphError> {
        let conn = Connection::open(path)?;
        let mut store = CteGraphStore { conn };
        store.create_schema()?;
        Ok(store)
    }

    fn create_schema(&mut self) -> Result<(), GraphError> {
        self.conn.execute_batch(SCHEMA)?;
        Ok(())
    }

    fn neighborhood_sql(proven_only: bool) -> String {
        let filter = if proven_only {
            "AND adj.state = 'proven'"
        } else {
            ""
        };
        NEIGHBORHOOD_CTE.replace("{STATE_FILTER}", filter)
    }

    fn shortest_path_sql(proven_only: bool) -> String {
        let filter = if proven_only {
            "AND adj.state = 'proven'"
        } else {
            ""
        };
        SHORTEST_PATH_CTE.replace("{STATE_FILTER}", filter)
    }
}

impl GraphStore for CteGraphStore {
    fn backend_name(&self) -> &'static str {
        "sqlite-cte"
    }

    fn load(&mut self, data: &GraphData) -> Result<LoadStats, GraphError> {
        let start = Instant::now();
        let tx = self.conn.transaction()?;
        {
            let mut ins_entity = tx.prepare(
                "INSERT INTO entity(id, kind, value, chunk_id, corpus) VALUES (?1, ?2, ?3, ?4, ?5)",
            )?;
            for e in &data.entities {
                ins_entity.execute(params![
                    e.entity_id,
                    e.entity_kind,
                    e.value,
                    e.chunk_id,
                    e.corpus
                ])?;
            }
            let mut ins_edge = tx.prepare(
                "INSERT INTO edge(edge_id, a, b, chunk_id, corpus, state) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )?;
            let mut ins_adj =
                tx.prepare("INSERT INTO adj(src, dst, state) VALUES (?1, ?2, ?3)")?;
            for e in &data.edges {
                let state = e.state.map(|s| s.as_str());
                ins_edge.execute(params![
                    e.edge_id,
                    e.a,
                    e.b,
                    e.chunk_id,
                    e.corpus,
                    state
                ])?;
                // Undirected: both directions in the adjacency table.
                ins_adj.execute(params![e.a, e.b, state])?;
                ins_adj.execute(params![e.b, e.a, state])?;
            }
        }
        tx.commit()?;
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
        crate::validate_hops(max_hops)?;
        let sql = Self::neighborhood_sql(proven_only);
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(params![seed, max_hops], |row| {
            row.get::<_, String>(0)
        })?;
        let mut out = BTreeSet::new();
        for row in rows {
            out.insert(row?);
        }
        Ok(out)
    }

    fn shortest_path(
        &self,
        a: &str,
        b: &str,
        max_hops: u32,
    ) -> Result<Option<u64>, GraphError> {
        crate::validate_hops(max_hops)?;
        let sql = Self::shortest_path_sql(false);
        let mut stmt = self.conn.prepare(&sql)?;
        let depth: Option<i64> = stmt.query_row(params![a, b, max_hops], |row| {
            row.get::<_, Option<i64>>(0)
        })?;
        Ok(depth.map(|d| d as u64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::BfsOracle;
    use crate::model::{Edge, Entity, EntityState};

    fn hand_graph() -> GraphData {
        let mk = |id: &str| Entity {
            entity_id: id.to_string(),
            entity_kind: "email".into(),
            value: id.to_string(),
            chunk_id: "c".into(),
            corpus: "t".into(),
        };
        let edge = |a: &str, b: &str, s: EntityState| {
            Edge {
                edge_id: format!("{a}-{b}"),
                a: a.to_string(),
                b: b.to_string(),
                chunk_id: "c".into(),
                corpus: "t".into(),
                state: None,
            }
            .with_state(s)
        };
        GraphData::new(
            ["a", "b", "c", "d"].iter().map(|s| mk(s)).collect(),
            vec![
                edge("a", "b", EntityState::Proven),
                edge("b", "c", EntityState::Claimed),
                edge("a", "d", EntityState::Proven),
            ],
        )
    }

    #[test]
    fn cte_matches_oracle_on_hand_graph() {
        let data = hand_graph();
        let oracle = BfsOracle::new(&data);
        let mut store = CteGraphStore::open_in_memory().unwrap();
        store.load(&data).unwrap();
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
            store.shortest_path("a", "c", 10).unwrap(),
            oracle.shortest_path("a", "c", 10)
        );
        assert_eq!(
            store.shortest_path("a", "zzz", 10).unwrap(),
            oracle.shortest_path("a", "zzz", 10)
        );
        assert_eq!(
            store.neighborhood("zzz", 3, false).unwrap(),
            oracle.neighborhood("zzz", 3, false)
        );
    }
}
