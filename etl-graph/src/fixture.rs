//! Deterministic eval fixtures + the pure-Rust BFS oracle.
//!
//! The eval is measure-first, so the fixture must be *fixed*: the same
//! seed always builds the same graph, and every backend answers the
//! same queries over it. The generator uses a hand-rolled xorshift64
//! (ten lines, no `rand` dependency) seeded per spec.
//!
//! Fixture shape (mimics the Krampus network-mapping workload, not a
//! random graph's worst case):
//!
//! - `nodes` entities with realistic 64-hex ids (sha256 of a seed +
//!   index — the same length and distribution as real entity ids, so
//!   index behaviour is representative) and scanner-kind values.
//! - `edges` random co-occurrence pairs (deduped, no self-loops),
//!   average degree ~2·edges/nodes — drawn ONLY over the random
//!   mass (nodes `[0, n-3·chain_len)`), never over chain nodes.
//! - Three planted chains of `chain_len` nodes each, giving
//!   deterministic deep paths (chain head → tail is exactly
//!   `chain_len - 1` hops) — the deep-traversal probe. Each chain
//!   attaches to the random mass at exactly ONE end (the tail links
//!   to one random mass node); the head's only neighbour is the next
//!   chain node. Chain nodes carry NO random edges: if they did,
//!   random shortcuts would collapse every chain distance to 2–4
//!   hops (measured in the first rehearsal run) and the fixture
//!   would probe whole-graph BFS, not deep traversal. From a chain
//!   head, depths 1..8 return exactly the chain prefix — the narrow
//!   deep probe — while the hub seed probes the wide shallow mass.
//! - One hub node linked to `hub_degree` random nodes — the fan-out
//!   probe.
//! - Deterministic ternary state per edge (index mod 10: 0–5 proven,
//!   6–8 claimed, 9 unknown) for the state-filtered queries.
//!
//! [`BfsOracle`] is the ground truth: an in-memory BFS over the same
//! records. The differential test and the eval assert that *both*
//! backends agree with the oracle exactly — the oracle is the third
//! implementation, so a bug shared by one backend cannot hide behind
//! agreement with the other.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::io::{BufWriter, Write};
use std::path::Path;

use serde_json::Value;

use crate::error::GraphError;
use crate::load::{line_hash_for, record_id_for, sha256_hex};
use crate::model::{Edge, Entity, EntityState, GraphData};

/// The eight scanner kinds from the entity contract.
pub const SCANNER_KINDS: [&str; 8] = [
    "email", "url", "uuid", "ipv4", "date", "hexhash", "semver", "filepath",
];

/// Corpus label for every fixture record.
pub const FIXTURE_CORPUS: &str = "e6-fixture";

/// A tiny deterministic PRNG (xorshift64*). No `rand` dependency for
/// ten lines of code; the stream is fixed by the seed, which is the
/// property the eval needs.
#[derive(Clone, Debug)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        // Zero state is absorbing for xorshift; map it to a fixed
        // nonzero constant instead of producing a stream of zeros.
        XorShift64 {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Uniform in `[0, bound)`. Modulo bias is irrelevant for a
    /// fixture generator (the stream only needs to be deterministic).
    /// Total: `bound == 0` yields 0 instead of panicking on a
    /// division by zero (no `debug_assert!` — the production run
    /// path carries no panic sites, enforced by `etl-lint`).
    pub fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound.max(1) as u64) as usize
    }
}

/// The size/shape of one fixture graph.
#[derive(Clone, Debug)]
pub struct FixtureSpec {
    /// Short label used in the eval report (`"S"`, `"M"`, `"L"`).
    pub label: &'static str,
    /// Number of entities.
    pub nodes: usize,
    /// Number of random edges (chains + hub add more on top).
    pub edges: usize,
    /// Length of each planted chain (nodes per chain).
    pub chain_len: usize,
    /// Hub fan-out (edges from the hub node).
    pub hub_degree: usize,
    /// PRNG seed — the fixture is a pure function of the spec.
    pub seed: u64,
}

/// Small fixture: fast enough for every suite run.
pub const FIXTURE_SMALL: FixtureSpec = FixtureSpec {
    label: "S",
    nodes: 500,
    edges: 2_000,
    chain_len: 12,
    hub_degree: 25,
    seed: 0xE6_51,
};

/// Medium fixture: the default eval size.
pub const FIXTURE_MEDIUM: FixtureSpec = FixtureSpec {
    label: "M",
    nodes: 5_000,
    edges: 25_000,
    chain_len: 12,
    hub_degree: 250,
    seed: 0xE6_4D,
};

/// Large fixture: the deep-traversal stress size. Runs only when the
/// eval is asked for it (`ETL_GRAPH_EVAL_LARGE=1`) — the CTE side at
/// depth 8 over 250k edges is seconds per query.
pub const FIXTURE_LARGE: FixtureSpec = FixtureSpec {
    label: "L",
    nodes: 50_000,
    edges: 250_000,
    chain_len: 12,
    hub_degree: 2_500,
    seed: 0xE6_4C,
};

/// A generated fixture: the records, the planted structure, and the
/// query seeds.
#[derive(Clone, Debug)]
pub struct Fixture {
    pub spec_label: &'static str,
    pub data: GraphData,
    /// The three planted chains, in order (head first).
    pub chains: Vec<Vec<String>>,
    /// The hub node's entity_id.
    pub hub: String,
    /// Query seeds: chain heads + hub, in that order.
    pub seeds: Vec<String>,
}

impl Fixture {
    /// Shortest-path probe pairs: (chain head, chain tail) for each
    /// chain — distance exactly `chain_len - 1` (no shortcuts: chain
    /// nodes carry no random edges) — plus (hub, first chain tail),
    /// which crosses the mass into a chain.
    pub fn shortest_path_pairs(&self) -> Vec<(String, String)> {
        let mut pairs = Vec::with_capacity(self.chains.len() + 1);
        for chain in &self.chains {
            if let (Some(head), Some(tail)) = (chain.first(), chain.last()) {
                pairs.push((head.clone(), tail.clone()));
            }
        }
        if let Some(tail) = self.chains.first().and_then(|c| c.last()) {
            pairs.push((self.hub.clone(), tail.clone()));
        }
        pairs
    }
}

/// Deterministic state assignment for edge index `i`: 60% proven,
/// 30% claimed, 10% unknown.
pub fn state_for_edge_index(i: usize) -> EntityState {
    match i % 10 {
        0..=5 => EntityState::Proven,
        6..=8 => EntityState::Claimed,
        _ => EntityState::Unknown,
    }
}

/// Generate the fixture for a spec. Pure function of the spec: same
/// spec, same graph, every run, on every machine. An undersized spec
/// (no room for 3 chains + a hub) is a typed error, not a panic —
/// the production run path carries no panic sites (enforced by
/// `etl-lint`).
pub fn generate(spec: &FixtureSpec) -> Result<Fixture, GraphError> {
    if spec.nodes < 3 * spec.chain_len + 1 {
        return Err(GraphError::InvalidArg {
            detail: format!(
                "fixture spec '{}': {} nodes cannot hold 3 chains of {} + a hub (need >= {})",
                spec.label,
                spec.nodes,
                spec.chain_len,
                3 * spec.chain_len + 1
            ),
        });
    }
    let mut rng = XorShift64::new(spec.seed);

    // Entities. Ids are sha256 (realistic 64-hex); values are
    // plausible scanner outputs per kind; four entities share a chunk.
    let mut entities = Vec::with_capacity(spec.nodes);
    for i in 0..spec.nodes {
        let kind = SCANNER_KINDS[i % SCANNER_KINDS.len()];
        let entity_id = sha256_hex(format!("e6-fixture:{}:entity:{i}", spec.seed).as_bytes());
        let value = match kind {
            "email" => format!("user{i}@example.invalid"),
            "url" => format!("https://example.invalid/p/{i}"),
            "uuid" => {
                let h = sha256_hex(format!("e6-fixture:{}:uuid:{i}", spec.seed).as_bytes());
                format!(
                    "{}-{}-{}-{}-{}",
                    &h[0..8],
                    &h[8..12],
                    &h[12..16],
                    &h[16..20],
                    &h[20..32]
                )
            }
            "ipv4" => format!("10.{}.{}.{}", (i >> 16) & 0xff, (i >> 8) & 0xff, i & 0xff),
            "date" => format!("2026-01-{:02}", (i % 28) + 1),
            "hexhash" => sha256_hex(format!("e6-fixture:{}:hash:{i}", spec.seed).as_bytes()),
            "semver" => format!("1.{}.{}", i % 10, i % 100),
            _ => format!("/corpus/doc/{i}.txt"),
        };
        let chunk_id = sha256_hex(
            format!("e6-fixture:{}:chunk:{}", spec.seed, i / 4).as_bytes(),
        );
        entities.push(Entity {
            entity_id,
            entity_kind: kind.to_string(),
            value,
            chunk_id,
            corpus: FIXTURE_CORPUS.to_string(),
        });
    }

    // Edges, deduped by unordered index pair. Chains use the last
    // 3*chain_len nodes; the hub is node 0.
    let mut seen: HashSet<(usize, usize)> = HashSet::new();
    let mut edges: Vec<Edge> = Vec::with_capacity(spec.edges + 3 * spec.chain_len);
    // No `mut`: the closure captures nothing, so it is Fn, not FnMut.
    let push_edge = |edges: &mut Vec<Edge>,
                         seen: &mut HashSet<(usize, usize)>,
                         entities: &[Entity],
                         x: usize,
                         y: usize| {
        if x == y {
            return;
        }
        let (lo, hi) = if x < y { (x, y) } else { (y, x) };
        if !seen.insert((lo, hi)) {
            return;
        }
        let (a, b) = {
            let (ea, eb) = (&entities[lo], &entities[hi]);
            if ea.entity_id <= eb.entity_id {
                (ea.entity_id.clone(), eb.entity_id.clone())
            } else {
                (eb.entity_id.clone(), ea.entity_id.clone())
            }
        };
        let chunk_id = entities[lo].chunk_id.clone();
        let edge_id = sha256_hex(
            format!("edge\x00{a}\x00{b}\x00{chunk_id}").as_bytes(),
        );
        let idx = edges.len();
        edges.push(
            Edge {
                edge_id,
                a,
                b,
                chunk_id,
                corpus: FIXTURE_CORPUS.to_string(),
                state: None,
            }
            .with_state(state_for_edge_index(idx)),
        );
    };

    // The random mass is nodes [0, chain_base); the chains occupy
    // [chain_base, n). Random edges and hub edges stay inside the
    // mass so the chains keep their exact 11-hop head→tail distance
    // (see the module docs).
    let chain_base = spec.nodes - 3 * spec.chain_len;
    // Random co-occurrence edges (mass only).
    while edges.len() < spec.edges {
        let x = rng.next_usize(chain_base);
        let y = rng.next_usize(chain_base);
        push_edge(&mut edges, &mut seen, &entities, x, y);
    }
    // Planted chains: nodes [chain_base, n) in three runs of
    // chain_len. Each chain's tail attaches to one random mass node;
    // the head has no mass edge.
    let mut chains: Vec<Vec<String>> = Vec::with_capacity(3);
    for c in 0..3 {
        let start = chain_base + c * spec.chain_len;
        let mut chain = Vec::with_capacity(spec.chain_len);
        for j in 0..spec.chain_len {
            chain.push(entities[start + j].entity_id.clone());
            if j > 0 {
                push_edge(
                    &mut edges,
                    &mut seen,
                    &entities,
                    start + j - 1,
                    start + j,
                );
            }
        }
        let tail = start + spec.chain_len - 1;
        let anchor = rng.next_usize(chain_base);
        push_edge(&mut edges, &mut seen, &entities, tail, anchor);
        chains.push(chain);
    }
    // Hub: node 0 to hub_degree distinct random mass nodes.
    for _ in 0..spec.hub_degree {
        let y = 1 + rng.next_usize(chain_base - 1);
        push_edge(&mut edges, &mut seen, &entities, 0, y);
    }

    let hub = entities[0].entity_id.clone();
    let mut seeds: Vec<String> = chains
        .iter()
        .filter_map(|c| c.first().cloned())
        .collect();
    seeds.push(hub.clone());
    Ok(Fixture {
        spec_label: spec.label,
        data: GraphData::new(entities, edges),
        chains,
        hub,
        seeds,
    })
}

/// The ground truth: in-memory BFS over the fixture records.
///
/// Semantics (shared by all three implementations — oracle, CTE,
/// LadybugDB — so the differential comparison is exact):
///
/// - `neighborhood(seed, k)`: nodes *other than the seed* reachable
///   within 1..=k hops. A cycle back to the seed does not re-add it.
/// - `shortest_path(a, b)`: fewest hops from `a` to `b`, or `None`
///   when unreachable within `max_hops`.
/// - `proven_only`: only edges with state `Some(Proven)` are
///   traversed. Edges with state `None` (contract-loaded, state not
///   established) are NOT traversed — unknown is not proven.
#[derive(Clone, Debug)]
pub struct BfsOracle {
    adj: HashMap<String, Vec<(String, Option<EntityState>)>>,
}

impl BfsOracle {
    pub fn new(data: &GraphData) -> Self {
        let mut adj: HashMap<String, Vec<(String, Option<EntityState>)>> =
            HashMap::with_capacity(data.entities.len());
        for e in &data.entities {
            adj.entry(e.entity_id.clone()).or_default();
        }
        for edge in &data.edges {
            adj.entry(edge.a.clone())
                .or_default()
                .push((edge.b.clone(), edge.state));
            adj.entry(edge.b.clone())
                .or_default()
                .push((edge.a.clone(), edge.state));
        }
        BfsOracle { adj }
    }

    pub fn neighborhood(
        &self,
        seed: &str,
        max_hops: u32,
        proven_only: bool,
    ) -> BTreeSet<String> {
        let mut seen: BTreeSet<String> = BTreeSet::new();
        if !self.adj.contains_key(seed) || max_hops == 0 {
            return seen;
        }
        let mut queue: VecDeque<(String, u32)> = VecDeque::new();
        let mut visited: HashSet<String> = HashSet::new();
        visited.insert(seed.to_string());
        queue.push_back((seed.to_string(), 0));
        while let Some((node, depth)) = queue.pop_front() {
            if depth >= max_hops {
                continue;
            }
            if let Some(neighbours) = self.adj.get(&node) {
                for (next, state) in neighbours {
                    if proven_only && *state != Some(EntityState::Proven) {
                        continue;
                    }
                    if visited.insert(next.clone()) {
                        seen.insert(next.clone());
                        queue.push_back((next.clone(), depth + 1));
                    }
                }
            }
        }
        seen
    }

    pub fn shortest_path(&self, a: &str, b: &str, max_hops: u32) -> Option<u64> {
        if a == b {
            return Some(0);
        }
        if !self.adj.contains_key(a) || !self.adj.contains_key(b) {
            return None;
        }
        let mut queue: VecDeque<(String, u64)> = VecDeque::new();
        let mut visited: HashSet<String> = HashSet::new();
        visited.insert(a.to_string());
        queue.push_back((a.to_string(), 0));
        while let Some((node, depth)) = queue.pop_front() {
            if depth >= max_hops as u64 {
                continue;
            }
            if let Some(neighbours) = self.adj.get(&node) {
                for (next, _) in neighbours {
                    if next == b {
                        return Some(depth + 1);
                    }
                    if visited.insert(next.clone()) {
                        queue.push_back((next.clone(), depth + 1));
                    }
                }
            }
        }
        None
    }
}

/// Write a fixture as chained JSONL files (`entities.jsonl`,
/// `edges.jsonl`) in `dir`, mirroring LoadStage's
/// `write_chained_jsonl` exactly: same envelope, same chain hash, same
/// record-id hash — so the files are valid pipeline outputs and the
/// loader verifies them the same way it verifies real runs.
///
/// This is a *test-fixture* writer. Production files are written by
/// LoadStage, never by this crate.
///
/// Note: edge state is NOT written — the edge contract has no state
/// field. The eval carries state alongside the loaded graph (see
/// [`crate::eval`]), never inside the JSONL.
pub fn write_fixture_jsonl(dir: &Path, fixture: &Fixture) -> Result<(std::path::PathBuf, std::path::PathBuf), GraphError> {
    let entities_path = dir.join("entities.jsonl");
    let edges_path = dir.join("edges.jsonl");
    let entity_items: Vec<(String, Value)> = fixture
        .data
        .entities
        .iter()
        .map(|e| {
            let p = e.to_payload();
            (record_id_for(&p), p)
        })
        .collect();
    let edge_items: Vec<(String, Value)> = fixture
        .data
        .edges
        .iter()
        .map(|e| {
            let p = e.to_payload();
            (record_id_for(&p), p)
        })
        .collect();
    write_chained_jsonl(&entities_path, &entity_items)?;
    write_chained_jsonl(&edges_path, &edge_items)?;
    Ok((entities_path, edges_path))
}

/// Mirror of LoadStage's `write_chained_jsonl` (same envelope, same
/// hashes, same contract gate before each line is written). Fixture
/// use only.
pub fn write_chained_jsonl(
    path: &Path,
    items: &[(String, Value)],
) -> Result<usize, GraphError> {
    let line_contract = etl_schema::chained_line_contract().map_err(|e| GraphError::Contract {
        path: path.display().to_string(),
        line: 0,
        contract: "chained-line".to_string(),
        version: "?".to_string(),
        detail: format!("cannot load the chained-line contract itself: {e}"),
    })?;
    let f = std::fs::File::create(path).map_err(|source| GraphError::Write {
        path: path.display().to_string(),
        source,
    })?;
    let mut out = BufWriter::with_capacity(1 << 20, f);
    let mut prev = "GENESIS".to_string();
    for (i, (rid, payload)) in items.iter().enumerate() {
        let line_hash = line_hash_for(&prev, payload);
        let line = serde_json::json!({
            "seq": i, "prev_hash": prev, "record_id": rid,
            "payload": payload, "line_hash": line_hash,
        });
        if let Err(v) = line_contract.validate(&line) {
            return Err(GraphError::Contract {
                path: path.display().to_string(),
                line: i,
                contract: line_contract.name.clone(),
                version: line_contract.version.clone(),
                detail: v.to_string(),
            });
        }
        let bytes = serde_json::to_string(&line).unwrap_or_default();
        out.write_all(bytes.as_bytes())
            .and_then(|_| out.write_all(b"\n"))
            .map_err(|source| GraphError::Write {
                path: path.display().to_string(),
                source,
            })?;
        prev = line_hash;
    }
    out.flush().map_err(|source| GraphError::Write {
        path: path.display().to_string(),
        source,
    })?;
    Ok(items.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undersized_spec_is_a_typed_error_not_a_panic() {
        let tiny = FixtureSpec {
            label: "tiny",
            nodes: 10,
            edges: 5,
            chain_len: 12,
            hub_degree: 1,
            seed: 1,
        };
        let err = generate(&tiny).unwrap_err();
        assert!(matches!(err, crate::error::GraphError::InvalidArg { .. }));
    }

    #[test]
    fn generator_is_deterministic() {
        let a = generate(&FIXTURE_SMALL).unwrap();
        let b = generate(&FIXTURE_SMALL).unwrap();
        assert_eq!(a.data.entities.len(), b.data.entities.len());
        assert_eq!(a.data.edges.len(), b.data.edges.len());
        assert_eq!(a.data.entities, b.data.entities);
        assert_eq!(a.data.edges, b.data.edges);
        assert_eq!(a.seeds, b.seeds);
    }

    #[test]
    fn different_seeds_give_different_graphs() {
        let mut other = FIXTURE_SMALL.clone();
        other.seed += 1;
        let a = generate(&FIXTURE_SMALL).unwrap();
        let b = generate(&other).unwrap();
        assert_ne!(a.data.entities, b.data.entities);
    }

    #[test]
    fn planted_chains_have_the_right_length() {
        let f = generate(&FIXTURE_SMALL).unwrap();
        assert_eq!(f.chains.len(), 3);
        for chain in &f.chains {
            assert_eq!(chain.len(), FIXTURE_SMALL.chain_len);
        }
        // Chain head -> tail is EXACTLY chain_len - 1 hops: chain
        // nodes carry no random edges, so no shortcut exists (the
        // first fixture draft allowed random edges on chain nodes
        // and measured distances of 2-4 — the chains probed nothing).
        let oracle = BfsOracle::new(&f.data);
        for chain in &f.chains {
            let d = oracle
                .shortest_path(&chain[0], chain.last().unwrap(), 64)
                .expect("chain endpoints are connected");
            assert_eq!(d, (FIXTURE_SMALL.chain_len - 1) as u64);
            // And the head's k-hop neighbourhood (k < chain_len) is
            // exactly the chain prefix: no mass node is reachable
            // before the tail attachment at depth chain_len - 1.
            for k in 1..FIXTURE_SMALL.chain_len as u32 {
                let nb = oracle.neighborhood(&chain[0], k, false);
                assert_eq!(nb.len(), k as usize, "chain head k={k}");
            }
        }
    }

    #[test]
    fn oracle_neighborhood_matches_hand_computed() {
        // a-b-c chain + a-d; all edges proven.
        let mk = |id: &str| Entity {
            entity_id: id.to_string(),
            entity_kind: "email".into(),
            value: id.to_string(),
            chunk_id: "c".into(),
            corpus: "t".into(),
        };
        let edge = |a: &str, b: &str| {
            Edge {
                edge_id: format!("{a}-{b}"),
                a: a.to_string(),
                b: b.to_string(),
                chunk_id: "c".into(),
                corpus: "t".into(),
                state: None,
            }
            .with_state(EntityState::Proven)
        };
        let data = GraphData::new(
            ["a", "b", "c", "d"].iter().map(|s| mk(s)).collect(),
            vec![edge("a", "b"), edge("b", "c"), edge("a", "d")],
        );
        let oracle = BfsOracle::new(&data);
        let n1: BTreeSet<String> = ["b", "d"].iter().map(|s| s.to_string()).collect();
        assert_eq!(oracle.neighborhood("a", 1, false), n1);
        let n2: BTreeSet<String> = ["b", "c", "d"].iter().map(|s| s.to_string()).collect();
        assert_eq!(oracle.neighborhood("a", 2, false), n2);
        // The seed itself never re-enters, even with a cycle back.
        assert!(!oracle.neighborhood("a", 2, false).contains("a"));
        assert_eq!(oracle.shortest_path("a", "c", 10), Some(2));
        assert_eq!(oracle.shortest_path("a", "a", 10), Some(0));
        assert_eq!(oracle.shortest_path("a", "zzz", 10), None);
        assert_eq!(oracle.neighborhood("zzz", 3, false).len(), 0);
    }

    #[test]
    fn oracle_proven_only_filters_claimed_edges() {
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
        // a -proven- b -claimed- c: c is reachable unfiltered, not proven-only.
        let data = GraphData::new(
            ["a", "b", "c"].iter().map(|s| mk(s)).collect(),
            vec![
                edge("a", "b", EntityState::Proven),
                edge("b", "c", EntityState::Claimed),
            ],
        );
        let oracle = BfsOracle::new(&data);
        assert_eq!(oracle.neighborhood("a", 2, false).len(), 2);
        assert_eq!(oracle.neighborhood("a", 2, true).len(), 1);
        assert!(oracle.neighborhood("a", 2, true).contains("b"));
    }
}
