//! Asset model + declarative automation (CHIMNEY 10/10 lane E10 —
//! the Dagster steal, R4 §1 steal #14).
//!
//! Dagster's inversion: declare the datasets that should exist, and
//! derive execution order from the dependency graph — downstream
//! assets materialize because an upstream asset has a *new
//! materialization*, not because a job finished or the clock said
//! so. This crate is that model, local-first and deterministic:
//!
//! * [`Asset`] — one declared dataset: a name, its upstream deps, an
//!   optional etl-sources manifest ref (the source that feeds it),
//!   an optional contract ref (the etl-schema contract governing
//!   its records, via E7's [`etl_sources::ContractRef`] — no third
//!   contract-ref type), and an [`AutomationCondition`].
//! * [`AssetGraph`] — the validated graph: names are source-shaped
//!   ([`etl_sources::is_valid_name`]), duplicates and unknown deps
//!   are typed errors, and [`AssetGraph::topo_order`] derives the
//!   execution order (Kahn's algorithm over a lexicographically
//!   ordered ready set, so the order is deterministic). A dependency
//!   cycle is [`AssetError::Cycle`] naming the cycle path — never
//!   an infinite loop, never a silent partial order.
//! * Freshness / change detection is content-hash based, reusing
//!   D4's watermark thinking exactly: a dataset materializes when
//!   an upstream changed. The hash scheme is D4's, not a second
//!   one — sha256 hex for content ([`content_hash`]), and
//!   [`content_set_hash`] is the D4 construction verbatim (sha256
//!   over sorted values, NUL-separated). [`AssetState`] is the
//!   last-materialized hash per asset (the watermark, in memory);
//!   [`AssetGraph::plan`] compares current hashes against it in
//!   topo order and decides materialize vs skip per asset, with
//!   staleness propagating downstream (an upstream that
//!   materializes in this plan makes its downstreams materialize
//!   too — Dagster's `eager`).
//!
//! Deliberately NOT here (see the lane report): no cron condition
//! (the no-timers doctrine — a cron-with-deps-ready condition needs
//! a scheduler daemon, which is future work; the conditions are
//! [`AutomationCondition::Eager`] and
//! [`AutomationCondition::OnMissing`] only), no state persistence
//! ([`AssetState`] is in-memory; sealing it to the destination DB
//! is D4-shaped future work — the seal-after-success rule applies
//! when it lands: record only after materialization succeeds), and
//! no executor (this crate plans; running a plan through the
//! driver is a later lane).

use etl_sources::ContractRef;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::PathBuf;

// ---------------------------------------------------------------------------
// Hashes — D4's scheme, reused (etl-load-embeddings state.rs)
// ---------------------------------------------------------------------------

/// sha256 hex (lowercase) of bytes. The programme's one content-hash
/// scheme: D4 watermarks store file sha256 in this form, and
/// etl-sources item hashes are the same encoding.
pub fn content_hash(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Order-independent set hash: sha256 over the sorted values, each
/// NUL-separated (the separator keeps `["ab", "c"]` distinct from
/// `["a", "bc"]`). The empty set hashes the empty input.
///
/// This is the D4 construction (`content_set_hash` in
/// etl-load-embeddings `state.rs`), reused verbatim — one hash
/// scheme across the programme, not a second. It lives here rather
/// than being imported because etl-assets must not depend on the
/// loader (which transitively pulls DuckDB).
pub fn content_set_hash(sha256s: &[String]) -> String {
    let mut sorted: Vec<&String> = sha256s.iter().collect();
    sorted.sort();
    let mut hasher = Sha256::new();
    for s in sorted {
        hasher.update(s.as_bytes());
        hasher.update([0u8]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// The current content hash of a derived asset, from its upstream
/// assets' current hashes: the D4 set hash over sorted
/// `name\0hash` pairs. Name-bound, so two upstreams swapping
/// contents still changes the hash (a bare set hash over hashes
/// alone would miss the swap); order-independent, so declaration
/// order never affects the value.
pub fn combined_hash(named_hashes: &[(&str, &str)]) -> String {
    let pairs: Vec<String> = named_hashes
        .iter()
        .map(|(name, hash)| format!("{name}\0{hash}"))
        .collect();
    content_set_hash(&pairs)
}

// ---------------------------------------------------------------------------
// Errors (B3: every variant carries a suggestion + a Fix line)
// ---------------------------------------------------------------------------

/// A typed asset-graph failure. Every variant's Display carries a
/// `Fix:` line, and [`AssetError::suggestion`] returns the same fix
/// text (the B3 pattern).
#[derive(Debug, thiserror::Error)]
pub enum AssetError {
    #[error("asset dependency cycle: {path} Fix: break the cycle by removing one upstream edge on the named path, then re-plan")]
    Cycle {
        /// The cycle path, start repeated at the end (`a -> b -> a`).
        path: String,
    },
    #[error("asset \"{asset}\" depends on unknown asset \"{dep}\" Fix: declare the missing upstream asset, or remove it from the asset's upstream list")]
    UnknownDependency { asset: String, dep: String },
    #[error("duplicate asset name \"{name}\" Fix: rename one of the assets so every asset name is unique")]
    DuplicateAsset { name: String },
    #[error("invalid asset name \"{name}\" Fix: use a source-shaped name ([A-Za-z0-9][A-Za-z0-9_-]*, max 64 chars), the same shape as source and dataset names")]
    InvalidName { name: String },
    #[error("no current content hash observed for source asset \"{asset}\" Fix: observe the source (fetch its manifest and hash its content) and pass its current hash to plan")]
    MissingObservation { asset: String },
}

impl AssetError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the text matches the `Fix:` line in its Display.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            AssetError::Cycle { .. } => {
                "break the cycle by removing one upstream edge on the named path, then re-plan"
            }
            AssetError::UnknownDependency { .. } => {
                "declare the missing upstream asset, or remove it from the asset's upstream list"
            }
            AssetError::DuplicateAsset { .. } => {
                "rename one of the assets so every asset name is unique"
            }
            AssetError::InvalidName { .. } => {
                "use a source-shaped name ([A-Za-z0-9][A-Za-z0-9_-]*, max 64 chars), the same shape as source and dataset names"
            }
            AssetError::MissingObservation { .. } => {
                "observe the source (fetch its manifest and hash its content) and pass its current hash to plan"
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Declarations
// ---------------------------------------------------------------------------

/// When an asset materializes (Dagster's declarative automation,
/// minus cron — see the module docs).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutomationCondition {
    /// Materialize when the asset is missing, its content changed,
    /// or any upstream materializes in this plan (Dagster `eager`).
    /// The default: freshness propagates downstream.
    #[default]
    Eager,
    /// Materialize only when the asset has never been materialized
    /// (Dagster `on_missing`). Upstream changes do NOT re-trigger
    /// it — the asset is declared stale-tolerant.
    OnMissing,
}

/// One declared dataset: a name, its upstream deps, the source
/// manifest that feeds it (if any), the contract governing its
/// records (if any), and its automation condition.
///
/// Strict parsing (C6): `deny_unknown_fields`, so a typo in a
/// declaration file is an error, never a silent ignore.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Asset {
    /// Dataset name: source-shaped
    /// (`[A-Za-z0-9][A-Za-z0-9_-]*`, max 64 chars).
    pub name: String,
    /// Upstream asset names this dataset derives from. Empty for a
    /// source asset (fed by its manifest, not by another asset).
    #[serde(default)]
    pub upstream: Vec<String>,
    /// The etl-sources manifest feeding this asset, when it is a
    /// source asset. A path, resolved by the caller against the
    /// declaration file (same convention as `[sources]` manifests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_manifest: Option<PathBuf>,
    /// The contract governing this dataset's records, by
    /// name+version (E7's ref type — no third contract-ref type).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contract: Option<ContractRef>,
    /// When this asset materializes. Default [`AutomationCondition::Eager`].
    #[serde(default)]
    pub automation: AutomationCondition,
}

impl Asset {
    /// A source asset: no upstream, fed by a manifest.
    pub fn source(name: &str, source_manifest: PathBuf) -> Self {
        Asset {
            name: name.to_string(),
            upstream: Vec::new(),
            source_manifest: Some(source_manifest),
            contract: None,
            automation: AutomationCondition::Eager,
        }
    }

    /// A derived asset: no manifest, built from its upstream assets.
    pub fn derived(name: &str, upstream: Vec<String>) -> Self {
        Asset {
            name: name.to_string(),
            upstream,
            source_manifest: None,
            contract: None,
            automation: AutomationCondition::Eager,
        }
    }
}

// ---------------------------------------------------------------------------
// State (the watermark, in memory)
// ---------------------------------------------------------------------------

/// Last-materialized content hash per asset — the D4 watermark, in
/// memory. The skip rule is D4's: an asset is unchanged iff its
/// current content hash equals the stored one. A first plan (no
/// stored hash) materializes everything.
///
/// Seal-after-success (D4 / Meltano rule): callers record a hash
/// only AFTER the materialization succeeds — [`record_plan`] is the
/// helper, called on the decisions that actually materialized. A
/// failed materialization records nothing, so the next plan retries
/// it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetState {
    hashes: HashMap<String, String>,
}

impl AssetState {
    /// An empty state: nothing has ever materialized.
    pub fn new() -> Self {
        AssetState::default()
    }

    /// Record a successful materialization: `name` now holds
    /// `content_hash`.
    pub fn record(&mut self, name: &str, content_hash: &str) {
        self.hashes
            .insert(name.to_string(), content_hash.to_string());
    }

    /// The last-materialized hash for `name`, if it ever materialized.
    pub fn hash_of(&self, name: &str) -> Option<&str> {
        self.hashes.get(name).map(|s| s.as_str())
    }

    /// Number of recorded assets.
    pub fn len(&self) -> usize {
        self.hashes.len()
    }

    /// True iff no asset has ever materialized.
    pub fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }
}

// ---------------------------------------------------------------------------
// The graph
// ---------------------------------------------------------------------------

/// A validated asset graph: the declarations plus the derived
/// execution order and the freshness plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetGraph {
    assets: Vec<Asset>,
}

impl AssetGraph {
    /// Build and validate a graph: names source-shaped, no
    /// duplicates, every upstream dep names a declared asset.
    /// (Cycle detection happens in [`AssetGraph::topo_order`], which
    /// is also where the cycle path is computed.)
    pub fn new(assets: Vec<Asset>) -> Result<Self, AssetError> {
        let graph = AssetGraph { assets };
        graph.validate()?;
        Ok(graph)
    }

    /// Validate a graph: names, duplicates, unknown deps. Called by
    /// [`AssetGraph::new`]; also the re-validation entry for graphs
    /// that arrived via deserialization (which bypasses `new`).
    pub fn validate(&self) -> Result<(), AssetError> {
        let mut seen: HashSet<&str> = HashSet::new();
        for asset in &self.assets {
            if !etl_sources::is_valid_name(&asset.name) {
                return Err(AssetError::InvalidName {
                    name: asset.name.clone(),
                });
            }
            if !seen.insert(asset.name.as_str()) {
                return Err(AssetError::DuplicateAsset {
                    name: asset.name.clone(),
                });
            }
        }
        for asset in &self.assets {
            for dep in &asset.upstream {
                if !seen.contains(dep.as_str()) {
                    return Err(AssetError::UnknownDependency {
                        asset: asset.name.clone(),
                        dep: dep.clone(),
                    });
                }
            }
        }
        Ok(())
    }

    /// The declared assets, in declaration order.
    pub fn assets(&self) -> &[Asset] {
        &self.assets
    }

    /// Look up an asset by name.
    pub fn get(&self, name: &str) -> Option<&Asset> {
        self.assets.iter().find(|a| a.name == name)
    }

    /// Number of declared assets.
    pub fn len(&self) -> usize {
        self.assets.len()
    }

    /// True iff the graph declares no assets.
    pub fn is_empty(&self) -> bool {
        self.assets.is_empty()
    }

    /// The execution order: upstream assets before the assets that
    /// derive from them (Kahn's algorithm). Deterministic: the ready
    /// set is lexicographically ordered, so the same graph always
    /// yields the same order regardless of declaration order.
    ///
    /// A dependency cycle is [`AssetError::Cycle`] naming the cycle
    /// path — never an infinite loop, never a silent partial order.
    pub fn topo_order(&self) -> Result<Vec<&Asset>, AssetError> {
        let by_name: HashMap<&str, &Asset> =
            self.assets.iter().map(|a| (a.name.as_str(), a)).collect();
        // In-degree = number of upstream deps (deduped per asset, so
        // a repeated dep in one list cannot stall the count).
        let mut in_degree: HashMap<&str, usize> = HashMap::new();
        let mut downstream: HashMap<&str, Vec<&str>> = HashMap::new();
        for asset in &self.assets {
            let deps: BTreeSet<&str> = asset.upstream.iter().map(|d| d.as_str()).collect();
            // A self-dep is a cycle of length 1; keep it in the
            // in-degree (it never clears) so Kahn reports it as one
            // rather than silently dropping it.
            in_degree.insert(asset.name.as_str(), deps.len());
            for dep in deps.iter() {
                downstream.entry(dep).or_default().push(asset.name.as_str());
            }
        }
        let mut ready: BTreeSet<&str> = in_degree
            .iter()
            .filter(|(_, d)| **d == 0)
            .map(|(n, _)| *n)
            .collect();
        let mut order: Vec<&Asset> = Vec::with_capacity(self.assets.len());
        while let Some(name) = ready.iter().next().copied() {
            ready.remove(name);
            if let Some(asset) = by_name.get(name) {
                order.push(asset);
            }
            if let Some(children) = downstream.get(name) {
                for child in children {
                    if let Some(d) = in_degree.get_mut(child) {
                        *d = d.saturating_sub(1);
                        if *d == 0 {
                            ready.insert(child);
                        }
                    }
                }
            }
        }
        if order.len() == self.assets.len() {
            return Ok(order);
        }
        // Leftovers are in, or downstream of, a cycle. Walk from the
        // lexicographically smallest leftover, following a remaining
        // upstream dep each step, until a node repeats — the repeated
        // segment IS a cycle (every leftover has a remaining dep by
        // construction of Kahn's termination).
        let emitted: HashSet<&str> = order.iter().map(|a| a.name.as_str()).collect();
        let remaining: BTreeSet<&str> = self
            .assets
            .iter()
            .map(|a| a.name.as_str())
            .filter(|n| !emitted.contains(n))
            .collect();
        let path = find_cycle_path(&remaining, &by_name);
        Err(AssetError::Cycle {
            path: path.join(" -> "),
        })
    }

    /// The freshness plan: in topo order, decide per asset whether
    /// to materialize or skip.
    ///
    /// `observed` maps source-asset names to their current content
    /// hashes (the caller observes sources — fetch the manifest,
    /// hash the content — and passes the hashes in). A derived
    /// asset's current hash is computed here from its upstream
    /// assets' current hashes ([`combined_hash`]) — topo order
    /// guarantees every upstream hash is known first. A source
    /// asset with no observed hash is [`AssetError::MissingObservation`]
    /// (fail closed: an unobserved source must not silently read as
    /// unchanged).
    ///
    /// The decision per asset, in topo order:
    /// * `Eager`: materialize when never materialized, when its
    ///   current hash differs from the stored hash, or when any
    ///   upstream materializes in this plan; else skip.
    /// * `OnMissing`: materialize only when never materialized.
    ///
    /// Planning never writes state: callers record materialized
    /// hashes with [`record_plan`] only after the materializations
    /// succeed.
    pub fn plan(
        &self,
        state: &AssetState,
        observed: &HashMap<String, String>,
    ) -> Result<Vec<AssetDecision>, AssetError> {
        let order = self.topo_order()?;
        let mut current: HashMap<String, String> = observed.clone();
        let mut materializing: HashSet<String> = HashSet::new();
        let mut decisions: Vec<AssetDecision> = Vec::with_capacity(order.len());
        for asset in order {
            let cur = match current.get(&asset.name) {
                Some(h) => h.clone(),
                None => {
                    if asset.upstream.is_empty() {
                        return Err(AssetError::MissingObservation {
                            asset: asset.name.clone(),
                        });
                    }
                    let mut pairs: Vec<(&str, &str)> = Vec::with_capacity(asset.upstream.len());
                    for dep in &asset.upstream {
                        match current.get(dep) {
                            Some(h) => pairs.push((dep.as_str(), h.as_str())),
                            None => {
                                return Err(AssetError::MissingObservation { asset: dep.clone() });
                            }
                        }
                    }
                    combined_hash(&pairs)
                }
            };
            current.insert(asset.name.clone(), cur.clone());
            let stored = state.hash_of(&asset.name);
            let upstream_trigger = asset
                .upstream
                .iter()
                .find(|d| materializing.contains(d.as_str()))
                .cloned();
            let (action, reason) = match asset.automation {
                AutomationCondition::Eager => {
                    if stored.is_none() {
                        (AssetAction::Materialize, "never materialized".to_string())
                    } else if stored != Some(cur.as_str()) {
                        (AssetAction::Materialize, "content changed".to_string())
                    } else if let Some(dep) = upstream_trigger {
                        (
                            AssetAction::Materialize,
                            format!("upstream {dep} materializes"),
                        )
                    } else {
                        (AssetAction::Skip, "unchanged".to_string())
                    }
                }
                AutomationCondition::OnMissing => {
                    if stored.is_none() {
                        (AssetAction::Materialize, "never materialized".to_string())
                    } else {
                        (
                            AssetAction::Skip,
                            "already materialized (on_missing)".to_string(),
                        )
                    }
                }
            };
            if action == AssetAction::Materialize {
                materializing.insert(asset.name.clone());
            }
            decisions.push(AssetDecision {
                asset: asset.name.clone(),
                action,
                reason,
                current_hash: cur,
            });
        }
        Ok(decisions)
    }
}

/// Walk a cycle out of Kahn's leftovers: from the smallest leftover,
/// follow a remaining upstream dep each step until a node repeats.
/// The repeated segment is a cycle. Every leftover has a remaining
/// dep by construction, so the walk always finds one; the `None`
/// arm is a soft fallback (the path walked so far), never a panic.
fn find_cycle_path(remaining: &BTreeSet<&str>, by_name: &HashMap<&str, &Asset>) -> Vec<String> {
    let mut path: Vec<&str> = Vec::new();
    let mut seen: HashMap<&str, usize> = HashMap::new();
    let Some(start) = remaining.iter().next().copied() else {
        return Vec::new();
    };
    seen.insert(start, 0);
    path.push(start);
    let mut cur = start;
    loop {
        let next = by_name.get(cur).and_then(|asset| {
            asset
                .upstream
                .iter()
                .map(|d| d.as_str())
                .find(|d| remaining.contains(d))
        });
        match next {
            Some(n) => {
                if let Some(pos) = seen.get(n).copied() {
                    let mut cycle: Vec<String> =
                        path[pos..].iter().map(|s| s.to_string()).collect();
                    cycle.push(n.to_string());
                    return cycle;
                }
                seen.insert(n, path.len());
                path.push(n);
                cur = n;
            }
            None => {
                return path.iter().map(|s| s.to_string()).collect();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Decisions
// ---------------------------------------------------------------------------

/// What the plan says to do with one asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssetAction {
    Materialize,
    Skip,
}

/// One asset's plan decision: the action, why, and the current
/// content hash the decision was made on (the hash to record when
/// the materialization succeeds).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetDecision {
    pub asset: String,
    pub action: AssetAction,
    pub reason: String,
    pub current_hash: String,
}

/// Record a plan's materializations into state: every
/// `Materialize` decision's current hash becomes the asset's stored
/// hash; `Skip` decisions touch nothing. Call only after the
/// materializations succeed (seal-after-success).
pub fn record_plan(state: &mut AssetState, decisions: &[AssetDecision]) {
    for d in decisions {
        if d.action == AssetAction::Materialize {
            state.record(&d.asset, &d.current_hash);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn src(name: &str) -> Asset {
        Asset::source(name, PathBuf::from(format!("{name}.yaml")))
    }

    fn drv(name: &str, upstream: &[&str]) -> Asset {
        Asset::derived(name, upstream.iter().map(|s| s.to_string()).collect())
    }

    fn observed(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(n, h)| (n.to_string(), h.to_string()))
            .collect()
    }

    fn names<'a>(order: &[&'a Asset]) -> Vec<&'a str> {
        order.iter().map(|a| a.name.as_str()).collect()
    }

    fn actions(decisions: &[AssetDecision]) -> Vec<(&str, AssetAction)> {
        decisions
            .iter()
            .map(|d| (d.asset.as_str(), d.action))
            .collect()
    }

    #[test]
    fn topo_order_respects_deps_and_is_deterministic() {
        // Diamond, declared in reverse topo order: the order must
        // still put raw first and mart last, and must be identical
        // across runs (lexicographic ready set, not declaration order).
        let graph = AssetGraph::new(vec![
            drv("mart", &["clean", "enriched"]),
            drv("enriched", &["clean"]),
            drv("clean", &["raw"]),
            src("raw"),
        ])
        .unwrap();
        let order = graph.topo_order().unwrap();
        assert_eq!(names(&order), vec!["raw", "clean", "enriched", "mart"]);
        let order2 = graph.topo_order().unwrap();
        assert_eq!(names(&order2), names(&order));
        // Independent roots come out lexicographically.
        let graph = AssetGraph::new(vec![src("zebra"), src("apple"), src("mango")]).unwrap();
        assert_eq!(
            names(&graph.topo_order().unwrap()),
            vec!["apple", "mango", "zebra"]
        );
        // Empty graph orders empty; single asset orders itself.
        assert!(AssetGraph::new(vec![])
            .unwrap()
            .topo_order()
            .unwrap()
            .is_empty());
        let graph = AssetGraph::new(vec![src("only")]).unwrap();
        assert_eq!(names(&graph.topo_order().unwrap()), vec!["only"]);
    }

    #[test]
    fn topo_order_rejects_cycles_naming_the_path() {
        let graph =
            AssetGraph::new(vec![drv("a", &["c"]), drv("b", &["a"]), drv("c", &["b"])]).unwrap();
        let err = graph.topo_order().unwrap_err();
        match &err {
            AssetError::Cycle { path } => {
                // The cycle path names all three members and repeats
                // the start at the end.
                assert!(
                    path.contains('a') && path.contains('b') && path.contains('c'),
                    "{path}"
                );
                let nodes: Vec<&str> = path.split(" -> ").collect();
                assert_eq!(nodes.len(), 4, "{path}");
                assert_eq!(nodes.first(), nodes.last(), "{path}");
            }
            other => panic!("expected Cycle, got {other:?}"),
        }
        assert!(err.to_string().contains("Fix:"), "{err}");
        // A self-loop is a cycle of length 1.
        let graph = AssetGraph::new(vec![drv("solo", &["solo"])]).unwrap();
        let err = graph.topo_order().unwrap_err();
        assert!(
            matches!(&err, AssetError::Cycle { path } if path == "solo -> solo"),
            "{err:?}"
        );
        // A cycle elsewhere in the graph still fails the whole order
        // (no silent partial order): the acyclic prefix is NOT returned.
        let graph = AssetGraph::new(vec![src("fine"), drv("x", &["y"]), drv("y", &["x"])]).unwrap();
        assert!(matches!(
            graph.topo_order().unwrap_err(),
            AssetError::Cycle { .. }
        ));
    }

    #[test]
    fn graph_validation_rejects_bad_names_duplicates_unknown_deps() {
        let err = AssetGraph::new(vec![src("has space")]).unwrap_err();
        assert!(matches!(err, AssetError::InvalidName { .. }), "{err:?}");
        assert!(err.to_string().contains("Fix:"), "{err}");
        let err = AssetGraph::new(vec![src("dup"), src("dup")]).unwrap_err();
        assert!(matches!(err, AssetError::DuplicateAsset { .. }), "{err:?}");
        let err = AssetGraph::new(vec![drv("child", &["ghost"])]).unwrap_err();
        assert!(
            matches!(&err, AssetError::UnknownDependency { asset, dep }
                if asset == "child" && dep == "ghost"),
            "{err:?}"
        );
        // Deserialized graphs re-validate through validate().
        let graph = AssetGraph {
            assets: vec![drv("child", &["ghost"])],
        };
        assert!(matches!(
            graph.validate().unwrap_err(),
            AssetError::UnknownDependency { .. }
        ));
    }

    #[test]
    fn plan_first_run_materializes_everything_then_skips() {
        let graph = AssetGraph::new(vec![
            src("raw"),
            drv("clean", &["raw"]),
            drv("mart", &["clean"]),
        ])
        .unwrap();
        let mut state = AssetState::new();
        let obs = observed(&[("raw", "hash-v1")]);
        // First run: nothing recorded, everything materializes.
        let plan = graph.plan(&state, &obs).unwrap();
        assert_eq!(
            actions(&plan),
            vec![
                ("raw", AssetAction::Materialize),
                ("clean", AssetAction::Materialize),
                ("mart", AssetAction::Materialize),
            ]
        );
        assert!(plan.iter().all(|d| d.reason == "never materialized"));
        // Record the run (seal-after-success) and re-plan with the
        // same observation: everything skips.
        record_plan(&mut state, &plan);
        assert_eq!(state.len(), 3);
        let plan2 = graph.plan(&state, &obs).unwrap();
        assert_eq!(
            actions(&plan2),
            vec![
                ("raw", AssetAction::Skip),
                ("clean", AssetAction::Skip),
                ("mart", AssetAction::Skip),
            ]
        );
        assert!(plan2.iter().all(|d| d.reason == "unchanged"));
    }

    #[test]
    fn plan_upstream_change_materializes_downstream_only() {
        // Two branches off one root: changing one leaf must not
        // re-materialize the other branch.
        let graph = AssetGraph::new(vec![
            src("left"),
            src("right"),
            drv("left-clean", &["left"]),
            drv("right-clean", &["right"]),
            drv("mart", &["left-clean", "right-clean"]),
        ])
        .unwrap();
        let mut state = AssetState::new();
        let obs = observed(&[("left", "l1"), ("right", "r1")]);
        let plan = graph.plan(&state, &obs).unwrap();
        record_plan(&mut state, &plan);
        // Change only the left source.
        let obs2 = observed(&[("left", "l2"), ("right", "r1")]);
        let plan2 = graph.plan(&state, &obs2).unwrap();
        // Topo order is lexicographic over the ready set: left,
        // left-clean, right, right-clean, mart.
        assert_eq!(
            actions(&plan2),
            vec![
                ("left", AssetAction::Materialize),
                ("left-clean", AssetAction::Materialize),
                ("right", AssetAction::Skip),
                ("right-clean", AssetAction::Skip),
                ("mart", AssetAction::Materialize),
            ]
        );
        // The mart's reason is the upstream trigger (its own hash is
        // derived, so it changed too — content-changed wins in the
        // reason priority, which is also honest).
        let mart = plan2.iter().find(|d| d.asset == "mart").unwrap();
        assert!(
            mart.reason == "content changed" || mart.reason.contains("left-clean"),
            "mart reason: {}",
            mart.reason
        );
    }

    #[test]
    fn plan_on_missing_ignores_upstream_changes_after_first_run() {
        let mut snapshot = drv("snapshot", &["raw"]);
        snapshot.automation = AutomationCondition::OnMissing;
        let graph = AssetGraph::new(vec![src("raw"), snapshot]).unwrap();
        let mut state = AssetState::new();
        let obs = observed(&[("raw", "v1")]);
        let plan = graph.plan(&state, &obs).unwrap();
        assert_eq!(
            actions(&plan),
            vec![
                ("raw", AssetAction::Materialize),
                ("snapshot", AssetAction::Materialize)
            ]
        );
        record_plan(&mut state, &plan);
        // The source changes: raw re-materializes, the on_missing
        // snapshot does not.
        let obs2 = observed(&[("raw", "v2")]);
        let plan2 = graph.plan(&state, &obs2).unwrap();
        assert_eq!(
            actions(&plan2),
            vec![
                ("raw", AssetAction::Materialize),
                ("snapshot", AssetAction::Skip)
            ]
        );
        assert!(
            plan2[1].reason.contains("on_missing"),
            "{}",
            plan2[1].reason
        );
    }

    #[test]
    fn plan_missing_observation_fails_closed() {
        let graph = AssetGraph::new(vec![src("raw"), drv("clean", &["raw"])]).unwrap();
        let state = AssetState::new();
        let err = graph.plan(&state, &observed(&[])).unwrap_err();
        assert!(
            matches!(&err, AssetError::MissingObservation { asset } if asset == "raw"),
            "{err:?}"
        );
        assert!(err.to_string().contains("Fix:"), "{err}");
    }

    #[test]
    fn plan_upstream_materialization_propagates_to_observed_derived() {
        // A derived asset with a caller-observed hash (not derived
        // from upstream): its own hash is unchanged, but its
        // upstream materialized — eager still re-materializes it.
        let graph = AssetGraph::new(vec![src("raw"), drv("clean", &["raw"])]).unwrap();
        let mut state = AssetState::new();
        let obs = observed(&[("raw", "v1"), ("clean", "c1")]);
        let plan = graph.plan(&state, &obs).unwrap();
        record_plan(&mut state, &plan);
        let obs2 = observed(&[("raw", "v2"), ("clean", "c1")]);
        let plan2 = graph.plan(&state, &obs2).unwrap();
        assert_eq!(
            actions(&plan2),
            vec![
                ("raw", AssetAction::Materialize),
                ("clean", AssetAction::Materialize)
            ]
        );
        assert_eq!(plan2[1].reason, "upstream raw materializes");
    }

    #[test]
    fn content_hash_matches_the_known_vector() {
        // sha256("aaa") — the same vector E7 pins for fetched items.
        assert_eq!(
            content_hash(b"aaa"),
            "9834876dcfb05cb167a5c24953eba58c4ac89b1adf57f28f2f9d09af107ee8f0"
        );
        assert_eq!(
            content_hash(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn content_set_hash_is_order_independent_and_separator_safe() {
        let a = content_set_hash(&["ab".to_string(), "c".to_string()]);
        let b = content_set_hash(&["c".to_string(), "ab".to_string()]);
        assert_eq!(a, b, "order must not matter");
        let c = content_set_hash(&["a".to_string(), "bc".to_string()]);
        assert_ne!(
            a, c,
            "the NUL separator must keep [ab, c] distinct from [a, bc]"
        );
        assert_eq!(content_set_hash(&[]), content_hash(b""));
    }

    #[test]
    fn combined_hash_is_order_independent_and_name_bound() {
        let a = combined_hash(&[("x", "h1"), ("y", "h2")]);
        let b = combined_hash(&[("y", "h2"), ("x", "h1")]);
        assert_eq!(a, b, "declaration order must not matter");
        let swapped = combined_hash(&[("x", "h2"), ("y", "h1")]);
        assert_ne!(a, swapped, "swapped contents must change the hash");
        let renamed = combined_hash(&[("x", "h1"), ("z", "h2")]);
        assert_ne!(a, renamed, "renamed upstream must change the hash");
    }

    #[test]
    fn asset_json_round_trip_and_strict_parse() {
        let asset = Asset {
            name: "mart".to_string(),
            upstream: vec!["clean".to_string()],
            source_manifest: None,
            contract: Some(ContractRef {
                name: "file".to_string(),
                version: "1.0.0".to_string(),
            }),
            automation: AutomationCondition::OnMissing,
        };
        let json = serde_json::to_string(&asset).unwrap();
        let back: Asset = serde_json::from_str(&json).unwrap();
        assert_eq!(back, asset);
        // Unknown keys are a parse error (C6 strictness).
        let bad = json.replace("\"mart\"", "\"mart\",\"bogus\":1");
        assert!(serde_json::from_str::<Asset>(&bad).is_err());
        // Minimal JSON (defaults) parses: upstream [], no manifest,
        // no contract, eager.
        let minimal: Asset = serde_json::from_str(r#"{"name":"raw"}"#).unwrap();
        assert!(minimal.upstream.is_empty());
        assert!(minimal.source_manifest.is_none());
        assert!(minimal.contract.is_none());
        assert_eq!(minimal.automation, AutomationCondition::Eager);
    }

    #[test]
    fn every_asset_error_carries_a_suggestion_and_a_fix_line() {
        let errors = vec![
            AssetError::Cycle {
                path: "a -> b -> a".to_string(),
            },
            AssetError::UnknownDependency {
                asset: "a".to_string(),
                dep: "b".to_string(),
            },
            AssetError::DuplicateAsset {
                name: "a".to_string(),
            },
            AssetError::InvalidName {
                name: "bad name".to_string(),
            },
            AssetError::MissingObservation {
                asset: "raw".to_string(),
            },
        ];
        for e in errors {
            let suggestion = e.suggestion().expect("every variant has a suggestion");
            assert!(!suggestion.is_empty(), "{e:?}");
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(suggestion), "{shown}");
        }
    }
}
