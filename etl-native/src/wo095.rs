//! WO-095 GraphConsistencyTests — REBUILD (Phase C).
//!
//! The stub did keyword analysis (non-empty subject/verb/object). The
//! rebuild runs real graph algorithms over the triple set: duplicate
//! detection, interval validity, self-loops, state contradictions and
//! same-subject-verb conflicts, directed cycle detection (DFS with a
//! recursion stack, reporting actual cycle paths), undirected
//! connected components, orphan counting, and dangling-provenance
//! checks against a supplied chunk inventory. The output Batch is
//! Validated only when every check passes, Quarantined otherwise, and
//! the full report travels with it.

use crate::common::{as_object, build_manifest, failed, read_op, sha256_json};
use organelle_contracts::{Batch, Stage, State, Triple};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub const CODON: &str = "gc";
pub const NAME: &str = "graph-consistency-tests";

pub struct GraphConsistencyTests;

impl GraphConsistencyTests {
    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-095: real graph consistency checks over a triple set (duplicates, cycles, contradictions, components, provenance).",
            &[read_op(
                "check",
                "Run the graph consistency suite over triples and report with a Batch verdict.",
            )],
            vec![],
        )
    }
}

fn triple_key(t: &Triple) -> (String, String, String, String, i64, i64) {
    (
        t.subject.clone(),
        t.verb.clone(),
        t.object.clone(),
        format!("{:?}", t.state),
        t.valid_from,
        t.valid_to,
    )
}

/// Find directed cycles via iterative DFS with a recursion stack.
/// Returns up to 10 cycle paths (each a list of node names, closed by
/// repeating the start node).
fn find_cycles(adj: &HashMap<String, Vec<String>>, nodes: &BTreeSet<String>) -> Vec<Vec<String>> {
    // 0 = unvisited, 1 = on stack, 2 = done.
    let mut color: HashMap<&str, u8> = HashMap::new();
    let mut stack: Vec<String> = Vec::new();
    let mut cycles: Vec<Vec<String>> = Vec::new();

    fn dfs<'a>(
        node: &'a str,
        adj: &'a HashMap<String, Vec<String>>,
        color: &mut HashMap<&'a str, u8>,
        stack: &mut Vec<String>,
        cycles: &mut Vec<Vec<String>>,
    ) {
        color.insert(node, 1);
        stack.push(node.to_string());
        if let Some(nexts) = adj.get(node) {
            for next in nexts {
                if cycles.len() >= 10 {
                    break;
                }
                match color.get(next.as_str()).copied().unwrap_or(0) {
                    0 => dfs(next, adj, color, stack, cycles),
                    1 => {
                        // Back edge: the stack segment from `next` is a cycle.
                        if let Some(pos) = stack.iter().position(|n| n == next) {
                            let mut c: Vec<String> = stack[pos..].to_vec();
                            c.push(next.clone());
                            cycles.push(c);
                        }
                    }
                    _ => {}
                }
            }
        }
        stack.pop();
        color.insert(node, 2);
    }

    for n in nodes {
        if color.get(n.as_str()).copied().unwrap_or(0) == 0 {
            dfs(n, adj, &mut color, &mut stack, &mut cycles);
        }
        if cycles.len() >= 10 {
            break;
        }
    }
    cycles
}

/// Undirected connected components (BFS). Returns component sizes.
fn components(undirected: &HashMap<String, Vec<String>>, nodes: &BTreeSet<String>) -> Vec<usize> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut sizes = Vec::new();
    for n in nodes {
        if seen.contains(n.as_str()) {
            continue;
        }
        let mut size = 0;
        let mut queue = vec![n.as_str()];
        seen.insert(n.as_str());
        while let Some(cur) = queue.pop() {
            size += 1;
            if let Some(nexts) = undirected.get(cur) {
                for m in nexts {
                    if seen.insert(m.as_str()) {
                        queue.push(m.as_str());
                    }
                }
            }
        }
        sizes.push(size);
    }
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    sizes
}

fn check(input: &Value) -> Result<Value, OrganelleError> {
    let obj = as_object(input, "gc.check")?;
    let raw = obj.get("triples").and_then(|v| v.as_array()).ok_or_else(|| {
        failed("gc.check: missing or non-array field \"triples\"")
    })?;
    let mut triples: Vec<Triple> = Vec::with_capacity(raw.len());
    for (i, v) in raw.iter().enumerate() {
        triples.push(serde_json::from_value(v.clone()).map_err(|e| {
            failed(format!("gc.check: triples[{i}] is not a Triple: {e}"))
        })?);
    }
    let chunk_ids: Option<HashSet<String>> = obj.get("chunk_ids").and_then(|v| v.as_array()).map(
        |a| {
            a.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        },
    );

    // Duplicates: identical (s, v, o, state, interval) appearing 2+ times.
    let mut by_key: BTreeMap<String, usize> = BTreeMap::new();
    for t in &triples {
        *by_key.entry(format!("{:?}", triple_key(t))).or_insert(0) += 1;
    }
    let duplicate_groups: Vec<Value> = by_key
        .iter()
        .filter(|(_, &n)| n > 1)
        .map(|(k, n)| serde_json::json!({"triple": k, "count": n}))
        .collect();

    // Invalid intervals + self-loops.
    let mut invalid_intervals: Vec<Value> = Vec::new();
    let mut self_loops: Vec<Value> = Vec::new();
    for (i, t) in triples.iter().enumerate() {
        if t.valid_from >= t.valid_to {
            invalid_intervals.push(serde_json::json!({
                "index": i, "subject": t.subject, "verb": t.verb,
                "valid_from": t.valid_from, "valid_to": t.valid_to,
            }));
        }
        if t.subject == t.object {
            self_loops.push(serde_json::json!({
                "index": i, "subject": t.subject, "verb": t.verb,
            }));
        }
    }

    // Contradictions: same (s,v,o) with different states.
    let mut by_svo: BTreeMap<(String, String, String), BTreeSet<String>> = BTreeMap::new();
    for t in &triples {
        by_svo
            .entry((t.subject.clone(), t.verb.clone(), t.object.clone()))
            .or_default()
            .insert(format!("{:?}", t.state));
    }
    let contradictions: Vec<Value> = by_svo
        .iter()
        .filter(|(_, states)| states.len() > 1)
        .map(|((s, v, o), states)| {
            serde_json::json!({"subject": s, "verb": v, "object": o, "states": states})
        })
        .collect();

    // Conflicts: same (s,v) Proven with 2+ distinct objects.
    let mut by_sv: BTreeMap<(String, String), BTreeSet<String>> = BTreeMap::new();
    for t in &triples {
        if t.state == State::Proven {
            by_sv
                .entry((t.subject.clone(), t.verb.clone()))
                .or_default()
                .insert(t.object.clone());
        }
    }
    let conflicts: Vec<Value> = by_sv
        .iter()
        .filter(|(_, objs)| objs.len() > 1)
        .map(|((s, v), objs)| serde_json::json!({"subject": s, "verb": v, "objects": objs}))
        .collect();

    // Graph structure.
    let mut nodes: BTreeSet<String> = BTreeSet::new();
    let mut adj: HashMap<String, Vec<String>> = HashMap::new();
    let mut undirected: HashMap<String, Vec<String>> = HashMap::new();
    let mut degree: HashMap<String, usize> = HashMap::new();
    for t in &triples {
        nodes.insert(t.subject.clone());
        nodes.insert(t.object.clone());
        adj.entry(t.subject.clone()).or_default().push(t.object.clone());
        undirected.entry(t.subject.clone()).or_default().push(t.object.clone());
        undirected.entry(t.object.clone()).or_default().push(t.subject.clone());
        *degree.entry(t.subject.clone()).or_insert(0) += 1;
        *degree.entry(t.object.clone()).or_insert(0) += 1;
    }
    let cycles = find_cycles(&adj, &nodes);
    let comp_sizes = components(&undirected, &nodes);
    let orphan_count = degree.values().filter(|&&d| d == 1).count();

    // Dangling provenance.
    let mut dangling: Vec<Value> = Vec::new();
    if let Some(known) = &chunk_ids {
        for (i, t) in triples.iter().enumerate() {
            for (j, a) in t.provenance.iter().enumerate() {
                if !known.contains(&a.chunk_id) {
                    dangling.push(serde_json::json!({
                        "triple_index": i, "anchor_index": j, "chunk_id": a.chunk_id,
                    }));
                }
            }
        }
    }

    let failures = duplicate_groups.len()
        + invalid_intervals.len()
        + contradictions.len()
        + conflicts.len()
        + cycles.len()
        + dangling.len();
    let report = serde_json::json!({
        "triple_count": triples.len(),
        "node_count": nodes.len(),
        "edge_count": triples.len(),
        "duplicate_groups": duplicate_groups,
        "invalid_intervals": invalid_intervals,
        "self_loops": self_loops,
        "contradictions": contradictions,
        "conflicts": conflicts,
        "cycles": cycles,
        "component_count": comp_sizes.len(),
        "component_sizes": comp_sizes,
        "orphan_node_count": orphan_count,
        "dangling_provenance": dangling,
        "failures": failures,
    });
    let batch = Batch {
        batch_id: format!("graph-check-{}", sha256_json(&serde_json::json!({"triples": triples}))),
        stage: if failures == 0 {
            Stage::Validated
        } else {
            Stage::Quarantined
        },
        manifest_hash: sha256_json(&report),
        receipt_chain_head: "root".to_string(),
    };
    Ok(serde_json::json!({ "batch": batch, "report": report }))
}

impl Organelle for GraphConsistencyTests {
    fn manifest(&self) -> OrganelleManifest {
        Self::manifest()
    }

    fn handle(
        &self,
        _ctx: &CallContext,
        _host: &dyn HostRef,
        op: &str,
        input: Value,
    ) -> Result<Value, OrganelleError> {
        match op {
            "check" => check(&input),
            _ => Err(OrganelleError::not_found(format!(
                "unknown op {op:?} for {NAME}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_support::*;
    use organelle_contracts::EvidenceAnchor;
    use std::sync::Arc;

    fn t(s: &str, v: &str, o: &str, state: State, from: i64, to: i64) -> Value {
        serde_json::to_value(Triple {
            subject: s.into(),
            verb: v.into(),
            object: o.into(),
            state,
            valid_from: from,
            valid_to: to,
            provenance: vec![],
        })
        .unwrap()
    }

    fn call(triples: Vec<Value>, chunk_ids: Option<Vec<&str>>) -> Value {
        let (host, dir) = test_host("wo095");
        host.register(Arc::new(GraphConsistencyTests)).unwrap();
        let mut input = serde_json::json!({"triples": triples});
        if let Some(ids) = chunk_ids {
            input["chunk_ids"] = serde_json::json!(ids);
        }
        let out = host.call(&flow_ctx(), CODON, "check", input).expect("check").output;
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
        out
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&GraphConsistencyTests::manifest());
    }

    #[test]
    fn clean_graph_validates() {
        let out = call(
            vec![
                t("a", "links", "b", State::Claimed, 0, 10),
                t("b", "links", "c", State::Claimed, 0, 10),
            ],
            None,
        );
        assert_eq!(out["batch"]["stage"], "validated");
        assert_eq!(out["report"]["node_count"], 3);
        assert_eq!(out["report"]["component_count"], 1);
        assert_eq!(out["report"]["failures"], 0);
    }

    #[test]
    fn duplicate_triples_quarantine() {
        let dup = t("a", "links", "b", State::Claimed, 0, 10);
        let out = call(vec![dup.clone(), dup], None);
        assert_eq!(out["batch"]["stage"], "quarantined");
        assert_eq!(out["report"]["duplicate_groups"].as_array().unwrap().len(), 1);
        assert_eq!(out["report"]["duplicate_groups"][0]["count"], 2);
    }

    #[test]
    fn cycle_is_found_with_path() {
        let out = call(
            vec![
                t("a", "links", "b", State::Claimed, 0, 10),
                t("b", "links", "c", State::Claimed, 0, 10),
                t("c", "links", "a", State::Claimed, 0, 10),
            ],
            None,
        );
        assert_eq!(out["batch"]["stage"], "quarantined");
        let cycles = out["report"]["cycles"].as_array().unwrap();
        assert_eq!(cycles.len(), 1);
        assert_eq!(cycles[0], serde_json::json!(["a", "b", "c", "a"]));
    }

    #[test]
    fn invalid_interval_and_contradiction_and_conflict() {
        let out = call(
            vec![
                t("a", "links", "b", State::Claimed, 10, 10),
                t("x", "is", "y", State::Proven, 0, 5),
                t("x", "is", "y", State::Claimed, 0, 5),
                t("p", "owns", "q", State::Proven, 0, 5),
                t("p", "owns", "r", State::Proven, 0, 5),
            ],
            None,
        );
        assert_eq!(out["report"]["invalid_intervals"].as_array().unwrap().len(), 1);
        assert_eq!(out["report"]["contradictions"].as_array().unwrap().len(), 1);
        assert_eq!(out["report"]["conflicts"].as_array().unwrap().len(), 1);
        assert_eq!(out["batch"]["stage"], "quarantined");
    }

    #[test]
    fn self_loop_reported_but_not_a_failure() {
        let out = call(vec![t("a", "links", "a", State::Claimed, 0, 10)], None);
        assert_eq!(out["report"]["self_loops"].as_array().unwrap().len(), 1);
        // A self-loop is also a 1-node cycle, so it quarantines via cycles.
        assert_eq!(out["report"]["cycles"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn dangling_provenance_detected() {
        let mut tv = t("a", "links", "b", State::Proven, 0, 10);
        tv["provenance"] = serde_json::json!([EvidenceAnchor {
            source_id: "s1".into(),
            chunk_id: "missing-chunk".into(),
            span: (0, 3),
        }]);
        let out = call(vec![tv], Some(vec!["c1", "c2"]));
        assert_eq!(out["report"]["dangling_provenance"].as_array().unwrap().len(), 1);
        assert_eq!(out["batch"]["stage"], "quarantined");
        // With the chunk present, no dangling.
        let mut tv2 = t("a", "links", "b", State::Proven, 0, 10);
        tv2["provenance"] = serde_json::json!([EvidenceAnchor {
            source_id: "s1".into(),
            chunk_id: "c1".into(),
            span: (0, 3),
        }]);
        let out2 = call(vec![tv2], Some(vec!["c1", "c2"]));
        assert_eq!(out2["report"]["dangling_provenance"].as_array().unwrap().len(), 0);
    }
}
