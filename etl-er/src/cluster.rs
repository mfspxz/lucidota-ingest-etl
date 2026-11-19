//! Clustering: connected components over match edges.
//!
//! One false link merges two whole entities (and their facts) —
//! the transitive-closure hazard (R5 §4). The control is upstream:
//! only edges that cleared the false-merge-averse match threshold
//! reach this function. Possible-match edges never do.
//!
//! Cluster id is the minimum member id (lexicographic), matching
//! Splink's `cluster_id` convention, so clusters compare directly
//! against the Splink reference. Members are sorted; clusters are
//! sorted by id. Every input id appears in exactly one cluster
//! (singletons included).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One entity cluster: a set of record ids that merge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cluster {
    /// Canonical id: the minimum member id.
    pub id: String,
    /// Sorted member ids.
    pub members: Vec<String>,
}

/// Connected components over `edges`, with `ids` as the node set.
/// Unknown edge endpoints are ignored (fail-closed: an edge can
/// only join records that exist). Deterministic: union-find over
/// sorted ids, edges processed in sorted order.
pub fn connected_components(ids: &[String], edges: &[(String, String)]) -> Vec<Cluster> {
    // Union-find over sorted unique ids.
    let mut sorted: Vec<String> = ids.iter().cloned().collect::<BTreeSet<_>>().into_iter().collect();
    sorted.sort();
    let index: BTreeMap<String, usize> = sorted
        .iter()
        .enumerate()
        .map(|(i, id)| (id.clone(), i))
        .collect();
    let mut parent: Vec<usize> = (0..sorted.len()).collect();

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    let mut sorted_edges: Vec<(String, String)> = edges.to_vec();
    sorted_edges.sort();
    sorted_edges.dedup();
    for (a, b) in &sorted_edges {
        let (Some(&ia), Some(&ib)) = (index.get(a), index.get(b)) else {
            continue;
        };
        let (ra, rb) = (find(&mut parent, ia), find(&mut parent, ib));
        if ra != rb {
            // Attach the larger root under the smaller, so the root
            // is the minimum member index — and therefore the
            // minimum member id.
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            parent[hi] = lo;
        }
    }

    let mut groups: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (i, id) in sorted.iter().enumerate() {
        let root = find(&mut parent, i);
        groups.entry(root).or_default().push(id.clone());
    }
    let mut clusters: Vec<Cluster> = groups
        .into_values()
        .map(|mut members| {
            members.sort();
            Cluster {
                id: members[0].clone(),
                members,
            }
        })
        .collect();
    clusters.sort_by(|a, b| a.id.cmp(&b.id));
    clusters
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    fn edges(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect()
    }

    #[test]
    fn transitive_closure_merges_through_a_chain() {
        // a-b and b-c match; a-c never compared. All three merge.
        let clusters = connected_components(&ids(&["a", "b", "c", "d"]), &edges(&[("a", "b"), ("b", "c")]));
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0].id, "a");
        assert_eq!(clusters[0].members, vec!["a", "b", "c"]);
        assert_eq!(clusters[1].members, vec!["d"]);
    }

    #[test]
    fn no_edges_means_all_singletons() {
        let clusters = connected_components(&ids(&["b", "a", "c"]), &[]);
        assert_eq!(
            clusters.iter().map(|c| c.members.clone()).collect::<Vec<_>>(),
            vec![vec!["a"], vec!["b"], vec!["c"]]
        );
    }

    #[test]
    fn unknown_endpoints_are_ignored() {
        let clusters = connected_components(&ids(&["a", "b"]), &edges(&[("a", "ghost"), ("ghost", "b")]));
        assert_eq!(clusters.len(), 2);
    }

    #[test]
    fn cluster_id_is_min_member_and_output_sorted() {
        let clusters = connected_components(
            &ids(&["m", "z", "a", "k"]),
            &edges(&[("z", "m"), ("k", "a")]),
        );
        assert_eq!(clusters[0].id, "a");
        assert_eq!(clusters[0].members, vec!["a", "k"]);
        assert_eq!(clusters[1].id, "m");
        assert_eq!(clusters[1].members, vec!["m", "z"]);
    }

    #[test]
    fn duplicate_edges_and_self_loops_are_harmless() {
        let clusters = connected_components(
            &ids(&["a", "b"]),
            &edges(&[("a", "b"), ("b", "a"), ("a", "b"), ("a", "a")]),
        );
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].members, vec!["a", "b"]);
    }
}
