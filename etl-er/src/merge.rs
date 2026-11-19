//! Merge provenance and reversible merges.
//!
//! Every merge carries its full evidence: which pairs formed the
//! cluster, each pair's total weight, which fields agreed /
//! disagreed / were missing, the thresholds applied, and the model
//! fingerprint. The merge id is sha256 over the canonical JSON of
//! that content — deterministic and tamper-evident:
//! [`MergeProvenance::verify`] recomputes it.
//!
//! Merges are **reversible**. [`EntityStore::apply_merge`] records
//! the pre-merge partition; [`EntityStore::unmerge`] restores it
//! exactly. Unmerges that overlap must happen in reverse
//! application order: unmerging a merge whose entity was later
//! merged again fails with [`ErError::MergeEntangled`] instead of
//! silently splitting the wrong thing.

use crate::cluster::Cluster;
use crate::error::ErError;
use crate::model::Model;
use crate::record::Record;
use crate::scoring::PairScore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// One match edge inside a merge: the pair, its weight, and the
/// per-field agreement breakdown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeEdge {
    pub left: String,
    pub right: String,
    pub total_weight: f64,
    pub agreed_fields: Vec<String>,
    pub disagreed_fields: Vec<String>,
    pub missing_fields: Vec<String>,
}

impl MergeEdge {
    fn from_pair(pair: &PairScore) -> Self {
        MergeEdge {
            left: pair.left.clone(),
            right: pair.right.clone(),
            total_weight: pair.total_weight,
            agreed_fields: pair.agreed_fields(),
            disagreed_fields: pair.disagreed_fields(),
            missing_fields: pair.missing_fields(),
        }
    }
}

/// The provenance of one merge: everything needed to audit it and
/// to reverse it. Content-addressed: `merge_id` is sha256 over the
/// canonical JSON of the other fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeProvenance {
    pub merge_id: String,
    /// Sorted member ids.
    pub members: Vec<String>,
    /// The match edges that formed this cluster, sorted by
    /// (left, right). A singleton cluster has no edges.
    pub edges: Vec<MergeEdge>,
    pub match_threshold: f64,
    pub review_threshold: f64,
    pub model_fingerprint: String,
}

impl MergeProvenance {
    /// Build provenance for a cluster from a linkage run's scored
    /// pairs: the edges are the run's Match pairs with both
    /// endpoints in the cluster. `model` supplies the thresholds
    /// and fingerprint.
    pub fn from_linkage(cluster: &Cluster, pairs: &[PairScore], model: &Model) -> Self {
        let members: BTreeSet<&str> = cluster.members.iter().map(String::as_str).collect();
        let mut edges: Vec<MergeEdge> = pairs
            .iter()
            .filter(|p| {
                p.verdict == crate::scoring::Verdict::Match
                    && members.contains(p.left.as_str())
                    && members.contains(p.right.as_str())
            })
            .map(MergeEdge::from_pair)
            .collect();
        edges.sort_by(|a, b| (&a.left, &a.right).cmp(&(&b.left, &b.right)));
        let mut provenance = MergeProvenance {
            merge_id: String::new(),
            members: cluster.members.clone(),
            edges,
            match_threshold: model.thresholds.match_threshold,
            review_threshold: model.thresholds.review_threshold,
            model_fingerprint: model.fingerprint(),
        };
        provenance.merge_id = provenance.compute_id();
        provenance
    }

    fn compute_id(&self) -> String {
        let canonical = serde_json::json!({
            "members": self.members,
            "edges": self.edges,
            "match_threshold": self.match_threshold,
            "review_threshold": self.review_threshold,
            "model_fingerprint": self.model_fingerprint,
        });
        let mut h = Sha256::new();
        // Value::to_string is infallible (see Model::fingerprint).
        h.update(canonical.to_string().as_bytes());
        format!("{:x}", h.finalize())
    }

    /// Recompute the id and compare: false means the provenance was
    /// edited after it was created.
    pub fn verify(&self) -> bool {
        self.compute_id() == self.merge_id
    }
}

/// A recorded merge: its provenance plus the pre-merge partition it
/// must restore on unmerge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeRecord {
    pub provenance: MergeProvenance,
    /// The entities (as member lists) that existed before this
    /// merge, sorted by first member. Unmerge restores exactly
    /// these entities.
    pub prior_entities: Vec<Vec<String>>,
}

/// The entity partition: which records are currently merged into
/// which entity, plus the merge ledger. Starts as singletons
/// (one entity per record); merges join entities, unmerges split
/// them back.
#[derive(Debug, Clone, Default)]
pub struct EntityStore {
    /// entity id (min member id) -> members.
    entities: BTreeMap<String, BTreeSet<String>>,
    merges: BTreeMap<String, MergeRecord>,
}

impl EntityStore {
    /// Every record starts as its own entity.
    pub fn from_records(records: &[Record]) -> Self {
        let mut entities = BTreeMap::new();
        for r in records {
            entities.insert(r.id.clone(), BTreeSet::from([r.id.clone()]));
        }
        EntityStore {
            entities,
            merges: BTreeMap::new(),
        }
    }

    /// Current entities as sorted member lists, sorted by entity id.
    pub fn entities(&self) -> Vec<Vec<String>> {
        self.entities
            .values()
            .map(|members| members.iter().cloned().collect())
            .collect()
    }

    /// The entity containing `record_id`, if it exists.
    pub fn entity_of(&self, record_id: &str) -> Option<Vec<String>> {
        self.entities
            .values()
            .find(|members| members.contains(record_id))
            .map(|members| members.iter().cloned().collect())
    }

    /// The merge record for `merge_id`, if it was applied and not
    /// yet unmerged.
    pub fn merge(&self, merge_id: &str) -> Option<&MergeRecord> {
        self.merges.get(merge_id)
    }

    /// Ids of all currently-applied merges, sorted.
    pub fn merge_ids(&self) -> Vec<String> {
        self.merges.keys().cloned().collect()
    }

    /// Apply a merge: join the entities containing the provenance's
    /// members into one entity, recording the pre-merge partition
    /// for reversal. Verifies the provenance id first; refuses
    /// merges whose members are unknown, already one entity, or
    /// whose id is already applied.
    pub fn apply_merge(&mut self, provenance: MergeProvenance) -> Result<String, ErError> {
        if !provenance.verify() {
            return Err(ErError::ProvenanceInvalid(format!(
                "merge id {} does not match content",
                provenance.merge_id
            )));
        }
        if provenance.members.is_empty() {
            return Err(ErError::ProvenanceInvalid(
                "merge has no members".into(),
            ));
        }
        if self.merges.contains_key(&provenance.merge_id) {
            return Err(ErError::AlreadyMerged(provenance.members.clone()));
        }
        let unknown: Vec<String> = provenance
            .members
            .iter()
            .filter(|m| self.entity_of(m).is_none())
            .cloned()
            .collect();
        if !unknown.is_empty() {
            return Err(ErError::UnknownMembers(unknown));
        }

        // The distinct entities touched by this merge.
        let mut touched: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for member in &provenance.members {
            // Unknown members were checked above, so this is Some;
            // the else branch is belt-and-braces (a typed error,
            // never a panic, per the no-panics lint).
            let Some((id, members)) = self
                .entities
                .iter()
                .find(|(_, m)| m.contains(member))
                .map(|(id, m)| (id.clone(), m.clone()))
            else {
                return Err(ErError::UnknownMembers(vec![member.clone()]));
            };
            touched.insert(id, members);
        }
        if touched.len() == 1 {
            return Err(ErError::AlreadyMerged(provenance.members.clone()));
        }

        let prior_entities: Vec<Vec<String>> = touched
            .values()
            .map(|m| m.iter().cloned().collect())
            .collect();
        let mut merged: BTreeSet<String> = BTreeSet::new();
        for members in touched.values() {
            merged.extend(members.iter().cloned());
        }
        // Non-empty: members is non-empty (checked above) and every
        // touched entity is non-empty. Typed error, never a panic.
        let Some(entity_id) = merged.iter().next().cloned() else {
            return Err(ErError::ProvenanceInvalid("merge has no members".into()));
        };
        for id in touched.keys() {
            self.entities.remove(id);
        }
        self.entities.insert(entity_id, merged);
        let merge_id = provenance.merge_id.clone();
        self.merges.insert(
            merge_id.clone(),
            MergeRecord {
                provenance,
                prior_entities,
            },
        );
        Ok(merge_id)
    }

    /// Reverse a merge: split the merged entity back into exactly
    /// the entities that existed before it was applied, and drop
    /// the merge from the ledger. Fails if the merge is unknown, or
    /// if a later merge has since touched the entity (unmerge the
    /// later merge first — LIFO over overlapping merges).
    pub fn unmerge(&mut self, merge_id: &str) -> Result<(), ErError> {
        let record = self
            .merges
            .get(merge_id)
            .ok_or_else(|| ErError::UnknownMerge(merge_id.to_string()))?
            .clone();
        let members: BTreeSet<String> = record
            .provenance
            .members
            .iter()
            .cloned()
            .collect();
        // The current entity holding these members must be exactly
        // the merged set — otherwise a later merge entangled it.
        // Both lookups are Some through the public API (apply_merge
        // guarantees non-empty members present in the store); the
        // else branches are typed errors, never panics.
        let Some(first) = members.iter().next() else {
            return Err(ErError::ProvenanceInvalid(
                "merge has no members".into(),
            ));
        };
        let Some(entity_id) = self
            .entities
            .iter()
            .find(|(_, m)| m.contains(first))
            .map(|(id, _)| id.clone())
        else {
            return Err(ErError::ProvenanceInvalid(format!(
                "merge '{merge_id}' members not present in the store"
            )));
        };
        if self.entities[&entity_id] != members {
            return Err(ErError::MergeEntangled(merge_id.to_string()));
        }
        self.entities.remove(&entity_id);
        for prior in &record.prior_entities {
            let id = prior[0].clone();
            self.entities.insert(id, prior.iter().cloned().collect());
        }
        self.merges.remove(merge_id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::{link, Verdict};
    use crate::Model;

    fn records() -> Vec<Record> {
        vec![
            Record::new(
                "r01",
                &[
                    ("first_name", Some("John")),
                    ("surname", Some("Smith")),
                    ("dob", Some("1980-01-15")),
                    ("postcode", Some("SW1A 1AA")),
                ],
            ),
            Record::new(
                "r02",
                &[
                    ("first_name", Some("John")),
                    ("surname", Some("Smith")),
                    ("dob", Some("1980-01-15")),
                    ("postcode", Some("SW1A 1AA")),
                ],
            ),
            Record::new(
                "r03",
                &[
                    ("first_name", Some("Jon")),
                    ("surname", Some("Smith")),
                    ("dob", Some("1980-01-15")),
                    ("postcode", Some("SW1A 1AA")),
                ],
            ),
        ]
    }

    #[test]
    fn provenance_carries_full_evidence_and_verifies() {
        let model = Model::fixture();
        let result = link(&model, &records()).expect("link");
        let cluster = result
            .clusters
            .iter()
            .find(|c| c.members.len() == 2)
            .expect("merged cluster");
        let prov = MergeProvenance::from_linkage(cluster, &result.pairs, &model);
        assert!(prov.verify());
        assert_eq!(prov.members, vec!["r01", "r02"]);
        assert_eq!(prov.edges.len(), 1);
        let edge = &prov.edges[0];
        assert_eq!((edge.left.as_str(), edge.right.as_str()), ("r01", "r02"));
        assert!((edge.total_weight - 19.39854247622422).abs() <= 1e-9);
        assert_eq!(
            edge.agreed_fields,
            vec!["first_name", "surname", "dob", "postcode"]
        );
        assert!(edge.disagreed_fields.is_empty());
        assert!(edge.missing_fields.is_empty());
        assert_eq!(prov.match_threshold, 15.0);
        assert_eq!(prov.review_threshold, 5.0);
        assert_eq!(prov.model_fingerprint, model.fingerprint());

        // Tampering breaks verification.
        let mut tampered = prov.clone();
        tampered.members = vec!["r01".into(), "r03".into()];
        assert!(!tampered.verify());
        let mut tampered2 = prov.clone();
        tampered2.edges[0].total_weight = 0.0;
        assert!(!tampered2.verify());
        // Same content, same id — deterministic.
        let again = MergeProvenance::from_linkage(cluster, &result.pairs, &model);
        assert_eq!(prov.merge_id, again.merge_id);
    }

    #[test]
    fn merge_then_unmerge_restores_singletons() {
        let model = Model::fixture();
        let recs = records();
        let result = link(&model, &recs).expect("link");
        let mut store = EntityStore::from_records(&recs);
        let before = store.entities();
        assert_eq!(before.len(), 3);

        let cluster = result
            .clusters
            .iter()
            .find(|c| c.members.len() == 2)
            .unwrap();
        let prov = MergeProvenance::from_linkage(cluster, &result.pairs, &model);
        let merge_id = store.apply_merge(prov).expect("apply");
        assert_eq!(store.entities().len(), 2);
        assert_eq!(
            store.entity_of("r01").unwrap(),
            vec!["r01".to_string(), "r02".to_string()]
        );
        assert!(store.merge(&merge_id).is_some());

        store.unmerge(&merge_id).expect("unmerge");
        assert_eq!(store.entities(), before);
        assert!(store.merge(&merge_id).is_none());
        assert!(store.merge_ids().is_empty());
    }

    #[test]
    fn overlapping_unmerge_is_lifo_or_it_fails() {
        // Merge {r01,r02}, then merge the resulting entity with r03
        // via a hand-built provenance (r03 is only a possible match
        // in the real run — here we force the overlap to test the
        // entanglement guard, not the classifier).
        let model = Model::fixture();
        let recs = records();
        let result = link(&model, &recs).expect("link");
        let mut store = EntityStore::from_records(&recs);
        let cluster12 = result
            .clusters
            .iter()
            .find(|c| c.members == vec!["r01", "r02"])
            .unwrap();
        let p1 = MergeProvenance::from_linkage(cluster12, &result.pairs, &model);
        let m1 = store.apply_merge(p1).expect("apply m1");

        let cluster123 = Cluster {
            id: "r01".into(),
            members: vec!["r01".into(), "r02".into(), "r03".into()],
        };
        let p2 = MergeProvenance::from_linkage(&cluster123, &result.pairs, &model);
        let m2 = store.apply_merge(p2).expect("apply m2");
        assert_eq!(store.entities().len(), 1);

        // Unmerging m1 while m2 still holds the entity: entangled.
        assert_eq!(store.unmerge(&m1), Err(ErError::MergeEntangled(m1.clone())));
        // LIFO: unmerge m2 first, then m1.
        store.unmerge(&m2).expect("unmerge m2");
        assert_eq!(
            store.entities(),
            vec![vec!["r01".to_string(), "r02".to_string()], vec!["r03".to_string()]]
        );
        store.unmerge(&m1).expect("unmerge m1");
        assert_eq!(store.entities().len(), 3);
    }

    #[test]
    fn apply_merge_refuses_tampered_unknown_and_noop() {
        let model = Model::fixture();
        let recs = records();
        let result = link(&model, &recs).expect("link");
        let mut store = EntityStore::from_records(&recs);
        let cluster = result
            .clusters
            .iter()
            .find(|c| c.members.len() == 2)
            .unwrap();
        let prov = MergeProvenance::from_linkage(cluster, &result.pairs, &model);

        // Tampered provenance is refused.
        let mut bad = prov.clone();
        bad.members = vec!["r01".into(), "r03".into()];
        assert!(matches!(
            store.apply_merge(bad),
            Err(ErError::ProvenanceInvalid(_))
        ));

        // Unknown members are refused.
        let ghost_cluster = Cluster {
            id: "r01".into(),
            members: vec!["r01".into(), "ghost".into()],
        };
        let ghost = MergeProvenance::from_linkage(&ghost_cluster, &result.pairs, &model);
        assert!(matches!(
            store.apply_merge(ghost),
            Err(ErError::UnknownMembers(_))
        ));

        // A merge that changes nothing is refused.
        let singleton = result
            .clusters
            .iter()
            .find(|c| c.members.len() == 1)
            .unwrap();
        let noop = MergeProvenance::from_linkage(singleton, &result.pairs, &model);
        assert!(matches!(
            store.apply_merge(noop),
            Err(ErError::AlreadyMerged(_))
        ));

        // Applying the same merge twice is refused.
        store.apply_merge(prov.clone()).expect("first apply");
        assert!(matches!(
            store.apply_merge(prov),
            Err(ErError::AlreadyMerged(_))
        ));

        // Unmerging an unknown id is refused.
        assert_eq!(
            store.unmerge("nope"),
            Err(ErError::UnknownMerge("nope".into()))
        );
    }

    #[test]
    fn possible_matches_never_produce_merge_edges() {
        // r03 is a possible match vs r01/r02: no merge edge names it.
        let model = Model::fixture();
        let result = link(&model, &records()).expect("link");
        assert!(result
            .pairs
            .iter()
            .any(|p| p.verdict == Verdict::PossibleMatch));
        for cluster in &result.clusters {
            let prov = MergeProvenance::from_linkage(cluster, &result.pairs, &model);
            assert!(prov
                .edges
                .iter()
                .all(|e| e.left != "r03" && e.right != "r03"));
        }
    }
}
