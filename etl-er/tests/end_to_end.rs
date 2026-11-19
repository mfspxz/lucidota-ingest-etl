//! End-to-end: link the shared fixture, apply every merge the run
//! proposes, verify the entity partition matches the clusters, then
//! unmerge everything and verify the singletons come back exactly.
//!
//! This is the pipeline shape a CHIMNEY stage would run: `link` →
//! provenance per cluster → `EntityStore::apply_merge` → later,
//! `unmerge` on audit. Possible matches are held, never applied.

use etl_er::{link, EntityStore, MergeProvenance, Model, Record, Verdict};
use std::path::Path;

fn fixture_records() -> Vec<Record> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("splink")
        .join("records.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("read records.json"))
        .expect("parse records.json")
}

#[test]
fn link_apply_unmerge_round_trip() {
    let records = fixture_records();
    let model = Model::fixture();
    let result = link(&model, &records).expect("link fixture");

    // 10 candidate pairs; 3 matches, 6 held for review, 1 non-match.
    assert_eq!(result.pairs.len(), 10);
    assert_eq!(result.held.len(), 6);
    assert!(result
        .held
        .iter()
        .all(|p| p.verdict == Verdict::PossibleMatch));

    let mut store = EntityStore::from_records(&records);
    let singletons = store.entities();
    assert_eq!(singletons.len(), 10);

    // Apply one merge per multi-member cluster.
    let mut merge_ids = Vec::new();
    for cluster in &result.clusters {
        if cluster.members.len() < 2 {
            continue;
        }
        let prov = MergeProvenance::from_linkage(cluster, &result.pairs, &model);
        assert!(prov.verify(), "provenance must verify before apply");
        merge_ids.push(store.apply_merge(prov).expect("apply merge"));
    }
    assert_eq!(merge_ids.len(), 3, "three multi-member clusters");

    // The entity partition is exactly the linkage clusters.
    let expected: Vec<Vec<String>> = result
        .clusters
        .iter()
        .map(|c| c.members.clone())
        .collect();
    assert_eq!(store.entities(), expected);

    // Every held pair's records are still in DIFFERENT entities —
    // the review queue never merged anything.
    for held in &result.held {
        let left_entity = store.entity_of(&held.left).unwrap();
        let right_entity = store.entity_of(&held.right).unwrap();
        assert_ne!(
            left_entity, right_entity,
            "held pair {}-{} ended up in one entity",
            held.left, held.right
        );
    }

    // Unmerge everything (reverse order) and the singletons return.
    for merge_id in merge_ids.iter().rev() {
        store.unmerge(merge_id).expect("unmerge");
    }
    assert_eq!(store.entities(), singletons);
    assert!(store.merge_ids().is_empty());
}

#[test]
fn merge_provenance_is_auditable_json() {
    // A merge's provenance serialises to JSON carrying the full
    // evidence — this is what a receipt would embed.
    let records = fixture_records();
    let model = Model::fixture();
    let result = link(&model, &records).expect("link fixture");
    let cluster = result
        .clusters
        .iter()
        .find(|c| c.members == vec!["r01", "r02"])
        .expect("r01/r02 cluster");
    let prov = MergeProvenance::from_linkage(cluster, &result.pairs, &model);
    let json = serde_json::to_value(&prov).expect("serialise provenance");
    assert_eq!(json["members"], serde_json::json!(["r01", "r02"]));
    assert_eq!(json["edges"].as_array().unwrap().len(), 1);
    assert_eq!(
        json["edges"][0]["agreed_fields"],
        serde_json::json!(["first_name", "surname", "dob", "postcode"])
    );
    assert_eq!(json["match_threshold"], serde_json::json!(15.0));
    assert_eq!(json["review_threshold"], serde_json::json!(5.0));
    assert_eq!(json["model_fingerprint"], serde_json::json!(model.fingerprint()));
    assert!(!json["merge_id"].as_str().unwrap().is_empty());
    // And it round-trips through JSON with verification intact.
    let back: MergeProvenance =
        serde_json::from_value(json).expect("deserialise provenance");
    assert_eq!(back, prov);
    assert!(back.verify());
}
