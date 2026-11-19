//! Mapper functions: explicit, tested shape translation for the
//! extract stage (phases 6–8).
//!
//! Divergences the stage owns (the wiring units are factory-generated
//! "Do not hand-edit" and are NEVER edited):
//!
//! 1. **u6 phase 6 (WO-075) emits triples in HashMap order.**
//!    ContradictionDetection groups triples in a `std::collections::
//!    HashMap` and iterates it, so its output triple order is
//!    randomized per process. The stage re-sorts triples
//!    deterministically after u6 (`sort_triples_deterministically`)
//!    so run output is byte-stable across processes.
//! 2. **u3 phase 6 (WO-072) is a passthrough.** It cannot apply the
//!    triple rule: its input is an `Extraction`, which carries no
//!    text. The triple rule lives in u1 (WO-070), which has the chunk
//!    text. The stage still calls u3 (wire completeness) and records
//!    that it transforms nothing.
//! 3. **u3 phase 7 (WO-082) smuggles its report in an extra field.**
//!    CandidateScoring returns an Entity plus a `"scoring"` JSON
//!    field (`{entity_id, canonical_name, scores: [{left, right,
//!    similarity}]}`). Deserializing to `Entity` drops it, so the
//!    stage extracts it first (`extract_scoring_report`) and records
//!    it in the run receipt.
//! 4. **u4 phase 7 (WO-083) rejects alias-less entities.** Its
//!    "score" is simulated from alias count (0.6 with no aliases,
//!    0.98 with aliases) against versioned thresholds (auto-merge
//!    0.95, review 0.70) — so an entity with no aliases scores 0.6
//!    and ERRORS. Phase-6 mentions are single words, so flow-derived
//!    entities have no aliases and ALL reject at u4. Measured
//!    composition fact, recorded not fixed: the flow quarantines them
//!    with the reason. Entities with aliases (multi-word mentions)
//!    pass; the u4 pass path is tested directly with a hand-built
//!    multi-word entity.
//! 5. **u5 phase 7 (WO-084) takes a wrapper, not an Entity.** Its
//!    declared input is `%global:Entity` but it deserializes a
//!    `CanonicalEntityAssignmentInput` (`{candidates: [Entity...]}`)
//!    — a bare Entity fails. The stage builds the wrapper
//!    (`entities_to_canonical_input`) from each merge group.
//! 6. **u7 phase 7 (WO-086) is a repair op, not a pipeline step.** It
//!    errors for any entity with empty `merged_from`, and splitting
//!    every merged entity would undo u5. The flow calls it only for
//!    entity ids listed in `ExtractConfig.split_entity_ids`.
//! 7. **u8 phase 7 (WO-087) reports constant metrics.** Precision
//!    0.95 / recall 0.88 are hardcoded, not measured against labeled
//!    fixtures. The stage wires the Batch and records that the
//!    metrics are constants.
//! 8. **u3 phase 8 (WO-092) smuggles its report in extra fields.**
//!    SourceAuthority returns a Triple plus `authority_rank`,
//!    `source_id`, `conflicts`, `report_id`, `report`. The stage
//!    extracts the annotation (`extract_authority_report`) before
//!    deserializing to `Triple`.
//! 9. **u5 phase 8 (WO-094) computes its verdict but does not emit
//!    it.** ProvenanceVerification recomputes the anchor chain and
//!    returns the triple unchanged; the `ProvenanceReport` is
//!    dropped. The stage mirrors the unit's recomputation
//!    (`verify_provenance`) to get the verdict for the receipt.
//!    Phase B verdict: WO-094 is MISCLASSIFIED → NEW — the proof
//!    ledger's `envelope::verify` verifies sealed receipt envelopes
//!    (authority sig, payload_hash, seal) and `wsign::verify_file`
//!    verifies Ed25519 file signatures; neither recomputes
//!    evidence-anchor digests or validates a triple's provenance
//!    chain. See INTEGRATION-NOTE.md §6.
//! 10. **u1 phase 8's is_a triples have no provenance anchors.**
//!     BitemporalSemantics emits triples with empty `provenance`,
//!     which WO-094's rule (`verified` requires non-empty anchors)
//!     cannot verify. The stage records these as
//!     `DerivedNoAnchors` — the check is inapplicable to a derived
//!     triple, not failed — and keeps them, with the entity id as
//!     their provenance basis. Anchor-bearing (extraction) triples
//!     that fail verification ARE quarantined.

use organelle_contracts::{Entity, EvidenceAnchor, Extraction, Triple};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// sha256 hex of raw bytes (D1).
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Mapper 1 — sort an extraction's triples into a deterministic order
/// (subject, verb, object, valid_from, valid_to) after u6 phase 6,
/// whose HashMap iteration randomizes triple order per process.
/// Idempotent; entities and evidence keep their order (u6 does not
/// touch them).
pub fn sort_triples_deterministically(extraction: &Extraction) -> Extraction {
    let mut out = extraction.clone();
    out.triples.sort_by(|a, b| {
        (&a.subject, &a.verb, &a.object, a.valid_from, a.valid_to)
            .cmp(&(&b.subject, &b.verb, &b.object, b.valid_from, b.valid_to))
    });
    out
}

/// One pairwise similarity score, as u3 phase 7 reports it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairScore {
    pub left: String,
    pub right: String,
    pub similarity: f64,
}

/// u3 phase 7's scoring report (the extra `"scoring"` field).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoringReport {
    pub entity_id: String,
    pub canonical_name: String,
    pub scores: Vec<PairScore>,
}

/// Mapper 2 — extract u3 phase 7's `"scoring"` report from the raw
/// output Value before it is deserialized to `Entity` (which would
/// drop the extra field). None when the field is absent (not a u3
/// output) or malformed.
pub fn extract_scoring_report(value: &Value) -> Option<ScoringReport> {
    let v = value.get("scoring")?;
    serde_json::from_value(v.clone()).ok()
}

/// Mapper 3 — build u5 phase 7's input wrapper from a merge group:
/// `{candidates: [Entity...]}`. The first candidate is the primary
/// (its id and canonical name win); the caller orders the group.
pub fn entities_to_canonical_input(candidates: &[Entity]) -> Value {
    serde_json::json!({ "candidates": candidates })
}

/// One recorded conflict rule, as u3 phase 8 reports it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConflictRule {
    pub subject: String,
    pub verb: String,
    pub object: String,
    pub winner_source: String,
    pub winner_rank: i64,
    pub loser_source: String,
    pub loser_rank: i64,
    pub reason: String,
}

/// u3 phase 8's authority annotation (the extra fields on its Triple
/// output).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthorityReport {
    pub authority_rank: i64,
    pub source_id: String,
    pub conflicts: Vec<ConflictRule>,
    pub report_id: String,
}

/// Mapper 4 — extract u3 phase 8's authority annotation from the raw
/// output Value before it is deserialized to `Triple`. None when the
/// fields are absent (not a u3 output) or malformed.
pub fn extract_authority_report(value: &Value) -> Option<AuthorityReport> {
    let rank = value.get("authority_rank")?.as_i64()?;
    let source_id = value.get("source_id")?.as_str()?.to_string();
    let conflicts = value
        .get("conflicts")
        .and_then(|v| serde_json::from_value(v.clone()).ok())?;
    let report_id = value.get("report_id")?.as_str()?.to_string();
    Some(AuthorityReport { authority_rank: rank, source_id, conflicts, report_id })
}

/// The provenance verdict for one triple, mirroring WO-094's
/// `recompute_chain` (phase-8 u5, private — the stage re-implements
/// its formula verbatim because the unit does not emit the report).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProvenanceVerdict {
    /// Anchors recompute and the interval is valid.
    Verified { chain_digest: String, anchor_count: usize },
    /// No anchors, or the interval is inverted.
    Unverified { reason: String },
}

/// WO-094's anchor digest, verbatim: sha256 over
/// `source_id NUL chunk_id NUL span.0 LE-u64 span.1 LE-u64`.
pub fn anchor_digest(a: &EvidenceAnchor) -> String {
    let mut h = Sha256::new();
    h.update(a.source_id.as_bytes());
    h.update(b"\x00");
    h.update(a.chunk_id.as_bytes());
    h.update(b"\x00");
    h.update(a.span.0.to_le_bytes());
    h.update(a.span.1.to_le_bytes());
    format!("{:x}", h.finalize())
}

/// Mapper 5 — mirror of WO-094's `recompute_chain`: hash each anchor,
/// chain the digests (sha256 over the concatenated hex digests),
/// verify. `verified` iff anchors are non-empty, every digest is 64
/// hex chars, and `valid_from <= valid_to`. The unit's own tests pin
/// the same properties (determinism, order sensitivity, empty →
/// unverified); this mirror carries the same property tests below.
pub fn verify_provenance(triple: &Triple) -> ProvenanceVerdict {
    let mut chain = Sha256::new();
    let mut count = 0;
    let mut all_64 = true;
    for a in &triple.provenance {
        let digest = anchor_digest(a);
        if digest.len() != 64 {
            all_64 = false;
        }
        chain.update(digest.as_bytes());
        count += 1;
    }
    let chain_digest = format!("{:x}", chain.finalize());
    if count == 0 {
        return ProvenanceVerdict::Unverified { reason: "no provenance anchors".to_string() };
    }
    if !all_64 {
        return ProvenanceVerdict::Unverified { reason: "anchor digest not 64 hex".to_string() };
    }
    if triple.valid_from > triple.valid_to {
        return ProvenanceVerdict::Unverified {
            reason: "valid_from > valid_to (empty validity interval)".to_string(),
        };
    }
    ProvenanceVerdict::Verified { chain_digest, anchor_count: count }
}

/// Mapper 6 — group entities into merge groups by case-insensitive
/// canonical name (the same key u1 phase 7 groups mentions by),
/// preserving first-seen group order. Each group is one u5 call.
pub fn group_entities_by_canonical_key(entities: &[Entity]) -> Vec<Vec<Entity>> {
    let mut groups: Vec<(String, Vec<Entity>)> = Vec::new();
    for e in entities {
        let key = e.canonical_name.to_lowercase();
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, g)) => g.push(e.clone()),
            None => groups.push((key, vec![e.clone()])),
        }
    }
    groups.into_iter().map(|(_, g)| g).collect()
}

/// Mapper 7 — parse a fan-out adapter result into entities. Null is a
/// legitimate empty vec here: u1 phase 7 returns zero outputs for an
/// extraction with no mentions.
pub fn parse_entity_fanout(value: &Value) -> Result<Vec<Entity>, String> {
    match value {
        Value::Null => Ok(vec![]),
        Value::Array(items) => items
            .iter()
            .map(|v| {
                serde_json::from_value(v.clone())
                    .map_err(|e| format!("fan-out item is not an Entity: {e}"))
            })
            .collect(),
        single => Ok(vec![serde_json::from_value(single.clone())
            .map_err(|e| format!("fan-out output is not an Entity: {e}") )?]),
    }
}

/// Mapper 8 — parse a fan-out adapter result into triples. Null is an
/// error here: u7 phase 7 returns >= 1 part whenever it succeeds
/// (it errors on empty `merged_from` instead of returning nothing).
pub fn parse_triple_fanout(value: &Value) -> Result<Vec<Triple>, String> {
    match value {
        Value::Null => {
            Err("triple fan-out returned null (expected >= 1 triple)".to_string())
        }
        Value::Array(items) => items
            .iter()
            .map(|v| {
                serde_json::from_value(v.clone())
                    .map_err(|e| format!("fan-out item is not a Triple: {e}"))
            })
            .collect(),
        single => Ok(vec![serde_json::from_value(single.clone())
            .map_err(|e| format!("fan-out output is not a Triple: {e}") )?]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::{EntityMention, EvidenceAnchor, State};

    fn triple(subject: &str, verb: &str, object: &str) -> Triple {
        Triple {
            subject: subject.into(),
            verb: verb.into(),
            object: object.into(),
            state: State::Claimed,
            valid_from: 0,
            valid_to: i64::MAX,
            provenance: vec![],
        }
    }

    fn extraction_with(triples: Vec<Triple>) -> Extraction {
        Extraction {
            extraction_id: "e1".into(),
            chunk_id: "c1".into(),
            entities: vec![],
            triples,
            extractor_id: "rules/1.0".into(),
            evidence: vec![],
        }
    }

    fn anchor(source: &str, chunk: &str, span: (usize, usize)) -> EvidenceAnchor {
        EvidenceAnchor {
            source_id: source.into(),
            chunk_id: chunk.into(),
            span,
        }
    }

    #[test]
    fn sort_triples_is_deterministic_and_idempotent() {
        let e = extraction_with(vec![
            triple("Zack", "owns", "trike"),
            triple("Alice", "is", "tall"),
            triple("Zack", "has", "bike"),
        ]);
        let sorted = sort_triples_deterministically(&e);
        let subjects: Vec<&str> =
            sorted.triples.iter().map(|t| t.subject.as_str()).collect();
        assert_eq!(subjects, vec!["Alice", "Zack", "Zack"]);
        assert_eq!(sorted.triples[1].verb, "has");
        assert_eq!(sorted.triples[2].verb, "owns");
        // Idempotent.
        assert_eq!(sort_triples_deterministically(&sorted), sorted);
        // The original is untouched.
        assert_eq!(e.triples[0].subject, "Zack");
    }

    #[test]
    fn scoring_report_extracts_and_absent_is_none() {
        let v = serde_json::json!({
            "entity_id": "ent1",
            "canonical_name": "Alice Smith",
            "aliases": ["Alicia Smith"],
            "merged_from": [],
            "scoring": {
                "entity_id": "ent1",
                "canonical_name": "Alice Smith",
                "scores": [
                    {"left": "Alice Smith", "right": "Alicia Smith", "similarity": 0.8333333333333334}
                ]
            }
        });
        let r = extract_scoring_report(&v).unwrap();
        assert_eq!(r.scores.len(), 1);
        assert!((r.scores[0].similarity - 0.8333333333333334).abs() < 1e-9);
        // Plain Entity (no scoring field) -> None.
        let plain = serde_json::json!({
            "entity_id": "ent1", "canonical_name": "X", "aliases": [], "merged_from": []
        });
        assert!(extract_scoring_report(&plain).is_none());
    }

    #[test]
    fn canonical_input_wrapper_shape() {
        let e = Entity {
            entity_id: "e1".into(),
            canonical_name: "Zack".into(),
            aliases: vec![],
            merged_from: vec![],
        };
        let v = entities_to_canonical_input(&[e]);
        assert_eq!(v["candidates"].as_array().unwrap().len(), 1);
        assert_eq!(v["candidates"][0]["canonical_name"], "Zack");
        // A bare Entity is NOT the wrapper (u5 would fail to deserialize).
        let bare = serde_json::json!({
            "entity_id": "e1", "canonical_name": "Zack", "aliases": [], "merged_from": []
        });
        assert!(bare.get("candidates").is_none());
    }

    #[test]
    fn authority_report_extracts_and_absent_is_none() {
        let v = serde_json::json!({
            "subject": "Zack", "verb": "owns", "object": "trike",
            "state": "claimed", "valid_from": 0, "valid_to": i64::MAX,
            "provenance": [],
            "authority_rank": 742,
            "source_id": "src-a",
            "conflicts": [],
            "report_id": "r1",
            "report": {}
        });
        let r = extract_authority_report(&v).unwrap();
        assert_eq!(r.authority_rank, 742);
        assert_eq!(r.source_id, "src-a");
        assert_eq!(r.report_id, "r1");
        assert!(r.conflicts.is_empty());
        let plain = serde_json::json!({
            "subject": "Zack", "verb": "owns", "object": "trike",
            "state": "claimed", "valid_from": 0, "valid_to": 1, "provenance": []
        });
        assert!(extract_authority_report(&plain).is_none());
    }

    #[test]
    fn anchor_digest_is_deterministic_and_span_sensitive() {
        let a = anchor("s1", "c1", (0, 5));
        assert_eq!(anchor_digest(&a), anchor_digest(&a));
        assert_eq!(anchor_digest(&a).len(), 64);
        let mut b = a.clone();
        b.span = (0, 6);
        assert_ne!(anchor_digest(&a), anchor_digest(&b));
    }

    #[test]
    fn provenance_verdict_properties_mirror_wo094() {
        // Verified: anchors present, valid interval.
        let t = triple("Zack", "owns", "trike");
        let mut t1 = t.clone();
        t1.provenance = vec![anchor("s1", "c1", (0, 5))];
        let v1 = verify_provenance(&t1);
        assert!(matches!(v1, ProvenanceVerdict::Verified { anchor_count: 1, .. }));
        // Deterministic.
        assert_eq!(verify_provenance(&t1), v1);
        // Order-sensitive chain digest.
        let mut t2 = t.clone();
        t2.provenance = vec![anchor("s1", "c1", (0, 5)), anchor("s2", "c2", (5, 10))];
        let mut t3 = t.clone();
        t3.provenance = vec![anchor("s2", "c2", (5, 10)), anchor("s1", "c1", (0, 5))];
        assert_ne!(verify_provenance(&t2), verify_provenance(&t3));
        // Empty anchors -> unverified.
        assert!(matches!(
            verify_provenance(&t),
            ProvenanceVerdict::Unverified { .. }
        ));
        // Inverted interval -> unverified.
        let mut t4 = t1.clone();
        t4.valid_from = 10;
        t4.valid_to = 5;
        assert!(matches!(
            verify_provenance(&t4),
            ProvenanceVerdict::Unverified { .. }
        ));
    }

    #[test]
    fn grouping_preserves_first_seen_order() {
        let ent = |id: &str, name: &str| Entity {
            entity_id: id.into(),
            canonical_name: name.into(),
            aliases: vec![],
            merged_from: vec![],
        };
        let groups = group_entities_by_canonical_key(&[
            ent("1", "Zack"),
            ent("2", "Alice"),
            ent("3", "zack"),
            ent("4", "Bob"),
        ]);
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].len(), 2); // Zack + zack
        assert_eq!(groups[0][0].entity_id, "1");
        assert_eq!(groups[1][0].canonical_name, "Alice");
        assert_eq!(groups[2][0].canonical_name, "Bob");
    }

    #[test]
    fn entity_fanout_null_is_empty_array_is_many() {
        assert!(parse_entity_fanout(&Value::Null).unwrap().is_empty());
        let e = serde_json::json!({
            "entity_id": "e1", "canonical_name": "Zack", "aliases": [], "merged_from": []
        });
        assert_eq!(parse_entity_fanout(&e).unwrap().len(), 1);
        let arr = Value::Array(vec![e.clone(), e]);
        assert_eq!(parse_entity_fanout(&arr).unwrap().len(), 2);
    }

    #[test]
    fn triple_fanout_null_is_error() {
        assert!(parse_triple_fanout(&Value::Null).is_err());
        let t = serde_json::to_value(triple("a", "b", "c")).unwrap();
        assert_eq!(parse_triple_fanout(&t).unwrap().len(), 1);
    }

    #[test]
    fn mention_spans_survive_extraction_shape() {
        // Sanity: the Extraction shape the mappers assume.
        let e = Extraction {
            extraction_id: "e1".into(),
            chunk_id: "c1".into(),
            entities: vec![EntityMention { text: "Zack".into(), span: (0, 4), entity_id: None }],
            triples: vec![triple("Zack", "owns", "trike")],
            extractor_id: "rules/1.0".into(),
            evidence: vec![anchor("s1", "c1", (0, 4))],
        };
        let sorted = sort_triples_deterministically(&e);
        assert_eq!(sorted.entities.len(), 1);
        assert_eq!(sorted.evidence.len(), 1);
    }
}
