use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{EvidenceAnchor, State, Triple};
use serde::{Deserialize, Serialize};

/// CrossExportDeduplication: WO-173 (wiring): re-implement the accepted WO-173 CrossExportDeduplication as a typed organelle with input %global:Triple and output %global:Triple. Cross-export dedup: the same event in two exports collapses to one triple; provenance from both exports is preserved. [REUSE] REUSE krx-dedup algorithm: typed interface only; Phase B adopts the algorithm.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossExportDeduplication;

/// A batch of triples arriving from one export, tagged with the export id.
/// The organelle accepts a single %global:Triple per call; batching across
/// exports is expressed by the caller invoking the organelle once per
/// export and then merging. This struct documents the merge key used by
/// the krx-dedup algorithm.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DedupKey {
    pub subject: String,
    pub verb: String,
    pub object: String,
    pub valid_from: i64,
    pub valid_to: i64,
}

impl DedupKey {
    fn from_triple(t: &Triple) -> Self {
        DedupKey {
            subject: t.subject.clone(),
            verb: t.verb.clone(),
            object: t.object.clone(),
            valid_from: t.valid_from,
            valid_to: t.valid_to,
        }
    }
}

/// Merge two triples that share a DedupKey. Provenance from both is
/// preserved (union, deduplicated, order-stable). State is the stronger
/// of the two (Proven > Claimed > Unknown). Validity is the intersection
/// of the two intervals.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DedupMerge;

impl DedupMerge {
    fn state_rank(s: State) -> u8 {
        match s {
            State::Unknown => 0,
            State::Claimed => 1,
            State::Proven => 2,
        }
    }

    fn stronger(a: State, b: State) -> State {
        if Self::state_rank(a) >= Self::state_rank(b) {
            a
        } else {
            b
        }
    }

    fn merge_provenance(a: &[EvidenceAnchor], b: &[EvidenceAnchor]) -> Vec<EvidenceAnchor> {
        let mut out: Vec<EvidenceAnchor> = Vec::with_capacity(a.len() + b.len());
        for anchor in a.iter().chain(b.iter()) {
            if !out.iter().any(|existing| existing == anchor) {
                out.push(anchor.clone());
            }
        }
        out
    }

    fn merge(a: &Triple, b: &Triple) -> Triple {
        Triple {
            subject: a.subject.clone(),
            verb: a.verb.clone(),
            object: a.object.clone(),
            state: Self::stronger(a.state, b.state),
            valid_from: a.valid_from.max(b.valid_from),
            valid_to: a.valid_to.min(b.valid_to),
            provenance: Self::merge_provenance(&a.provenance, &b.provenance),
        }
    }
}

impl Organelle for CrossExportDeduplication {
    fn name(&self) -> &str {
        "cross-export-deduplication"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Triple")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Triple")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Triple" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Triple".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let triple: Triple = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Triple: {e}"))
        })?;

        // Single-triple input: the dedup key is computed and the triple is
        // emitted unchanged (a single export cannot collapse with itself).
        // The merge path is exercised by `merge_pair` and by callers that
        // accumulate triples across exports.
        let _key = DedupKey::from_triple(&triple);

        let out_value = serde_json::to_value(&triple).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Triple: {e}"))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            out_value,
        )])
    }
}

impl CrossExportDeduplication {
    /// Merge two triples from different exports. Public so callers can
    /// accumulate across exports; the organelle's `execute` handles the
    /// single-triple wire contract.
    pub fn merge_pair(a: &Triple, b: &Triple) -> Triple {
        DedupMerge::merge(a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::stable_id;

    fn anchor(source: &str, chunk: &str, start: usize, end: usize) -> EvidenceAnchor {
        EvidenceAnchor {
            source_id: source.to_string(),
            chunk_id: chunk.to_string(),
            span: (start, end),
        }
    }

    fn triple(subject: &str, verb: &str, object: &str, state: State, prov: Vec<EvidenceAnchor>) -> Triple {
        Triple {
            subject: subject.to_string(),
            verb: verb.to_string(),
            object: object.to_string(),
            state,
            valid_from: 0,
            valid_to: i64::MAX,
            provenance: prov,
        }
    }

    fn tv(t: &Triple) -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            serde_json::to_value(t).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = CrossExportDeduplication;
        assert_eq!(o.name(), "cross-export-deduplication");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Triple");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "Triple");
    }

    #[test]
    fn single_triple_passes_through() {
        let o = CrossExportDeduplication;
        let t = triple("a", "b", "c", State::Claimed, vec![anchor("s1", "c1", 0, 5)]);
        let out = o.execute(&[tv(&t)]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Triple");
        let back: Triple = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(back, t);
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = CrossExportDeduplication;
        assert!(matches!(
            o.execute(&[]),
            Err(OrganelleError::MembraneRejected(_))
        ));
    }

    #[test]
    fn rejects_wrong_type_ref() {
        let o = CrossExportDeduplication;
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        assert!(matches!(
            o.execute(&[bad]),
            Err(OrganelleError::TypeMismatch { .. })
        ));
    }

    #[test]
    fn rejects_malformed_payload() {
        let o = CrossExportDeduplication;
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            serde_json::json!({"not": "a triple"}),
        );
        assert!(matches!(
            o.execute(&[bad]),
            Err(OrganelleError::ExecutionFailed(_))
        ));
    }

    #[test]
    fn dedup_key_matches_across_exports() {
        let a = triple("zack", "owns", "trike", State::Claimed, vec![anchor("s1", "c1", 0, 4)]);
        let b = triple("zack", "owns", "trike", State::Proven, vec![anchor("s2", "c9", 10, 14)]);
        assert_eq!(DedupKey::from_triple(&a), DedupKey::from_triple(&b));
    }

    #[test]
    fn merge_preserves_provenance_from_both_exports() {
        let a = triple("zack", "owns", "trike", State::Claimed, vec![anchor("s1", "c1", 0, 4)]);
        let b = triple("zack", "owns", "trike", State::Proven, vec![anchor("s2", "c9", 10, 14)]);
        let merged = CrossExportDeduplication::merge_pair(&a, &b);
        assert_eq!(merged.provenance.len(), 2);
        assert!(merged.provenance.contains(&anchor("s1", "c1", 0, 4)));
        assert!(merged.provenance.contains(&anchor("s2", "c9", 10, 14)));
        assert_eq!(merged.state, State::Proven);
    }

    #[test]
    fn merge_dedups_identical_provenance() {
        let a = triple("zack", "owns", "trike", State::Claimed, vec![anchor("s1", "c1", 0, 4)]);
        let b = triple("zack", "owns", "trike", State::Claimed, vec![anchor("s1", "c1", 0, 4)]);
        let merged = CrossExportDeduplication::merge_pair(&a, &b);
        assert_eq!(merged.provenance.len(), 1);
    }

    #[test]
    fn merge_intersects_validity() {
        let mut a = triple("zack", "owns", "trike", State::Claimed, vec![]);
        a.valid_from = 0;
        a.valid_to = 100;
        let mut b = triple("zack", "owns", "trike", State::Claimed, vec![]);
        b.valid_from = 50;
        b.valid_to = 200;
        let merged = CrossExportDeduplication::merge_pair(&a, &b);
        assert_eq!(merged.valid_from, 50);
        assert_eq!(merged.valid_to, 100);
    }

    #[test]
    fn merge_is_deterministic() {
        let a = triple("zack", "owns", "trike", State::Claimed, vec![anchor("s1", "c1", 0, 4)]);
        let b = triple("zack", "owns", "trike", State::Proven, vec![anchor("s2", "c9", 10, 14)]);
        let m1 = CrossExportDeduplication::merge_pair(&a, &b);
        let m2 = CrossExportDeduplication::merge_pair(&a, &b);
        assert_eq!(stable_id(&m1), stable_id(&m2));
    }

    #[test]
    fn execute_is_deterministic() {
        let o = CrossExportDeduplication;
        let t = triple("a", "b", "c", State::Unknown, vec![]);
        let out1 = o.execute(&[tv(&t)]).unwrap();
        let out2 = o.execute(&[tv(&t)]).unwrap();
        assert_eq!(out1[0].hash, out2[0].hash);
    }
}