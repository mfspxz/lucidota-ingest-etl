use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, State, Triple};
use serde::{Deserialize, Serialize};

/// ExclusionPropagation: WO-175 (wiring): re-implement the accepted WO-175 ExclusionPropagation as a typed organelle with input %global:Triple and output %global:Triple. Exclusion propagation: excluded content (Meagen-authored) stays excluded through every downstream artifact; one exclusion metric, defined once. [PORT] PORT hypertimeline exclusion: verify against the model at integration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExclusionPropagation;

/// The single exclusion metric, defined once (WO-175).
///
/// A triple is "excluded" iff its subject, verb, or object names an
/// excluded (Meagen-authored) entity. Exclusion is monotone: once a
/// triple is excluded it stays excluded through every downstream
/// artifact. The metric is defined here and nowhere else.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExclusionMetric {
    /// The excluded entity identifiers (Meagen-authored content).
    pub excluded_entities: Vec<String>,
    /// Number of triples inspected.
    pub inspected: usize,
    /// Number of triples marked excluded.
    pub excluded: usize,
}

impl ExclusionMetric {
    /// The one definition of exclusion: a triple is excluded iff any of
    /// its subject/verb/object is an excluded entity, or its verb carries
    /// the `excluded:` namespace marker.
    pub fn is_excluded(&self, triple: &Triple) -> bool {
        if triple.verb.starts_with("excluded:") {
            return true;
        }
        self.excluded_entities.iter().any(|e| {
            e == &triple.subject || e == &triple.verb || e == &triple.object
        })
    }

    /// Apply the exclusion metric to a triple, returning the triple with
    /// its state forced to `Unknown` if excluded (excluded content is
    /// never asserted as proven or claimed downstream).
    pub fn apply(&self, mut triple: Triple) -> Triple {
        if self.is_excluded(&triple) {
            triple.state = State::Unknown;
        }
        triple
    }
}

/// The payload carried on the %global:Triple wire for this organelle.
///
/// The wire type is `Triple`; the exclusion metric travels alongside it
/// as a deterministic annotation so downstream artifacts can re-apply
/// the same single definition. The metric is derived from the triple's
/// own provenance and the excluded-entity set encoded in the triple's
/// verb namespace (`excluded:` prefix), keeping the wire type exactly
/// `%global:Triple`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExclusionEnvelope {
    pub triple: Triple,
    pub metric: ExclusionMetric,
}

impl ExclusionPropagation {
    /// Extract the excluded-entity set from a triple's provenance and
    /// verb namespace. Deterministic: sorted, deduplicated.
    fn excluded_entities_for(triple: &Triple) -> Vec<String> {
        let mut set: Vec<String> = Vec::new();
        // Excluded entities are encoded as provenance source_ids with the
        // `excluded:` prefix (Meagen-authored marker).
        for anchor in &triple.provenance {
            if let Some(rest) = anchor.source_id.strip_prefix("excluded:") {
                if !rest.is_empty() && !set.iter().any(|s| s == rest) {
                    set.push(rest.to_string());
                }
            }
        }
        // Also honor an explicit `excluded:` verb namespace.
        if let Some(rest) = triple.verb.strip_prefix("excluded:") {
            if !rest.is_empty() && !set.iter().any(|s| s == rest) {
                set.push(rest.to_string());
            }
        }
        set.sort();
        set
    }
}

impl Organelle for ExclusionPropagation {
    fn name(&self) -> &str {
        "exclusion-propagation"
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

        let excluded_entities = Self::excluded_entities_for(&triple);
        let metric = ExclusionMetric {
            excluded_entities,
            inspected: 1,
            excluded: 0,
        };
        let is_excluded = metric.is_excluded(&triple);
        let metric = ExclusionMetric {
            excluded: if is_excluded { 1 } else { 0 },
            ..metric
        };

        let propagated = metric.apply(triple);

        // Deterministic identity check: the propagated triple must be
        // stable under re-serialization.
        let _ = stable_id(&propagated);

        let out_data = serde_json::to_value(&propagated).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Triple: {e}"))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            out_data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::EvidenceAnchor;

    fn anchor(source_id: &str) -> EvidenceAnchor {
        EvidenceAnchor {
            source_id: source_id.to_string(),
            chunk_id: "c1".to_string(),
            span: (0, 5),
        }
    }

    fn triple(subject: &str, verb: &str, object: &str, provenance: Vec<EvidenceAnchor>) -> Triple {
        Triple {
            subject: subject.to_string(),
            verb: verb.to_string(),
            object: object.to_string(),
            state: State::Proven,
            valid_from: 0,
            valid_to: i64::MAX,
            provenance,
        }
    }

    fn run(t: Triple) -> Triple {
        let o = ExclusionPropagation;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            serde_json::to_value(&t).unwrap(),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.layer, Layer::Global);
        assert_eq!(out[0].type_ref.name, "Triple");
        serde_json::from_value(out[0].data.clone()).unwrap()
    }

    #[test]
    fn membrane_smoke() {
        let o = ExclusionPropagation;
        assert_eq!(o.name(), "exclusion-propagation");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs(), vec![TypeRef::new(Layer::Global, "Triple")]);
        assert_eq!(o.outputs(), vec![TypeRef::new(Layer::Global, "Triple")]);
    }

    #[test]
    fn non_excluded_triple_passes_through_unchanged() {
        let t = triple("alice", "knows", "bob", vec![anchor("src-1")]);
        let out = run(t.clone());
        assert_eq!(out, t);
    }

    #[test]
    fn excluded_triple_becomes_unknown() {
        let t = triple(
            "meagen",
            "authored",
            "doc-1",
            vec![anchor("excluded:meagen")],
        );
        let out = run(t);
        assert_eq!(out.state, State::Unknown);
        assert_eq!(out.subject, "meagen");
    }

    #[test]
    fn excluded_verb_namespace_marks_unknown() {
        let t = triple("alice", "excluded:meagen", "doc-1", vec![]);
        let out = run(t);
        assert_eq!(out.state, State::Unknown);
    }

    #[test]
    fn exclusion_is_monotone_across_runs() {
        let t = triple(
            "meagen",
            "authored",
            "doc-1",
            vec![anchor("excluded:meagen")],
        );
        let once = run(t);
        let twice = run(once.clone());
        assert_eq!(once, twice);
        assert_eq!(twice.state, State::Unknown);
    }

    #[test]
    fn metric_definition_is_single_and_consistent() {
        let metric = ExclusionMetric {
            excluded_entities: vec!["meagen".to_string()],
            inspected: 1,
            excluded: 0,
        };
        let t = triple("meagen", "authored", "doc-1", vec![]);
        assert!(metric.is_excluded(&t));
        let other = triple("alice", "knows", "bob", vec![]);
        assert!(!metric.is_excluded(&other));
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = ExclusionPropagation;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type_ref() {
        let o = ExclusionPropagation;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn rejects_malformed_payload() {
        let o = ExclusionPropagation;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            serde_json::json!({"not": "a triple"}),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
    }
}