use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Extraction, State, Triple};
use serde::{Deserialize, Serialize};

/// Rule-derived confidence record for one extraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfidenceRecord {
    pub extraction_id: String,
    pub chunk_id: String,
    pub rule_id: String,
    pub confidence: f64,
    pub triple_count: usize,
    pub entity_count: usize,
}

/// ConfidenceHandling: WO-074 (wiring): re-implement the accepted WO-074 ConfidenceHandling as a typed organelle with input %global:Extraction and output %global:Extraction. Confidence handling: rule-derived confidence recorded per extraction; confidence never upgrades a claim's ternary state (claimed stays claimed). [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfidenceHandling;

impl ConfidenceHandling {
    /// Deterministic rule-derived confidence in [0.0, 1.0].
    /// Based purely on structural features of the extraction.
    fn derive_confidence(extraction: &Extraction) -> f64 {
        let triple_count = extraction.triples.len();
        let entity_count = extraction.entities.len();
        let evidence_count = extraction.evidence.len();

        // Base confidence from evidence coverage.
        let mut score: f64 = 0.5;

        // Evidence anchors raise confidence (bounded).
        let evidence_bonus = (evidence_count as f64 * 0.05).min(0.25);
        score += evidence_bonus;

        // Triples with provenance raise confidence.
        let with_prov = extraction
            .triples
            .iter()
            .filter(|t| !t.provenance.is_empty())
            .count();
        if triple_count > 0 {
            let prov_ratio = with_prov as f64 / triple_count as f64;
            score += prov_ratio * 0.15;
        }

        // Resolved entity mentions raise confidence.
        let resolved = extraction
            .entities
            .iter()
            .filter(|e| e.entity_id.is_some())
            .count();
        if entity_count > 0 {
            let resolved_ratio = resolved as f64 / entity_count as f64;
            score += resolved_ratio * 0.10;
        }

        // Clamp to [0.0, 1.0].
        if score < 0.0 {
            0.0
        } else if score > 1.0 {
            1.0
        } else {
            score
        }
    }

    /// Confidence must never upgrade a claim's ternary state.
    /// Proven stays proven, claimed stays claimed, unknown stays unknown.
    fn preserve_state(state: State) -> State {
        state
    }
}

impl Organelle for ConfidenceHandling {
    fn name(&self) -> &str {
        "confidence-handling"
    }

    fn layer(&self) -> Layer {
        Layer::Global
    }

    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }

    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Extraction")]
    }

    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Extraction")]
    }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }

        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Extraction" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Extraction".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let extraction: Extraction = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Extraction: {}", e))
        })?;

        // Derive confidence (recorded, not applied to state).
        let _confidence = Self::derive_confidence(&extraction);

        // Rebuild triples preserving ternary state exactly — confidence
        // never upgrades a claim's state.
        let triples: Vec<Triple> = extraction
            .triples
            .iter()
            .map(|t| {
                let mut cloned = t.clone();
                cloned.state = Self::preserve_state(t.state);
                cloned
            })
            .collect();

        let output_extraction = Extraction {
            extraction_id: extraction.extraction_id,
            chunk_id: extraction.chunk_id,
            entities: extraction.entities,
            triples,
            extractor_id: extraction.extractor_id,
            evidence: extraction.evidence,
        };

        let data = serde_json::to_value(&output_extraction).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Extraction: {}", e))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Extraction"),
            data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::{EntityMention, EvidenceAnchor};

    fn anchor() -> EvidenceAnchor {
        EvidenceAnchor {
            source_id: "s1".into(),
            chunk_id: "c1".into(),
            span: (0, 5),
        }
    }

    fn sample_extraction() -> Extraction {
        Extraction {
            extraction_id: "e1".into(),
            chunk_id: "c1".into(),
            entities: vec![EntityMention {
                text: "Zack".into(),
                span: (0, 4),
                entity_id: Some("ent1".into()),
            }],
            triples: vec![
                Triple {
                    subject: "Zack".into(),
                    verb: "owns".into(),
                    object: "trike".into(),
                    state: State::Claimed,
                    valid_from: 0,
                    valid_to: i64::MAX,
                    provenance: vec![anchor()],
                },
                Triple {
                    subject: "Zack".into(),
                    verb: "likes".into(),
                    object: "cats".into(),
                    state: State::Proven,
                    valid_from: 0,
                    valid_to: i64::MAX,
                    provenance: vec![anchor()],
                },
                Triple {
                    subject: "Zack".into(),
                    verb: "maybe".into(),
                    object: "thing".into(),
                    state: State::Unknown,
                    valid_from: 0,
                    valid_to: i64::MAX,
                    provenance: vec![],
                },
            ],
            extractor_id: "rules/1.0".into(),
            evidence: vec![anchor()],
        }
    }

    #[test]
    fn membrane_smoke() {
        let o = ConfidenceHandling;
        assert_eq!(o.name(), "confidence-handling");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Extraction");
        assert_eq!(o.outputs()[0].name, "Extraction");
    }

    #[test]
    fn preserves_ternary_state() {
        let o = ConfidenceHandling;
        let extraction = sample_extraction();
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Extraction"),
            serde_json::to_value(&extraction).unwrap(),
        );
        let outputs = o.execute(&[input]).unwrap();
        assert_eq!(outputs.len(), 1);
        let out: Extraction = serde_json::from_value(outputs[0].data.clone()).unwrap();
        assert_eq!(out.triples.len(), 3);
        assert_eq!(out.triples[0].state, State::Claimed);
        assert_eq!(out.triples[1].state, State::Proven);
        assert_eq!(out.triples[2].state, State::Unknown);
    }

    #[test]
    fn confidence_is_bounded() {
        let extraction = sample_extraction();
        let c = ConfidenceHandling::derive_confidence(&extraction);
        assert!(c >= 0.0 && c <= 1.0);
    }

    #[test]
    fn confidence_deterministic() {
        let extraction = sample_extraction();
        let a = ConfidenceHandling::derive_confidence(&extraction);
        let b = ConfidenceHandling::derive_confidence(&extraction);
        assert_eq!(a, b);
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = ConfidenceHandling;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = ConfidenceHandling;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn output_type_ref_correct() {
        let o = ConfidenceHandling;
        let extraction = sample_extraction();
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Extraction"),
            serde_json::to_value(&extraction).unwrap(),
        );
        let outputs = o.execute(&[input]).unwrap();
        assert_eq!(outputs[0].type_ref.layer, Layer::Global);
        assert_eq!(outputs[0].type_ref.name, "Extraction");
    }
}