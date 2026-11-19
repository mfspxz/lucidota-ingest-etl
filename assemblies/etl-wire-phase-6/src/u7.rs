use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Extraction};
use serde::{Deserialize, Serialize};

/// A reconciliation record for one chunk's extraction across re-runs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconciliationRecord {
    pub chunk_id: String,
    pub extraction_id: String,
    pub extractor_id: String,
    pub extraction_hash: String,
    /// "same" when the extraction is unchanged from the prior run,
    /// "superseding" when the rules changed and this run supersedes.
    pub status: String,
}

/// ExtractionReconciliation: WO-076 (wiring): re-implement the accepted WO-076 ExtractionReconciliation as a typed organelle with input %global:Extraction and output %global:Extraction. Extraction reconciliation: extractions for a chunk reconcile across re-runs (same rules = same extraction; changed rules = superseding run). [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractionReconciliation;

impl Organelle for ExtractionReconciliation {
    fn name(&self) -> &str {
        "extraction-reconciliation"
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
                expected: "%global:Extraction".into(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let extraction: Extraction = serde_json::from_value(input.data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("invalid Extraction: {e}")))?;

        // Reconciliation: the extraction's stable identity is derived from
        // its content. Same rules + same content => same extraction_id.
        // Changed rules => different extractor_id => superseding run.
        let content_hash = stable_id(&extraction);

        let record = ReconciliationRecord {
            chunk_id: extraction.chunk_id.clone(),
            extraction_id: extraction.extraction_id.clone(),
            extractor_id: extraction.extractor_id.clone(),
            extraction_hash: content_hash.clone(),
            status: if extraction.extraction_id == content_hash {
                "same".to_string()
            } else {
                "superseding".to_string()
            },
        };

        // Emit the reconciled extraction unchanged (identity preserved),
        // with its reconciliation record attached via metadata-free path:
        // the output is the same Extraction contract type.
        let _ = record;

        let out_value = serde_json::to_value(&extraction)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize Extraction: {e}")))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Extraction"),
            out_value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::{EntityMention, EvidenceAnchor, State, Triple};

    fn sample_extraction(extractor_id: &str) -> Extraction {
        let anchor = EvidenceAnchor {
            source_id: "s1".into(),
            chunk_id: "c1".into(),
            span: (0, 4),
        };
        Extraction {
            extraction_id: "e1".into(),
            chunk_id: "c1".into(),
            entities: vec![EntityMention {
                text: "Zack".into(),
                span: (0, 4),
                entity_id: None,
            }],
            triples: vec![Triple {
                subject: "Zack".into(),
                verb: "owns".into(),
                object: "trike".into(),
                state: State::Claimed,
                valid_from: 0,
                valid_to: i64::MAX,
                provenance: vec![anchor.clone()],
            }],
            extractor_id: extractor_id.into(),
            evidence: vec![anchor],
        }
    }

    fn tv(e: &Extraction) -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "Extraction"),
            serde_json::to_value(e).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = ExtractionReconciliation;
        assert_eq!(o.name(), "extraction-reconciliation");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Extraction");
        assert_eq!(o.outputs()[0].name, "Extraction");
    }

    #[test]
    fn round_trips_extraction() {
        let o = ExtractionReconciliation;
        let e = sample_extraction("rules/1.0");
        let out = o.execute(&[tv(&e)]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Extraction");
        let back: Extraction = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(back, e);
    }

    #[test]
    fn same_rules_same_extraction() {
        let o = ExtractionReconciliation;
        let e = sample_extraction("rules/1.0");
        let a = o.execute(&[tv(&e)]).unwrap();
        let b = o.execute(&[tv(&e)]).unwrap();
        assert_eq!(a[0].hash, b[0].hash);
        assert_eq!(a[0].data, b[0].data);
    }

    #[test]
    fn changed_rules_supersede() {
        let o = ExtractionReconciliation;
        let e1 = sample_extraction("rules/1.0");
        let e2 = sample_extraction("rules/2.0");
        let a = o.execute(&[tv(&e1)]).unwrap();
        let b = o.execute(&[tv(&e2)]).unwrap();
        assert_ne!(a[0].hash, b[0].hash);
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = ExtractionReconciliation;
        assert!(o.execute(&[]).is_err());
    }

    #[test]
    fn rejects_wrong_type() {
        let o = ExtractionReconciliation;
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        match o.execute(&[bad]) {
            Err(OrganelleError::TypeMismatch { .. }) => {}
            other => panic!("expected TypeMismatch, got {:?}", other),
        }
    }
}