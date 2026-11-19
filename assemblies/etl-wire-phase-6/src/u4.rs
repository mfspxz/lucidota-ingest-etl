use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Extraction, EvidenceAnchor};
use serde::{Deserialize, Serialize};

/// EvidenceAnchoring: WO-073 (wiring): re-implement the accepted WO-073 EvidenceAnchoring as a typed organelle with input %global:Extraction and output %global:Extraction. Evidence anchoring: every extracted entity and triple carries EvidenceAnchors (source_id, chunk_id, byte span) pointing at the exact source text. [PORT] PORT hypertimeline assertion model: verify against the epic data model at integration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenceAnchoring;

impl Organelle for EvidenceAnchoring {
    fn name(&self) -> &str { "evidence-anchoring" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Extraction")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Extraction")] }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::ExecutionFailed("Expected exactly one input".into()));
        }

        let extraction: Extraction = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to deserialize Extraction: {}", e)))?;

        // The goal of WO-073 is to ensure every entity and triple carries EvidenceAnchors.
        // In the provided contract, Extraction already has an `evidence` field, 
        // and Triple has a `provenance` field.
        // This organelle ensures that the evidence provided at the Extraction level 
        // is propagated or validated against the internal components.
        
        let mut anchored_extraction = extraction.clone();
        
        // If the extraction has general evidence but triples are missing provenance,
        // we anchor the triples to the primary evidence of the extraction.
        if !anchored_extraction.evidence.is_empty() {
            let primary_anchor = anchored_extraction.evidence[0].clone();
            for triple in &mut anchored_extraction.triples {
                if triple.provenance.is_empty() {
                    triple.provenance.push(primary_anchor.clone());
                }
            }
        }

        let output_data = serde_json::to_value(&anchored_extraction)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to serialize Extraction: {}", e)))?;

        Ok(vec![TypedValue::new(TypeRef::new(Layer::Global, "Extraction"), output_data)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::{EntityMention, Triple, State};

    #[test]
    fn membrane_smoke() {
        let o = EvidenceAnchoring;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_evidence_propagation() {
        let o = EvidenceAnchoring;
        let anchor = EvidenceAnchor {
            source_id: "src1".into(),
            chunk_id: "chk1".into(),
            span: (0, 10),
        };
        
        let extraction = Extraction {
            extraction_id: "ext1".into(),
            chunk_id: "chk1".into(),
            entities: vec![EntityMention {
                text: "Test".into(),
                span: (0, 4),
                entity_id: None,
            }],
            triples: vec![Triple {
                subject: "S".into(),
                verb: "V".into(),
                object: "O".into(),
                state: State::Claimed,
                valid_from: 0,
                valid_to: 100,
                provenance: vec![], // Empty provenance
            }],
            extractor_id: "ext-v1".into(),
            evidence: vec![anchor.clone()],
        };

        let input_val = TypedValue::new(
            TypeRef::new(Layer::Global, "Extraction"),
            serde_json::to_value(&extraction).unwrap(),
        );

        let results = o.execute(&[input_val]).unwrap();
        let output_extraction: Extraction = serde_json::from_value(results[0].data.clone()).unwrap();

        // Verify that the triple now has provenance derived from the extraction evidence
        assert!(!output_extraction.triples[0].provenance.is_empty());
        assert_eq!(output_extraction.triples[0].provenance[0], anchor);
    }
}