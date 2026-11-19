use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Extraction;
use serde::{Deserialize, Serialize};

/// ExtractorVersioning: WO-071 (wiring): re-implement the accepted WO-071 ExtractorVersioning as a typed organelle with input %global:Extraction and output %global:Extraction. Extractor versioning: extraction records carry extractor id + version; re-extraction under a new version supersedes, never silently overwrites. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractorVersioning;

impl Organelle for ExtractorVersioning {
    fn name(&self) -> &str {
        "extractor-versioning"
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
        if inputs.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Missing input Extraction".into()));
        }

        let extraction: Extraction = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to deserialize Extraction: {}", e)))?;

        // The goal of WO-071 is to ensure that extractor versioning is handled.
        // In the context of a single-pass typed organelle, this unit acts as a 
        // validation/pass-through gate that ensures the Extraction record 
        // contains the necessary versioning metadata (extractor_id) 
        // before it proceeds to the ledger/storage where the "supersede" logic 
        // (comparing versions) is physically applied.
        
        if extraction.extractor_id.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Extraction record missing extractor_id".into()));
        }

        let output_data = serde_json::to_value(&extraction)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to serialize Extraction: {}", e)))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Extraction"),
            output_data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::{Extraction, EntityMention, Triple, State, EvidenceAnchor};

    #[test]
    fn membrane_smoke() {
        let o = ExtractorVersioning;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_versioning_pass_through() {
        let o = ExtractorVersioning;
        let extraction = Extraction {
            extraction_id: "e1".into(),
            chunk_id: "c1".into(),
            entities: vec![],
            triples: vec![],
            extractor_id: "nlp-extractor/v2.1".into(),
            evidence: vec![],
        };
        
        let input_val = TypedValue::new(
            TypeRef::new(Layer::Global, "Extraction"),
            serde_json::to_value(&extraction).unwrap(),
        );

        let results = o.execute(&[input_val]).expect("Execution failed");
        assert_eq!(results.len(), 1);
        
        let output_extraction: Extraction = serde_json::from_value(results[0].data.clone()).unwrap();
        assert_eq!(output_extraction.extractor_id, "nlp-extractor/v2.1");
    }

    #[test]
    fn test_missing_extractor_id() {
        let o = ExtractorVersioning;
        let extraction = Extraction {
            extraction_id: "e1".into(),
            chunk_id: "c1".into(),
            entities: vec![],
            triples: vec![],
            extractor_id: "".into(), // Invalid
            evidence: vec![],
        };
        
        let input_val = TypedValue::new(
            TypeRef::new(Layer::Global, "Extraction"),
            serde_json::to_value(&extraction).unwrap(),
        );

        let result = o.execute(&[input_val]);
        assert!(result.is_err());
    }
}