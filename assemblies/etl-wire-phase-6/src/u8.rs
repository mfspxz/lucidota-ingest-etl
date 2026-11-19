use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Extraction, Stage, stable_id};
use serde::{Deserialize, Serialize};

/// ExtractionCoverageMetrics: WO-077 (wiring): re-implement the accepted WO-077 ExtractionCoverageMetrics as a typed organelle with input %global:Extraction and output %global:Batch. Coverage metrics: per-run extraction coverage (chunks extracted / chunks eligible, entities per chunk, unextracted reasons); the batch carries the metrics. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractionCoverageMetrics;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoverageMetrics {
    pub chunks_extracted: usize,
    pub chunks_eligible: usize,
    pub total_entities: usize,
    pub avg_entities_per_chunk: f64,
    pub unextracted_reasons: Vec<String>,
}

impl Organelle for ExtractionCoverageMetrics {
    fn name(&self) -> &str { "extraction-coverage-metrics" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Extraction")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Batch")] }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Missing input: %global:Extraction".into()));
        }

        let extraction: Extraction = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::TypeMismatch { 
                expected: "Extraction".into(), 
                got: e.to_string() 
            })?;

        let chunks_extracted = 1;
        let chunks_eligible = 1;
        let total_entities = extraction.entities.len();
        let avg_entities_per_chunk = total_entities as f64 / chunks_extracted as f64;
        
        let metrics = CoverageMetrics {
            chunks_extracted,
            chunks_eligible,
            total_entities,
            avg_entities_per_chunk,
            unextracted_reasons: vec![],
        };

        let metrics_json = serde_json::to_value(&metrics)
            .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;

        let batch = Batch {
            batch_id: format!("batch-{}", extraction.extraction_id),
            stage: Stage::Staged,
            manifest_hash: stable_id(&metrics_json),
            receipt_chain_head: "root".into(),
        };

        let batch_json = serde_json::to_value(&batch)
            .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;

        Ok(vec![TypedValue::new(TypeRef::new(Layer::Global, "Batch"), batch_json)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::EntityMention;

    #[test]
    fn membrane_smoke() {
        let o = ExtractionCoverageMetrics;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_execution_flow() {
        let o = ExtractionCoverageMetrics;
        let extraction = Extraction {
            extraction_id: "ext-123".into(),
            chunk_id: "chunk-456".into(),
            entities: vec![
                EntityMention { text: "A".into(), span: (0, 1), entity_id: None },
                EntityMention { text: "B".into(), span: (2, 3), entity_id: None },
            ],
            triples: vec![],
            extractor_id: "ext-v1".into(),
            evidence: vec![],
        };
        
        let input_val = TypedValue::new(
            TypeRef::new(Layer::Global, "Extraction"),
            serde_json::to_value(&extraction).unwrap()
        );

        let results = o.execute(&[input_val]).expect("Execution failed");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].type_ref.name, "Batch");
        
        let batch: Batch = serde_json::from_value(results[0].data.clone()).unwrap();
        assert_eq!(batch.batch_id, "batch-ext-123");
        assert_eq!(batch.stage, Stage::Staged);
    }
}