use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Embedding, Stage, stable_id};
use serde::{Deserialize, Serialize};

/// RetrievalEvaluation: WO-107 (wiring): re-implement the accepted WO-107 RetrievalEvaluation as a typed organelle with input %global:Embedding and output %global:Batch. Retrieval evaluation: top-k retrieval quality measured against labeled queries. PRESERVE the accepted behavior INCLUDING the simulated evaluation — real retrieval is Phase C, not this WO. [NEW+R] REBUILD (Phase C): evaluation is simulated; must run real retrieval. This wiring WO types the interface only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalEvaluation;

impl Organelle for RetrievalEvaluation {
    fn name(&self) -> &str {
        "retrieval-evaluation"
    }

    fn layer(&self) -> Layer {
        Layer::Global
    }

    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }

    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Embedding")]
    }

    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch")]
    }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected("Expected exactly 1 input".into()));
        }

        let embedding: Embedding = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::TypeMismatch {
                expected: "Embedding".into(),
                got: e.to_string(),
            })?;

        // WO-107 Simulation: In this wiring phase, we simulate the evaluation logic.
        // Real retrieval (Phase C) would involve querying a vector DB.
        // We generate a Batch result based on the input embedding to maintain the pipeline flow.
        let batch_id = format!("eval-batch-{}", embedding.chunk_id);
        
        let result_batch = Batch {
            batch_id,
            stage: Stage::Staged,
            manifest_hash: "simulated-manifest-hash".into(),
            receipt_chain_head: stable_id(&embedding),
        };

        let output_data = serde_json::to_value(&result_batch)
            .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            output_data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Embedding;

    #[test]
    fn membrane_smoke() {
        let o = RetrievalEvaluation;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_execute_simulation() {
        let o = RetrievalEvaluation;
        let embed = Embedding {
            chunk_id: "c1".into(),
            vector_id: "v1".into(),
            dimensions: 128,
            vector: vec![0.1, 0.2],
        };
        
        let input_val = TypedValue::new(
            TypeRef::new(Layer::Global, "Embedding"),
            serde_json::to_value(&embed).unwrap(),
        );

        let results = o.execute(&[input_val]).expect("Execution failed");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].type_ref.name, "Batch");
        
        let batch: Batch = serde_json::from_value(results[0].data.clone()).unwrap();
        assert!(batch.batch_id.contains("c1"));
        assert_eq!(batch.stage, Stage::Staged);
    }
}