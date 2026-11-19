use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Batch;
use serde::{Deserialize, Serialize};

/// EndToEndAcceptanceTest: WO-159 (wiring): re-implement the accepted WO-159 EndToEndAcceptanceTest as a typed organelle with input %global:Batch and output %global:Batch. End-to-end acceptance: the full pipeline runs on the synthetic corpus and the output verifies. PRESERVE the accepted behavior INCLUDING the simulated verification — a real pipeline run is Phase C, not this WO. [NEW+R] REBUILD (Phase C): verification is simulated; must run a real pipeline. This wiring WO types the interface only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EndToEndAcceptanceTest;

impl Organelle for EndToEndAcceptanceTest {
    fn name(&self) -> &str {
        "end-to-end-acceptance-test"
    }

    fn layer(&self) -> Layer {
        Layer::Global
    }

    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }

    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch")]
    }

    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch")]
    }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected("Expected exactly 1 input".into()));
        }

        let input_batch: Batch = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::TypeMismatch {
                expected: "Batch".into(),
                got: e.to_string(),
            })?;

        // SIMULATED VERIFICATION (WO-159):
        // In Phase C, this organelle would trigger a real pipeline run.
        // For this wiring WO, we preserve the accepted behavior: 
        // we verify the batch exists and return it as the output to signal success.
        if input_batch.batch_id.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Invalid batch_id in input".into()));
        }

        let output_batch = Batch {
            batch_id: input_batch.batch_id,
            stage: input_batch.stage,
            manifest_hash: input_batch.manifest_hash,
            receipt_chain_head: input_batch.receipt_chain_head,
        };

        let output_value = serde_json::to_value(&output_batch)
            .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;

        Ok(vec![TypedValue::new(TypeRef::new(Layer::Global, "Batch"), output_value)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::{Batch, Stage};

    #[test]
    fn membrane_smoke() {
        let o = EndToEndAcceptanceTest;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_execute_success() {
        let o = EndToEndAcceptanceTest;
        let batch = Batch {
            batch_id: "test-batch-123".into(),
            stage: Stage::Staged,
            manifest_hash: "hash1".into(),
            receipt_chain_head: "head1".into(),
        };
        let input_val = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );

        let results = o.execute(&[input_val]).expect("Execution should succeed");
        assert_eq!(results.len(), 1);
        
        let output_batch: Batch = serde_json::from_value(results[0].data.clone()).unwrap();
        assert_eq!(output_batch.batch_id, "test-batch-123");
    }

    #[test]
    fn test_execute_invalid_type() {
        let o = EndToEndAcceptanceTest;
        let input_val = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::json!({"not": "a_batch"}),
        );

        let result = o.execute(&[input_val]);
        match result {
            Err(OrganelleError::TypeMismatch { .. }) => (),
            _ => panic!("Expected TypeMismatch error"),
        }
    }
}