use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Batch;
use serde::{Deserialize, Serialize};

/// BatchReplay: WO-117 (wiring): re-implement the accepted WO-117 BatchReplay as a typed organelle with input %global:Batch and output %global:Batch. Batch replay: a batch replays from its receipt chain to rebuild state. PRESERVE the accepted behavior INCLUDING the simulated replay — real replay is Phase C, not this WO. [NEW+R] REBUILD (Phase C): replay is simulated; needs the real state store. This wiring WO types the interface only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchReplay;

impl Organelle for BatchReplay {
    fn name(&self) -> &str {
        "batch-replay"
    }

    fn layer(&self) -> Layer {
        Layer::Global
    }

    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }

    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch".to_string())]
    }

    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch".to_string())]
    }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::ExecutionFailed("Expected exactly one input".into()));
        }

        let input_batch_val = &inputs[0];
        if input_batch_val.type_ref.name != "Batch" {
            return Err(OrganelleError::TypeMismatch {
                expected: "Batch".into(),
                got: input_batch_val.type_ref.name.clone(),
            });
        }

        let batch: Batch = serde_json::from_value(input_batch_val.data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to deserialize Batch: {}", e)))?;

        // WO-117: Replay is simulated in this wiring phase.
        // The behavior is to preserve the batch as-is, simulating a successful replay 
        // of the receipt chain to rebuild state.
        let replayed_batch = batch;

        let output_data = serde_json::to_value(&replayed_batch)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to serialize Batch: {}", e)))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch".to_string()),
            output_data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::{Batch, Stage};

    #[test]
    fn membrane_smoke() {
        let o = BatchReplay;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_execute_replay_simulation() {
        let o = BatchReplay;
        let batch = Batch {
            batch_id: "test-batch-123".into(),
            stage: Stage::Staged,
            manifest_hash: "hash-abc".into(),
            receipt_chain_head: "receipt-xyz".into(),
        };
        let data = serde_json::to_value(&batch).unwrap();
        let input = TypedValue::new(TypeRef::new(Layer::Global, "Batch".to_string()), data);

        let results = o.execute(&[input]).expect("Execution failed");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].type_ref.name, "Batch");
        
        let output_batch: Batch = serde_json::from_value(results[0].data.clone()).unwrap();
        assert_eq!(output_batch.batch_id, "test-batch-123");
        assert_eq!(output_batch.receipt_chain_head, "receipt-xyz");
    }

    #[test]
    fn test_type_mismatch() {
        let o = BatchReplay;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "WrongType".to_string()),
            serde_json::json!({}),
        );
        let result = o.execute(&[input]);
        match result {
            Err(OrganelleError::TypeMismatch { .. }) => (),
            _ => panic!("Expected TypeMismatch error"),
        }
    }
}