use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Batch;
use serde::{Deserialize, Serialize};

/// RestoreCommand: WO-143 (wiring): re-implement the accepted WO-143 RestoreCommand as a typed organelle with input %global:Batch and output %global:Batch. Restore command: restore a backup into a live DB. PRESERVE the accepted behavior INCLUDING the simulated restore — real restore is Phase C, not this WO. [NEW+R] REBUILD (Phase C): restore is simulated; real restore over rusqlite backup + filesystem. This wiring WO types the interface only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestoreCommand;

impl Organelle for RestoreCommand {
    fn name(&self) -> &str {
        "restore-command"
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

        // WO-143: Restore is simulated in this wiring phase.
        // Real restore over rusqlite backup + filesystem is Phase C.
        // We preserve the accepted behavior by returning the batch as-is,
        // simulating a successful restore operation.
        let output_batch = input_batch;

        let output_value = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&output_batch).map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?,
        );

        Ok(vec![output_value])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Batch;
    use organelle_contracts::Stage;

    #[test]
    fn membrane_smoke() {
        let o = RestoreCommand;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_restore_simulation() {
        let o = RestoreCommand;
        let batch = Batch {
            batch_id: "test-batch-123".into(),
            stage: Stage::Staged,
            manifest_hash: "hash123".into(),
            receipt_chain_head: "receipt123".into(),
        };

        let input_val = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );

        let results = o.execute(&[input_val]).expect("Execution failed");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].type_ref.name, "Batch");

        let output_batch: Batch = serde_json::from_value(results[0].data.clone()).unwrap();
        assert_eq!(output_batch.batch_id, "test-batch-123");
    }
}