use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Batch;
use serde::{Deserialize, Serialize};

/// WalManagement: WO-125 (wiring): re-implement the accepted WO-125 WalManagement as a typed organelle with input %global:Batch and output %global:Batch. 
/// WAL management: SQLite WAL policy (checkpoint cadence, size bounds). 
/// PRESERVE the accepted behavior INCLUDING the simulated WAL — real policy is Phase C, not this WO. 
/// [NEW+R] REBUILD (Phase C): WAL management is simulated; policy over a real SQLite WAL. This wiring WO types the interface only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalManagement;

impl Organelle for WalManagement {
    fn name(&self) -> &str {
        "wal-management"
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
            return Err(OrganelleError::ExecutionFailed("Expected exactly one input".into()));
        }

        let input_val = &inputs[0];
        if input_val.type_ref.name != "Batch" {
            return Err(OrganelleError::TypeMismatch {
                expected: "Batch".into(),
                got: input_val.type_ref.name.clone(),
            });
        }

        let batch: Batch = serde_json::from_value(input_val.data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to deserialize Batch: {}", e)))?;

        // SIMULATED WAL BEHAVIOR:
        // Per WO-125, the actual SQLite WAL policy (checkpointing, size bounds) is Phase C.
        // This wiring WO preserves the accepted behavior by acting as a pass-through 
        // for the Batch object, simulating the "management" of the WAL without 
        // performing actual I/O on a database file.
        let output_batch = batch;

        let output_data = serde_json::to_value(&output_batch)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to serialize Batch: {}", e)))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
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
        let o = WalManagement;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn execute_pass_through() {
        let o = WalManagement;
        let batch = Batch {
            batch_id: "test-batch-123".into(),
            stage: Stage::Staged,
            manifest_hash: "hash1".into(),
            receipt_chain_head: "head1".into(),
        };
        let batch_json = serde_json::to_value(&batch).unwrap();
        let input = TypedValue::new(TypeRef::new(Layer::Global, "Batch"), batch_json);
        
        let results = o.execute(&[input]).expect("Execution failed");
        
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].type_ref.name, "Batch");
        
        let output_batch: Batch = serde_json::from_value(results[0].data.clone()).unwrap();
        assert_eq!(output_batch.batch_id, "test-batch-123");
    }

    #[test]
    fn execute_type_mismatch() {
        let o = WalManagement;
        let input = TypedValue::new(TypeRef::new(Layer::Global, "Text"), serde_json::json!("not a batch"));
        let result = o.execute(&[input]);
        
        match result {
            Err(OrganelleError::TypeMismatch { .. }) => {},
            _ => panic!("Expected TypeMismatch error"),
        }
    }
}