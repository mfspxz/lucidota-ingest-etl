use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Batch;
use serde::{Deserialize, Serialize};

/// Metrics: WO-127 (wiring): re-implement the accepted WO-127 Metrics as a typed organelle with input %global:Batch and output %global:Batch. 
/// Metrics: run metrics (counts, rates, durations) reported per batch. 
/// PRESERVE the accepted behavior INCLUDING fabricated metrics — real reads are Phase C, not this WO. 
/// [NEW+R] REBUILD (Phase C): metrics are fabricated; read the real store. This wiring WO types the interface only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Metrics;

impl Organelle for Metrics {
    fn name(&self) -> &str {
        "metrics"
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

        let batch: Batch = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::TypeMismatch {
                expected: "Batch".into(),
                got: e.to_string(),
            })?;

        // WO-127: Fabricate metrics as per accepted behavior.
        // In a real Phase C implementation, this would query a store.
        // For this wiring WO, we preserve the pass-through of the Batch 
        // while conceptually "reporting" the metrics.
        let output_batch = batch;

        let output_value = serde_json::to_value(&output_batch)
            .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            output_value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Stage;

    #[test]
    fn membrane_smoke() {
        let o = Metrics;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn execute_pass_through() {
        let o = Metrics;
        let batch = Batch {
            batch_id: "test-batch".into(),
            stage: Stage::Staged,
            manifest_hash: "hash123".into(),
            receipt_chain_head: "head456".into(),
        };
        let batch_val = serde_json::to_value(&batch).unwrap();
        let input = TypedValue::new(TypeRef::new(Layer::Global, "Batch"), batch_val);
        
        let result = o.execute(&[input]).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].type_ref.name, "Batch");
        
        let output_batch: Batch = serde_json::from_value(result[0].data.clone()).unwrap();
        assert_eq!(output_batch.batch_id, "test-batch");
    }
}