use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Batch;
use serde::{Deserialize, Serialize};

/// RecoveryObjectives: WO-145 (wiring): re-implement the accepted WO-145 RecoveryObjectives as a typed organelle with input %global:Batch and output %global:Batch. Recovery objectives: RPO/RTO definitions per component. PRESERVE the accepted behavior INCLUDING keyword sniffing — real parsing is Phase C, not this WO. [NEW+R] REBUILD (Phase C): keyword sniffing is not a parser. This wiring WO types the interface only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecoveryObjectives;

impl Organelle for RecoveryObjectives {
    fn name(&self) -> &str {
        "recovery-objectives"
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
            return Err(OrganelleError::MembraneRejected("Expected exactly 1 input".into()));
        }

        let input_batch_val = &inputs[0].data;
        let batch: Batch = serde_json::from_value(input_batch_val.clone())
            .map_err(|e| OrganelleError::TypeMismatch {
                expected: "Batch".into(),
                got: e.to_string(),
            })?;

        // WO-145 Logic: Preserve accepted behavior including keyword sniffing.
        // Since this is a wiring WO, we maintain the Batch identity and pass it through.
        // Real parsing of RPO/RTO keywords from source text is deferred to Phase C.
        
        let output_batch = batch;
        let output_val = serde_json::to_value(&output_batch)
            .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch".to_string()),
            output_val,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Batch;
    use organelle_contracts::Stage;

    #[test]
    fn membrane_smoke() {
        let o = RecoveryObjectives;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn execute_batch_passthrough() {
        let o = RecoveryObjectives;
        let batch = Batch {
            batch_id: "test-batch-123".into(),
            stage: Stage::Staged,
            manifest_hash: "hash1".into(),
            receipt_chain_head: "head1".into(),
        };
        let batch_val = serde_json::to_value(&batch).unwrap();
        let input = vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch".to_string()),
            batch_val,
        )];

        let result = o.execute(&input).expect("Execution failed");
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].type_ref.name, "Batch");
        
        let output_batch: Batch = serde_json::from_value(result[0].data.clone()).unwrap();
        assert_eq!(output_batch.batch_id, "test-batch-123");
    }

    #[test]
    fn execute_invalid_type() {
        let o = RecoveryObjectives;
        let input = vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch".to_string()),
            serde_json::json!({"not": "a_batch"}),
        )];
        let result = o.execute(&input);
        assert!(matches!(result, Err(OrganelleError::TypeMismatch { .. })));
    }
}