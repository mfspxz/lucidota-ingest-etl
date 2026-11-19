use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Stage};
use serde::{Deserialize, Serialize};

/// PipelineStatusCommand: WO-161 (wiring): re-implement the accepted WO-161 PipelineStatusCommand as a typed organelle with input %global:Batch and output %global:Batch. Pipeline status command: live status (counts, queue states, health). PRESERVE the accepted behavior INCLUDING fabricated status — real reads are Phase C, not this WO. [NEW+R] REBUILD (Phase C): status is fabricated; read the real store. This wiring WO types the interface only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineStatusCommand;

impl Organelle for PipelineStatusCommand {
    fn name(&self) -> &str {
        "pipeline-status-command"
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
        if inputs.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Missing input Batch".into()));
        }

        // Deserialize input Batch
        let _input_batch: Batch = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::TypeMismatch {
                expected: "Batch".into(),
                got: e.to_string(),
            })?;

        // WO-161 Requirement: Preserve accepted behavior including fabricated status.
        // This wiring WO types the interface; actual store reads are Phase C.
        // We return a fabricated Batch representing the "status" state as per the accepted behavior.
        let status_batch = Batch {
            batch_id: "status-report-fabricated".into(),
            stage: Stage::Validated,
            manifest_hash: "fabricated-status-hash-001".into(),
            receipt_chain_head: "fabricated-receipt-head-001".into(),
        };

        let output_data = serde_json::to_value(status_batch)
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
    use organelle_contracts::Batch;

    #[test]
    fn membrane_smoke() {
        let o = PipelineStatusCommand;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_execute_fabricated_status() {
        let o = PipelineStatusCommand;
        let input_batch = Batch {
            batch_id: "test-id".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        };
        let input_val = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(input_batch).unwrap(),
        );

        let results = o.execute(&[input_val]).expect("Execution failed");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].type_ref.name, "Batch");

        let output_batch: Batch = serde_json::from_value(results[0].data.clone()).unwrap();
        assert_eq!(output_batch.batch_id, "status-report-fabricated");
    }
}