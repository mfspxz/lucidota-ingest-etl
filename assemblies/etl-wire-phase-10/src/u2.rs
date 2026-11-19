use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Stage};
use serde::{Deserialize, Serialize};

/// BatchValidation: WO-111 (wiring): re-implement the accepted WO-111 BatchValidation as a typed organelle with input %global:Batch and output %global:Batch. Batch validation: fail-closed checks on a staged batch (schema, counts, hashes) before publication. [REUSE] REUSE krx-etl fail-closed checks: typed interface only; the unit's simulated validation retires in Phase B.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchValidation;

impl Organelle for BatchValidation {
    fn name(&self) -> &str {
        "batch-validation"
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
            return Err(OrganelleError::ExecutionFailed("Expected exactly 1 input".into()));
        }

        let input_batch_val: Batch = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::TypeMismatch {
                expected: "Batch".into(),
                got: e.to_string(),
            })?;

        // Fail-closed validation logic:
        // 1. Must be in 'Staged' state to be validated.
        // 2. Must have a non-empty manifest_hash and receipt_chain_head.
        // 3. Must have a valid batch_id.
        if input_batch_val.stage != Stage::Staged {
            return Err(OrganelleError::ExecutionFailed(
                "Batch must be in 'staged' state for validation".into(),
            ));
        }

        if input_batch_val.manifest_hash.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Missing manifest_hash".into()));
        }

        if input_batch_val.receipt_chain_head.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Missing receipt_chain_head".into()));
        }

        if input_batch_val.batch_id.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Missing batch_id".into()));
        }

        // Transition state to 'Validated' upon successful check
        let mut output_batch = input_batch_val.clone();
        output_batch.stage = Stage::Validated;

        let output_data = serde_json::to_value(&output_batch)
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
    use organelle_contracts::Stage;

    #[test]
    fn membrane_smoke() {
        let o = BatchValidation;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_successful_validation() {
        let o = BatchValidation;
        let batch = Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh1".into(),
            receipt_chain_head: "rh1".into(),
        };
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );

        let result = o.execute(&[input]).unwrap();
        assert_eq!(result.len(), 1);
        
        let output_batch: Batch = serde_json::from_value(result[0].data.clone()).unwrap();
        assert_eq!(output_batch.stage, Stage::Validated);
        assert_eq!(output_batch.batch_id, "b1");
    }

    #[test]
    fn test_fail_closed_wrong_stage() {
        let o = BatchValidation;
        let batch = Batch {
            batch_id: "b1".into(),
            stage: Stage::Published,
            manifest_hash: "mh1".into(),
            receipt_chain_head: "rh1".into(),
        };
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );

        let result = o.execute(&[input]);
        assert!(matches!(result, Err(OrganelleError::ExecutionFailed(_))));
    }

    #[test]
    fn test_fail_closed_missing_hash() {
        let o = BatchValidation;
        let batch = Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "".into(),
            receipt_chain_head: "rh1".into(),
        };
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );

        let result = o.execute(&[input]);
        assert!(matches!(result, Err(OrganelleError::ExecutionFailed(_))));
    }
}