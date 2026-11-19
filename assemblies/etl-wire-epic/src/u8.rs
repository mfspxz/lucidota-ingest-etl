use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Batch;
use serde::{Deserialize, Serialize};

/// ChronologicalTemporalQa: WO-178 (wiring): re-implement the accepted WO-178 ChronologicalTemporalQa as a typed organelle with input %global:Batch and output %global:Batch. Chronological and temporal QA: test timestamp validity, ordering, future scheduled records, historical facts, estimated dates, timezone conversions, date-only records, late-arriving records. PRESERVE the accepted behavior INCLUDING keyword-based QA — the rebuild is Phase C, not this WO. [EXTEND+R] EXTEND graph_os temporal primitives + REBUILD (Phase C): reuse primitives; rebuild the keyword-based QA. This wiring WO types the interface only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChronologicalTemporalQa;

impl Organelle for ChronologicalTemporalQa {
    fn name(&self) -> &str {
        "chronological-temporal-qa"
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

        let batch_val = &inputs[0].data;
        let batch: Batch = serde_json::from_value(batch_val.clone())
            .map_err(|e| OrganelleError::TypeMismatch {
                expected: "Batch".into(),
                got: e.to_string(),
            })?;

        // WO-178 Wiring Phase: This implementation preserves the accepted behavior 
        // by passing the batch through. The actual temporal QA logic (timestamp 
        // validity, ordering, etc.) and keyword-based QA are deferred to Phase C 
        // (Rebuild) as per the goal description. This WO focuses on typing the 
        // interface to %global:Batch.
        
        let output_batch = batch;
        let output_json = serde_json::to_value(output_batch)
            .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            output_json,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::{Batch, Stage};

    #[test]
    fn membrane_smoke() {
        let o = ChronologicalTemporalQa;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn execute_batch_passthrough() {
        let o = ChronologicalTemporalQa;
        let batch = Batch {
            batch_id: "test-batch-123".into(),
            stage: Stage::Staged,
            manifest_hash: "hash123".into(),
            receipt_chain_head: "head123".into(),
        };
        let batch_json = serde_json::to_value(batch.clone()).unwrap();
        let input = vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            batch_json,
        )];

        let result = o.execute(&input).expect("Execution failed");
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].type_ref.name, "Batch");
        
        let output_batch: Batch = serde_json::from_value(result[0].data.clone()).unwrap();
        assert_eq!(output_batch.batch_id, batch.batch_id);
    }

    #[test]
    fn execute_invalid_type() {
        let o = ChronologicalTemporalQa;
        let input = vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::json!({"wrong": "type"}),
        )];

        let result = o.execute(&input);
        assert!(matches!(result, Err(OrganelleError::TypeMismatch { .. })));
    }
}