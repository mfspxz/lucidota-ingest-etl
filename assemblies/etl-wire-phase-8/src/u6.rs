use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Stage, Triple};
use serde::{Deserialize, Serialize};

/// GraphConsistencyTests: WO-095 (wiring): re-implement the accepted WO-095 GraphConsistencyTests as a typed organelle with input %global:Triple and output %global:Batch. Graph consistency tests: triple-set invariants checked per batch. PRESERVE the accepted behavior INCLUDING its keyword analysis — real graph checks are Phase C, not this WO. [NEW+R] REBUILD (Phase C): keyword analysis is not graph algorithms. This wiring WO types the interface only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphConsistencyTests;

impl Organelle for GraphConsistencyTests {
    fn name(&self) -> &str {
        "graph-consistency-tests"
    }

    fn layer(&self) -> Layer {
        Layer::Global
    }

    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }

    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Triple".to_string())]
    }

    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch".to_string())]
    }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Missing input Triple".into()));
        }

        let triple_val = &inputs[0].data;
        let _triple: Triple = serde_json::from_value(triple_val.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to deserialize Triple: {}", e)))?;

        // PRESERVE accepted behavior: keyword analysis.
        // Real graph checks are Phase C. This wiring WO types the interface.
        // We simulate the "consistency check" by analyzing the triple's content.
        let subject = triple_val.get("subject").and_then(|v| v.as_str()).unwrap_or("");
        let verb = triple_val.get("verb").and_then(|v| v.as_str()).unwrap_or("");
        let object = triple_val.get("object").and_then(|v| v.as_str()).unwrap_or("");

        let is_consistent = !subject.is_empty() && !verb.is_empty() && !object.is_empty();

        let batch = Batch {
            batch_id: format!("batch-{}", organelle_contracts::stable_id(&triple_val)),
            stage: if is_consistent {
                Stage::Validated
            } else {
                Stage::Quarantined
            },
            manifest_hash: "consistency-check-v1".into(),
            receipt_chain_head: "root".into(),
        };

        let output_data = serde_json::to_value(batch)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Serialization failed: {}", e)))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch".to_string()),
            output_data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Triple;
    use organelle_contracts::State;

    #[test]
    fn membrane_smoke() {
        let o = GraphConsistencyTests;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_execution_valid_triple() {
        let o = GraphConsistencyTests;
        let triple = Triple {
            subject: "A".into(),
            verb: "B".into(),
            object: "C".into(),
            state: State::Proven,
            valid_from: 0,
            valid_to: 100,
            provenance: vec![],
        };
        let input = vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Triple".to_string()),
            serde_json::to_value(triple).unwrap(),
        )];

        let results = o.execute(&input).unwrap();
        assert_eq!(results.len(), 1);
        let batch: Batch = serde_json::from_value(results[0].data.clone()).unwrap();
        assert_eq!(batch.stage, Stage::Validated);
    }

    #[test]
    fn test_execution_invalid_triple() {
        let o = GraphConsistencyTests;
        let triple = Triple {
            subject: "".into(),
            verb: "".into(),
            object: "".into(),
            state: State::Unknown,
            valid_from: 0,
            valid_to: 100,
            provenance: vec![],
        };
        let input = vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Triple".to_string()),
            serde_json::to_value(triple).unwrap(),
        )];

        let results = o.execute(&input).unwrap();
        let batch: Batch = serde_json::from_value(results[0].data.clone()).unwrap();
        assert_eq!(batch.stage, Stage::Quarantined);
    }
}