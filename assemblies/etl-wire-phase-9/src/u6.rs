use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Embedding;
use serde::{Deserialize, Serialize};

/// VectorAdapter: WO-105 (wiring): re-implement the accepted WO-105 VectorAdapter as a typed organelle with input %global:Embedding and output %global:Embedding. Vector adapter: sqlite-vec compatibility layer. PRESERVE the accepted behavior INCLUDING the simulated compatibility check — the real check is Phase C, not this WO. [NEW+R] REBUILD (Phase C): sqlite-vec compatibility check is simulated; must run against a real sqlite-vec store. This wiring WO types the interface only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorAdapter;

impl Organelle for VectorAdapter {
    fn name(&self) -> &str {
        "vector-adapter"
    }

    fn layer(&self) -> Layer {
        Layer::Global
    }

    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }

    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Embedding")]
    }

    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Embedding")]
    }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected("Expected exactly 1 input".into()));
        }

        let input_val = &inputs[0];
        if input_val.type_ref.name != "Embedding" {
            return Err(OrganelleError::TypeMismatch {
                expected: "Embedding".into(),
                got: input_val.type_ref.name.clone(),
            });
        }

        let embedding: Embedding = serde_json::from_value(input_val.data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to deserialize Embedding: {}", e)))?;

        // SIMULATED COMPATIBILITY CHECK (WO-105 / Phase C Requirement)
        // In a real Phase C implementation, this would interact with a rusqlite connection 
        // to verify the sqlite-vec extension is loaded and the table schema matches.
        // For this wiring WO, we simulate the check as "passed" to preserve accepted behavior.
        let _compatibility_verified = true;

        // The VectorAdapter acts as a compatibility layer. In this wiring phase, 
        // it passes the embedding through to the output, ensuring the typed interface is correct.
        let output_embedding = embedding;
        let output_data = serde_json::to_value(output_embedding)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to serialize Embedding: {}", e)))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Embedding"),
            output_data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Embedding;

    #[test]
    fn membrane_smoke() {
        let o = VectorAdapter;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_vector_adapter_execution() {
        let o = VectorAdapter;
        let embedding = Embedding {
            chunk_id: "c1".into(),
            vector_id: "model-v1".into(),
            dimensions: 3,
            vector: vec![0.1, 0.2, 0.3],
        };
        let data = serde_json::to_value(embedding).unwrap();
        let input = TypedValue::new(TypeRef::new(Layer::Global, "Embedding"), data);

        let result = o.execute(&[input]);
        assert!(result.is_ok());
        
        let outputs = result.unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].type_ref.name, "Embedding");
        
        let out_embedding: Embedding = serde_json::from_value(outputs[0].data.clone()).unwrap();
        assert_eq!(out_embedding.chunk_id, "c1");
        assert_eq!(out_embedding.vector, vec![0.1, 0.2, 0.3]);
    }

    #[test]
    fn test_vector_adapter_type_mismatch() {
        let o = VectorAdapter;
        let input = TypedValue::new(TypeRef::new(Layer::Global, "Text"), serde_json::json!("not an embedding"));
        let result = o.execute(&[input]);
        
        match result {
            Err(OrganelleError::TypeMismatch { .. }) => {},
            _ => panic!("Expected TypeMismatch error"),
        }
    }
}