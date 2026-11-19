use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Embedding;
use serde::{Deserialize, Serialize};

/// EmbeddingIdentity: WO-101 (wiring): re-implement the accepted WO-101 EmbeddingIdentity as a typed organelle with input %global:Embedding and output %global:Embedding. Embedding identity: vector_id = (model revision, provider identity, request config, content hash) — the D21 reproducibility boundary. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingIdentity;

impl Organelle for EmbeddingIdentity {
    fn name(&self) -> &str {
        "embedding-identity"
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
            return Err(OrganelleError::MembraneRejected(format!(
                "Expected 1 input, got {}",
                inputs.len()
            )));
        }

        let input_val = &inputs[0];
        if input_val.type_ref.name != "Embedding" {
            return Err(OrganelleError::TypeMismatch {
                expected: "Embedding".to_string(),
                got: input_val.type_ref.name.clone(),
            });
        }

        let embedding: Embedding = serde_json::from_value(input_val.data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to deserialize Embedding: {}", e)))?;

        let output_data = serde_json::to_value(&embedding)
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
        let o = EmbeddingIdentity;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_embedding_identity_pass_through() {
        let o = EmbeddingIdentity;
        let embedding = Embedding {
            chunk_id: "c1".into(),
            vector_id: "model-v1:provider-a:config-1:hash-abc".into(),
            dimensions: 1536,
            vector: vec![0.1, 0.2, 0.3],
        };
        let data = serde_json::to_value(&embedding).unwrap();
        let input = TypedValue::new(TypeRef::new(Layer::Global, "Embedding"), data);

        let result = o.execute(&[input]).expect("Execution failed");
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].type_ref.name, "Embedding");

        let output_embedding: Embedding = serde_json::from_value(result[0].data.clone()).unwrap();
        assert_eq!(output_embedding, embedding);
    }

    #[test]
    fn test_type_mismatch() {
        let o = EmbeddingIdentity;
        let input = TypedValue::new(TypeRef::new(Layer::Global, "Chunk"), serde_json::json!({}));
        let result = o.execute(&[input]);
        match result {
            Err(OrganelleError::TypeMismatch { .. }) => (),
            _ => panic!("Expected TypeMismatch error"),
        }
    }
}