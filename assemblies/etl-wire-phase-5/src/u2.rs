use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Chunk, stable_id};
use serde::{Deserialize, Serialize};

/// DeterministicChunkIds: WO-061 (wiring): re-implement the accepted WO-061 DeterministicChunkIds as a typed organelle with input %global:Chunk and output %global:Chunk. Deterministic chunk ids: chunk_id = sha256 of canonical chunk (WO-061); identical content + offsets produce identical ids across runs. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeterministicChunkIds;

impl Organelle for DeterministicChunkIds {
    fn name(&self) -> &str { "deterministic-chunk-ids" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Chunk")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Chunk")] }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Missing input Chunk".into()));
        }

        let chunk_val = &inputs[0].data;
        let mut chunk: Chunk = serde_json::from_value(chunk_val.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to deserialize Chunk: {}", e)))?;

        // WO-061: chunk_id = sha256 of canonical chunk.
        // To ensure the hash is based on the content and offsets rather than the existing ID,
        // we clear the ID before calculating the stable_id.
        chunk.chunk_id = String::new();
        let new_id = stable_id(&chunk);
        chunk.chunk_id = new_id;

        let output_data = serde_json::to_value(&chunk)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to serialize Chunk: {}", e)))?;

        Ok(vec![TypedValue::new(TypeRef::new(Layer::Global, "Chunk"), output_data)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Chunk;

    #[test]
    fn membrane_smoke() {
        let o = DeterministicChunkIds;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_deterministic_id_generation() {
        let o = DeterministicChunkIds;
        let chunk = Chunk {
            chunk_id: "old-id".into(),
            source_id: "src-1".into(),
            text: "Hello World".into(),
            byte_range: (0, 11),
            chunk_size: 1000,
        };
        
        let input_val = serde_json::to_value(&chunk).unwrap();
        let input_typed = TypedValue::new(TypeRef::new(Layer::Global, "Chunk"), input_val);
        
        let results = o.execute(&[input_typed]).expect("Execution failed");
        let output_chunk: Chunk = serde_json::from_value(results[0].data.clone()).unwrap();
        
        assert_ne!(output_chunk.chunk_id, "old-id");
        assert_eq!(output_chunk.chunk_id.len(), 64);
        
        // Verify determinism: same input produces same ID
        let results_2 = o.execute(&[TypedValue::new(TypeRef::new(Layer::Global, "Chunk"), serde_json::to_value(&chunk).unwrap())]).unwrap();
        let output_chunk_2: Chunk = serde_json::from_value(results_2[0].data.clone()).unwrap();
        assert_eq!(output_chunk.chunk_id, output_chunk_2.chunk_id);
    }
}