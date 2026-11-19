use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Chunk;
use serde::{Deserialize, Serialize};

/// CrossChunkContext: WO-064 (wiring): re-implement the accepted WO-064 CrossChunkContext as a typed organelle with input %global:Chunk and output %global:Chunk. Cross-chunk context: entities and claims spanning chunk boundaries are resolved across neighbors. PRESERVE the accepted behavior INCLUDING its mock extraction markers (literal Subject/Object markers) — the core rebuild is Phase C, not this WO. [NEW+R] REBUILD (Phase C): mock extraction must become real cross-chunk logic natively on organelle-host. This wiring WO types the interface only; the receipt must state the core is still simulated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossChunkContext;

/// Result of cross-chunk context resolution for one chunk.
///
/// NOTE (Phase C pending): the extraction below is still SIMULATED. The
/// `subject_marker` / `object_marker` fields carry the literal mock
/// extraction markers ("Subject" / "Object") preserved from the accepted
/// WO-064 behavior. Real cross-chunk entity/claim resolution across
/// neighbors is deferred to the Phase C rebuild on organelle-host.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossChunkContextResult {
    pub chunk_id: String,
    pub source_id: String,
    pub subject_marker: String,
    pub object_marker: String,
    pub simulated: bool,
}

impl Organelle for CrossChunkContext {
    fn name(&self) -> &str {
        "cross-chunk-context"
    }

    fn layer(&self) -> Layer {
        Layer::Global
    }

    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }

    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Chunk")]
    }

    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Chunk")]
    }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }

        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Chunk" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Chunk".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let chunk: Chunk = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Chunk: {e}"))
        })?;

        // SIMULATED core (Phase C pending): preserve the accepted WO-064
        // mock extraction markers verbatim. Real cross-chunk resolution
        // across neighbor chunks is not yet implemented.
        let result = CrossChunkContextResult {
            chunk_id: chunk.chunk_id.clone(),
            source_id: chunk.source_id.clone(),
            subject_marker: "Subject".to_string(),
            object_marker: "Object".to_string(),
            simulated: true,
        };

        let out_value = serde_json::to_value(&result).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize result: {e}"))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            out_value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Chunk;

    fn sample_chunk() -> Chunk {
        Chunk {
            chunk_id: "c1".into(),
            source_id: "s1".into(),
            text: "hello world".into(),
            byte_range: (0, 11),
            chunk_size: 2000,
        }
    }

    fn chunk_input() -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::to_value(sample_chunk()).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = CrossChunkContext;
        assert_eq!(o.name(), "cross-chunk-context");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs(), vec![TypeRef::new(Layer::Global, "Chunk")]);
        assert_eq!(o.outputs(), vec![TypeRef::new(Layer::Global, "Chunk")]);
    }

    #[test]
    fn preserves_mock_markers() {
        let o = CrossChunkContext;
        let out = o.execute(&[chunk_input()]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref, TypeRef::new(Layer::Global, "Chunk"));
        let result: CrossChunkContextResult =
            serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(result.chunk_id, "c1");
        assert_eq!(result.source_id, "s1");
        assert_eq!(result.subject_marker, "Subject");
        assert_eq!(result.object_marker, "Object");
        assert!(result.simulated);
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = CrossChunkContext;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = CrossChunkContext;
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!("nope"),
        );
        let err = o.execute(&[bad]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn deterministic_output() {
        let o = CrossChunkContext;
        let a = o.execute(&[chunk_input()]).unwrap();
        let b = o.execute(&[chunk_input()]).unwrap();
        assert_eq!(a[0].data, b[0].data);
        assert_eq!(a[0].hash, b[0].hash);
    }
}