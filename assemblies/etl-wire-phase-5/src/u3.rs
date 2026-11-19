use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Chunk;
use serde::{Deserialize, Serialize};

/// SourceOffsets: WO-062 (wiring): re-implement the accepted WO-062 SourceOffsets as a typed organelle with input %global:Chunk and output %global:Chunk. Source offsets preserved: byte_range half-open [start, end) into the source text; offsets survive normalization round-trips. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceOffsets;

/// Report describing the preserved source offsets for a chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceOffsetsReport {
    pub chunk_id: String,
    pub source_id: String,
    pub byte_range: (usize, usize),
    pub byte_len: usize,
    pub text_len: usize,
    pub valid: bool,
}

fn compute_report(chunk: &Chunk) -> SourceOffsetsReport {
    let (start, end) = chunk.byte_range;
    let byte_len = end.saturating_sub(start);
    let text_len = chunk.text.len();
    let valid = start <= end && byte_len == text_len;
    SourceOffsetsReport {
        chunk_id: chunk.chunk_id.clone(),
        source_id: chunk.source_id.clone(),
        byte_range: chunk.byte_range,
        byte_len,
        text_len,
        valid,
    }
}

impl Organelle for SourceOffsets {
    fn name(&self) -> &str {
        "source-offsets"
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
                "expected 1 input, got {}",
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
            OrganelleError::ExecutionFailed(format!("failed to deserialize Chunk: {}", e))
        })?;

        let report = compute_report(&chunk);
        if !report.valid {
            return Err(OrganelleError::ExecutionFailed(format!(
                "invalid byte_range {:?} for text of length {}",
                chunk.byte_range, report.text_len
            )));
        }

        // Preserve the chunk verbatim (offsets survive round-trips).
        let out_data = serde_json::to_value(&chunk).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Chunk: {}", e))
        })?;
        let out = TypedValue::new(TypeRef::new(Layer::Global, "Chunk"), out_data);
        Ok(vec![out])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_chunk() -> Chunk {
        Chunk {
            chunk_id: "c1".into(),
            source_id: "s1".into(),
            text: "hello".into(),
            byte_range: (10, 15),
            chunk_size: 2000,
        }
    }

    #[test]
    fn membrane_smoke() {
        let o = SourceOffsets;
        assert_eq!(o.name(), "source-offsets");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Chunk");
        assert_eq!(o.outputs()[0].name, "Chunk");
    }

    #[test]
    fn preserves_offsets_round_trip() {
        let chunk = sample_chunk();
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::to_value(&chunk).unwrap(),
        );
        let out = SourceOffsets.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Chunk");
        let back: Chunk = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(back, chunk);
        assert_eq!(back.byte_range, (10, 15));
    }

    #[test]
    fn report_validity() {
        let chunk = sample_chunk();
        let r = compute_report(&chunk);
        assert!(r.valid);
        assert_eq!(r.byte_len, 5);
        assert_eq!(r.text_len, 5);
        assert_eq!(r.byte_range, (10, 15));
    }

    #[test]
    fn rejects_wrong_type() {
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            json!("hello"),
        );
        let err = SourceOffsets.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn rejects_bad_range() {
        let mut chunk = sample_chunk();
        chunk.byte_range = (10, 20);
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::to_value(&chunk).unwrap(),
        );
        let err = SourceOffsets.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
    }

    #[test]
    fn rejects_wrong_arity() {
        let err = SourceOffsets.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }
}