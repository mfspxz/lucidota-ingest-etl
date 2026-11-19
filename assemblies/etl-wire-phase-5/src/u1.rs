use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Chunk, ParsedDoc};
use serde::{Deserialize, Serialize};

const CHUNK_SIZE: usize = 2000;
const OVERLAP: usize = 200;

/// ChunkingSpec: WO-060 (wiring): re-implement the accepted WO-060 ChunkingSpec as a typed organelle with input %global:ParsedDoc and output %global:Chunk. Chunking specification: chunk size 2000, overlap 200 (D8 chunk-size contract); split on boundaries, never mid-token where avoidable; every chunk carries its source offsets. One ParsedDoc fans out to N Chunks; execute() returns all of them. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkingSpec;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ChunkPlan {
    start: usize,
    end: usize,
}

fn is_boundary_char(c: char) -> bool {
    c.is_whitespace() || matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '\n' | '\r' | '\t')
}

/// Find a safe split point at or before `target` (byte index), backing off
/// to a boundary character when possible. Returns a byte index that is a
/// valid char boundary.
fn safe_split(text: &str, target: usize) -> usize {
    if target >= text.len() {
        return text.len();
    }
    let mut idx = target;
    // Ensure we're on a char boundary.
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    if idx == 0 {
        return 0;
    }
    // Back off to a boundary character if we're not already on one.
    let mut probe = idx;
    while probe > 0 {
        let ch = text[..probe].chars().next_back();
        if let Some(c) = ch {
            if is_boundary_char(c) {
                return probe;
            }
        }
        // step back one char
        let mut p = probe - 1;
        while p > 0 && !text.is_char_boundary(p) {
            p -= 1;
        }
        probe = p;
        if idx.saturating_sub(probe) > 200 {
            // Don't back off too far; fall back to the char-boundary idx.
            return idx;
        }
    }
    idx
}

fn plan_chunks(text: &str) -> Vec<ChunkPlan> {
    let len = text.len();
    if len == 0 {
        return vec![ChunkPlan { start: 0, end: 0 }];
    }
    let mut plans = Vec::new();
    let mut start = 0usize;
    while start < len {
        let hard_end = (start + CHUNK_SIZE).min(len);
        let end = if hard_end == len {
            len
        } else {
            let s = safe_split(text, hard_end);
            if s <= start {
                // Ensure forward progress.
                let mut e = start + 1;
                while e < len && !text.is_char_boundary(e) {
                    e += 1;
                }
                e.min(len)
            } else {
                s
            }
        };
        plans.push(ChunkPlan { start, end });
        if end >= len {
            break;
        }
        // Next start: back off by OVERLAP from end, but not before start+1.
        let mut next_start = end.saturating_sub(OVERLAP);
        if next_start <= start {
            next_start = end;
        }
        // Ensure char boundary.
        while next_start < len && !text.is_char_boundary(next_start) {
            next_start += 1;
        }
        if next_start <= start {
            next_start = end;
        }
        start = next_start;
    }
    plans
}

impl Organelle for ChunkingSpec {
    fn name(&self) -> &str {
        "chunking-spec"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "ParsedDoc")]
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
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "ParsedDoc" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:ParsedDoc".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }
        let doc: ParsedDoc = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize ParsedDoc: {}", e))
        })?;

        let plans = plan_chunks(&doc.text);
        let mut out = Vec::with_capacity(plans.len());
        for plan in plans {
            let slice = &doc.text[plan.start..plan.end];
            let chunk = Chunk {
                chunk_id: String::new(),
                source_id: doc.source_id.clone(),
                text: slice.to_string(),
                byte_range: (plan.start, plan.end),
                chunk_size: CHUNK_SIZE,
            };
            let chunk_id = stable_id(&chunk);
            let chunk = Chunk {
                chunk_id,
                ..chunk
            };
            let value = serde_json::to_value(&chunk).map_err(|e| {
                OrganelleError::OutputInvalid(format!("failed to serialize Chunk: {}", e))
            })?;
            out.push(TypedValue::new(TypeRef::new(Layer::Global, "Chunk"), value));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_doc(text: &str) -> TypedValue {
        let doc = ParsedDoc {
            source_id: "src-1".to_string(),
            format: "text".to_string(),
            text: text.to_string(),
            metadata: json!({}),
            parser_id: "test/1.0".to_string(),
        };
        TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"),
            serde_json::to_value(&doc).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = ChunkingSpec;
        assert_eq!(o.name(), "chunking-spec");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "ParsedDoc");
        assert_eq!(o.outputs()[0].name, "Chunk");
    }

    #[test]
    fn short_text_single_chunk() {
        let o = ChunkingSpec;
        let out = o.execute(&[make_doc("hello world")]).unwrap();
        assert_eq!(out.len(), 1);
        let c: Chunk = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(c.text, "hello world");
        assert_eq!(c.byte_range, (0, 11));
        assert_eq!(c.chunk_size, 2000);
        assert_eq!(c.source_id, "src-1");
        assert_eq!(c.chunk_id.len(), 64);
    }

    #[test]
    fn empty_text_single_empty_chunk() {
        let o = ChunkingSpec;
        let out = o.execute(&[make_doc("")]).unwrap();
        assert_eq!(out.len(), 1);
        let c: Chunk = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(c.text, "");
        assert_eq!(c.byte_range, (0, 0));
    }

    #[test]
    fn long_text_fans_out() {
        let o = ChunkingSpec;
        let text = "a".repeat(5000);
        let out = o.execute(&[make_doc(&text)]).unwrap();
        assert!(out.len() >= 3);
        // Every chunk must be a valid slice of the source.
        for tv in &out {
            let c: Chunk = serde_json::from_value(tv.data.clone()).unwrap();
            assert_eq!(&text[c.byte_range.0..c.byte_range.1], c.text);
            assert!(c.text.len() <= CHUNK_SIZE);
        }
        // Coverage: first chunk starts at 0, last ends at len.
        let first: Chunk = serde_json::from_value(out[0].data.clone()).unwrap();
        let last: Chunk = serde_json::from_value(out[out.len() - 1].data.clone()).unwrap();
        assert_eq!(first.byte_range.0, 0);
        assert_eq!(last.byte_range.1, text.len());
    }

    #[test]
    fn overlap_present() {
        let o = ChunkingSpec;
        let text = "x".repeat(5000);
        let out = o.execute(&[make_doc(&text)]).unwrap();
        assert!(out.len() >= 2);
        let c0: Chunk = serde_json::from_value(out[0].data.clone()).unwrap();
        let c1: Chunk = serde_json::from_value(out[1].data.clone()).unwrap();
        // Second chunk should start before first chunk ends (overlap).
        assert!(c1.byte_range.0 < c0.byte_range.1);
    }

    #[test]
    fn splits_on_boundary_when_possible() {
        let o = ChunkingSpec;
        // Build text with a space near the 2000 boundary.
        let mut text = "a".repeat(1990);
        text.push(' ');
        text.push_str(&"b".repeat(100));
        let out = o.execute(&[make_doc(&text)]).unwrap();
        assert!(out.len() >= 2);
        let c0: Chunk = serde_json::from_value(out[0].data.clone()).unwrap();
        // Should have split at the space (index 1991) rather than mid-token.
        assert_eq!(c0.byte_range.1, 1991);
    }

    #[test]
    fn rejects_wrong_input_type() {
        let o = ChunkingSpec;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "SourceDoc"),
            json!({"source_id": "x"}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn rejects_wrong_arity() {
        let o = ChunkingSpec;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn deterministic_output() {
        let o = ChunkingSpec;
        let text = "hello world ".repeat(500);
        let a = o.execute(&[make_doc(&text)]).unwrap();
        let b = o.execute(&[make_doc(&text)]).unwrap();
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.hash, y.hash);
            assert_eq!(x.data, y.data);
        }
    }
}