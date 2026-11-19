use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Batch, Chunk, Stage};
use serde::{Deserialize, Serialize};

/// Per-chunk quality signal recorded in the ledger.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkQualitySignal {
    pub chunk_id: String,
    pub source_id: String,
    pub char_count: usize,
    pub byte_count: usize,
    pub word_count: usize,
    pub non_whitespace_ratio: f64,
    pub quality_score: f64,
    pub accepted: bool,
}

/// Summary of the ledger for the run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkQualitySummary {
    pub total_chunks: usize,
    pub accepted_chunks: usize,
    pub rejected_chunks: usize,
    pub mean_quality: f64,
    pub signals: Vec<ChunkQualitySignal>,
}

/// ChunkQualityLedger: WO-066 (wiring): re-implement the accepted WO-066 ChunkQualityLedger as a typed organelle with input %global:Chunk and output %global:Batch. Chunk quality ledger: per-chunk quality signals recorded; the batch carries the ledger summary for the run. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkQualityLedger;

const MIN_QUALITY: f64 = 0.5;

fn evaluate_chunk(chunk: &Chunk) -> ChunkQualitySignal {
    let text = &chunk.text;
    let char_count = text.chars().count();
    let byte_count = text.len();
    let word_count = text.split_whitespace().count();
    let non_ws = text.chars().filter(|c| !c.is_whitespace()).count();
    let non_whitespace_ratio = if char_count == 0 {
        0.0
    } else {
        non_ws as f64 / char_count as f64
    };
    // Deterministic quality heuristic: blend of non-whitespace ratio and
    // a length factor that saturates at 200 chars.
    let length_factor = if char_count == 0 {
        0.0
    } else {
        (char_count as f64 / 200.0).min(1.0)
    };
    let quality_score = (0.5 * non_whitespace_ratio + 0.5 * length_factor).clamp(0.0, 1.0);
    let accepted = quality_score >= MIN_QUALITY && word_count > 0;
    ChunkQualitySignal {
        chunk_id: chunk.chunk_id.clone(),
        source_id: chunk.source_id.clone(),
        char_count,
        byte_count,
        word_count,
        non_whitespace_ratio,
        quality_score,
        accepted,
    }
}

impl Organelle for ChunkQualityLedger {
    fn name(&self) -> &str {
        "chunk-quality-ledger"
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
        vec![TypeRef::new(Layer::Global, "Batch")]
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
        let chunk: Chunk = serde_json::from_value(input.data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("invalid Chunk: {e}")))?;

        let signal = evaluate_chunk(&chunk);
        let accepted = signal.accepted;
        let quality_score = signal.quality_score;
        let summary = ChunkQualitySummary {
            total_chunks: 1,
            accepted_chunks: if accepted { 1 } else { 0 },
            rejected_chunks: if accepted { 0 } else { 1 },
            mean_quality: quality_score,
            signals: vec![signal],
        };

        let summary_hash = stable_id(&summary);
        let batch = Batch {
            batch_id: format!("cql-{}", &summary_hash[..16.min(summary_hash.len())]),
            stage: if accepted {
                Stage::Validated
            } else {
                Stage::Quarantined
            },
            manifest_hash: summary_hash.clone(),
            receipt_chain_head: summary_hash,
        };

        let data = serde_json::to_value(&batch)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize Batch: {e}")))?;
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(text: &str) -> Chunk {
        Chunk {
            chunk_id: "c1".into(),
            source_id: "s1".into(),
            text: text.into(),
            byte_range: (0, text.len()),
            chunk_size: 2000,
        }
    }

    fn run(c: Chunk) -> Batch {
        let o = ChunkQualityLedger;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::to_value(&c).unwrap(),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");
        serde_json::from_value(out[0].data.clone()).unwrap()
    }

    #[test]
    fn membrane_smoke() {
        let o = ChunkQualityLedger;
        assert_eq!(o.name(), "chunk-quality-ledger");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Chunk");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn good_chunk_validated() {
        let b = run(chunk("this is a reasonably long chunk of text with many words in it"));
        assert_eq!(b.stage, Stage::Validated);
        assert!(!b.batch_id.is_empty());
        assert_eq!(b.manifest_hash.len(), 64);
    }

    #[test]
    fn empty_chunk_quarantined() {
        let b = run(chunk(""));
        assert_eq!(b.stage, Stage::Quarantined);
    }

    #[test]
    fn whitespace_only_quarantined() {
        let b = run(chunk("     \n\t   "));
        assert_eq!(b.stage, Stage::Quarantined);
    }

    #[test]
    fn deterministic() {
        let a = run(chunk("deterministic content for the ledger test"));
        let b = run(chunk("deterministic content for the ledger test"));
        assert_eq!(a, b);
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = ChunkQualityLedger;
        assert!(o.execute(&[]).is_err());
    }

    #[test]
    fn rejects_wrong_type() {
        let o = ChunkQualityLedger;
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!("nope"),
        );
        match o.execute(&[bad]) {
            Err(OrganelleError::TypeMismatch { .. }) => {}
            other => panic!("expected TypeMismatch, got {other:?}"),
        }
    }

    #[test]
    fn signal_fields_populated() {
        let c = chunk("hello world");
        let s = evaluate_chunk(&c);
        assert_eq!(s.chunk_id, "c1");
        assert_eq!(s.source_id, "s1");
        assert_eq!(s.word_count, 2);
        assert_eq!(s.char_count, 11);
        assert_eq!(s.byte_count, 11);
        assert!(s.non_whitespace_ratio > 0.0);
    }
}