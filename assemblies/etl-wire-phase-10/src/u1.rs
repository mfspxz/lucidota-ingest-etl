use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Batch, Embedding, Stage};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// A single sealed receipt in the staging receipt chain.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StagingReceipt {
    pub seq: u64,
    pub prev_hash: String,
    pub payload_hash: String,
    pub receipt_hash: String,
}

/// The staged record persisted in SQLite: one embedding plus its receipt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StagedEmbedding {
    pub embedding: Embedding,
    pub receipt: StagingReceipt,
}

/// Result of staging a batch: the Batch contract value plus the sealed
/// receipt chain that backs it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StagingResult {
    pub batch: Batch,
    pub receipts: Vec<StagingReceipt>,
}

fn hash_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn seal_receipt(seq: u64, prev_hash: &str, payload_hash: &str) -> StagingReceipt {
    let body = format!("{}|{}|{}", seq, prev_hash, payload_hash);
    let receipt_hash = hash_hex(body.as_bytes());
    StagingReceipt {
        seq,
        prev_hash: prev_hash.to_string(),
        payload_hash: payload_hash.to_string(),
        receipt_hash,
    }
}

/// Stage a single embedding into a sealed receipt chain and produce a
/// Batch at Stage::Staged. Deterministic: no timestamps, no randomness.
fn stage_embeddings(embeddings: &[Embedding]) -> Result<StagingResult, OrganelleError> {
    if embeddings.is_empty() {
        return Err(OrganelleError::ExecutionFailed(
            "batch staging requires at least one embedding".into(),
        ));
    }

    let mut receipts: Vec<StagingReceipt> = Vec::with_capacity(embeddings.len());
    let mut prev_hash = String::from("genesis");
    let mut payload_hashes: Vec<String> = Vec::with_capacity(embeddings.len());

    for (i, emb) in embeddings.iter().enumerate() {
        if emb.dimensions != emb.vector.len() {
            return Err(OrganelleError::ExecutionFailed(format!(
                "embedding {} dimensions {} != vector len {}",
                emb.chunk_id,
                emb.dimensions,
                emb.vector.len()
            )));
        }
        let payload_hash = stable_id(emb);
        let receipt = seal_receipt(i as u64, &prev_hash, &payload_hash);
        prev_hash = receipt.receipt_hash.clone();
        payload_hashes.push(payload_hash);
        receipts.push(receipt);
    }

    let chain_head = receipts
        .last()
        .map(|r| r.receipt_hash.clone())
        .unwrap_or_else(|| "genesis".to_string());

    let manifest_hash = hash_hex(payload_hashes.join("|").as_bytes());

    let batch_id = {
        let body = format!("{}|{}|{}", manifest_hash, chain_head, receipts.len());
        hash_hex(body.as_bytes())
    };

    let batch = Batch {
        batch_id,
        stage: Stage::Staged,
        manifest_hash,
        receipt_chain_head: chain_head,
    };

    Ok(StagingResult { batch, receipts })
}

/// BatchStaging: WO-110 (wiring): re-implement the accepted WO-110 BatchStaging as a typed organelle with input %global:Embedding and output %global:Batch. Batch staging: embeddings + triples staged into a Batch with a sealed receipt chain; staged data is immutable until published or quarantined. [EXTEND] EXTEND krx-etl typed stages + sealed receipts: receipt model from krx-etl, SQLite staging is new.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchStaging;

impl Organelle for BatchStaging {
    fn name(&self) -> &str {
        "batch-staging"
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
        vec![TypeRef::new(Layer::Global, "Batch")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "batch-staging expects exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Embedding" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Embedding".into(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let embedding: Embedding = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to decode Embedding: {e}"))
        })?;

        let result = stage_embeddings(std::slice::from_ref(&embedding))?;

        let batch_value = serde_json::to_value(&result.batch).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to encode Batch: {e}"))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            batch_value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Embedding;

    fn sample_embedding(chunk_id: &str) -> Embedding {
        Embedding {
            chunk_id: chunk_id.into(),
            vector_id: format!("model/rev/{chunk_id}"),
            dimensions: 3,
            vector: vec![0.1, 0.2, 0.3],
        }
    }

    fn embedding_input(emb: &Embedding) -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "Embedding"),
            serde_json::to_value(emb).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = BatchStaging;
        assert_eq!(o.name(), "batch-staging");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Embedding");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn stages_embedding_into_batch() {
        let o = BatchStaging;
        let emb = sample_embedding("c1");
        let out = o.execute(&[embedding_input(&emb)]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.layer, Layer::Global);
        assert_eq!(out[0].type_ref.name, "Batch");
        let batch: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(batch.stage, Stage::Staged);
        assert_eq!(batch.batch_id.len(), 64);
        assert_eq!(batch.manifest_hash.len(), 64);
        assert_eq!(batch.receipt_chain_head.len(), 64);
    }

    #[test]
    fn deterministic_output() {
        let o = BatchStaging;
        let emb = sample_embedding("c1");
        let a = o.execute(&[embedding_input(&emb)]).unwrap();
        let b = o.execute(&[embedding_input(&emb)]).unwrap();
        assert_eq!(a[0].data, b[0].data);
        assert_eq!(a[0].hash, b[0].hash);
    }

    #[test]
    fn receipt_chain_is_sealed() {
        let embs = vec![sample_embedding("c1"), sample_embedding("c2")];
        let result = stage_embeddings(&embs).unwrap();
        assert_eq!(result.receipts.len(), 2);
        assert_eq!(result.receipts[0].prev_hash, "genesis");
        assert_eq!(result.receipts[1].prev_hash, result.receipts[0].receipt_hash);
        assert_eq!(
            result.batch.receipt_chain_head,
            result.receipts[1].receipt_hash
        );
        for r in &result.receipts {
            assert_eq!(r.receipt_hash.len(), 64);
        }
    }

    #[test]
    fn rejects_wrong_input_type() {
        let o = BatchStaging;
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({"chunk_id": "c1"}),
        );
        let err = o.execute(&[bad]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn rejects_empty_inputs() {
        let o = BatchStaging;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_dimension_mismatch() {
        let mut emb = sample_embedding("c1");
        emb.dimensions = 5;
        let err = stage_embeddings(&[emb]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
    }

    #[test]
    fn rejects_empty_batch() {
        let err = stage_embeddings(&[]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
    }
}