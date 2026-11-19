use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Embedding;
use serde::{Deserialize, Serialize};

/// A single batch of index rows to reconcile: FTS rows, vector rows, and
/// chunk rows must agree 1:1 by chunk_id.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexBatch {
    /// Chunk ids present in the chunk table for this batch.
    pub chunk_ids: Vec<String>,
    /// Chunk ids present in the FTS index for this batch.
    pub fts_chunk_ids: Vec<String>,
    /// Chunk ids present in the vector index for this batch.
    pub vector_chunk_ids: Vec<String>,
}

/// Result of reconciling one batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexReconciliation {
    pub batch_id: String,
    pub ok: bool,
    pub chunk_count: usize,
    pub fts_count: usize,
    pub vector_count: usize,
    pub orphans_in_fts: Vec<String>,
    pub orphans_in_vector: Vec<String>,
    pub orphans_in_chunks: Vec<String>,
}

/// IndexConsistencyChecks: WO-106 (wiring): re-implement the accepted WO-106 IndexConsistencyChecks as a typed organelle with input %global:Embedding and output %global:Embedding. Index consistency checks: FTS rows, vector rows, and chunk rows reconcile 1:1 per batch; orphans in any direction fail the batch. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexConsistencyChecks;

impl Organelle for IndexConsistencyChecks {
    fn name(&self) -> &str { "index-consistency-checks" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Embedding")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Embedding")] }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Embedding" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Embedding".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        // The payload is an Embedding plus an optional reconciliation batch.
        // We accept either:
        //   - an object with "embedding" and "batch" fields, or
        //   - a bare Embedding (in which case we synthesize a trivial batch
        //     containing only that chunk_id in all three sets).
        let value = input.data.clone();

        let (embedding, batch) = if value.get("batch").is_some() {
            let embedding: Embedding = serde_json::from_value(
                value
                    .get("embedding")
                    .cloned()
                    .ok_or_else(|| {
                        OrganelleError::ExecutionFailed(
                            "missing 'embedding' field in payload".into(),
                        )
                    })?,
            )
            .map_err(|e| {
                OrganelleError::ExecutionFailed(format!("invalid embedding: {e}"))
            })?;
            let batch: IndexBatch = serde_json::from_value(
                value.get("batch").cloned().ok_or_else(|| {
                    OrganelleError::ExecutionFailed("missing 'batch' field in payload".into())
                })?,
            )
            .map_err(|e| OrganelleError::ExecutionFailed(format!("invalid batch: {e}")))?;
            (embedding, batch)
        } else {
            let embedding: Embedding = serde_json::from_value(value).map_err(|e| {
                OrganelleError::ExecutionFailed(format!("invalid embedding: {e}"))
            })?;
            let batch = IndexBatch {
                chunk_ids: vec![embedding.chunk_id.clone()],
                fts_chunk_ids: vec![embedding.chunk_id.clone()],
                vector_chunk_ids: vec![embedding.chunk_id.clone()],
            };
            (embedding, batch)
        };

        let reconciliation = reconcile(&embedding.chunk_id, &batch);

        if !reconciliation.ok {
            return Err(OrganelleError::ExecutionFailed(format!(
                "index consistency check failed for batch {}: orphans_in_fts={:?} orphans_in_vector={:?} orphans_in_chunks={:?}",
                reconciliation.batch_id,
                reconciliation.orphans_in_fts,
                reconciliation.orphans_in_vector,
                reconciliation.orphans_in_chunks,
            )));
        }

        // Output: the same Embedding, with the reconciliation attached so
        // downstream stages can observe the check result.
        let mut out_value = serde_json::to_value(&embedding).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize embedding: {e}"))
        })?;
        if let serde_json::Value::Object(ref mut map) = out_value {
            map.insert(
                "reconciliation".to_string(),
                serde_json::to_value(&reconciliation).map_err(|e| {
                    OrganelleError::OutputInvalid(format!(
                        "failed to serialize reconciliation: {e}"
                    ))
                })?,
            );
        }

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Embedding"),
            out_value,
        )])
    }
}

fn reconcile(batch_id: &str, batch: &IndexBatch) -> IndexReconciliation {
    use std::collections::BTreeSet;

    let chunks: BTreeSet<&String> = batch.chunk_ids.iter().collect();
    let fts: BTreeSet<&String> = batch.fts_chunk_ids.iter().collect();
    let vectors: BTreeSet<&String> = batch.vector_chunk_ids.iter().collect();

    // Orphans in FTS: present in FTS but not in chunks.
    let orphans_in_fts: Vec<String> = fts
        .iter()
        .filter(|id| !chunks.contains(*id))
        .map(|s| (*s).clone())
        .collect();

    // Orphans in vector: present in vector but not in chunks.
    let orphans_in_vector: Vec<String> = vectors
        .iter()
        .filter(|id| !chunks.contains(*id))
        .map(|s| (*s).clone())
        .collect();

    // Orphans in chunks: present in chunks but missing from FTS or vector.
    let orphans_in_chunks: Vec<String> = chunks
        .iter()
        .filter(|id| !fts.contains(*id) || !vectors.contains(*id))
        .map(|s| (*s).clone())
        .collect();

    let ok = orphans_in_fts.is_empty()
        && orphans_in_vector.is_empty()
        && orphans_in_chunks.is_empty()
        && chunks.len() == fts.len()
        && chunks.len() == vectors.len();

    IndexReconciliation {
        batch_id: batch_id.to_string(),
        ok,
        chunk_count: chunks.len(),
        fts_count: fts.len(),
        vector_count: vectors.len(),
        orphans_in_fts,
        orphans_in_vector,
        orphans_in_chunks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn embedding(chunk_id: &str) -> Embedding {
        Embedding {
            chunk_id: chunk_id.to_string(),
            vector_id: format!("model/rev/{chunk_id}"),
            dimensions: 3,
            vector: vec![0.1, 0.2, 0.3],
        }
    }

    fn tv(value: serde_json::Value) -> TypedValue {
        TypedValue::new(TypeRef::new(Layer::Global, "Embedding"), value)
    }

    #[test]
    fn membrane_smoke() {
        let o = IndexConsistencyChecks;
        assert_eq!(o.name(), "index-consistency-checks");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Embedding");
        assert_eq!(o.outputs()[0].name, "Embedding");
    }

    #[test]
    fn bare_embedding_passes() {
        let o = IndexConsistencyChecks;
        let e = embedding("c1");
        let out = o.execute(&[tv(serde_json::to_value(&e).unwrap())]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Embedding");
        let rec = out[0].data.get("reconciliation").unwrap();
        assert_eq!(rec.get("ok").unwrap().as_bool().unwrap(), true);
    }

    #[test]
    fn consistent_batch_passes() {
        let o = IndexConsistencyChecks;
        let e = embedding("c1");
        let payload = json!({
            "embedding": serde_json::to_value(&e).unwrap(),
            "batch": {
                "chunk_ids": ["c1", "c2"],
                "fts_chunk_ids": ["c1", "c2"],
                "vector_chunk_ids": ["c1", "c2"],
            }
        });
        let out = o.execute(&[tv(payload)]).unwrap();
        let rec = out[0].data.get("reconciliation").unwrap();
        assert_eq!(rec.get("ok").unwrap().as_bool().unwrap(), true);
        assert_eq!(rec.get("chunk_count").unwrap().as_u64().unwrap(), 2);
    }

    #[test]
    fn orphan_in_fts_fails() {
        let o = IndexConsistencyChecks;
        let e = embedding("c1");
        let payload = json!({
            "embedding": serde_json::to_value(&e).unwrap(),
            "batch": {
                "chunk_ids": ["c1"],
                "fts_chunk_ids": ["c1", "ghost"],
                "vector_chunk_ids": ["c1"],
            }
        });
        let err = o.execute(&[tv(payload)]).unwrap_err();
        match err {
            OrganelleError::ExecutionFailed(msg) => {
                assert!(msg.contains("ghost"), "msg was: {msg}");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn orphan_in_vector_fails() {
        let o = IndexConsistencyChecks;
        let e = embedding("c1");
        let payload = json!({
            "embedding": serde_json::to_value(&e).unwrap(),
            "batch": {
                "chunk_ids": ["c1"],
                "fts_chunk_ids": ["c1"],
                "vector_chunk_ids": ["c1", "ghost"],
            }
        });
        let err = o.execute(&[tv(payload)]).unwrap_err();
        match err {
            OrganelleError::ExecutionFailed(msg) => {
                assert!(msg.contains("ghost"), "msg was: {msg}");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn orphan_in_chunks_fails() {
        let o = IndexConsistencyChecks;
        let e = embedding("c1");
        let payload = json!({
            "embedding": serde_json::to_value(&e).unwrap(),
            "batch": {
                "chunk_ids": ["c1", "c2"],
                "fts_chunk_ids": ["c1"],
                "vector_chunk_ids": ["c1"],
            }
        });
        let err = o.execute(&[tv(payload)]).unwrap_err();
        match err {
            OrganelleError::ExecutionFailed(msg) => {
                assert!(msg.contains("c2"), "msg was: {msg}");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn wrong_input_count_rejected() {
        let o = IndexConsistencyChecks;
        let err = o.execute(&[]).unwrap_err();
        assert!(matches!(err, OrganelleError::MembraneRejected(_)));
    }

    #[test]
    fn wrong_type_rejected() {
        let o = IndexConsistencyChecks;
        let bad = TypedValue::new(TypeRef::new(Layer::Global, "Chunk"), json!({}));
        let err = o.execute(&[bad]).unwrap_err();
        assert!(matches!(err, OrganelleError::TypeMismatch { .. }));
    }
}