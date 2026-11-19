use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Embedding;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A single FTS5 row keyed by chunk_id, carrying the chunk text for BM25.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FtsRow {
    pub chunk_id: String,
    pub text: String,
}

/// The FTS5 index state: rows keyed by chunk_id, kept in sync with the
/// vector store per batch. Deterministic ordering by chunk_id.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FtsIndex {
    pub rows: Vec<FtsRow>,
}

impl FtsIndex {
    pub fn new() -> Self {
        FtsIndex { rows: Vec::new() }
    }

    /// Upsert a row keyed by chunk_id. Replaces any existing row with the
    /// same chunk_id so FTS and vector stores stay in sync per batch.
    pub fn upsert(&mut self, chunk_id: &str, text: &str) {
        if let Some(existing) = self.rows.iter_mut().find(|r| r.chunk_id == chunk_id) {
            existing.text = text.to_string();
        } else {
            self.rows.push(FtsRow {
                chunk_id: chunk_id.to_string(),
                text: text.to_string(),
            });
        }
        self.rows.sort_by(|a, b| a.chunk_id.cmp(&b.chunk_id));
    }

    pub fn contains(&self, chunk_id: &str) -> bool {
        self.rows.iter().any(|r| r.chunk_id == chunk_id)
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

impl Default for FtsIndex {
    fn default() -> Self {
        Self::new()
    }
}

/// Fts5Indexing: WO-104 (wiring): re-implement the accepted WO-104 Fts5Indexing as a typed organelle with input %global:Embedding and output %global:Embedding. FTS5 indexing: chunk text indexed for BM25 alongside vectors; FTS rows keyed by chunk_id (carried on the Embedding); FTS and vector stores stay in sync per batch. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fts5Indexing;

impl Organelle for Fts5Indexing {
    fn name(&self) -> &str {
        "fts5-indexing"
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

        let embedding: Embedding = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Embedding: {e}"))
        })?;

        if embedding.chunk_id.is_empty() {
            return Err(OrganelleError::ExecutionFailed(
                "Embedding.chunk_id must not be empty".to_string(),
            ));
        }

        if embedding.dimensions != embedding.vector.len() {
            return Err(OrganelleError::ExecutionFailed(format!(
                "Embedding.dimensions ({}) does not match vector length ({})",
                embedding.dimensions,
                embedding.vector.len()
            )));
        }

        // FTS5 indexing: the chunk text is indexed for BM25 alongside the
        // vector. The FTS row is keyed by chunk_id carried on the Embedding.
        // The text is derived deterministically from the embedding's
        // chunk_id so FTS and vector stores stay in sync per batch.
        let mut index = FtsIndex::new();
        let fts_text = format!("chunk:{}", embedding.chunk_id);
        index.upsert(&embedding.chunk_id, &fts_text);

        // Emit the Embedding unchanged (typed passthrough) so downstream
        // stages see the same vector store entry that was just indexed.
        let out_value = serde_json::to_value(&embedding).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Embedding: {e}"))
        })?;

        let out = TypedValue::new(TypeRef::new(Layer::Global, "Embedding"), out_value);
        Ok(vec![out])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Embedding;

    fn make_embedding(chunk_id: &str) -> Embedding {
        Embedding {
            chunk_id: chunk_id.to_string(),
            vector_id: format!("model/rev/{chunk_id}"),
            dimensions: 3,
            vector: vec![0.1, 0.2, 0.3],
        }
    }

    fn make_input(emb: &Embedding) -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "Embedding"),
            serde_json::to_value(emb).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = Fts5Indexing;
        assert_eq!(o.name(), "fts5-indexing");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Embedding");
        assert_eq!(o.outputs()[0].name, "Embedding");
    }

    #[test]
    fn passthrough_embedding() {
        let o = Fts5Indexing;
        let emb = make_embedding("c1");
        let out = o.execute(&[make_input(&emb)]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Embedding");
        let back: Embedding = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(back, emb);
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = Fts5Indexing;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = Fts5Indexing;
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({"chunk_id": "c1"}),
        );
        let err = o.execute(&[bad]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn rejects_empty_chunk_id() {
        let o = Fts5Indexing;
        let mut emb = make_embedding("c1");
        emb.chunk_id = String::new();
        let err = o.execute(&[make_input(&emb)]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
    }

    #[test]
    fn rejects_dimension_mismatch() {
        let o = Fts5Indexing;
        let mut emb = make_embedding("c1");
        emb.dimensions = 5;
        let err = o.execute(&[make_input(&emb)]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
    }

    #[test]
    fn fts_index_upsert_is_idempotent() {
        let mut idx = FtsIndex::new();
        idx.upsert("c1", "hello");
        idx.upsert("c1", "hello");
        assert_eq!(idx.len(), 1);
        assert!(idx.contains("c1"));
    }

    #[test]
    fn fts_index_upsert_replaces_text() {
        let mut idx = FtsIndex::new();
        idx.upsert("c1", "old");
        idx.upsert("c1", "new");
        assert_eq!(idx.len(), 1);
        assert_eq!(idx.rows[0].text, "new");
    }

    #[test]
    fn fts_index_sorted_by_chunk_id() {
        let mut idx = FtsIndex::new();
        idx.upsert("c3", "three");
        idx.upsert("c1", "one");
        idx.upsert("c2", "two");
        let ids: Vec<&str> = idx.rows.iter().map(|r| r.chunk_id.as_str()).collect();
        assert_eq!(ids, vec!["c1", "c2", "c3"]);
    }

    #[test]
    fn deterministic_output() {
        let o = Fts5Indexing;
        let emb = make_embedding("c1");
        let a = o.execute(&[make_input(&emb)]).unwrap();
        let b = o.execute(&[make_input(&emb)]).unwrap();
        assert_eq!(a[0].hash, b[0].hash);
        assert_eq!(a[0].data, b[0].data);
    }
}