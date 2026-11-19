use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Batch;
use serde::{Deserialize, Serialize};

/// A single deletion event: a source id whose derived artifacts must be
/// purged from every downstream store.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeletionEvent {
    pub source_id: String,
    /// Chunk ids derived from the source (chunks, extractions, triples,
    /// embeddings, indexes all key off these).
    pub chunk_ids: Vec<String>,
    /// Triple ids / keys derived from the source.
    pub triple_keys: Vec<String>,
    /// Embedding vector ids derived from the source.
    pub vector_ids: Vec<String>,
    /// Index entry keys derived from the source.
    pub index_keys: Vec<String>,
}

/// The propagation plan: the ordered set of store operations that must be
/// applied so nothing deleted lingers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropagationPlan {
    pub source_id: String,
    pub chunk_ids: Vec<String>,
    pub triple_keys: Vec<String>,
    pub vector_ids: Vec<String>,
    pub index_keys: Vec<String>,
    /// Deterministic ordering of the stores to purge, in pipeline order.
    pub store_order: Vec<String>,
}

/// DeletionPropagation: WO-118 (wiring): re-implement the accepted WO-118 DeletionPropagation as a typed organelle with input %global:Batch and output %global:Batch. Deletion propagation: a source deletion event propagates through chunks, extractions, triples, embeddings, and indexes; nothing deleted lingers in any store. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeletionPropagation;

impl DeletionPropagation {
    fn plan_from_batch(batch: &Batch, events: &[DeletionEvent]) -> PropagationPlan {
        let mut chunk_ids: Vec<String> = Vec::new();
        let mut triple_keys: Vec<String> = Vec::new();
        let mut vector_ids: Vec<String> = Vec::new();
        let mut index_keys: Vec<String> = Vec::new();
        let mut source_id = String::new();

        for ev in events {
            if source_id.is_empty() {
                source_id = ev.source_id.clone();
            }
            for c in &ev.chunk_ids {
                if !chunk_ids.contains(c) {
                    chunk_ids.push(c.clone());
                }
            }
            for t in &ev.triple_keys {
                if !triple_keys.contains(t) {
                    triple_keys.push(t.clone());
                }
            }
            for v in &ev.vector_ids {
                if !vector_ids.contains(v) {
                    vector_ids.push(v.clone());
                }
            }
            for i in &ev.index_keys {
                if !index_keys.contains(i) {
                    index_keys.push(i.clone());
                }
            }
        }

        // Deterministic ordering: sort each store's keys so the plan is
        // reproducible regardless of input event order.
        chunk_ids.sort();
        triple_keys.sort();
        vector_ids.sort();
        index_keys.sort();

        let store_order = vec![
            "chunks".to_string(),
            "extractions".to_string(),
            "triples".to_string(),
            "embeddings".to_string(),
            "indexes".to_string(),
        ];

        let _ = batch;
        PropagationPlan {
            source_id,
            chunk_ids,
            triple_keys,
            vector_ids,
            index_keys,
            store_order,
        }
    }
}

impl Organelle for DeletionPropagation {
    fn name(&self) -> &str {
        "deletion-propagation"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Batch" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Batch".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let batch: Batch = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Batch: {e}"))
        })?;

        // The deletion events ride along in the batch manifest payload as
        // an optional `deletions` array. Absent => no-op propagation.
        let events: Vec<DeletionEvent> = match input.data.get("deletions") {
            Some(v) => serde_json::from_value(v.clone()).map_err(|e| {
                OrganelleError::ExecutionFailed(format!(
                    "failed to deserialize deletion events: {e}"
                ))
            })?,
            None => Vec::new(),
        };

        let plan = Self::plan_from_batch(&batch, &events);

        let out_batch = Batch {
            batch_id: batch.batch_id.clone(),
            stage: batch.stage,
            manifest_hash: batch.manifest_hash.clone(),
            receipt_chain_head: batch.receipt_chain_head.clone(),
        };

        let mut out_value = serde_json::to_value(&out_batch).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Batch: {e}"))
        })?;
        let plan_value = serde_json::to_value(&plan).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize plan: {e}"))
        })?;
        if let serde_json::Value::Object(ref mut map) = out_value {
            map.insert("propagation".to_string(), plan_value);
        }

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            out_value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Stage;

    fn batch() -> Batch {
        Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        }
    }

    fn tv(batch: &Batch, deletions: Option<serde_json::Value>) -> TypedValue {
        let mut v = serde_json::to_value(batch).unwrap();
        if let Some(d) = deletions {
            if let serde_json::Value::Object(ref mut m) = v {
                m.insert("deletions".to_string(), d);
            }
        }
        TypedValue::new(TypeRef::new(Layer::Global, "Batch"), v)
    }

    #[test]
    fn membrane_smoke() {
        let o = DeletionPropagation;
        assert_eq!(o.name(), "deletion-propagation");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = DeletionPropagation;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = DeletionPropagation;
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[bad]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn no_deletions_is_noop_plan() {
        let o = DeletionPropagation;
        let out = o.execute(&[tv(&batch(), None)]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");
        let plan = &out[0].data["propagation"];
        assert_eq!(plan["source_id"], "");
        assert_eq!(plan["chunk_ids"].as_array().unwrap().len(), 0);
        assert_eq!(plan["store_order"].as_array().unwrap().len(), 5);
    }

    #[test]
    fn propagates_through_all_stores() {
        let o = DeletionPropagation;
        let deletions = serde_json::json!([
            {
                "source_id": "s1",
                "chunk_ids": ["c2", "c1"],
                "triple_keys": ["t2", "t1"],
                "vector_ids": ["v1"],
                "index_keys": ["i1"]
            }
        ]);
        let out = o.execute(&[tv(&batch(), Some(deletions))]).unwrap();
        let plan = &out[0].data["propagation"];
        assert_eq!(plan["source_id"], "s1");
        // Sorted deterministically.
        assert_eq!(plan["chunk_ids"], serde_json::json!(["c1", "c2"]));
        assert_eq!(plan["triple_keys"], serde_json::json!(["t1", "t2"]));
        assert_eq!(plan["vector_ids"], serde_json::json!(["v1"]));
        assert_eq!(plan["index_keys"], serde_json::json!(["i1"]));
        assert_eq!(
            plan["store_order"],
            serde_json::json!([
                "chunks",
                "extractions",
                "triples",
                "embeddings",
                "indexes"
            ])
        );
    }

    #[test]
    fn deduplicates_across_events() {
        let o = DeletionPropagation;
        let deletions = serde_json::json!([
            {
                "source_id": "s1",
                "chunk_ids": ["c1"],
                "triple_keys": [],
                "vector_ids": [],
                "index_keys": []
            },
            {
                "source_id": "s1",
                "chunk_ids": ["c1", "c2"],
                "triple_keys": [],
                "vector_ids": [],
                "index_keys": []
            }
        ]);
        let out = o.execute(&[tv(&batch(), Some(deletions))]).unwrap();
        let plan = &out[0].data["propagation"];
        assert_eq!(plan["chunk_ids"], serde_json::json!(["c1", "c2"]));
    }

    #[test]
    fn output_batch_preserved() {
        let o = DeletionPropagation;
        let b = batch();
        let out = o.execute(&[tv(&b, None)]).unwrap();
        let back: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(back.batch_id, b.batch_id);
        assert_eq!(back.stage, b.stage);
        assert_eq!(back.manifest_hash, b.manifest_hash);
        assert_eq!(back.receipt_chain_head, b.receipt_chain_head);
    }
}