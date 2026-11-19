use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Stage, stable_id};
use serde::{Deserialize, Serialize};

/// A single artifact reference that may be invalidated downstream of a
/// changed source. Plain data struct — not the organelle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRef {
    pub kind: String,
    pub id: String,
    pub source_id: String,
}

/// The selective-invalidation plan: which artifacts are invalidated and
/// which are retained, given a set of changed sources.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InvalidationPlan {
    pub changed_sources: Vec<String>,
    pub invalidated: Vec<ArtifactRef>,
    pub retained: Vec<ArtifactRef>,
    pub plan_id: String,
}

/// SelectiveInvalidation: WO-116 (wiring): re-implement the accepted WO-116 SelectiveInvalidation as a typed organelle with input %global:Batch and output %global:Batch. Selective invalidation: a changed source invalidates only its downstream artifacts (chunks, extractions, triples, embeddings), never the whole batch. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectiveInvalidation;

impl SelectiveInvalidation {
    /// Compute the selective invalidation plan for a batch given the set
    /// of changed source ids. Only artifacts whose `source_id` is in the
    /// changed set are invalidated; everything else is retained.
    fn plan(changed_sources: &[String], artifacts: &[ArtifactRef]) -> InvalidationPlan {
        let mut invalidated = Vec::new();
        let mut retained = Vec::new();
        for a in artifacts {
            if changed_sources.iter().any(|s| s == &a.source_id) {
                invalidated.push(a.clone());
            } else {
                retained.push(a.clone());
            }
        }
        let mut plan = InvalidationPlan {
            changed_sources: changed_sources.to_vec(),
            invalidated,
            retained,
            plan_id: String::new(),
        };
        plan.plan_id = stable_id(&plan);
        plan
    }
}

impl Organelle for SelectiveInvalidation {
    fn name(&self) -> &str { "selective-invalidation" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Batch")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Batch")] }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Batch" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Batch".into(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        // Deserialize the batch payload. The batch carries the changed
        // source set and the artifact inventory in its manifest hash
        // envelope; we accept an envelope object with optional fields.
        let batch: Batch = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("invalid Batch payload: {e}"))
        })?;

        // The batch envelope may carry a selective-invalidation request
        // alongside the contract Batch fields. Read it from the raw data
        // so we never re-declare the contract struct.
        let changed_sources: Vec<String> = input
            .data
            .get("changed_sources")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let artifacts: Vec<ArtifactRef> = input
            .data
            .get("artifacts")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();

        let plan = Self::plan(&changed_sources, &artifacts);

        // Emit the batch unchanged in stage/identity, but advance the
        // receipt chain head to commit the invalidation plan. The batch
        // itself is never wholesale invalidated.
        let mut out_batch = batch.clone();
        out_batch.receipt_chain_head = plan.plan_id.clone();
        if out_batch.stage == Stage::Staged {
            out_batch.stage = Stage::Validated;
        }

        let mut out_value = serde_json::to_value(&out_batch).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Batch: {e}"))
        })?;
        if let Some(obj) = out_value.as_object_mut() {
            obj.insert(
                "invalidation_plan".to_string(),
                serde_json::to_value(&plan).map_err(|e| {
                    OrganelleError::OutputInvalid(format!("failed to serialize plan: {e}"))
                })?,
            );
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
    use serde_json::json;

    fn batch_value() -> serde_json::Value {
        json!({
            "batch_id": "b1",
            "stage": "staged",
            "manifest_hash": "mh",
            "receipt_chain_head": "rh",
            "changed_sources": ["s1"],
            "artifacts": [
                {"kind": "chunk", "id": "c1", "source_id": "s1"},
                {"kind": "extraction", "id": "e1", "source_id": "s1"},
                {"kind": "triple", "id": "t1", "source_id": "s1"},
                {"kind": "embedding", "id": "v1", "source_id": "s1"},
                {"kind": "chunk", "id": "c2", "source_id": "s2"},
                {"kind": "embedding", "id": "v2", "source_id": "s2"}
            ]
        })
    }

    #[test]
    fn membrane_smoke() {
        let o = SelectiveInvalidation;
        assert_eq!(o.name(), "selective-invalidation");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn invalidates_only_downstream_of_changed_source() {
        let o = SelectiveInvalidation;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            batch_value(),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");

        let plan = &out[0].data["invalidation_plan"];
        let invalidated = plan["invalidated"].as_array().unwrap();
        let retained = plan["retained"].as_array().unwrap();
        assert_eq!(invalidated.len(), 4);
        assert_eq!(retained.len(), 2);
        for a in invalidated {
            assert_eq!(a["source_id"], "s1");
        }
        for a in retained {
            assert_eq!(a["source_id"], "s2");
        }
    }

    #[test]
    fn batch_is_not_wholesale_invalidated() {
        let o = SelectiveInvalidation;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            batch_value(),
        );
        let out = o.execute(&[input]).unwrap();
        // Batch identity preserved; only receipt head advanced.
        assert_eq!(out[0].data["batch_id"], "b1");
        assert_eq!(out[0].data["manifest_hash"], "mh");
        assert_ne!(out[0].data["receipt_chain_head"], "rh");
        assert_eq!(out[0].data["stage"], "validated");
    }

    #[test]
    fn deterministic_plan_id() {
        let o = SelectiveInvalidation;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            batch_value(),
        );
        let a = o.execute(&[input.clone()]).unwrap();
        let b = o.execute(&[input]).unwrap();
        assert_eq!(a[0].data, b[0].data);
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = SelectiveInvalidation;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = SelectiveInvalidation;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            json!({}),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }
}