use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Batch, Stage};
use serde::{Deserialize, Serialize};

/// Sealing record for a batch publication (krx-etl manifest sealing model).
/// A batch is sealed exactly once; the seal binds the batch identity to its
/// manifest hash and receipt chain head, so publication is all-or-nothing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchSeal {
    pub batch_id: String,
    pub manifest_hash: String,
    pub receipt_chain_head: String,
    pub seal_hash: String,
}

impl BatchSeal {
    /// Compute the seal hash from the sealed fields (deterministic).
    fn compute(batch_id: &str, manifest_hash: &str, receipt_chain_head: &str) -> String {
        #[derive(Serialize)]
        struct SealInput<'a> {
            batch_id: &'a str,
            manifest_hash: &'a str,
            receipt_chain_head: &'a str,
        }
        stable_id(&SealInput {
            batch_id,
            manifest_hash,
            receipt_chain_head,
        })
    }

    fn verify(&self) -> bool {
        let expected = Self::compute(
            &self.batch_id,
            &self.manifest_hash,
            &self.receipt_chain_head,
        );
        expected == self.seal_hash
    }
}

/// AtomicPublication: WO-112 (wiring): re-implement the accepted WO-112 AtomicPublication as a typed organelle with input %global:Batch and output %global:Batch. Atomic publication: a batch publishes whole or not at all; partial publication is impossible by construction. [EXTEND] EXTEND krx-etl manifest sealing: sealing model from krx-etl.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtomicPublication;

impl Organelle for AtomicPublication {
    fn name(&self) -> &str {
        "atomic-publication"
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
                "atomic-publication expects exactly 1 input, got {}",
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

        // Sealing model: a batch must be in a publishable stage. Staged and
        // Validated batches are sealed and promoted to Published atomically.
        // Already-Published batches are idempotent (re-sealed, same output).
        // Quarantined batches are rejected — they cannot be published.
        match batch.stage {
            Stage::Quarantined => {
                return Err(OrganelleError::ExecutionFailed(
                    "cannot publish a quarantined batch".to_string(),
                ));
            }
            Stage::Staged | Stage::Validated | Stage::Published => {}
        }

        // Build the seal. The seal binds batch identity, manifest hash, and
        // receipt chain head. Publication is atomic: either the whole seal is
        // produced and the batch is Published, or nothing is emitted.
        let seal_hash = BatchSeal::compute(
            &batch.batch_id,
            &batch.manifest_hash,
            &batch.receipt_chain_head,
        );
        let seal = BatchSeal {
            batch_id: batch.batch_id.clone(),
            manifest_hash: batch.manifest_hash.clone(),
            receipt_chain_head: batch.receipt_chain_head.clone(),
            seal_hash,
        };
        if !seal.verify() {
            return Err(OrganelleError::ExecutionFailed(
                "seal verification failed".to_string(),
            ));
        }

        // Promote to Published atomically. The output Batch carries the
        // Published stage and the same identity fields — no partial state.
        let published = Batch {
            batch_id: batch.batch_id,
            stage: Stage::Published,
            manifest_hash: batch.manifest_hash,
            receipt_chain_head: batch.receipt_chain_head,
        };

        let data = serde_json::to_value(&published).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Batch: {e}"))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batch(stage: Stage) -> Batch {
        Batch {
            batch_id: "b1".into(),
            stage,
            manifest_hash: "mh-abc".into(),
            receipt_chain_head: "rh-def".into(),
        }
    }

    fn input_for(b: &Batch) -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(b).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = AtomicPublication;
        assert_eq!(o.name(), "atomic-publication");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn publishes_staged_batch_atomically() {
        let o = AtomicPublication;
        let b = batch(Stage::Staged);
        let out = o.execute(&[input_for(&b)]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");
        let published: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(published.stage, Stage::Published);
        assert_eq!(published.batch_id, "b1");
        assert_eq!(published.manifest_hash, "mh-abc");
        assert_eq!(published.receipt_chain_head, "rh-def");
    }

    #[test]
    fn publishes_validated_batch() {
        let o = AtomicPublication;
        let b = batch(Stage::Validated);
        let out = o.execute(&[input_for(&b)]).unwrap();
        let published: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(published.stage, Stage::Published);
    }

    #[test]
    fn idempotent_on_published_batch() {
        let o = AtomicPublication;
        let b = batch(Stage::Published);
        let out = o.execute(&[input_for(&b)]).unwrap();
        let published: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(published.stage, Stage::Published);
        assert_eq!(published.batch_id, "b1");
    }

    #[test]
    fn rejects_quarantined_batch() {
        let o = AtomicPublication;
        let b = batch(Stage::Quarantined);
        let err = o.execute(&[input_for(&b)]).unwrap_err();
        match err {
            OrganelleError::ExecutionFailed(msg) => {
                assert!(msg.contains("quarantined"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = AtomicPublication;
        let err = o.execute(&[]).unwrap_err();
        assert!(matches!(err, OrganelleError::MembraneRejected(_)));
    }

    #[test]
    fn rejects_wrong_type_ref() {
        let o = AtomicPublication;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({"chunk_id": "c1"}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        assert!(matches!(err, OrganelleError::TypeMismatch { .. }));
    }

    #[test]
    fn seal_is_deterministic_and_verifies() {
        let s1 = BatchSeal::compute("b1", "mh", "rh");
        let s2 = BatchSeal::compute("b1", "mh", "rh");
        assert_eq!(s1, s2);
        assert_eq!(s1.len(), 64);
        let seal = BatchSeal {
            batch_id: "b1".into(),
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
            seal_hash: s1,
        };
        assert!(seal.verify());
        let mut bad = seal.clone();
        bad.manifest_hash = "other".into();
        assert!(!bad.verify());
    }

    #[test]
    fn output_is_deterministic() {
        let o = AtomicPublication;
        let b = batch(Stage::Staged);
        let a = o.execute(&[input_for(&b)]).unwrap();
        let c = o.execute(&[input_for(&b)]).unwrap();
        assert_eq!(a[0].data, c[0].data);
        assert_eq!(a[0].hash, c[0].hash);
    }
}