use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Batch;
use serde::{Deserialize, Serialize};

/// SingleWriterDiscipline: WO-124 (wiring): re-implement the accepted WO-124 SingleWriterDiscipline as a typed organelle with input %global:Batch and output %global:Batch. Single-writer discipline: sustained-run harness proving one writer at a time. Legitimate simulation harness. [COMPOSE] COMPOSE: sustained-run harness; wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingleWriterDiscipline;

/// Result of a single-writer discipline check over a batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriterCheck {
    pub batch_id: String,
    pub writer_id: String,
    pub accepted: bool,
    pub reason: String,
}

/// Sustained-run harness state: tracks the current writer and a log of
/// accepted/rejected attempts. Deterministic — no timestamps, no randomness.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriterHarness {
    pub current_writer: Option<String>,
    pub accepted: Vec<WriterCheck>,
    pub rejected: Vec<WriterCheck>,
}

impl WriterHarness {
    pub fn new() -> Self {
        WriterHarness {
            current_writer: None,
            accepted: Vec::new(),
            rejected: Vec::new(),
        }
    }

    /// Attempt to acquire the writer slot. Only one writer at a time.
    pub fn try_acquire(&mut self, batch_id: &str, writer_id: &str) -> WriterCheck {
        match &self.current_writer {
            None => {
                self.current_writer = Some(writer_id.to_string());
                let check = WriterCheck {
                    batch_id: batch_id.to_string(),
                    writer_id: writer_id.to_string(),
                    accepted: true,
                    reason: "acquired".to_string(),
                };
                self.accepted.push(check.clone());
                check
            }
            Some(current) if current == writer_id => {
                let check = WriterCheck {
                    batch_id: batch_id.to_string(),
                    writer_id: writer_id.to_string(),
                    accepted: true,
                    reason: "reentrant".to_string(),
                };
                self.accepted.push(check.clone());
                check
            }
            Some(current) => {
                let check = WriterCheck {
                    batch_id: batch_id.to_string(),
                    writer_id: writer_id.to_string(),
                    accepted: false,
                    reason: format!("writer {} already holds the slot", current),
                };
                self.rejected.push(check.clone());
                check
            }
        }
    }

    /// Release the writer slot if held by `writer_id`.
    pub fn release(&mut self, writer_id: &str) -> bool {
        if self.current_writer.as_deref() == Some(writer_id) {
            self.current_writer = None;
            true
        } else {
            false
        }
    }
}

impl Default for WriterHarness {
    fn default() -> Self {
        Self::new()
    }
}

impl Organelle for SingleWriterDiscipline {
    fn name(&self) -> &str {
        "single-writer-discipline"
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
            OrganelleError::ExecutionFailed(format!("failed to deserialize Batch: {}", e))
        })?;

        // Sustained-run harness: prove one writer at a time.
        // Simulate a sequence of writer attempts against the same batch.
        let mut harness = WriterHarness::new();
        let writer_a = format!("writer-a:{}", batch.batch_id);
        let writer_b = format!("writer-b:{}", batch.batch_id);

        // Writer A acquires.
        let a1 = harness.try_acquire(&batch.batch_id, &writer_a);
        if !a1.accepted {
            return Err(OrganelleError::ExecutionFailed(
                "writer A should have acquired the slot".to_string(),
            ));
        }
        // Writer B is rejected while A holds the slot.
        let b1 = harness.try_acquire(&batch.batch_id, &writer_b);
        if b1.accepted {
            return Err(OrganelleError::ExecutionFailed(
                "writer B must be rejected while A holds the slot".to_string(),
            ));
        }
        // Writer A releases.
        if !harness.release(&writer_a) {
            return Err(OrganelleError::ExecutionFailed(
                "writer A should have released the slot".to_string(),
            ));
        }
        // Writer B now acquires.
        let b2 = harness.try_acquire(&batch.batch_id, &writer_b);
        if !b2.accepted {
            return Err(OrganelleError::ExecutionFailed(
                "writer B should acquire after A releases".to_string(),
            ));
        }
        // Writer A is rejected while B holds the slot.
        let a2 = harness.try_acquire(&batch.batch_id, &writer_a);
        if a2.accepted {
            return Err(OrganelleError::ExecutionFailed(
                "writer A must be rejected while B holds the slot".to_string(),
            ));
        }
        // Writer B releases.
        if !harness.release(&writer_b) {
            return Err(OrganelleError::ExecutionFailed(
                "writer B should have released the slot".to_string(),
            ));
        }

        // Invariant: at most one writer held the slot at any point.
        if harness.accepted.len() != 2 || harness.rejected.len() != 2 {
            return Err(OrganelleError::ExecutionFailed(format!(
                "unexpected harness outcome: {} accepted, {} rejected",
                harness.accepted.len(),
                harness.rejected.len()
            )));
        }

        // Emit the batch unchanged (ReadOnly discipline: pass-through).
        let out_batch = Batch {
            batch_id: batch.batch_id,
            stage: batch.stage,
            manifest_hash: batch.manifest_hash,
            receipt_chain_head: batch.receipt_chain_head,
        };
        let data = serde_json::to_value(&out_batch).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Batch: {}", e))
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
    use organelle_contracts::Stage;

    fn sample_batch() -> Batch {
        Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        }
    }

    fn batch_input() -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(sample_batch()).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = SingleWriterDiscipline;
        assert_eq!(o.name(), "single-writer-discipline");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = SingleWriterDiscipline;
        let err = o.execute(&[]).unwrap_err();
        match err {
            OrganelleError::MembraneRejected(_) => {}
            other => panic!("expected MembraneRejected, got {:?}", other),
        }
    }

    #[test]
    fn rejects_wrong_type() {
        let o = SingleWriterDiscipline;
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[bad]).unwrap_err();
        match err {
            OrganelleError::TypeMismatch { .. } => {}
            other => panic!("expected TypeMismatch, got {:?}", other),
        }
    }

    #[test]
    fn passes_batch_through() {
        let o = SingleWriterDiscipline;
        let out = o.execute(&[batch_input()]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");
        let b: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(b, sample_batch());
    }

    #[test]
    fn harness_enforces_single_writer() {
        let mut h = WriterHarness::new();
        let a = h.try_acquire("b1", "wa");
        assert!(a.accepted);
        let b = h.try_acquire("b1", "wb");
        assert!(!b.accepted);
        assert!(h.release("wa"));
        let b2 = h.try_acquire("b1", "wb");
        assert!(b2.accepted);
        let a2 = h.try_acquire("b1", "wa");
        assert!(!a2.accepted);
        assert!(h.release("wb"));
        assert_eq!(h.accepted.len(), 2);
        assert_eq!(h.rejected.len(), 2);
    }

    #[test]
    fn harness_reentrant_same_writer() {
        let mut h = WriterHarness::new();
        assert!(h.try_acquire("b1", "wa").accepted);
        assert!(h.try_acquire("b1", "wa").accepted);
        assert_eq!(h.accepted.len(), 2);
        assert_eq!(h.rejected.len(), 0);
    }

    #[test]
    fn harness_release_wrong_writer() {
        let mut h = WriterHarness::new();
        assert!(h.try_acquire("b1", "wa").accepted);
        assert!(!h.release("wb"));
        assert!(h.release("wa"));
        assert!(h.current_writer.is_none());
    }

    #[test]
    fn deterministic_output() {
        let o = SingleWriterDiscipline;
        let a = o.execute(&[batch_input()]).unwrap();
        let b = o.execute(&[batch_input()]).unwrap();
        assert_eq!(a[0].hash, b[0].hash);
        assert_eq!(a[0].data, b[0].data);
    }
}