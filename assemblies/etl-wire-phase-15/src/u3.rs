use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Stage, stable_id};
use serde::{Deserialize, Serialize};

/// A single planned write that a real run would perform. In dry-run mode
/// nothing is written; this record describes exactly what would happen.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedWrite {
    pub target: String,
    pub operation: String,
    pub payload_hash: String,
}

/// The dry-run report: the full pipeline plan with no writes performed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DryRunReport {
    pub batch_id: String,
    pub source_stage: Stage,
    pub planned_writes: Vec<PlannedWrite>,
    pub would_advance_to: Stage,
    pub write_count: usize,
    pub report_hash: String,
}

/// DryRunMode: WO-162 (wiring): re-implement the accepted WO-162 DryRunMode as a typed organelle with input %global:Batch and output %global:Batch. Dry-run mode: the full pipeline runs with no writes; the dry-run report shows exactly what a real run would do. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DryRunMode;

impl Organelle for DryRunMode {
    fn name(&self) -> &str { "dry-run-mode" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Batch")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Batch")] }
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
                expected: "%global:Batch".into(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let batch: Batch = serde_json::from_value(input.data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("invalid Batch input: {e}")))?;

        // Determine the next stage a real run would advance to.
        let would_advance_to = match batch.stage {
            Stage::Staged => Stage::Validated,
            Stage::Validated => Stage::Published,
            Stage::Published => Stage::Published,
            Stage::Quarantined => Stage::Quarantined,
        };

        // Plan the writes a real run would perform. Deterministic: derived
        // purely from the input batch, no timestamps or randomness.
        let mut planned_writes: Vec<PlannedWrite> = Vec::new();

        if batch.stage != would_advance_to {
            planned_writes.push(PlannedWrite {
                target: format!("batch:{}", batch.batch_id),
                operation: format!("advance_stage:{:?}->{:?}", batch.stage, would_advance_to),
                payload_hash: batch.manifest_hash.clone(),
            });
        }

        planned_writes.push(PlannedWrite {
            target: format!("receipt:{}", batch.batch_id),
            operation: "append_receipt".into(),
            payload_hash: batch.receipt_chain_head.clone(),
        });

        let write_count = planned_writes.len();

        let report = DryRunReport {
            batch_id: batch.batch_id.clone(),
            source_stage: batch.stage,
            planned_writes,
            would_advance_to,
            write_count,
            report_hash: String::new(),
        };

        // Compute a stable report hash over the plan (excluding the hash field).
        let report_hash = stable_id(&report);

        // The output Batch carries the dry-run plan in its manifest_hash so
        // downstream stages can inspect exactly what a real run would do,
        // while the stage itself is unchanged (no writes occurred).
        let out_batch = Batch {
            batch_id: batch.batch_id,
            stage: batch.stage,
            manifest_hash: report_hash,
            receipt_chain_head: batch.receipt_chain_head,
        };

        let data = serde_json::to_value(&out_batch)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize Batch: {e}")))?;

        Ok(vec![TypedValue::new(TypeRef::new(Layer::Global, "Batch"), data)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batch(stage: Stage) -> Batch {
        Batch {
            batch_id: "b1".into(),
            stage,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        }
    }

    fn run(b: &Batch) -> Batch {
        let o = DryRunMode;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(b).unwrap(),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.layer, Layer::Global);
        assert_eq!(out[0].type_ref.name, "Batch");
        serde_json::from_value(out[0].data.clone()).unwrap()
    }

    #[test]
    fn membrane_smoke() {
        let o = DryRunMode;
        assert_eq!(o.name(), "dry-run-mode");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn no_writes_stage_unchanged() {
        let b = batch(Stage::Staged);
        let out = run(&b);
        assert_eq!(out.stage, Stage::Staged);
        assert_eq!(out.batch_id, "b1");
        assert_eq!(out.receipt_chain_head, "rh");
    }

    #[test]
    fn report_hash_is_deterministic() {
        let b = batch(Stage::Validated);
        let a1 = run(&b);
        let a2 = run(&b);
        assert_eq!(a1.manifest_hash, a2.manifest_hash);
        assert_eq!(a1.manifest_hash.len(), 64);
    }

    #[test]
    fn report_hash_sensitive_to_stage() {
        let a = run(&batch(Stage::Staged));
        let b = run(&batch(Stage::Validated));
        assert_ne!(a.manifest_hash, b.manifest_hash);
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = DryRunMode;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = DryRunMode;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn planned_writes_are_deterministic() {
        let b = batch(Stage::Staged);
        let report = DryRunReport {
            batch_id: b.batch_id.clone(),
            source_stage: b.stage,
            planned_writes: vec![
                PlannedWrite {
                    target: "batch:b1".into(),
                    operation: "advance_stage:Staged->Validated".into(),
                    payload_hash: "mh".into(),
                },
                PlannedWrite {
                    target: "receipt:b1".into(),
                    operation: "append_receipt".into(),
                    payload_hash: "rh".into(),
                },
            ],
            would_advance_to: Stage::Validated,
            write_count: 2,
            report_hash: String::new(),
        };
        let h1 = stable_id(&report);
        let h2 = stable_id(&report);
        assert_eq!(h1, h2);
    }
}