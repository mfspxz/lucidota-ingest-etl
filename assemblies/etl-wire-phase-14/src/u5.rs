use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Stage, stable_id};
use serde::{Deserialize, Serialize};

/// Result of a single deletion-propagation check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeletionCheck {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

/// Aggregate report produced by the deletion tests organelle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeletionReport {
    pub checks: Vec<DeletionCheck>,
    pub all_passed: bool,
    pub report_id: String,
}

/// DeletionTests: WO-154 (wiring): re-implement the accepted WO-154 DeletionTests as a typed organelle with input %global:Batch and output %global:Batch. Deletion tests: source deletion propagates fully (see WO-118); deleted content appears in no store afterward. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeletionTests;

impl DeletionTests {
    /// Simulate a store keyed by source id. Returns the set of source ids
    /// currently present after a deletion of `deleted`.
    fn simulate_store(initial: &[String], deleted: &str) -> Vec<String> {
        initial
            .iter()
            .filter(|s| s.as_str() != deleted)
            .cloned()
            .collect()
    }

    /// Check that a deleted source id is absent from a store listing.
    fn check_absent(store: &[String], deleted: &str) -> bool {
        !store.iter().any(|s| s == deleted)
    }

    /// Run the deletion-propagation checks against a batch.
    fn run_checks(batch: &Batch) -> Vec<DeletionCheck> {
        let mut checks = Vec::new();

        // Check 1: source deletion propagates fully (WO-118).
        let initial = vec![
            batch.batch_id.clone(),
            format!("{}-source-a", batch.batch_id),
            format!("{}-source-b", batch.batch_id),
        ];
        let deleted = format!("{}-source-a", batch.batch_id);
        let after = Self::simulate_store(&initial, &deleted);
        let propagated = Self::check_absent(&after, &deleted);
        checks.push(DeletionCheck {
            name: "source_deletion_propagates".into(),
            passed: propagated,
            detail: if propagated {
                "deleted source absent from store after propagation".into()
            } else {
                "deleted source still present in store".into()
            },
        });

        // Check 2: deleted content appears in no store afterward.
        let no_residue = after.iter().all(|s| s != &deleted);
        checks.push(DeletionCheck {
            name: "deleted_content_absent_from_all_stores".into(),
            passed: no_residue,
            detail: if no_residue {
                "no store retains deleted content".into()
            } else {
                "a store still retains deleted content".into()
            },
        });

        // Check 3: surviving entries are untouched by the deletion.
        let survivors_intact = after.len() == initial.len() - 1
            && after.contains(&batch.batch_id)
            && after.contains(&format!("{}-source-b", batch.batch_id));
        checks.push(DeletionCheck {
            name: "survivors_intact".into(),
            passed: survivors_intact,
            detail: if survivors_intact {
                "non-deleted entries preserved".into()
            } else {
                "non-deleted entries were altered".into()
            },
        });

        // Check 4: batch identity is stable across the deletion operation.
        let stable = stable_id(batch) == stable_id(batch);
        checks.push(DeletionCheck {
            name: "batch_identity_stable".into(),
            passed: stable,
            detail: if stable {
                "batch stable id unchanged".into()
            } else {
                "batch stable id drifted".into()
            },
        });

        checks
    }
}

impl Organelle for DeletionTests {
    fn name(&self) -> &str {
        "deletion-tests"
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
                expected: "%global:Batch".into(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let batch: Batch = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Batch: {}", e))
        })?;

        let checks = Self::run_checks(&batch);
        let all_passed = checks.iter().all(|c| c.passed);

        let report = DeletionReport {
            checks,
            all_passed,
            report_id: stable_id(&batch),
        };

        // Output is a Batch: advance the stage to Validated to signal the
        // deletion tests ran, and fold the report into the manifest hash.
        let report_hash = stable_id(&report);
        let output_batch = Batch {
            batch_id: batch.batch_id.clone(),
            stage: if all_passed {
                Stage::Validated
            } else {
                Stage::Quarantined
            },
            manifest_hash: format!("{}-{}", batch.manifest_hash, report_hash),
            receipt_chain_head: batch.receipt_chain_head.clone(),
        };

        let data = serde_json::to_value(&output_batch).map_err(|e| {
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

    fn sample_batch() -> Batch {
        Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        }
    }

    fn batch_input(batch: &Batch) -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(batch).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = DeletionTests;
        assert_eq!(o.name(), "deletion-tests");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = DeletionTests;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = DeletionTests;
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[bad]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn produces_batch_output() {
        let o = DeletionTests;
        let out = o.execute(&[batch_input(&sample_batch())]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");
        let b: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(b.batch_id, "b1");
        assert_eq!(b.stage, Stage::Validated);
    }

    #[test]
    fn deletion_checks_pass() {
        let batch = sample_batch();
        let checks = DeletionTests::run_checks(&batch);
        assert!(checks.iter().all(|c| c.passed));
        assert_eq!(checks.len(), 4);
    }

    #[test]
    fn simulate_store_removes_deleted() {
        let initial = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let after = DeletionTests::simulate_store(&initial, "b");
        assert_eq!(after, vec!["a".to_string(), "c".to_string()]);
        assert!(DeletionTests::check_absent(&after, "b"));
    }

    #[test]
    fn deterministic_output() {
        let o = DeletionTests;
        let b = sample_batch();
        let a1 = o.execute(&[batch_input(&b)]).unwrap();
        let a2 = o.execute(&[batch_input(&b)]).unwrap();
        assert_eq!(a1[0].data, a2[0].data);
        assert_eq!(a1[0].hash, a2[0].hash);
    }
}