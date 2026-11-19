use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Batch, Stage};
use serde::{Deserialize, Serialize};

/// A single restore drill scenario definition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestoreScenario {
    pub scenario_id: String,
    pub name: String,
    pub description: String,
    /// Ordered restore steps (human-readable, deterministic).
    pub steps: Vec<String>,
    /// Expected final stage after the drill completes.
    pub expected_stage: Stage,
}

/// The full set of restore drill scenarios produced by this organelle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestoreDrillPlan {
    pub plan_id: String,
    pub scenarios: Vec<RestoreScenario>,
}

/// RestoreDrills: WO-144 (wiring): re-implement the accepted WO-144 RestoreDrills as a typed organelle with input %global:Batch and output %global:Batch. Restore drills: scenario definitions for restore exercises. Legitimate simulation harness. [COMPOSE] COMPOSE: scenario definitions; wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestoreDrills;

impl RestoreDrills {
    /// Build the deterministic set of restore drill scenarios for a batch.
    fn build_plan(batch: &Batch) -> RestoreDrillPlan {
        let scenarios = vec![
            RestoreScenario {
                scenario_id: format!("{}-full-restore", batch.batch_id),
                name: "full-restore".to_string(),
                description: "Restore the batch from its manifest and verify the receipt chain head.".to_string(),
                steps: vec![
                    "locate manifest by manifest_hash".to_string(),
                    "replay receipt chain from genesis".to_string(),
                    "verify receipt_chain_head matches".to_string(),
                    "mark batch as validated".to_string(),
                ],
                expected_stage: Stage::Validated,
            },
            RestoreScenario {
                scenario_id: format!("{}-partial-restore", batch.batch_id),
                name: "partial-restore".to_string(),
                description: "Restore a subset of the batch and confirm quarantine on mismatch.".to_string(),
                steps: vec![
                    "select subset of records by manifest_hash".to_string(),
                    "restore subset into staging area".to_string(),
                    "compare subset receipt head against manifest".to_string(),
                    "quarantine on mismatch".to_string(),
                ],
                expected_stage: Stage::Quarantined,
            },
            RestoreScenario {
                scenario_id: format!("{}-publish-restore", batch.batch_id),
                name: "publish-restore".to_string(),
                description: "Restore and re-publish the batch, verifying the published stage.".to_string(),
                steps: vec![
                    "restore batch from manifest".to_string(),
                    "verify receipt chain head".to_string(),
                    "publish restored batch".to_string(),
                    "confirm published stage".to_string(),
                ],
                expected_stage: Stage::Published,
            },
        ];
        let plan_id = stable_id(&(batch.batch_id.clone(), scenarios.len()));
        RestoreDrillPlan { plan_id, scenarios }
    }
}

impl Organelle for RestoreDrills {
    fn name(&self) -> &str {
        "restore-drills"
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

        let plan = Self::build_plan(&batch);

        // The output is a Batch whose manifest_hash commits to the drill plan,
        // and whose receipt chain head is derived deterministically from the
        // input batch and the plan. Stage is Staged: drills are definitions,
        // not executions.
        let plan_hash = stable_id(&plan);
        let receipt_chain_head = stable_id(&(
            batch.receipt_chain_head.clone(),
            plan_hash.clone(),
        ));
        let output_batch = Batch {
            batch_id: format!("{}-drills", batch.batch_id),
            stage: Stage::Staged,
            manifest_hash: plan_hash,
            receipt_chain_head,
        };

        let data = serde_json::to_value(&output_batch).map_err(|e| {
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

    fn sample_batch() -> Batch {
        Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        }
    }

    fn run(batch: &Batch) -> Batch {
        let o = RestoreDrills;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(batch).unwrap(),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.layer, Layer::Global);
        assert_eq!(out[0].type_ref.name, "Batch");
        serde_json::from_value(out[0].data.clone()).unwrap()
    }

    #[test]
    fn membrane_smoke() {
        let o = RestoreDrills;
        assert_eq!(o.name(), "restore-drills");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn produces_drill_batch() {
        let out = run(&sample_batch());
        assert_eq!(out.batch_id, "b1-drills");
        assert_eq!(out.stage, Stage::Staged);
        assert_eq!(out.manifest_hash.len(), 64);
        assert_eq!(out.receipt_chain_head.len(), 64);
    }

    #[test]
    fn deterministic() {
        let a = run(&sample_batch());
        let b = run(&sample_batch());
        assert_eq!(a, b);
    }

    #[test]
    fn plan_has_three_scenarios() {
        let plan = RestoreDrills::build_plan(&sample_batch());
        assert_eq!(plan.scenarios.len(), 3);
        assert_eq!(plan.scenarios[0].name, "full-restore");
        assert_eq!(plan.scenarios[1].name, "partial-restore");
        assert_eq!(plan.scenarios[2].name, "publish-restore");
        assert_eq!(plan.scenarios[0].expected_stage, Stage::Validated);
        assert_eq!(plan.scenarios[1].expected_stage, Stage::Quarantined);
        assert_eq!(plan.scenarios[2].expected_stage, Stage::Published);
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = RestoreDrills;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = RestoreDrills;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }
}