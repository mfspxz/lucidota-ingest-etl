use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Stage, stable_id};
use serde::{Deserialize, Serialize};

/// A single schema migration step recorded in the upgrade plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MigrationStep {
    pub version: String,
    pub description: String,
    pub reversible: bool,
}

/// The upgrade plan: migrations to run against a copy first, then the
/// live database, with an explicit restore point for reversibility.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpgradePlan {
    pub batch_id: String,
    pub source_manifest_hash: String,
    pub source_receipt_chain_head: String,
    pub migrations: Vec<MigrationStep>,
    pub copy_first: bool,
    pub restore_point: String,
    pub logged: bool,
}

/// DatabaseUpgradeCommand: WO-160 (wiring): re-implement the accepted WO-160 DatabaseUpgradeCommand as a typed organelle with input %global:Batch and output %global:Batch. DB upgrade command: schema migrations run against a COPY first; upgrade is explicit, logged, and reversible by restore. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatabaseUpgradeCommand;

impl Organelle for DatabaseUpgradeCommand {
    fn name(&self) -> &str { "database-upgrade-command" }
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

        // Build the upgrade plan: migrations run against a COPY first,
        // the upgrade is explicit, logged, and reversible by restore.
        let plan = UpgradePlan {
            batch_id: batch.batch_id.clone(),
            source_manifest_hash: batch.manifest_hash.clone(),
            source_receipt_chain_head: batch.receipt_chain_head.clone(),
            migrations: vec![MigrationStep {
                version: "0001_initial".into(),
                description: "baseline schema".into(),
                reversible: true,
            }],
            copy_first: true,
            restore_point: format!("restore:{}", batch.manifest_hash),
            logged: true,
        };

        // Deterministic identity of the plan drives the output batch.
        let plan_id = stable_id(&plan);

        let out_batch = Batch {
            batch_id: format!("upgrade:{}", batch.batch_id),
            stage: Stage::Validated,
            manifest_hash: plan_id,
            receipt_chain_head: batch.receipt_chain_head.clone(),
        };

        let data = serde_json::to_value(&out_batch)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize Batch: {e}")))?;

        Ok(vec![TypedValue::new(TypeRef::new(Layer::Global, "Batch"), data)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Batch;

    fn sample_batch() -> Batch {
        Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        }
    }

    #[test]
    fn membrane_smoke() {
        let o = DatabaseUpgradeCommand;
        let _ = (o.name(), o.layer(), o.mutation_class());
        assert_eq!(o.inputs(), vec![TypeRef::new(Layer::Global, "Batch")]);
        assert_eq!(o.outputs(), vec![TypeRef::new(Layer::Global, "Batch")]);
    }

    #[test]
    fn produces_batch_output() {
        let o = DatabaseUpgradeCommand;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(sample_batch()).unwrap(),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref, TypeRef::new(Layer::Global, "Batch"));
        let b: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(b.batch_id, "upgrade:b1");
        assert_eq!(b.stage, Stage::Validated);
        assert_eq!(b.receipt_chain_head, "rh");
        assert_eq!(b.manifest_hash.len(), 64);
    }

    #[test]
    fn deterministic_output() {
        let o = DatabaseUpgradeCommand;
        let mk = || {
            TypedValue::new(
                TypeRef::new(Layer::Global, "Batch"),
                serde_json::to_value(sample_batch()).unwrap(),
            )
        };
        let a = o.execute(&[mk()]).unwrap();
        let b = o.execute(&[mk()]).unwrap();
        assert_eq!(a[0].data, b[0].data);
        assert_eq!(a[0].hash, b[0].hash);
    }

    #[test]
    fn rejects_wrong_arity() {
        let o = DatabaseUpgradeCommand;
        assert!(o.execute(&[]).is_err());
    }

    #[test]
    fn rejects_wrong_type() {
        let o = DatabaseUpgradeCommand;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        match o.execute(&[input]) {
            Err(OrganelleError::TypeMismatch { .. }) => {}
            other => panic!("expected TypeMismatch, got {:?}", other),
        }
    }

    #[test]
    fn rejects_malformed_batch() {
        let o = DatabaseUpgradeCommand;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::json!({"batch_id": 1}),
        );
        assert!(o.execute(&[input]).is_err());
    }
}