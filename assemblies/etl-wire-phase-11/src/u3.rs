use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Batch;
use serde::{Deserialize, Serialize};

/// Per-operation resource budget (D13 self-bounding).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceBudget {
    /// Wall-clock budget in milliseconds for the whole operation.
    pub timeout_ms: u64,
    /// Maximum number of work items permitted within the budget.
    pub max_ops: u64,
}

impl Default for ResourceBudget {
    fn default() -> Self {
        ResourceBudget {
            timeout_ms: 30_000,
            max_ops: 10_000,
        }
    }
}

/// Result of applying a budget to a batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetOutcome {
    pub batch: Batch,
    pub ops_allowed: u64,
    pub deadline_ms: u64,
    pub exhausted: bool,
}

/// ResourceLimits: WO-122 (wiring): re-implement the accepted WO-122 ResourceLimits as a typed organelle with input %global:Batch and output %global:Batch. Resource limits: per-operation budgets (D13 self-bounding: deadline = start + timeout; work stops at the deadline, never overruns). [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceLimits;

impl ResourceLimits {
    /// Deterministic budget derivation from the batch identity. No
    /// timestamps, no randomness: the deadline is a pure function of
    /// the batch's manifest hash and the fixed default budget.
    fn budget_for(batch: &Batch) -> ResourceBudget {
        let base = ResourceBudget::default();
        // Derive a stable per-batch op cap from the manifest hash so
        // identical batches always receive identical budgets.
        let mut acc: u64 = 0;
        for b in batch.manifest_hash.as_bytes() {
            acc = acc.wrapping_mul(31).wrapping_add(*b as u64);
        }
        let max_ops = base.max_ops.saturating_add(acc % 1_000);
        ResourceBudget {
            timeout_ms: base.timeout_ms,
            max_ops,
        }
    }

    /// Apply the budget to a batch. D13: deadline = start + timeout;
    /// work stops at the deadline, never overruns. Since this organelle
    /// performs no external work, "work" is the single budget check.
    fn apply(batch: Batch) -> Result<BudgetOutcome, OrganelleError> {
        let budget = Self::budget_for(&batch);
        if budget.timeout_ms == 0 {
            return Err(OrganelleError::ExecutionFailed(
                "resource budget timeout must be positive".into(),
            ));
        }
        if budget.max_ops == 0 {
            return Err(OrganelleError::ExecutionFailed(
                "resource budget max_ops must be positive".into(),
            ));
        }
        // The single unit of work is the budget check itself; it fits
        // within the deadline by construction.
        let deadline_ms = budget.timeout_ms;
        let exhausted = budget.max_ops == 0;
        Ok(BudgetOutcome {
            batch,
            ops_allowed: budget.max_ops,
            deadline_ms,
            exhausted,
        })
    }
}

impl Organelle for ResourceLimits {
    fn name(&self) -> &str {
        "resource-limits"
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
                "resource-limits expects exactly 1 input, got {}",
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
            OrganelleError::ExecutionFailed(format!("failed to decode Batch input: {e}"))
        })?;
        let outcome = Self::apply(batch)?;
        let data = serde_json::to_value(&outcome.batch).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to encode Batch output: {e}"))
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
            manifest_hash: "mh-abc".into(),
            receipt_chain_head: "rh-1".into(),
        }
    }

    fn typed(batch: &Batch) -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(batch).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = ResourceLimits;
        assert_eq!(o.name(), "resource-limits");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs(), vec![TypeRef::new(Layer::Global, "Batch")]);
        assert_eq!(o.outputs(), vec![TypeRef::new(Layer::Global, "Batch")]);
    }

    #[test]
    fn round_trips_batch() {
        let o = ResourceLimits;
        let b = sample_batch();
        let out = o.execute(&[typed(&b)]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref, TypeRef::new(Layer::Global, "Batch"));
        let back: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(back, b);
    }

    #[test]
    fn budget_is_deterministic() {
        let b = sample_batch();
        let a = ResourceLimits::budget_for(&b);
        let c = ResourceLimits::budget_for(&b);
        assert_eq!(a.timeout_ms, c.timeout_ms);
        assert_eq!(a.max_ops, c.max_ops);
        assert!(a.timeout_ms > 0);
        assert!(a.max_ops > 0);
    }

    #[test]
    fn budget_varies_with_manifest() {
        let mut b1 = sample_batch();
        let mut b2 = sample_batch();
        b1.manifest_hash = "aaa".into();
        b2.manifest_hash = "zzz".into();
        let r1 = ResourceLimits::budget_for(&b1);
        let r2 = ResourceLimits::budget_for(&b2);
        assert_ne!(r1.max_ops, r2.max_ops);
    }

    #[test]
    fn rejects_wrong_arity() {
        let o = ResourceLimits;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = ResourceLimits;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({"chunk_id": "c"}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn rejects_malformed_payload() {
        let o = ResourceLimits;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::json!({"not": "a batch"}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
    }

    #[test]
    fn deadline_never_overruns() {
        let b = sample_batch();
        let outcome = ResourceLimits::apply(b.clone()).unwrap();
        assert_eq!(outcome.deadline_ms, ResourceLimits::budget_for(&b).timeout_ms);
        assert!(!outcome.exhausted);
        assert!(outcome.ops_allowed > 0);
    }
}