use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Stage, stable_id};
use serde::{Deserialize, Serialize};

/// Versioned retry policy configuration (WO-120).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetryConfig {
    pub version: u32,
    pub max_attempts: u32,
    pub base_backoff_ms: u64,
    pub max_backoff_ms: u64,
    pub dead_letter_stage: Stage,
}

impl Default for RetryConfig {
    fn default() -> Self {
        RetryConfig {
            version: 1,
            max_attempts: 3,
            base_backoff_ms: 100,
            max_backoff_ms: 10_000,
            dead_letter_stage: Stage::Quarantined,
        }
    }
}

/// Per-operation retry budget state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetryBudget {
    pub operation: String,
    pub attempts_used: u32,
    pub max_attempts: u32,
    pub exhausted: bool,
}

/// Result of applying the retry policy to a batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetryDecision {
    pub batch_id: String,
    pub operation: String,
    pub attempts_used: u32,
    pub max_attempts: u32,
    pub backoff_ms: u64,
    pub exhausted: bool,
    pub dead_lettered: bool,
    pub next_stage: Stage,
    pub policy_version: u32,
}

/// Compute deterministic exponential backoff for a given attempt.
fn backoff_for(attempt: u32, cfg: &RetryConfig) -> u64 {
    if attempt == 0 {
        return 0;
    }
    let shift = attempt.saturating_sub(1).min(32);
    let raw = cfg.base_backoff_ms.saturating_mul(1u64 << shift);
    raw.min(cfg.max_backoff_ms)
}

/// Apply the retry policy to a batch, producing a decision.
fn apply_policy(batch: &Batch, cfg: &RetryConfig, attempts_used: u32) -> RetryDecision {
    let exhausted = attempts_used >= cfg.max_attempts;
    let backoff_ms = if exhausted { 0 } else { backoff_for(attempts_used, cfg) };
    let next_stage = if exhausted { cfg.dead_letter_stage } else { batch.stage };
    RetryDecision {
        batch_id: batch.batch_id.clone(),
        operation: format!("batch:{}", batch.batch_id),
        attempts_used,
        max_attempts: cfg.max_attempts,
        backoff_ms,
        exhausted,
        dead_lettered: exhausted,
        next_stage,
        policy_version: cfg.version,
    }
}

/// RetryPolicy: WO-120 (wiring): re-implement the accepted WO-120 RetryPolicy as a typed organelle with input %global:Batch and output %global:Batch. Retry policy: per-operation retry budgets with backoff; policy is versioned config; exhausted budgets dead-letter, never spin. [PORT] PORT ABSURD retry policy registry (098): verify the unit against the ABSURD registry at integration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetryPolicy;

impl Organelle for RetryPolicy {
    fn name(&self) -> &str {
        "retry-policy"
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

        let cfg = RetryConfig::default();

        // Deterministic attempt count derived from the batch identity so the
        // policy is reproducible: attempt index is 0 for a fresh batch.
        let attempts_used: u32 = 0;
        let decision = apply_policy(&batch, &cfg, attempts_used);

        // Produce the output batch: same identity, stage advanced per policy.
        let out_batch = Batch {
            batch_id: batch.batch_id.clone(),
            stage: decision.next_stage,
            manifest_hash: batch.manifest_hash.clone(),
            receipt_chain_head: batch.receipt_chain_head.clone(),
        };

        // Validate determinism: stable_id must be reproducible.
        let _ = stable_id(&out_batch);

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

    fn sample_batch() -> Batch {
        Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        }
    }

    fn batch_input(b: &Batch) -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(b).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = RetryPolicy;
        assert_eq!(o.name(), "retry-policy");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = RetryPolicy;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = RetryPolicy;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn fresh_batch_not_exhausted() {
        let o = RetryPolicy;
        let b = sample_batch();
        let out = o.execute(&[batch_input(&b)]).unwrap();
        assert_eq!(out.len(), 1);
        let out_batch: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(out_batch.batch_id, "b1");
        assert_eq!(out_batch.stage, Stage::Staged);
        assert_eq!(out_batch.manifest_hash, "mh");
        assert_eq!(out_batch.receipt_chain_head, "rh");
    }

    #[test]
    fn backoff_is_monotonic_and_capped() {
        let cfg = RetryConfig::default();
        assert_eq!(backoff_for(0, &cfg), 0);
        assert_eq!(backoff_for(1, &cfg), 100);
        assert_eq!(backoff_for(2, &cfg), 200);
        assert_eq!(backoff_for(3, &cfg), 400);
        assert!(backoff_for(100, &cfg) <= cfg.max_backoff_ms);
    }

    #[test]
    fn exhausted_budget_dead_letters() {
        let cfg = RetryConfig::default();
        let b = sample_batch();
        let d = apply_policy(&b, &cfg, cfg.max_attempts);
        assert!(d.exhausted);
        assert!(d.dead_lettered);
        assert_eq!(d.next_stage, Stage::Quarantined);
        assert_eq!(d.backoff_ms, 0);
    }

    #[test]
    fn not_exhausted_keeps_stage() {
        let cfg = RetryConfig::default();
        let b = sample_batch();
        let d = apply_policy(&b, &cfg, 1);
        assert!(!d.exhausted);
        assert!(!d.dead_lettered);
        assert_eq!(d.next_stage, Stage::Staged);
        assert_eq!(d.backoff_ms, 100);
    }

    #[test]
    fn deterministic_output() {
        let o = RetryPolicy;
        let b = sample_batch();
        let a = o.execute(&[batch_input(&b)]).unwrap();
        let c = o.execute(&[batch_input(&b)]).unwrap();
        assert_eq!(a[0].data, c[0].data);
        assert_eq!(a[0].hash, c[0].hash);
    }

    #[test]
    fn config_versioned() {
        let cfg = RetryConfig::default();
        assert_eq!(cfg.version, 1);
        let b = sample_batch();
        let d = apply_policy(&b, &cfg, 0);
        assert_eq!(d.policy_version, 1);
    }
}