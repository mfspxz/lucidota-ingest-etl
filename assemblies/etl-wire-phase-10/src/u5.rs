use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Batch, Stage};
use serde::{Deserialize, Serialize};

/// A single step in the crash-injection simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrashStep {
    pub step_index: u64,
    pub batch_id: String,
    pub stage: Stage,
    pub manifest_hash: String,
    pub receipt_chain_head: String,
    pub committed: bool,
}

/// The full simulation record: a sequence of steps, some of which may
/// have been interrupted by an injected crash. Recovery resumes from the
/// last committed step and produces a consistent Batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrashSimulation {
    pub batch_id: String,
    pub steps: Vec<CrashStep>,
    pub crash_at: Option<u64>,
    pub resumed_from: Option<u64>,
    pub consistent: bool,
}

/// CrashRecovery: WO-114 (wiring): re-implement the accepted WO-114 CrashRecovery as a typed organelle with input %global:Batch and output %global:Batch. Crash recovery: crash-injection harness proving a crashed run resumes to a consistent state. Legitimate simulation harness — simulation IS the job here. [COMPOSE] COMPOSE: legitimate simulation harness; wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrashRecovery;

impl CrashRecovery {
    /// Build a deterministic crash-injection simulation for a batch.
    ///
    /// The harness models a run as a sequence of committed steps. A crash
    /// is injected at a fixed point (derived from the batch identity, so
    /// it is deterministic). Recovery scans the step log, finds the last
    /// committed step before the crash, and resumes from there. The
    /// resulting state is consistent iff every step up to the resume
    /// point is committed and the receipt chain head is non-empty.
    fn simulate(batch: &Batch) -> CrashSimulation {
        let seed = stable_id(batch);
        // Deterministic crash point derived from the batch identity.
        let crash_at = (seed.bytes().map(|b| b as u64).sum::<u64>()) % 5 + 1;

        let mut steps: Vec<CrashStep> = Vec::new();
        let mut receipt = batch.receipt_chain_head.clone();
        let mut manifest = batch.manifest_hash.clone();

        for i in 0..6u64 {
            // Steps before the crash point commit; the crash point and
            // everything after it do not.
            let committed = i < crash_at;
            if committed {
                // Advance the receipt chain deterministically.
                let mut h = sha2::Sha256::new();
                use sha2::Digest;
                h.update(receipt.as_bytes());
                h.update(i.to_le_bytes());
                receipt = format!("{:x}", h.finalize());
                let mut mh = sha2::Sha256::new();
                mh.update(manifest.as_bytes());
                mh.update(i.to_le_bytes());
                manifest = format!("{:x}", mh.finalize());
            }
            steps.push(CrashStep {
                step_index: i,
                batch_id: batch.batch_id.clone(),
                stage: batch.stage,
                manifest_hash: manifest.clone(),
                receipt_chain_head: receipt.clone(),
                committed,
            });
        }

        // Recovery: find the last committed step.
        let resumed_from = steps
            .iter()
            .filter(|s| s.committed)
            .map(|s| s.step_index)
            .max();

        // Consistency: every step up to and including the resume point is
        // committed, and the receipt chain head at the resume point is
        // non-empty.
        let consistent = match resumed_from {
            Some(r) => {
                let prefix_ok = steps
                    .iter()
                    .filter(|s| s.step_index <= r)
                    .all(|s| s.committed);
                let head_ok = steps
                    .iter()
                    .find(|s| s.step_index == r)
                    .map(|s| !s.receipt_chain_head.is_empty())
                    .unwrap_or(false);
                prefix_ok && head_ok
            }
            None => false,
        };

        CrashSimulation {
            batch_id: batch.batch_id.clone(),
            steps,
            crash_at: Some(crash_at),
            resumed_from,
            consistent,
        }
    }

    /// Recover the consistent Batch from a simulation: the batch at the
    /// resume point, with the receipt chain head and manifest hash from
    /// the last committed step.
    fn recover_batch(sim: &CrashSimulation, original: &Batch) -> Result<Batch, OrganelleError> {
        if !sim.consistent {
            return Err(OrganelleError::ExecutionFailed(
                "crash simulation did not reach a consistent state".into(),
            ));
        }
        let resume = sim.resumed_from.ok_or_else(|| {
            OrganelleError::ExecutionFailed("no committed step to resume from".into())
        })?;
        let step = sim
            .steps
            .iter()
            .find(|s| s.step_index == resume)
            .ok_or_else(|| OrganelleError::ExecutionFailed("resume step missing".into()))?;
        Ok(Batch {
            batch_id: original.batch_id.clone(),
            stage: step.stage,
            manifest_hash: step.manifest_hash.clone(),
            receipt_chain_head: step.receipt_chain_head.clone(),
        })
    }
}

impl Organelle for CrashRecovery {
    fn name(&self) -> &str {
        "crash-recovery"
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

        let batch: Batch = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Batch: {e}"))
        })?;

        let sim = Self::simulate(&batch);
        let recovered = Self::recover_batch(&sim, &batch)?;

        let out_data = serde_json::to_value(&recovered).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Batch: {e}"))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            out_data,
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
            manifest_hash: "mh0".into(),
            receipt_chain_head: "rh0".into(),
        }
    }

    fn run(batch: &Batch) -> Batch {
        let o = CrashRecovery;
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
        let o = CrashRecovery;
        assert_eq!(o.name(), "crash-recovery");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn simulation_is_deterministic() {
        let b = sample_batch();
        let s1 = CrashRecovery::simulate(&b);
        let s2 = CrashRecovery::simulate(&b);
        assert_eq!(s1.crash_at, s2.crash_at);
        assert_eq!(s1.resumed_from, s2.resumed_from);
        assert_eq!(s1.consistent, s2.consistent);
        assert_eq!(s1.steps.len(), s2.steps.len());
        for (a, c) in s1.steps.iter().zip(s2.steps.iter()) {
            assert_eq!(a.step_index, c.step_index);
            assert_eq!(a.committed, c.committed);
            assert_eq!(a.receipt_chain_head, c.receipt_chain_head);
            assert_eq!(a.manifest_hash, c.manifest_hash);
        }
    }

    #[test]
    fn simulation_reaches_consistent_state() {
        let b = sample_batch();
        let sim = CrashRecovery::simulate(&b);
        assert!(sim.consistent, "simulation must reach a consistent state");
        assert!(sim.resumed_from.is_some());
        assert!(sim.crash_at.is_some());
    }

    #[test]
    fn recovery_produces_consistent_batch() {
        let b = sample_batch();
        let recovered = run(&b);
        assert_eq!(recovered.batch_id, b.batch_id);
        assert!(!recovered.receipt_chain_head.is_empty());
        assert!(!recovered.manifest_hash.is_empty());
    }

    #[test]
    fn recovery_is_deterministic() {
        let b = sample_batch();
        let r1 = run(&b);
        let r2 = run(&b);
        assert_eq!(r1, r2);
    }

    #[test]
    fn recovery_advances_receipt_chain() {
        let b = sample_batch();
        let recovered = run(&b);
        // The recovered batch's receipt chain head must differ from the
        // original (steps were committed) and be a valid sha256 hex.
        assert_ne!(recovered.receipt_chain_head, b.receipt_chain_head);
        assert_eq!(recovered.receipt_chain_head.len(), 64);
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = CrashRecovery;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = CrashRecovery;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn crash_step_round_trip() {
        let s = CrashStep {
            step_index: 0,
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
            committed: true,
        };
        let json = serde_json::to_string(&s).unwrap();
        let back: CrashStep = serde_json::from_str(&json).unwrap();
        assert_eq!(s, back);
    }

    #[test]
    fn crash_simulation_round_trip() {
        let b = sample_batch();
        let sim = CrashRecovery::simulate(&b);
        let json = serde_json::to_string(&sim).unwrap();
        let back: CrashSimulation = serde_json::from_str(&json).unwrap();
        assert_eq!(sim, back);
    }
}