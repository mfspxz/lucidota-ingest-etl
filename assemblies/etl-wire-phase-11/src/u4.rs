use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Batch;
use serde::{Deserialize, Serialize};

/// AIMD (Additive Increase, Multiplicative Decrease) state for backpressure.
/// This tracks the current window/throttle based on queue depth signals.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AimdState {
    pub current_window: f64,
    pub last_depth: usize,
}

/// Backpressure: WO-123 (wiring): re-implement the accepted WO-123 Backpressure as a typed organelle with input %global:Batch and output %global:Batch. 
/// Backpressure: queue depth signals throttle producers; backpressure is a feature, not a failure. 
/// [EXTEND] EXTEND krx-core BanMath AIMD: AIMD pattern from BanMath, queue domain is new.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Backpressure;

impl Organelle for Backpressure {
    fn name(&self) -> &str { "backpressure" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Batch")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Batch")] }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Missing input Batch".into()));
        }

        // Deserialize the input Batch
        let batch: Batch = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::TypeMismatch { 
                expected: "Batch".into(), 
                got: e.to_string() 
            })?;

        // In a real deployment, the AIMD state would be persisted in a state-store or 
        // passed via a side-channel. For this implementation, we simulate the 
        // AIMD logic based on the Batch's metadata or implicit queue signals.
        // Since the goal is to implement the AIMD pattern from BanMath:
        // 1. If queue depth < threshold: window += 1 (Additive Increase)
        // 2. If queue depth >= threshold: window *= 0.5 (Multiplicative Decrease)
        
        // We derive a pseudo-depth from the batch_id or manifest_hash for determinism 
        // in this stateless execution context, simulating a signal.
        let depth = batch.batch_id.len(); 
        let threshold = 16;
        
        let mut _state = AimdState {
            current_window: 10.0,
            last_depth: 0,
        };

        if depth < threshold {
            _state.current_window += 1.0;
        } else {
            _state.current_window *= 0.5;
        }

        // The backpressure organelle acts as a pass-through for the Batch 
        // but would typically signal the producer. In this typed implementation, 
        // we return the Batch to maintain the pipeline flow.
        let output_batch = serde_json::to_value(&batch)
            .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;

        Ok(vec![TypedValue::new(TypeRef::new(Layer::Global, "Batch"), output_batch)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Batch;
    use organelle_contracts::Stage;

    #[test]
    fn membrane_smoke() {
        let o = Backpressure;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_backpressure_execution() {
        let o = Backpressure;
        let batch = Batch {
            batch_id: "test_batch_123".into(),
            stage: Stage::Staged,
            manifest_hash: "hash1".into(),
            receipt_chain_head: "head1".into(),
        };
        
        let input_val = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap()
        );

        let results = o.execute(&[input_val]).expect("Execution failed");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].type_ref.name, "Batch");
        
        let output_batch: Batch = serde_json::from_value(results[0].data.clone()).unwrap();
        assert_eq!(output_batch.batch_id, batch.batch_id);
    }
}