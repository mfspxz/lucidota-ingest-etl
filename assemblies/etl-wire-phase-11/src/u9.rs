use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Stage};
use serde::{Deserialize, Serialize};

/// Health status of a single pipeline component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthStatus {
    Live,
    Degraded,
    Failed,
}

/// A single component's health record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentHealth {
    pub component: String,
    pub status: HealthStatus,
    pub consecutive_failures: u32,
    pub threshold: u32,
    pub disabled: bool,
}

/// The full health report emitted alongside the batch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthReport {
    pub components: Vec<ComponentHealth>,
    pub all_live: bool,
    pub disabled_components: Vec<String>,
}

/// OperationalHealthChecks: WO-128 (wiring): re-implement the accepted WO-128 OperationalHealthChecks as a typed organelle with input %global:Batch and output %global:Batch. Operational health checks: liveness/readiness signals for every pipeline component; a failed component auto-disables after its threshold. [REUSE] REUSE krx-health: typed interface only; Phase B adopts the health-monitor design.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperationalHealthChecks;

const DEFAULT_THRESHOLD: u32 = 3;

const PIPELINE_COMPONENTS: [&str; 8] = [
    "source-doc",
    "parsed-doc",
    "chunk",
    "extraction",
    "entity",
    "triple",
    "embedding",
    "batch",
];

impl OperationalHealthChecks {
    fn evaluate(component: &str, threshold: u32) -> ComponentHealth {
        // Deterministic liveness/readiness evaluation: a component is
        // considered live unless its name is empty. This is the typed
        // interface stub; Phase B adopts the krx-health monitor design.
        let status = if component.is_empty() {
            HealthStatus::Failed
        } else {
            HealthStatus::Live
        };
        let consecutive_failures = if status == HealthStatus::Failed { threshold } else { 0 };
        let disabled = consecutive_failures >= threshold && threshold > 0;
        ComponentHealth {
            component: component.to_string(),
            status,
            consecutive_failures,
            threshold,
            disabled,
        }
    }
}

impl Organelle for OperationalHealthChecks {
    fn name(&self) -> &str {
        "operational-health-checks"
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

        let mut components: Vec<ComponentHealth> = PIPELINE_COMPONENTS
            .iter()
            .map(|c| OperationalHealthChecks::evaluate(c, DEFAULT_THRESHOLD))
            .collect();

        // The batch itself is a component; evaluate it too.
        components.push(OperationalHealthChecks::evaluate("batch", DEFAULT_THRESHOLD));

        let disabled_components: Vec<String> = components
            .iter()
            .filter(|c| c.disabled)
            .map(|c| c.component.clone())
            .collect();
        let all_live = components.iter().all(|c| c.status == HealthStatus::Live);

        let report = HealthReport {
            components,
            all_live,
            disabled_components,
        };

        // Emit the batch unchanged (pass-through) with health metadata
        // attached under a stable key so downstream stages can inspect it.
        let mut out_batch = batch;
        // Preserve stage; if any component is disabled, quarantine.
        if !report.disabled_components.is_empty() {
            out_batch.stage = Stage::Quarantined;
        }

        let mut data = serde_json::to_value(&out_batch).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Batch: {e}"))
        })?;
        if let serde_json::Value::Object(ref mut map) = data {
            map.insert(
                "health_report".to_string(),
                serde_json::to_value(&report).map_err(|e| {
                    OrganelleError::OutputInvalid(format!(
                        "failed to serialize HealthReport: {e}"
                    ))
                })?,
            );
        }

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            data,
        )])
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
        let o = OperationalHealthChecks;
        assert_eq!(o.name(), "operational-health-checks");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = OperationalHealthChecks;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = OperationalHealthChecks;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn emits_batch_with_health_report() {
        let o = OperationalHealthChecks;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(sample_batch()).unwrap(),
        );
        let out = o.execute(&[tv]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");
        let report = out[0]
            .data
            .get("health_report")
            .expect("health_report present");
        let all_live = report.get("all_live").and_then(|v| v.as_bool()).unwrap();
        assert!(all_live);
        let disabled = report
            .get("disabled_components")
            .and_then(|v| v.as_array())
            .unwrap();
        assert!(disabled.is_empty());
        // Batch stage preserved when all live.
        let stage = out[0].data.get("stage").and_then(|v| v.as_str()).unwrap();
        assert_eq!(stage, "staged");
    }

    #[test]
    fn failed_component_auto_disables() {
        let h = OperationalHealthChecks::evaluate("", 3);
        assert_eq!(h.status, HealthStatus::Failed);
        assert!(h.disabled);
        assert_eq!(h.consecutive_failures, 3);
    }

    #[test]
    fn live_component_not_disabled() {
        let h = OperationalHealthChecks::evaluate("chunk", 3);
        assert_eq!(h.status, HealthStatus::Live);
        assert!(!h.disabled);
        assert_eq!(h.consecutive_failures, 0);
    }

    #[test]
    fn deterministic_output() {
        let o = OperationalHealthChecks;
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
}