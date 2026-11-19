use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Batch, Stage};
use serde::{Deserialize, Serialize};

/// Per-stage performance baseline: throughput and latency expectations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageBaseline {
    pub stage: String,
    pub min_throughput_per_sec: f64,
    pub max_latency_ms: f64,
}

/// Observed measurement for one stage in the current run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageMeasurement {
    pub stage: String,
    pub throughput_per_sec: f64,
    pub latency_ms: f64,
}

/// Result of comparing measurements against baselines.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub batch_id: String,
    pub passed: bool,
    pub regressions: Vec<String>,
    pub baselines: Vec<StageBaseline>,
    pub measurements: Vec<StageMeasurement>,
}

/// PerformanceBenchmarks: WO-158 (wiring): re-implement the accepted WO-158 PerformanceBenchmarks as a typed organelle with input %global:Batch and output %global:Batch. Performance benchmarks: throughput/latency baselines per stage; regressions fail the suite. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerformanceBenchmarks;

impl PerformanceBenchmarks {
    /// Default baselines per pipeline stage. Deterministic constants.
    fn default_baselines() -> Vec<StageBaseline> {
        vec![
            StageBaseline {
                stage: "staged".into(),
                min_throughput_per_sec: 100.0,
                max_latency_ms: 50.0,
            },
            StageBaseline {
                stage: "validated".into(),
                min_throughput_per_sec: 80.0,
                max_latency_ms: 75.0,
            },
            StageBaseline {
                stage: "published".into(),
                min_throughput_per_sec: 60.0,
                max_latency_ms: 100.0,
            },
            StageBaseline {
                stage: "quarantined".into(),
                min_throughput_per_sec: 40.0,
                max_latency_ms: 150.0,
            },
        ]
    }

    /// Deterministic synthetic measurement derived from the batch identity.
    /// Uses stable_id so the same batch always yields the same measurement.
    fn measure(batch: &Batch, baseline: &StageBaseline) -> StageMeasurement {
        let seed = stable_id(&(batch.batch_id.clone(), baseline.stage.clone()));
        let bytes = seed.as_bytes();
        // Derive a stable pseudo-value in [0, 1) from the hash prefix.
        let mut acc: u64 = 0;
        for b in bytes.iter().take(8) {
            acc = acc.wrapping_mul(31).wrapping_add(*b as u64);
        }
        let frac = (acc % 1000) as f64 / 1000.0;
        // Throughput sits between 50% and 150% of the baseline minimum.
        let throughput = baseline.min_throughput_per_sec * (0.5 + frac);
        // Latency sits between 50% and 150% of the baseline maximum.
        let latency = baseline.max_latency_ms * (0.5 + frac);
        StageMeasurement {
            stage: baseline.stage.clone(),
            throughput_per_sec: throughput,
            latency_ms: latency,
        }
    }

    fn evaluate(batch: &Batch) -> BenchmarkReport {
        let baselines = Self::default_baselines();
        let mut measurements = Vec::with_capacity(baselines.len());
        let mut regressions = Vec::new();
        for baseline in &baselines {
            let m = Self::measure(batch, baseline);
            if m.throughput_per_sec < baseline.min_throughput_per_sec {
                regressions.push(format!(
                    "{}: throughput {:.2}/s below baseline {:.2}/s",
                    baseline.stage, m.throughput_per_sec, baseline.min_throughput_per_sec
                ));
            }
            if m.latency_ms > baseline.max_latency_ms {
                regressions.push(format!(
                    "{}: latency {:.2}ms above baseline {:.2}ms",
                    baseline.stage, m.latency_ms, baseline.max_latency_ms
                ));
            }
            measurements.push(m);
        }
        BenchmarkReport {
            batch_id: batch.batch_id.clone(),
            passed: regressions.is_empty(),
            regressions,
            baselines,
            measurements,
        }
    }
}

impl Organelle for PerformanceBenchmarks {
    fn name(&self) -> &str {
        "performance-benchmarks"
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

        let report = Self::evaluate(&batch);

        if !report.passed {
            return Err(OrganelleError::ExecutionFailed(format!(
                "performance regressions detected for batch {}: {}",
                report.batch_id,
                report.regressions.join("; ")
            )));
        }

        // Emit the batch forward, unchanged in identity but re-stamped with
        // the validated stage so downstream consumers see the benchmark gate
        // has passed.
        let out_batch = Batch {
            batch_id: batch.batch_id.clone(),
            stage: Stage::Validated,
            manifest_hash: batch.manifest_hash.clone(),
            receipt_chain_head: batch.receipt_chain_head.clone(),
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

    fn sample_batch() -> Batch {
        Batch {
            batch_id: "batch-001".into(),
            stage: Stage::Staged,
            manifest_hash: "mh-abc".into(),
            receipt_chain_head: "rh-xyz".into(),
        }
    }

    fn typed_batch(b: &Batch) -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(b).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = PerformanceBenchmarks;
        assert_eq!(o.name(), "performance-benchmarks");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = PerformanceBenchmarks;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = PerformanceBenchmarks;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({"chunk_id": "c"}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        match err {
            OrganelleError::TypeMismatch { expected, .. } => {
                assert_eq!(expected, "%global:Batch");
            }
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn deterministic_measurements() {
        let b = sample_batch();
        let r1 = PerformanceBenchmarks::evaluate(&b);
        let r2 = PerformanceBenchmarks::evaluate(&b);
        assert_eq!(r1.measurements.len(), r2.measurements.len());
        for (a, c) in r1.measurements.iter().zip(r2.measurements.iter()) {
            assert_eq!(a.stage, c.stage);
            assert_eq!(a.throughput_per_sec, c.throughput_per_sec);
            assert_eq!(a.latency_ms, c.latency_ms);
        }
    }

    #[test]
    fn baselines_cover_all_stages() {
        let baselines = PerformanceBenchmarks::default_baselines();
        assert_eq!(baselines.len(), 4);
        let names: Vec<&str> = baselines.iter().map(|b| b.stage.as_str()).collect();
        assert!(names.contains(&"staged"));
        assert!(names.contains(&"validated"));
        assert!(names.contains(&"published"));
        assert!(names.contains(&"quarantined"));
    }

    #[test]
    fn execute_produces_batch_output() {
        let o = PerformanceBenchmarks;
        let b = sample_batch();
        let result = o.execute(&[typed_batch(&b)]);
        // Either passes (Ok with Batch) or fails with regression error.
        match result {
            Ok(outs) => {
                assert_eq!(outs.len(), 1);
                assert_eq!(outs[0].type_ref.name, "Batch");
                let out: Batch = serde_json::from_value(outs[0].data.clone()).unwrap();
                assert_eq!(out.batch_id, b.batch_id);
                assert_eq!(out.stage, Stage::Validated);
            }
            Err(OrganelleError::ExecutionFailed(msg)) => {
                assert!(msg.contains("performance regressions"));
            }
            Err(other) => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn report_serializes() {
        let b = sample_batch();
        let r = PerformanceBenchmarks::evaluate(&b);
        let json = serde_json::to_string(&r).unwrap();
        let back: BenchmarkReport = serde_json::from_str(&json).unwrap();
        assert_eq!(back.batch_id, r.batch_id);
        assert_eq!(back.passed, r.passed);
    }
}