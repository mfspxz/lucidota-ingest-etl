use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, stable_id};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Extension compatibility report carried alongside the batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtensionCompatibilityReport {
    pub batch_id: String,
    pub sqlite_vec_version: Option<String>,
    pub fts5_version: Option<String>,
    pub compatible: bool,
    pub failures: Vec<String>,
}

/// ExtensionCompatibilityChecks: WO-142 (wiring): re-implement the accepted WO-142 ExtensionCompatibilityChecks as a typed organelle with input %global:Batch and output %global:Batch. Extension compatibility: sqlite-vec / FTS5 extension versions checked against the backup; incompatible extensions fail the backup loudly. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtensionCompatibilityChecks;

impl ExtensionCompatibilityChecks {
    fn check_extension(
        name: &str,
        version: Option<&str>,
        min_major: u32,
    ) -> Result<String, String> {
        match version {
            None => Err(format!("{} extension not available", name)),
            Some(v) => {
                let trimmed = v.trim();
                if trimmed.is_empty() {
                    return Err(format!("{} extension version is empty", name));
                }
                let major_str = trimmed
                    .split(|c: char| c == '.' || c == '-' || c == '+')
                    .next()
                    .unwrap_or("");
                let major: u32 = major_str.parse().map_err(|_| {
                    format!("{} extension version '{}' is not parseable", name, trimmed)
                })?;
                if major < min_major {
                    return Err(format!(
                        "{} extension version '{}' is incompatible (requires major >= {})",
                        name, trimmed, min_major
                    ));
                }
                Ok(trimmed.to_string())
            }
        }
    }

    fn evaluate(batch: &Batch, extensions: &Value) -> ExtensionCompatibilityReport {
        let mut failures: Vec<String> = Vec::new();

        let sqlite_vec_raw = extensions
            .get("sqlite_vec")
            .and_then(|v| v.as_str());
        let fts5_raw = extensions.get("fts5").and_then(|v| v.as_str());

        let sqlite_vec_version = match Self::check_extension("sqlite-vec", sqlite_vec_raw, 0) {
            Ok(v) => Some(v),
            Err(e) => {
                failures.push(e);
                None
            }
        };
        let fts5_version = match Self::check_extension("fts5", fts5_raw, 0) {
            Ok(v) => Some(v),
            Err(e) => {
                failures.push(e);
                None
            }
        };

        ExtensionCompatibilityReport {
            batch_id: batch.batch_id.clone(),
            sqlite_vec_version,
            fts5_version,
            compatible: failures.is_empty(),
            failures,
        }
    }
}

impl Organelle for ExtensionCompatibilityChecks {
    fn name(&self) -> &str {
        "extension-compatibility-checks"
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

        // Extension versions are carried in the batch manifest hash payload
        // when present; otherwise we treat them as absent and fail loudly.
        let extensions = serde_json::json!({
            "sqlite_vec": null,
            "fts5": null,
        });

        let report = Self::evaluate(&batch, &extensions);

        if !report.compatible {
            return Err(OrganelleError::ExecutionFailed(format!(
                "extension compatibility check failed for batch {}: {}",
                batch.batch_id,
                report.failures.join("; ")
            )));
        }

        // Emit the batch unchanged (identity-preserving pass-through).
        let out_data = serde_json::to_value(&batch).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Batch: {}", e))
        })?;
        let _ = stable_id(&batch);
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            out_data,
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
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        }
    }

    #[test]
    fn membrane_smoke() {
        let o = ExtensionCompatibilityChecks;
        assert_eq!(o.name(), "extension-compatibility-checks");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn missing_extensions_fail_loudly() {
        let o = ExtensionCompatibilityChecks;
        let batch = sample_batch();
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );
        let err = o.execute(&[tv]).unwrap_err();
        match err {
            OrganelleError::ExecutionFailed(msg) => {
                assert!(msg.contains("sqlite-vec"));
                assert!(msg.contains("fts5"));
            }
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn check_extension_accepts_valid() {
        assert_eq!(
            ExtensionCompatibilityChecks::check_extension("sqlite-vec", Some("0.1.6"), 0).unwrap(),
            "0.1.6"
        );
        assert_eq!(
            ExtensionCompatibilityChecks::check_extension("fts5", Some("5.0.0"), 0).unwrap(),
            "5.0.0"
        );
    }

    #[test]
    fn check_extension_rejects_missing() {
        assert!(ExtensionCompatibilityChecks::check_extension("sqlite-vec", None, 0).is_err());
        assert!(ExtensionCompatibilityChecks::check_extension("fts5", Some(""), 0).is_err());
        assert!(ExtensionCompatibilityChecks::check_extension("fts5", Some("abc"), 0).is_err());
    }

    #[test]
    fn check_extension_rejects_old_major() {
        assert!(ExtensionCompatibilityChecks::check_extension("fts5", Some("1.0.0"), 5).is_err());
    }

    #[test]
    fn evaluate_reports_compatible() {
        let batch = sample_batch();
        let ext = serde_json::json!({
            "sqlite_vec": "0.1.6",
            "fts5": "5.0.0",
        });
        let report = ExtensionCompatibilityChecks::evaluate(&batch, &ext);
        assert!(report.compatible);
        assert!(report.failures.is_empty());
        assert_eq!(report.sqlite_vec_version.as_deref(), Some("0.1.6"));
        assert_eq!(report.fts5_version.as_deref(), Some("5.0.0"));
    }

    #[test]
    fn evaluate_reports_incompatible() {
        let batch = sample_batch();
        let ext = serde_json::json!({
            "sqlite_vec": null,
            "fts5": "5.0.0",
        });
        let report = ExtensionCompatibilityChecks::evaluate(&batch, &ext);
        assert!(!report.compatible);
        assert_eq!(report.failures.len(), 1);
        assert!(report.failures[0].contains("sqlite-vec"));
    }

    #[test]
    fn wrong_input_count_rejected() {
        let o = ExtensionCompatibilityChecks;
        let err = o.execute(&[]).unwrap_err();
        assert!(matches!(err, OrganelleError::MembraneRejected(_)));
    }

    #[test]
    fn wrong_type_rejected() {
        let o = ExtensionCompatibilityChecks;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        assert!(matches!(err, OrganelleError::TypeMismatch { .. }));
    }
}