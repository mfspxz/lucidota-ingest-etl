use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// The full schema/transformation contract under which an artifact was created.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaContract {
    pub schema_version: String,
    pub migration_version: String,
    pub extraction_schema_version: String,
    pub parser_version: String,
    pub chunker_version: String,
    pub embedding_model_version: String,
    pub embedding_dimensions: u32,
    pub entity_resolution_version: String,
    pub normalization_version: String,
}

impl SchemaContract {
    /// Canonical, deterministic serialization used for hashing/identity.
    fn canonical(&self) -> String {
        format!(
            "schema={};migration={};extraction={};parser={};chunker={};embedding_model={};embedding_dims={};entity_resolution={};normalization={}",
            self.schema_version,
            self.migration_version,
            self.extraction_schema_version,
            self.parser_version,
            self.chunker_version,
            self.embedding_model_version,
            self.embedding_dimensions,
            self.entity_resolution_version,
            self.normalization_version,
        )
    }

    fn contract_hash(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.canonical().as_bytes());
        hex::encode(hasher.finalize())
    }
}

/// Forward/backward compatibility rules between two schema contracts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompatibilityReport {
    pub forward_compatible: bool,
    pub backward_compatible: bool,
    pub reasons: Vec<String>,
}

fn parse_major_minor(v: &str) -> Option<(u64, u64)> {
    let mut parts = v.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    Some((major, minor))
}

/// Forward compatibility: a reader at `target` can consume artifacts produced at `source`.
/// Rule: same major version, and target.minor >= source.minor. Embedding dimensions must match.
fn forward_compatible(source: &SchemaContract, target: &SchemaContract) -> (bool, Vec<String>) {
    let mut reasons = Vec::new();
    let mut ok = true;

    let pairs: [(&str, &str, &str); 8] = [
        ("schema", &source.schema_version, &target.schema_version),
        ("migration", &source.migration_version, &target.migration_version),
        ("extraction_schema", &source.extraction_schema_version, &target.extraction_schema_version),
        ("parser", &source.parser_version, &target.parser_version),
        ("chunker", &source.chunker_version, &target.chunker_version),
        ("embedding_model", &source.embedding_model_version, &target.embedding_model_version),
        ("entity_resolution", &source.entity_resolution_version, &target.entity_resolution_version),
        ("normalization", &source.normalization_version, &target.normalization_version),
    ];

    for (label, s, t) in pairs {
        match (parse_major_minor(s), parse_major_minor(t)) {
            (Some((sm, smin)), Some((tm, tmin))) => {
                if sm != tm {
                    ok = false;
                    reasons.push(format!("{label}: major version mismatch ({s} vs {t})"));
                } else if tmin < smin {
                    ok = false;
                    reasons.push(format!("{label}: target minor {tmin} < source minor {smin}"));
                }
            }
            _ => {
                ok = false;
                reasons.push(format!("{label}: unparseable version ({s} vs {t})"));
            }
        }
    }

    if source.embedding_dimensions != target.embedding_dimensions {
        ok = false;
        reasons.push(format!(
            "embedding_dimensions: mismatch ({} vs {})",
            source.embedding_dimensions, target.embedding_dimensions
        ));
    }

    (ok, reasons)
}

/// Backward compatibility: a reader at `target` can consume artifacts produced at `source`
/// where source is newer. Rule: same major version, and target.minor <= source.minor.
fn backward_compatible(source: &SchemaContract, target: &SchemaContract) -> (bool, Vec<String>) {
    let mut reasons = Vec::new();
    let mut ok = true;

    let pairs: [(&str, &str, &str); 8] = [
        ("schema", &source.schema_version, &target.schema_version),
        ("migration", &source.migration_version, &target.migration_version),
        ("extraction_schema", &source.extraction_schema_version, &target.extraction_schema_version),
        ("parser", &source.parser_version, &target.parser_version),
        ("chunker", &source.chunker_version, &target.chunker_version),
        ("embedding_model", &source.embedding_model_version, &target.embedding_model_version),
        ("entity_resolution", &source.entity_resolution_version, &target.entity_resolution_version),
        ("normalization", &source.normalization_version, &target.normalization_version),
    ];

    for (label, s, t) in pairs {
        match (parse_major_minor(s), parse_major_minor(t)) {
            (Some((sm, smin)), Some((tm, tmin))) => {
                if sm != tm {
                    ok = false;
                    reasons.push(format!("{label}: major version mismatch ({s} vs {t})"));
                } else if tmin > smin {
                    ok = false;
                    reasons.push(format!("{label}: target minor {tmin} > source minor {smin}"));
                }
            }
            _ => {
                ok = false;
                reasons.push(format!("{label}: unparseable version ({s} vs {t})"));
            }
        }
    }

    if source.embedding_dimensions != target.embedding_dimensions {
        ok = false;
        reasons.push(format!(
            "embedding_dimensions: mismatch ({} vs {})",
            source.embedding_dimensions, target.embedding_dimensions
        ));
    }

    (ok, reasons)
}

/// Default contract used when the input batch does not carry one.
fn default_contract() -> SchemaContract {
    SchemaContract {
        schema_version: "1.0.0".to_string(),
        migration_version: "1.0.0".to_string(),
        extraction_schema_version: "1.0.0".to_string(),
        parser_version: "1.0.0".to_string(),
        chunker_version: "1.0.0".to_string(),
        embedding_model_version: "1.0.0".to_string(),
        embedding_dimensions: 384,
        entity_resolution_version: "1.0.0".to_string(),
        normalization_version: "1.0.0".to_string(),
    }
}

/// SchemaVersioning: WO-014 (wiring): re-implement the accepted WO-014 SchemaVersioning as a typed organelle with input %global:Batch and output %global:Batch. Schema versioning policy: schema version, migration version, extraction schema version, parser version, chunker version, embedding model version, embedding dimensions, entity-resolution version, normalization version. Define forward and backward compatibility rules. Acceptance: an artifact can identify the exact schema and transformation contract under which it was created. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaVersioning;

impl Organelle for SchemaVersioning {
    fn name(&self) -> &str {
        "schema-versioning"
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
                expected: "Global:Batch".to_string(),
                got: format!("{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        // The batch payload is a JSON object. We preserve all existing fields and
        // attach the schema contract + compatibility metadata.
        let mut batch = match &input.data {
            serde_json::Value::Object(map) => map.clone(),
            serde_json::Value::Null => serde_json::Map::new(),
            other => {
                return Err(OrganelleError::ExecutionFailed(format!(
                    "expected Batch object, got {}",
                    other
                )))
            }
        };

        // Determine the contract: if the batch already carries one, validate it;
        // otherwise attach the default contract.
        let contract: SchemaContract = match batch.get("schema_contract") {
            Some(v) => serde_json::from_value(v.clone()).map_err(|e| {
                OrganelleError::ExecutionFailed(format!("invalid schema_contract: {e}"))
            })?,
            None => default_contract(),
        };

        // Self-compatibility check: a contract must be compatible with itself.
        let (fwd, fwd_reasons) = forward_compatible(&contract, &contract);
        let (bwd, bwd_reasons) = backward_compatible(&contract, &contract);
        if !fwd || !bwd {
            return Err(OrganelleError::ExecutionFailed(format!(
                "contract is not self-compatible: forward={fwd} backward={bwd} reasons={:?}{:?}",
                fwd_reasons, bwd_reasons
            )));
        }

        let contract_hash = contract.contract_hash();

        // Attach the contract and its identity to the batch.
        batch.insert(
            "schema_contract".to_string(),
            serde_json::to_value(&contract).map_err(|e| {
                OrganelleError::ExecutionFailed(format!("serialize contract: {e}"))
            })?,
        );
        batch.insert(
            "schema_contract_hash".to_string(),
            serde_json::Value::String(contract_hash.clone()),
        );

        // Record the compatibility rules applied (deterministic, no timestamps).
        let rules = serde_json::json!({
            "forward": "same major version and target.minor >= source.minor; embedding_dimensions must match",
            "backward": "same major version and target.minor <= source.minor; embedding_dimensions must match",
            "self_forward_compatible": fwd,
            "self_backward_compatible": bwd,
        });
        batch.insert("schema_compatibility_rules".to_string(), rules);

        let out = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::Value::Object(batch),
        );
        Ok(vec![out])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_batch(value: serde_json::Value) -> TypedValue {
        TypedValue::new(TypeRef::new(Layer::Global, "Batch"), value)
    }

    #[test]
    fn membrane_smoke() {
        let o = SchemaVersioning;
        assert_eq!(o.name(), "schema-versioning");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn attaches_default_contract() {
        let o = SchemaVersioning;
        let input = make_batch(json!({"items": [1, 2, 3]}));
        let out = o.execute(&[input]).expect("execute");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");
        let obj = out[0].data.as_object().expect("object");
        assert!(obj.contains_key("schema_contract"));
        assert!(obj.contains_key("schema_contract_hash"));
        assert!(obj.contains_key("schema_compatibility_rules"));
        // Original data preserved.
        assert_eq!(obj.get("items"), Some(&json!([1, 2, 3])));
        let contract: SchemaContract =
            serde_json::from_value(obj.get("schema_contract").unwrap().clone()).unwrap();
        assert_eq!(contract.embedding_dimensions, 384);
        assert_eq!(contract.schema_version, "1.0.0");
    }

    #[test]
    fn preserves_existing_contract() {
        let o = SchemaVersioning;
        let contract = SchemaContract {
            schema_version: "2.1.0".to_string(),
            migration_version: "2.1.0".to_string(),
            extraction_schema_version: "2.1.0".to_string(),
            parser_version: "2.1.0".to_string(),
            chunker_version: "2.1.0".to_string(),
            embedding_model_version: "2.1.0".to_string(),
            embedding_dimensions: 768,
            entity_resolution_version: "2.1.0".to_string(),
            normalization_version: "2.1.0".to_string(),
        };
        let input = make_batch(json!({
            "items": [],
            "schema_contract": contract,
        }));
        let out = o.execute(&[input]).expect("execute");
        let obj = out[0].data.as_object().unwrap();
        let got: SchemaContract =
            serde_json::from_value(obj.get("schema_contract").unwrap().clone()).unwrap();
        assert_eq!(got.embedding_dimensions, 768);
        assert_eq!(got.schema_version, "2.1.0");
        assert_eq!(
            obj.get("schema_contract_hash").unwrap().as_str().unwrap(),
            contract.contract_hash()
        );
    }

    #[test]
    fn deterministic_hash() {
        let o = SchemaVersioning;
        let a = o.execute(&[make_batch(json!({"x": 1}))]).unwrap();
        let b = o.execute(&[make_batch(json!({"x": 1}))]).unwrap();
        assert_eq!(a[0].hash, b[0].hash);
        assert_eq!(a[0].data, b[0].data);
    }

    #[test]
    fn forward_compat_rules() {
        let mut source = default_contract();
        let mut target = default_contract();
        target.schema_version = "1.2.0".to_string();
        target.parser_version = "1.2.0".to_string();
        target.chunker_version = "1.2.0".to_string();
        target.extraction_schema_version = "1.2.0".to_string();
        target.migration_version = "1.2.0".to_string();
        target.embedding_model_version = "1.2.0".to_string();
        target.entity_resolution_version = "1.2.0".to_string();
        target.normalization_version = "1.2.0".to_string();
        let (ok, _) = forward_compatible(&source, &target);
        assert!(ok, "newer minor reader should be forward compatible");

        source.schema_version = "2.0.0".to_string();
        let (ok, reasons) = forward_compatible(&source, &target);
        assert!(!ok);
        assert!(!reasons.is_empty());
    }

    #[test]
    fn backward_compat_rules() {
        let mut source = default_contract();
        let mut target = default_contract();
        source.schema_version = "1.2.0".to_string();
        source.parser_version = "1.2.0".to_string();
        source.chunker_version = "1.2.0".to_string();
        source.extraction_schema_version = "1.2.0".to_string();
        source.migration_version = "1.2.0".to_string();
        source.embedding_model_version = "1.2.0".to_string();
        source.entity_resolution_version = "1.2.0".to_string();
        source.normalization_version = "1.2.0".to_string();
        let (ok, _) = backward_compatible(&source, &target);
        assert!(ok, "older minor reader should be backward compatible");

        target.schema_version = "1.5.0".to_string();
        let (ok, reasons) = backward_compatible(&source, &target);
        assert!(!ok);
        assert!(!reasons.is_empty());
    }

    #[test]
    fn embedding_dimension_mismatch_blocks_compat() {
        let source = default_contract();
        let mut target = default_contract();
        target.embedding_dimensions = 768;
        let (fwd, _) = forward_compatible(&source, &target);
        let (bwd, _) = backward_compatible(&source, &target);
        assert!(!fwd);
        assert!(!bwd);
    }

    #[test]
    fn rejects_wrong_input_type() {
        let o = SchemaVersioning;
        let bad = TypedValue::new(TypeRef::new(Layer::Global, "Text"), json!("hi"));
        let err = o.execute(&[bad]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn rejects_wrong_arity() {
        let o = SchemaVersioning;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }
}