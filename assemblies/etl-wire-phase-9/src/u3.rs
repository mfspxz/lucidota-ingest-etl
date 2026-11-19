use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Embedding;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Quarantine record per D9: identity + dimensions + reason, never raw values.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuarantineRecord {
    pub chunk_id: String,
    pub vector_id: String,
    pub dimensions: usize,
    pub reason: String,
}

/// EmbeddingValidation: WO-102 (wiring): re-implement the accepted WO-102 EmbeddingValidation as a typed organelle with input %global:Embedding and output %global:Embedding. Embedding validation: dimensions checked, finite floats required; non-finite input quarantines per D9 (identity + dimensions + reason, never raw values). Input format: JSON numbers OR strings NaN/Infinity/-Infinity; bare null = malformed. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingValidation;

fn parse_component(v: &Value) -> Result<f32, String> {
    match v {
        Value::Number(n) => {
            let f = n
                .as_f64()
                .ok_or_else(|| "number not representable as f64".to_string())?;
            Ok(f as f32)
        }
        Value::String(s) => match s.as_str() {
            "NaN" => Ok(f32::NAN),
            "Infinity" => Ok(f32::INFINITY),
            "-Infinity" => Ok(f32::NEG_INFINITY),
            other => other
                .parse::<f32>()
                .map_err(|_| format!("unparseable string component: {}", other)),
        },
        Value::Null => Err("null component".to_string()),
        _ => Err("unsupported component type".to_string()),
    }
}

impl Organelle for EmbeddingValidation {
    fn name(&self) -> &str {
        "embedding-validation"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Embedding")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Embedding")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Embedding" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Embedding".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        // Parse the raw JSON into an Embedding-shaped value. We accept the
        // contract shape but tolerate non-finite floats encoded as strings.
        let raw = &input.data;
        let obj = raw.as_object().ok_or_else(|| {
            OrganelleError::ExecutionFailed("embedding payload must be a JSON object".into())
        })?;

        let chunk_id = obj
            .get("chunk_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                OrganelleError::ExecutionFailed("missing or invalid chunk_id".into())
            })?
            .to_string();
        let vector_id = obj
            .get("vector_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                OrganelleError::ExecutionFailed("missing or invalid vector_id".into())
            })?
            .to_string();
        let dimensions = obj
            .get("dimensions")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| {
                OrganelleError::ExecutionFailed("missing or invalid dimensions".into())
            })? as usize;

        let vector_val = obj.get("vector").ok_or_else(|| {
            OrganelleError::ExecutionFailed("missing vector".into())
        })?;
        let arr = vector_val.as_array().ok_or_else(|| {
            OrganelleError::ExecutionFailed("vector must be an array".into())
        })?;

        // Dimension check first.
        if arr.len() != dimensions {
            let rec = QuarantineRecord {
                chunk_id: chunk_id.clone(),
                vector_id: vector_id.clone(),
                dimensions,
                reason: format!(
                    "dimension mismatch: declared {} actual {}",
                    dimensions,
                    arr.len()
                ),
            };
            return Err(OrganelleError::OutputInvalid(
                serde_json::to_string(&rec).unwrap_or_else(|_| "quarantine".to_string()),
            ));
        }

        // Parse components; any null or unparseable -> malformed.
        let mut vector: Vec<f32> = Vec::with_capacity(arr.len());
        for (i, comp) in arr.iter().enumerate() {
            match parse_component(comp) {
                Ok(f) => vector.push(f),
                Err(reason) => {
                    let rec = QuarantineRecord {
                        chunk_id: chunk_id.clone(),
                        vector_id: vector_id.clone(),
                        dimensions,
                        reason: format!("component {}: {}", i, reason),
                    };
                    return Err(OrganelleError::OutputInvalid(
                        serde_json::to_string(&rec).unwrap_or_else(|_| "quarantine".to_string()),
                    ));
                }
            }
        }

        // Finite check: any non-finite -> quarantine per D9.
        for (i, f) in vector.iter().enumerate() {
            if !f.is_finite() {
                let rec = QuarantineRecord {
                    chunk_id: chunk_id.clone(),
                    vector_id: vector_id.clone(),
                    dimensions,
                    reason: format!("non-finite component at index {}", i),
                };
                return Err(OrganelleError::OutputInvalid(
                    serde_json::to_string(&rec).unwrap_or_else(|_| "quarantine".to_string()),
                ));
            }
        }

        let embedding = Embedding {
            chunk_id,
            vector_id,
            dimensions,
            vector,
        };
        let data = serde_json::to_value(&embedding).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize embedding: {}", e))
        })?;
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Embedding"),
            data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_input(data: Value) -> TypedValue {
        TypedValue::new(TypeRef::new(Layer::Global, "Embedding"), data)
    }

    #[test]
    fn membrane_smoke() {
        let o = EmbeddingValidation;
        assert_eq!(o.name(), "embedding-validation");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Embedding");
        assert_eq!(o.outputs()[0].name, "Embedding");
    }

    #[test]
    fn valid_embedding_passes() {
        let o = EmbeddingValidation;
        let input = make_input(json!({
            "chunk_id": "c1",
            "vector_id": "v1",
            "dimensions": 3,
            "vector": [0.1, 0.2, 0.3]
        }));
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        let emb: Embedding = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(emb.chunk_id, "c1");
        assert_eq!(emb.dimensions, 3);
        assert_eq!(emb.vector.len(), 3);
    }

    #[test]
    fn dimension_mismatch_quarantines() {
        let o = EmbeddingValidation;
        let input = make_input(json!({
            "chunk_id": "c1",
            "vector_id": "v1",
            "dimensions": 4,
            "vector": [0.1, 0.2, 0.3]
        }));
        let err = o.execute(&[input]).unwrap_err();
        match err {
            OrganelleError::OutputInvalid(s) => {
                let rec: QuarantineRecord = serde_json::from_str(&s).unwrap();
                assert_eq!(rec.chunk_id, "c1");
                assert_eq!(rec.dimensions, 4);
                assert!(rec.reason.contains("dimension mismatch"));
            }
            other => panic!("expected OutputInvalid, got {:?}", other),
        }
    }

    #[test]
    fn nan_string_quarantines() {
        let o = EmbeddingValidation;
        let input = make_input(json!({
            "chunk_id": "c1",
            "vector_id": "v1",
            "dimensions": 2,
            "vector": [0.1, "NaN"]
        }));
        let err = o.execute(&[input]).unwrap_err();
        match err {
            OrganelleError::OutputInvalid(s) => {
                let rec: QuarantineRecord = serde_json::from_str(&s).unwrap();
                assert!(rec.reason.contains("non-finite"));
            }
            other => panic!("expected OutputInvalid, got {:?}", other),
        }
    }

    #[test]
    fn infinity_string_quarantines() {
        let o = EmbeddingValidation;
        let input = make_input(json!({
            "chunk_id": "c1",
            "vector_id": "v1",
            "dimensions": 2,
            "vector": ["Infinity", 0.5]
        }));
        let err = o.execute(&[input]).unwrap_err();
        assert!(matches!(err, OrganelleError::OutputInvalid(_)));
    }

    #[test]
    fn neg_infinity_string_quarantines() {
        let o = EmbeddingValidation;
        let input = make_input(json!({
            "chunk_id": "c1",
            "vector_id": "v1",
            "dimensions": 2,
            "vector": [0.5, "-Infinity"]
        }));
        let err = o.execute(&[input]).unwrap_err();
        assert!(matches!(err, OrganelleError::OutputInvalid(_)));
    }

    #[test]
    fn null_component_is_malformed() {
        let o = EmbeddingValidation;
        let input = make_input(json!({
            "chunk_id": "c1",
            "vector_id": "v1",
            "dimensions": 2,
            "vector": [0.1, null]
        }));
        let err = o.execute(&[input]).unwrap_err();
        assert!(matches!(err, OrganelleError::OutputInvalid(_)));
    }

    #[test]
    fn quarantine_never_contains_raw_values() {
        let o = EmbeddingValidation;
        let input = make_input(json!({
            "chunk_id": "c1",
            "vector_id": "v1",
            "dimensions": 2,
            "vector": [0.123456789, "NaN"]
        }));
        let err = o.execute(&[input]).unwrap_err();
        if let OrganelleError::OutputInvalid(s) = err {
            assert!(!s.contains("0.123456789"));
            assert!(!s.contains("NaN"));
        } else {
            panic!("expected OutputInvalid");
        }
    }

    #[test]
    fn wrong_input_count_rejected() {
        let o = EmbeddingValidation;
        let err = o.execute(&[]).unwrap_err();
        assert!(matches!(err, OrganelleError::MembraneRejected(_)));
    }

    #[test]
    fn wrong_type_rejected() {
        let o = EmbeddingValidation;
        let input = TypedValue::new(TypeRef::new(Layer::Global, "Chunk"), json!({}));
        let err = o.execute(&[input]).unwrap_err();
        assert!(matches!(err, OrganelleError::TypeMismatch { .. }));
    }
}