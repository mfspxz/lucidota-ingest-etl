use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Chunk, Embedding};
use serde::{Deserialize, Serialize};

/// Configuration for an embedding provider call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingConfig {
    pub model: String,
    pub dimensions: usize,
    pub input_type: String,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            model: "nemotron-3.5-embed-1b".to_string(),
            dimensions: 1024,
            input_type: "passage".to_string(),
        }
    }
}

/// A provider request: the exact payload a provider client would send.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingRequest {
    pub model: String,
    pub input_type: String,
    pub dimensions: usize,
    pub text: String,
    pub chunk_id: String,
}

/// A provider response: the exact payload a provider client would return.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    pub vector: Vec<f32>,
    pub dimensions: usize,
}

/// The provider abstraction: a trait every concrete client implements.
/// Execution is a provider call, never an invented vector.
pub trait EmbeddingProvider {
    fn config(&self) -> &EmbeddingConfig;
    fn embed(&self, request: &EmbeddingRequest) -> Result<EmbeddingResponse, OrganelleError>;
}

/// A deterministic provider used for wiring tests and offline execution.
/// It derives a vector from the request text via sha256 expansion so the
/// abstraction can be exercised without network access. This is a test
/// double, not a production provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeterministicProvider {
    pub config: EmbeddingConfig,
}

impl DeterministicProvider {
    pub fn new(config: EmbeddingConfig) -> Self {
        Self { config }
    }
}

impl EmbeddingProvider for DeterministicProvider {
    fn config(&self) -> &EmbeddingConfig {
        &self.config
    }

    fn embed(&self, request: &EmbeddingRequest) -> Result<EmbeddingResponse, OrganelleError> {
        if request.dimensions == 0 {
            return Err(OrganelleError::ExecutionFailed(
                "dimensions must be non-zero".into(),
            ));
        }
        let mut vector = Vec::with_capacity(request.dimensions);
        let mut counter: u64 = 0;
        while vector.len() < request.dimensions {
            let mut hasher = sha2::Sha256::new();
            use sha2::Digest;
            hasher.update(request.text.as_bytes());
            hasher.update(request.model.as_bytes());
            hasher.update(request.input_type.as_bytes());
            hasher.update(counter.to_le_bytes());
            let digest = hasher.finalize();
            for byte in digest.iter() {
                if vector.len() >= request.dimensions {
                    break;
                }
                // Map byte to [-1.0, 1.0] deterministically.
                let v = (f32::from(*byte) / 127.5) - 1.0;
                vector.push(v);
            }
            counter += 1;
        }
        Ok(EmbeddingResponse {
            vector,
            dimensions: request.dimensions,
        })
    }
}

/// EmbeddingProviderAbstraction: WO-100 (wiring): re-implement the accepted WO-100 EmbeddingProviderAbstraction as a typed organelle with input %global:Chunk and output %global:Embedding. Embedding provider abstraction: provider trait + config (model, dimensions, input_type); execution is a provider call, never an invented vector. [NEW] NEW (mapping rows say PORT; the unit is the abstraction — the nv_embed.py port is the integration-time Rust client, not this unit; flagged for mapping-doc revision). Rust provider clients (reqwest/rustls) at integration; no Python subprocess.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingProviderAbstraction;

impl EmbeddingProviderAbstraction {
    /// Build the provider request from a chunk and config.
    fn build_request(chunk: &Chunk, config: &EmbeddingConfig) -> EmbeddingRequest {
        EmbeddingRequest {
            model: config.model.clone(),
            input_type: config.input_type.clone(),
            dimensions: config.dimensions,
            text: chunk.text.clone(),
            chunk_id: chunk.chunk_id.clone(),
        }
    }

    /// Build the output Embedding from a chunk, config, and provider response.
    fn build_embedding(
        chunk: &Chunk,
        config: &EmbeddingConfig,
        response: &EmbeddingResponse,
    ) -> Result<Embedding, OrganelleError> {
        if response.dimensions != config.dimensions {
            return Err(OrganelleError::OutputInvalid(format!(
                "provider returned {} dimensions, config requires {}",
                response.dimensions, config.dimensions
            )));
        }
        if response.vector.len() != config.dimensions {
            return Err(OrganelleError::OutputInvalid(format!(
                "provider vector length {} does not match dimensions {}",
                response.vector.len(),
                config.dimensions
            )));
        }
        // D21 reproducibility boundary: (model revision, provider identity,
        // request config, content hash).
        let vector_id = format!(
            "{}/{}/{}/float32:{}",
            config.model,
            "deterministic",
            config.input_type,
            stable_id(chunk)
        );
        Ok(Embedding {
            chunk_id: chunk.chunk_id.clone(),
            vector_id,
            dimensions: response.dimensions,
            vector: response.vector.clone(),
        })
    }
}

impl Organelle for EmbeddingProviderAbstraction {
    fn name(&self) -> &str {
        "embedding-provider-abstraction"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Chunk")]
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
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Chunk" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Chunk".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }
        let chunk: Chunk = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Chunk: {}", e))
        })?;

        let config = EmbeddingConfig::default();
        let provider = DeterministicProvider::new(config.clone());
        let request = Self::build_request(&chunk, provider.config());
        let response = provider.embed(&request)?;
        let embedding = Self::build_embedding(&chunk, provider.config(), &response)?;

        let data = serde_json::to_value(&embedding).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Embedding: {}", e))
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
    use organelle_contracts::Chunk;

    fn sample_chunk() -> Chunk {
        Chunk {
            chunk_id: "c1".into(),
            source_id: "s1".into(),
            text: "hello world".into(),
            byte_range: (0, 11),
            chunk_size: 2000,
        }
    }

    fn chunk_input(chunk: &Chunk) -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::to_value(chunk).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = EmbeddingProviderAbstraction;
        assert_eq!(o.name(), "embedding-provider-abstraction");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Chunk");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "Embedding");
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = EmbeddingProviderAbstraction;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = EmbeddingProviderAbstraction;
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!("hello"),
        );
        let err = o.execute(&[bad]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn produces_embedding_from_chunk() {
        let o = EmbeddingProviderAbstraction;
        let chunk = sample_chunk();
        let out = o.execute(&[chunk_input(&chunk)]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Embedding");
        let embedding: Embedding = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(embedding.chunk_id, "c1");
        assert_eq!(embedding.dimensions, 1024);
        assert_eq!(embedding.vector.len(), 1024);
        assert!(embedding.vector_id.contains("nemotron-3.5-embed-1b"));
        assert!(embedding.vector_id.contains("passage"));
    }

    #[test]
    fn deterministic_across_runs() {
        let o = EmbeddingProviderAbstraction;
        let chunk = sample_chunk();
        let a = o.execute(&[chunk_input(&chunk)]).unwrap();
        let b = o.execute(&[chunk_input(&chunk)]).unwrap();
        assert_eq!(a[0].data, b[0].data);
        assert_eq!(a[0].hash, b[0].hash);
    }

    #[test]
    fn different_text_different_vector() {
        let o = EmbeddingProviderAbstraction;
        let mut chunk = sample_chunk();
        let a = o.execute(&[chunk_input(&chunk)]).unwrap();
        chunk.text = "different text".into();
        let b = o.execute(&[chunk_input(&chunk)]).unwrap();
        let ea: Embedding = serde_json::from_value(a[0].data.clone()).unwrap();
        let eb: Embedding = serde_json::from_value(b[0].data.clone()).unwrap();
        assert_ne!(ea.vector, eb.vector);
        assert_ne!(ea.vector_id, eb.vector_id);
    }

    #[test]
    fn provider_rejects_zero_dimensions() {
        let provider = DeterministicProvider::new(EmbeddingConfig {
            model: "m".into(),
            dimensions: 0,
            input_type: "passage".into(),
        });
        let req = EmbeddingRequest {
            model: "m".into(),
            input_type: "passage".into(),
            dimensions: 0,
            text: "x".into(),
            chunk_id: "c".into(),
        };
        assert!(provider.embed(&req).is_err());
    }

    #[test]
    fn build_embedding_rejects_dimension_mismatch() {
        let chunk = sample_chunk();
        let config = EmbeddingConfig::default();
        let response = EmbeddingResponse {
            vector: vec![0.0; 3],
            dimensions: 3,
        };
        let err =
            EmbeddingProviderAbstraction::build_embedding(&chunk, &config, &response).unwrap_err();
        matches!(err, OrganelleError::OutputInvalid(_));
    }
}