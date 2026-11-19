use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Batch, SourceDoc, Stage};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// One derived artifact's complete dependency record (WO-013).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRecord {
    pub artifact_type: String,
    pub artifact_id: String,
    pub input_artifact_ids: Vec<String>,
    pub input_content_hashes: Vec<String>,
    pub transformation_name: String,
    pub transformation_version: String,
    pub configuration_hash: String,
    pub output_hash: String,
    pub creation_timestamp: i64,
    pub execution_id: String,
}

/// The batch payload emitted by ArtifactDependency.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactDependencyBatch {
    pub records: Vec<ArtifactRecord>,
    pub batch: Batch,
}

/// ArtifactDependency: WO-013 (wiring): re-implement the accepted WO-013 ArtifactDependency as a typed organelle with input %global:SourceDoc and output %global:Batch. Artifact dependency contracts: every derived artifact identifies artifact type, artifact identifier, input artifact identifiers, input content hashes, transformation name, transformation version, configuration hash, output hash, creation timestamp, execution identifier. Acceptance: every derived artifact can be traced to its complete input dependency set. [PORT] PORT KORPUS componentization (Python design): verify the unit against the KORPUS component model at integration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactDependency;

const TRANSFORMATION_NAME: &str = "artifact-dependency";
const TRANSFORMATION_VERSION: &str = "1.0.0";
const CONFIGURATION_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

impl Organelle for ArtifactDependency {
    fn name(&self) -> &str {
        "artifact-dependency"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "SourceDoc")]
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
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "SourceDoc" {
            return Err(OrganelleError::TypeMismatch {
                expected: "Global:SourceDoc".into(),
                got: format!("{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let source: SourceDoc = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("invalid SourceDoc payload: {e}"))
        })?;

        // Deterministic execution identifier derived from the input identity.
        let execution_id = sha256_hex(
            format!(
                "{}|{}|{}|{}",
                TRANSFORMATION_NAME, TRANSFORMATION_VERSION, CONFIGURATION_HASH, source.source_id
            )
            .as_bytes(),
        );

        // The derived artifact is the SourceDoc itself, re-identified as a
        // derived artifact with a complete dependency record.
        let artifact_id = sha256_hex(
            format!("artifact|{}|{}", source.source_id, source.content_hash).as_bytes(),
        );

        let output_hash = sha256_hex(
            format!(
                "{}|{}|{}",
                artifact_id, source.content_hash, execution_id
            )
            .as_bytes(),
        );

        let record = ArtifactRecord {
            artifact_type: "SourceDoc".into(),
            artifact_id: artifact_id.clone(),
            input_artifact_ids: vec![source.source_id.clone()],
            input_content_hashes: vec![source.content_hash.clone()],
            transformation_name: TRANSFORMATION_NAME.into(),
            transformation_version: TRANSFORMATION_VERSION.into(),
            configuration_hash: CONFIGURATION_HASH.into(),
            output_hash: output_hash.clone(),
            creation_timestamp: source.discovered_at,
            execution_id: execution_id.clone(),
        };

        // Verify traceability: every derived artifact must reference at
        // least one input artifact id and matching content hash.
        if record.input_artifact_ids.is_empty()
            || record.input_artifact_ids.len() != record.input_content_hashes.len()
        {
            return Err(OrganelleError::OutputInvalid(
                "artifact dependency record is not traceable".into(),
            ));
        }

        let batch_id = sha256_hex(
            format!("batch|{}|{}", artifact_id, execution_id).as_bytes(),
        );
        let manifest_hash = stable_id(&record);
        let receipt_chain_head = sha256_hex(
            format!("receipt|{}|{}", batch_id, manifest_hash).as_bytes(),
        );

        let batch = Batch {
            batch_id,
            stage: Stage::Staged,
            manifest_hash,
            receipt_chain_head,
        };

        let payload = ArtifactDependencyBatch {
            records: vec![record],
            batch,
        };

        let value = serde_json::to_value(&payload).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to serialize output: {e}"))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_source() -> SourceDoc {
        SourceDoc {
            source_id: "src-1".into(),
            uri: "file:///x.md".into(),
            content_hash: "hash-abc".into(),
            landed_path: "cas/hash-abc".into(),
            discovered_at: 1_763_000_000,
        }
    }

    fn run(source: &SourceDoc) -> ArtifactDependencyBatch {
        let o = ArtifactDependency;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "SourceDoc"),
            serde_json::to_value(source).unwrap(),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.layer, Layer::Global);
        assert_eq!(out[0].type_ref.name, "Batch");
        serde_json::from_value(out[0].data.clone()).unwrap()
    }

    #[test]
    fn membrane_smoke() {
        let o = ArtifactDependency;
        assert_eq!(o.name(), "artifact-dependency");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "SourceDoc");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn produces_traceable_record() {
        let source = sample_source();
        let out = run(&source);
        assert_eq!(out.records.len(), 1);
        let r = &out.records[0];
        assert_eq!(r.artifact_type, "SourceDoc");
        assert_eq!(r.input_artifact_ids, vec![source.source_id.clone()]);
        assert_eq!(r.input_content_hashes, vec![source.content_hash.clone()]);
        assert_eq!(r.transformation_name, TRANSFORMATION_NAME);
        assert_eq!(r.transformation_version, TRANSFORMATION_VERSION);
        assert_eq!(r.configuration_hash, CONFIGURATION_HASH);
        assert_eq!(r.creation_timestamp, source.discovered_at);
        assert_eq!(r.output_hash.len(), 64);
        assert_eq!(r.execution_id.len(), 64);
        assert_eq!(r.artifact_id.len(), 64);
    }

    #[test]
    fn deterministic_across_runs() {
        let source = sample_source();
        let a = run(&source);
        let b = run(&source);
        assert_eq!(a.records[0].artifact_id, b.records[0].artifact_id);
        assert_eq!(a.records[0].execution_id, b.records[0].execution_id);
        assert_eq!(a.records[0].output_hash, b.records[0].output_hash);
        assert_eq!(a.batch.batch_id, b.batch.batch_id);
        assert_eq!(a.batch.manifest_hash, b.batch.manifest_hash);
        assert_eq!(a.batch.receipt_chain_head, b.batch.receipt_chain_head);
    }

    #[test]
    fn different_inputs_differ() {
        let mut s2 = sample_source();
        s2.content_hash = "hash-xyz".into();
        let a = run(&sample_source());
        let b = run(&s2);
        assert_ne!(a.records[0].artifact_id, b.records[0].artifact_id);
        assert_ne!(a.records[0].output_hash, b.records[0].output_hash);
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = ArtifactDependency;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = ArtifactDependency;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn rejects_malformed_payload() {
        let o = ArtifactDependency;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "SourceDoc"),
            serde_json::json!({"not": "a source doc"}),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
    }
}