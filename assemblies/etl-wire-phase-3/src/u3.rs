use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// A single landed object record as carried inside a SourceDoc payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LandedObject {
    pub object_id: String,
    pub raw_bytes_hex: String,
    pub stored_hash: String,
    pub byte_length: u64,
    pub source_version: String,
}

/// The SourceDoc payload shape used by this organelle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceDocPayload {
    pub doc_id: String,
    pub source_version: String,
    pub objects: Vec<LandedObject>,
}

/// Result of verifying a single object.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectVerification {
    pub object_id: String,
    pub ok: bool,
    pub recomputed_hash: String,
    pub stored_hash: String,
    pub actual_length: u64,
    pub expected_length: u64,
    pub source_version_ok: bool,
    pub mismatches: Vec<String>,
}

/// Aggregate verification report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationReport {
    pub doc_id: String,
    pub total: usize,
    pub verified: usize,
    pub failed: usize,
    pub objects: Vec<ObjectVerification>,
}

fn hex_decode(s: &str) -> Result<Vec<u8>, OrganelleError> {
    hex::decode(s).map_err(|e| OrganelleError::ExecutionFailed(format!("invalid hex: {e}")))
}

fn recompute_hash(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// REUSE: typed interface mirroring krx-provenance verify_identity().
/// Verifies a single landed object's raw bytes against its stored hash,
/// byte length, and source-version reference.
fn verify_identity(obj: &LandedObject, doc_version: &str) -> Result<ObjectVerification, OrganelleError> {
    let bytes = hex_decode(&obj.raw_bytes_hex)?;
    let recomputed = recompute_hash(&bytes);
    let actual_length = bytes.len() as u64;

    let mut mismatches: Vec<String> = Vec::new();

    if recomputed != obj.stored_hash {
        mismatches.push(format!(
            "hash mismatch: stored={} recomputed={}",
            obj.stored_hash, recomputed
        ));
    }
    if actual_length != obj.byte_length {
        mismatches.push(format!(
            "length mismatch: stored={} actual={}",
            obj.byte_length, actual_length
        ));
    }
    let source_version_ok = obj.source_version == doc_version;
    if !source_version_ok {
        mismatches.push(format!(
            "source-version mismatch: object={} doc={}",
            obj.source_version, doc_version
        ));
    }

    Ok(ObjectVerification {
        object_id: obj.object_id.clone(),
        ok: mismatches.is_empty(),
        recomputed_hash: recomputed,
        stored_hash: obj.stored_hash.clone(),
        actual_length,
        expected_length: obj.byte_length,
        source_version_ok,
        mismatches,
    })
}

/// RawVerification: WO-042 (wiring): re-implement the accepted WO-042 RawVerification as a typed organelle with input %global:SourceDoc and output %global:SourceDoc. Raw content verification: for every landed object, read original bytes, recompute the hash, compare against the stored hash, verify byte length, verify the source-version reference, report mismatches. Acceptance: corrupted raw objects are detected. [REUSE] REUSE krx-provenance verify_identity(): typed interface only; Phase B retires the duplicate logic.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawVerification;

impl Organelle for RawVerification {
    fn name(&self) -> &str {
        "raw-verification"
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
        vec![TypeRef::new(Layer::Global, "SourceDoc")]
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
                expected: "%global:SourceDoc".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let doc: SourceDocPayload = serde_json::from_value(input.data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("invalid SourceDoc payload: {e}")))?;

        let mut objects = Vec::with_capacity(doc.objects.len());
        let mut failed = 0usize;
        for obj in &doc.objects {
            let v = verify_identity(obj, &doc.source_version)?;
            if !v.ok {
                failed += 1;
            }
            objects.push(v);
        }

        let report = VerificationReport {
            doc_id: doc.doc_id.clone(),
            total: doc.objects.len(),
            verified: doc.objects.len() - failed,
            failed,
            objects,
        };

        let out = serde_json::json!({
            "doc_id": doc.doc_id,
            "source_version": doc.source_version,
            "objects": doc.objects,
            "verification": report,
        });

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "SourceDoc"),
            out,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_doc(objects: Vec<LandedObject>) -> SourceDocPayload {
        SourceDocPayload {
            doc_id: "doc-1".to_string(),
            source_version: "v1".to_string(),
            objects,
        }
    }

    fn good_object(id: &str, content: &[u8]) -> LandedObject {
        LandedObject {
            object_id: id.to_string(),
            raw_bytes_hex: hex::encode(content),
            stored_hash: recompute_hash(content),
            byte_length: content.len() as u64,
            source_version: "v1".to_string(),
        }
    }

    fn run(doc: &SourceDocPayload) -> VerificationReport {
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "SourceDoc"),
            serde_json::to_value(doc).unwrap(),
        );
        let out = RawVerification.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "SourceDoc");
        let v: serde_json::Value = out[0].data.clone();
        serde_json::from_value(v["verification"].clone()).unwrap()
    }

    #[test]
    fn membrane_smoke() {
        let o = RawVerification;
        assert_eq!(o.name(), "raw-verification");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn verifies_clean_objects() {
        let doc = make_doc(vec![
            good_object("a", b"hello"),
            good_object("b", b"world"),
        ]);
        let report = run(&doc);
        assert_eq!(report.total, 2);
        assert_eq!(report.verified, 2);
        assert_eq!(report.failed, 0);
        assert!(report.objects.iter().all(|o| o.ok));
    }

    #[test]
    fn detects_corrupted_hash() {
        let mut obj = good_object("a", b"hello");
        obj.stored_hash = "00".repeat(32);
        let doc = make_doc(vec![obj]);
        let report = run(&doc);
        assert_eq!(report.failed, 1);
        assert!(!report.objects[0].ok);
        assert!(report.objects[0]
            .mismatches
            .iter()
            .any(|m| m.contains("hash mismatch")));
    }

    #[test]
    fn detects_length_mismatch() {
        let mut obj = good_object("a", b"hello");
        obj.byte_length = 999;
        let doc = make_doc(vec![obj]);
        let report = run(&doc);
        assert_eq!(report.failed, 1);
        assert!(report.objects[0]
            .mismatches
            .iter()
            .any(|m| m.contains("length mismatch")));
    }

    #[test]
    fn detects_source_version_mismatch() {
        let mut obj = good_object("a", b"hello");
        obj.source_version = "v0".to_string();
        let doc = make_doc(vec![obj]);
        let report = run(&doc);
        assert_eq!(report.failed, 1);
        assert!(!report.objects[0].source_version_ok);
        assert!(report.objects[0]
            .mismatches
            .iter()
            .any(|m| m.contains("source-version mismatch")));
    }

    #[test]
    fn detects_corrupted_bytes() {
        let mut obj = good_object("a", b"hello");
        // Tamper with raw bytes but keep stored hash/length.
        obj.raw_bytes_hex = hex::encode(b"hellx");
        let doc = make_doc(vec![obj]);
        let report = run(&doc);
        assert_eq!(report.failed, 1);
        assert!(!report.objects[0].ok);
    }

    #[test]
    fn rejects_wrong_input_type() {
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!("nope"),
        );
        let err = RawVerification.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }
}