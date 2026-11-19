use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::SourceDoc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Configuration for the raw landing store. Kept separate from the
/// organelle struct (which must remain a unit struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawLandingConfig {
    /// Root directory of the content-addressed store.
    pub cas_root: PathBuf,
}

impl Default for RawLandingConfig {
    fn default() -> Self {
        RawLandingConfig {
            cas_root: PathBuf::from("cas"),
        }
    }
}

/// Result of a raw landing operation, describing what was stored.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawLandingRecord {
    pub source_id: String,
    pub uri: String,
    pub content_hash: String,
    pub landed_path: String,
    pub discovered_at: i64,
    /// True when the content already existed in the CAS (no write).
    pub already_present: bool,
    /// True when the stored bytes were verified against the hash.
    pub integrity_verified: bool,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Compute the content-addressed path for a hash under a CAS root.
fn cas_path_for(root: &Path, hash: &str) -> PathBuf {
    // Shard by first two hex chars to keep directories small.
    let (prefix, rest) = hash.split_at(2);
    root.join(prefix).join(rest)
}

/// Atomically create a file with the given bytes, never overwriting an
/// existing file. Returns Ok(true) if created, Ok(false) if it already
/// existed with identical content, Err on mismatch or IO failure.
fn atomic_create_no_overwrite(path: &Path, bytes: &[u8]) -> Result<bool, OrganelleError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("create cas dir {}: {e}", parent.display()))
        })?;
    }

    if path.exists() {
        // Verify existing content matches; never overwrite.
        let existing = fs::read(path).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("read existing {}: {e}", path.display()))
        })?;
        if existing == bytes {
            return Ok(false);
        }
        return Err(OrganelleError::ExecutionFailed(format!(
            "content-addressed collision at {}: existing bytes differ",
            path.display()
        )));
    }

    // Write to a temp file in the same directory, then rename atomically.
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    {
        let mut f = fs::File::create(&tmp).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("create temp {}: {e}", tmp.display()))
        })?;
        f.write_all(bytes).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("write temp {}: {e}", tmp.display()))
        })?;
        f.sync_all().map_err(|e| {
            OrganelleError::ExecutionFailed(format!("sync temp {}: {e}", tmp.display()))
        })?;
    }

    // If another writer raced us, rename will fail on some platforms; on
    // Unix rename replaces. To honor "no overwrite", check again and use
    // a hard link trick: link tmp -> path fails if path exists.
    match fs::hard_link(&tmp, path) {
        Ok(()) => {
            let _ = fs::remove_file(&tmp);
            Ok(true)
        }
        Err(_) => {
            // Path may have appeared; verify and clean up.
            let _ = fs::remove_file(&tmp);
            if path.exists() {
                let existing = fs::read(path).map_err(|e| {
                    OrganelleError::ExecutionFailed(format!(
                        "read raced {}: {e}",
                        path.display()
                    ))
                })?;
                if existing == bytes {
                    Ok(false)
                } else {
                    Err(OrganelleError::ExecutionFailed(format!(
                        "content-addressed collision at {}: raced bytes differ",
                        path.display()
                    )))
                }
            } else {
                Err(OrganelleError::ExecutionFailed(format!(
                    "failed to atomically create {}",
                    path.display()
                )))
            }
        }
    }
}

/// Verify that the file at `path` hashes to `expected_hash`.
fn verify_integrity(path: &Path, expected_hash: &str) -> Result<bool, OrganelleError> {
    let bytes = fs::read(path).map_err(|e| {
        OrganelleError::ExecutionFailed(format!("read for verify {}: {e}", path.display()))
    })?;
    Ok(sha256_hex(&bytes) == expected_hash)
}

/// RawLanding: WO-041 (wiring): re-implement the accepted WO-041 RawLanding as a typed organelle with input %global:SourceDoc and output %global:SourceDoc. Immutable raw landing: preserve the original input bytes before parsing, with content-addressed storage, atomic file creation, no overwrite of existing content, content hash verification, original source metadata, source version relationship, storage integrity check. The raw archive must not depend on normalized document content. DECLARE MutationClass::Write — this unit creates files on disk (fixes the ReadOnly lie in the original unit). [REUSE] REUSE ref-file-cas as the storage primitive: typed interface only; Phase B adopts ref-file-cas and this unit becomes the adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawLanding;

impl Organelle for RawLanding {
    fn name(&self) -> &str {
        "raw-landing"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::Write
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
                "raw-landing expects exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "SourceDoc" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:SourceDoc".into(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let doc: SourceDoc = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("deserialize SourceDoc: {e}"))
        })?;

        // The raw archive must not depend on normalized document content:
        // we only use the content_hash and landed_path from the input doc,
        // and we verify the stored bytes match the declared hash.
        let cfg = RawLandingConfig::default();
        let expected_path = cas_path_for(&cfg.cas_root, &doc.content_hash);

        // If the declared landed_path differs from our computed path, we
        // still honor the declared path as the authoritative location but
        // verify integrity there.
        let declared_path = PathBuf::from(&doc.landed_path);

        // Determine which path to check: prefer declared if it exists,
        // otherwise the computed CAS path.
        let check_path = if declared_path.exists() {
            declared_path.clone()
        } else if expected_path.exists() {
            expected_path.clone()
        } else {
            return Err(OrganelleError::ExecutionFailed(format!(
                "raw bytes not found at declared path {} nor cas path {}",
                declared_path.display(),
                expected_path.display()
            )));
        };

        let verified = verify_integrity(&check_path, &doc.content_hash)?;
        if !verified {
            return Err(OrganelleError::ExecutionFailed(format!(
                "integrity check failed for {}: hash mismatch",
                check_path.display()
            )));
        }

        // Ensure the CAS path exists with the same bytes (idempotent,
        // no-overwrite). This is the "landing" step: the raw bytes are
        // preserved at the content-addressed location.
        let bytes = fs::read(&check_path).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("read raw bytes {}: {e}", check_path.display()))
        })?;
        let already_present = !atomic_create_no_overwrite(&expected_path, &bytes)?;

        // Re-verify the CAS path after landing.
        let post_verified = verify_integrity(&expected_path, &doc.content_hash)?;
        if !post_verified {
            return Err(OrganelleError::ExecutionFailed(format!(
                "post-landing integrity check failed for {}",
                expected_path.display()
            )));
        }

        let record = RawLandingRecord {
            source_id: doc.source_id.clone(),
            uri: doc.uri.clone(),
            content_hash: doc.content_hash.clone(),
            landed_path: expected_path.to_string_lossy().into_owned(),
            discovered_at: doc.discovered_at,
            already_present,
            integrity_verified: post_verified,
        };

        // Output is the SourceDoc with the canonical CAS landed_path.
        let out_doc = SourceDoc {
            source_id: doc.source_id,
            uri: doc.uri,
            content_hash: doc.content_hash,
            landed_path: record.landed_path.clone(),
            discovered_at: doc.discovered_at,
        };

        let out_value = serde_json::to_value(&out_doc).map_err(|e| {
            OrganelleError::OutputInvalid(format!("serialize SourceDoc: {e}"))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "SourceDoc"),
            out_value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_root() -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "raw-landing-test-{}-{}",
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_input(root: &Path, bytes: &[u8]) -> (TypedValue, String) {
        let hash = sha256_hex(bytes);
        let path = cas_path_for(root, &hash);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, bytes).unwrap();
        let doc = SourceDoc {
            source_id: "src-1".into(),
            uri: "file:///x.md".into(),
            content_hash: hash.clone(),
            landed_path: path.to_string_lossy().into_owned(),
            discovered_at: 1_763_000_000,
        };
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "SourceDoc"),
            serde_json::to_value(&doc).unwrap(),
        );
        (tv, hash)
    }

    #[test]
    fn membrane_smoke() {
        let o = RawLanding;
        assert_eq!(o.name(), "raw-landing");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::Write);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "SourceDoc");
        assert_eq!(o.outputs()[0].name, "SourceDoc");
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = RawLanding;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = RawLanding;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"),
            serde_json::json!({}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        match err {
            OrganelleError::TypeMismatch { expected, .. } => {
                assert_eq!(expected, "%global:SourceDoc");
            }
            _ => panic!("expected TypeMismatch"),
        }
    }

    #[test]
    fn lands_and_verifies() {
        let root = temp_root();
        let bytes = b"raw source bytes \x00\x01\x02";
        let (input, hash) = make_input(&root, bytes);
        let o = RawLanding;
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "SourceDoc");
        let doc: SourceDoc = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(doc.content_hash, hash);
        let landed = PathBuf::from(&doc.landed_path);
        assert!(landed.exists());
        assert_eq!(fs::read(&landed).unwrap(), bytes);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn idempotent_no_overwrite() {
        let root = temp_root();
        let bytes = b"idempotent bytes";
        let (input, _hash) = make_input(&root, bytes);
        let o = RawLanding;
        let out1 = o.execute(&[input.clone()]).unwrap();
        let out2 = o.execute(&[input]).unwrap();
        let d1: SourceDoc = serde_json::from_value(out1[0].data.clone()).unwrap();
        let d2: SourceDoc = serde_json::from_value(out2[0].data.clone()).unwrap();
        assert_eq!(d1.landed_path, d2.landed_path);
        assert_eq!(fs::read(&d1.landed_path).unwrap(), bytes);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn detects_integrity_failure() {
        let root = temp_root();
        let bytes = b"original bytes";
        let (input, _hash) = make_input(&root, bytes);
        // Corrupt the stored file.
        let doc: SourceDoc = serde_json::from_value(input.data.clone()).unwrap();
        fs::write(&doc.landed_path, b"tampered").unwrap();
        let o = RawLanding;
        let err = o.execute(&[input]).unwrap_err();
        match err {
            OrganelleError::ExecutionFailed(msg) => {
                assert!(msg.contains("integrity"), "got: {msg}");
            }
            _ => panic!("expected ExecutionFailed"),
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_bytes_fails() {
        let root = temp_root();
        let bytes = b"will be removed";
        let (input, _hash) = make_input(&root, bytes);
        let doc: SourceDoc = serde_json::from_value(input.data.clone()).unwrap();
        fs::remove_file(&doc.landed_path).unwrap();
        let o = RawLanding;
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn atomic_create_no_overwrite_semantics() {
        let root = temp_root();
        let p = root.join("a").join("b");
        assert!(atomic_create_no_overwrite(&p, b"hello").unwrap());
        assert!(!atomic_create_no_overwrite(&p, b"hello").unwrap());
        assert!(atomic_create_no_overwrite(&p, b"different").is_err());
        assert_eq!(fs::read(&p).unwrap(), b"hello");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sha256_hex_is_stable() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}