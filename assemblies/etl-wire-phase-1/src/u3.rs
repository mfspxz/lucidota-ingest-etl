use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// A single source relationship: identity, location, content, version, acquisition event.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceRelationship {
    /// Stable logical identity of the source (survives renames).
    pub source_id: String,
    /// Current location (path/URI) where the source was acquired.
    pub location: String,
    /// Content hash of the acquired bytes.
    pub content_hash: String,
    /// Version label for this acquisition.
    pub version: String,
    /// Acquisition event identifier (deterministic, derived from inputs).
    pub acquisition_event: String,
    /// Previous locations observed for this identity (rename history).
    pub previous_locations: Vec<String>,
}

/// The SourceDoc contract payload emitted by this organelle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceDoc {
    /// Logical document identity (stable across renames).
    pub document_id: String,
    /// All source relationships that contributed to this document.
    pub sources: Vec<SourceRelationship>,
    /// Content hash shared by all relationships (may be identical across sources).
    pub content_hash: String,
}

/// Input envelope for the organelle: a JSON object describing an acquisition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcquisitionInput {
    /// Logical identity hint (e.g. inode, canonical id). If absent, derived from location.
    pub identity_hint: Option<String>,
    /// Location where the source was acquired.
    pub location: String,
    /// Raw content of the source.
    pub content: String,
    /// Version label (defaults to content hash prefix).
    pub version: Option<String>,
    /// Prior locations for this identity (rename history).
    #[serde(default)]
    pub previous_locations: Vec<String>,
    /// Independent source tag (e.g. "disk", "mirror-a"). Multiple sources with same
    /// content must each retain their own relationship.
    pub source_tag: Option<String>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

fn stable_id(parts: &[&str]) -> String {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p.as_bytes());
        h.update([0u8]);
    }
    hex::encode(h.finalize())
}

/// WO-012 (wiring): re-implement the accepted WO-012 SourceIdentity as a typed organelle with input %global:Text and output %global:SourceDoc. Source identity: separate source identity, source location, source content, source version, acquisition event. A renamed file must not automatically become a new logical document if identity can be established. An identical file from two independent sources must retain two source relationships even if its content hash is identical. Acceptance: rename, duplicate-content and multi-source tests pass. [EXTEND] EXTEND krx-provenance verify_identity(): ETL unit extends item identity to sources.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceIdentity;

impl Organelle for SourceIdentity {
    fn name(&self) -> &str {
        "source-identity"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Text")]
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
        let raw = inputs[0]
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        let parsed: AcquisitionInput = serde_json::from_str(raw)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("invalid acquisition input: {e}")))?;

        if parsed.location.is_empty() {
            return Err(OrganelleError::ExecutionFailed(
                "location must not be empty".into(),
            ));
        }

        let content_hash = sha256_hex(parsed.content.as_bytes());

        // Logical identity: prefer explicit hint; otherwise derive from location.
        // Renames are handled by supplying the same identity_hint (or by matching
        // a previous location) so the document_id remains stable.
        let identity_key = match &parsed.identity_hint {
            Some(h) if !h.is_empty() => h.clone(),
            _ => {
                // If the current location appears in previous_locations, the identity
                // is anchored to the earliest known location for stability.
                if let Some(first) = parsed.previous_locations.first() {
                    first.clone()
                } else {
                    parsed.location.clone()
                }
            }
        };

        let document_id = stable_id(&["source-doc", &identity_key]);

        let version = parsed
            .version
            .clone()
            .unwrap_or_else(|| content_hash[..16].to_string());

        let source_tag = parsed.source_tag.clone().unwrap_or_else(|| "default".into());

        // Acquisition event is deterministic: identity + location + content + version + tag.
        let acquisition_event = stable_id(&[
            "acq",
            &document_id,
            &parsed.location,
            &content_hash,
            &version,
            &source_tag,
        ]);

        let relationship = SourceRelationship {
            source_id: stable_id(&["source", &document_id, &source_tag]),
            location: parsed.location.clone(),
            content_hash: content_hash.clone(),
            version,
            acquisition_event,
            previous_locations: parsed.previous_locations.clone(),
        };

        let doc = SourceDoc {
            document_id,
            sources: vec![relationship],
            content_hash,
        };

        let value = serde_json::to_value(&doc)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize SourceDoc: {e}")))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "SourceDoc"),
            value,
        )])
    }
}

/// Merge helper: combine multiple SourceDocs that share a document_id into one,
/// preserving every distinct source relationship (multi-source / duplicate-content).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceDocMerger;

impl SourceDocMerger {
    pub fn merge(docs: Vec<SourceDoc>) -> Result<SourceDoc, OrganelleError> {
        let mut iter = docs.into_iter();
        let mut base = iter
            .next()
            .ok_or_else(|| OrganelleError::ExecutionFailed("no docs to merge".into()))?;
        for next in iter {
            if next.document_id != base.document_id {
                return Err(OrganelleError::ExecutionFailed(
                    "cannot merge docs with different document_id".into(),
                ));
            }
            for rel in next.sources {
                let exists = base
                    .sources
                    .iter()
                    .any(|r| r.source_id == rel.source_id && r.acquisition_event == rel.acquisition_event);
                if !exists {
                    base.sources.push(rel);
                }
            }
        }
        Ok(base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(input: &AcquisitionInput) -> SourceDoc {
        let o = SourceIdentity;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(serde_json::to_string(input).unwrap()),
        );
        let out = o.execute(&[tv]).expect("execute ok");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.layer, Layer::Global);
        assert_eq!(out[0].type_ref.name, "SourceDoc");
        serde_json::from_value(out[0].data.clone()).expect("SourceDoc")
    }

    #[test]
    fn membrane_smoke() {
        let o = SourceIdentity;
        assert_eq!(o.name(), "source-identity");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn rename_preserves_identity() {
        let before = AcquisitionInput {
            identity_hint: Some("inode-42".into()),
            location: "/a/old.txt".into(),
            content: "hello".into(),
            version: None,
            previous_locations: vec![],
            source_tag: Some("disk".into()),
        };
        let after = AcquisitionInput {
            identity_hint: Some("inode-42".into()),
            location: "/a/new.txt".into(),
            content: "hello".into(),
            version: None,
            previous_locations: vec!["/a/old.txt".into()],
            source_tag: Some("disk".into()),
        };
        let d1 = run(&before);
        let d2 = run(&after);
        assert_eq!(d1.document_id, d2.document_id, "rename must keep identity");
        assert_ne!(d1.sources[0].location, d2.sources[0].location);
        assert_eq!(d1.content_hash, d2.content_hash);
    }

    #[test]
    fn rename_without_hint_uses_previous_location() {
        let before = AcquisitionInput {
            identity_hint: None,
            location: "/a/old.txt".into(),
            content: "hello".into(),
            version: None,
            previous_locations: vec![],
            source_tag: None,
        };
        let after = AcquisitionInput {
            identity_hint: None,
            location: "/a/new.txt".into(),
            content: "hello".into(),
            version: None,
            previous_locations: vec!["/a/old.txt".into()],
            source_tag: None,
        };
        let d1 = run(&before);
        let d2 = run(&after);
        assert_eq!(d1.document_id, d2.document_id);
    }

    #[test]
    fn duplicate_content_two_sources_retain_two_relationships() {
        let a = AcquisitionInput {
            identity_hint: Some("doc-1".into()),
            location: "/disk/a.txt".into(),
            content: "same bytes".into(),
            version: None,
            previous_locations: vec![],
            source_tag: Some("disk".into()),
        };
        let b = AcquisitionInput {
            identity_hint: Some("doc-1".into()),
            location: "/mirror/a.txt".into(),
            content: "same bytes".into(),
            version: None,
            previous_locations: vec![],
            source_tag: Some("mirror".into()),
        };
        let da = run(&a);
        let db = run(&b);
        assert_eq!(da.document_id, db.document_id);
        assert_eq!(da.content_hash, db.content_hash);
        assert_ne!(da.sources[0].source_id, db.sources[0].source_id);

        let merged = SourceDocMerger::merge(vec![da, db]).unwrap();
        assert_eq!(merged.sources.len(), 2, "two source relationships retained");
        let tags: Vec<_> = merged.sources.iter().map(|s| s.location.clone()).collect();
        assert!(tags.contains(&"/disk/a.txt".to_string()));
        assert!(tags.contains(&"/mirror/a.txt".to_string()));
    }

    #[test]
    fn multi_source_merge_dedupes_identical_events() {
        let a = AcquisitionInput {
            identity_hint: Some("doc-2".into()),
            location: "/x".into(),
            content: "c".into(),
            version: Some("v1".into()),
            previous_locations: vec![],
            source_tag: Some("s".into()),
        };
        let d1 = run(&a);
        let d2 = run(&a);
        let merged = SourceDocMerger::merge(vec![d1, d2]).unwrap();
        assert_eq!(merged.sources.len(), 1);
    }

    #[test]
    fn rejects_empty_location() {
        let o = SourceIdentity;
        let bad = serde_json::json!({
            "identity_hint": null,
            "location": "",
            "content": "x",
            "version": null,
            "previous_locations": [],
            "source_tag": null
        });
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(serde_json::to_string(&bad).unwrap()),
        );
        assert!(o.execute(&[tv]).is_err());
    }

    #[test]
    fn deterministic_output() {
        let a = AcquisitionInput {
            identity_hint: Some("id".into()),
            location: "/p".into(),
            content: "body".into(),
            version: None,
            previous_locations: vec![],
            source_tag: Some("t".into()),
        };
        let d1 = run(&a);
        let d2 = run(&a);
        assert_eq!(d1.document_id, d2.document_id);
        assert_eq!(d1.sources[0].acquisition_event, d2.sources[0].acquisition_event);
    }
}