//! Mapper functions: explicit, tested shape translation between the
//! three JSON schemas that share the name "SourceDoc".
//!
//! * u1 discovery payload: `{root, count, sources: [{path, kind,
//!   size_bytes}]}`.
//! * organelle-contracts `SourceDoc`: `{source_id, uri, content_hash,
//!   landed_path, discovered_at}`.
//! * u3 `SourceDocPayload`: `{doc_id, source_version, objects:
//!   [{object_id, raw_bytes_hex, stored_hash, byte_length,
//!   source_version}]}`.
//!
//! The wiring units are factory-generated ("Do not hand-edit") and are
//! NEVER edited. Translation lives here, in the stage.
//!
//! ## Identity formula (WO-012, NUL-joined — NOT contracts JSON)
//!
//! WO-012's `stable_id` (phase-1 u3) hashes parts NUL-joined
//! (`h.update(part); h.update([0u8])` per part). That is DIFFERENT from
//! `organelle-contracts::stable_id`, which hashes the serde JSON of the
//! value. The two produce different hashes for the same parts. Source
//! identity follows WO-012 (the unit is the canonical definition for
//! source identity); the mapper implements WO-012's formula verbatim
//! and `mapper_identity_matches_wo012` pins it against the real unit.
//! Do NOT "fix" this by switching to the contracts function — the
//! divergence is recorded in INTEGRATION-NOTE.md §3.3.

use organelle_contracts::SourceDoc;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// sha256 hex of raw bytes (D1).
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Lowercase hex encoding of raw bytes (u3's `raw_bytes_hex`).
pub fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// WO-012's stable-id formula, verbatim (phase-1 u3, lines 58–65):
/// sha256 over parts NUL-joined. Distinct from
/// `organelle-contracts::stable_id` (sha256 of serde JSON).
pub fn stable_id_nul(parts: &[&str]) -> String {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p.as_bytes());
        h.update([0u8]);
    }
    format!("{:x}", h.finalize())
}

/// Normalize a discovered file path into a URI: `file://<absolute
/// path>`, trailing slash stripped (MANIFEST DEDUP rule). The path MUST
/// be absolute — a relative path is a mapper error, never silently
/// resolved against the caller's CWD.
pub fn uri_for_path(path: &str) -> Result<String, String> {
    if !path.starts_with('/') {
        return Err(format!("discovered path is not absolute: {path}"));
    }
    let trimmed = path.trim_end_matches('/');
    Ok(format!("file://{trimmed}"))
}

/// WO-012's identity rule, mirrored: identity derives from LOCATION,
/// not content.
/// `document_id = stable_id(["source-doc", uri])`;
/// `source_id = stable_id(["source", document_id, "default"])`.
/// The default source tag is "default" (WO-012's default when no tag is
/// supplied). Returns `(document_id, source_id)`.
pub fn source_ids_for_uri(uri: &str) -> (String, String) {
    let document_id = stable_id_nul(&["source-doc", uri]);
    let source_id = stable_id_nul(&["source", &document_id, "default"]);
    (document_id, source_id)
}

/// One discovered source, as u1 reports it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceRef {
    pub path: String,
    pub kind: String,
    pub size_bytes: u64,
}

/// Parse u1's discovery payload into its source list.
pub fn parse_discovery(payload: &Value) -> Result<Vec<SourceRef>, String> {
    let sources = payload
        .get("sources")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "discovery payload has no 'sources' array".to_string())?;
    let mut out = Vec::with_capacity(sources.len());
    for s in sources {
        let r: SourceRef = serde_json::from_value(s.clone())
            .map_err(|e| format!("bad source ref: {e}"))?;
        out.push(r);
    }
    Ok(out)
}

/// Mapper 1 — fan-out: one discovered source + its bytes → one contract
/// `SourceDoc`. `landed_path` is the ORIGINAL absolute path at this
/// point; the flow overwrites it with the CAS path after landing.
/// `discovered_at` is the run timestamp (deterministic replay: the
/// caller supplies it, the mapper never reads the wall clock).
pub fn discovery_to_source_doc(
    source: &SourceRef,
    bytes: &[u8],
    discovered_at: i64,
) -> Result<SourceDoc, String> {
    let uri = uri_for_path(&source.path)?;
    let (_document_id, source_id) = source_ids_for_uri(&uri);
    Ok(SourceDoc {
        source_id,
        uri,
        content_hash: sha256_hex(bytes),
        landed_path: source.path.clone(),
        discovered_at,
    })
}

/// u3's input shape, verbatim from the unit's contract.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceDocPayload {
    pub doc_id: String,
    pub source_version: String,
    pub objects: Vec<PayloadObject>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PayloadObject {
    pub object_id: String,
    pub raw_bytes_hex: String,
    pub stored_hash: String,
    pub byte_length: usize,
    pub source_version: String,
}

/// Mapper 2 — build u3's verification payload from a landed doc + the
/// bytes read back from the landed path. One object per doc; the object
/// id is the doc's source id. `source_version` is "v1" (the custody
/// stage's first versioning scheme; u3 requires it to match across
/// doc and objects).
pub fn source_doc_to_verification_payload(doc: &SourceDoc, bytes: &[u8]) -> SourceDocPayload {
    SourceDocPayload {
        doc_id: doc.source_id.clone(),
        source_version: "v1".to_string(),
        objects: vec![PayloadObject {
            object_id: doc.source_id.clone(),
            raw_bytes_hex: hex_encode(bytes),
            stored_hash: doc.content_hash.clone(),
            byte_length: bytes.len(),
            source_version: "v1".to_string(),
        }],
    }
}

/// The verification summary the flow keeps in the run receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationSummary {
    pub total: u64,
    pub verified: u64,
    pub failed: u64,
}

/// Mapper 3 — merge u3's verification report back into the doc.
/// Asserts `failed == 0`; a failure is an Err carrying the report (the
/// flow quarantines the source, it does not proceed). The doc is
/// returned unchanged on success — verification attests, it does not
/// transform.
pub fn merge_verification(
    doc: SourceDoc,
    report: &Value,
) -> Result<(SourceDoc, VerificationSummary), String> {
    let v = report
        .get("verification")
        .ok_or_else(|| "u3 output has no 'verification' report".to_string())?;
    let summary = VerificationSummary {
        total: v.get("total").and_then(|x| x.as_u64()).unwrap_or(0),
        verified: v.get("verified").and_then(|x| x.as_u64()).unwrap_or(0),
        failed: v.get("failed").and_then(|x| x.as_u64()).unwrap_or(0),
    };
    if summary.failed > 0 {
        return Err(format!(
            "verification failed for {}: {}/{} objects failed (report: {})",
            doc.source_id, summary.failed, summary.total, v
        ));
    }
    Ok((doc, summary))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uri_requires_absolute_path() {
        assert!(uri_for_path("/a/b/c.txt").is_ok());
        assert_eq!(uri_for_path("/a/b/c.txt").unwrap(), "file:///a/b/c.txt");
        assert_eq!(uri_for_path("/a/b/").unwrap(), "file:///a/b");
        assert!(uri_for_path("rel/path.txt").is_err());
        assert!(uri_for_path("").is_err());
    }

    #[test]
    fn stable_id_nul_is_not_contracts_stable_id() {
        // The two formulas MUST differ (JSON vs NUL-joined). If this
        // ever fails, one of the two definitions changed — re-derive.
        let nul = stable_id_nul(&["source-doc", "file:///x"]);
        let json = organelle_contracts::stable_id(&["source-doc", "file:///x"]);
        assert_ne!(nul, json, "NUL-joined != JSON stable_id by design");
        assert_eq!(nul.len(), 64);
        assert_eq!(json.len(), 64);
    }

    #[test]
    fn identity_is_location_not_content() {
        // Same location, different bytes → same source id (WO-012).
        let (d1, s1) = source_ids_for_uri("file:///a/b.txt");
        let (d2, s2) = source_ids_for_uri("file:///a/b.txt");
        assert_eq!((d1, s1.clone()), (d2, s2));
        // Different location, same bytes → different source id.
        let (_, s3) = source_ids_for_uri("file:///a/c.txt");
        assert_ne!(s1, s3);
    }

    #[test]
    fn discovery_to_source_doc_fields() {
        let src = SourceRef {
            path: "/data/hello.txt".to_string(),
            kind: "file".to_string(),
            size_bytes: 5,
        };
        let doc = discovery_to_source_doc(&src, b"hello", 1_763_000_000).unwrap();
        assert_eq!(doc.uri, "file:///data/hello.txt");
        assert_eq!(doc.content_hash, sha256_hex(b"hello"));
        assert_eq!(doc.landed_path, "/data/hello.txt");
        assert_eq!(doc.discovered_at, 1_763_000_000);
        assert_eq!(doc.source_id.len(), 64);
    }

    #[test]
    fn verification_payload_shape() {
        let doc = SourceDoc {
            source_id: "sid".to_string(),
            uri: "file:///x".to_string(),
            content_hash: sha256_hex(b"ab"),
            landed_path: "/x".to_string(),
            discovered_at: 0,
        };
        let p = source_doc_to_verification_payload(&doc, b"ab");
        assert_eq!(p.doc_id, "sid");
        assert_eq!(p.source_version, "v1");
        assert_eq!(p.objects.len(), 1);
        assert_eq!(p.objects[0].raw_bytes_hex, "6162");
        assert_eq!(p.objects[0].byte_length, 2);
        assert_eq!(p.objects[0].stored_hash, doc.content_hash);
    }

    #[test]
    fn merge_verification_accepts_clean_report() {
        let doc = SourceDoc {
            source_id: "sid".to_string(),
            uri: "file:///x".to_string(),
            content_hash: "h".to_string(),
            landed_path: "/x".to_string(),
            discovered_at: 0,
        };
        let report = serde_json::json!({"verification": {"total": 1, "verified": 1, "failed": 0}});
        let (out, summary) = merge_verification(doc.clone(), &report).unwrap();
        assert_eq!(out, doc);
        assert_eq!(
            summary,
            VerificationSummary { total: 1, verified: 1, failed: 0 }
        );
    }

    #[test]
    fn merge_verification_rejects_failed_report() {
        let doc = SourceDoc {
            source_id: "sid".to_string(),
            uri: "file:///x".to_string(),
            content_hash: "h".to_string(),
            landed_path: "/x".to_string(),
            discovered_at: 0,
        };
        let report = serde_json::json!({"verification": {"total": 1, "verified": 0, "failed": 1}});
        let err = merge_verification(doc, &report).unwrap_err();
        assert!(err.contains("verification failed"), "{err}");
    }

    /// Pin: the mapper's identity formula equals the REAL WO-012
    /// unit's output for a UTF-8 fixture. This is the test that would
    /// have caught the NUL-vs-JSON stable_id divergence. It also
    /// asserts the recorded vectors from the 2026-11-18 probe run
    /// (~/workspace/wo012-probe, since removed): if the unit ever
    /// changes, the recorded values name the drift.
    #[test]
    fn mapper_identity_matches_wo012() {
        use organelle_core::{Organelle as CoreOrganelle, TypedValue};
        let unit = assembly_phase1::u3::SourceIdentity;
        let input = serde_json::json!({
            "location": "file:///data/hello.txt",
            "content": "hello",
        });
        let tv = TypedValue::new(unit.inputs()[0].clone(), Value::String(input.to_string()));
        let out = unit.execute(std::slice::from_ref(&tv)).expect("WO-012 executes");
        let doc_v = &out[0].data;
        // WO-012's output SourceDoc carries document_id + a
        // sources[0].source_id relationship (u3.rs structs).
        let unit_document_id = doc_v["document_id"].as_str().expect("unit document_id");
        let unit_source_id = doc_v["sources"][0]["source_id"]
            .as_str()
            .expect("unit source_id");
        let (mapper_document_id, mapper_source_id) =
            source_ids_for_uri("file:///data/hello.txt");
        assert_eq!(mapper_document_id, unit_document_id);
        assert_eq!(mapper_source_id, unit_source_id);
        // Recorded vectors (probe 2026-11-18, same fixture).
        assert_eq!(
            unit_document_id,
            "38ae70b8991c6ac015f2056556f234ccdec9b33725ce94a7d1f38ea2ae65786c"
        );
        assert_eq!(
            unit_source_id,
            "ecfb28a70093c9296fabe50e79c2cac0e347575e41f96b014d780fad15661a5d"
        );
    }
}
