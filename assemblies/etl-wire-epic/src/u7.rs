use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Stage, Triple};
use serde::{Deserialize, Serialize};

/// One artifact to verify: a name and its textual content.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Artifact {
    pub name: String,
    pub content: String,
    /// Whether this artifact is the README (enables Build:/Fingerprint: labels).
    pub is_readme: bool,
}

/// The verification request: a set of artifacts to check for consistency.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyRequest {
    pub artifacts: Vec<Artifact>,
}

/// Result of verifying one artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactResult {
    pub name: String,
    pub build_id: Option<String>,
    pub config_fingerprint: Option<String>,
    pub errors: Vec<String>,
}

/// The full verification report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub ok: bool,
    pub artifacts: Vec<ArtifactResult>,
    pub errors: Vec<String>,
}

/// Extract a field value from text using the accepted forms, in order:
/// (1) JSON "key": "value"; (2) key: value (YAML-style); (3) key=value.
/// For README only, also accept the given extra label (e.g. "Build").
fn extract_field(text: &str, key: &str, readme_label: Option<&str>) -> Option<String> {
    // (1) JSON "key": "value"
    let json_needle = format!("\"{}\"", key);
    if let Some(pos) = text.find(&json_needle) {
        let rest = &text[pos + json_needle.len()..];
        if let Some(colon) = rest.find(':') {
            let after = rest[colon + 1..].trim_start();
            if let Some(val) = parse_json_string(after) {
                return Some(val);
            }
        }
    }

    // (2) key: value (YAML-style, unquoted key) — line-oriented
    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix(key) {
            let rest = rest.trim_start();
            if let Some(after) = rest.strip_prefix(':') {
                let val = after.trim();
                if !val.is_empty() {
                    return Some(strip_quotes(val).to_string());
                }
            }
        }
    }

    // (3) key=value
    let eq_needle = format!("{}=", key);
    if let Some(pos) = text.find(&eq_needle) {
        let after = &text[pos + eq_needle.len()..];
        let end = after
            .find(|c: char| c.is_whitespace() || c == '\n' || c == '\r')
            .unwrap_or(after.len());
        let val = after[..end].trim();
        if !val.is_empty() {
            return Some(strip_quotes(val).to_string());
        }
    }

    // README-only extra label
    if let Some(label) = readme_label {
        for line in text.lines() {
            let trimmed = line.trim_start();
            if let Some(rest) = trimmed.strip_prefix(label) {
                let rest = rest.trim_start();
                if let Some(after) = rest.strip_prefix(':') {
                    let val = after.trim();
                    if !val.is_empty() {
                        return Some(strip_quotes(val).to_string());
                    }
                }
            }
        }
    }

    None
}

/// Parse a JSON string literal at the start of `s` (after optional whitespace).
fn parse_json_string(s: &str) -> Option<String> {
    let s = s.trim_start();
    if !s.starts_with('"') {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = String::new();
    let mut i = 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            if i + 1 < bytes.len() {
                let esc = bytes[i + 1];
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'n' => out.push('\n'),
                    b't' => out.push('\t'),
                    b'r' => out.push('\r'),
                    other => out.push(other as char),
                }
                i += 2;
                continue;
            } else {
                return None;
            }
        } else if b == b'"' {
            return Some(out);
        } else {
            out.push(b as char);
            i += 1;
        }
    }
    None
}

fn strip_quotes(s: &str) -> &str {
    let s = s.trim();
    if s.len() >= 2 {
        let bytes = s.as_bytes();
        if (bytes[0] == b'"' && bytes[s.len() - 1] == b'"')
            || (bytes[0] == b'\'' && bytes[s.len() - 1] == b'\'')
        {
            return &s[1..s.len() - 1];
        }
    }
    s
}

/// Verify a set of artifacts for build-manifest consistency.
pub fn verify_artifacts(req: &VerifyRequest) -> VerifyReport {
    let mut results: Vec<ArtifactResult> = Vec::new();
    let mut global_errors: Vec<String> = Vec::new();

    for art in &req.artifacts {
        let readme_build_label = if art.is_readme { Some("Build") } else { None };
        let readme_fp_label = if art.is_readme { Some("Fingerprint") } else { None };

        let build_id = extract_field(&art.content, "build_id", readme_build_label);
        let config_fingerprint =
            extract_field(&art.content, "config_fingerprint", readme_fp_label);

        let mut errors = Vec::new();
        if build_id.is_none() {
            errors.push(format!(
                "artifact '{}' is missing field 'build_id'",
                art.name
            ));
        }
        if config_fingerprint.is_none() {
            errors.push(format!(
                "artifact '{}' is missing field 'config_fingerprint'",
                art.name
            ));
        }

        results.push(ArtifactResult {
            name: art.name.clone(),
            build_id,
            config_fingerprint,
            errors,
        });
    }

    // Cross-artifact consistency: all declared build_ids must match,
    // all declared config_fingerprints must match.
    let mut declared_build: Option<(String, String)> = None; // (value, artifact name)
    let mut declared_fp: Option<(String, String)> = None;

    for r in &results {
        if let Some(b) = &r.build_id {
            match &declared_build {
                None => declared_build = Some((b.clone(), r.name.clone())),
                Some((prev, prev_name)) => {
                    if prev != b {
                        global_errors.push(format!(
                            "build_id mismatch: '{}' declares '{}' but '{}' declares '{}'",
                            prev_name, prev, r.name, b
                        ));
                    }
                }
            }
        }
        if let Some(f) = &r.config_fingerprint {
            match &declared_fp {
                None => declared_fp = Some((f.clone(), r.name.clone())),
                Some((prev, prev_name)) => {
                    if prev != f {
                        global_errors.push(format!(
                            "config_fingerprint mismatch: '{}' declares '{}' but '{}' declares '{}'",
                            prev_name, prev, r.name, f
                        ));
                    }
                }
            }
        }
    }

    let mut all_errors = Vec::new();
    for r in &results {
        all_errors.extend(r.errors.iter().cloned());
    }
    all_errors.extend(global_errors);

    VerifyReport {
        ok: all_errors.is_empty(),
        artifacts: results,
        errors: all_errors,
    }
}

/// BuildManifestConsistency: WO-177 (wiring): re-implement the accepted WO-177 BuildManifestConsistency as a typed organelle with input %global:Triple and output %global:Batch. Build-manifest consistency: the JSONL, statistics, manifest and README share one build identifier and one configuration fingerprint. A stale statistics file must cause release verification to fail. FIELD EXTRACTION (exact): the verifier extracts build_id and config_fingerprint from each artifact by trying, in order: (1) JSON "key": "value"; (2) key: value (YAML-style, unquoted key); (3) key=value. For the README ONLY, the accepted labels are also Build: for build_id and Fingerprint: for config_fingerprint. MISSING FIELD RULE: if an artifact declares the identifier in none of the accepted forms, that is a verification error naming the artifact and the missing field — never fall back to a content hash as the identifier; a hash can never equal a declared label. The verifier compares DECLARED identifiers only. [REUSE] REUSE krx-etl manifest verify design: typed interface only; Phase B adopts the design.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildManifestConsistency;

impl Organelle for BuildManifestConsistency {
    fn name(&self) -> &str {
        "build-manifest-consistency"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Triple")]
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
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Triple" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Triple".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        // The Triple input carries the verification request in its
        // `object` field as JSON (the artifact set to verify). We
        // deserialize the Triple to validate shape, then read the
        // request payload from `object`.
        let triple: Triple = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Triple: {}", e))
        })?;

        let request: VerifyRequest = serde_json::from_str(&triple.object).map_err(|e| {
            OrganelleError::ExecutionFailed(format!(
                "failed to parse verification request from Triple.object: {}",
                e
            ))
        })?;

        let report = verify_artifacts(&request);

        // A stale statistics file (or any inconsistency) must cause
        // release verification to fail.
        if !report.ok {
            return Err(OrganelleError::ExecutionFailed(format!(
                "build-manifest verification failed: {}",
                report.errors.join("; ")
            )));
        }

        // Emit a Batch describing the verified release.
        let manifest_hash = organelle_contracts::stable_id(&report);
        let batch = Batch {
            batch_id: format!("build-manifest-{}", &manifest_hash[..16.min(manifest_hash.len())]),
            stage: Stage::Validated,
            manifest_hash,
            receipt_chain_head: String::new(),
        };

        let out = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).map_err(|e| {
                OrganelleError::OutputInvalid(format!("failed to serialize Batch: {}", e))
            })?,
        );
        Ok(vec![out])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triple_with_request(req: &VerifyRequest) -> TypedValue {
        let triple = Triple {
            subject: "build-manifest".to_string(),
            verb: "verify".to_string(),
            object: serde_json::to_string(req).unwrap(),
            state: organelle_contracts::State::Claimed,
            valid_from: 0,
            valid_to: i64::MAX,
            provenance: vec![],
        };
        TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            serde_json::to_value(&triple).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = BuildManifestConsistency;
        assert_eq!(o.name(), "build-manifest-consistency");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Triple");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn extract_json_form() {
        let text = r#"{"build_id": "b-123", "config_fingerprint": "fp-abc"}"#;
        assert_eq!(extract_field(text, "build_id", None), Some("b-123".into()));
        assert_eq!(
            extract_field(text, "config_fingerprint", None),
            Some("fp-abc".into())
        );
    }

    #[test]
    fn extract_yaml_form() {
        let text = "build_id: b-456\nconfig_fingerprint: fp-def\n";
        assert_eq!(extract_field(text, "build_id", None), Some("b-456".into()));
        assert_eq!(
            extract_field(text, "config_fingerprint", None),
            Some("fp-def".into())
        );
    }

    #[test]
    fn extract_eq_form() {
        let text = "build_id=b-789\nconfig_fingerprint=fp-ghi\n";
        assert_eq!(extract_field(text, "build_id", None), Some("b-789".into()));
        assert_eq!(
            extract_field(text, "config_fingerprint", None),
            Some("fp-ghi".into())
        );
    }

    #[test]
    fn extract_readme_labels() {
        let text = "Build: b-readme\nFingerprint: fp-readme\n";
        assert_eq!(
            extract_field(text, "build_id", Some("Build")),
            Some("b-readme".into())
        );
        assert_eq!(
            extract_field(text, "config_fingerprint", Some("Fingerprint")),
            Some("fp-readme".into())
        );
        // Without README labels, these are not found.
        assert_eq!(extract_field(text, "build_id", None), None);
    }

    #[test]
    fn missing_field_is_error() {
        let req = VerifyRequest {
            artifacts: vec![Artifact {
                name: "stats.json".into(),
                content: r#"{"build_id": "b-1"}"#.into(),
                is_readme: false,
            }],
        };
        let report = verify_artifacts(&req);
        assert!(!report.ok);
        assert!(report
            .errors
            .iter()
            .any(|e| e.contains("stats.json") && e.contains("config_fingerprint")));
    }

    #[test]
    fn stale_statistics_fails() {
        let req = VerifyRequest {
            artifacts: vec![
                Artifact {
                    name: "manifest.json".into(),
                    content: r#"{"build_id": "b-1", "config_fingerprint": "fp-1"}"#.into(),
                    is_readme: false,
                },
                Artifact {
                    name: "statistics.json".into(),
                    content: r#"{"build_id": "b-OLD", "config_fingerprint": "fp-1"}"#.into(),
                    is_readme: false,
                },
            ],
        };
        let report = verify_artifacts(&req);
        assert!(!report.ok);
        assert!(report.errors.iter().any(|e| e.contains("build_id mismatch")));
    }

    #[test]
    fn consistent_artifacts_pass() {
        let req = VerifyRequest {
            artifacts: vec![
                Artifact {
                    name: "manifest.json".into(),
                    content: r#"{"build_id": "b-1", "config_fingerprint": "fp-1"}"#.into(),
                    is_readme: false,
                },
                Artifact {
                    name: "statistics.json".into(),
                    content: "build_id: b-1\nconfig_fingerprint: fp-1\n".into(),
                    is_readme: false,
                },
                Artifact {
                    name: "README.md".into(),
                    content: "Build: b-1\nFingerprint: fp-1\n".into(),
                    is_readme: true,
                },
            ],
        };
        let report = verify_artifacts(&req);
        assert!(report.ok, "errors: {:?}", report.errors);
    }

    #[test]
    fn execute_emits_batch_on_success() {
        let req = VerifyRequest {
            artifacts: vec![Artifact {
                name: "manifest.json".into(),
                content: r#"{"build_id": "b-1", "config_fingerprint": "fp-1"}"#.into(),
                is_readme: false,
            }],
        };
        let input = triple_with_request(&req);
        let out = BuildManifestConsistency.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");
        let batch: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(batch.stage, Stage::Validated);
    }

    #[test]
    fn execute_fails_on_inconsistency() {
        let req = VerifyRequest {
            artifacts: vec![
                Artifact {
                    name: "a.json".into(),
                    content: r#"{"build_id": "b-1", "config_fingerprint": "fp-1"}"#.into(),
                    is_readme: false,
                },
                Artifact {
                    name: "b.json".into(),
                    content: r#"{"build_id": "b-2", "config_fingerprint": "fp-1"}"#.into(),
                    is_readme: false,
                },
            ],
        };
        let input = triple_with_request(&req);
        let err = BuildManifestConsistency.execute(&[input]).unwrap_err();
        match err {
            OrganelleError::ExecutionFailed(msg) => {
                assert!(msg.contains("build_id mismatch"));
            }
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn execute_rejects_wrong_input_type() {
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = BuildManifestConsistency.execute(&[bad]).unwrap_err();
        match err {
            OrganelleError::TypeMismatch { expected, .. } => {
                assert_eq!(expected, "%global:Triple");
            }
            other => panic!("unexpected error: {:?}", other),
        }
    }
}