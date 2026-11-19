use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// Identity configuration: namespace prefix and version tag for logical identifiers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdentityConfig {
    pub namespace: String,
    pub version: String,
}

impl Default for IdentityConfig {
    fn default() -> Self {
        IdentityConfig {
            namespace: "krx".to_string(),
            version: "v1".to_string(),
        }
    }
}

/// A single identity request: kind + canonical payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdentityRequest {
    pub kind: String,
    pub payload: Value,
}

/// Result of resolving one identity request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdentityResult {
    pub kind: String,
    pub id: String,
    pub hash: String,
}

/// Canonical JSON serialization: recursively sort object keys, no whitespace.
fn canonicalize(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = serde_json::Map::new();
            for k in keys {
                out.insert(k.clone(), canonicalize(&map[k]));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize).collect()),
        other => other.clone(),
    }
}

fn canonical_json(value: &Value) -> String {
    serde_json::to_string(&canonicalize(value)).unwrap_or_else(|_| "null".to_string())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Build a logical identifier: `<namespace>:<version>:<kind>:<sha256>`.
/// The hash is SHA-256 over canonical JSON of `{kind, payload}`.
/// Never uses auto-increment IDs; identical canonical input -> identical id.
fn make_identity(cfg: &IdentityConfig, kind: &str, payload: &Value) -> IdentityResult {
    let canonical_payload = canonicalize(payload);
    let envelope = json!({
        "kind": kind,
        "payload": canonical_payload,
    });
    let canonical = canonical_json(&envelope);
    let hash = sha256_hex(canonical.as_bytes());
    let id = format!("{}:{}:{}:{}", cfg.namespace, cfg.version, kind, hash);
    IdentityResult {
        kind: kind.to_string(),
        id,
        hash,
    }
}

/// Supported identity kinds (namespace separation).
const KINDS: &[&str] = &[
    "source",
    "source_version",
    "document",
    "document_version",
    "chunk",
    "extraction_run",
    "entity",
    "entity_alias",
    "triple",
    "evidence_span",
    "embedding",
    "ingestion_batch",
    "artifact_dependency",
    "publication_manifest",
];

fn is_known_kind(kind: &str) -> bool {
    KINDS.iter().any(|k| *k == kind)
}

/// IdentityScheme: WO-010 (wiring): re-implement the accepted WO-010 IdentityScheme as a typed organelle with input %global:Text and output %global:Text. System-wide identifiers for source, source version, document, document version, chunk, extraction run, entity, entity alias, triple, evidence span, embedding, ingestion batch, artifact dependency, publication manifest. Identifier format, canonical serialization, hash algorithm (SHA-256 of canonical JSON), namespace separation, collision behavior, version semantics, stability requirements. Never use database auto-increment IDs as content identities. Acceptance: identical canonical input and identity configuration generate identical logical identifiers. [EXTEND] EXTEND KORPUS identity + krx-dedup: ETL unit sets the SHA-256 standard; reconcile hash choice, do not dual-hash.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdentityScheme;

impl Organelle for IdentityScheme {
    fn name(&self) -> &str {
        "identity-scheme"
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
        vec![TypeRef::new(Layer::Global, "Text")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let raw = inputs[0]
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        // Input is a JSON document describing the identity request(s).
        // Shape: { "config": {namespace, version}, "requests": [ {kind, payload}, ... ] }
        // Or a single request: { "kind": ..., "payload": ... }
        let parsed: Value = serde_json::from_str(raw)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("invalid JSON: {}", e)))?;

        let cfg = match parsed.get("config") {
            Some(c) => serde_json::from_value::<IdentityConfig>(c.clone())
                .map_err(|e| OrganelleError::ExecutionFailed(format!("invalid config: {}", e)))?,
            None => IdentityConfig::default(),
        };

        let requests: Vec<IdentityRequest> = if let Some(arr) = parsed.get("requests") {
            serde_json::from_value::<Vec<IdentityRequest>>(arr.clone()).map_err(|e| {
                OrganelleError::ExecutionFailed(format!("invalid requests: {}", e))
            })?
        } else if parsed.get("kind").is_some() {
            let single: IdentityRequest = serde_json::from_value(parsed.clone())
                .map_err(|e| OrganelleError::ExecutionFailed(format!("invalid request: {}", e)))?;
            vec![single]
        } else {
            return Err(OrganelleError::ExecutionFailed(
                "expected 'requests' array or 'kind' field".into(),
            ));
        };

        let mut results: Vec<IdentityResult> = Vec::with_capacity(requests.len());
        for req in requests {
            if !is_known_kind(&req.kind) {
                return Err(OrganelleError::ExecutionFailed(format!(
                    "unknown identity kind: {}",
                    req.kind
                )));
            }
            results.push(make_identity(&cfg, &req.kind, &req.payload));
        }

        let out = json!({
            "namespace": cfg.namespace,
            "version": cfg.version,
            "hash_algorithm": "sha256",
            "results": results,
        });
        let out_str = serde_json::to_string(&out)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize: {}", e)))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            json!(out_str),
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(input: &str) -> String {
        let o = IdentityScheme;
        let tv = TypedValue::new(TypeRef::new(Layer::Global, "Text"), json!(input));
        let out = o.execute(&[tv]).expect("execute");
        assert_eq!(out.len(), 1);
        out[0].data.as_str().unwrap().to_string()
    }

    #[test]
    fn membrane_smoke() {
        let o = IdentityScheme;
        let _ = (o.name(), o.layer(), o.mutation_class());
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn deterministic_identical_input() {
        let input = r#"{"kind":"chunk","payload":{"doc":"d1","text":"hello","ord":0}}"#;
        let a = run(input);
        let b = run(input);
        assert_eq!(a, b);
    }

    #[test]
    fn canonical_key_order_independent() {
        let a = run(r#"{"kind":"entity","payload":{"a":1,"b":2}}"#);
        let b = run(r#"{"kind":"entity","payload":{"b":2,"a":1}}"#);
        let va: Value = serde_json::from_str(&a).unwrap();
        let vb: Value = serde_json::from_str(&b).unwrap();
        assert_eq!(va["results"][0]["id"], vb["results"][0]["id"]);
    }

    #[test]
    fn different_payload_different_id() {
        let a = run(r#"{"kind":"chunk","payload":{"text":"a"}}"#);
        let b = run(r#"{"kind":"chunk","payload":{"text":"b"}}"#);
        let va: Value = serde_json::from_str(&a).unwrap();
        let vb: Value = serde_json::from_str(&b).unwrap();
        assert_ne!(va["results"][0]["id"], vb["results"][0]["id"]);
    }

    #[test]
    fn namespace_separation() {
        let a = run(r#"{"kind":"chunk","payload":{"text":"x"}}"#);
        let b = run(r#"{"kind":"entity","payload":{"text":"x"}}"#);
        let va: Value = serde_json::from_str(&a).unwrap();
        let vb: Value = serde_json::from_str(&b).unwrap();
        assert_ne!(va["results"][0]["id"], vb["results"][0]["id"]);
    }

    #[test]
    fn id_format() {
        let out = run(r#"{"kind":"document","payload":{"x":1}}"#);
        let v: Value = serde_json::from_str(&out).unwrap();
        let id = v["results"][0]["id"].as_str().unwrap();
        assert!(id.starts_with("krx:v1:document:"));
        let hash = v["results"][0]["hash"].as_str().unwrap();
        assert_eq!(hash.len(), 64);
        assert!(id.ends_with(hash));
    }

    #[test]
    fn batch_requests() {
        let out = run(
            r#"{"config":{"namespace":"krx","version":"v1"},"requests":[
                {"kind":"source","payload":{"uri":"s3://x"}},
                {"kind":"document","payload":{"uri":"s3://x","n":1}}
            ]}"#,
        );
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["results"].as_array().unwrap().len(), 2);
        assert_eq!(v["hash_algorithm"], "sha256");
    }

    #[test]
    fn unknown_kind_rejected() {
        let o = IdentityScheme;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            json!(r#"{"kind":"bogus","payload":{}}"#),
        );
        assert!(o.execute(&[tv]).is_err());
    }

    #[test]
    fn version_semantics() {
        let a = run(r#"{"config":{"namespace":"krx","version":"v1"},"kind":"chunk","payload":{"t":"x"}}"#);
        let b = run(r#"{"config":{"namespace":"krx","version":"v2"},"kind":"chunk","payload":{"t":"x"}}"#);
        let va: Value = serde_json::from_str(&a).unwrap();
        let vb: Value = serde_json::from_str(&b).unwrap();
        assert_ne!(va["results"][0]["id"], vb["results"][0]["id"]);
        assert!(va["results"][0]["id"].as_str().unwrap().contains(":v1:"));
        assert!(vb["results"][0]["id"].as_str().unwrap().contains(":v2:"));
    }

    #[test]
    fn all_kinds_supported() {
        for k in KINDS {
            let input = format!(r#"{{"kind":"{}","payload":{{"k":"v"}}}}"#, k);
            let out = run(&input);
            let v: Value = serde_json::from_str(&out).unwrap();
            assert!(v["results"][0]["id"].as_str().unwrap().contains(k));
        }
    }
}