//! Registry reader (WO-FB2-U4, integrated verbatim except the hex helper).
//!
//! Rust reads `~/workspace/compute/registry.json` as the provider-record
//! source of truth — DATA, not decisions. Flat map, sha256 seal verification
//! against the sibling `.sha256` sidecar (first whitespace-delimited token),
//! fail loud on corrupt. See INTEGRATION-LOG.md §3.
//!
//! NOTE: `Authority`'s nine booleans are named differently from
//! `contracts.py` (can_route/can_embed/... vs can_compute/can_network/...).
//! Harmless: every field is serde-defaulted, so the live registry parses
//! regardless of which names it carries.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// Registry data model (serde structs mirroring contracts.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceIdentity {
    pub source_id: String,
    pub provider_id: String,
    pub adapter_id: String,
    pub version: String,
    #[serde(default)]
    pub endpoint: String,
    #[serde(default)]
    pub hardware: String,
    #[serde(default)]
    pub runtime: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub configuration: serde_json::Value,
    #[serde(default)]
    pub region: String,
    #[serde(default)]
    pub availability_class: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Provenance {
    pub source: String,
    #[serde(default)]
    pub confidence: f64,
    #[serde(default)]
    pub tested_at: String,
    #[serde(default)]
    pub environment: serde_json::Value,
    #[serde(default)]
    pub evidence_ref: String,
    #[serde(default)]
    pub verified_by: String,
    #[serde(default)]
    pub verified_at: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[allow(non_camel_case_types)] // Variants match the registry JSON vocabulary (PROVEN, ...).
pub enum EpistemicStatus {
    PROVEN,
    DISPROVEN,
    UNKNOWN,
    NOT_TESTED,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Capability {
    /// Populated from the capabilities-map key after parsing (registry
    /// capability objects carry NO `name` field).
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub declared: Option<serde_json::Value>,
    #[serde(default)]
    pub measured: Option<serde_json::Value>,
    #[serde(default)]
    pub provenance: Option<Provenance>,
    pub status: EpistemicStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Authority {
    #[serde(default)]
    pub can_route: bool,
    #[serde(default)]
    pub can_execute: bool,
    #[serde(default)]
    pub can_read: bool,
    #[serde(default)]
    pub can_write: bool,
    #[serde(default)]
    pub can_embed: bool,
    #[serde(default)]
    pub can_generate: bool,
    #[serde(default)]
    pub can_stream: bool,
    #[serde(default)]
    pub can_batch: bool,
    #[serde(default)]
    pub can_admin: bool,
}

impl Default for Authority {
    fn default() -> Self {
        // Default-deny.
        Authority {
            can_route: false,
            can_execute: false,
            can_read: false,
            can_write: false,
            can_embed: false,
            can_generate: false,
            can_stream: false,
            can_batch: false,
            can_admin: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComputeSource {
    pub identity: SourceIdentity,
    #[serde(default)]
    pub capabilities: HashMap<String, Capability>,
    #[serde(default)]
    pub cost_dims: serde_json::Value,
    #[serde(default)]
    pub authority: Authority,
    #[serde(default)]
    pub reliability: serde_json::Value,
    #[serde(default)]
    pub registered_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Registry {
    /// Flat map: top-level keys ARE `{provider_id}/{source_id}@{version}`.
    /// `#[serde(flatten)]` lets us keep the named field while deserializing
    /// the live flat-map file correctly (a plain `sources` field with
    /// `#[serde(default)]` would silently parse to zero sources).
    #[serde(flatten)]
    pub sources: HashMap<String, ComputeSource>,
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    #[error("registry io error: {0} Fix: check the registry.json path exists and is readable, then re-run")]
    Io(#[from] std::io::Error),
    #[error("registry json error: {0} Fix: fix the JSON in registry.json, or delete it to start from an empty registry")]
    Json(#[from] serde_json::Error),
    #[error("registry seal mismatch: expected {expected}, computed {computed} Fix: re-seal the registry (regenerate registry.json.sha256 with sha256sum) or restore registry.json from backup")]
    SealMismatch { expected: String, computed: String },
    #[error("registry seal sidecar missing: {0} Fix: generate the seal sidecar with: sha256sum registry.json > registry.json.sha256")]
    SealMissing(String),
}

impl RegistryError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            RegistryError::Io(_) => "check the registry.json path exists and is readable, then re-run",
            RegistryError::Json(_) => "fix the JSON in registry.json, or delete it to start from an empty registry",
            RegistryError::SealMismatch { .. } => "re-seal the registry (regenerate registry.json.sha256 with sha256sum) or restore registry.json from backup",
            RegistryError::SealMissing(_) => "generate the seal sidecar with: sha256sum registry.json > registry.json.sha256",
        })
    }
}

// ---------------------------------------------------------------------------
// Registry impl
// ---------------------------------------------------------------------------

impl Registry {
    /// Load registry.json WITHOUT seal verification.
    ///
    /// Missing file -> empty registry (graceful degrade, mirroring Python's
    /// NO_FEASIBLE_SOURCE semantics). Present-but-corrupt JSON -> fail loud.
    ///
    /// NOTE: this does NOT verify the seal. Prefer `load_and_verify` for any
    /// routing decision. Loads from disk on every call (no caching); staleness
    /// of the on-disk file is a documented property of the environment.
    pub fn load(path: &Path) -> Result<Self, RegistryError> {
        if !path.exists() {
            return Ok(Registry {
                sources: HashMap::new(),
            });
        }
        let bytes = std::fs::read(path)?;
        let registry: Registry = serde_json::from_slice(&bytes)?;
        Ok(registry)
    }

    /// Load registry.json AND verify its sha256 seal against the sibling
    /// `registry.json.sha256` sidecar.
    ///
    /// - Missing registry file -> empty registry (graceful degrade).
    /// - Missing `.sha256` sidecar -> `RegistryError::SealMissing` (an unsealed
    ///   registry is untrusted; the Python seal writes both
    ///   `registry.json.seal.json` and `registry.json.sha256`, seal-first).
    /// - Hash mismatch -> `RegistryError::SealMismatch` (fail LOUD; no routing
    ///   on corrupt data).
    /// - Present-but-corrupt JSON -> fail loud.
    ///
    /// The sidecar is sha256sum output: `<hex>  <filename>` — we parse the
    /// FIRST whitespace-delimited token as the expected hash.
    pub fn load_and_verify(path: &Path) -> Result<Self, RegistryError> {
        if !path.exists() {
            return Ok(Registry {
                sources: HashMap::new(),
            });
        }
        let bytes = std::fs::read(path)?;

        let sidecar = sidecar_path(path);
        if !sidecar.exists() {
            return Err(RegistryError::SealMissing(
                sidecar.to_string_lossy().into_owned(),
            ));
        }
        let sidecar_text = std::fs::read_to_string(&sidecar)?;
        let expected = sidecar_text
            .split_whitespace()
            .next()
            .ok_or_else(|| {
                RegistryError::SealMissing(format!(
                    "empty seal sidecar: {}",
                    sidecar.to_string_lossy()
                ))
            })?
            .to_ascii_lowercase();

        let computed = sha256_hex(&bytes);
        if computed != expected {
            return Err(RegistryError::SealMismatch { expected, computed });
        }

        let registry: Registry = serde_json::from_slice(&bytes)?;
        Ok(registry)
    }

    /// `{provider_id}/{source_id}@{version}` for a source.
    pub fn key_of(&self, source: &ComputeSource) -> String {
        format!(
            "{}/{}@{}",
            source.identity.provider_id, source.identity.source_id, source.identity.version
        )
    }

    /// Sources carrying a MEASURED embed capability with status PROVEN.
    ///
    /// Declared-only capabilities never qualify (DECLARED != MEASURED).
    /// Capability name is the map key; we match the prefix before ':' against
    /// `embed` / `embeddings`.
    pub fn feasible_embed_sources(&self) -> Vec<&ComputeSource> {
        let mut out: Vec<&ComputeSource> = Vec::new();
        for source in self.sources.values() {
            if source_has_measured_embed(source) {
                out.push(source);
            }
        }
        // Deterministic ordering by key.
        out.sort_by(|a, b| self.key_of(a).cmp(&self.key_of(b)));
        out
    }
}

fn source_has_measured_embed(source: &ComputeSource) -> bool {
    for (key, cap) in source.capabilities.iter() {
        let prefix = key.split(':').next().unwrap_or("");
        let is_embed = prefix == "embed" || prefix == "embeddings";
        if !is_embed {
            continue;
        }
        if cap.measured.is_some() && cap.status == EpistemicStatus::PROVEN {
            return true;
        }
    }
    false
}

fn sidecar_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".sha256");
    PathBuf::from(s)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    // Local hex encoding (no `hex` crate dependency — same output).
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

// ---------------------------------------------------------------------------
// Organelle impl
// ---------------------------------------------------------------------------

/// RegistryReader: reads registry.json (seal-verified) and emits a summary
/// receipt as JSON text. Input is the registry path (Text); output is a
/// RegistryReader-typed JSON receipt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegistryReader;

impl Organelle for RegistryReader {
    fn name(&self) -> &str {
        "registry-reader"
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
        vec![TypeRef::new(Layer::Global, "RegistryReader")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let path_str = inputs
            .first()
            .and_then(|v| v.data.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string path".into()))?;
        let path = Path::new(path_str);

        let registry = Registry::load_and_verify(path)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("registry load failed: {e}")))?;

        let mut keys: Vec<String> = registry.sources.keys().cloned().collect();
        keys.sort();

        let feasible: Vec<String> = registry
            .feasible_embed_sources()
            .iter()
            .map(|s| registry.key_of(s))
            .collect();

        let receipt = serde_json::json!({
            "source_count": registry.sources.len(),
            "source_keys": keys,
            "feasible_embed_sources": feasible,
        });

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "RegistryReader"),
            receipt,
        )])
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn live_registry_path() -> Option<PathBuf> {
        let home = std::env::var("HOME").ok()?;
        let p = PathBuf::from(home).join("workspace/compute/registry.json");
        if p.exists() {
            Some(p)
        } else {
            None
        }
    }

    fn write_fixture(dir: &Path, name: &str, body: &str, seal: bool) -> PathBuf {
        let path = dir.join(name);
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(body.as_bytes()).unwrap();
        if seal {
            let hash = sha256_hex(body.as_bytes());
            let sidecar = sidecar_path(&path);
            let mut sf = std::fs::File::create(&sidecar).unwrap();
            writeln!(sf, "{}  {}", hash, name).unwrap();
        }
        path
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "registry_reader_test_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        base
    }

    // (a) Real registry seal verifies.
    #[test]
    fn live_registry_seal_verifies() {
        let Some(path) = live_registry_path() else {
            eprintln!("skipping: live registry not present");
            return;
        };
        let reg = Registry::load_and_verify(&path).expect("live registry seal must verify");
        assert!(
            !reg.sources.is_empty(),
            "live registry must parse to non-empty sources (flat-map shape)"
        );
    }

    // (b) Tampered copy -> SealMismatch.
    #[test]
    fn tampered_copy_fails_seal() {
        let dir = tmpdir("tamper");
        let body = r#"{"a/b@1":{"identity":{"source_id":"b","provider_id":"a","adapter_id":"x","version":"1"},"capabilities":{},"cost_dims":{},"authority":{},"reliability":{},"registered_at":""}}"#;
        let path = write_fixture(&dir, "registry.json", body, true);
        // Tamper one byte.
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[0] = b'[';
        std::fs::write(&path, &bytes).unwrap();
        match Registry::load_and_verify(&path) {
            Err(RegistryError::SealMismatch { .. }) => {}
            other => panic!("expected SealMismatch, got {:?}", other),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    // (c) Corrupt JSON -> fail loud.
    #[test]
    fn corrupt_json_fails_loud() {
        let dir = tmpdir("corrupt");
        let body = "{not valid json";
        let path = write_fixture(&dir, "registry.json", body, true);
        match Registry::load_and_verify(&path) {
            Err(RegistryError::Json(_)) => {}
            other => panic!("expected Json error, got {:?}", other),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    // (d) Missing file -> empty registry.
    #[test]
    fn missing_file_is_empty() {
        let dir = tmpdir("missing");
        let path = dir.join("registry.json");
        let reg = Registry::load_and_verify(&path).unwrap();
        assert!(reg.sources.is_empty());
        assert!(reg.feasible_embed_sources().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // (e) Four Oct-8 sources parse with correct keys (subset check).
    #[test]
    fn oct8_sources_present_in_live() {
        let Some(path) = live_registry_path() else {
            eprintln!("skipping: live registry not present");
            return;
        };
        let reg = Registry::load_and_verify(&path).unwrap();
        let expected = [
            "nvidia/nvidia-nim-hosted@hosted-2026-10-07",
            "local/lucidota-agent@muse-spark-2026-10-07",
            "local/local-subprocess@3.12.3",
            "local/litebox-linux-userland@litebox main@9e8155f",
        ];
        for k in expected {
            assert!(
                reg.sources.contains_key(k),
                "expected Oct-8 source key present: {k}"
            );
        }
    }

    // (f) Synthetic Oct-8 fixture: feasible EMPTY. Live: feasible NON-empty
    // and contains the CF proxy source.
    #[test]
    fn feasible_embed_semantics() {
        // Synthetic fixture with the four Oct-8 sources, no embed capability.
        let fixture = r#"{
  "nvidia/nvidia-nim-hosted@hosted-2026-10-07": {
    "identity": {"source_id":"nvidia-nim-hosted","provider_id":"nvidia","adapter_id":"nim","version":"hosted-2026-10-07"},
    "capabilities": {"chat_completion:llama": {"status":"PROVEN","measured":{"ok":true}}},
    "cost_dims": {}, "authority": {}, "reliability": {}, "registered_at": ""
  },
  "local/lucidota-agent@muse-spark-2026-10-07": {
    "identity": {"source_id":"lucidota-agent","provider_id":"local","adapter_id":"agent","version":"muse-spark-2026-10-07"},
    "capabilities": {"chat_completion:local": {"status":"PROVEN","measured":{"ok":true}}},
    "cost_dims": {}, "authority": {}, "reliability": {}, "registered_at": ""
  },
  "local/local-subprocess@3.12.3": {
    "identity": {"source_id":"local-subprocess","provider_id":"local","adapter_id":"subprocess","version":"3.12.3"},
    "capabilities": {"chat_completion:subprocess": {"status":"PROVEN","measured":{"ok":true}}},
    "cost_dims": {}, "authority": {}, "reliability": {}, "registered_at": ""
  },
  "local/litebox-linux-userland@litebox main@9e8155f": {
    "identity": {"source_id":"litebox-linux-userland","provider_id":"local","adapter_id":"litebox","version":"litebox main@9e8155f"},
    "capabilities": {"chat_completion:litebox": {"status":"PROVEN","measured":{"ok":true}}},
    "cost_dims": {}, "authority": {}, "reliability": {}, "registered_at": ""
  }
}"#;
        let dir = tmpdir("feasible_oct8");
        let path = write_fixture(&dir, "registry.json", fixture, true);
        let reg = Registry::load_and_verify(&path).unwrap();
        assert_eq!(reg.sources.len(), 4);
        assert!(
            reg.feasible_embed_sources().is_empty(),
            "Oct-8 fixture has no embed capability"
        );
        let _ = std::fs::remove_dir_all(&dir);

        // Live registry: feasible NON-empty and contains CF proxy.
        let Some(live) = live_registry_path() else {
            eprintln!("skipping live feasible check: registry not present");
            return;
        };
        let reg = Registry::load_and_verify(&live).unwrap();
        let feasible = reg.feasible_embed_sources();
        assert!(
            !feasible.is_empty(),
            "live registry must have feasible embed sources"
        );
        let cf_key = "cloudflare/workers-ai-proxy@free-2026-11-18";
        let has_cf = feasible.iter().any(|s| reg.key_of(s) == cf_key);
        assert!(has_cf, "live feasible must contain {cf_key}");
    }

    // (g) Measured embed -> feasible; declared-only -> not feasible.
    #[test]
    fn measured_vs_declared_embed() {
        let fixture = r#"{
  "p/measured@1": {
    "identity": {"source_id":"measured","provider_id":"p","adapter_id":"a","version":"1"},
    "capabilities": {"embeddings:model-x": {"status":"PROVEN","measured":{"dim":768}}},
    "cost_dims": {}, "authority": {}, "reliability": {}, "registered_at": ""
  },
  "p/declared@1": {
    "identity": {"source_id":"declared","provider_id":"p","adapter_id":"a","version":"1"},
    "capabilities": {"embeddings:model-y": {"status":"PROVEN","declared":{"dim":768}}},
    "cost_dims": {}, "authority": {}, "reliability": {}, "registered_at": ""
  }
}"#;
        let dir = tmpdir("measured_vs_declared");
        let path = write_fixture(&dir, "registry.json", fixture, true);
        let reg = Registry::load_and_verify(&path).unwrap();
        let feasible = reg.feasible_embed_sources();
        assert_eq!(feasible.len(), 1);
        assert_eq!(reg.key_of(feasible[0]), "p/measured@1");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Organelle smoke + receipt.
    #[test]
    fn membrane_smoke() {
        let o = RegistryReader;
        assert_eq!(o.name(), "registry-reader");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn execute_emits_receipt() {
        let Some(path) = live_registry_path() else {
            eprintln!("skipping: live registry not present");
            return;
        };
        let o = RegistryReader;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(path.to_string_lossy()),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "RegistryReader");
        let count = out[0].data.get("source_count").and_then(|v| v.as_u64()).unwrap();
        assert!(count > 0);
        let feasible = out[0]
            .data
            .get("feasible_embed_sources")
            .and_then(|v| v.as_array())
            .unwrap();
        assert!(!feasible.is_empty());
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_registry_errors() -> Vec<RegistryError> {
        let json_err = serde_json::from_str::<serde_json::Value>("{bad").unwrap_err();
        vec![
            RegistryError::Io(std::io::Error::new(std::io::ErrorKind::NotFound, "missing")),
            RegistryError::Json(json_err),
            RegistryError::SealMismatch {
                expected: "aaa".to_string(),
                computed: "bbb".to_string(),
            },
            RegistryError::SealMissing("/x/registry.json.sha256".to_string()),
        ]
    }

    #[test]
    fn registry_error_suggestion_present() {
        for e in all_registry_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn registry_error_display_has_fix() {
        for e in all_registry_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
