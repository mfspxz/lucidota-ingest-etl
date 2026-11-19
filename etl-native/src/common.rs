//! Shared helpers for the Phase C native rebuilds: manifest construction
//! (validated via `organelle_manifest::validate_manifest_json` at
//! construction time — an invalid manifest fails fast, never registers),
//! SHA-256 helpers (D1: SHA-256 is canonical for the ETL), and input
//! accessors that fail closed with a named reason.

use organelle_host::OrganelleError;
use organelle_manifest::{
    Authority, Contract, MutationClass, OrganelleManifest, ReceiptPolicy, Transport, Valence,
    MANIFEST_SCHEMA_VERSION, RECEIPT_ALGORITHM,
};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

/// Capability gating every write op in this crate. Same value as
/// `organelle_core_adapter::CAP_ETL_WRITE`; the flow context holds it, the read
/// context does not.
pub const CAP_ETL_WRITE: &str = "etl.write";

/// One op's manifest contract, as declared by a native organelle.
#[derive(Debug, Clone)]
pub struct OpSpec {
    pub op: &'static str,
    pub description: &'static str,
    pub mutation_class: MutationClass,
    /// Required capability for this op. Must be `Some` for any
    /// non-ReadOnly op (fail-closed; the validator enforces it).
    pub required_capability: Option<&'static str>,
}

pub fn read_op(op: &'static str, description: &'static str) -> OpSpec {
    OpSpec {
        op,
        description,
        mutation_class: MutationClass::ReadOnly,
        required_capability: None,
    }
}

pub fn write_op(op: &'static str, description: &'static str) -> OpSpec {
    OpSpec {
        op,
        description,
        mutation_class: MutationClass::Write,
        required_capability: Some(CAP_ETL_WRITE),
    }
}

/// Build a manifest and validate it through `validate_manifest_json`.
/// On a validation failure the manifest is returned UNVALIDATED with a
/// diagnostic on stderr — it must never panic (C9: `manifest()` is
/// infallible by the `Organelle` trait, so there is no error channel
/// here). Fail-closed is preserved at the real gate: `Host::register`
/// re-validates every manifest from JSON and rejects an invalid one
/// with a typed `Vec<ManifestError>`, so a malformed manifest can never
/// serve traffic. The per-organelle `manifest_validates` tests still
/// catch a bad manifest at test time (they assert validity themselves).
pub fn build_manifest(
    name: &str,
    codon: &str,
    description: &str,
    ops: &[OpSpec],
    granted_capabilities: Vec<String>,
) -> OrganelleManifest {
    // Organelle-level authority is the most permissive op's class only
    // when ALL ops share it; otherwise ReadOnly at the organelle level
    // and each mutating op carries its own contract override. (The
    // host's `authority_for` resolves per-op, contract first, so a
    // ReadOnly op on a mixed organelle stays callable without a
    // capability while Write ops stay gated.)
    let all_write = ops.iter().all(|o| o.mutation_class == MutationClass::Write);
    let (level_mc, level_cap) = if all_write {
        (MutationClass::Write, Some(CAP_ETL_WRITE.to_string()))
    } else {
        (MutationClass::ReadOnly, None)
    };
    let contracts: Vec<Contract> = ops
        .iter()
        .map(|o| Contract {
            op: o.op.to_string(),
            description: o.description.to_string(),
            // All native ops take a JSON object; detailed field
            // validation happens inside `handle` (fail-closed, named
            // reasons) rather than in the schema.
            input_schema: serde_json::json!({"type": "object"}),
            mutation_class: Some(o.mutation_class),
            required_capability: o.required_capability.map(|c| c.to_string()),
        })
        .collect();
    let manifest = OrganelleManifest {
        schema_version: MANIFEST_SCHEMA_VERSION.to_string(),
        name: name.to_string(),
        codon: codon.to_string(),
        version: "0.1.0".to_string(),
        description: description.to_string(),
        contracts,
        authority: Authority {
            mutation_class: level_mc,
            declared_valence: Valence::Candidate,
            required_capability: level_cap,
            granted_capabilities,
        },
        transports: vec![Transport::Native],
        receipt_policy: ReceiptPolicy {
            content_addressed: true,
            algorithm: RECEIPT_ALGORITHM.to_string(),
            chain: true,
        },
    };
    match serde_json::to_value(&manifest) {
        Ok(json) => match organelle_manifest::validate_manifest_json(&json) {
            Ok(m) => m,
            Err(errs) => {
                eprintln!(
                    "invalid manifest for {name} ({codon}): {}; returning unvalidated — Host::register will reject it",
                    errs.iter()
                        .map(|e| format!("{}: {}", e.field, e.message))
                        .collect::<Vec<_>>()
                        .join("; ")
                );
                manifest
            }
        },
        Err(e) => {
            eprintln!(
                "manifest for {name} ({codon}) is not serializable: {e}; returning unvalidated — Host::register will reject it"
            );
            manifest
        }
    }
}

/// SHA-256 hex of bytes (D1).
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// SHA-256 hex of a JSON value's serialization.
pub fn sha256_json(v: &Value) -> String {
    sha256_hex(serde_json::to_string(v).unwrap_or_default().as_bytes())
}

pub fn failed(msg: impl Into<String>) -> OrganelleError {
    OrganelleError::failed(msg.into())
}

pub fn denied(msg: impl Into<String>) -> OrganelleError {
    OrganelleError::denied(msg.into())
}

/// The input must be a JSON object; return its map.
pub fn as_object<'a>(input: &'a Value, what: &str) -> Result<&'a Map<String, Value>, OrganelleError> {
    input.as_object().ok_or_else(|| {
        failed(format!("{what}: expected a JSON object, got {}", short_json(input)))
    })
}

pub fn req_str<'a>(obj: &'a Map<String, Value>, key: &str, what: &str) -> Result<&'a str, OrganelleError> {
    obj.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| failed(format!("{what}: missing or non-string field {key:?}")))
}

pub fn opt_str<'a>(obj: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    obj.get(key).and_then(|v| v.as_str())
}

pub fn req_arr<'a>(obj: &'a Map<String, Value>, key: &str, what: &str) -> Result<&'a Vec<Value>, OrganelleError> {
    obj.get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| failed(format!("{what}: missing or non-array field {key:?}")))
}

pub fn req_i64(obj: &Map<String, Value>, key: &str, what: &str) -> Result<i64, OrganelleError> {
    obj.get(key)
        .and_then(|v| v.as_i64())
        .ok_or_else(|| failed(format!("{what}: missing or non-integer field {key:?}")))
}

pub fn opt_i64(obj: &Map<String, Value>, key: &str) -> Option<i64> {
    obj.get(key).and_then(|v| v.as_i64())
}

pub fn opt_usize(obj: &Map<String, Value>, key: &str) -> Option<usize> {
    obj.get(key).and_then(|v| v.as_u64()).map(|n| n as usize)
}

fn short_json(v: &Value) -> String {
    let s = serde_json::to_string(v).unwrap_or_default();
    if s.len() > 120 {
        format!("{}…", &s[..120])
    } else {
        s
    }
}

/// A file name (no separators, no `.`/`..`, no NUL) for a store entry.
/// Rejects path traversal at the organelle boundary, before the host
/// is even asked to approve a path.
pub fn check_file_name(name: &str, what: &str) -> Result<(), OrganelleError> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return Err(failed(format!(
            "{what}: {name:?} is not a plain file name"
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use organelle_core_adapter::{build_host, flow_context, read_context};
    use organelle_host::{CallContext, Host};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    static CTR: AtomicU64 = AtomicU64::new(0);

    /// A fresh run dir + real ETL host for one test. The dir is unique
    /// per call (pid + counter) so tests run in parallel safely.
    pub(crate) fn test_host(tag: &str) -> (Arc<Host>, PathBuf) {
        let n = CTR.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir()
            .join(format!("etl_native_{}_{}_{}", tag, std::process::id(), n));
        let _ = std::fs::remove_dir_all(&dir);
        let host = build_host(&dir).expect("build_host");
        (host, dir)
    }

    pub(crate) fn flow_ctx() -> CallContext {
        flow_context()
    }

    pub(crate) fn read_ctx() -> CallContext {
        read_context()
    }

    pub(crate) fn cleanup(dir: &PathBuf) {
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Assert a manifest validates through `validate_manifest_json`.
    pub(crate) fn assert_manifest_valid(m: &OrganelleManifest) {
        let json = serde_json::to_value(m).expect("manifest serializes");
        match organelle_manifest::validate_manifest_json(&json) {
            Ok(_) => {}
            Err(errs) => panic!(
                "manifest {} invalid: {}",
                m.name,
                errs.iter()
                    .map(|e| format!("{}: {}", e.field, e.message))
                    .collect::<Vec<_>>()
                    .join("; ")
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_manifest_with_invalid_codon_returns_without_panicking() {
        // C9: build_manifest never panics; an invalid manifest is
        // returned unvalidated (stderr diagnostic) and Host::register
        // rejects it with a typed error.
        let m = build_manifest(
            "test-manifest",
            "toolong", // codon must be exactly 2 chars [a-z0-9]
            "a test manifest",
            &[read_op("op", "an op")],
            vec![],
        );
        assert_eq!(m.codon, "toolong");
        let json = serde_json::to_value(&m).unwrap();
        let errs = organelle_manifest::validate_manifest_json(&json).unwrap_err();
        assert!(errs.iter().any(|e| e.field == "codon"), "{errs:?}");
    }

    #[test]
    fn build_manifest_with_valid_inputs_still_validates() {
        let m = build_manifest(
            "test-manifest",
            "tm",
            "a test manifest",
            &[read_op("op", "an op")],
            vec![],
        );
        let json = serde_json::to_value(&m).unwrap();
        assert!(organelle_manifest::validate_manifest_json(&json).is_ok());
    }
}
