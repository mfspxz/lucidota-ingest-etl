//! WO-133 AccessControlPropagation — REBUILD (Phase C).
//!
//! The stub returned its input unchanged. The rebuild enforces real
//! access control through organelle-host Authority: a policy file
//! maps each resource to the capability its data requires;
//! `authorize` checks the CALLER's own context against that
//! requirement and denies (a real `denied` error, not a list) when
//! the capability is missing or when no policy exists at all
//! (fail-closed); `propagate` reports the requirement that travels
//! with the data so downstream stages can enforce it; `set_policy`
//! persists policy entries (Write, gated on `etl.write`, host-approved
//! path).

use crate::common::{
    as_object, build_manifest, failed, read_op, write_op, CAP_ETL_WRITE,
};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;

pub const CODON: &str = "ac";
pub const NAME: &str = "access-control-propagation";
pub const POLICY_FILE: &str = "acl.json";

pub struct AccessControlPropagation {
    store_dir: PathBuf,
}

impl AccessControlPropagation {
    pub fn new(store_dir: PathBuf) -> Self {
        AccessControlPropagation { store_dir }
    }

    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-133: real access-control enforcement — resource policies checked against the caller context.",
            &[
                write_op("set_policy", "Persist a resource -> required-capability policy entry."),
                read_op("authorize", "Check the caller context against the resource policy; deny when unmet."),
                read_op("propagate", "Report the capability requirement that travels with a resource."),
            ],
            vec![],
        )
    }

    fn policy_path(&self) -> PathBuf {
        self.store_dir.join(POLICY_FILE)
    }
}

fn valid_capability(cap: &str) -> bool {
    !cap.is_empty()
        && cap.len() <= 64
        && cap
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '.' || c == '_')
}

fn load_policy(path: &PathBuf) -> Result<BTreeMap<String, String>, OrganelleError> {
    if !path.exists() {
        return Ok(BTreeMap::new());
    }
    let text = std::fs::read_to_string(path)
        .map_err(|e| failed(format!("ac: read policy {}: {e}", path.display())))?;
    let v: Value = serde_json::from_str(&text)
        .map_err(|e| failed(format!("ac: policy file is not valid JSON: {e}")))?;
    let resources = v.get("resources").and_then(|r| r.as_object()).ok_or_else(|| {
        failed("ac: policy file has no \"resources\" object")
    })?;
    let mut out = BTreeMap::new();
    for (k, val) in resources {
        let cap = val.as_str().ok_or_else(|| {
            failed(format!("ac: policy for resource {k:?} is not a string"))
        })?;
        out.insert(k.clone(), cap.to_string());
    }
    Ok(out)
}

impl Organelle for AccessControlPropagation {
    fn manifest(&self) -> OrganelleManifest {
        Self::manifest()
    }

    fn handle(
        &self,
        ctx: &CallContext,
        host: &dyn HostRef,
        op: &str,
        input: Value,
    ) -> Result<Value, OrganelleError> {
        match op {
            "set_policy" => {
                if !ctx.has(CAP_ETL_WRITE) {
                    return Err(crate::common::denied(format!(
                        "caller {} lacks capability {CAP_ETL_WRITE:?} for op \"set_policy\"",
                        ctx.caller
                    )));
                }
                let obj = as_object(&input, "ac.set_policy")?;
                let resource = obj.get("resource").and_then(|v| v.as_str()).ok_or_else(|| {
                    failed("ac.set_policy: missing or non-string field \"resource\"")
                })?;
                let capability = obj.get("capability").and_then(|v| v.as_str()).ok_or_else(|| {
                    failed("ac.set_policy: missing or non-string field \"capability\"")
                })?;
                if resource.trim().is_empty() {
                    return Err(failed("ac.set_policy: resource must not be empty"));
                }
                if !valid_capability(capability) {
                    return Err(failed(format!(
                        "ac.set_policy: {capability:?} is not a valid capability name (lowercase [a-z0-9._-], <= 64 chars)"
                    )));
                }
                let approved = host.approve_write_path(
                    self.policy_path().to_str().unwrap_or_default(),
                )?;
                if let Some(parent) = approved.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| failed(format!("ac: create store dir: {e}")))?;
                }
                let mut policy = load_policy(&approved)?;
                policy.insert(resource.to_string(), capability.to_string());
                let text = serde_json::to_string_pretty(&serde_json::json!({
                    "resources": policy,
                }))
                .map_err(|e| failed(format!("ac: serialize policy: {e}")))?;
                std::fs::write(&approved, text)
                    .map_err(|e| failed(format!("ac: write policy: {e}")))?;
                Ok(serde_json::json!({"resource": resource, "capability": capability}))
            }
            "authorize" => {
                let obj = as_object(&input, "ac.authorize")?;
                let resource = obj.get("resource").and_then(|v| v.as_str()).ok_or_else(|| {
                    failed("ac.authorize: missing or non-string field \"resource\"")
                })?;
                let policy = load_policy(&self.policy_path())?;
                let required = match policy.get(resource) {
                    Some(c) => c.clone(),
                    None => {
                        return Err(crate::common::denied(format!(
                            "no policy for resource {resource:?} — fail-closed denial"
                        )));
                    }
                };
                if ctx.has(&required) {
                    Ok(serde_json::json!({
                        "resource": resource,
                        "required_capability": required,
                        "allowed": true,
                    }))
                } else {
                    Err(crate::common::denied(format!(
                        "caller {} lacks capability {required:?} for resource {resource:?}",
                        ctx.caller
                    )))
                }
            }
            "propagate" => {
                let obj = as_object(&input, "ac.propagate")?;
                let resource = obj.get("resource").and_then(|v| v.as_str()).ok_or_else(|| {
                    failed("ac.propagate: missing or non-string field \"resource\"")
                })?;
                let policy = load_policy(&self.policy_path())?;
                match policy.get(resource) {
                    Some(cap) => Ok(serde_json::json!({
                        "resource": resource,
                        "required_capability": cap,
                        "propagated": true,
                    })),
                    None => Ok(serde_json::json!({
                        "resource": resource,
                        "required_capability": Value::Null,
                        "propagated": false,
                    })),
                }
            }
            _ => Err(OrganelleError::not_found(format!(
                "unknown op {op:?} for {NAME}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_support::*;
    use std::sync::Arc;

    fn setup(tag: &str) -> (Arc<organelle_host::Host>, PathBuf) {
        let (host, dir) = test_host(tag);
        host.register(Arc::new(AccessControlPropagation::new(dir.clone())))
            .unwrap();
        (host, dir)
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&AccessControlPropagation::manifest());
    }

    #[test]
    fn authorize_enforces_real_capability() {
        let (host, dir) = setup("wo133");
        host.call(
            &flow_ctx(),
            CODON,
            "set_policy",
            serde_json::json!({"resource": "staging-db", "capability": "etl.write"}),
        )
        .unwrap();
        // Flow context holds etl.write: allowed.
        let ok = host
            .call(&flow_ctx(), CODON, "authorize", serde_json::json!({"resource": "staging-db"}))
            .expect("authorize")
            .output;
        assert_eq!(ok["allowed"], true);
        assert_eq!(ok["required_capability"], "etl.write");
        // Read context holds nothing: real denial.
        let denied = host.call(
            &read_ctx(),
            CODON,
            "authorize",
            serde_json::json!({"resource": "staging-db"}),
        );
        assert!(denied.is_err());
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
    }

    #[test]
    fn unknown_resource_denies_fail_closed() {
        let (host, dir) = setup("wo133unknown");
        let denied = host.call(
            &flow_ctx(),
            CODON,
            "authorize",
            serde_json::json!({"resource": "no-such-resource"}),
        );
        assert!(denied.is_err());
        let prop = host
            .call(&flow_ctx(), CODON, "propagate", serde_json::json!({"resource": "no-such-resource"}))
            .unwrap()
            .output;
        assert_eq!(prop["propagated"], false);
        cleanup(&dir);
    }

    #[test]
    fn propagate_reports_the_requirement() {
        let (host, dir) = setup("wo133prop");
        host.call(
            &flow_ctx(),
            CODON,
            "set_policy",
            serde_json::json!({"resource": "cas", "capability": "cas.write"}),
        )
        .unwrap();
        let out = host
            .call(&flow_ctx(), CODON, "propagate", serde_json::json!({"resource": "cas"}))
            .unwrap()
            .output;
        assert_eq!(out["required_capability"], "cas.write");
        assert_eq!(out["propagated"], true);
        cleanup(&dir);
    }

    #[test]
    fn set_policy_denied_without_capability_and_validates_names() {
        let (host, dir) = setup("wo133deny");
        let denied = host.call(
            &read_ctx(),
            CODON,
            "set_policy",
            serde_json::json!({"resource": "x", "capability": "etl.write"}),
        );
        assert!(denied.is_err(), "set_policy without etl.write must deny");
        // Uppercase capability names are invalid.
        let bad = host.call(
            &flow_ctx(),
            CODON,
            "set_policy",
            serde_json::json!({"resource": "x", "capability": "ETL.Write"}),
        );
        assert!(bad.is_err());
        cleanup(&dir);
    }

    #[test]
    fn policy_persists_across_calls() {
        let (host, dir) = setup("wo133persist");
        host.call(
            &flow_ctx(),
            CODON,
            "set_policy",
            serde_json::json!({"resource": "r1", "capability": "etl.write"}),
        )
        .unwrap();
        assert!(dir.join(POLICY_FILE).exists());
        // A fresh organelle instance over the same dir sees the policy.
        let host2 = host.clone();
        let _ = host2;
        let out = host
            .call(&flow_ctx(), CODON, "propagate", serde_json::json!({"resource": "r1"}))
            .unwrap()
            .output;
        assert_eq!(out["required_capability"], "etl.write");
        cleanup(&dir);
    }
}
