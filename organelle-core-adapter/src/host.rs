//! The configured organelle-host `Host` for the ETL pipeline.
//!
//! Folded in from the `etl-host` crate (chimney-10x lane A3): that
//! crate held exactly this configuration (38 prod lines) used by all
//! ten stage crates, so it lives here now, next to the adapter whose
//! units run on it. Re-exported at the crate root.
//!
//! Thin configuration over the concrete `organelle_host::Host` (which
//! already exists — this module does NOT build a HostRef from scratch):
//!
//! * write roots: the run directory only (fail-closed; the host refuses
//!   writes outside it, and refuses to set a root that does not exist);
//! * egress allowlist: the NVIDIA embedding API hosts only (default-deny
//!   otherwise — the host denies everything not listed);
//! * organelle registry: the reused native organelles the pipeline
//!   composes (ref-file-cas `fc`, krx-extract `kx`, krx-normalize `kn`,
//!   krx-etl `ke`);
//! * capability constants for the ETL flow's `CallContext`.
//!
//! Deliberately NOT registered: `ks` (krx-scrape, the 144-source scraper
//! fleet registry) and `kd` (krx-schedule, polite dispatch scheduling) —
//! both are Krampus-scraping-specific and have no role in the ETL
//! pipeline. If a future stage needs them, register them there with a
//! recorded reason; do not register speculatively.

use organelle_host::{CallContext, EgressPolicy, Host};
use std::path::Path;
use std::sync::Arc;

/// Capability gating ETL stage writes (CAS landing, dedup store, staging
/// DB). Held by the flow context; write-adapted units deny without it.
pub const CAP_ETL_WRITE: &str = "etl.write";
/// Capability gating ref-file-cas `put` (text CAS landing).
pub const CAP_CAS_WRITE: &str = "cas.write";
/// Capability gating krx-etl `dedup_check` (seen-set mutation).
pub const CAP_KE_WRITE: &str = "ke.write";

/// Hosts the pipeline may call. nv-embed targets the NVIDIA Integrate
/// API; nothing else needs egress from the pipeline.
pub const EGRESS_HOSTS: &[&str] = &["integrate.api.nvidia.com"];

/// Build the ETL host for one run directory.
///
/// Creates the run dir (the host refuses a write root that does not
/// canonicalize), sets it as the SOLE write root, and applies the
/// egress allowlist. Organelles are registered separately by
/// `register_etl_organelles` (the CAS dir is a per-run path).
pub fn build_host(run_dir: &Path) -> Result<Arc<Host>, String> {
    std::fs::create_dir_all(run_dir)
        .map_err(|e| format!("run dir {}: {e}", run_dir.display()))?;
    let host = Host::new();
    host.set_write_roots(vec![run_dir.to_path_buf()])
        .map_err(|e| format!("write roots: {e}"))?;
    let policy = EgressPolicy::allowlist(EGRESS_HOSTS)
        .map_err(|e| format!("egress allowlist: {e}"))?;
    host.set_egress_policy(policy);
    Ok(host)
}

/// Register the reused native organelles on the host.
///
/// * `fc` ref-file-cas, rooted at `cas_dir` (must sit under a write root
///   — the host enforces this on every `put`);
/// * `kx` krx-extract (feed/JSON/HTML parsing, for parse/extract stages);
/// * `kn` krx-normalize (item identity verification);
/// * `ke` krx-etl (dedup filter + sealed run manifests).
///
/// Returns the registered codons, in registration order.
pub fn register_etl_organelles(host: &Arc<Host>, cas_dir: &str) -> Result<Vec<String>, String> {
    host.register(ref_file_cas::organelle_with_dir(cas_dir.to_string()))
        .map_err(|e| format!("fc registration failed: {e:?}"))?;
    host.register(Arc::new(krx_organelles::KrxExtract))
        .map_err(|e| format!("kx registration failed: {e:?}"))?;
    host.register(Arc::new(krx_organelles::KrxNormalize))
        .map_err(|e| format!("kn registration failed: {e:?}"))?;
    host.register(Arc::new(krx_organelles::KrxEtl::new()))
        .map_err(|e| format!("ke registration failed: {e:?}"))?;
    Ok(vec![
        "fc".to_string(),
        "kx".to_string(),
        "kn".to_string(),
        "ke".to_string(),
    ])
}

/// The pipeline flow's call context: holds every ETL capability.
pub fn flow_context() -> CallContext {
    CallContext::new(
        "etl-flow",
        vec![
            CAP_ETL_WRITE.to_string(),
            CAP_CAS_WRITE.to_string(),
            CAP_KE_WRITE.to_string(),
        ],
    )
}

/// A read-only call context: holds no capability. Write ops must deny
/// under it (tested in etl-custody).
pub fn read_context() -> CallContext {
    CallContext::new("etl-flow-read", vec![])
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_host::HostRef;
    use std::path::PathBuf;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("etl_host_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn build_host_creates_run_dir_and_roots_writes() {
        let base = unique_temp_dir("roots");
        let run_dir = base.join("run");
        let host = build_host(&run_dir).expect("build host");
        assert!(run_dir.is_dir(), "run dir created");
        // Inside the root: approved.
        let inside = host
            .approve_write_path(run_dir.join("cas").to_str().unwrap())
            .expect("inside root approved");
        assert!(inside.starts_with(&run_dir));
        // Outside the root: denied.
        assert!(
            host.approve_write_path("/etc/passwd").is_err(),
            "outside root denied"
        );
        assert!(
            host.approve_write_path(base.join("elsewhere").to_str().unwrap())
                .is_err(),
            "sibling dir denied"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn egress_allows_nvidia_only() {
        let run_dir = unique_temp_dir("egress");
        let host = build_host(&run_dir).expect("build host");
        assert!(host
            .approve_egress("https://integrate.api.nvidia.com/v1/embeddings")
            .is_ok());
        assert!(host.approve_egress("https://evil.example.com/x").is_err());
        assert!(host.approve_egress("https://api.openai.com/v1/x").is_err());
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn registry_has_etl_codons_only() {
        let run_dir = unique_temp_dir("registry");
        let cas_dir = run_dir.join("cas");
        let host = build_host(&run_dir).expect("build host");
        let codons = register_etl_organelles(&host, cas_dir.to_str().unwrap())
            .expect("register");
        assert_eq!(codons, vec!["fc", "kx", "kn", "ke"]);
        let manifests = host.list_manifests();
        for c in ["fc", "kx", "kn", "ke"] {
            assert!(
                manifests.iter().any(|m| m.codon == c),
                "codon {c} registered"
            );
        }
        for c in ["ks", "kd"] {
            assert!(
                !manifests.iter().any(|m| m.codon == c),
                "codon {c} must NOT be registered (scraping-only)"
            );
        }
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn flow_context_holds_all_caps_read_context_none() {
        let flow = flow_context();
        assert!(flow.has(CAP_ETL_WRITE));
        assert!(flow.has(CAP_CAS_WRITE));
        assert!(flow.has(CAP_KE_WRITE));
        let read = read_context();
        assert!(!read.has(CAP_ETL_WRITE));
        assert!(!read.has(CAP_CAS_WRITE));
        assert!(!read.has(CAP_KE_WRITE));
    }

    #[test]
    fn fc_put_get_roundtrip_through_built_host() {
        let run_dir = unique_temp_dir("fc");
        let cas_dir = run_dir.join("cas");
        let host = build_host(&run_dir).expect("build host");
        register_etl_organelles(&host, cas_dir.to_str().unwrap()).expect("register");
        let ctx = flow_context();
        let out = host
            .call(&ctx, "fc", "put", serde_json::json!({"content": "hello custody"}))
            .expect("fc put")
            .output;
        let id = out["id"].as_str().expect("id");
        assert_eq!(id.len(), 64, "content id is sha256 hex");
        assert_eq!(out["bytes"], 13);
        let got = host
            .call(&ctx, "fc", "get", serde_json::json!({"id": id}))
            .expect("fc get")
            .output;
        assert_eq!(got["found"], true);
        assert_eq!(got["content"], "hello custody");
        // The host's receipt chain verifies across the calls.
        assert!(host.verify_chain().is_ok());
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn fc_put_denied_without_cas_capability() {
        let run_dir = unique_temp_dir("fcdeny");
        let cas_dir = run_dir.join("cas");
        let host = build_host(&run_dir).expect("build host");
        register_etl_organelles(&host, cas_dir.to_str().unwrap()).expect("register");
        let denied = host.call(
            &read_context(),
            "fc",
            "put",
            serde_json::json!({"content": "nope"}),
        );
        assert!(denied.is_err(), "put without cas.write must deny");
        let _ = std::fs::remove_dir_all(&run_dir);
    }
}
