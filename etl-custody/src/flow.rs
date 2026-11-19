//! The custody flow: discovery → landing → verification → dedup →
//! idempotency → batch, per source, with a sealed run receipt.
//!
//! Accounting identity (stage level): `discovered = processed +
//! quarantined`. Every discovered source is either fully processed or
//! quarantined WITH a recorded reason. A hard error (CWD mismatch, CAS
//! hash disagreement, unit contract violation) aborts the RUN with an
//! Err — no partial run is ever returned as success.
//!
//! The `already_present` signal (G1.3 double-ingest acceptance) is a
//! pre-landing existence check on the content-addressed CAS path: if
//! the content is already in the CAS, this run adds no new bytes. For
//! text sources ref-file-cas `put` overwrites silently, so the
//! pre-check is the ONLY duplicate signal; for binary sources u2's
//! landing is no-overwrite and the pre-check agrees with it.

use crate::adapters::{adapted_phase3, call_unit, AdaptedPhase3};
use crate::mappers::{
    discovery_to_source_doc, merge_verification, parse_discovery, sha256_hex,
    source_doc_to_verification_payload, SourceRef, VerificationSummary,
};
use crate::receipt::{CustodyReceipt, StageReceipt};
use organelle_contracts::{Batch, SourceDoc};
use organelle_host::{CallContext, Host, OrganelleError};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;
use thiserror::Error;

/// Hard errors: abort the run. Per-source faults are quarantines, not
/// errors (see `QuarantineRecord`).
#[derive(Debug, Error)]
pub enum CustodyError {
    #[error("CWD mismatch: the pipeline must run with CWD = run dir {expected}, current CWD is {actual} Fix: cd to the run dir shown as expected, then re-run custody from there")]
    CwdMismatch { expected: String, actual: String },
    #[error("organelle error in {unit}: {detail} Fix: re-run custody; if the unit keeps failing, check the unit inputs under the run dir")]
    Organelle {
        unit: &'static str,
        /// Debug-formatted at construction: OrganelleError does not
        /// implement std::error::Error, so thiserror cannot hold it
        /// as a #[source].
        detail: String,
    },
    #[error("host call failed (fc.{op}): {detail} Fix: check the host call inputs in the run dir, then re-run custody")]
    HostCall { op: &'static str, detail: String },
    #[error("CAS id mismatch: ref-file-cas returned id {returned} for content whose sha256 is {expected} Fix: delete the corrupt CAS entry under <run_dir>/cas and re-run custody to re-land the content")]
    CasIdMismatch { expected: String, returned: String },
    #[error("u2 returned an unexpected landed path: {0} Fix: re-run custody; if u2 keeps returning an unexpected path, check source_root and the run dir")]
    UnexpectedLandedPath(String),
    #[error("malformed unit output ({unit}): {detail} Fix: re-run custody; if the unit keeps emitting malformed output, check the unit inputs under the run dir")]
    MalformedOutput { unit: &'static str, detail: String },
    #[error("io error: {0} Fix: check the file path exists and is readable, then re-run custody")]
    Io(String),
    #[error("json error: {0} Fix: fix the malformed JSON in the custody input file, then re-run custody")]
    Json(String),
}

impl CustodyError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            CustodyError::CwdMismatch { .. } => "cd to the run dir shown as expected, then re-run custody from there",
            CustodyError::Organelle { .. } => "re-run custody; if the unit keeps failing, check the unit inputs under the run dir",
            CustodyError::HostCall { .. } => "check the host call inputs in the run dir, then re-run custody",
            CustodyError::CasIdMismatch { .. } => "delete the corrupt CAS entry under <run_dir>/cas and re-run custody to re-land the content",
            CustodyError::UnexpectedLandedPath(_) => "re-run custody; if u2 keeps returning an unexpected path, check source_root and the run dir",
            CustodyError::MalformedOutput { .. } => "re-run custody; if the unit keeps emitting malformed output, check the unit inputs under the run dir",
            CustodyError::Io(_) => "check the file path exists and is readable, then re-run custody",
            CustodyError::Json(_) => "fix the malformed JSON in the custody input file, then re-run custody",
        })
    }
}

fn org_err(unit: &'static str, e: OrganelleError) -> CustodyError {
    CustodyError::Organelle { unit, detail: format!("{e:?}") }
}

/// Configuration for one custody run. All paths absolute; the run
/// timestamp is caller-supplied (deterministic replay — the flow never
/// reads the wall clock).
#[derive(Debug, Clone)]
pub struct CustodyConfig {
    /// Run directory. CWD MUST equal this (u2's `cas/` + u4's
    /// `dedup_store.db` are process-relative). Created by `organelle_core_adapter::build_host`.
    pub run_dir: PathBuf,
    /// u1 scan root (absolute).
    pub source_root: PathBuf,
    /// u1 extension filter. EMPTY MEANS ZERO SOURCES (u1's
    /// `has_included_ext` matches nothing against an empty list —
    /// verified by reading the walk). The caller must pass explicit
    /// extensions.
    pub include_extensions: Vec<String>,
    pub exclude_dirs: Vec<String>,
    pub max_depth: usize,
    /// Run timestamp (unix seconds), used as `discovered_at` and
    /// `sealed_at`.
    pub discovered_at: i64,
    pub run_id: String,
}

/// One fully processed source.
#[derive(Debug, Clone)]
pub struct CustodyOutcome {
    pub source_id: String,
    pub uri: String,
    pub batch: Batch,
    /// True iff the content was already in the CAS before this run
    /// (G1.3: second ingest of the same corpus marks everything).
    pub already_present: bool,
    pub verification: VerificationSummary,
    pub landed_path: String,
    /// The full contract doc after landing (landed_path = the CAS
    /// path). The pipeline driver passes this to the parse stage.
    pub doc: SourceDoc,
}

/// One quarantined source: discovered but not processed, with the
/// reason recorded. Quarantine is terminal for this run (D5).
#[derive(Debug, Clone)]
pub struct QuarantineRecord {
    pub uri: String,
    pub reason: String,
}

/// The result of one custody run.
#[derive(Debug)]
pub struct CustodyRun {
    pub outcomes: Vec<CustodyOutcome>,
    pub quarantined: Vec<QuarantineRecord>,
    pub receipt: CustodyReceipt,
    pub discovered: u64,
}

impl CustodyRun {
    /// Accounting identity: every discovered source is processed or
    /// quarantined.
    pub fn accounting_holds(&self) -> bool {
        self.discovered as usize == self.outcomes.len() + self.quarantined.len()
    }
}

/// The CAS root for a run: `<run_dir>/cas`. Text sources land flat
/// (`<root>/<content_hash>`, ref-file-cas layout); binary sources land
/// sharded (`<root>/<2hex>/<rest>`, u2 layout). The two layouts share
/// one root without collision (flat 64-hex names vs 2-hex subdirs).
pub fn cas_root(run_dir: &PathBuf) -> PathBuf {
    run_dir.join("cas")
}

fn text_cas_path(run_dir: &PathBuf, content_hash: &str) -> PathBuf {
    cas_root(run_dir).join(content_hash)
}

fn binary_cas_path(run_dir: &PathBuf, content_hash: &str) -> PathBuf {
    cas_root(run_dir)
        .join(&content_hash[..2])
        .join(&content_hash[2..])
}

/// Run the full custody flow: discover sources under the scan root,
/// process each one, seal the run receipt.
pub fn run_custody(
    host: &Arc<Host>,
    config: &CustodyConfig,
    ctx: &CallContext,
) -> Result<CustodyRun, CustodyError> {
    // Fail-closed CWD guard (INTEGRATION-NOTE.md §4).
    let cwd = std::env::current_dir()
        .map_err(|e| CustodyError::Io(format!("current_dir: {e}")))?;
    let run_dir = config
        .run_dir
        .canonicalize()
        .map_err(|e| CustodyError::Io(format!("run_dir canonicalize: {e}")))?;
    let cwd_canon = cwd
        .canonicalize()
        .map_err(|e| CustodyError::Io(format!("cwd canonicalize: {e}")))?;
    if cwd_canon != run_dir {
        return Err(CustodyError::CwdMismatch {
            expected: run_dir.display().to_string(),
            actual: cwd_canon.display().to_string(),
        });
    }

    let adapters = adapted_phase3();

    // Stage 1: discovery (u1). Input is a Text JSON string.
    let scan = serde_json::json!({
        "root": config.source_root.to_string_lossy(),
        "include_extensions": config.include_extensions,
        "exclude_dirs": config.exclude_dirs,
        "max_depth": config.max_depth,
    });
    let discovery = call_unit(
        &adapters.discovery,
        ctx,
        host.as_ref(),
        Value::String(scan.to_string()),
    )
    .map_err(|e| org_err("u1-discover", e))?;
    let sources = parse_discovery(&discovery)
        .map_err(|e| CustodyError::MalformedOutput { unit: "u1-discover", detail: e })?;
    let discovered = sources.len() as u64;

    let (outcomes, quarantined, stage_ids) =
        process_sources(host, config, &adapters, ctx, &sources)?;

    // Stage receipts: each stage's output hash is sha256 of the JSON
    // list of source ids that passed that stage (real stage data, not
    // invented). Chain links hold by construction.
    let discovery_hash = sha256_hex(discovery.to_string().as_bytes());
    let landed_hash = sha256_hex(
        serde_json::to_string(&stage_ids.landed)
            .map_err(|e| CustodyError::Json(e.to_string()))?
            .as_bytes(),
    );
    let verified_hash = sha256_hex(
        serde_json::to_string(&stage_ids.verified)
            .map_err(|e| CustodyError::Json(e.to_string()))?
            .as_bytes(),
    );
    let batched_hash = sha256_hex(
        serde_json::to_string(&stage_ids.batched)
            .map_err(|e| CustodyError::Json(e.to_string()))?
            .as_bytes(),
    );
    let receipts = vec![
        StageReceipt::new("discovery", "genesis", &discovery_hash, 0, discovered),
        StageReceipt::new(
            "landing",
            &discovery_hash,
            &landed_hash,
            discovered,
            stage_ids.landed.len() as u64,
        ),
        StageReceipt::new(
            "verification",
            &landed_hash,
            &verified_hash,
            stage_ids.landed.len() as u64,
            stage_ids.verified.len() as u64,
        ),
        StageReceipt::new(
            "dedup",
            &verified_hash,
            &verified_hash,
            stage_ids.verified.len() as u64,
            stage_ids.verified.len() as u64,
        ),
        StageReceipt::new(
            "idempotency",
            &verified_hash,
            &verified_hash,
            stage_ids.verified.len() as u64,
            stage_ids.verified.len() as u64,
        ),
        StageReceipt::new(
            "batch",
            &verified_hash,
            &batched_hash,
            stage_ids.verified.len() as u64,
            stage_ids.batched.len() as u64,
        ),
    ];
    let receipt = CustodyReceipt::seal(&config.run_id, receipts, config.discovered_at);
    Ok(CustodyRun { outcomes, quarantined, receipt, discovered })
}

/// Per-stage pass lists, for receipt hashing. Public: it is part of
/// `process_sources`' return type.
pub struct StageIds {
    pub landed: Vec<String>,
    pub verified: Vec<String>,
    pub batched: Vec<String>,
}

/// Process an already-discovered source list through landing →
/// verification → dedup → idempotency → batch. Public so callers with
/// their own discovery (e.g. a Drive listing, not a filesystem walk)
/// can reuse the custody stages, and so the quarantine path is
/// directly testable without a filesystem fixture.
pub fn process_sources(
    host: &Arc<Host>,
    config: &CustodyConfig,
    adapters: &AdaptedPhase3,
    ctx: &CallContext,
    sources: &[SourceRef],
) -> Result<(Vec<CustodyOutcome>, Vec<QuarantineRecord>, StageIds), CustodyError> {
    let mut outcomes = Vec::new();
    let mut quarantined = Vec::new();
    let mut ids = StageIds { landed: vec![], verified: vec![], batched: vec![] };

    for source in sources {
        // Read + map. Unreadable or unmappable → quarantine.
        let bytes = match std::fs::read(&source.path) {
            Ok(b) => b,
            Err(e) => {
                quarantined.push(QuarantineRecord {
                    uri: source.path.clone(),
                    reason: format!("unreadable: {e}"),
                });
                continue;
            }
        };
        let mut doc = match discovery_to_source_doc(source, &bytes, config.discovered_at) {
            Ok(d) => d,
            Err(e) => {
                quarantined.push(QuarantineRecord {
                    uri: source.path.clone(),
                    reason: format!("mapper: {e}"),
                });
                continue;
            }
        };

        // LAND, routed by content.
        let already_present;
        let landed_path: PathBuf;
        if let Ok(text) = std::str::from_utf8(&bytes) {
            let cas_path = text_cas_path(&config.run_dir, &doc.content_hash);
            already_present = cas_path.exists();
            let out = host
                .call(ctx, "fc", "put", serde_json::json!({"content": text}))
                .map_err(|e| CustodyError::HostCall { op: "put", detail: format!("{e:?}") })?
                .output;
            let returned = out["id"].as_str().unwrap_or("").to_string();
            if returned != doc.content_hash {
                return Err(CustodyError::CasIdMismatch {
                    expected: doc.content_hash.clone(),
                    returned,
                });
            }
            landed_path = cas_path;
        } else {
            let cas_path = binary_cas_path(&config.run_dir, &doc.content_hash);
            already_present = cas_path.exists();
            let out = call_unit(
                &adapters.landing,
                ctx,
                host.as_ref(),
                serde_json::to_value(&doc).map_err(|e| CustodyError::Json(e.to_string()))?,
            )
            .map_err(|e| org_err("u2-landing", e))?;
            let landed_doc: SourceDoc = serde_json::from_value(out).map_err(|e| {
                CustodyError::MalformedOutput { unit: "u2-landing", detail: e.to_string() }
            })?;
            // u2 returns a RELATIVE landed path (cas/<2hex>/<rest>).
            // Absolutize against the run dir and verify it is the
            // expected sharded path — anything else is a contract
            // violation, not a per-source fault.
            let rel = landed_doc.landed_path.clone();
            let abs = config.run_dir.join(&rel);
            if abs != cas_path {
                return Err(CustodyError::UnexpectedLandedPath(rel));
            }
            doc = landed_doc;
            landed_path = abs;
        }
        doc.landed_path = landed_path.to_string_lossy().to_string();
        ids.landed.push(doc.source_id.clone());

        // VERIFY: read the landed bytes back and check them against
        // the stored hash/length/version. Failure → quarantine.
        let landed_bytes = match std::fs::read(&landed_path) {
            Ok(b) => b,
            Err(e) => {
                quarantined.push(QuarantineRecord {
                    uri: doc.uri.clone(),
                    reason: format!("landed bytes unreadable: {e}"),
                });
                continue;
            }
        };
        let payload = source_doc_to_verification_payload(&doc, &landed_bytes);
        let report = call_unit(
            &adapters.verification,
            ctx,
            host.as_ref(),
            serde_json::to_value(&payload).map_err(|e| CustodyError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u3-verification", e))?;
        // merge_verification takes the doc by value; keep the uri for
        // the quarantine record.
        let uri = doc.uri.clone();
        let (doc, verification) = match merge_verification(doc, &report) {
            Ok(pair) => pair,
            Err(e) => {
                quarantined.push(QuarantineRecord { uri, reason: e });
                continue;
            }
        };
        ids.verified.push(doc.source_id.clone());

        // DEDUP (u4): pass-through with a persistent SQLite record.
        let deduped = call_unit(
            &adapters.dedup,
            ctx,
            host.as_ref(),
            serde_json::to_value(&doc).map_err(|e| CustodyError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u4-dedup", e))?;
        let doc: SourceDoc = serde_json::from_value(deduped).map_err(|e| {
            CustodyError::MalformedOutput { unit: "u4-dedup", detail: e.to_string() }
        })?;

        // IDEMPOTENCY (u5): superset output (doc + idempotency_key +
        // dedup_applied). Passed through to u6 as a Value — serde
        // into SourceDoc ignores the extras.
        let idempotent = call_unit(
            &adapters.idempotency,
            ctx,
            host.as_ref(),
            serde_json::to_value(&doc).map_err(|e| CustodyError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u5-idempotency", e))?;

        // BATCH (u6): the invalidation Batch for this source.
        let batch_v = call_unit(&adapters.deletion, ctx, host.as_ref(), idempotent)
            .map_err(|e| org_err("u6-deletion", e))?;
        let batch: Batch = serde_json::from_value(batch_v).map_err(|e| {
            CustodyError::MalformedOutput { unit: "u6-deletion", detail: e.to_string() }
        })?;
        ids.batched.push(doc.source_id.clone());

        outcomes.push(CustodyOutcome {
            source_id: doc.source_id.clone(),
            uri: doc.uri.clone(),
            batch,
            already_present,
            verification,
            landed_path: doc.landed_path.clone(),
            doc,
        });
    }

    Ok((outcomes, quarantined, ids))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::adapted_phase3;
    use std::path::PathBuf;
    use std::sync::Mutex;

    /// Serial guard for tests that change the process working
    /// directory (CWD is process-global; u2/u4 write relative paths).
    /// Held for the whole test; restores the previous CWD on drop.
    static CWD_LOCK: Mutex<()> = Mutex::new(());

    struct CwdGuard {
        prev: PathBuf,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl CwdGuard {
        fn enter(dir: &PathBuf) -> Self {
            let lock = CWD_LOCK.lock().unwrap();
            let prev = std::env::current_dir().unwrap();
            std::env::set_current_dir(dir).unwrap();
            CwdGuard { prev, _lock: lock }
        }
    }

    impl Drop for CwdGuard {
        fn drop(&mut self) {
            let _ = std::env::set_current_dir(&self.prev);
        }
    }

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("etl_custody_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn fixture_corpus(run_dir: &PathBuf) -> PathBuf {
        let src = run_dir.join("sources");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("hello.txt"), "hello custody\n").unwrap();
        std::fs::write(src.join("notes.txt"), "second file, more text here\n").unwrap();
        // Invalid UTF-8 (PNG magic + control bytes) → binary route.
        std::fs::write(
            src.join("blob.bin"),
            [0x89u8, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0xff],
        )
        .unwrap();
        src
    }

    fn test_config(run_dir: &PathBuf, src: &PathBuf, run_id: &str) -> CustodyConfig {
        CustodyConfig {
            run_dir: run_dir.clone(),
            source_root: src.clone(),
            include_extensions: vec!["txt".to_string(), "bin".to_string()],
            exclude_dirs: vec![],
            max_depth: 2,
            discovered_at: 1_763_000_000,
            run_id: run_id.to_string(),
        }
    }

    fn test_host(run_dir: &PathBuf) -> Arc<Host> {
        let host = organelle_core_adapter::build_host(run_dir).expect("build host");
        organelle_core_adapter::register_etl_organelles(&host, cas_root(run_dir).to_str().unwrap())
            .expect("register");
        host
    }

    fn count_cas_files(run_dir: &PathBuf) -> usize {
        let mut n = 0;
        let root = cas_root(run_dir);
        if !root.exists() {
            return 0;
        }
        let mut stack = vec![root];
        while let Some(d) = stack.pop() {
            if let Ok(entries) = std::fs::read_dir(d) {
                for e in entries.flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else {
                        n += 1;
                    }
                }
            }
        }
        n
    }

    #[test]
    fn text_and_binary_sources_flow_end_to_end() {
        let run_dir = unique_temp_dir("flow");
        let src = fixture_corpus(&run_dir);
        let config = test_config(&run_dir, &src, "run-flow-1");
        let host = test_host(&run_dir);
        let _guard = CwdGuard::enter(&run_dir);
        let run = run_custody(&host, &config, &organelle_core_adapter::flow_context()).expect("flow runs");
        assert_eq!(run.discovered, 3);
        assert_eq!(run.outcomes.len(), 3);
        assert!(run.quarantined.is_empty());
        assert!(run.accounting_holds());
        assert!(run.receipt.verify(), "run receipt verifies");
        assert_eq!(run.receipt.receipts.len(), 6);
        assert!(run.outcomes.iter().all(|o| !o.already_present), "first run: nothing present");
        assert!(
            run.outcomes.iter().all(|o| o.verification.failed == 0),
            "all verifications clean"
        );
        // CAS holds 3 files: 2 flat text + 1 sharded binary.
        assert_eq!(count_cas_files(&run_dir), 3);
        // The dedup store exists (u4 wrote it).
        assert!(run_dir.join("dedup_store.db").exists());
        // The host's receipt chain verifies across the fc calls.
        assert!(host.verify_chain().is_ok());
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn double_ingest_marks_already_present() {
        let run_dir = unique_temp_dir("double");
        let src = fixture_corpus(&run_dir);
        let host = test_host(&run_dir);
        let _guard = CwdGuard::enter(&run_dir);
        let ctx = organelle_core_adapter::flow_context();
        let run1 = run_custody(&host, &test_config(&run_dir, &src, "run-double-1"), &ctx)
            .expect("first run");
        assert!(run1.outcomes.iter().all(|o| !o.already_present));
        let cas_after_first = count_cas_files(&run_dir);
        assert_eq!(cas_after_first, 3);
        let run2 = run_custody(&host, &test_config(&run_dir, &src, "run-double-2"), &ctx)
            .expect("second run");
        assert_eq!(run2.discovered, 3);
        assert_eq!(run2.outcomes.len(), 3);
        assert!(
            run2.outcomes.iter().all(|o| o.already_present),
            "second run: everything already present"
        );
        assert!(run2.receipt.verify());
        // No new CAS bytes on the second run.
        assert_eq!(count_cas_files(&run_dir), cas_after_first);
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn cwd_guard_rejects_wrong_directory() {
        let run_dir = unique_temp_dir("cwd");
        let src = fixture_corpus(&run_dir);
        let config = test_config(&run_dir, &src, "run-cwd-1");
        let host = test_host(&run_dir);
        // No CwdGuard: CWD is the cargo test working dir, not run_dir.
        let err = run_custody(&host, &config, &organelle_core_adapter::flow_context()).unwrap_err();
        assert!(
            matches!(err, CustodyError::CwdMismatch { .. }),
            "expected CwdMismatch, got {err}"
        );
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn unreadable_source_quarantines_with_reason() {
        let run_dir = unique_temp_dir("quar");
        let host = test_host(&run_dir);
        let config = test_config(&run_dir, &run_dir.join("sources"), "run-quar-1");
        let adapters = adapted_phase3();
        let _guard = CwdGuard::enter(&run_dir);
        let sources = vec![SourceRef {
            path: run_dir.join("nope.txt").to_string_lossy().to_string(),
            kind: "file".to_string(),
            size_bytes: 0,
        }];
        let (outcomes, quarantined, _) =
            process_sources(&host, &config, &adapters, &organelle_core_adapter::flow_context(), &sources)
                .expect("process runs");
        assert!(outcomes.is_empty());
        assert_eq!(quarantined.len(), 1);
        assert!(quarantined[0].reason.contains("unreadable"), "{}", quarantined[0].reason);
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn u4_denies_without_etl_write_and_executes_with_it() {
        let run_dir = unique_temp_dir("u4auth");
        let _guard = CwdGuard::enter(&run_dir);
        let adapters = adapted_phase3();
        // u4 needs a host ref for the call; a NullHost-equivalent is
        // fine (adapted units never call the host). Use a real host
        // for protocol uniformity.
        let host = organelle_core_adapter::build_host(&run_dir).expect("build host");
        let doc = serde_json::json!({
            "source_id": "sid",
            "uri": "file:///x",
            "content_hash": "aa".repeat(32),
            "landed_path": "/x",
            "discovered_at": 0
        });
        let denied = call_unit(&adapters.dedup, &organelle_core_adapter::read_context(), host.as_ref(), doc.clone());
        assert!(denied.is_err(), "u4 without etl.write must deny");
        let ok = call_unit(&adapters.dedup, &organelle_core_adapter::flow_context(), host.as_ref(), doc);
        assert!(ok.is_ok(), "u4 with etl.write executes: {ok:?}");
        drop(_guard);
        let _ = std::fs::remove_dir_all(&run_dir);
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_custody_errors() -> Vec<CustodyError> {
        vec![
            CustodyError::CwdMismatch {
                expected: "/run".to_string(),
                actual: "/elsewhere".to_string(),
            },
            CustodyError::Organelle { unit: "u1", detail: "boom".to_string() },
            CustodyError::HostCall { op: "land", detail: "boom".to_string() },
            CustodyError::CasIdMismatch {
                expected: "aaa".to_string(),
                returned: "bbb".to_string(),
            },
            CustodyError::UnexpectedLandedPath("/odd/path".to_string()),
            CustodyError::MalformedOutput { unit: "u2", detail: "boom".to_string() },
            CustodyError::Io("io boom".to_string()),
            CustodyError::Json("json boom".to_string()),
        ]
    }

    #[test]
    fn custody_error_suggestion_present() {
        for e in all_custody_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn custody_error_display_has_fix() {
        for e in all_custody_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
