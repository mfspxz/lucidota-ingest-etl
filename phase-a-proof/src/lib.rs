//! Phase A adapter proof (integration programme §5, Phase A).
//!
//! Converts the etl-wire-phase-3 assembly (WO-040–045, discovery →
//! landing) end to end through `organelle-core-adapter` and proves a
//! real wire connects. Acceptance, per the programme:
//!   * zero skipped wires in the converted assembly;
//!   * the adapter's authority check rejects an unauthorized call in a
//!     test — against a REAL unit, not the adapter's Echo toy.
//!
//! What this harness proves, and what it does not:
//!   * TYPE level: all 5 adjacent output→input TypeRef pairs match
//!     (`wire_table_zero_skipped`). This is the programme's stated
//!     acceptance, and it holds.
//!   * EXECUTION level: every one of the six real units runs through
//!     `CoreAdapter::handle` with a shape-correct input and produces
//!     its declared output type.
//!   * AUTHORITY level: a capability-gated adapted unit denies a
//!     caller without the capability and proceeds with it.
//!   * DATA level (NOT proven — measured as a gap): a single payload
//!     does NOT flow u1→u6 through `execute()`, because three
//!     different JSON schemas share the name "SourceDoc" across the
//!     six units (u1's discovery payload, the `organelle-contracts`
//!     SourceDoc, u3's SourceDocPayload). See
//!     `raw_units_do_not_compose_without_stage`, which asserts the
//!     failures occur. Normalizing the payloads is Phase D work, not
//!     something this harness papers over.
//!
//! Side effects (inherited from the real units, cleaned up by the
//! tests that cause them): u2 lands bytes under a relative `cas/`
//! directory in the process working directory; u4 opens a relative
//! `dedup_store.db` SQLite file in the working directory. Both are
//! removed at the start and end of `write_side_effect_units_execute`.

use organelle_core::{MutationClass as CoreMutation, Organelle as CoreOrganelle};
use organelle_core_adapter::{CoreAdapter, OP_EXECUTE};
use organelle_host::{CallContext, HostRef, Organelle as HostOrganelle, OrganelleError};
use serde_json::Value;

/// One adjacent wire in the converted assembly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireRow {
    /// Unit the wire leaves (name).
    pub from_unit: String,
    /// The leaving unit's declared output TypeRef, as displayed.
    pub from_type: String,
    /// Unit the wire enters.
    pub to_unit: String,
    /// The entering unit's declared input TypeRef, as displayed.
    pub to_type: String,
    /// True iff output TypeRef == input TypeRef (a real wire; false
    /// would be a skipped wire).
    pub matched: bool,
}

/// The six Phase-3 wiring units in chain order, with their WO numbers.
pub fn phase3_units() -> Vec<Box<dyn CoreOrganelle>> {
    vec![
        Box::new(assembly::u1::SourceDiscovery),
        Box::new(assembly::u2::RawLanding),
        Box::new(assembly::u3::RawVerification),
        Box::new(assembly::u4::DuplicateDetection),
        Box::new(assembly::u5::IdempotentIngestion),
        Box::new(assembly::u6::SourceDeletion),
    ]
}

/// (WO number, codon) per unit, in chain order. Codons are exactly 2
/// lowercase alphanumeric chars (manifest rule).
pub const PHASE3_CODONS: [(&str, &str); 6] = [
    ("WO-040", "sd"),
    ("WO-041", "rl"),
    ("WO-042", "rv"),
    ("WO-043", "dd"),
    ("WO-044", "ii"),
    ("WO-045", "sl"),
];

/// The wire table for the converted assembly: one row per adjacent
/// pair. A row is a real wire iff the leaving unit's output TypeRef
/// equals the entering unit's input TypeRef.
pub fn wire_table() -> Vec<WireRow> {
    let units = phase3_units();
    let names: Vec<String> = units.iter().map(|u| u.name().to_string()).collect();
    let mut rows = Vec::new();
    for i in 0..units.len() - 1 {
        let out = &units[i].outputs()[0];
        let inp = &units[i + 1].inputs()[0];
        rows.push(WireRow {
            from_unit: names[i].clone(),
            from_type: out.to_string(),
            to_unit: names[i + 1].clone(),
            to_type: inp.to_string(),
            matched: out == inp,
        });
    }
    rows
}

/// Wrap every Phase-3 unit in `CoreAdapter`, in chain order.
///
/// Mutation class comes from each unit's own declaration (u2
/// RawLanding declares Write in the wiring version — the P3 ReadOnly
/// lie is fixed at the unit level here). The Write unit is gated on
/// capability `etl.write`: the manifest validator refuses a
/// non-ReadOnly contract with no capability gate (fail-closed), so
/// the gate is load-bearing, not decorative.
pub fn adapted_phase3() -> Vec<CoreAdapter> {
    let units = phase3_units();
    units
        .into_iter()
        .zip(PHASE3_CODONS.iter())
        .map(|(unit, (_wo, codon))| {
            let mc = unit.mutation_class();
            let cap = match mc {
                CoreMutation::ReadOnly => None,
                _ => Some("etl.write".to_string()),
            };
            CoreAdapter::from_unit(unit, codon, mc, cap)
        })
        .collect()
}

/// A host that approves nothing and calls nothing. Adapted units are
/// pure; they must never need a host service.
pub struct NullHost;

impl HostRef for NullHost {
    fn call_organelle(
        &self,
        _caller_codon: &str,
        _caller_trace: &str,
        _codon: &str,
        _op: &str,
        _input: Value,
    ) -> Result<Value, OrganelleError> {
        Err(OrganelleError::not_found("null host calls nothing"))
    }
    fn approve_write_path(&self, _raw: &str) -> Result<std::path::PathBuf, OrganelleError> {
        Err(OrganelleError::denied("null host approves no writes"))
    }
    fn approve_egress(&self, _url: &str) -> Result<(), OrganelleError> {
        Err(OrganelleError::denied("null host approves no egress"))
    }
}

/// Call an adapted unit's `execute` op with the given capabilities.
pub fn call(
    adapter: &CoreAdapter,
    caps: &[&str],
    input: Value,
) -> Result<Value, OrganelleError> {
    let ctx = CallContext::new(
        "phase-a-proof",
        caps.iter().map(|c| c.to_string()).collect(),
    );
    adapter.handle(&ctx, &NullHost, OP_EXECUTE, input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::SourceDoc;
    use organelle_manifest::{validate_manifest_json, MutationClass as ManifestMutation};
    use sha2::{Digest, Sha256};
    use std::path::PathBuf;

    fn sha256_hex(bytes: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(bytes);
        format!("{:x}", h.finalize())
    }

    fn hex_encode(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// A fresh temp dir unique to this process + tag. Caller removes it.
    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("phase_a_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn contract_doc(source_id: &str, uri: &str, content_hash: &str, landed_path: &str) -> Value {
        serde_json::to_value(SourceDoc {
            source_id: source_id.to_string(),
            uri: uri.to_string(),
            content_hash: content_hash.to_string(),
            landed_path: landed_path.to_string(),
            discovered_at: 1_763_000_000,
        })
        .unwrap()
    }

    fn is_hex64(s: &str) -> bool {
        s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit())
    }

    #[test]
    fn factory_assembly_build_wires() {
        // The factory's own assembly wires the six units with
        // composed.wire(0,0,1,0)... — each call .expect()s, so a
        // successful build() is the factory's own wire proof.
        let _composed = assembly::build();
    }

    #[test]
    fn wire_table_zero_skipped() {
        let rows = wire_table();
        assert_eq!(rows.len(), 5, "6 units in a chain have 5 adjacent wires");
        for row in &rows {
            println!(
                "wire {} {} -> {} {} : {}",
                row.from_unit,
                row.from_type,
                row.to_unit,
                row.to_type,
                if row.matched { "CONNECTED" } else { "SKIPPED" }
            );
            assert!(
                row.matched,
                "skipped wire: {} {} -> {} {}",
                row.from_unit, row.from_type, row.to_unit, row.to_type
            );
        }
        // Pin the chain endpoints separately: the chain as a whole
        // consumes Text and produces Batch; every interior wire is
        // SourceDoc -> SourceDoc.
        let units = phase3_units();
        assert_eq!(units[0].inputs()[0].to_string(), "%global:Text");
        assert_eq!(units[5].outputs()[0].to_string(), "%global:Batch");
        assert_eq!(rows[0].from_type, "%global:SourceDoc");
        assert_eq!(rows[0].to_type, "%global:SourceDoc");
        assert_eq!(rows[4].from_type, "%global:SourceDoc");
        assert_eq!(rows[4].to_type, "%global:SourceDoc");
        let skipped = rows.iter().filter(|r| !r.matched).count();
        assert_eq!(skipped, 0, "zero skipped wires in the converted assembly");
    }

    #[test]
    fn adapted_manifests_validate() {
        let adapters = adapted_phase3();
        assert_eq!(adapters.len(), 6);
        for (adapter, (wo, codon)) in adapters.iter().zip(PHASE3_CODONS.iter()) {
            let m = adapter.manifest();
            assert_eq!(&m.codon, codon, "{wo} codon");
            assert_eq!(m.contracts.len(), 1, "{wo} has one execute contract");
            assert_eq!(m.contracts[0].op, "execute");
            assert_eq!(m.receipt_policy.algorithm, "sha256");
            assert!(m.receipt_policy.chain, "{wo} receipts are chained");
            // The manifest crate's own validator must accept every
            // adapted manifest — this is what caught the adapter's
            // {"type": ["object","array"]} schema defect (fixed).
            let v = serde_json::to_value(&m).unwrap();
            validate_manifest_json(&v).unwrap_or_else(|errs| {
                panic!("{wo} manifest failed validation: {errs:?}")
            });
        }
        // u2 (WO-041 raw-landing) is the Write unit: its authority
        // must say Write AND carry the capability gate.
        let m2 = adapters[1].manifest();
        assert_eq!(m2.name, "raw-landing");
        assert_eq!(m2.authority.mutation_class, ManifestMutation::Write);
        assert_eq!(m2.authority.required_capability.as_deref(), Some("etl.write"));
        // The ReadOnly units carry no gate.
        for (i, adapter) in adapters.iter().enumerate() {
            if i != 1 {
                assert_eq!(
                    adapter.manifest().authority.mutation_class,
                    ManifestMutation::ReadOnly,
                    "unit {i} is ReadOnly"
                );
                assert!(
                    adapter.manifest().authority.required_capability.is_none(),
                    "unit {i} has no capability gate"
                );
            }
        }
    }

    #[test]
    fn u1_executes_through_adapter() {
        let dir = unique_temp_dir("u1");
        std::fs::write(dir.join("a.txt"), b"alpha").unwrap();
        std::fs::write(dir.join("b.md"), b"# beta").unwrap();
        std::fs::write(dir.join("c.rs"), b"fn main() {}").unwrap();
        std::fs::write(dir.join("skip.bin"), b"\x00\x01").unwrap();
        let config = serde_json::json!({
            "root": dir.to_string_lossy(),
            "include_extensions": ["txt", "md", "rs"],
            "exclude_dirs": [],
            "max_depth": 4,
        });
        let adapters = adapted_phase3();
        // u1 takes Text: the whole input Value is a JSON string
        // holding the ScanConfig.
        let out = call(&adapters[0], &[], Value::String(config.to_string())).unwrap();
        assert_eq!(out["count"], 3, "3 included files discovered");
        assert_eq!(out["sources"].as_array().unwrap().len(), 3);
        assert_eq!(out["root"], dir.to_string_lossy().as_ref());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn u3_executes_through_adapter() {
        let bytes = b"hello raw object";
        let payload = serde_json::json!({
            "doc_id": "doc-1",
            "source_version": "v1",
            "objects": [{
                "object_id": "obj-1",
                "raw_bytes_hex": hex_encode(bytes),
                "stored_hash": sha256_hex(bytes),
                "byte_length": bytes.len() as u64,
                "source_version": "v1",
            }],
        });
        let adapters = adapted_phase3();
        let out = call(&adapters[2], &[], payload).unwrap();
        assert_eq!(out["verification"]["total"], 1);
        assert_eq!(out["verification"]["verified"], 1);
        assert_eq!(out["verification"]["failed"], 0);
        assert_eq!(out["verification"]["objects"][0]["ok"], true);
    }

    #[test]
    fn u5_executes_through_adapter() {
        let doc = contract_doc("src-5", "file:///x/a.txt", &sha256_hex(b"a"), "/x/a.txt");
        let adapters = adapted_phase3();
        let out = call(&adapters[4], &[], doc).unwrap();
        assert_eq!(out["source_id"], "src-5");
        assert!(out["idempotency_key"].as_str().is_some_and(|k| !k.is_empty()));
        assert_eq!(out["dedup_applied"], true);
    }

    #[test]
    fn u6_executes_through_adapter() {
        let doc = contract_doc("src-6", "file:///x/b.txt", &sha256_hex(b"b"), "/x/b.txt");
        let adapters = adapted_phase3();
        let out = call(&adapters[5], &[], doc).unwrap();
        let batch_id = out["batch_id"].as_str().unwrap();
        assert!(batch_id.starts_with("invalidate-"), "batch_id: {batch_id}");
        assert_eq!(out["stage"], "staged");
        assert!(is_hex64(out["manifest_hash"].as_str().unwrap()));
        assert!(is_hex64(out["receipt_chain_head"].as_str().unwrap()));
    }

    #[test]
    fn write_side_effect_units_execute() {
        // u2 and u4 write to FIXED RELATIVE paths in the process
        // working directory (cas/, dedup_store.db), so they run
        // sequentially in this one test — parallel tests must never
        // clean those paths up under each other. Both artifacts are
        // removed at the start and the end.
        let _ = std::fs::remove_dir_all("cas");
        let _ = std::fs::remove_file("dedup_store.db");
        let adapters = adapted_phase3();

        // --- u2 raw-landing: fixture bytes + matching hash ---
        let bytes = b"phase-a fixture bytes\n";
        let hash = sha256_hex(bytes);
        let fixture_dir = unique_temp_dir("u2");
        let fixture = fixture_dir.join("fixture.bin");
        std::fs::write(&fixture, bytes).unwrap();
        let doc = contract_doc(
            "phase-a-src-1",
            "file:///phase-a/fixture.bin",
            &hash,
            &fixture.to_string_lossy(),
        );
        let out = call(&adapters[1], &["etl.write"], doc).unwrap();
        let landed = out["landed_path"].as_str().unwrap();
        assert!(
            landed.starts_with("cas"),
            "u2 lands under cas/, got {landed}"
        );
        assert_eq!(out["content_hash"], hash);
        assert_eq!(out["source_id"], "phase-a-src-1");
        assert!(
            std::path::Path::new(landed).exists(),
            "landed bytes exist at {landed}"
        );
        assert_eq!(std::fs::read(landed).unwrap(), bytes);

        // --- u4 duplicate-detection: contract doc passes through ---
        let doc4 = contract_doc("phase-a-src-4", "file:///x/d.txt", &sha256_hex(b"d"), "/x/d.txt");
        let out4 = call(&adapters[3], &[], doc4.clone()).unwrap();
        assert_eq!(out4, doc4, "u4 passes the doc through unchanged");
        assert!(
            std::path::Path::new("dedup_store.db").exists(),
            "u4 created its SQLite store"
        );

        // Cleanup.
        std::fs::remove_dir_all("cas").unwrap();
        std::fs::remove_file("dedup_store.db").unwrap();
        std::fs::remove_dir_all(&fixture_dir).unwrap();
    }

    #[test]
    fn authority_rejection_against_real_unit() {
        let adapters = adapted_phase3();

        // --- u2 raw-landing (Write, gated on etl.write) ---
        let doc = contract_doc("src-auth", "file:///x/nope.bin", &sha256_hex(b"n"), "/x/nope.bin");
        // No capability: denied, before execute is ever attempted.
        let err = call(&adapters[1], &[], doc.clone()).unwrap_err();
        assert_eq!(err.code, "denied");
        assert!(
            err.message.contains("etl.write"),
            "denial names the capability: {}",
            err.message
        );
        // With the capability: the authority gate passes and execution
        // is attempted — it fails downstream (the bytes do not exist),
        // which is exactly the evidence the gate opened.
        let err = call(&adapters[1], &["etl.write"], doc).unwrap_err();
        assert_eq!(err.code, "failed");
        assert!(
            err.message.contains("raw bytes not found"),
            "gate passed, execute ran: {}",
            err.message
        );

        // --- u1 source-discovery (ReadOnly) with an explicit gate ---
        // Positive control: the gate is capability-conditional, not a
        // blanket deny. Re-adapt u1 with a gate.
        let gated_u1 = CoreAdapter::from_unit(
            Box::new(assembly::u1::SourceDiscovery),
            "sd",
            CoreMutation::ReadOnly,
            Some("etl.read".to_string()),
        );
        let dir = unique_temp_dir("auth");
        std::fs::write(dir.join("a.txt"), b"a").unwrap();
        let config = serde_json::json!({
            "root": dir.to_string_lossy(),
            "include_extensions": ["txt"],
            "exclude_dirs": [],
            "max_depth": 2,
        });
        let input = Value::String(config.to_string());
        let err = call(&gated_u1, &[], input.clone()).unwrap_err();
        assert_eq!(err.code, "denied");
        let out = call(&gated_u1, &["etl.read"], input).unwrap();
        assert_eq!(out["count"], 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unknown_op_rejected_on_real_unit() {
        let adapters = adapted_phase3();
        let ctx = CallContext::new("phase-a-proof", vec![]);
        let err = adapters[0]
            .handle(&ctx, &NullHost, "delete", Value::Null)
            .unwrap_err();
        assert_eq!(err.code, "not_found");
    }

    #[test]
    fn raw_units_do_not_compose_without_stage() {
        // NEGATIVE evidence, asserted deliberately: the TYPE chain
        // connects (see wire_table_zero_skipped), but a single payload
        // does not flow u1→u6 through execute(), because three JSON
        // schemas share the name "SourceDoc". This test pins the
        // observed failures so the gap is measured, not assumed.
        // Phase D normalization lives in etl-custody (mappers +
        // flow), which composes these same units through the stage —
        // the raw units still do not compose WITHOUT the stage, and
        // this test stays as the documentation of that fact.
        let adapters = adapted_phase3();

        // Leg 1: u1's REAL output into u2. u1 emits a discovery
        // payload {"root","count","sources"}; u2 deserializes the
        // organelle-contracts SourceDoc. It must fail.
        let dir = unique_temp_dir("diverge");
        std::fs::write(dir.join("a.txt"), b"a").unwrap();
        let config = serde_json::json!({
            "root": dir.to_string_lossy(),
            "include_extensions": ["txt"],
            "exclude_dirs": [],
            "max_depth": 2,
        });
        let u1_out = call(&adapters[0], &[], Value::String(config.to_string())).unwrap();
        let err = call(&adapters[1], &["etl.write"], u1_out).unwrap_err();
        assert_eq!(err.code, "failed");
        assert!(
            err.message.contains("deserialize SourceDoc"),
            "u1 output is not a contract SourceDoc: {}",
            err.message
        );
        std::fs::remove_dir_all(&dir).unwrap();

        // Leg 2: u2's output SHAPE (a contract SourceDoc) into u3.
        // u3 deserializes SourceDocPayload {doc_id, source_version,
        // objects}. It must fail.
        let doc = contract_doc("src-div", "file:///x/c.txt", &sha256_hex(b"c"), "/x/c.txt");
        let err = call(&adapters[2], &[], doc).unwrap_err();
        assert_eq!(err.code, "failed");
        assert!(
            err.message.contains("invalid SourceDoc payload"),
            "contract SourceDoc is not a SourceDocPayload: {}",
            err.message
        );
    }
}
