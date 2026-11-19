//! WO-135 SignedCheckpoints — REBUILD (Phase C).
//!
//! The stub was a fake: SHA256-of-input as "Merkle root",
//! hex(SHA256(root + ":authority-01")) as "signature", empty
//! inclusion proof, hardcoded "verified" status. The rebuild is
//! thin over the proof-ledger `pl` wsign library: a real Merkle
//! tree (SHA-256, domain-separated, see `crate::merkle`), a real
//! checkpoint file written to a host-approved path, and a real
//! Ed25519 signature via `pl::wsign::sign_file` / `verify_file`
//! (direct library calls — no subprocess, no invented crypto).
//! `verify` recomputes the root from the stored leaves, checks an
//! inclusion proof, and verifies the detached signature against
//! the published key. Tampering fails both checks.

use crate::common::{
    as_object, build_manifest, check_file_name, failed, read_op, write_op, CAP_ETL_WRITE,
};
use crate::merkle::{hex as hex_encode, unhex, MerkleTree};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use std::path::PathBuf;

pub const CODON: &str = "sc";
pub const NAME: &str = "signed-checkpoints";
pub const CHECKPOINT_DIR: &str = "checkpoints";

pub struct SignedCheckpoints {
    store_dir: PathBuf,
}

impl SignedCheckpoints {
    pub fn new(store_dir: PathBuf) -> Self {
        SignedCheckpoints { store_dir }
    }

    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-135: real signed checkpoints — Merkle tree plus Ed25519 signatures over pl wsign.",
            &[
                write_op("sign", "Build a Merkle checkpoint and sign it with the real Ed25519 wsign key."),
                read_op("verify", "Recompute the Merkle root and verify the detached Ed25519 signature."),
            ],
            vec![],
        )
    }

    fn checkpoint_path(&self, checkpoint_id: &str) -> PathBuf {
        self.store_dir
            .join(CHECKPOINT_DIR)
            .join(format!("{checkpoint_id}.json"))
    }
}

fn parse_leaves(obj: &serde_json::Map<String, Value>) -> Result<Vec<Vec<u8>>, OrganelleError> {
    let raw = obj.get("leaves").and_then(|v| v.as_array()).ok_or_else(|| {
        failed("sc.sign: missing or non-array field \"leaves\"")
    })?;
    if raw.is_empty() {
        return Err(failed("sc.sign: need at least one leaf"));
    }
    let encoding = obj
        .get("leaf_encoding")
        .and_then(|v| v.as_str())
        .unwrap_or("text");
    let mut leaves = Vec::with_capacity(raw.len());
    for (i, v) in raw.iter().enumerate() {
        let s = v.as_str().ok_or_else(|| {
            failed(format!("sc.sign: leaves[{i}] is not a string"))
        })?;
        match encoding {
            "text" => leaves.push(s.as_bytes().to_vec()),
            "hex" => {
                let bytes = unhex(s).ok_or_else(|| {
                    failed(format!("sc.sign: leaves[{i}] is not valid hex"))
                })?;
                leaves.push(bytes);
            }
            other => {
                return Err(failed(format!(
                    "sc.sign: unknown leaf_encoding {other:?} (want \"text\" or \"hex\")"
                )));
            }
        }
    }
    Ok(leaves)
}

fn sign(
    ctx: &CallContext,
    host: &dyn HostRef,
    organelle: &SignedCheckpoints,
    input: &Value,
) -> Result<Value, OrganelleError> {
    if !ctx.has(CAP_ETL_WRITE) {
        return Err(crate::common::denied(format!(
            "caller {} lacks capability {CAP_ETL_WRITE:?} for op \"sign\"",
            ctx.caller
        )));
    }
    let obj = as_object(input, "sc.sign")?;
    let checkpoint_id = obj
        .get("checkpoint_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| failed("sc.sign: missing or non-string field \"checkpoint_id\""))?;
    check_file_name(checkpoint_id, "sc.sign: checkpoint_id")?;
    let leaves = parse_leaves(obj)?;
    let leaf_index = crate::common::opt_usize(obj, "leaf_index").unwrap_or(0);
    if leaf_index >= leaves.len() {
        return Err(failed(format!(
            "sc.sign: leaf_index {leaf_index} out of range for {} leaves",
            leaves.len()
        )));
    }
    let tree = MerkleTree::new(&leaves);
    let root = tree.root_hex();
    let proof = tree.proof(leaf_index).ok_or_else(|| {
        failed(format!("sc.sign: no inclusion proof for leaf {leaf_index}"))
    })?;
    let checkpoint = serde_json::json!({
        "checkpoint_id": checkpoint_id,
        "leaf_count": leaves.len(),
        "leaves": leaves.iter().map(|l| hex_encode(l)).collect::<Vec<_>>(),
        "root": root,
        "created_at": chrono::Utc::now().timestamp(),
    });
    let path = organelle.checkpoint_path(checkpoint_id);
    let approved = host.approve_write_path(path.to_str().unwrap_or_default())?;
    if let Some(parent) = approved.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| failed(format!("sc.sign: create checkpoint dir: {e}")))?;
    }
    let text = serde_json::to_string_pretty(&checkpoint)
        .map_err(|e| failed(format!("sc.sign: serialize checkpoint: {e}")))?;
    std::fs::write(&approved, &text)
        .map_err(|e| failed(format!("sc.sign: write checkpoint: {e}")))?;
    // Real Ed25519 signature over the checkpoint file's exact bytes.
    let record = pl::wsign::sign_file(
        approved.to_str().unwrap_or_default(),
        &format!("etl-native checkpoint {checkpoint_id}"),
    )
    .map_err(|e| failed(format!("sc.sign: wsign::sign_file failed: {e}")))?;
    Ok(serde_json::json!({
        "checkpoint_id": checkpoint_id,
        "root": root,
        "leaf_count": leaves.len(),
        "leaf_index": leaf_index,
        "inclusion_proof": proof,
        "key_id": record.key_id,
        "sha256": record.sha256,
        "sig_hex": record.sig_hex,
        "checkpoint_path": approved.to_string_lossy(),
    }))
}

fn verify(organelle: &SignedCheckpoints, input: &Value) -> Result<Value, OrganelleError> {
    let obj = as_object(input, "sc.verify")?;
    let checkpoint_id = obj
        .get("checkpoint_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| failed("sc.verify: missing or non-string field \"checkpoint_id\""))?;
    check_file_name(checkpoint_id, "sc.verify: checkpoint_id")?;
    let leaf_index = crate::common::opt_usize(obj, "leaf_index").unwrap_or(0);
    let path = organelle.checkpoint_path(checkpoint_id);
    if !path.exists() {
        return Err(failed(format!(
            "sc.verify: no checkpoint with id {checkpoint_id:?}"
        )));
    }
    let text = std::fs::read_to_string(&path)
        .map_err(|e| failed(format!("sc.verify: read checkpoint: {e}")))?;
    let checkpoint: Value = serde_json::from_str(&text)
        .map_err(|e| failed(format!("sc.verify: checkpoint is not valid JSON: {e}")))?;
    let stored_root = checkpoint["root"].as_str().unwrap_or("").to_string();
    let leaf_hexes = checkpoint["leaves"]
        .as_array()
        .ok_or_else(|| failed("sc.verify: checkpoint has no \"leaves\" array"))?;
    let mut leaves: Vec<Vec<u8>> = Vec::with_capacity(leaf_hexes.len());
    for (i, v) in leaf_hexes.iter().enumerate() {
        let s = v.as_str().ok_or_else(|| {
            failed(format!("sc.verify: leaves[{i}] is not a string"))
        })?;
        leaves.push(unhex(s).ok_or_else(|| {
            failed(format!("sc.verify: leaves[{i}] is not valid hex"))
        })?);
    }
    if leaf_index >= leaves.len() {
        return Err(failed(format!(
            "sc.verify: leaf_index {leaf_index} out of range for {} leaves",
            leaves.len()
        )));
    }
    // Root recomputation from the stored leaves.
    let tree = MerkleTree::new(&leaves);
    let recomputed_root = tree.root_hex();
    let root_valid = recomputed_root == stored_root;
    // Inclusion proof for the requested leaf, checked against the
    // STORED root (a proof against the recomputed root would be
    // circular when the leaves were tampered).
    let proof = tree.proof(leaf_index).unwrap_or_default();
    let proof_valid = MerkleTree::verify_proof(&leaves[leaf_index], &proof, &stored_root);
    // Detached Ed25519 signature verification against the published key.
    let signature_valid =
        pl::wsign::verify_file(path.to_str().unwrap_or_default(), None, None).is_ok();
    Ok(serde_json::json!({
        "checkpoint_id": checkpoint_id,
        "leaf_count": leaves.len(),
        "leaf_index": leaf_index,
        "stored_root": stored_root,
        "recomputed_root": recomputed_root,
        "root_valid": root_valid,
        "proof_valid": proof_valid,
        "signature_valid": signature_valid,
        "verified": root_valid && proof_valid && signature_valid,
    }))
}

impl Organelle for SignedCheckpoints {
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
            "sign" => sign(ctx, host, self, &input),
            "verify" => verify(self, &input),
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
    use crate::merkle::ProofStep;
    use std::sync::Arc;

    fn setup(tag: &str) -> (Arc<organelle_host::Host>, PathBuf) {
        let (host, dir) = test_host(tag);
        host.register(Arc::new(SignedCheckpoints::new(dir.clone())))
            .unwrap();
        (host, dir)
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&SignedCheckpoints::manifest());
    }

    #[test]
    fn sign_produces_real_ed25519_signature() {
        let (host, dir) = setup("wo135");
        let out = host
            .call(
                &flow_ctx(),
                CODON,
                "sign",
                serde_json::json!({
                    "checkpoint_id": "ckpt-1",
                    "leaves": ["alpha", "beta", "gamma", "delta", "epsilon"],
                    "leaf_index": 2,
                }),
            )
            .expect("sign")
            .output;
        // Root is a 64-hex SHA-256; the signature is a 128-hex Ed25519
        // signature (64 bytes) — NOT a SHA-256 of the input.
        assert_eq!(out["root"].as_str().unwrap().len(), 64);
        let sig = out["sig_hex"].as_str().unwrap();
        assert_eq!(sig.len(), 128, "Ed25519 signature is 64 bytes");
        let checkpoint_bytes =
            std::fs::read(dir.join(CHECKPOINT_DIR).join("ckpt-1.json")).unwrap();
        let input_hash = crate::common::sha256_hex(&checkpoint_bytes);
        assert_ne!(sig, input_hash, "signature must not be sha256-of-input (the old fake)");
        assert_eq!(out["sha256"], input_hash);
        assert_eq!(out["key_id"].as_str().unwrap().len(), 16);
        // Independent verification through the library, outside the op.
        let path = dir.join(CHECKPOINT_DIR).join("ckpt-1.json");
        pl::wsign::verify_file(path.to_str().unwrap(), None, None)
            .expect("pl::wsign::verify_file must accept the real signature");
        // The inclusion proof verifies against the root.
        let proof: Vec<ProofStep> =
            serde_json::from_value(out["inclusion_proof"].clone()).unwrap();
        assert!(MerkleTree::verify_proof(
            b"gamma",
            &proof,
            out["root"].as_str().unwrap()
        ));
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
    }

    #[test]
    fn verify_accepts_good_checkpoint() {
        let (host, dir) = setup("wo135verify");
        host.call(
            &flow_ctx(),
            CODON,
            "sign",
            serde_json::json!({"checkpoint_id": "c-good", "leaves": ["one", "two", "three"]}),
        )
        .unwrap();
        let out = host
            .call(&read_ctx(), CODON, "verify", serde_json::json!({"checkpoint_id": "c-good"}))
            .expect("verify")
            .output;
        assert_eq!(out["verified"], true);
        assert_eq!(out["root_valid"], true);
        assert_eq!(out["proof_valid"], true);
        assert_eq!(out["signature_valid"], true);
        cleanup(&dir);
    }

    #[test]
    fn tampered_checkpoint_fails_root_and_signature() {
        let (host, dir) = setup("wo135tamper");
        host.call(
            &flow_ctx(),
            CODON,
            "sign",
            serde_json::json!({"checkpoint_id": "c-tamper", "leaves": ["one", "two"]}),
        )
        .unwrap();
        // Rewrite the checkpoint with a swapped leaf (still valid JSON).
        let path = dir.join(CHECKPOINT_DIR).join("c-tamper.json");
        let mut doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        doc["leaves"][0] = serde_json::json!(hex_encode(b"EVIL"));
        std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
        let out = host
            .call(&read_ctx(), CODON, "verify", serde_json::json!({"checkpoint_id": "c-tamper"}))
            .expect("verify")
            .output;
        assert_eq!(out["verified"], false);
        assert_eq!(out["root_valid"], false);
        assert_eq!(out["signature_valid"], false);
        cleanup(&dir);
    }

    #[test]
    fn hex_leaves_and_single_leaf_work() {
        let (host, dir) = setup("wo135hex");
        let out = host
            .call(
                &flow_ctx(),
                CODON,
                "sign",
                serde_json::json!({
                    "checkpoint_id": "c-hex",
                    "leaves": ["00ff10", "abcd"],
                    "leaf_encoding": "hex",
                }),
            )
            .expect("sign")
            .output;
        assert_eq!(out["leaf_count"], 2);
        let single = host
            .call(
                &flow_ctx(),
                CODON,
                "sign",
                serde_json::json!({"checkpoint_id": "c-one", "leaves": ["solo"]}),
            )
            .expect("sign")
            .output;
        assert_eq!(single["inclusion_proof"].as_array().unwrap().len(), 0);
        let v = host
            .call(&read_ctx(), CODON, "verify", serde_json::json!({"checkpoint_id": "c-one"}))
            .unwrap()
            .output;
        assert_eq!(v["verified"], true);
        cleanup(&dir);
    }

    #[test]
    fn sign_denied_without_capability_and_bad_inputs_rejected() {
        let (host, dir) = setup("wo135deny");
        let denied = host.call(
            &read_ctx(),
            CODON,
            "sign",
            serde_json::json!({"checkpoint_id": "c1", "leaves": ["a"]}),
        );
        assert!(denied.is_err(), "sign without etl.write must deny");
        // Traversal in the checkpoint id is rejected.
        let bad = host.call(
            &flow_ctx(),
            CODON,
            "sign",
            serde_json::json!({"checkpoint_id": "../escape", "leaves": ["a"]}),
        );
        assert!(bad.is_err());
        // Empty leaves rejected.
        let empty = host.call(
            &flow_ctx(),
            CODON,
            "sign",
            serde_json::json!({"checkpoint_id": "c1", "leaves": []}),
        );
        assert!(empty.is_err());
        // Unknown checkpoint verify errors.
        let missing = host.call(
            &read_ctx(),
            CODON,
            "verify",
            serde_json::json!({"checkpoint_id": "nope"}),
        );
        assert!(missing.is_err());
        cleanup(&dir);
    }
}
