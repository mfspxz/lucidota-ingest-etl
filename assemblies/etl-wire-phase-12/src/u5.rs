use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// A single receipt in a hash chain.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Receipt {
    pub id: String,
    pub payload: String,
    pub prev_hash: String,
    pub hash: String,
}

/// The verification report emitted by the organelle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationReport {
    pub ok: bool,
    pub count: usize,
    pub reason: Option<String>,
}

fn compute_hash(id: &str, payload: &str, prev_hash: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(id.as_bytes());
    hasher.update(b"|");
    hasher.update(payload.as_bytes());
    hasher.update(b"|");
    hasher.update(prev_hash.as_bytes());
    hex::encode(hasher.finalize())
}

/// Verify a chain of receipts by recomputation. Never trusts stored hashes.
fn verify_chain(receipts: &[Receipt]) -> VerificationReport {
    let mut prev = String::new();
    for (i, r) in receipts.iter().enumerate() {
        if r.prev_hash != prev {
            return VerificationReport {
                ok: false,
                count: i,
                reason: Some(format!("prev_hash mismatch at index {}", i)),
            };
        }
        let recomputed = compute_hash(&r.id, &r.payload, &r.prev_hash);
        if recomputed != r.hash {
            return VerificationReport {
                ok: false,
                count: i,
                reason: Some(format!("hash mismatch at index {}", i)),
            };
        }
        prev = recomputed;
    }
    VerificationReport {
        ok: true,
        count: receipts.len(),
        reason: None,
    }
}

/// ReceiptVerification: WO-134 (wiring): re-implement the accepted WO-134 ReceiptVerification as a typed organelle with input %global:Text and output %global:Text. Receipt verification: hash-chained receipts verify by recomputation (hashes recomputed, never trusted); a broken chain fails closed. [REUSE] REUSE proof-ledger verification: typed interface only; Phase B adopts the ledger's verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReceiptVerification;

impl Organelle for ReceiptVerification {
    fn name(&self) -> &str {
        "receipt-verification"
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
                "expected 1 input, got {}",
                inputs.len()
            )));
        }
        let text = inputs[0]
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        let receipts: Vec<Receipt> = serde_json::from_str(text)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("invalid receipt JSON: {}", e)))?;

        let report = verify_chain(&receipts);
        let out = serde_json::to_string(&report)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize report: {}", e)))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(out),
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_chain(payloads: &[&str]) -> Vec<Receipt> {
        let mut out = Vec::new();
        let mut prev = String::new();
        for (i, p) in payloads.iter().enumerate() {
            let id = format!("r{}", i);
            let h = compute_hash(&id, p, &prev);
            out.push(Receipt {
                id,
                payload: p.to_string(),
                prev_hash: prev.clone(),
                hash: h.clone(),
            });
            prev = h;
        }
        out
    }

    fn run(text: &str) -> VerificationReport {
        let o = ReceiptVerification;
        let inputs = vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(text),
        )];
        let outs = o.execute(&inputs).unwrap();
        assert_eq!(outs.len(), 1);
        let s = outs[0].data.as_str().unwrap();
        serde_json::from_str(s).unwrap()
    }

    #[test]
    fn membrane_smoke() {
        let o = ReceiptVerification;
        let _ = (o.name(), o.layer(), o.mutation_class());
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn valid_chain_verifies() {
        let chain = make_chain(&["a", "b", "c"]);
        let text = serde_json::to_string(&chain).unwrap();
        let r = run(&text);
        assert!(r.ok);
        assert_eq!(r.count, 3);
        assert!(r.reason.is_none());
    }

    #[test]
    fn empty_chain_verifies() {
        let r = run("[]");
        assert!(r.ok);
        assert_eq!(r.count, 0);
    }

    #[test]
    fn tampered_payload_fails_closed() {
        let mut chain = make_chain(&["a", "b", "c"]);
        chain[1].payload = "tampered".to_string();
        let text = serde_json::to_string(&chain).unwrap();
        let r = run(&text);
        assert!(!r.ok);
        assert_eq!(r.count, 1);
        assert!(r.reason.unwrap().contains("hash mismatch"));
    }

    #[test]
    fn tampered_hash_fails_closed() {
        let mut chain = make_chain(&["a", "b"]);
        chain[0].hash = "deadbeef".to_string();
        let text = serde_json::to_string(&chain).unwrap();
        let r = run(&text);
        assert!(!r.ok);
        assert_eq!(r.count, 0);
    }

    #[test]
    fn broken_prev_link_fails_closed() {
        let mut chain = make_chain(&["a", "b", "c"]);
        chain[2].prev_hash = "wrong".to_string();
        let text = serde_json::to_string(&chain).unwrap();
        let r = run(&text);
        assert!(!r.ok);
        assert_eq!(r.count, 2);
        assert!(r.reason.unwrap().contains("prev_hash mismatch"));
    }

    #[test]
    fn invalid_json_fails() {
        let o = ReceiptVerification;
        let inputs = vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!("not json"),
        )];
        assert!(o.execute(&inputs).is_err());
    }

    #[test]
    fn wrong_input_count_rejected() {
        let o = ReceiptVerification;
        assert!(o.execute(&[]).is_err());
    }
}