//! A real Merkle tree over SHA-256 (WO-135): domain-separated leaf and
//! node hashes, odd nodes promoted unchanged (no duplication — the
//! promotion rule is part of the documented construction), inclusion
//! proofs verified by recomputation.
//!
//! Construction:
//! * leaf hash = SHA256(0x00 || leaf bytes)
//! * node hash = SHA256(0x01 || left || right)
//! * an odd layer's last node is promoted to the next layer unchanged
//! * the empty tree's root is SHA256 of the empty string
//! * a one-leaf tree's root is that leaf's hash

use sha2::{Digest, Sha256};

pub fn leaf_hash(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update([0x00u8]);
    h.update(data);
    h.finalize().into()
}

pub fn node_hash(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update([0x01u8]);
    h.update(left);
    h.update(right);
    h.finalize().into()
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn unhex(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let b = s.as_bytes();
    for i in (0..b.len()).step_by(2) {
        let hi = (b[i] as char).to_digit(16)?;
        let lo = (b[i + 1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

/// One inclusion-proof step: the sibling hash and whether the sibling
/// sits on the left (i.e. the prover's node is the right child).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ProofStep {
    pub sibling: String,
    pub sibling_is_left: bool,
}

#[derive(Debug, Clone)]
pub struct MerkleTree {
    layers: Vec<Vec<[u8; 32]>>,
}

impl MerkleTree {
    pub fn new(leaves: &[Vec<u8>]) -> Self {
        let mut layers: Vec<Vec<[u8; 32]>> = Vec::new();
        let mut cur: Vec<[u8; 32]> = leaves.iter().map(|l| leaf_hash(l)).collect();
        layers.push(cur.clone());
        while cur.len() > 1 {
            let mut next: Vec<[u8; 32]> = Vec::with_capacity(cur.len().div_ceil(2));
            let mut i = 0;
            while i + 1 < cur.len() {
                next.push(node_hash(&cur[i], &cur[i + 1]));
                i += 2;
            }
            if i < cur.len() {
                // Odd node promoted unchanged.
                next.push(cur[i]);
            }
            layers.push(next.clone());
            cur = next;
        }
        MerkleTree { layers }
    }

    pub fn leaf_count(&self) -> usize {
        self.layers.first().map(|l| l.len()).unwrap_or(0)
    }

    pub fn root_hex(&self) -> String {
        match self.layers.last().and_then(|l| l.first()) {
            Some(r) => hex(r),
            None => hex(&Sha256::digest([])),
        }
    }

    /// Inclusion proof for leaf `index` (`None` when out of range).
    /// A promoted odd node contributes no step at that layer.
    pub fn proof(&self, mut index: usize) -> Option<Vec<ProofStep>> {
        if index >= self.leaf_count() {
            return None;
        }
        let mut steps = Vec::new();
        for layer in &self.layers[..self.layers.len().saturating_sub(1)] {
            if layer.len() == 1 {
                break;
            }
            if index % 2 == 0 {
                if index + 1 < layer.len() {
                    steps.push(ProofStep {
                        sibling: hex(&layer[index + 1]),
                        sibling_is_left: false,
                    });
                }
                // else: promoted odd node, no step.
            } else {
                steps.push(ProofStep {
                    sibling: hex(&layer[index - 1]),
                    sibling_is_left: true,
                });
            }
            index /= 2;
        }
        Some(steps)
    }

    /// Verify an inclusion proof by recomputation. Returns false on
    /// any malformed step (bad hex, wrong length) or root mismatch.
    pub fn verify_proof(leaf_data: &[u8], proof: &[ProofStep], root_hex: &str) -> bool {
        let mut cur = leaf_hash(leaf_data);
        for step in proof {
            let sib = match unhex(&step.sibling) {
                Some(v) if v.len() == 32 => {
                    let mut a = [0u8; 32];
                    a.copy_from_slice(&v);
                    a
                }
                _ => return false,
            };
            cur = if step.sibling_is_left {
                node_hash(&sib, &cur)
            } else {
                node_hash(&cur, &sib)
            };
        }
        hex(&cur) == root_hex
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_tree_root_is_sha256_empty() {
        let t = MerkleTree::new(&[]);
        assert_eq!(t.leaf_count(), 0);
        assert_eq!(t.root_hex(), hex(&Sha256::digest([])));
        assert!(t.proof(0).is_none());
    }

    #[test]
    fn single_leaf_root_is_leaf_hash() {
        let t = MerkleTree::new(&[b"only".to_vec()]);
        assert_eq!(t.root_hex(), hex(&leaf_hash(b"only")));
        assert_eq!(t.proof(0).unwrap(), vec![]);
        assert!(MerkleTree::verify_proof(b"only", &[], &t.root_hex()));
    }

    #[test]
    fn proofs_verify_for_five_leaves_and_tamper_fails() {
        let leaves: Vec<Vec<u8>> = (0..5).map(|i| format!("leaf-{i}").into_bytes()).collect();
        let t = MerkleTree::new(&leaves);
        let root = t.root_hex();
        assert_eq!(root.len(), 64);
        for (i, leaf) in leaves.iter().enumerate() {
            let proof = t.proof(i).expect("proof");
            assert!(MerkleTree::verify_proof(leaf, &proof, &root), "leaf {i}");
            assert!(!MerkleTree::verify_proof(b"tampered", &proof, &root));
        }
        // A proof for leaf 0 does not verify leaf 1.
        let p0 = t.proof(0).unwrap();
        assert!(!MerkleTree::verify_proof(&leaves[1], &p0, &root));
        assert!(t.proof(5).is_none());
    }

    #[test]
    fn root_changes_when_any_leaf_changes() {
        let a = MerkleTree::new(&[b"a".to_vec(), b"b".to_vec()]);
        let b = MerkleTree::new(&[b"a".to_vec(), b"c".to_vec()]);
        assert_ne!(a.root_hex(), b.root_hex());
    }

    #[test]
    fn malformed_proof_step_fails() {
        let t = MerkleTree::new(&[b"a".to_vec(), b"b".to_vec()]);
        let bad = vec![ProofStep {
            sibling: "zz".to_string(),
            sibling_is_left: false,
        }];
        assert!(!MerkleTree::verify_proof(b"a", &bad, &t.root_hex()));
    }
}
