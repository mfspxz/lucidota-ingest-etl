//! Content-addressing primitive: blake2b-256 hex digest.
//!
//! Folded in from the `ingest-core` crate (chimney-10x lane A3): that
//! crate held exactly one 11-line function used only by this crate, so
//! it lives here now. The construction is unchanged — first 32 bytes
//! of the blake2b-512 output, lowercase hex — same as the canonical
//! `krx_core::receipt::content_hash` in krampus-express.

use blake2::{Blake2b512, Digest};

/// blake2b-256 hex digest of `bytes`.
pub fn content_hash(bytes: &[u8]) -> String {
    let mut h = Blake2b512::new();
    h.update(bytes);
    let out = h.finalize();
    // blake2b-256 = first 32 bytes of the 64-byte output. Written with
    // push_str, not `write!` (C9): formatting into a String is
    // infallible, so there is no Result to unwrap in the first place.
    let mut s = String::with_capacity(64);
    for b in &out[..32] {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_hash_is_64_hex_chars() {
        let h = content_hash(b"hello");
        assert_eq!(h.len(), 64);
        assert!(h.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn content_hash_deterministic_and_avalanche() {
        assert_eq!(content_hash(b"abc"), content_hash(b"abc"));
        assert_ne!(content_hash(b"abc"), content_hash(b"abd"));
    }

    #[test]
    fn content_hash_test_vector() {
        // Construction (same as the canonical crate): first 32 bytes of
        // the blake2b-512("") digest, NOT the official blake2b-256 vector.
        assert_eq!(
            content_hash(b""),
            "786a02f742015903c6c6fd852552d272912f4740e15847618a86e217f71f5419"
        );
    }
}
