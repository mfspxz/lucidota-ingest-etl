//! Minimal `krx-core` for the etl-scaffold workspace.
//!
//! The full `krx-core` lives in krampus-express; this shim exists so the
//! compute repo builds standalone (no cross-repo path deps, which would
//! break a public FOSS build). It exposes exactly the API surface the
//! scaffold consumes:
//!
//! - [`receipt::content_hash`]: blake2b-256 hex digest, the shared
//!   content-addressing primitive (first 32 bytes of the blake2b-512
//!   output, lowercase hex — same construction as the canonical crate).

use blake2::{Blake2b512, Digest};
use std::fmt::Write as _;

pub mod receipt {
    use super::*;

    /// blake2b-256 hex digest of `bytes`.
    pub fn content_hash(bytes: &[u8]) -> String {
        let mut h = Blake2b512::new();
        h.update(bytes);
        let out = h.finalize();
        // blake2b-256 = first 32 bytes of the 64-byte output
        let mut s = String::with_capacity(64);
        for b in &out[..32] {
            write!(s, "{b:02x}").expect("write to String cannot fail");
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
}
