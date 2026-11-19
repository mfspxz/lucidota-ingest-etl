//! Vector byte layout and query-vector file loading.
//!
//! Stored embeddings are little-endian f32 BLOBs — the same packing
//! the loader writes (`pack_f32_le`, `<{dims}f`). The query vector
//! comes from a FILE (JSON array of numbers), never from a live
//! embed call: retrieval is local-only, no provider calls. The
//! operator embeds the query out of band (any embedder, any model)
//! and hands this crate the resulting vector.

use crate::error::RetrieveError;
use std::path::Path;

/// Hard cap on the query-vector file (C2 bounded reads). A 3072-dim
/// f32 vector as JSON text is ~30 KB; 16 MiB is ~500x headroom and
/// still cannot OOM the loader.
pub const MAX_VECTOR_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Pack f32s little-endian — the loader's `<{dims}f` layout.
pub fn pack_f32_le(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Unpack a little-endian f32 BLOB. Fails closed on a length that is
/// not a multiple of 4 or not the expected dimension, and on any
/// non-finite component — a corrupt stored vector is an error naming
/// the chunk, never a silently dropped row.
pub fn unpack_f32_le(
    blob: &[u8],
    dims: usize,
    chunk_id: &str,
) -> Result<Vec<f32>, RetrieveError> {
    let expected = dims * 4;
    if blob.len() != expected {
        return Err(RetrieveError::BadStoredVector {
            chunk_id: chunk_id.to_string(),
            bytes: blob.len(),
            expected,
            dims,
        });
    }
    let mut out = Vec::with_capacity(dims);
    for (i, word) in blob.chunks_exact(4).enumerate() {
        let v = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        if !v.is_finite() {
            return Err(RetrieveError::NonFiniteStoredVector {
                chunk_id: chunk_id.to_string(),
                position: i,
            });
        }
        out.push(v);
    }
    Ok(out)
}

/// Euclidean (L2) distance — the same metric vec0's `distance`
/// column reports (verified: vec0 returns sqrt of the sum of
/// squares, not the squared distance). Accumulated in f32 in
/// element order, matching vec0's scalar path, so brute-force
/// ordering agrees with index ordering.
///
/// Precondition: `a` and `b` have equal length. Both call sites
/// enforce it — the query vector is dimension-checked against the
/// selection in `retrieve()`, and stored vectors are unpacked to
/// exactly `sel.dimensions` — so the zip below can never truncate.
/// (No assert here: the production run path is panic-free by
/// lint, C9.)
pub fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    let mut acc: f32 = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = x - y;
        acc += d * d;
    }
    acc.sqrt()
}

/// Load a query embedding from a file: a JSON array of numbers.
/// Bounded read (16 MiB cap), strict parse: the top level must be
/// an array, every element a finite number. The file is the ONLY
/// way a query vector enters retrieval — there is no embed call
/// anywhere in this crate.
pub fn load_query_vector(path: &Path) -> Result<Vec<f32>, RetrieveError> {
    let meta = std::fs::metadata(path).map_err(|source| RetrieveError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if meta.len() > MAX_VECTOR_FILE_BYTES {
        return Err(RetrieveError::VectorFileTooLarge {
            path: path.to_path_buf(),
            bytes: meta.len(),
            limit: MAX_VECTOR_FILE_BYTES,
        });
    }
    let bytes = std::fs::read(path).map_err(|source| RetrieveError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let value: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|source| RetrieveError::Json {
            path: path.to_path_buf(),
            source,
        })?;
    let arr = value.as_array().ok_or_else(|| RetrieveError::VectorFileNotArray {
        path: path.to_path_buf(),
    })?;
    if arr.is_empty() {
        return Err(RetrieveError::EmptyQueryVector);
    }
    let mut out = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        let Some(n) = v.as_f64() else {
            return Err(RetrieveError::VectorFileNotArray {
                path: path.to_path_buf(),
            });
        };
        let f = n as f32;
        if !f.is_finite() {
            return Err(RetrieveError::NonFiniteQueryVector { position: i });
        }
        out.push(f);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_round_trip() {
        let v = vec![0.1f32, -2.5, 0.0, 3.4028235e38];
        let packed = pack_f32_le(&v);
        assert_eq!(packed.len(), 16);
        let back = unpack_f32_le(&packed, 4, "c0").unwrap();
        assert_eq!(back, v);
    }

    #[test]
    fn unpack_rejects_wrong_length() {
        let err = unpack_f32_le(&[0u8; 12], 4, "c0").unwrap_err();
        assert!(matches!(err, RetrieveError::BadStoredVector { .. }));
        let err = unpack_f32_le(&[0u8; 15], 4, "c0").unwrap_err();
        assert!(matches!(err, RetrieveError::BadStoredVector { .. }));
    }

    #[test]
    fn unpack_rejects_non_finite() {
        let packed = pack_f32_le(&[1.0, f32::NAN, 0.0, 0.0]);
        let err = unpack_f32_le(&packed, 4, "c9").unwrap_err();
        assert!(matches!(
            err,
            RetrieveError::NonFiniteStoredVector {
                position: 1,
                ..
            }
        ));
    }

    #[test]
    fn l2_known_values() {
        assert_eq!(l2_distance(&[1.0, 0.0], &[1.0, 0.0]), 0.0);
        assert!((l2_distance(&[0.0, 0.0], &[3.0, 4.0]) - 5.0).abs() < 1e-6);
        assert!((l2_distance(&[1.0, 0.1, 0.0], &[1.0, 0.0, 0.0]) - 0.1).abs() < 1e-6);
    }

    #[test]
    fn load_query_vector_round_trip_and_rejects() {
        let dir = std::env::temp_dir().join(format!(
            "etl_retrieve_vec_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("good.json");
        std::fs::write(&good, "[0.1, -2, 3e2]").unwrap();
        assert_eq!(
            load_query_vector(&good).unwrap(),
            vec![0.1f32, -2.0, 300.0]
        );
        let bad = dir.join("bad.json");
        std::fs::write(&bad, "{\"vector\": [1]}").unwrap();
        assert!(matches!(
            load_query_vector(&bad).unwrap_err(),
            RetrieveError::VectorFileNotArray { .. }
        ));
        let empty = dir.join("empty.json");
        std::fs::write(&empty, "[]").unwrap();
        assert!(matches!(
            load_query_vector(&empty).unwrap_err(),
            RetrieveError::EmptyQueryVector
        ));
        let nan = dir.join("nan.json");
        std::fs::write(&nan, "[1e400]").unwrap();
        // Out-of-range JSON numbers fail closed at parse (serde_json
        // rejects them) — either way no non-finite vector gets in.
        assert!(matches!(
            load_query_vector(&nan).unwrap_err(),
            RetrieveError::Json { .. } | RetrieveError::NonFiniteQueryVector { .. }
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
