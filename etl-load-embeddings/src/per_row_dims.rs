//! Per-row dims rule (WO-FB9-U1).
//!
//! The ONLY dims source is the row itself: dims = the row's own embedding
//! vector length, validated against the provider-table expected dims for
//! the row's model. The model.json `dims` field is NEVER an input here —
//! `dims_for_row` takes no header argument at all.
//!
//! The expected-dims table below is verbatim from the canonical provider
//! table ([`crate::config::provider_table`]); the test
//! `expected_dims_match_provider_table` pins every entry to it, so the
//! two cannot drift. Model strings are verbatim; no dims value is derived
//! by string surgery or read from any header.
//!
//! Adaptation note (WO-FB9 dependency header): the factory assembly's
//! `LoadReport`/`LoadedRow` shapes are minimal stand-ins, not this
//! crate's real [`crate::load::LoadReport`]. `load_report_dims` therefore
//! takes the loaded (model, dims) pairs directly — the caller passes the
//! rows it inserted (or the DB rows it audited) — instead of a
//! non-existent `report.loaded` field.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Expected dims table — verbatim from the provider table (WO-FB3 U1 +
/// WO-FB7 U1 + WO-FB6 U3). This is the SINGLE source of expected dims.
pub const EXPECTED_DIMS_TABLE: &[(&str, usize)] = &[
    ("gemini-embedding-001", 3072),
    ("mistral-embed", 1024),
    ("embed-english-v3.0", 1024),
    ("nvidia/nemotron-3.5-embed-1b", 2048),
    ("nvidia/nemotron-3-embed-1b", 2048),
    ("@cf/baai/bge-m3", 1024),
    ("@cf/baai/bge-large-en-v1.5", 1024),
    ("@cf/qwen/qwen3-embedding-0.6b", 1024),
    ("@cf/baai/bge-base-en-v1.5", 768),
    ("@cf/baai/bge-small-en-v1.5", 384),
];

/// Look up the expected dims for a model from the provider table.
pub fn expected_dims_for_model(model: &str) -> Option<usize> {
    EXPECTED_DIMS_TABLE
        .iter()
        .find(|(m, _)| *m == model)
        .map(|(_, d)| *d)
}

/// Error type for dims resolution.
#[derive(Debug, thiserror::Error)]
pub enum DimsError {
    #[error("unknown model: {0}")]
    UnknownModel(String),
    #[error("dims mismatch for model {model}: expected {expected}, actual {actual}")]
    Mismatch {
        model: String,
        expected: usize,
        actual: usize,
    },
}

/// A row rejected because its vector length disagrees with its model's
/// expected dims (or with its own explicit `"dims"` field, if present).
/// Never deduped: it appears in `rejected_dims_mismatch`, never in
/// dropped/replaced/skipped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedRow {
    pub chunk_id: String,
    pub line: usize,
    pub model: String,
    pub expected: usize,
    pub actual: usize,
}

/// The row's own vector length, validated against the provider-table
/// expected dims for its model. The model.json `dims` field is NEVER an
/// input to this function — it takes no header argument at all.
pub fn dims_for_row(model: &str, vector_len: usize) -> Result<usize, DimsError> {
    let expected = expected_dims_for_model(model)
        .ok_or_else(|| DimsError::UnknownModel(model.to_string()))?;
    if vector_len != expected {
        return Err(DimsError::Mismatch {
            model: model.to_string(),
            expected,
            actual: vector_len,
        });
    }
    Ok(vector_len)
}

/// Explicit `"dims"` field check (WO-FB9-U1(d), forward-compat): if a
/// row carries an explicit `"dims"` field, it is a claim the row must
/// satisfy — it must equal the vector length, never a source the loader
/// trusts over the vector. Returns `Some((claimed, actual))` on
/// disagreement.
pub fn explicit_dims_mismatch(
    vector_len: usize,
    explicit_dims: Option<u64>,
) -> Option<(usize, usize)> {
    match explicit_dims {
        Some(claimed) if claimed as usize != vector_len => {
            Some((claimed as usize, vector_len))
        }
        _ => None,
    }
}

/// Audit helper: exactly one distinct dims value per model on a clean
/// load. Takes the loaded (model, dims) pairs — from the rows the load
/// inserted, or from a DB audit query over the loaded set.
pub fn load_report_dims(loaded: &[(String, usize)]) -> HashMap<String, Vec<usize>> {
    let mut out: HashMap<String, Vec<usize>> = HashMap::new();
    for (model, dims) in loaded {
        let entry = out.entry(model.clone()).or_default();
        if !entry.contains(dims) {
            entry.push(*dims);
        }
    }
    for v in out.values_mut() {
        v.sort_unstable();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::provider_table;

    #[test]
    fn expected_dims_table_is_verbatim() {
        assert_eq!(expected_dims_for_model("gemini-embedding-001"), Some(3072));
        assert_eq!(expected_dims_for_model("mistral-embed"), Some(1024));
        assert_eq!(expected_dims_for_model("embed-english-v3.0"), Some(1024));
        assert_eq!(
            expected_dims_for_model("nvidia/nemotron-3.5-embed-1b"),
            Some(2048)
        );
        assert_eq!(
            expected_dims_for_model("nvidia/nemotron-3-embed-1b"),
            Some(2048)
        );
        assert_eq!(expected_dims_for_model("@cf/baai/bge-m3"), Some(1024));
        assert_eq!(
            expected_dims_for_model("@cf/baai/bge-large-en-v1.5"),
            Some(1024)
        );
        assert_eq!(
            expected_dims_for_model("@cf/qwen/qwen3-embedding-0.6b"),
            Some(1024)
        );
        assert_eq!(
            expected_dims_for_model("@cf/baai/bge-base-en-v1.5"),
            Some(768)
        );
        assert_eq!(
            expected_dims_for_model("@cf/baai/bge-small-en-v1.5"),
            Some(384)
        );
        assert_eq!(expected_dims_for_model("unknown-model"), None);
    }

    #[test]
    fn expected_dims_match_provider_table() {
        // The table above is pinned to the canonical provider table —
        // the single source. Any drift fails here, not in a load.
        let table = provider_table();
        assert_eq!(table.len(), EXPECTED_DIMS_TABLE.len());
        for entry in &table {
            assert_eq!(
                expected_dims_for_model(&entry.model),
                Some(entry.dims),
                "dims table drift for {}",
                entry.model
            );
            assert_eq!(entry.blob_bytes, entry.dims * 4, "blob_bytes drift");
        }
    }

    #[test]
    fn dims_for_row_accepts_matching_length() {
        assert_eq!(dims_for_row("gemini-embedding-001", 3072).unwrap(), 3072);
        assert_eq!(dims_for_row("mistral-embed", 1024).unwrap(), 1024);
        assert_eq!(dims_for_row("@cf/baai/bge-base-en-v1.5", 768).unwrap(), 768);
        assert_eq!(
            dims_for_row("@cf/baai/bge-small-en-v1.5", 384).unwrap(),
            384
        );
    }

    #[test]
    fn dims_for_row_rejects_mismatch() {
        match dims_for_row("gemini-embedding-001", 1024) {
            Err(DimsError::Mismatch {
                model,
                expected,
                actual,
            }) => {
                assert_eq!(model, "gemini-embedding-001");
                assert_eq!(expected, 3072);
                assert_eq!(actual, 1024);
            }
            other => panic!("expected mismatch, got {other:?}"),
        }
        match dims_for_row("mistral-embed", 3072) {
            Err(DimsError::Mismatch {
                expected, actual, ..
            }) => {
                assert_eq!(expected, 1024);
                assert_eq!(actual, 3072);
            }
            other => panic!("expected mismatch, got {other:?}"),
        }
    }

    #[test]
    fn dims_for_row_rejects_unknown_model() {
        match dims_for_row("not-a-model", 1024) {
            Err(DimsError::UnknownModel(m)) => assert_eq!(m, "not-a-model"),
            other => panic!("expected unknown model, got {other:?}"),
        }
    }

    #[test]
    fn load_report_dims_audit_helper() {
        let loaded = vec![
            ("gemini-embedding-001".to_string(), 3072),
            ("gemini-embedding-001".to_string(), 3072),
            ("mistral-embed".to_string(), 1024),
        ];
        let dims = load_report_dims(&loaded);
        assert_eq!(dims.get("gemini-embedding-001"), Some(&vec![3072]));
        assert_eq!(dims.get("mistral-embed"), Some(&vec![1024]));
    }

    #[test]
    fn load_report_dims_flags_multiple_distinct() {
        let loaded = vec![
            ("mistral-embed".to_string(), 1024),
            ("mistral-embed".to_string(), 3072),
        ];
        let dims = load_report_dims(&loaded);
        assert_eq!(dims.get("mistral-embed"), Some(&vec![1024, 3072]));
    }

    /// WO-FB9-U1(b): crate-source grep test — the loader NEVER reads
    /// dims from a model file. The model-file reader (provenance.rs)
    /// contains no `"dims"` literal at all, `ModelFileContent` parses
    /// ONLY `model`, and the only `.get("dims")` reads in load.rs are
    /// on the ROW json value `v` (the U1(d) explicit-field check).
    #[test]
    fn no_model_file_dims_reads_in_crate() {
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let src = std::path::Path::new(&manifest_dir).join("src");

        let prov = std::fs::read_to_string(src.join("provenance.rs")).unwrap();
        assert_eq!(
            prov.matches("\"dims\"").count(),
            0,
            "provenance.rs (model-file reader) must never mention \"dims\""
        );
        let start = prov
            .find("struct ModelFileContent")
            .expect("ModelFileContent struct");
        let block = &prov[start..prov[start..].find('}').unwrap() + start];
        assert!(block.contains("model: String"), "{}", block);
        assert!(!block.contains("dims"), "{}", block);

        let load = std::fs::read_to_string(src.join("load.rs")).unwrap();
        let gets = load.matches(".get(\"dims\")").count();
        let row_gets = load.matches("v.get(\"dims\")").count();
        assert_eq!(gets, 2, "exactly two .get(\"dims\") reads in load.rs");
        assert_eq!(
            row_gets, gets,
            "every dims read in load.rs must be on the row value v"
        );
    }
}
