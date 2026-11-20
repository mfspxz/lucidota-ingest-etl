//! LanceDB mirror audit (CHIMNEY 10/10 Wave E, E3).
//!
//! Factory-built pure logic: organelle-factory job
//! `chimney-e3-lancedb`, unit u2 `LanceMirrorAudit` (assembly direct
//! test 29 passed / 0 failed, job-verified). The organelle membrane
//! (`Organelle` impl, name `lance-mirror-audit`) lives in that job's
//! assembly; this module is the pure audit the crate exposes as its
//! public verification API. It has NO in-crate caller: the expected
//! row set lives in SQLite, outside this crate — the caller passes
//! SQLite rows as `expected` and
//! [`LanceStore::scan_all`](crate::LanceStore::scan_all) output
//! (via `MirrorRow::from`) as `actual`.
//!
//! The mirror is rebuildable from SQLite; this is the verification
//! that a rebuild landed exactly: compare the authoritative SQLite
//! row set against the mirror row set and report the exact diff.
//! Row identity is `(chunk_id, model, config)` — the SQLite row
//! identity and the `merge_insert` upsert key. Duplicate keys fold
//! first-wins on both sides (documented, deterministic). Vector
//! equality is exact `f32 ==` (mirror rows are validated finite at
//! write, so NaN never appears). The chunk-id lists hold chunk ids
//! only (never vectors).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::store::StoredRow;

/// One mirror row, as audited: the SQLite row identity + its
/// vector + its version tag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirrorRow {
    pub chunk_id: String,
    pub vector: Vec<f32>,
    pub run_id: String,
    pub batch_index: u64,
    pub model: String,
    pub config: String,
    pub dims: usize,
}

impl From<&StoredRow> for MirrorRow {
    /// A row read back from the mirror, as an audit row — so
    /// [`LanceStore::scan_all`](crate::LanceStore::scan_all) output
    /// audits directly against the SQLite row set.
    fn from(row: &StoredRow) -> Self {
        Self {
            chunk_id: row.chunk_id.clone(),
            vector: row.vector.clone(),
            run_id: row.run_id.clone(),
            batch_index: row.batch_index,
            model: row.model.clone(),
            config: row.config.clone(),
            dims: row.dims,
        }
    }
}

/// The exact diff between the SQLite row set and the mirror row
/// set. All four lists are sorted by chunk id.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditReport {
    pub missing: Vec<String>,
    pub extra: Vec<String>,
    pub vector_mismatch: Vec<String>,
    pub tag_mismatch: Vec<String>,
    pub checked: usize,
}

impl AuditReport {
    /// True when the mirror matches SQLite exactly.
    pub fn is_clean(&self) -> bool {
        self.missing.is_empty()
            && self.extra.is_empty()
            && self.vector_mismatch.is_empty()
            && self.tag_mismatch.is_empty()
    }
}

/// Compare the authoritative row set (`expected`, from SQLite)
/// against the mirror row set (`actual`, from the store) and
/// report the exact diff.
pub fn audit(expected: &[MirrorRow], actual: &[MirrorRow]) -> AuditReport {
    fn key(r: &MirrorRow) -> (String, String, String) {
        (r.chunk_id.clone(), r.model.clone(), r.config.clone())
    }
    let mut want: BTreeMap<(String, String, String), &MirrorRow> = BTreeMap::new();
    for r in expected {
        want.entry(key(r)).or_insert(r);
    }
    let mut got: BTreeMap<(String, String, String), &MirrorRow> = BTreeMap::new();
    for r in actual {
        got.entry(key(r)).or_insert(r);
    }
    let mut missing = Vec::new();
    let mut extra = Vec::new();
    let mut vector_mismatch = Vec::new();
    let mut tag_mismatch = Vec::new();
    for (k, w) in &want {
        match got.get(k) {
            None => missing.push(k.0.clone()),
            Some(g) => {
                if g.vector != w.vector {
                    vector_mismatch.push(k.0.clone());
                }
                if g.run_id != w.run_id || g.batch_index != w.batch_index || g.dims != w.dims {
                    tag_mismatch.push(k.0.clone());
                }
            }
        }
    }
    for k in got.keys() {
        if !want.contains_key(k) {
            extra.push(k.0.clone());
        }
    }
    missing.sort();
    extra.sort();
    vector_mismatch.sort();
    tag_mismatch.sort();
    AuditReport {
        missing,
        extra,
        vector_mismatch,
        tag_mismatch,
        checked: want.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_row(
        chunk_id: &str,
        vector: Vec<f32>,
        run_id: &str,
        batch_index: u64,
        model: &str,
        config: &str,
        dims: usize,
    ) -> MirrorRow {
        MirrorRow {
            chunk_id: chunk_id.to_string(),
            vector,
            run_id: run_id.to_string(),
            batch_index,
            model: model.to_string(),
            config: config.to_string(),
            dims,
        }
    }

    #[test]
    fn audit_clean_identical_sets() {
        let expected = vec![
            make_row("c1", vec![1.0, 2.0], "r1", 0, "m1", "cfg1", 2),
            make_row("c2", vec![3.0, 4.0], "r1", 0, "m1", "cfg1", 2),
            make_row("c3", vec![5.0, 6.0], "r1", 0, "m1", "cfg1", 2),
        ];
        let actual = vec![
            make_row("c3", vec![5.0, 6.0], "r1", 0, "m1", "cfg1", 2),
            make_row("c1", vec![1.0, 2.0], "r1", 0, "m1", "cfg1", 2),
            make_row("c2", vec![3.0, 4.0], "r1", 0, "m1", "cfg1", 2),
        ];
        let report = audit(&expected, &actual);
        assert!(report.is_clean());
        assert_eq!(report.checked, 3);
    }

    #[test]
    fn audit_finds_missing() {
        let expected = vec![
            make_row("c1", vec![1.0], "r1", 0, "m1", "cfg1", 1),
            make_row("c2", vec![2.0], "r1", 0, "m1", "cfg1", 1),
        ];
        let actual = vec![make_row("c1", vec![1.0], "r1", 0, "m1", "cfg1", 1)];
        let report = audit(&expected, &actual);
        assert_eq!(report.missing, vec!["c2"]);
        assert!(report.extra.is_empty());
        assert!(report.vector_mismatch.is_empty());
        assert!(report.tag_mismatch.is_empty());
        assert_eq!(report.checked, 2);
    }

    #[test]
    fn audit_finds_extra() {
        let expected = vec![make_row("c1", vec![1.0], "r1", 0, "m1", "cfg1", 1)];
        let actual = vec![
            make_row("c1", vec![1.0], "r1", 0, "m1", "cfg1", 1),
            make_row("c9", vec![9.0], "r1", 0, "m1", "cfg1", 1),
        ];
        let report = audit(&expected, &actual);
        assert!(report.missing.is_empty());
        assert_eq!(report.extra, vec!["c9"]);
        assert!(report.vector_mismatch.is_empty());
        assert!(report.tag_mismatch.is_empty());
    }

    #[test]
    fn audit_finds_vector_mismatch() {
        let expected = vec![make_row("c1", vec![1.0, 2.0], "r1", 0, "m1", "cfg1", 2)];
        let actual = vec![make_row("c1", vec![1.0, 3.0], "r1", 0, "m1", "cfg1", 2)];
        let report = audit(&expected, &actual);
        assert!(report.missing.is_empty());
        assert!(report.extra.is_empty());
        assert_eq!(report.vector_mismatch, vec!["c1"]);
        assert!(report.tag_mismatch.is_empty());
    }

    #[test]
    fn audit_finds_tag_mismatch() {
        let expected = vec![make_row("c1", vec![1.0], "r1", 0, "m1", "cfg1", 1)];
        let actual = vec![make_row("c1", vec![1.0], "r2", 0, "m1", "cfg1", 1)];
        let report = audit(&expected, &actual);
        assert_eq!(report.tag_mismatch, vec!["c1"]);

        let expected = vec![make_row("c1", vec![1.0], "r1", 0, "m1", "cfg1", 1)];
        let actual = vec![make_row("c1", vec![1.0], "r1", 1, "m1", "cfg1", 1)];
        let report = audit(&expected, &actual);
        assert_eq!(report.tag_mismatch, vec!["c1"]);

        let expected = vec![make_row("c1", vec![1.0], "r1", 0, "m1", "cfg1", 1)];
        let actual = vec![make_row("c1", vec![1.0], "r1", 0, "m1", "cfg1", 2)];
        let report = audit(&expected, &actual);
        assert_eq!(report.tag_mismatch, vec!["c1"]);

        let expected = vec![make_row("c1", vec![1.0], "r1", 0, "m1", "cfg1", 1)];
        let actual = vec![make_row("c1", vec![1.0], "r1", 0, "m2", "cfg1", 1)];
        let report = audit(&expected, &actual);
        assert_eq!(report.missing, vec!["c1"]);
        assert_eq!(report.extra, vec!["c1"]);
        assert!(report.tag_mismatch.is_empty());
    }

    #[test]
    fn audit_empty_sets_are_clean() {
        let expected: Vec<MirrorRow> = vec![];
        let actual: Vec<MirrorRow> = vec![];
        let report = audit(&expected, &actual);
        assert!(report.is_clean());
        assert_eq!(report.checked, 0);
    }

    #[test]
    fn audit_results_are_sorted() {
        let expected = vec![
            make_row("c3", vec![3.0], "r1", 0, "m1", "cfg1", 1),
            make_row("c1", vec![1.0], "r1", 0, "m1", "cfg1", 1),
        ];
        let actual: Vec<MirrorRow> = vec![];
        let report = audit(&expected, &actual);
        assert_eq!(report.missing, vec!["c1", "c3"]);
    }

    #[test]
    fn stored_row_converts_to_mirror_row() {
        let stored = StoredRow {
            chunk_id: "c1".to_string(),
            vector: vec![1.0, 2.0],
            run_id: "r1".to_string(),
            batch_index: 0,
            model: "m1".to_string(),
            config: "cfg1".to_string(),
            dims: 2,
        };
        let row = MirrorRow::from(&stored);
        assert_eq!(
            row,
            make_row("c1", vec![1.0, 2.0], "r1", 0, "m1", "cfg1", 2)
        );
    }
}
