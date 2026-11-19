//! Cross-export dedup store: the krx-dedup ALGORITHM adopted as a
//! pattern for ETL Triples (WO-173, Phase B ADOPTED-pattern).
//!
//! `krx-dedup::DedupStore` is Item-typed (krx-core `Item`, blake2b
//! ids) and cannot be used for ETL Triples directly. What is adopted
//! here, verbatim in structure, is its algorithm (`krx-dedup/src/
//! lib.rs`, read 2026-11-18):
//!
//! * identity-based dedup: a triple is a duplicate iff its
//!   content-addressed id was already seen (here: the sha256 `DedupKey`
//!   id — subject/verb/object/validity — not a blake2b Item id);
//! * in-memory `HashSet` seen-set;
//! * persistence as JSONL, one 64-hex id per line, crash-safe appends
//!   (new ids appended immediately on first sight);
//! * fail-closed load rejecting non-64-hex lines.
//!
//! ONE DELIBERATE STRENGTHENING over krx-dedup: krx's `load`
//! tolerates malformed lines (counts them, prints to stderr, and
//! proceeds with the valid ones). This store's `load` returns Err on
//! ANY malformed line: a corrupt seen-set must not silently drop dedup
//! state and re-admit duplicates. The ETL reading of "fail-closed" is
//! the stricter one; the difference is recorded here, not hidden.

use crate::mappers::DedupKey;
use organelle_contracts::Triple;
use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DedupError {
    #[error("dedup store load failed ({path}): {detail} Fix: delete the corrupt seen-set file (<run_dir>/epic_seen.jsonl) to start fresh, or fix the malformed lines to 64-hex ids")]
    Load { path: String, detail: String },
    #[error("dedup store append failed ({path}): {detail} Fix: check the run dir is writable and the seen-set file (<run_dir>/epic_seen.jsonl) is not locked, then re-run")]
    Append { path: String, detail: String },
    #[error("dedup key id failed: {detail} Fix: check the triple fields are serializable (no non-finite floats or unserializable values), then re-run the epic")]
    KeyId { detail: String },
}

impl DedupError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            DedupError::Load { .. } => "delete the corrupt seen-set file (<run_dir>/epic_seen.jsonl) to start fresh, or fix the malformed lines to 64-hex ids",
            DedupError::Append { .. } => "check the run dir is writable and the seen-set file (<run_dir>/epic_seen.jsonl) is not locked, then re-run",
            DedupError::KeyId { .. } => "check the triple fields are serializable (no non-finite floats or unserializable values), then re-run the epic",
        })
    }
}

/// A seen-set id is a 64-hex sha256 (same shape krx-dedup validates).
fn is_valid_id(id: &str) -> bool {
    id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The Triple-keyed seen-set, following the krx-dedup pattern.
#[derive(Debug)]
pub struct TripleDedupStore {
    seen: HashSet<String>,
    path: Option<PathBuf>,
}

impl TripleDedupStore {
    pub fn new() -> Self {
        TripleDedupStore { seen: HashSet::new(), path: None }
    }

    /// Load a persisted seen-set (JSONL, one 64-hex id per line).
    /// Missing file = empty. ANY malformed non-empty line is an Err
    /// (fail-closed — stricter than krx-dedup's tolerate-and-report).
    pub fn load(path: &Path) -> Result<Self, DedupError> {
        let mut s = TripleDedupStore::new();
        s.path = Some(path.to_path_buf());
        if let Ok(text) = std::fs::read_to_string(path) {
            let mut rejected = 0u32;
            for line in text.lines() {
                let id = line.trim();
                if id.is_empty() {
                    continue;
                }
                if is_valid_id(id) {
                    s.seen.insert(id.to_string());
                } else {
                    rejected += 1;
                }
            }
            if rejected > 0 {
                return Err(DedupError::Load {
                    path: path.display().to_string(),
                    detail: format!(
                        "{rejected} malformed seen-set line(s) (not 64-hex) — refusing to load a corrupt dedup store"
                    ),
                });
            }
        }
        Ok(s)
    }

    /// Returns true if the triple is NEW (first time seen). False =
    /// duplicate. New ids are appended to the persistence file
    /// immediately (crash-safe appends).
    pub fn check_new(&mut self, triple: &Triple) -> Result<bool, DedupError> {
        let id = DedupKey::from_triple(triple).key_id()?;
        if self.seen.contains(&id) {
            return Ok(false);
        }
        self.seen.insert(id.clone());
        if let Some(p) = &self.path {
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .map_err(|e| DedupError::Append {
                    path: p.display().to_string(),
                    detail: e.to_string(),
                })?;
            writeln!(f, "{id}").map_err(|e| DedupError::Append {
                path: p.display().to_string(),
                detail: e.to_string(),
            })?;
        }
        Ok(true)
    }

    pub fn len(&self) -> usize {
        self.seen.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }
}

impl Default for TripleDedupStore {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::{EvidenceAnchor, State};

    fn triple(subject: &str, verb: &str, object: &str, state: State) -> Triple {
        Triple {
            subject: subject.to_string(),
            verb: verb.to_string(),
            object: object.to_string(),
            state,
            valid_from: 0,
            valid_to: i64::MAX,
            provenance: vec![EvidenceAnchor {
                source_id: "s1".into(),
                chunk_id: "c1".into(),
                span: (0, 5),
            }],
        }
    }

    fn tmp_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("etl_epic_dedup_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("seen.jsonl")
    }

    #[test]
    fn duplicates_collapse() {
        let mut d = TripleDedupStore::new();
        let a = triple("zack", "owns", "trike", State::Claimed);
        let b = triple("zack", "owns", "trike", State::Proven);
        assert!(d.check_new(&a).unwrap());
        assert!(!d.check_new(&b).unwrap(), "same dedup key = duplicate");
        assert_eq!(d.len(), 1);
    }

    #[test]
    fn different_validity_is_not_a_duplicate() {
        let mut d = TripleDedupStore::new();
        let mut a = triple("zack", "owns", "trike", State::Claimed);
        let mut b = triple("zack", "owns", "trike", State::Claimed);
        b.valid_to = 100;
        assert!(d.check_new(&a).unwrap());
        assert!(d.check_new(&b).unwrap());
        a.valid_to = 100;
        assert!(!d.check_new(&a).unwrap());
    }

    #[test]
    fn persistence_roundtrip() {
        let path = tmp_path("roundtrip");
        let _ = std::fs::remove_file(&path);
        let a = triple("zack", "owns", "trike", State::Claimed);
        {
            let mut d = TripleDedupStore::load(&path).unwrap();
            assert!(d.check_new(&a).unwrap());
        }
        let mut d2 = TripleDedupStore::load(&path).unwrap();
        assert!(!d2.check_new(&a).unwrap());
        assert_eq!(d2.len(), 1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_fails_closed_on_malformed_lines() {
        let path = tmp_path("bad");
        let valid = "a".repeat(64);
        std::fs::write(&path, format!("{valid}\nNOT-A-VALID-ID\n\nshort\n")).unwrap();
        let err = TripleDedupStore::load(&path).unwrap_err();
        assert!(err.to_string().contains("2 malformed"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_missing_file_is_empty() {
        let path = tmp_path("missing");
        let _ = std::fs::remove_file(&path);
        let d = TripleDedupStore::load(&path).unwrap();
        assert!(d.is_empty());
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_dedup_errors() -> Vec<DedupError> {
        vec![
            DedupError::Load { path: "/run/epic_seen.jsonl".to_string(), detail: "boom".to_string() },
            DedupError::Append { path: "/run/epic_seen.jsonl".to_string(), detail: "boom".to_string() },
            DedupError::KeyId { detail: "boom".to_string() },
        ]
    }

    #[test]
    fn dedup_error_suggestion_present() {
        for e in all_dedup_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn dedup_error_display_has_fix() {
        for e in all_dedup_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
