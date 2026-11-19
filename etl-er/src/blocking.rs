//! Blocking: choosing which record pairs are worth scoring.
//!
//! Full pairwise comparison is O(n²); blocking restricts it to
//! pairs that share a blocking key. Splink's own docs warn that
//! blocking rules "can prevent record comparisons between some true
//! matches ever being made" — a blocking rule is a recall decision,
//! and it belongs in the model, stated explicitly, not buried in
//! code.
//!
//! Rules:
//!
//! * [`BlockingRule::AllPairs`] — no blocking: every i < j pair.
//!   Correct, slow; the default for small corpora and tests.
//! * [`BlockingRule::ExactMatch(field)`] — pairs sharing the same
//!   non-null value on `field` (Splink's `block_on(field)`).
//!   Records with a missing value on the blocking field are in no
//!   block and are never paired by that rule.
//!
//! Multiple rules union their pairs (deduped). The returned pairs
//! are index pairs into the input record slice, sorted, each with
//! the lower index first.

use crate::record::Record;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlockingRule {
    AllPairs,
    ExactMatch(String),
}

/// Candidate pairs for the given rules: sorted `(i, j)` index pairs
/// with `i < j`, deduped across rules. An empty rule list yields no
/// pairs (fail-closed: no blocking rules, no comparisons).
pub fn candidate_pairs(records: &[Record], rules: &[BlockingRule]) -> Vec<(usize, usize)> {
    let mut pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    for rule in rules {
        match rule {
            BlockingRule::AllPairs => {
                for i in 0..records.len() {
                    for j in (i + 1)..records.len() {
                        pairs.insert((i, j));
                    }
                }
            }
            BlockingRule::ExactMatch(field) => {
                let mut blocks: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
                for (i, r) in records.iter().enumerate() {
                    // Missing blocking value: in no block, never paired.
                    if let Some(v) = r.get(field) {
                        blocks.entry(v).or_default().push(i);
                    }
                }
                for members in blocks.values() {
                    for a in 0..members.len() {
                        for b in (a + 1)..members.len() {
                            pairs.insert((members[a], members[b]));
                        }
                    }
                }
            }
        }
    }
    pairs.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_records() -> Vec<Record> {
        vec![
            Record::new("r01", &[("surname", Some("Smith"))]),
            Record::new("r02", &[("surname", Some("Smith"))]),
            Record::new("r03", &[("surname", Some("Smith"))]),
            Record::new("r04", &[("surname", Some("Jones"))]),
            Record::new("r05", &[("surname", Some("Smith"))]),
            Record::new("r06", &[("surname", Some("Brown"))]),
            Record::new("r07", &[("surname", Some("Brown"))]),
            Record::new("r08", &[("surname", Some("Taylor"))]),
            Record::new("r09", &[("surname", Some("Taylor"))]),
            Record::new("r10", &[("surname", Some("Taylor"))]),
            Record::new("r11", &[("surname", None)]),
        ]
    }

    #[test]
    fn surname_blocking_matches_splink_pair_set() {
        // Smith block {0,1,2,4} -> 6 pairs; Brown {5,6} -> 1;
        // Taylor {7,8,9} -> 3; Jones singleton -> 0; r11 missing
        // surname -> in no block. Total 10.
        let records = fixture_records();
        let pairs = candidate_pairs(&records, &[BlockingRule::ExactMatch("surname".into())]);
        assert_eq!(pairs.len(), 10);
        assert_eq!(
            pairs,
            vec![
                (0, 1),
                (0, 2),
                (0, 4),
                (1, 2),
                (1, 4),
                (2, 4),
                (5, 6),
                (7, 8),
                (7, 9),
                (8, 9)
            ]
        );
        // r11 (index 10) appears in no pair.
        assert!(pairs.iter().all(|(i, j)| *i != 10 && *j != 10));
    }

    #[test]
    fn all_pairs_is_complete_and_sorted() {
        let records = fixture_records();
        let pairs = candidate_pairs(&records, &[BlockingRule::AllPairs]);
        assert_eq!(pairs.len(), 11 * 10 / 2);
        let mut sorted = pairs.clone();
        sorted.sort();
        assert_eq!(pairs, sorted);
        assert!(pairs.iter().all(|(i, j)| i < j));
    }

    #[test]
    fn multiple_rules_union_and_dedupe() {
        let records = fixture_records();
        let one = candidate_pairs(&records, &[BlockingRule::ExactMatch("surname".into())]);
        let two = candidate_pairs(
            &records,
            &[
                BlockingRule::ExactMatch("surname".into()),
                BlockingRule::ExactMatch("surname".into()),
            ],
        );
        assert_eq!(one, two);
    }

    #[test]
    fn no_rules_no_pairs() {
        let records = fixture_records();
        assert!(candidate_pairs(&records, &[]).is_empty());
    }
}
