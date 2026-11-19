//! Pairwise scoring and the two-cutoff classification — the
//! ternary state machine.
//!
//! For each candidate pair, every field yields a comparison outcome
//! (Splink's gamma: 1 agree, 0 disagree, −1 missing) and a weight;
//! the pair's total weight is the log₂ prior odds plus the sum of
//! its field weights, exactly Splink's `match_weight`. The verdict:
//!
//! | total weight | verdict | ternary | effect |
//! |---|---|---|---|
/// | ≥ match threshold | [`Verdict::Match`] | +1 proven | merge edge |
/// | ≥ review threshold | [`Verdict::PossibleMatch`] | 0 claimed | HELD for review, never merged |
/// | < review threshold | [`Verdict::NonMatch`] | −1 unknown | stays separate |

use crate::blocking::candidate_pairs;
use crate::cluster::{connected_components, Cluster};
use crate::error::ErError;
use crate::model::{Model, Thresholds};
use crate::record::Record;
use crate::weights::weight_to_probability;
use serde::{Deserialize, Serialize};

/// One field's comparison outcome for a pair (Splink's gamma).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComparisonOutcome {
    /// Both values present and equal (gamma = 1).
    Agree,
    /// Both values present and different (gamma = 0).
    Disagree,
    /// At least one value missing (gamma = −1, weight 0).
    Missing,
}

impl ComparisonOutcome {
    /// Splink's gamma encoding: 1 / 0 / −1.
    pub fn gamma(&self) -> i8 {
        match self {
            ComparisonOutcome::Agree => 1,
            ComparisonOutcome::Disagree => 0,
            ComparisonOutcome::Missing => -1,
        }
    }
}

/// One field's contribution to a pair's score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldScore {
    pub field: String,
    pub outcome: ComparisonOutcome,
    pub weight: f64,
}

/// The two-cutoff verdict — the ternary state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Verdict {
    /// Above the match threshold: proven match, merges.
    Match,
    /// Between the cutoffs: claimed, HELD for clerical review.
    /// Never auto-merged.
    PossibleMatch,
    /// Below the review threshold: unknown / separate.
    NonMatch,
}

impl Verdict {
    /// The ternary encoding: Match +1, PossibleMatch 0, NonMatch −1.
    pub fn ternary(&self) -> i8 {
        match self {
            Verdict::Match => 1,
            Verdict::PossibleMatch => 0,
            Verdict::NonMatch => -1,
        }
    }
}

/// A scored candidate pair: per-field weights, total weight,
/// probability, and verdict. The full evidence for one comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairScore {
    pub left: String,
    pub right: String,
    pub fields: Vec<FieldScore>,
    pub total_weight: f64,
    pub probability: f64,
    pub verdict: Verdict,
}

impl PairScore {
    /// Field names that agreed, in model field order.
    pub fn agreed_fields(&self) -> Vec<String> {
        self.fields
            .iter()
            .filter(|f| f.outcome == ComparisonOutcome::Agree)
            .map(|f| f.field.clone())
            .collect()
    }

    /// Field names that disagreed, in model field order.
    pub fn disagreed_fields(&self) -> Vec<String> {
        self.fields
            .iter()
            .filter(|f| f.outcome == ComparisonOutcome::Disagree)
            .map(|f| f.field.clone())
            .collect()
    }

    /// Field names missing on at least one side, in model field order.
    pub fn missing_fields(&self) -> Vec<String> {
        self.fields
            .iter()
            .filter(|f| f.outcome == ComparisonOutcome::Missing)
            .map(|f| f.field.clone())
            .collect()
    }
}

/// The two-cutoff decision rule. Boundaries are inclusive on the
/// upper side: exactly at the match threshold is a Match, exactly
/// at the review threshold is a PossibleMatch.
pub fn classify(total_weight: f64, thresholds: Thresholds) -> Verdict {
    if total_weight >= thresholds.match_threshold {
        Verdict::Match
    } else if total_weight >= thresholds.review_threshold {
        Verdict::PossibleMatch
    } else {
        Verdict::NonMatch
    }
}

/// Score one pair against the model: per-field comparison, total
/// weight (log₂ prior odds + field weights), probability, verdict.
pub fn score_pair(model: &Model, left: &Record, right: &Record) -> PairScore {
    let mut fields = Vec::with_capacity(model.fields.len());
    let mut field_sum = 0.0f64;
    for spec in &model.fields {
        let (outcome, weight) = match (left.get(&spec.name), right.get(&spec.name)) {
            (Some(a), Some(b)) if a == b => (ComparisonOutcome::Agree, spec.agree_weight()),
            (Some(_), Some(_)) => (ComparisonOutcome::Disagree, spec.disagree_weight()),
            _ => (ComparisonOutcome::Missing, 0.0),
        };
        field_sum += weight;
        fields.push(FieldScore {
            field: spec.name.clone(),
            outcome,
            weight,
        });
    }
    // Prior added after the field sum — same order as the
    // hand-computed reference (see the differential test).
    let total_weight = field_sum + model.prior_log_odds();
    PairScore {
        left: left.id.clone(),
        right: right.id.clone(),
        fields,
        total_weight,
        probability: weight_to_probability(total_weight),
        verdict: classify(total_weight, model.thresholds),
    }
}

/// The result of linking a corpus: every scored candidate pair, the
/// clusters (connected components over match edges only, singletons
/// included), and the held review queue (possible matches).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinkageResult {
    /// All candidate pairs, sorted by (left, right).
    pub pairs: Vec<PairScore>,
    /// Clusters over match edges; every record appears in exactly
    /// one cluster. Sorted by cluster id (min member id).
    pub clusters: Vec<Cluster>,
    /// Possible-match pairs, held for clerical review. Never merged.
    pub held: Vec<PairScore>,
}

/// Link a corpus: block, score every candidate pair, classify,
/// cluster over match edges. Records must have unique non-empty ids.
pub fn link(model: &Model, records: &[Record]) -> Result<LinkageResult, ErError> {
    let mut seen = std::collections::BTreeSet::new();
    for r in records {
        if r.id.is_empty() {
            return Err(ErError::EmptyRecordId);
        }
        if !seen.insert(r.id.clone()) {
            return Err(ErError::DuplicateRecordId(r.id.clone()));
        }
    }

    let mut pairs = Vec::new();
    for (i, j) in candidate_pairs(records, &model.blocking) {
        pairs.push(score_pair(model, &records[i], &records[j]));
    }
    pairs.sort_by(|a, b| (&a.left, &a.right).cmp(&(&b.left, &b.right)));

    let held: Vec<PairScore> = pairs
        .iter()
        .filter(|p| p.verdict == Verdict::PossibleMatch)
        .cloned()
        .collect();

    let match_edges: Vec<(String, String)> = pairs
        .iter()
        .filter(|p| p.verdict == Verdict::Match)
        .map(|p| (p.left.clone(), p.right.clone()))
        .collect();
    let ids: Vec<String> = records.iter().map(|r| r.id.clone()).collect();
    let clusters = connected_components(&ids, &match_edges);

    Ok(LinkageResult {
        pairs,
        clusters,
        held,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocking::BlockingRule;

    /// The differential fixture records (same data as
    /// tests/fixtures/splink/records.json, minus r04's blocking
    /// irrelevance — kept here for unit tests so they need no file).
    fn fixture_records() -> Vec<Record> {
        vec![
            Record::new(
                "r01",
                &[
                    ("first_name", Some("John")),
                    ("surname", Some("Smith")),
                    ("dob", Some("1980-01-15")),
                    ("postcode", Some("SW1A 1AA")),
                ],
            ),
            Record::new(
                "r02",
                &[
                    ("first_name", Some("John")),
                    ("surname", Some("Smith")),
                    ("dob", Some("1980-01-15")),
                    ("postcode", Some("SW1A 1AA")),
                ],
            ),
            Record::new(
                "r03",
                &[
                    ("first_name", Some("Jon")),
                    ("surname", Some("Smith")),
                    ("dob", Some("1980-01-15")),
                    ("postcode", Some("SW1A 1AA")),
                ],
            ),
            Record::new(
                "r04",
                &[
                    ("first_name", Some("Jane")),
                    ("surname", Some("Jones")),
                    ("dob", Some("1975-06-30")),
                    ("postcode", Some("E1 6AN")),
                ],
            ),
            Record::new(
                "r05",
                &[
                    ("first_name", Some("John")),
                    ("surname", Some("Smith")),
                    ("dob", Some("1980-01-15")),
                    ("postcode", None),
                ],
            ),
        ]
    }

    const TOL: f64 = 1e-9;

    #[test]
    fn pinned_pair_totals() {
        // Hand-computed totals (log2, prior 0.001), cross-checked
        // against Splink 5.0.0's match_weight column on the same
        // pairs (see tests/fixtures/splink/README.md).
        let model = Model::fixture();
        let records = fixture_records();
        let full = score_pair(&model, &records[0], &records[1]);
        assert!((full.total_weight - 19.39854247622422).abs() <= TOL);
        assert_eq!(full.verdict, Verdict::Match);
        assert_eq!(
            full.agreed_fields(),
            vec!["first_name", "surname", "dob", "postcode"]
        );

        let typo = score_pair(&model, &records[0], &records[2]);
        assert!((typo.total_weight - 9.535905118665424).abs() <= TOL);
        assert_eq!(typo.verdict, Verdict::PossibleMatch);
        assert_eq!(typo.disagreed_fields(), vec!["first_name"]);

        // Null postcode scores 0 for that field (gamma -1).
        let nulled = score_pair(&model, &records[0], &records[4]);
        assert!((nulled.total_weight - 11.989151540086516).abs() <= TOL);
        assert_eq!(nulled.verdict, Verdict::PossibleMatch);
        assert_eq!(nulled.missing_fields(), vec!["postcode"]);
        let pc = nulled
            .fields
            .iter()
            .find(|f| f.field == "postcode")
            .unwrap();
        assert_eq!(pc.outcome, ComparisonOutcome::Missing);
        assert_eq!(pc.weight, 0.0);
        assert_eq!(pc.outcome.gamma(), -1);

        let weak = score_pair(&model, &records[2], &records[4]);
        assert!((weak.total_weight - 2.126514182527722).abs() <= TOL);
        assert_eq!(weak.verdict, Verdict::NonMatch);
    }

    #[test]
    fn classification_boundaries_are_inclusive_above() {
        let t = Thresholds::FALSE_MERGE_AVERSE;
        assert_eq!(classify(15.0, t), Verdict::Match);
        assert_eq!(classify(14.999999, t), Verdict::PossibleMatch);
        assert_eq!(classify(5.0, t), Verdict::PossibleMatch);
        assert_eq!(classify(4.999999, t), Verdict::NonMatch);
        assert_eq!(classify(-100.0, t), Verdict::NonMatch);
    }

    #[test]
    fn verdict_ternary_encoding() {
        assert_eq!(Verdict::Match.ternary(), 1);
        assert_eq!(Verdict::PossibleMatch.ternary(), 0);
        assert_eq!(Verdict::NonMatch.ternary(), -1);
    }

    #[test]
    fn link_partitions_pairs_and_holds_possibles() {
        let model = Model::fixture();
        let records = fixture_records();
        let result = link(&model, &records).expect("link");
        // Surname blocking: 6 Smith pairs, Jones blocked out.
        assert_eq!(result.pairs.len(), 6);
        let matches: Vec<_> = result
            .pairs
            .iter()
            .filter(|p| p.verdict == Verdict::Match)
            .collect();
        assert_eq!(matches.len(), 1);
        assert_eq!((matches[0].left.as_str(), matches[0].right.as_str()), ("r01", "r02"));
        // 4 possible matches held for review, never merged.
        assert_eq!(result.held.len(), 4);
        assert!(result
            .held
            .iter()
            .all(|p| p.verdict == Verdict::PossibleMatch));
        let non: Vec<_> = result
            .pairs
            .iter()
            .filter(|p| p.verdict == Verdict::NonMatch)
            .collect();
        assert_eq!(non.len(), 1);
        // Clusters: {r01,r02} merged; r03, r04, r05 singletons —
        // possible-match edges created no merge.
        let members: Vec<Vec<String>> =
            result.clusters.iter().map(|c| c.members.clone()).collect();
        assert_eq!(
            members,
            vec![
                vec!["r01".to_string(), "r02".to_string()],
                vec!["r03".to_string()],
                vec!["r04".to_string()],
                vec!["r05".to_string()],
            ]
        );
    }

    #[test]
    fn link_rejects_duplicate_and_empty_ids() {
        let model = Model {
            blocking: vec![BlockingRule::AllPairs],
            ..Model::fixture()
        };
        let dup = vec![
            Record::new("r1", &[("surname", Some("Smith"))]),
            Record::new("r1", &[("surname", Some("Smith"))]),
        ];
        assert_eq!(
            link(&model, &dup),
            Err(ErError::DuplicateRecordId("r1".into()))
        );
        let empty = vec![Record::new("", &[("surname", Some("Smith"))])];
        assert_eq!(link(&model, &empty), Err(ErError::EmptyRecordId));
    }

    #[test]
    fn link_with_no_blocking_rules_scores_nothing() {
        let model = Model {
            blocking: vec![],
            ..Model::fixture()
        };
        let result = link(&model, &fixture_records()).expect("link");
        assert!(result.pairs.is_empty());
        assert!(result.held.is_empty());
        // Every record is still its own cluster.
        assert_eq!(result.clusters.len(), 5);
        assert!(result.clusters.iter().all(|c| c.members.len() == 1));
    }
}
