//! The linkage model: per-field m/u probabilities, the prior, the
//! two cutoffs, and the blocking rules.
//!
//! m/u are **configured, not estimated**: the production path runs
//! no EM. Estimate m/u offline (e.g. a Splink EM run as a
//! calibration step), pin the values here, and the model that scored
//! a pair is exactly the model recorded in the merge provenance
//! (see [`Model::fingerprint`]).

use crate::blocking::BlockingRule;
use crate::error::ErError;
use crate::weights::{agree_weight, disagree_weight, prior_log_odds};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// One linked field: its m-probability (agreement given a true
/// match) and u-probability (agreement given a non-match).
///
/// Validation is fail-closed: 0 < m < 1, 0 < u < 1, and m > u.
/// m ≤ u would invert the weight (agreement scoring *against* a
/// match), which is a configuration bug, not a model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldSpec {
    pub name: String,
    pub m: f64,
    pub u: f64,
}

impl FieldSpec {
    pub fn new(name: impl Into<String>, m: f64, u: f64) -> Result<Self, ErError> {
        let name = name.into();
        if name.is_empty() {
            return Err(ErError::InvalidField(name, "empty field name".into()));
        }
        if !(0.0 < m && m < 1.0) {
            return Err(ErError::InvalidField(
                name,
                format!("m must be in (0, 1), got {m}"),
            ));
        }
        if !(0.0 < u && u < 1.0) {
            return Err(ErError::InvalidField(
                name,
                format!("u must be in (0, 1), got {u}"),
            ));
        }
        if m <= u {
            return Err(ErError::InvalidField(
                name,
                format!("m ({m}) must exceed u ({u}); agreement must favour a match"),
            ));
        }
        Ok(FieldSpec { name, m, u })
    }

    /// log₂(m/u): the weight for agreement on this field.
    pub fn agree_weight(&self) -> f64 {
        agree_weight(self.m, self.u)
    }

    /// log₂((1−m)/(1−u)): the weight for disagreement.
    pub fn disagree_weight(&self) -> f64 {
        disagree_weight(self.m, self.u)
    }
}

/// The two Fellegi–Sunter cutoffs, on the total-weight scale (log₂
/// odds, prior included).
///
/// ## The false-merge-averse default
///
/// * `match_threshold = 15.0` — a merge needs odds of 2¹⁵:1
///   (≈ 32,768:1, p ≈ 0.99997) in favour. With the default prior
///   (0.001) and the fixture fields, only a full-agreement pair
///   clears it; a single disagreeing field drops the pair into the
///   review band.
/// * `review_threshold = 5.0` — below this (p < 0.969) the pair is a
///   non-match. The review band [5, 15) is a full 10 log₂ units
///   wide: genuine ambiguity goes to a human instead of being
///   guessed either way.
///
/// Why so strict: in Krampus a false merge accuses the wrong entity
/// in a regulatory filing. The cost of a false positive dwarfs the
/// cost of a false negative — a missed match just leaves two records
/// separate, and a later run or a review can still catch it. The
/// thresholds buy that asymmetry with a wide review band, not by
/// calling ambiguous pairs non-matches.
///
/// Thresholds and prior are **coupled**: the thresholds are stated
/// on the total-weight scale INCLUDING the prior term, so changing
/// the prior shifts every pair's weight by a constant and the
/// thresholds must be re-derived. `Model::fingerprint` covers both,
/// so a merge's provenance always names the exact pair that
/// produced it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Thresholds {
    pub match_threshold: f64,
    pub review_threshold: f64,
}

impl Thresholds {
    /// False-merge-averse: match 15.0, review 5.0. See the struct
    /// docs for the rationale.
    pub const FALSE_MERGE_AVERSE: Thresholds = Thresholds {
        match_threshold: 15.0,
        review_threshold: 5.0,
    };

    pub fn new(match_threshold: f64, review_threshold: f64) -> Result<Self, ErError> {
        if !match_threshold.is_finite() || !review_threshold.is_finite() {
            return Err(ErError::InvalidThresholds {
                match_threshold,
                review_threshold,
            });
        }
        if match_threshold <= review_threshold {
            return Err(ErError::InvalidThresholds {
                match_threshold,
                review_threshold,
            });
        }
        Ok(Thresholds {
            match_threshold,
            review_threshold,
        })
    }
}

impl Default for Thresholds {
    fn default() -> Self {
        Thresholds::FALSE_MERGE_AVERSE
    }
}

/// The full linkage model: fields, prior, thresholds, blocking.
///
/// `prior` is the probability that two random *candidate* records
/// are a true match (Splink's `probability_two_random_records_match`).
/// Default 0.001: one in a thousand candidate pairs is a true match
/// — a conservative prior for a dedupe corpus. Operators re-estimate
/// per corpus; the value is pinned in the fingerprint either way.
///
/// `blocking` defaults to `[BlockingRule::AllPairs]` — correct, just
/// slow. An explicitly empty list compares nothing (fail-closed: no
/// blocking rules, no pairs, no merges).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Model {
    pub fields: Vec<FieldSpec>,
    pub prior: f64,
    pub thresholds: Thresholds,
    pub blocking: Vec<BlockingRule>,
}

impl Model {
    pub fn new(
        fields: Vec<FieldSpec>,
        prior: f64,
        thresholds: Thresholds,
        blocking: Vec<BlockingRule>,
    ) -> Result<Self, ErError> {
        if fields.is_empty() {
            return Err(ErError::NoFields);
        }
        let mut names = std::collections::BTreeSet::new();
        for f in &fields {
            if !names.insert(f.name.clone()) {
                return Err(ErError::DuplicateField(f.name.clone()));
            }
        }
        if !(0.0 < prior && prior < 1.0) {
            return Err(ErError::InvalidPrior(prior));
        }
        Ok(Model {
            fields,
            prior,
            thresholds,
            blocking,
        })
    }

    /// The fixture model used by the unit tests and the Splink
    /// differential test: four personal-record fields, prior 0.001,
    /// false-merge-averse thresholds, surname blocking. The m/u
    /// values are identical on the Splink side (see
    /// tests/fixtures/splink/generate_goldens.py).
    pub fn fixture() -> Self {
        // Struct literals, not FieldSpec::new: the run path carries
        // no expect() (etl-lint no_panics_on_run_path), and these
        // values are literal constants, valid by construction. The
        // pinned-weight unit tests guard the values.
        Model {
            fields: vec![
                FieldSpec {
                    name: "first_name".into(),
                    m: 0.95,
                    u: 0.02,
                },
                FieldSpec {
                    name: "surname".into(),
                    m: 0.90,
                    u: 0.01,
                },
                FieldSpec {
                    name: "dob".into(),
                    m: 0.95,
                    u: 0.001,
                },
                FieldSpec {
                    name: "postcode".into(),
                    m: 0.85,
                    u: 0.005,
                },
            ],
            prior: 0.001,
            thresholds: Thresholds::FALSE_MERGE_AVERSE,
            blocking: vec![BlockingRule::ExactMatch("surname".into())],
        }
    }

    /// log₂ prior odds, added to every pair's field weights.
    pub fn prior_log_odds(&self) -> f64 {
        prior_log_odds(self.prior)
    }

    /// Content fingerprint: sha256 over the canonical JSON of the
    /// fields, prior, and thresholds. Recorded in every merge's
    /// provenance, so a merge names the exact model that produced
    /// it. Blocking rules are NOT in the fingerprint — blocking
    /// chooses which pairs are *considered*, never how they score.
    pub fn fingerprint(&self) -> String {
        let canonical = serde_json::json!({
            "fields": self.fields.iter().map(|f| serde_json::json!({
                "name": f.name, "m": f.m, "u": f.u,
            })).collect::<Vec<_>>(),
            "prior": self.prior,
            "match_threshold": self.thresholds.match_threshold,
            "review_threshold": self.thresholds.review_threshold,
        });
        let mut h = Sha256::new();
        // Value::to_string is infallible: a serde_json::Value cannot
        // hold a non-finite float (json! maps one to null), so no
        // expect() is needed — the same shape as the sibling
        // canonical_hash fns in etl-pipeline and etl-digest.
        h.update(canonical.to_string().as_bytes());
        format!("{:x}", h.finalize())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_spec_rejects_inverted_or_degenerate() {
        assert!(FieldSpec::new("x", 0.5, 0.5).is_err());
        assert!(FieldSpec::new("x", 0.1, 0.5).is_err());
        assert!(FieldSpec::new("x", 0.0, 0.01).is_err());
        assert!(FieldSpec::new("x", 0.9, 1.0).is_err());
        assert!(FieldSpec::new("", 0.9, 0.01).is_err());
        assert!(FieldSpec::new("x", 0.9, 0.01).is_ok());
    }

    #[test]
    fn thresholds_require_match_above_review() {
        assert!(Thresholds::new(15.0, 5.0).is_ok());
        assert!(Thresholds::new(5.0, 15.0).is_err());
        assert!(Thresholds::new(5.0, 5.0).is_err());
        assert!(Thresholds::new(f64::NAN, 5.0).is_err());
        assert!(Thresholds::new(f64::INFINITY, 5.0).is_err());
    }

    #[test]
    fn model_rejects_empty_fields_duplicate_fields_bad_prior() {
        let ok = FieldSpec::new("a", 0.9, 0.01).unwrap();
        assert!(Model::new(vec![], 0.001, Thresholds::default(), vec![]).is_err());
        assert!(Model::new(
            vec![ok.clone(), ok],
            0.001,
            Thresholds::default(),
            vec![]
        )
        .is_err());
        assert!(Model::new(
            vec![FieldSpec::new("a", 0.9, 0.01).unwrap()],
            0.0,
            Thresholds::default(),
            vec![]
        )
        .is_err());
        assert!(Model::new(
            vec![FieldSpec::new("a", 0.9, 0.01).unwrap()],
            1.0,
            Thresholds::default(),
            vec![]
        )
        .is_err());
    }

    #[test]
    fn fingerprint_is_stable_and_model_sensitive() {
        let a = Model::fixture();
        let b = Model::fixture();
        assert_eq!(a.fingerprint(), b.fingerprint());
        // A different prior changes the fingerprint.
        let mut c = Model::fixture();
        c.prior = 0.0001;
        assert_ne!(a.fingerprint(), c.fingerprint());
        // A different threshold changes the fingerprint.
        let mut d = Model::fixture();
        d.thresholds = Thresholds::new(14.0, 5.0).unwrap();
        assert_ne!(a.fingerprint(), d.fingerprint());
        // Blocking does NOT change the fingerprint (it never scores).
        let mut e = Model::fixture();
        e.blocking = vec![BlockingRule::AllPairs];
        assert_eq!(a.fingerprint(), e.fingerprint());
    }
}
