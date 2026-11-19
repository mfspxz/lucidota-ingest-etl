//! Fellegi–Sunter weight math, in log₂ (the Splink convention).
//!
//! * Agreement on a field scores log₂(m/u).
//! * Disagreement scores log₂((1−m)/(1−u)).
//! * A missing value on either side scores 0 (Splink's null level:
//!   gamma = −1, Bayes factor 1).
//!
//! A pair's total weight is the log₂ prior odds plus the sum of its
//! per-field weights — exactly Splink's `match_weight`. The match
//! probability is the base-2 logistic: p = 1 / (1 + 2^(−w)).

/// Agreement weight: log₂(m/u). Positive when m > u, as validation
/// guarantees.
pub fn agree_weight(m: f64, u: f64) -> f64 {
    (m / u).log2()
}

/// Disagreement weight: log₂((1−m)/(1−u)). Negative when m > u.
pub fn disagree_weight(m: f64, u: f64) -> f64 {
    ((1.0 - m) / (1.0 - u)).log2()
}

/// Log₂ prior odds for a candidate pair being a true match.
pub fn prior_log_odds(prior: f64) -> f64 {
    (prior / (1.0 - prior)).log2()
}

/// Match probability from a total weight (base-2 logistic).
pub fn weight_to_probability(weight: f64) -> f64 {
    1.0 / (1.0 + 2f64.powf(-weight))
}

/// Total weight from a match probability (inverse of
/// [`weight_to_probability`]).
pub fn probability_to_weight(probability: f64) -> f64 {
    (probability / (1.0 - probability)).log2()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tolerance for pinned weights: the values below were computed
    /// independently (Python `math.log2`, cross-checked against
    /// Splink 5.0.0's own `mw_*` columns — see the probe note in
    /// tests/fixtures/splink/README.md). 1e-9 is far above float
    /// summation-order noise (~1e-15) and far below any weight that
    /// could change a verdict.
    const TOL: f64 = 1e-9;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= TOL
    }

    #[test]
    fn pinned_agree_weights() {
        // first_name m=0.95 u=0.02; surname m=0.90 u=0.01;
        // dob m=0.95 u=0.001; postcode m=0.85 u=0.005.
        assert!(close(agree_weight(0.95, 0.02), 5.569855608330948));
        assert!(close(agree_weight(0.90, 0.01), 6.491853096329675));
        assert!(close(agree_weight(0.95, 0.001), 9.89178370321831));
        assert!(close(agree_weight(0.85, 0.005), 7.409390936137702));
    }

    #[test]
    fn pinned_disagree_weights() {
        assert!(close(disagree_weight(0.95, 0.02), -4.292781749227846));
        assert!(close(disagree_weight(0.90, 0.01), -3.3074285251922473));
        assert!(close(disagree_weight(0.95, 0.001), -4.320484678017694));
        assert!(close(disagree_weight(0.85, 0.005), -2.7297340249351305));
    }

    #[test]
    fn pinned_prior_log_odds() {
        assert!(close(prior_log_odds(0.001), -9.964340867792417));
    }

    #[test]
    fn probability_round_trip() {
        // weight 15 <-> p = 0.99996948...; weight 0 <-> p = 0.5.
        assert!(close(
            weight_to_probability(15.0),
            0.9999694833531692
        ));
        assert!(close(weight_to_probability(0.0), 0.5));
        assert!(close(probability_to_weight(0.99), 6.6293566200796095));
        for w in [-20.0, -5.0, 0.0, 2.126514182527722, 9.535905118665424, 19.39854247622422] {
            assert!(close(probability_to_weight(weight_to_probability(w)), w));
        }
    }
}
