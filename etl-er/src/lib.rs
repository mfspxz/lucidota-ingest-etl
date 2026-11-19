//! Fellegi–Sunter record linkage — the entity-resolution organelle
//! (CHIMNEY 10/10 E5, R5 §4).
//!
//! The model (Fellegi & Sunter, JASA 1969): for each field, an
//! *m*-probability (agreement given the pair is a true match) and a
//! *u*-probability (agreement given it is not). A pair's comparison
//! vector (agree / disagree / missing per field) scores additive
//! log₂ likelihood-ratio weights, and the two-cutoff decision rule
//! classifies it:
//!
//! * weight ≥ match threshold → **Match** (proven, +1): the pair
//!   merges, with provenance.
//! * review threshold ≤ weight < match threshold → **PossibleMatch**
//!   (claimed, 0): HELD for clerical review, never auto-merged.
//! * weight < review threshold → **NonMatch** (unknown, −1): the
//!   records stay separate.
//!
//! The 1969 decision rule already contains the programme's ternary
//! epistemics — this crate adopts the rule, not just the library
//! (R5 §4). Clustering is connected components over **match edges
//! only**; possible-match edges never create a merge, so the
//! transitive-closure hazard is bounded by the match threshold.
//!
//! ## Thresholds (false-merge-averse)
//!
//! [`Thresholds::FALSE_MERGE_AVERSE`]: match = 15.0, review = 5.0,
//! on the total-weight scale (log₂ odds, prior included). A merge
//! needs odds of 2¹⁵:1 ≈ 32,768:1 in favour (p ≈ 0.99997). The
//! review band is a full 10 log₂ units wide: genuine ambiguity goes
//! to a human instead of being guessed either way. Rationale: in
//! Krampus a false merge accuses the wrong entity in a regulatory
//! filing — the cost of a false positive dwarfs the cost of a false
//! negative (a missed match just leaves two records separate, and a
//! later run or a review can still catch it). Thresholds and prior
//! are coupled: the thresholds are stated on the total-weight scale
//! INCLUDING the prior term, so changing the prior means
//! re-deriving the thresholds. See [`Thresholds`] for the details.
//!
//! ## Validation
//!
//! Validated against Splink 5.0.0 (pinned) as the offline reference
//! on the same fixture data: same candidate pairs, same per-field
//! and total weights (within 1e-9 absolute — the two sides differ
//! only by float summation order), same clusters at two thresholds.
//! See `tests/differential_vs_splink.rs` and
//! `tests/fixtures/splink/README.md`. Splink is test-only; the
//! production path is 100% Rust.
//!
//! ## Deliberately out of scope
//!
//! * **EM estimation of m/u.** m/u are configured per field and
//!   pinned in the model (estimated offline — e.g. by a Splink EM
//!   run as a calibration step — then frozen). No hidden estimation
//!   inside the production path: the model that scored a pair is
//!   exactly the model in the provenance.
//! * **Term-frequency adjustment.** Agreement on "Smith" counts the
//!   same as agreement on a rare name. Splink's TF adjustment is a
//!   documented extension, not in v1.
//! * **Fuzzy / multi-level comparisons.** Agreement is binary exact
//!   match (missing values score 0). Jaro–Winkler bands and the
//!   like are a future comparison-level extension.
//! * **Incremental lookup** (Splink's `score_pair` shape). This
//!   crate is a batch stage: link a corpus, write canonical entity
//!   IDs + merge provenance.
//!
//! ## Determinism
//!
//! No randomness, no wall-clock time, no HashMap iteration in any
//! public path: every output (pairs, clusters, merge ids) is a
//! deterministic function of the inputs. Merge ids are sha256 over
//! canonical JSON of the merge content, so the same merge always
//! carries the same id.

pub mod blocking;
pub mod cluster;
pub mod error;
pub mod merge;
pub mod model;
pub mod record;
pub mod scoring;
pub mod weights;

pub use blocking::{candidate_pairs, BlockingRule};
pub use cluster::{connected_components, Cluster};
pub use error::ErError;
pub use merge::{EntityStore, MergeEdge, MergeProvenance, MergeRecord};
pub use model::{FieldSpec, Model, Thresholds};
pub use record::Record;
pub use scoring::{classify, link, ComparisonOutcome, FieldScore, LinkageResult, PairScore, Verdict};
pub use weights::{agree_weight, disagree_weight, probability_to_weight, weight_to_probability};
