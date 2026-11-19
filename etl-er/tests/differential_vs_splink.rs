//! Differential test: the Rust `etl-er` organelle vs Splink 5.0.0
//! (pinned) as the offline reference, on the same fixture data.
//!
//! The goldens in `fixtures/splink/golden.json` were produced by the
//! REAL Splink library (`generate_goldens.py`, test-only Python) over
//! the shared fixture (`fixtures/splink/records.json`) with the SAME
//! model as Rust's `Model::fixture()` — fixed m/u per field, prior
//! 0.001, surname blocking. A passing test proves Rust == Splink on
//! identical inputs, without Python or Splink at test time.
//!
//! Compared, in order:
//! 1. the model in the golden matches `Model::fixture()` (same m/u,
//!    same prior, same blocking) — a drifted golden fails loudly
//!    instead of silently redefining the test;
//! 2. the same candidate pair set (blocking parity);
//! 3. the same per-field weights (gamma + log2 weight) and total
//!    weights, within 1e-9 absolute — the two sides differ only by
//!    float summation order (observed max drift ~1e-14);
//! 4. the same match probabilities, within 1e-9;
//! 5. the same clusters at the production match threshold (15.0)
//!    AND at the low probe threshold (log2(99), p = 0.99), which
//!    exercises transitive closure — pairs that are only
//!    possible-matches at 15.0 become edges at 6.63, so the
//!    clusterings differ and both must match.
//!
//! Golden provenance (see `fixtures/splink/README.md`):
//! - reference: Splink 5.0.0 (pinned), DuckDB 2.0.0 backend
//! - generated: 2026-11-19, by `generate_goldens.py` over
//!   `records.json`
//!
//! Regenerating goldens (only when the fixture or the model changes
//! deliberately, with a recorded reason):
//! 1. `~/workspace/splink-venv/bin/python
//!    tests/fixtures/splink/generate_goldens.py`
//!    (venv: `python3 -m venv <dir> && <dir>/bin/pip install
//!    "splink==5.0.0"` — the venv lives outside the repo)
//! 2. update `fixtures/splink/README.md` with the new date +
//!    Splink/DuckDB versions
//! 3. re-run this test; it must pass before committing

use etl_er::{connected_components, link, Model, Record, Verdict};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Absolute tolerance for weight/probability comparisons. Splink
/// and Rust both compute in float64; the only divergence is
/// summation order (~1e-14 observed). 1e-9 is far above that noise
/// and far below any difference that could change a verdict (the
/// closest fixture pair sits 2.87 log2 units from a threshold).
const TOL: f64 = 1e-9;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("splink")
}

#[derive(Deserialize)]
struct GoldenField {
    gamma: i8,
    weight: f64,
}

#[derive(Deserialize)]
struct GoldenPair {
    left: String,
    right: String,
    match_weight: f64,
    match_probability: f64,
    fields: BTreeMap<String, GoldenField>,
}

#[derive(Deserialize)]
struct GoldenClusters {
    threshold_weight: f64,
    clusters: Vec<Vec<String>>,
}

#[derive(Deserialize)]
struct GoldenModelField {
    name: String,
    m: f64,
    u: f64,
}

#[derive(Deserialize)]
struct GoldenModel {
    fields: Vec<GoldenModelField>,
    prior: f64,
    blocking: Vec<String>,
}

#[derive(Deserialize)]
struct Golden {
    reference: String,
    model: GoldenModel,
    pairs: Vec<GoldenPair>,
    clusters_at_match_threshold: GoldenClusters,
    clusters_at_probe_threshold: GoldenClusters,
}

fn load_fixture() -> (Vec<Record>, Golden) {
    let dir = fixtures_dir();
    let records: Vec<Record> = serde_json::from_str(
        &std::fs::read_to_string(dir.join("records.json")).expect("read records.json"),
    )
    .expect("parse records.json");
    let golden: Golden = serde_json::from_str(
        &std::fs::read_to_string(dir.join("golden.json")).expect("read golden.json"),
    )
    .expect("parse golden.json");
    (records, golden)
}

#[test]
fn golden_model_matches_rust_fixture_model() {
    let (_, golden) = load_fixture();
    assert!(
        golden.reference.starts_with("splink 5.0.0"),
        "golden reference must be pinned Splink 5.0.0, got: {}",
        golden.reference
    );
    let model = Model::fixture();
    assert_eq!(golden.model.fields.len(), model.fields.len());
    for (g, r) in golden.model.fields.iter().zip(model.fields.iter()) {
        assert_eq!(g.name, r.name);
        assert!((g.m - r.m).abs() <= TOL, "m drift on {}", g.name);
        assert!((g.u - r.u).abs() <= TOL, "u drift on {}", g.name);
    }
    assert!((golden.model.prior - model.prior).abs() <= TOL);
    assert_eq!(golden.model.blocking, vec!["surname"]);
    assert_eq!(
        golden.clusters_at_match_threshold.threshold_weight,
        model.thresholds.match_threshold
    );
}

#[test]
fn same_pairs_same_weights_same_probabilities() {
    let (records, golden) = load_fixture();
    let model = Model::fixture();
    let result = link(&model, &records).expect("link fixture");

    // Same candidate pair set (blocking parity).
    let rust_pairs: Vec<(&str, &str)> = result
        .pairs
        .iter()
        .map(|p| (p.left.as_str(), p.right.as_str()))
        .collect();
    let golden_pairs: Vec<(&str, &str)> = golden
        .pairs
        .iter()
        .map(|p| (p.left.as_str(), p.right.as_str()))
        .collect();
    assert_eq!(rust_pairs, golden_pairs, "candidate pair sets differ");
    assert_eq!(rust_pairs.len(), 10, "fixture has 10 candidate pairs");

    // Same weights, per field and total; same probabilities.
    for (rust, gold) in result.pairs.iter().zip(golden.pairs.iter()) {
        assert_eq!(rust.left, gold.left);
        assert_eq!(rust.right, gold.right);
        assert!(
            (rust.total_weight - gold.match_weight).abs() <= TOL,
            "total weight differs on {}-{}: rust {} vs splink {}",
            rust.left,
            rust.right,
            rust.total_weight,
            gold.match_weight
        );
        assert!(
            (rust.probability - gold.match_probability).abs() <= TOL,
            "probability differs on {}-{}: rust {} vs splink {}",
            rust.left,
            rust.right,
            rust.probability,
            gold.match_probability
        );
        assert_eq!(rust.fields.len(), gold.fields.len());
        for field in &rust.fields {
            let g = gold
                .fields
                .get(&field.field)
                .unwrap_or_else(|| panic!("splink golden lacks field {}", field.field));
            assert_eq!(
                field.outcome.gamma(),
                g.gamma,
                "gamma differs on {}-{} field {}",
                rust.left,
                rust.right,
                field.field
            );
            assert!(
                (field.weight - g.weight).abs() <= TOL,
                "field weight differs on {}-{} field {}: rust {} vs splink {}",
                rust.left,
                rust.right,
                field.field,
                field.weight,
                g.weight
            );
        }
    }
}

#[test]
fn same_verdict_bands_as_splink_weights() {
    // The verdicts are a Rust-side classification of the Splink
    // weights: re-classify the golden weights with the Rust
    // thresholds and require the same bands the Rust run produced.
    // This pins the band boundaries against the reference weights,
    // not just against Rust's own arithmetic.
    let (records, golden) = load_fixture();
    let model = Model::fixture();
    let result = link(&model, &records).expect("link fixture");
    for (rust, gold) in result.pairs.iter().zip(golden.pairs.iter()) {
        let verdict_from_golden =
            etl_er::classify(gold.match_weight, model.thresholds);
        assert_eq!(
            rust.verdict, verdict_from_golden,
            "verdict differs on {}-{} (weight {})",
            rust.left, rust.right, gold.match_weight
        );
    }
    // And the band counts: 3 matches, 6 possible, 1 non-match.
    let matches = result
        .pairs
        .iter()
        .filter(|p| p.verdict == Verdict::Match)
        .count();
    let possible = result
        .pairs
        .iter()
        .filter(|p| p.verdict == Verdict::PossibleMatch)
        .count();
    let non = result
        .pairs
        .iter()
        .filter(|p| p.verdict == Verdict::NonMatch)
        .count();
    assert_eq!((matches, possible, non), (3, 6, 1));
}

fn rust_clusters_at(
    records: &[Record],
    result: &etl_er::LinkageResult,
    threshold: f64,
) -> Vec<Vec<String>> {
    let ids: Vec<String> = records.iter().map(|r| r.id.clone()).collect();
    let edges: Vec<(String, String)> = result
        .pairs
        .iter()
        .filter(|p| p.total_weight >= threshold)
        .map(|p| (p.left.clone(), p.right.clone()))
        .collect();
    connected_components(&ids, &edges)
        .into_iter()
        .map(|c| c.members)
        .collect()
}

#[test]
fn same_clusters_at_both_thresholds() {
    let (records, golden) = load_fixture();
    let model = Model::fixture();
    let result = link(&model, &records).expect("link fixture");

    // At the production match threshold: link()'s own clusters.
    let rust_clusters: Vec<Vec<String>> = result
        .clusters
        .iter()
        .map(|c| c.members.clone())
        .collect();
    assert_eq!(
        rust_clusters,
        golden.clusters_at_match_threshold.clusters,
        "clusters differ at match threshold {}",
        golden.clusters_at_match_threshold.threshold_weight
    );

    // At the low probe threshold: transitive closure must agree too.
    let probe = golden.clusters_at_probe_threshold.threshold_weight;
    assert_eq!(
        rust_clusters_at(&records, &result, probe),
        golden.clusters_at_probe_threshold.clusters,
        "clusters differ at probe threshold {probe}"
    );
    // The probe clustering genuinely differs from the production
    // one (otherwise it would prove nothing).
    assert_ne!(
        golden.clusters_at_match_threshold.clusters,
        golden.clusters_at_probe_threshold.clusters
    );
}
