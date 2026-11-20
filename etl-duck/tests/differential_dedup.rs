//! E2 differential: DuckDB dedup leg vs Rust dedup leg (D6's proof
//! pattern).
//!
//! Two legs over the same sha256-pinned fixture
//! (`tests/fixtures/dedup_fixture.jsonl`, 32 lines, 13 chunks):
//! - RUST leg: the loader's `select_winners`
//!   (`etl-load-embeddings/src/dedup.rs`) — the production leg.
//! - DUCK leg: `etl_duck::dedup_winners` — the shadow leg wired
//!   alongside it in the loader's dedup pre-pass.
//!
//! Comparison is BYTE-IDENTICAL canonical JSON (both sides
//! serialised to the same shape through INDEPENDENT conversions —
//! the test's Rust→Duck conversion is not the loader's Duck→Rust
//! conversion, so a bug in either converter is caught by the
//! other), plus typed equality of the converted maps. Any
//! divergence fails: the legs must agree exactly, on every chunk,
//! on winner rank, winner models, and every attributed replacement.
//!
//! The fixture covers: cross-model drop (gemini beats cohere),
//! same-step coexistence (both nemotron rows; three CF rows),
//! replace (incoming gemini vs existing cohere), replace-attributed
//! -once (two nemotron winners vs one existing gemini row), skip
//! (incoming cohere vs existing gemini — winner pre-existing,
//! winner_models empty), existing-only chunk (no entry), duplicate
//! incoming lines (collapse), duplicate existing rows (one
//! replace), two existing rows to replace (ordered), all-five-steps
//! incoming (nvidia wins), and same-step existing coexistence
//! (incoming CF vs existing CF: no replace, same rank).

use etl_duck::{
    dedup_winners, DuckChunkWinners, DuckCore, DuckExistingRow, DuckReplace, PLAN_RANKS,
};
use etl_load_embeddings::dedup::{plan_rank, select_winners, ChunkWinners, ExistingRow, PlanRank};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;

const FIXTURE_SHA256: &str = "ffd1e2eeaa42a80e81f5218f63ec022a0c46469085d045bd500e0fb1a8045f5c";

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dedup_fixture.jsonl")
}

/// Load the fixture as the two legs' inputs, verifying the pinned sha256.
fn load_fixture() -> (
    BTreeMap<String, BTreeSet<String>>,
    HashMap<String, Vec<ExistingRow>>,
) {
    let path = fixture_path();
    let bytes = std::fs::read(&path).expect("fixture readable");
    let digest = sha256_hex(&bytes);
    assert_eq!(digest, FIXTURE_SHA256, "fixture sha256 pinned");
    let text = String::from_utf8(bytes).expect("fixture is UTF-8");
    let mut incoming: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut existing: HashMap<String, Vec<ExistingRow>> = HashMap::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line).expect("fixture line is JSON");
        let kind = v["kind"].as_str().expect("kind");
        let chunk_id = v["chunk_id"].as_str().expect("chunk_id").to_string();
        let model = v["model"].as_str().expect("model").to_string();
        match kind {
            "incoming" => {
                incoming.entry(chunk_id).or_default().insert(model);
            }
            "existing" => {
                let config = v["config"].as_str().expect("config").to_string();
                existing
                    .entry(chunk_id.clone())
                    .or_default()
                    .push(ExistingRow {
                        chunk_id,
                        model,
                        config,
                    });
            }
            other => panic!("unknown fixture kind {other}"),
        }
    }
    (incoming, existing)
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// INDEPENDENT conversion, Rust leg → Duck shape (test-only; the
/// loader's production conversion goes the other direction).
fn rust_to_duck(winners: &HashMap<String, ChunkWinners>) -> BTreeMap<String, DuckChunkWinners> {
    let mut out = BTreeMap::new();
    for (chunk_id, w) in winners {
        let winner_rank = match w.winner_rank {
            PlanRank::Nvidia => 0,
            PlanRank::Gemini => 1,
            PlanRank::Mistral => 2,
            PlanRank::Cohere => 3,
            PlanRank::Cloudflare => 4,
        };
        let to_replace = w
            .to_replace
            .iter()
            .map(|(row, attributed)| DuckReplace {
                model: row.model.clone(),
                config: row.config.clone(),
                attributed_winner: attributed.clone(),
            })
            .collect();
        out.insert(
            chunk_id.clone(),
            DuckChunkWinners {
                winner_rank,
                winner_models: w.winner_models.clone(),
                to_replace,
            },
        );
    }
    out
}

fn duck_to_sorted(
    winners: &HashMap<String, DuckChunkWinners>,
) -> BTreeMap<String, DuckChunkWinners> {
    winners
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn to_duck_existing(
    existing: &HashMap<String, Vec<ExistingRow>>,
) -> HashMap<String, Vec<DuckExistingRow>> {
    existing
        .iter()
        .map(|(k, rows)| {
            (
                k.clone(),
                rows.iter()
                    .map(|r| DuckExistingRow {
                        chunk_id: r.chunk_id.clone(),
                        model: r.model.clone(),
                        config: r.config.clone(),
                    })
                    .collect(),
            )
        })
        .collect()
}

#[test]
fn duck_leg_matches_rust_leg_byte_identical() {
    let (incoming, existing) = load_fixture();
    // RUST leg.
    let rust_winners = select_winners(&incoming, &existing).expect("rust leg selects");
    // DUCK leg.
    let core = DuckCore::open_in_memory().expect("duck core opens");
    let duck_winners =
        dedup_winners(&core, &incoming, &to_duck_existing(&existing)).expect("duck leg selects");
    // Typed equality through the independent conversion.
    let rust_as_duck = rust_to_duck(&rust_winners);
    let duck_sorted = duck_to_sorted(&duck_winners);
    assert_eq!(duck_sorted, rust_as_duck, "duck leg diverged from rust leg");
    // Byte-identical canonical JSON.
    let rust_json = serde_json::to_string(&rust_as_duck).expect("serialize rust");
    let duck_json = serde_json::to_string(&duck_sorted).expect("serialize duck");
    assert_eq!(duck_json, rust_json, "canonical JSON diverged");
    // The fixture exercises 12 winner entries (13 chunks; c-ghost
    // is existing-only and gets no entry — pinned independently by
    // spot_check_fixture_semantics).
    assert_eq!(duck_sorted.len(), 12, "expected 12 winner entries");
}

#[test]
fn spot_check_fixture_semantics() {
    let (incoming, existing) = load_fixture();
    let core = DuckCore::open_in_memory().expect("duck core opens");
    let duck_winners =
        dedup_winners(&core, &incoming, &to_duck_existing(&existing)).expect("duck leg selects");
    // gemini beats cohere.
    let w = &duck_winners["c-gemini-beats-cohere"];
    assert_eq!(w.winner_rank, 1);
    assert_eq!(w.winner_models, vec!["gemini-embedding-001"]);
    assert!(w.to_replace.is_empty());
    // Same-step coexistence: both nemotron rows win.
    let w = &duck_winners["c-same-step-nvidia"];
    assert_eq!(w.winner_rank, 0);
    assert_eq!(
        w.winner_models,
        vec!["nvidia/nemotron-3-embed-1b", "nvidia/nemotron-3.5-embed-1b"]
    );
    // Replace attributed ONCE, to the lexicographically first winner.
    let w = &duck_winners["c-replace-twice"];
    assert_eq!(w.to_replace.len(), 1);
    assert_eq!(w.to_replace[0].model, "gemini-embedding-001");
    assert_eq!(
        w.to_replace[0].attributed_winner,
        "nvidia/nemotron-3-embed-1b"
    );
    // Skip case: winner pre-existing, winner_models empty, no replace.
    let w = &duck_winners["c-skip"];
    assert_eq!(w.winner_rank, 1);
    assert!(w.winner_models.is_empty());
    assert!(w.to_replace.is_empty());
    // Existing-only chunk: no entry.
    assert!(!duck_winners.contains_key("c-ghost"));
    // Duplicate existing rows: one replace.
    let w = &duck_winners["c-dup-existing"];
    assert_eq!(w.to_replace.len(), 1);
    // Two existing rows to replace, ordered by model (cohere < gemini).
    let w = &duck_winners["c-two-existing"];
    assert_eq!(w.to_replace.len(), 2);
    assert_eq!(w.to_replace[0].model, "embed-english-v3.0");
    assert_eq!(w.to_replace[1].model, "gemini-embedding-001");
    // Same-step existing coexistence: no replace (same rank).
    let w = &duck_winners["c-cf-beats-nothing"];
    assert_eq!(w.winner_rank, 4);
    assert_eq!(w.winner_models, vec!["@cf/baai/bge-small-en-v1.5"]);
    assert!(w.to_replace.is_empty());
}

#[test]
fn plan_ranks_match_loader_plan_rank() {
    // Cross-check: every PLAN_RANKS entry ranks the same under the
    // loader's plan_rank, and every loader-rankable string is in
    // PLAN_RANKS. A drift in either table fails here.
    assert_eq!(PLAN_RANKS.len(), 10);
    for (model, rank) in PLAN_RANKS {
        let loader_rank = plan_rank(model).expect("loader ranks the model");
        let loader_rank_n = match loader_rank {
            PlanRank::Nvidia => 0,
            PlanRank::Gemini => 1,
            PlanRank::Mistral => 2,
            PlanRank::Cohere => 3,
            PlanRank::Cloudflare => 4,
        };
        assert_eq!(*rank, loader_rank_n, "rank drift for {model}");
    }
    // The loader's known-wrong strings fail on both sides.
    for bad in [
        "nvidia/nemotron-3.5",
        "nvidia/llama-3.1-nemotron-70b-instruct",
        "gemini/text-embedding-004",
        "cohere/embed-english-v3.0",
        "mistral/mistral-embed",
        "unknown/model",
    ] {
        assert!(plan_rank(bad).is_err(), "loader ranks {bad}");
        assert!(
            !PLAN_RANKS.iter().any(|(m, _)| *m == bad),
            "PLAN_RANKS contains {bad}"
        );
    }
}

#[test]
fn empty_incoming_set_with_existing_rows_agrees() {
    // A chunk key with an EMPTY incoming model set + existing rows:
    // the Rust leg selects the winner from the existing rows
    // (winner_models empty); the SQL must do the same (driven from
    // duck_chunks, not from incoming rows). The loader never
    // constructs empty sets, but the legs must agree if one appears.
    let mut incoming: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    incoming.insert("c-empty".to_string(), BTreeSet::new());
    incoming.insert(
        "c-normal".to_string(),
        BTreeSet::from(["gemini-embedding-001".to_string()]),
    );
    let existing: HashMap<String, Vec<ExistingRow>> = HashMap::from([(
        "c-empty".to_string(),
        vec![ExistingRow {
            chunk_id: "c-empty".to_string(),
            model: "embed-english-v3.0".to_string(),
            config: "c".to_string(),
        }],
    )]);
    let rust_winners = select_winners(&incoming, &existing).expect("rust leg selects");
    let core = DuckCore::open_in_memory().expect("duck core opens");
    let duck_winners =
        dedup_winners(&core, &incoming, &to_duck_existing(&existing)).expect("duck leg selects");
    assert_eq!(duck_to_sorted(&duck_winners), rust_to_duck(&rust_winners));
    let w = &duck_winners["c-empty"];
    assert_eq!(w.winner_rank, 3);
    assert!(w.winner_models.is_empty());
    assert!(w.to_replace.is_empty());
}

#[test]
fn unknown_model_fails_both_legs() {
    let incoming: BTreeMap<String, BTreeSet<String>> = BTreeMap::from([(
        "c1".to_string(),
        BTreeSet::from(["unknown/model".to_string()]),
    )]);
    let existing: HashMap<String, Vec<ExistingRow>> = HashMap::new();
    assert!(select_winners(&incoming, &existing).is_err());
    let core = DuckCore::open_in_memory().expect("duck core opens");
    assert!(dedup_winners(&core, &incoming, &HashMap::new()).is_err());
}
