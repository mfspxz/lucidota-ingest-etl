//! Real-model proof for etl-rerank — `#[ignore]`d by design.
//!
//! The default suite must be green with no model present, so this
//! test never runs in `cargo test`. Run it manually, once, with
//! the pinned artifact on disk:
//!
//! ```sh
//! huggingface-cli download BAAI/bge-reranker-v2-m3 \
//!   --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e \
//!   --local-dir /tmp/bge-reranker-v2-m3
//! CHIMNEY_RERANKER_MODEL=/tmp/bge-reranker-v2-m3 \
//!   cargo test -p etl-rerank --test real_model -- --ignored --nocapture
//! ```
//!
//! What it proves (and prints for the record):
//!
//! 1. The pinned artifact loads: weights hash verified, tokenizer
//!    verified, config architecture validated, model id is the
//!    pinned repo + revision.
//! 2. A relevance ordering the fixture cannot fake: the query
//!    "licence number RTB910237063" must rank the chunks that
//!    actually contain the licence number above the unrelated
//!    chunks.
//! 3. Top-50 latency on the REAL 568M model: load ms, encode ms,
//!    infer ms, per-pair ms. Record the numbers in the lane
//!    report — the fixture numbers in tests/rerank.rs measure
//!    pipeline overhead only.
//!
//! Without CHIMNEY_RERANKER_MODEL set, the test prints a skip
//! line and passes (it must never fail for lack of a model).

use etl_rerank::{Reranker, DEFAULT_MAX_LEN};

const QUERY: &str = "licence number RTB910237063";

const DOCS: [&str; 5] = [
    "The tenancy dispute file RTB910237063 concerns 5490 Ash Street and the licence number on record.",
    "Ordinary words here about the weather and the garden and nothing at all relevant.",
    "Unrelated filler text about cooking rice and mending a bicycle chain in the rain.",
    "A second mention of the file RTB910237063 with the licence number and the Ash Street address.",
    "Brand new late arrival filler with no identifiers and no connection to the query.",
];

#[test]
#[ignore]
fn real_model_ranks_the_relevant_chunk_first() {
    let model_path = match std::env::var("CHIMNEY_RERANKER_MODEL") {
        Ok(v) if !v.trim().is_empty() => v,
        _ => {
            eprintln!("SKIP: CHIMNEY_RERANKER_MODEL is not set — no model present (see the file header for the manual procedure)");
            return;
        }
    };
    let load_start = std::time::Instant::now();
    let mut reranker = Reranker::load(std::path::Path::new(&model_path), DEFAULT_MAX_LEN).unwrap();
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(
        reranker.model_id(),
        "BAAI/bge-reranker-v2-m3@953dc6f6",
        "model id must be the pinned artifact"
    );
    eprintln!(
        "E4 REAL-MODEL load: {load_ms:.0}ms model={}",
        reranker.model_id()
    );

    let batch = reranker.score_pairs(QUERY, &DOCS).unwrap();
    assert_eq!(batch.scores.len(), DOCS.len());
    assert!(batch.scores.iter().all(|s| s.is_finite()));
    for (i, (doc, score)) in DOCS.iter().zip(batch.scores.iter()).enumerate() {
        eprintln!(
            "  doc[{i}] score={score:.4} :: {}",
            &doc[..doc.len().min(60)]
        );
    }
    // Both licence-number chunks must outscore every unrelated chunk.
    let relevant = batch.scores[0].min(batch.scores[3]);
    for (i, s) in batch.scores.iter().enumerate() {
        if i != 0 && i != 3 {
            assert!(
                relevant > *s,
                "relevant chunk must outscore doc[{i}]: {relevant} vs {s}"
            );
        }
    }
    eprintln!(
        "E4 REAL-MODEL top-5: encode={:.2}ms infer={:.2}ms",
        batch.encode_ms, batch.infer_ms
    );
}

#[test]
#[ignore]
fn real_model_top_50_latency() {
    let model_path = match std::env::var("CHIMNEY_RERANKER_MODEL") {
        Ok(v) if !v.trim().is_empty() => v,
        _ => {
            eprintln!("SKIP: CHIMNEY_RERANKER_MODEL is not set — no model present (see the file header for the manual procedure)");
            return;
        }
    };
    let mut reranker = Reranker::load(std::path::Path::new(&model_path), DEFAULT_MAX_LEN).unwrap();
    // 50 candidates of realistic chunk length.
    let docs: Vec<String> = (0..50)
        .map(|i| {
            format!(
                "The tenancy file RTB910237063 and licence number {i} at 5490 Ash Street \
                 with ordinary words here unrelated filler brand new late arrival florp common \
                 zqxj common ordinary words here unrelated filler brand new late arrival"
            )
        })
        .collect();
    let refs: Vec<&str> = docs.iter().map(|s| s.as_str()).collect();
    // Warm run (first inference includes rayon warmup).
    let _ = reranker.score_pairs(QUERY, &refs).unwrap();
    let batch = reranker.score_pairs(QUERY, &refs).unwrap();
    assert_eq!(batch.scores.len(), 50);
    assert!(batch.scores.iter().all(|s| s.is_finite()));
    eprintln!(
        "E4 REAL-MODEL top-50 (warm): encode={:.2}ms infer={:.2}ms total={:.2}ms max_tokens={} per_pair={:.3}ms",
        batch.encode_ms,
        batch.infer_ms,
        batch.encode_ms + batch.infer_ms,
        batch.max_tokens,
        (batch.encode_ms + batch.infer_ms) / 50.0
    );
}
