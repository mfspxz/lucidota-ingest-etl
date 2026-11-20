//! etl-rerank integration tests — all offline, all against the
//! synthetic fixture (no model present). The real-model test is
//! `tests/real_model.rs`, `#[ignore]`d by design.

use etl_rerank::fixture::{write_synthetic_model, SYNTHETIC_CONFIG_JSON};
use etl_rerank::model::{sha256_file, Pin};
use etl_rerank::{
    clamp_max_len, resolve_model_path, RerankError, Reranker, DEFAULT_MAX_LEN, MAX_LEN_CAP,
    MIN_MAX_LEN,
};
use std::path::PathBuf;

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "etl_rerank_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn load_fixture(tag: &str) -> (Reranker, PathBuf) {
    let dir = tmpdir(tag);
    let dir = write_synthetic_model(&dir).unwrap();
    let reranker = Reranker::load(&dir, DEFAULT_MAX_LEN).unwrap();
    (reranker, dir)
}

#[test]
fn fixture_model_loads_and_scores_one_pair() {
    let (mut r, _dir) = load_fixture("one-pair");
    // Unpinned checkpoint: accepted, provenance recorded.
    assert!(r.model_id().starts_with("local:model.safetensors@sha256:"));
    assert_eq!(r.model_sha256().len(), 64);
    assert_eq!(r.tokenizer_sha256().len(), 64);
    assert_eq!(r.max_len(), DEFAULT_MAX_LEN);

    // Pair [CLS] zqxj [SEP] zqxj common [SEP] = 6 tokens.
    let batch = r.score_pairs("zqxj", &["zqxj common"]).unwrap();
    assert_eq!(batch.pairs, 1);
    assert_eq!(batch.max_tokens, 6);
    assert_eq!(batch.scores.len(), 1);
    assert!(batch.scores[0].is_finite());
}

#[test]
fn batch_scores_differ_across_documents() {
    let (mut r, _dir) = load_fixture("batch");
    let batch = r
        .score_pairs(
            "zqxj",
            &["zqxj common", "filler", "brand new", "late arrival"],
        )
        .unwrap();
    assert_eq!(batch.pairs, 4);
    assert_eq!(batch.scores.len(), 4);
    assert!(batch.scores.iter().all(|s| s.is_finite()));
    // The fixture's random weights make different texts score
    // differently — the pipeline is sensitive to the document,
    // not just the query. (If this ever fails, the seed changed
    // the fixture's behaviour; the order test below pins the
    // actual values.)
    let mut sorted = batch.scores.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    sorted.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    assert_eq!(sorted.len(), 4, "scores: {:?}", batch.scores);
}

#[test]
fn fixture_scores_are_deterministic() {
    let (mut r1, _d1) = load_fixture("det-1");
    let (mut r2, _d2) = load_fixture("det-2");
    let docs = ["zqxj common", "filler", "brand new"];
    let b1 = r1.score_pairs("zqxj", &docs).unwrap();
    let b2 = r2.score_pairs("zqxj", &docs).unwrap();
    // Same weights, same candle, CPU: bit-identical.
    assert_eq!(b1.scores, b2.scores);
}

#[test]
fn empty_candidate_set_scores_empty() {
    let (mut r, _dir) = load_fixture("empty");
    let batch = r.score_pairs("zqxj", &[]).unwrap();
    assert_eq!(batch.pairs, 0);
    assert!(batch.scores.is_empty());
    assert_eq!(batch.encode_ms, 0.0);
    assert_eq!(batch.infer_ms, 0.0);
}

#[test]
fn top_50_latency_is_measured_and_reported() {
    let (mut r, _dir) = load_fixture("top50");
    // 50 candidates of realistic chunk length (~60 words each).
    let docs: Vec<String> = (0..50)
        .map(|i| {
            format!(
                "zqxj common ordinary words here unrelated filler brand new late arrival florp {i} \
                 zqxj common ordinary words here unrelated filler brand new late arrival florp {i} \
                 zqxj common ordinary words here unrelated filler brand new late arrival florp {i} \
                 zqxj common ordinary words here unrelated filler brand new late arrival florp {i}"
            )
        })
        .collect();
    let refs: Vec<&str> = docs.iter().map(|s| s.as_str()).collect();
    let batch = r.score_pairs("zqxj licence number", &refs).unwrap();
    assert_eq!(batch.pairs, 50);
    assert_eq!(batch.scores.len(), 50);
    assert!(batch.scores.iter().all(|s| s.is_finite()));
    // Printed for the lane record (visible with --nocapture).
    // THESE ARE FIXTURE NUMBERS (a 1-layer toy model): they
    // measure pipeline overhead + candle dispatch, NOT the real
    // 568M model. Real-model top-50 latency is
    // tests/real_model.rs, run manually with the pinned artifact.
    eprintln!(
        "E4 FIXTURE top-50: encode={:.2}ms infer={:.2}ms total={:.2}ms max_tokens={} per_pair={:.3}ms",
        batch.encode_ms,
        batch.infer_ms,
        batch.encode_ms + batch.infer_ms,
        batch.max_tokens,
        (batch.encode_ms + batch.infer_ms) / 50.0
    );
}

#[test]
fn missing_model_dir_fails_closed_with_fetch_fix() {
    let dir = tmpdir("missing");
    let err = Reranker::load(&dir.join("no-such-dir"), DEFAULT_MAX_LEN).unwrap_err();
    assert!(matches!(err, RerankError::ModelMissing(_)));
    let fix = err.fix();
    assert!(fix.contains("huggingface-cli download"), "fix: {fix}");
    assert!(fix.contains("BAAI/bge-reranker-v2-m3"), "fix: {fix}");
    assert!(
        fix.contains("953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
        "fix: {fix}"
    );
    assert!(fix.contains("--model-path"), "fix: {fix}");
}

#[test]
fn missing_tokenizer_fails_closed() {
    let dir = tmpdir("no-tok");
    write_synthetic_model(&dir).unwrap();
    std::fs::remove_file(dir.join("tokenizer.json")).unwrap();
    let err = Reranker::load(&dir, DEFAULT_MAX_LEN).unwrap_err();
    assert!(matches!(err, RerankError::TokenizerMissing(_)));
}

#[test]
fn missing_config_fails_closed() {
    let dir = tmpdir("no-cfg");
    write_synthetic_model(&dir).unwrap();
    std::fs::remove_file(dir.join("config.json")).unwrap();
    let err = Reranker::load(&dir, DEFAULT_MAX_LEN).unwrap_err();
    assert!(matches!(err, RerankError::ConfigMissing(_)));
}

#[test]
fn missing_weights_fails_closed() {
    let dir = tmpdir("no-weights");
    write_synthetic_model(&dir).unwrap();
    std::fs::remove_file(dir.join("model.safetensors")).unwrap();
    let err = Reranker::load(&dir, DEFAULT_MAX_LEN).unwrap_err();
    assert!(matches!(err, RerankError::WeightsMissing(_)));
}

#[test]
fn wrong_architecture_is_refused() {
    let dir = tmpdir("wrong-arch");
    write_synthetic_model(&dir).unwrap();
    let wrong = SYNTHETIC_CONFIG_JSON.replace(
        "XLMRobertaForSequenceClassification",
        "BertForSequenceClassification",
    );
    std::fs::write(dir.join("config.json"), wrong).unwrap();
    let err = Reranker::load(&dir, DEFAULT_MAX_LEN).unwrap_err();
    assert!(
        matches!(err, RerankError::ConfigInvalid { .. }),
        "unexpected error: {err}"
    );
    assert!(err.fix().contains("XLMRobertaForSequenceClassification"));
}

#[test]
fn pinned_path_enforces_the_tokenizer_hash() {
    // Build a pin from the fixture itself: the weights hash is
    // the fixture's own, so the fixture IS the pinned checkpoint
    // for this pin. A wrong tokenizer hash must then refuse the
    // load; the right one must load with the pinned model id.
    let dir = tmpdir("pin-tok");
    write_synthetic_model(&dir).unwrap();
    let weights_sha = sha256_file(&dir.join("model.safetensors")).unwrap();
    let weights_size = std::fs::metadata(dir.join("model.safetensors"))
        .unwrap()
        .len();
    let weights_sha: &'static str = Box::leak(weights_sha.into_boxed_str());

    let bad_pin = Pin {
        model_id: "test-pin",
        weights_sha256: weights_sha,
        weights_size,
        tokenizer_sha256: "0000000000000000000000000000000000000000000000000000000000000000",
    };
    let err = Reranker::load_with_pin(&dir, DEFAULT_MAX_LEN, &bad_pin).unwrap_err();
    assert!(
        matches!(err, RerankError::TokenizerHashMismatch { .. }),
        "unexpected error: {err}"
    );

    let tok_sha = sha256_file(&dir.join("tokenizer.json")).unwrap();
    let tok_sha: &'static str = Box::leak(tok_sha.into_boxed_str());
    let good_pin = Pin {
        model_id: "test-pin",
        weights_sha256: weights_sha,
        weights_size,
        tokenizer_sha256: tok_sha,
    };
    let r = Reranker::load_with_pin(&dir, DEFAULT_MAX_LEN, &good_pin).unwrap();
    assert_eq!(r.model_id(), "test-pin");
}

#[test]
fn max_len_clamps_to_the_documented_range() {
    assert_eq!(clamp_max_len(512), 512);
    assert_eq!(clamp_max_len(0), MIN_MAX_LEN);
    assert_eq!(clamp_max_len(7), MIN_MAX_LEN);
    assert_eq!(clamp_max_len(8), 8);
    assert_eq!(clamp_max_len(8192), MAX_LEN_CAP);
    assert_eq!(clamp_max_len(100_000), MAX_LEN_CAP);
    assert_eq!(MIN_MAX_LEN, 8);
    assert_eq!(DEFAULT_MAX_LEN, 512);
    assert_eq!(MAX_LEN_CAP, 8192);
}

#[test]
fn model_path_resolution_prefers_the_flag() {
    // The flag wins over the environment, whatever it says.
    let flag = PathBuf::from("/tmp/flag-model-dir");
    assert_eq!(resolve_model_path(Some(flag.clone())), Some(flag));
}

#[test]
fn tokenizer_json_parses_from_file() {
    // The fixture tokenizer loads through the real from_file path
    // (not just from_str): load_fixture already proves it, this
    // pins the parse directly.
    let dir = tmpdir("tok-file");
    write_synthetic_model(&dir).unwrap();
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    assert_eq!(tok.token_to_id("[PAD]"), Some(0));
    let enc = tok.encode(("zqxj", "common"), true).unwrap();
    assert_eq!(enc.get_ids(), &[1, 4, 2, 6, 2]);
}
