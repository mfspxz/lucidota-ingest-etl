//! Test support: a minimal synthetic cross-encoder checkpoint
//! (`config.json` + `model.safetensors` + `tokenizer.json`),
//! built entirely in memory with no weights and no downloads.
//!
//! TEST-ONLY by design. Production code never calls this module
//! (pinned by `tests/no_network.rs` — the grep test asserts no
//! production module references `fixture::`). It exists so the
//! default test suite is green with no model present: the loader,
//! the config validation, the tokenizer, the batch forward pass,
//! and the score extraction all run against this fixture, and
//! the real-model tests are `#[ignore]`d.
//!
//! The checkpoint is a real (tiny) `XLMRobertaForSequenceClassification`:
//! 1 layer, hidden 16, 2 heads, intermediate 32, vocab 16,
//! max positions 1024 — loaded through the exact production path
//! (`Reranker::load`), not a mock. The position table is 1024
//! (not 32) so any pair at the 512-token default cap fits: candle
//! derives position ids from the attention mask, and they run to
//! the pair length plus the pad id. The weights are deterministic
//! pseudo-random values from a fixed-seed xorshift generator
//! (LayerNorm weights 1.0 / bias 0.0, the canonical init), so
//! the scores are deterministic for a pinned candle version but
//! carry no meaning: different texts give different scores,
//! which is all the pipeline tests need. It proves the PLUMBING,
//! not the quality: real-model quality is the `#[ignore]`d
//! test's job.
//!
//! The tokenizer is a minimal WordPiece tokenizer with a tiny
//! vocab (the E1 fixture words, so rerank tests can predict
//! which documents the fixture ranks where). Unknown words fall
//! back to `[UNK]` (id 3).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The synthetic checkpoint's config: every field candle's
/// `xlm_roberta::Config` requires, plus the architecture fields
/// the loader validates.
pub const SYNTHETIC_CONFIG_JSON: &str = r#"{
  "architectures": ["XLMRobertaForSequenceClassification"],
  "model_type": "xlm-roberta",
  "hidden_size": 16,
  "layer_norm_eps": 0.00001,
  "attention_probs_dropout_prob": 0.1,
  "hidden_dropout_prob": 0.1,
  "num_attention_heads": 2,
  "position_embedding_type": "absolute",
  "intermediate_size": 32,
  "hidden_act": "gelu",
  "num_hidden_layers": 1,
  "vocab_size": 16,
  "max_position_embeddings": 1024,
  "type_vocab_size": 1,
  "pad_token_id": 0,
  "bos_token_id": 1,
  "eos_token_id": 2
}"#;

/// Minimal WordPiece tokenizer JSON for the synthetic model.
/// Vocab: the E1 fixture words plus specials; everything else is
/// `[UNK]` (id 3). `[PAD]` is id 0, matching the config's
/// `pad_token_id`.
pub const SYNTHETIC_TOKENIZER_JSON: &str = r###"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [
      {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
      {"Sequence": {"id": "A", "type_id": 0}},
      {"SpecialToken": {"id": "[SEP]", "type_id": 0}}
    ],
    "pair": [
      {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
      {"Sequence": {"id": "A", "type_id": 0}},
      {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
      {"Sequence": {"id": "B", "type_id": 1}},
      {"SpecialToken": {"id": "[SEP]", "type_id": 1}}
    ],
    "special_tokens": {
      "[CLS]": {"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]},
      "[SEP]": {"id": "[SEP]", "ids": [2], "tokens": ["[SEP]"]}
    }
  },
  "decoder": null,
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {
      "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
      "zqxj": 4, "florp": 5, "common": 6, "ordinary": 7, "words": 8, "here": 9,
      "unrelated": 10, "filler": 11, "late": 12, "arrival": 13, "brand": 14, "new": 15
    }
  }
}"###;

/// Deterministic PRNG (xorshift64, fixed seed) for the fixture
/// weights. Same seed, same weights, same scores — every run.
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Uniform value in [-0.5, 0.5).
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() % 1000) as f32 / 1000.0 - 0.5
    }
}

fn random_tensor(
    rng: &mut XorShift64,
    rows: usize,
    cols: usize,
    device: &candle_core::Device,
) -> Result<candle_core::Tensor, candle_core::Error> {
    let values: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32()).collect();
    candle_core::Tensor::from_vec(values, (rows, cols), device)
}

fn random_vector(
    rng: &mut XorShift64,
    len: usize,
    device: &candle_core::Device,
) -> Result<candle_core::Tensor, candle_core::Error> {
    let values: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
    candle_core::Tensor::from_vec(values, len, device)
}

fn ones_vector(
    len: usize,
    device: &candle_core::Device,
) -> Result<candle_core::Tensor, candle_core::Error> {
    candle_core::Tensor::ones(len, candle_core::DType::F32, device)
}

fn zeros_vector(
    len: usize,
    device: &candle_core::Device,
) -> Result<candle_core::Tensor, candle_core::Error> {
    candle_core::Tensor::zeros(len, candle_core::DType::F32, device)
}

/// All tensors the tiny model loads, keyed by the safetensors
/// name candle's `XLMRobertaForSequenceClassification` reads.
/// Shapes follow the config (hidden 16, heads 2, intermediate
/// 32, 1 layer, vocab 16, positions 1024, types 1) and candle's
/// linear layout (weight `[out, in]`).
fn synthetic_tensors(
    device: &candle_core::Device,
) -> Result<HashMap<String, candle_core::Tensor>, candle_core::Error> {
    let mut rng = XorShift64::new(0xE4_F1_0C_E4);
    let mut tensors: HashMap<String, candle_core::Tensor> = HashMap::new();
    let mut put = |name: &str, t: candle_core::Tensor| {
        tensors.insert(name.to_string(), t);
    };

    // Embeddings.
    put(
        "roberta.embeddings.word_embeddings.weight",
        random_tensor(&mut rng, 16, 16, device)?,
    );
    put(
        "roberta.embeddings.position_embeddings.weight",
        random_tensor(&mut rng, 1024, 16, device)?,
    );
    put(
        "roberta.embeddings.token_type_embeddings.weight",
        random_tensor(&mut rng, 1, 16, device)?,
    );
    put(
        "roberta.embeddings.LayerNorm.weight",
        ones_vector(16, device)?,
    );
    put(
        "roberta.embeddings.LayerNorm.bias",
        zeros_vector(16, device)?,
    );

    // The one encoder layer.
    let l = "roberta.encoder.layer.0";
    for part in ["query", "key", "value"] {
        put(
            &format!("{l}.attention.self.{part}.weight"),
            random_tensor(&mut rng, 16, 16, device)?,
        );
        put(
            &format!("{l}.attention.self.{part}.bias"),
            random_vector(&mut rng, 16, device)?,
        );
    }
    put(
        &format!("{l}.attention.output.dense.weight"),
        random_tensor(&mut rng, 16, 16, device)?,
    );
    put(
        &format!("{l}.attention.output.dense.bias"),
        random_vector(&mut rng, 16, device)?,
    );
    put(
        &format!("{l}.attention.output.LayerNorm.weight"),
        ones_vector(16, device)?,
    );
    put(
        &format!("{l}.attention.output.LayerNorm.bias"),
        zeros_vector(16, device)?,
    );
    put(
        &format!("{l}.intermediate.dense.weight"),
        random_tensor(&mut rng, 32, 16, device)?,
    );
    put(
        &format!("{l}.intermediate.dense.bias"),
        random_vector(&mut rng, 32, device)?,
    );
    put(
        &format!("{l}.output.dense.weight"),
        random_tensor(&mut rng, 16, 32, device)?,
    );
    put(
        &format!("{l}.output.dense.bias"),
        random_vector(&mut rng, 16, device)?,
    );
    put(
        &format!("{l}.output.LayerNorm.weight"),
        ones_vector(16, device)?,
    );
    put(
        &format!("{l}.output.LayerNorm.bias"),
        zeros_vector(16, device)?,
    );

    // Classification head (1 label).
    put(
        "classifier.dense.weight",
        random_tensor(&mut rng, 16, 16, device)?,
    );
    put(
        "classifier.dense.bias",
        random_vector(&mut rng, 16, device)?,
    );
    put(
        "classifier.out_proj.weight",
        random_tensor(&mut rng, 1, 16, device)?,
    );
    put(
        "classifier.out_proj.bias",
        random_vector(&mut rng, 1, device)?,
    );

    Ok(tensors)
}

/// Write the synthetic checkpoint into `dir` (flat layout:
/// `config.json` + `model.safetensors` + `tokenizer.json`).
/// Returns the directory. The weights are a synthetic
/// checkpoint, so the loader takes the unpinned path (hash
/// recorded, not enforced).
pub fn write_synthetic_model(dir: &Path) -> Result<PathBuf, Box<dyn std::error::Error>> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), SYNTHETIC_CONFIG_JSON)?;
    std::fs::write(dir.join("tokenizer.json"), SYNTHETIC_TOKENIZER_JSON)?;
    let device = candle_core::Device::Cpu;
    let tensors = synthetic_tensors(&device)?;
    candle_core::safetensors::save(&tensors, dir.join("model.safetensors"))?;
    Ok(dir.to_path_buf())
}
