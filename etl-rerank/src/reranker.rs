//! The local cross-encoder reranker: tokenizer + candle model,
//! one batch run per candidate set.
//!
//! Contract (the bge-reranker-v2-m3 safetensors checkpoint):
//!
//! - Inputs: `input_ids` + `attention_mask` + `token_type_ids`
//!   (all u32), shape `[batch, seq]`. XLM-RoBERTa has a single
//!   token type, so `token_type_ids` is all zeros — the
//!   tokenizer's own type ids (0 for the query, 1 for the
//!   document) are NOT passed through, because the type embedding
//!   table has exactly one row and a 1 would index out of bounds.
//! - Output: one f32 `logits` tensor, `[batch, 1]` — one
//!   relevance logit per (query, document) pair. Higher is more
//!   relevant. No sigmoid is applied: the raw logit is the score
//!   (FlagEmbedding's `compute_score` returns the raw logit too;
//!   ranking only needs the order).
//! - Tokenization: the model's own `tokenizer.json`, pair-encoded
//!   as `[CLS] query [SEP] document [SEP]` (XLM-RoBERTa special
//!   tokens come from the tokenizer file, not from hardcoded ids).
//!   Truncation is longest-first at [`DEFAULT_MAX_LEN`] tokens.
//!
//! Batching: the whole candidate set goes through ONE forward
//! pass, padded to the longest pair in the batch. A top-50
//! rerank is one inference call, not fifty.
//!
//! Device: CPU only. This crate is the local-rerank lane; GPU
//! execution providers are out of scope (and this box has no
//! GPU). The weights are memory-mapped (`from_mmaped_safetensors`),
//! so load does not copy the 2.27 GB checkpoint into RAM up
//! front — the OS pages it in as the model reads it.

use crate::error::RerankError;
use crate::model::{model_files, sha256_file, verify_weights, Pin, BAAI_PIN};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::xlm_roberta::{
    Config as XlmConfig, XLMRobertaForSequenceClassification,
};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::utils::truncation::{TruncationDirection, TruncationParams, TruncationStrategy};
use tokenizers::Tokenizer;

/// Default pair length cap (tokens). The model's own context is
/// 8,192; 512 is the FlagEmbedding / sentence-transformers
/// default for this model and the sane CPU operating point — a
/// 512-token pair is ~1/16th the compute of an 8K pair, and
/// CHIMNEY chunks are short.
pub const DEFAULT_MAX_LEN: usize = 512;

/// Longest pair this crate will run (tokens). Above this the
/// model's 8,194 position embeddings are the wall, not us.
pub const MAX_LEN_CAP: usize = 8192;

/// Shortest pair this crate will run (tokens). Below this the
/// pair template itself (`<s> query </s> document </s>`) cannot
/// hold a query and a document.
pub const MIN_MAX_LEN: usize = 8;

/// Clamp a requested max length to the sane range, documented
/// above.
pub fn clamp_max_len(max_len: usize) -> usize {
    max_len.clamp(MIN_MAX_LEN, MAX_LEN_CAP)
}

/// The architecture this crate loads. Anything else in
/// `config.json` is refused at load — pointing `--model-path` at
/// an embedding model or a BERT checkpoint is an operator error,
/// caught here, not a silent wrong answer.
const EXPECTED_ARCHITECTURE: &str = "XLMRobertaForSequenceClassification";
const EXPECTED_MODEL_TYPE: &str = "xlm-roberta";

/// One scored batch: the scores, in the same order as the input
/// documents, plus the timings the retrieval meta reports.
#[derive(Debug, Clone)]
pub struct ScoreBatch {
    /// One logit per document, input order.
    pub scores: Vec<f32>,
    /// Number of pairs scored (== scores.len()).
    pub pairs: usize,
    /// Longest tokenized pair in this batch (after truncation).
    pub max_tokens: usize,
    /// Tokenization wall time, milliseconds.
    pub encode_ms: f64,
    /// Candle forward wall time for the single batch run,
    /// milliseconds.
    pub infer_ms: f64,
}

/// A loaded cross-encoder reranker: tokenizer + model + the
/// provenance of both.
pub struct Reranker {
    model: XLMRobertaForSequenceClassification,
    tokenizer: Tokenizer,
    device: Device,
    model_id: String,
    model_sha256: String,
    tokenizer_sha256: String,
    max_len: usize,
    pad_id: u32,
}

// Manual Debug: the candle model and the tokenizer do not
// implement Debug, so derive cannot. The provenance fields are
// the informative half anyway.
impl std::fmt::Debug for Reranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reranker")
            .field("model_id", &self.model_id)
            .field("model_sha256", &self.model_sha256)
            .field("tokenizer_sha256", &self.tokenizer_sha256)
            .field("max_len", &self.max_len)
            .field("pad_id", &self.pad_id)
            .finish_non_exhaustive()
    }
}

impl Reranker {
    /// Load a reranker from a local model directory
    /// (`config.json` + `model.safetensors` + `tokenizer.json`)
    /// against the production pin ([`BAAI_PIN`]).
    ///
    /// Fails closed on every problem, with a B3 fix line. Never
    /// downloads anything: the directory must already be on disk.
    pub fn load(model_dir: &Path, max_len: usize) -> Result<Self, RerankError> {
        Self::load_with_pin(model_dir, max_len, &BAAI_PIN)
    }

    /// Load against an explicit pin. Production callers use
    /// [`Reranker::load`]; tests pass a pin computed from a
    /// synthetic checkpoint to exercise the pinned path.
    pub fn load_with_pin(model_dir: &Path, max_len: usize, pin: &Pin) -> Result<Self, RerankError> {
        let max_len = clamp_max_len(max_len);
        if !model_dir.is_dir() {
            return Err(RerankError::ModelMissing(model_dir.to_path_buf()));
        }
        let files = model_files(model_dir);

        // Config: must exist, must parse, must be this model.
        if !files.config.is_file() {
            return Err(RerankError::ConfigMissing(model_dir.to_path_buf()));
        }
        let config_text =
            std::fs::read_to_string(&files.config).map_err(|source| RerankError::Io {
                path: files.config.clone(),
                source,
            })?;
        let cfg = parse_config(&config_text, model_dir)?;

        // Weights: size cap + hash; pinned or recorded.
        if !files.weights.is_file() {
            return Err(RerankError::WeightsMissing(model_dir.to_path_buf()));
        }
        let weights = verify_weights(&files.weights, pin)?;

        // Tokenizer: must exist; hash-enforced when the weights
        // matched the pin.
        if !files.tokenizer.is_file() {
            return Err(RerankError::TokenizerMissing(model_dir.to_path_buf()));
        }
        let tokenizer_sha256 = sha256_file(&files.tokenizer)?;
        if weights.pinned && tokenizer_sha256 != pin.tokenizer_sha256 {
            return Err(RerankError::TokenizerHashMismatch {
                path: files.tokenizer.clone(),
                model_id: pin.model_id,
                expected: pin.tokenizer_sha256.to_string(),
                got: tokenizer_sha256,
            });
        }
        let mut tokenizer = Tokenizer::from_file(&files.tokenizer).map_err(|source| {
            RerankError::TokenizerLoad {
                path: files.tokenizer.clone(),
                source,
            }
        })?;
        tokenizer.with_truncation(Some(TruncationParams {
            max_length: max_len,
            strategy: TruncationStrategy::LongestFirst,
            stride: 0,
            direction: TruncationDirection::Right,
        }))?;

        // Model: memory-mapped safetensors, CPU, fp32 (the
        // checkpoint's dtype). The mmap is read-only and the file
        // was hash-verified above; a concurrent modification
        // between the hash and the read is an operator error, and
        // the tensors are consumed at construction, not held.
        let device = Device::Cpu;
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[files.weights.clone()], DType::F32, &device)?
        };
        let model = XLMRobertaForSequenceClassification::new(1, &cfg, vb)?;

        let model_id = if weights.pinned {
            pin.model_id.to_string()
        } else {
            let short = weights.sha256.chars().take(16).collect::<String>();
            format!("local:model.safetensors@sha256:{short}")
        };

        Ok(Self {
            model,
            tokenizer,
            device,
            model_id,
            model_sha256: weights.sha256,
            tokenizer_sha256,
            max_len,
            pad_id: cfg.pad_token_id,
        })
    }

    /// Model identity for the output meta: the pinned id, or
    /// `local:model.safetensors@sha256:<prefix>` for an unpinned
    /// checkpoint.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// sha256 of the loaded `model.safetensors`.
    pub fn model_sha256(&self) -> &str {
        &self.model_sha256
    }

    /// sha256 of the loaded `tokenizer.json`.
    pub fn tokenizer_sha256(&self) -> &str {
        &self.tokenizer_sha256
    }

    /// Effective max pair length (after clamping).
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Score one query against many documents: one logit per
    /// document, input order. Empty input scores empty — no
    /// forward pass, no error.
    pub fn score_pairs(&mut self, query: &str, docs: &[&str]) -> Result<ScoreBatch, RerankError> {
        if docs.is_empty() {
            return Ok(ScoreBatch {
                scores: Vec::new(),
                pairs: 0,
                max_tokens: 0,
                encode_ms: 0.0,
                infer_ms: 0.0,
            });
        }
        let encode_start = Instant::now();
        let mut encoded: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(docs.len());
        let mut max_tokens = 0usize;
        for doc in docs {
            let enc = self.tokenizer.encode((query, *doc), true)?;
            let ids = enc.get_ids().to_vec();
            let mask = enc.get_attention_mask().to_vec();
            if ids.len() > max_tokens {
                max_tokens = ids.len();
            }
            encoded.push((ids, mask));
        }
        let encode_ms = encode_start.elapsed().as_secs_f64() * 1000.0;

        // Pad to the batch max (config pad id + 0 mask).
        // token_type_ids is all zeros: XLM-RoBERTa has one token
        // type, so the tokenizer's 0/1 type ids must NOT be passed
        // through (a 1 would index out of the 1-row table).
        let batch = docs.len();
        let mut flat_ids: Vec<u32> = Vec::with_capacity(batch * max_tokens);
        let mut flat_mask: Vec<u32> = Vec::with_capacity(batch * max_tokens);
        for (ids, mask) in &encoded {
            flat_ids.extend_from_slice(ids);
            flat_mask.extend_from_slice(mask);
            for _ in ids.len()..max_tokens {
                flat_ids.push(self.pad_id);
                flat_mask.push(0);
            }
        }
        let flat_types: Vec<u32> = vec![0; batch * max_tokens];
        let shape = (batch, max_tokens);
        let t_ids = Tensor::from_vec(flat_ids, shape, &self.device)?;
        let t_mask = Tensor::from_vec(flat_mask, shape, &self.device)?;
        let t_types = Tensor::from_vec(flat_types, shape, &self.device)?;

        let infer_start = Instant::now();
        let logits = self.model.forward(&t_ids, &t_mask, &t_types)?;
        let infer_ms = infer_start.elapsed().as_secs_f64() * 1000.0;

        let dims = logits.dims().to_vec();
        if dims.len() != 2 || dims[0] != batch || dims[1] != 1 {
            return Err(RerankError::BadOutputs { got: dims });
        }
        let rows = logits.to_vec2::<f32>()?;
        if rows.len() != batch {
            return Err(RerankError::ScoreCountMismatch {
                got: rows.len(),
                expected: batch,
            });
        }
        let mut scores: Vec<f32> = Vec::with_capacity(batch);
        for (i, row) in rows.iter().enumerate() {
            let s = row
                .first()
                .copied()
                .ok_or(RerankError::ScoreCountMismatch {
                    got: 0,
                    expected: batch,
                })?;
            if !s.is_finite() {
                return Err(RerankError::NonFiniteScore { index: i });
            }
            scores.push(s);
        }
        Ok(ScoreBatch {
            scores,
            pairs: batch,
            max_tokens,
            encode_ms,
            infer_ms,
        })
    }
}

/// Parse and architecture-validate `config.json`: the numeric
/// fields candle needs, plus `architectures` containing
/// `XLMRobertaForSequenceClassification` and `model_type`
/// `xlm-roberta`. The config is the wiring diagram, not the
/// identity — it is parsed, not hash-enforced.
fn parse_config(text: &str, dir: &Path) -> Result<XlmConfig, RerankError> {
    let invalid = |detail: String| RerankError::ConfigInvalid {
        dir: dir.to_path_buf(),
        detail,
    };
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| invalid(format!("does not parse as JSON: {e}")))?;
    let architectures = value
        .get("architectures")
        .and_then(|a| a.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_str()).collect::<Vec<&str>>())
        .unwrap_or_default();
    if !architectures.contains(&EXPECTED_ARCHITECTURE) {
        return Err(invalid(format!(
            "architectures is {architectures:?}, expected [{EXPECTED_ARCHITECTURE}]"
        )));
    }
    let model_type = value.get("model_type").and_then(|v| v.as_str());
    if model_type != Some(EXPECTED_MODEL_TYPE) {
        return Err(invalid(format!(
            "model_type is {model_type:?}, expected {EXPECTED_MODEL_TYPE:?}"
        )));
    }
    serde_json::from_value(value).map_err(|e| invalid(format!("missing or invalid field: {e}")))
}

/// The model path resolution order for the CLI: explicit flag
/// first, then the environment variable. Returns None when
/// neither is set — the caller fails closed with
/// [`RerankError::ModelNotConfigured`].
pub fn resolve_model_path(flag: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = flag {
        return Some(p);
    }
    match std::env::var("CHIMNEY_RERANKER_MODEL") {
        Ok(v) if !v.trim().is_empty() => Some(PathBuf::from(v)),
        _ => None,
    }
}
