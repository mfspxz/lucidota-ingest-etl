//! Error type for `etl-rerank`.
//!
//! Every variant carries a suggested fix (B3): the CLI prints
//! `Error: ...` followed by `Fix: ...`, so a failed rerank always
//! names the next step. The fix for a missing model names the exact
//! fetch command for the pinned artifact — the operator fetches
//! weights; this crate never does.
//!
//! No error text ever embeds a secret: model paths are the
//! operator's own paths, and scores are never printed.

use crate::model::FETCH_COMMAND;
use std::path::PathBuf;
use thiserror::Error;

/// Failures of local reranking. All fail closed: a missing model,
/// a wrong architecture, a corrupt checkpoint, or a non-finite
/// score is an error, never a silently degraded result. Retrieval
/// without `--rerank` never touches this type at all.
#[derive(Debug, Error)]
pub enum RerankError {
    #[error("reranking requested but no model configured (pass --model-path or set CHIMNEY_RERANKER_MODEL)")]
    ModelNotConfigured,

    #[error("reranker model directory does not exist: {0}")]
    ModelMissing(PathBuf),

    #[error("reranker weights file {path} is {bytes} bytes, over the {limit}-byte cap")]
    ModelTooLarge {
        path: PathBuf,
        bytes: u64,
        limit: u64,
    },

    #[error("config.json missing from the model directory {0}")]
    ConfigMissing(PathBuf),

    #[error("config.json in {dir} is not a bge-reranker-v2-m3 config: {detail}")]
    ConfigInvalid { dir: PathBuf, detail: String },

    #[error("model.safetensors missing from the model directory {0}")]
    WeightsMissing(PathBuf),

    #[error("tokenizer.json missing from the model directory {0}")]
    TokenizerMissing(PathBuf),

    #[error(
        "tokenizer.json {path} does not match the pinned tokenizer for {model_id}: sha256 {got}, expected {expected}"
    )]
    TokenizerHashMismatch {
        path: PathBuf,
        model_id: &'static str,
        expected: String,
        got: String,
    },

    #[error("failed to load tokenizer from {path}: {source}")]
    TokenizerLoad {
        path: PathBuf,
        #[source]
        source: tokenizers::Error,
    },

    #[error("failed to tokenize a query/document pair: {0}")]
    Tokenize(#[from] tokenizers::Error),

    #[error("candle error: {0}")]
    Candle(#[from] candle_core::Error),

    #[error("I/O error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("model returned logits of shape {got:?}, expected [pairs, 1]")]
    BadOutputs { got: Vec<usize> },

    #[error("model returned {got} scores for {expected} pairs")]
    ScoreCountMismatch { got: usize, expected: usize },

    #[error("model returned a non-finite score for pair {index}")]
    NonFiniteScore { index: usize },
}

impl RerankError {
    /// The suggested fix, printed after the error by the CLI (B3).
    /// Every variant names a concrete next step.
    pub fn fix(&self) -> &'static str {
        match self {
            Self::ModelNotConfigured => FETCH_COMMAND,
            Self::ModelMissing(_) => FETCH_COMMAND,
            Self::ModelTooLarge { .. } => {
                "check the path points at a real model directory; the pinned model.safetensors is 2,271,071,852 bytes"
            }
            Self::ConfigMissing(_) => {
                "fetch the full checkpoint directory (config.json ships with it); see etl-rerank/MODEL.md"
            }
            Self::ConfigInvalid { .. } => {
                "use a bge-reranker-v2-m3 checkpoint directory (architectures XLMRobertaForSequenceClassification, model_type xlm-roberta); see etl-rerank/MODEL.md"
            }
            Self::WeightsMissing(_) => FETCH_COMMAND,
            Self::TokenizerMissing { .. } => {
                "fetch tokenizer.json with the model (it ships in the same repo); see etl-rerank/MODEL.md"
            }
            Self::TokenizerHashMismatch { .. } => {
                "re-fetch tokenizer.json at the pinned revision; see etl-rerank/MODEL.md"
            }
            Self::TokenizerLoad { .. } => {
                "re-fetch tokenizer.json at the pinned revision; the file on disk does not parse"
            }
            Self::Tokenize(_) => "check the query/document text is valid UTF-8",
            Self::Candle(_) => "check the model directory is a complete, uncorrupted bge-reranker-v2-m3 checkpoint; re-fetch with the pinned revision if in doubt",
            Self::Io { .. } => "check the path exists and is readable",
            Self::BadOutputs { .. } | Self::ScoreCountMismatch { .. } => {
                "use the pinned artifact — the model returned the wrong logits shape"
            }
            Self::NonFiniteScore { .. } => {
                "re-run; if it repeats, the model files are corrupt — re-fetch the pinned revision"
            }
        }
    }
}
