//! `etl-rerank` — local cross-encoder reranking for CHIMNEY
//! retrieval (CHIMNEY 10/10 Wave E, E4).
//!
//! The Kapa bench (R5 §6) says the reranker is the highest-ROI
//! retrieval stage: plain hybrid scored 0.41 (last of seven
//! retrievers); hybrid + rerank scored 0.50. Hybrid's job is to
//! make sure the reranker sees the right candidates; this crate
//! is the reranker.
//!
//! # What runs here
//!
//! bge-reranker-v2-m3 (BAAI, Apache-2.0, 568M params,
//! XLM-RoBERTa-large cross-encoder) as its pinned safetensors
//! checkpoint, scored locally on CPU with candle — no provider,
//! no egress. One batch run re-scores the fused top-N candidates
//! from `etl-retrieve`'s RRF fusion; the output carries the
//! rerank scores and the model id.
//!
//! # The model is the operator's, never the crate's
//!
//! This crate NEVER downloads weights: no model at build time,
//! no download at runtime, no network calls anywhere in the
//! crate (pinned by `tests/no_network.rs`, C6 pattern). The
//! model path comes from `--model-path` or `CHIMNEY_RERANKER_MODEL`
//! and must already be on disk. `--rerank` with no model fails
//! closed with a fix line naming the exact fetch command.
//!
//! The artifact is pinned by revision + sha256 in [`model`] and
//! documented in full in `MODEL.md`. A model directory whose
//! weights match the pin is the pinned checkpoint; any other
//! directory is accepted with its computed sha256 recorded as
//! provenance, so a substituted checkpoint is visible in every
//! output. The tokenizer hash is enforced only when the weights
//! match the pin (all-or-nothing: claiming the pinned checkpoint
//! means all of it, tokenizer included).
//!
//! # Engine: candle, because ort does not build here
//!
//! ort was preferred. It is NOT used: every resolvable ort-sys
//! downloads its ONNX Runtime shared library from pyke.io at
//! build time, and that host returns HTTP 403 (Cloudflare) for
//! this VM's egress IP — proven with the ort-sys build script
//! itself, curl, and a post-approval retry (see `MODEL.md`).
//! The task's candle fallback ("ONLY if ort does not build
//! here") applies. Candle is pure Rust + crates.io: no dylib
//! download, no build-time network beyond the registry.
//!
//! # Layout
//!
//! - [`error`]: `RerankError`, every variant with a B3 fix line.
//! - [`model`]: the pin, hash verification, file layout.
//! - [`reranker`]: `Reranker` — tokenizer + candle model, one
//!   batch run per candidate set.
//! - [`fixture`]: TEST-ONLY synthetic safetensors checkpoint +
//!   config + tokenizer so the default suite is green with no
//!   model present. Production code never calls it (pinned by
//!   grep test).
//! - [`top`]: `--rerank-top` clamp (factory job
//!   `chimney-e4-rerank`, unit u1).
//! - [`sort`]: reranked-hit sort order (factory job
//!   `chimney-e4-rerank`, unit u2).
//! - [`bound`]: candidate-set bounding (factory job
//!   `chimney-e4-rerank`, unit u3).

pub mod bound;
pub mod error;
pub mod fixture;
pub mod model;
pub mod reranker;
pub mod sort;
pub mod top;

pub use bound::{capped_result_len, effective_top_n};
pub use error::RerankError;
pub use model::{
    BAAI_PIN, CONFIG_FILE, FETCH_COMMAND, MAX_MODEL_BYTES, MODEL_ID, MODEL_REPO, MODEL_REVISION,
    MODEL_REVISION_SHORT, TOKENIZER_FILE, TOKENIZER_SHA256, TOKENIZER_SIZE, WEIGHTS_FILE,
    WEIGHTS_SHA256, WEIGHTS_SIZE,
};
pub use reranker::{
    clamp_max_len, resolve_model_path, Reranker, ScoreBatch, DEFAULT_MAX_LEN, MAX_LEN_CAP,
    MIN_MAX_LEN,
};
pub use sort::{sort_reranked, RerankedHit};
pub use top::{clamp_rerank_top, DEFAULT_RERANK_TOP, MAX_RERANK_TOP, MIN_RERANK_TOP};
