//! etl-embed: the embed stage (integration programme phase 9).
//!
//! Composes the wired phase-9 units (WO-100–107) through
//! `organelle-core-adapter` on the ETL host, with explicit,
//! tested mapper functions and an injectable provider (see `provider`).
//!
//! Flow per chunk:
//! `provider.embed_batch → mapper (D21 vector_id) → u2 identity → u3
//! validation → u5 FTS gate → local shape check → outcome`.
//! u1 is adapted but NOT called by the flow (fake vectors — see
//! `adapters`); u4/u6/u8 were REMOVED from the production surface
//! (C3, 2026-11-19: simulated retry / simulated sqlite-vec check /
//! simulated eval — deleted, not documented); u7 is owned by
//! etl-stage (it needs post-write index sets).
//!
//! Outage behavior: provider errors are recorded per chunk (retryable
//! failures, 422 rejections), never crashes. Tests never call the live
//! NVIDIA endpoint — the fake provider wraps u1's test double and the
//! real provider is tested against CLI stub scripts.
//!
//! No CWD requirement: no phase-9 unit touches the filesystem, so this
//! flow has no `CwdMismatch` guard (unlike etl-custody).

pub mod adapters;
pub mod cf_provider;
pub mod fb_provider;
pub mod flow;
pub mod mappers;
pub mod provider;
pub mod receipt;

pub use cf_provider::{
    estimate_tokens, route_cf_chunk, select_model_for_chunk, CfDifferentialProof,
    CfEmbedModel, CfProofReceipt, CfProxyProvider, CfProxyProviderOrganelle,
    CfProxyProviderPair, CfRoute, CloudflareModelTable, CF_QWEN3_GATE, CF_TOKEN_GATE,
};

pub use fb_provider::{
    classify_subprocess_failure, FallbackProviderConfig, FallbackProviderKind,
    FbEmbedProvider, FbEmbedProviderOrganelle, RunScopedCheckpointState, SkipEntry,
};
pub use flow::{
    run_embed, validate_embed_request, BoundaryViolation, EmbedConfig, EmbedError,
    EmbedOutcome, EmbedRun, FailedChunk,
};
pub use mappers::QuarantineRecord;
pub use provider::{
    BatchOutcome, EmbedProvider, EmbedRequest, EmbedResponse, FakeProvider,
    NvEmbedProvider, ProviderError, ProviderRejection, RoutedAwayChunk,
};
pub use receipt::{EmbedReceipt, ProviderProvenance, StageReceipt};
