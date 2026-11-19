//! etl-embed: the embed stage (integration programme phase 9).
//!
//! Composes the wired phase-9 units (WO-100–107) through
//! `organelle-core-adapter` on the `etl-host` Host, with explicit,
//! tested mapper functions and an injectable provider (see `provider`).
//!
//! Flow per chunk:
//! `provider.embed_batch → mapper (D21 vector_id) → u2 identity → u3
//! validation → u5 FTS gate → u6 vector-adapter gate → outcome`.
//! u1/u4/u8 are adapted but NOT called by the flow (fake vectors /
//! simulated retry / simulated evaluation — see `adapters`); u7 is
//! owned by etl-stage (it needs post-write index sets).
//!
//! Outage behavior: provider errors are recorded per chunk (retryable
//! failures, 422 rejections), never crashes. Tests never call the live
//! NVIDIA endpoint — the fake provider wraps u1's test double and the
//! real provider is tested against CLI stub scripts.
//!
//! No CWD requirement: no phase-9 unit touches the filesystem, so this
//! flow has no `CwdMismatch` guard (unlike etl-custody).

pub mod adapters;
pub mod flow;
pub mod mappers;
pub mod provider;
pub mod receipt;

pub use flow::{run_embed, EmbedConfig, EmbedError, EmbedOutcome, EmbedRun, FailedChunk};
pub use mappers::QuarantineRecord;
pub use provider::{
    BatchOutcome, EmbedProvider, EmbedRequest, EmbedResponse, FakeProvider,
    NvEmbedProvider, ProviderError, ProviderRejection,
};
pub use receipt::{EmbedReceipt, StageReceipt};
