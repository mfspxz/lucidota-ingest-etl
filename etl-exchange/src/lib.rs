//! etl-exchange: shape-D exchange mechanisms in Rust (WO-FB2).
//!
//! Port of the compute-exchange MECHANISMS, not the router:
//! - [`bucket`]: the canonical [`TokenBucket`] — an exact Rust port of
//!   `compute/nvidia_rpm.py` (disk-persisted JSON state, flock, refill
//!   math mirroring the Python, `round(x, 2)` views).
//! - [`providers`]: per-provider bucket constructors with ceilings +
//!   provenance (NVIDIA 39 policy; Gemini embed 45 measured; Gemini chat
//!   10 measured; Mistral 15 / Cohere 20 conservative SEEDS) and the
//!   `record_429` halving hook (never raises).
//! - [`registry`]: serde reader for `~/workspace/compute/registry.json`
//!   (flat map, sha256 seal verification, fail loud on corrupt).
//! - [`plan`]: the static ordered fallback plan (NVIDIA → Gemini →
//!   Mistral → Cohere; Cloudflare is appended LAST by WO-FB6) + the
//!   per-lane budget counter (forward fence, NOT a restatement of the
//!   global counter) + the Cloudflare neuron budget (WO-FB6-U2,
//!   daily-share fence with UTC-day rollover and 3036 halving).
//! - [`availability`]: append-only JSONL availability log + counts-only
//!   summary. NO scoring function — the scorer is future work.
//! - [`registration`]: the registration-receipt TYPES. The registration
//!   pass itself did NOT run (see the module doc); the receipt emitted
//!   here is an honest PLAN, never a performed registration.
//!
//! The exchange estate is IDLE since Oct 11 (no HTTP service, no daemon).
//! This crate revives its mechanisms in Rust; it does not hook up to a
//! live service. Canonical API decisions (one TokenBucket, corrected plan
//! models/ceilings, halving 429 hook) are recorded in
//! `~/workspace/drive-archive-embed/fb-durable/INTEGRATION-LOG.md` §3.

pub mod availability;
pub mod bucket;
pub mod plan;
pub mod providers;
pub mod registry;
pub mod registration;
pub mod rpm;

pub use availability::{
    AvailabilityEvent, AvailabilityLog, AvailabilityOutcome, AvailabilitySummary, LogError,
};
pub use bucket::{BucketError, BucketState, StateView, TokenBucket, NVIDIA_RPM_CEILING};
pub use plan::{
    BudgetCategory, BudgetError, CloudflarePlanStep, EmbedProviderId, FallbackPlan,
    LaneBudget, NeuronBudget, PlanStep, StaticFallbackPlan,
    DEFAULT_NEURON_DAILY_SHARE, NEURON_DAILY_SHARE_FLOOR,
};
pub use providers::{
    cohere_embed_bucket, gemini_chat_bucket, gemini_embed_bucket, mistral_embed_bucket,
    record_429, COHERE_SEED_RPM, GEMINI_CHAT_RPM_CEILING, GEMINI_EMBED_RPM_CEILING,
    MISTRAL_SEED_RPM,
};
pub use registry::{
    Authority, Capability, ComputeSource, EpistemicStatus, Provenance, Registry, RegistryError,
    SourceIdentity,
};
pub use registration::{EvidenceFile, RegistrationReceipt};
