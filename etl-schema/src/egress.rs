//! Per-run egress opt-in gate + per-batch egress provenance
//! (CHIMNEY 10/10 D5).
//!
//! Two halves, one module — this is the single canonical home for
//! both, so the four egress binaries (`ingest` with embedding on,
//! `nv-embed`, `fb-embed`, `cf-embed`) cannot drift apart.
//!
//! ## The gate
//!
//! Every run that sends chunk text off-box requires an explicit
//! PER-RUN opt-in: the `--allow-egress` CLI flag or the
//! `CHIMNEY_ALLOW_EGRESS=1` environment variable. Without either,
//! the run FAILS CLOSED before any network call, with a `Fix:` line
//! naming the flag ([`egress_denied_message`]).
//!
//! Per-run means per-run: there is no persistent "always allow"
//! config file, and the env var is read fresh on every run — a value
//! of anything but exactly `"1"` does not opt in (fail closed on
//! `"true"`, `"yes"`, `"0"`, empty). The env var exists so a driver
//! that spawns embed binaries as subprocesses opts the whole tree in
//! once (children inherit it); the flag exists for direct CLI runs.
//! Where the opt-in came from is recorded in receipts as
//! `"flag"` / `"env"` ([`egress_opt_in_source`]).
//!
//! Placement rule (uniform in spirit, one documented exception):
//! the gate is checked after local validation (arg parsing, key /
//! config / input reads — none of which touch the network) and
//! before the FIRST network call. In `nv-embed` / `fb-embed` /
//! `ingest` it is the first check in `run()`, so no credential is
//! even read for an unauthorized run. In `cf-embed` it sits inside
//! `run()` after model/input/output validation and before the batch
//! loop, because the pinned CLI exit-code tests require usage errors
//! (bad model, missing files) to precede it.
//!
//! ## The tuple
//!
//! Every batch sent to a provider records
//! ([`BatchProvenance`]): provider, model revision, config string,
//! content hash of the batch. This EXTENDS the loader's provenance
//! shape — it does not invent a second one: the loader records
//! per-row `model` + the boundary manifest's `{model, config, dims,
//! line ranges}` + per-file `sha256`
//! (`etl-load-embeddings/src/{provenance,manifest,config}.rs`).
//! The tuple is the same four facts at batch granularity, so a
//! batch's tuple joins to the loader's rows on (model, config) and
//! to the input file on the content hash.
//!
//! Where the tuple lands per binary (each binary's existing
//! receipts — the tuple shape is identical everywhere, only the
//! container differs):
//! - `nv-embed` / `fb-embed`: `model.json` gets an `egress_batches`
//!   array (one [`EgressBatch`] per batch sent — the key is
//!   `egress_batches`, not `batches`, because `batches` is already
//!   the batch COUNT in `model.json`) plus `egress_opt_in`.
//!   Batches are also checkpointed progressively to
//!   `<out>.batches.jsonl` (one line per completed batch, appended
//!   as batches complete — same discipline as the `.tmp` file), so
//!   a resumed run's `model.json` covers the batches its failed
//!   predecessors sent too, and a failed run still leaves its
//!   completed batches' receipts behind.
//! - `cf-embed`: `<out>.batches.jsonl` (one line per batch). It
//!   writes no manifest today, and its output lines are governed by
//!   the frozen embedding contract (adding a field there would need
//!   a contract bump + an Arrow schema mirror — D6 territory), so
//!   the batches file IS its per-batch receipt.
//! - `ingest`: `run-summary.json` gets `egress_batches` (copied from
//!   the child `nv-embed`'s `model.json` by `EmbedStage`) plus
//!   `egress_opt_in` (run-summary contract v1.1.0).
//!
//! A tuple is written when a batch COMPLETES: embedded, or
//! deterministically rejected (its texts left the box, so it
//! counts). A batch that exhausts retries and fails the run gets no
//! tuple — the run fails closed and its receipts describe the
//! batches that did complete. `model` is the provider-returned
//! revision when a response arrived, else the requested model
//! (deterministic rejection returns no model).
//!
//! Seal status (deliberate, D5 scope): NONE of these landings is a
//! sealed structure — `model.json`, `<out>.batches.jsonl`, and
//! `run-summary.json` carry no `verify()`. The tuple's integrity
//! comes from the content hash itself (recomputable from the input
//! file) and, for ingest, from the manifest seal over the chunk
//! records (each carries its `embedding_model`). Sealing the tuple
//! (a sealed `model.json`, or an egress section in the run digest)
//! is a follow-up for the coordinator, not this lane: the manifest
//! and digest contracts are D7/D2 territory and lineage emission is
//! D3's.

use serde::{Deserialize, Serialize};

/// Env var for the per-run egress opt-in. Only the exact value `"1"`
/// opts in — anything else (including `"true"`) fails closed.
pub const EGRESS_ENV_VAR: &str = "CHIMNEY_ALLOW_EGRESS";

/// The only env value that opts in.
pub const EGRESS_ENV_ALLOW: &str = "1";

/// Pure gate decision, with the env value injected so tests can
/// exercise the matrix without touching process env (which is
/// process-global and unsafe to mutate under parallel tests).
/// `flag` is the `--allow-egress` CLI flag.
pub fn egress_allowed_with_env(flag: bool, env_value: Option<&str>) -> bool {
    flag || env_value == Some(EGRESS_ENV_ALLOW)
}

/// The live gate decision: `--allow-egress`, or
/// `CHIMNEY_ALLOW_EGRESS=1` in the process environment. Read fresh
/// on every call — no caching, no persistent allow.
pub fn egress_allowed(flag: bool) -> bool {
    egress_allowed_with_env(flag, std::env::var(EGRESS_ENV_VAR).ok().as_deref())
}

/// Where the opt-in came from, for receipts: `"flag"` (the CLI flag
/// wins when both are present), `"env"` (the env var), or `None`
/// (no opt-in — the run must fail closed). Pure form, env injected.
pub fn egress_opt_in_source_with_env(flag: bool, env_value: Option<&str>) -> Option<&'static str> {
    if flag {
        Some("flag")
    } else if env_value == Some(EGRESS_ENV_ALLOW) {
        Some("env")
    } else {
        None
    }
}

/// The live opt-in source: [`egress_opt_in_source_with_env`] over the
/// real process environment.
pub fn egress_opt_in_source(flag: bool) -> Option<&'static str> {
    egress_opt_in_source_with_env(flag, std::env::var(EGRESS_ENV_VAR).ok().as_deref())
}

/// The fail-closed denial message: what would have left, where it
/// would have gone, and a `Fix:` line naming the flag. `binary` is
/// the binary refusing (`ingest`, `nv-embed`, `fb-embed`,
/// `cf-embed`); `provider` is the canonical provider name;
/// `endpoint_host` is the destination host (no scheme, no path).
///
/// The message never contains `"400"`: `cf-embed` reports it as a
/// usage error (exit 2) and the provider's stderr classifier must
/// not mistake it for a bisection-triggering 400.
pub fn egress_denied_message(binary: &str, provider: &str, endpoint_host: &str) -> String {
    format!(
        "egress not allowed: {binary} would send chunk text to {provider} ({endpoint_host}) — no per-run opt-in. \
         Fix: pass --allow-egress to allow this run to send chunk text off-box, or set CHIMNEY_ALLOW_EGRESS=1 for this run (per-run only; there is no persistent allow)"
    )
}

/// The per-batch egress provenance tuple (CHIMNEY 10/10 D5) — ONE
/// shape, used verbatim by every binary's receipts. See the module
/// docs for how it extends the loader's provenance shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchProvenance {
    /// Provider name from the canonical table (nvidia / gemini /
    /// mistral / cohere / cloudflare).
    pub provider: String,
    /// Model revision as returned by the provider (may differ from
    /// the requested model when the provider resolves an alias);
    /// the requested model when no response arrived (deterministic
    /// rejection).
    pub model: String,
    /// Config string, loader-table shape:
    /// `<model-short>/<input_type>/float32` (see [`config_for`]).
    pub config: String,
    /// sha256 hex of the batch's texts AS SENT (see
    /// [`batch_content_hash`]).
    pub content_hash: String,
}

impl BatchProvenance {
    /// Build the tuple for one batch: provider + model revision +
    /// config (via [`config_for`]) + content hash of the texts as
    /// sent (via [`batch_content_hash`]).
    pub fn for_batch(
        provider: &str,
        model: &str,
        input_type: &str,
        texts: &[impl AsRef<str>],
    ) -> Self {
        BatchProvenance {
            provider: provider.to_string(),
            model: model.to_string(),
            config: config_for(provider, model, input_type),
            content_hash: batch_content_hash(texts),
        }
    }
}

/// One batch sent to a provider: the batch's position + size + the
/// provenance tuple. The envelope (`batch_index`, `chunks`) is
/// bookkeeping; the tuple inside is the [`BatchProvenance`] — same
/// shape everywhere.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EgressBatch {
    /// Zero-based index of the batch in the run's batching (input
    /// order). Stable across resumes: the same input + batch size
    /// yields the same indices, so a resumed run's checkpoint merges
    /// with its predecessor's by index.
    pub batch_index: usize,
    /// Chunk texts in the batch (embedded + deterministically
    /// rejected — every text the batch sent).
    pub chunks: usize,
    /// The provenance tuple for this batch.
    pub provenance: BatchProvenance,
}

/// Content hash of one batch's texts AS SENT: sha256 hex over the
/// concatenation of (text bytes + a NUL separator) for each text in
/// batch order. The NUL separator makes the hash boundary-sensitive:
/// `["ab", "c"]` and `["a", "bc"]` hash differently. "As sent" means
/// after the sender's empty-text normalization (blank texts are sent
/// as one space) — the hash covers what left the box, not the raw
/// input. An empty batch hashes the empty string (a zero-text batch
/// never occurs on the send path, but the function is total).
pub fn batch_content_hash(texts: &[impl AsRef<str>]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for t in texts {
        h.update(t.as_ref().as_bytes());
        h.update(b"\x00");
    }
    format!("{:x}", h.finalize())
}

/// Config string for a (provider, model, input_type) triple — the
/// loader-table construction (`etl-load-embeddings/src/config.rs`
/// `provider_table`): `<model-short>/<input_type>/float32`, where
/// model-short is the model with a leading `<provider>/` prefix
/// stripped (NVIDIA models are `nvidia/<short>`; every other
/// provider's model string is already bare). Reproduces all ten
/// loader-table config strings exactly for the default input types
/// (passage, except cohere's search_document) — pinned by test.
/// `input_type` is the value actually sent: nv-embed's `--input-type`,
/// cohere's fixed `search_document`, `passage` as a label where the
/// provider takes no input_type (Gemini, Mistral, Cloudflare proxy).
pub fn config_for(provider: &str, model: &str, input_type: &str) -> String {
    let short = model
        .strip_prefix(&format!("{provider}/"))
        .unwrap_or(model);
    format!("{short}/{input_type}/float32")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_matrix_flag_and_env() {
        // Flag alone opts in.
        assert!(egress_allowed_with_env(true, None));
        assert!(egress_allowed_with_env(true, Some("0")));
        // Exactly "1" opts in.
        assert!(egress_allowed_with_env(false, Some("1")));
        // Everything else fails closed.
        assert!(!egress_allowed_with_env(false, None));
        assert!(!egress_allowed_with_env(false, Some("0")));
        assert!(!egress_allowed_with_env(false, Some("true")));
        assert!(!egress_allowed_with_env(false, Some("yes")));
        assert!(!egress_allowed_with_env(false, Some("")));
        assert!(!egress_allowed_with_env(false, Some(" 1")));
        assert!(!egress_allowed_with_env(false, Some("1 ")));
    }

    #[test]
    fn opt_in_source_flag_wins_over_env() {
        assert_eq!(
            egress_opt_in_source_with_env(true, Some("1")),
            Some("flag")
        );
        assert_eq!(
            egress_opt_in_source_with_env(false, Some("1")),
            Some("env")
        );
        assert_eq!(egress_opt_in_source_with_env(false, None), None);
        assert_eq!(
            egress_opt_in_source_with_env(false, Some("true")),
            None
        );
        assert_eq!(egress_opt_in_source_with_env(true, None), Some("flag"));
    }

    #[test]
    fn denied_message_names_flag_env_and_destination() {
        let m = egress_denied_message("nv-embed", "nvidia", "integrate.api.nvidia.com");
        assert!(m.contains("egress not allowed"), "{m}");
        assert!(m.contains("nv-embed"), "{m}");
        assert!(m.contains("nvidia"), "{m}");
        assert!(m.contains("integrate.api.nvidia.com"), "{m}");
        assert!(m.contains("Fix: "), "{m}");
        assert!(m.contains("--allow-egress"), "{m}");
        assert!(m.contains("CHIMNEY_ALLOW_EGRESS=1"), "{m}");
        assert!(m.contains("per-run only"), "{m}");
        // cf-embed reports this as a usage error: the provider's
        // stderr classifier must not see a bisection-triggering 400.
        assert!(!m.contains("400"), "{m}");
    }

    #[test]
    fn config_for_reproduces_the_loader_table() {
        // The ten canonical rows (etl-load-embeddings/src/config.rs
        // `provider_table`), pinned literally: the tuple's config
        // must be the string the loader resolves for the model.
        let rows = [
            ("gemini", "gemini-embedding-001", "passage", "gemini-embedding-001/passage/float32"),
            ("mistral", "mistral-embed", "passage", "mistral-embed/passage/float32"),
            ("cohere", "embed-english-v3.0", "search_document", "embed-english-v3.0/search_document/float32"),
            ("nvidia", "nvidia/nemotron-3.5-embed-1b", "passage", "nemotron-3.5-embed-1b/passage/float32"),
            ("nvidia", "nvidia/nemotron-3-embed-1b", "passage", "nemotron-3-embed-1b/passage/float32"),
            ("cloudflare", "@cf/baai/bge-m3", "passage", "@cf/baai/bge-m3/passage/float32"),
            ("cloudflare", "@cf/baai/bge-base-en-v1.5", "passage", "@cf/baai/bge-base-en-v1.5/passage/float32"),
            ("cloudflare", "@cf/baai/bge-small-en-v1.5", "passage", "@cf/baai/bge-small-en-v1.5/passage/float32"),
            ("cloudflare", "@cf/baai/bge-large-en-v1.5", "passage", "@cf/baai/bge-large-en-v1.5/passage/float32"),
            ("cloudflare", "@cf/qwen/qwen3-embedding-0.6b", "passage", "@cf/qwen/qwen3-embedding-0.6b/passage/float32"),
        ];
        for (provider, model, input_type, expected) in rows {
            assert_eq!(
                config_for(provider, model, input_type),
                expected,
                "config for {provider}/{model}"
            );
        }
        // nv-embed's --input-type flows through (a query run is not a
        // passage run).
        assert_eq!(
            config_for("nvidia", "nvidia/nemotron-3.5-embed-1b", "query"),
            "nemotron-3.5-embed-1b/query/float32"
        );
        // A bare model (no provider prefix) passes through unchanged.
        assert_eq!(
            config_for("nvidia", "nemotron-3.5-embed-1b", "passage"),
            "nemotron-3.5-embed-1b/passage/float32"
        );
    }

    #[test]
    fn content_hash_is_deterministic_order_and_boundary_sensitive() {
        let a = batch_content_hash(&["hello", "world"]);
        assert_eq!(a, batch_content_hash(&["hello", "world"]));
        assert_eq!(a.len(), 64, "sha256 hex: {a}");
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()), "{a}");
        // Order matters.
        assert_ne!(a, batch_content_hash(&["world", "hello"]));
        // Boundaries matter (the NUL separator): without it ["ab","c"]
        // and ["a","bc"] would collide.
        assert_ne!(
            batch_content_hash(&["ab", "c"]),
            batch_content_hash(&["a", "bc"])
        );
        // Content matters.
        assert_ne!(a, batch_content_hash(&["hello", "world!"]));
        // Empty batch: sha256 of the empty string.
        assert_eq!(
            batch_content_hash(&[] as &[&str]),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn tuple_shape_serializes_exactly_four_fields() {
        let p = BatchProvenance::for_batch(
            "nvidia",
            "nvidia/nemotron-3.5-embed-1b",
            "passage",
            &["hello".to_string(), "world".to_string()],
        );
        let v = serde_json::to_value(&p).unwrap();
        let obj = v.as_object().unwrap();
        assert_eq!(obj.len(), 4, "the tuple is exactly four fields: {v}");
        assert_eq!(v["provider"], "nvidia");
        assert_eq!(v["model"], "nvidia/nemotron-3.5-embed-1b");
        assert_eq!(v["config"], "nemotron-3.5-embed-1b/passage/float32");
        assert_eq!(v["content_hash"], batch_content_hash(&["hello", "world"]));
        // Round-trip.
        let back: BatchProvenance = serde_json::from_value(v).unwrap();
        assert_eq!(back, p);
    }

    #[test]
    fn egress_batch_envelope_round_trips() {
        let b = EgressBatch {
            batch_index: 7,
            chunks: 24,
            provenance: BatchProvenance::for_batch(
                "cloudflare",
                "@cf/baai/bge-m3",
                "passage",
                &["x".to_string()],
            ),
        };
        let s = serde_json::to_string(&b).unwrap();
        let back: EgressBatch = serde_json::from_str(&s).unwrap();
        assert_eq!(back, b);
        let v: serde_json::Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["batch_index"], 7);
        assert_eq!(v["chunks"], 24);
        assert_eq!(v["provenance"]["provider"], "cloudflare");
    }
}
