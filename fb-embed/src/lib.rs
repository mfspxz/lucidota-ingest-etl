//! Fallback batch-embed client: Gemini / Mistral / Cohere.
//!
//! Built 2026-11-18 under Zack's never-fail order: the NVIDIA
//! nemotron-3.5-embed-1b endpoint died (outage #2, 2h+) and no task
//! is allowed to stall on one provider. Three alternates probed alive
//! the same hour: gemini-embedding-001 (3072d), mistral-embed
//! (1024d), cohere embed-english-v3.0 (1024d). NVIDIA's older embed
//! models are all EOL (410).
//!
//! Same `.tmp` resume / output / model.json / rejects formats as
//! `nv-embed`, plus a `--skip` file: chunk_ids already embedded by
//! another provider (e.g. the NVIDIA `.tmp`) are never resubmitted.
//! Output lines carry the fallback model identity, so the loader
//! records mixed-model vectors honestly (G0.2 boundary).
//!
//! CLI: `fb-embed <provider> <in.jsonl> <out.jsonl> <model.json>
//! [--skip <done.jsonl>] [--batch N] [--allow-egress]`
//! provider: gemini | mistral | cohere. Batch defaults to 8.
//! Workers: `FB_EMBED_WORKERS` (default 1).
//!
//! Egress gate (CHIMNEY 10/10 D5): this binary sends chunk text
//! off-box, so every run requires an explicit per-run opt-in —
//! `--allow-egress`, or `CHIMNEY_ALLOW_EGRESS=1` in the environment.
//! Without either, the run fails closed before any network call
//! (before the provider key is even read), with a `Fix:` line naming
//! the flag. There is no persistent allow.
//!
//! Per-batch receipts (D5): every batch sent records its provenance
//! tuple — (provider, model revision, config, content hash) — in
//! `model.json` (`egress_batches` array, plus `egress_opt_in`),
//! checkpointed progressively to `<out>.batches.jsonl` (one line per
//! completed batch, same discipline as the `.tmp` file) so a resumed
//! run's `model.json` covers its failed predecessors' batches too.
//! The tuple shape is the canonical
//! [`etl_schema::egress::BatchProvenance`] (the loader's provenance
//! shape at batch granularity). Chunks skipped via `--skip` were
//! never sent by this run, so they get no tuple here.
//!
//! Auth: the provider key is read once at startup from
//! `~/workspace/keys/{GEMINI_KEY,MISTRAL_KEY,COHERE_KEY}` (mode 600,
//! same user). The key never appears in logs, URLs, or output files.
//!
//! Retry policy is provider-aware: Gemini 429 retries with backoff
//! (standard rate limit); Mistral and Cohere 429 are FATAL (plan /
//! trial cap — never retry into them, per their skills). HTTP 400 is
//! deterministic per input on all three providers: the batch is
//! bisected recursively, offending singles are recorded to
//! `<out>.rejected.jsonl` and never resubmitted.
//!
//! Fail-closed: any batch that exhausts retries exits nonzero with NO
//! output file (the `.tmp` checkpoint keeps completed batches for the
//! next resume).
//!
//! This library is the single implementation behind both the
//! `fb-embed` shim binary and the `chimney fb-embed` subcommand:
//! same [`Args`], same [`run_cli`], so the two invocations cannot
//! drift apart.

pub mod dedup;

use clap::Parser;
use etl_bounded_io::{
    capped_lines, limit_from_env, read_file_to_string_capped, read_to_end_capped,
    BoundedReadError, DEFAULT_MAX_LINE_BYTES, DEFAULT_MAX_PROVIDER_BYTES,
};
use etl_schema::{BatchProvenance, EgressBatch};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{BufReader, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;
use thiserror::Error;

const PACE_SECONDS: u64 = 1;
const MAX_ATTEMPTS: u32 = 6;
const HTTP_TIMEOUT_SECS: u64 = 300;

#[derive(Debug, Error)]
enum EmbedError {
    #[error("HTTP {code} after {attempts} attempts: {body}")]
    HttpAfterRetries {
        code: u16,
        attempts: u32,
        body: String,
    },
    #[error("failed after {attempts} attempts: {detail}")]
    TransportAfterRetries { attempts: u32, detail: String },
    #[error("HTTP {0} deterministic rejection: {1}")]
    ContentRejected(u16, String),
    #[error("auth: {0}")]
    Auth(String),
    #[error("bad response: {0}")]
    BadResponse(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    /// A provider response (or a provider output file) exceeded the
    /// bounded-read cap (C2). Fails the run cleanly — never retried
    /// (the same provider returns the same oversized output).
    #[error("bounded read: {0}")]
    BoundedRead(#[from] BoundedReadError),
    /// The per-run egress gate (D5): no `--allow-egress` and no
    /// `CHIMNEY_ALLOW_EGRESS=1` — the run fails before any network
    /// call. The message is the full denial text from
    /// `etl_schema::egress::egress_denied_message` (what would have
    /// left, where it would have gone, and a `Fix:` line naming the
    /// flag); the Display is the message, verbatim.
    #[error("{0}")]
    EgressDenied(String),
}

/// Max bytes for any single provider read (HTTP response, file, line).
/// Default 64 MiB; override with `FB_EMBED_MAX_RESPONSE_BYTES`.
fn max_response_bytes() -> u64 {
    limit_from_env(
        "FB_EMBED_MAX_RESPONSE_BYTES",
        DEFAULT_MAX_PROVIDER_BYTES,
    )
}

/// Read an error response body, capped. A body that fails mid-read
/// degrades to an empty body (the status code is the signal; the body
/// is only diagnostic) — but an oversized body fails the call: the
/// provider is malfunctioning and a retry would fetch the same body.
fn error_body_text(resp: reqwest::blocking::Response) -> Result<String, EmbedError> {
    match read_to_end_capped(resp, max_response_bytes(), "provider error response") {
        Ok(bytes) => Ok(String::from_utf8_lossy(&bytes)
            .chars()
            .take(400)
            .collect()),
        Err(e) if e.is_too_large() => Err(e.into()),
        Err(_) => Ok(String::new()),
    }
}

impl EmbedError {
    // Scrubbing constructors (CHIMNEY 10/10 C1): every variant that can
    // carry provider-supplied text is built ONLY through these, and each
    // one scrubs its payload with etl-scrub before storing it — so a
    // secret echoed back in a provider error body can never reach a
    // log line, a rejects file, or stderr. Scrubbing is default, not
    // opt-in: there is no unscrubbed construction path for these
    // variants anywhere in this binary. (Io/Json carry only our own
    // file/parse errors, never provider bodies.)
    fn http_after_retries(code: u16, attempts: u32, body: String) -> Self {
        EmbedError::HttpAfterRetries {
            code,
            attempts,
            body: etl_scrub::scrub(&body).into_owned(),
        }
    }

    fn content_rejected(code: u16, body: String) -> Self {
        EmbedError::ContentRejected(code, etl_scrub::scrub(&body).into_owned())
    }

    fn transport_after_retries(attempts: u32, detail: String) -> Self {
        EmbedError::TransportAfterRetries {
            attempts,
            detail: etl_scrub::scrub(&detail).into_owned(),
        }
    }

    fn auth(msg: String) -> Self {
        EmbedError::Auth(etl_scrub::scrub(&msg).into_owned())
    }

    fn bad_response(msg: String) -> Self {
        EmbedError::BadResponse(etl_scrub::scrub(&msg).into_owned())
    }
}

#[derive(Debug, Clone, Deserialize)]
struct Item {
    chunk_id: String,
    text: String,
}

#[derive(Debug, Serialize)]
struct Reject {
    chunk_id: String,
    reason: String,
    model: String,
}

// ---------------------------------------------------------------------------
// Providers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProviderKind {
    Gemini,
    Mistral,
    Cohere,
}

impl ProviderKind {
    /// Canonical provider name (the loader-table key).
    fn name(self) -> &'static str {
        match self {
            ProviderKind::Gemini => "gemini",
            ProviderKind::Mistral => "mistral",
            ProviderKind::Cohere => "cohere",
        }
    }

    /// input_type for the provenance tuple's config string (D5):
    /// cohere sends `search_document` (the loader table encodes it);
    /// Gemini and Mistral take no input_type, so `passage` is the
    /// label the loader table uses for them.
    fn input_type(self) -> &'static str {
        match self {
            ProviderKind::Cohere => "search_document",
            _ => "passage",
        }
    }

    /// Destination host for the gate denial message. Pinned to the
    /// URLs in [`Provider::new`] — if a provider moves its endpoint,
    /// this moves with it (same rule as `chimney plan`'s table).
    fn endpoint_host(self) -> &'static str {
        match self {
            ProviderKind::Gemini => "generativelanguage.googleapis.com",
            ProviderKind::Mistral => "api.mistral.ai",
            ProviderKind::Cohere => "api.cohere.com",
        }
    }
}

struct Provider {
    kind: ProviderKind,
    model: &'static str,
    url: &'static str,
    key: String,
}

impl Provider {
    fn new(kind: ProviderKind) -> Result<Provider, EmbedError> {
        let (model, url, key_file) = match kind {
            ProviderKind::Gemini => (
                "gemini-embedding-001",
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents",
                "GEMINI_KEY",
            ),
            ProviderKind::Mistral => (
                "mistral-embed",
                "https://api.mistral.ai/v1/embeddings",
                "MISTRAL_KEY",
            ),
            ProviderKind::Cohere => (
                "embed-english-v3.0",
                "https://api.cohere.com/v2/embed",
                "COHERE_KEY",
            ),
        };
        let home = env::var("HOME").map_err(|_| EmbedError::auth("HOME unset".into()))?;
        let key_path = format!("{home}/workspace/keys/{key_file}");
        // Bounded (C2): a key file is small; an oversized one is a
        // misconfiguration, not a key.
        let key = read_file_to_string_capped(Path::new(&key_path), max_response_bytes())
            .map_err(|e| EmbedError::auth(format!("cannot read {key_file}: {e}")))?
            .trim()
            .to_string();
        if key.is_empty() {
            return Err(EmbedError::auth(format!("{key_file} is empty")));
        }
        Ok(Provider {
            kind,
            model,
            url,
            key,
        })
    }

    /// 429 retries with backoff only where the provider treats it as a
    /// transient rate limit. Mistral/Cohere 429 = plan cap: fatal.
    fn retry_429(&self) -> bool {
        self.kind == ProviderKind::Gemini
    }

    /// Build the request (URL is fixed per provider; the key goes in a
    /// header, never in the URL).
    fn request(&self, client: &Client, texts: &[String]) -> reqwest::blocking::RequestBuilder {
        let mut req = client
            .post(self.url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json")
            .timeout(Duration::from_secs(HTTP_TIMEOUT_SECS));
        let payload: Value = match self.kind {
            ProviderKind::Gemini => {
                req = req.header("x-goog-api-key", &self.key);
                json!({
                    "requests": texts.iter().map(|t| json!({
                        "model": format!("models/{}", self.model),
                        "content": { "parts": [{ "text": t }] },
                    })).collect::<Vec<_>>(),
                })
            }
            ProviderKind::Mistral => {
                req = req.header("Authorization", format!("Bearer {}", self.key));
                json!({ "model": self.model, "input": texts })
            }
            ProviderKind::Cohere => {
                req = req.header("Authorization", format!("Bearer {}", self.key));
                json!({
                    "model": self.model,
                    "texts": texts,
                    "input_type": "search_document",
                    "embedding_types": ["float"],
                })
            }
        };
        req.json(&payload)
    }

    /// Extract the embedding arrays in input order.
    fn parse_embeddings(&self, resp: &Value, n: usize) -> Result<Vec<Value>, EmbedError> {
        let vecs: Vec<Value> = match self.kind {
            ProviderKind::Gemini => resp
                .get("embeddings")
                .and_then(|e| e.as_array())
                .cloned()
                .unwrap_or_default()
                .iter()
                .map(|e| e.get("values").cloned().unwrap_or(Value::Null))
                .collect(),
            ProviderKind::Mistral => {
                let mut data: Vec<&Value> = resp
                    .get("data")
                    .and_then(|d| d.as_array())
                    .map(|a| a.iter().collect())
                    .unwrap_or_default();
                data.sort_by_key(|d| d.get("index").and_then(|i| i.as_u64()).unwrap_or(0));
                data.iter()
                    .map(|d| d.get("embedding").cloned().unwrap_or(Value::Null))
                    .collect()
            }
            ProviderKind::Cohere => resp
                .get("embeddings")
                .and_then(|e| e.get("float"))
                .and_then(|f| f.as_array())
                .cloned()
                .unwrap_or_default(),
        };
        if vecs.len() != n {
            return Err(EmbedError::bad_response(format!(
                "batch returned {} embeddings for {} inputs",
                vecs.len(),
                n
            )));
        }
        for (i, v) in vecs.iter().enumerate() {
            if !v.is_array() || v.as_array().map(|a| a.is_empty()).unwrap_or(true) {
                return Err(EmbedError::bad_response(format!(
                    "embedding {i} missing or empty"
                )));
            }
        }
        Ok(vecs)
    }
}

// ---------------------------------------------------------------------------
// HTTP with retries (provider-aware)
// ---------------------------------------------------------------------------

/// POST with exponential backoff. Returns (parsed JSON, failed attempts).
/// HTTP 400 raises ContentRejected immediately (never retried, never
/// counted) — deterministic per input on all three providers.
fn call_with_retries(
    provider: &Provider,
    client: &Client,
    texts: &[String],
) -> Result<(Value, u32), EmbedError> {
    let mut failed_attempts = 0u32;
    for attempt in 1..=MAX_ATTEMPTS {
        let req = provider.request(client, texts);
        match req.send() {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    // Bounded (C2): read the body capped, then parse —
                    // resp.json() would buffer an unbounded body.
                    let bytes =
                        read_to_end_capped(resp, max_response_bytes(), "provider response")?;
                    let body: Value = serde_json::from_slice(&bytes).map_err(|e| {
                        EmbedError::bad_response(format!("provider response was not valid JSON: {e}"))
                    })?;
                    return Ok((body, failed_attempts));
                }
                let code = status.as_u16();
                let body_text = error_body_text(resp)?;
                eprintln!("[fb_embed:{}] attempt {attempt}: HTTP {code}", provider.model);
                failed_attempts += 1;
                if code == 400 {
                    return Err(EmbedError::content_rejected(code, body_text));
                }
                if code == 429 && !provider.retry_429() {
                    return Err(EmbedError::http_after_retries(
                        code,
                        attempt,
                        format!("rate/plan limit (no retry for {}): {body_text}", provider.model),
                    ));
                }
                if matches!(code, 401 | 429 | 500 | 502 | 503 | 504) && attempt < MAX_ATTEMPTS {
                    thread::sleep(Duration::from_secs((1 << attempt).min(60)));
                    continue;
                }
                return Err(EmbedError::http_after_retries(code, attempt, body_text));
            }
            Err(e) => {
                eprintln!("[fb_embed:{}] attempt {attempt}: {}", provider.model, etl_scrub::scrub(&e.to_string()));
                failed_attempts += 1;
                if attempt < MAX_ATTEMPTS {
                    thread::sleep(Duration::from_secs((1 << attempt).min(60)));
                    continue;
                }
                return Err(EmbedError::transport_after_retries(attempt, e.to_string()));
            }
        }
    }
    // Every iteration returns or continues, so this is reached only if
    // the loop is ever restructured without a terminal arm — a typed
    // error (C9), never a panic.
    Err(EmbedError::transport_after_retries(
        MAX_ATTEMPTS,
        "retry loop exhausted without a terminal result".to_string(),
    ))
}

// ---------------------------------------------------------------------------
// Batch embedding with 400 bisection
// ---------------------------------------------------------------------------

/// The texts of a batch AS SENT to the provider: blank texts are sent
/// as one space (the providers reject empty strings). Shared by the
/// send path and the provenance hash, so the hash covers exactly what
/// left the box.
fn sent_texts(batch: &[Item]) -> Vec<String> {
    batch
        .iter()
        .map(|b| {
            if b.text.trim().is_empty() {
                " ".to_string()
            } else {
                b.text.clone()
            }
        })
        .collect()
}

struct Embedder {
    client: Client,
    provider: Provider,
    pace: Duration,
}

impl Embedder {
    /// Embed one batch. On a deterministic HTTP 400, bisect recursively
    /// until the offending text(s) are isolated; singles that 400 are
    /// rejected (recorded, not embedded) and the rest still embeds.
    /// Returns (output lines, rejects, failed attempts, provenance).
    ///
    /// The provenance tuple (D5) describes the batch AS QUEUED — its
    /// content hash covers the full batch's texts as sent, even when
    /// bisection re-sent them as smaller sub-batches. The model is
    /// the provider's fixed model: unlike NVIDIA, the fallback
    /// providers do not resolve aliases in their responses, so the
    /// requested model IS the returned model.
    fn embed_texts(
        &self,
        batch: &[Item],
    ) -> Result<(Vec<String>, Vec<Reject>, u32, BatchProvenance), EmbedError> {
        let texts = sent_texts(batch);
        let (lines, rejects, retries) = self.embed_inner(batch)?;
        let provenance = BatchProvenance::for_batch(
            self.provider.kind.name(),
            self.provider.model,
            self.provider.kind.input_type(),
            &texts,
        );
        Ok((lines, rejects, retries, provenance))
    }

    /// The recursive worker: one provider call per (sub-)batch, with
    /// 400 bisection.
    fn embed_inner(
        &self,
        batch: &[Item],
    ) -> Result<(Vec<String>, Vec<Reject>, u32), EmbedError> {
        let texts = sent_texts(batch);
        match call_with_retries(&self.provider, &self.client, &texts) {
            Ok((r, trail)) => self.lines_for(batch, &r, trail),
            Err(EmbedError::ContentRejected(code, e)) => {
                if batch.len() == 1 {
                    return Ok((
                        vec![],
                        vec![Reject {
                            chunk_id: batch[0].chunk_id.clone(),
                            reason: format!(
                                "HTTP {code} rejected by {}: {e}",
                                self.provider.model
                            ),
                            model: self.provider.model.to_string(),
                        }],
                        0,
                    ));
                }
                let mid = batch.len() / 2;
                let (l1, r1, t1) = self.embed_inner(&batch[..mid])?;
                let (l2, r2, t2) = self.embed_inner(&batch[mid..])?;
                let mut lines = l1;
                lines.extend(l2);
                let mut rejects = r1;
                rejects.extend(r2);
                Ok((lines, rejects, t1 + t2))
            }
            Err(e) => Err(e),
        }
    }

    fn lines_for(
        &self,
        batch: &[Item],
        resp: &Value,
        retries: u32,
    ) -> Result<(Vec<String>, Vec<Reject>, u32), EmbedError> {
        let vecs = self.provider.parse_embeddings(resp, batch.len())?;
        let mut lines = Vec::with_capacity(batch.len());
        for (b, v) in batch.iter().zip(vecs) {
            lines.push(
                json!({
                    "chunk_id": b.chunk_id,
                    "embedding": v,
                    "model": self.provider.model,
                    "model_version": self.provider.model,
                })
                .to_string(),
            );
        }
        thread::sleep(self.pace);
        Ok((lines, vec![], retries))
    }
}

// ---------------------------------------------------------------------------
// Main: resume, skip, thread pool, checkpointing, model.json
// ---------------------------------------------------------------------------

struct BatchResult {
    /// Zero-based index of the batch in the run's batching (input
    /// order) — the envelope index for the provenance receipt.
    batch_index: usize,
    lines: Vec<String>,
    rejects: Vec<Reject>,
    retries: u32,
    /// The batch's provenance tuple (D5).
    provenance: BatchProvenance,
}

/// Read the batches checkpoint back: one [`EgressBatch`] per line,
/// deduped by batch_index (a re-sent batch overwrites — the later
/// line wins), sorted by index. A corrupt line fails the run closed:
/// the receipt is tampered with or the disk is failing, and silently
/// dropping a batch's tuple would lie about what the run sent. The
/// caller reads this BEFORE the `.tmp` rename, so the checkpoint
/// stays resumable — the operator deletes the corrupt line (or the
/// file; already-embedded batches are not re-sent, their tuples are
/// lost) and re-runs. (Same shape as nv-embed's — the two binaries
/// duplicate their resume/checkpoint helpers by design.)
fn read_egress_batches(path: &Path) -> Result<Vec<EgressBatch>, EmbedError> {
    let mut by_index: BTreeMap<usize, EgressBatch> = BTreeMap::new();
    let f = fs::File::open(path)?;
    for line in capped_lines(BufReader::new(f), DEFAULT_MAX_LINE_BYTES, &path.display().to_string())
    {
        let line = line?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let entry: EgressBatch = serde_json::from_str(line).map_err(|e| {
            EmbedError::Io(std::io::Error::other(format!(
                "corrupt batches receipt {} line {line:?}: {e} Fix: delete the corrupt line (or the file — already-embedded batches are not re-sent, their tuples are lost) and re-run",
                path.display()
            )))
        })?;
        by_index.insert(entry.batch_index, entry);
    }
    Ok(by_index.into_values().collect())
}

/// Chunk ids already embedded in a `.tmp` / `.rejected.jsonl` /
/// `--skip` file. Streams line-by-line with a per-line cap (C2):
/// these files hold provider output and grow with the run, so a
/// whole-file read is unbounded. A missing file means nothing done
/// yet; an oversized line fails loudly — silently returning "nothing
/// done" would resubmit every chunk and append duplicates.
fn load_done_ids(path: &Path) -> Result<HashSet<String>, EmbedError> {
    let mut ids = HashSet::new();
    let Ok(f) = fs::File::open(path) else {
        return Ok(ids);
    };
    for line in capped_lines(
        BufReader::new(f),
        DEFAULT_MAX_LINE_BYTES,
        &path.display().to_string(),
    ) {
        let line = line?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(line) {
            if let Some(id) = v.get("chunk_id").and_then(|c| c.as_str()) {
                ids.insert(id.to_string());
            }
        }
    }
    Ok(ids)
}

/// Fallback batch-embed client: Gemini / Mistral / Cohere. Same
/// `.tmp` resume / output / model.json / rejects formats as
/// `nv-embed`, plus a `--skip` file.
#[derive(Debug, Parser)]
#[command(
    name = "fb-embed",
    version,
    about,
    after_help = "Example:\n  fb-embed mistral in.jsonl out.jsonl model.json --batch 8\n\nWorkers: FB_EMBED_WORKERS (default 1)."
)]
pub struct Args {
    /// Fallback provider: gemini | mistral | cohere.
    pub provider: String,
    /// Input JSONL: one {"chunk_id","text"} line per chunk.
    pub in_path: String,
    /// Output JSONL: one {"chunk_id","embedding","model"} line per chunk.
    pub out_path: String,
    /// model.json to write (model, dims, counts).
    pub model_path: String,
    /// Chunk_ids in this file are never resubmitted (already embedded
    /// by another provider).
    #[arg(long)]
    pub skip: Option<String>,
    /// Chunks per embedding request.
    #[arg(long, default_value_t = 8)]
    pub batch: usize,
    /// Seconds to sleep between batches.
    #[arg(long, default_value_t = PACE_SECONDS)]
    pub pace: u64,
    /// Per-run opt-in to send chunk text off-box (CHIMNEY 10/10 D5).
    /// Without it (and without CHIMNEY_ALLOW_EGRESS=1) the run fails
    /// closed before any network call. There is no persistent allow.
    #[arg(long)]
    pub allow_egress: bool,
}

/// CLI entry point shared by the `fb-embed` shim and `chimney fb-embed`.
pub fn run_cli(args: Args) -> ExitCode {
    let kind = match args.provider.as_str() {
        "gemini" => ProviderKind::Gemini,
        "mistral" => ProviderKind::Mistral,
        "cohere" => ProviderKind::Cohere,
        other => {
            eprintln!("unknown provider: {other} (gemini|mistral|cohere)");
            return ExitCode::from(2);
        }
    };
    match run(&args, kind) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[fb_embed] FATAL: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Pop one batch off the shared worker queue. A poisoned lock (a
/// worker panicked while holding it) is a typed `Io` error (C9), never
/// a panic: the caller reports it like any other fatal batch error and
/// the run fails closed with the `.tmp` checkpoint intact.
fn take_job<T>(queue: &Mutex<VecDeque<T>>) -> Result<Option<T>, EmbedError> {
    match queue.lock() {
        Ok(mut q) => Ok(q.pop_front()),
        Err(_) => Err(EmbedError::Io(std::io::Error::other(
            "batch queue lock poisoned: a worker failed while holding it; re-run to resume from the .tmp checkpoint",
        ))),
    }
}

fn run(args: &Args, kind: ProviderKind) -> Result<(), EmbedError> {
    // The egress gate (D5) is the FIRST check: no opt-in, no run —
    // before the provider key is even read, before any network call,
    // before any file is touched. A run that fails here has made zero
    // network calls by construction.
    if !etl_schema::egress::egress_allowed(args.allow_egress) {
        return Err(EmbedError::EgressDenied(
            etl_schema::egress::egress_denied_message(
                "fb-embed",
                kind.name(),
                kind.endpoint_host(),
            ),
        ));
    }
    let in_path = args.in_path.clone();
    let out_path = args.out_path.clone();
    let model_path = args.model_path.clone();
    let skip_path = args.skip.clone();
    let batch_size = args.batch.max(1);
    let pace_secs = args.pace;
    let workers: usize = env::var("FB_EMBED_WORKERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);

    let provider = Provider::new(kind)?;
    let client = Client::builder()
        .build()
        .map_err(|e| EmbedError::bad_response(format!("http client build: {e}")))?;
    eprintln!(
        "[fb_embed] provider={} model={} batch_size={} workers={} skip={:?}",
        args.provider, provider.model, batch_size, workers, skip_path
    );

    // Streamed (C2): the input file holds every chunk to embed and
    // grows with the corpus; a whole-file read doubles peak memory
    // (the items vec already holds all chunks by design, for batching).
    let mut items: Vec<Item> = Vec::new();
    let in_file = fs::File::open(&in_path)?;
    for line in capped_lines(BufReader::new(in_file), DEFAULT_MAX_LINE_BYTES, &in_path) {
        let line = line?;
        let line = line.trim();
        if !line.is_empty() {
            items.push(serde_json::from_str(line)?);
        }
    }
    let splits: Vec<Vec<Item>> = items.chunks(batch_size).map(|c| c.to_vec()).collect();

    let tmp_path = format!("{out_path}.tmp");
    let rejects_path = format!("{out_path}.rejected.jsonl");
    let batches_path = format!("{out_path}.batches.jsonl");
    let tmp_done = load_done_ids(Path::new(&tmp_path))?;
    // Resume rule for the batches checkpoint (D5): a run resumes
    // only when the `.tmp` holds completed batches. A fresh run to
    // the same out path truncates a stale batches file from an
    // earlier run — otherwise the new run's model.json would mix two
    // runs' receipts. (Skipped chunks count as done for batching but
    // are NOT a resume signal: they were embedded by another
    // provider, so their tuples live in that run's receipts.)
    let resuming = !tmp_done.is_empty();
    let mut done_ids = tmp_done;
    if !done_ids.is_empty() {
        eprintln!("[fb_embed] resuming: {} chunks already done", done_ids.len());
    }
    // Already-rejected chunk_ids are never resubmitted.
    done_ids.extend(load_done_ids(Path::new(&rejects_path))?);
    // Chunk_ids already embedded by another provider are never resubmitted.
    if let Some(skip) = &skip_path {
        let skipped = load_done_ids(Path::new(skip))?;
        eprintln!("[fb_embed] skipping {} chunks from {skip}", skipped.len());
        done_ids.extend(skipped);
    }

    let mut pending: Vec<(usize, Vec<Item>)> = Vec::new();
    for (bi, batch) in splits.iter().enumerate() {
        let remaining: Vec<Item> = batch
            .iter()
            .filter(|b| !done_ids.contains(&b.chunk_id))
            .cloned()
            .collect();
        if !remaining.is_empty() {
            pending.push((bi, remaining));
        }
    }
    let total_batches = splits.len();
    eprintln!("[fb_embed] {}/{} batches pending", pending.len(), total_batches);

    // Thread pool: N workers pull batches from a shared queue; the main
    // thread appends each completed batch to .tmp immediately
    // (progressive checkpointing: a killed process loses at most one
    // batch). Order does not matter: the loader joins by chunk_id.
    let queue: Arc<Mutex<VecDeque<(usize, Vec<Item>)>>> =
        Arc::new(Mutex::new(pending.into_iter().collect()));
    let (tx, rx) = mpsc::channel::<Result<BatchResult, EmbedError>>();
    let stop = Arc::new(AtomicBool::new(false));
    let embedder = Arc::new(Embedder {
        client: client.clone(),
        provider,
        pace: Duration::from_secs(pace_secs),
    });
    let mut handles = Vec::new();
    for _ in 0..workers {
        let queue = Arc::clone(&queue);
        let tx = tx.clone();
        let stop = Arc::clone(&stop);
        let embedder = Arc::clone(&embedder);
        handles.push(thread::spawn(move || loop {
            if stop.load(Ordering::SeqCst) {
                return;
            }
            // A poisoned queue lock is a typed error (C9), never a
            // panic: report it like any other fatal batch error so the
            // run fails closed with the .tmp checkpoint intact.
            let job = match take_job(&queue) {
                Ok(j) => j,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    stop.store(true, Ordering::SeqCst);
                    return;
                }
            };
            let Some((bi, batch)) = job else { return };
            let result = embedder
                .embed_texts(&batch)
                .map(|(lines, rejects, retries, provenance)| BatchResult {
                    batch_index: bi,
                    lines,
                    rejects,
                    retries,
                    provenance,
                });
            let fatal = result.is_err();
            if tx.send(result).is_err() {
                return;
            }
            if fatal {
                stop.store(true, Ordering::SeqCst);
                return;
            }
        }));
    }
    drop(tx);

    let mut out_f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&tmp_path)?;
    let mut rej_f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&rejects_path)?;
    // Batches checkpoint (D5): one receipt line per completed batch,
    // appended as batches complete — same progressive discipline as
    // the `.tmp` file, so a killed run keeps its completed batches'
    // receipts and a resumed run's model.json covers them.
    let mut batches_f = if resuming {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&batches_path)?
    } else {
        fs::File::create(&batches_path)?
    };
    let mut total_retries = 0u32;
    let mut total_rejects = 0usize;
    let mut completed = 0usize;
    let mut first_error: Option<EmbedError> = None;
    let initial_pending = splits
        .iter()
        .filter(|b| b.iter().any(|i| !done_ids.contains(&i.chunk_id)))
        .count();
    let mut received = 0usize;
    for result in rx {
        received += 1;
        match result {
            Ok(r) => {
                for line in &r.lines {
                    writeln!(out_f, "{line}")?;
                }
                out_f.flush()?;
                for rej in &r.rejects {
                    writeln!(rej_f, "{}", serde_json::to_string(rej)?)?;
                }
                rej_f.flush()?;
                // Every text the batch sent is either embedded or
                // deterministically rejected — lines + rejects is the
                // batch size, and the tuple covers all of it.
                let entry = EgressBatch {
                    batch_index: r.batch_index,
                    chunks: r.lines.len() + r.rejects.len(),
                    provenance: r.provenance,
                };
                writeln!(batches_f, "{}", serde_json::to_string(&entry)?)?;
                batches_f.flush()?;
                total_retries += r.retries;
                total_rejects += r.rejects.len();
                completed += 1;
                if completed % 50 == 0 {
                    eprintln!(
                        "[fb_embed] {completed}/{initial_pending} batches rejects={total_rejects}"
                    );
                }
            }
            Err(e) => {
                if first_error.is_none() {
                    first_error = Some(e);
                }
            }
        }
        if received >= initial_pending {
            break;
        }
    }
    for h in handles {
        let _ = h.join();
    }
    drop(out_f);
    drop(rej_f);
    drop(batches_f);
    if let Some(e) = first_error {
        // Fail-closed: no rename, no model.json. The .tmp keeps every
        // completed batch for the next resume, and the batches file
        // keeps their receipts.
        return Err(e);
    }
    // The batches receipt (this run's appends + any resumed batches)
    // is read back BEFORE the rename: a corrupt receipt fails the run
    // with the .tmp checkpoint still resumable.
    let batches = read_egress_batches(Path::new(&batches_path))?;
    // All done: atomic rename to final path.
    fs::rename(&tmp_path, &out_path)?;
    // First non-empty line only (C2): the output file holds every
    // embedding and can be gigabytes; only the first line's dims are
    // needed here.
    let out_file = fs::File::open(&out_path)?;
    let mut first_line: Option<String> = None;
    for line in capped_lines(BufReader::new(out_file), DEFAULT_MAX_LINE_BYTES, &out_path) {
        let line = line?;
        if !line.trim().is_empty() {
            first_line = Some(line);
            break;
        }
    }
    let dims = first_line
        .as_deref()
        .and_then(|l| serde_json::from_str::<Value>(l).ok())
        .and_then(|v| v.get("embedding")?.as_array().map(|a| a.len()))
        .unwrap_or(0);
    let model_info = json!({
        "model": embedder.provider.model,
        "model_version": embedder.provider.model,
        "provider": args.provider,
        "dims": dims,
        "texts": items.len(),
        "skipped": done_ids.len(),
        "skip_file": skip_path,
        "batches": total_batches,
        "batch_size": batch_size,
        "pace_seconds": pace_secs,
        "retries": total_retries,
        "rejected": total_rejects,
        // D5: how this run opted into egress ("flag" / "env"), and
        // one provenance tuple per batch sent (this run's batches +
        // any resumed from the batches checkpoint).
        "egress_opt_in": etl_schema::egress::egress_opt_in_source(args.allow_egress),
        "egress_batches": batches,
    });
    fs::write(&model_path, serde_json::to_string_pretty(&model_info)? + "\n")?;
    eprintln!(
        "[fb_embed] done: texts={} batches={} dims={} retries={} rejects={}",
        items.len(),
        total_batches,
        dims,
        total_retries,
        total_rejects
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Seeded secrets must not survive any error constructor: the error
    /// Display is what lands in logs, stderr, and the rejects file.
    #[test]
    fn error_constructors_scrub_seeded_secrets() {
        let sk = "sk-proj-abcDEF1234567890ABCDEF1234567890abcdef1234567890";
        let bearer = "abcDEF1234567890ABCDEF1234567890";
        let pw = "hunter2-hunter2";
        let body = format!(
            "provider echoed key {sk}, Bearer {bearer}, and https://u:{pw}@h.example/x"
        );
        let errors = [
            EmbedError::http_after_retries(500, 6, body.clone()),
            EmbedError::content_rejected(400, body.clone()),
            EmbedError::transport_after_retries(6, body.clone()),
            EmbedError::auth(body.clone()),
            EmbedError::bad_response(body),
        ];
        for e in errors {
            let shown = e.to_string();
            for secret in [sk, bearer, pw] {
                assert!(
                    !shown.contains(secret),
                    "secret {secret:?} survived in error: {shown:?}"
                );
            }
            assert!(shown.contains(etl_scrub::REDACTED), "no redaction: {shown:?}");
        }
    }

    #[test]
    fn error_constructors_keep_status_and_clean_text() {
        let e = EmbedError::content_rejected(400, "bad chunk text".into());
        assert_eq!(e.to_string(), "HTTP 400 deterministic rejection: bad chunk text");
    }

    #[test]
    fn take_job_reports_a_poisoned_queue_as_a_typed_error() {
        // C9: poison the mutex (a thread panics while holding the
        // lock), then take_job must return Err, never panic.
        let queue: Arc<Mutex<VecDeque<i32>>> = Arc::new(Mutex::new(vec![1, 2].into()));
        let q2 = Arc::clone(&queue);
        let h = thread::spawn(move || {
            let _guard = q2.lock().unwrap();
            panic!("poison the queue for the test");
        });
        assert!(h.join().is_err(), "the poisoning thread must panic");
        assert!(queue.is_poisoned());
        let e = take_job(&queue).unwrap_err();
        assert!(e.to_string().contains("poisoned"), "{e}");
        // And the happy path still pops in order.
        let fresh: Mutex<VecDeque<i32>> = Mutex::new(vec![7, 8].into());
        assert_eq!(take_job(&fresh).unwrap(), Some(7));
        assert_eq!(take_job(&fresh).unwrap(), Some(8));
        assert_eq!(take_job(&fresh).unwrap(), None);
    }

    // -- D5: egress gate + per-batch receipts ----------------------

    fn tmpdir(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "fb_embed_d5_{}_{}_{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn gate_denies_before_key_read_network_or_file_access() {
        // D5: no opt-in → EgressDenied, before the provider key is
        // even read (this test needs no key files at all), before any
        // network call, before any file is touched. The error variant
        // IS the proof: had the gate not fired, this run would have
        // failed with an auth error (missing key) or attempted a
        // provider call — never the gate error.
        // Precondition: the ambient environment must not set
        // CHIMNEY_ALLOW_EGRESS (no test in this workspace sets it;
        // the integration tests in tests/gate.rs control env
        // explicitly per child process).
        let dir = tmpdir("gate");
        let args = Args {
            provider: "mistral".to_string(),
            // The input file need not exist: the gate fires first.
            in_path: dir.join("in.jsonl").display().to_string(),
            out_path: dir.join("out.jsonl").display().to_string(),
            model_path: dir.join("model.json").display().to_string(),
            skip: None,
            batch: 8,
            pace: PACE_SECONDS,
            allow_egress: false,
        };
        let err = run(&args, ProviderKind::Mistral).unwrap_err();
        assert!(matches!(err, EmbedError::EgressDenied(_)), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains("egress not allowed"), "{msg}");
        assert!(msg.contains("mistral"), "{msg}");
        assert!(msg.contains("api.mistral.ai"), "{msg}");
        assert!(msg.contains("Fix: "), "{msg}");
        assert!(msg.contains("--allow-egress"), "{msg}");
        // Zero side effects: no output, no checkpoint, no receipts.
        assert!(!dir.join("out.jsonl").exists());
        assert!(!dir.join("out.jsonl.tmp").exists());
        assert!(!dir.join("out.jsonl.batches.jsonl").exists());
        assert!(!dir.join("model.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn provider_kind_tables_agree_with_the_loader_table() {
        // D5: the config strings the tuples carry must be the strings
        // the loader resolves for the model (etl-load-embeddings
        // provider_table) — pinned here per provider kind.
        assert_eq!(
            etl_schema::egress::config_for("gemini", "gemini-embedding-001", ProviderKind::Gemini.input_type()),
            "gemini-embedding-001/passage/float32"
        );
        assert_eq!(
            etl_schema::egress::config_for("mistral", "mistral-embed", ProviderKind::Mistral.input_type()),
            "mistral-embed/passage/float32"
        );
        assert_eq!(
            etl_schema::egress::config_for("cohere", "embed-english-v3.0", ProviderKind::Cohere.input_type()),
            "embed-english-v3.0/search_document/float32"
        );
        assert_eq!(ProviderKind::Gemini.name(), "gemini");
        assert_eq!(ProviderKind::Mistral.name(), "mistral");
        assert_eq!(ProviderKind::Cohere.name(), "cohere");
    }

    #[test]
    fn sent_texts_normalizes_blank_texts() {
        let batch = vec![
            Item {
                chunk_id: "a".into(),
                text: "hello".into(),
            },
            Item {
                chunk_id: "b".into(),
                text: "".into(),
            },
        ];
        assert_eq!(sent_texts(&batch), vec!["hello", " "]);
    }

    #[test]
    fn batches_checkpoint_dedupes_and_sorts_by_index() {
        let dir = tmpdir("batches");
        let path = dir.join("out.batches.jsonl");
        let entry = |i: usize, h: &str| EgressBatch {
            batch_index: i,
            chunks: 2,
            provenance: BatchProvenance {
                provider: "mistral".into(),
                model: "mistral-embed".into(),
                config: "mistral-embed/passage/float32".into(),
                content_hash: h.into(),
            },
        };
        // Out of order + a duplicate index (the later line wins).
        let lines = [entry(2, "c"), entry(0, "a"), entry(1, "b1"), entry(1, "b2")];
        let mut text = String::new();
        for e in &lines {
            text.push_str(&serde_json::to_string(e).unwrap());
            text.push('\n');
        }
        fs::write(&path, text).unwrap();
        let back = read_egress_batches(&path).unwrap();
        assert_eq!(back.len(), 3);
        assert_eq!(back[0].batch_index, 0);
        assert_eq!(back[1].batch_index, 1);
        assert_eq!(back[1].provenance.content_hash, "b2");
        assert_eq!(back[2].batch_index, 2);
        // A corrupt line fails closed, with a recovery Fix.
        fs::write(&path, "{not json\n").unwrap();
        let err = read_egress_batches(&path).unwrap_err();
        assert!(err.to_string().contains("corrupt batches receipt"), "{err}");
        assert!(err.to_string().contains("Fix: "), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
