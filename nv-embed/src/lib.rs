//! Batch-embed chunk texts via NVIDIA NIM (OpenAI-compatible /v1/embeddings).
//!
//! Rust port of `bin/nv_embed.py` (Phase E of the integration programme,
//! under Zack's 100% Rust order, 2026-11-18). Same CLI, same `.tmp`
//! resume format, same output / model.json / rejects formats — a run
//! started by the Python client resumes byte-compatibly under this
//! binary and vice versa.
//!
//! CLI: `nv-embed <in.jsonl> <out.jsonl> <model.json> [model] [batch]
//! [input_type] [--allow-egress]` — model defaults to `auto` (probe
//! /v1/models), batch defaults to 24, input_type defaults to
//! `passage`. Workers: `NV_EMBED_WORKERS` (default 6).
//!
//! Egress gate (CHIMNEY 10/10 D5): this binary sends chunk text
//! off-box, so every run requires an explicit per-run opt-in —
//! `--allow-egress`, or `CHIMNEY_ALLOW_EGRESS=1` in the environment.
//! Without either, the run fails closed before any network call
//! (before the model probe, before any credential is read), with a
//! `Fix:` line naming the flag. There is no persistent allow.
//!
//! Per-batch receipts (D5): every batch sent records its provenance
//! tuple — (provider, model revision, config, content hash) — in
//! `model.json` (`egress_batches` array, plus `egress_opt_in`), checkpointed
//! progressively to `<out>.batches.jsonl` (one line per completed
//! batch, same discipline as the `.tmp` file) so a resumed run's
//! `model.json` covers its failed predecessors' batches too. The
//! tuple shape is the canonical [`etl_schema::egress::BatchProvenance`]
//! (the loader's provenance shape at batch granularity).
//!
//! Auth: the NVIDIA key never touches this process. A surrogate token
//! (`hsurr:*`) is fetched per attempt from authd over its Unix socket
//! (`/run/hatch/auth/authd.sock`, `$JARVIS_AUTHD_SOCK` override) and
//! placed as a Bearer header; Sentinel replaces it with the real
//! credential on approved egress. Same mechanism as the Python
//! `dynamic_credentials` helper — ported, not reimplemented.
//!
//! Fail-closed: any batch that exhausts retries exits nonzero with NO
//! output file (the `.tmp` checkpoint keeps completed batches for the
//! next resume). HTTP 422 (content safety) is deterministic per input:
//! the batch is bisected recursively, offending singles are recorded
//! to `<out>.rejected.jsonl` and never resubmitted.
//!
//! This library is the single implementation behind both the
//! `nv-embed` shim binary and the `chimney nv-embed` subcommand:
//! same [`Args`], same [`run_cli`], so the two invocations cannot
//! drift apart.

use clap::Parser;
use etl_bounded_io::{
    capped_lines, limit_from_env, read_to_end_capped, BoundedReadError, DEFAULT_MAX_LINE_BYTES,
    DEFAULT_MAX_PROVIDER_BYTES,
};
use etl_schema::{BatchProvenance, EgressBatch};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;
use thiserror::Error;

const HOST: &str = "integrate.api.nvidia.com";
const BASE: &str = "https://integrate.api.nvidia.com";
const CRED: &str = "custom.nvidia-nim";
const PACE_SECONDS: u64 = 1;
const MAX_ATTEMPTS: u32 = 6;
const HTTP_TIMEOUT_SECS: u64 = 300;
const MODELS_TIMEOUT_SECS: u64 = 60;
const AUTHD_SOCKET_DEFAULT: &str = "/run/hatch/auth/authd.sock";
const SURROGATE_PATH: &str = "/v1/credentials/surrogate";

#[derive(Debug, Error)]
enum EmbedError {
    #[error("HTTP {code} after {attempts} attempts: {body}")]
    HttpAfterRetries {
        code: u16,
        attempts: u32,
        body: String,
    },
    // NOTE: field is named `detail`, not `source` — thiserror treats a
    // field named `source` as the error source, and String is not an Error.
    #[error("failed after {attempts} attempts: {detail}")]
    TransportAfterRetries { attempts: u32, detail: String },
    #[error("HTTP 422 content safety screening: {0}")]
    ContentRejected(String),
    #[error("authd surrogate error: {0}")]
    Surrogate(String),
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

/// Max bytes for any single provider read (HTTP response, socket
/// reply, file, line). Default 64 MiB; override with
/// `NV_EMBED_MAX_RESPONSE_BYTES`.
fn max_response_bytes() -> u64 {
    limit_from_env(
        "NV_EMBED_MAX_RESPONSE_BYTES",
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

    fn content_rejected(body: String) -> Self {
        EmbedError::ContentRejected(etl_scrub::scrub(&body).into_owned())
    }

    fn transport_after_retries(attempts: u32, detail: String) -> Self {
        EmbedError::TransportAfterRetries {
            attempts,
            detail: etl_scrub::scrub(&detail).into_owned(),
        }
    }

    fn surrogate(msg: String) -> Self {
        EmbedError::Surrogate(etl_scrub::scrub(&msg).into_owned())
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
// Surrogate auth (port of dynamic_credentials.py)
// ---------------------------------------------------------------------------

/// Fetch the `hsurr:*` surrogate + its placement for `custom.nvidia-nim`.
fn fetch_surrogate() -> Result<(String, Value), EmbedError> {
    let socket_path =
        env::var("JARVIS_AUTHD_SOCK").unwrap_or_else(|_| AUTHD_SOCKET_DEFAULT.to_string());
    let body = json!({ "name": CRED }).to_string();
    let request = format!(
        "POST {SURROGATE_PATH} HTTP/1.1\r\nHost: authd.local\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let mut conn = UnixStream::connect(&socket_path)
        .map_err(|e| EmbedError::surrogate(format!("connect {socket_path}: {e}")))?;
    conn.set_read_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| EmbedError::surrogate(format!("socket timeout: {e}")))?;
    conn.write_all(request.as_bytes())
        .map_err(|e| EmbedError::surrogate(format!("socket write: {e}")))?;
    // Bounded (C2): a malfunctioning authd must not OOM the embedder
    // through an unbounded socket read.
    let raw = read_to_end_capped(&mut conn, max_response_bytes(), "authd surrogate response")
        .map_err(|e| match e {
            BoundedReadError::Io { source, .. } => {
                EmbedError::surrogate(format!("socket read: {source}"))
            }
            other => EmbedError::BoundedRead(other),
        })?;
    let text = String::from_utf8_lossy(&raw);
    let (_head, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| EmbedError::surrogate("authd returned a malformed HTTP response".into()))?;
    let status_line = text.lines().next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| EmbedError::surrogate(format!("malformed status: {status_line}")))?;
    if status != 200 {
        return Err(EmbedError::surrogate(format!(
            "authd {SURROGATE_PATH} returned HTTP {status}: {}",
            body.trim()
        )));
    }
    let payload: Value = serde_json::from_str(body)
        .map_err(|_| EmbedError::surrogate("authd surrogate response was not JSON".into()))?;
    for entry in payload
        .get("credentials")
        .and_then(|c| c.as_array())
        .cloned()
        .unwrap_or_default()
    {
        if entry.get("name").and_then(|n| n.as_str()) != Some("access_token") {
            continue;
        }
        let surrogate = entry
            .get("surrogate")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if !surrogate.starts_with("hsurr:") {
            return Err(EmbedError::surrogate(format!(
                "authd returned a non-surrogate value for {CRED}:access_token"
            )));
        }
        let placement = entry.get("placement").cloned().unwrap_or(Value::Null);
        return Ok((surrogate, placement));
    }
    Err(EmbedError::surrogate(format!(
        "missing access_token surrogate for credential {CRED}"
    )))
}

/// Apply the surrogate to a request builder per its placement.
fn authed(
    client: &Client,
    method: &str,
    url: &str,
) -> Result<reqwest::blocking::RequestBuilder, EmbedError> {
    if !url.contains(HOST) {
        return Err(EmbedError::surrogate(format!(
            "refusing authenticated request to non-allowlisted host in {url}"
        )));
    }
    let (surrogate, placement) = fetch_surrogate()?;
    let mut req = match method {
        "GET" => client.get(url),
        _ => client.post(url),
    };
    if placement.as_str() == Some("bearer_header") {
        req = req.header("Authorization", format!("Bearer {surrogate}"));
    } else if let Some(header) = placement
        .get("custom_header")
        .and_then(|h| h.as_str())
    {
        req = req.header(header, surrogate);
    } else {
        return Err(EmbedError::surrogate(format!(
            "unsupported credential placement: {placement}"
        )));
    }
    Ok(req)
}

// ---------------------------------------------------------------------------
// HTTP with retries (port of call_with_retries)
// ---------------------------------------------------------------------------

/// POST with exponential backoff. Returns (parsed JSON, failed attempts).
/// 422 raises ContentRejected immediately (never retried, never counted).
fn call_with_retries(
    client: &Client,
    url: &str,
    payload: &Value,
) -> Result<(Value, u32), EmbedError> {
    let mut failed_attempts = 0u32;
    for attempt in 1..=MAX_ATTEMPTS {
        let req = authed(client, "POST", url)?
            .header("Content-Type", "application/json")
            .header("Accept", "application/json")
            .json(payload)
            .timeout(Duration::from_secs(HTTP_TIMEOUT_SECS));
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
                eprintln!("[nv_embed] attempt {attempt}: HTTP {code}");
                failed_attempts += 1;
                if code == 422 {
                    // Content safety: deterministic per input. The caller
                    // bisects; this attempt is NOT counted as a retry
                    // (the Python discards the trail on the 422 path).
                    return Err(EmbedError::content_rejected(body_text));
                }
                if matches!(code, 401 | 429 | 500 | 502 | 503 | 504) && attempt < MAX_ATTEMPTS {
                    thread::sleep(Duration::from_secs((1 << attempt).min(60)));
                    continue;
                }
                return Err(EmbedError::http_after_retries(code, attempt, body_text));
            }
            Err(e) => {
                eprintln!("[nv_embed] attempt {attempt}: {}", etl_scrub::scrub(&e.to_string()));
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

/// Probe embedding candidates with a real /v1/embeddings call; the model
/// list alone does not prove an account can serve a function.
fn pick_model(client: &Client) -> Result<String, EmbedError> {
    let req = authed(client, "GET", &format!("{BASE}/v1/models"))?
        .timeout(Duration::from_secs(MODELS_TIMEOUT_SECS));
    let resp = req.send().map_err(|e| {
        EmbedError::transport_after_retries(1, e.to_string())
    })?;
    if !resp.status().is_success() {
        return Err(EmbedError::http_after_retries(
            resp.status().as_u16(),
            1,
            error_body_text(resp)?,
        ));
    }
    // Bounded (C2): read the body capped, then parse.
    let bytes = read_to_end_capped(resp, max_response_bytes(), "models response")?;
    let models: Value = serde_json::from_slice(&bytes)
        .map_err(|e| EmbedError::bad_response(format!("models response not JSON: {e}")))?;
    let mut ids: Vec<String> = models
        .get("data")
        .and_then(|d| d.as_array())
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter_map(|m| m.get("id")?.as_str().map(|s| s.to_string()))
        .filter(|id| id.to_lowercase().contains("embed"))
        .collect();
    ids.sort();
    let mut prefer: Vec<String> = ids
        .iter()
        .filter(|i| i.contains("nemotron-3-embed"))
        .cloned()
        .collect();
    prefer.extend(ids.iter().filter(|i| !i.contains("nemotron-3-embed")).cloned());
    for cand in prefer {
        let payload = json!({
            "model": cand,
            "input": ["probe"],
            "encoding_format": "float",
            "input_type": "query",
        });
        match call_with_retries(client, &format!("{BASE}/v1/embeddings"), &payload) {
            Ok((resp, _)) => {
                let dims = resp["data"][0]["embedding"]
                    .as_array()
                    .map(|a| a.len())
                    .unwrap_or(0);
                eprintln!("[nv_embed] auto-picked servable model: {cand} dims={dims}");
                return Ok(cand);
            }
            Err(e) => eprintln!("[nv_embed] candidate {cand} not servable: {e}"),
        }
    }
    Err(EmbedError::bad_response(
        "no servable embedding model found".into(),
    ))
}

// ---------------------------------------------------------------------------
// Batch embedding with 422 bisection (port of embed_texts)
// ---------------------------------------------------------------------------

/// The texts of a batch AS SENT to the provider: blank texts are sent
/// as one space (the provider rejects empty strings). Shared by the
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
    // Owned clone: reqwest::Client is Arc-backed, cheap to clone, and
    // 'static so worker threads can hold it.
    client: Client,
    model: String,
    request_params: Value,
    /// input_type sent to the API (passage/query) — also the
    /// input_type in the batch provenance tuple's config string.
    input_type: String,
}

impl Embedder {
    /// Embed one batch. On HTTP 422, bisect recursively until the
    /// offending text(s) are isolated; singles that 422 are rejected
    /// (recorded, not embedded) and the rest still embeds.
    /// Returns (output lines, rejects, failed attempts, provenance).
    ///
    /// The provenance tuple (D5) describes the batch AS QUEUED — its
    /// content hash covers the full batch's texts as sent, even when
    /// bisection re-sent them as smaller sub-batches — and its model
    /// is the provider-returned revision from the first successful
    /// response, or the requested model when every sub-batch was
    /// rejected (no response arrived).
    fn embed_texts(
        &self,
        batch: &[Item],
    ) -> Result<(Vec<String>, Vec<Reject>, u32, BatchProvenance), EmbedError> {
        let texts = sent_texts(batch);
        let (lines, rejects, retries, returned_model) = self.embed_inner(batch)?;
        let model = returned_model.unwrap_or_else(|| self.model.clone());
        let provenance =
            BatchProvenance::for_batch("nvidia", &model, &self.input_type, &texts);
        Ok((lines, rejects, retries, provenance))
    }

    /// The recursive worker: one provider call per (sub-)batch, with
    /// 422 bisection. Returns the provider-returned model revision
    /// from the first successful response (None when every sub-batch
    /// was rejected).
    fn embed_inner(
        &self,
        batch: &[Item],
    ) -> Result<(Vec<String>, Vec<Reject>, u32, Option<String>), EmbedError> {
        let texts = sent_texts(batch);
        let mut payload = self.request_params.clone();
        payload["input"] = json!(texts);
        match call_with_retries(&self.client, &format!("{BASE}/v1/embeddings"), &payload) {
            Ok((r, trail)) => return self.lines_for(batch, &r, trail),
            Err(EmbedError::ContentRejected(e)) => {
                if batch.len() == 1 {
                    return Ok((
                        vec![],
                        vec![Reject {
                            chunk_id: batch[0].chunk_id.clone(),
                            reason: format!("HTTP 422 content safety screening: {e}"),
                            model: self.model.clone(),
                        }],
                        0,
                        None,
                    ));
                }
                let mid = batch.len() / 2;
                let (l1, r1, t1, m1) = self.embed_inner(&batch[..mid])?;
                let (l2, r2, t2, m2) = self.embed_inner(&batch[mid..])?;
                let mut lines = l1;
                lines.extend(l2);
                let mut rejects = r1;
                rejects.extend(r2);
                return Ok((lines, rejects, t1 + t2, m1.or(m2)));
            }
            Err(e) => return Err(e),
        }
    }

    fn lines_for(
        &self,
        batch: &[Item],
        resp: &Value,
        retries: u32,
    ) -> Result<(Vec<String>, Vec<Reject>, u32, Option<String>), EmbedError> {
        let data_owned = resp
            .get("data")
            .and_then(|d| d.as_array())
            .cloned()
            .unwrap_or_default();
        let mut data: Vec<&Value> = data_owned.iter().collect();
        data.sort_by_key(|d| d.get("index").and_then(|i| i.as_u64()).unwrap_or(0));
        if data.len() != batch.len() {
            return Err(EmbedError::bad_response(format!(
                "batch returned {} embeddings for {} inputs",
                data.len(),
                batch.len()
            )));
        }
        let returned_model = resp
            .get("model")
            .and_then(|m| m.as_str())
            .unwrap_or(&self.model)
            .to_string();
        let mut lines = Vec::with_capacity(batch.len());
        for (b, d) in batch.iter().zip(data) {
            lines.push(
                json!({
                    "chunk_id": b.chunk_id,
                    "embedding": d["embedding"],
                    "model": returned_model,
                    "model_version": returned_model,
                })
                .to_string(),
            );
        }
        thread::sleep(Duration::from_secs(PACE_SECONDS));
        Ok((lines, vec![], retries, Some(returned_model)))
    }
}

// ---------------------------------------------------------------------------
// Main: resume, thread pool, checkpointing, model.json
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
/// lost) and re-runs.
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

/// Chunk ids already embedded in a `.tmp` / `.rejected.jsonl` file.
/// Streams line-by-line with a per-line cap (C2): these files hold
/// provider output and grow with the run, so a whole-file read is
/// unbounded. A missing file means nothing done yet; an oversized line
/// fails loudly — silently returning "nothing done" would resubmit
/// every chunk and append duplicates to the checkpoint.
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

/// Batch-embed chunk texts via NVIDIA NIM (OpenAI-compatible
/// /v1/embeddings). Same `.tmp` resume format, output / model.json /
/// rejects formats as the original Python client.
#[derive(Debug, Parser)]
#[command(
    name = "nv-embed",
    version,
    about,
    after_help = "Example:\n  nv-embed in.jsonl out.jsonl model.json auto 24 passage\n\nWorkers: NV_EMBED_WORKERS (default 6)."
)]
pub struct Args {
    /// Input JSONL: one {"chunk_id","text"} line per chunk.
    pub in_path: String,
    /// Output JSONL: one {"chunk_id","embedding","model"} line per chunk.
    pub out_path: String,
    /// model.json to write (model, dims, counts).
    pub model_path: String,
    /// Model name, or `auto` to probe /v1/models for a servable model.
    #[arg(default_value = "auto")]
    pub model: String,
    /// Chunks per embedding request.
    #[arg(default_value_t = 24)]
    pub batch: usize,
    /// input_type sent to the API (passage/query).
    #[arg(default_value = "passage")]
    pub input_type: String,
    /// Per-run opt-in to send chunk text off-box (CHIMNEY 10/10 D5).
    /// Without it (and without CHIMNEY_ALLOW_EGRESS=1) the run fails
    /// closed before any network call. There is no persistent allow.
    #[arg(long)]
    pub allow_egress: bool,
}

/// CLI entry point shared by the `nv-embed` shim and `chimney nv-embed`.
pub fn run_cli(args: Args) -> ExitCode {
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[nv_embed] FATAL: {e}");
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

fn run(args: &Args) -> Result<(), EmbedError> {
    // The egress gate (D5) is the FIRST check: no opt-in, no run —
    // before the model probe, before any credential is read, before
    // any file is touched. A run that fails here has made zero
    // network calls by construction.
    if !etl_schema::egress::egress_allowed(args.allow_egress) {
        return Err(EmbedError::EgressDenied(
            etl_schema::egress::egress_denied_message("nv-embed", "nvidia", HOST),
        ));
    }
    let in_path = args.in_path.clone();
    let out_path = args.out_path.clone();
    let model_path = args.model_path.clone();
    let model_arg = args.model.clone();
    let batch_size = args.batch;
    let input_type = args.input_type.clone();
    let workers: usize = env::var("NV_EMBED_WORKERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6)
        .max(1);

    let client = Client::builder()
        .build()
        .map_err(|e| EmbedError::bad_response(format!("http client build: {e}")))?;
    let model = if model_arg == "auto" {
        pick_model(&client)?
    } else {
        model_arg
    };
    eprintln!("[nv_embed] model={model} batch_size={batch_size}");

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
    let request_params = json!({
        "model": model,
        "encoding_format": "float",
        "input_type": input_type,
    });
    let splits: Vec<Vec<Item>> = items.chunks(batch_size).map(|c| c.to_vec()).collect();

    let tmp_path = format!("{out_path}.tmp");
    let rejects_path = format!("{out_path}.rejected.jsonl");
    let batches_path = format!("{out_path}.batches.jsonl");
    let tmp_done = load_done_ids(Path::new(&tmp_path))?;
    // Resume rule for the batches checkpoint (D5): a run resumes
    // only when the `.tmp` holds completed batches. A fresh run to
    // the same out path truncates a stale batches file from an
    // earlier run — otherwise the new run's model.json would mix two
    // runs' receipts. (A `.tmp` that exists but holds zero completed
    // batches truncates a batches file that is empty anyway.)
    let resuming = !tmp_done.is_empty();
    let mut done_ids = tmp_done;
    if !done_ids.is_empty() {
        eprintln!(
            "[nv_embed] resuming: {} chunks already done",
            done_ids.len()
        );
    }
    // Already-rejected chunk_ids are never resubmitted.
    done_ids.extend(load_done_ids(Path::new(&rejects_path))?);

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
    eprintln!(
        "[nv_embed] {}/{} batches pending",
        pending.len(),
        total_batches
    );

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
        model: model.clone(),
        request_params: request_params.clone(),
        input_type: input_type.clone(),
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
    // Receive one result per pending batch; on a fatal error the
    // workers stop early and the channel closes when all senders drop.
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
                        "[nv_embed] {completed}/{initial_pending} batches rejects={total_rejects}"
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
        "model": model,
        "model_version": model,
        "dims": dims,
        "texts": items.len(),
        "batches": total_batches,
        "batch_size": batch_size,
        "pace_seconds": PACE_SECONDS,
        "retries": total_retries,
        "rejected": total_rejects,
        "request_params": request_params,
        // D5: how this run opted into egress ("flag" / "env"), and
        // one provenance tuple per batch sent (this run's batches +
        // any resumed from the batches checkpoint).
        "egress_opt_in": etl_schema::egress::egress_opt_in_source(args.allow_egress),
        "egress_batches": batches,
    });
    fs::write(&model_path, serde_json::to_string_pretty(&model_info)? + "\n")?;
    eprintln!(
        "[nv_embed] done: texts={} batches={} dims={} retries={} rejects={}",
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
            EmbedError::content_rejected(body.clone()),
            EmbedError::transport_after_retries(6, body.clone()),
            EmbedError::surrogate(body.clone()),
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
        let e = EmbedError::http_after_retries(429, 3, "rate limited, retry later".into());
        assert_eq!(e.to_string(), "HTTP 429 after 3 attempts: rate limited, retry later");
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
            "nv_embed_d5_{}_{}_{}",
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
    fn gate_denies_before_any_network_or_file_access() {
        // D5: no opt-in → EgressDenied, before the model probe (auto
        // would dial /v1/models), before any credential is read,
        // before any file is touched. The error variant IS the proof:
        // had the gate not fired, this run (model=auto) would have
        // attempted the model probe and failed with a transport/auth
        // error instead — and only after real network I/O.
        // Precondition: the ambient environment must not set
        // CHIMNEY_ALLOW_EGRESS (no test in this workspace sets it;
        // the integration tests in tests/gate.rs control env
        // explicitly per child process).
        let dir = tmpdir("gate");
        let args = Args {
            // The input file need not exist: the gate fires first.
            in_path: dir.join("in.jsonl").display().to_string(),
            out_path: dir.join("out.jsonl").display().to_string(),
            model_path: dir.join("model.json").display().to_string(),
            model: "auto".to_string(),
            batch: 24,
            input_type: "passage".to_string(),
            allow_egress: false,
        };
        let err = run(&args).unwrap_err();
        assert!(matches!(err, EmbedError::EgressDenied(_)), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains("egress not allowed"), "{msg}");
        assert!(msg.contains("integrate.api.nvidia.com"), "{msg}");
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
            Item {
                chunk_id: "c".into(),
                text: "   \n".into(),
            },
        ];
        assert_eq!(sent_texts(&batch), vec!["hello", " ", " "]);
    }

    #[test]
    fn batches_checkpoint_dedupes_and_sorts_by_index() {
        let dir = tmpdir("batches");
        let path = dir.join("out.batches.jsonl");
        let entry = |i: usize, h: &str| EgressBatch {
            batch_index: i,
            chunks: 2,
            provenance: BatchProvenance {
                provider: "nvidia".into(),
                model: "m".into(),
                config: "m/passage/float32".into(),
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
