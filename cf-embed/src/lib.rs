//! cf-embed: batch-embed chunk texts via the lucidota-ai Cloudflare
//! Workers AI proxy.
//!
//! Built at fb-durable integration (WO-FB6): the `CfProxyProvider`
//! shells to this binary, but NO binary existed anywhere in the
//! workspace before — the factory assumed one. This is the binary.
//!
//! CLI (positional, 3 args — the contract `CfProxyProvider` invokes):
//!   cf-embed <in.jsonl> <out.jsonl> <model.json> [--allow-egress]
//! - `<in.jsonl>`: one `{"chunk_id","text"}` line per chunk.
//! - `<model.json>`: `{"model": "<cf model id>", "dims": N}`, WRITTEN
//!   BY THE PROVIDER as input (cf-embed never writes it).
//! - `<out.jsonl>`: one `{"chunk_id","model","embedding","usage"}`
//!   line per chunk, in input order.
//! - `<out>.batches.jsonl`: one per-batch provenance tuple per line
//!   (see below).
//!
//! Egress gate (CHIMNEY 10/10 D5): this binary sends chunk text
//! off-box, so every run requires an explicit per-run opt-in —
//! `--allow-egress`, or `CHIMNEY_ALLOW_EGRESS=1` in the environment.
//! Without either, the run fails closed before the first POST, with a
//! `Fix:` line naming the flag (exit 2, usage — the provider
//! classifies it Permanent without bisection). There is no persistent
//! allow. The gate sits after model/input/output validation (the
//! pinned CLI exit-code tests require usage errors to precede it)
//! and before the batch loop; a gated run creates an empty output
//! file but makes zero network calls.
//!
//! Per-batch receipts (D5): every batch sent records its provenance
//! tuple — (provider, model revision, config, content hash) — in
//! `<out>.batches.jsonl` (one [`etl_schema::egress::EgressBatch`]
//! JSON object per line, in batch order). cf-embed writes no manifest
//! today, and its output lines are governed by the frozen embedding
//! contract, so the batches file IS its per-batch receipt. The tuple
//! shape is the canonical [`etl_schema::egress::BatchProvenance`]
//! (the loader's provenance shape at batch granularity).
//!
//! Route (PROVEN 2026-11-18): POST
//! `https://lucidota-ai.cutecity.workers.dev/v1/embeddings`,
//! `x-proxy-key` auth, browser User-Agent REQUIRED, OpenAI-compatible
//! `{input, model}`. Max 100 inputs per request; latency 8–16s.
//!
//! Key: env `CF_AI_PROXY_KEY` (value) if set and non-empty, else
//! `~/workspace/keys/CF_AI_PROXY_KEY`. A missing key exits 1 with a
//! 401 on stderr (the provider classifies it Permanent).
//!
//! USAGE ACCOUNTING (read before touching): the proxy returns ONE
//! usage object per REQUEST (batch-level), but the provider parses
//! usage PER LINE. The batch usage is attached to exactly the FIRST
//! line of each batch and `null` on the rest — so a driver summing
//! per-response neurons gets the true total. Attaching it to every
//! line would overcount by the batch size.
//!
//! Exit codes (B1 contract: 0 ok / 1 failure / 2 usage): 2 usage/
//! config error (wrong argc, unknown model, unreadable files — the
//! provider classifies these Permanent WITHOUT bisection, so the
//! stderr text must NOT contain "400"); 1 anything else
//! (HTTP/transport/parse failures — stderr carries the upstream
//! status + scrubbed body so the provider's stderr classifier sees
//! 401/400/3036/5xx; the body is scrubbed with etl-scrub first,
//! never verbatim — a provider error body can echo a secret).
//! The code is decided by the [`CfEmbedError`] variant, never by
//! matching substrings of the error text (CHIMNEY 10/10 B1-residue:
//! the old substring classifier is deleted).
//!
//! Retries: transport errors and HTTP 5xx retry up to 3 attempts
//! (2s, 4s backoff) inside the binary; 4xx never retries (a 400 is a
//! bad chunk — the provider bisects it out).
//!
//! This library is the single implementation behind both the
//! `cf-embed` shim binary and the `chimney cf-embed` subcommand:
//! same [`Args`], same [`run_cli`], so the two invocations cannot
//! drift apart.

use clap::Parser;
use etl_bounded_io::{
    capped_lines, limit_from_env, read_file_to_string_capped, read_to_end_capped,
    DEFAULT_MAX_LINE_BYTES, DEFAULT_MAX_PROVIDER_BYTES,
};
use etl_schema::{BatchProvenance, EgressBatch};
use serde::{Deserialize, Serialize};
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

const PROXY_URL: &str = "https://lucidota-ai.cutecity.workers.dev/v1/embeddings";
/// Destination host for the gate denial message. Pinned to
/// [`PROXY_URL`] — if the proxy moves, this moves with it (same rule
/// as `chimney plan`'s endpoint table).
const PROXY_HOST: &str = "lucidota-ai.cutecity.workers.dev";
const USER_AGENT: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36";
const MAX_BATCH: usize = 100;
const HTTP_TIMEOUT_SECS: u64 = 300;
const MAX_ATTEMPTS: u32 = 3;

/// Max bytes for any single provider read (HTTP response, file, line).
/// Default 64 MiB; override with `CF_EMBED_MAX_RESPONSE_BYTES`.
fn max_response_bytes() -> u64 {
    limit_from_env(
        "CF_EMBED_MAX_RESPONSE_BYTES",
        DEFAULT_MAX_PROVIDER_BYTES,
    )
}

/// The allowlist. Canonical table lives in etl-embed's `CfEmbedModel`;
/// this mirror exists because cf-embed is a standalone binary crate
/// (no etl-embed dependency). Keep the two in sync.
const ALLOWLIST: &[(&str, usize)] = &[
    ("@cf/baai/bge-m3", 1024),
    ("@cf/baai/bge-base-en-v1.5", 768),
    ("@cf/baai/bge-small-en-v1.5", 384),
    ("@cf/baai/bge-large-en-v1.5", 1024),
    ("@cf/qwen/qwen3-embedding-0.6b", 1024),
];

#[derive(Debug, Deserialize)]
struct ModelConfig {
    model: String,
    dims: usize,
}

#[derive(Debug, Deserialize)]
struct InputLine {
    chunk_id: String,
    text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Usage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    neurons: Option<f64>,
    /// Any other usage fields the proxy reports (completion_tokens,
    /// total_tokens, prompt_tokens_details, ...) pass through verbatim.
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct OutputLine {
    chunk_id: String,
    model: String,
    embedding: Vec<f32>,
    usage: Option<Usage>,
}

/// One POST call's result: embeddings in input order + batch usage.
#[derive(Debug)]
struct PostResponse {
    embeddings: Vec<Vec<f32>>,
    usage: Option<Usage>,
}

/// A POST failure. `message` goes to stderr verbatim (the provider
/// classifies on it). Retries happen INSIDE the `PostFn` impl, so the
/// error carries no retry flag.
#[derive(Debug)]
struct PostError {
    message: String,
}

impl PostError {
    // Scrubbing constructors (CHIMNEY 10/10 C1): the proxy's error body
    // can echo a secret, so it is scrubbed with etl-scrub before it
    // reaches stderr. The HTTP status stays in the message — the
    // provider classifier sniffs the code digits, which scrubbing
    // preserves. Scrub-then-truncate: a secret cut short by truncation
    // might no longer match a pattern, so the full body is scrubbed
    // first.
    fn http(status: u16, body: &str) -> Self {
        PostError {
            message: format!("HTTP {status}: {}", truncate(&etl_scrub::scrub(body), 400)),
        }
    }

    fn transport(msg: String) -> Self {
        PostError {
            message: etl_scrub::scrub(&msg).into_owned(),
        }
    }
}

/// Typed cf-embed error (CHIMNEY 10/10 B1-residue). The variant —
/// never the message text — decides the process exit code, so a
/// provider error body echoing a config-shaped phrase can no longer
/// flip the code. Message strings are unchanged: the provider's
/// stderr classifier keys on them (see `CfProxyProvider`).
#[derive(Debug, thiserror::Error)]
pub enum CfEmbedError {
    /// Usage/config error: bad model.json, unknown model, unreadable
    /// input files. Exit 2.
    #[error("{0}")]
    Usage(String),
    /// Runtime failure: HTTP/transport/provider/parse/IO during the
    /// run, missing key, HTTP client build. Exit 1.
    #[error("{0}")]
    Failure(String),
}

impl CfEmbedError {
    /// The process exit code for this error (B1 contract: 0 ok /
    /// 1 failure / 2 usage). Decided by the variant only.
    pub fn exit_code(&self) -> u8 {
        match self {
            CfEmbedError::Usage(_) => 2,
            CfEmbedError::Failure(_) => 1,
        }
    }

    fn usage(msg: impl Into<String>) -> Self {
        CfEmbedError::Usage(msg.into())
    }

    fn failure(msg: impl Into<String>) -> Self {
        CfEmbedError::Failure(msg.into())
    }
}

impl From<PostError> for CfEmbedError {
    fn from(e: PostError) -> Self {
        CfEmbedError::Failure(e.message)
    }
}

/// The HTTP post, injectable so tests run without a network.
trait PostFn {
    fn post(&self, model: &str, texts: &[String]) -> Result<PostResponse, PostError>;
}

/// The real reqwest post (blocking client, rustls).
struct ReqwestPost {
    client: reqwest::blocking::Client,
    key: String,
}

impl ReqwestPost {
    fn new(key: String) -> Result<Self, CfEmbedError> {
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(HTTP_TIMEOUT_SECS))
            .build()
            .map_err(|e| CfEmbedError::failure(format!("build http client: {e}")))?;
        Ok(ReqwestPost { client, key })
    }
}

impl PostFn for ReqwestPost {
    fn post(&self, model: &str, texts: &[String]) -> Result<PostResponse, PostError> {
        let body = serde_json::json!({ "model": model, "input": texts });
        let mut last_err: Option<PostError> = None;
        for attempt in 1..=MAX_ATTEMPTS {
            let resp = self
                .client
                .post(PROXY_URL)
                .header("User-Agent", USER_AGENT)
                .header("Content-Type", "application/json")
                .header("x-proxy-key", &self.key)
                .json(&body)
                .send();
            match resp {
                Ok(r) => {
                    let status = r.status();
                    // Bounded (C2): the proxy body is capped; an
                    // oversized body fails cleanly instead of OOMing,
                    // and is never retried (the proxy returns the same
                    // body again). A non-TooLarge read error degrades
                    // to an empty body (the status is the signal).
                    let text = match read_to_end_capped(r, max_response_bytes(), "proxy response")
                    {
                        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
                        Err(e) if e.is_too_large() => {
                            return Err(PostError {
                                message: e.to_string(),
                            });
                        }
                        Err(_) => String::new(),
                    };
                    if status.is_success() {
                        return parse_success(&text, texts.len());
                    }
                    // HTTP error: the body is scrubbed, then the status +
                    // scrubbed body go to stderr (the provider sniffs
                    // 401/400/3036 in the status prefix).
                    let err = PostError::http(status.as_u16(), &text);
                    if status.is_server_error() && attempt < MAX_ATTEMPTS {
                        last_err = Some(err);
                        std::thread::sleep(Duration::from_secs(2u64.pow(attempt)));
                        continue;
                    }
                    return Err(err);
                }
                Err(e) => {
                    let msg = PostError::transport(format!("transport failure: {e}"));
                    if attempt < MAX_ATTEMPTS {
                        last_err = Some(msg);
                        std::thread::sleep(Duration::from_secs(2u64.pow(attempt)));
                        continue;
                    }
                    return Err(msg);
                }
            }
        }
        Err(last_err.unwrap_or(PostError {
            message: "post failed".to_string(),
        }))
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.len() <= n {
        s.to_string()
    } else {
        format!("{}…", &s[..n])
    }
}

/// Parse a 200 response: `{"data":[{"embedding":[...]}],"usage":{...}|null}`.
fn parse_success(text: &str, expected: usize) -> Result<PostResponse, PostError> {
    let fail = |m: String| PostError { message: m };
    let v: serde_json::Value =
        serde_json::from_str(text).map_err(|e| fail(format!("proxy 200 is not JSON: {e}")))?;
    let data = v
        .get("data")
        .and_then(|d| d.as_array())
        .ok_or_else(|| fail("proxy 200 missing data array".to_string()))?;
    if data.len() != expected {
        return Err(fail(format!(
            "proxy returned {} vectors for {expected} inputs",
            data.len()
        )));
    }
    let mut embeddings: Vec<Vec<f32>> = Vec::with_capacity(data.len());
    for (i, d) in data.iter().enumerate() {
        let arr = d
            .get("embedding")
            .and_then(|e| e.as_array())
            .ok_or_else(|| fail(format!("proxy data[{i}] missing embedding")))?;
        let mut vec: Vec<f32> = Vec::with_capacity(arr.len());
        for (j, n) in arr.iter().enumerate() {
            let f = n.as_f64().ok_or_else(|| {
                fail(format!("proxy data[{i}] embedding[{j}] is not a number"))
            })?;
            vec.push(f as f32);
        }
        embeddings.push(vec);
    }
    let usage: Option<Usage> = match v.get("usage") {
        None | Some(serde_json::Value::Null) => None,
        Some(u) => Some(
            serde_json::from_value(u.clone())
                .map_err(|e| fail(format!("proxy usage unparsable: {e}")))?,
        ),
    };
    Ok(PostResponse { embeddings, usage })
}

fn load_key() -> Result<String, CfEmbedError> {
    if let Ok(k) = std::env::var("CF_AI_PROXY_KEY") {
        if !k.trim().is_empty() {
            return Ok(k.trim().to_string());
        }
    }
    let home = std::env::var("HOME").map_err(|_| CfEmbedError::failure("HOME is not set"))?;
    let path = format!("{home}/workspace/keys/CF_AI_PROXY_KEY");
    // Bounded (C2): a key file is small; an oversized one is a
    // misconfiguration, not a key.
    let raw = read_file_to_string_capped(Path::new(&path), max_response_bytes()).map_err(|e| {
        CfEmbedError::failure(format!(
            "401 unauthorized: cannot read CF proxy key at {path}: {e}"
        ))
    })?;
    let key = raw.trim().to_string();
    if key.is_empty() {
        return Err(CfEmbedError::failure(
            "401 unauthorized: CF proxy key file is empty",
        ));
    }
    Ok(key)
}

fn load_model_config(path: &Path) -> Result<ModelConfig, CfEmbedError> {
    // Bounded (C2): model.json is a small config file.
    let raw = read_file_to_string_capped(path, max_response_bytes()).map_err(|e| {
        CfEmbedError::usage(format!("cannot read model.json {}: {e}", path.display()))
    })?;
    let cfg: ModelConfig = serde_json::from_str(&raw).map_err(|e| {
        CfEmbedError::usage(format!(
            "model.json {} is not valid JSON: {e}",
            path.display()
        ))
    })?;
    match ALLOWLIST.iter().find(|(m, _)| *m == cfg.model) {
        Some((_, dims)) => {
            if *dims != cfg.dims {
                return Err(CfEmbedError::usage(format!(
                    "model.json dims {} does not match allowlist dims {} for {}",
                    cfg.dims, dims, cfg.model
                )));
            }
        }
        // NOTE: no "400" in this message — a config error must NOT
        // trigger the provider's 400 bisection.
        None => {
            return Err(CfEmbedError::usage(format!(
                "model {} is not in the Cloudflare allowlist",
                cfg.model
            )))
        }
    }
    Ok(cfg)
}

fn read_input(path: &Path) -> Result<Vec<InputLine>, CfEmbedError> {
    // Streamed (C2): the input file holds every chunk to embed and
    // grows with the corpus; a whole-file read doubles peak memory
    // (the items vec already holds all chunks by design, for batching).
    let f = std::fs::File::open(path)
        .map_err(|e| CfEmbedError::usage(format!("cannot read input {}: {e}", path.display())))?;
    let mut out = Vec::new();
    for (lineno, line) in capped_lines(
        BufReader::new(f),
        DEFAULT_MAX_LINE_BYTES,
        &path.display().to_string(),
    )
    .enumerate()
    {
        let line = line.map_err(|e| {
            CfEmbedError::usage(format!("cannot read input {}: {e}", path.display()))
        })?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        // A corrupt chunk line is a runtime failure (exit 1), not a
        // config error: the files were readable, the content is bad.
        let item: InputLine = serde_json::from_str(line).map_err(|e| {
            CfEmbedError::failure(format!(
                "input {} line {}: bad JSON: {e}",
                path.display(),
                lineno + 1
            ))
        })?;
        out.push(item);
    }
    Ok(out)
}

/// Run one invocation. Separated from main() so tests inject a fake post.
/// `allow_egress` is the `--allow-egress` flag; the env var is read
/// inside the gate check (see `etl_schema::egress`).
fn run(
    in_path: &Path,
    out_path: &Path,
    model_path: &Path,
    post: &dyn PostFn,
    allow_egress: bool,
) -> Result<(), CfEmbedError> {
    let cfg = load_model_config(model_path)?;
    let items = read_input(in_path)?;

    let mut out_file = std::fs::File::create(out_path).map_err(|e| {
        CfEmbedError::failure(format!("cannot create output {}: {e}", out_path.display()))
    })?;

    // The egress gate (D5): after local validation (bad model /
    // missing files / unwritable output already failed above, with
    // their own exit codes — the pinned CLI tests require that
    // precedence) and before the first POST. A gated run creates an
    // empty output file but makes zero network calls. Usage (exit 2):
    // the provider classifies it Permanent without bisection, and the
    // message contains no "400".
    if !etl_schema::egress::egress_allowed(allow_egress) {
        return Err(CfEmbedError::usage(
            etl_schema::egress::egress_denied_message("cf-embed", "cloudflare", PROXY_HOST),
        ));
    }
    // Batches receipt (D5): one provenance tuple per batch sent.
    // Fresh every run (cf-embed has no resume): created here, after
    // the gate, so a gated run leaves no batches file.
    let batches_path = format!("{}.batches.jsonl", out_path.display());
    let mut batches_f = std::fs::File::create(&batches_path).map_err(|e| {
        CfEmbedError::failure(format!("cannot create batches file {batches_path}: {e}"))
    })?;

    for (batch_index, batch) in items.chunks(MAX_BATCH).enumerate() {
        let texts: Vec<String> = batch.iter().map(|i| i.text.clone()).collect();
        let resp = post.post(&cfg.model, &texts)?;
        if resp.embeddings.len() != batch.len() {
            return Err(CfEmbedError::failure(format!(
                "proxy returned {} vectors for {} inputs",
                resp.embeddings.len(),
                batch.len()
            )));
        }
        // The batch completed its send: record its tuple now (the
        // tuple claims the send, not the landing — a later line-write
        // failure does not un-send the batch). The config's
        // input_type is `passage` as a label: the proxy takes only
        // {input, model}, and the loader table uses passage for CF.
        let entry = EgressBatch {
            batch_index,
            chunks: batch.len(),
            provenance: BatchProvenance::for_batch(
                "cloudflare",
                &cfg.model,
                "passage",
                &texts,
            ),
        };
        let entry_json = serde_json::to_string(&entry).map_err(|e| {
            CfEmbedError::failure(format!("serialize batches receipt: {e}"))
        })?;
        writeln!(batches_f, "{entry_json}").map_err(|e| {
            CfEmbedError::failure(format!("write batches file {batches_path}: {e}"))
        })?;
        batches_f.flush().map_err(|e| {
            CfEmbedError::failure(format!("flush batches file {batches_path}: {e}"))
        })?;
        for (i, (item, embedding)) in batch.iter().zip(resp.embeddings.iter()).enumerate() {
            if embedding.len() != cfg.dims {
                return Err(CfEmbedError::failure(format!(
                    "proxy vector for chunk {} has length {} but model {} dims is {}",
                    item.chunk_id,
                    embedding.len(),
                    cfg.model,
                    cfg.dims
                )));
            }
            // Batch usage attaches to the FIRST line only (see module docs).
            let usage = if i == 0 { resp.usage.clone() } else { None };
            let line = OutputLine {
                chunk_id: item.chunk_id.clone(),
                model: cfg.model.clone(),
                embedding: embedding.clone(),
                usage,
            };
            let json = serde_json::to_string(&line)
                .map_err(|e| CfEmbedError::failure(format!("serialize output line: {e}")))?;
            writeln!(out_file, "{json}").map_err(|e| {
                CfEmbedError::failure(format!("write output {}: {e}", out_path.display()))
            })?;
        }
    }
    out_file
        .sync_all()
        .map_err(|e| CfEmbedError::failure(format!("sync output {}: {e}", out_path.display())))?;
    batches_f.sync_all().map_err(|e| {
        CfEmbedError::failure(format!("sync batches file {batches_path}: {e}"))
    })?;
    Ok(())
}

/// Batch-embed chunk texts via the lucidota-ai Cloudflare Workers
/// AI proxy. The model.json is WRITTEN BY THE PROVIDER as input
/// (cf-embed never writes it).
#[derive(Debug, Parser)]
#[command(
    name = "cf-embed",
    version,
    about,
    after_help = "Example:\n  cf-embed in.jsonl out.jsonl model.json\n\nKey: CF_AI_PROXY_KEY env, else ~/workspace/keys/CF_AI_PROXY_KEY."
)]
pub struct Args {
    /// Input JSONL: one {"chunk_id","text"} line per chunk.
    pub in_path: PathBuf,
    /// Output JSONL: one {"chunk_id","model","embedding","usage"} line
    /// per chunk, in input order.
    pub out_path: PathBuf,
    /// model.json input: {"model": "<cf model id>", "dims": N}.
    pub model_path: PathBuf,
    /// Per-run opt-in to send chunk text off-box (CHIMNEY 10/10 D5).
    /// Without it (and without CHIMNEY_ALLOW_EGRESS=1) the run fails
    /// closed before the first POST. There is no persistent allow.
    #[arg(long)]
    pub allow_egress: bool,
}

/// CLI entry point shared by the `cf-embed` shim and `chimney cf-embed`.
pub fn run_cli(args: Args) -> ExitCode {
    let key = match load_key() {
        Ok(k) => k,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(e.exit_code());
        }
    };
    let poster = match ReqwestPost::new(key) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(e.exit_code());
        }
    };
    match run(
        &args.in_path,
        &args.out_path,
        &args.model_path,
        &poster,
        args.allow_egress,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            // The error's variant decides the code (Usage → 2,
            // Failure → 1): no substring matching on the message
            // text (B1-residue). The provider classifies both as
            // Permanent; exit 2 additionally signals "do not
            // bisect" (no "400" appears in Usage messages).
            eprintln!("{e}");
            ExitCode::from(e.exit_code())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FakePost {
        dims: usize,
        usage: Option<Usage>,
        calls: AtomicUsize,
        batch_sizes: RefCell<Vec<usize>>,
        fail_with: Option<String>,
    }

    impl FakePost {
        fn ok(dims: usize, usage: Option<Usage>) -> Self {
            FakePost {
                dims,
                usage,
                calls: AtomicUsize::new(0),
                batch_sizes: RefCell::new(Vec::new()),
                fail_with: None,
            }
        }
    }

    impl PostFn for FakePost {
        fn post(&self, _model: &str, texts: &[String]) -> Result<PostResponse, PostError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.batch_sizes.borrow_mut().push(texts.len());
            if let Some(msg) = &self.fail_with {
                return Err(PostError { message: msg.clone() });
            }
            Ok(PostResponse {
                embeddings: vec![vec![0.5f32; self.dims]; texts.len()],
                usage: self.usage.clone(),
            })
        }
    }

    fn tmpdir(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "cf_embed_test_{}_{}_{}",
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

    fn write_model(dir: &Path, model: &str, dims: usize) -> std::path::PathBuf {
        let p = dir.join("model.json");
        std::fs::write(
            &p,
            serde_json::to_string(&serde_json::json!({"model": model, "dims": dims})).unwrap(),
        )
        .unwrap();
        p
    }

    fn write_input(dir: &Path, n: usize) -> std::path::PathBuf {
        let p = dir.join("in.jsonl");
        let mut buf = String::new();
        for i in 0..n {
            buf.push_str(&serde_json::to_string(&serde_json::json!({
                "chunk_id": format!("c{i}"),
                "text": format!("text {i}"),
            })).unwrap());
            buf.push('\n');
        }
        std::fs::write(&p, buf).unwrap();
        p
    }

    fn usage_with(neurons: f64, tokens: u64) -> Usage {
        Usage {
            prompt_tokens: Some(tokens),
            neurons: Some(neurons),
            extra: serde_json::Map::new(),
        }
    }

    #[test]
    fn round_trip_attaches_usage_to_first_line_only() {
        let dir = tmpdir("usage");
        let model = write_model(&dir, "@cf/qwen/qwen3-embedding-0.6b", 1024);
        let input = write_input(&dir, 3);
        let out = dir.join("out.jsonl");
        let post = FakePost::ok(1024, Some(usage_with(0.5, 21)));
        run(&input, &out, &model, &post, true).unwrap();
        assert_eq!(post.calls.load(Ordering::SeqCst), 1);
        let lines: Vec<String> = std::fs::read_to_string(&out)
            .unwrap()
            .lines()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(lines.len(), 3);
        let first: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(first["chunk_id"], "c0");
        assert_eq!(first["model"], "@cf/qwen/qwen3-embedding-0.6b");
        assert_eq!(first["embedding"].as_array().unwrap().len(), 1024);
        assert_eq!(first["usage"]["neurons"], 0.5);
        assert_eq!(first["usage"]["prompt_tokens"], 21);
        // Lines 2-3: usage null (batch usage counted once).
        for line in &lines[1..] {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            assert!(v["usage"].is_null(), "{v}");
        }
    }

    #[test]
    fn batches_split_at_100() {
        let dir = tmpdir("split");
        let model = write_model(&dir, "@cf/baai/bge-m3", 1024);
        let input = write_input(&dir, 250);
        let out = dir.join("out.jsonl");
        let post = FakePost::ok(1024, None);
        run(&input, &out, &model, &post, true).unwrap();
        assert_eq!(post.calls.load(Ordering::SeqCst), 3);
        assert_eq!(*post.batch_sizes.borrow(), vec![100, 100, 50]);
        assert_eq!(std::fs::read_to_string(&out).unwrap().lines().count(), 250);
    }

    #[test]
    fn unknown_model_rejected_without_400() {
        let dir = tmpdir("badmodel");
        let model = write_model(&dir, "@cf/baai/bge-nope", 1024);
        let input = write_input(&dir, 1);
        let out = dir.join("out.jsonl");
        let post = FakePost::ok(1024, None);
        let err = run(&input, &out, &model, &post, true).unwrap_err();
        assert!(matches!(err, CfEmbedError::Usage(_)), "{err}");
        assert_eq!(err.exit_code(), 2);
        assert!(
            err.to_string().contains("not in the Cloudflare allowlist"),
            "{err}"
        );
        assert!(
            !err.to_string().contains("400"),
            "config error must not trigger bisection: {err}"
        );
        assert_eq!(post.calls.load(Ordering::SeqCst), 0, "no call on bad model");
    }

    #[test]
    fn dims_mismatch_in_model_json_rejected() {
        let dir = tmpdir("dims");
        let model = write_model(&dir, "@cf/baai/bge-m3", 768);
        let input = write_input(&dir, 1);
        let out = dir.join("out.jsonl");
        let post = FakePost::ok(1024, None);
        let err = run(&input, &out, &model, &post, true).unwrap_err();
        assert!(matches!(err, CfEmbedError::Usage(_)), "{err}");
        assert_eq!(err.exit_code(), 2);
        assert!(
            err.to_string().contains("does not match allowlist dims"),
            "{err}"
        );
    }

    #[test]
    fn proxy_dims_mismatch_rejected() {
        let dir = tmpdir("proxydims");
        let model = write_model(&dir, "@cf/baai/bge-m3", 1024);
        let input = write_input(&dir, 1);
        let out = dir.join("out.jsonl");
        // Fake returns 7-dim vectors for a 1024-dim model.
        let post = FakePost::ok(7, None);
        let err = run(&input, &out, &model, &post, true).unwrap_err();
        assert!(matches!(err, CfEmbedError::Failure(_)), "{err}");
        assert_eq!(err.exit_code(), 1);
        assert!(err.to_string().contains("has length 7"), "{err}");
    }

    #[test]
    fn post_error_http_scrubs_seeded_secrets() {
        let sk = "sk-proj-abcDEF1234567890ABCDEF1234567890abcdef1234567890";
        let pw = "hunter2-hunter2";
        let body = format!("upstream echoed {sk} and https://u:{pw}@h.example/x");
        let err = PostError::http(400, &body);
        assert!(!err.message.contains(sk), "secret survived: {}", err.message);
        assert!(!err.message.contains(pw), "secret survived: {}", err.message);
        assert!(err.message.contains(etl_scrub::REDACTED), "no redaction: {}", err.message);
        // The classifier still sees the status code.
        assert!(err.message.starts_with("HTTP 400: "), "{}", err.message);
    }

    #[test]
    fn post_error_transport_scrubs() {
        let sk = "sk-proj-abcDEF1234567890ABCDEF1234567890abcdef1234567890";
        let err = PostError::transport(format!("transport failure: dial https://key:{sk}@h/x"));
        assert!(!err.message.contains(sk), "secret survived: {}", err.message);
    }

    #[test]
    fn post_error_passes_through_verbatim() {
        let dir = tmpdir("err");
        let model = write_model(&dir, "@cf/baai/bge-m3", 1024);
        let input = write_input(&dir, 1);
        let out = dir.join("out.jsonl");
        let mut post = FakePost::ok(1024, None);
        post.fail_with = Some("HTTP 400: bad request".to_string());
        let err = run(&input, &out, &model, &post, true).unwrap_err();
        assert!(matches!(err, CfEmbedError::Failure(_)), "{err}");
        assert_eq!(err.exit_code(), 1);
        assert_eq!(err.to_string(), "HTTP 400: bad request");
    }

    #[test]
    fn parse_success_shapes() {
        // qwen3-style: usage with neurons.
        let body = r#"{"data":[{"embedding":[0.1,0.2]}],"usage":{"prompt_tokens":21,"neurons":0.0225,"completion_tokens":0}}"#;
        let r = parse_success(body, 1).unwrap();
        assert_eq!(r.embeddings, vec![vec![0.1f32, 0.2]]);
        let u = r.usage.unwrap();
        assert_eq!(u.prompt_tokens, Some(21));
        assert!((u.neurons.unwrap() - 0.0225).abs() < 1e-9);
        // m3-style: usage null.
        let body = r#"{"data":[{"embedding":[0.1]}],"usage":null}"#;
        let r = parse_success(body, 1).unwrap();
        assert!(r.usage.is_none());
        // Count mismatch.
        let body = r#"{"data":[{"embedding":[0.1]}]}"#;
        assert!(parse_success(body, 2).is_err());
        // Non-numeric component.
        let body = r#"{"data":[{"embedding":["x"]}]}"#;
        assert!(parse_success(body, 1).is_err());
    }

    #[test]
    fn empty_input_writes_empty_output() {
        let dir = tmpdir("empty");
        let model = write_model(&dir, "@cf/baai/bge-m3", 1024);
        let input = dir.join("in.jsonl");
        std::fs::write(&input, "").unwrap();
        let out = dir.join("out.jsonl");
        let post = FakePost::ok(1024, None);
        run(&input, &out, &model, &post, true).unwrap();
        assert_eq!(post.calls.load(Ordering::SeqCst), 0);
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "");
    }

    #[test]
    fn exit_code_is_typed_by_variant() {
        assert_eq!(CfEmbedError::Usage("x".into()).exit_code(), 2);
        assert_eq!(CfEmbedError::Failure("x".into()).exit_code(), 1);
    }

    #[test]
    fn failure_message_containing_config_phrases_still_exits_1() {
        // B1-residue regression: the old substring classifier flipped
        // a failure to exit 2 whenever a provider body echoed one of
        // these phrases. The variant decides now, never the text.
        for phrase in [
            "not in the Cloudflare allowlist",
            "cannot read",
            "not valid JSON",
            "does not match allowlist dims",
        ] {
            let err = CfEmbedError::Failure(format!("HTTP 500: upstream said {phrase}"));
            assert_eq!(err.exit_code(), 1, "{phrase}");
            let err = CfEmbedError::from(PostError {
                message: format!("HTTP 500: upstream said {phrase}"),
            });
            assert_eq!(err.exit_code(), 1, "PostError {phrase}");
        }
    }

    #[test]
    fn post_error_converts_to_failure_exit_1() {
        let err = CfEmbedError::from(PostError {
            message: "HTTP 401: unauthorized".into(),
        });
        assert!(matches!(err, CfEmbedError::Failure(_)));
        assert_eq!(err.exit_code(), 1);
        assert_eq!(err.to_string(), "HTTP 401: unauthorized");
    }

    #[test]
    fn model_config_errors_are_usage_exit_2() {
        let dir = tmpdir("cfgusage");
        // Missing file.
        let err = load_model_config(&dir.join("nope.json")).unwrap_err();
        assert!(matches!(err, CfEmbedError::Usage(_)), "{err}");
        assert_eq!(err.exit_code(), 2);
        // Invalid JSON.
        let bad = dir.join("bad.json");
        std::fs::write(&bad, "{not json").unwrap();
        let err = load_model_config(&bad).unwrap_err();
        assert!(matches!(err, CfEmbedError::Usage(_)), "{err}");
        assert_eq!(err.exit_code(), 2);
        assert!(err.to_string().contains("not valid JSON"), "{err}");
    }

    #[test]
    fn input_read_errors_are_usage_bad_json_is_failure() {
        let dir = tmpdir("inusage");
        // Missing input file: usage (2).
        let err = read_input(&dir.join("nope.jsonl")).unwrap_err();
        assert!(matches!(err, CfEmbedError::Usage(_)), "{err}");
        assert_eq!(err.exit_code(), 2);
        // Bad JSON line: failure (1) — a corrupt chunk, not a config error.
        let bad = dir.join("bad.jsonl");
        std::fs::write(&bad, "{not json\n").unwrap();
        let err = read_input(&bad).unwrap_err();
        assert!(matches!(err, CfEmbedError::Failure(_)), "{err}");
        assert_eq!(err.exit_code(), 1);
    }

    #[test]
    fn unwritable_output_is_failure_exit_1() {
        let dir = tmpdir("outfail");
        let model = write_model(&dir, "@cf/baai/bge-m3", 1024);
        let input = write_input(&dir, 1);
        // Output under a directory that does not exist.
        let out = dir.join("missing-dir").join("out.jsonl");
        let post = FakePost::ok(1024, None);
        let err = run(&input, &out, &model, &post, true).unwrap_err();
        assert!(matches!(err, CfEmbedError::Failure(_)), "{err}");
        assert_eq!(err.exit_code(), 1);
        assert!(err.to_string().contains("cannot create output"), "{err}");
    }

    // -- D5: egress gate + per-batch receipts ----------------------

    #[test]
    fn gate_denies_before_any_post() {
        // D5: no opt-in → Usage (exit 2) with the gate message, and
        // ZERO posts to the fake provider — the gate fires first.
        // The output file is created (before the gate) but stays
        // empty; no batches file is created at all (after the gate).
        // Precondition: the ambient environment must not set
        // CHIMNEY_ALLOW_EGRESS (no test in this workspace sets it).
        let dir = tmpdir("gate");
        let model = write_model(&dir, "@cf/baai/bge-m3", 1024);
        let input = write_input(&dir, 3);
        let out = dir.join("out.jsonl");
        let post = FakePost::ok(1024, None);
        let err = run(&input, &out, &model, &post, false).unwrap_err();
        assert!(matches!(err, CfEmbedError::Usage(_)), "{err}");
        assert_eq!(err.exit_code(), 2);
        let msg = err.to_string();
        assert!(msg.contains("egress not allowed"), "{msg}");
        assert!(msg.contains("lucidota-ai.cutecity.workers.dev"), "{msg}");
        assert!(msg.contains("Fix: "), "{msg}");
        assert!(msg.contains("--allow-egress"), "{msg}");
        assert!(!msg.contains("400"), "gate message must not trigger bisection: {msg}");
        assert_eq!(post.calls.load(Ordering::SeqCst), 0, "zero provider calls");
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "");
        assert!(!dir.join("out.jsonl.batches.jsonl").exists());
    }

    #[test]
    fn batches_file_records_one_tuple_per_batch() {
        // D5: 250 inputs → 3 batches (100/100/50); the batches file
        // carries one tuple per batch, with the canonical shape and
        // a content hash recomputable from the input texts.
        let dir = tmpdir("batches");
        let model = write_model(&dir, "@cf/baai/bge-m3", 1024);
        let input = write_input(&dir, 250);
        let out = dir.join("out.jsonl");
        let post = FakePost::ok(1024, None);
        run(&input, &out, &model, &post, true).unwrap();
        assert_eq!(post.calls.load(Ordering::SeqCst), 3);
        let batches_path = dir.join("out.jsonl.batches.jsonl");
        let text = std::fs::read_to_string(&batches_path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        let expected_sizes = [100usize, 100, 50];
        for (i, line) in lines.iter().enumerate() {
            let entry: EgressBatch = serde_json::from_str(line).unwrap();
            assert_eq!(entry.batch_index, i);
            assert_eq!(entry.chunks, expected_sizes[i]);
            assert_eq!(entry.provenance.provider, "cloudflare");
            assert_eq!(entry.provenance.model, "@cf/baai/bge-m3");
            assert_eq!(
                entry.provenance.config,
                "@cf/baai/bge-m3/passage/float32"
            );
            // The content hash recomputes from the batch's input
            // texts (write_input writes "text {i}" for chunk c{i}).
            let start = i * 100;
            let texts: Vec<String> = (start..start + expected_sizes[i])
                .map(|n| format!("text {n}"))
                .collect();
            assert_eq!(
                entry.provenance.content_hash,
                etl_schema::egress::batch_content_hash(&texts),
                "batch {i} content hash must recompute from its texts"
            );
        }
    }

    #[test]
    fn failed_batch_leaves_completed_batches_receipts() {
        // D5: a batch that fails the run still leaves the earlier
        // batches' tuples in the batches file (progressive receipt).
        let dir = tmpdir("partial");
        let model = write_model(&dir, "@cf/baai/bge-m3", 1024);
        let input = write_input(&dir, 150);
        let out = dir.join("out.jsonl");
        // Fail on the SECOND post only: wrap the fake in a
        // fail-after-one post.
        struct FailSecond {
            inner: FakePost,
        }
        impl PostFn for FailSecond {
            fn post(&self, m: &str, texts: &[String]) -> Result<PostResponse, PostError> {
                if self.inner.calls.load(Ordering::SeqCst) >= 1 {
                    self.inner.calls.fetch_add(1, Ordering::SeqCst);
                    return Err(PostError {
                        message: "HTTP 500: boom".to_string(),
                    });
                }
                self.inner.post(m, texts)
            }
        }
        let post = FailSecond {
            inner: FakePost::ok(1024, None),
        };
        let err = run(&input, &out, &model, &post, true).unwrap_err();
        assert!(matches!(err, CfEmbedError::Failure(_)), "{err}");
        let text =
            std::fs::read_to_string(dir.join("out.jsonl.batches.jsonl")).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 1, "only the completed batch is receipted");
        let entry: EgressBatch = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(entry.batch_index, 0);
        assert_eq!(entry.chunks, 100);
    }
}
