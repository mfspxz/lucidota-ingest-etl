//! `chimney plan` — dry-run blast-radius preview (CHIMNEY 10/10 B4).
//!
//! Takes the same args as a real `chimney ingest` run and prints what
//! WOULD happen, without touching data or the network:
//!
//! - files to ingest (count + total bytes) and a chunk estimate —
//!   computed with the REAL walk rules, normalizer, and chunker from
//!   `ingest-etl`, so the estimate cannot drift from the run
//! - provider + model + dims + config string, resolved from the
//!   loader's canonical `provider_table`
//!   (`etl-load-embeddings/src/config.rs`)
//! - egress estimate: bytes of chunk text that would leave the box +
//!   the destination endpoint host (per-provider table below, pinned
//!   to the embed crates' URL constants) + whether the run's egress
//!   gate applies (CHIMNEY 10/10 D5): the plan shows what WOULD
//!   leave, the gate asks permission — the two agree by construction
//!   (same embed-mode rule: `--no-embed` or `--embeddings-file` means
//!   zero egress and no gate; anything else means egress and a
//!   REQUIRED gate)
//! - the contracts that would gate the run (the full ingest-run set
//!   from etl-schema, 11 contracts) +
//!   freeze status, loaded from `etl-schema`'s shipped YAMLs
//! - existing-state summary if `--db` is given (READ-ONLY: embedded
//!   vs blocked counts, same queries the loader's checks/drain use)
//! - the run-id that would be used (same formula as `ingest`)
//! - if `--config` is given, the file is validated via `etl-lint`
//!   and a bad config fails closed with a `Fix:` line
//!
//! Guarantees (pinned by `tests/plan.rs`):
//! - ZERO writes: no file, directory, or DB row is created or
//!   modified anywhere (the out dir is NOT created; the DB is opened
//!   `SQLITE_OPEN_READ_ONLY` + `PRAGMA query_only`).
//! - ZERO network: this module never dials anything — it does not
//!   link a network client and never spawns a subprocess. The
//!   `--endpoint-override` flag exists so a test can point the
//!   reported endpoint at `127.0.0.1:1` and prove the plan still
//!   succeeds; it only changes the DISPLAYED host.
//!
//! Exit codes: 0 valid plan, 1 plan failed (bad corpus / bad config /
//! unreadable DB / broken shipped contract), 2 usage (clap errors,
//! unknown provider/model, unparseable `--endpoint-override`).

use clap::Parser;
use etl_lint::{analyze_config, FindingKind};
use etl_load_embeddings::config::{lookup_provider, lookup_provider_by_model, ProviderEntry};
use ingest_etl::ingest_stages::{
    chunk_text, collect_files, normalize_text, CHUNK_OVERLAP, CHUNK_SIZE, MAX_FILE_BYTES,
    MAX_WALK_RECORDS,
};
use rusqlite::OpenFlags;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Dry-run preview of an ingest run: what WOULD happen, without
/// touching data or the network.
///
/// Example: chimney plan --corpus diogenes --root ./corpus --out ./out --provider nvidia
#[derive(Debug, Parser)]
#[command(
    name = "plan",
    version,
    about,
    after_help = "Example:\n  chimney plan --corpus diogenes --root ./corpus --out ./out --provider nvidia\n\nPlan never writes and never dials the network: the out dir is not\ncreated, a --db is opened read-only, and the reported endpoint host\nis display-only (see --endpoint-override)."
)]
pub struct PlanArgs {
    /// Corpus name (recorded in receipts and run-params).
    #[arg(long)]
    pub corpus: String,

    /// Corpus root directory to walk.
    #[arg(long)]
    pub root: PathBuf,

    /// Output directory the real run would write to (plan does NOT
    /// create it).
    #[arg(long)]
    pub out: PathBuf,

    /// Skip the embed stage entirely.
    #[arg(long)]
    pub no_embed: bool,

    /// Select the canonical table row by provider key
    /// (gemini, mistral, cohere, nvidia, cloudflare). Default: nvidia.
    /// Conflicts with --model (same rule as etl-load-embeddings).
    #[arg(long, conflicts_with = "model")]
    pub provider: Option<String>,

    /// Select by exact model string, or `auto` to probe for a
    /// servable model at run time (plan assumes the provider-table
    /// default for `auto`). Default: auto.
    #[arg(long)]
    pub model: Option<String>,

    /// Max file bytes ingested per file (larger files are skipped).
    #[arg(long, default_value_t = MAX_FILE_BYTES)]
    pub max_file_bytes: u64,

    /// Run id (default: derived deterministically from the run
    /// inputs, same formula as `chimney ingest` —
    /// `ingest::derive_run_id`; same inputs → same run-id).
    #[arg(long)]
    pub run_id: Option<String>,

    /// Seed for any nondeterminism on the run path (default 0,
    /// same meaning as `chimney ingest --seed`). Included in the
    /// predicted run-id, so a plan with --seed N predicts the
    /// run-id of an ingest run with --seed N.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,

    /// Extra directories to exclude from the walk, comma-separated.
    #[arg(long)]
    pub exclude_dir: Option<String>,

    /// Pre-computed embeddings file to attach instead of embedding
    /// (no provider call, zero egress).
    #[arg(long)]
    pub embeddings_file: Option<PathBuf>,

    /// Working-copy SQLite DB to summarize (read-only): embedded vs
    /// blocked counts. The DB is never written.
    #[arg(long)]
    pub db: Option<PathBuf>,

    /// Config file to validate via etl-lint before planning; any
    /// finding fails the plan closed with a Fix line.
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Display-only endpoint override: the host shown as the egress
    /// destination (e.g. http://127.0.0.1:1/embeddings). Plan never
    /// dials it — this exists to preview a custom endpoint and to
    /// prove zero-network in tests.
    #[arg(long)]
    pub endpoint_override: Option<String>,
}

/// Endpoint host per provider. Source (pinned, not invented):
/// - nvidia: `BASE` in `nv-embed/src/lib.rs`
/// - gemini/mistral/cohere: `Provider::new` URLs in
///   `fb-embed/src/lib.rs`
/// - cloudflare: `PROXY_URL` in `cf-embed/src/lib.rs`
///
/// These are private constants in their crates, so plan carries this
/// table and `tests/plan.rs` pins the literal hosts. If an embed
/// crate moves its endpoint, this table must move with it.
fn endpoint_host(provider: &str) -> Option<&'static str> {
    Some(match provider {
        "nvidia" => "integrate.api.nvidia.com",
        "gemini" => "generativelanguage.googleapis.com",
        "mistral" => "api.mistral.ai",
        "cohere" => "api.cohere.com",
        "cloudflare" => "lucidota-ai.cutecity.workers.dev",
        _ => return None,
    })
}

/// Host (with optional port) from a URL-ish override: strip the
/// scheme and everything after the first `/`. `None` when the value
/// has no usable host part.
fn host_of_override(value: &str) -> Option<String> {
    let rest = match value.split_once("://") {
        Some((_, r)) => r,
        None => value,
    };
    let host = rest.split('/').next().unwrap_or("");
    let host = host.trim();
    if host.is_empty() {
        None
    } else {
        Some(host.to_string())
    }
}

struct WalkStats {
    files: usize,
    total_bytes: u64,
    skipped_too_large: usize,
    skipped_non_utf8: usize,
    chunks: usize,
    chunk_text_bytes: u64,
}

/// Walk + chunk-estimate. Reads every ingestible file (bounded by
/// `max_file_bytes`, same bound as the real run) and runs the REAL
/// normalizer + scrubber + chunker over it, so the chunk count and
/// the egress byte count are the run's own numbers, not a formula.
/// Read-only: no file is created, modified, or deleted.
fn walk_and_chunk(
    root: &Path,
    max_file_bytes: u64,
    extra_exclude: &[String],
) -> Result<WalkStats, String> {
    let mut files = Vec::new();
    collect_files(root, &mut files, extra_exclude)
        .map_err(|e| format!("walk failed: {e}"))?;
    if files.len() > MAX_WALK_RECORDS {
        return Err(format!(
            "corpus has {} files (walk cap is {MAX_WALK_RECORDS}) — the run would fail its walk check",
            files.len()
        ));
    }
    let mut stats = WalkStats {
        files: 0,
        total_bytes: 0,
        skipped_too_large: 0,
        skipped_non_utf8: 0,
        chunks: 0,
        chunk_text_bytes: 0,
    };
    for f in files {
        let meta = std::fs::metadata(&f)
            .map_err(|e| format!("stat {}: {e}", f.display()))?;
        let size = meta.len();
        if size > max_file_bytes {
            stats.skipped_too_large += 1;
            continue;
        }
        let bytes = std::fs::read(&f)
            .map_err(|e| format!("read {}: {e}", f.display()))?;
        let text = match String::from_utf8(bytes) {
            Ok(t) => t,
            Err(_) => {
                stats.skipped_non_utf8 += 1;
                continue;
            }
        };
        stats.files += 1;
        stats.total_bytes += size;
        // Same pipeline as NormalizeStage + ChunkStage: normalize,
        // secret-scrub, then the real paragraph-boundary chunker.
        let norm = normalize_text(&text);
        let norm = etl_scrub::scrub(&norm);
        for c in chunk_text(&norm, CHUNK_SIZE, CHUNK_OVERLAP) {
            stats.chunks += 1;
            stats.chunk_text_bytes += c.text.len() as u64;
        }
    }
    Ok(stats)
}

/// Existing-state summary, READ-ONLY. Same queries the loader uses:
/// embedded = `count(*) FROM embeddings` (checks.rs);
/// blocked = embed tasks in state 'blocked' (drain.rs).
/// The connection is opened read-only and `query_only` is set, so no
/// write is possible even by accident. A missing table fails closed:
/// the DB does not have the loader schema.
fn db_summary(db_path: &Path) -> Result<(i64, i64), String> {
    if !db_path.is_file() {
        return Err(format!(
            "db path does not exist or is not a file: {} Fix: pass an existing --db path",
            db_path.display()
        ));
    }
    let conn = rusqlite::Connection::open_with_flags(db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| format!("cannot open db {} read-only: {e}", db_path.display()))?;
    conn.execute_batch("PRAGMA query_only = ON")
        .map_err(|e| format!("cannot set query_only on {}: {e}", db_path.display()))?;
    let embedded: i64 = conn
        .query_row("SELECT count(*) FROM embeddings", [], |r| r.get(0))
        .map_err(|e| {
            format!(
                "db {} has no embeddings table ({e}) Fix: point --db at a DB with the loader schema",
                db_path.display()
            )
        })?;
    let blocked: i64 = conn
        .query_row(
            "SELECT count(*) FROM tasks WHERE operation='embed' AND state='blocked'",
            [],
            |r| r.get(0),
        )
        .map_err(|e| {
            format!(
                "db {} has no tasks table ({e}) Fix: point --db at a DB with the loader schema",
                db_path.display()
            )
        })?;
    Ok((embedded, blocked))
}

/// One-line fix for each lint finding kind (B3-style `Fix:` line).
fn fix_for(kind: FindingKind) -> &'static str {
    match kind {
        FindingKind::UnknownKey => {
            "remove or rename the key; valid keys live in the load/fallback/pipeline/sources sections"
        }
        FindingKind::MissingField => "add the missing required field to the config",
        FindingKind::UnresolvedPath => "point the path at an existing file or directory",
        FindingKind::InvalidProvider => {
            "use a provider from the provider table: nvidia, gemini, mistral, cohere, or cloudflare"
        }
        FindingKind::InvalidModel => {
            "use a model from the canonical provider table (etl-load-embeddings provider_table)"
        }
        FindingKind::BadValue => {
            "correct the value (type, range, or model/config/dims agreement)"
        }
        FindingKind::ParseError => "repair the syntax error at the reported location",
        FindingKind::Unreadable => {
            "check the path exists and has a .toml, .yaml, .yml, or .json extension"
        }
        FindingKind::SecretValue => {
            "remove the secret value; reference credentials by name, never by value"
        }
        FindingKind::InvalidKind => {
            "use a known source kind: directory, file, or http"
        }
    }
}

fn fail(msg: &str) -> ExitCode {
    eprintln!("error: {}", etl_scrub::scrub(msg));
    ExitCode::from(1)
}

fn usage(msg: &str) -> ExitCode {
    eprintln!("error: {}", etl_scrub::scrub(msg));
    ExitCode::from(2)
}

pub fn run_plan(args: PlanArgs) -> ExitCode {
    let PlanArgs {
        corpus,
        root,
        out,
        no_embed,
        provider,
        model,
        max_file_bytes,
        run_id: run_id_arg,
        seed,
        exclude_dir,
        embeddings_file,
        db,
        config,
        endpoint_override,
    } = args;

    // Config first: a bad config fails the plan before any corpus
    // work (fail closed, with a Fix line per finding).
    if let Some(cfg) = &config {
        let findings = analyze_config(cfg);
        if !findings.is_empty() {
            eprintln!(
                "error: config {} failed validation ({} finding{}):",
                cfg.display(),
                findings.len(),
                if findings.len() == 1 { "" } else { "s" }
            );
            for f in &findings {
                eprintln!("  {}", etl_scrub::scrub(&f.render()));
                eprintln!("  Fix: {}", fix_for(f.kind));
            }
            return ExitCode::from(1);
        }
    }

    if !root.is_dir() {
        return fail(&format!(
            "root is not a directory: {} Fix: pass an existing corpus directory with --root",
            root.display()
        ));
    }

    // Provider/model resolution — same rules as the loader CLI:
    // --provider picks the first table row for the provider,
    // --model picks by exact model string, `auto` (or neither flag)
    // means the provider-table default for the provider.
    // --provider + --model together is rejected by clap
    // (`conflicts_with`), so the arms below are exhaustive.
    let requested_model = model.clone().unwrap_or_else(|| "auto".to_string());
    let entry: ProviderEntry = if let Some(p) = &provider {
        match lookup_provider(p) {
            Some(e) => e,
            None => {
                return usage(&format!(
                    "unknown provider: {p} Fix: use a provider from the provider table: nvidia, gemini, mistral, cohere, or cloudflare"
                ));
            }
        }
    } else if requested_model == "auto" {
        // The nvidia default is compiled into the provider table, so
        // this lookup cannot fail in practice — but a missing default
        // is a usage error (C9), never a panic.
        match lookup_provider("nvidia") {
            Some(e) => e,
            None => {
                return usage(
                    "provider table is missing the nvidia default Fix: rebuild with the provider table intact (nvidia/nemotron-3.5-embed-1b is the compiled-in default)",
                );
            }
        }
    } else {
        match lookup_provider_by_model(&requested_model) {
            Some(e) => e,
            None => {
                return usage(&format!(
                    "unknown model (not in provider table): {} Fix: use a model from the provider table (e.g. nvidia/nemotron-3.5-embed-1b) or pass --provider <name>",
                    requested_model
                ));
            }
        }
    };

    // Egress destination: override wins (display-only), else the
    // provider's endpoint host. An override with no host part is a
    // usage error.
    let host = match &endpoint_override {
        Some(o) => match host_of_override(o) {
            Some(h) => h,
            None => {
                return usage(&format!(
                    "unparseable --endpoint-override: {o} Fix: pass a URL such as http://127.0.0.1:1/embeddings"
                ));
            }
        },
        // Every provider-table row has a known endpoint host, so this
        // lookup cannot fail in practice — but a hostless row is a
        // usage error (C9), never a panic.
        None => match endpoint_host(&entry.provider) {
            Some(h) => h.to_string(),
            None => {
                return usage(&format!(
                    "provider table row for {} has no known endpoint host Fix: pass --endpoint-override with a URL such as http://127.0.0.1:1/embeddings",
                    entry.provider
                ));
            }
        },
    };

    // Contracts that would gate the run, from the shipped YAMLs —
    // never hardcoded versions. A broken shipped contract fails
    // closed, same as the real run's ChunkStage/LoadStage gates.
    // D2: the full ingest-run set (11), not just chunk + manifest.
    let contracts = match etl_schema::ingest_run_contracts() {
        Ok(c) => c,
        Err(e) => {
            return fail(&format!("shipped ingest-run contracts unusable: {e}"));
        }
    };

    // Existing state (read-only). Fail closed on a bad DB rather
    // than silently omitting the summary.
    let state = match &db {
        Some(p) => match db_summary(p) {
            Ok(s) => Some((p.clone(), s)),
            Err(e) => return fail(&e),
        },
        None => None,
    };

    let extra_exclude: Vec<String> = exclude_dir
        .as_deref()
        .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
        .unwrap_or_default();

    let stats = match walk_and_chunk(&root, max_file_bytes, &extra_exclude) {
        Ok(s) => s,
        Err(e) => return fail(&e),
    };
    if stats.files + stats.skipped_too_large + stats.skipped_non_utf8 == 0 {
        return fail(&format!(
            "no files found under root: {} Fix: point --root at a corpus directory containing files",
            root.display()
        ));
    }

    // Same run-id formula as `ingest` (D1): explicit --run-id,
    // else `ingest::derive_run_id` over the same inputs the real
    // run would see. The model hashed is the one the equivalent
    // ingest run would use: with --provider, the resolved table
    // model; otherwise the requested model string (`auto` by
    // default — the same string ingest hashes). A derivation
    // failure fails the plan (exit 1), never a timestamp fallback.
    let model_for_id: &str = if provider.is_some() {
        &entry.model
    } else {
        &requested_model
    };
    let run_id = match run_id_arg {
        Some(id) => id,
        None => match ingest::derive_run_id(&ingest::RunIdInputs {
            corpus: &corpus,
            root: &root,
            extra_exclude: &extra_exclude,
            max_file_bytes,
            no_embed,
            model: model_for_id,
            embeddings_file: embeddings_file.as_deref(),
            seed,
        }) {
            Ok(id) => id,
            Err(e) => {
                return fail(&format!(
                    "cannot derive run-id from corpus {}: {e} Fix: check the corpus directory is readable, or pass an explicit --run-id",
                    root.display()
                ));
            }
        },
    };

    let embed_mode = if no_embed {
        "disabled (--no-embed)".to_string()
    } else if let Some(f) = &embeddings_file {
        format!("pre-computed embeddings from {} (no provider call)", f.display())
    } else {
        let auto_note = if requested_model == "auto" {
            " (requested: auto — probe at run time; plan assumes the provider-table default)"
        } else {
            ""
        };
        format!(
            "enabled — provider {}, model {}{}, dims {}, config {}",
            entry.provider, entry.model, auto_note, entry.dims, entry.config
        )
    };
    let egress = if no_embed || embeddings_file.is_some() {
        "0 bytes (no embedding)".to_string()
    } else {
        format!(
            "{} bytes of chunk text would leave the box -> {host}",
            stats.chunk_text_bytes
        )
    };
    // D5: the gate and the plan agree by construction — same
    // embed-mode rule as the egress line above (and as `ingest`'s
    // gate: `needs_egress = !no_embed && embeddings_file.is_none()`).
    // The plan shows what WOULD leave; the gate asks permission.
    let gate = if no_embed || embeddings_file.is_some() {
        "not required (no chunk text leaves the box)".to_string()
    } else {
        "REQUIRED — the run fails closed without --allow-egress (or CHIMNEY_ALLOW_EGRESS=1 for the run)".to_string()
    };

    // Scrubbed at print time (C1): run ids, corpus names, and paths
    // are operator-supplied strings and can carry a secret. The
    // contracts line lists every ingest-run contract, comma-
    // separated, in registry (alphabetical) order.
    let contracts_line = contracts
        .iter()
        .map(|c| {
            format!(
                "{} v{} ({})",
                c.name,
                c.version,
                if c.freeze { "frozen" } else { "not frozen" }
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let mut out_text = format!(
        "[plan] CHIMNEY dry run — nothing will be written, nothing leaves the box\n\
         run-id: {run_id}\n\
         corpus: {corpus}\n\
         root: {}\n\
         out: {}\n\
         files: {} to ingest ({} bytes total); skipped: {} too_large, {} non_utf8\n\
         chunks: {} (estimate — same chunker as the run: {CHUNK_SIZE} chars / {CHUNK_OVERLAP} overlap)\n\
         embed: {embed_mode}\n\
         egress: {egress}\n\
         egress gate: {gate}\n\
         contracts: {contracts_line}\n",
        root.display(),
        out.display(),
        stats.files,
        stats.total_bytes,
        stats.skipped_too_large,
        stats.skipped_non_utf8,
        stats.chunks,
    );
    if let Some((p, (embedded, blocked))) = &state {
        out_text.push_str(&format!(
            "state: db {}: embedded {embedded}, blocked {blocked}\n",
            p.display()
        ));
    }
    if let Some(cfg) = &config {
        out_text.push_str(&format!("config: {} OK (0 findings)\n", cfg.display()));
    }
    print!("{}", etl_scrub::scrub(&out_text));
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn override_host_parsing() {
        assert_eq!(
            host_of_override("http://127.0.0.1:1/embeddings").as_deref(),
            Some("127.0.0.1:1")
        );
        assert_eq!(
            host_of_override("https://example.com:8443/a/b").as_deref(),
            Some("example.com:8443")
        );
        assert_eq!(host_of_override("plain-host").as_deref(), Some("plain-host"));
        assert_eq!(host_of_override("http://").as_deref(), None);
        assert_eq!(host_of_override("").as_deref(), None);
    }

    #[test]
    fn every_table_provider_has_an_endpoint_host() {
        for e in etl_load_embeddings::config::provider_table() {
            assert!(
                endpoint_host(&e.provider).is_some(),
                "provider {} has no endpoint host in the plan table",
                e.provider
            );
        }
    }

    #[test]
    fn every_finding_kind_has_a_fix_line() {
        for kind in [
            FindingKind::UnknownKey,
            FindingKind::MissingField,
            FindingKind::UnresolvedPath,
            FindingKind::InvalidProvider,
            FindingKind::InvalidModel,
            FindingKind::BadValue,
            FindingKind::ParseError,
            FindingKind::Unreadable,
        ] {
            assert!(!fix_for(kind).is_empty(), "{kind:?} has no Fix text");
        }
    }
}
