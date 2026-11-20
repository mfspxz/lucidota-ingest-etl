//! Manifest-only TINSEL sources (CHIMNEY 10/10 lane E7 — the Airbyte
//! steal, R1 §5 steal #8: 514/690 Airbyte connectors are YAML, not
//! code).
//!
//! A source is a declarative YAML manifest; the engine in this crate
//! is shared and generic. **Per-source code is forbidden**: a new
//! source is added by writing YAML only, pinned by the test
//! `yaml_only_new_source_needs_no_rust` (a source defined purely as a
//! YAML string fetches end to end through the shared engine).
//!
//! # Manifest schema
//!
//! ```yaml
//! version: 1
//! name: corpus-md
//! kind: directory            # directory | file | http
//! location: corpus/          # path (directory/file) or URL (http)
//! schedule: daily            # once | hourly | daily | weekly
//! auth_ref: null             # credential NAME only, never a value
//! options:
//!   include_extensions: [md] # directory only
//!   exclude_dirs: [.git]     # directory only
//!   max_depth: 8             # directory only, default 64 (u1)
//!   timeout_secs: 30         # http only, default 30
//!   max_bytes: 2097152       # per-item cap; defaults: 2 MiB local,
//!                            # 64 MiB http (house caps, see below)
//! output:
//!   dataset: chimney-corpus
//!   contract:                # etl-schema contract, by name+version
//!     name: file
//!     version: 1.0.0
//! ```
//!
//! Parsing is strict (C6 pattern): every struct is
//! `#[serde(deny_unknown_fields)]`, so a typo is an error, never a
//! silent ignore. Validation has two layers, both fail-closed:
//!
//! * [`parse_manifest_text`] — strict parse + secret scan.
//! * [`lint_manifest_text`] — etl-lint-style static analysis reusing
//!   [`etl_lint::Finding`]/[`etl_lint::FindingKind`] (no second
//!   finding system): unknown keys, missing fields, unknown kinds,
//!   unresolved paths, unresolvable contract refs, bad auth refs,
//!   options that do not apply to the kind, and secret-shaped values.
//!   Every finding kind maps to a Fix line via [`fix_for`] (the
//!   chimney `plan.rs` pattern); [`format_findings`] renders
//!   finding + Fix lines.
//!
//! # Auth
//!
//! `auth_ref` names a credential; the engine never sees a value
//! except the one the *caller* hands back when the engine asks by
//! name ([`fetch`] takes a resolver closure). A manifest containing
//! a secret-shaped value anywhere — including inside `auth_ref`
//! itself or a URL password — fails validation (patterns reused
//! from `etl-scrub`, the single secret-shape authority).
//!
//! # Engine
//!
//! [`fetch`] dispatches on [`SourceKind`] only — there is no
//! per-source branch anywhere. `directory` mirrors the u1
//! SourceDiscovery walk exactly
//! (`assemblies/etl-wire-phase-3/src/u1.rs`: sorted entries, symlinks
//! skipped, exact-name dir excludes, exact extension match, files at
//! depth `<= max_depth`, empty `include_extensions` yields zero
//! sources). `file` reads one file. `http` GETs the endpoint; it
//! requires [`FetchOptions::allow_egress`] (D5 doctrine — callers
//! resolve the decision with `etl_schema::egress_allowed(flag)` and
//! pass the result; the engine reads no environment itself).
//!
//! Reads are bounded ([`etl_bounded_io`]): per-item default caps are
//! the house numbers — 2 MiB for local files (ingest
//! `MAX_FILE_BYTES`) and 64 MiB for HTTP bodies
//! (`DEFAULT_MAX_PROVIDER_BYTES`) — overridable per manifest via
//! `options.max_bytes`.
//!
//! # Config-system note
//!
//! etl-lint's config format (load/fallback/pipeline sections) does
//! not cover sources, so sources get this crate instead of a second
//! config system: the manifest reuses etl-lint's finding machinery,
//! and etl-lint gained a `[sources]` section (see [`SourcesConfig`])
//! so a pipeline config can list the manifests it runs.

use etl_lint::{Finding, FindingKind};
use serde::{Deserialize, Serialize};
use sha2::Digest;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The only manifest version this crate understands.
pub const MANIFEST_VERSION: u32 = 1;

/// Max manifest input size (bytes). Mirrors
/// [`etl_lint::MAX_CONFIG_BYTES`]: one cap for config-shaped input.
pub const MAX_MANIFEST_BYTES: usize = 16 * 1024 * 1024;

/// Default `max_depth` for `directory` sources: u1's
/// `ScanConfig::default`.
pub const DEFAULT_MAX_DEPTH: usize = 64;

/// Default HTTP timeout (seconds) for `http` sources.
pub const DEFAULT_TIMEOUT_SECS: u64 = 30;

/// Default per-item byte cap for local (`directory`/`file`) reads:
/// the ingest `MAX_FILE_BYTES` bound (2 MiB).
pub const DEFAULT_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Default per-item byte cap for `http` reads: the bounded-IO
/// `DEFAULT_MAX_PROVIDER_BYTES` cap (64 MiB).
pub const DEFAULT_MAX_HTTP_BYTES: u64 = 64 * 1024 * 1024;

/// The known source kinds.
pub const KNOWN_KINDS: &[&str] = &["directory", "file", "http"];

/// The known schedules.
pub const KNOWN_SCHEDULES: &[&str] = &["once", "hourly", "daily", "weekly"];

// ---------------------------------------------------------------------------
// Schema
// ---------------------------------------------------------------------------

/// A source kind. The engine dispatches on this enum only — adding a
/// kind is an engine change, adding a *source* is YAML only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SourceKind {
    /// Walk a directory tree (u1 semantics).
    Directory,
    /// Read one file.
    File,
    /// GET an HTTP(S) endpoint.
    Http,
}

impl SourceKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            SourceKind::Directory => "directory",
            SourceKind::File => "file",
            SourceKind::Http => "http",
        }
    }
}

/// Fetch cadence. Recorded on the manifest for the scheduler; the
/// engine fetches on demand and does not itself schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Schedule {
    Once,
    Hourly,
    Daily,
    Weekly,
}

impl Schedule {
    pub fn as_str(&self) -> &'static str {
        match self {
            Schedule::Once => "once",
            Schedule::Hourly => "hourly",
            Schedule::Daily => "daily",
            Schedule::Weekly => "weekly",
        }
    }
}

/// A `{name, version}` reference to an etl-schema contract. This is
/// deliberately a separate struct from `etl_schema::ContractRef`:
/// the manifest schema is strict (`deny_unknown_fields`) and the
/// etl-schema type is E9-owned this round — see
/// [`ContractRef::to_schema_ref`]. The lint validates the ref
/// against the shipped registry (`etl_schema::all_contracts`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContractRef {
    pub name: String,
    pub version: String,
}

impl ContractRef {
    /// Convert to the etl-schema reference type.
    pub fn to_schema_ref(&self) -> etl_schema::ContractRef {
        etl_schema::ContractRef {
            name: self.name.clone(),
            version: self.version.clone(),
        }
    }
}

/// Kind-specific options. Every field is optional with a documented
/// default; the lint rejects options that do not apply to the
/// manifest's kind (strictness, C6 pattern).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceOptions {
    /// `directory` only: file extensions to include, bare (no leading
    /// dot), exact match. Empty means zero sources (u1 semantics) —
    /// the lint refuses a directory manifest without at least one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub include_extensions: Vec<String>,
    /// `directory` only: directory names to skip, exact match.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude_dirs: Vec<String>,
    /// `directory` only: deepest file depth, root files at depth 0.
    /// Default [`DEFAULT_MAX_DEPTH`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<usize>,
    /// `http` only: request timeout. Default
    /// [`DEFAULT_TIMEOUT_SECS`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    /// Per-item byte cap. Defaults: [`DEFAULT_MAX_FILE_BYTES`] local,
    /// [`DEFAULT_MAX_HTTP_BYTES`] http.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<u64>,
}

/// Where a source's output lands: a dataset name plus the contract
/// governing its records, referenced by name+version.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputSpec {
    pub dataset: String,
    pub contract: ContractRef,
}

/// One TINSEL source, as a declarative YAML manifest. Strict:
/// unknown fields are a parse error at every level.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceManifest {
    /// Must be [`MANIFEST_VERSION`].
    pub version: u32,
    /// Source name: `[A-Za-z0-9][A-Za-z0-9_-]*`, max 64 chars.
    pub name: String,
    pub kind: SourceKind,
    /// Location: a path for `directory`/`file` (relative paths
    /// resolve against the manifest file's parent), a URL for `http`.
    pub location: String,
    pub schedule: Schedule,
    /// Credential reference BY NAME (a vault/key name), never a
    /// value. `None` means the source needs no credentials.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_ref: Option<String>,
    #[serde(default)]
    pub options: SourceOptions,
    pub output: OutputSpec,
}

/// The `[sources]` section of a pipeline config: the manifests a run
/// loads. etl-lint's `SOURCES_KEYS` table mirrors this struct and is
/// drift-tested against it (same pattern as load/fallback/pipeline).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourcesConfig {
    /// Source manifest paths, relative to the config file.
    pub manifests: Vec<PathBuf>,
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// A manifest failed to load or validate. Every variant's message
/// carries a `Fix:` (the etl-bounded-io pattern).
#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("cannot read manifest {path}: {source} Fix: check the path exists and is readable")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("manifest {path} is too large: {size} bytes (max {MAX_MANIFEST_BYTES}) Fix: split the source definition into smaller manifests")]
    TooLarge { path: String, size: u64 },
    #[error("manifest {path} must be YAML (.yaml or .yml) Fix: rename the file with a .yaml extension")]
    BadExtension { path: String },
    #[error("manifest failed validation ({count} finding{s}):\n{rendered}")]
    Invalid {
        count: usize,
        s: &'static str,
        rendered: String,
    },
    #[error("manifest is not valid YAML: {detail} Fix: repair the syntax error at the reported location")]
    Parse { detail: String },
    #[error("manifest contains a secret-shaped value Fix: remove the secret value; reference credentials by name in auth_ref, never by value")]
    Secret,
}

/// A fetch failed. Every variant's message carries a `Fix:`.
#[derive(Debug, thiserror::Error)]
pub enum FetchError {
    #[error("invalid manifest for source {source_name}: {detail} Fix: run the manifest through lint_manifest_text and repair the findings")]
    InvalidManifest { source_name: String, detail: String },
    #[error("cannot read {what}: {source} Fix: check the path exists and is readable, then re-run")]
    Io {
        what: String,
        #[source]
        source: std::io::Error,
    },
    #[error("{what} exceeds the {limit}-byte per-item cap Fix: raise options.max_bytes in the manifest, or split the input")]
    TooLarge { what: String, limit: u64 },
    #[error("HTTP request failed for source {source_name} ({url}): {detail} Fix: check the endpoint is reachable and the manifest location is correct")]
    Http {
        source_name: String,
        url: String,
        detail: String,
    },
    #[error("HTTP request for source {source_name} returned status {status} ({url}) Fix: check the endpoint and the credential named by auth_ref")]
    HttpStatus {
        source_name: String,
        url: String,
        status: u16,
    },
    #[error("source {source_name} needs a credential but the resolver returned none for auth_ref \"{auth_ref}\" Fix: provide the credential under that name to the fetch caller")]
    AuthRequired { source_name: String, auth_ref: String },
    #[error("source {source_name} fetches http://{host} but egress is not allowed for this run Fix: pass allow_egress (resolved from --allow-egress or CHIMNEY_ALLOW_EGRESS=1, per-run only)")]
    EgressDenied { source_name: String, host: String },
}

// ---------------------------------------------------------------------------
// Name shapes
// ---------------------------------------------------------------------------

/// Source / dataset names: `[A-Za-z0-9][A-Za-z0-9_-]*`, 1–64 chars.
pub fn is_valid_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 64 {
        return false;
    }
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphanumeric() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Auth references: credential *names* (`GITHUB_PAT`,
/// `vault:github/pat`, `prod.api-key`), 1–128 chars. Anything that
/// looks like a value (whitespace, `=`, quotes, a secret shape) is
/// rejected — the lint checks the shape, the scrub check catches the
/// secret.
pub fn is_valid_auth_ref(name: &str) -> bool {
    if name.is_empty() || name.len() > 128 {
        return false;
    }
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| {
        c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | ':' | '/' | '.')
    })
}

// ---------------------------------------------------------------------------
// Parse + load
// ---------------------------------------------------------------------------

/// Strict-parse manifest YAML text: size cap, secret scan, then
/// serde with `deny_unknown_fields` at every level. The secret scan
/// runs before parsing so a secret fails even in a malformed
/// document (fail closed, and the error never echoes the value).
pub fn parse_manifest_text(text: &str) -> Result<SourceManifest, ManifestError> {
    if text.len() > MAX_MANIFEST_BYTES {
        return Err(ManifestError::TooLarge {
            path: "<text>".to_string(),
            size: text.len() as u64,
        });
    }
    if etl_scrub::contains_secret(text) {
        return Err(ManifestError::Secret);
    }
    let manifest: SourceManifest = serde_yaml::from_str(text).map_err(|e| {
        ManifestError::Parse {
            detail: e.to_string(),
        }
    })?;
    if manifest.version != MANIFEST_VERSION {
        return Err(ManifestError::Parse {
            detail: format!(
                "unsupported manifest version {} (this crate reads version {})",
                manifest.version, MANIFEST_VERSION
            ),
        });
    }
    Ok(manifest)
}

/// Load a manifest file: YAML extension, bounded read, lint gate
/// (any finding fails the load), then strict parse. Relative
/// locations inside the manifest resolve against the manifest
/// file's parent directory — callers must pass that directory as
/// `base_dir` to [`fetch`]; see [`manifest_dir`].
pub fn load_manifest(path: &Path) -> Result<SourceManifest, ManifestError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext != "yaml" && ext != "yml" {
        return Err(ManifestError::BadExtension {
            path: path.display().to_string(),
        });
    }
    let text = etl_bounded_io::read_file_to_string_capped(path, MAX_MANIFEST_BYTES as u64)
        .map_err(|e| match e {
            etl_bounded_io::BoundedReadError::TooLarge { limit, .. } => {
                ManifestError::TooLarge {
                    path: path.display().to_string(),
                    size: limit + 1,
                }
            }
            etl_bounded_io::BoundedReadError::Io { source, .. } => ManifestError::Io {
                path: path.display().to_string(),
                source,
            },
            etl_bounded_io::BoundedReadError::InvalidUtf8 { source, .. } => {
                ManifestError::Parse {
                    detail: format!("manifest is not valid UTF-8: {source}"),
                }
            }
        })?;
    let base_dir = manifest_dir(path);
    let findings = lint_manifest_text(&text, &base_dir);
    if !findings.is_empty() {
        let count = findings.len();
        return Err(ManifestError::Invalid {
            count,
            s: if count == 1 { "" } else { "s" },
            rendered: format_findings(&findings),
        });
    }
    parse_manifest_text(&text)
}

/// The directory a manifest's relative locations resolve against:
/// the manifest file's parent, or `.` when it has none.
pub fn manifest_dir(path: &Path) -> PathBuf {
    path.parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."))
}

/// One loaded source manifest: the manifest plus where it came from.
/// `dir` is the manifest file's parent — relative `location`s inside
/// the manifest resolve against it (see [`fetch`]).
#[derive(Debug, Clone)]
pub struct LoadedSource {
    pub path: PathBuf,
    pub dir: PathBuf,
    pub manifest: SourceManifest,
}

/// Load every manifest a `[sources]` section lists, in config order
/// (lane E10: the driver entry point). Relative manifest paths
/// resolve against `config_dir` (the directory holding the config
/// file); absolute paths pass through. Each manifest is lint-gated
/// by [`load_manifest`], so any finding in any manifest fails the
/// whole load — a run must never start on a half-valid source set.
/// An empty manifest list loads to an empty vec (the driver's
/// fallback signal: no manifests configured).
pub fn load_sources(
    config: &SourcesConfig,
    config_dir: &Path,
) -> Result<Vec<LoadedSource>, ManifestError> {
    let mut out = Vec::with_capacity(config.manifests.len());
    for rel in &config.manifests {
        let path = if rel.is_absolute() {
            rel.clone()
        } else {
            config_dir.join(rel)
        };
        let manifest = load_manifest(&path)?;
        let dir = manifest_dir(&path);
        out.push(LoadedSource { path, dir, manifest });
    }
    Ok(out)
}

fn resolve_location(base_dir: &Path, location: &str) -> PathBuf {
    let p = PathBuf::from(location);
    if p.is_absolute() {
        p
    } else {
        base_dir.join(p)
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = sha2::Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

// ---------------------------------------------------------------------------
// Fix lines (the chimney plan.rs pattern: kind -> fix text)
// ---------------------------------------------------------------------------

/// The Fix line for a finding kind, in source-manifest terms.
/// Exhaustive: a new `FindingKind` variant fails to compile here
/// until it gets a fix.
pub fn fix_for(kind: FindingKind) -> &'static str {
    match kind {
        FindingKind::UnknownKey => {
            "remove or rename the key; valid keys are version, name, kind, location, schedule, auth_ref, options, output"
        }
        FindingKind::MissingField => "add the missing required field to the manifest",
        FindingKind::UnresolvedPath => {
            "point the location at an existing file or directory (relative paths resolve against the manifest file)"
        }
        FindingKind::InvalidProvider => {
            "use a provider from the provider table: nvidia, gemini, mistral, cohere, or cloudflare"
        }
        FindingKind::InvalidModel => {
            "use a model from the canonical provider table (etl-load-embeddings provider_table)"
        }
        FindingKind::BadValue => {
            "correct the value (type, range, name shape, or contract name+version)"
        }
        FindingKind::ParseError => "repair the syntax error at the reported location",
        FindingKind::Unreadable => {
            "check the path exists and the manifest is YAML (.yaml or .yml)"
        }
        FindingKind::SecretValue => {
            "remove the secret value; reference credentials by name in auth_ref, never by value"
        }
        FindingKind::InvalidKind => {
            "use a known source kind: directory, file, or http"
        }
    }
}

/// Render findings the way a CLI prints them: one finding line plus
/// its Fix line, per finding.
pub fn format_findings(findings: &[Finding]) -> String {
    let mut out = String::new();
    for f in findings {
        out.push_str(&f.render());
        out.push('\n');
        out.push_str("Fix: ");
        out.push_str(fix_for(f.kind));
        out.push('\n');
    }
    out
}

// ---------------------------------------------------------------------------
// Lint (etl-lint-style static analysis over the manifest document)
// ---------------------------------------------------------------------------

/// Top-level manifest keys.
pub const MANIFEST_KEYS: &[&str] = &[
    "version", "name", "kind", "location", "schedule", "auth_ref", "options", "output",
];

/// Required top-level keys (`auth_ref` and `options` are optional).
pub const MANIFEST_REQUIRED: &[&str] =
    &["version", "name", "kind", "location", "schedule", "output"];

/// `options` keys.
pub const OPTION_KEYS: &[&str] = &[
    "include_extensions",
    "exclude_dirs",
    "max_depth",
    "timeout_secs",
    "max_bytes",
];

/// `output` keys.
pub const OUTPUT_KEYS: &[&str] = &["dataset", "contract"];

/// `output.contract` keys.
pub const CONTRACT_REF_KEYS: &[&str] = &["name", "version"];

/// Lint manifest YAML text. Relative paths resolve against
/// `base_dir`. Zero findings means the manifest is safe to load and
/// run; any finding fails the load (see [`load_manifest`]). The
/// check order is: size cap, secret scan, YAML parse, value-level
/// checks, then a strict-parse backstop (added only when the
/// value-level checks are clean, so one problem yields one finding).
pub fn lint_manifest_text(text: &str, base_dir: &Path) -> Vec<Finding> {
    if text.len() > MAX_MANIFEST_BYTES {
        return vec![Finding {
            kind: FindingKind::Unreadable,
            file: None,
            line: None,
            column: None,
            key: None,
            message: format!(
                "manifest text too large: {} bytes (max {})",
                text.len(),
                MAX_MANIFEST_BYTES
            ),
        }];
    }
    let mut findings = Vec::new();
    if etl_scrub::contains_secret(text) {
        findings.push(Finding {
            kind: FindingKind::SecretValue,
            file: None,
            line: None,
            column: None,
            key: None,
            message: "manifest contains a secret-shaped value; auth must be referenced by name only"
                .to_string(),
        });
    }
    let value: serde_yaml::Value = match serde_yaml::from_str(text) {
        Ok(v) => v,
        Err(e) => {
            let mut f = Finding {
                kind: FindingKind::ParseError,
                file: None,
                line: None,
                column: None,
                key: None,
                message: format!("invalid YAML: {e}"),
            };
            if let Some(loc) = e.location() {
                f.line = Some(loc.line());
                f.column = Some(loc.column());
            }
            findings.push(f);
            return findings;
        }
    };
    let Some(doc) = value.as_mapping() else {
        findings.push(Finding {
            kind: FindingKind::ParseError,
            file: None,
            line: None,
            column: None,
            key: None,
            message: "top-level manifest must be a mapping".to_string(),
        });
        return findings;
    };

    let ctx = LintCtx { text, base_dir };

    for (k, _) in doc.iter() {
        if let Some(key) = k.as_str() {
            if !MANIFEST_KEYS.contains(&key) {
                findings.push(ctx.finding(
                    FindingKind::UnknownKey,
                    key,
                    format!(
                        "unknown top-level key \"{key}\" (known keys: {})",
                        MANIFEST_KEYS.join(", ")
                    ),
                ));
            }
        } else {
            findings.push(Finding {
                kind: FindingKind::BadValue,
                file: None,
                line: None,
                column: None,
                key: None,
                message: "mapping key is not a string; manifest keys must be strings".to_string(),
            });
        }
    }
    for key in MANIFEST_REQUIRED {
        if map_get(doc, key).is_none() {
            findings.push(Finding {
                kind: FindingKind::MissingField,
                file: None,
                line: None,
                column: None,
                key: Some(key.to_string()),
                message: format!("missing required field \"{key}\""),
            });
        }
    }

    check_version(doc, &ctx, &mut findings);
    check_name(doc, &ctx, &mut findings);
    let kind = check_kind(doc, &ctx, &mut findings);
    check_location(doc, kind, &ctx, &mut findings);
    check_schedule(doc, &ctx, &mut findings);
    check_auth_ref(doc, &ctx, &mut findings);
    check_options(doc, kind, &ctx, &mut findings);
    check_output(doc, &ctx, &mut findings);

    // Strict-parse backstop: catches anything the value-level checks
    // miss (e.g. a mistyped nested field). Only when the value-level
    // checks are clean — otherwise the same problem would be
    // reported twice.
    if findings.is_empty() {
        if let Err(e) = parse_manifest_text(text) {
            findings.push(Finding {
                kind: FindingKind::ParseError,
                file: None,
                line: None,
                column: None,
                key: None,
                message: format!("strict parse failed: {e}"),
            });
        }
    }
    findings
}

/// Lint a manifest file on disk. Reads only; never writes. Relative
/// paths inside the manifest resolve against the file's parent.
pub fn lint_manifest_file(path: &Path) -> Vec<Finding> {
    let file = Some(path.to_path_buf());
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            return vec![Finding {
                kind: FindingKind::Unreadable,
                file,
                line: None,
                column: None,
                key: None,
                message: format!("cannot read manifest {}: {e}", path.display()),
            }];
        }
    };
    let base_dir = manifest_dir(path);
    let mut findings = lint_manifest_text(&text, &base_dir);
    for f in &mut findings {
        f.file = file.clone();
    }
    findings
}

struct LintCtx<'a> {
    text: &'a str,
    base_dir: &'a Path,
}

impl LintCtx<'_> {
    /// Best-effort location of a key in the source text: first line
    /// containing the key followed by `:`. (Same best-effort caveat
    /// as etl-lint: the value parser carries no spans.)
    fn locate(&self, dotted_key: &str) -> Option<(usize, usize)> {
        let key = dotted_key.rsplit('.').next().unwrap_or(dotted_key);
        for (i, line) in self.text.lines().enumerate() {
            let trimmed = line.trim_start();
            if let Some(rest) = trimmed.strip_prefix(key) {
                let rest = rest.trim_start();
                if rest.starts_with(':') {
                    let col = line.len() - trimmed.len() + 1;
                    return Some((i + 1, col));
                }
            }
        }
        None
    }

    fn finding(&self, kind: FindingKind, dotted_key: &str, message: String) -> Finding {
        let mut f = Finding {
            kind,
            file: None,
            line: None,
            column: None,
            key: Some(dotted_key.to_string()),
            message,
        };
        if let Some((line, col)) = self.locate(dotted_key) {
            f.line = Some(line);
            f.column = Some(col);
        }
        f
    }

    fn resolve(&self, raw: &str) -> PathBuf {
        resolve_location(self.base_dir, raw)
    }
}

fn map_get<'a>(
    map: &'a serde_yaml::Mapping,
    key: &str,
) -> Option<&'a serde_yaml::Value> {
    map.iter()
        .find(|(k, _)| k.as_str() == Some(key))
        .map(|(_, v)| v)
}

fn yaml_type(v: &serde_yaml::Value) -> &'static str {
    match v {
        serde_yaml::Value::Null => "null",
        serde_yaml::Value::Bool(_) => "boolean",
        serde_yaml::Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                "integer"
            } else {
                "number"
            }
        }
        serde_yaml::Value::String(_) => "string",
        serde_yaml::Value::Sequence(_) => "sequence",
        serde_yaml::Value::Mapping(_) => "mapping",
        serde_yaml::Value::Tagged(_) => "tagged value",
    }
}

/// Expect a string value; `None` when absent/null (the caller
/// decides whether absence matters). Wrong-typed values push a
/// `BadValue` finding and return `None`.
fn expect_string(
    map: &serde_yaml::Mapping,
    dotted: &str,
    ctx: &LintCtx,
    findings: &mut Vec<Finding>,
) -> Option<String> {
    let key = dotted.rsplit('.').next().unwrap_or(dotted);
    match map_get(map, key) {
        None | Some(serde_yaml::Value::Null) => None,
        Some(serde_yaml::Value::String(s)) => Some(s.clone()),
        Some(other) => {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                dotted,
                format!("\"{key}\" must be a string, got {}", yaml_type(other)),
            ));
            None
        }
    }
}

/// Expect a non-negative integer value.
fn expect_u64(
    map: &serde_yaml::Mapping,
    dotted: &str,
    ctx: &LintCtx,
    findings: &mut Vec<Finding>,
) -> Option<u64> {
    let key = dotted.rsplit('.').next().unwrap_or(dotted);
    match map_get(map, key) {
        None | Some(serde_yaml::Value::Null) => None,
        Some(serde_yaml::Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                Some(u)
            } else {
                findings.push(ctx.finding(
                    FindingKind::BadValue,
                    dotted,
                    format!("\"{key}\" must be a non-negative integer, got {n}"),
                ));
                None
            }
        }
        Some(other) => {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                dotted,
                format!(
                    "\"{key}\" must be a non-negative integer, got {}",
                    yaml_type(other)
                ),
            ));
            None
        }
    }
}

fn check_version(
    doc: &serde_yaml::Mapping,
    ctx: &LintCtx,
    findings: &mut Vec<Finding>,
) {
    if let Some(v) = expect_u64(doc, "version", ctx, findings) {
        if v as u32 != MANIFEST_VERSION {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "version",
                format!(
                    "unsupported manifest version {v} (this crate reads version {MANIFEST_VERSION})"
                ),
            ));
        }
    }
}

fn check_name(
    doc: &serde_yaml::Mapping,
    ctx: &LintCtx,
    findings: &mut Vec<Finding>,
) {
    if let Some(name) = expect_string(doc, "name", ctx, findings) {
        if !is_valid_name(&name) {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "name",
                format!(
                    "invalid source name \"{name}\" (must match [A-Za-z0-9][A-Za-z0-9_-]*, max 64 chars)"
                ),
            ));
        }
    }
}

/// Returns the kind when it is a known one, so later checks can
/// apply kind-specific rules.
fn check_kind(
    doc: &serde_yaml::Mapping,
    ctx: &LintCtx,
    findings: &mut Vec<Finding>,
) -> Option<SourceKind> {
    let Some(kind) = expect_string(doc, "kind", ctx, findings) else {
        return None;
    };
    match kind.as_str() {
        "directory" => Some(SourceKind::Directory),
        "file" => Some(SourceKind::File),
        "http" => Some(SourceKind::Http),
        _ => {
            findings.push(ctx.finding(
                FindingKind::InvalidKind,
                "kind",
                format!(
                    "unknown source kind \"{kind}\" (known: {})",
                    KNOWN_KINDS.join(", ")
                ),
            ));
            None
        }
    }
}

fn check_location(
    doc: &serde_yaml::Mapping,
    kind: Option<SourceKind>,
    ctx: &LintCtx,
    findings: &mut Vec<Finding>,
) {
    let Some(location) = expect_string(doc, "location", ctx, findings) else {
        return;
    };
    if location.is_empty() {
        findings.push(ctx.finding(
            FindingKind::BadValue,
            "location",
            "location must not be empty".to_string(),
        ));
        return;
    }
    match kind {
        Some(SourceKind::Directory) => {
            let p = ctx.resolve(&location);
            if !p.is_dir() {
                findings.push(ctx.finding(
                    FindingKind::UnresolvedPath,
                    "location",
                    format!("directory source location is not an existing directory: {location}"),
                ));
            }
        }
        Some(SourceKind::File) => {
            let p = ctx.resolve(&location);
            if !p.is_file() {
                findings.push(ctx.finding(
                    FindingKind::UnresolvedPath,
                    "location",
                    format!("file source location is not an existing file: {location}"),
                ));
            }
        }
        Some(SourceKind::Http) => match url::Url::parse(&location) {
            Ok(u) => {
                if u.scheme() != "http" && u.scheme() != "https" {
                    findings.push(ctx.finding(
                        FindingKind::BadValue,
                        "location",
                        format!(
                            "http source location must use http or https, got scheme \"{}\"",
                            u.scheme()
                        ),
                    ));
                }
                if u.password().is_some() {
                    findings.push(ctx.finding(
                        FindingKind::BadValue,
                        "location",
                        "http source location must not embed credentials in the URL; use auth_ref".to_string(),
                    ));
                }
            }
            Err(e) => {
                findings.push(ctx.finding(
                    FindingKind::BadValue,
                    "location",
                    format!("http source location is not a valid URL: {e}"),
                ));
            }
        },
        None => {}
    }
}

fn check_schedule(
    doc: &serde_yaml::Mapping,
    ctx: &LintCtx,
    findings: &mut Vec<Finding>,
) {
    if let Some(schedule) = expect_string(doc, "schedule", ctx, findings) {
        if !KNOWN_SCHEDULES.contains(&schedule.as_str()) {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "schedule",
                format!(
                    "unknown schedule \"{schedule}\" (known: {})",
                    KNOWN_SCHEDULES.join(", ")
                ),
            ));
        }
    }
}

fn check_auth_ref(
    doc: &serde_yaml::Mapping,
    ctx: &LintCtx,
    findings: &mut Vec<Finding>,
) {
    let Some(auth_ref) = expect_string(doc, "auth_ref", ctx, findings) else {
        return;
    };
    if etl_scrub::contains_secret(&auth_ref) {
        findings.push(ctx.finding(
            FindingKind::SecretValue,
            "auth_ref",
            "auth_ref holds a secret-shaped value; it must name a credential, never hold one"
                .to_string(),
        ));
        return;
    }
    if !is_valid_auth_ref(&auth_ref) {
        findings.push(ctx.finding(
            FindingKind::BadValue,
            "auth_ref",
            format!(
                "invalid auth_ref \"{auth_ref}\" (a credential name: starts with a letter or _, then letters, digits, _, -, :, /, .)"
            ),
        ));
    }
}

fn check_options(
    doc: &serde_yaml::Mapping,
    kind: Option<SourceKind>,
    ctx: &LintCtx,
    findings: &mut Vec<Finding>,
) {
    let Some(opts) = map_get(doc, "options") else {
        // No options block: a directory source still needs
        // include_extensions (empty means zero sources).
        if kind == Some(SourceKind::Directory) {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "options.include_extensions",
                "directory sources need options.include_extensions with at least one extension (empty means zero sources)".to_string(),
            ));
        }
        return;
    };
    let Some(opts) = opts.as_mapping() else {
        if !opts.is_null() {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "options",
                format!("\"options\" must be a mapping, got {}", yaml_type(opts)),
            ));
        } else if kind == Some(SourceKind::Directory) {
            // `options:` null is the same as absent: a directory
            // source still needs include_extensions.
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "options.include_extensions",
                "directory sources need options.include_extensions with at least one extension (empty means zero sources)".to_string(),
            ));
        }
        return;
    };
    for (k, _) in opts.iter() {
        if let Some(key) = k.as_str() {
            if !OPTION_KEYS.contains(&key) {
                findings.push(ctx.finding(
                    FindingKind::UnknownKey,
                    &format!("options.{key}"),
                    format!(
                        "unknown option \"{key}\" (known options: {})",
                        OPTION_KEYS.join(", ")
                    ),
                ));
            }
        }
    }
    // Per-kind applicability (only when the kind is known).
    if let Some(kind) = kind {
        let allowed: &[&str] = match kind {
            SourceKind::Directory => &["include_extensions", "exclude_dirs", "max_depth", "max_bytes"],
            SourceKind::File => &["max_bytes"],
            SourceKind::Http => &["timeout_secs", "max_bytes"],
        };
        for (k, _) in opts.iter() {
            if let Some(key) = k.as_str() {
                if OPTION_KEYS.contains(&key) && !allowed.contains(&key) {
                    findings.push(ctx.finding(
                        FindingKind::BadValue,
                        &format!("options.{key}"),
                        format!(
                            "option \"{key}\" does not apply to kind \"{}\" (applies to: {})",
                            kind.as_str(),
                            allowed.join(", ")
                        ),
                    ));
                }
            }
        }
    }
    // include_extensions: list of bare extensions.
    if let Some(v) = map_get(opts, "include_extensions") {
        match v.as_sequence() {
            Some(list) => {
                if list.is_empty() && kind == Some(SourceKind::Directory) {
                    findings.push(ctx.finding(
                        FindingKind::BadValue,
                        "options.include_extensions",
                        "directory sources need at least one include_extension (empty means zero sources)".to_string(),
                    ));
                }
                for (i, item) in list.iter().enumerate() {
                    match item.as_str() {
                        Some(ext) if !ext.is_empty()
                            && !ext.starts_with('.')
                            && !ext.contains('/')
                            && !ext.chars().any(char::is_whitespace) => {}
                        Some(ext) => {
                            findings.push(ctx.finding(
                                FindingKind::BadValue,
                                "options.include_extensions",
                                format!(
                                    "include_extensions[{i}] must be a bare extension (no leading dot, no slash), got \"{ext}\""
                                ),
                            ));
                        }
                        None => {
                            findings.push(ctx.finding(
                                FindingKind::BadValue,
                                "options.include_extensions",
                                format!(
                                    "include_extensions[{i}] must be a string, got {}",
                                    yaml_type(item)
                                ),
                            ));
                        }
                    }
                }
            }
            None => {
                if !v.is_null() {
                    findings.push(ctx.finding(
                        FindingKind::BadValue,
                        "options.include_extensions",
                        format!(
                            "\"include_extensions\" must be a list of extensions, got {}",
                            yaml_type(v)
                        ),
                    ));
                }
            }
        }
    } else if kind == Some(SourceKind::Directory) {
        findings.push(ctx.finding(
            FindingKind::BadValue,
            "options.include_extensions",
            "directory sources need options.include_extensions with at least one extension (empty means zero sources)".to_string(),
        ));
    }
    // exclude_dirs: list of bare directory names.
    if let Some(v) = map_get(opts, "exclude_dirs") {
        match v.as_sequence() {
            Some(list) => {
                for (i, item) in list.iter().enumerate() {
                    match item.as_str() {
                        Some(name) if !name.is_empty() && !name.contains('/') => {}
                        Some(name) => {
                            findings.push(ctx.finding(
                                FindingKind::BadValue,
                                "options.exclude_dirs",
                                format!(
                                    "exclude_dirs[{i}] must be a bare directory name (no slash), got \"{name}\""
                                ),
                            ));
                        }
                        None => {
                            findings.push(ctx.finding(
                                FindingKind::BadValue,
                                "options.exclude_dirs",
                                format!(
                                    "exclude_dirs[{i}] must be a string, got {}",
                                    yaml_type(item)
                                ),
                            ));
                        }
                    }
                }
            }
            None => {
                if !v.is_null() {
                    findings.push(ctx.finding(
                        FindingKind::BadValue,
                        "options.exclude_dirs",
                        format!(
                            "\"exclude_dirs\" must be a list of directory names, got {}",
                            yaml_type(v)
                        ),
                    ));
                }
            }
        }
    }
    // max_depth: any non-negative integer. timeout_secs / max_bytes:
    // integers >= 1.
    expect_u64(opts, "options.max_depth", ctx, findings);
    if let Some(v) = expect_u64(opts, "options.timeout_secs", ctx, findings) {
        if v == 0 {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "options.timeout_secs",
                "\"timeout_secs\" must be >= 1".to_string(),
            ));
        }
    }
    if let Some(v) = expect_u64(opts, "options.max_bytes", ctx, findings) {
        if v == 0 {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "options.max_bytes",
                "\"max_bytes\" must be >= 1".to_string(),
            ));
        }
    }
}

fn check_output(
    doc: &serde_yaml::Mapping,
    ctx: &LintCtx,
    findings: &mut Vec<Finding>,
) {
    let Some(output) = map_get(doc, "output") else {
        return;
    };
    let Some(output) = output.as_mapping() else {
        if !output.is_null() {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "output",
                format!("\"output\" must be a mapping, got {}", yaml_type(output)),
            ));
        }
        return;
    };
    for (k, _) in output.iter() {
        if let Some(key) = k.as_str() {
            if !OUTPUT_KEYS.contains(&key) {
                findings.push(ctx.finding(
                    FindingKind::UnknownKey,
                    &format!("output.{key}"),
                    format!(
                        "unknown output key \"{key}\" (known keys: {})",
                        OUTPUT_KEYS.join(", ")
                    ),
                ));
            }
        }
    }
    if map_get(output, "dataset").is_none() {
        findings.push(Finding {
            kind: FindingKind::MissingField,
            file: None,
            line: None,
            column: None,
            key: Some("output.dataset".to_string()),
            message: "missing required field \"dataset\" in \"output\"".to_string(),
        });
    } else if let Some(dataset) = expect_string(output, "output.dataset", ctx, findings) {
        if !is_valid_name(&dataset) {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "output.dataset",
                format!(
                    "invalid dataset name \"{dataset}\" (must match [A-Za-z0-9][A-Za-z0-9_-]*, max 64 chars)"
                ),
            ));
        }
    }
    let Some(contract) = map_get(output, "contract") else {
        findings.push(Finding {
            kind: FindingKind::MissingField,
            file: None,
            line: None,
            column: None,
            key: Some("output.contract".to_string()),
            message: "missing required field \"contract\" in \"output\"".to_string(),
        });
        return;
    };
    let Some(contract) = contract.as_mapping() else {
        if !contract.is_null() {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "output.contract",
                format!(
                    "\"contract\" must be a mapping, got {}",
                    yaml_type(contract)
                ),
            ));
        }
        return;
    };
    for (k, _) in contract.iter() {
        if let Some(key) = k.as_str() {
            if !CONTRACT_REF_KEYS.contains(&key) {
                findings.push(ctx.finding(
                    FindingKind::UnknownKey,
                    &format!("output.contract.{key}"),
                    format!(
                        "unknown contract key \"{key}\" (known keys: {})",
                        CONTRACT_REF_KEYS.join(", ")
                    ),
                ));
            }
        }
    }
    let name = expect_string(contract, "output.contract.name", ctx, findings);
    let version = expect_string(contract, "output.contract.version", ctx, findings);
    if map_get(contract, "name").is_none() {
        findings.push(Finding {
            kind: FindingKind::MissingField,
            file: None,
            line: None,
            column: None,
            key: Some("output.contract.name".to_string()),
            message: "missing required field \"name\" in \"output.contract\"".to_string(),
        });
    }
    if map_get(contract, "version").is_none() {
        findings.push(Finding {
            kind: FindingKind::MissingField,
            file: None,
            line: None,
            column: None,
            key: Some("output.contract.version".to_string()),
            message: "missing required field \"version\" in \"output.contract\"".to_string(),
        });
    }
    // The ref must resolve against the shipped etl-schema registry.
    if let (Some(name), Some(version)) = (name, version) {
        match etl_schema::all_contracts() {
            Ok(contracts) => {
                let by_name: Vec<_> = contracts.iter().filter(|c| c.name == name).collect();
                if by_name.is_empty() {
                    findings.push(ctx.finding(
                        FindingKind::BadValue,
                        "output.contract.name",
                        format!(
                            "unknown contract \"{name}\" (no shipped etl-schema contract has that name)"
                        ),
                    ));
                } else if !by_name.iter().any(|c| c.version == version) {
                    let versions: Vec<_> =
                        by_name.iter().map(|c| c.version.as_str()).collect();
                    findings.push(ctx.finding(
                        FindingKind::BadValue,
                        "output.contract.version",
                        format!(
                            "contract \"{name}\" has no version {version} (shipped: {})",
                            versions.join(", ")
                        ),
                    ));
                }
            }
            Err(e) => {
                findings.push(ctx.finding(
                    FindingKind::BadValue,
                    "output.contract",
                    format!("shipped contract registry failed to load: {e}"),
                ));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// One fetched item: content plus its stable identity. `id` is
/// sha256 of the canonical JSON `[source_name, uri, sha256]` —
/// stable across runs (AGENTS.md: stable ids are sha256, never a
/// salted hash).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchedItem {
    pub id: String,
    /// `file://` absolute path for local kinds, the URL for `http`.
    pub uri: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub bytes: Vec<u8>,
}

/// The outcome of one fetch: what was pulled, from where, under
/// which contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchOutcome {
    pub source_name: String,
    pub dataset: String,
    pub contract: ContractRef,
    /// Caller-supplied fetch timestamp (unix seconds); the engine
    /// never reads the wall clock (pipeline doctrine: the driver
    /// owns time).
    pub fetched_at: i64,
    pub items: Vec<FetchedItem>,
}

/// Fetch-time options. The caller resolves `allow_egress` with
/// `etl_schema::egress_allowed(flag)` (flag OR `CHIMNEY_ALLOW_EGRESS=1`,
/// per-run only); the engine reads no environment itself, so the
/// decision is explicit and testable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FetchOptions {
    pub allow_egress: bool,
    pub fetched_at: i64,
}

impl FetchOptions {
    /// Local-only fetch at `fetched_at` (unix seconds): `http`
    /// sources fail closed with [`FetchError::EgressDenied`].
    pub fn local(fetched_at: i64) -> Self {
        FetchOptions {
            allow_egress: false,
            fetched_at,
        }
    }

    /// Fetch at `fetched_at` with egress allowed (the caller has
    /// already resolved the D5 opt-in).
    pub fn with_egress(fetched_at: i64) -> Self {
        FetchOptions {
            allow_egress: true,
            fetched_at,
        }
    }
}

/// Fetch one source through the shared engine. Dispatch is on
/// [`SourceKind`] only — there is no per-source branch anywhere in
/// this crate.
///
/// * `base_dir` — relative `location`s resolve against this (use
///   [`manifest_dir`] for manifests loaded from disk).
/// * `resolve_auth` — called with the `auth_ref` NAME when one is
///   set; returns the credential value, or `None` when the name is
///   unknown (fail closed: [`FetchError::AuthRequired`]). The engine
///   never logs or stores the value.
/// * `options` — egress decision + caller-supplied timestamp.
pub fn fetch(
    manifest: &SourceManifest,
    base_dir: &Path,
    resolve_auth: &dyn Fn(&str) -> Option<String>,
    options: &FetchOptions,
) -> Result<FetchOutcome, FetchError> {
    validate_for_fetch(manifest)?;
    let items = match manifest.kind {
        SourceKind::Directory => fetch_directory(manifest, base_dir)?,
        SourceKind::File => fetch_file(manifest, base_dir)?,
        SourceKind::Http => fetch_http(manifest, resolve_auth, options)?,
    };
    Ok(FetchOutcome {
        source_name: manifest.name.clone(),
        dataset: manifest.output.dataset.clone(),
        contract: manifest.output.contract.clone(),
        fetched_at: options.fetched_at,
        items,
    })
}

/// Engine-side sanity checks: `fetch` must not trust that the
/// caller linted the manifest first.
fn validate_for_fetch(manifest: &SourceManifest) -> Result<(), FetchError> {
    let invalid = |detail: String| FetchError::InvalidManifest {
        source_name: manifest.name.clone(),
        detail,
    };
    if manifest.version != MANIFEST_VERSION {
        return Err(invalid(format!(
            "unsupported manifest version {}",
            manifest.version
        )));
    }
    if !is_valid_name(&manifest.name) {
        return Err(invalid(format!("invalid source name {:?}", manifest.name)));
    }
    if manifest.location.is_empty() {
        return Err(invalid("location must not be empty".to_string()));
    }
    if let Some(auth_ref) = &manifest.auth_ref {
        if !is_valid_auth_ref(auth_ref) || etl_scrub::contains_secret(auth_ref) {
            return Err(invalid(
                "auth_ref must name a credential, never hold a value".to_string(),
            ));
        }
    }
    if manifest.kind == SourceKind::Http {
        let url = url::Url::parse(&manifest.location)
            .map_err(|e| invalid(format!("location is not a valid URL: {e}")))?;
        if url.scheme() != "http" && url.scheme() != "https" {
            return Err(invalid(format!(
                "http source location must use http or https, got scheme {:?}",
                url.scheme()
            )));
        }
        if url.password().is_some() {
            return Err(invalid(
                "http source location must not embed credentials in the URL".to_string(),
            ));
        }
    }
    Ok(())
}

fn make_item(source: &str, uri: String, bytes: Vec<u8>) -> FetchedItem {
    let size_bytes = bytes.len() as u64;
    let sha256 = sha256_hex(&bytes);
    let canonical = serde_json::json!([source, uri, sha256]).to_string();
    FetchedItem {
        id: sha256_hex(canonical.as_bytes()),
        uri,
        size_bytes,
        sha256,
        bytes,
    }
}

fn read_capped(path: &Path, limit: u64, what: &str) -> Result<Vec<u8>, FetchError> {
    etl_bounded_io::read_file_capped(path, limit).map_err(|e| match e {
        etl_bounded_io::BoundedReadError::TooLarge { limit, .. } => FetchError::TooLarge {
            what: what.to_string(),
            limit,
        },
        etl_bounded_io::BoundedReadError::Io { source, .. } => FetchError::Io {
            what: what.to_string(),
            source,
        },
        etl_bounded_io::BoundedReadError::InvalidUtf8 { .. } => FetchError::Io {
            what: what.to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "unreachable: byte read cannot fail UTF-8",
            ),
        },
    })
}

/// Directory fetch: the u1 walk, mirrored exactly
/// (`assemblies/etl-wire-phase-3/src/u1.rs` — `FilesystemWalker`):
/// entries sorted, symlinks skipped, dirs excluded by exact name,
/// extensions matched exactly (no leading dot), files at depth
/// `<= max_depth` (root files at depth 0), empty
/// `include_extensions` yields zero items.
fn fetch_directory(
    manifest: &SourceManifest,
    base_dir: &Path,
) -> Result<Vec<FetchedItem>, FetchError> {
    let root = resolve_location(base_dir, &manifest.location);
    if !root.is_dir() {
        return Err(FetchError::Io {
            what: format!("directory source root {}", root.display()),
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "not an existing directory",
            ),
        });
    }
    let max_depth = manifest.options.max_depth.unwrap_or(DEFAULT_MAX_DEPTH);
    let limit = manifest
        .options
        .max_bytes
        .unwrap_or(DEFAULT_MAX_FILE_BYTES);
    let mut paths = Vec::new();
    walk_dir(
        &root,
        &manifest.options.include_extensions,
        &manifest.options.exclude_dirs,
        max_depth,
        0,
        &mut paths,
    )?;
    let mut items = Vec::with_capacity(paths.len());
    for path in paths {
        let what = format!("file {}", path.display());
        let bytes = read_capped(&path, limit, &what)?;
        let uri = format!("file://{}", path.display());
        items.push(make_item(&manifest.name, uri, bytes));
    }
    Ok(items)
}

fn walk_dir(
    dir: &Path,
    include_extensions: &[String],
    exclude_dirs: &[String],
    max_depth: usize,
    depth: usize,
    out: &mut Vec<PathBuf>,
) -> Result<(), FetchError> {
    if depth > max_depth {
        return Ok(());
    }
    let entries = std::fs::read_dir(dir).map_err(|e| FetchError::Io {
        what: format!("directory {}", dir.display()),
        source: e,
    })?;
    let mut collected: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| FetchError::Io {
            what: format!("directory entry under {}", dir.display()),
            source: e,
        })?;
        collected.push(entry.path());
    }
    collected.sort();
    for path in collected {
        let meta = match std::fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");
            if exclude_dirs.iter().any(|e| e == name) {
                continue;
            }
            walk_dir(path.as_path(), include_extensions, exclude_dirs, max_depth, depth + 1, out)?;
        } else if meta.is_file() {
            let included = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|ext| include_extensions.iter().any(|i| i == ext))
                .unwrap_or(false);
            if included {
                out.push(path);
            }
        }
    }
    Ok(())
}

fn fetch_file(
    manifest: &SourceManifest,
    base_dir: &Path,
) -> Result<Vec<FetchedItem>, FetchError> {
    let path = resolve_location(base_dir, &manifest.location);
    if !path.is_file() {
        return Err(FetchError::Io {
            what: format!("file source {}", path.display()),
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "not an existing file",
            ),
        });
    }
    let limit = manifest
        .options
        .max_bytes
        .unwrap_or(DEFAULT_MAX_FILE_BYTES);
    let what = format!("file {}", path.display());
    let bytes = read_capped(&path, limit, &what)?;
    let uri = format!("file://{}", path.display());
    Ok(vec![make_item(&manifest.name, uri, bytes)])
}

fn fetch_http(
    manifest: &SourceManifest,
    resolve_auth: &dyn Fn(&str) -> Option<String>,
    options: &FetchOptions,
) -> Result<Vec<FetchedItem>, FetchError> {
    // Re-parsed (not expect()ed): the no-panics gate forbids panics
    // on the production run path, and validate_for_fetch is a
    // separate function — the parse must not assume it ran.
    let url = url::Url::parse(&manifest.location).map_err(|e| FetchError::InvalidManifest {
        source_name: manifest.name.clone(),
        detail: format!("location is not a valid URL: {e}"),
    })?;
    if !options.allow_egress {
        return Err(FetchError::EgressDenied {
            source_name: manifest.name.clone(),
            host: url.host_str().unwrap_or("").to_string(),
        });
    }
    let timeout = manifest
        .options
        .timeout_secs
        .unwrap_or(DEFAULT_TIMEOUT_SECS);
    let limit = manifest
        .options
        .max_bytes
        .unwrap_or(DEFAULT_MAX_HTTP_BYTES);
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(timeout))
        .build()
        .map_err(|e| FetchError::Http {
            source_name: manifest.name.clone(),
            url: manifest.location.clone(),
            detail: e.to_string(),
        })?;
    let mut request = client.get(url.as_str());
    if let Some(auth_ref) = &manifest.auth_ref {
        let token = resolve_auth(auth_ref).ok_or_else(|| FetchError::AuthRequired {
            source_name: manifest.name.clone(),
            auth_ref: auth_ref.clone(),
        })?;
        // The token goes into the request header only; it is never
        // logged, stored, or echoed in an error.
        request = request.header("Authorization", format!("Bearer {token}"));
    }
    let mut response = request.send().map_err(|e| FetchError::Http {
        source_name: manifest.name.clone(),
        url: manifest.location.clone(),
        detail: e.to_string(),
    })?;
    let status = response.status();
    if !status.is_success() {
        return Err(FetchError::HttpStatus {
            source_name: manifest.name.clone(),
            url: manifest.location.clone(),
            status: status.as_u16(),
        });
    }
    let bytes = etl_bounded_io::read_to_end_capped(
        &mut response,
        limit,
        &format!("GET {}", manifest.location),
    )
    .map_err(|e| match e {
        etl_bounded_io::BoundedReadError::TooLarge { limit, .. } => FetchError::TooLarge {
            what: format!("GET {}", manifest.location),
            limit,
        },
        etl_bounded_io::BoundedReadError::Io { source, .. } => FetchError::Io {
            what: format!("GET {}", manifest.location),
            source,
        },
        etl_bounded_io::BoundedReadError::InvalidUtf8 { .. } => FetchError::Io {
            what: format!("GET {}", manifest.location),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "unreachable: byte read cannot fail UTF-8",
            ),
        },
    })?;
    Ok(vec![make_item(
        &manifest.name,
        manifest.location.clone(),
        bytes,
    )])
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    /// A fresh temp dir, unique per call (tests run in parallel in
    /// one process). Callers remove it when done (best-effort).
    fn temp_dir(tag: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "etl-sources-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn has_kind(findings: &[Finding], kind: FindingKind) -> bool {
        findings.iter().any(|f| f.kind == kind)
    }

    fn crate_dir() -> String {
        env!("CARGO_MANIFEST_DIR").to_string()
    }

    fn valid_directory_yaml(location: &str) -> String {
        format!(
            "version: 1\nname: test-dir\nkind: directory\nlocation: \"{location}\"\nschedule: daily\noptions:\n  include_extensions: [rs]\n  exclude_dirs: [target]\n  max_depth: 2\noutput:\n  dataset: test-dataset\n  contract:\n    name: file\n    version: 1.0.0\n"
        )
    }

    #[test]
    fn valid_manifest_parses_and_lints_clean() {
        let text = valid_directory_yaml(&crate_dir());
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(findings.is_empty(), "expected zero findings, got: {findings:?}");
        let m = parse_manifest_text(&text).unwrap();
        assert_eq!(m.version, 1);
        assert_eq!(m.name, "test-dir");
        assert_eq!(m.kind, SourceKind::Directory);
        assert_eq!(m.schedule, Schedule::Daily);
        assert_eq!(m.auth_ref, None);
        assert_eq!(m.output.dataset, "test-dataset");
        assert_eq!(m.output.contract.name, "file");
        assert_eq!(m.output.contract.version, "1.0.0");
        assert_eq!(m.options.include_extensions, vec!["rs".to_string()]);
        assert_eq!(m.options.max_depth, Some(2));
    }

    #[test]
    fn unknown_keys_rejected_top_level_and_nested() {
        let text = valid_directory_yaml(&crate_dir())
            .replace("schedule: daily", "schedule: daily\nschedul: daily")
            .replace(
                "  max_depth: 2",
                "  max_depth: 2\n  max_dept: 2",
            )
            .replace(
                "    version: 1.0.0",
                "    version: 1.0.0\n    versoin: 1.0.0",
            );
        let findings = lint_manifest_text(&text, Path::new("."));
        let unknown: Vec<_> = findings
            .iter()
            .filter(|f| f.kind == FindingKind::UnknownKey)
            .collect();
        assert_eq!(unknown.len(), 3, "got: {findings:?}");
        // Strict parse rejects them too (deny_unknown_fields).
        assert!(parse_manifest_text(&text).is_err());
    }

    #[test]
    fn missing_fields_reported() {
        let findings = lint_manifest_text("version: 1\nname: x\n", Path::new("."));
        let missing: Vec<_> = findings
            .iter()
            .filter(|f| f.kind == FindingKind::MissingField)
            .collect();
        // kind, location, schedule, output — version and name present.
        assert_eq!(missing.len(), 4, "got: {findings:?}");
    }

    #[test]
    fn bad_kind_is_invalid_kind_with_fix() {
        let text = valid_directory_yaml(&crate_dir()).replace("kind: directory", "kind: ftp");
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::InvalidKind), "got: {findings:?}");
        let fix = fix_for(FindingKind::InvalidKind);
        assert!(fix.contains("directory") && fix.contains("file") && fix.contains("http"));
        assert!(parse_manifest_text(&text).is_err());
    }

    #[test]
    fn bad_schedule_and_version_rejected() {
        let text = valid_directory_yaml(&crate_dir()).replace("schedule: daily", "schedule: cron");
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::BadValue), "got: {findings:?}");
        let text = valid_directory_yaml(&crate_dir()).replace("version: 1", "version: 2");
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::BadValue), "got: {findings:?}");
        assert!(parse_manifest_text(&text).is_err());
    }

    #[test]
    fn unresolved_paths_fail_closed_with_fix() {
        let text = valid_directory_yaml("/definitely/not/a/real/dir-elt-sources-e7");
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(
            has_kind(&findings, FindingKind::UnresolvedPath),
            "got: {findings:?}"
        );
        assert!(fix_for(FindingKind::UnresolvedPath).contains("existing"));
        // A file kind pointing at a directory also fails.
        let text = format!(
            "version: 1\nname: f\nkind: file\nlocation: \"{}\"\nschedule: once\noutput:\n  dataset: d\n  contract:\n    name: file\n    version: 1.0.0\n",
            crate_dir()
        );
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(
            has_kind(&findings, FindingKind::UnresolvedPath),
            "got: {findings:?}"
        );
    }

    #[test]
    fn bad_names_rejected() {
        let long = "a".repeat(65);
        let bad_names: Vec<&str> = vec!["", "has space", "-lead", "UPPER_has.dot", &long];
        for bad in bad_names {
            let text = valid_directory_yaml(&crate_dir())
                .replace("name: test-dir", &format!("name: \"{bad}\""));
            let findings = lint_manifest_text(&text, Path::new("."));
            assert!(
                has_kind(&findings, FindingKind::BadValue),
                "name {bad:?} should fail: {findings:?}"
            );
        }
        for good in ["a", "corpus-md", "x9_y-z", "UPPER"] {
            let text = valid_directory_yaml(&crate_dir())
                .replace("name: test-dir", &format!("name: {good}"));
            let findings = lint_manifest_text(&text, Path::new("."));
            assert!(findings.is_empty(), "name {good:?} should pass: {findings:?}");
        }
    }

    #[test]
    fn secret_in_manifest_fails_validation() {
        // A secret-shaped value as auth_ref: caught by the scrub scan
        // AND by the targeted auth_ref check.
        let text = valid_directory_yaml(&crate_dir()).replace(
            "schedule: daily",
            "schedule: daily\nauth_ref: sk-abcDEF1234567890abcdef1234567890",
        );
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::SecretValue), "got: {findings:?}");
        assert!(matches!(
            parse_manifest_text(&text),
            Err(ManifestError::Secret)
        ));
        // A secret anywhere else in the document fails too.
        let text = valid_directory_yaml(&crate_dir())
            .replace("name: test-dir", "name: test-dir # password=hunter2-hunter2");
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::SecretValue), "got: {findings:?}");
        // A URL password fails (secret scan + explicit URL check).
        let text = "version: 1\nname: h\nkind: http\nlocation: https://alice:s3cret-p4ss@example.com/feed\nschedule: hourly\noutput:\n  dataset: d\n  contract:\n    name: file\n    version: 1.0.0\n";
        let findings = lint_manifest_text(text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::SecretValue), "got: {findings:?}");
        assert!(matches!(
            parse_manifest_text(text),
            Err(ManifestError::Secret)
        ));
    }

    #[test]
    fn auth_ref_by_name_only() {
        for good in ["GITHUB_PAT", "vault:github/pat", "prod.api-key", "_private"] {
            let text = valid_directory_yaml(&crate_dir()).replace(
                "schedule: daily",
                &format!("schedule: daily\nauth_ref: {good}"),
            );
            let findings = lint_manifest_text(&text, Path::new("."));
            assert!(findings.is_empty(), "auth_ref {good:?} should pass: {findings:?}");
            assert!(parse_manifest_text(&text).unwrap().auth_ref.is_some());
        }
        for bad in ["has space", "9starts-with-digit", "a=b", "a@b"] {
            let text = valid_directory_yaml(&crate_dir()).replace(
                "schedule: daily",
                &format!("schedule: daily\nauth_ref: \"{bad}\""),
            );
            let findings = lint_manifest_text(&text, Path::new("."));
            assert!(
                has_kind(&findings, FindingKind::BadValue),
                "auth_ref {bad:?} should fail: {findings:?}"
            );
        }
    }

    #[test]
    fn contract_ref_must_resolve() {
        let text = valid_directory_yaml(&crate_dir())
            .replace("name: file", "name: no-such-contract");
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::BadValue), "got: {findings:?}");
        let text = valid_directory_yaml(&crate_dir()).replace("version: 1.0.0", "version: 9.9.9");
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::BadValue), "got: {findings:?}");
        // Every shipped contract resolves by name+version.
        for c in etl_schema::all_contracts().unwrap() {
            let text = valid_directory_yaml(&crate_dir())
                .replace("name: file", &format!("name: {}", c.name))
                .replace("version: 1.0.0", &format!("version: {}", c.version));
            let findings = lint_manifest_text(&text, Path::new("."));
            assert!(
                findings.is_empty(),
                "shipped contract {} {} should resolve: {findings:?}",
                c.name,
                c.version
            );
        }
    }

    #[test]
    fn options_must_apply_to_the_kind() {
        // timeout_secs on a directory source.
        let text = valid_directory_yaml(&crate_dir())
            .replace("  max_depth: 2", "  max_depth: 2\n  timeout_secs: 5");
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::BadValue), "got: {findings:?}");
        // include_extensions on an http source.
        let text = "version: 1\nname: h\nkind: http\nlocation: https://example.com/feed\nschedule: hourly\noptions:\n  include_extensions: [json]\noutput:\n  dataset: d\n  contract:\n    name: file\n    version: 1.0.0\n";
        let findings = lint_manifest_text(text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::BadValue), "got: {findings:?}");
        // timeout_secs: 0 and max_bytes: 0 are rejected.
        let text = "version: 1\nname: h\nkind: http\nlocation: https://example.com/feed\nschedule: hourly\noptions:\n  timeout_secs: 0\noutput:\n  dataset: d\n  contract:\n    name: file\n    version: 1.0.0\n";
        let findings = lint_manifest_text(text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::BadValue), "got: {findings:?}");
    }

    #[test]
    fn extension_shape_and_empty_includes_rejected_for_directory() {
        let text = valid_directory_yaml(&crate_dir())
            .replace("include_extensions: [rs]", "include_extensions: [.rs]");
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::BadValue), "got: {findings:?}");
        let text = valid_directory_yaml(&crate_dir())
            .replace("include_extensions: [rs]", "include_extensions: []");
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::BadValue), "got: {findings:?}");
        let text = valid_directory_yaml(&crate_dir()).replace(
            "options:\n  include_extensions: [rs]\n  exclude_dirs: [target]\n  max_depth: 2\n",
            "",
        );
        let findings = lint_manifest_text(&text, Path::new("."));
        assert!(has_kind(&findings, FindingKind::BadValue), "got: {findings:?}");
    }

    #[test]
    fn http_location_must_be_http_url() {
        for bad in ["notaurl", "ftp://example.com/x", "http://"] {
            let text = format!(
                "version: 1\nname: h\nkind: http\nlocation: \"{bad}\"\nschedule: hourly\noutput:\n  dataset: d\n  contract:\n    name: file\n    version: 1.0.0\n"
            );
            let findings = lint_manifest_text(&text, Path::new("."));
            assert!(
                has_kind(&findings, FindingKind::BadValue),
                "location {bad:?} should fail: {findings:?}"
            );
        }
    }

    #[test]
    fn parse_errors_carry_location_and_fix() {
        let findings = lint_manifest_text("version: 1\nname: [unclosed\n", Path::new("."));
        assert!(has_kind(&findings, FindingKind::ParseError), "got: {findings:?}");
        assert!(findings[0].line.is_some());
    }

    #[test]
    fn every_finding_kind_has_a_fix_line() {
        let all = [
            FindingKind::UnknownKey,
            FindingKind::MissingField,
            FindingKind::UnresolvedPath,
            FindingKind::InvalidProvider,
            FindingKind::InvalidModel,
            FindingKind::BadValue,
            FindingKind::ParseError,
            FindingKind::Unreadable,
            FindingKind::SecretValue,
            FindingKind::InvalidKind,
        ];
        for kind in all {
            let fix = fix_for(kind);
            assert!(!fix.is_empty(), "no fix for {kind:?}");
        }
        // format_findings renders finding + Fix lines.
        let text = valid_directory_yaml(&crate_dir()).replace("kind: directory", "kind: ftp");
        let findings = lint_manifest_text(&text, Path::new("."));
        let rendered = format_findings(&findings);
        assert!(rendered.contains("[invalid-kind]"), "{rendered}");
        assert!(rendered.contains("Fix: use a known source kind"), "{rendered}");
    }

    #[test]
    fn load_manifest_rejects_bad_file_and_bad_extension() {
        let dir = temp_dir("load-bad");
        let bad = dir.join("bad.yaml");
        std::fs::write(&bad, "version: 1\nname: x\nkind: ftp\n").unwrap();
        let err = load_manifest(&bad).unwrap_err();
        assert!(matches!(err, ManifestError::Invalid { .. }), "{err}");
        assert!(err.to_string().contains("Fix:"), "{err}");
        let txt = dir.join("m.txt");
        std::fs::write(&txt, valid_directory_yaml(&crate_dir())).unwrap();
        assert!(matches!(
            load_manifest(&txt),
            Err(ManifestError::BadExtension { .. })
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -- Engine: directory walk mirrors u1 -------------------------------

    fn dir_manifest(root: &Path, includes: &[&str], excludes: &[&str], max_depth: usize) -> SourceManifest {
        SourceManifest {
            version: 1,
            name: "walk-test".to_string(),
            kind: SourceKind::Directory,
            location: root.to_string_lossy().to_string(),
            schedule: Schedule::Once,
            auth_ref: None,
            options: SourceOptions {
                include_extensions: includes.iter().map(|s| s.to_string()).collect(),
                exclude_dirs: excludes.iter().map(|s| s.to_string()).collect(),
                max_depth: Some(max_depth),
                timeout_secs: None,
                max_bytes: None,
            },
            output: OutputSpec {
                dataset: "walk-dataset".to_string(),
                contract: ContractRef {
                    name: "file".to_string(),
                    version: "1.0.0".to_string(),
                },
            },
        }
    }

    fn no_auth(_name: &str) -> Option<String> {
        None
    }

    #[test]
    fn directory_walk_mirrors_u1_semantics() {
        let root = temp_dir("walk");
        std::fs::create_dir_all(root.join("sub/deep")).unwrap();
        std::fs::create_dir_all(root.join("skipme")).unwrap();
        std::fs::write(root.join("a.md"), b"aaa").unwrap();
        std::fs::write(root.join("b.txt"), b"bbb").unwrap();
        std::fs::write(root.join("c"), b"no-ext").unwrap();
        std::fs::write(root.join("sub/d.md"), b"ddd").unwrap();
        std::fs::write(root.join("sub/deep/e.md"), b"eee").unwrap();
        std::fs::write(root.join("skipme/f.md"), b"fff").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(root.join("a.md"), root.join("link.md")).unwrap();

        // max_depth 1: root + sub, not sub/deep; skipme excluded;
        // symlink skipped; only .md; sorted order.
        let m = dir_manifest(&root, &["md"], &["skipme"], 1);
        let out = fetch(&m, Path::new("."), &no_auth, &FetchOptions::local(0)).unwrap();
        let names: Vec<_> = out
            .items
            .iter()
            .map(|i| i.uri.rsplit('/').next().unwrap().to_string())
            .collect();
        assert_eq!(names, vec!["a.md", "d.md"], "items: {names:?}");
        assert_eq!(out.source_name, "walk-test");
        assert_eq!(out.dataset, "walk-dataset");
        assert_eq!(out.fetched_at, 0);
        // Bytes + hash are real: a.md hashes to sha256("aaa").
        let a = &out.items[0];
        assert_eq!(a.bytes, b"aaa");
        assert_eq!(a.size_bytes, 3);
        assert_eq!(
            a.sha256,
            "9834876dcfb05cb167a5c24953eba58c4ac89b1adf57f28f2f9d09af107ee8f0"
        );
        assert!(a.uri.starts_with("file://"));

        // max_depth 0: root files only.
        let m = dir_manifest(&root, &["md"], &["skipme"], 0);
        let out = fetch(&m, Path::new("."), &no_auth, &FetchOptions::local(0)).unwrap();
        assert_eq!(out.items.len(), 1);

        // Empty include_extensions yields zero sources (u1 semantics).
        let m = dir_manifest(&root, &[], &[], 8);
        let out = fetch(&m, Path::new("."), &no_auth, &FetchOptions::local(0)).unwrap();
        assert!(out.items.is_empty());

        // Deterministic: fetch twice, same ids in the same order.
        let m = dir_manifest(&root, &["md", "txt"], &["skipme"], 8);
        let o1 = fetch(&m, Path::new("."), &no_auth, &FetchOptions::local(0)).unwrap();
        let o2 = fetch(&m, Path::new("."), &no_auth, &FetchOptions::local(0)).unwrap();
        let ids1: Vec<_> = o1.items.iter().map(|i| &i.id).collect();
        let ids2: Vec<_> = o2.items.iter().map(|i| &i.id).collect();
        assert_eq!(ids1, ids2);
        assert_eq!(ids1.len(), 4); // a.md b.txt d.md e.md

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn file_fetch_and_per_item_cap() {
        let dir = temp_dir("file");
        let path = dir.join("one.txt");
        std::fs::write(&path, b"hello").unwrap();
        let mut m = dir_manifest(&dir, &[], &[], 0);
        m.kind = SourceKind::File;
        m.location = path.to_string_lossy().to_string();
        let out = fetch(&m, Path::new("."), &no_auth, &FetchOptions::local(7)).unwrap();
        assert_eq!(out.items.len(), 1);
        assert_eq!(out.items[0].bytes, b"hello");
        assert_eq!(out.fetched_at, 7);
        // Cap below the file size fails closed with TooLarge.
        m.options.max_bytes = Some(3);
        let err = fetch(&m, Path::new("."), &no_auth, &FetchOptions::local(7)).unwrap_err();
        assert!(matches!(err, FetchError::TooLarge { .. }), "{err}");
        assert!(err.to_string().contains("Fix:"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fetch_validates_programmatic_manifests_too() {
        let mut m = dir_manifest(Path::new("."), &["md"], &[], 1);
        m.version = 99;
        let err = fetch(&m, Path::new("."), &no_auth, &FetchOptions::local(0)).unwrap_err();
        assert!(matches!(err, FetchError::InvalidManifest { .. }), "{err}");
        let mut m = dir_manifest(Path::new("."), &["md"], &[], 1);
        m.kind = SourceKind::Http;
        m.location = "https://user:pass@example.com/".to_string();
        let err = fetch(&m, Path::new("."), &no_auth, &FetchOptions::with_egress(0)).unwrap_err();
        assert!(matches!(err, FetchError::InvalidManifest { .. }), "{err}");
    }

    #[test]
    fn http_requires_egress_and_auth_by_name() {
        let mut m = dir_manifest(Path::new("."), &[], &[], 0);
        m.kind = SourceKind::Http;
        m.location = "https://example.com/feed".to_string();
        m.auth_ref = Some("EXAMPLE_TOKEN".to_string());
        // No egress: denied before any network or auth resolution.
        let asked = std::cell::Cell::new(false);
        let err = fetch(
            &m,
            Path::new("."),
            &|_name| {
                asked.set(true);
                Some("token-value".to_string())
            },
            &FetchOptions::local(0),
        )
        .unwrap_err();
        assert!(matches!(err, FetchError::EgressDenied { .. }), "{err}");
        assert!(!asked.get(), "auth must not resolve when egress is denied");
        // Egress allowed but the resolver returns nothing: AuthRequired.
        let err = fetch(&m, Path::new("."), &no_auth, &FetchOptions::with_egress(0)).unwrap_err();
        assert!(matches!(err, FetchError::AuthRequired { .. }), "{err}");
    }

    #[test]
    fn missing_location_fails_closed() {
        let m = dir_manifest(Path::new("/definitely/not/a/real/dir-elt-sources-e7"), &["md"], &[], 1);
        let err = fetch(&m, Path::new("."), &no_auth, &FetchOptions::local(0)).unwrap_err();
        assert!(matches!(err, FetchError::Io { .. }), "{err}");
    }

    // -- load_sources (lane E10: the [sources] driver entry) ---------

    #[test]
    fn load_sources_resolves_relative_paths_in_config_order() {
        let dir = temp_dir("load-sources");
        let corpus_a = dir.join("a");
        let corpus_b = dir.join("b");
        std::fs::create_dir_all(&corpus_a).unwrap();
        std::fs::create_dir_all(&corpus_b).unwrap();
        std::fs::write(corpus_a.join("one.md"), b"# one\n").unwrap();
        std::fs::write(corpus_b.join("two.md"), b"# two\n").unwrap();
        // Two manifests, written as YAML only (same property as the
        // e2e yaml-only test: no Rust struct literals).
        let yaml_a = "version: 1\nname: src-a\nkind: directory\nlocation: a\nschedule: once\noptions:\n  include_extensions: [md]\noutput:\n  dataset: d-a\n  contract:\n    name: file\n    version: 1.0.0\n";
        let yaml_b = yaml_a
            .replace("src-a", "src-b")
            .replace("location: a", "location: b")
            .replace("d-a", "d-b");
        std::fs::write(dir.join("a.yaml"), yaml_a).unwrap();
        std::fs::write(dir.join("b.yaml"), yaml_b).unwrap();

        // Relative paths resolve against the config dir, order kept.
        let cfg = SourcesConfig {
            manifests: vec![PathBuf::from("b.yaml"), PathBuf::from("a.yaml")],
        };
        let loaded = load_sources(&cfg, &dir).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].manifest.name, "src-b");
        assert_eq!(loaded[1].manifest.name, "src-a");
        // Each loaded source knows its own dir: locations resolve
        // against it (fetch proves the resolution, not just the path).
        let out = fetch(&loaded[0].manifest, &loaded[0].dir, &no_auth, &FetchOptions::local(0))
            .unwrap();
        assert_eq!(out.items.len(), 1);
        assert!(out.items[0].uri.ends_with("two.md"), "{}", out.items[0].uri);

        // Absolute paths pass through untouched.
        let cfg = SourcesConfig { manifests: vec![dir.join("a.yaml")] };
        let loaded = load_sources(&cfg, Path::new("/nowhere")).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].manifest.name, "src-a");

        // Empty list loads to empty (the driver fallback signal).
        let cfg = SourcesConfig { manifests: vec![] };
        assert!(load_sources(&cfg, &dir).unwrap().is_empty());

        // Any bad manifest fails the whole load (fail closed).
        let cfg = SourcesConfig {
            manifests: vec![PathBuf::from("a.yaml"), PathBuf::from("missing.yaml")],
        };
        let err = load_sources(&cfg, &dir).unwrap_err();
        assert!(matches!(err, ManifestError::Io { .. }), "{err}");
        assert!(err.to_string().contains("Fix:"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
