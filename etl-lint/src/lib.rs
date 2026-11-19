//! Local static analysis + strict parsing for CHIMNEY pipeline configs
//! (CHIMNEY 10/10 lane C6 — the dbt steal, BENCHMARK.md §5 C6).
//!
//! Validate the whole config before any run touches data; config typos
//! are errors. Everything here is local: **zero network access, zero
//! filesystem writes** — the crate only reads the config file it is
//! handed (plus `exists` checks on the paths named inside it).
//!
//! # Config-file format
//!
//! The pipeline has no config-file format of its own today (drivers
//! take CLI flags and construct config structs in code), so this crate
//! defines the file shape a later `chimney lint` command will accept:
//! a TOML, YAML, or JSON document of named sections, one per config
//! struct. Keys are the struct fields verbatim; the drift tests in this
//! crate assert the key tables below still match the structs' source.
//!
//! ```toml
//! [load]      # etl-load-embeddings::LoadConfig
//! db_path = "working-copy.sqlite"
//! input_files = ["out.jsonl"]
//! input_text_files = []
//! batch_size = 500
//! dims = 0
//! created_at = ""
//! rejected_dir = ""
//!
//! [fallback]  # etl-embed::FallbackProviderConfig
//! provider = "gemini"
//! batch_size = 32
//! pace_secs = 4
//! workers = 1
//! input_type = "passage"
//!
//! [pipeline]  # etl-pipeline::PipelineConfig (the ingest run config)
//! run_dir = "run-001"
//! source_root = "corpus"
//! include_extensions = ["md"]
//! exclude_dirs = []
//! max_depth = 8
//! discovered_at = 0
//! run_id = "run-001"
//! db_path = "working-copy.sqlite"
//! model = "nvidia/nemotron-3.5-embed-1b"
//! model_config = "nemotron-3.5-embed-1b/passage/float32"
//! created_at = ""
//! embed_batch_size = 24
//! embed_max_attempts = 3
//! base_backoff_ms = 100
//! max_backoff_ms = 10000
//! max_items = 10000
//! [sources]   # etl-sources::SourcesConfig (lane E7)
//! manifests = ["sources/corpus-md.yaml"]
//! ```
//!
//! Unknown top-level keys and unknown keys inside a section are
//! [`FindingKind::UnknownKey`]; the structs themselves are also
//! `#[serde(deny_unknown_fields)]`, so a typo errors at parse time too.
//!
//! # Checks
//!
//! - unknown keys (strict, per section and top level)
//! - missing required fields (fields with no serde default and no
//!   `Option` — exactly the fields serde would reject as missing)
//! - paths that do not exist on disk (relative paths resolve against
//!   the config file's parent directory for [`analyze_config`], and
//!   against the current directory for [`analyze_text`])
//! - provider / model names not in the known set (derived from the
//!   code — see [`KNOWN_PROVIDERS`] / [`KNOWN_MODELS`]; nothing invented)
//! - model/config/dims agreement with the provider table, and the
//!   all-or-none identity rule — the same rules as
//!   `LoadConfig::validate`, checked before the run
//! - numeric values out of sane range (non-positive limits, negative
//!   values where the field is unsigned, floats where an integer is
//!   required) and wrong-typed values
//!
//! # Bounds
//!
//! Config inputs are capped at [`MAX_CONFIG_BYTES`] (16 MiB); anything
//! larger is reported as a single [`FindingKind::Unreadable`] finding
//! instead of being read.

use serde_json::Value;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Known sets — derived from the code, nothing invented.
// ---------------------------------------------------------------------------

/// One known (provider, model, dims) triple.
///
/// Source: `provider_table()` in
/// `etl-load-embeddings/src/config.rs` — the canonical provider table
/// (10 entries). The three fallback rows agree with
/// `FallbackProviderKind::{as_cli_arg, model_id, expected_dims}` in
/// `etl-embed/src/fb_provider.rs`, the five provider names agree with
/// `EmbedProviderId` in `etl-exchange/src/plan.rs`, and the five
/// Cloudflare rows agree with the cf-embed model table
/// (`etl-embed/src/cf_provider.rs`, `CloudflareModelTable`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelInfo {
    pub provider: &'static str,
    pub model: &'static str,
    pub dims: usize,
}

/// The known provider names: `nvidia`, `gemini`, `mistral`, `cohere`,
/// `cloudflare`.
pub const KNOWN_PROVIDERS: &[&str] = &["nvidia", "gemini", "mistral", "cohere", "cloudflare"];

/// The known embed models (10), with their provider and dims.
pub const KNOWN_MODELS: &[ModelInfo] = &[
    ModelInfo {
        provider: "gemini",
        model: "gemini-embedding-001",
        dims: 3072,
    },
    ModelInfo {
        provider: "mistral",
        model: "mistral-embed",
        dims: 1024,
    },
    ModelInfo {
        provider: "cohere",
        model: "embed-english-v3.0",
        dims: 1024,
    },
    ModelInfo {
        provider: "nvidia",
        model: "nvidia/nemotron-3.5-embed-1b",
        dims: 2048,
    },
    ModelInfo {
        provider: "nvidia",
        model: "nvidia/nemotron-3-embed-1b",
        dims: 2048,
    },
    ModelInfo {
        provider: "cloudflare",
        model: "@cf/baai/bge-m3",
        dims: 1024,
    },
    ModelInfo {
        provider: "cloudflare",
        model: "@cf/baai/bge-base-en-v1.5",
        dims: 768,
    },
    ModelInfo {
        provider: "cloudflare",
        model: "@cf/baai/bge-small-en-v1.5",
        dims: 384,
    },
    ModelInfo {
        provider: "cloudflare",
        model: "@cf/baai/bge-large-en-v1.5",
        dims: 1024,
    },
    ModelInfo {
        provider: "cloudflare",
        model: "@cf/qwen/qwen3-embedding-0.6b",
        dims: 1024,
    },
];

/// The fallback providers: `gemini`, `mistral`, `cohere` — the only
/// `FallbackProviderKind` variants (`etl-embed/src/fb_provider.rs`),
/// i.e. the only values a `[fallback]` section's `provider` may take.
/// NVIDIA and Cloudflare are not fallback providers: they have their
/// own binaries (`nv-embed`, `cf-embed`).
pub const FALLBACK_PROVIDERS: &[&str] = &["gemini", "mistral", "cohere"];

/// The config string the provider table records for a model
/// (`<model>/<input_type>/float32`). Source: `provider_table()` in
/// `etl-load-embeddings/src/config.rs`.
pub fn table_config_for_model(model: &str) -> Option<&'static str> {
    Some(match model {
        "gemini-embedding-001" => "gemini-embedding-001/passage/float32",
        "mistral-embed" => "mistral-embed/passage/float32",
        "embed-english-v3.0" => "embed-english-v3.0/search_document/float32",
        "nvidia/nemotron-3.5-embed-1b" => "nemotron-3.5-embed-1b/passage/float32",
        "nvidia/nemotron-3-embed-1b" => "nemotron-3-embed-1b/passage/float32",
        "@cf/baai/bge-m3" => "@cf/baai/bge-m3/passage/float32",
        "@cf/baai/bge-base-en-v1.5" => "@cf/baai/bge-base-en-v1.5/passage/float32",
        "@cf/baai/bge-small-en-v1.5" => "@cf/baai/bge-small-en-v1.5/passage/float32",
        "@cf/baai/bge-large-en-v1.5" => "@cf/baai/bge-large-en-v1.5/passage/float32",
        "@cf/qwen/qwen3-embedding-0.6b" => "@cf/qwen/qwen3-embedding-0.6b/passage/float32",
        _ => return None,
    })
}

pub fn lookup_model(model: &str) -> Option<&'static ModelInfo> {
    KNOWN_MODELS.iter().find(|m| m.model == model)
}

// ---------------------------------------------------------------------------
// Key tables — one per config struct. The drift tests assert these
// still match the structs' fields in source.
// ---------------------------------------------------------------------------

/// `[load]` keys = `LoadConfig` fields
/// (`etl-load-embeddings/src/config.rs`).
pub const LOAD_KEYS: &[&str] = &[
    "db_path",
    "input_files",
    "input_text_files",
    "model",
    "config",
    "dims",
    "created_at",
    "batch_size",
    "manifest_path",
    "rejected_dir",
    "max_provider_bytes",
    // E9: per-contract drift-mode overrides (contract -> mode).
    "drift_overrides",
];

/// `[load]` required keys: fields with no serde default and no
/// `Option`. `model` / `config` / `manifest_path` are `Option`
/// (optional); `max_provider_bytes` and `drift_overrides` have serde
/// defaults (optional).
pub const LOAD_REQUIRED: &[&str] = &[
    "db_path",
    "input_files",
    "input_text_files",
    "dims",
    "created_at",
    "batch_size",
    "rejected_dir",
];

/// `[fallback]` keys = `FallbackProviderConfig` fields
/// (`etl-embed/src/fb_provider.rs`).
pub const FALLBACK_KEYS: &[&str] = &[
    "provider",
    "batch_size",
    "pace_secs",
    "workers",
    "input_type",
    "max_provider_bytes",
];

/// `[fallback]` required keys. `max_provider_bytes` has a serde
/// default (optional); the rest are required.
pub const FALLBACK_REQUIRED: &[&str] =
    &["provider", "batch_size", "pace_secs", "workers", "input_type"];

/// `[pipeline]` keys = `PipelineConfig` fields
/// (`etl-pipeline/src/flow.rs`).
pub const PIPELINE_KEYS: &[&str] = &[
    "run_dir",
    "source_root",
    "include_extensions",
    "exclude_dirs",
    "max_depth",
    "discovered_at",
    "run_id",
    "db_path",
    "model",
    "model_config",
    "created_at",
    "embed_batch_size",
    "embed_max_attempts",
    "base_backoff_ms",
    "max_backoff_ms",
    "max_items",
    "fail_after_stage",
];

/// `[pipeline]` required keys: every field except `fail_after_stage`
/// (`Option`, optional).
pub const PIPELINE_REQUIRED: &[&str] = &[
    "run_dir",
    "source_root",
    "include_extensions",
    "exclude_dirs",
    "max_depth",
    "discovered_at",
    "run_id",
    "db_path",
    "model",
    "model_config",
    "created_at",
    "embed_batch_size",
    "embed_max_attempts",
    "base_backoff_ms",
    "max_backoff_ms",
    "max_items",
];

/// Top-level section names.
pub const SECTIONS: &[&str] = &["load", "fallback", "pipeline", "sources"];

/// `[sources]` keys = `SourcesConfig` fields
/// (`etl-sources/src/lib.rs`, lane E7).
pub const SOURCES_KEYS: &[&str] = &["manifests"];

/// `[sources]` required keys.
pub const SOURCES_REQUIRED: &[&str] = &["manifests"];

/// Valid `fail_after_stage` values, from the `PipelineConfig` doc
/// comment (`etl-pipeline/src/flow.rs`).
pub const FAIL_AFTER_STAGES: &[&str] =
    &["custody", "parse", "extract", "embed", "stage"];

/// Max config input size (bytes). Larger inputs are reported, not read.
pub const MAX_CONFIG_BYTES: usize = 16 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Findings
// ---------------------------------------------------------------------------

/// What kind of problem a finding reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FindingKind {
    /// A key the config schema does not know (a typo, or a key from
    /// another section).
    UnknownKey,
    /// A required field is absent.
    MissingField,
    /// A path named in the config does not exist on disk.
    UnresolvedPath,
    /// A provider name not in the known set.
    InvalidProvider,
    /// A model name not in the known set.
    InvalidModel,
    /// A value of the wrong type, out of sane range, or disagreeing
    /// with another field (e.g. model/config/dims mismatch).
    BadValue,
    /// The document does not parse in its format.
    ParseError,
    /// The file could not be read, is too large, or has an unknown
    /// extension.
    Unreadable,
    /// A value shaped like a secret — a credential value where only
    /// a reference by name belongs (lane E7: manifests).
    SecretValue,
    /// A source kind not in the known set (lane E7: manifests).
    InvalidKind,
}

impl FindingKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            FindingKind::UnknownKey => "unknown-key",
            FindingKind::MissingField => "missing-field",
            FindingKind::UnresolvedPath => "unresolved-path",
            FindingKind::InvalidProvider => "invalid-provider",
            FindingKind::InvalidModel => "invalid-model",
            FindingKind::BadValue => "bad-value",
            FindingKind::ParseError => "parse-error",
            FindingKind::Unreadable => "unreadable",
            FindingKind::SecretValue => "secret-value",
            FindingKind::InvalidKind => "invalid-kind",
        }
    }
}

/// One lint finding: a typed problem at a (best-effort) location.
///
/// `line` / `column` are 1-based. For parse errors they come from the
/// parser (exact). For semantic findings they are a best-effort text
/// search for the offending key in the source (the value parsers do
/// not carry spans); `None` when the key is not found in the text
/// (e.g. a missing field has no location by definition).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub kind: FindingKind,
    /// Config file the finding came from; `None` for
    /// [`analyze_text`] inputs.
    pub file: Option<PathBuf>,
    pub line: Option<usize>,
    pub column: Option<usize>,
    /// Dotted key path, e.g. `load.db_path` or `fallback.provider`;
    /// `None` for whole-document findings (parse errors, unreadable).
    pub key: Option<String>,
    /// One-line message.
    pub message: String,
}

impl Finding {
    fn new(
        kind: FindingKind,
        file: Option<PathBuf>,
        key: Option<String>,
        message: String,
    ) -> Self {
        Finding {
            kind,
            file,
            line: None,
            column: None,
            key,
            message,
        }
    }

    fn at(mut self, line: usize, column: usize) -> Self {
        self.line = Some(line);
        self.column = Some(column);
        self
    }

    /// One-line rendering for CLI output:
    /// `file:line:col: [kind] key: message` (parts omitted when absent).
    pub fn render(&self) -> String {
        let mut s = String::new();
        if let Some(f) = &self.file {
            s.push_str(&f.display().to_string());
            if let (Some(l), Some(c)) = (self.line, self.column) {
                s.push_str(&format!(":{l}:{c}"));
            } else if let Some(l) = self.line {
                s.push_str(&format!(":{l}"));
            }
            s.push_str(": ");
        } else if let (Some(l), Some(c)) = (self.line, self.column) {
            s.push_str(&format!("{l}:{c}: "));
        }
        s.push_str(&format!("[{}] ", self.kind.as_str()));
        if let Some(k) = &self.key {
            s.push_str(&format!("{k}: "));
        }
        s.push_str(&self.message);
        s
    }
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.render())
    }
}

// ---------------------------------------------------------------------------
// Format
// ---------------------------------------------------------------------------

/// A config file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigFormat {
    Toml,
    Yaml,
    Json,
}

impl ConfigFormat {
    /// Detect the format from a file extension (`toml`, `yaml`,
    /// `yml`, `json`; case-insensitive). `None` for anything else.
    pub fn from_extension(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "toml" => Some(ConfigFormat::Toml),
            "yaml" | "yml" => Some(ConfigFormat::Yaml),
            "json" => Some(ConfigFormat::Json),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            ConfigFormat::Toml => "toml",
            ConfigFormat::Yaml => "yaml",
            ConfigFormat::Json => "json",
        }
    }
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// Analyze a config file on disk. Reads only; never writes.
///
/// The format is detected from the file extension. Relative paths
/// named inside the config resolve against the config file's parent
/// directory. An unreadable file, an unknown extension, or an
/// oversize file yields a single [`FindingKind::Unreadable`] finding;
/// a syntax error yields a single [`FindingKind::ParseError`] finding.
pub fn analyze_config(path: &Path) -> Vec<Finding> {
    let file = Some(path.to_path_buf());
    let format = match ConfigFormat::from_extension(path) {
        Some(f) => f,
        None => {
            return vec![Finding::new(
                FindingKind::Unreadable,
                file,
                None,
                format!(
                    "unknown config file extension (expected .toml, .yaml, .yml, or .json): {}",
                    path.display()
                ),
            )];
        }
    };
    // Bounded read (C2/C4 doctrine): refuse oversize inputs up front.
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.len() > MAX_CONFIG_BYTES as u64 {
            return vec![Finding::new(
                FindingKind::Unreadable,
                file,
                None,
                format!(
                    "config file too large: {} bytes (max {})",
                    meta.len(),
                    MAX_CONFIG_BYTES
                ),
            )];
        }
    }
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            return vec![Finding::new(
                FindingKind::Unreadable,
                file,
                None,
                format!("cannot read config file {}: {e}", path.display()),
            )];
        }
    };
    let base_dir = path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    analyze_text_with_base(&text, format, &base_dir, file)
}

/// Analyze config text in a known format. Relative paths named inside
/// the config resolve against the current directory. No file is read
/// or written.
pub fn analyze_text(text: &str, format: ConfigFormat) -> Vec<Finding> {
    analyze_text_with_base(text, format, Path::new("."), None)
}

fn analyze_text_with_base(
    text: &str,
    format: ConfigFormat,
    base_dir: &Path,
    file: Option<PathBuf>,
) -> Vec<Finding> {
    if text.len() > MAX_CONFIG_BYTES {
        return vec![Finding::new(
            FindingKind::Unreadable,
            file,
            None,
            format!(
                "config text too large: {} bytes (max {})",
                text.len(),
                MAX_CONFIG_BYTES
            ),
        )];
    }
    let mut findings = Vec::new();
    let value = match parse(text, format, &file, &mut findings) {
        Some(v) => v,
        None => return findings,
    };
    let doc = match value.as_object() {
        Some(m) => m,
        None => {
            findings.push(Finding::new(
                FindingKind::ParseError,
                file,
                None,
                "top-level config must be a mapping/table of sections (load, fallback, pipeline, sources)"
                    .to_string(),
            ));
            return findings;
        }
    };

    let ctx = Ctx {
        text,
        base_dir,
        file: file.clone(),
    };

    // Top-level keys must be known sections.
    for key in doc.keys() {
        if !SECTIONS.contains(&key.as_str()) {
            findings.push(ctx.unknown_key(
                key,
                format!(
                    "unknown top-level key \"{key}\" (known sections: load, fallback, pipeline, sources)"
                ),
            ));
        }
    }

    if let Some(section) = doc.get("load") {
        check_load(section, &ctx, &mut findings);
    }
    if let Some(section) = doc.get("fallback") {
        check_fallback(section, &ctx, &mut findings);
    }
    if let Some(section) = doc.get("pipeline") {
        check_pipeline(section, &ctx, &mut findings);
    }
    if let Some(section) = doc.get("sources") {
        check_sources(section, &ctx, &mut findings);
    }
    findings
}

// ---------------------------------------------------------------------------
// Parsing (value-level; line/col for syntax errors comes from the parser)
// ---------------------------------------------------------------------------

/// Parse config text into a JSON value. On syntax error pushes one
/// `ParseError` finding (with the parser's line/col) and returns
/// `None`. YAML non-string mapping keys push a `BadValue` finding and
/// are skipped (the rest of the document still lints).
fn parse(
    text: &str,
    format: ConfigFormat,
    file: &Option<PathBuf>,
    findings: &mut Vec<Finding>,
) -> Option<Value> {
    match format {
        ConfigFormat::Json => match serde_json::from_str::<Value>(text) {
            Ok(v) => Some(v),
            Err(e) => {
                findings.push(
                    Finding::new(
                        FindingKind::ParseError,
                        file.clone(),
                        None,
                        format!("invalid JSON: {e}"),
                    )
                    .at(e.line(), e.column()),
                );
                None
            }
        },
        ConfigFormat::Toml => match text.parse::<toml::Table>() {
            Ok(table) => Some(Value::Object(
                table
                    .into_iter()
                    .map(|(k, v)| (k, toml_to_json(v)))
                    .collect(),
            )),
            Err(e) => {
                let mut f = Finding::new(
                    FindingKind::ParseError,
                    file.clone(),
                    None,
                    format!("invalid TOML: {e}"),
                );
                if let Some(span) = e.span() {
                    let (line, col) = byte_offset_to_line_col(text, span.start);
                    f = f.at(line, col);
                }
                findings.push(f);
                None
            }
        },
        ConfigFormat::Yaml => match serde_yaml::from_str::<serde_yaml::Value>(text) {
            Ok(v) => Some(yaml_to_json(v, file, findings)),
            Err(e) => {
                let mut f = Finding::new(
                    FindingKind::ParseError,
                    file.clone(),
                    None,
                    format!("invalid YAML: {e}"),
                );
                if let Some(loc) = e.location() {
                    f = f.at(loc.line(), loc.column());
                }
                findings.push(f);
                None
            }
        },
    }
}

fn toml_to_json(v: toml::Value) -> Value {
    match v {
        toml::Value::String(s) => Value::String(s),
        toml::Value::Integer(i) => Value::Number(i.into()),
        toml::Value::Float(f) => serde_json::Number::from_f64(f)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        toml::Value::Boolean(b) => Value::Bool(b),
        toml::Value::Datetime(dt) => Value::String(dt.to_string()),
        toml::Value::Array(a) => Value::Array(a.into_iter().map(toml_to_json).collect()),
        toml::Value::Table(t) => Value::Object(
            t.into_iter().map(|(k, v)| (k, toml_to_json(v))).collect(),
        ),
    }
}

fn yaml_to_json(
    v: serde_yaml::Value,
    file: &Option<PathBuf>,
    findings: &mut Vec<Finding>,
) -> Value {
    match v {
        serde_yaml::Value::Null => Value::Null,
        serde_yaml::Value::Bool(b) => Value::Bool(b),
        serde_yaml::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::Number(i.into())
            } else if let Some(u) = n.as_u64() {
                Value::Number(u.into())
            } else if let Some(f) = n.as_f64() {
                serde_json::Number::from_f64(f)
                    .map(Value::Number)
                    .unwrap_or(Value::Null)
            } else {
                Value::Null
            }
        }
        serde_yaml::Value::String(s) => Value::String(s),
        serde_yaml::Value::Sequence(s) => Value::Array(
            s.into_iter()
                .map(|v| yaml_to_json(v, file, findings))
                .collect(),
        ),
        serde_yaml::Value::Mapping(m) => {
            let mut out = serde_json::Map::new();
            for (k, v) in m {
                match k.as_str() {
                    Some(s) => {
                        out.insert(s.to_string(), yaml_to_json(v, file, findings));
                    }
                    None => {
                        findings.push(Finding::new(
                            FindingKind::BadValue,
                            file.clone(),
                            None,
                            "mapping key is not a string; config keys must be strings".to_string(),
                        ));
                    }
                }
            }
            Value::Object(out)
        }
        serde_yaml::Value::Tagged(t) => yaml_to_json(t.value, file, findings),
    }
}

fn byte_offset_to_line_col(text: &str, offset: usize) -> (usize, usize) {
    let mut line = 1usize;
    let mut col = 1usize;
    for (i, ch) in text.char_indices() {
        if i >= offset {
            break;
        }
        if ch == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

// ---------------------------------------------------------------------------
// Section checks
// ---------------------------------------------------------------------------

struct Ctx<'a> {
    text: &'a str,
    base_dir: &'a Path,
    file: Option<PathBuf>,
}

impl Ctx<'_> {
    /// Best-effort location of a key in the source text: first line
    /// containing the bare key name as a word-ish token. The value
    /// parsers do not carry spans, so this is a text search, not a
    /// parse position — documented as best-effort on [`Finding`].
    fn locate(&self, dotted_key: &str) -> Option<(usize, usize)> {
        let key = dotted_key.rsplit('.').next().unwrap_or(dotted_key);
        for (i, line) in self.text.lines().enumerate() {
            if let Some(col) = find_key_token(line, key) {
                return Some((i + 1, col + 1));
            }
        }
        None
    }

    fn finding(
        &self,
        kind: FindingKind,
        dotted_key: &str,
        message: String,
    ) -> Finding {
        let mut f = Finding::new(
            kind,
            self.file.clone(),
            Some(dotted_key.to_string()),
            message,
        );
        if let Some((line, col)) = self.locate(dotted_key) {
            f = f.at(line, col);
        }
        f
    }

    fn unknown_key(&self, key: &str, message: String) -> Finding {
        self.finding(FindingKind::UnknownKey, key, message)
    }

    fn resolve(&self, raw: &str) -> PathBuf {
        let p = PathBuf::from(raw);
        if p.is_absolute() {
            p
        } else {
            self.base_dir.join(p)
        }
    }
}

/// Find `key` in one source line as a standalone token: it must be
/// followed by `"`, `:`, `=`, whitespace, or end of line (covers
/// `"key":`, `key =`, `key:` shapes) and preceded by start, `"`,
/// whitespace, or a section bracket. Returns the byte column.
fn find_key_token(line: &str, key: &str) -> Option<usize> {
    let mut start = 0;
    while let Some(idx) = line[start..].find(key) {
        let abs = start + idx;
        let before_ok = abs == 0
            || matches!(
                line.as_bytes().get(abs - 1),
                Some(b'"') | Some(b' ') | Some(b'\t') | Some(b'[')
            );
        let after = line.as_bytes().get(abs + key.len());
        let after_ok = matches!(after, None | Some(b'"') | Some(b':') | Some(b'=') | Some(b' ') | Some(b'\t'));
        if before_ok && after_ok {
            return Some(abs);
        }
        start = abs + 1;
    }
    None
}

fn dotted(section: &str, key: &str) -> String {
    format!("{section}.{key}")
}

/// Shared section prologue: the section must be a mapping; unknown
/// keys and missing required keys are reported. Returns the object
/// map, or `None` when the section is not a mapping (finding pushed).
fn check_section_shape<'a>(
    section: &'a Value,
    name: &str,
    known: &[&str],
    required: &[&str],
    ctx: &Ctx,
    findings: &mut Vec<Finding>,
) -> Option<&'a serde_json::Map<String, Value>> {
    let obj = match section.as_object() {
        Some(m) => m,
        None => {
            findings.push(Finding::new(
                FindingKind::BadValue,
                ctx.file.clone(),
                Some(name.to_string()),
                format!("section \"{name}\" must be a mapping/table, got {}", type_name(section)),
            ));
            return None;
        }
    };
    for key in obj.keys() {
        if !known.contains(&key.as_str()) {
            findings.push(ctx.finding(
                FindingKind::UnknownKey,
                &dotted(name, key),
                format!("unknown key \"{key}\" in section \"{name}\" (typo? known keys: {})", known.join(", ")),
            ));
        }
    }
    for key in required {
        if !obj.contains_key(*key) {
            findings.push(Finding::new(
                FindingKind::MissingField,
                ctx.file.clone(),
                Some(dotted(name, key)),
                format!("missing required field \"{key}\" in section \"{name}\""),
            ));
        }
    }
    Some(obj)
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                "integer"
            } else {
                "number"
            }
        }
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "mapping",
    }
}

/// Expect a string value; `None` when absent/null (caller decides
/// whether absence matters), `Some("")` never returned for a
/// present-but-wrong-typed value (finding pushed, `None` returned).
fn expect_string(
    obj: &serde_json::Map<String, Value>,
    section: &str,
    key: &str,
    ctx: &Ctx,
    findings: &mut Vec<Finding>,
) -> Option<String> {
    match obj.get(key) {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(other) => {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                &dotted(section, key),
                format!(
                    "\"{key}\" must be a string, got {}",
                    type_name(other)
                ),
            ));
            None
        }
    }
}

/// Expect an unsigned integer value. Negative or fractional numbers
/// and wrong types are `BadValue` findings.
fn expect_usize(
    obj: &serde_json::Map<String, Value>,
    section: &str,
    key: &str,
    ctx: &Ctx,
    findings: &mut Vec<Finding>,
) -> Option<u64> {
    match obj.get(key) {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                Some(u)
            } else {
                findings.push(ctx.finding(
                    FindingKind::BadValue,
                    &dotted(section, key),
                    format!(
                        "\"{key}\" must be a non-negative integer, got {n}"
                    ),
                ));
                None
            }
        }
        Some(other) => {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                &dotted(section, key),
                format!(
                    "\"{key}\" must be a non-negative integer, got {}",
                    type_name(other)
                ),
            ));
            None
        }
    }
}

/// A value that must be >= 1 (a limit / count). Absent/null is the
/// caller's problem (missing-field check); present values are checked.
fn check_positive(
    obj: &serde_json::Map<String, Value>,
    section: &str,
    key: &str,
    ctx: &Ctx,
    findings: &mut Vec<Finding>,
) {
    if let Some(v) = expect_usize(obj, section, key, ctx, findings) {
        if v == 0 {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                &dotted(section, key),
                format!("\"{key}\" must be >= 1, got 0"),
            ));
        }
    }
}

/// A path value that must exist on disk when present and non-empty.
/// Empty string means "unset/derived" for the fields that treat it
/// that way (rejected_dir); callers pass `allow_empty` accordingly.
fn check_path_exists(
    obj: &serde_json::Map<String, Value>,
    section: &str,
    key: &str,
    allow_empty: bool,
    ctx: &Ctx,
    findings: &mut Vec<Finding>,
) {
    let Some(raw) = expect_string(obj, section, key, ctx, findings) else {
        return;
    };
    if raw.is_empty() {
        if !allow_empty {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                &dotted(section, key),
                format!("\"{key}\" must not be empty"),
            ));
        }
        return;
    }
    if !ctx.resolve(&raw).exists() {
        findings.push(ctx.finding(
            FindingKind::UnresolvedPath,
            &dotted(section, key),
            format!("path does not exist: {raw}"),
        ));
    }
}

/// A list of paths; each element must be a string naming an existing
/// path. `allow_empty_list` false means an empty list is itself a
/// `BadValue` (mirrors `ConfigError::NoInputs` for input_files);
/// `what` names one list item in that message ("input file",
/// "source manifest").
fn check_path_list(
    obj: &serde_json::Map<String, Value>,
    section: &str,
    key: &str,
    allow_empty_list: bool,
    what: &str,
    ctx: &Ctx,
    findings: &mut Vec<Finding>,
) {
    let Some(v) = obj.get(key) else { return };
    let Some(list) = v.as_array() else {
        if !v.is_null() {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                &dotted(section, key),
                format!("\"{key}\" must be a list of paths, got {}", type_name(v)),
            ));
        }
        return;
    };
    if list.is_empty() && !allow_empty_list {
        findings.push(ctx.finding(
            FindingKind::BadValue,
            &dotted(section, key),
            format!("\"{key}\" must list at least one {what}"),
        ));
        return;
    }
    for (i, item) in list.iter().enumerate() {
        match item.as_str() {
            Some(raw) => {
                if raw.is_empty() {
                    findings.push(ctx.finding(
                        FindingKind::BadValue,
                        &dotted(section, key),
                        format!("\"{key}[{i}]\" must not be empty"),
                    ));
                } else if !ctx.resolve(raw).exists() {
                    findings.push(ctx.finding(
                        FindingKind::UnresolvedPath,
                        &dotted(section, key),
                        format!("path does not exist: {raw}"),
                    ));
                }
            }
            None => {
                findings.push(ctx.finding(
                    FindingKind::BadValue,
                    &dotted(section, key),
                    format!(
                        "\"{key}[{i}]\" must be a path string, got {}",
                        type_name(item)
                    ),
                ));
            }
        }
    }
}

fn check_load(section: &Value, ctx: &Ctx, findings: &mut Vec<Finding>) {
    let Some(obj) =
        check_section_shape(section, "load", LOAD_KEYS, LOAD_REQUIRED, ctx, findings)
    else {
        return;
    };
    // Paths (mirrors LoadConfig::validate: db + inputs must exist;
    // rejected_dir is NOT existence-checked — it is derived/created).
    check_path_exists(obj, "load", "db_path", false, ctx, findings);
    check_path_list(obj, "load", "input_files", false, "input file", ctx, findings);
    check_path_list(obj, "load", "input_text_files", true, "input file", ctx, findings);
    if obj.contains_key("manifest_path") {
        check_path_exists(obj, "load", "manifest_path", false, ctx, findings);
    }
    // rejected_dir: must be a string when present; empty = derive.
    expect_string(obj, "load", "rejected_dir", ctx, findings);
    // created_at: must be a string when present; empty = fill with now().
    expect_string(obj, "load", "created_at", ctx, findings);
    // Limits.
    check_positive(obj, "load", "batch_size", ctx, findings);
    if obj.contains_key("max_provider_bytes") {
        check_positive(obj, "load", "max_provider_bytes", ctx, findings);
    }
    // E9: drift_overrides must be a mapping of contract name ->
    // drift mode (freeze | warn | absorb). The contract NAMES are
    // the loader's to validate (fail-closed against its contract
    // registry at run start) — the lint only checks the shape and
    // the mode values, since it has no etl-schema dependency.
    if let Some(overrides) = obj.get("drift_overrides") {
        match overrides.as_object() {
            None => findings.push(ctx.finding(
                FindingKind::BadValue,
                "load.drift_overrides",
                format!(
                    "drift_overrides must be a mapping of contract name to drift mode, got {}",
                    type_name(overrides)
                ),
            )),
            Some(map) => {
                for (contract, mode) in map {
                    let ok = mode
                        .as_str()
                        .is_some_and(|m| matches!(m, "freeze" | "warn" | "absorb"));
                    if !ok {
                        findings.push(ctx.finding(
                            FindingKind::BadValue,
                            &format!("load.drift_overrides.{contract}"),
                            format!(
                                "drift mode for contract \"{contract}\" must be freeze, warn, or absorb, got {mode}"
                            ),
                        ));
                    }
                }
            }
        }
    }
    // Identity: model/config/dims all set or all unset (dims 0 =
    // unset), agreeing with the provider table — LoadConfig::validate.
    // Empty strings / 0 normalize to None (C9), so the match below
    // binds the values directly instead of unwrapping them.
    let model = expect_string(obj, "load", "model", ctx, findings)
        .filter(|m| !m.is_empty());
    let config = expect_string(obj, "load", "config", ctx, findings)
        .filter(|c| !c.is_empty());
    let dims = expect_usize(obj, "load", "dims", ctx, findings).filter(|d| *d != 0);
    match (model, config, dims) {
        (None, None, None) => {}
        (Some(model), Some(config), Some(dims)) => {
            match lookup_model(&model) {
                None => {
                    findings.push(ctx.finding(
                        FindingKind::InvalidModel,
                        "load.model",
                        format!("unknown model \"{model}\" (not in the provider table)"),
                    ));
                }
                Some(info) => {
                    if let Some(expected) = table_config_for_model(&model) {
                        if config != expected {
                            findings.push(ctx.finding(
                                FindingKind::BadValue,
                                "load.config",
                                format!(
                                    "config mismatch for model {model}: expected {expected}, got {config}"
                                ),
                            ));
                        }
                    }
                    if dims as usize != info.dims {
                        findings.push(ctx.finding(
                            FindingKind::BadValue,
                            "load.dims",
                            format!(
                                "dims mismatch for model {model}: expected {}, got {dims}",
                                info.dims
                            ),
                        ));
                    }
                }
            }
        }
        _ => {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "load.model",
                "partial configured identity: model/config/dims must be all set or all unset"
                    .to_string(),
            ));
        }
    }
}

fn check_fallback(section: &Value, ctx: &Ctx, findings: &mut Vec<Finding>) {
    let Some(obj) = check_section_shape(
        section,
        "fallback",
        FALLBACK_KEYS,
        FALLBACK_REQUIRED,
        ctx,
        findings,
    ) else {
        return;
    };
    if let Some(provider) = expect_string(obj, "fallback", "provider", ctx, findings) {
        if !FALLBACK_PROVIDERS.contains(&provider.as_str()) {
            findings.push(ctx.finding(
                FindingKind::InvalidProvider,
                "fallback.provider",
                format!(
                    "unknown fallback provider \"{provider}\" (known: {})",
                    FALLBACK_PROVIDERS.join(", ")
                ),
            ));
        }
    }
    check_positive(obj, "fallback", "batch_size", ctx, findings);
    check_positive(obj, "fallback", "workers", ctx, findings);
    if obj.contains_key("max_provider_bytes") {
        check_positive(obj, "fallback", "max_provider_bytes", ctx, findings);
    }
    // pace_secs is u64: any non-negative integer is fine; only the
    // type/range check applies.
    expect_usize(obj, "fallback", "pace_secs", ctx, findings);
    if let Some(input_type) = expect_string(obj, "fallback", "input_type", ctx, findings) {
        if input_type.is_empty() {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "fallback.input_type",
                "input_type must not be empty".to_string(),
            ));
        }
    }
}

fn check_pipeline(section: &Value, ctx: &Ctx, findings: &mut Vec<Finding>) {
    let Some(obj) = check_section_shape(
        section,
        "pipeline",
        PIPELINE_KEYS,
        PIPELINE_REQUIRED,
        ctx,
        findings,
    ) else {
        return;
    };
    check_path_exists(obj, "pipeline", "run_dir", false, ctx, findings);
    check_path_exists(obj, "pipeline", "source_root", false, ctx, findings);
    check_path_exists(obj, "pipeline", "db_path", false, ctx, findings);
    // String fields: type-checked only (empty run_id / created_at /
    // model_config are tolerated by the driver — resolve/derive).
    expect_string(obj, "pipeline", "run_id", ctx, findings);
    expect_string(obj, "pipeline", "created_at", ctx, findings);
    expect_string(obj, "pipeline", "model_config", ctx, findings);
    // List fields must be lists of strings.
    for key in ["include_extensions", "exclude_dirs"] {
        if let Some(v) = obj.get(key) {
            match v.as_array() {
                Some(list) => {
                    for (i, item) in list.iter().enumerate() {
                        if !item.is_string() {
                            findings.push(ctx.finding(
                                FindingKind::BadValue,
                                &dotted("pipeline", key),
                                format!(
                                    "\"{key}[{i}]\" must be a string, got {}",
                                    type_name(item)
                                ),
                            ));
                        }
                    }
                }
                None => {
                    if !v.is_null() {
                        findings.push(ctx.finding(
                            FindingKind::BadValue,
                            &dotted("pipeline", key),
                            format!(
                                "\"{key}\" must be a list of strings, got {}",
                                type_name(v)
                            ),
                        ));
                    }
                }
            }
        }
    }
    // Integer fields: type/range-checked; max_depth 0 is legal (u1
    // semantics: no descent), backoff 0 is legal (no backoff).
    expect_usize(obj, "pipeline", "max_depth", ctx, findings);
    expect_usize(obj, "pipeline", "base_backoff_ms", ctx, findings);
    expect_usize(obj, "pipeline", "max_backoff_ms", ctx, findings);
    // discovered_at is i64 (unix seconds): any integer is fine.
    if let Some(v) = obj.get("discovered_at") {
        if !v.is_i64() && !v.is_u64() && !v.is_null() {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "pipeline.discovered_at",
                format!(
                    "\"discovered_at\" must be an integer (unix seconds), got {}",
                    type_name(v)
                ),
            ));
        }
    }
    check_positive(obj, "pipeline", "embed_batch_size", ctx, findings);
    check_positive(obj, "pipeline", "embed_max_attempts", ctx, findings);
    check_positive(obj, "pipeline", "max_items", ctx, findings);
    // Model: must be a known model; model_config must agree with the
    // provider table when both are set (same rule the loader applies).
    let model = expect_string(obj, "pipeline", "model", ctx, findings);
    let model_config = expect_string(obj, "pipeline", "model_config", ctx, findings);
    if let Some(model) = model {
        if model.is_empty() {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "pipeline.model",
                "model must not be empty".to_string(),
            ));
        } else if lookup_model(&model).is_none() {
            findings.push(ctx.finding(
                FindingKind::InvalidModel,
                "pipeline.model",
                format!("unknown model \"{model}\" (not in the provider table)"),
            ));
        } else if let Some(cfg) = model_config {
            if !cfg.is_empty() {
                if let Some(expected) = table_config_for_model(&model) {
                    if cfg != expected {
                        findings.push(ctx.finding(
                            FindingKind::BadValue,
                            "pipeline.model_config",
                            format!(
                                "config mismatch for model {model}: expected {expected}, got {cfg}"
                            ),
                        ));
                    }
                }
            }
        }
    }
    // fail_after_stage: optional; when set it must name a real stage.
    if let Some(stage) = expect_string(obj, "pipeline", "fail_after_stage", ctx, findings) {
        if !FAIL_AFTER_STAGES.contains(&stage.as_str()) {
            findings.push(ctx.finding(
                FindingKind::BadValue,
                "pipeline.fail_after_stage",
                format!(
                    "unknown stage \"{stage}\" (known: {})",
                    FAIL_AFTER_STAGES.join(", ")
                ),
            ));
        }
    }
}

/// `[sources]` (lane E7): the source manifests a run loads. Each
/// manifest path must exist and be YAML — the manifest's own
/// contents are validated by `etl-sources`, not here.
fn check_sources(section: &Value, ctx: &Ctx, findings: &mut Vec<Finding>) {
    let Some(obj) = check_section_shape(
        section,
        "sources",
        SOURCES_KEYS,
        SOURCES_REQUIRED,
        ctx,
        findings,
    ) else {
        return;
    };
    check_path_list(obj, "sources", "manifests", false, "source manifest", ctx, findings);
    if let Some(list) = obj.get("manifests").and_then(|v| v.as_array()) {
        for (i, item) in list.iter().enumerate() {
            if let Some(raw) = item.as_str() {
                let ext = Path::new(raw)
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if ext != "yaml" && ext != "yml" {
                    findings.push(ctx.finding(
                        FindingKind::BadValue,
                        "sources.manifests",
                        format!(
                            "\"manifests[{i}]\" must be a YAML source manifest (.yaml or .yml), got {raw}"
                        ),
                    ));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(findings: &[Finding]) -> Vec<FindingKind> {
        findings.iter().map(|f| f.kind).collect()
    }

    fn keys(findings: &[Finding]) -> Vec<String> {
        findings
            .iter()
            .filter_map(|f| f.key.clone())
            .collect()
    }

    /// Paths that exist in every checkout: this crate's own dir and
    /// manifest. Used for valid-config fixtures (no writes anywhere).
    fn existing_dir() -> String {
        env!("CARGO_MANIFEST_DIR").to_string()
    }

    fn existing_file() -> String {
        format!("{}/Cargo.toml", env!("CARGO_MANIFEST_DIR"))
    }

    fn valid_load_json() -> String {
        format!(
            r#"{{
              "load": {{
                "db_path": "{db}",
                "input_files": ["{db}"],
                "input_text_files": [],
                "batch_size": 500,
                "dims": 0,
                "created_at": "",
                "rejected_dir": ""
              }}
            }}"#,
            db = existing_file()
        )
    }

    fn valid_fallback_json() -> String {
        r#"{
          "fallback": {
            "provider": "gemini",
            "batch_size": 32,
            "pace_secs": 4,
            "workers": 1,
            "input_type": "passage"
          }
        }"#
        .to_string()
    }

    fn valid_pipeline_json() -> String {
        format!(
            r#"{{
              "pipeline": {{
                "run_dir": "{dir}",
                "source_root": "{dir}",
                "include_extensions": ["md"],
                "exclude_dirs": [],
                "max_depth": 8,
                "discovered_at": 0,
                "run_id": "run-001",
                "db_path": "{db}",
                "model": "nvidia/nemotron-3.5-embed-1b",
                "model_config": "nemotron-3.5-embed-1b/passage/float32",
                "created_at": "",
                "embed_batch_size": 24,
                "embed_max_attempts": 3,
                "base_backoff_ms": 100,
                "max_backoff_ms": 10000,
                "max_items": 10000
              }}
            }}"#,
            dir = existing_dir(),
            db = existing_file()
        )
    }

    #[test]
    fn valid_config_passes_zero_findings_json() {
        let text = format!(
            "{{\n  \"load\": {},\n  \"fallback\": {},\n  \"pipeline\": {}\n}}",
            serde_json::from_str::<Value>(&valid_load_json()).unwrap()["load"],
            serde_json::from_str::<Value>(&valid_fallback_json()).unwrap()["fallback"],
            serde_json::from_str::<Value>(&valid_pipeline_json()).unwrap()["pipeline"],
        );
        let findings = analyze_text(&text, ConfigFormat::Json);
        assert!(findings.is_empty(), "expected zero findings, got: {findings:?}");
    }

    #[test]
    fn valid_config_passes_zero_findings_toml_and_yaml() {
        let dir = existing_dir();
        let db = existing_file();
        let toml = format!(
            "[load]\ndb_path = \"{db}\"\ninput_files = [\"{db}\"]\ninput_text_files = []\nbatch_size = 500\ndims = 0\ncreated_at = \"\"\nrejected_dir = \"\"\n\n[fallback]\nprovider = \"cohere\"\nbatch_size = 96\npace_secs = 3\nworkers = 1\ninput_type = \"search_document\"\n\n[pipeline]\nrun_dir = \"{dir}\"\nsource_root = \"{dir}\"\ninclude_extensions = [\"md\"]\nexclude_dirs = []\nmax_depth = 8\ndiscovered_at = 0\nrun_id = \"run-001\"\ndb_path = \"{db}\"\nmodel = \"@cf/baai/bge-m3\"\nmodel_config = \"@cf/baai/bge-m3/passage/float32\"\ncreated_at = \"\"\nembed_batch_size = 24\nembed_max_attempts = 3\nbase_backoff_ms = 100\nmax_backoff_ms = 10000\nmax_items = 10000\n"
        );
        let findings = analyze_text(&toml, ConfigFormat::Toml);
        assert!(findings.is_empty(), "TOML: expected zero findings, got: {findings:?}");

        let yaml = format!(
            "load:\n  db_path: \"{db}\"\n  input_files: [\"{db}\"]\n  input_text_files: []\n  batch_size: 500\n  dims: 0\n  created_at: \"\"\n  rejected_dir: \"\"\nfallback:\n  provider: mistral\n  batch_size: 32\n  pace_secs: 2\n  workers: 1\n  input_type: passage\npipeline:\n  run_dir: \"{dir}\"\n  source_root: \"{dir}\"\n  include_extensions: [md]\n  exclude_dirs: []\n  max_depth: 8\n  discovered_at: 0\n  run_id: run-001\n  db_path: \"{db}\"\n  model: gemini-embedding-001\n  model_config: gemini-embedding-001/passage/float32\n  created_at: \"\"\n  embed_batch_size: 24\n  embed_max_attempts: 3\n  base_backoff_ms: 100\n  max_backoff_ms: 10000\n  max_items: 10000\n"
        );
        let findings = analyze_text(&yaml, ConfigFormat::Yaml);
        assert!(findings.is_empty(), "YAML: expected zero findings, got: {findings:?}");
    }

    #[test]
    fn unknown_key_rejected_in_each_section_and_top_level() {
        let text = r#"{
          "loadd": {},
          "load": { "dbpath": "x", "db_path": "x" },
          "fallback": { "provder": "gemini" },
          "pipeline": { "modle": "x" }
        }"#;
        let findings = analyze_text(text, ConfigFormat::Json);
        let unknown: Vec<_> = findings
            .iter()
            .filter(|f| f.kind == FindingKind::UnknownKey)
            .collect();
        assert_eq!(unknown.len(), 4, "got: {findings:?}");
        let ks = keys(&findings);
        assert!(ks.contains(&"loadd".to_string()));
        assert!(ks.contains(&"load.dbpath".to_string()));
        assert!(ks.contains(&"fallback.provder".to_string()));
        assert!(ks.contains(&"pipeline.modle".to_string()));
        // The unknown key carries a best-effort location.
        let f = unknown.iter().find(|f| f.key.as_deref() == Some("load.dbpath")).unwrap();
        assert_eq!(f.line, Some(3));
        assert!(f.column.is_some());
    }

    #[test]
    fn missing_fields_reported() {
        let findings = analyze_text(r#"{"load": {}}"#, ConfigFormat::Json);
        let missing: Vec<_> = findings
            .iter()
            .filter(|f| f.kind == FindingKind::MissingField)
            .collect();
        // All 7 required load fields missing; nothing else fires on an
        // empty section (no values to type-check).
        assert_eq!(missing.len(), LOAD_REQUIRED.len(), "got: {findings:?}");
        for key in LOAD_REQUIRED {
            assert!(
                keys(&findings).contains(&format!("load.{key}")),
                "missing load.{key} not reported: {findings:?}"
            );
        }
        // Missing fields have no location by definition.
        assert!(missing.iter().all(|f| f.line.is_none()));
    }

    #[test]
    fn bad_paths_detected() {
        let text = r#"{
          "load": {
            "db_path": "/definitely/not/here.sqlite",
            "input_files": ["/definitely/not/here.jsonl"],
            "input_text_files": ["/definitely/not/here.txt"],
            "batch_size": 500,
            "dims": 0,
            "created_at": "",
            "rejected_dir": ""
          }
        }"#;
        let findings = analyze_text(text, ConfigFormat::Json);
        let unresolved: Vec<_> = findings
            .iter()
            .filter(|f| f.kind == FindingKind::UnresolvedPath)
            .collect();
        assert_eq!(unresolved.len(), 3, "got: {findings:?}");
        assert!(unresolved.iter().any(|f| f.message.contains("not/here.sqlite")));
    }

    #[test]
    fn empty_input_files_is_bad_value() {
        let text = format!(
            r#"{{"load": {{"db_path": "{db}", "input_files": [], "input_text_files": [], "batch_size": 500, "dims": 0, "created_at": "", "rejected_dir": ""}}}}"#,
            db = existing_file()
        );
        let findings = analyze_text(&text, ConfigFormat::Json);
        assert_eq!(findings.len(), 1, "got: {findings:?}");
        assert_eq!(findings[0].kind, FindingKind::BadValue);
        assert!(findings[0].message.contains("at least one"));
    }

    #[test]
    fn invalid_provider_detected() {
        let text = r#"{
          "fallback": {
            "provider": "openai",
            "batch_size": 32,
            "pace_secs": 4,
            "workers": 1,
            "input_type": "passage"
          }
        }"#;
        let findings = analyze_text(text, ConfigFormat::Json);
        assert_eq!(findings.len(), 1, "got: {findings:?}");
        assert_eq!(findings[0].kind, FindingKind::InvalidProvider);
        assert_eq!(findings[0].key.as_deref(), Some("fallback.provider"));
        // NVIDIA is a known provider but NOT a fallback provider.
        let text = text.replace("openai", "nvidia");
        let findings = analyze_text(&text, ConfigFormat::Json);
        assert_eq!(findings.len(), 1, "got: {findings:?}");
        assert_eq!(findings[0].kind, FindingKind::InvalidProvider);
    }

    #[test]
    fn invalid_model_detected() {
        let db = existing_file();
        // Unknown model in [load] (with a full identity, so the only
        // complaint is the model itself).
        let text = format!(
            r#"{{"load": {{"db_path": "{db}", "input_files": ["{db}"], "input_text_files": [], "model": "text-embedding-ada-002", "config": "text-embedding-ada-002/passage/float32", "dims": 1536, "batch_size": 500, "created_at": "", "rejected_dir": ""}}}}"#
        );
        let findings = analyze_text(&text, ConfigFormat::Json);
        assert_eq!(findings.len(), 1, "got: {findings:?}");
        assert_eq!(findings[0].kind, FindingKind::InvalidModel);
        // "auto" is an nv-embed CLI probe mode, not a config-file model.
        let text = format!(
            r#"{{"pipeline": {{"run_dir": "{d}", "source_root": "{d}", "include_extensions": ["md"], "exclude_dirs": [], "max_depth": 8, "discovered_at": 0, "run_id": "r", "db_path": "{db}", "model": "auto", "model_config": "", "created_at": "", "embed_batch_size": 24, "embed_max_attempts": 3, "base_backoff_ms": 100, "max_backoff_ms": 10000, "max_items": 10}}}}"#,
            d = existing_dir(),
            db = db
        );
        let findings = analyze_text(&text, ConfigFormat::Json);
        assert_eq!(findings.len(), 1, "got: {findings:?}");
        assert_eq!(findings[0].kind, FindingKind::InvalidModel);
    }

    #[test]
    fn model_config_dims_agreement_enforced() {
        let db = existing_file();
        // Wrong config string + wrong dims for a known model.
        let text = format!(
            r#"{{"load": {{"db_path": "{db}", "input_files": ["{db}"], "input_text_files": [], "model": "gemini-embedding-001", "config": "gemini-embedding-001/search_document/float32", "dims": 768, "batch_size": 500, "created_at": "", "rejected_dir": ""}}}}"#
        );
        let findings = analyze_text(&text, ConfigFormat::Json);
        assert_eq!(kinds(&findings), vec![FindingKind::BadValue, FindingKind::BadValue]);
        assert!(findings.iter().any(|f| f.message.contains("config mismatch")));
        assert!(findings.iter().any(|f| f.message.contains("dims mismatch")));
        // Partial identity: model set, config/dims unset.
        let text = format!(
            r#"{{"load": {{"db_path": "{db}", "input_files": ["{db}"], "input_text_files": [], "model": "gemini-embedding-001", "batch_size": 500, "dims": 0, "created_at": "", "rejected_dir": ""}}}}"#
        );
        let findings = analyze_text(&text, ConfigFormat::Json);
        assert_eq!(findings.len(), 1, "got: {findings:?}");
        assert!(findings[0].message.contains("partial configured identity"));
    }

    #[test]
    fn non_positive_and_negative_numbers_rejected() {
        let text = r#"{
          "fallback": {
            "provider": "gemini",
            "batch_size": 0,
            "pace_secs": -1,
            "workers": 0,
            "input_type": "passage",
            "max_provider_bytes": 0
          }
        }"#;
        let findings = analyze_text(text, ConfigFormat::Json);
        assert_eq!(findings.len(), 4, "got: {findings:?}");
        assert!(findings.iter().all(|f| f.kind == FindingKind::BadValue));
        let ks = keys(&findings);
        assert!(ks.contains(&"fallback.batch_size".to_string()));
        assert!(ks.contains(&"fallback.pace_secs".to_string()));
        assert!(ks.contains(&"fallback.workers".to_string()));
        assert!(ks.contains(&"fallback.max_provider_bytes".to_string()));
    }

    #[test]
    fn drift_overrides_mode_values_validated() {
        // E9: a valid drift_overrides mapping passes; a bad mode
        // value and a non-mapping value each get one BadValue
        // finding. (dims 0 = unset identity, so no partial-identity
        // finding interferes.)
        let db = existing_file();
        let valid = format!(
            r#"{{"load": {{"db_path": "{db}", "input_files": ["{db}"], "input_text_files": [], "dims": 0, "batch_size": 500, "created_at": "", "rejected_dir": "", "drift_overrides": {{"embedding": "warn", "chunk": "freeze"}}}}}}"#
        );
        let findings = analyze_text(&valid, ConfigFormat::Json);
        assert!(findings.is_empty(), "got: {findings:?}");
        let bad_mode = format!(
            r#"{{"load": {{"db_path": "{db}", "input_files": ["{db}"], "input_text_files": [], "dims": 0, "batch_size": 500, "created_at": "", "rejected_dir": "", "drift_overrides": {{"embedding": "ignore"}}}}}}"#
        );
        let findings = analyze_text(&bad_mode, ConfigFormat::Json);
        assert_eq!(findings.len(), 1, "got: {findings:?}");
        assert_eq!(findings[0].kind, FindingKind::BadValue);
        assert!(findings[0].message.contains("freeze, warn, or absorb"));
        let not_a_map = format!(
            r#"{{"load": {{"db_path": "{db}", "input_files": ["{db}"], "input_text_files": [], "dims": 0, "batch_size": 500, "created_at": "", "rejected_dir": "", "drift_overrides": "warn"}}}}"#
        );
        let findings = analyze_text(&not_a_map, ConfigFormat::Json);
        assert_eq!(findings.len(), 1, "got: {findings:?}");
        assert_eq!(findings[0].kind, FindingKind::BadValue);
        assert!(findings[0].message.contains("must be a mapping"));
    }

    #[test]
    fn wrong_types_and_bad_stage_rejected() {
        let text = r#"{
          "pipeline": {
            "run_dir": 42,
            "source_root": "/tmp",
            "include_extensions": "md",
            "exclude_dirs": [],
            "max_depth": 8.5,
            "discovered_at": 0,
            "run_id": "r",
            "db_path": "/tmp/x.sqlite",
            "model": "mistral-embed",
            "model_config": "mistral-embed/passage/float32",
            "created_at": "",
            "embed_batch_size": 24,
            "embed_max_attempts": 3,
            "base_backoff_ms": 100,
            "max_backoff_ms": 10000,
            "max_items": 10,
            "fail_after_stage": "load"
          }
        }"#;
        let findings = analyze_text(text, ConfigFormat::Json);
        // run_dir wrong type; include_extensions wrong type; max_depth
        // fractional; db_path nonexistent; fail_after_stage unknown.
        assert_eq!(findings.len(), 5, "got: {findings:?}");
        assert!(findings.iter().any(|f| f.kind == FindingKind::UnresolvedPath));
        assert!(findings
            .iter()
            .any(|f| f.key.as_deref() == Some("pipeline.fail_after_stage")));
    }

    #[test]
    fn parse_errors_carry_parser_line_col() {
        let findings = analyze_text("{\n  \"load\": {\n", ConfigFormat::Json);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].kind, FindingKind::ParseError);
        assert!(findings[0].line.is_some());
        assert!(findings[0].column.is_some());

        let findings = analyze_text("[load\nbad =", ConfigFormat::Toml);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].kind, FindingKind::ParseError);
        assert!(findings[0].line.is_some());

        let findings = analyze_text("load:\n\tbad: [unclosed", ConfigFormat::Yaml);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].kind, FindingKind::ParseError);
    }

    #[test]
    fn top_level_must_be_a_mapping() {
        let findings = analyze_text("[1, 2]", ConfigFormat::Json);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].kind, FindingKind::ParseError);
    }

    #[test]
    fn analyze_config_reads_file_and_resolves_relative_paths() {
        // The crate's own Cargo.toml exists; a config file sitting
        // next to it can name it by bare filename.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let cfg_path = dir.join("Cargo.toml");
        // Cargo.toml is TOML but not a config doc: its top-level keys
        // are unknown sections — proves analyze_config actually read
        // and parsed the file (and its own manifest is the fixture).
        let findings = analyze_config(&cfg_path);
        assert!(findings.iter().any(|f| f.kind == FindingKind::UnknownKey
            && f.key.as_deref() == Some("package")));
        assert!(findings.iter().all(|f| f.file.as_deref() == Some(cfg_path.as_path())));

        // Unknown extension / missing file are single findings, not panics.
        let findings = analyze_config(&dir.join("nope.txt"));
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].kind, FindingKind::Unreadable);
        let findings = analyze_config(&dir.join("does-not-exist.toml"));
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].kind, FindingKind::Unreadable);
    }

    #[test]
    fn finding_renders_one_line() {
        let f = Finding::new(
            FindingKind::UnknownKey,
            Some(PathBuf::from("c.toml")),
            Some("load.dbpath".to_string()),
            "unknown key".to_string(),
        )
        .at(3, 5);
        assert_eq!(f.render(), "c.toml:3:5: [unknown-key] load.dbpath: unknown key");
    }

    #[test]
    fn format_detection_by_extension() {
        assert_eq!(
            ConfigFormat::from_extension(Path::new("a.toml")),
            Some(ConfigFormat::Toml)
        );
        assert_eq!(
            ConfigFormat::from_extension(Path::new("a.YAML")),
            Some(ConfigFormat::Yaml)
        );
        assert_eq!(
            ConfigFormat::from_extension(Path::new("a.yml")),
            Some(ConfigFormat::Yaml)
        );
        assert_eq!(
            ConfigFormat::from_extension(Path::new("a.json")),
            Some(ConfigFormat::Json)
        );
        assert_eq!(ConfigFormat::from_extension(Path::new("a.txt")), None);
        assert_eq!(ConfigFormat::from_extension(Path::new("a")), None);
    }

    // -- [sources] section (lane E7) -----------------------------------

    /// The shipped proof manifest — exists in every checkout.
    fn proof_manifest() -> String {
        format!(
            "{}/../etl-sources/manifests/corpus-md.yaml",
            env!("CARGO_MANIFEST_DIR")
        )
    }

    #[test]
    fn sources_section_valid_and_checked() {
        let text = format!(
            r#"{{"sources": {{"manifests": ["{}"]}}}}"#,
            proof_manifest()
        );
        let findings = analyze_text(&text, ConfigFormat::Json);
        assert!(findings.is_empty(), "expected zero findings, got: {findings:?}");

        // Unknown key inside the section.
        let text = format!(
            r#"{{"sources": {{"manifest": ["{}"]}}}}"#,
            proof_manifest()
        );
        let findings = analyze_text(&text, ConfigFormat::Json);
        assert!(kinds(&findings).contains(&FindingKind::UnknownKey), "got: {findings:?}");
        assert!(kinds(&findings).contains(&FindingKind::MissingField), "got: {findings:?}");

        // Unresolved manifest path.
        let findings = analyze_text(
            r#"{"sources": {"manifests": ["no-such-manifest.yaml"]}}"#,
            ConfigFormat::Json,
        );
        assert!(
            kinds(&findings).contains(&FindingKind::UnresolvedPath),
            "got: {findings:?}"
        );

        // Empty list: a sources section must list at least one manifest.
        let findings =
            analyze_text(r#"{"sources": {"manifests": []}}"#, ConfigFormat::Json);
        assert!(kinds(&findings).contains(&FindingKind::BadValue), "got: {findings:?}");

        // Non-YAML manifest path.
        let findings = analyze_text(
            &format!(
                r#"{{"sources": {{"manifests": ["{}"]}}}}"#,
                existing_file()
            ),
            ConfigFormat::Json,
        );
        assert!(kinds(&findings).contains(&FindingKind::BadValue), "got: {findings:?}");

        // Manifests must be a list.
        let findings =
            analyze_text(r#"{"sources": {"manifests": "x.yaml"}}"#, ConfigFormat::Json);
        assert!(kinds(&findings).contains(&FindingKind::BadValue), "got: {findings:?}");
    }

    // -- Drift tests: the lint's key tables must match the structs'
    // -- fields in source. If a struct gains/loses/renames a field,
    // -- this fails loudly instead of the lint silently disagreeing
    // -- with the parser.

    /// Extract `pub <field>:` names from one struct definition in a
    /// Rust source file. Panics (fails the test) when the struct is
    /// not found or yields zero fields, so a layout change fails
    /// loudly rather than passing vacuously.
    fn struct_fields(source: &str, struct_name: &str) -> std::collections::BTreeSet<String> {
        let marker = format!("pub struct {struct_name} {{");
        let start = source
            .find(&marker)
            .unwrap_or_else(|| panic!("struct {struct_name} not found in source"));
        let rest = &source[start + marker.len()..];
        let mut fields = std::collections::BTreeSet::new();
        for line in rest.lines() {
            let t = line.trim();
            if t == "}" {
                break;
            }
            if let Some(after_pub) = t.strip_prefix("pub ") {
                if let Some((name, _)) = after_pub.split_once(':') {
                    fields.insert(name.trim().to_string());
                }
            }
        }
        assert!(
            !fields.is_empty(),
            "struct {struct_name}: zero fields extracted — source layout changed?"
        );
        fields
    }

    fn table_set(table: &[&str]) -> std::collections::BTreeSet<String> {
        table.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn key_tables_match_config_structs() {
        let load_src = include_str!("../../etl-load-embeddings/src/config.rs");
        assert_eq!(
            struct_fields(load_src, "LoadConfig"),
            table_set(LOAD_KEYS),
            "LOAD_KEYS drifted from LoadConfig"
        );
        let fb_src = include_str!("../../etl-embed/src/fb_provider.rs");
        assert_eq!(
            struct_fields(fb_src, "FallbackProviderConfig"),
            table_set(FALLBACK_KEYS),
            "FALLBACK_KEYS drifted from FallbackProviderConfig"
        );
        let pipe_src = include_str!("../../etl-pipeline/src/flow.rs");
        assert_eq!(
            struct_fields(pipe_src, "PipelineConfig"),
            table_set(PIPELINE_KEYS),
            "PIPELINE_KEYS drifted from PipelineConfig"
        );
        let sources_src = include_str!("../../etl-sources/src/lib.rs");
        assert_eq!(
            struct_fields(sources_src, "SourcesConfig"),
            table_set(SOURCES_KEYS),
            "SOURCES_KEYS drifted from SourcesConfig"
        );
    }

    #[test]
    fn known_models_match_provider_table() {
        // Every KNOWN_MODELS entry's (provider, model, dims) must
        // appear verbatim in the provider table source, and the table
        // must not contain an 11th model the lint does not know.
        let src = include_str!("../../etl-load-embeddings/src/config.rs");
        for m in KNOWN_MODELS {
            assert!(
                src.contains(&format!("provider: \"{}\".to_string()", m.provider))
                    && src.contains(&format!("model: \"{}\".to_string()", m.model))
                    && src.contains(&format!("dims: {},", m.dims)),
                "model {} not found verbatim in provider_table source",
                m.model
            );
        }
        // Count rows inside provider_table() only: the file also holds
        // test code that constructs ConfigMismatch values with
        // `model: "m"`, which a whole-file count mistakes for an 11th
        // table row (C6+B3 merge). The fn's own closing brace is the
        // first column-0 `}` after its start.
        let start = src
            .find("pub fn provider_table()")
            .expect("provider_table fn present");
        let rest = &src[start..];
        let end = rest.find("\n}\n").expect("provider_table fn end");
        let table_models = rest[..end].matches("model: \"").count();
        assert_eq!(
            table_models,
            KNOWN_MODELS.len(),
            "provider table has {table_models} model rows, lint knows {}",
            KNOWN_MODELS.len()
        );
    }
}
