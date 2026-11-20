//! Loader configuration + canonical provider table + shared helpers.
//!
//! Canonical types (FB3-U1 base, reconciled):
//!   - [`ProviderEntry`] / [`provider_table`]: the single source of truth for
//!     model/config/dims/blob-bytes. 10 entries: FB3-U1's 4 + FB7's nemotron-3
//!     + FB6-U3's 5 CF models. FB6-U3's gemini row (text-embedding-004/768d)
//!     and nvidia row (nvidia/nv-embed-v1) were WRONG and are NOT in this
//!     table — the canonical rows are gemini-embedding-001/3072d and
//!     nvidia/nemotron-3.5-embed-1b/2048d.
//!   - [`LoadConfig`]: FB3-U1 shape + `manifest_path` + `rejected_dir` (FB7).
//!     `model`/`config` are `Option`: `None` = mixed mode (per-row model
//!     governs); `Some` = configured single-model mode (Python-compatible).
//!     `dims == 0` means unset (mixed mode). Partial identity (model set but
//!     config unset, etc.) is a validation error — fail closed.
//!   - [`LoadError`]: canonical error enum (U2's thiserror shape + manifest /
//!     provenance / dedup / audit variants). FB3-U3's and FB3-U5's string
//!     LoadErrors are DROPPED.
//!
//! Helpers: [`sha256_hex`] (local hex fn — NO hex dep, as in etl-exchange),
//! [`catalogue_key`] (Python `catalogue.key()` byte-exact: `json.dumps` of a
//! list with Python's default `", "` separators — serde_json emits no spaces,
//! so this is a manual serializer), [`now_iso`] (UTC ISO-8601, Python
//! `datetime.now(timezone.utc).isoformat()` shape).

use etl_bounded_io::{BoundedReadError, DEFAULT_MAX_PROVIDER_BYTES};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::PathBuf;

/// Provider table entry: canonical model/config/dims/blob-bytes.
///
/// The MODEL string is the DB identity, used verbatim in the embeddings table,
/// the receipt key, and the queue reason. fb-embed output lines carry the BARE
/// model id (e.g. `gemini-embedding-001`); the NVIDIA loader MODEL is a
/// provider/model PATH (e.g. `nvidia/nemotron-3.5-embed-1b`); CF models are
/// bare `@cf/...` ids. The loader uses the table's strings verbatim and does
/// NOT derive them from output lines.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderEntry {
    pub provider: String,
    pub model: String,
    pub config: String,
    pub dims: usize,
    pub blob_bytes: usize,
}

/// Canonical provider table (10 entries). Order: plan order (NVIDIA first is
/// NOT the table order — the table is grouped by provider for readability;
/// plan rank lives in `dedup::plan_rank`).
pub fn provider_table() -> Vec<ProviderEntry> {
    vec![
        ProviderEntry {
            provider: "gemini".to_string(),
            model: "gemini-embedding-001".to_string(),
            config: "gemini-embedding-001/passage/float32".to_string(),
            dims: 3072,
            blob_bytes: 12288,
        },
        ProviderEntry {
            provider: "mistral".to_string(),
            model: "mistral-embed".to_string(),
            config: "mistral-embed/passage/float32".to_string(),
            dims: 1024,
            blob_bytes: 4096,
        },
        ProviderEntry {
            provider: "cohere".to_string(),
            model: "embed-english-v3.0".to_string(),
            // Cohere input_type is search_document (fb-embed main.rs:177); the
            // config MUST encode it or rows are mislabeled.
            config: "embed-english-v3.0/search_document/float32".to_string(),
            dims: 1024,
            blob_bytes: 4096,
        },
        ProviderEntry {
            provider: "nvidia".to_string(),
            model: "nvidia/nemotron-3.5-embed-1b".to_string(),
            config: "nemotron-3.5-embed-1b/passage/float32".to_string(),
            dims: 2048,
            blob_bytes: 8192,
        },
        ProviderEntry {
            provider: "nvidia".to_string(),
            model: "nvidia/nemotron-3-embed-1b".to_string(),
            config: "nemotron-3-embed-1b/passage/float32".to_string(),
            dims: 2048,
            blob_bytes: 8192,
        },
        // Cloudflare Workers AI proxy models (FB6-U3, canonical). input_type
        // `passage` is a LABEL, not a provider parameter (the proxy takes
        // only {input, model}). m3/large/qwen3 share 1024d — dims alone do
        // NOT identify the model.
        ProviderEntry {
            provider: "cloudflare".to_string(),
            model: "@cf/baai/bge-m3".to_string(),
            config: "@cf/baai/bge-m3/passage/float32".to_string(),
            dims: 1024,
            blob_bytes: 4096,
        },
        ProviderEntry {
            provider: "cloudflare".to_string(),
            model: "@cf/baai/bge-base-en-v1.5".to_string(),
            config: "@cf/baai/bge-base-en-v1.5/passage/float32".to_string(),
            dims: 768,
            blob_bytes: 3072,
        },
        ProviderEntry {
            provider: "cloudflare".to_string(),
            model: "@cf/baai/bge-small-en-v1.5".to_string(),
            config: "@cf/baai/bge-small-en-v1.5/passage/float32".to_string(),
            dims: 384,
            blob_bytes: 1536,
        },
        ProviderEntry {
            provider: "cloudflare".to_string(),
            model: "@cf/baai/bge-large-en-v1.5".to_string(),
            config: "@cf/baai/bge-large-en-v1.5/passage/float32".to_string(),
            dims: 1024,
            blob_bytes: 4096,
        },
        ProviderEntry {
            provider: "cloudflare".to_string(),
            model: "@cf/qwen/qwen3-embedding-0.6b".to_string(),
            config: "@cf/qwen/qwen3-embedding-0.6b/passage/float32".to_string(),
            dims: 1024,
            blob_bytes: 4096,
        },
    ]
}

/// Look up a provider entry by provider name. First match wins: "nvidia"
/// resolves to nemotron-3.5 (canonical), "cloudflare" to bge-m3 (default).
pub fn lookup_provider(provider: &str) -> Option<ProviderEntry> {
    provider_table()
        .into_iter()
        .find(|e| e.provider == provider)
}

/// Look up a provider entry by its model string (the DB identity).
pub fn lookup_provider_by_model(model: &str) -> Option<ProviderEntry> {
    provider_table().into_iter().find(|e| e.model == model)
}

/// Model-string -> entry map for the load loop (built once per run).
pub fn provider_table_map() -> HashMap<String, ProviderEntry> {
    provider_table()
        .into_iter()
        .map(|e| (e.model.clone(), e))
        .collect()
}

/// Configuration errors for the loader.
#[derive(Debug, Clone, Serialize, Deserialize, thiserror::Error)]
pub enum ConfigError {
    #[error("unknown provider: {0} Fix: use a provider from the provider table: nvidia, gemini, mistral, cohere, or cloudflare")]
    UnknownProvider(String),
    #[error("unknown model (not in provider table): {0} Fix: use a model from the provider table (e.g. nvidia/nemotron-3.5-embed-1b) or pass --provider <name>")]
    UnknownModel(String),
    #[error("db path does not exist: {0} Fix: create the DB first, or pass an existing --db path")]
    DbMissing(String),
    #[error("no input files supplied (zero positional inputs is a usage error) Fix: pass at least one input file path on the command line")]
    NoInputs,
    #[error("input file does not exist: {0} Fix: pass an existing input file path, or re-run the embed step to produce it")]
    InputMissing(String),
    #[error("input-text file does not exist: {0} Fix: pass an existing --input-text file path, or re-run the embed step to produce it")]
    InputTextMissing(String),
    #[error("manifest file does not exist: {0} Fix: pass an existing --manifest path, or re-run the embed step to produce the manifest")]
    ManifestMissing(String),
    #[error("dims must be >= 1 in configured mode (got {0}) Fix: set dims to the model dims (e.g. 2048 for nemotron-3.5-embed-1b) via --provider or --model")]
    DimsZero(usize),
    #[error("dims*4 ({dims_times_4}) != blob bytes ({blob_bytes}) Fix: set --dims to blob_bytes/4 for the model, or pick the model via --provider so dims are filled from the table")]
    DimsBlobMismatch {
        dims_times_4: usize,
        blob_bytes: usize,
    },
    #[error("config mismatch for model {model}: expected {expected}, got {got} Fix: pass the config string from the provider table for the model, or drop --config and let --provider fill it")]
    ConfigMismatch {
        model: String,
        expected: String,
        got: String,
    },
    #[error("partial configured identity: model/config/dims must be all set or all unset Fix: set --model, --config, and --dims together, or set none of them (mixed mode)")]
    PartialIdentity,
    #[error("batch_size must be >= 1 (got {0}) Fix: set --batch-size to 1 or more (default 500)")]
    BatchSizeZero(usize),
    #[error("usage error: {0} Fix: re-run with the usage shown above; check the flag names and the required positional inputs")]
    Usage(String),
}

impl ConfigError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            ConfigError::UnknownProvider(_) => "use a provider from the provider table: nvidia, gemini, mistral, cohere, or cloudflare",
            ConfigError::UnknownModel(_) => "use a model from the provider table (e.g. nvidia/nemotron-3.5-embed-1b) or pass --provider <name>",
            ConfigError::DbMissing(_) => "create the DB first, or pass an existing --db path",
            ConfigError::NoInputs => "pass at least one input file path on the command line",
            ConfigError::InputMissing(_) => "pass an existing input file path, or re-run the embed step to produce it",
            ConfigError::InputTextMissing(_) => "pass an existing --input-text file path, or re-run the embed step to produce it",
            ConfigError::ManifestMissing(_) => "pass an existing --manifest path, or re-run the embed step to produce the manifest",
            ConfigError::DimsZero(_) => "set dims to the model dims (e.g. 2048 for nemotron-3.5-embed-1b) via --provider or --model",
            ConfigError::DimsBlobMismatch { .. } => "set --dims to blob_bytes/4 for the model, or pick the model via --provider so dims are filled from the table",
            ConfigError::ConfigMismatch { .. } => "pass the config string from the provider table for the model, or drop --config and let --provider fill it",
            ConfigError::PartialIdentity => "set --model, --config, and --dims together, or set none of them (mixed mode)",
            ConfigError::BatchSizeZero(_) => "set --batch-size to 1 or more (default 500)",
            ConfigError::Usage(_) => "re-run with the usage shown above; check the flag names and the required positional inputs",
        })
    }
}

/// Canonical load error (FB3-U2's thiserror shape + manifest / provenance /
/// dedup / audit variants).
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("sqlite error: {0} Fix: check the --db path points at a readable SQLite file with the loader schema; re-run against a fresh copy to isolate corruption")]
    Sqlite(#[from] rusqlite::Error),
    #[error("io error: {0} Fix: check the file path exists and is readable, then re-run the loader")]
    Io(#[from] std::io::Error),
    #[error("json error: {0} Fix: fix the malformed JSON in the input file, or re-run the embed step to regenerate it")]
    Json(#[from] serde_json::Error),
    #[error("config error: {0} Fix: fix the config error above (provider, model, or path), then re-run the loader")]
    Config(String),
    #[error("manifest error: {0} Fix: regenerate the manifest with the embed step, or pass a valid --manifest path")]
    Manifest(String),
    #[error("provenance error: {0} Fix: fix the provenance mismatch (per-row model or model file), then re-run the loader")]
    Provenance(String),
    #[error("dedup error: {0} Fix: fix the dedup error (unknown model or DB fault), then re-run the loader")]
    Dedup(String),
    #[error("audit error: {0} Fix: check the report path is writable, then re-run the loader")]
    Audit(String),
    #[error("schema contract error: {0} Fix: inspect the rejected row against etl-schema/contracts/embedding-v1.yaml; fix the producer field, or add it as optional and bump the contract version")]
    Contract(String),
    #[error("embedding history error: {0} Fix: a history rebuild refuses while pre-E9 rows lack versions — load the rows through this loader (or backfill them) before rebuilding")]
    History(String),
    #[error("lancedb mirror error: {0} Fix: check the LanceDB store directory is writable and has free space, then retry the load")]
    LanceDb(String),
    #[error("arrow interchange: {0}")]
    Arrow(#[from] etl_arrow::EtlArrowError),
    #[error("bounded read: {0}")]
    BoundedRead(#[from] BoundedReadError),
    #[error("{0} Fix: fix the reported fault, then re-run the loader")]
    Other(String),
}

impl LoadError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one. `BoundedRead` and `Arrow` delegate to the inner
    /// suggestion — their Display already carries the inner
    /// `Fix: ...`, so no second Fix line is appended here.
    /// All other variants append the same text to Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            LoadError::Sqlite(_) => "check the --db path points at a readable SQLite file with the loader schema; re-run against a fresh copy to isolate corruption",
            LoadError::Io(_) => "check the file path exists and is readable, then re-run the loader",
            LoadError::Json(_) => "fix the malformed JSON in the input file, or re-run the embed step to regenerate it",
            LoadError::Config(_) => "fix the config error above (provider, model, or path), then re-run the loader",
            LoadError::Manifest(_) => "regenerate the manifest with the embed step, or pass a valid --manifest path",
            LoadError::Provenance(_) => "fix the provenance mismatch (per-row model or model file), then re-run the loader",
            LoadError::Dedup(_) => "fix the dedup error (unknown model or DB fault), then re-run the loader",
            LoadError::Audit(_) => "check the report path is writable, then re-run the loader",
            LoadError::Contract(_) => "inspect the rejected row against etl-schema/contracts/embedding-v1.yaml; fix the producer field, or add it as optional and bump the contract version",
            LoadError::History(_) => "a history rebuild refuses while pre-E9 rows lack versions — load the rows through this loader (or backfill them) before rebuilding",
            LoadError::LanceDb(_) => "check the LanceDB store directory is writable and has free space, then retry the load",
            LoadError::Other(_) => "fix the reported fault, then re-run the loader",
            LoadError::Arrow(e) => return e.suggestion(),
            LoadError::BoundedRead(e) => return e.suggestion(),
        })
    }
}

impl From<ConfigError> for LoadError {
    fn from(e: ConfigError) -> Self {
        LoadError::Config(e.to_string())
    }
}

/// Env var for the LanceDB mirror path (CHIMNEY 10/10 E3): when
/// [`LoadConfig::lancedb_path`] is unset, [`LoadConfig::resolve_defaults`]
/// fills it from here. Empty = unset. There is no CLI flag for the
/// mirror path (the loader's `cli.rs` Args are owned by another lane
/// this round) — config file or this env var are the two routes.
pub const LANCEDB_PATH_ENV: &str = "CHIMNEY_LANCEDB_PATH";

/// Loader configuration (FB3-U1 shape + manifest_path + rejected_dir).
///
/// Strict parsing (C6): unknown keys ERROR at parse time — a config
/// typo is a failure, not a silently ignored field.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadConfig {
    pub db_path: PathBuf,
    pub input_files: Vec<PathBuf>,
    pub input_text_files: Vec<PathBuf>,
    /// Configured model (single-model mode). None = mixed mode: per-row
    /// model governs (manifest cross-check or row field).
    pub model: Option<String>,
    /// Configured config string. Must equal the table config for the model.
    pub config: Option<String>,
    /// Configured dims. 0 = unset (mixed mode). Must equal the table dims.
    pub dims: usize,
    /// Creation timestamp (ISO-8601 UTC) stamped on every inserted row and
    /// used as the receipt's started_at. Empty = fill with now() at resolve.
    pub created_at: String,
    /// Batch flush size (default 500, matching the Python loader).
    pub batch_size: usize,
    /// Boundary manifest path (FB7). None = derive at load time for
    /// embed6-shaped files; row-field/configured provenance otherwise.
    pub manifest_path: Option<PathBuf>,
    /// Directory for rejected-model rows (<basename>.rejected.jsonl).
    /// Empty = <db_parent>/rejected at resolve.
    pub rejected_dir: PathBuf,
    /// Max bytes for any single provider-output read (C2): a whole
    /// manifest/model file, or a single line of a provider output
    /// file. Default 64 MiB; 0 = use the default (normalized by
    /// `resolve_defaults` and by `load_embeddings`).
    #[serde(default = "default_max_provider_bytes")]
    pub max_provider_bytes: u64,
    /// Per-contract schema-drift mode overrides (CHIMNEY 10/10 E9):
    /// contract name -> [`etl_schema::DriftMode`] (`freeze` / `warn` /
    /// `absorb`). Empty = every contract governs itself (shipped
    /// contracts are all `freeze`). An override for a contract this
    /// run does not load fails the run closed (unknown names are a
    /// typo, never silently ignored). The override changes only this
    /// run's response policy — never the contract's version or its
    /// YAML on disk.
    #[serde(default)]
    pub drift_overrides: std::collections::HashMap<String, etl_schema::DriftMode>,
    /// LanceDB mirror store directory (CHIMNEY 10/10 E3). `None`
    /// (the default) = the mirror is disabled and the load is
    /// SQLite-only — the hook is a no-op and loader behavior is
    /// unchanged. `Some(dir)` = every batch commit also mirrors to
    /// the LanceDB store at `dir` (created on first write) and
    /// requires the `lancedb` cargo feature: a configured path on a
    /// binary built without the feature fails the load closed at
    /// mirror open (never a silent no-mirror). Filled from the
    /// `CHIMNEY_LANCEDB_PATH` env var by `resolve_defaults` when
    /// unset. `#[serde(default)]` keeps older serialized configs
    /// deserializable.
    #[serde(default)]
    pub lancedb_path: Option<PathBuf>,
}

fn default_max_provider_bytes() -> u64 {
    DEFAULT_MAX_PROVIDER_BYTES
}

impl LoadConfig {
    /// Fill model/config/dims from the provider table by provider name.
    /// Paths still required; call `resolve_defaults` before `validate`.
    pub fn for_provider(provider: &str) -> Result<Self, ConfigError> {
        let entry = lookup_provider(provider)
            .ok_or_else(|| ConfigError::UnknownProvider(provider.to_string()))?;
        Ok(Self::from_entry(entry))
    }

    /// Fill model/config/dims from the provider table by model string.
    /// This is the only way to select nemotron-3 or a non-default CF model
    /// as the configured model.
    pub fn for_model(model: &str) -> Result<Self, ConfigError> {
        let entry = lookup_provider_by_model(model)
            .ok_or_else(|| ConfigError::UnknownModel(model.to_string()))?;
        Ok(Self::from_entry(entry))
    }

    fn from_entry(entry: ProviderEntry) -> Self {
        LoadConfig {
            db_path: PathBuf::new(),
            input_files: Vec::new(),
            input_text_files: Vec::new(),
            model: Some(entry.model),
            config: Some(entry.config),
            dims: entry.dims,
            created_at: String::new(),
            batch_size: 500,
            manifest_path: None,
            rejected_dir: PathBuf::new(),
            max_provider_bytes: DEFAULT_MAX_PROVIDER_BYTES,
            drift_overrides: std::collections::HashMap::new(),
            lancedb_path: None,
        }
    }

    /// Mixed-mode config: no configured identity.
    pub fn mixed() -> Self {
        LoadConfig {
            db_path: PathBuf::new(),
            input_files: Vec::new(),
            input_text_files: Vec::new(),
            model: None,
            config: None,
            dims: 0,
            created_at: String::new(),
            batch_size: 500,
            manifest_path: None,
            rejected_dir: PathBuf::new(),
            max_provider_bytes: DEFAULT_MAX_PROVIDER_BYTES,
            drift_overrides: std::collections::HashMap::new(),
            lancedb_path: None,
        }
    }

    /// Fill empty `created_at` with now() and empty `rejected_dir` with
    /// <db_parent>/rejected. Idempotent.
    pub fn resolve_defaults(&mut self) {
        if self.created_at.is_empty() {
            self.created_at = now_iso();
        }
        if self.max_provider_bytes == 0 {
            self.max_provider_bytes = DEFAULT_MAX_PROVIDER_BYTES;
        }
        // LanceDB mirror path (E3): the env var is the fallback when
        // the config leaves it unset. An explicitly configured path
        // always wins; an empty env value is unset.
        if self.lancedb_path.is_none() {
            if let Ok(v) = std::env::var(LANCEDB_PATH_ENV) {
                if !v.trim().is_empty() {
                    self.lancedb_path = Some(PathBuf::from(v));
                }
            }
        }
        if self.rejected_dir.as_os_str().is_empty() {
            let parent = self
                .db_path
                .parent()
                .map(|p| p.to_path_buf())
                .unwrap_or_else(|| PathBuf::from("."));
            self.rejected_dir = parent.join("rejected");
        }
    }

    /// Validate the configuration. Fail closed: an unknown model, a config
    /// that disagrees with the table, or a partial identity is an error.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if !self.db_path.exists() {
            return Err(ConfigError::DbMissing(self.db_path.display().to_string()));
        }
        if self.input_files.is_empty() {
            return Err(ConfigError::NoInputs);
        }
        for f in &self.input_files {
            if !f.exists() {
                return Err(ConfigError::InputMissing(f.display().to_string()));
            }
        }
        for f in &self.input_text_files {
            if !f.exists() {
                return Err(ConfigError::InputTextMissing(f.display().to_string()));
            }
        }
        if let Some(m) = &self.manifest_path {
            if !m.exists() {
                return Err(ConfigError::ManifestMissing(m.display().to_string()));
            }
        }
        if self.batch_size == 0 {
            return Err(ConfigError::BatchSizeZero(0));
        }
        // Identity: all set or all unset.
        match (&self.model, &self.config, self.dims) {
            (None, None, 0) => Ok(()),
            (Some(model), Some(config), dims) => {
                if model.is_empty() || config.is_empty() {
                    return Err(ConfigError::PartialIdentity);
                }
                if dims == 0 {
                    return Err(ConfigError::DimsZero(0));
                }
                let entry = lookup_provider_by_model(model)
                    .ok_or_else(|| ConfigError::UnknownModel(model.clone()))?;
                if *config != entry.config {
                    return Err(ConfigError::ConfigMismatch {
                        model: model.clone(),
                        expected: entry.config.clone(),
                        got: config.clone(),
                    });
                }
                if dims != entry.dims {
                    return Err(ConfigError::DimsBlobMismatch {
                        dims_times_4: dims.saturating_mul(4),
                        blob_bytes: entry.blob_bytes,
                    });
                }
                Ok(())
            }
            _ => Err(ConfigError::PartialIdentity),
        }
    }
}

/// Per-run statistics (FB3-U2 shape, Python key order).
/// `already_present` is dead in the Python original but preserved (value 0)
/// for a byte-identical report shape. `nonfinite_sample` is omitted when
/// empty (Python only creates the key via setdefault when a nonfinite vector
/// is sampled).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LoadStats {
    pub lines: u64,
    pub inserted: u64,
    pub orphan: u64,
    pub dupe: u64,
    pub bad_dims: u64,
    pub already_present: u64,
    pub dupe_vector_mismatch: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nonfinite_sample: Vec<String>,
}

/// Lowercase hex encode (local — NO hex dep, as in etl-exchange).
pub fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

/// SHA-256 of a file's bytes (streaming).
pub fn sha256_file(path: &std::path::Path) -> Result<String, std::io::Error> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(sha256_hex(&hasher.finalize()))
}

/// UTC ISO-8601 timestamp, Python `datetime.now(timezone.utc).isoformat()`
/// shape: `2026-11-19T05:30:00.123456+00:00`.
pub fn now_iso() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Micros, false)
}

/// One part of a `catalogue.key()` input: a string, or a nested list of
/// strings (the sorted file hashes ride as a nested list — Python calls
/// `key('embedding-load', MODEL, CONFIG, sorted(file_hashes.values()))`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyPart {
    Str(String),
    List(Vec<String>),
}

/// Python `catalogue.key()` byte-exact: `sha256(json.dumps(p,
/// ensure_ascii=False).encode()).hexdigest()`.
///
/// CRITICAL: Python's `json.dumps` uses default separators `(", ", ": ")` —
/// `["a", "b"]`, with a space after each comma. serde_json emits no spaces,
/// so this is a manual serializer. The FB3-U6 `receipt_key` (colon-join) was
/// WRONG on two counts (separator + flattened nested list); this function is
/// the fix, verified against Python in the differential test.
pub fn catalogue_key(parts: &[KeyPart]) -> String {
    fn escape(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    out.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }
    let mut rendered: Vec<String> = Vec::with_capacity(parts.len());
    for p in parts {
        match p {
            KeyPart::Str(s) => rendered.push(escape(s)),
            KeyPart::List(items) => {
                let inner: Vec<String> = items.iter().map(|s| escape(s)).collect();
                rendered.push(format!("[{}]", inner.join(", ")));
            }
        }
    }
    let json = format!("[{}]", rendered.join(", "));
    let mut hasher = Sha256::new();
    hasher.update(json.as_bytes());
    sha256_hex(&hasher.finalize())
}

/// Receipt key for a single-model run — Python-exact:
/// `key('embedding-load', MODEL, CONFIG, sorted(file_hashes.values()))`.
pub fn receipt_key_single(model: &str, config: &str, sorted_hashes: &[String]) -> String {
    catalogue_key(&[
        KeyPart::Str("embedding-load".to_string()),
        KeyPart::Str(model.to_string()),
        KeyPart::Str(config.to_string()),
        KeyPart::List(sorted_hashes.to_vec()),
    ])
}

/// Receipt key for a mixed-model run. Generalization of the single-model key:
/// the (model, config) pairs actually loaded, sorted, ride as a nested list
/// of `model|config` strings in the MODEL position. Single-model runs MUST
/// use [`receipt_key_single`] (Python-exact); this shape is only for runs
/// where more than one model loaded.
pub fn receipt_key_mixed(pairs: &[(String, String)], sorted_hashes: &[String]) -> String {
    let mut pair_strs: Vec<String> = pairs
        .iter()
        .map(|(m, c)| format!("{}|{}", m, c))
        .collect();
    pair_strs.sort();
    catalogue_key(&[
        KeyPart::Str("embedding-load".to_string()),
        KeyPart::List(pair_strs),
        KeyPart::List(sorted_hashes.to_vec()),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    // Strict parsing (C6): unknown keys error at parse time, missing
    // required fields error, and a valid document parses (with
    // `max_provider_bytes` defaulted when omitted).

    fn valid_load_json() -> serde_json::Value {
        serde_json::json!({
            "db_path": "/tmp/x.sqlite",
            "input_files": ["/tmp/a.jsonl"],
            "input_text_files": [],
            "dims": 0,
            "created_at": "",
            "batch_size": 500,
            "rejected_dir": ""
        })
    }

    #[test]
    fn load_config_strict_parse() {
        let cfg: LoadConfig =
            serde_json::from_value(valid_load_json()).expect("valid config parses");
        assert_eq!(cfg.batch_size, 500);
        assert_eq!(cfg.max_provider_bytes, DEFAULT_MAX_PROVIDER_BYTES);
        assert!(cfg.model.is_none());
    }

    #[test]
    fn load_config_rejects_unknown_key() {
        let mut v = valid_load_json();
        v["dbpath"] = serde_json::json!("/tmp/x.sqlite");
        let err = serde_json::from_value::<LoadConfig>(v).unwrap_err();
        assert!(err.to_string().contains("unknown field"), "got: {err}");
    }

    #[test]
    fn load_config_rejects_missing_field() {
        let mut v = valid_load_json();
        v.as_object_mut().unwrap().remove("batch_size");
        let err = serde_json::from_value::<LoadConfig>(v).unwrap_err();
        assert!(err.to_string().contains("missing field"), "got: {err}");
    }

    #[test]
    fn provider_table_pinned() {
        let t = provider_table();
        assert_eq!(t.len(), 10);

        let g = lookup_provider("gemini").unwrap();
        assert_eq!(g.model, "gemini-embedding-001");
        assert_eq!(g.config, "gemini-embedding-001/passage/float32");
        assert_eq!(g.dims, 3072);
        assert_eq!(g.blob_bytes, 12288);

        let m = lookup_provider("mistral").unwrap();
        assert_eq!(m.model, "mistral-embed");
        assert_eq!(m.dims, 1024);

        let c = lookup_provider("cohere").unwrap();
        assert_eq!(c.model, "embed-english-v3.0");
        assert_eq!(c.config, "embed-english-v3.0/search_document/float32");

        // nvidia resolves to the canonical 3.5; nemotron-3 by model string.
        let n = lookup_provider("nvidia").unwrap();
        assert_eq!(n.model, "nvidia/nemotron-3.5-embed-1b");
        let n3 = lookup_provider_by_model("nvidia/nemotron-3-embed-1b").unwrap();
        assert_eq!(n3.config, "nemotron-3-embed-1b/passage/float32");
        assert_eq!(n3.dims, 2048);

        // CF: cloudflare resolves to m3 (default); all five by model string.
        let cf = lookup_provider("cloudflare").unwrap();
        assert_eq!(cf.model, "@cf/baai/bge-m3");
        assert_eq!(
            lookup_provider_by_model("@cf/baai/bge-base-en-v1.5")
                .unwrap()
                .dims,
            768
        );
        assert_eq!(
            lookup_provider_by_model("@cf/baai/bge-small-en-v1.5")
                .unwrap()
                .dims,
            384
        );
        assert_eq!(
            lookup_provider_by_model("@cf/baai/bge-large-en-v1.5")
                .unwrap()
                .dims,
            1024
        );
        assert_eq!(
            lookup_provider_by_model("@cf/qwen/qwen3-embedding-0.6b")
                .unwrap()
                .dims,
            1024
        );

        // The dead/wrong strings are NOT in the table.
        assert!(lookup_provider_by_model("gemini/text-embedding-004").is_none());
        assert!(lookup_provider_by_model("nvidia/nv-embed-v1").is_none());
        assert!(lookup_provider_by_model("cohere-embed-english-v3.0").is_none());
        assert!(lookup_provider_by_model("cohere/embed-english-v3.0").is_none());
    }

    #[test]
    fn catalogue_key_matches_python_json_dumps() {
        // Python: json.dumps(["embedding-load", "m", "c", ["h1", "h2"]])
        //   == '["embedding-load", "m", "c", ["h1", "h2"]]'
        // (default separators ", " — note the spaces). Verify the hash equals
        // the sha256 of that exact byte string.
        let key = receipt_key_single("m", "c", &["h1".to_string(), "h2".to_string()]);
        let mut hasher = Sha256::new();
        hasher.update(b"[\"embedding-load\", \"m\", \"c\", [\"h1\", \"h2\"]]");
        assert_eq!(key, sha256_hex(&hasher.finalize()));

        // And it must NOT equal the colon-join (FB3-U6's wrong shape) nor the
        // no-space serde_json shape.
        let mut h2 = Sha256::new();
        h2.update(b"embedding-load:m:c:h1:h2");
        assert_ne!(key, sha256_hex(&h2.finalize()));
        let mut h3 = Sha256::new();
        h3.update(b"[\"embedding-load\",\"m\",\"c\",[\"h1\",\"h2\"]]");
        assert_ne!(key, sha256_hex(&h3.finalize()));
    }

    #[test]
    fn validate_rejects_unknown_model_and_config_mismatch() {
        let tmp = std::env::temp_dir();
        let db = tmp.join("etl_load_cfg_test.sqlite");
        std::fs::write(&db, b"").unwrap();
        let mut cfg = LoadConfig::mixed();
        cfg.db_path = db.clone();
        cfg.input_files = vec![db.clone()];
        // Mixed mode validates (no identity).
        assert!(cfg.validate().is_ok());

        // Unknown model fails closed (U1 accepted it — WRONG).
        cfg.model = Some("totally/unknown".to_string());
        cfg.config = Some("x".to_string());
        cfg.dims = 4;
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::UnknownModel(_))
        ));

        // Config disagreeing with the table fails closed.
        cfg.model = Some("mistral-embed".to_string());
        cfg.config = Some("mistral-embed/wrong/float32".to_string());
        cfg.dims = 1024;
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::ConfigMismatch { .. })
        ));

        // Partial identity fails closed.
        cfg.model = Some("mistral-embed".to_string());
        cfg.config = None;
        cfg.dims = 1024;
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::PartialIdentity)
        ));

        // Correct configured identity validates.
        cfg.config = Some("mistral-embed/passage/float32".to_string());
        assert!(cfg.validate().is_ok());
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn for_model_selects_nemotron3_and_cf() {
        let c = LoadConfig::for_model("nvidia/nemotron-3-embed-1b").unwrap();
        assert_eq!(c.dims, 2048);
        let c = LoadConfig::for_model("@cf/qwen/qwen3-embedding-0.6b").unwrap();
        assert_eq!(c.dims, 1024);
        assert!(LoadConfig::for_model("nope").is_err());
    }

    #[test]
    fn now_iso_shape() {
        let n = now_iso();
        assert!(n.ends_with("+00:00"), "{n}");
        assert!(n.contains('T'), "{n}");
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_config_errors() -> Vec<ConfigError> {
        vec![
            ConfigError::UnknownProvider("nope".to_string()),
            ConfigError::UnknownModel("nope-model".to_string()),
            ConfigError::DbMissing("/no/db.sqlite".to_string()),
            ConfigError::NoInputs,
            ConfigError::InputMissing("/no/in.jsonl".to_string()),
            ConfigError::InputTextMissing("/no/text.jsonl".to_string()),
            ConfigError::ManifestMissing("/no/manifest.json".to_string()),
            ConfigError::DimsZero(0),
            ConfigError::DimsBlobMismatch { dims_times_4: 8, blob_bytes: 16 },
            ConfigError::ConfigMismatch {
                model: "m".to_string(),
                expected: "e".to_string(),
                got: "g".to_string(),
            },
            ConfigError::PartialIdentity,
            ConfigError::BatchSizeZero(0),
            ConfigError::Usage("bad flags".to_string()),
        ]
    }

    fn all_load_errors() -> Vec<LoadError> {
        let sqlite_err = rusqlite::Connection::open_in_memory()
            .unwrap()
            .execute_batch("this is not sql")
            .unwrap_err();
        let json_err = serde_json::from_str::<serde_json::Value>("{bad").unwrap_err();
        vec![
            LoadError::Sqlite(sqlite_err),
            LoadError::Io(std::io::Error::new(std::io::ErrorKind::NotFound, "missing")),
            LoadError::Json(json_err),
            LoadError::Config("bad config".to_string()),
            LoadError::Manifest("bad manifest".to_string()),
            LoadError::Provenance("bad provenance".to_string()),
            LoadError::Dedup("bad dedup".to_string()),
            LoadError::Audit("bad audit".to_string()),
            LoadError::Contract("unknown field foo".to_string()),
            LoadError::LanceDb("cannot connect to the LanceDB store".to_string()),
            LoadError::Arrow(etl_arrow::EtlArrowError::TooLarge {
                what: "IPC stream".to_string(),
                bytes: 2,
                limit: 1,
            }),
            LoadError::BoundedRead(BoundedReadError::TooLarge {
                what: "out.jsonl".to_string(),
                limit: 1,
            }),
            LoadError::Other("other".to_string()),
        ]
    }

    #[test]
    fn config_error_suggestion_present() {
        for e in all_config_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn config_error_display_has_fix() {
        for e in all_config_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }

    #[test]
    fn load_error_suggestion_present() {
        for e in all_load_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn load_error_display_has_fix() {
        for e in all_load_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
