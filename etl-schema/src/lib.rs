//! Versioned YAML data contracts (ODCS-style) for the CHIMNEY pipeline.
//!
//! Steal #1 from BENCHMARK.md §5 (ODCS, R4 §5) + steal #4 (dlt contract
//! modes, R2 §1): one versioned YAML file per record shape, enforced at
//! the gate before any row lands. Fifteen contracts ship in `contracts/`
//! (CHIMNEY 10/10 C5 + D2):
//!
//! Ingest run (enforced by the ingest stages + `finish`):
//! - `chained-line` v1.0.0 — the hash-chained JSONL line envelope
//!   (`seq`, `prev_hash`, `record_id`, `payload`, `line_hash`) shared
//!   by every JSONL output.
//! - `chunk` v1.1.0 — the chunk record as emitted by `ChunkStage`.
//! - `digest` v1.1.0 — the sealed run digest (`digest.json`).
//! - `edge` v1.0.0 — the graph edge record as emitted by `GraphStage`.
//! - `entity` v1.0.0 — the graph entity record as emitted by `GraphStage`.
//! - `file` v1.0.0 — the file record (`files.jsonl`): normalized files
//!   and skipped files. Raw `text` is deliberately NOT in the schema:
//!   pre-scrub text must never land in an output file.
//! - `filemeta` v1.0.0 — the filemeta record as emitted by `ChunkStage`
//!   (D2 closes C5's TODO: filemeta has a contract and a quarantine path).
//! - `manifest` v1.3.0 — the sealed run manifest (`manifest.json`).
//! - `quarantine` v1.0.0 — one quarantined record (`quarantine.jsonl`).
//! - `run-params` v1.0.0 — the run parameters (`run-params.json`).
//! - `run-summary` v1.1.0 — the run summary (`run-summary.json`).
//!   v1.1.0 (D5): optional `egress_opt_in` + `egress_batches` (the
//!   per-batch egress provenance tuples).
//!
//! Loader run (enforced by `etl-load-embeddings`):
//! - `boundary-manifest` v1.0.0 — the loader's boundary manifest.
//! - `embedding` v1.1.0 — one provider-output embedding row, as consumed
//!   by the loader.
//! - `file-rejection` v1.0.0 — a whole-file rejection record.
//! - `rejected-row` v1.0.0 — one rejected row (`*.rejected.jsonl`).
//!
//! Rules:
//! - `freeze` defaults to **true**: an unknown field is a violation, not
//!   a new column. A contract version opts out explicitly with
//!   `freeze: false`. Freeze applies recursively to nested shapes.
//! - `version` is semver (`X.Y.Z`), validated at parse. ANY field change
//!   bumps the version; contracts are never edited in place.
//! - `apiVersion` must be `v3.2.0` and `kind` must be `DataContract`
//!   (ODCS v3.2 fundamentals, validated at parse). `status`, when
//!   present, must be one of the ODCS lifecycle values.
//! - A record may carry a `contract_version` field; when present it must
//!   equal the contract's version, else [`ContractViolation::VersionMismatch`].
//!   The field is reserved metadata: it never counts as an unknown field,
//!   even under freeze. (Top level only — nested objects do not get the
//!   exemption.) EXCEPTION: a contract may DECLARE `contract_version` as
//!   an ordinary field when the dataset owns that name — the quarantine
//!   dataset records the version of the contract the quarantined record
//!   violated, which is not this contract's version. A declaring contract
//!   skips the reserved version-match check; the field is validated
//!   against its declared type like any other field.
//! - `logicalType` is the ODCS v3.2 vocabulary: string, integer, number,
//!   boolean, date, timestamp, object, array, map, vector. `date` is a
//!   strict `YYYY-MM-DD`; `timestamp` is a strict RFC 3339 string.
//! - `vector` fields take ODCS `dimensions` (exact length). Dims are
//!   model-dependent for embeddings, so the embedding contract declares
//!   the vector WITHOUT a fixed `dimensions` and the loader passes the
//!   resolved model's dims per row via [`ValidationParams`] — see
//!   [`Contract::validate_with_params`]. A dims mismatch is a
//!   [`ContractViolation::VectorDimensionMismatch`], never a silent pass.
//! - Nested shapes (v2): `properties` on object fields, `item_shape` on
//!   arrays of objects, `value_types` / `value_shape` on map fields.
//!   Violation paths are dotted (`receipts[0].receipt_id`,
//!   `files["a.jsonl"].ranges[1].dims`).
//! - Schema drift (E9, [`drift`]): [`Contract::detect_drift`] compares
//!   an observed record's shape against the pinned contract and lists
//!   added / removed / changed fields with counts. The response is
//!   configurable per contract via `drift_mode`: `freeze` (reject —
//!   the default, unchanged), `warn` (accept + record), `absorb`
//!   (accept + record + propose a contract bump — a written artifact,
//!   never an auto-bump). See [`drift::DriftMode`].

pub mod drift;
pub mod egress;
pub mod version;

pub use drift::{
    BumpKind, ChangedFieldProposal, ContractBumpProposal, DriftEntry, DriftKind,
    DriftMode, DriftReport, GateOutcome, ProposedField, RunDriftReport,
};
pub use egress::{BatchProvenance, EgressBatch, EGRESS_ENV_VAR};
pub use version::{RunVersion, UNKNOWN_VERSION};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use std::collections::BTreeSet;
use thiserror::Error;

/// Reserved record field: when a record carries it, it must equal the
/// contract's version — UNLESS the contract declares the field itself
/// (see the module docs: the quarantine dataset owns that name).
/// Never counts as an unknown field under freeze.
pub const CONTRACT_VERSION_FIELD: &str = "contract_version";

/// The ODCS standard version these contracts target. Every shipped
/// contract declares this `apiVersion`, and the parser enforces it.
pub const ODCS_API_VERSION: &str = "v3.2.0";

/// ODCS lifecycle values for the optional `status` field.
const ODCS_STATUSES: [&str; 5] = ["proposed", "draft", "active", "deprecated", "retired"];

/// One JSON type a field may hold: the ODCS v3.2 `logicalType`
/// vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FieldType {
    String,
    Integer,
    Number,
    Boolean,
    /// Strict `YYYY-MM-DD` string.
    Date,
    /// Strict RFC 3339 string.
    Timestamp,
    Array,
    Object,
    /// A JSON object used as a map (arbitrary keys); value shape via
    /// `value_types` / `value_shape` on the field.
    Map,
    /// A JSON array of numbers (the vector); element types via `items`,
    /// exact length via `dimensions` or [`ValidationParams`].
    Vector,
}

impl FieldType {
    /// JSON type name as reported in violations.
    fn name(self) -> &'static str {
        match self {
            FieldType::String => "string",
            FieldType::Integer => "integer",
            FieldType::Number => "number",
            FieldType::Boolean => "boolean",
            FieldType::Date => "date",
            FieldType::Timestamp => "timestamp",
            FieldType::Array => "array",
            FieldType::Object => "object",
            FieldType::Map => "map",
            FieldType::Vector => "vector",
        }
    }

    /// Does `v` hold this type? Integer is strict: a JSON float (even
    /// `2.0`) is not an integer. Number accepts any JSON number.
    /// Vector matches any JSON array (element types and length are
    /// checked separately, by `items` / `dimensions`). Map matches any
    /// JSON object (value shapes are checked separately).
    fn matches(self, v: &Value) -> bool {
        match self {
            FieldType::String => v.is_string(),
            FieldType::Integer => v.is_i64() || v.is_u64(),
            FieldType::Number => v.is_number(),
            FieldType::Boolean => v.is_boolean(),
            FieldType::Date => v.as_str().map(valid_date).unwrap_or(false),
            FieldType::Timestamp => v.as_str().map(valid_timestamp).unwrap_or(false),
            FieldType::Array => v.is_array(),
            FieldType::Object => v.is_object(),
            FieldType::Map => v.is_object(),
            FieldType::Vector => v.is_array(),
        }
    }
}

/// Strict `YYYY-MM-DD`: month 01–12, day valid for the month (leap
/// years handled). No other shape is a date.
fn valid_date(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return false;
    }
    let digits = |r: std::ops::Range<usize>| -> Option<u32> {
        let mut n: u32 = 0;
        for &c in &b[r] {
            if !c.is_ascii_digit() {
                return None;
            }
            n = n * 10 + u32::from(c - b'0');
        }
        Some(n)
    };
    let (Some(y), Some(m), Some(d)) = (
        digits(0..4),
        digits(5..7),
        digits(8..10),
    ) else {
        return false;
    };
    if !(1..=12).contains(&m) {
        return false;
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let max_day = match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if leap {
                29
            } else {
                28
            }
        }
        // Unreachable: m is range-checked 1..=12 above. Fail closed
        // (invalid date) rather than unreachable!() — the C9
        // no-panics rule bans panic sites on the run path.
        _ => return false,
    };
    (1..=max_day).contains(&d)
}

/// Strict RFC 3339: `YYYY-MM-DDTHH:MM:SS[.frac](Z|±HH:MM)`.
/// The date part follows [`valid_date`]; the time part is
/// hour 00–23, minute 00–59, second 00–60 (leap second allowed).
fn valid_timestamp(s: &str) -> bool {
    let Some((date, rest)) = s.split_once('T') else {
        return false;
    };
    if !valid_date(date) {
        return false;
    }
    // Rest: HH:MM:SS[.frac](Z|+HH:MM|-HH:MM).
    let b = rest.as_bytes();
    if b.len() < 9 {
        return false;
    }
    let two = |i: usize| -> Option<u32> {
        let (a, c) = (b.get(i)?, b.get(i + 1)?);
        if !a.is_ascii_digit() || !c.is_ascii_digit() {
            return None;
        }
        Some(u32::from(a - b'0') * 10 + u32::from(c - b'0'))
    };
    if b[2] != b':' || b[5] != b':' {
        return false;
    }
    let (Some(h), Some(mi), Some(sec)) = (two(0), two(3), two(6)) else {
        return false;
    };
    if h > 23 || mi > 59 || sec > 60 {
        return false;
    }
    let mut i = 8;
    // Optional fractional seconds: '.' + 1+ digits.
    if b.get(i) == Some(&b'.') {
        i += 1;
        let start = i;
        while b.get(i).map(|c| c.is_ascii_digit()).unwrap_or(false) {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    match b.get(i) {
        Some(b'Z') => i + 1 == b.len(),
        Some(b'+') | Some(b'-') => {
            // ±HH:MM — exactly 6 more bytes, then end of string.
            if b.len() - i != 6 || b[i + 3] != b':' {
                return false;
            }
            let two_at = |j: usize| -> Option<u32> {
                let (a, c) = (b.get(j)?, b.get(j + 1)?);
                if !a.is_ascii_digit() || !c.is_ascii_digit() {
                    return None;
                }
                Some(u32::from(a - b'0') * 10 + u32::from(c - b'0'))
            };
            let (Some(oh), Some(om)) = (two_at(i + 1), two_at(i + 4)) else {
                return false;
            };
            oh <= 23 && om <= 59
        }
        _ => false,
    }
}

/// One or more [`FieldType`]s: a field's `logicalType` may be a single
/// type (`logicalType: string`) or a union (`logicalType: [number, string]`).
/// Stored sorted/deduped so the expected-type string is deterministic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldTypes(Vec<FieldType>);

impl FieldTypes {
    pub(crate) fn matches(&self, v: &Value) -> bool {
        self.0.iter().any(|t| t.matches(v))
    }

    pub(crate) fn contains(&self, t: FieldType) -> bool {
        self.0.contains(&t)
    }

    /// Human-readable expected-type list, e.g. `string` or `number|string`.
    pub(crate) fn describe(&self) -> String {
        self.0
            .iter()
            .map(|t| t.name())
            .collect::<Vec<_>>()
            .join("|")
    }
}

impl Serialize for FieldTypes {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if self.0.len() == 1 {
            self.0[0].serialize(s)
        } else {
            self.0.serialize(s)
        }
    }
}

impl<'de> Deserialize<'de> for FieldTypes {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum OneOrMany {
            One(FieldType),
            Many(Vec<FieldType>),
        }
        let mut types = match OneOrMany::deserialize(d)? {
            OneOrMany::One(t) => vec![t],
            OneOrMany::Many(ts) => ts,
        };
        if types.is_empty() {
            return Err(serde::de::Error::custom(
                "logicalType list must not be empty",
            ));
        }
        types.sort_by_key(|t| t.name());
        types.dedup();
        Ok(FieldTypes(types))
    }
}

/// One field in a contract: name, allowed type(s), nullability, and the
/// shape constraints for its value.
///
/// YAML keys are ODCS vocabulary where ODCS has the word
/// (`logicalType`, `dimensions`, `properties`) and snake_case
/// extensions where it does not (`items`, `item_shape`, `value_types`,
/// `value_shape`):
/// - `items`: for `array`/`vector` fields, every element's type(s).
/// - `dimensions`: for `vector` fields, the exact ODCS `dimensions`.
/// - `properties`: for `object`/`map` fields, the nested named shape.
/// - `item_shape`: for `array` fields, the shape every (object) element
///   must match.
/// - `value_types`: for `map` fields, the type(s) every value must match.
/// - `value_shape`: for `map` fields, the shape every (object) value
///   must match.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldSpec {
    pub name: String,
    #[serde(rename = "logicalType")]
    pub types: FieldTypes,
    /// Null is accepted for this field (in addition to its declared types).
    #[serde(default)]
    pub nullable: bool,
    /// For `array`/`vector` fields: every element must match one of these types.
    #[serde(default)]
    pub items: Option<FieldTypes>,
    /// For `vector` fields: the exact length (ODCS `dimensions`).
    /// A [`ValidationParams`] override wins over this at validate time.
    #[serde(default)]
    pub dimensions: Option<usize>,
    /// For `object`/`map` fields: the nested named shape.
    #[serde(default)]
    pub properties: Option<Box<ContractSchema>>,
    /// For `array` fields: the shape every element must match (elements
    /// must be objects when this is set).
    #[serde(default)]
    pub item_shape: Option<Box<ContractSchema>>,
    /// For `map` fields: every value must match one of these types.
    #[serde(default)]
    pub value_types: Option<FieldTypes>,
    /// For `map` fields: the shape every value must match (values must
    /// be objects when this is set).
    #[serde(default)]
    pub value_shape: Option<Box<ContractSchema>>,
    #[serde(default)]
    pub description: Option<String>,
}

/// The `schema` block of a contract: required + optional fields.
/// Also the shape of a nested object (`properties` / `item_shape` /
/// `value_shape`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ContractSchema {
    #[serde(default)]
    pub required: Vec<FieldSpec>,
    #[serde(default)]
    pub optional: Vec<FieldSpec>,
}

/// A versioned data contract, parsed from YAML.
///
/// ODCS-style header (`apiVersion`, `kind`, `id`, `version`) + the dlt
/// `freeze` mode. `freeze` defaults to **true** when the YAML omits it:
/// unknown fields are rejected unless the contract version explicitly
/// allows them (`freeze: false`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Contract {
    #[serde(rename = "apiVersion", default)]
    pub api_version: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    pub id: String,
    pub name: String,
    /// Semver `X.Y.Z`, validated at parse.
    pub version: String,
    /// ODCS lifecycle status (`proposed`/`draft`/`active`/`deprecated`/
    /// `retired`), validated at parse when present.
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default = "default_freeze")]
    pub freeze: bool,
    /// Drift response mode (E9): how this contract version reacts
    /// when an observed record's shape drifts from the pinned shape.
    /// `freeze` (default) rejects — the C5 behavior, unchanged.
    /// `warn` accepts and records the drift; `absorb` accepts,
    /// records, and proposes a contract bump (a written artifact —
    /// never an auto-bump). Serialized only when non-freeze, so
    /// shipped (frozen) contracts serialize byte-identically to
    /// before E9.
    #[serde(default, skip_serializing_if = "is_freeze")]
    pub drift_mode: DriftMode,
    pub schema: ContractSchema,
}

fn default_freeze() -> bool {
    true
}

fn is_freeze(m: &DriftMode) -> bool {
    *m == DriftMode::Freeze
}

/// A `{name, version}` reference to a contract, as recorded in
/// run-params.json, the run manifest, and the loader report so a run is
/// auditable against the contracts that governed it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ContractRef {
    pub name: String,
    pub version: String,
}

/// Per-validation parameters: values the contract YAML cannot pin
/// because they depend on the run. Today: the expected vector length,
/// resolved per row from the loader's provider table (dims are
/// model-dependent, so the embedding contract declares the vector
/// without a fixed `dimensions` and the caller supplies it).
#[derive(Debug, Clone, Default)]
pub struct ValidationParams {
    /// When set, every `vector` field in the record must have exactly
    /// this length, overriding any YAML `dimensions` on the field.
    pub vector_dimensions: Option<usize>,
}

impl ValidationParams {
    /// Params carrying one expected vector length.
    pub fn with_vector_dimensions(dims: usize) -> Self {
        ValidationParams {
            vector_dimensions: Some(dims),
        }
    }
}

/// One contract violation: the typed reason a record was rejected or
/// quarantined. Never a panic, never a bare string. `field` is a
/// dotted path for nested violations (`receipts[0].receipt_id`).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ContractViolation {
    #[error("record is not a JSON object")]
    NotAnObject,
    #[error("missing required field '{field}'")]
    MissingField { field: String },
    #[error("field '{field}' has wrong type: expected {expected}, found {found}")]
    WrongType {
        field: String,
        expected: String,
        found: String,
    },
    #[error("unknown field '{field}' (contract is frozen)")]
    UnknownField { field: String },
    #[error("contract version mismatch: record declares {found}, contract is {expected}")]
    VersionMismatch { expected: String, found: String },
    #[error("field '{field}' has wrong vector length: expected {expected} dimensions, found {found}")]
    VectorDimensionMismatch {
        field: String,
        expected: usize,
        found: usize,
    },
}

impl ContractViolation {
    /// Stable machine-readable kind for receipts and quarantine records.
    pub fn kind(&self) -> &'static str {
        match self {
            ContractViolation::NotAnObject => "not_an_object",
            ContractViolation::MissingField { .. } => "missing_field",
            ContractViolation::WrongType { .. } => "wrong_type",
            ContractViolation::UnknownField { .. } => "unknown_field",
            ContractViolation::VersionMismatch { .. } => "version_mismatch",
            ContractViolation::VectorDimensionMismatch { .. } => {
                "vector_dimension_mismatch"
            }
        }
    }
}

/// A contract that failed to parse or to validate structurally.
#[derive(Debug, Error)]
pub enum ContractError {
    #[error("invalid contract YAML: {0}")]
    Yaml(#[from] serde_yaml::Error),
    #[error("invalid contract: {0}")]
    Invalid(String),
    #[error("cannot read contract file {0}: {1}")]
    Io(String, #[source] std::io::Error),
}

/// `X.Y.Z` with numeric components only (no pre-release/build in v1).
fn valid_semver(v: &str) -> bool {
    let parts: Vec<&str> = v.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
}

pub(crate) fn json_type_name(v: &Value) -> &'static str {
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
        Value::Object(_) => "object",
    }
}

impl Contract {
    /// Parse a contract from YAML text, then validate it structurally
    /// (ODCS fundamentals, semver version, no duplicate or
    /// doubly-declared fields, shape options coherent with the field's
    /// types — recursively into nested shapes). A contract MAY declare
    /// the reserved `contract_version` field: see the module docs.
    pub fn from_yaml(yaml: &str) -> Result<Contract, ContractError> {
        let c: Contract = serde_yaml::from_str(yaml)?;
        c.check_structural()?;
        Ok(c)
    }

    /// Parse a contract from a YAML file on disk.
    pub fn from_yaml_file(path: &std::path::Path) -> Result<Contract, ContractError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| ContractError::Io(path.display().to_string(), e))?;
        Self::from_yaml(&text)
    }

    fn check_structural(&self) -> Result<(), ContractError> {
        let invalid = |m: String| ContractError::Invalid(m);
        // ODCS v3.2 fundamentals: apiVersion + kind are required and
        // exact. (C5 shipped `odcs/v3.2`; the standard's value is
        // `v3.2.0` — D2 audit fix.)
        match self.api_version.as_deref() {
            Some(ODCS_API_VERSION) => {}
            Some(other) => {
                return Err(invalid(format!(
                    "contract '{}' apiVersion must be '{ODCS_API_VERSION}', found '{other}'",
                    self.name
                )));
            }
            None => {
                return Err(invalid(format!(
                    "contract '{}' is missing apiVersion (must be '{ODCS_API_VERSION}')",
                    self.name
                )));
            }
        }
        match self.kind.as_deref() {
            Some("DataContract") => {}
            Some(other) => {
                return Err(invalid(format!(
                    "contract '{}' kind must be 'DataContract', found '{other}'",
                    self.name
                )));
            }
            None => {
                return Err(invalid(format!(
                    "contract '{}' is missing kind (must be 'DataContract')",
                    self.name
                )));
            }
        }
        if let Some(status) = &self.status {
            if !ODCS_STATUSES.contains(&status.as_str()) {
                return Err(invalid(format!(
                    "contract '{}' status '{}' is not an ODCS lifecycle value ({})",
                    self.name,
                    status,
                    ODCS_STATUSES.join("/")
                )));
            }
        }
        if self.name.trim().is_empty() {
            return Err(invalid("contract name must not be empty".to_string()));
        }
        if self.id.trim().is_empty() {
            return Err(invalid("contract id must not be empty".to_string()));
        }
        if !valid_semver(&self.version) {
            return Err(invalid(format!(
                "contract '{}' version '{}' is not semver X.Y.Z",
                self.name, self.version
            )));
        }
        check_schema(&self.schema, &self.name, "")
    }

    /// The `{name, version}` reference recorded in run artifacts.
    pub fn reference(&self) -> ContractRef {
        ContractRef {
            name: self.name.clone(),
            version: self.version.clone(),
        }
    }

    pub fn required_fields(&self) -> &[FieldSpec] {
        &self.schema.required
    }

    pub fn optional_fields(&self) -> &[FieldSpec] {
        &self.schema.optional
    }

    /// Validate one record against this contract, with no run
    /// parameters: vector fields use their YAML `dimensions`, if any.
    /// See [`Contract::validate_with_params`] for the parameterized form.
    pub fn validate(&self, record: &Value) -> Result<(), ContractViolation> {
        self.validate_with_params(record, &ValidationParams::default())
    }

    /// Validate one record against this contract with run parameters.
    /// Fails on the FIRST violation found, in deterministic order:
    /// version, then required fields (declaration order), then optional
    /// fields (declaration order), then unknown fields (lexicographic —
    /// serde_json maps sort keys). Nested shapes follow the same order
    /// at each level.
    pub fn validate_with_params(
        &self,
        record: &Value,
        params: &ValidationParams,
    ) -> Result<(), ContractViolation> {
        let obj = match record.as_object() {
            Some(o) => o,
            None => return Err(ContractViolation::NotAnObject),
        };

        // Reserved version field: when a record declares its contract
        // version, it must match this contract's version — UNLESS this
        // contract declares the field itself (the quarantine dataset
        // owns the name: its contract_version is the violated
        // contract's version, not this contract's). A declaring
        // contract validates the field as an ordinary declared field
        // in validate_object below.
        let declares_version = self
            .schema
            .required
            .iter()
            .chain(self.schema.optional.iter())
            .any(|f| f.name == CONTRACT_VERSION_FIELD);
        if !declares_version {
            if let Some(v) = obj.get(CONTRACT_VERSION_FIELD) {
                match v.as_str() {
                    Some(declared) if declared == self.version => {}
                    Some(declared) => {
                        return Err(ContractViolation::VersionMismatch {
                            expected: self.version.clone(),
                            found: declared.to_string(),
                        })
                    }
                    None => {
                        return Err(ContractViolation::WrongType {
                            field: CONTRACT_VERSION_FIELD.to_string(),
                            expected: "string".to_string(),
                            found: json_type_name(v).to_string(),
                        })
                    }
                }
            }
        }

        validate_object(&self.schema, obj, "", params, self.freeze)
    }
}

/// Structural checks for one schema (top-level or nested): no duplicate
/// or doubly-declared fields, no reserved field, and every field's shape
/// options coherent with its declared types. `path` is the dotted path
/// of this schema for error messages ("" at the top level).
fn check_schema(
    schema: &ContractSchema,
    contract: &str,
    path: &str,
) -> Result<(), ContractError> {
    let invalid = |m: String| ContractError::Invalid(m);
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for f in schema.required.iter().chain(schema.optional.iter()) {
        // NOTE: declaring the reserved `contract_version` field is
        // ALLOWED (no error here): the quarantine dataset owns that
        // name, and a declaring contract validates it as an ordinary
        // field instead of applying the reserved version-match check.
        if !seen.insert(f.name.as_str()) {
            return Err(invalid(format!(
                "contract '{contract}' declares field '{}' twice",
                join_path(path, &f.name)
            )));
        }
        // Shape options must cohere with the declared types, else the
        // YAML silently promises a check that can never run.
        let at = join_path(path, &f.name);
        if f.dimensions.is_some() && !f.types.contains(FieldType::Vector) {
            return Err(invalid(format!(
                "contract '{contract}' field '{at}': dimensions requires logicalType vector"
            )));
        }
        if f.items.is_some()
            && !f.types.contains(FieldType::Array)
            && !f.types.contains(FieldType::Vector)
        {
            return Err(invalid(format!(
                "contract '{contract}' field '{at}': items requires logicalType array or vector"
            )));
        }
        if f.properties.is_some()
            && !f.types.contains(FieldType::Object)
            && !f.types.contains(FieldType::Map)
        {
            return Err(invalid(format!(
                "contract '{contract}' field '{at}': properties requires logicalType object or map"
            )));
        }
        if f.item_shape.is_some() && !f.types.contains(FieldType::Array) {
            return Err(invalid(format!(
                "contract '{contract}' field '{at}': item_shape requires logicalType array"
            )));
        }
        if (f.value_types.is_some() || f.value_shape.is_some())
            && !f.types.contains(FieldType::Object)
            && !f.types.contains(FieldType::Map)
        {
            return Err(invalid(format!(
                "contract '{contract}' field '{at}': value_types/value_shape require logicalType object or map"
            )));
        }
        if let Some(props) = &f.properties {
            check_schema(props, contract, &at)?;
        }
        if let Some(shape) = &f.item_shape {
            check_schema(shape, contract, &format!("{at}[]"))?;
        }
        if let Some(shape) = &f.value_shape {
            check_schema(shape, contract, &format!("{at}{{}}"))?;
        }
    }
    Ok(())
}

/// Join a dotted violation path (`""` + `name` = `name`).
pub(crate) fn join_path(base: &str, name: &str) -> String {
    if base.is_empty() {
        name.to_string()
    } else {
        format!("{base}.{name}")
    }
}

/// Validate one JSON object against one schema (top-level or nested).
/// Order: required fields (declaration order), then optional fields
/// (declaration order), then unknown fields (lexicographic) when frozen.
fn validate_object(
    schema: &ContractSchema,
    obj: &serde_json::Map<String, Value>,
    base: &str,
    params: &ValidationParams,
    freeze: bool,
) -> Result<(), ContractViolation> {
    for f in &schema.required {
        let path = join_path(base, &f.name);
        match obj.get(&f.name) {
            None => {
                return Err(ContractViolation::MissingField { field: path });
            }
            Some(v) => check_field(f, v, &path, params, freeze)?,
        }
    }
    for f in &schema.optional {
        if let Some(v) = obj.get(&f.name) {
            let path = join_path(base, &f.name);
            check_field(f, v, &path, params, freeze)?;
        }
    }

    if freeze {
        let known: BTreeSet<&str> = schema
            .required
            .iter()
            .chain(schema.optional.iter())
            .map(|f| f.name.as_str())
            .collect();
        for key in obj.keys() {
            // The reserved version field is exempt at the top level
            // only (base is "" there); nested objects do not get it.
            if base.is_empty() && key == CONTRACT_VERSION_FIELD {
                continue;
            }
            if !known.contains(key.as_str()) {
                return Err(ContractViolation::UnknownField {
                    field: join_path(base, key),
                });
            }
        }
    }
    Ok(())
}

fn check_field(
    spec: &FieldSpec,
    v: &Value,
    path: &str,
    params: &ValidationParams,
    freeze: bool,
) -> Result<(), ContractViolation> {
    if v.is_null() {
        if spec.nullable {
            return Ok(());
        }
        return Err(ContractViolation::WrongType {
            field: path.to_string(),
            expected: spec.types.describe(),
            found: "null".to_string(),
        });
    }
    if !spec.types.matches(v) {
        return Err(ContractViolation::WrongType {
            field: path.to_string(),
            expected: spec.types.describe(),
            found: json_type_name(v).to_string(),
        });
    }
    // Vector length: the run parameter wins over the YAML `dimensions`;
    // with neither, any length validates (dims are model-dependent).
    if spec.types.contains(FieldType::Vector) {
        if let Value::Array(elems) = v {
            let expected = params.vector_dimensions.or(spec.dimensions);
            if let Some(d) = expected {
                if elems.len() != d {
                    return Err(ContractViolation::VectorDimensionMismatch {
                        field: path.to_string(),
                        expected: d,
                        found: elems.len(),
                    });
                }
            }
        }
    }
    if let (Some(items), Value::Array(elems)) = (&spec.items, v) {
        for (i, e) in elems.iter().enumerate() {
            if !items.matches(e) {
                return Err(ContractViolation::WrongType {
                    field: format!("{path}[{i}]"),
                    expected: items.describe(),
                    found: json_type_name(e).to_string(),
                });
            }
        }
    }
    if let (Some(props), Value::Object(obj)) = (&spec.properties, v) {
        validate_object(props, obj, path, params, freeze)?;
    }
    if let (Some(shape), Value::Array(elems)) = (&spec.item_shape, v) {
        for (i, e) in elems.iter().enumerate() {
            match e.as_object() {
                Some(obj) => {
                    validate_object(shape, obj, &format!("{path}[{i}]"), params, freeze)?
                }
                None => {
                    return Err(ContractViolation::WrongType {
                        field: format!("{path}[{i}]"),
                        expected: "object".to_string(),
                        found: json_type_name(e).to_string(),
                    });
                }
            }
        }
    }
    if let (Some(value_types), Value::Object(obj)) = (&spec.value_types, v) {
        for (k, val) in obj {
            if !value_types.matches(val) {
                return Err(ContractViolation::WrongType {
                    field: format!("{path}[\"{k}\"]"),
                    expected: value_types.describe(),
                    found: json_type_name(val).to_string(),
                });
            }
        }
    }
    if let (Some(shape), Value::Object(obj)) = (&spec.value_shape, v) {
        for (k, val) in obj {
            match val.as_object() {
                Some(o) => {
                    validate_object(shape, o, &format!("{path}[\"{k}\"]"), params, freeze)?
                }
                None => {
                    return Err(ContractViolation::WrongType {
                        field: format!("{path}[\"{k}\"]"),
                        expected: "object".to_string(),
                        found: json_type_name(val).to_string(),
                    });
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shipped contracts: one accessor per contract file, plus the registry.
// ---------------------------------------------------------------------------

/// The shipped chunk contract (`contracts/chunk-v1.yaml`).
pub fn chunk_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/chunk-v1.yaml"))
}

/// The shipped embedding contract (`contracts/embedding-v1.yaml`).
pub fn embedding_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/embedding-v1.yaml"))
}

/// The shipped manifest contract (`contracts/manifest-v1.yaml`).
pub fn manifest_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/manifest-v1.yaml"))
}

/// The shipped file contract (`contracts/file-v1.yaml`).
pub fn file_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/file-v1.yaml"))
}

/// The shipped filemeta contract (`contracts/filemeta-v1.yaml`).
pub fn filemeta_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/filemeta-v1.yaml"))
}

/// The shipped entity contract (`contracts/entity-v1.yaml`).
pub fn entity_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/entity-v1.yaml"))
}

/// The shipped edge contract (`contracts/edge-v1.yaml`).
pub fn edge_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/edge-v1.yaml"))
}

/// The shipped quarantine contract (`contracts/quarantine-v1.yaml`).
pub fn quarantine_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/quarantine-v1.yaml"))
}

/// The shipped chained-line contract (`contracts/chained-line-v1.yaml`).
pub fn chained_line_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/chained-line-v1.yaml"))
}

/// The shipped run-params contract (`contracts/run-params-v1.yaml`).
pub fn run_params_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/run-params-v1.yaml"))
}

/// The shipped run-summary contract (`contracts/run-summary-v1.yaml`).
pub fn run_summary_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/run-summary-v1.yaml"))
}

/// The shipped digest contract (`contracts/digest-v1.yaml`).
pub fn digest_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/digest-v1.yaml"))
}

/// The shipped boundary-manifest contract
/// (`contracts/boundary-manifest-v1.yaml`).
pub fn boundary_manifest_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/boundary-manifest-v1.yaml"))
}

/// The shipped rejected-row contract (`contracts/rejected-row-v1.yaml`).
pub fn rejected_row_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/rejected-row-v1.yaml"))
}

/// The shipped file-rejection contract (`contracts/file-rejection-v1.yaml`).
pub fn file_rejection_contract() -> Result<Contract, ContractError> {
    Contract::from_yaml(include_str!("../contracts/file-rejection-v1.yaml"))
}

fn sorted(mut contracts: Vec<Contract>) -> Vec<Contract> {
    contracts.sort_by(|a, b| a.name.cmp(&b.name));
    contracts
}

/// Every shipped contract, sorted by name. A YAML file added to
/// `contracts/` without a registry entry here fails the drift test —
/// the registry is the single source of truth for what ships.
pub fn all_contracts() -> Result<Vec<Contract>, ContractError> {
    let mut contracts = ingest_run_contracts()?;
    contracts.extend(loader_contracts()?);
    Ok(sorted(contracts))
}

/// The contracts that gate an ingest run (stages + `finish`), sorted
/// by name. The loader's contracts are not in this set: the ingest
/// run never enforces them.
pub fn ingest_run_contracts() -> Result<Vec<Contract>, ContractError> {
    Ok(sorted(vec![
        chained_line_contract()?,
        chunk_contract()?,
        digest_contract()?,
        edge_contract()?,
        entity_contract()?,
        file_contract()?,
        filemeta_contract()?,
        manifest_contract()?,
        quarantine_contract()?,
        run_params_contract()?,
        run_summary_contract()?,
    ]))
}

/// The contracts that gate a loader run, sorted by name.
pub fn loader_contracts() -> Result<Vec<Contract>, ContractError> {
    Ok(sorted(vec![
        boundary_manifest_contract()?,
        embedding_contract()?,
        file_rejection_contract()?,
        rejected_row_contract()?,
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn test_contract(freeze: bool) -> Contract {
        Contract::from_yaml(&format!(
            r#"
apiVersion: v3.2.0
kind: DataContract
id: test.widget
name: widget
version: 1.2.3
status: active
freeze: {freeze}
schema:
  required:
    - name: id
      logicalType: string
    - name: count
      logicalType: integer
    - name: note
      logicalType: string
      nullable: true
  optional:
    - name: score
      logicalType: number
    - name: tags
      logicalType: array
      items: string
"#
        ))
        .expect("test contract parses")
    }

    fn valid_record() -> Value {
        json!({"id": "w1", "count": 3, "note": null, "score": 1.5, "tags": ["a"]})
    }

    #[test]
    fn valid_record_passes() {
        assert!(test_contract(true).validate(&valid_record()).is_ok());
        // Optional fields may be absent entirely.
        assert!(test_contract(true)
            .validate(&json!({"id": "w1", "count": 3, "note": "hi"}))
            .is_ok());
    }

    #[test]
    fn missing_required_field_fails() {
        let err = test_contract(true)
            .validate(&json!({"id": "w1", "note": null}))
            .unwrap_err();
        assert_eq!(
            err,
            ContractViolation::MissingField {
                field: "count".to_string()
            }
        );
        assert_eq!(err.kind(), "missing_field");
    }

    #[test]
    fn wrong_type_fails() {
        let err = test_contract(true)
            .validate(&json!({"id": "w1", "count": "three", "note": null}))
            .unwrap_err();
        assert_eq!(
            err,
            ContractViolation::WrongType {
                field: "count".to_string(),
                expected: "integer".to_string(),
                found: "string".to_string(),
            }
        );
        // A float is not an integer.
        assert!(matches!(
            test_contract(true).validate(&json!({"id": "w1", "count": 3.0, "note": null})),
            Err(ContractViolation::WrongType { .. })
        ));
        // Null on a non-nullable field is a wrong type.
        assert!(matches!(
            test_contract(true).validate(&json!({"id": null, "count": 3, "note": null})),
            Err(ContractViolation::WrongType { .. })
        ));
        // Array items are checked.
        assert!(matches!(
            test_contract(true).validate(
                &json!({"id": "w1", "count": 3, "note": null, "tags": ["a", 1]})
            ),
            Err(ContractViolation::WrongType { .. })
        ));
    }

    #[test]
    fn unknown_field_fails_under_freeze_and_passes_when_allowed() {
        let mut rec = valid_record();
        rec["surprise"] = json!(true);
        let err = test_contract(true).validate(&rec).unwrap_err();
        assert_eq!(
            err,
            ContractViolation::UnknownField {
                field: "surprise".to_string()
            }
        );
        assert!(test_contract(false).validate(&rec).is_ok());
    }

    #[test]
    fn freeze_defaults_on_when_yaml_omits_it() {
        let c = Contract::from_yaml(
            r#"
apiVersion: v3.2.0
kind: DataContract
id: test.nofreeze
name: nofreeze
version: 0.1.0
schema:
  required:
    - name: id
      logicalType: string
"#,
        )
        .expect("parses");
        assert!(c.freeze, "freeze must default to true");
        assert!(matches!(
            c.validate(&json!({"id": "x", "extra": 1})),
            Err(ContractViolation::UnknownField { .. })
        ));
    }

    #[test]
    fn version_mismatch_fails_and_match_passes() {
        let mut rec = valid_record();
        rec[CONTRACT_VERSION_FIELD] = json!("9.9.9");
        let err = test_contract(true).validate(&rec).unwrap_err();
        assert_eq!(
            err,
            ContractViolation::VersionMismatch {
                expected: "1.2.3".to_string(),
                found: "9.9.9".to_string(),
            }
        );
        rec[CONTRACT_VERSION_FIELD] = json!("1.2.3");
        assert!(test_contract(true).validate(&rec).is_ok());
        // The version field never counts as unknown, even under freeze.
        assert!(test_contract(true).validate(&rec).is_ok());
        // A non-string version field is a wrong type.
        rec[CONTRACT_VERSION_FIELD] = json!(123);
        assert!(matches!(
            test_contract(true).validate(&rec),
            Err(ContractViolation::WrongType { .. })
        ));
    }

    #[test]
    fn non_object_record_fails() {
        assert_eq!(
            test_contract(true).validate(&json!([1, 2])),
            Err(ContractViolation::NotAnObject)
        );
    }

    #[test]
    fn structural_checks_reject_bad_contracts() {
        let header = "apiVersion: v3.2.0\nkind: DataContract\n";
        // Bad semver.
        assert!(Contract::from_yaml(&format!(
            "{header}id: x\nname: x\nversion: 1.0\nschema:\n  required: []\n"
        ))
        .is_err());
        // Duplicate field across required/optional.
        assert!(Contract::from_yaml(&format!(
            "{header}id: x\nname: x\nversion: 1.0.0\nschema:\n  required:\n    - name: a\n      logicalType: string\n  optional:\n    - name: a\n      logicalType: string\n"
        ))
        .is_err());
        // Declaring the reserved field is ALLOWED (the quarantine
        // dataset owns the name): it parses, and validates as an
        // ordinary field — a version that differs from this
        // contract's version does NOT raise VersionMismatch.
        let declaring = Contract::from_yaml(&format!(
            "{header}id: x\nname: x\nversion: 1.0.0\nschema:\n  required:\n    - name: contract_version\n      logicalType: string\n"
        ))
        .expect("declaring contract_version parses");
        assert!(declaring
            .validate(&json!({"contract_version": "9.9.9"}))
            .is_ok());
        assert!(matches!(
            declaring.validate(&json!({"contract_version": 42})),
            Err(ContractViolation::WrongType { .. })
        ));
        assert!(matches!(
            declaring.validate(&json!({})),
            Err(ContractViolation::MissingField { .. })
        ));
        // Missing apiVersion / kind.
        assert!(Contract::from_yaml(
            "id: x\nname: x\nversion: 1.0.0\nschema:\n  required: []\n"
        )
        .is_err());
        assert!(Contract::from_yaml(&format!(
            "apiVersion: v3.2.0\nid: x\nname: x\nversion: 1.0.0\nschema:\n  required: []\n"
        ))
        .is_err());
        // Wrong apiVersion: the C5 spelling `odcs/v3.2` is NOT the
        // standard's value — the D2 audit rejects it.
        assert!(Contract::from_yaml(&format!(
            "apiVersion: odcs/v3.2\nkind: DataContract\nid: x\nname: x\nversion: 1.0.0\nschema:\n  required: []\n"
        ))
        .is_err());
        // Wrong kind.
        assert!(Contract::from_yaml(&format!(
            "apiVersion: v3.2.0\nkind: SomethingElse\nid: x\nname: x\nversion: 1.0.0\nschema:\n  required: []\n"
        ))
        .is_err());
        // Unknown status.
        assert!(Contract::from_yaml(&format!(
            "{header}id: x\nname: x\nversion: 1.0.0\nstatus: shipped\nschema:\n  required: []\n"
        ))
        .is_err());
        // Shape options incoherent with the field's types.
        assert!(Contract::from_yaml(&format!(
            "{header}id: x\nname: x\nversion: 1.0.0\nschema:\n  required:\n    - name: a\n      logicalType: string\n      dimensions: 3\n"
        ))
        .is_err());
        assert!(Contract::from_yaml(&format!(
            "{header}id: x\nname: x\nversion: 1.0.0\nschema:\n  required:\n    - name: a\n      logicalType: string\n      properties:\n        required: []\n"
        ))
        .is_err());
        assert!(Contract::from_yaml(&format!(
            "{header}id: x\nname: x\nversion: 1.0.0\nschema:\n  required:\n    - name: a\n      logicalType: object\n      item_shape:\n        required: []\n"
        ))
        .is_err());
        // A duplicate field inside a nested shape is caught too.
        assert!(Contract::from_yaml(&format!(
            "{header}id: x\nname: x\nversion: 1.0.0\nschema:\n  required:\n    - name: a\n      logicalType: object\n      properties:\n        required:\n          - name: b\n            logicalType: string\n          - name: b\n            logicalType: string\n"
        ))
        .is_err());
    }

    #[test]
    fn vector_type_matches_arrays_and_dimensions_enforce_length() {
        let c = Contract::from_yaml(
            r#"
apiVersion: v3.2.0
kind: DataContract
id: test.vec
name: vec
version: 1.0.0
schema:
  required:
    - name: v
      logicalType: vector
      items: number
      dimensions: 3
"#,
        )
        .expect("parses");
        assert!(c.validate(&json!({"v": [0.1, 0.2, 0.3]})).is_ok());
        // A non-array is a wrong type, not a dims failure.
        assert!(matches!(
            c.validate(&json!({"v": "nope"})),
            Err(ContractViolation::WrongType { .. })
        ));
        // A wrong-length vector is a NAMED dims violation.
        let err = c.validate(&json!({"v": [0.1, 0.2]})).unwrap_err();
        assert_eq!(
            err,
            ContractViolation::VectorDimensionMismatch {
                field: "v".to_string(),
                expected: 3,
                found: 2,
            }
        );
        assert_eq!(err.kind(), "vector_dimension_mismatch");
        // A bad element type is still a wrong type.
        assert!(matches!(
            c.validate(&json!({"v": [0.1, 0.2, true]})),
            Err(ContractViolation::WrongType { .. })
        ));
    }

    #[test]
    fn vector_dimensions_parameterized_per_row() {
        // No YAML dimensions (the embedding shape): any length passes
        // unparameterized; the run parameter pins it per row.
        let c = Contract::from_yaml(
            r#"
apiVersion: v3.2.0
kind: DataContract
id: test.vec2
name: vec2
version: 1.0.0
schema:
  required:
    - name: v
      logicalType: vector
      items: [number, string]
"#,
        )
        .expect("parses");
        assert!(c.validate(&json!({"v": [0.1]})).is_ok());
        assert!(c.validate(&json!({"v": [0.1, "__NAN__"]})).is_ok());
        let params = ValidationParams::with_vector_dimensions(2);
        assert!(c
            .validate_with_params(&json!({"v": [0.1, 0.2]}), &params)
            .is_ok());
        let err = c
            .validate_with_params(&json!({"v": [0.1, 0.2, 0.3]}), &params)
            .unwrap_err();
        assert_eq!(
            err,
            ContractViolation::VectorDimensionMismatch {
                field: "v".to_string(),
                expected: 2,
                found: 3,
            }
        );
        // The parameter overrides YAML dimensions when both exist.
        let c3 = Contract::from_yaml(
            r#"
apiVersion: v3.2.0
kind: DataContract
id: test.vec3
name: vec3
version: 1.0.0
schema:
  required:
    - name: v
      logicalType: vector
      items: number
      dimensions: 3
"#,
        )
        .expect("parses");
        assert!(c3
            .validate_with_params(&json!({"v": [0.1, 0.2]}), &params)
            .is_ok());
    }

    #[test]
    fn date_and_timestamp_types_are_strict() {
        let c = Contract::from_yaml(
            r#"
apiVersion: v3.2.0
kind: DataContract
id: test.dt
name: dt
version: 1.0.0
schema:
  required:
    - name: d
      logicalType: date
    - name: t
      logicalType: timestamp
"#,
        )
        .expect("parses");
        assert!(c
            .validate(&json!({"d": "2026-02-28", "t": "2026-11-19T00:00:00Z"}))
            .is_ok());
        assert!(c
            .validate(&json!({"d": "2024-02-29", "t": "2026-11-19T00:00:00.123456789+00:00"}))
            .is_ok());
        // 2026 is not a leap year; month 13; day 32.
        for bad_date in ["2026-02-29", "2026-13-01", "2026-01-32", "2026-1-1", "11/19/2026"] {
            assert!(
                matches!(
                    c.validate(&json!({"d": bad_date, "t": "2026-11-19T00:00:00Z"})),
                    Err(ContractViolation::WrongType { .. })
                ),
                "date {bad_date} must fail"
            );
        }
        for bad_ts in [
            "2026-11-19",
            "2026-11-19 00:00:00Z",
            "2026-11-19T24:00:00Z",
            "2026-11-19T00:00:00",
            "2026-11-19T00:00:00.",
            "2026-11-19T00:00:00+24:00",
            "2026-02-30T00:00:00Z",
        ] {
            assert!(
                matches!(
                    c.validate(&json!({"d": "2026-11-19", "t": bad_ts})),
                    Err(ContractViolation::WrongType { .. })
                ),
                "timestamp {bad_ts} must fail"
            );
        }
    }

    #[test]
    fn nested_shapes_validate_with_dotted_paths() {
        let c = Contract::from_yaml(
            r#"
apiVersion: v3.2.0
kind: DataContract
id: test.nested
name: nested
version: 1.0.0
schema:
  required:
    - name: obj
      logicalType: object
      properties:
        required:
          - name: inner
            logicalType: string
    - name: list
      logicalType: array
      items: object
      item_shape:
        required:
          - name: n
            logicalType: integer
    - name: mapping
      logicalType: map
      value_types: string
    - name: grouped
      logicalType: map
      value_shape:
        required:
          - name: total
            logicalType: integer
"#,
        )
        .expect("parses");
        let good = json!({
            "obj": {"inner": "x"},
            "list": [{"n": 1}, {"n": 2}],
            "mapping": {"a": "1", "b": "2"},
            "grouped": {"f.jsonl": {"total": 3}},
        });
        assert!(c.validate(&good).is_ok(), "{}", c.validate(&good).unwrap_err());
        // Missing nested required field, dotted path.
        let err = c
            .validate(&json!({
                "obj": {}, "list": [], "mapping": {}, "grouped": {},
            }))
            .unwrap_err();
        assert_eq!(
            err,
            ContractViolation::MissingField {
                field: "obj.inner".to_string()
            }
        );
        // Wrong type inside an array element, indexed path.
        let err = c
            .validate(&json!({
                "obj": {"inner": "x"}, "list": [{"n": 1}, {"n": "two"}],
                "mapping": {}, "grouped": {},
            }))
            .unwrap_err();
        assert_eq!(
            err,
            ContractViolation::WrongType {
                field: "list[1].n".to_string(),
                expected: "integer".to_string(),
                found: "string".to_string(),
            }
        );
        // A non-object array element fails as a wrong type.
        assert!(matches!(
            c.validate(&json!({
                "obj": {"inner": "x"}, "list": [7],
                "mapping": {}, "grouped": {},
            })),
            Err(ContractViolation::WrongType { .. })
        ));
        // Map value of the wrong type, bracketed key path.
        let err = c
            .validate(&json!({
                "obj": {"inner": "x"}, "list": [],
                "mapping": {"a": 1}, "grouped": {},
            }))
            .unwrap_err();
        assert!(matches!(
            err,
            ContractViolation::WrongType { field, .. } if field == "mapping[\"a\"]"
        ));
        // Map value shape violation, bracketed key path.
        let err = c
            .validate(&json!({
                "obj": {"inner": "x"}, "list": [],
                "mapping": {}, "grouped": {"f.jsonl": {}},
            }))
            .unwrap_err();
        assert_eq!(
            err,
            ContractViolation::MissingField {
                field: "grouped[\"f.jsonl\"].total".to_string()
            }
        );
        // Freeze applies recursively: an unknown nested field fails.
        assert!(matches!(
            c.validate(&json!({
                "obj": {"inner": "x", "surprise": 1}, "list": [],
                "mapping": {}, "grouped": {},
            })),
            Err(ContractViolation::UnknownField { .. })
        ));
        // But map keys are never "unknown": any key is fine.
        assert!(c
            .validate(&json!({
                "obj": {"inner": "x"}, "list": [],
                "mapping": {"anything-goes": "v"}, "grouped": {},
            }))
            .is_ok());
    }

    #[test]
    fn shipped_chunk_contract_validates_a_real_shaped_record() {
        let c = chunk_contract().expect("chunk contract parses");
        assert_eq!(c.name, "chunk");
        assert_eq!(c.version, "1.1.0");
        assert!(c.freeze);
        assert_eq!(c.api_version.as_deref(), Some(ODCS_API_VERSION));
        let rec = json!({
            "kind": "chunk", "corpus": "test", "rel_path": "a.md",
            "content_id": "abc", "chunk_id": "def", "chunk_idx": 0,
            "body_start": 0, "body_end": 10, "overlap_chars": 0,
            "text": "hello", "mtime_unix": 0,
            "source_created": null, "source_published": "2026-01-01",
        });
        assert!(c.validate(&rec).is_ok(), "{}", c.validate(&rec).unwrap_err());
        // Post-embed fields are optional and valid; `embedding` is now
        // the ODCS v3.2 vector logicalType.
        let mut post = rec.clone();
        post["embedding"] = json!([0.1, 0.2]);
        post["embedding_dim"] = json!(2);
        post["embedding_model"] = json!("m");
        post["embedding_model_version"] = json!("v");
        assert!(c.validate(&post).is_ok());
        // A non-array embedding is a wrong type under the vector type.
        let mut bad_vec = rec.clone();
        bad_vec["embedding"] = json!("not-a-vector");
        assert!(matches!(
            c.validate(&bad_vec),
            Err(ContractViolation::WrongType { .. })
        ));
        // An unknown field trips freeze.
        let mut bad = rec.clone();
        bad["bogus"] = json!(1);
        assert!(matches!(
            c.validate(&bad),
            Err(ContractViolation::UnknownField { .. })
        ));
    }

    #[test]
    fn shipped_embedding_contract_validates_all_three_producers() {
        let c = embedding_contract().expect("embedding contract parses");
        assert_eq!(c.name, "embedding");
        assert_eq!(c.version, "1.1.0");
        // nv-embed / fb-embed shape.
        assert!(c
            .validate(&json!({
                "chunk_id": "c1", "embedding": [0.1, 0.2],
                "model": "m", "model_version": "v",
            }))
            .is_ok());
        // cf-embed shape: usage object on the first batch line, null after.
        assert!(c
            .validate(&json!({
                "chunk_id": "c1", "embedding": [0.1],
                "model": "m", "usage": {"prompt_tokens": 5},
            }))
            .is_ok());
        assert!(c
            .validate(&json!({
                "chunk_id": "c1", "embedding": [0.1], "model": "m", "usage": null,
            }))
            .is_ok());
        // Manifest-governed row: no per-row model at all.
        assert!(c
            .validate(&json!({"chunk_id": "c1", "embedding": [0.1]}))
            .is_ok());
        // Prescan nonfinite sentinels ride as strings inside the vector.
        assert!(c
            .validate(&json!({"chunk_id": "c1", "embedding": [0.1, "__NAN__"]}))
            .is_ok());
        // A dims-mismatched embedding FAILS the parameterized check
        // (the loader passes the resolved model's dims per row).
        let params = ValidationParams::with_vector_dimensions(2048);
        let err = c
            .validate_with_params(
                &json!({"chunk_id": "c1", "embedding": [0.1, 0.2]}),
                &params,
            )
            .unwrap_err();
        assert_eq!(
            err,
            ContractViolation::VectorDimensionMismatch {
                field: "embedding".to_string(),
                expected: 2048,
                found: 2,
            }
        );
        // Missing embedding fails; unknown field fails under freeze.
        assert!(matches!(
            c.validate(&json!({"chunk_id": "c1"})),
            Err(ContractViolation::MissingField { .. })
        ));
        assert!(matches!(
            c.validate(&json!({"chunk_id": "c1", "embedding": [0.1], "text": "x"})),
            Err(ContractViolation::UnknownField { .. })
        ));
    }

    #[test]
    fn shipped_manifest_contract_validates_a_real_shaped_record() {
        let c = manifest_contract().expect("manifest contract parses");
        assert_eq!(c.name, "manifest");
        assert_eq!(c.version, "1.3.0");
        // D7: the run_version object is required (v1.3.0) — a record
        // without it fails, and a wrong-typed field inside it fails
        // with a dotted path.
        let run_version = json!({
            "commit": "15a9b6dd360a6644b37bdf9292b3d585e94eff9a",
            "commit_short": "15a9b6d",
            "branch": "chimney-10x-d7",
            "workspace_version": "0.1.0",
        });
        assert!(c
            .validate(&json!({
                "manifest_id": "m", "run_id": "r", "pipeline_version": "1",
                "receipts": [], "sealed_at": "2026-11-19T00:00:00Z",
                "contracts": [{"name": "chunk", "version": "1.1.0"}],
                "run_version": run_version,
            }))
            .is_ok());
        let mut no_version = json!({
            "manifest_id": "m", "run_id": "r", "pipeline_version": "1",
            "receipts": [], "sealed_at": "2026-11-19T00:00:00Z",
            "contracts": [],
        });
        assert!(matches!(
            c.validate(&no_version),
            Err(ContractViolation::MissingField { .. })
        ));
        no_version["run_version"] = json!({"commit": 42});
        assert!(matches!(
            c.validate(&no_version),
            Err(ContractViolation::WrongType { .. })
        ));
        // A monitored manifest (C8) carries an optional `monitors`
        // object — v1.1.0 allows it; v1.0.0 rejected it as unknown.
        // v1.2.0 validates its nested shape.
        let monitored = json!({
            "manifest_id": "m", "run_id": "r", "pipeline_version": "1",
            "receipts": [{
                "receipt_id": "r1", "run_id": "r", "stage_id": "walk",
                "stage_kind": "Extract", "input_hash": "h0", "output_hash": "h1",
                "records_in": 0, "records_out": 2,
                "checks": [{"check": "row_count_bounds[1,100000]", "passed": true, "detail": "records_out=2 bounds=[1,100000]"}],
                "started_at": "2026-11-19T00:00:00Z",
                "finished_at": "2026-11-19T00:00:01Z",
            }],
            "sealed_at": "2026-11-19T00:00:00Z",
            "contracts": [],
            "run_version": run_version,
            "monitors": {
                "run_id": "r", "started_at": 1763000000, "finished_at": 1763000001,
                "worst": "ok",
                "pillars": {
                    "freshness": {"status": "ok", "reason": "fresh", "details": {}},
                    "quality": {"status": "ok", "reason": "clean", "details": {}},
                    "volume": {"status": "ok", "reason": "even", "details": {}},
                    "schema": {"status": "ok", "reason": "contracted", "details": {}},
                    "lineage": {"status": "ok", "reason": "chained", "details": {}},
                },
            },
        });
        assert!(
            c.validate(&monitored).is_ok(),
            "{}",
            c.validate(&monitored).unwrap_err()
        );
        // A malformed receipt inside fails with a dotted path.
        let mut bad_receipt = monitored.clone();
        bad_receipt["receipts"][0]["records_in"] = json!("two");
        let err = c.validate(&bad_receipt).unwrap_err();
        assert!(matches!(
            err,
            ContractViolation::WrongType { field, .. } if field == "receipts[0].records_in"
        ));
        // A malformed contract ref inside fails too.
        let mut bad_ref = monitored.clone();
        bad_ref["contracts"] = json!([{"name": "chunk"}]);
        assert!(matches!(
            c.validate(&bad_ref),
            Err(ContractViolation::MissingField { .. })
        ));
        // A non-timestamp sealed_at fails (v1.2.0 types it).
        let mut bad_ts = monitored.clone();
        bad_ts["sealed_at"] = json!("yesterday");
        assert!(matches!(
            c.validate(&bad_ts),
            Err(ContractViolation::WrongType { .. })
        ));
        // Pre-contracts manifests (no `contracts` key) do NOT validate
        // against v1: the field is required, that is what versioning means.
        assert!(matches!(
            c.validate(&json!({
                "manifest_id": "m", "run_id": "r", "pipeline_version": "1",
                "receipts": [], "sealed_at": "2026-11-19T00:00:00Z",
            })),
            Err(ContractViolation::MissingField { .. })
        ));
    }

    #[test]
    fn shipped_file_contract_covers_both_variants_and_rejects_raw_text() {
        let c = file_contract().expect("file contract parses");
        assert_eq!(c.version, "1.0.0");
        // Normalized file (NormalizeStage output).
        assert!(c
            .validate(&json!({
                "kind": "file", "corpus": "test", "rel_path": "a.md",
                "size_bytes": 8, "mtime_unix": 0, "sha256_raw": "ab",
                "content_id": "cd", "text_norm": "# Notes\n",
                "text_norm_chars": 8, "source_created": null,
                "source_published": null, "source_share_url": null,
                "frontmatter_extra": {"author": "zack"},
            }))
            .is_ok());
        // Skipped too_large file: no sha256_raw, no content fields.
        assert!(c
            .validate(&json!({
                "kind": "file", "corpus": "test", "rel_path": "big.bin",
                "size_bytes": 99999999, "mtime_unix": 0, "skipped": "too_large",
            }))
            .is_ok());
        // Skipped non_utf8 file: sha256_raw present.
        assert!(c
            .validate(&json!({
                "kind": "file", "corpus": "test", "rel_path": "bin.dat",
                "size_bytes": 4, "mtime_unix": 0, "sha256_raw": "ab",
                "skipped": "non_utf8",
            }))
            .is_ok());
        // Raw pre-scrub `text` is NOT in the schema: a walk-stage record
        // must never validate as a files.jsonl payload.
        assert!(matches!(
            c.validate(&json!({
                "kind": "file", "corpus": "test", "rel_path": "a.md",
                "size_bytes": 8, "mtime_unix": 0, "sha256_raw": "ab",
                "text": "raw unscrubbed text",
            })),
            Err(ContractViolation::UnknownField { .. })
        ));
    }

    #[test]
    fn shipped_filemeta_contract_validates_a_real_shaped_record() {
        let c = filemeta_contract().expect("filemeta contract parses");
        assert_eq!(c.version, "1.0.0");
        assert!(c
            .validate(&json!({
                "kind": "filemeta", "corpus": "test", "rel_path": "a.md",
                "size_bytes": 8, "mtime_unix": 0, "sha256_raw": "ab",
                "content_id": "cd", "text_norm": "# Notes\n",
                "text_norm_chars": 8, "source_created": null,
                "source_published": "2026-01-01",
                "source_share_url": null,
            }))
            .is_ok());
        // A wrong-typed frontmatter value fails (the C5 case: the chunk
        // stage used to coerce this to null because filemeta had no
        // contract — D2 quarantines it instead).
        assert!(matches!(
            c.validate(&json!({
                "kind": "filemeta", "corpus": "test", "rel_path": "a.md",
                "size_bytes": 8, "mtime_unix": 0, "sha256_raw": "ab",
                "content_id": "cd", "text_norm": "x", "text_norm_chars": 1,
                "source_created": 42, "source_published": null,
                "source_share_url": null,
            })),
            Err(ContractViolation::WrongType { .. })
        ));
        // frontmatter_extra never rides on filemeta (ChunkStage drops it).
        assert!(matches!(
            c.validate(&json!({
                "kind": "filemeta", "corpus": "test", "rel_path": "a.md",
                "size_bytes": 8, "mtime_unix": 0, "sha256_raw": "ab",
                "content_id": "cd", "text_norm": "x", "text_norm_chars": 1,
                "source_created": null, "source_published": null,
                "source_share_url": null, "frontmatter_extra": {},
            })),
            Err(ContractViolation::UnknownField { .. })
        ));
    }

    #[test]
    fn shipped_entity_and_edge_contracts_validate_real_shapes() {
        let e = entity_contract().expect("entity contract parses");
        assert_eq!(e.version, "1.0.0");
        assert!(e
            .validate(&json!({
                "kind": "entity", "entity_id": "e1", "entity_kind": "email",
                "value": "a@b.c", "chunk_id": "c1", "corpus": "test",
            }))
            .is_ok());
        assert!(matches!(
            e.validate(&json!({
                "kind": "entity", "entity_id": "e1", "entity_kind": "email",
                "value": "a@b.c", "chunk_id": "c1",
            })),
            Err(ContractViolation::MissingField { .. })
        ));
        let g = edge_contract().expect("edge contract parses");
        assert_eq!(g.version, "1.0.0");
        assert!(g
            .validate(&json!({
                "kind": "edge", "edge_id": "ed1", "a": "e1", "b": "e2",
                "chunk_id": "c1", "corpus": "test",
            }))
            .is_ok());
        assert!(matches!(
            g.validate(&json!({
                "kind": "edge", "edge_id": "ed1", "a": "e1", "b": 2,
                "chunk_id": "c1", "corpus": "test",
            })),
            Err(ContractViolation::WrongType { .. })
        ));
    }

    #[test]
    fn shipped_quarantine_and_chained_line_contracts_validate_real_shapes() {
        let q = quarantine_contract().expect("quarantine contract parses");
        assert_eq!(q.version, "1.0.0");
        assert!(q
            .validate(&json!({
                "record_id": "rec-1", "stage": "chunk", "contract": "chunk",
                "contract_version": "1.1.0", "violation_kind": "wrong_type",
                "reason": "field 'source_created' has wrong type: expected string, found integer",
                "payload": {"kind": "chunk", "source_created": 42},
            }))
            .is_ok());
        assert!(matches!(
            q.validate(&json!({
                "record_id": "rec-1", "stage": "chunk", "contract": "chunk",
                "contract_version": "1.1.0", "violation_kind": "wrong_type",
                "reason": "x",
            })),
            Err(ContractViolation::MissingField { .. })
        ));
        let l = chained_line_contract().expect("chained-line contract parses");
        assert_eq!(l.version, "1.0.0");
        assert!(l
            .validate(&json!({
                "seq": 0, "prev_hash": "GENESIS", "record_id": "r1",
                "payload": {"kind": "chunk"}, "line_hash": "ab",
            }))
            .is_ok());
        assert!(matches!(
            l.validate(&json!({
                "seq": "0", "prev_hash": "GENESIS", "record_id": "r1",
                "payload": {"kind": "chunk"}, "line_hash": "ab",
            })),
            Err(ContractViolation::WrongType { .. })
        ));
    }

    #[test]
    fn shipped_run_params_contract_validates_a_real_shaped_record() {
        let c = run_params_contract().expect("run-params contract parses");
        assert_eq!(c.version, "1.0.0");
        let mut params = json!({
            "chunk_size_chars": 2000, "chunk_overlap_chars": 200,
            "chunk_boundary": "paragraph (blank-line split), greedy; overlong paragraphs hard-split",
            "max_file_bytes": 10000000, "exclude_dirs": [".git", "target"],
            "contracts": {"chunk": "1.1.0", "manifest": "1.3.0"},
            "quarantined_records": 0, "quarantine_file": "quarantine.jsonl",
            "normalize": "unicode NFC; CRLF/CR->LF",
            "content_id": "sha256_hex(normalized_text)",
            "chunk_id": "sha256_hex('chunk' || 0x00 || content_id || 0x00 || rel_path || 0x00 || chunk_idx)",
            "entity_id": "sha256_hex('entity' || 0x00 || kind || 0x00 || value)",
            "edge_id": "sha256_hex('edge' || 0x00 || a || 0x00 || b || 0x00 || chunk_id), a<=b",
            "jsonl_chaining": "line_hash = sha256_hex(prev_hash || 0x00 || canonical_payload_json); genesis prev_hash='GENESIS'",
            "record_id": "blake2b-256 (ingest-core, sealed scaffold primitive) over canonical payload",
            "walk_order": "lexicographic byte order on '/'-joined relative paths",
            "entity_scanners": ["email", "url"],
            "max_entities_per_chunk": 64,
            "frontmatter": "--- fenced flat key: value; created/published/share_url preserved as source timestamps",
            "secret_scrub": "etl-scrub at normalize",
        });
        assert!(
            c.validate(&params).is_ok(),
            "{}",
            c.validate(&params).unwrap_err()
        );
        // The finish() patch (extra_exclude_*) and the merge-embeddings
        // patch (embeddings_merged_posthoc / tool / model) are optional
        // and valid.
        params["extra_exclude_dirs"] = json!(["vendor"]);
        params["extra_exclude_reason"] = json!("vendored dirs");
        params["embeddings_merged_posthoc"] = json!(true);
        params["embeddings_merge_tool"] = json!("merge-embeddings");
        params["embedding_model"] = json!("nvidia/nemotron-3.5-embed-1b");
        assert!(c.validate(&params).is_ok());
        // A non-string contracts-map value fails with a bracketed path.
        let mut bad = params.clone();
        bad["contracts"]["chunk"] = json!(110);
        assert!(matches!(
            c.validate(&bad),
            Err(ContractViolation::WrongType { .. })
        ));
    }

    #[test]
    fn shipped_run_summary_contract_validates_a_real_shaped_record() {
        let c = run_summary_contract().expect("run-summary contract parses");
        // v1.1.0 (CHIMNEY 10/10 D5): optional egress_opt_in +
        // egress_batches fields; pre-D5 summaries (without them)
        // still validate, as this test's record proves.
        assert_eq!(c.version, "1.1.0");
        assert!(c
            .validate(&json!({
                "run_id": "run-1", "corpus": "test", "root": "/root",
                "out": "/out", "extra_exclude_dirs": ["vendor"],
                "manifest_id": "ab", "manifest_valid": true,
                "embed_enabled": false, "embed_model_requested": "auto",
                "files": 2, "chunks": 2, "entities": 1, "edges": 0,
                "wall_clock_ms": 12,
                "stages": [{"stage": "walk", "kind": "Extract", "records_in": 0,
                            "records_out": 2, "receipt_id": "r1"}],
            }))
            .is_ok());
        // A malformed stage entry fails with a dotted path.
        assert!(matches!(
            c.validate(&json!({
                "run_id": "run-1", "corpus": "test", "root": "/root",
                "out": "/out", "extra_exclude_dirs": [],
                "manifest_id": "ab", "manifest_valid": true,
                "embed_enabled": false, "embed_model_requested": "auto",
                "files": 0, "chunks": 0, "entities": 0, "edges": 0,
                "wall_clock_ms": 0,
                "stages": [{"stage": "walk"}],
            })),
            Err(ContractViolation::MissingField { .. })
        ));
    }

    #[test]
    fn shipped_digest_contract_validates_a_real_shaped_record() {
        let c = digest_contract().expect("digest contract parses");
        assert_eq!(c.version, "1.1.0");
        let digest = json!({
            "run_id": "run-1", "manifest_id": "ab", "manifest_valid": true,
            "run_version": {
                "commit": "15a9b6dd360a6644b37bdf9292b3d585e94eff9a",
                "commit_short": "15a9b6d",
                "branch": "chimney-10x-d7",
                "workspace_version": "0.1.0",
            },
            "stages": [{"stage": "walk", "records_in": 0, "records_out": 2, "comparable": true}],
            "landed": [{"label": "chunks", "count": 2}],
            "rejected_total": 0, "rejections": [],
            "rejects_file": "quarantine.jsonl",
            "monitors": {
                "run_id": "run-1", "started_at": 1763000000, "finished_at": null,
                "worst": "ok",
                "pillars": {
                    "freshness": {"status": "ok", "reason": "fresh", "details": {}},
                    "quality": {"status": "ok", "reason": "clean", "details": {}},
                    "volume": {"status": "ok", "reason": "even", "details": {}},
                    "schema": {"status": "ok", "reason": "contracted", "details": {}},
                    "lineage": {"status": "ok", "reason": "chained", "details": {}},
                },
            },
            "worst": "ok",
            "next_steps": ["no action required — run is clean"],
            "digest_id": "cd",
        });
        assert!(
            c.validate(&digest).is_ok(),
            "{}",
            c.validate(&digest).unwrap_err()
        );
        // An unmonitored run: monitors/worst null, rejects_file null —
        // all present-but-null in the JSON twin.
        let mut unmon = digest.clone();
        unmon["monitors"] = Value::Null;
        unmon["worst"] = Value::Null;
        unmon["rejects_file"] = Value::Null;
        assert!(c.validate(&unmon).is_ok());
        // A malformed landed entry fails.
        let mut bad = digest.clone();
        bad["landed"][0]["count"] = json!("two");
        assert!(matches!(
            c.validate(&bad),
            Err(ContractViolation::WrongType { .. })
        ));
    }

    #[test]
    fn shipped_boundary_manifest_contract_validates_a_real_shaped_record() {
        let c = boundary_manifest_contract().expect("boundary-manifest contract parses");
        assert_eq!(c.version, "1.0.0");
        let manifest = json!({
            "version": 1,
            "derived_from": {
                "frozen_counts_source": "ledger 14924",
                "totals_source": "re-derived at load time",
                "model_strings_source": "provider table",
            },
            "files": {
                "embed6_out0.jsonl.tmp": {
                    "sha256": "ab",
                    "total_lines": 5000,
                    "ranges": [
                        {"model": "nvidia/nemotron-3.5-embed-1b",
                         "config": "nemotron-3.5-embed-1b/passage/float32",
                         "dims": 2048, "line_start": 0, "line_end": 2502},
                        {"model": "nvidia/nemotron-3-embed-1b",
                         "config": "nemotron-3-embed-1b/passage/float32",
                         "dims": 2048, "line_start": 2502, "line_end": 5000},
                    ],
                },
            },
            "fallback_single_model": {
                "embed6_fb_mistral_out2.jsonl": {
                    "model": "mistral-embed",
                    "config": "mistral-embed/passage/float32",
                    "dims": 1024, "total_lines": 7, "growing_file": true,
                    "ranges": [{"model": "mistral-embed",
                                "config": "mistral-embed/passage/float32",
                                "dims": 1024, "line_start": 0, "line_end": 7}],
                },
            },
        });
        assert!(
            c.validate(&manifest).is_ok(),
            "{}",
            c.validate(&manifest).unwrap_err()
        );
        // A wrong-typed range bound fails with a bracketed path.
        let mut bad = manifest.clone();
        bad["files"]["embed6_out0.jsonl.tmp"]["ranges"][0]["dims"] = json!("2048");
        assert!(matches!(
            c.validate(&bad),
            Err(ContractViolation::WrongType { .. })
        ));
        // A missing derived_from field fails.
        let mut bad2 = manifest.clone();
        bad2["derived_from"]
            .as_object_mut()
            .unwrap()
            .remove("totals_source");
        assert!(matches!(
            c.validate(&bad2),
            Err(ContractViolation::MissingField { .. })
        ));
    }

    #[test]
    fn shipped_rejected_row_and_file_rejection_contracts_validate_real_shapes() {
        let r = rejected_row_contract().expect("rejected-row contract parses");
        assert_eq!(r.version, "1.0.0");
        assert!(r
            .validate(&json!({
                "chunk_id": "c1", "model": "mistral-embed", "line": 4,
                "reject_reason": "unknown model x not in provider table",
                "row": "{\"chunk_id\":\"c1\"}",
            }))
            .is_ok());
        // A manifest-governed rejection has a null row model.
        assert!(r
            .validate(&json!({
                "chunk_id": "c1", "model": null, "line": 0,
                "reject_reason": "contract violation (embedding v1.1.0): missing required field 'embedding'",
                "row": "{}",
            }))
            .is_ok());
        assert!(matches!(
            r.validate(&json!({
                "chunk_id": "c1", "model": null, "line": "4",
                "reject_reason": "x", "row": "{}",
            })),
            Err(ContractViolation::WrongType { .. })
        ));
        let f = file_rejection_contract().expect("file-rejection contract parses");
        assert_eq!(f.version, "1.0.0");
        assert!(f
            .validate(&json!({
                "path": "/tmp/nomodel.jsonl", "sha256": "ab",
                "sampled_row_keys": [["chunk_id", "embedding"]],
                "ledger_seq": null,
                "reason": "no per-row model and no manifest",
            }))
            .is_ok());
        assert!(matches!(
            f.validate(&json!({
                "path": "/tmp/x", "sha256": "ab",
                "sampled_row_keys": [["chunk_id"]],
                "ledger_seq": "12",
                "reason": "x",
            })),
            Err(ContractViolation::WrongType { .. })
        ));
    }

    #[test]
    fn registry_lists_every_shipped_contract_file() {
        // Drift test (C6 pattern): every YAML file under contracts/
        // must be in the registry, and every registry entry must have
        // a file. A contract added to the directory but not the
        // registry fails here instead of shipping unenforced.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("contracts");
        let mut files: Vec<String> = Vec::new();
        for entry in std::fs::read_dir(&dir).expect("contracts dir readable") {
            let entry = entry.expect("dir entry readable");
            let name = entry.file_name().to_string_lossy().to_string();
            if name.ends_with(".yaml") {
                let text = std::fs::read_to_string(entry.path()).expect("contract readable");
                let c = Contract::from_yaml(&text).expect("shipped YAML parses");
                files.push(c.name.clone());
            }
        }
        files.sort();
        let registered: Vec<String> = all_contracts()
            .expect("registry parses")
            .iter()
            .map(|c| c.name.clone())
            .collect();
        assert_eq!(files, registered, "registry drifted from contracts/");
        assert_eq!(registered.len(), 15, "D2 ships 15 contracts");
        // The two run groups partition the registry: no overlap, full cover.
        let ingest: Vec<String> = ingest_run_contracts()
            .expect("ingest registry parses")
            .iter()
            .map(|c| c.name.clone())
            .collect();
        let loader: Vec<String> = loader_contracts()
            .expect("loader registry parses")
            .iter()
            .map(|c| c.name.clone())
            .collect();
        assert_eq!(ingest.len(), 11);
        assert_eq!(loader.len(), 4);
        let mut union: Vec<String> = ingest.iter().chain(loader.iter()).cloned().collect();
        union.sort();
        assert_eq!(union, registered);
        // Every shipped contract is frozen and active — and its drift
        // mode is freeze (E9: the default stays freeze; a contract
        // opts into warn/absorb by declaring drift_mode + a version
        // bump, never silently).
        for c in all_contracts().expect("registry parses") {
            assert!(c.freeze, "contract {} must ship frozen", c.name);
            assert_eq!(
                c.drift_mode,
                DriftMode::Freeze,
                "contract {} must ship with drift_mode freeze",
                c.name
            );
            assert_eq!(
                c.status.as_deref(),
                Some("active"),
                "contract {} must ship active",
                c.name
            );
            assert_eq!(c.api_version.as_deref(), Some(ODCS_API_VERSION));
        }
    }

    #[test]
    fn monitors_shape_is_the_same_in_manifest_and_digest() {
        // Drift test: the MonitorReport shape is written twice (once in
        // each contract's YAML) because YAML has no cross-file import.
        // If one copy drifts, this fails instead of the two datasets
        // quietly disagreeing about what a monitor report is.
        let manifest = manifest_contract().expect("manifest contract parses");
        let digest = digest_contract().expect("digest contract parses");
        let find = |c: &Contract| {
            c.schema
                .required
                .iter()
                .chain(c.schema.optional.iter())
                .find(|f| f.name == "monitors")
                .expect("monitors field present")
                .clone()
        };
        let m = find(&manifest);
        let d = find(&digest);
        // The digest's monitors is nullable (present-but-null in the
        // JSON twin); the manifest's is absent-when-unmonitored.
        // Everything else — the nested shape — must be identical.
        assert_eq!(m.properties, d.properties, "monitors properties drifted");
        assert_eq!(m.types, d.types);
    }

    #[test]
    fn run_version_shape_is_the_same_in_manifest_and_digest() {
        // Drift test (D7): the RunVersion shape is written twice
        // (once in each contract's YAML) because YAML has no
        // cross-file import. D3/D5 consume one shape — if one copy
        // drifts, this fails instead of the two receipts quietly
        // disagreeing about what a run version is.
        let manifest = manifest_contract().expect("manifest contract parses");
        let digest = digest_contract().expect("digest contract parses");
        let find = |c: &Contract| {
            c.schema
                .required
                .iter()
                .find(|f| f.name == "run_version")
                .expect("run_version field present")
                .clone()
        };
        let m = find(&manifest);
        let d = find(&digest);
        assert_eq!(m.properties, d.properties, "run_version properties drifted");
        assert_eq!(m.types, d.types);
        // And the shape matches the Rust struct it pins: the four
        // RunVersion fields, all required strings.
        let props = m.properties.expect("run_version has properties");
        let names: Vec<&str> = props
            .required
            .iter()
            .map(|f| f.name.as_str())
            .collect();
        assert_eq!(
            names,
            ["commit", "commit_short", "branch", "workspace_version"]
        );
    }

    #[test]
    fn shipped_run_summary_contract_v1_1_0_validates_egress_fields() {
        // D5: run-summary v1.1.0 adds optional `egress_opt_in` +
        // `egress_batches` (the per-batch provenance tuples). A
        // summary with them validates; a summary without them still
        // validates (pre-D5 summaries); a malformed tuple fails.
        let c = run_summary_contract().expect("run-summary contract parses");
        assert_eq!(c.version, "1.1.0", "bump the version with the fields");
        let base = json!({
            "run_id": "ingest-c-0123456789abcdef",
            "corpus": "c",
            "root": "/corpus",
            "out": "/out",
            "extra_exclude_dirs": [],
            "manifest_id": "abc",
            "manifest_valid": true,
            "embed_enabled": true,
            "embed_model_requested": "auto",
            "files": 1,
            "chunks": 2,
            "entities": 0,
            "edges": 0,
            "wall_clock_ms": 5,
            "stages": [],
        });
        // Without the egress fields: still valid (optional).
        assert!(c.validate(&base).is_ok(), "{}", c.validate(&base).unwrap_err());
        // With them: valid.
        let mut with_egress = base.clone();
        with_egress["egress_opt_in"] = json!("flag");
        with_egress["egress_batches"] = json!([{
            "batch_index": 0,
            "chunks": 2,
            "provenance": {
                "provider": "nvidia",
                "model": "nvidia/nemotron-3.5-embed-1b",
                "config": "nemotron-3.5-embed-1b/passage/float32",
                "content_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            },
        }]);
        assert!(c.validate(&with_egress).is_ok(), "{}", c.validate(&with_egress).unwrap_err());
        // Null opt-in + empty batches (a --no-embed run): valid.
        let mut no_egress = base.clone();
        no_egress["egress_opt_in"] = json!(null);
        no_egress["egress_batches"] = json!([]);
        assert!(c.validate(&no_egress).is_ok(), "{}", c.validate(&no_egress).unwrap_err());
        // A tuple missing a field fails (freeze applies recursively).
        let mut bad = base.clone();
        bad["egress_batches"] = json!([{
            "batch_index": 0,
            "chunks": 2,
            "provenance": {"provider": "nvidia", "model": "m", "config": "c"},
        }]);
        assert!(matches!(
            c.validate(&bad),
            Err(ContractViolation::MissingField { .. })
        ));
        // A tuple with an extra field fails.
        let mut extra = base.clone();
        extra["egress_batches"] = json!([{
            "batch_index": 0,
            "chunks": 2,
            "provenance": {
                "provider": "nvidia",
                "model": "m",
                "config": "c",
                "content_hash": "h",
                "surprise": true,
            },
        }]);
        assert!(matches!(
            c.validate(&extra),
            Err(ContractViolation::UnknownField { .. })
        ));
    }
}
