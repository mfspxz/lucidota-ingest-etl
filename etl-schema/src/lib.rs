//! Versioned YAML data contracts (ODCS-style) for the CHIMNEY pipeline.
//!
//! Steal #1 from BENCHMARK.md §5 (ODCS, R4 §5) + steal #4 (dlt contract
//! modes, R2 §1): one versioned YAML file per record shape, enforced at
//! the gate before any row lands. Three contracts ship in `contracts/`:
//!
//! - `chunk` v1.0.0 — the chunk record as emitted by `ChunkStage`.
//! - `embedding` v1.0.0 — one provider-output embedding row, as consumed
//!   by the loader.
//! - `manifest` v1.0.0 — the sealed run manifest (`manifest.json`).
//!
//! Rules:
//! - `freeze` defaults to **true**: an unknown field is a violation, not
//!   a new column. A contract version opts out explicitly with
//!   `freeze: false`.
//! - `version` is semver (`X.Y.Z`), validated at parse. ANY field change
//!   bumps the version; contracts are never edited in place.
//! - A record may carry a `contract_version` field; when present it must
//!   equal the contract's version, else [`ContractViolation::VersionMismatch`].
//!   The field is reserved metadata: it never counts as an unknown field,
//!   even under freeze.
//! - Validation is shallow in v1: array `items` types are checked, but
//!   nested object shapes are not (see the manifest contract's TODO).

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use std::collections::BTreeSet;
use thiserror::Error;

/// Reserved record field: when a record carries it, it must equal the
/// contract's version. Never counts as an unknown field under freeze.
pub const CONTRACT_VERSION_FIELD: &str = "contract_version";

/// One JSON type a field may hold. ODCS `logicalType` vocabulary, minus
/// the date/timestamp/vector types v1 does not need (vector is a v2
/// TODO on the embedding contract — dims are model-dependent).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FieldType {
    String,
    Integer,
    Number,
    Boolean,
    Array,
    Object,
}

impl FieldType {
    /// JSON type name as reported in violations.
    fn name(self) -> &'static str {
        match self {
            FieldType::String => "string",
            FieldType::Integer => "integer",
            FieldType::Number => "number",
            FieldType::Boolean => "boolean",
            FieldType::Array => "array",
            FieldType::Object => "object",
        }
    }

    /// Does `v` hold this type? Integer is strict: a JSON float (even
    /// `2.0`) is not an integer. Number accepts any JSON number.
    fn matches(self, v: &Value) -> bool {
        match self {
            FieldType::String => v.is_string(),
            FieldType::Integer => v.is_i64() || v.is_u64(),
            FieldType::Number => v.is_number(),
            FieldType::Boolean => v.is_boolean(),
            FieldType::Array => v.is_array(),
            FieldType::Object => v.is_object(),
        }
    }
}

/// One or more [`FieldType`]s: a field's `logicalType` may be a single
/// type (`logicalType: string`) or a union (`logicalType: [number, string]`).
/// Stored sorted/deduped so the expected-type string is deterministic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldTypes(Vec<FieldType>);

impl FieldTypes {
    fn matches(&self, v: &Value) -> bool {
        self.0.iter().any(|t| t.matches(v))
    }

    /// Human-readable expected-type list, e.g. `string` or `number|string`.
    fn describe(&self) -> String {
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

/// One field in a contract: name, allowed type(s), nullability, and (for
/// arrays) the allowed element type(s).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldSpec {
    pub name: String,
    #[serde(rename = "logicalType")]
    pub types: FieldTypes,
    /// Null is accepted for this field (in addition to its declared types).
    #[serde(default)]
    pub nullable: bool,
    /// For `array` fields: every element must match one of these types.
    #[serde(default)]
    pub items: Option<FieldTypes>,
    #[serde(default)]
    pub description: Option<String>,
}

/// The `schema` block of a contract: required + optional fields.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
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
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Contract {
    #[serde(rename = "apiVersion", default)]
    pub api_version: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    pub id: String,
    pub name: String,
    /// Semver `X.Y.Z`, validated at parse.
    pub version: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default = "default_freeze")]
    pub freeze: bool,
    pub schema: ContractSchema,
}

fn default_freeze() -> bool {
    true
}

/// A `{name, version}` reference to a contract, as recorded in
/// run-params.json, the run manifest, and the loader report so a run is
/// auditable against the contracts that governed it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ContractRef {
    pub name: String,
    pub version: String,
}

/// One contract violation: the typed reason a record was rejected or
/// quarantined. Never a panic, never a bare string.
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

fn json_type_name(v: &Value) -> &'static str {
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
    /// (semver version, no duplicate or doubly-declared fields).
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
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for f in self
            .schema
            .required
            .iter()
            .chain(self.schema.optional.iter())
        {
            if f.name == CONTRACT_VERSION_FIELD {
                return Err(invalid(format!(
                    "contract '{}' must not declare the reserved field '{CONTRACT_VERSION_FIELD}'",
                    self.name
                )));
            }
            if !seen.insert(f.name.as_str()) {
                return Err(invalid(format!(
                    "contract '{}' declares field '{}' twice",
                    self.name, f.name
                )));
            }
        }
        Ok(())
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

    /// Validate one record against this contract. Fails on the FIRST
    /// violation found, in deterministic order: version, then required
    /// fields (declaration order), then optional fields (declaration
    /// order), then unknown fields (lexicographic — serde_json maps sort
    /// keys).
    pub fn validate(&self, record: &Value) -> Result<(), ContractViolation> {
        let obj = match record.as_object() {
            Some(o) => o,
            None => return Err(ContractViolation::NotAnObject),
        };

        // Reserved version field: when a record declares its contract
        // version, it must match this contract's version.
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

        for f in &self.schema.required {
            match obj.get(&f.name) {
                None => {
                    return Err(ContractViolation::MissingField {
                        field: f.name.clone(),
                    })
                }
                Some(v) => check_field(f, v)?,
            }
        }
        for f in &self.schema.optional {
            if let Some(v) = obj.get(&f.name) {
                check_field(f, v)?;
            }
        }

        if self.freeze {
            let known: BTreeSet<&str> = self
                .schema
                .required
                .iter()
                .chain(self.schema.optional.iter())
                .map(|f| f.name.as_str())
                .chain([CONTRACT_VERSION_FIELD])
                .collect();
            for key in obj.keys() {
                if !known.contains(key.as_str()) {
                    return Err(ContractViolation::UnknownField {
                        field: key.clone(),
                    });
                }
            }
        }
        Ok(())
    }
}

fn check_field(spec: &FieldSpec, v: &Value) -> Result<(), ContractViolation> {
    if v.is_null() {
        if spec.nullable {
            return Ok(());
        }
        return Err(ContractViolation::WrongType {
            field: spec.name.clone(),
            expected: spec.types.describe(),
            found: "null".to_string(),
        });
    }
    if !spec.types.matches(v) {
        return Err(ContractViolation::WrongType {
            field: spec.name.clone(),
            expected: spec.types.describe(),
            found: json_type_name(v).to_string(),
        });
    }
    if let (Some(items), Value::Array(elems)) = (&spec.items, v) {
        for (i, e) in elems.iter().enumerate() {
            if !items.matches(e) {
                return Err(ContractViolation::WrongType {
                    field: format!("{}[{i}]", spec.name),
                    expected: items.describe(),
                    found: json_type_name(e).to_string(),
                });
            }
        }
    }
    Ok(())
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn test_contract(freeze: bool) -> Contract {
        Contract::from_yaml(&format!(
            r#"
id: test.widget
name: widget
version: 1.2.3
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
        // Bad semver.
        assert!(Contract::from_yaml(
            "id: x\nname: x\nversion: 1.0\nschema:\n  required: []\n"
        )
        .is_err());
        // Duplicate field across required/optional.
        assert!(Contract::from_yaml(
            "id: x\nname: x\nversion: 1.0.0\nschema:\n  required:\n    - name: a\n      logicalType: string\n  optional:\n    - name: a\n      logicalType: string\n"
        )
        .is_err());
        // Reserved field declared.
        assert!(Contract::from_yaml(
            "id: x\nname: x\nversion: 1.0.0\nschema:\n  required:\n    - name: contract_version\n      logicalType: string\n"
        )
        .is_err());
    }

    #[test]
    fn shipped_chunk_contract_validates_a_real_shaped_record() {
        let c = chunk_contract().expect("chunk contract parses");
        assert_eq!(c.name, "chunk");
        assert_eq!(c.version, "1.0.0");
        assert!(c.freeze);
        let rec = json!({
            "kind": "chunk", "corpus": "test", "rel_path": "a.md",
            "content_id": "abc", "chunk_id": "def", "chunk_idx": 0,
            "body_start": 0, "body_end": 10, "overlap_chars": 0,
            "text": "hello", "mtime_unix": 0,
            "source_created": null, "source_published": "2026-01-01",
        });
        assert!(c.validate(&rec).is_ok(), "{}", c.validate(&rec).unwrap_err());
        // Post-embed fields are optional and valid.
        let mut post = rec.clone();
        post["embedding"] = json!([0.1, 0.2]);
        post["embedding_dim"] = json!(2);
        post["embedding_model"] = json!("m");
        post["embedding_model_version"] = json!("v");
        assert!(c.validate(&post).is_ok());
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
        assert_eq!(c.version, "1.0.0");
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
        assert_eq!(c.version, "1.1.0");
        assert!(c
            .validate(&json!({
                "manifest_id": "m", "run_id": "r", "pipeline_version": "1",
                "receipts": [], "sealed_at": "2026-11-19T00:00:00Z",
                "contracts": [{"name": "chunk", "version": "1.0.0"}],
            }))
            .is_ok());
        // A monitored manifest (C8) carries an optional `monitors`
        // object — v1.1.0 allows it; v1.0.0 rejected it as unknown.
        assert!(c
            .validate(&json!({
                "manifest_id": "m", "run_id": "r", "pipeline_version": "1",
                "receipts": [], "sealed_at": "2026-11-19T00:00:00Z",
                "contracts": [],
                "monitors": {"worst": "ok", "pillars": {}},
            }))
            .is_ok());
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
}
