//! RecordBatch schemas for the pipeline's record shapes.
//!
//! Each schema mirrors its etl-schema contract field-for-field (see
//! the crate docs for the filemeta exception: no contract exists, so
//! the schema mirrors the `ChunkStage` producer block). Field order
//! follows the contract YAML declaration order, then the reserved
//! `contract_version` field last.
//!
//! Type mapping (contract `logicalType` -> Arrow):
//! - `string` -> `Utf8`
//! - `integer` -> `Int64` (strict: JSON floats are not integers,
//!   exactly as the contract gate enforces)
//! - `number` (embedding components) -> `Float64`
//! - `array` of `number` -> `List<Float64>` (chunk post-embed field)
//! - `array` of `[number, string]` -> the union struct list
//!   `List<Struct<num: Float64, text: Utf8>>` (embedding vector; see
//!   the crate docs for why)
//! - `object` (embedding `usage`) -> `Utf8` holding the canonical
//!   JSON serialization, plus the `usage_present: Boolean` presence
//!   column (the field is optional AND nullable, so null alone cannot
//!   distinguish absent from null)
//! - `boolean` -> `Boolean` (only the `usage_present` presence bit
//!   uses it today)
//!
//! Nullability maps the contract's required/optional + nullable
//! grid: required+non-nullable -> non-nullable; everything else ->
//! nullable. The conversion layer (`convert`) interprets null on an
//! optional field as "absent" and null on a required+nullable field
//! as an explicit JSON null.

use arrow::datatypes::{DataType, Field, Fields, Schema};
use std::collections::HashMap;
use std::sync::Arc;

/// Schema metadata key: the etl-schema contract name this schema mirrors.
pub const META_CONTRACT: &str = "chimney.contract";
/// Schema metadata key: the contract version this schema mirrors.
pub const META_CONTRACT_VERSION: &str = "chimney.contract_version";
/// Schema metadata key: the etl-arrow schema revision (bump when the
/// Arrow mapping itself changes without a contract change).
pub const META_ARROW_SCHEMA_VERSION: &str = "chimney.arrow_schema_version";

/// The reserved contract-version field: carried verbatim on records
/// that declare it, never counted as an unknown field (mirrors
/// `etl_schema::CONTRACT_VERSION_FIELD`).
pub const CONTRACT_VERSION_FIELD: &str = "contract_version";

/// The embedding `usage` presence bit column (see the module docs).
pub const USAGE_PRESENT_FIELD: &str = "usage_present";

/// The embedding vector element struct: exactly one of `num` / `text`
/// is set per element. `num` holds JSON numbers (as f64); `text`
/// holds JSON strings (in practice the prescan nonfinite sentinels).
pub fn embedding_element_fields() -> Fields {
    vec![
        Field::new("num", DataType::Float64, true),
        Field::new("text", DataType::Utf8, true),
    ]
    .into()
}

/// The embedding vector column type: `list<struct<num: double,
/// text: utf8>>`. The item field is nullable (that is the type
/// `ListBuilder` produces); our writer never emits a null element —
/// a null element in a foreign batch is a per-row conversion error.
pub fn embedding_vector_type() -> DataType {
    DataType::List(Arc::new(Field::new(
        "item",
        DataType::Struct(embedding_element_fields()),
        true,
    )))
}

fn metadata(contract: &str, version: &str) -> HashMap<String, String> {
    HashMap::from([
        (META_CONTRACT.to_string(), contract.to_string()),
        (META_CONTRACT_VERSION.to_string(), version.to_string()),
        (META_ARROW_SCHEMA_VERSION.to_string(), "1".to_string()),
    ])
}

/// The chunk schema: `chunk` contract v1.0.0
/// (`etl-schema/contracts/chunk-v1.yaml`), declaration order, plus
/// the reserved `contract_version` field.
pub fn chunk_schema() -> Schema {
    Schema::new_with_metadata(
        vec![
            Field::new("kind", DataType::Utf8, false),
            Field::new("corpus", DataType::Utf8, false),
            Field::new("rel_path", DataType::Utf8, false),
            Field::new("content_id", DataType::Utf8, false),
            Field::new("chunk_id", DataType::Utf8, false),
            Field::new("chunk_idx", DataType::Int64, false),
            Field::new("body_start", DataType::Int64, false),
            Field::new("body_end", DataType::Int64, false),
            Field::new("overlap_chars", DataType::Int64, false),
            Field::new("text", DataType::Utf8, false),
            Field::new("mtime_unix", DataType::Int64, false),
            Field::new("source_created", DataType::Utf8, true),
            Field::new("source_published", DataType::Utf8, true),
            // Optional post-embed fields (added downstream by
            // EmbedStage / merge-embeddings). The chunk contract's
            // `embedding` items are number-only (no sentinel strings:
            // the post-embed chunk carries the loader's f32 vector,
            // not prescan output), so a plain Float64 list suffices.
            // The item field is nullable (the type `ListBuilder`
            // produces); our writer never emits a null element.
            Field::new(
                "embedding",
                DataType::List(Arc::new(Field::new("item", DataType::Float64, true))),
                true,
            ),
            Field::new("embedding_dim", DataType::Int64, true),
            Field::new("embedding_model", DataType::Utf8, true),
            Field::new("embedding_model_version", DataType::Utf8, true),
            Field::new(CONTRACT_VERSION_FIELD, DataType::Utf8, true),
        ],
        metadata("chunk", "1.0.0"),
    )
}

/// The embedding schema: `embedding` contract v1.0.0
/// (`etl-schema/contracts/embedding-v1.yaml`), declaration order,
/// plus `usage_present` and the reserved `contract_version` field.
pub fn embedding_schema() -> Schema {
    Schema::new_with_metadata(
        vec![
            Field::new("chunk_id", DataType::Utf8, false),
            Field::new("embedding", embedding_vector_type(), false),
            Field::new("model", DataType::Utf8, true),
            Field::new("model_version", DataType::Utf8, true),
            // `usage` is an object in JSON; it rides as its canonical
            // JSON serialization. See the module docs for the
            // presence column.
            Field::new("usage", DataType::Utf8, true),
            Field::new(USAGE_PRESENT_FIELD, DataType::Boolean, false),
            Field::new(CONTRACT_VERSION_FIELD, DataType::Utf8, true),
        ],
        metadata("embedding", "1.0.0"),
    )
}

/// The filemeta schema: the `ChunkStage` filemeta `json!` block
/// (`ingest-etl/src/ingest_stages.rs`), declaration order, plus the
/// reserved `contract_version` field. There is NO etl-schema
/// contract for filemeta — if one lands, re-pin this schema against
/// it (contract name/version in the metadata are the producer's,
/// `filemeta` / `1.0.0`, until then).
pub fn filemeta_schema() -> Schema {
    Schema::new_with_metadata(
        vec![
            Field::new("kind", DataType::Utf8, false),
            Field::new("corpus", DataType::Utf8, false),
            Field::new("rel_path", DataType::Utf8, false),
            Field::new("size_bytes", DataType::Int64, false),
            Field::new("mtime_unix", DataType::Int64, false),
            Field::new("sha256_raw", DataType::Utf8, false),
            Field::new("content_id", DataType::Utf8, false),
            Field::new("text_norm", DataType::Utf8, false),
            Field::new("text_norm_chars", DataType::Int64, false),
            // Inherited frontmatter values, coerced to string-or-null
            // by the stage (`opt_string_or_null`).
            Field::new("source_created", DataType::Utf8, true),
            Field::new("source_published", DataType::Utf8, true),
            Field::new("source_share_url", DataType::Utf8, true),
            Field::new(CONTRACT_VERSION_FIELD, DataType::Utf8, true),
        ],
        metadata("filemeta", "1.0.0"),
    )
}

/// Do two schemas agree field-for-field (name, data type,
/// nullability, in order)? Schema metadata is NOT compared: a
/// foreign batch with the right fields but no `chimney.*` metadata
/// still loads. Used by the reader side before converting a batch.
pub fn schemas_match(a: &Schema, b: &Schema) -> bool {
    if a.fields().len() != b.fields().len() {
        return false;
    }
    a.fields().iter().zip(b.fields().iter()).all(|(x, y)| {
        x.name() == y.name()
            && x.data_type() == y.data_type()
            && x.is_nullable() == y.is_nullable()
    })
}

/// One-line schema summary for error messages (`name: type` pairs).
pub fn describe_schema(schema: &Schema) -> String {
    schema
        .fields()
        .iter()
        .map(|f| format!("{}: {}", f.name(), f.data_type()))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schemas_carry_contract_metadata() {
        for (schema, name, version) in [
            (chunk_schema(), "chunk", "1.0.0"),
            (embedding_schema(), "embedding", "1.0.0"),
            (filemeta_schema(), "filemeta", "1.0.0"),
        ] {
            let meta = schema.metadata();
            assert_eq!(meta.get(META_CONTRACT).map(String::as_str), Some(name));
            assert_eq!(
                meta.get(META_CONTRACT_VERSION).map(String::as_str),
                Some(version)
            );
            assert_eq!(
                meta.get(META_ARROW_SCHEMA_VERSION).map(String::as_str),
                Some("1")
            );
        }
    }

    #[test]
    fn schema_field_names_are_pinned() {
        let names = |s: &Schema| {
            s.fields()
                .iter()
                .map(|f| f.name().clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            names(&chunk_schema()),
            vec![
                "kind",
                "corpus",
                "rel_path",
                "content_id",
                "chunk_id",
                "chunk_idx",
                "body_start",
                "body_end",
                "overlap_chars",
                "text",
                "mtime_unix",
                "source_created",
                "source_published",
                "embedding",
                "embedding_dim",
                "embedding_model",
                "embedding_model_version",
                "contract_version",
            ]
        );
        assert_eq!(
            names(&embedding_schema()),
            vec![
                "chunk_id",
                "embedding",
                "model",
                "model_version",
                "usage",
                "usage_present",
                "contract_version",
            ]
        );
        assert_eq!(
            names(&filemeta_schema()),
            vec![
                "kind",
                "corpus",
                "rel_path",
                "size_bytes",
                "mtime_unix",
                "sha256_raw",
                "content_id",
                "text_norm",
                "text_norm_chars",
                "source_created",
                "source_published",
                "source_share_url",
                "contract_version",
            ]
        );
    }

    #[test]
    fn schemas_match_ignores_metadata_but_not_fields() {
        let a = chunk_schema();
        let b = Schema::new(a.fields().clone());
        assert!(schemas_match(&a, &b), "metadata must not matter");
        assert!(!schemas_match(&a, &embedding_schema()));
        // A nullability flip is a mismatch.
        let mut fields: Vec<Field> = a.fields().iter().map(|f| (**f).clone()).collect();
        fields[0] = Field::new("kind", DataType::Utf8, true);
        let c = Schema::new(fields);
        assert!(!schemas_match(&a, &c));
    }
}

/// Contract cross-checks: the Arrow schemas mirror the etl-schema
/// YAML contracts field-for-field. These tests parse the shipped
/// contract YAML files directly (dev-dependencies on etl-schema for
/// the parse + serde_yaml for the shape) and assert every contract
/// field has a matching Arrow field with the expected type mapping
/// and nullability — so a contract change (D2 owns etl-schema this
/// round) fails loudly here instead of silently drifting the
/// interchange.
#[cfg(test)]
mod contract_cross_checks {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct YamlContract {
        name: String,
        schema: YamlSchema,
    }

    #[derive(Deserialize, Default)]
    struct YamlSchema {
        #[serde(default)]
        required: Vec<YamlField>,
        #[serde(default)]
        optional: Vec<YamlField>,
    }

    #[derive(Deserialize)]
    struct YamlField {
        name: String,
        #[serde(rename = "logicalType")]
        logical_type: YamlLogicalType,
        #[serde(default)]
        nullable: bool,
    }

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum YamlLogicalType {
        One(String),
        Many(Vec<String>),
    }

    impl YamlLogicalType {
        fn types(&self) -> Vec<&str> {
            match self {
                YamlLogicalType::One(t) => vec![t.as_str()],
                YamlLogicalType::Many(ts) => ts.iter().map(String::as_str).collect(),
            }
        }
    }

    fn expected_arrow_type(contract: &str, field: &str, types: &[&str]) -> DataType {
        match (contract, field, types) {
            // The embedding vector's union type rides as the struct list.
            ("embedding", "embedding", _) => embedding_vector_type(),
            // The chunk post-embed vector is number-only.
            ("chunk", "embedding", _) => DataType::List(Arc::new(Field::new(
                "item",
                DataType::Float64,
                true,
            ))),
            // The usage object rides as its canonical JSON string.
            ("embedding", "usage", _) => DataType::Utf8,
            (_, _, ["string"]) => DataType::Utf8,
            (_, _, ["integer"]) => DataType::Int64,
            (_, _, ["number"]) => DataType::Float64,
            (_, _, ["boolean"]) => DataType::Boolean,
            (_, _, ["object"]) => DataType::Utf8,
            (_, _, other) => panic!(
                "contract '{contract}' field '{field}': no pinned Arrow mapping for logicalType {other:?}"
            ),
        }
    }

    fn check_yaml_against_schema(yaml: &str, schema: &Schema) {
        // The contract must also parse through etl-schema itself
        // (structural validity: semver, no duplicate fields).
        let contract = etl_schema::Contract::from_yaml(yaml).expect("contract parses");
        let parsed: YamlContract = serde_yaml::from_str(yaml).expect("yaml parses");
        assert_eq!(contract.name, parsed.name);
        let arrow_fields: std::collections::HashMap<&str, &Field> = schema
            .fields()
            .iter()
            .map(|f| (f.name().as_str(), f.as_ref()))
            .collect();
        let check = |spec: &YamlField, required: bool| {
            let f = arrow_fields.get(spec.name.as_str()).unwrap_or_else(|| {
                panic!(
                    "contract '{}' field '{}' has no Arrow field",
                    parsed.name, spec.name
                )
            });
            // Nullability: required+non-nullable -> non-nullable
            // Arrow field; everything else -> nullable.
            let expect_nullable = !(required && !spec.nullable);
            assert_eq!(
                f.is_nullable(),
                expect_nullable,
                "contract '{}' field '{}': Arrow nullability",
                parsed.name,
                spec.name
            );
            assert_eq!(
                f.data_type(),
                &expected_arrow_type(
                    parsed.name.as_str(),
                    spec.name.as_str(),
                    &spec.logical_type.types()
                ),
                "contract '{}' field '{}': Arrow type",
                parsed.name,
                spec.name
            );
        };
        for spec in &parsed.schema.required {
            check(spec, true);
        }
        for spec in &parsed.schema.optional {
            check(spec, false);
        }
        // Every Arrow field is either a contract field, the reserved
        // version field, or (embedding only) the usage presence bit.
        for f in schema.fields() {
            let name = f.name().as_str();
            let known = parsed
                .schema
                .required
                .iter()
                .chain(parsed.schema.optional.iter())
                .any(|s| s.name == name)
                || name == CONTRACT_VERSION_FIELD
                || name == USAGE_PRESENT_FIELD;
            assert!(
                known,
                "Arrow field '{name}' is not in contract '{}'",
                parsed.name
            );
        }
    }

    #[test]
    fn chunk_schema_mirrors_chunk_contract() {
        check_yaml_against_schema(
            include_str!("../../etl-schema/contracts/chunk-v1.yaml"),
            &chunk_schema(),
        );
    }

    #[test]
    fn embedding_schema_mirrors_embedding_contract() {
        check_yaml_against_schema(
            include_str!("../../etl-schema/contracts/embedding-v1.yaml"),
            &embedding_schema(),
        );
    }
}
