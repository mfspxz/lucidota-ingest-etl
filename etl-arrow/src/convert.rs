//! Lossless `serde_json::Value` <-> `RecordBatch` conversion.
//!
//! Two directions, two failure modes (deliberate asymmetry):
//!
//! - [`values_to_batch`] is **strict**: any bad record fails the
//!   whole batch. Writers control their input; a corrupt batch must
//!   never be written.
//! - [`batch_to_values`] is **lenient per row**: each row converts
//!   independently, and a bad row is an `Err` in its slot. Readers
//!   must match the JSONL leg's per-row rejection semantics (one bad
//!   row is a `bad_dims`/reject, never a dead file). Only a schema
//!   mismatch fails the whole batch.
//!
//! Both directions enforce the C4 depth floor on the JSON side (see
//! the crate docs). The nullability mapping (null on an optional
//! field = absent; null on a required+nullable field = explicit
//! null) is documented in the crate docs and pinned by the tests
//! below.

use crate::schema::{
    chunk_schema, embedding_element_fields, embedding_schema, filemeta_schema,
    schemas_match, CONTRACT_VERSION_FIELD, USAGE_PRESENT_FIELD,
};
use crate::EtlArrowError;
use arrow::array::{
    Array, BooleanArray, BooleanBuilder, Float64Array, Float64Builder, Int64Array,
    Int64Builder, ListArray, ListBuilder, StringArray, StringBuilder, StructArray,
    StructBuilder,
};
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use organelle_contracts::limits::{check_value_depth, parse_json_bounded};
use serde_json::{Map, Value};
use std::sync::Arc;

/// Which record shape a conversion handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaKind {
    Chunk,
    Embedding,
    Filemeta,
}

impl SchemaKind {
    /// The Arrow schema for this shape.
    pub fn schema(&self) -> Schema {
        match self {
            SchemaKind::Chunk => chunk_schema(),
            SchemaKind::Embedding => embedding_schema(),
            SchemaKind::Filemeta => filemeta_schema(),
        }
    }

    /// The contract/shape name, for errors and receipts.
    pub fn name(&self) -> &'static str {
        match self {
            SchemaKind::Chunk => "chunk",
            SchemaKind::Embedding => "embedding",
            SchemaKind::Filemeta => "filemeta",
        }
    }
}

fn conv_err(row: usize, field: &str, reason: impl Into<String>) -> EtlArrowError {
    EtlArrowError::Conversion {
        row,
        field: field.to_string(),
        reason: reason.into(),
    }
}

/// The loader's prescan nonfinite vocabulary (load.rs
/// `prescan_nonfinite`): the only strings a foreign nonfinite float
/// may become on the Arrow -> Value direction.
fn nonfinite_sentinel(f: f64) -> &'static str {
    if f.is_nan() {
        "__NAN__"
    } else if f == f64::INFINITY {
        "__POS_INF__"
    } else {
        "__NEG_INF__"
    }
}

// ---------------------------------------------------------------------------
// Value -> Batch (strict)
// ---------------------------------------------------------------------------

/// A record being converted: its object map, its row index, and the
/// known-field set (schema fields minus internal columns) for the
/// freeze check.
struct RecordView<'a> {
    obj: &'a Map<String, Value>,
    row: usize,
}

impl<'a> RecordView<'a> {
    fn new(value: &'a Value, row: usize, known: &'a [&'a str]) -> Result<Self, EtlArrowError> {
        // C4 depth floor, before any conversion work.
        check_value_depth(value).map_err(|e| {
            conv_err(row, "(record)", format!("JSON depth limit: {e}"))
        })?;
        let obj = value.as_object().ok_or_else(|| {
            conv_err(row, "(record)", "record is not a JSON object")
        })?;
        for key in obj.keys() {
            if !known.contains(&key.as_str()) {
                return Err(conv_err(
                    row,
                    key,
                    "unknown field (contract is frozen)",
                ));
            }
        }
        Ok(RecordView { obj, row })
    }

    fn req_str(&self, field: &str) -> Result<&'a str, EtlArrowError> {
        match self.obj.get(field) {
            Some(Value::String(s)) => Ok(s),
            Some(v) => Err(conv_err(
                self.row,
                field,
                format!("expected string, found {}", json_type_name(v)),
            )),
            None => Err(conv_err(self.row, field, "missing required field")),
        }
    }

    /// Optional non-nullable string: absent -> None, null -> error.
    fn opt_str(&self, field: &str) -> Result<Option<&'a str>, EtlArrowError> {
        match self.obj.get(field) {
            None => Ok(None),
            Some(Value::String(s)) => Ok(Some(s)),
            Some(v) => Err(conv_err(
                self.row,
                field,
                format!("expected string, found {}", json_type_name(v)),
            )),
        }
    }

    /// Required nullable string: missing -> error, null -> None.
    fn req_nullable_str(&self, field: &str) -> Result<Option<&'a str>, EtlArrowError> {
        match self.obj.get(field) {
            None => Err(conv_err(self.row, field, "missing required field")),
            Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(s)),
            Some(v) => Err(conv_err(
                self.row,
                field,
                format!("expected string or null, found {}", json_type_name(v)),
            )),
        }
    }

    fn req_i64(&self, field: &str) -> Result<i64, EtlArrowError> {
        match self.obj.get(field) {
            Some(Value::Number(n)) => {
                if let Some(i) = n.as_i64() {
                    Ok(i)
                } else if let Some(u) = n.as_u64() {
                    i64::try_from(u).map_err(|_| {
                        conv_err(self.row, field, format!("integer {u} overflows i64"))
                    })
                } else {
                    Err(conv_err(
                        self.row,
                        field,
                        format!("expected integer, found float {n}"),
                    ))
                }
            }
            Some(v) => Err(conv_err(
                self.row,
                field,
                format!("expected integer, found {}", json_type_name(v)),
            )),
            None => Err(conv_err(self.row, field, "missing required field")),
        }
    }

    /// Optional non-nullable integer: absent -> None, null -> error.
    fn opt_i64(&self, field: &str) -> Result<Option<i64>, EtlArrowError> {
        match self.obj.get(field) {
            None => Ok(None),
            Some(_) => Ok(Some(self.req_i64(field)?)),
        }
    }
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

fn json_number_as_f64(v: &Value, row: usize, field: &str) -> Result<f64, EtlArrowError> {
    match v {
        Value::Number(n) => n.as_f64().ok_or_else(|| {
            conv_err(row, field, format!("number {n} is not representable as f64"))
        }),
        other => Err(conv_err(
            row,
            field,
            format!("expected number, found {}", json_type_name(other)),
        )),
    }
}

const CHUNK_KNOWN: &[&str] = &[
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
    CONTRACT_VERSION_FIELD,
];

const EMBEDDING_KNOWN: &[&str] = &[
    "chunk_id",
    "embedding",
    "model",
    "model_version",
    "usage",
    CONTRACT_VERSION_FIELD,
];

const FILEMETA_KNOWN: &[&str] = &[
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
    CONTRACT_VERSION_FIELD,
];

/// Convert JSON records to one `RecordBatch` of `kind`. Strict: any
/// bad record fails the whole batch (see the module docs). An empty
/// input yields an empty (0-row) batch with the schema.
pub fn values_to_batch(
    kind: SchemaKind,
    values: &[Value],
) -> Result<RecordBatch, EtlArrowError> {
    match kind {
        SchemaKind::Chunk => values_to_chunk_batch(values),
        SchemaKind::Embedding => values_to_embedding_batch(values),
        SchemaKind::Filemeta => values_to_filemeta_batch(values),
    }
}

fn finish_batch(schema: Schema, columns: Vec<Arc<dyn Array>>) -> Result<RecordBatch, EtlArrowError> {
    Ok(RecordBatch::try_new(Arc::new(schema), columns)?)
}

fn values_to_chunk_batch(values: &[Value]) -> Result<RecordBatch, EtlArrowError> {
    let mut kind = StringBuilder::new();
    let mut corpus = StringBuilder::new();
    let mut rel_path = StringBuilder::new();
    let mut content_id = StringBuilder::new();
    let mut chunk_id = StringBuilder::new();
    let mut chunk_idx = Int64Builder::new();
    let mut body_start = Int64Builder::new();
    let mut body_end = Int64Builder::new();
    let mut overlap_chars = Int64Builder::new();
    let mut text = StringBuilder::new();
    let mut mtime_unix = Int64Builder::new();
    let mut source_created = StringBuilder::new();
    let mut source_published = StringBuilder::new();
    let mut embedding = ListBuilder::new(Float64Builder::new());
    let mut embedding_dim = Int64Builder::new();
    let mut embedding_model = StringBuilder::new();
    let mut embedding_model_version = StringBuilder::new();
    let mut contract_version = StringBuilder::new();

    for (row, value) in values.iter().enumerate() {
        let r = RecordView::new(value, row, CHUNK_KNOWN)?;
        kind.append_value(r.req_str("kind")?);
        corpus.append_value(r.req_str("corpus")?);
        rel_path.append_value(r.req_str("rel_path")?);
        content_id.append_value(r.req_str("content_id")?);
        chunk_id.append_value(r.req_str("chunk_id")?);
        chunk_idx.append_value(r.req_i64("chunk_idx")?);
        body_start.append_value(r.req_i64("body_start")?);
        body_end.append_value(r.req_i64("body_end")?);
        overlap_chars.append_value(r.req_i64("overlap_chars")?);
        text.append_value(r.req_str("text")?);
        mtime_unix.append_value(r.req_i64("mtime_unix")?);
        match r.req_nullable_str("source_created")? {
            Some(s) => source_created.append_value(s),
            None => source_created.append_null(),
        }
        match r.req_nullable_str("source_published")? {
            Some(s) => source_published.append_value(s),
            None => source_published.append_null(),
        }
        // Optional post-embed vector: number-only items (chunk
        // contract). Absent -> null list; null -> error.
        match r.obj.get("embedding") {
            None => embedding.append_null(),
            Some(Value::Array(elems)) => {
                for (i, e) in elems.iter().enumerate() {
                    let f = json_number_as_f64(e, row, &format!("embedding[{i}]"))?;
                    embedding.values().append_value(f);
                }
                embedding.append(true);
            }
            Some(v) => {
                return Err(conv_err(
                    row,
                    "embedding",
                    format!("expected array, found {}", json_type_name(v)),
                ));
            }
        }
        match r.opt_i64("embedding_dim")? {
            Some(n) => embedding_dim.append_value(n),
            None => embedding_dim.append_null(),
        }
        match r.opt_str("embedding_model")? {
            Some(s) => embedding_model.append_value(s),
            None => embedding_model.append_null(),
        }
        match r.opt_str("embedding_model_version")? {
            Some(s) => embedding_model_version.append_value(s),
            None => embedding_model_version.append_null(),
        }
        match r.opt_str(CONTRACT_VERSION_FIELD)? {
            Some(s) => contract_version.append_value(s),
            None => contract_version.append_null(),
        }
    }

    finish_batch(
        chunk_schema(),
        vec![
            Arc::new(kind.finish()),
            Arc::new(corpus.finish()),
            Arc::new(rel_path.finish()),
            Arc::new(content_id.finish()),
            Arc::new(chunk_id.finish()),
            Arc::new(chunk_idx.finish()),
            Arc::new(body_start.finish()),
            Arc::new(body_end.finish()),
            Arc::new(overlap_chars.finish()),
            Arc::new(text.finish()),
            Arc::new(mtime_unix.finish()),
            Arc::new(source_created.finish()),
            Arc::new(source_published.finish()),
            Arc::new(embedding.finish()),
            Arc::new(embedding_dim.finish()),
            Arc::new(embedding_model.finish()),
            Arc::new(embedding_model_version.finish()),
            Arc::new(contract_version.finish()),
        ],
    )
}

fn values_to_embedding_batch(values: &[Value]) -> Result<RecordBatch, EtlArrowError> {
    let mut chunk_id = StringBuilder::new();
    let mut embedding = ListBuilder::new(StructBuilder::new(
        embedding_element_fields(),
        vec![
            Box::new(Float64Builder::new()),
            Box::new(StringBuilder::new()),
        ],
    ));
    let mut model = StringBuilder::new();
    let mut model_version = StringBuilder::new();
    let mut usage = StringBuilder::new();
    let mut usage_present = BooleanBuilder::new();
    let mut contract_version = StringBuilder::new();

    for (row, value) in values.iter().enumerate() {
        let r = RecordView::new(value, row, EMBEDDING_KNOWN)?;
        chunk_id.append_value(r.req_str("chunk_id")?);
        // Required vector: numbers and/or strings (prescan sentinels).
        match r.obj.get("embedding") {
            Some(Value::Array(elems)) => {
                for (i, e) in elems.iter().enumerate() {
                    let field = format!("embedding[{i}]");
                    let structs = embedding.values();
                    // One field builder at a time: `field_builder`
                    // borrows the struct builder mutably, so the two
                    // borrows cannot overlap.
                    match e {
                        Value::Number(_) => {
                            let f = json_number_as_f64(e, row, &field)?;
                            structs
                                .field_builder::<Float64Builder>(0)
                                .ok_or_else(|| {
                                    conv_err(row, &field, "internal: missing num builder")
                                })?
                                .append_value(f);
                            structs
                                .field_builder::<StringBuilder>(1)
                                .ok_or_else(|| {
                                    conv_err(row, &field, "internal: missing text builder")
                                })?
                                .append_null();
                        }
                        Value::String(s) => {
                            structs
                                .field_builder::<Float64Builder>(0)
                                .ok_or_else(|| {
                                    conv_err(row, &field, "internal: missing num builder")
                                })?
                                .append_null();
                            structs
                                .field_builder::<StringBuilder>(1)
                                .ok_or_else(|| {
                                    conv_err(row, &field, "internal: missing text builder")
                                })?
                                .append_value(s);
                        }
                        other => {
                            return Err(conv_err(
                                row,
                                &field,
                                format!(
                                    "expected number or string, found {}",
                                    json_type_name(other)
                                ),
                            ));
                        }
                    }
                    structs.append(true);
                }
                embedding.append(true);
            }
            Some(v) => {
                return Err(conv_err(
                    row,
                    "embedding",
                    format!("expected array, found {}", json_type_name(v)),
                ));
            }
            None => {
                return Err(conv_err(row, "embedding", "missing required field"));
            }
        }
        match r.opt_str("model")? {
            Some(s) => model.append_value(s),
            None => model.append_null(),
        }
        match r.opt_str("model_version")? {
            Some(s) => model_version.append_value(s),
            None => model_version.append_null(),
        }
        // Optional+nullable `usage`: the presence bit distinguishes
        // absent from null. Objects ride as canonical JSON strings.
        match r.obj.get("usage") {
            None => {
                usage.append_null();
                usage_present.append_value(false);
            }
            Some(Value::Null) => {
                usage.append_null();
                usage_present.append_value(true);
            }
            Some(v @ Value::Object(_)) => {
                let text = serde_json::to_string(v)
                    .map_err(|e| conv_err(row, "usage", format!("cannot serialize usage: {e}")))?;
                usage.append_value(text);
                usage_present.append_value(true);
            }
            Some(v) => {
                return Err(conv_err(
                    row,
                    "usage",
                    format!("expected object or null, found {}", json_type_name(v)),
                ));
            }
        }
        match r.opt_str(CONTRACT_VERSION_FIELD)? {
            Some(s) => contract_version.append_value(s),
            None => contract_version.append_null(),
        }
    }

    finish_batch(
        embedding_schema(),
        vec![
            Arc::new(chunk_id.finish()),
            Arc::new(embedding.finish()),
            Arc::new(model.finish()),
            Arc::new(model_version.finish()),
            Arc::new(usage.finish()),
            Arc::new(usage_present.finish()),
            Arc::new(contract_version.finish()),
        ],
    )
}

fn values_to_filemeta_batch(values: &[Value]) -> Result<RecordBatch, EtlArrowError> {
    let mut kind = StringBuilder::new();
    let mut corpus = StringBuilder::new();
    let mut rel_path = StringBuilder::new();
    let mut size_bytes = Int64Builder::new();
    let mut mtime_unix = Int64Builder::new();
    let mut sha256_raw = StringBuilder::new();
    let mut content_id = StringBuilder::new();
    let mut text_norm = StringBuilder::new();
    let mut text_norm_chars = Int64Builder::new();
    let mut source_created = StringBuilder::new();
    let mut source_published = StringBuilder::new();
    let mut source_share_url = StringBuilder::new();
    let mut contract_version = StringBuilder::new();

    for (row, value) in values.iter().enumerate() {
        let r = RecordView::new(value, row, FILEMETA_KNOWN)?;
        kind.append_value(r.req_str("kind")?);
        corpus.append_value(r.req_str("corpus")?);
        rel_path.append_value(r.req_str("rel_path")?);
        size_bytes.append_value(r.req_i64("size_bytes")?);
        mtime_unix.append_value(r.req_i64("mtime_unix")?);
        sha256_raw.append_value(r.req_str("sha256_raw")?);
        content_id.append_value(r.req_str("content_id")?);
        text_norm.append_value(r.req_str("text_norm")?);
        text_norm_chars.append_value(r.req_i64("text_norm_chars")?);
        match r.req_nullable_str("source_created")? {
            Some(s) => source_created.append_value(s),
            None => source_created.append_null(),
        }
        match r.req_nullable_str("source_published")? {
            Some(s) => source_published.append_value(s),
            None => source_published.append_null(),
        }
        match r.req_nullable_str("source_share_url")? {
            Some(s) => source_share_url.append_value(s),
            None => source_share_url.append_null(),
        }
        match r.opt_str(CONTRACT_VERSION_FIELD)? {
            Some(s) => contract_version.append_value(s),
            None => contract_version.append_null(),
        }
    }

    finish_batch(
        filemeta_schema(),
        vec![
            Arc::new(kind.finish()),
            Arc::new(corpus.finish()),
            Arc::new(rel_path.finish()),
            Arc::new(size_bytes.finish()),
            Arc::new(mtime_unix.finish()),
            Arc::new(sha256_raw.finish()),
            Arc::new(content_id.finish()),
            Arc::new(text_norm.finish()),
            Arc::new(text_norm_chars.finish()),
            Arc::new(source_created.finish()),
            Arc::new(source_published.finish()),
            Arc::new(source_share_url.finish()),
            Arc::new(contract_version.finish()),
        ],
    )
}

// ---------------------------------------------------------------------------
// Batch -> Values (lenient per row)
// ---------------------------------------------------------------------------

/// Downcast one column, or fail the whole batch as a schema mismatch
/// (unreachable after the `schemas_match` check — defensive).
fn col<'b, T: Array + 'static>(
    batch: &'b RecordBatch,
    idx: usize,
    kind: SchemaKind,
    field: &str,
) -> Result<&'b T, EtlArrowError> {
    batch
        .column(idx)
        .as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| EtlArrowError::SchemaMismatch {
            expected: kind.name().to_string(),
            found: format!("column {idx} ('{field}') is not the expected array type"),
        })
}

fn read_req_str<'a>(
    arr: &'a StringArray,
    row: usize,
    field: &str,
) -> Result<&'a str, EtlArrowError> {
    if arr.is_null(row) {
        return Err(conv_err(row, field, "null in a required field"));
    }
    Ok(arr.value(row))
}

fn read_req_i64(arr: &Int64Array, row: usize, field: &str) -> Result<i64, EtlArrowError> {
    if arr.is_null(row) {
        return Err(conv_err(row, field, "null in a required field"));
    }
    Ok(arr.value(row))
}

/// Convert one batch to its JSON records. Lenient per row: the outer
/// `Err` is a whole-batch schema mismatch; each row's own failure is
/// an `Err` in its slot (the caller's Vec position is the row index).
pub fn batch_to_values(
    kind: SchemaKind,
    batch: &RecordBatch,
) -> Result<Vec<Result<Value, EtlArrowError>>, EtlArrowError> {
    let expected = kind.schema();
    if !schemas_match(batch.schema().as_ref(), &expected) {
        return Err(EtlArrowError::SchemaMismatch {
            expected: kind.name().to_string(),
            found: crate::schema::describe_schema(batch.schema().as_ref()),
        });
    }
    match kind {
        SchemaKind::Chunk => batch_to_chunk_values(batch),
        SchemaKind::Embedding => batch_to_embedding_values(batch),
        SchemaKind::Filemeta => batch_to_filemeta_values(batch),
    }
}

/// The JSON keys one row of a batch would carry, computed from null
/// bitmaps alone — no values are materialized. The preflight sampler
/// ([`crate::ipc::sample_ipc_row_keys`]) only ever asks "did any
/// sampled row carry a `model` key", so keys are all it needs. Keys
/// are returned sorted, matching the JSONL sampler's `keys_of`
/// (serde_json maps sort keys). A row index past the end is a
/// conversion error; a null in a required field is a conversion
/// error (the row would fail conversion the same way).
pub fn batch_row_keys(
    kind: SchemaKind,
    batch: &RecordBatch,
    row: usize,
) -> Result<Vec<String>, EtlArrowError> {
    let expected = kind.schema();
    if !schemas_match(batch.schema().as_ref(), &expected) {
        return Err(EtlArrowError::SchemaMismatch {
            expected: kind.name().to_string(),
            found: crate::schema::describe_schema(batch.schema().as_ref()),
        });
    }
    if row >= batch.num_rows() {
        return Err(conv_err(row, "(record)", "row index out of range"));
    }
    let mut keys: Vec<String> = Vec::new();
    // Required non-nullable fields are always present (a null in
    // one is an error, mirroring conversion); required NULLABLE
    // fields are always present too, but a null is a valid value
    // (explicit JSON null), never an error; optional fields are
    // present iff non-null. The internal `usage_present` column is
    // never a key. (Plain loops, not closures: two closures would
    // fight over the mutable borrow of `keys`.)
    match kind {
        SchemaKind::Chunk => {
            for (idx, name) in [
                (0, "kind"),
                (1, "corpus"),
                (2, "rel_path"),
                (3, "content_id"),
                (4, "chunk_id"),
                (5, "chunk_idx"),
                (6, "body_start"),
                (7, "body_end"),
                (8, "overlap_chars"),
                (9, "text"),
                (10, "mtime_unix"),
            ] {
                if batch.column(idx).is_null(row) {
                    return Err(conv_err(row, name, "null in a required field"));
                }
                keys.push(name.to_string());
            }
            // Required+nullable: the key is present whether the
            // value is a string or an explicit null.
            keys.push("source_created".to_string());
            keys.push("source_published".to_string());
            for (idx, name) in [
                (13, "embedding"),
                (14, "embedding_dim"),
                (15, "embedding_model"),
                (16, "embedding_model_version"),
                (17, CONTRACT_VERSION_FIELD),
            ] {
                if !batch.column(idx).is_null(row) {
                    keys.push(name.to_string());
                }
            }
        }
        SchemaKind::Embedding => {
            for (idx, name) in [(0, "chunk_id"), (1, "embedding")] {
                if batch.column(idx).is_null(row) {
                    return Err(conv_err(row, name, "null in a required field"));
                }
                keys.push(name.to_string());
            }
            for (idx, name) in [(2, "model"), (3, "model_version")] {
                if !batch.column(idx).is_null(row) {
                    keys.push(name.to_string());
                }
            }
            let present: &BooleanArray = col(batch, 5, kind, USAGE_PRESENT_FIELD)?;
            if present.is_null(row) {
                return Err(conv_err(row, USAGE_PRESENT_FIELD, "null in a required field"));
            }
            if present.value(row) {
                keys.push("usage".to_string());
            }
            if !batch.column(6).is_null(row) {
                keys.push(CONTRACT_VERSION_FIELD.to_string());
            }
        }
        SchemaKind::Filemeta => {
            for (idx, name) in [
                (0, "kind"),
                (1, "corpus"),
                (2, "rel_path"),
                (3, "size_bytes"),
                (4, "mtime_unix"),
                (5, "sha256_raw"),
                (6, "content_id"),
                (7, "text_norm"),
                (8, "text_norm_chars"),
            ] {
                if batch.column(idx).is_null(row) {
                    return Err(conv_err(row, name, "null in a required field"));
                }
                keys.push(name.to_string());
            }
            // Required+nullable: always present, null or not.
            keys.push("source_created".to_string());
            keys.push("source_published".to_string());
            keys.push("source_share_url".to_string());
            if !batch.column(12).is_null(row) {
                keys.push(CONTRACT_VERSION_FIELD.to_string());
            }
        }
    }
    keys.sort();
    Ok(keys)
}

fn batch_to_chunk_values(
    batch: &RecordBatch,
) -> Result<Vec<Result<Value, EtlArrowError>>, EtlArrowError> {
    let kind = SchemaKind::Chunk;
    let c_kind: &StringArray = col(batch, 0, kind, "kind")?;
    let c_corpus: &StringArray = col(batch, 1, kind, "corpus")?;
    let c_rel_path: &StringArray = col(batch, 2, kind, "rel_path")?;
    let c_content_id: &StringArray = col(batch, 3, kind, "content_id")?;
    let c_chunk_id: &StringArray = col(batch, 4, kind, "chunk_id")?;
    let c_chunk_idx: &Int64Array = col(batch, 5, kind, "chunk_idx")?;
    let c_body_start: &Int64Array = col(batch, 6, kind, "body_start")?;
    let c_body_end: &Int64Array = col(batch, 7, kind, "body_end")?;
    let c_overlap_chars: &Int64Array = col(batch, 8, kind, "overlap_chars")?;
    let c_text: &StringArray = col(batch, 9, kind, "text")?;
    let c_mtime_unix: &Int64Array = col(batch, 10, kind, "mtime_unix")?;
    let c_source_created: &StringArray = col(batch, 11, kind, "source_created")?;
    let c_source_published: &StringArray = col(batch, 12, kind, "source_published")?;
    let c_embedding: &ListArray = col(batch, 13, kind, "embedding")?;
    let c_embedding_dim: &Int64Array = col(batch, 14, kind, "embedding_dim")?;
    let c_embedding_model: &StringArray = col(batch, 15, kind, "embedding_model")?;
    let c_embedding_model_version: &StringArray =
        col(batch, 16, kind, "embedding_model_version")?;
    let c_contract_version: &StringArray = col(batch, 17, kind, CONTRACT_VERSION_FIELD)?;
    let emb_values = c_embedding
        .values()
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| EtlArrowError::SchemaMismatch {
            expected: "chunk".to_string(),
            found: "embedding list values are not Float64".to_string(),
        })?;

    let mut out = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let one = (|| -> Result<Value, EtlArrowError> {
            let mut m = Map::new();
            m.insert("kind".into(), Value::String(read_req_str(c_kind, row, "kind")?.into()));
            m.insert("corpus".into(), Value::String(read_req_str(c_corpus, row, "corpus")?.into()));
            m.insert("rel_path".into(), Value::String(read_req_str(c_rel_path, row, "rel_path")?.into()));
            m.insert("content_id".into(), Value::String(read_req_str(c_content_id, row, "content_id")?.into()));
            m.insert("chunk_id".into(), Value::String(read_req_str(c_chunk_id, row, "chunk_id")?.into()));
            m.insert("chunk_idx".into(), Value::from(read_req_i64(c_chunk_idx, row, "chunk_idx")?));
            m.insert("body_start".into(), Value::from(read_req_i64(c_body_start, row, "body_start")?));
            m.insert("body_end".into(), Value::from(read_req_i64(c_body_end, row, "body_end")?));
            m.insert("overlap_chars".into(), Value::from(read_req_i64(c_overlap_chars, row, "overlap_chars")?));
            m.insert("text".into(), Value::String(read_req_str(c_text, row, "text")?.into()));
            m.insert("mtime_unix".into(), Value::from(read_req_i64(c_mtime_unix, row, "mtime_unix")?));
            // Required+nullable: null stays an explicit null.
            m.insert(
                "source_created".into(),
                if c_source_created.is_null(row) {
                    Value::Null
                } else {
                    Value::String(c_source_created.value(row).into())
                },
            );
            m.insert(
                "source_published".into(),
                if c_source_published.is_null(row) {
                    Value::Null
                } else {
                    Value::String(c_source_published.value(row).into())
                },
            );
            // Optional: null means absent.
            if !c_embedding.is_null(row) {
                let start = c_embedding.value_offsets()[row] as usize;
                let len = c_embedding.value_length(row) as usize;
                let mut elems = Vec::with_capacity(len);
                for j in start..start + len {
                    if emb_values.is_null(j) {
                        return Err(conv_err(row, &format!("embedding[{j}]"), "null element in embedding vector"));
                    }
                    let f = emb_values.value(j);
                    let n = serde_json::Number::from_f64(f).ok_or_else(|| {
                        conv_err(row, &format!("embedding[{j}]"), "nonfinite float has no JSON spelling in a chunk embedding")
                    })?;
                    elems.push(Value::Number(n));
                }
                m.insert("embedding".into(), Value::Array(elems));
            }
            if !c_embedding_dim.is_null(row) {
                m.insert("embedding_dim".into(), Value::from(c_embedding_dim.value(row)));
            }
            if !c_embedding_model.is_null(row) {
                m.insert("embedding_model".into(), Value::String(c_embedding_model.value(row).into()));
            }
            if !c_embedding_model_version.is_null(row) {
                m.insert("embedding_model_version".into(), Value::String(c_embedding_model_version.value(row).into()));
            }
            if !c_contract_version.is_null(row) {
                m.insert(CONTRACT_VERSION_FIELD.into(), Value::String(c_contract_version.value(row).into()));
            }
            Ok(Value::Object(m))
        })();
        out.push(one);
    }
    Ok(out)
}

fn batch_to_embedding_values(
    batch: &RecordBatch,
) -> Result<Vec<Result<Value, EtlArrowError>>, EtlArrowError> {
    let kind = SchemaKind::Embedding;
    let c_chunk_id: &StringArray = col(batch, 0, kind, "chunk_id")?;
    let c_embedding: &ListArray = col(batch, 1, kind, "embedding")?;
    let c_model: &StringArray = col(batch, 2, kind, "model")?;
    let c_model_version: &StringArray = col(batch, 3, kind, "model_version")?;
    let c_usage: &StringArray = col(batch, 4, kind, "usage")?;
    let c_usage_present: &BooleanArray = col(batch, 5, kind, USAGE_PRESENT_FIELD)?;
    let c_contract_version: &StringArray = col(batch, 6, kind, CONTRACT_VERSION_FIELD)?;
    let emb_structs = c_embedding
        .values()
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| EtlArrowError::SchemaMismatch {
            expected: "embedding".to_string(),
            found: "embedding list values are not Struct".to_string(),
        })?;
    let emb_num = emb_structs
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| EtlArrowError::SchemaMismatch {
            expected: "embedding".to_string(),
            found: "embedding struct field 0 is not Float64".to_string(),
        })?;
    let emb_text = emb_structs
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| EtlArrowError::SchemaMismatch {
            expected: "embedding".to_string(),
            found: "embedding struct field 1 is not Utf8".to_string(),
        })?;

    let mut out = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let one = (|| -> Result<Value, EtlArrowError> {
            let mut m = Map::new();
            m.insert("chunk_id".into(), Value::String(read_req_str(c_chunk_id, row, "chunk_id")?.into()));
            if c_embedding.is_null(row) {
                return Err(conv_err(row, "embedding", "null in a required field"));
            }
            let start = c_embedding.value_offsets()[row] as usize;
            let len = c_embedding.value_length(row) as usize;
            let mut elems = Vec::with_capacity(len);
            for j in start..start + len {
                if emb_structs.is_null(j) {
                    return Err(conv_err(row, &format!("embedding[{j}]"), "null element in embedding vector"));
                }
                let num_null = emb_num.is_null(j);
                let text_null = emb_text.is_null(j);
                match (num_null, text_null) {
                    (false, true) => {
                        let f = emb_num.value(j);
                        if f.is_finite() {
                            let n = serde_json::Number::from_f64(f).ok_or_else(|| {
                                conv_err(row, &format!("embedding[{j}]"), "finite float is not representable as a JSON number")
                            })?;
                            elems.push(Value::Number(n));
                        } else {
                            // Foreign nonfinite float: no JSON
                            // spelling exists, so it becomes the
                            // loader's prescan sentinel — handled
                            // downstream exactly like the JSONL path.
                            elems.push(Value::String(nonfinite_sentinel(f).to_string()));
                        }
                    }
                    (true, false) => {
                        elems.push(Value::String(emb_text.value(j).to_string()));
                    }
                    (true, true) => {
                        return Err(conv_err(
                            row,
                            &format!("embedding[{j}]"),
                            "element has neither num nor text set",
                        ));
                    }
                    (false, false) => {
                        return Err(conv_err(
                            row,
                            &format!("embedding[{j}]"),
                            "element has both num and text set",
                        ));
                    }
                }
            }
            m.insert("embedding".into(), Value::Array(elems));
            if !c_model.is_null(row) {
                m.insert("model".into(), Value::String(c_model.value(row).into()));
            }
            if !c_model_version.is_null(row) {
                m.insert("model_version".into(), Value::String(c_model_version.value(row).into()));
            }
            // The presence bit decides absent vs null vs object.
            if c_usage_present.is_null(row) {
                return Err(conv_err(row, USAGE_PRESENT_FIELD, "null in a required field"));
            }
            if c_usage_present.value(row) {
                if c_usage.is_null(row) {
                    m.insert("usage".into(), Value::Null);
                } else {
                    // C4 bounded parse: a usage object is tiny; the
                    // 1 MiB / 64-depth floor rejects abuse.
                    let parsed: Value = parse_json_bounded(c_usage.value(row))?;
                    m.insert("usage".into(), parsed);
                }
            }
            if !c_contract_version.is_null(row) {
                m.insert(CONTRACT_VERSION_FIELD.into(), Value::String(c_contract_version.value(row).into()));
            }
            Ok(Value::Object(m))
        })();
        out.push(one);
    }
    Ok(out)
}

fn batch_to_filemeta_values(
    batch: &RecordBatch,
) -> Result<Vec<Result<Value, EtlArrowError>>, EtlArrowError> {
    let kind = SchemaKind::Filemeta;
    let c_kind: &StringArray = col(batch, 0, kind, "kind")?;
    let c_corpus: &StringArray = col(batch, 1, kind, "corpus")?;
    let c_rel_path: &StringArray = col(batch, 2, kind, "rel_path")?;
    let c_size_bytes: &Int64Array = col(batch, 3, kind, "size_bytes")?;
    let c_mtime_unix: &Int64Array = col(batch, 4, kind, "mtime_unix")?;
    let c_sha256_raw: &StringArray = col(batch, 5, kind, "sha256_raw")?;
    let c_content_id: &StringArray = col(batch, 6, kind, "content_id")?;
    let c_text_norm: &StringArray = col(batch, 7, kind, "text_norm")?;
    let c_text_norm_chars: &Int64Array = col(batch, 8, kind, "text_norm_chars")?;
    let c_source_created: &StringArray = col(batch, 9, kind, "source_created")?;
    let c_source_published: &StringArray = col(batch, 10, kind, "source_published")?;
    let c_source_share_url: &StringArray = col(batch, 11, kind, "source_share_url")?;
    let c_contract_version: &StringArray = col(batch, 12, kind, CONTRACT_VERSION_FIELD)?;

    let mut out = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let one = (|| -> Result<Value, EtlArrowError> {
            let mut m = Map::new();
            m.insert("kind".into(), Value::String(read_req_str(c_kind, row, "kind")?.into()));
            m.insert("corpus".into(), Value::String(read_req_str(c_corpus, row, "corpus")?.into()));
            m.insert("rel_path".into(), Value::String(read_req_str(c_rel_path, row, "rel_path")?.into()));
            m.insert("size_bytes".into(), Value::from(read_req_i64(c_size_bytes, row, "size_bytes")?));
            m.insert("mtime_unix".into(), Value::from(read_req_i64(c_mtime_unix, row, "mtime_unix")?));
            m.insert("sha256_raw".into(), Value::String(read_req_str(c_sha256_raw, row, "sha256_raw")?.into()));
            m.insert("content_id".into(), Value::String(read_req_str(c_content_id, row, "content_id")?.into()));
            m.insert("text_norm".into(), Value::String(read_req_str(c_text_norm, row, "text_norm")?.into()));
            m.insert("text_norm_chars".into(), Value::from(read_req_i64(c_text_norm_chars, row, "text_norm_chars")?));
            for (name, arr) in [
                ("source_created", c_source_created),
                ("source_published", c_source_published),
                ("source_share_url", c_source_share_url),
            ] {
                m.insert(
                    name.into(),
                    if arr.is_null(row) {
                        Value::Null
                    } else {
                        Value::String(arr.value(row).into())
                    },
                );
            }
            if !c_contract_version.is_null(row) {
                m.insert(CONTRACT_VERSION_FIELD.into(), Value::String(c_contract_version.value(row).into()));
            }
            Ok(Value::Object(m))
        })();
        out.push(one);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Byte-identical JSON round-trip assertion: the canonical
    /// serialization of the input Value equals that of the output.
    fn assert_round_trip(kind: SchemaKind, records: &[Value]) {
        let batch = values_to_batch(kind, records).expect("values_to_batch");
        assert_eq!(batch.num_rows(), records.len());
        let back = batch_to_values(kind, &batch).expect("batch_to_values");
        assert_eq!(back.len(), records.len());
        for (i, (want, got)) in records.iter().zip(back.iter()).enumerate() {
            let got = got.as_ref().unwrap_or_else(|e| panic!("row {i} failed: {e}"));
            assert_eq!(
                serde_json::to_string(want).unwrap(),
                serde_json::to_string(got).unwrap(),
                "row {i} not byte-identical"
            );
        }
    }

    fn chunk_record() -> Value {
        json!({
            "kind": "chunk", "corpus": "test", "rel_path": "a/b.md",
            "content_id": "abc", "chunk_id": "def", "chunk_idx": 0,
            "body_start": 0, "body_end": 10, "overlap_chars": 0,
            "text": "hello world", "mtime_unix": 1_700_000_000,
            "source_created": null, "source_published": "2026-01-01",
        })
    }

    fn embedding_record() -> Value {
        json!({
            "chunk_id": "c1", "embedding": [0.1, -2.5, 0.0, 1e-3],
            "model": "nvidia/nemotron-3.5-embed-1b", "model_version": "v1",
        })
    }

    fn filemeta_record() -> Value {
        json!({
            "kind": "filemeta", "corpus": "test", "rel_path": "a/b.md",
            "size_bytes": 1234, "mtime_unix": 1_700_000_000,
            "sha256_raw": "aa", "content_id": "bb", "text_norm": "full text",
            "text_norm_chars": 9,
            "source_created": "2026-01-01", "source_published": null,
            "source_share_url": null,
        })
    }

    #[test]
    fn chunk_round_trip_byte_identical() {
        let mut post = chunk_record();
        post["embedding"] = json!([0.1, 0.2, -0.5]);
        post["embedding_dim"] = json!(3);
        post["embedding_model"] = json!("m");
        post["embedding_model_version"] = json!("v");
        post["contract_version"] = json!("1.0.0");
        assert_round_trip(SchemaKind::Chunk, &[chunk_record(), post]);
    }

    #[test]
    fn embedding_round_trip_byte_identical() {
        // Plain numeric vector.
        let plain = embedding_record();
        // Prescan sentinel strings inside the vector.
        let mut sentinel = embedding_record();
        sentinel["chunk_id"] = json!("c2");
        sentinel["embedding"] = json!([0.1, "__NAN__", "__POS_INF__", "__NEG_INF__"]);
        // cf-embed usage object on the first line, null after.
        let mut usage_obj = embedding_record();
        usage_obj["chunk_id"] = json!("c3");
        usage_obj["usage"] = json!({"prompt_tokens": 5, "total_tokens": 9});
        let mut usage_null = embedding_record();
        usage_null["chunk_id"] = json!("c4");
        usage_null["usage"] = Value::Null;
        // Manifest-governed row: no per-row model at all.
        let bare = json!({"chunk_id": "c5", "embedding": [0.5]});
        // Versioned row.
        let mut versioned = embedding_record();
        versioned["chunk_id"] = json!("c6");
        versioned["contract_version"] = json!("1.0.0");
        assert_round_trip(
            SchemaKind::Embedding,
            &[plain, sentinel, usage_obj, usage_null, bare, versioned],
        );
    }

    #[test]
    fn filemeta_round_trip_byte_identical() {
        let mut versioned = filemeta_record();
        versioned["contract_version"] = json!("1.0.0");
        assert_round_trip(SchemaKind::Filemeta, &[filemeta_record(), versioned]);
    }

    #[test]
    fn empty_batch_round_trip() {
        for kind in [SchemaKind::Chunk, SchemaKind::Embedding, SchemaKind::Filemeta] {
            let batch = values_to_batch(kind, &[]).expect("empty batch");
            assert_eq!(batch.num_rows(), 0);
            let back = batch_to_values(kind, &batch).expect("empty back");
            assert!(back.is_empty());
        }
    }

    #[test]
    fn integer_spelled_embedding_component_resurfaces_as_float() {
        // Documented edge #1: `2` -> `2.0`, numerically equal.
        let rec = json!({"chunk_id": "c1", "embedding": [2, 3]});
        let batch = values_to_batch(SchemaKind::Embedding, &[rec]).unwrap();
        let back = batch_to_values(SchemaKind::Embedding, &batch).unwrap();
        let got = back[0].as_ref().unwrap();
        assert_eq!(got["embedding"][0].as_f64(), Some(2.0));
        assert_eq!(serde_json::to_string(&got["embedding"]).unwrap(), "[2.0,3.0]");
    }

    #[test]
    fn foreign_nonfinite_float_becomes_prescan_sentinel() {
        // Documented edge #2: build a batch with literal NaN/±inf in
        // the numeric slot (a foreign writer's doing — our writer
        // stores sentinels as strings) and read it back.
        let mut chunk_id = StringBuilder::new();
        let mut embedding = ListBuilder::new(StructBuilder::new(
            embedding_element_fields(),
            vec![
                Box::new(Float64Builder::new()),
                Box::new(StringBuilder::new()),
            ],
        ));
        let mut model = StringBuilder::new();
        let mut model_version = StringBuilder::new();
        let mut usage = StringBuilder::new();
        let mut usage_present = BooleanBuilder::new();
        let mut contract_version = StringBuilder::new();
        chunk_id.append_value("c1");
        for f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let structs = embedding.values();
            structs
                .field_builder::<Float64Builder>(0)
                .unwrap()
                .append_value(f);
            structs.field_builder::<StringBuilder>(1).unwrap().append_null();
            structs.append(true);
        }
        embedding.append(true);
        model.append_null();
        model_version.append_null();
        usage.append_null();
        usage_present.append_value(false);
        contract_version.append_null();
        let batch = RecordBatch::try_new(
            Arc::new(embedding_schema()),
            vec![
                Arc::new(chunk_id.finish()),
                Arc::new(embedding.finish()),
                Arc::new(model.finish()),
                Arc::new(model_version.finish()),
                Arc::new(usage.finish()),
                Arc::new(usage_present.finish()),
                Arc::new(contract_version.finish()),
            ],
        )
        .unwrap();
        let back = batch_to_values(SchemaKind::Embedding, &batch).unwrap();
        let got = back[0].as_ref().unwrap();
        assert_eq!(
            got["embedding"],
            json!(["__NAN__", "__POS_INF__", "__NEG_INF__"])
        );
    }

    #[test]
    fn strict_direction_rejects_bad_records() {
        // Unknown field (freeze mirror).
        let mut bad = chunk_record();
        bad["bogus"] = json!(1);
        assert!(matches!(
            values_to_batch(SchemaKind::Chunk, &[bad]),
            Err(EtlArrowError::Conversion { field, .. }) if field == "bogus"
        ));
        // Missing required field.
        let mut bad = chunk_record();
        bad.as_object_mut().unwrap().remove("chunk_id");
        assert!(matches!(
            values_to_batch(SchemaKind::Chunk, &[bad]),
            Err(EtlArrowError::Conversion { .. })
        ));
        // Float where the contract wants an integer.
        let mut bad = chunk_record();
        bad["chunk_idx"] = json!(1.5);
        assert!(matches!(
            values_to_batch(SchemaKind::Chunk, &[bad]),
            Err(EtlArrowError::Conversion { .. })
        ));
        // Null on a non-nullable optional field.
        let mut bad = chunk_record();
        bad["embedding_dim"] = Value::Null;
        assert!(matches!(
            values_to_batch(SchemaKind::Chunk, &[bad]),
            Err(EtlArrowError::Conversion { .. })
        ));
        // Null element in the embedding vector.
        let bad = json!({"chunk_id": "c1", "embedding": [0.1, null]});
        assert!(matches!(
            values_to_batch(SchemaKind::Embedding, &[bad]),
            Err(EtlArrowError::Conversion { .. })
        ));
        // String element in the CHUNK embedding (number-only items).
        let mut bad = chunk_record();
        bad["embedding"] = json!([0.1, "__NAN__"]);
        assert!(matches!(
            values_to_batch(SchemaKind::Chunk, &[bad]),
            Err(EtlArrowError::Conversion { .. })
        ));
        // Non-object usage.
        let bad = json!({"chunk_id": "c1", "embedding": [0.1], "usage": "nope"});
        assert!(matches!(
            values_to_batch(SchemaKind::Embedding, &[bad]),
            Err(EtlArrowError::Conversion { .. })
        ));
        // Non-object record.
        assert!(matches!(
            values_to_batch(SchemaKind::Chunk, &[json!([1, 2])]),
            Err(EtlArrowError::Conversion { .. })
        ));
    }

    #[test]
    fn over_deep_record_rejected_by_c4_floor() {
        // 65 levels: past our 64, under serde_json's 128 — pins OUR
        // limit, not theirs.
        let mut deep = json!(1);
        for _ in 0..65 {
            deep = json!([deep]);
        }
        let mut bad = chunk_record();
        bad["text"] = deep;
        let err = values_to_batch(SchemaKind::Chunk, &[bad]).unwrap_err();
        assert!(matches!(err, EtlArrowError::Conversion { .. }), "{err}");
        assert!(err.to_string().contains("depth"), "{err}");
    }

    #[test]
    fn schema_mismatch_fails_the_whole_batch() {
        let batch = values_to_batch(SchemaKind::Chunk, &[chunk_record()]).unwrap();
        let err = batch_to_values(SchemaKind::Embedding, &batch).unwrap_err();
        assert!(matches!(err, EtlArrowError::SchemaMismatch { .. }), "{err}");
    }

    #[test]
    fn row_keys_match_value_keys() {
        // Keys from null bitmaps must equal the keys of the
        // converted Value, for every shape (including the usage
        // presence bit: absent -> no key, null -> key, object -> key).
        let chunk = chunk_record();
        let batch = values_to_batch(SchemaKind::Chunk, &[chunk.clone()]).unwrap();
        let keys = batch_row_keys(SchemaKind::Chunk, &batch, 0).unwrap();
        let want: Vec<String> = {
            let mut ks: Vec<String> =
                chunk.as_object().unwrap().keys().cloned().collect();
            ks.sort();
            ks
        };
        assert_eq!(keys, want);

        let mut with_usage = embedding_record();
        with_usage["usage"] = json!({"prompt_tokens": 1});
        let mut null_usage = embedding_record();
        null_usage["usage"] = Value::Null;
        let bare = json!({"chunk_id": "c5", "embedding": [0.5]});
        let batch = values_to_batch(
            SchemaKind::Embedding,
            &[embedding_record(), with_usage, null_usage, bare],
        )
        .unwrap();
        assert_eq!(
            batch_row_keys(SchemaKind::Embedding, &batch, 0).unwrap(),
            vec!["chunk_id", "embedding", "model", "model_version"]
        );
        assert!(batch_row_keys(SchemaKind::Embedding, &batch, 1)
            .unwrap()
            .contains(&"usage".to_string()));
        assert!(batch_row_keys(SchemaKind::Embedding, &batch, 2)
            .unwrap()
            .contains(&"usage".to_string()));
        assert_eq!(
            batch_row_keys(SchemaKind::Embedding, &batch, 3).unwrap(),
            vec!["chunk_id", "embedding"]
        );
        // Out-of-range row is an error, not a panic.
        assert!(batch_row_keys(SchemaKind::Embedding, &batch, 4).is_err());
    }

    #[test]
    fn lenient_direction_isolates_a_bad_row() {
        // One row with a null chunk_id must fail per-row, not kill
        // the batch. The good row still converts. Note: arrow 60's
        // `RecordBatch::try_new` validates nullability and refuses
        // to build such a batch, so the test builds it with
        // `new_unchecked` — simulating a foreign batch (e.g. one
        // decoded from IPC by a reader that does not enforce
        // nullability). The per-row null checks are defense in depth
        // for exactly that case.
        let good = embedding_record();
        let mut bad = embedding_record();
        bad["chunk_id"] = json!("c-bad");
        let batch = values_to_batch(SchemaKind::Embedding, &[good, bad]).unwrap();
        // Rebuild with the second row's chunk_id nulled: take the
        // batch apart and rebuild the chunk_id column with a null.
        let mut chunk_ids = StringBuilder::new();
        chunk_ids.append_value("c1");
        chunk_ids.append_null();
        let rebuilt = unsafe {
            RecordBatch::new_unchecked(
                batch.schema(),
                vec![
                    Arc::new(chunk_ids.finish()),
                    batch.column(1).clone(),
                    batch.column(2).clone(),
                    batch.column(3).clone(),
                    batch.column(4).clone(),
                    batch.column(5).clone(),
                    batch.column(6).clone(),
                ],
                batch.num_rows(),
            )
        };
        let back = batch_to_values(SchemaKind::Embedding, &rebuilt).unwrap();
        assert!(back[0].is_ok());
        assert!(matches!(
            back[1],
            Err(EtlArrowError::Conversion { row: 1, .. })
        ));
    }
}
