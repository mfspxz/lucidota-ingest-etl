//! Record load / emit: JSONL values and Arrow batches in, SQL
//! transforms, records out.
//!
//! # The landing table
//!
//! [`load_values`] stores each record whole in a schema-less landing
//! table — `(seq BIGINT, record VARIANT)` — one row per record, `seq`
//! the 0-based input order. VARIANT is the whole point: untyped and
//! heterogeneous fields are never dropped and never silently coerced
//! (R3 §2: VARIANT is the messy-JSON answer). Typed extraction is a
//! SQL step the caller writes (`record->>'chunk_id'`,
//! `record->'embedding'`, ...); anything the SQL does not extract
//! stays in the VARIANT column, intact.
//!
//! The landing table is **replaced on every load** (`CREATE OR
//! REPLACE TABLE`): the core is a batch transform, not a store. A
//! second load into the same table name discards the first load's
//! rows. Callers that need append semantics own the table lifecycle
//! themselves (load into a fresh table per batch, then
//! `INSERT INTO ... SELECT`).
//!
//! # The VARIANT boundary
//!
//! `duckdb-rs` has no `Value::Variant` variant, so VARIANT crosses
//! the Rust boundary as JSON text, spelled out in SQL both ways:
//!
//! - in: `INSERT ... VALUES (?, CAST(? AS VARIANT))` with the
//!   record's canonical JSON string (`serde_json::to_string` —
//!   sorted keys, since this workspace's `serde_json` runs without
//!   `preserve_order`);
//! - out: `SELECT CAST(record AS VARCHAR)`, parsed back
//!   with `serde_json::from_str` ([`read_values`]).
//!
//! The round-trip is byte-identical: the E2 probe (2026-11-19) fed
//! VARIANT key-order permutations, `1e2`, big ints, unicode
//! escapes, scalars, and null, and `CAST(v AS VARCHAR)` returned
//! every one byte-identical. (`CAST(v AS JSON)::VARCHAR`
//! double-encodes — it is NOT the read path. There is no
//! `variant_to_json` function in DuckDB 2.0.) See the crate docs.
//!
//! # Arrow batches
//!
//! [`load_batch`] converts a [`RecordBatch`] through etl-arrow's
//! `batch_to_values` (row-wise, proven) and loads the resulting
//! values into the landing table. This is NOT zero-copy: the
//! zero-copy Arrow → DuckDB path (C Data Interface, `vtab-arrow`)
//! is deliberately left out (see the crate docs). A per-row
//! conversion failure fails the whole load — no partial loads.
//!
//! # Emitting records
//!
//! [`query_values`] runs arbitrary SQL and returns each row as a
//! JSON object keyed by column name. Only JSON-native DuckDB values
//! cross: NULL / booleans / integers / finite floats / text /
//! lists / structs / maps-with-string-keys / enums. Anything else
//! (BLOB, timestamp, interval, decimal, non-finite float, a raw
//! VARIANT column) fails with
//! [`EtlDuckError::Unrepresentable`] — no silent coercion. Project
//! such columns through a CAST in the SQL
//! (`CAST(v AS VARCHAR)`, `ts::VARCHAR`, ...).
//!
//! Table names are allow-listed to `[A-Za-z0-9_]+`
//! ([`validate_table_name`]): table names are interpolated into SQL
//! (parameters cannot name a table), so anything outside the
//! allow-list is rejected rather than quoted-and-hoped.

use crate::{DuckCore, EtlDuckError};
use arrow::record_batch::RecordBatch;
use duckdb::types::Value as DuckValue;
use etl_arrow::{batch_to_values, SchemaKind};
use serde_json::{Map, Value};

/// Validate a table name against the allow-list
/// (`[A-Za-z0-9_]+`, non-empty). Table names are interpolated into
/// SQL, so this is the injection boundary.
pub fn validate_table_name(table: &str) -> Result<(), EtlDuckError> {
    let ok = !table.is_empty() && table.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if ok {
        Ok(())
    } else {
        Err(EtlDuckError::BadTableName(table.to_string()))
    }
}

/// Load JSON records into a schema-less VARIANT landing table.
///
/// Creates (or replaces) `table` as `(seq BIGINT, record VARIANT)`
/// and inserts one row per record, `seq` the 0-based input order.
/// Every record is depth-checked against the C4 JSON depth floor
/// (64) before it reaches DuckDB. Returns the row count.
///
/// The load runs inside one transaction: a failure partway leaves
/// the table replaced-but-empty, never half-loaded (the table was
/// already replaced by the time rows insert — the caller re-runs the
/// load, it does not resume it).
pub fn load_values(core: &DuckCore, table: &str, records: &[Value]) -> Result<usize, EtlDuckError> {
    validate_table_name(table)?;
    for record in records {
        organelle_contracts::limits::check_value_depth(record)?;
    }
    let conn = core.connection();
    conn.execute_batch(&format!(
        "CREATE OR REPLACE TABLE \"{table}\" (seq BIGINT, record VARIANT)"
    ))?;
    // One transaction for the whole batch: DuckDB's per-statement
    // auto-commit would fsync per row on a file DB.
    conn.execute_batch("BEGIN TRANSACTION")?;
    let result = (|| -> Result<usize, EtlDuckError> {
        let mut stmt = conn.prepare(&format!(
            "INSERT INTO \"{table}\" VALUES (?, CAST(? AS VARIANT))"
        ))?;
        for (seq, record) in records.iter().enumerate() {
            let text = serde_json::to_string(record)?;
            stmt.execute(duckdb::params![seq as i64, text])?;
        }
        Ok(records.len())
    })();
    match result {
        Ok(n) => {
            conn.execute_batch("COMMIT")?;
            Ok(n)
        }
        Err(e) => {
            let _ = conn.execute_batch("ROLLBACK");
            Err(e)
        }
    }
}

/// Load an Arrow batch (etl-arrow schema) into a VARIANT landing
/// table: `batch_to_values` first (row-wise, proven), then
/// [`load_values`]. A per-row conversion failure fails the whole
/// load — no partial loads. Returns the row count.
pub fn load_batch(
    core: &DuckCore,
    table: &str,
    kind: SchemaKind,
    batch: &RecordBatch,
) -> Result<usize, EtlDuckError> {
    let rows = batch_to_values(kind, batch)?;
    let mut values = Vec::with_capacity(rows.len());
    for row in rows {
        values.push(row?);
    }
    load_values(core, table, &values)
}

/// Read records back out of a landing table, in `seq` order.
/// Inverse of [`load_values`]: `CAST(record AS VARCHAR)` parsed
/// back to `serde_json::Value`. Structural identity with the loaded
/// records is pinned by `tests/variant_roundtrip.rs`; number
/// spellings may normalise (see the module docs).
pub fn read_values(core: &DuckCore, table: &str) -> Result<Vec<Value>, EtlDuckError> {
    validate_table_name(table)?;
    let conn = core.connection();
    let mut stmt = conn.prepare(&format!(
        "SELECT seq, CAST(record AS VARCHAR) AS j FROM \"{table}\" ORDER BY seq"
    ))?;
    let rows = stmt.query_map([], |row| {
        let seq: i64 = row.get(0)?;
        let text: String = row.get(1)?;
        Ok((seq, text))
    })?;
    let mut out = Vec::new();
    let mut expect_seq: i64 = 0;
    for row in rows {
        let (seq, text) = row?;
        // seq is dense from 0 by construction; a gap means the table
        // was tampered with outside load_values — fail, don't guess.
        if seq != expect_seq {
            return Err(EtlDuckError::Unrepresentable(format!(
                "landing table '{table}': expected seq {expect_seq}, found {seq}"
            )));
        }
        expect_seq += 1;
        out.push(serde_json::from_str::<Value>(&text)?);
    }
    Ok(out)
}

/// Convert one DuckDB value to its JSON spelling. Only JSON-native
/// values cross; anything else is [`EtlDuckError::Unrepresentable`]
/// — no silent coercion (see the module docs).
pub fn duck_value_to_json(value: DuckValue) -> Result<Value, EtlDuckError> {
    Ok(match value {
        DuckValue::Null => Value::Null,
        DuckValue::Boolean(b) => Value::Bool(b),
        DuckValue::TinyInt(n) => Value::from(n),
        DuckValue::SmallInt(n) => Value::from(n),
        DuckValue::Int(n) => Value::from(n),
        DuckValue::BigInt(n) => Value::from(n),
        DuckValue::HugeInt(n) => {
            // i128 has no serde_json::Number spelling: fail rather
            // than truncate. Callers CAST to VARCHAR in SQL.
            return Err(EtlDuckError::Unrepresentable(format!(
                "HUGEINT {n} has no JSON number spelling (i128)"
            )));
        }
        DuckValue::UHugeInt(n) => {
            return Err(EtlDuckError::Unrepresentable(format!(
                "UHUGEINT {n} has no JSON number spelling (u128)"
            )));
        }
        DuckValue::UTinyInt(n) => Value::from(n),
        DuckValue::USmallInt(n) => Value::from(n),
        DuckValue::UInt(n) => Value::from(n),
        DuckValue::UBigInt(n) => Value::from(n),
        DuckValue::Float(f) => float_to_json(f as f64)?,
        DuckValue::Double(f) => float_to_json(f)?,
        DuckValue::Text(s) => Value::String(s),
        DuckValue::Enum(s) => Value::String(s),
        DuckValue::List(items) | DuckValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(duck_value_to_json(item)?);
            }
            Value::Array(out)
        }
        DuckValue::Struct(fields) => {
            let mut out = Map::new();
            for (key, val) in fields.iter() {
                out.insert(key.clone(), duck_value_to_json(val.clone())?);
            }
            Value::Object(out)
        }
        DuckValue::Map(entries) => {
            let mut out = Map::new();
            for (key, val) in entries.iter() {
                let key = match key {
                    DuckValue::Text(s) => s.clone(),
                    other => {
                        return Err(EtlDuckError::Unrepresentable(format!(
                            "MAP with non-string key {other:?} has no JSON object spelling"
                        )));
                    }
                };
                out.insert(key, duck_value_to_json(val.clone())?);
            }
            Value::Object(out)
        }
        // Decimal, Timestamp, Date32, Time64, Interval, Blob,
        // Geometry, Union: no JSON spelling — the caller CASTs in SQL.
        other => {
            return Err(EtlDuckError::Unrepresentable(format!(
                "DuckDB value {other:?} has no JSON spelling"
            )));
        }
    })
}

/// Finite floats only: NaN/±inf have no JSON spelling (serde_json
/// cannot hold them) and must arrive as the loader's sentinel
/// strings instead.
fn float_to_json(f: f64) -> Result<Value, EtlDuckError> {
    match serde_json::Number::from_f64(f) {
        Some(n) => Ok(Value::Number(n)),
        None => Err(EtlDuckError::Unrepresentable(format!(
            "non-finite float {f} has no JSON spelling"
        ))),
    }
}

/// Run SQL and emit each row as a JSON object keyed by column name.
/// The SQL must end in an explicit `ORDER BY` when row order matters
/// (this function does not add one — it cannot know the key).
/// Only JSON-native values cross; see [`duck_value_to_json`].
pub fn query_values(core: &DuckCore, sql: &str) -> Result<Vec<Value>, EtlDuckError> {
    let conn = core.connection();
    let mut stmt = conn.prepare(sql)?;
    // Execute FIRST: `column_names` panics on an unexecuted
    // statement (duckdb-rs reads the names from the result schema).
    let mut rows = stmt.query([])?;
    let columns = rows.as_ref().map(|s| s.column_names()).unwrap_or_default();
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        let mut obj = Map::with_capacity(columns.len());
        for (i, name) in columns.iter().enumerate() {
            let value: DuckValue = row.get(i)?;
            obj.insert(name.clone(), duck_value_to_json(value)?);
        }
        out.push(Value::Object(obj));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn table_name_allow_list() {
        assert!(validate_table_name("records").is_ok());
        assert!(validate_table_name("landing_2026_11_19").is_ok());
        assert!(validate_table_name("A1_b2").is_ok());
        assert!(validate_table_name("").is_err());
        assert!(validate_table_name("a;b").is_err());
        assert!(validate_table_name("a b").is_err());
        assert!(validate_table_name("a-b").is_err());
        assert!(validate_table_name("a\"b").is_err());
        assert!(validate_table_name("ré cords").is_err());
    }

    #[test]
    fn landing_round_trip_empty() {
        let core = DuckCore::open_in_memory().unwrap();
        assert_eq!(load_values(&core, "empty_t", &[]).unwrap(), 0);
        assert_eq!(read_values(&core, "empty_t").unwrap(), Vec::<Value>::new());
    }

    #[test]
    fn landing_replaces_on_reload() {
        let core = DuckCore::open_in_memory().unwrap();
        load_values(&core, "t", &[json!({"a": 1})]).unwrap();
        load_values(&core, "t", &[json!({"b": 2}), json!({"b": 3})]).unwrap();
        assert_eq!(
            read_values(&core, "t").unwrap(),
            vec![json!({"b": 2}), json!({"b": 3})]
        );
    }

    #[test]
    fn depth_limit_enforced_before_duckdb() {
        let core = DuckCore::open_in_memory().unwrap();
        // 65 nested arrays: over the C4 depth floor of 64.
        let mut deep = json!(1);
        for _ in 0..65 {
            deep = Value::Array(vec![deep]);
        }
        let err = load_values(&core, "deep_t", &[deep]).unwrap_err();
        assert!(matches!(err, EtlDuckError::JsonLimit(_)), "{err:?}");
    }

    #[test]
    fn query_values_smoke() {
        let core = DuckCore::open_in_memory().unwrap();
        load_values(
            &core,
            "q",
            &[json!({"kind": "a", "n": 1}), json!({"kind": "b", "n": 2})],
        )
        .unwrap();
        // Typed extraction out of VARIANT, with an explicit ORDER BY.
        let rows = query_values(
            &core,
            "SELECT record->>'kind' AS kind, (record->>'n')::BIGINT AS n FROM q ORDER BY n",
        )
        .unwrap();
        assert_eq!(
            rows,
            vec![json!({"kind": "a", "n": 1}), json!({"kind": "b", "n": 2})]
        );
    }

    #[test]
    fn query_values_rejects_unrepresentable() {
        let core = DuckCore::open_in_memory().unwrap();
        // A raw VARIANT column has no JSON spelling through Value —
        // the caller must project it through CAST(v AS VARCHAR).
        load_values(&core, "u", &[json!({"a": 1})]).unwrap();
        let err = query_values(&core, "SELECT record FROM u ORDER BY seq").unwrap_err();
        // Either duckdb-rs errors converting the VARIANT column
        // (Duck) or our converter rejects it (Unrepresentable) —
        // both are loud failures, never a silent coercion.
        assert!(
            matches!(
                err,
                EtlDuckError::Duck(_) | EtlDuckError::Unrepresentable(_)
            ),
            "{err:?}"
        );
    }
}
