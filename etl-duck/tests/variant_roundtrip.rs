//! VARIANT round-trip: messy JSON in, identical JSON out.
//!
//! The landing table stores each record whole in a VARIANT column.
//! This test loads a deliberately heterogeneous record set —
//! differently-shaped objects in one column, mixed scalar types,
//! nested arrays/objects, unicode, big integers, floats, top-level
//! scalars and nulls — and asserts the records read back identical
//! BOTH as parsed `serde_json::Value` AND as canonical JSON text
//! (byte identity).
//!
//! Byte identity is a MEASURED property, not an assumption: the E2
//! probe (2026-11-19) fed VARIANT key-order permutations, `1e2`,
//! big ints, unicode escapes, scalars, and null, and
//! `CAST(v AS VARCHAR)` returned every one byte-identical. The
//! read path is `CAST(v AS VARCHAR)` — `CAST(v AS JSON)::VARCHAR`
//! double-encodes, and there is no `variant_to_json` in DuckDB
//! 2.0. If a future engine re-spells a value, this test fails and
//! the edge is re-documented — it is not silently widened.

use etl_duck::{load_values, read_values, DuckCore};
use serde_json::{json, Value};

fn messy_records() -> Vec<Value> {
    vec![
        // Differently-shaped object: keys out of order, mixed types.
        json!({"b": 1, "a": [1, "x", null, {"k": true}], "n": 1.5, "s": "hi"}),
        // Top-level array with a nested object + null + bool.
        json!([1, {"z": null}, false, [1.5, "deep"]]),
        // Deep nesting.
        json!({"deep": {"a": {"b": {"c": [1, 2, {"d": "e"}]}}}}),
        // Top-level scalars.
        json!(42),
        json!("just a string"),
        json!(null),
        json!(true),
        // Big int (fits i64), negative float, unicode.
        json!({"big": 1234567890123456789i64, "neg": -0.001, "u": "café ☃"}),
        // Empty containers.
        json!({}),
        json!([]),
        // Exponent spelling: serde_json already spells these
        // ("100.0", "1e-9") before DuckDB sees them; the byte
        // identity assertion below pins that DuckDB preserves them.
        json!({"e": 1e2, "tiny": 1e-9}),
        // Heterogeneous array: every JSON type in one array.
        json!([null, true, 1, 1.5, "s", [1], {"k": "v"}]),
        // Duplicate-shape rows with different types for the same key
        // (the shredder's hard case: "v" is int, string, object).
        json!({"id": 1, "v": 10}),
        json!({"id": 2, "v": "ten"}),
        json!({"id": 3, "v": {"ten": 10}}),
        json!({"id": 4, "v": [10]}),
        json!({"id": 5, "v": null}),
    ]
}

#[test]
fn variant_round_trip_structural_identity() {
    let core = DuckCore::open_in_memory().expect("duck core opens");
    let records = messy_records();
    let n = load_values(&core, "messy", &records).expect("load");
    assert_eq!(n, records.len());
    let back = read_values(&core, "messy").expect("read back");
    assert_eq!(back.len(), records.len());
    for (i, (want, got)) in records.iter().zip(back.iter()).enumerate() {
        assert_eq!(
            got, want,
            "record {i} changed across the VARIANT round-trip (Value)"
        );
        assert_eq!(
            serde_json::to_string(got).unwrap(),
            serde_json::to_string(want).unwrap(),
            "record {i} changed across the VARIANT round-trip (canonical text)"
        );
    }
}

#[test]
fn canonical_spelling_preserved() {
    // Plain integers, plain strings, no-exponent floats: the
    // canonical JSON text must survive byte-identical. (The main
    // test above pins byte identity for the whole messy fixture,
    // exponents included; this one is the minimal canary.)
    let core = DuckCore::open_in_memory().expect("duck core opens");
    let records = vec![
        json!({"a": 1, "b": "two", "c": 1.5, "d": [1, 2, 3], "e": {"f": true}}),
        json!({"z": -7, "y": 0, "x": "café"}),
    ];
    load_values(&core, "canon", &records).expect("load");
    let back = read_values(&core, "canon").expect("read back");
    for (want, got) in records.iter().zip(back.iter()) {
        assert_eq!(
            serde_json::to_string(got).unwrap(),
            serde_json::to_string(want).unwrap(),
            "canonical spelling changed"
        );
    }
}

#[test]
fn variant_column_is_typed_variant() {
    // The landing column is really VARIANT (not VARCHAR holding
    // JSON text): typeof() proves the storage type.
    let core = DuckCore::open_in_memory().expect("duck core opens");
    load_values(&core, "typed", &[json!({"a": 1})]).expect("load");
    let ty: String = core
        .connection()
        .query_row("SELECT typeof(record) FROM typed", [], |row| row.get(0))
        .expect("typeof query");
    assert_eq!(ty, "VARIANT", "landing column must be VARIANT, got {ty}");
}

#[test]
fn variant_fields_are_queryable_in_sql() {
    // The point of VARIANT over VARCHAR: SQL reads into the
    // structure (extraction pushdown), and heterogeneous rows
    // coexist — a missing key is NULL, not an error, and a
    // mistyped key is NULL on `->>` (never a silent coercion).
    let core = DuckCore::open_in_memory().expect("duck core opens");
    load_values(
        &core,
        "q",
        &[
            json!({"id": 1, "v": 10}),
            json!({"id": 2, "v": "ten"}),
            json!({"id": 3}),
        ],
    )
    .expect("load");
    let rows = etl_duck::query_values(
        &core,
        "SELECT (record->>'id')::BIGINT AS id, record->>'v' AS v FROM q ORDER BY id",
    )
    .expect("query");
    assert_eq!(
        rows,
        vec![
            json!({"id": 1, "v": "10"}),
            json!({"id": 2, "v": "ten"}),
            json!({"id": 3, "v": null}),
        ]
    );
}
