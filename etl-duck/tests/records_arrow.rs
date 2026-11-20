//! Arrow-batch load: `RecordBatch` (etl-arrow) → DuckDB landing
//! table → records out.
//!
//! The Arrow leg is row-wise through etl-arrow's `batch_to_values`
//! (proven), NOT zero-copy (deliberately left out — see the crate
//! docs). These tests pin: chunk batches load and read back
//! identical to `batch_to_values` output; embedding batches load
//! (including the sentinel-string vector elements); a
//! schema-mismatched batch fails the whole load (no partial load).

use etl_arrow::{batch_to_values, values_to_batch, SchemaKind};
use etl_duck::{load_batch, read_values, DuckCore};
use serde_json::{json, Value};

fn chunk_records() -> Vec<Value> {
    vec![
        json!({
            "kind": "chunk", "corpus": "test", "rel_path": "a.md",
            "content_id": "c1", "chunk_id": "c1-0", "chunk_idx": 0,
            "body_start": 0, "body_end": 5, "overlap_chars": 0,
            "text": "hello", "mtime_unix": 1700000000,
            "source_created": null, "source_published": null
        }),
        json!({
            "kind": "chunk", "corpus": "test", "rel_path": "a.md",
            "content_id": "c1", "chunk_id": "c1-1", "chunk_idx": 1,
            "body_start": 5, "body_end": 10, "overlap_chars": 2,
            "text": "world", "mtime_unix": 1700000001,
            "source_created": "2024-01-01", "source_published": null,
            "embedding": [0.1, 0.2, 0.3], "embedding_dim": 3,
            "embedding_model": "gemini-embedding-001"
        }),
    ]
}

fn embedding_records() -> Vec<Value> {
    vec![
        json!({
            "chunk_id": "c1-0",
            "embedding": [0.1, -0.2, "__NAN__"],
            "model": "gemini-embedding-001",
            "model_version": "001"
        }),
        json!({
            "chunk_id": "c1-1",
            "embedding": [1.0, 2.0],
            "model": "mistral-embed"
        }),
    ]
}

#[test]
fn chunk_batch_loads_and_reads_back() {
    let records = chunk_records();
    let batch = values_to_batch(SchemaKind::Chunk, &records).expect("values to batch");
    // The Arrow leg's own output is the comparison baseline (its
    // spelling edges are D6's documented territory, not this lane's).
    let baseline: Vec<Value> = batch_to_values(SchemaKind::Chunk, &batch)
        .expect("batch to values")
        .into_iter()
        .collect::<Result<_, _>>()
        .expect("all rows convert");
    let core = DuckCore::open_in_memory().expect("duck core opens");
    let n = load_batch(&core, "chunks", SchemaKind::Chunk, &batch).expect("load batch");
    assert_eq!(n, 2);
    let back = read_values(&core, "chunks").expect("read back");
    assert_eq!(back, baseline, "chunk batch changed across DuckDB");
}

#[test]
fn embedding_batch_loads_with_sentinels() {
    let records = embedding_records();
    let batch = values_to_batch(SchemaKind::Embedding, &records).expect("values to batch");
    let baseline: Vec<Value> = batch_to_values(SchemaKind::Embedding, &batch)
        .expect("batch to values")
        .into_iter()
        .collect::<Result<_, _>>()
        .expect("all rows convert");
    let core = DuckCore::open_in_memory().expect("duck core opens");
    let n = load_batch(&core, "embs", SchemaKind::Embedding, &batch).expect("load batch");
    assert_eq!(n, 2);
    let back = read_values(&core, "embs").expect("read back");
    assert_eq!(back, baseline, "embedding batch changed across DuckDB");
    // The sentinel string survived both legs (it is data, not NaN).
    assert_eq!(back[0]["embedding"][2], json!("__NAN__"));
}

#[test]
fn schema_mismatch_fails_the_whole_load() {
    let records = chunk_records();
    let batch = values_to_batch(SchemaKind::Chunk, &records).expect("values to batch");
    let core = DuckCore::open_in_memory().expect("duck core opens");
    let err = load_batch(&core, "bad", SchemaKind::Embedding, &batch).unwrap_err();
    assert!(matches!(err, etl_duck::EtlDuckError::Arrow(_)), "{err:?}");
    // No partial load: the table was never created (load_batch
    // converts before it touches DuckDB).
    let exists: bool = core
        .connection()
        .query_row(
            "SELECT count(*) > 0 FROM information_schema.tables WHERE table_name = 'bad'",
            [],
            |row| row.get(0),
        )
        .expect("catalog query");
    assert!(!exists, "failed load left a table behind");
}
