//! The LanceDB mirror: [`LanceStore`], a sync wrapper over the
//! async `lancedb` 0.41.0 SDK.
//!
//! One table per dims value (`embeddings_d1024`, …); every row
//! carries run_id + batch_index + model + config + dims; every batch
//! load runs `optimize()` and tags the post-optimize version. See
//! the crate docs for the full design record.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use futures::TryStreamExt;
use lancedb::arrow::arrow_array::types::Float32Type;
use lancedb::arrow::arrow_array::{
    Array, FixedSizeListArray, Float32Array, RecordBatch, StringArray, UInt32Array, UInt64Array,
};
use lancedb::arrow::arrow_schema::{DataType, Field, Schema};
use lancedb::arrow::SimpleRecordBatchReader;
use lancedb::connection::Connection;
use lancedb::index::Index;
use lancedb::query::{ExecutableQuery, QueryBase};
use lancedb::table::{OptimizeAction, Tags};
use lancedb::Table as LanceTable;
use serde::Serialize;

use crate::query::{order_hits, validate_query, Hit, QueryShapeError};
use crate::tag_policy::{tag_name as policy_tag_name, validate_tag, TagPolicyError, MAX_DIMS};
use crate::LanceError;

/// Table name prefix; the full name is `{TABLE_PREFIX}{dims}`
/// (e.g. `embeddings_d1024`).
pub const TABLE_PREFIX: &str = "embeddings_d";

const COL_CHUNK_ID: &str = "chunk_id";
const COL_VECTOR: &str = "vector";
const COL_RUN_ID: &str = "run_id";
const COL_BATCH_INDEX: &str = "batch_index";
const COL_MODEL: &str = "model";
const COL_CONFIG: &str = "config";
const COL_DIMS: &str = "dims";
const COL_DISTANCE: &str = "_distance";

/// The table holding vectors of `dims` width.
pub fn table_name_for_dims(dims: usize) -> String {
    format!("{TABLE_PREFIX}{dims}")
}

/// The version tag for one loader batch: every row the batch writes
/// carries run_id + batch_index + dims from this tag plus its own
/// model + config, and the batch's post-optimize table version
/// carries the native LanceDB tag [`BatchTag::tag_name`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchTag {
    /// The loader run id (e.g. `load-0123456789abcdef`).
    pub run_id: String,
    /// The batch index within the run (0-based, one per SQLite
    /// batch commit).
    pub batch_index: u64,
    /// The vector width; selects the table. All rows in the batch
    /// share it (a mixed-model batch is grouped by dims first, so
    /// one `load_batch` call never mixes widths — but it MAY mix
    /// models at the same dims, which is why model/config ride on
    /// the row, not the tag).
    pub dims: usize,
}

impl BatchTag {
    /// The native LanceDB version-tag name for this batch:
    /// `{run_id}-b{batch_index}`, sanitized to tag-safe characters
    /// (`[A-Za-z0-9._-]`, anything else becomes `-`, run id capped
    /// at 100 chars). Tags are per-table, so the same name on two
    /// dims tables is two independent tags. Delegates to the tag
    /// policy module ([`crate::tag_policy::tag_name`]) — the single
    /// source of truth, so the name a batch writes and the name the
    /// policy validates can never drift apart.
    pub fn tag_name(&self) -> String {
        policy_tag_name(&self.run_id, self.batch_index)
    }
}

/// One row to mirror: a chunk id + its embedding vector + the
/// model/config that produced it (per-row, because one batch mixes
/// models at the same dims).
#[derive(Debug, Clone)]
pub struct LanceRow {
    pub chunk_id: String,
    pub vector: Vec<f32>,
    /// The embedding model (DB identity, e.g. `mistral-embed`).
    pub model: String,
    /// The provider config string for the model.
    pub config: String,
}

/// One row to delete from the mirror: the `(chunk_id, model, config)`
/// key of a dedup-replaced SQLite row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeleteKey {
    pub chunk_id: String,
    pub model: String,
    pub config: String,
}

/// A row read back from the mirror, with its full version tag.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredRow {
    pub chunk_id: String,
    pub vector: Vec<f32>,
    pub run_id: String,
    pub batch_index: u64,
    pub model: String,
    pub config: String,
    pub dims: usize,
}

/// A nearest-neighbour hit: the stored row + its L2 distance to the
/// query vector.
#[derive(Debug, Clone, PartialEq)]
pub struct NearestHit {
    pub row: StoredRow,
    pub distance: f32,
}

/// The receipt for one batch load (or one optimize-and-tag pass):
/// the table, the tagged version, and what the pass did. Written to
/// the loader's stdout as a JSON line by the `lancedb` mirror module.
#[derive(Debug, Clone, Serialize)]
pub struct BatchReceipt {
    pub table: String,
    pub version: u64,
    pub tag: String,
    pub rows_written: usize,
    pub rows_deleted: usize,
    pub optimized: bool,
}

fn validate_dims(dims: usize) -> Result<i32, LanceError> {
    if dims == 0 || dims > MAX_DIMS {
        return Err(LanceError::InvalidDims {
            dims,
            max: MAX_DIMS,
        });
    }
    i32::try_from(dims).map_err(|_| LanceError::InvalidDims {
        dims,
        max: MAX_DIMS,
    })
}

/// Strict tag validation at load time (tag policy u1): a bad tag
/// fails the load closed before the store is touched. Maps the
/// policy error into the crate error type.
fn validate_tag_result(tag: &BatchTag) -> Result<(), LanceError> {
    validate_tag(&tag.run_id, tag.batch_index, tag.dims).map_err(|e| match e {
        TagPolicyError::EmptyRunId => LanceError::EmptyRunId,
        TagPolicyError::InvalidDims { dims, max } => LanceError::InvalidDims { dims, max },
    })
}

fn schema_for_dims(dims: usize) -> Result<Arc<Schema>, LanceError> {
    let dims_i32 = validate_dims(dims)?;
    Ok(Arc::new(Schema::new(vec![
        Field::new(COL_CHUNK_ID, DataType::Utf8, false),
        // Nullable, exactly as the upstream simple.rs example builds
        // its vector column; our writes never null it.
        Field::new(
            COL_VECTOR,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dims_i32,
            ),
            true,
        ),
        Field::new(COL_RUN_ID, DataType::Utf8, false),
        Field::new(COL_BATCH_INDEX, DataType::UInt64, false),
        Field::new(COL_MODEL, DataType::Utf8, false),
        Field::new(COL_CONFIG, DataType::Utf8, false),
        Field::new(COL_DIMS, DataType::UInt32, false),
    ])))
}

fn escape_sql_string(s: &str) -> String {
    // DataFusion SQL strings: only the single quote needs doubling
    // (backslash is literal in a standard string).
    s.replace('\'', "''")
}

/// One OR-combined delete predicate for a whole dims group: a single
/// `delete` call (one table version) for the entire flush.
fn delete_predicate(keys: &[DeleteKey]) -> String {
    let mut out = String::new();
    for (i, key) in keys.iter().enumerate() {
        if i > 0 {
            out.push_str(" OR ");
        }
        out.push_str("(chunk_id = '");
        out.push_str(&escape_sql_string(&key.chunk_id));
        out.push_str("' AND model = '");
        out.push_str(&escape_sql_string(&key.model));
        out.push_str("' AND config = '");
        out.push_str(&escape_sql_string(&key.config));
        out.push_str("')");
    }
    out
}

/// The LanceDB mirror store: a local directory + one owned tokio
/// runtime. All methods are sync; the async SDK is driven via
/// `block_on` (see the crate docs).
pub struct LanceStore {
    rt: tokio::runtime::Runtime,
    conn: Connection,
    dir: PathBuf,
    optimize_runs: AtomicU64,
    batches_loaded: AtomicU64,
}

impl LanceStore {
    /// Open (or create) the LanceDB store at `dir`. The directory
    /// is created by LanceDB on first write; connecting to a
    /// nonexistent path succeeds and the tables appear with the
    /// first batch.
    pub fn open(dir: &Path) -> Result<Self, LanceError> {
        if tokio::runtime::Handle::try_current().is_ok() {
            return Err(LanceError::NestedRuntime);
        }
        let uri = dir.to_str().ok_or_else(|| LanceError::Connect {
            dir: dir.to_path_buf(),
            source: "store path is not valid UTF-8".to_string(),
        })?;
        let rt = tokio::runtime::Runtime::new().map_err(|e| LanceError::Runtime(e.to_string()))?;
        let uri = uri.to_string();
        let conn = rt
            .block_on(async { lancedb::connect(&uri).execute().await })
            .map_err(|e| LanceError::Connect {
                dir: dir.to_path_buf(),
                source: e.to_string(),
            })?;
        Ok(Self {
            rt,
            conn,
            dir: dir.to_path_buf(),
            optimize_runs: AtomicU64::new(0),
            batches_loaded: AtomicU64::new(0),
        })
    }

    /// The store directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// How many `optimize()` calls this store has run (test seam +
    /// operator observability — the R5 rule is "optimize after every
    /// batch load", so this counter must equal batches loaded once
    /// every flush carries an optimize).
    pub fn optimize_runs(&self) -> u64 {
        self.optimize_runs.load(Ordering::Relaxed)
    }

    /// How many non-empty batches this store has loaded.
    pub fn batches_loaded(&self) -> u64 {
        self.batches_loaded.load(Ordering::Relaxed)
    }

    /// Drive one async SDK call from sync code. A nested-runtime
    /// call is a typed error, never the tokio panic.
    fn block_on<F: std::future::Future>(&self, fut: F) -> Result<F::Output, LanceError> {
        if tokio::runtime::Handle::try_current().is_ok() {
            return Err(LanceError::NestedRuntime);
        }
        Ok(self.rt.block_on(fut))
    }

    async fn table_names(&self) -> Result<Vec<String>, LanceError> {
        self.conn
            .table_names()
            .execute()
            .await
            .map_err(|e| LanceError::ListTables {
                dir: self.dir.clone(),
                source: e.to_string(),
            })
    }

    async fn open_table(&self, table_name: &str) -> Result<LanceTable, LanceError> {
        self.conn
            .open_table(table_name)
            .execute()
            .await
            .map_err(|e| LanceError::OpenTable {
                table: table_name.to_string(),
                source: e.to_string(),
            })
    }

    /// `optimize()` + version-tag one table. Shared by
    /// [`LanceStore::load_batch`] (after the write) and
    /// [`LanceStore::optimize_and_tag`] (deletes-only flushes).
    /// Returns the tagged post-optimize version.
    async fn optimize_and_tag_async(
        &self,
        table: &LanceTable,
        table_name: &str,
        tag_name: &str,
    ) -> Result<u64, LanceError> {
        table
            .optimize(OptimizeAction::All)
            .await
            .map_err(|e| LanceError::Optimize {
                table: table_name.to_string(),
                source: e.to_string(),
            })?;
        self.optimize_runs.fetch_add(1, Ordering::Relaxed);
        let version = table.version().await.map_err(|e| LanceError::Version {
            table: table_name.to_string(),
            source: e.to_string(),
        })?;
        let mut tags = table.tags().await.map_err(|e| LanceError::Tag {
            table: table_name.to_string(),
            tag: tag_name.to_string(),
            version,
            source: e.to_string(),
        })?;
        let existing = tags.list().await.map_err(|e| LanceError::ListTags {
            table: table_name.to_string(),
            source: e.to_string(),
        })?;
        if existing.contains_key(tag_name) {
            // A re-flushed batch re-tags the same name at the new
            // version instead of failing on a duplicate create.
            tags.update(tag_name, version)
                .await
                .map_err(|e| LanceError::Tag {
                    table: table_name.to_string(),
                    tag: tag_name.to_string(),
                    version,
                    source: e.to_string(),
                })?;
        } else {
            tags.create(tag_name, version)
                .await
                .map_err(|e| LanceError::Tag {
                    table: table_name.to_string(),
                    tag: tag_name.to_string(),
                    version,
                    source: e.to_string(),
                })?;
        }
        Ok(version)
    }

    /// Load one batch: validate, write (create-table on first batch
    /// for the dims, merge-insert upsert after that), `optimize()`,
    /// tag the post-optimize version. Returns `None` without
    /// touching the store when `rows` is empty (an empty batch is
    /// not a load: no version, no tag, no optimize).
    ///
    /// Upsert key is `(chunk_id, model, config)` — the SQLite
    /// row identity — so a retried run re-tags rows instead of
    /// duplicating them.
    pub fn load_batch(
        &self,
        tag: &BatchTag,
        rows: &[LanceRow],
    ) -> Result<Option<BatchReceipt>, LanceError> {
        validate_tag_result(tag)?;
        if rows.is_empty() {
            return Ok(None);
        }
        let table_name = table_name_for_dims(tag.dims);
        let batch = build_batch(&table_name, tag, rows)?;
        let tag_name = tag.tag_name();
        let rows_written = rows.len();
        let version =
            self.block_on(async { self.load_batch_async(&table_name, &tag_name, batch).await })??;
        self.batches_loaded.fetch_add(1, Ordering::Relaxed);
        Ok(Some(BatchReceipt {
            table: table_name,
            version,
            tag: tag_name,
            rows_written,
            rows_deleted: 0,
            optimized: true,
        }))
    }

    async fn load_batch_async(
        &self,
        table_name: &str,
        tag_name: &str,
        batch: RecordBatch,
    ) -> Result<u64, LanceError> {
        let names = self.table_names().await?;
        let table = if names.iter().any(|n| n == table_name) {
            let table = self.open_table(table_name).await?;
            let schema = batch.schema();
            let reader = SimpleRecordBatchReader {
                schema,
                batches: std::iter::once(Ok(batch)),
            };
            let mut merge = table.merge_insert(&[COL_CHUNK_ID, COL_MODEL, COL_CONFIG]);
            merge.when_matched_update_all(None);
            merge.when_not_matched_insert_all();
            merge
                .execute(Box::new(reader))
                .await
                .map_err(|e| LanceError::Merge {
                    table: table_name.to_string(),
                    source: e.to_string(),
                })?;
            table
        } else {
            self.conn
                .create_table(table_name, batch)
                .execute()
                .await
                .map_err(|e| LanceError::CreateTable {
                    table: table_name.to_string(),
                    source: e.to_string(),
                })?
        };
        self.optimize_and_tag_async(&table, table_name, tag_name)
            .await
    }

    /// Delete rows by `(chunk_id, model, config)` key — the mirror
    /// half of a dedup replacement. One `delete` call for the whole
    /// group (one table version). Returns the number of rows
    /// deleted. A missing table deletes nothing (`Ok(0)`): there is
    /// no row to remove. This method does NOT optimize or tag — the
    /// loader's flush optimizes + tags once per batch, after the
    /// adds; use [`LanceStore::optimize_and_tag`] for a
    /// deletes-only flush.
    pub fn delete_rows(&self, dims: usize, keys: &[DeleteKey]) -> Result<u64, LanceError> {
        if keys.is_empty() {
            return Ok(0);
        }
        validate_dims(dims)?;
        let table_name = table_name_for_dims(dims);
        let predicate = delete_predicate(keys);
        self.block_on(async {
            let names = self.table_names().await?;
            if !names.iter().any(|n| n == &table_name) {
                return Ok(0);
            }
            let table = self.open_table(&table_name).await?;
            let result =
                table
                    .delete(predicate.as_str())
                    .await
                    .map_err(|e| LanceError::Delete {
                        table: table_name.to_string(),
                        source: e.to_string(),
                    })?;
            Ok(result.num_deleted_rows)
        })?
    }

    /// `optimize()` + tag a table without writing rows — the
    /// deletes-only flush path (a batch that replaced rows but
    /// inserted none still changes the table, so it still gets its
    /// optimize + tag). Returns `None` when the table does not
    /// exist (nothing to optimize).
    pub fn optimize_and_tag(&self, tag: &BatchTag) -> Result<Option<BatchReceipt>, LanceError> {
        validate_tag_result(tag)?;
        let table_name = table_name_for_dims(tag.dims);
        let tag_name = tag.tag_name();
        let version = self.block_on(async {
            let names = self.table_names().await?;
            if !names.iter().any(|n| n == &table_name) {
                return Ok(None);
            }
            let table = self.open_table(&table_name).await?;
            let version = self
                .optimize_and_tag_async(&table, &table_name, &tag_name)
                .await?;
            Ok(Some(version))
        })??;
        Ok(version.map(|v| BatchReceipt {
            table: table_name,
            version: v,
            tag: tag_name,
            rows_written: 0,
            rows_deleted: 0,
            optimized: true,
        }))
    }

    /// Nearest-neighbour search over one dims table: the `limit`
    /// closest rows to `query` by L2 distance, each with its full
    /// stored row. Hits come back deterministically ordered
    /// (distance ascending, ties by chunk id — see
    /// [`order_nearest_hits`]); duplicate chunk ids keep the
    /// closest hit only. A never-written dims table answers
    /// `Ok(vec![])` (no rows match); a wrong-width or non-finite
    /// query is a typed error.
    pub fn query_nearest(
        &self,
        dims: usize,
        query: &[f32],
        limit: usize,
    ) -> Result<Vec<NearestHit>, LanceError> {
        let table_name = table_name_for_dims(dims);
        validate_query(dims, query).map_err(|e| match e {
            QueryShapeError::InvalidDims { dims, max } => LanceError::InvalidDims { dims, max },
            QueryShapeError::QueryDimsMismatch { got, expected } => LanceError::QueryDimsMismatch {
                got,
                expected,
                table: table_name.clone(),
            },
            QueryShapeError::QueryNonFinite { position } => LanceError::QueryNonFinite { position },
        })?;
        if limit == 0 {
            return Ok(Vec::new());
        }
        let batches = self.block_on(async {
            let names = self.table_names().await?;
            if !names.iter().any(|n| n == &table_name) {
                return Ok(Vec::new());
            }
            let table = self.open_table(&table_name).await?;
            let query = table
                .query()
                .nearest_to(query)
                .map_err(|e| LanceError::Query {
                    table: table_name.to_string(),
                    source: e.to_string(),
                })?;
            let stream = query
                .limit(limit)
                .execute()
                .await
                .map_err(|e| LanceError::Query {
                    table: table_name.to_string(),
                    source: e.to_string(),
                })?;
            let batches = stream
                .try_collect::<Vec<RecordBatch>>()
                .await
                .map_err(|e| LanceError::Query {
                    table: table_name.to_string(),
                    source: e.to_string(),
                })?;
            Ok(batches)
        })??;
        let hits = decode_hits(&table_name, &batches)?;
        Ok(order_nearest_hits(hits))
    }

    /// Full scan of one dims table (verification / rebuild reads).
    /// A never-written dims table answers `Ok(vec![])`.
    pub fn scan_all(&self, dims: usize) -> Result<Vec<StoredRow>, LanceError> {
        validate_dims(dims)?;
        let table_name = table_name_for_dims(dims);
        let batches = self.block_on(async {
            let names = self.table_names().await?;
            if !names.iter().any(|n| n == &table_name) {
                return Ok(Vec::new());
            }
            let table = self.open_table(&table_name).await?;
            let stream = table
                .query()
                .execute()
                .await
                .map_err(|e| LanceError::Query {
                    table: table_name.to_string(),
                    source: e.to_string(),
                })?;
            let batches = stream
                .try_collect::<Vec<RecordBatch>>()
                .await
                .map_err(|e| LanceError::Query {
                    table: table_name.to_string(),
                    source: e.to_string(),
                })?;
            Ok(batches)
        })??;
        decode_rows(&table_name, &batches)
    }

    /// Row count of one dims table. A never-written dims table
    /// counts 0.
    pub fn count_rows(&self, dims: usize) -> Result<usize, LanceError> {
        validate_dims(dims)?;
        let table_name = table_name_for_dims(dims);
        self.block_on(async {
            let names = self.table_names().await?;
            if !names.iter().any(|n| n == &table_name) {
                return Ok(0);
            }
            let table = self.open_table(&table_name).await?;
            table.count_rows(None).await.map_err(|e| LanceError::Count {
                table: table_name.to_string(),
                source: e.to_string(),
            })
        })?
    }

    /// All version tags on one dims table, as `(tag, version)`
    /// pairs sorted by tag name. A missing table is an error (this
    /// is an inspection op, not a read convenience).
    pub fn list_tags(&self, dims: usize) -> Result<Vec<(String, u64)>, LanceError> {
        validate_dims(dims)?;
        let table_name = table_name_for_dims(dims);
        self.block_on(async {
            let names = self.table_names().await?;
            if !names.iter().any(|n| n == &table_name) {
                return Err(LanceError::TableMissing {
                    table: table_name.clone(),
                });
            }
            let table = self.open_table(&table_name).await?;
            let tags = table.tags().await.map_err(|e| LanceError::ListTags {
                table: table_name.to_string(),
                source: e.to_string(),
            })?;
            let listed = tags.list().await.map_err(|e| LanceError::ListTags {
                table: table_name.to_string(),
                source: e.to_string(),
            })?;
            // Resolve each version through get_version (the
            // TagContents shape lives in the `lance` crate and is
            // not this crate's business).
            let mut out: Vec<(String, u64)> = Vec::with_capacity(listed.len());
            for name in listed.keys() {
                let version = tags
                    .get_version(name)
                    .await
                    .map_err(|e| LanceError::ListTags {
                        table: table_name.to_string(),
                        source: e.to_string(),
                    })?;
                out.push((name.clone(), version));
            }
            out.sort();
            Ok(out)
        })?
    }

    /// The table version a tag points at. A missing table or tag is
    /// an error.
    pub fn tag_version(&self, dims: usize, tag: &str) -> Result<u64, LanceError> {
        validate_dims(dims)?;
        let table_name = table_name_for_dims(dims);
        let tag = tag.to_string();
        self.block_on(async {
            let names = self.table_names().await?;
            if !names.iter().any(|n| n == &table_name) {
                return Err(LanceError::TableMissing {
                    table: table_name.clone(),
                });
            }
            let table = self.open_table(&table_name).await?;
            let tags = table.tags().await.map_err(|e| LanceError::ListTags {
                table: table_name.to_string(),
                source: e.to_string(),
            })?;
            tags.get_version(&tag)
                .await
                .map_err(|e| LanceError::ListTags {
                    table: table_name.to_string(),
                    source: e.to_string(),
                })
        })?
    }

    /// The current version of one dims table. A missing table is an
    /// error.
    pub fn table_version(&self, dims: usize) -> Result<u64, LanceError> {
        validate_dims(dims)?;
        let table_name = table_name_for_dims(dims);
        self.block_on(async {
            let names = self.table_names().await?;
            if !names.iter().any(|n| n == &table_name) {
                return Err(LanceError::TableMissing {
                    table: table_name.clone(),
                });
            }
            let table = self.open_table(&table_name).await?;
            table.version().await.map_err(|e| LanceError::Version {
                table: table_name.to_string(),
                source: e.to_string(),
            })
        })?
    }

    /// Create the ANN vector index (`Index::Auto`) on one dims
    /// table. Explicit and operator-driven — never run per batch
    /// (see the crate docs). A missing table is an error.
    pub fn create_vector_index(&self, dims: usize) -> Result<(), LanceError> {
        validate_dims(dims)?;
        let table_name = table_name_for_dims(dims);
        self.block_on(async {
            let names = self.table_names().await?;
            if !names.iter().any(|n| n == &table_name) {
                return Err(LanceError::TableMissing {
                    table: table_name.clone(),
                });
            }
            let table = self.open_table(&table_name).await?;
            table
                .create_index(&[COL_VECTOR], Index::Auto)
                .execute()
                .await
                .map_err(|e| LanceError::CreateIndex {
                    table: table_name.to_string(),
                    source: e.to_string(),
                })
        })?
    }
}

/// Build the one-batch `RecordBatch` for a load: validates every
/// row (exact dims, all finite) before any Arrow value is built, so
/// a bad row fails before the store is touched.
fn build_batch(
    table_name: &str,
    tag: &BatchTag,
    rows: &[LanceRow],
) -> Result<RecordBatch, LanceError> {
    for row in rows {
        if row.vector.len() != tag.dims {
            return Err(LanceError::DimsMismatch {
                chunk_id: row.chunk_id.clone(),
                got: row.vector.len(),
                expected: tag.dims,
                model: row.model.clone(),
            });
        }
        if let Some(position) = row.vector.iter().position(|f| !f.is_finite()) {
            return Err(LanceError::NonFiniteVector {
                chunk_id: row.chunk_id.clone(),
                position,
                model: row.model.clone(),
            });
        }
    }
    let dims_i32 = validate_dims(tag.dims)?;
    let dims_u32 = u32::try_from(tag.dims).map_err(|_| LanceError::InvalidDims {
        dims: tag.dims,
        max: MAX_DIMS,
    })?;
    let schema = schema_for_dims(tag.dims)?;
    let chunk_ids = StringArray::from_iter_values(rows.iter().map(|r| r.chunk_id.as_str()));
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        rows.iter().map(|r| {
            Some(
                r.vector
                    .iter()
                    .map(|f| Some(*f))
                    .collect::<Vec<Option<f32>>>(),
            )
        }),
        dims_i32,
    );
    let run_ids =
        StringArray::from_iter_values(std::iter::repeat(tag.run_id.as_str()).take(rows.len()));
    let batch_indexes = UInt64Array::from(vec![tag.batch_index; rows.len()]);
    let models = StringArray::from_iter_values(rows.iter().map(|r| r.model.as_str()));
    let configs = StringArray::from_iter_values(rows.iter().map(|r| r.config.as_str()));
    let dims_col = UInt32Array::from(vec![dims_u32; rows.len()]);
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(chunk_ids),
            Arc::new(vectors),
            Arc::new(run_ids),
            Arc::new(batch_indexes),
            Arc::new(models),
            Arc::new(configs),
            Arc::new(dims_col),
        ],
    )
    .map_err(|e| LanceError::BatchBuild {
        table: table_name.to_string(),
        source: e.to_string(),
    })
}

/// Decode scanned batches into stored rows (no distance column).
fn decode_rows(table_name: &str, batches: &[RecordBatch]) -> Result<Vec<StoredRow>, LanceError> {
    let mut out = Vec::new();
    for batch in batches {
        let decoded = decode_batch(table_name, batch, false)?;
        for (row, _) in decoded {
            out.push(row);
        }
    }
    Ok(out)
}

/// Decode nearest-neighbour batches into hits (with `_distance`).
fn decode_hits(table_name: &str, batches: &[RecordBatch]) -> Result<Vec<NearestHit>, LanceError> {
    let mut out = Vec::new();
    for batch in batches {
        for (row, distance) in decode_batch(table_name, batch, true)? {
            let distance = distance.ok_or_else(|| LanceError::ReadBack {
                table: table_name.to_string(),
                source: "nearest-neighbour result has no _distance column".to_string(),
            })?;
            out.push(NearestHit { row, distance });
        }
    }
    Ok(out)
}

/// Deterministic hit order via the query-shape module
/// ([`order_hits`]): distance ascending, ties by chunk id.
/// Duplicate chunk ids keep the minimum-distance hit only — the
/// same dedupe the unit applies, so two rows for one chunk id
/// (different model/config) collapse to the closest in query
/// results. Full rows are re-attached in the ordered sequence.
/// No truncation here: the engine already applied `limit`.
fn order_nearest_hits(hits: Vec<NearestHit>) -> Vec<NearestHit> {
    let ordered = order_hits(
        hits.iter()
            .map(|h| Hit {
                chunk_id: h.row.chunk_id.clone(),
                distance: h.distance,
            })
            .collect(),
        hits.len(),
    );
    let mut used = vec![false; hits.len()];
    let mut out = Vec::with_capacity(ordered.len());
    for want in ordered {
        for (i, hit) in hits.iter().enumerate() {
            if !used[i]
                && hit.row.chunk_id == want.chunk_id
                && hit.distance.to_bits() == want.distance.to_bits()
            {
                used[i] = true;
                out.push(hit.clone());
                break;
            }
        }
    }
    out
}

fn read_back(table_name: &str, source: String) -> LanceError {
    LanceError::ReadBack {
        table: table_name.to_string(),
        source,
    }
}

fn col_string<'a>(
    batch: &'a RecordBatch,
    table_name: &str,
    name: &str,
) -> Result<&'a StringArray, LanceError> {
    let col = batch
        .column_by_name(name)
        .ok_or_else(|| read_back(table_name, format!("missing column {name}")))?;
    col.as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| read_back(table_name, format!("column {name} is not Utf8")))
}

fn col_u64<'a>(
    batch: &'a RecordBatch,
    table_name: &str,
    name: &str,
) -> Result<&'a UInt64Array, LanceError> {
    let col = batch
        .column_by_name(name)
        .ok_or_else(|| read_back(table_name, format!("missing column {name}")))?;
    col.as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| read_back(table_name, format!("column {name} is not UInt64")))
}

fn col_u32<'a>(
    batch: &'a RecordBatch,
    table_name: &str,
    name: &str,
) -> Result<&'a UInt32Array, LanceError> {
    let col = batch
        .column_by_name(name)
        .ok_or_else(|| read_back(table_name, format!("missing column {name}")))?;
    col.as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| read_back(table_name, format!("column {name} is not UInt32")))
}

fn col_fsl<'a>(
    batch: &'a RecordBatch,
    table_name: &str,
    name: &str,
) -> Result<&'a FixedSizeListArray, LanceError> {
    let col = batch
        .column_by_name(name)
        .ok_or_else(|| read_back(table_name, format!("missing column {name}")))?;
    col.as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| {
            read_back(
                table_name,
                format!("column {name} is not FixedSizeList<Float32>"),
            )
        })
}

/// Decode one batch into `(row, distance)` pairs. `want_distance`
/// reads the `_distance` column when present (nearest-neighbour
/// results); scans leave it `None`.
fn decode_batch(
    table_name: &str,
    batch: &RecordBatch,
    want_distance: bool,
) -> Result<Vec<(StoredRow, Option<f32>)>, LanceError> {
    let chunk_ids = col_string(batch, table_name, COL_CHUNK_ID)?;
    let vectors = col_fsl(batch, table_name, COL_VECTOR)?;
    let run_ids = col_string(batch, table_name, COL_RUN_ID)?;
    let batch_indexes = col_u64(batch, table_name, COL_BATCH_INDEX)?;
    let models = col_string(batch, table_name, COL_MODEL)?;
    let configs = col_string(batch, table_name, COL_CONFIG)?;
    let dims_col = col_u32(batch, table_name, COL_DIMS)?;
    let distances: Option<&Float32Array> = if want_distance {
        match batch.column_by_name(COL_DISTANCE) {
            Some(col) => Some(col.as_any().downcast_ref::<Float32Array>().ok_or_else(|| {
                read_back(table_name, "column _distance is not Float32".to_string())
            })?),
            None => None,
        }
    } else {
        None
    };
    let mut out = Vec::with_capacity(batch.num_rows());
    for i in 0..batch.num_rows() {
        if chunk_ids.is_null(i)
            || vectors.is_null(i)
            || run_ids.is_null(i)
            || batch_indexes.is_null(i)
            || models.is_null(i)
            || configs.is_null(i)
            || dims_col.is_null(i)
        {
            return Err(read_back(
                table_name,
                format!("row {i} has a null version-tag column"),
            ));
        }
        let list = vectors.value(i);
        let floats = list
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| read_back(table_name, format!("row {i} vector list is not Float32")))?;
        let vector = floats.values().to_vec();
        let dims = dims_col.value(i) as usize;
        if vector.len() != dims {
            return Err(read_back(
                table_name,
                format!(
                    "row {i} vector has {} components, dims column says {dims}",
                    vector.len()
                ),
            ));
        }
        let distance = match distances {
            Some(d) => {
                if d.is_null(i) {
                    None
                } else {
                    Some(d.value(i))
                }
            }
            None => None,
        };
        out.push((
            StoredRow {
                chunk_id: chunk_ids.value(i).to_string(),
                vector,
                run_id: run_ids.value(i).to_string(),
                batch_index: batch_indexes.value(i),
                model: models.value(i).to_string(),
                config: configs.value(i).to_string(),
                dims,
            },
            distance,
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "etl_lancedb_{}_{}_{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn tag(run_id: &str, batch_index: u64) -> BatchTag {
        BatchTag {
            run_id: run_id.to_string(),
            batch_index,
            dims: 4,
        }
    }

    fn row(chunk_id: &str, first: f32) -> LanceRow {
        LanceRow {
            chunk_id: chunk_id.to_string(),
            vector: vec![first, 0.0, 0.0, 0.0],
            model: "mistral-embed".to_string(),
            config: "mistral-embed/passage/float32".to_string(),
        }
    }

    #[test]
    fn write_then_query_round_trip_returns_same_vectors() {
        let dir = tmpdir("roundtrip");
        let store = LanceStore::open(&dir).unwrap();
        let rows = vec![row("c1", 1.0), row("c2", 2.0), row("c3", 3.0)];
        let receipt = store
            .load_batch(&tag("load-aaaa", 0), &rows)
            .unwrap()
            .unwrap();
        assert_eq!(receipt.table, "embeddings_d4");
        assert_eq!(receipt.rows_written, 3);
        assert!(receipt.optimized);
        assert_eq!(store.count_rows(4).unwrap(), 3);

        // Query with c2's exact vector: c2 must come back first,
        // distance 0, vector bit-identical.
        let hits = store.query_nearest(4, &[2.0, 0.0, 0.0, 0.0], 1).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].row.chunk_id, "c2");
        assert_eq!(hits[0].row.vector, vec![2.0, 0.0, 0.0, 0.0]);
        assert_eq!(hits[0].distance, 0.0);
        // Full scan: every row round-trips exactly.
        let mut scanned = store.scan_all(4).unwrap();
        scanned.sort_by(|a, b| a.chunk_id.cmp(&b.chunk_id));
        assert_eq!(scanned.len(), 3);
        for (got, want) in scanned.iter().zip(rows.iter()) {
            assert_eq!(got.chunk_id, want.chunk_id);
            assert_eq!(got.vector, want.vector);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn version_tags_carry_run_batch_model_config_dims() {
        let dir = tmpdir("tags");
        let store = LanceStore::open(&dir).unwrap();
        let receipt = store
            .load_batch(&tag("load-bbbb", 7), &[row("c1", 1.0)])
            .unwrap()
            .unwrap();
        // Row-level tags.
        let scanned = store.scan_all(4).unwrap();
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].run_id, "load-bbbb");
        assert_eq!(scanned[0].batch_index, 7);
        assert_eq!(scanned[0].model, "mistral-embed");
        assert_eq!(scanned[0].config, "mistral-embed/passage/float32");
        assert_eq!(scanned[0].dims, 4);
        // Native version tag: name + version match the receipt.
        assert_eq!(receipt.tag, "load-bbbb-b7");
        let tags = store.list_tags(4).unwrap();
        assert_eq!(tags, vec![("load-bbbb-b7".to_string(), receipt.version)]);
        assert_eq!(
            store.tag_version(4, "load-bbbb-b7").unwrap(),
            receipt.version
        );
        assert_eq!(store.table_version(4).unwrap(), receipt.version);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn optimize_runs_after_every_batch_load() {
        let dir = tmpdir("optimize");
        let store = LanceStore::open(&dir).unwrap();
        assert_eq!(store.optimize_runs(), 0);
        store
            .load_batch(&tag("load-cccc", 0), &[row("c1", 1.0)])
            .unwrap();
        assert_eq!(store.optimize_runs(), 1);
        assert_eq!(store.batches_loaded(), 1);
        store
            .load_batch(&tag("load-cccc", 1), &[row("c2", 2.0)])
            .unwrap();
        assert_eq!(store.optimize_runs(), 2);
        assert_eq!(store.batches_loaded(), 2);
        // An empty batch is not a load: no optimize, no tag.
        let none = store.load_batch(&tag("load-cccc", 2), &[]).unwrap();
        assert!(none.is_none());
        assert_eq!(store.optimize_runs(), 2);
        assert_eq!(store.batches_loaded(), 2);
        assert_eq!(store.list_tags(4).unwrap().len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn retry_upserts_instead_of_duplicating() {
        let dir = tmpdir("upsert");
        let store = LanceStore::open(&dir).unwrap();
        store
            .load_batch(&tag("load-dddd", 0), &[row("c1", 1.0)])
            .unwrap();
        // Same row, new run/batch: the merge_insert upsert re-tags
        // it instead of adding a second row.
        store
            .load_batch(&tag("load-eeee", 0), &[row("c1", 1.0)])
            .unwrap();
        assert_eq!(store.count_rows(4).unwrap(), 1);
        let scanned = store.scan_all(4).unwrap();
        assert_eq!(scanned[0].run_id, "load-eeee");
        assert_eq!(scanned[0].batch_index, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn delete_removes_rows_and_optimize_tags_the_pass() {
        let dir = tmpdir("delete");
        let store = LanceStore::open(&dir).unwrap();
        store
            .load_batch(&tag("load-ffff", 0), &[row("c1", 1.0), row("c2", 2.0)])
            .unwrap();
        assert_eq!(store.count_rows(4).unwrap(), 2);
        let deleted = store
            .delete_rows(
                4,
                &[DeleteKey {
                    chunk_id: "c1".to_string(),
                    model: "mistral-embed".to_string(),
                    config: "mistral-embed/passage/float32".to_string(),
                }],
            )
            .unwrap();
        assert_eq!(deleted, 1);
        assert_eq!(store.count_rows(4).unwrap(), 1);
        // Deletes-only flush still optimizes + tags.
        let receipt = store
            .optimize_and_tag(&tag("load-ffff", 1))
            .unwrap()
            .unwrap();
        assert_eq!(receipt.rows_written, 0);
        assert!(receipt.optimized);
        assert_eq!(store.list_tags(4).unwrap().len(), 2);
        // Deleting a missing key deletes nothing, errors nothing.
        let deleted = store
            .delete_rows(
                4,
                &[DeleteKey {
                    chunk_id: "nope".to_string(),
                    model: "mistral-embed".to_string(),
                    config: "mistral-embed/passage/float32".to_string(),
                }],
            )
            .unwrap();
        assert_eq!(deleted, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dims_tables_are_separate() {
        let dir = tmpdir("dims");
        let store = LanceStore::open(&dir).unwrap();
        store
            .load_batch(&tag("load-1111", 0), &[row("c1", 1.0)])
            .unwrap();
        let mut tag8 = tag("load-1111", 0);
        tag8.dims = 8;
        store
            .load_batch(
                &tag8,
                &[LanceRow {
                    chunk_id: "g1".to_string(),
                    vector: vec![1.0; 8],
                    model: "gemini-embedding-001".to_string(),
                    config: "gemini-embedding-001/passage/float32".to_string(),
                }],
            )
            .unwrap();
        assert_eq!(store.count_rows(4).unwrap(), 1);
        assert_eq!(store.count_rows(8).unwrap(), 1);
        assert_eq!(store.count_rows(16).unwrap(), 0);
        let hits = store.query_nearest(8, &[1.0; 8], 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].row.chunk_id, "g1");
        // Same tag name, different tables: independent tags.
        assert_eq!(store.list_tags(4).unwrap().len(), 1);
        assert_eq!(store.list_tags(8).unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bad_rows_fail_closed_before_any_write() {
        let dir = tmpdir("badrows");
        let store = LanceStore::open(&dir).unwrap();
        // Wrong width.
        let err = store
            .load_batch(
                &tag("load-2222", 0),
                &[LanceRow {
                    chunk_id: "c1".to_string(),
                    vector: vec![1.0, 2.0],
                    model: "mistral-embed".to_string(),
                    config: "mistral-embed/passage/float32".to_string(),
                }],
            )
            .unwrap_err();
        assert!(matches!(err, LanceError::DimsMismatch { .. }));
        // Non-finite component.
        let err = store
            .load_batch(
                &tag("load-2222", 0),
                &[LanceRow {
                    chunk_id: "c1".to_string(),
                    vector: vec![1.0, f32::NAN, 0.0, 0.0],
                    model: "mistral-embed".to_string(),
                    config: "mistral-embed/passage/float32".to_string(),
                }],
            )
            .unwrap_err();
        assert!(matches!(err, LanceError::NonFiniteVector { .. }));
        // Nothing was written, no table exists, no optimize ran.
        assert_eq!(store.count_rows(4).unwrap(), 0);
        assert_eq!(store.optimize_runs(), 0);
        assert!(matches!(
            store.list_tags(4),
            Err(LanceError::TableMissing { .. })
        ));
        // Bad queries fail closed too.
        assert!(matches!(
            store.query_nearest(4, &[1.0, 2.0], 5),
            Err(LanceError::QueryDimsMismatch { .. })
        ));
        assert!(matches!(
            store.query_nearest(4, &[1.0, f32::INFINITY, 0.0, 0.0], 5),
            Err(LanceError::QueryNonFinite { .. })
        ));
        assert!(matches!(
            store.load_batch(
                &BatchTag {
                    dims: 0,
                    ..tag("load-2222", 0)
                },
                &[row("c1", 1.0)]
            ),
            Err(LanceError::InvalidDims { .. })
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_on_never_written_tables_answer_empty() {
        let dir = tmpdir("empty");
        let store = LanceStore::open(&dir).unwrap();
        assert_eq!(
            store
                .query_nearest(4, &[1.0, 0.0, 0.0, 0.0], 5)
                .unwrap()
                .len(),
            0
        );
        assert_eq!(store.scan_all(4).unwrap().len(), 0);
        assert_eq!(store.count_rows(4).unwrap(), 0);
        assert_eq!(
            store
                .delete_rows(
                    4,
                    &[DeleteKey {
                        chunk_id: "c".to_string(),
                        model: "m".to_string(),
                        config: "c".to_string(),
                    }]
                )
                .unwrap(),
            0
        );
        assert!(store
            .optimize_and_tag(&tag("load-3333", 0))
            .unwrap()
            .is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tag_names_are_sanitized() {
        let mut t = tag("load-xyz", 3);
        assert_eq!(t.tag_name(), "load-xyz-b3");
        t.run_id = "weird/run:id with spaces".to_string();
        assert_eq!(t.tag_name(), "weird-run-id-with-spaces-b3");
        t.run_id = String::new();
        assert_eq!(t.tag_name(), "run-b3");
    }

    #[test]
    fn empty_run_id_fails_closed_before_any_write() {
        let dir = tmpdir("emptyrun");
        let store = LanceStore::open(&dir).unwrap();
        let err = store
            .load_batch(
                &BatchTag {
                    run_id: String::new(),
                    batch_index: 0,
                    dims: 4,
                },
                &[row("c1", 1.0)],
            )
            .unwrap_err();
        assert!(matches!(err, LanceError::EmptyRunId));
        // Nothing was written, no table exists, no optimize ran.
        assert_eq!(store.count_rows(4).unwrap(), 0);
        assert_eq!(store.optimize_runs(), 0);
        // Whitespace-only run ids fail the same way.
        let err = store
            .load_batch(
                &BatchTag {
                    run_id: "   ".to_string(),
                    batch_index: 0,
                    dims: 4,
                },
                &[row("c1", 1.0)],
            )
            .unwrap_err();
        assert!(matches!(err, LanceError::EmptyRunId));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn query_hits_are_deterministically_ordered() {
        let dir = tmpdir("order");
        let store = LanceStore::open(&dir).unwrap();
        // c2 written first, but c1 ties it at distance 1 from the
        // origin — the tie breaks by chunk id, not engine order.
        store
            .load_batch(
                &tag("load-ord", 0),
                &[
                    row("c2", 1.0),
                    LanceRow {
                        chunk_id: "c1".to_string(),
                        vector: vec![0.0, 1.0, 0.0, 0.0],
                        model: "mistral-embed".to_string(),
                        config: "mistral-embed/passage/float32".to_string(),
                    },
                ],
            )
            .unwrap();
        let hits = store.query_nearest(4, &[0.0, 0.0, 0.0, 0.0], 5).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].row.chunk_id, "c1");
        assert_eq!(hits[1].row.chunk_id, "c2");
        assert_eq!(hits[0].distance, 1.0);
        assert_eq!(hits[1].distance, 1.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn table_names_follow_dims() {
        assert_eq!(table_name_for_dims(384), "embeddings_d384");
        assert_eq!(table_name_for_dims(3072), "embeddings_d3072");
    }
}
