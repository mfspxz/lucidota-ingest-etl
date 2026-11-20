//! Error type for `etl-retrieve`.
//!
//! Every variant carries a suggested fix (B3): the CLI prints
//! `Error: ...` followed by `Fix: ...`, so a failed retrieve always
//! names the next step. No error text ever embeds a secret: the
//! query vector is never printed, and DB paths are the operator's
//! own paths, not credentials.

use std::path::PathBuf;
use thiserror::Error;

/// Failures of hybrid retrieval. All fail closed: a bad vector, a
/// dimension mismatch, or a corrupt stored blob is an error, never
/// a silently degraded result — except the documented brute-force
/// fallback, which is exact, not degraded.
#[derive(Debug, Error)]
pub enum RetrieveError {
    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),

    #[error("I/O error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid JSON in {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("vector file {path} is {bytes} bytes, over the {limit}-byte cap")]
    VectorFileTooLarge {
        path: PathBuf,
        bytes: u64,
        limit: u64,
    },

    #[error("query vector file {path} must contain a JSON array of numbers")]
    VectorFileNotArray { path: PathBuf },

    #[error("query vector is empty")]
    EmptyQueryVector,

    #[error("query vector contains a non-finite value at position {position}")]
    NonFiniteQueryVector { position: usize },

    #[error(
        "query vector has {got} dimensions, but the {model}/{config} index has {expected}"
    )]
    DimensionMismatch {
        got: usize,
        expected: usize,
        model: String,
        config: String,
    },

    #[error("no chunks in the database: {db}")]
    NoChunks { db: PathBuf },

    #[error("no embeddings match model={model:?} config={config:?}")]
    NoEmbeddings {
        model: Option<String>,
        config: Option<String>,
    },

    #[error(
        "embedding rows for {model}/{config} disagree on dimensions: found {found:?}"
    )]
    MixedDimensions {
        model: String,
        config: String,
        found: Vec<i64>,
    },

    #[error("stored embedding for chunk {chunk_id} is {bytes} bytes, not {expected} (dims {dims} x f32)")]
    BadStoredVector {
        chunk_id: String,
        bytes: usize,
        expected: usize,
        dims: usize,
    },

    #[error("stored embedding for chunk {chunk_id} contains a non-finite value at position {position}")]
    NonFiniteStoredVector { chunk_id: String, position: usize },

    #[error("sqlite-vec extension did not load: vec_version() failed: {0}")]
    VecExtensionMissing(String),

    #[error("sqlite-vec version mismatch: expected {expected}, got {got}")]
    VecVersionMismatch { expected: String, got: String },

    #[error("the canonical DB is refused (denylist): {0}")]
    CanonicalDbRefused(PathBuf),

    #[error("database file does not exist: {0}")]
    DbMissing(PathBuf),

    #[error("failed to serialize index fingerprint: {0}")]
    FingerprintSerialize(#[from] serde_json::Error),

    #[error("query text is empty after trimming")]
    EmptyQuery,

    /// Local reranking failed (E4): missing model, wrong
    /// checkpoint, or a bad forward pass. Retrieval without
    /// `--rerank` never produces this variant.
    #[error("rerank failed: {0}")]
    Rerank(#[from] etl_rerank::RerankError),
}

impl RetrieveError {
    /// The suggested fix, printed after the error by the CLI (B3).
    /// Every variant names a concrete next step.
    pub fn fix(&self) -> &'static str {
        match self {
            Self::Db(_) => "check the DB path opens in sqlite3 and the chunks/embeddings tables exist",
            Self::Io { .. } => "check the path exists and is readable",
            Self::Json { .. } => "the vector file must be a JSON array of numbers, e.g. [0.1, 0.2, 0.3]",
            Self::VectorFileTooLarge { .. } => "embed the query with the same model as the index and pass that file",
            Self::VectorFileNotArray { .. } => "write the query embedding as a JSON array of numbers",
            Self::EmptyQueryVector => "pass a non-empty embedding vector",
            Self::NonFiniteQueryVector { .. } => "re-embed the query; the vector must be all finite floats",
            Self::DimensionMismatch { .. } => "embed the query with the indexed model, or pass --model/--config for the model the vector came from",
            Self::NoChunks { .. } => "run an ingest/load first — retrieval needs chunks in the DB",
            Self::NoEmbeddings { .. } => "pass --model/--config matching loaded embeddings, or load embeddings first",
            Self::MixedDimensions { .. } => "reload the embeddings for that model/config with one dimension; mixed dims cannot be indexed",
            Self::BadStoredVector { .. } => "reload that chunk's embedding — the stored blob is corrupt",
            Self::NonFiniteStoredVector { .. } => "reload that chunk's embedding — the stored vector has a NaN/Inf",
            Self::VecExtensionMissing(_) => "rebuild etl-retrieve: the sqlite-vec extension is statically linked and must load",
            Self::VecVersionMismatch { .. } => "rebuild against the pinned sqlite-vec 0.1.9 — the loaded extension is the wrong version",
            Self::FingerprintSerialize(_) => "retry the rebuild; if it repeats, drop the retrieve_index_meta table and rebuild the indexes",
            Self::CanonicalDbRefused(_) => "retrieve against a working copy, never the canonical DB",
            Self::DbMissing(_) => "pass --db pointing at an existing chunks/embeddings SQLite DB",
            Self::EmptyQuery => "pass a non-empty --query",
            // The rerank fix line names the exact fetch command
            // for the pinned artifact (see etl-rerank/MODEL.md).
            Self::Rerank(e) => e.fix(),
        }
    }
}
