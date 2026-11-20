//! Hybrid search: FTS5 BM25 leg + vector KNN leg, fused by
//! Reciprocal Rank Fusion.
//!
//! The two legs rank the same chunks on incompatible scales (BM25
//! scores vs L2 distances), so fusion is rank-based, not
//! score-based — RRF (Cormack, Clarke & Büttcher, SIGIR 2009):
//! each chunk scores `Σ 1/(k + rank)` over the lists it appears in,
//! ranks 1-based, `k = 60` ([`RRF_K`]). A chunk in both lists beats
//! a chunk in one; a chunk in neither is not returned. R5 §6 is the
//! evidence: hybrid beats either leg alone on proper-noun-dense
//! corpora, and this crate's fixture test proves it on purpose-built
//! data.
//!
//! Vector leg routing (the fallback contract):
//!
//! - vec0 index Ready and no `--force-fallback` → KNN via the index.
//! - index Missing or Stale, or `--force-fallback` → exact
//!   brute-force scan over the `embeddings` source rows. Same
//!   metric (L2), same ordering (distance, then chunk_id) — the
//!   fallback==index test pins identical ordered results.
//! - no query vector supplied → the vector leg is skipped and the
//!   result is FTS-only; `vec_via` says so in the meta.
//!
//! The FTS leg has no brute-force equivalent (a LIKE scan is not
//! BM25), so a missing/stale FTS index is rebuilt instead — see
//! [`crate::index::ensure_fts_index`].
//!
//! Rerank (E4): with [`RetrieveOptions::rerank`] set, the fused
//! top-N is re-scored by the local cross-encoder
//! ([`RerankOptions`], [`rerank_stage`]) and the reranked set IS
//! the result. Without it, retrieval is the E1 fusion exactly.

use crate::error::RetrieveError;
use crate::index::{
    check_vec_version, ensure_fts_index, rebuild_all, resolve_selection,
    vec_index_status, EmbeddingSelection, VecIndexStatus,
};
use crate::vector::{l2_distance, pack_f32_le, unpack_f32_le};
use etl_rerank::{
    capped_result_len, clamp_rerank_top, effective_top_n, sort_reranked, RerankedHit, Reranker,
};
use rusqlite::{params, Connection};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// RRF fusion constant (Cormack, Clarke & Büttcher, SIGIR 2009;
/// R5 §6). Standard, untuned, the default in LanceDB /
/// Elasticsearch / Qdrant. Named, not magic: every fusion in this
/// crate goes through [`rrf_score`].
pub const RRF_K: f64 = 60.0;

/// RRF score for a chunk appearing at the given 1-based ranks.
/// `rrf_score(&[1, 1]) = 2/61`; `rrf_score(&[1]) = 1/61`.
pub fn rrf_score(ranks: &[u32]) -> f64 {
    ranks.iter().map(|r| 1.0 / (RRF_K + *r as f64)).sum()
}

/// One hit from one leg: chunk id, 1-based rank in that leg, and
/// the leg's raw score (BM25 — lower is better — or L2 distance —
/// lower is better).
#[derive(Debug, Clone, PartialEq)]
pub struct RankedHit {
    pub chunk_id: String,
    pub rank: u32,
    pub score: f64,
}

/// One fused hit: the chunk, its RRF score, where each leg ranked
/// it (None = the leg did not return it), and the source text.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FusedHit {
    pub chunk_id: String,
    pub rrf_score: f64,
    /// Cross-encoder logit (higher = more relevant), present only
    /// when `--rerank` ran. Skipped in JSON when absent, so the
    /// unreranked output is byte-identical to E1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rerank_score: Option<f64>,
    pub fts_rank: Option<u32>,
    pub vec_rank: Option<u32>,
    /// Raw BM25 score (lower = more relevant). None if the FTS leg
    /// did not return this chunk.
    pub fts_score: Option<f64>,
    /// Raw L2 distance (lower = nearer). None if the vector leg did
    /// not return this chunk.
    pub vec_distance: Option<f64>,
    /// Which legs returned this chunk: "fts", "vec", or both.
    pub sources: Vec<&'static str>,
    /// First 280 chars of the chunk text, if fetched.
    pub text_excerpt: Option<String>,
    /// Full chunk text length in chars, if fetched.
    pub text_len: Option<usize>,
}

/// How the vector leg was served — reported in the meta of every
/// result, so a fallback is visible, never silent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum VecVia {
    /// KNN through the vec0 shadow index.
    Index,
    /// Exact brute-force scan over `embeddings` (index missing or
    /// stale, or `--force-fallback`).
    BruteForce,
    /// No vector leg ran (no query vector, or no embeddings).
    Unavailable,
}

/// Per-run retrieval metadata, printed alongside the hits.
#[derive(Debug, Clone, Serialize)]
pub struct RetrievalMeta {
    pub query: String,
    pub limit: usize,
    pub candidates: usize,
    /// Hits returned by the FTS leg (before fusion).
    pub fts_hits: usize,
    /// Hits returned by the vector leg (before fusion).
    pub vec_hits: usize,
    pub vec_via: VecVia,
    /// True when the vec index existed but was stale (the reason a
    /// brute-force run happened, when it did).
    pub vec_index_stale: bool,
    /// True when `--rebuild` rebuilt the indexes before searching.
    pub rebuilt: bool,
    /// The (model, config, dimensions) the vector leg used, if any.
    pub selection: Option<EmbeddingSelection>,
    /// The sqlite-vec version that actually served this run.
    pub vec_version: String,
    /// The RRF constant, recorded so the fusion is reproducible
    /// from the output alone.
    pub rrf_k: f64,
    /// Model id of the reranker that scored this run (the pinned
    /// id, or `local:model.safetensors@sha256:<prefix>` for an
    /// unpinned checkpoint). None when `--rerank` was not passed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reranker_model: Option<String>,
    /// sha256 of the loaded `model.safetensors` (64 hex chars).
    /// None when `--rerank` was not passed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reranker_sha256: Option<String>,
    /// Effective `--rerank-top` after clamping (1..=200).
    /// None when `--rerank` was not passed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rerank_top: Option<usize>,
    /// (query, document) pairs actually scored (<= rerank_top,
    /// capped at the fused candidates). None when `--rerank` was
    /// not passed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rerank_pairs: Option<usize>,
    /// Longest tokenized pair in the batch. None when `--rerank`
    /// was not passed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rerank_max_tokens: Option<usize>,
    /// Tokenization wall time, ms. None when `--rerank` was not
    /// passed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rerank_encode_ms: Option<f64>,
    /// Candle forward wall time for the single batch run,
    /// milliseconds. None when `--rerank` was not passed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rerank_infer_ms: Option<f64>,
}

/// The full hybrid result: fused hits (best first) + meta.
#[derive(Debug, Clone, Serialize)]
pub struct HybridResult {
    pub meta: RetrievalMeta,
    pub results: Vec<FusedHit>,
}

/// Options for the rerank stage (E4). `None` on
/// [`RetrieveOptions::rerank`] means no reranking: the result is
/// the RRF fusion, byte-identical to E1.
#[derive(Debug, Clone)]
pub struct RerankOptions {
    /// Local model directory (`config.json` +
    /// `model.safetensors` + `tokenizer.json`), already on disk.
    /// The crate never downloads weights.
    pub model_path: PathBuf,
    /// Candidates to re-score (clamped to 1..=200 by
    /// [`etl_rerank::clamp_rerank_top`]; default 50).
    pub top_n: usize,
    /// Max (query, document) pair length in tokens (clamped to
    /// 8..=8192 by the reranker; default 512).
    pub max_len: usize,
}

/// Options for one hybrid retrieve. The query vector is `Option`:
/// without it the result is FTS-only.
#[derive(Debug, Clone)]
pub struct RetrieveOptions {
    pub query: String,
    pub query_vector: Option<Vec<f32>>,
    pub limit: usize,
    pub candidates: usize,
    pub model: Option<String>,
    pub config: Option<String>,
    /// Rebuild both shadow indexes from source before searching.
    pub rebuild: bool,
    /// Force the brute-force vector scan even when the index is
    /// Ready (verification path; the fallback==index test uses it).
    pub force_fallback: bool,
    /// Rerank the fused top-N with the local cross-encoder.
    /// None means no reranking (E1 output, byte-identical).
    pub rerank: Option<RerankOptions>,
}

/// Fuse two ranked lists by RRF. Pure function — no DB, no I/O —
/// so the fusion math is pinned by unit test, not by fixture.
/// Ties on RRF score break by chunk_id ascending (deterministic).
pub fn fuse(fts: &[RankedHit], vec: &[RankedHit]) -> Vec<FusedHit> {
    let mut acc: BTreeMap<String, (Vec<u32>, Option<u32>, Option<u32>, Option<f64>, Option<f64>)> =
        BTreeMap::new();
    for h in fts {
        let e = acc.entry(h.chunk_id.clone()).or_default();
        e.0.push(h.rank);
        e.1 = Some(h.rank);
        e.3 = Some(h.score);
    }
    for h in vec {
        let e = acc.entry(h.chunk_id.clone()).or_default();
        e.0.push(h.rank);
        e.2 = Some(h.rank);
        e.4 = Some(h.score);
    }
    let mut out: Vec<FusedHit> = acc
        .into_iter()
        .map(|(chunk_id, (ranks, fts_rank, vec_rank, fts_score, vec_distance))| {
            let mut sources = Vec::new();
            if fts_rank.is_some() {
                sources.push("fts");
            }
            if vec_rank.is_some() {
                sources.push("vec");
            }
            FusedHit {
                chunk_id,
                rrf_score: rrf_score(&ranks),
                rerank_score: None,
                fts_rank,
                vec_rank,
                fts_score,
                vec_distance,
                sources,
                text_excerpt: None,
                text_len: None,
            }
        })
        .collect();
    out.sort_by(|a, b| {
        b.rrf_score
            .partial_cmp(&a.rrf_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.chunk_id.cmp(&b.chunk_id))
    });
    out
}

/// Turn free query text into a safe FTS5 MATCH expression. Each
/// whitespace term is stripped to alphanumeric characters (FTS5
/// special characters — quotes, `*`, `(`, `:`, `^`, `-`, `+`, `|`,
/// `<`, `>`, `=`, `~`, `/` — can never reach the parser), wrapped
/// in double quotes, and joined with OR: the FTS leg is
/// recall-oriented; RRF re-ranks. Returns None when no term
/// survives (the FTS leg then returns nothing).
pub fn sanitize_fts_query(query: &str) -> Option<String> {
    let terms: Vec<String> = query
        .split_whitespace()
        .map(|t| t.chars().filter(|c| c.is_alphanumeric()).collect::<String>())
        .filter(|t| !t.is_empty())
        .collect();
    if terms.is_empty() {
        return None;
    }
    Some(
        terms
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(" OR "),
    )
}

/// FTS5 BM25 leg: top `limit` chunks by BM25 (ascending), ties by
/// chunk_id. Empty when the query sanitizes to nothing.
pub fn search_fts(
    conn: &Connection,
    query: &str,
    limit: usize,
) -> Result<Vec<RankedHit>, RetrieveError> {
    let Some(match_expr) = sanitize_fts_query(query) else {
        return Ok(Vec::new());
    };
    let mut stmt = conn.prepare(
        "SELECT chunk_id, bm25(chunks_fts) AS s FROM chunks_fts \
         WHERE chunks_fts MATCH ?1 ORDER BY s ASC, chunk_id ASC LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![match_expr, limit as i64], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
    })?;
    let mut out = Vec::new();
    for (i, row) in rows.enumerate() {
        let (chunk_id, score) = row?;
        out.push(RankedHit {
            chunk_id,
            rank: (i + 1) as u32,
            score,
        });
    }
    Ok(out)
}

/// Vector leg via the vec0 shadow index: KNN by L2 distance.
/// sqlite-vec 0.1.9 allows ONLY a single `ORDER BY distance` on a
/// KNN query — no secondary key — so the deterministic tie-break
/// (distance, then chunk_id) is applied here in Rust after the
/// fetch, exactly as the brute-force leg sorts. One documented
/// edge: if more rows tie at the cutoff distance than `limit`
/// allows, the index leg's choice among the tied rows follows
/// SQLite's scan order (rowid = insertion = chunk_id order, since
/// rebuilds insert chunk_id ascending), while the brute-force leg
/// takes them by chunk_id — the two legs can then differ on WHICH
/// tied row survives the cutoff. The fallback==index test pins
/// equality on data with no ties at the cutoff; exact float ties
/// at a cutoff are otherwise measure-zero (identical embeddings).
pub fn search_vec_index(
    conn: &Connection,
    query_vec: &[f32],
    limit: usize,
) -> Result<Vec<RankedHit>, RetrieveError> {
    let mut stmt = conn.prepare(
        "SELECT chunk_id, distance FROM chunks_vec \
         WHERE embedding MATCH ?1 ORDER BY distance LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![pack_f32_le(query_vec), limit as i64], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
    })?;
    let mut scored: Vec<(String, f64)> = Vec::new();
    for row in rows {
        scored.push(row?);
    }
    // Deterministic tie-break, same rule as the brute-force leg.
    scored.sort_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    Ok(scored
        .into_iter()
        .enumerate()
        .map(|(i, (chunk_id, score))| RankedHit {
            chunk_id,
            rank: (i + 1) as u32,
            score,
        })
        .collect())
}

/// Vector leg by exact brute-force scan over the `embeddings`
/// source rows: same metric (L2), same ordering (distance, then
/// chunk_id) as the index leg. Every stored blob is validated
/// (length + finite) as it is read — a corrupt row fails the scan
/// naming the chunk, matching the rebuild-time validation.
pub fn search_vec_bruteforce(
    conn: &Connection,
    sel: &EmbeddingSelection,
    query_vec: &[f32],
    limit: usize,
) -> Result<Vec<RankedHit>, RetrieveError> {
    let mut stmt = conn.prepare(
        "SELECT chunk_id, vector FROM embeddings WHERE model = ?1 AND config = ?2",
    )?;
    let rows = stmt.query_map(params![sel.model, sel.config], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
    })?;
    let mut scored: Vec<(String, f32)> = Vec::new();
    for row in rows {
        let (chunk_id, blob) = row?;
        let v = unpack_f32_le(&blob, sel.dimensions, &chunk_id)?;
        scored.push((chunk_id, l2_distance(query_vec, &v)));
    }
    scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    Ok(scored
        .into_iter()
        .take(limit)
        .enumerate()
        .map(|(i, (chunk_id, score))| RankedHit {
            chunk_id,
            rank: (i + 1) as u32,
            score: score as f64,
        })
        .collect())
}

const EXCERPT_CHARS: usize = 280;

/// Attach text excerpts to the fused hits, one IN query.
fn attach_texts(conn: &Connection, hits: &mut [FusedHit]) -> Result<(), RetrieveError> {
    if hits.is_empty() {
        return Ok(());
    }
    let placeholders = std::iter::repeat_n("?", hits.len())
        .collect::<Vec<_>>()
        .join(", ");
    let mut stmt = conn.prepare(&format!(
        "SELECT id, text FROM chunks WHERE id IN ({placeholders})"
    ))?;
    let ids: Vec<&str> = hits.iter().map(|h| h.chunk_id.as_str()).collect();
    let rows = stmt.query_map(
        rusqlite::params_from_iter(ids.iter().map(|s| s as &dyn rusqlite::types::ToSql)),
        |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
    )?;
    let mut texts: BTreeMap<String, String> = BTreeMap::new();
    for row in rows {
        let (id, text) = row?;
        texts.insert(id, text);
    }
    for h in hits.iter_mut() {
        if let Some(text) = texts.get(&h.chunk_id) {
            h.text_len = Some(text.chars().count());
            h.text_excerpt = Some(text.chars().take(EXCERPT_CHARS).collect());
        }
    }
    Ok(())
}

/// Fetch the FULL text of the given hits (one IN query), for the
/// reranker: it scores (query, document) pairs on the whole chunk,
/// not the 280-char excerpt [`attach_texts`] keeps. A chunk with
/// no row scores its empty text (a fused chunk id always has a
/// row in a consistent DB — the FTS leg read it — but a missing
/// row must not fail the run).
fn fetch_full_texts(
    conn: &Connection,
    hits: &[FusedHit],
) -> Result<BTreeMap<String, String>, RetrieveError> {
    let mut texts: BTreeMap<String, String> = BTreeMap::new();
    if hits.is_empty() {
        return Ok(texts);
    }
    let placeholders = std::iter::repeat_n("?", hits.len())
        .collect::<Vec<_>>()
        .join(", ");
    let mut stmt = conn.prepare(&format!(
        "SELECT id, text FROM chunks WHERE id IN ({placeholders})"
    ))?;
    let ids: Vec<&str> = hits.iter().map(|h| h.chunk_id.as_str()).collect();
    let rows = stmt.query_map(
        rusqlite::params_from_iter(ids.iter().map(|s| s as &dyn rusqlite::types::ToSql)),
        |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
    )?;
    for row in rows {
        let (id, text) = row?;
        texts.insert(id, text);
    }
    Ok(texts)
}

/// Provenance the rerank stage reports in the result meta.
struct RerankMeta {
    model_id: String,
    model_sha256: String,
    top_n: usize,
    pairs: usize,
    max_tokens: usize,
    encode_ms: f64,
    infer_ms: f64,
}

/// Re-score the fused hits with the local cross-encoder (E4).
/// The reranked set IS the result: the top `top_n` fused hits
/// (RRF order) are scored, re-sorted by rerank score, and the
/// result is capped at `--limit` WITHIN that set — unranked
/// candidates never come back in.
///
/// The vendored factory units are the single authority for the
/// four decisions: [`clamp_rerank_top`] bounds the request,
/// [`effective_top_n`] caps the scored pairs at the candidates
/// actually fused, [`capped_result_len`] caps the returned hits
/// at `--limit`, and [`sort_reranked`] orders the scored hits
/// (rerank desc, RRF desc, chunk_id asc) via [`RerankedHit`]
/// keys — this stage never re-implements the comparator.
///
/// Fails closed: a missing model, a wrong checkpoint, or a bad
/// forward pass is an error, never a silently unranked result.
/// An empty candidate set scores empty (no forward pass, no
/// error) — but the model is still loaded first, so `--rerank`
/// with no model fails closed even on an empty result.
fn rerank_stage(
    conn: &Connection,
    query: &str,
    hits: &mut Vec<FusedHit>,
    opts: &RerankOptions,
    limit: usize,
) -> Result<RerankMeta, RetrieveError> {
    let top_n = clamp_rerank_top(opts.top_n);
    let pairs = effective_top_n(top_n, hits.len());
    hits.truncate(pairs);
    let mut reranker = Reranker::load(&opts.model_path, opts.max_len)?;
    let texts = fetch_full_texts(conn, hits)?;
    let docs: Vec<&str> = hits
        .iter()
        .map(|h| texts.get(&h.chunk_id).map(String::as_str).unwrap_or(""))
        .collect();
    let batch = reranker.score_pairs(query, &docs)?;
    for (hit, score) in hits.iter_mut().zip(batch.scores.iter()) {
        hit.rerank_score = Some(*score as f64);
    }
    let mut keys: Vec<RerankedHit> = hits
        .iter()
        .zip(batch.scores.iter())
        .map(|(h, s)| RerankedHit {
            chunk_id: h.chunk_id.clone(),
            rerank_score: *s as f64,
            rrf_score: h.rrf_score,
        })
        .collect();
    sort_reranked(&mut keys);
    let order: BTreeMap<&str, usize> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| (k.chunk_id.as_str(), i))
        .collect();
    hits.sort_by_key(|h| {
        order
            .get(h.chunk_id.as_str())
            .copied()
            .unwrap_or(usize::MAX)
    });
    hits.truncate(capped_result_len(pairs, limit));
    Ok(RerankMeta {
        model_id: reranker.model_id().to_string(),
        model_sha256: reranker.model_sha256().to_string(),
        top_n,
        pairs,
        max_tokens: batch.max_tokens,
        encode_ms: batch.encode_ms,
        infer_ms: batch.infer_ms,
    })
}

/// Run one hybrid retrieve against the DB at `db_path`.
///
/// - Refuses the canonical DB (denylist) and a missing file.
/// - Loads the statically linked sqlite-vec extension and pins its
///   version before opening the connection.
/// - Rebuilds when `--rebuild` was passed; otherwise ensures the
///   FTS index (rebuild if stale) and routes the vector leg by
///   index status (Ready → index, Missing/Stale → brute force).
/// - Writes ONLY shadow tables (`chunks_fts`, `chunks_vec`,
///   `retrieve_index_meta`); `chunks` and `embeddings` are never
///   written.
/// - With `opts.rerank`, the fused top-N is re-scored by the
///   local cross-encoder ([`rerank_stage`]); without it the
///   result is the E1 RRF fusion, byte-identical.
pub fn retrieve(db_path: &Path, opts: &RetrieveOptions) -> Result<HybridResult, RetrieveError> {
    if etl_load_embeddings::is_canonical_db(db_path) {
        return Err(RetrieveError::CanonicalDbRefused(db_path.to_path_buf()));
    }
    if !db_path.exists() {
        return Err(RetrieveError::DbMissing(db_path.to_path_buf()));
    }
    if opts.query.trim().is_empty() {
        return Err(RetrieveError::EmptyQuery);
    }
    crate::load_vec_extension();
    let mut conn = Connection::open(db_path)?;
    conn.busy_timeout(std::time::Duration::from_secs(30))?;
    let vec_version = check_vec_version(&conn)?;

    let chunks_count: i64 =
        conn.query_row("SELECT count(*) FROM chunks", [], |r| r.get(0))?;
    if chunks_count == 0 {
        return Err(RetrieveError::NoChunks {
            db: db_path.to_path_buf(),
        });
    }

    // Selection is needed for the vector leg and for --rebuild.
    // When the operator asked for neither, no-embeddings is fine
    // (FTS-only over a chunks-only DB).
    let wants_vector = opts.query_vector.is_some();
    let mut selection: Option<EmbeddingSelection> = None;
    if wants_vector || opts.rebuild {
        match resolve_selection(
            &conn,
            opts.model.as_deref(),
            opts.config.as_deref(),
        ) {
            Ok(sel) => selection = Some(sel),
            Err(RetrieveError::NoEmbeddings { .. }) if !wants_vector => {
                // --rebuild on a chunks-only DB: rebuild FTS only.
                selection = None;
            }
            Err(e) => return Err(e),
        }
    }

    let mut rebuilt = false;
    if opts.rebuild {
        rebuild_all(&mut conn, selection.as_ref())?;
        rebuilt = true;
    }
    ensure_fts_index(&mut conn)?;

    // FTS leg (always runs; sanitizes to empty -> no hits).
    let fts_hits = search_fts(&conn, &opts.query, opts.candidates)?;

    // Vector leg (only with a query vector).
    let (vec_hits, vec_via, vec_stale) = match (&opts.query_vector, &selection) {
        (Some(q), Some(sel)) => {
            if q.len() != sel.dimensions {
                return Err(RetrieveError::DimensionMismatch {
                    got: q.len(),
                    expected: sel.dimensions,
                    model: sel.model.clone(),
                    config: sel.config.clone(),
                });
            }
            let status = vec_index_status(&conn, sel)?;
            let stale = status == VecIndexStatus::Stale;
            if status == VecIndexStatus::Ready && !opts.force_fallback {
                (
                    search_vec_index(&conn, q, opts.candidates)?,
                    VecVia::Index,
                    stale,
                )
            } else {
                (
                    search_vec_bruteforce(&conn, sel, q, opts.candidates)?,
                    VecVia::BruteForce,
                    stale,
                )
            }
        }
        (Some(_), None) => {
            // Unreachable: wants_vector forces selection resolution,
            // and NoEmbeddings propagates — but fail closed anyway.
            return Err(RetrieveError::NoEmbeddings {
                model: opts.model.clone(),
                config: opts.config.clone(),
            });
        }
        (None, _) => (Vec::new(), VecVia::Unavailable, false),
    };

    let mut fused = fuse(&fts_hits, &vec_hits);
    // Without --rerank this is the E1 path exactly: truncate to
    // --limit, attach excerpts, no rerank key anywhere in the
    // output (all rerank meta fields are skip-if-None).
    let rerank_meta = match &opts.rerank {
        Some(ro) => {
            let meta = rerank_stage(&conn, &opts.query, &mut fused, ro, opts.limit)?;
            Some(meta)
        }
        None => {
            fused.truncate(opts.limit);
            None
        }
    };
    attach_texts(&conn, &mut fused)?;

    Ok(HybridResult {
        meta: RetrievalMeta {
            query: opts.query.clone(),
            limit: opts.limit,
            candidates: opts.candidates,
            fts_hits: fts_hits.len(),
            vec_hits: vec_hits.len(),
            vec_via,
            vec_index_stale: vec_stale,
            rebuilt,
            selection,
            vec_version,
            rrf_k: RRF_K,
            reranker_model: rerank_meta.as_ref().map(|m| m.model_id.clone()),
            reranker_sha256: rerank_meta.as_ref().map(|m| m.model_sha256.clone()),
            rerank_top: rerank_meta.as_ref().map(|m| m.top_n),
            rerank_pairs: rerank_meta.as_ref().map(|m| m.pairs),
            rerank_max_tokens: rerank_meta.as_ref().map(|m| m.max_tokens),
            rerank_encode_ms: rerank_meta.as_ref().map(|m| m.encode_ms),
            rerank_infer_ms: rerank_meta.as_ref().map(|m| m.infer_ms),
        },
        results: fused,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_math_pinned() {
        // 1/(60+1), exact to float print precision.
        assert!((rrf_score(&[1]) - 1.0 / 61.0).abs() < 1e-15);
        assert!((rrf_score(&[1, 1]) - 2.0 / 61.0).abs() < 1e-15);
        assert!((rrf_score(&[2]) - 1.0 / 62.0).abs() < 1e-15);
        assert!((rrf_score(&[1, 2]) - (1.0 / 61.0 + 1.0 / 62.0)).abs() < 1e-15);
        // In both lists at rank 1 beats rank 1 in one list alone.
        assert!(rrf_score(&[1, 1]) > rrf_score(&[1]));
        // In both lists at rank 2 beats rank 1 in one list alone
        // (2/62 > 1/61): appearing in both legs is worth more than
        // a single top rank.
        assert!(rrf_score(&[2, 2]) > rrf_score(&[1]));
        assert_eq!(RRF_K, 60.0);
    }

    #[test]
    fn fuse_both_lists_win_and_ties_break_by_id() {
        let fts = vec![
            RankedHit { chunk_id: "a".into(), rank: 1, score: -1.0 },
            RankedHit { chunk_id: "b".into(), rank: 2, score: -0.5 },
        ];
        let vec = vec![
            RankedHit { chunk_id: "b".into(), rank: 1, score: 0.1 },
            RankedHit { chunk_id: "c".into(), rank: 2, score: 0.2 },
        ];
        let fused = fuse(&fts, &vec);
        // b is in both lists: top. a (fts 1) and c (vec 2): a wins.
        assert_eq!(fused[0].chunk_id, "b");
        assert_eq!(fused[0].sources, vec!["fts", "vec"]);
        assert_eq!(fused[1].chunk_id, "a");
        assert_eq!(fused[2].chunk_id, "c");
        assert!((fused[0].rrf_score - (1.0 / 62.0 + 1.0 / 61.0)).abs() < 1e-15);
    }

    #[test]
    fn fuse_empty_legs() {
        assert!(fuse(&[], &[]).is_empty());
        let fts = vec![RankedHit { chunk_id: "a".into(), rank: 1, score: 0.0 }];
        let fused = fuse(&fts, &[]);
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].sources, vec!["fts"]);
    }

    #[test]
    fn sanitize_strips_fts5_syntax() {
        assert_eq!(
            sanitize_fts_query("hello world"),
            Some("\"hello\" OR \"world\"".to_string())
        );
        // Quotes, parens, wildcards, colons, carets: all stripped,
        // so user text can never inject FTS5 operators.
        assert_eq!(
            sanitize_fts_query("\"drop\" (table)* col:val ^2 -neg"),
            Some("\"drop\" OR \"table\" OR \"colval\" OR \"2\" OR \"neg\"".to_string())
        );
        assert_eq!(sanitize_fts_query("*** ((("), None);
        assert_eq!(sanitize_fts_query("   "), None);
        // Licence-number-style tokens survive intact.
        assert_eq!(
            sanitize_fts_query("RTB910237063"),
            Some("\"RTB910237063\"".to_string())
        );
    }
}
