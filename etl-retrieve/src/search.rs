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

use crate::error::RetrieveError;
use crate::index::{
    check_vec_version, ensure_fts_index, rebuild_all, resolve_selection,
    vec_index_status, EmbeddingSelection, VecIndexStatus,
};
use crate::vector::{l2_distance, pack_f32_le, unpack_f32_le};
use rusqlite::{params, Connection};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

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
}

/// The full hybrid result: fused hits (best first) + meta.
#[derive(Debug, Clone, Serialize)]
pub struct HybridResult {
    pub meta: RetrievalMeta,
    pub results: Vec<FusedHit>,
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
    fused.truncate(opts.limit);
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
