//! The wired transform step: cross-model dedup winner selection
//! (FB8), DuckDB leg.
//!
//! The loader's Rust leg is `etl-load-embeddings/src/dedup.rs`
//! (`select_winners`): for each chunk_id, the winning plan-step rank
//! across all incoming + pre-existing rows, the winning models, and
//! the pre-existing rows to replace. This module is the SAME
//! decision, expressed in SQL, run on the SAME inputs. The two legs
//! run alongside each other in the loader's dedup pre-pass and must
//! agree exactly (fail-closed on divergence); identical outputs are
//! pinned by the differential test (`tests/differential_dedup.rs`).
//!
//! # The SQL mirror of the Rust rules
//!
//! The coordinator decision (dedup.rs, verbatim): winner = the model
//! EARLIEST in the StaticFallbackPlan order (NVIDIA > Gemini >
//! Mistral > Cohere > Cloudflare). The SQL mirrors every rule:
//!
//! 1. **Winner rank** = `MIN(rank)` over the chunk's incoming ∪
//!    pre-existing rows (`winner_rank` CTE). Driven from the
//!    incoming chunk set (`duck_chunks`): a chunk in `existing` but
//!    not `incoming` gets NO entry, exactly like the Rust leg (which
//!    iterates the `incoming` map only).
//! 2. **Winner models** = incoming models at the winner rank, sorted
//!    (`list(model ORDER BY model) FILTER (WHERE model IS NOT NULL)`).
//!    Empty when the winner is pre-existing only — the Rust leg
//!    filters incoming models only. `list()` is the canonical
//!    DuckDB aggregate (`list_agg` does not exist in DuckDB 2.0 —
//!    measured 2026-11-19, test run 5); unlike most aggregates it
//!    does NOT ignore NULLs, so the FILTER is load-bearing: without
//!    it the LEFT JOIN's NULL row would surface as a `[NULL]` list.
//!    With the FILTER, the skip case is an empty group and `list()`
//!    returns NULL (documented), which the reader maps to an empty
//!    vec.
//! 3. **To-replace** = pre-existing rows with rank worse than the
//!    winner rank, ONLY when the winner is incoming (the
//!    `attributed` CTE inner-joins incoming winners), each
//!    attributed to the lexicographically first winning model
//!    (`MIN(model)` = `winner_models[0]`), deduplicated by
//!    (model, config) (`SELECT DISTINCT`), ordered by
//!    (model, config, attributed) — the Rust leg's sort.
//! 4. **Intra-step coexistence**: models in the same step share a
//!    rank, so both win (both nemotron rows, all five CF rows).
//!    Nothing in the SQL collapses them.
//! 5. **Unknown models fail closed**: the rank table is a temp table
//!    built from [`PLAN_RANKS`]; any incoming/existing model with no
//!    rank row errors as [`EtlDuckError::UnknownModel`] BEFORE the
//!    winner query runs (a bare JOIN would silently drop them —
//!    that is the one place a naive SQL mirror would lie).
//! 6. **Within-file dupes** collapse: incoming is
//!    `SELECT DISTINCT chunk_id, model` (the Rust leg's
//!    `BTreeSet`).
//!
//! # What is NOT mirrored
//!
//! Per-row decisions (`decide_row`: LoadWinner / DropLoser /
//! SkipIncoming / ReplaceExisting) stay Rust-only — a lookup over
//! the winners map, not a transform. The replace-once guard in the
//! load loop (records each replaced pair once) is likewise the
//! loader's, not the SQL's. The SQL returns winners; the loader
//! decides rows.
//!
//! # Single source of truth
//!
//! [`PLAN_RANKS`] is the rank table: the same 10 canonical provider
//! strings as the loader's `plan_rank` (and the loader's provider
//! table — `config.rs`, exactly 10 entries). The differential test
//! cross-checks every entry against `plan_rank` directly, so a
//! drift in either table fails loudly. The SQL rank table is built
//! FROM this const — never a second copy of the strings.

use crate::{DuckCore, EtlDuckError};
use duckdb::types::Value as DuckValue;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The plan-step rank table: (model string, rank), lower wins.
/// NVIDIA = 0, Gemini = 1, Mistral = 2, Cohere = 3, Cloudflare = 4.
/// Models in the same step share a rank (intra-step coexistence).
/// Verbatim the loader's `plan_rank` strings.
pub const PLAN_RANKS: &[(&str, i64)] = &[
    ("nvidia/nemotron-3.5-embed-1b", 0),
    ("nvidia/nemotron-3-embed-1b", 0),
    ("gemini-embedding-001", 1),
    ("mistral-embed", 2),
    ("embed-english-v3.0", 3),
    ("@cf/baai/bge-base-en-v1.5", 4),
    ("@cf/baai/bge-large-en-v1.5", 4),
    ("@cf/baai/bge-small-en-v1.5", 4),
    ("@cf/baai/bge-m3", 4),
    ("@cf/qwen/qwen3-embedding-0.6b", 4),
];

/// A pre-existing DB row (the snapshot taken before the run).
/// Mirrors the loader's `ExistingRow` (same fields, same order) —
/// a separate type because etl-duck must not depend on
/// etl-load-embeddings (the loader depends on etl-duck; a cycle
/// would follow).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuckExistingRow {
    pub chunk_id: String,
    pub model: String,
    pub config: String,
}

/// One pre-existing row to replace, attributed to its winning model.
/// Mirrors the loader's `(ExistingRow, String)` pair in
/// `ChunkWinners::to_replace`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuckReplace {
    pub model: String,
    pub config: String,
    pub attributed_winner: String,
}

/// Winner selection for one chunk, DuckDB leg. Mirrors the loader's
/// `ChunkWinners`: `winner_rank` is the plan-step rank (0–4, see
/// [`PLAN_RANKS`]); `winner_models` the incoming models at that
/// rank, sorted; `to_replace` the pre-existing rows to replace,
/// ordered by (model, config, attributed_winner).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuckChunkWinners {
    pub winner_rank: i64,
    pub winner_models: Vec<String>,
    pub to_replace: Vec<DuckReplace>,
}

/// Shared CTE prefix for the winner and replace queries. Built once
/// per call; the two queries append their own SELECT.
const DEDUP_CTES: &str = "
WITH incoming_ranked AS (
  SELECT i.chunk_id, i.model, r.rank
  FROM (SELECT DISTINCT chunk_id, model FROM duck_incoming) i
  JOIN duck_ranks r ON r.model = i.model
),
existing_ranked AS (
  SELECT e.chunk_id, e.model, e.config, r.rank
  FROM duck_existing e
  JOIN duck_ranks r ON r.model = e.model
),
winner_rank AS (
  SELECT c.chunk_id, MIN(u.rank) AS wr
  FROM duck_chunks c
  JOIN (
    SELECT chunk_id, rank FROM incoming_ranked
    UNION ALL
    SELECT chunk_id, rank FROM existing_ranked
  ) u ON u.chunk_id = c.chunk_id
  GROUP BY c.chunk_id
)";

/// Select winners per chunk across ALL incoming rows +
/// pre-existing rows — the DuckDB leg of `select_winners`.
///
/// `incoming` maps chunk_id -> the set of models arriving for it
/// this run; `existing` maps chunk_id -> pre-existing rows. Pure
/// decision function over temp tables on the given core: no file
/// IO, no persistent tables. Unknown models fail closed
/// ([`EtlDuckError::UnknownModel`]).
pub fn dedup_winners(
    core: &DuckCore,
    incoming: &BTreeMap<String, BTreeSet<String>>,
    existing: &HashMap<String, Vec<DuckExistingRow>>,
) -> Result<HashMap<String, DuckChunkWinners>, EtlDuckError> {
    let conn = core.connection();
    conn.execute_batch(
        "CREATE OR REPLACE TEMP TABLE duck_ranks (model VARCHAR, rank BIGINT); \
         CREATE OR REPLACE TEMP TABLE duck_chunks (chunk_id VARCHAR); \
         CREATE OR REPLACE TEMP TABLE duck_incoming (chunk_id VARCHAR, model VARCHAR); \
         CREATE OR REPLACE TEMP TABLE duck_existing (chunk_id VARCHAR, model VARCHAR, config VARCHAR);",
    )?;
    conn.execute_batch("BEGIN TRANSACTION")?;
    let result = (|| -> Result<HashMap<String, DuckChunkWinners>, EtlDuckError> {
        {
            let mut stmt = conn.prepare("INSERT INTO duck_ranks VALUES (?, ?)")?;
            for (model, rank) in PLAN_RANKS {
                stmt.execute(duckdb::params![model, rank])?;
            }
        }
        {
            let mut stmt = conn.prepare("INSERT INTO duck_chunks VALUES (?)")?;
            for chunk_id in incoming.keys() {
                stmt.execute(duckdb::params![chunk_id])?;
            }
        }
        {
            let mut stmt = conn.prepare("INSERT INTO duck_incoming VALUES (?, ?)")?;
            for (chunk_id, models) in incoming {
                for model in models {
                    stmt.execute(duckdb::params![chunk_id, model])?;
                }
            }
        }
        {
            let mut stmt = conn.prepare("INSERT INTO duck_existing VALUES (?, ?, ?)")?;
            // Deterministic insert order: sort the chunk ids (the
            // HashMap's iteration order is not).
            let mut chunk_ids: Vec<&String> = existing.keys().collect();
            chunk_ids.sort();
            for chunk_id in chunk_ids {
                for row in &existing[chunk_id] {
                    stmt.execute(duckdb::params![row.chunk_id, row.model, row.config])?;
                }
            }
        }
        // Unknown-model check FIRST: a bare JOIN would silently drop
        // unrankable models. Fail closed, naming the model + source.
        check_known_models(conn)?;
        let mut out = select_winner_models(conn)?;
        attach_replacements(conn, &mut out)?;
        Ok(out)
    })();
    match result {
        Ok(out) => {
            conn.execute_batch("COMMIT")?;
            Ok(out)
        }
        Err(e) => {
            let _ = conn.execute_batch("ROLLBACK");
            Err(e)
        }
    }
}

/// Fail closed on any incoming/existing model with no rank row.
fn check_known_models(conn: &duckdb::Connection) -> Result<(), EtlDuckError> {
    let mut stmt = conn.prepare(
        "SELECT src, model FROM (
           SELECT 'incoming' AS src, model FROM duck_incoming i
           WHERE NOT EXISTS (SELECT 1 FROM duck_ranks r WHERE r.model = i.model)
           UNION ALL
           SELECT 'existing' AS src, model FROM duck_existing e
           WHERE NOT EXISTS (SELECT 1 FROM duck_ranks r WHERE r.model = e.model)
         ) ORDER BY src, model LIMIT 1",
    )?;
    let mut rows = stmt.query([])?;
    if let Some(row) = rows.next()? {
        let origin: String = row.get(0)?;
        let model: String = row.get(1)?;
        return Err(EtlDuckError::UnknownModel { model, origin });
    }
    Ok(())
}

/// The winner query: one row per incoming chunk — winner rank +
/// sorted winner models (empty when the winner is pre-existing).
fn select_winner_models(
    conn: &duckdb::Connection,
) -> Result<HashMap<String, DuckChunkWinners>, EtlDuckError> {
    let sql = format!(
        "{DEDUP_CTES}
         SELECT w.chunk_id, w.wr,
           list(ir.model ORDER BY ir.model) FILTER (WHERE ir.model IS NOT NULL) AS models
         FROM winner_rank w
         LEFT JOIN incoming_ranked ir
           ON ir.chunk_id = w.chunk_id AND ir.rank = w.wr
         GROUP BY w.chunk_id, w.wr
         ORDER BY w.chunk_id"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map([], |row| {
        let chunk_id: String = row.get(0)?;
        let wr: i64 = row.get(1)?;
        let models: DuckValue = row.get(2)?;
        Ok((chunk_id, wr, models))
    })?;
    let mut out = HashMap::new();
    for row in rows {
        let (chunk_id, wr, models) = row?;
        let winner_models = match models {
            // No incoming row at the winning rank: the winner is
            // pre-existing, winner_models is empty.
            DuckValue::Null => Vec::new(),
            DuckValue::List(items) => {
                let mut models = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        DuckValue::Text(s) => models.push(s),
                        other => {
                            return Err(EtlDuckError::Unrepresentable(format!(
                                "dedup winner model list held non-text {other:?}"
                            )));
                        }
                    }
                }
                models
            }
            other => {
                return Err(EtlDuckError::Unrepresentable(format!(
                    "dedup winner model list was {other:?}, not a list"
                )));
            }
        };
        out.insert(
            chunk_id,
            DuckChunkWinners {
                winner_rank: wr,
                winner_models,
                to_replace: Vec::new(),
            },
        );
    }
    Ok(out)
}

/// The replace query: pre-existing rows to replace, attributed to
/// the lexicographically first incoming winner model, deduplicated
/// by (model, config), ordered by (model, config, attributed).
fn attach_replacements(
    conn: &duckdb::Connection,
    out: &mut HashMap<String, DuckChunkWinners>,
) -> Result<(), EtlDuckError> {
    let sql = format!(
        "{DEDUP_CTES},
         attributed AS (
           SELECT w.chunk_id, w.wr, MIN(ir.model) AS winner_model
           FROM winner_rank w
           JOIN incoming_ranked ir
             ON ir.chunk_id = w.chunk_id AND ir.rank = w.wr
           GROUP BY w.chunk_id, w.wr
         )
         SELECT DISTINCT er.chunk_id, er.model, er.config, a.winner_model
         FROM existing_ranked er
         JOIN attributed a ON a.chunk_id = er.chunk_id
         WHERE er.rank > a.wr
         ORDER BY er.chunk_id, er.model, er.config, a.winner_model"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map([], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
        ))
    })?;
    for row in rows {
        let (chunk_id, model, config, attributed_winner) = row?;
        let winners = out.get_mut(&chunk_id).ok_or_else(|| {
            EtlDuckError::Unrepresentable(format!(
                "dedup replace row for chunk '{chunk_id}' with no winner entry"
            ))
        })?;
        winners.to_replace.push(DuckReplace {
            model,
            config,
            attributed_winner,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn incoming(pairs: &[(&str, &str)]) -> BTreeMap<String, BTreeSet<String>> {
        let mut m: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (cid, model) in pairs {
            m.entry(cid.to_string())
                .or_default()
                .insert(model.to_string());
        }
        m
    }

    fn existing(pairs: &[(&str, &str, &str)]) -> HashMap<String, Vec<DuckExistingRow>> {
        let mut m: HashMap<String, Vec<DuckExistingRow>> = HashMap::new();
        for (cid, model, config) in pairs {
            m.entry(cid.to_string()).or_default().push(DuckExistingRow {
                chunk_id: cid.to_string(),
                model: model.to_string(),
                config: config.to_string(),
            });
        }
        m
    }

    #[test]
    fn plan_ranks_cover_ten_canonical_strings() {
        assert_eq!(PLAN_RANKS.len(), 10);
        let mut seen = BTreeSet::new();
        for (model, _) in PLAN_RANKS {
            assert!(seen.insert(*model), "duplicate rank entry for {model}");
        }
        // Ranks are 0..=4, steps in plan order.
        assert_eq!(
            PLAN_RANKS.iter().map(|(_, r)| r).collect::<BTreeSet<_>>(),
            BTreeSet::from([&0, &1, &2, &3, &4])
        );
    }

    #[test]
    fn unknown_model_fails_closed_both_sources() {
        let core = DuckCore::open_in_memory().unwrap();
        let err = dedup_winners(
            &core,
            &incoming(&[("c1", "nvidia/nemotron-3.5")]),
            &HashMap::new(),
        )
        .unwrap_err();
        assert!(
            matches!(err, EtlDuckError::UnknownModel { ref model, ref origin } if model == "nvidia/nemotron-3.5" && origin == "incoming"),
            "{err:?}"
        );
        let err = dedup_winners(
            &core,
            &incoming(&[("c1", "gemini-embedding-001")]),
            &existing(&[("c1", "gemini/text-embedding-004", "c")]),
        )
        .unwrap_err();
        assert!(
            matches!(err, EtlDuckError::UnknownModel { ref model, ref origin } if model == "gemini/text-embedding-004" && origin == "existing"),
            "{err:?}"
        );
    }

    #[test]
    fn empty_inputs_empty_winners() {
        let core = DuckCore::open_in_memory().unwrap();
        let out = dedup_winners(&core, &BTreeMap::new(), &HashMap::new()).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn existing_only_chunk_gets_no_entry() {
        // The Rust leg iterates the incoming map only; the SQL must too.
        let core = DuckCore::open_in_memory().unwrap();
        let out = dedup_winners(
            &core,
            &incoming(&[("c1", "gemini-embedding-001")]),
            &existing(&[("c-ghost", "embed-english-v3.0", "c")]),
        )
        .unwrap();
        assert_eq!(out.len(), 1);
        assert!(out.contains_key("c1"));
        assert!(!out.contains_key("c-ghost"));
    }
}
