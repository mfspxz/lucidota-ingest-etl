//! Cross-model chunk_id dedup (FB8-U1).
//!
//! COORDINATOR DECISION (recorded verbatim; the parent may override it, and
//! the override point is [`plan_rank`] and nothing else):
//!
//!   winner = the model EARLIEST in the StaticFallbackPlan order
//!            (NVIDIA > Gemini > Mistral > Cohere > Cloudflare)
//!   — deterministic, load-order-independent, reuses the existing ranking,
//!     no new ranking invented.
//!
//! WITHIN-ONE-LOAD-RUN (multiple files, one invocation): for each chunk_id,
//! load the winner row, DROP the loser rows, count every dropped row per
//! (winner_model, loser_model) pair in the dedup report (`dropped_chunk_ids`
//! lists every dropped chunk_id, sorted).
//!
//! ACROSS-RUNS (chunk already in the DB under a lower-priority model, a
//! higher-priority row arrives): REPLACE (delete + insert) and record the
//! replacement in the receipt (`replaced` map per (new-winner, old-loser)
//! pair + the chunk_id in `replaced_chunk_ids`); if the existing row's model
//! outranks the new row, SKIP the new row + count it (`skipped_lower_priority`
//! map + `skipped_chunk_ids` list). The replace is a deliberate receipted DB
//! write under the dedup rule, not silent data loss — the old vector bytes are
//! gone from the DB, so the report + receipt are the ONLY record that the
//! replacement happened.
//!
//! WITHIN-RUN WINNER SELECTION: the winner for each chunk_id MUST be selected
//! across ALL of the run's incoming rows (plus the pre-existing DB rows)
//! BEFORE any row for that chunk inserts — a two-phase pass (select winners,
//! then insert winners only). Within ONE run a loser is ALWAYS a DROP (counted
//! in `dropped`), NEVER a replace, regardless of file order; `inserted` counts
//! only winner rows inserted. REPLACE applies ONLY to a row that was already
//! in the DB BEFORE the run started (the pre-existing set snapshotted before
//! the load); SKIP applies only against a pre-existing higher-priority row.
//!
//! INTRA-STEP RULE (load-bearing, and the one place this job DELIBERATELY does
//! not collapse): two models in the SAME plan step (the two nemotron models
//! inside NVIDIA; the five CF models inside Cloudflare) are NOT collapsed
//! against each other — FB7-U3 proved both nemotron rows coexist legitimately
//! under the PK (3.5 + 3 for one chunk, distinct vectors, distinct identity),
//! and the same holds for m3 vs qwen3 (different models, different vector
//! spaces, token-gated selection). A same-step co-occurrence is recorded in
//! `same_step_coexist` (per (model_a, model_b) pair) and BOTH rows load. The DB
//! therefore ends with exactly one row per chunk_id PER PLAN STEP in the
//! loaded set.
//!
//! WITHIN-FILE DUPES (out5's 40 duplicate chunk_id lines): same (chunk_id,
//! model, config) twice in one file is the FB3 dupe path (first wins, dupe
//! count, dupe-vector compare) — NOT a dedup drop; the dedup report counts
//! cross-MODEL drops only.
//!
//! QUEUE-DRAIN INTERACTION: a chunk whose row is REPLACED drains its queue row
//! again under the winning model (reason/config overwritten with the winner's);
//! a chunk whose incoming row is SKIPPED does not re-drain (the queue row
//! already names the winner). The queue row after a deduped load therefore
//! names the WINNING model only — the embeddings table + the dedup report are
//! the authoritative per-model record.
//!
//! Dedup is ALWAYS ON for fallback loads (the 892 overlaps prove the default
//! must be dedup, not opt-in); a --no-dedup flag is FORBIDDEN (it would
//! re-create the double-coverage silently).
//!
//! RECONCILIATION vs the factory U1:
//!   - `plan_rank` ranked the WRONG model strings (llama nemotron CHAT models
//!     + "nvidia/nemotron-3.5"/"-3", and the dead "gemini/text-embedding-004")
//!     and did NOT rank the real "nvidia/nemotron-3.5-embed-1b" /
//!     "nvidia/nemotron-3-embed-1b" — real rows would have failed
//!     UnknownModel. The integrated `plan_rank` ranks ONLY the 10 canonical
//!     provider-table strings; unknown → error (fail-closed).
//!   - The factory `dedup_load` read ALL files into memory, inserted vectors
//!     as JSON TEXT (real schema is f32 LE BLOB), had no chunks join /
//!     orphan check / source_hash, no transactions, and an unchunked IN (...)
//!     snapshot. It is NOT integrated as a loader. The decisions live here
//!     ([`select_winners`] + [`DedupReport`]); the load loop in `load.rs`
//!     applies them inside the real U2 load path with a streaming pre-pass.
//!   - REPLACE double-count BUG fixed: two same-step winner rows vs one
//!     pre-existing lower row recorded the replace TWICE. The load loop
//!     guards with a replaced-pairs set (see `load.rs`); `select_winners`
//!     attributes each replaced pre-existing row to exactly one winner.

use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Plan step rank — the StaticFallbackPlan order (WO-FB2 U5 + WO-FB6 U2).
/// Lower = earlier = wins. Models in the same step share a rank.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum PlanRank {
    Nvidia = 0,
    Gemini = 1,
    Mistral = 2,
    Cohere = 3,
    Cloudflare = 4,
}

/// Dedup error — fail-closed on unknown model strings.
#[derive(Debug, thiserror::Error)]
pub enum DedupError {
    #[error("unknown model string (not in provider table): {0} Fix: use a model from the provider table (e.g. nvidia/nemotron-3.5-embed-1b, gemini-embedding-001, mistral-embed, embed-english-v3.0, @cf/baai/bge-m3)")]
    UnknownModel(String),
    #[error("dedup db error: {0} Fix: check the --db path points at a readable SQLite file, then re-run the loader")]
    Db(String),
    #[error("dedup io error: {0} Fix: check the file path exists and is readable, then re-run the loader")]
    Io(String),
}

impl DedupError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            DedupError::UnknownModel(_) => "use a model from the provider table (e.g. nvidia/nemotron-3.5-embed-1b, gemini-embedding-001, mistral-embed, embed-english-v3.0, @cf/baai/bge-m3)",
            DedupError::Db(_) => "check the --db path points at a readable SQLite file, then re-run the loader",
            DedupError::Io(_) => "check the file path exists and is readable, then re-run the loader",
        })
    }
}

/// `plan_rank` — the ONE override point for the coordinator decision.
///
/// Model strings verbatim from the canonical provider table (`config.rs`).
/// An UNKNOWN model string is an error, never ranked by guess.
///
/// INTRA-STEP RULE: models in the same plan step share a PlanRank. They are
/// NOT collapsed against each other. If the parent overrides this rule
/// (collapse within a step too), the override is a ONE-LINE change here:
/// split the step into per-model ranks.
pub fn plan_rank(model: &str) -> Result<PlanRank, DedupError> {
    match model {
        // NVIDIA step (FB7 nemotron entries — same step, coexist)
        "nvidia/nemotron-3.5-embed-1b" | "nvidia/nemotron-3-embed-1b" => {
            Ok(PlanRank::Nvidia)
        }
        // Gemini step
        "gemini-embedding-001" => Ok(PlanRank::Gemini),
        // Mistral step
        "mistral-embed" => Ok(PlanRank::Mistral),
        // Cohere step
        "embed-english-v3.0" => Ok(PlanRank::Cohere),
        // Cloudflare step (FB6-U3 CF entries — same step, coexist)
        "@cf/baai/bge-base-en-v1.5"
        | "@cf/baai/bge-large-en-v1.5"
        | "@cf/baai/bge-small-en-v1.5"
        | "@cf/baai/bge-m3"
        | "@cf/qwen/qwen3-embedding-0.6b" => Ok(PlanRank::Cloudflare),
        other => Err(DedupError::UnknownModel(other.to_string())),
    }
}

/// The dedup decision for one incoming row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DedupDecision {
    LoadWinner,
    DropLoser { winner_model: String },
    ReplaceExisting { old_model: String },
    SkipIncoming { existing_model: String },
    CoexistSameStep,
}

/// Serde for `HashMap<(String, String), u64>` pair-count maps: serde_json
/// cannot use a tuple as a JSON object key ("key must be a string"), so the
/// maps serialize as a SORTED list of `[winner, loser, count]` triples.
/// Sorting makes the report byte-identical for the same inputs (HashMap
/// iteration order is nondeterministic). The in-memory shape stays the
/// WO-FB8 trait_skeleton `HashMap<(String, String), u64>`.
mod pair_map {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::HashMap;

    pub fn serialize<S>(
        map: &HashMap<(String, String), u64>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut entries: Vec<(&String, &String, u64)> = map
            .iter()
            .map(|((a, b), c)| (a, b, *c))
            .collect();
        entries.sort();
        entries.serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<HashMap<(String, String), u64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let entries = Vec::<(String, String, u64)>::deserialize(deserializer)?;
        Ok(entries.into_iter().map(|(a, b, c)| ((a, b), c)).collect())
    }
}

/// The joint-load scope (WO-FB9-U2): which files the dedup ran over, and
/// how many pre-existing rows the snapshot held for the incoming chunk_ids.
/// Dedup is computed over ALL files in ONE load invocation PLUS the
/// pre-existing DB rows snapshotted before the load — never per-provider,
/// never per-file, never per-model-file.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JointScope {
    /// Input file basenames, in load order.
    pub files: Vec<String>,
    /// Pre-existing DB rows for the incoming chunk_ids (snapshot size).
    pub snapshot_rows: u64,
}

/// Dedup report — auditable per chunk, not just counted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DedupReport {
    #[serde(with = "pair_map")]
    pub dropped: HashMap<(String, String), u64>,
    #[serde(with = "pair_map")]
    pub replaced: HashMap<(String, String), u64>,
    #[serde(with = "pair_map")]
    pub skipped_lower_priority: HashMap<(String, String), u64>,
    #[serde(with = "pair_map")]
    pub same_step_coexist: HashMap<(String, String), u64>,
    /// WO-FB9-U2: per unordered FILE-pair overlapping-chunk_id counts
    /// dropped by plan order (in-run file-vs-file drops only; snapshot
    /// drops are counted in `dropped` by model pair). Pair keys are
    /// (winner_file, loser_file) sorted alphabetically; a chunk whose
    /// winner and loser arrive in the SAME file contributes no pair.
    /// Deterministic (sorted pair_map serde) + load-order-independent
    /// in its winner choice (plan rank only, never file order).
    #[serde(with = "pair_map", default)]
    pub file_pairs: HashMap<(String, String), u64>,
    /// WO-FB9-U2: the joint scope this report was computed over.
    #[serde(default)]
    pub joint_scope: JointScope,
    pub final_per_model: HashMap<String, u64>,
    pub dropped_chunk_ids: Vec<String>,
    pub replaced_chunk_ids: Vec<String>,
    pub skipped_chunk_ids: Vec<String>,
}

impl DedupReport {
    pub fn new() -> Self {
        Self::default()
    }

    fn bump(map: &mut HashMap<(String, String), u64>, a: &str, b: &str) {
        *map.entry((a.to_string(), b.to_string())).or_insert(0) += 1;
    }

    pub fn record_drop(&mut self, winner: &str, loser: &str, chunk_id: &str) {
        Self::bump(&mut self.dropped, winner, loser);
        self.dropped_chunk_ids.push(chunk_id.to_string());
    }

    pub fn record_replace(&mut self, new_winner: &str, old_loser: &str, chunk_id: &str) {
        Self::bump(&mut self.replaced, new_winner, old_loser);
        self.replaced_chunk_ids.push(chunk_id.to_string());
    }

    pub fn record_skip(&mut self, existing_winner: &str, incoming_loser: &str, chunk_id: &str) {
        Self::bump(&mut self.skipped_lower_priority, existing_winner, incoming_loser);
        self.skipped_chunk_ids.push(chunk_id.to_string());
    }

    pub fn record_coexist(&mut self, model_a: &str, model_b: &str) {
        // Canonicalize pair order for determinism.
        let (a, b) = if model_a <= model_b {
            (model_a, model_b)
        } else {
            (model_b, model_a)
        };
        Self::bump(&mut self.same_step_coexist, a, b);
    }

    pub fn finalize(&mut self) {
        self.dropped_chunk_ids.sort();
        self.dropped_chunk_ids.dedup();
        self.replaced_chunk_ids.sort();
        self.replaced_chunk_ids.dedup();
        self.skipped_chunk_ids.sort();
        self.skipped_chunk_ids.dedup();
    }

    pub fn is_empty(&self) -> bool {
        self.dropped.is_empty()
            && self.replaced.is_empty()
            && self.skipped_lower_priority.is_empty()
            && self.same_step_coexist.is_empty()
            && self.file_pairs.is_empty()
            && self.dropped_chunk_ids.is_empty()
            && self.replaced_chunk_ids.is_empty()
            && self.skipped_chunk_ids.is_empty()
    }
}

/// Pre-existing DB row snapshot (taken BEFORE the run).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExistingRow {
    pub chunk_id: String,
    pub model: String,
    pub config: String,
}

/// Winner selection for one chunk: the winning rank, the winning models
/// (incoming, sorted — all models at the winning rank coexist), and the
/// pre-existing rows to replace (each attributed to the lexicographically
/// first winning model, so the replace is recorded exactly once). The full
/// existing row (including config) is carried so the REPLACE delete targets
/// the exact (chunk_id, model, config) PK row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkWinners {
    pub winner_rank: PlanRank,
    /// Incoming models at the winning rank, sorted.
    pub winner_models: Vec<String>,
    /// (old_row, attributed_winner_model) for each pre-existing row whose
    /// rank is worse than the winner rank.
    pub to_replace: Vec<(ExistingRow, String)>,
}

/// Select winners per chunk across ALL incoming rows + pre-existing rows.
///
/// `incoming` maps chunk_id -> the set of models arriving for it this run
/// (deduped per (chunk_id, model); within-file dupes collapse here — they
/// cannot change the winner). `existing` maps chunk_id -> pre-existing rows
/// (the snapshot taken before the run).
///
/// Pure decision function: no DB access, no IO. The load loop calls it once
/// (after the streaming pre-pass + snapshot) and consults the resulting map
/// per row.
pub fn select_winners(
    incoming: &BTreeMap<String, BTreeSet<String>>,
    existing: &HashMap<String, Vec<ExistingRow>>,
) -> Result<HashMap<String, ChunkWinners>, DedupError> {
    let mut out: HashMap<String, ChunkWinners> = HashMap::new();
    for (chunk_id, models) in incoming {
        let mut best: Option<PlanRank> = None;
        for m in models {
            let r = plan_rank(m)?;
            best = Some(match best {
                Some(b) => b.min(r),
                None => r,
            });
        }
        let existing_rows = existing.get(chunk_id);
        if let Some(rows) = existing_rows {
            for er in rows {
                let r = plan_rank(&er.model)?;
                best = Some(match best {
                    Some(b) => b.min(r),
                    None => r,
                });
            }
        }
        let winner_rank = match best {
            Some(b) => b,
            None => continue,
        };
        let winner_models: Vec<String> = models
            .iter()
            .filter(|m| plan_rank(m).map(|r| r == winner_rank).unwrap_or(false))
            .cloned()
            .collect();
        // Pre-existing rows to replace: rank worse than the winner rank, and
        // the winner is INCOMING (if the winner is pre-existing, nothing is
        // replaced — incoming losers are skipped/dropped instead).
        let mut to_replace: Vec<(ExistingRow, String)> = Vec::new();
        if !winner_models.is_empty() {
            let attributed = winner_models[0].clone();
            if let Some(rows) = existing_rows {
                for er in rows {
                    let r = plan_rank(&er.model)?;
                    if r > winner_rank {
                        to_replace.push((er.clone(), attributed.clone()));
                    }
                }
            }
            to_replace.sort_by(|a, b| {
                (&a.0.model, &a.0.config, &a.1).cmp(&(&b.0.model, &b.0.config, &b.1))
            });
            to_replace.dedup_by(|a, b| a.0.model == b.0.model && a.0.config == b.0.config);
        }
        out.insert(
            chunk_id.clone(),
            ChunkWinners {
                winner_rank,
                winner_models,
                to_replace,
            },
        );
    }
    Ok(out)
}

/// Compute the per-file-pair drop counts (WO-FB9-U2).
///
/// `arrivals` maps chunk_id -> the (file basename, model) pairs that
/// arrived loadable for it this run, in load order (the dedup pre-pass
/// records them alongside `incoming`). `winners` is the `select_winners`
/// output. For each chunk, the winner file is the first arrival of any
/// winning model; every arrival of a LOSING model in a DIFFERENT file
/// contributes one drop to the (winner_file, loser_file) pair (keys
/// sorted alphabetically). A chunk contributes at most one drop per
/// file-pair (within-file dupes collapse; a winner and loser arriving
/// in the SAME file contribute no pair — the drop is intra-file).
///
/// Adaptation note: the factory assembly's `joint_dedup_report` builds
/// only zero-valued pair keys from the file list (it takes a
/// `DedupReport` that carries no file information, so it cannot compute
/// counts). The real computation lives here, on the pre-pass arrivals;
/// `joint_dedup_report` is not integrated.
pub fn compute_file_pairs(
    arrivals: &BTreeMap<String, Vec<(String, String)>>,
    winners: &HashMap<String, ChunkWinners>,
) -> HashMap<(String, String), u64> {
    let mut pairs: HashMap<(String, String), u64> = HashMap::new();
    for (chunk_id, rows) in arrivals {
        let Some(w) = winners.get(chunk_id) else {
            continue;
        };
        if w.winner_models.is_empty() {
            continue;
        }
        // First arrival of any winning model is the winner file.
        let Some(winner_file) = rows
            .iter()
            .find(|(_, m)| w.winner_models.contains(m))
            .map(|(f, _)| f.clone())
        else {
            continue;
        };
        // One drop per (winner_file, loser_file) pair per chunk.
        let mut chunk_pairs: BTreeSet<(String, String)> = BTreeSet::new();
        for (file, model) in rows {
            if w.winner_models.contains(model) {
                continue;
            }
            if *file == winner_file {
                continue;
            }
            let (a, b) = if winner_file <= *file {
                (winner_file.clone(), file.clone())
            } else {
                (file.clone(), winner_file.clone())
            };
            chunk_pairs.insert((a, b));
        }
        for (a, b) in chunk_pairs {
            *pairs.entry((a, b)).or_insert(0) += 1;
        }
    }
    pairs
}

/// Decide one incoming row against its chunk's winners + pre-existing rows.
///
/// Returns the decision; the caller records it in the [`DedupReport`] and
/// applies it (insert / drop / skip / replace-then-insert). The caller owns
/// the replace-once guard: `decide_row` returns `ReplaceExisting` for EVERY
/// winner row of a chunk with pre-existing lower rows, and the caller records
/// + deletes each (chunk_id, old_model) pair only once.
pub fn decide_row(
    chunk_id: &str,
    model: &str,
    winners: &HashMap<String, ChunkWinners>,
    existing: &HashMap<String, Vec<ExistingRow>>,
) -> Result<DedupDecision, DedupError> {
    let w = match winners.get(chunk_id) {
        Some(w) => w,
        None => return Ok(DedupDecision::LoadWinner),
    };
    let row_rank = plan_rank(model)?;
    if row_rank == w.winner_rank {
        // Winner row. Same-step coexistence is recorded by the caller (it
        // knows the full incoming set per chunk); the decision here is Load.
        return Ok(DedupDecision::LoadWinner);
    }
    // Loser row: SKIP if a pre-existing row outranks it, else DROP.
    // (Skip decisions are against the pre-run snapshot — a pre-existing row
    // that is itself replaced this run still counts as the skip's basis.)
    let existing_rows = existing.get(chunk_id);
    if let Some(rows) = existing_rows {
        for er in rows {
            let r = plan_rank(&er.model)?;
            if r < row_rank {
                return Ok(DedupDecision::SkipIncoming {
                    existing_model: er.model.clone(),
                });
            }
        }
    }
    // Winner model for the drop record: first incoming winner, else first
    // pre-existing winner.
    let winner_model = w
        .winner_models
        .first()
        .cloned()
        .or_else(|| {
            existing_rows.and_then(|rows| {
                rows.iter()
                    .find(|er| {
                        plan_rank(&er.model)
                            .map(|r| r == w.winner_rank)
                            .unwrap_or(false)
                    })
                    .map(|er| er.model.clone())
            })
        })
        .unwrap_or_else(|| model.to_string());
    Ok(DedupDecision::DropLoser { winner_model })
}

/// CrossModelDedup organelle (FB8-U1). Mutation class is Write: the dedup
/// path deletes pre-existing lower-priority rows (the factory's ReadOnly was
/// a membrane lie — dedup_load WRITES).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossModelDedup;

impl Organelle for CrossModelDedup {
    fn name(&self) -> &str {
        "cross-model-dedup"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::Write
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Text")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "CrossModelDedup")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        // Input is a JSON object: { "incoming": {chunk_id: [models...]},
        // "existing": {chunk_id: [{model, config}...]} }. The organelle runs
        // the pure winner selection and returns the winners map + the
        // (empty) dedup report shape. The DB-applying load lives in load.rs.
        let input = inputs
            .first()
            .ok_or_else(|| OrganelleError::MembraneRejected("expected 1 input".into()))?;
        let text = input
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;
        let req: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad input json: {e}")))?;
        let incoming: BTreeMap<String, BTreeSet<String>> =
            serde_json::from_value(req.get("incoming").cloned().unwrap_or_default())
                .map_err(|e| OrganelleError::ExecutionFailed(format!("bad incoming: {e}")))?;
        let existing_raw: HashMap<String, Vec<ExistingRow>> =
            serde_json::from_value(req.get("existing").cloned().unwrap_or_default())
                .map_err(|e| OrganelleError::ExecutionFailed(format!("bad existing: {e}")))?;
        let winners = select_winners(&incoming, &existing_raw)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("select_winners: {e}")))?;
        let out = serde_json::to_value(&winners)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize: {e}")))?;
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "CrossModelDedup"),
            out,
        )])
    }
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

    fn existing(pairs: &[(&str, &str, &str)]) -> HashMap<String, Vec<ExistingRow>> {
        let mut m: HashMap<String, Vec<ExistingRow>> = HashMap::new();
        for (cid, model, config) in pairs {
            m.entry(cid.to_string()).or_default().push(ExistingRow {
                chunk_id: cid.to_string(),
                model: model.to_string(),
                config: config.to_string(),
            });
        }
        m
    }

    #[test]
    fn plan_rank_order_and_canonical_strings_only() {
        assert_eq!(
            plan_rank("nvidia/nemotron-3.5-embed-1b").unwrap(),
            PlanRank::Nvidia
        );
        assert_eq!(
            plan_rank("nvidia/nemotron-3-embed-1b").unwrap(),
            PlanRank::Nvidia
        );
        assert_eq!(
            plan_rank("gemini-embedding-001").unwrap(),
            PlanRank::Gemini
        );
        assert_eq!(plan_rank("mistral-embed").unwrap(), PlanRank::Mistral);
        assert_eq!(
            plan_rank("embed-english-v3.0").unwrap(),
            PlanRank::Cohere
        );
        assert_eq!(
            plan_rank("@cf/baai/bge-m3").unwrap(),
            PlanRank::Cloudflare
        );
        // The factory's wrong strings fail closed.
        assert!(plan_rank("nvidia/nemotron-3.5").is_err());
        assert!(plan_rank("nvidia/llama-3.1-nemotron-70b-instruct").is_err());
        assert!(plan_rank("gemini/text-embedding-004").is_err());
        assert!(plan_rank("cohere/embed-english-v3.0").is_err());
        assert!(plan_rank("mistral/mistral-embed").is_err());
        assert!(plan_rank("unknown/model").is_err());
    }

    #[test]
    fn gemini_wins_over_cohere_within_run() {
        let inc = incoming(&[
            ("chunk-0", "gemini-embedding-001"),
            ("chunk-0", "embed-english-v3.0"),
        ]);
        let w = select_winners(&inc, &HashMap::new()).unwrap();
        let cw = &w["chunk-0"];
        assert_eq!(cw.winner_rank, PlanRank::Gemini);
        assert_eq!(cw.winner_models, vec!["gemini-embedding-001"]);
        assert!(cw.to_replace.is_empty());

        let ex = HashMap::new();
        assert_eq!(
            decide_row("chunk-0", "gemini-embedding-001", &w, &ex).unwrap(),
            DedupDecision::LoadWinner
        );
        assert_eq!(
            decide_row("chunk-0", "embed-english-v3.0", &w, &ex).unwrap(),
            DedupDecision::DropLoser {
                winner_model: "gemini-embedding-001".to_string()
            }
        );
    }

    #[test]
    fn lower_priority_never_displaces_higher() {
        let inc = incoming(&[("chunk-X", "embed-english-v3.0")]);
        let ex = existing(&[("chunk-X", "gemini-embedding-001", "c1")]);
        let w = select_winners(&inc, &ex).unwrap();
        assert_eq!(w["chunk-X"].winner_rank, PlanRank::Gemini);
        assert!(w["chunk-X"].winner_models.is_empty()); // winner is pre-existing
        assert!(w["chunk-X"].to_replace.is_empty());
        assert_eq!(
            decide_row("chunk-X", "embed-english-v3.0", &w, &ex).unwrap(),
            DedupDecision::SkipIncoming {
                existing_model: "gemini-embedding-001".to_string()
            }
        );
    }

    #[test]
    fn higher_priority_replaces_lower_once() {
        let inc = incoming(&[("chunk-X", "gemini-embedding-001")]);
        let ex = existing(&[("chunk-X", "embed-english-v3.0", "c1")]);
        let w = select_winners(&inc, &ex).unwrap();
        assert_eq!(w["chunk-X"].to_replace.len(), 1);
        assert_eq!(w["chunk-X"].to_replace[0].0.model, "embed-english-v3.0");
        assert_eq!(
            w["chunk-X"].to_replace[0].1,
            "gemini-embedding-001".to_string()
        );
    }

    #[test]
    fn replace_attributed_once_for_same_step_winners() {
        // Two same-step winner rows vs one pre-existing lower row: the
        // replace is recorded ONCE (factory U1 counted it twice).
        let inc = incoming(&[
            ("chunk-X", "nvidia/nemotron-3.5-embed-1b"),
            ("chunk-X", "nvidia/nemotron-3-embed-1b"),
        ]);
        let ex = existing(&[("chunk-X", "gemini-embedding-001", "c1")]);
        let w = select_winners(&inc, &ex).unwrap();
        let cw = &w["chunk-X"];
        assert_eq!(cw.winner_models.len(), 2);
        assert_eq!(cw.to_replace.len(), 1);
        assert_eq!(cw.to_replace[0].0.model, "gemini-embedding-001");
    }

    #[test]
    fn intra_step_coexistence() {
        let inc = incoming(&[
            ("chunk-X", "nvidia/nemotron-3.5-embed-1b"),
            ("chunk-X", "nvidia/nemotron-3-embed-1b"),
        ]);
        let w = select_winners(&inc, &HashMap::new()).unwrap();
        let cw = &w["chunk-X"];
        assert_eq!(cw.winner_rank, PlanRank::Nvidia);
        assert_eq!(cw.winner_models.len(), 2);
        let ex = HashMap::new();
        assert_eq!(
            decide_row("chunk-X", "nvidia/nemotron-3.5-embed-1b", &w, &ex).unwrap(),
            DedupDecision::LoadWinner
        );
        assert_eq!(
            decide_row("chunk-X", "nvidia/nemotron-3-embed-1b", &w, &ex).unwrap(),
            DedupDecision::LoadWinner
        );
    }

    #[test]
    fn dedup_report_finalize_sorts_ids() {
        let mut r = DedupReport::new();
        r.record_drop("gemini-embedding-001", "embed-english-v3.0", "chunk-b");
        r.record_drop("gemini-embedding-001", "embed-english-v3.0", "chunk-a");
        r.record_drop("gemini-embedding-001", "embed-english-v3.0", "chunk-c");
        r.finalize();
        assert_eq!(r.dropped_chunk_ids, vec!["chunk-a", "chunk-b", "chunk-c"]);
    }

    fn arrivals(pairs: &[(&str, &str, &str)]) -> BTreeMap<String, Vec<(String, String)>> {
        let mut m: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
        for (cid, file, model) in pairs {
            m.entry(cid.to_string())
                .or_default()
                .push((file.to_string(), model.to_string()));
        }
        m
    }

    #[test]
    fn file_pairs_nvidia_vs_fallback() {
        // NVIDIA wins over gemini in a different file: one drop per chunk.
        let inc = incoming(&[
            ("c1", "nvidia/nemotron-3.5-embed-1b"),
            ("c1", "gemini-embedding-001"),
            ("c2", "nvidia/nemotron-3.5-embed-1b"),
            ("c2", "gemini-embedding-001"),
            ("c3", "gemini-embedding-001"),
        ]);
        let w = select_winners(&inc, &HashMap::new()).unwrap();
        let arr = arrivals(&[
            ("c1", "embed6_out0.jsonl.tmp", "nvidia/nemotron-3.5-embed-1b"),
            ("c1", "embed6_fb_out0.jsonl", "gemini-embedding-001"),
            ("c2", "embed6_out0.jsonl.tmp", "nvidia/nemotron-3.5-embed-1b"),
            ("c2", "embed6_fb_out0.jsonl", "gemini-embedding-001"),
            ("c3", "embed6_fb_out0.jsonl", "gemini-embedding-001"),
        ]);
        let pairs = compute_file_pairs(&arr, &w);
        assert_eq!(pairs.len(), 1);
        assert_eq!(
            pairs.get(&(
                "embed6_fb_out0.jsonl".to_string(),
                "embed6_out0.jsonl.tmp".to_string()
            )),
            Some(&2)
        );
    }

    #[test]
    fn file_pairs_same_file_no_pair() {
        // Winner + loser in the SAME (mixed) file: intra-file drop, no pair.
        let inc = incoming(&[
            ("c1", "gemini-embedding-001"),
            ("c1", "mistral-embed"),
        ]);
        let w = select_winners(&inc, &HashMap::new()).unwrap();
        let arr = arrivals(&[
            ("c1", "embed6_fb_out0.jsonl", "gemini-embedding-001"),
            ("c1", "embed6_fb_out0.jsonl", "mistral-embed"),
        ]);
        let pairs = compute_file_pairs(&arr, &w);
        assert!(pairs.is_empty());
    }

    #[test]
    fn file_pairs_mistral_beats_cohere_fixture() {
        // 10 shared chunk_ids, mistral in one file, cohere in another.
        let mut inc: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut arr: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
        for i in 0..10 {
            let cid = format!("fix_{}", i);
            inc.entry(cid.clone())
                .or_default()
                .insert("mistral-embed".to_string());
            inc.entry(cid.clone())
                .or_default()
                .insert("embed-english-v3.0".to_string());
            arr.entry(cid.clone()).or_default().push((
                "embed6_fb_out0.jsonl".to_string(),
                "mistral-embed".to_string(),
            ));
            arr.entry(cid).or_default().push((
                "embed6_fb_cohere_out0.jsonl.tmp".to_string(),
                "embed-english-v3.0".to_string(),
            ));
        }
        let w = select_winners(&inc, &HashMap::new()).unwrap();
        let pairs = compute_file_pairs(&arr, &w);
        assert_eq!(
            pairs.get(&(
                "embed6_fb_cohere_out0.jsonl.tmp".to_string(),
                "embed6_fb_out0.jsonl".to_string()
            )),
            Some(&10)
        );
    }

    #[test]
    fn membrane_smoke() {
        let o = CrossModelDedup;
        assert_eq!(o.name(), "cross-model-dedup");
        assert_eq!(o.layer(), Layer::Global);
        // Write, not ReadOnly: dedup deletes pre-existing lower rows.
        assert_eq!(o.mutation_class(), MutationClass::Write);
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_dedup_errors() -> Vec<DedupError> {
        vec![
            DedupError::UnknownModel("nope-model".to_string()),
            DedupError::Db("db boom".to_string()),
            DedupError::Io("io boom".to_string()),
        ]
    }

    #[test]
    fn dedup_error_suggestion_present() {
        for e in all_dedup_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn dedup_error_display_has_fix() {
        for e in all_dedup_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
