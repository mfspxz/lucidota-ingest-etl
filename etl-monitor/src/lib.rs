//! Five-pillar run monitors for CHIMNEY (R4 §7, BENCHMARK steal #9).
//!
//! Monte Carlo's five pillars — Freshness, Quality, Volume, Schema,
//! Lineage — adopted as a *deterministic, local* checklist (R4 §7
//! verdict: "adopt the five pillars as a deterministic local
//! checklist... Do not adopt the platform"). Every pillar is computed
//! from the run's own receipts and counts; there is no ML baseline,
//! no SaaS, no network call, no telemetry. CHIMNEY's telemetry-zero
//! is a load-bearing advantage (BENCHMARK §3) and this crate keeps
//! it: the only dependencies are `serde` / `serde_json`, and a test
//! pins that no network crate is ever added.
//!
//! The `Monitor` is built at run start (inputs + their mtimes),
//! fed one record per stage transition, finished at run end, and
//! rendered as a `MonitorReport` — the `monitors` section of the
//! run summary / manifest. Each pillar reports OK / WARN / FAIL
//! with a one-line reason; every threshold is a named constant with
//! its justification in the comment above it.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// Thresholds. Every number that decides a pillar verdict lives here, named
// and justified. No magic numbers in the evaluation code below.
// ---------------------------------------------------------------------------

/// Seconds in a day. Unit conversion for mtime ages, not a judgement.
pub const SECONDS_PER_DAY: i64 = 86_400;

/// Percent scale factor (0–100). Unit conversion, not a judgement.
pub const PERCENT_SCALE: u64 = 100;

/// Freshness WARN: every input older than this many days. 30 days is one
/// monthly scrape cycle — TINSEL's slowest cadence — so an input older
/// than this has missed at least one scheduled refresh. WARN, not FAIL:
/// evidence archives legitimately age, and staleness alone does not make
/// the data wrong.
pub const FRESHNESS_WARN_AGE_DAYS: i64 = 30;

/// Freshness FAIL: every input older than this many days. One year is
/// 12x the slowest scrape cadence; a source untouched for a year is an
/// archive, not a live feed, and a run over it is reprocessing history
/// while claiming to be current.
pub const FRESHNESS_FAIL_AGE_DAYS: i64 = 365;

/// Volume FAIL: a run must ingest at least this many records. One.
/// A zero-input run that "succeeds" is the silent failure R4 §7 warns
/// about — "a pipeline that silently didn't run is worse than one that
/// failed loudly" — so zero input is a FAIL, never a quiet OK.
pub const VOLUME_MIN_INPUT_RECORDS: u64 = 1;

/// Volume WARN: a comparable stage (same unit in and out) that drops
/// this percentage of its records. 90% is Monte Carlo's own example
/// alert (R4 §7): "daily load arrives with 90% fewer rows". A drop of
/// 100% (output zero from non-zero input) is a FAIL, not a WARN —
/// total loss at a stage is fail-closed territory.
pub const VOLUME_DROP_WARN_PCT: u64 = 90;

/// Quality WARN: this many quarantined records is enough to surface.
/// Quarantine-not-drop is CHIMNEY's design, so any quarantine is a
/// signal worth a look — but small counts are expected noise, not an
/// error, hence WARN at one.
pub const QUALITY_QUARANTINE_WARN_COUNT: u64 = 1;

/// Quality FAIL: this percentage of input records quarantined.
/// More than 1 in 10 inputs quarantined means the source is rotting,
/// not noisy. Field quality tolerances are far tighter (Great
/// Expectations' `mostly=0.999` is a 0.1% allowance, R4 §6), so 10%
/// is an order of magnitude looser than the field's strictest gate —
/// crossing it is systemic decay, not a bad day.
pub const QUALITY_QUARANTINE_FAIL_PCT: u64 = 10;

// ---------------------------------------------------------------------------
// Report types (serialized into the run summary / manifest `monitors`
// section). Pillar order is Monte Carlo's own (R4 §7): Freshness,
// Quality, Volume, Schema, Lineage.
// ---------------------------------------------------------------------------

/// Pillar verdict. Ordered OK < WARN < FAIL so the run's worst verdict
/// is the max over pillars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Ok,
    Warn,
    Fail,
}

/// One pillar's verdict: a status, a one-line reason, and the numbers
/// behind it (queryable, numbers only — no prose in `details` beyond
/// the reason strings the counts need).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PillarReport {
    pub status: Status,
    pub reason: String,
    pub details: Value,
}

/// The five pillars, in Monte Carlo's order (R4 §7).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pillars {
    pub freshness: PillarReport,
    pub quality: PillarReport,
    pub volume: PillarReport,
    pub schema: PillarReport,
    pub lineage: PillarReport,
}

/// The whole `monitors` section for one run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitorReport {
    pub run_id: String,
    pub started_at: i64,
    pub finished_at: Option<i64>,
    /// The worst pillar verdict (FAIL > WARN > OK).
    pub worst: Status,
    pub pillars: Pillars,
}

impl MonitorReport {
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// One run input: a source path and its mtime (unix seconds) when
/// known. `mtime_unix` is `None` when the file could not be stat'ed —
/// the freshness pillar says so instead of guessing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InputRef {
    pub path: String,
    pub mtime_unix: Option<i64>,
}

/// One stage transition: the counts that actually flowed. `comparable`
/// is true only when records in and records out are the same unit
/// (Records in the typed pipeline; chunks through embed; items through
/// stage). A docs→chunks or chunks→triples transition is NOT
/// comparable — judging a "drop" across a unit change would flag every
/// healthy run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageCount {
    pub stage: String,
    pub records_in: u64,
    pub records_out: u64,
    pub comparable: bool,
}

// ---------------------------------------------------------------------------
// Monitor: accumulate run evidence, then evaluate the five pillars.
// ---------------------------------------------------------------------------

/// Accumulates one run's monitor evidence. Built at run start, fed at
/// each stage transition, finished at run end. One `Monitor` tracks
/// ONE run — do not reuse it across runs (stages would record twice
/// and the lineage pillar would flag the duplicates).
#[derive(Debug, Clone)]
pub struct Monitor {
    run_id: String,
    started_at: i64,
    finished_at: Option<i64>,
    inputs: Vec<InputRef>,
    /// Run-level input record count. Falls back to the number of
    /// recorded input files when never set (a run whose inputs are
    /// files has one record per file until told otherwise).
    input_records: Option<u64>,
    stages: Vec<StageCount>,
    /// Quarantine reasons → event counts. Covers doc-level
    /// quarantines AND sub-record events (e.g. quarantined chunks);
    /// see `quarantined_records` for the rate numerator.
    quarantined: BTreeMap<String, u64>,
    /// Doc-level quarantined records — the quality rate numerator.
    /// Chunk-level events are recorded in `quarantined` (reasons)
    /// but do not feed this count: a chunk rate over a doc
    /// denominator would be meaningless.
    quarantined_records: u64,
    /// (contract name, version) pairs in force for this run, when the
    /// run carries any. Empty means uncontracted. A run can carry
    /// several — the ingest path seals ten (file, filemeta, chunk,
    /// entity, edge, quarantine, chained-line, run-params, manifest,
    /// embedding) — so this is a list, kept sorted + deduped for a
    /// deterministic report. The schema pillar is OK when the list
    /// is non-empty and WARNs (uncontracted) when it is empty.
    contracts: Vec<(String, String)>,
    /// Stage order the run was expected to execute, when known.
    expected_order: Option<Vec<String>>,
    /// Whether the run's receipt chain verified. `None` means the
    /// chain was never checked (no verdict either way).
    chain_verified: Option<bool>,
}

impl Monitor {
    /// Run start. `started_at_unix` is caller-supplied (the driver
    /// never reads the wall clock — determinism); freshness ages are
    /// measured against it.
    pub fn new(run_id: &str, started_at_unix: i64) -> Self {
        Monitor {
            run_id: run_id.to_string(),
            started_at: started_at_unix,
            finished_at: None,
            inputs: Vec::new(),
            input_records: None,
            stages: Vec::new(),
            quarantined: BTreeMap::new(),
            quarantined_records: 0,
            contracts: Vec::new(),
            expected_order: None,
            chain_verified: None,
        }
    }

    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// Whether any inputs have been recorded (freshness evidence
    /// present). The pipeline hook records the Extract stage's
    /// outputs as inputs only when the caller recorded none —
    /// caller-provided inputs win, the hook fills in.
    pub fn has_inputs(&self) -> bool {
        !self.inputs.is_empty()
    }

    /// Run start: record one input file and its mtime (`None` when
    /// the mtime could not be read).
    pub fn record_input(&mut self, path: &str, mtime_unix: Option<i64>) {
        self.inputs.push(InputRef {
            path: path.to_string(),
            mtime_unix,
        });
    }

    /// Run-level input record count (e.g. discovered docs, or the
    /// Extract stage's output). Set by the driver once the count is
    /// known; unset means "one record per recorded input file".
    pub fn set_input_records(&mut self, n: u64) {
        self.input_records = Some(n);
    }

    pub fn input_records(&self) -> Option<u64> {
        self.input_records
    }

    /// One stage transition: the counts that actually flowed.
    pub fn record_stage(
        &mut self,
        stage: &str,
        records_in: u64,
        records_out: u64,
        comparable: bool,
    ) {
        self.stages.push(StageCount {
            stage: stage.to_string(),
            records_in,
            records_out,
            comparable,
        });
    }

    /// One quarantined input record (doc-level), with its reason.
    /// Feeds the quality rate AND the reasons map.
    pub fn record_quarantine(&mut self, reason: &str) {
        *self.quarantined.entry(reason.to_string()).or_default() += 1;
        self.quarantined_records += 1;
    }

    /// Sub-record quarantine events (e.g. quarantined chunks): they
    /// appear in the reasons map but do not feed the quality rate,
    /// whose denominator is input records.
    pub fn record_quarantine_event(&mut self, reason: &str, count: u64) {
        *self.quarantined.entry(reason.to_string()).or_default() += count;
    }

    /// The data contract in force for this run (name + version), when
    /// the run carries one. Never invent one: absent means
    /// uncontracted and the schema pillar says so. Replaces any
    /// contracts set before — single-contract callers only; runs
    /// with several contracts use [`Monitor::set_contracts`].
    pub fn set_contract(&mut self, name: &str, version: &str) {
        self.contracts = vec![(name.to_string(), version.to_string())];
    }

    /// The data contracts in force for this run, as (name, version)
    /// pairs. The pipeline collects these from its stages
    /// (`Stage::contracts`); the monitor never invents them. Sorted
    /// + deduped so the report is deterministic. Replaces any
    /// contracts set before.
    pub fn set_contracts(&mut self, contracts: &[(&str, &str)]) {
        let mut v: Vec<(String, String)> = contracts
            .iter()
            .map(|(n, ver)| (n.to_string(), ver.to_string()))
            .collect();
        v.sort();
        v.dedup();
        self.contracts = v;
    }

    /// The stage order this run was expected to execute.
    pub fn set_expected_order(&mut self, order: &[&str]) {
        self.expected_order = Some(order.iter().map(|s| s.to_string()).collect());
    }

    /// Whether the run's receipt chain verified.
    pub fn set_chain_verified(&mut self, verified: bool) {
        self.chain_verified = Some(verified);
    }

    /// Run finish. `finished_at_unix` is caller-supplied, like the
    /// start time.
    pub fn finish(&mut self, finished_at_unix: i64) {
        self.finished_at = Some(finished_at_unix);
    }

    /// Input record count for the volume / quality pillars: the
    /// explicit count when set, else one record per input file.
    fn input_count(&self) -> u64 {
        self.input_records.unwrap_or(self.inputs.len() as u64)
    }

    /// Evaluate all five pillars over the evidence recorded so far.
    pub fn report(&self) -> MonitorReport {
        let pillars = Pillars {
            freshness: self.eval_freshness(),
            quality: self.eval_quality(),
            volume: self.eval_volume(),
            schema: self.eval_schema(),
            lineage: self.eval_lineage(),
        };
        let worst = [
            pillars.freshness.status,
            pillars.quality.status,
            pillars.volume.status,
            pillars.schema.status,
            pillars.lineage.status,
        ]
        .into_iter()
        .max()
        .unwrap_or(Status::Ok);
        MonitorReport {
            run_id: self.run_id.clone(),
            started_at: self.started_at,
            finished_at: self.finished_at,
            worst,
            pillars,
        }
    }

    // -- Freshness: input mtimes vs run start. --------------------------

    fn eval_freshness(&self) -> PillarReport {
        let total = self.inputs.len();
        let mtimes: Vec<i64> = self.inputs.iter().filter_map(|i| i.mtime_unix).collect();
        if total == 0 {
            return PillarReport {
                status: Status::Warn,
                reason: "no inputs recorded — freshness unassessed".to_string(),
                details: json!({"inputs": 0, "inputs_with_mtime": 0}),
            };
        }
        if mtimes.is_empty() {
            return PillarReport {
                status: Status::Warn,
                reason: format!(
                    "no input mtimes recorded for {total} inputs — freshness unassessed"
                ),
                details: json!({"inputs": total, "inputs_with_mtime": 0}),
            };
        }
        // Age in whole days; a future mtime (clock skew, or a file
        // written after the run timestamp) counts as zero days old —
        // it is fresh, not negatively aged. (saturating_sub alone
        // would NOT do this: it saturates at i64::MIN, not at 0.)
        let ages_days: Vec<i64> = mtimes
            .iter()
            .map(|m| self.started_at.saturating_sub(*m).max(0) / SECONDS_PER_DAY)
            .collect();
        let newest_age_days = *ages_days.iter().min().unwrap_or(&0);
        let oldest_age_days = *ages_days.iter().max().unwrap_or(&0);
        let stale = ages_days
            .iter()
            .filter(|a| **a > FRESHNESS_WARN_AGE_DAYS)
            .count();
        let details = json!({
            "inputs": total,
            "inputs_with_mtime": mtimes.len(),
            "newest_age_days": newest_age_days,
            "oldest_age_days": oldest_age_days,
            "inputs_older_than_warn_days": stale,
        });
        // "All inputs older than N days" is exactly "the NEWEST input
        // is older than N days".
        if newest_age_days > FRESHNESS_FAIL_AGE_DAYS {
            PillarReport {
                status: Status::Fail,
                reason: format!(
                    "all {total} inputs older than {FRESHNESS_FAIL_AGE_DAYS}d (newest {newest_age_days}d old) — archival, not current"
                ),
                details,
            }
        } else if newest_age_days > FRESHNESS_WARN_AGE_DAYS {
            PillarReport {
                status: Status::Warn,
                reason: format!(
                    "all {total} inputs older than {FRESHNESS_WARN_AGE_DAYS}d (newest {newest_age_days}d old)"
                ),
                details,
            }
        } else {
            PillarReport {
                status: Status::Ok,
                reason: format!(
                    "{total} inputs, newest {newest_age_days}d old, oldest {oldest_age_days}d old"
                ),
                details,
            }
        }
    }

    // -- Volume: records in/out per stage. ------------------------------

    fn eval_volume(&self) -> PillarReport {
        let inputs = self.input_count();
        let outputs = self.stages.last().map(|s| s.records_out).unwrap_or(0);
        let stage_details: Vec<Value> = self
            .stages
            .iter()
            .map(|s| {
                // saturating_sub: an expanding stage (chunk turns 2
                // docs into 4 filemeta+chunks) drops nothing — a
                // plain subtraction would underflow and panic in
                // debug. Found wiring the ingest path (C8ing), whose
                // chunk stage expands by construction.
                let drop_pct = if s.comparable && s.records_in > 0 {
                    s.records_in.saturating_sub(s.records_out) * PERCENT_SCALE / s.records_in
                } else {
                    0
                };
                json!({
                    "stage": s.stage,
                    "records_in": s.records_in,
                    "records_out": s.records_out,
                    "comparable": s.comparable,
                    "drop_pct": drop_pct,
                })
            })
            .collect();
        let details = json!({
            "inputs": inputs,
            "outputs": outputs,
            "stages": stage_details,
        });
        if inputs < VOLUME_MIN_INPUT_RECORDS {
            return PillarReport {
                status: Status::Fail,
                reason: "run ingested 0 records — empty input is a silent failure, not a success"
                    .to_string(),
                details,
            };
        }
        // Total loss at a comparable stage: input in, nothing out.
        if let Some(s) = self
            .stages
            .iter()
            .find(|s| s.comparable && s.records_in > 0 && s.records_out == 0)
        {
            return PillarReport {
                status: Status::Fail,
                reason: format!(
                    "stage '{}' lost all {} records ({} in, 0 out)",
                    s.stage, s.records_in, s.records_in
                ),
                details,
            };
        }
        // Worst comparable drop, if any crosses the WARN line.
        let worst_drop = self
            .stages
            .iter()
            .filter(|s| s.comparable && s.records_in > 0)
            .map(|s| {
                (
                    s,
                    // saturating_sub, as above: expansion is a 0%
                    // drop, never an underflow.
                    s.records_in.saturating_sub(s.records_out) * PERCENT_SCALE / s.records_in,
                )
            })
            .max_by_key(|(_, pct)| *pct);
        if let Some((s, pct)) = worst_drop {
            if pct >= VOLUME_DROP_WARN_PCT {
                return PillarReport {
                    status: Status::Warn,
                    reason: format!(
                        "stage '{}' dropped {pct}% of records ({} in, {} out)",
                        s.stage, s.records_in, s.records_out
                    ),
                    details,
                };
            }
        }
        PillarReport {
            status: Status::Ok,
            reason: format!(
                "{inputs} records in, {outputs} out across {} stages",
                self.stages.len()
            ),
            details,
        }
    }

    // -- Schema: contract name+version(s) in force, else uncontracted. --

    fn eval_schema(&self) -> PillarReport {
        if self.contracts.is_empty() {
            return PillarReport {
                status: Status::Warn,
                reason: "no data contract in force — schema drift unguarded (uncontracted)"
                    .to_string(),
                details: json!({"contract": Value::Null, "contracts": []}),
            };
        }
        let refs: Vec<String> = self
            .contracts
            .iter()
            .map(|(name, version)| format!("{name}@{version}"))
            .collect();
        // "contract" is the first (sorted) ref, kept for
        // single-contract consumers; "contracts" is the full list.
        let details = json!({"contract": refs[0], "contracts": refs});
        if refs.len() == 1 {
            PillarReport {
                status: Status::Ok,
                reason: format!("contract {} in force", refs[0]),
                details,
            }
        } else {
            PillarReport {
                status: Status::Ok,
                reason: format!("{} contracts in force: {}", refs.len(), refs.join(", ")),
                details,
            }
        }
    }

    // -- Quality: quarantine counts + reasons. --------------------------

    fn eval_quality(&self) -> PillarReport {
        let quarantined_records = self.quarantined_records;
        let events: u64 = self.quarantined.values().sum();
        let inputs = self.input_count();
        // Rate over input records; with zero inputs any quarantine is
        // a 100% rate (the volume pillar already FAILs that run).
        let rate_pct = if inputs == 0 {
            PERCENT_SCALE
        } else {
            quarantined_records * PERCENT_SCALE / inputs
        };
        // One-decimal float rate for the details (the verdict uses the
        // integer rate above, so the two can never disagree by more
        // than rounding).
        let rate_pct_f = if inputs == 0 {
            100.0
        } else {
            ((quarantined_records as f64 / inputs as f64) * 1000.0).round() / 10.0
        };
        let top_reason = self
            .quarantined
            .iter()
            .max_by_key(|(_, count)| *count)
            .map(|(reason, count)| format!("{reason} (x{count})"));
        let details = json!({
            "quarantined_records": quarantined_records,
            "quarantine_events": events,
            "inputs": inputs,
            "quarantine_rate_pct": rate_pct_f,
            "reasons": self.quarantined,
        });
        if quarantined_records == 0 {
            return PillarReport {
                status: Status::Ok,
                reason: if events == 0 {
                    "no records quarantined".to_string()
                } else {
                    format!("no records quarantined ({events} sub-record quarantine events)")
                },
                details,
            };
        }
        if rate_pct >= QUALITY_QUARANTINE_FAIL_PCT {
            PillarReport {
                status: Status::Fail,
                reason: format!(
                    "{quarantined_records} of {inputs} records quarantined ({rate_pct}%): {}",
                    top_reason.unwrap_or_default()
                ),
                details,
            }
        } else if quarantined_records >= QUALITY_QUARANTINE_WARN_COUNT {
            PillarReport {
                status: Status::Warn,
                reason: format!(
                    "{quarantined_records} of {inputs} records quarantined ({rate_pct}%): {}",
                    top_reason.unwrap_or_default()
                ),
                details,
            }
        } else {
            // Unreachable: quarantined_records > 0 implies >= 1 ==
            // QUALITY_QUARANTINE_WARN_COUNT. Kept explicit so a future
            // threshold change cannot silently fall through to OK.
            PillarReport {
                status: Status::Ok,
                reason: "no records quarantined".to_string(),
                details,
            }
        }
    }

    // -- Lineage: the stage graph actually executed. --------------------

    fn eval_lineage(&self) -> PillarReport {
        let executed: Vec<String> = self.stages.iter().map(|s| s.stage.clone()).collect();
        let details = json!({
            "stages_executed": executed,
            "expected_order": self.expected_order,
            "chain_verified": self.chain_verified,
        });
        if executed.is_empty() {
            return PillarReport {
                status: Status::Fail,
                reason: "no stages executed — run has no lineage".to_string(),
                details,
            };
        }
        if self.chain_verified == Some(false) {
            return PillarReport {
                status: Status::Fail,
                reason: "receipt chain does not verify — lineage broken".to_string(),
                details,
            };
        }
        // A stage recorded twice: re-execution, or one Monitor reused
        // across two runs. Worth flagging, not fatal.
        let mut seen = std::collections::HashSet::new();
        let duplicate = executed.iter().find(|s| !seen.insert(*s)).cloned();
        if let Some(dup) = duplicate {
            return PillarReport {
                status: Status::Warn,
                reason: format!("stage '{dup}' recorded more than once"),
                details,
            };
        }
        if let Some(expected) = &self.expected_order {
            if *expected != executed {
                return PillarReport {
                    status: Status::Warn,
                    reason: format!(
                        "executed order differs from expected: [{}] vs [{}]",
                        executed.join(", "),
                        expected.join(", ")
                    ),
                    details,
                };
            }
        }
        PillarReport {
            status: Status::Ok,
            reason: format!("{} stages executed in order: {}", executed.len(), executed.join(" -> ")),
            details,
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    /// Run start for tests: a fixed timestamp, never the wall clock.
    const STARTED_AT: i64 = 1_763_000_000;

    /// An mtime `days` before the run start. Tests build ages from
    /// the named threshold constants, never from literals.
    fn days_before_start(days: i64) -> i64 {
        STARTED_AT - days * SECONDS_PER_DAY
    }

    /// A healthy run: fresh inputs, full volume, contracted, clean,
    /// six stages in the expected order, chain verified.
    fn healthy_monitor() -> Monitor {
        let mut m = Monitor::new("test-run", STARTED_AT);
        m.record_input("/src/a.txt", Some(days_before_start(1)));
        m.record_input("/src/b.txt", Some(days_before_start(2)));
        m.set_input_records(2);
        m.set_contract("evidence-db", "3.2.0");
        m.set_expected_order(&["custody", "parse", "extract", "embed", "stage", "guard"]);
        m.record_stage("custody", 0, 2, false);
        m.record_stage("parse", 2, 5, false);
        m.record_stage("extract", 5, 3, false);
        m.record_stage("embed", 5, 5, true);
        m.record_stage("stage", 5, 5, true);
        m.record_stage("guard", 4, 4, true);
        m.set_chain_verified(true);
        m.finish(STARTED_AT);
        m
    }

    // -- Freshness ------------------------------------------------------

    #[test]
    fn freshness_ok_fresh_inputs() {
        let r = healthy_monitor().report();
        assert_eq!(r.pillars.freshness.status, Status::Ok);
        assert_eq!(r.pillars.freshness.details["newest_age_days"], 1);
    }

    #[test]
    fn freshness_warn_all_inputs_stale() {
        let mut m = Monitor::new("stale", STARTED_AT);
        // Every input older than the WARN threshold (by 1 and 10 days).
        m.record_input("/src/old-a.txt", Some(days_before_start(FRESHNESS_WARN_AGE_DAYS + 1)));
        m.record_input("/src/old-b.txt", Some(days_before_start(FRESHNESS_WARN_AGE_DAYS + 10)));
        m.set_input_records(2);
        let r = m.report();
        assert_eq!(r.pillars.freshness.status, Status::Warn);
        assert!(r.pillars.freshness.reason.contains("older than"));
    }

    #[test]
    fn freshness_ok_when_one_input_fresh() {
        let mut m = Monitor::new("mixed", STARTED_AT);
        m.record_input("/src/old.txt", Some(days_before_start(FRESHNESS_WARN_AGE_DAYS + 100)));
        m.record_input("/src/new.txt", Some(days_before_start(0)));
        m.set_input_records(2);
        let r = m.report();
        // WARN needs ALL inputs stale; one fresh input is enough for OK.
        assert_eq!(r.pillars.freshness.status, Status::Ok);
    }

    #[test]
    fn freshness_fail_all_inputs_ancient() {
        let mut m = Monitor::new("ancient", STARTED_AT);
        m.record_input("/src/arc.txt", Some(days_before_start(FRESHNESS_FAIL_AGE_DAYS + 1)));
        m.set_input_records(1);
        let r = m.report();
        assert_eq!(r.pillars.freshness.status, Status::Fail);
    }

    #[test]
    fn freshness_warn_no_mtimes() {
        let mut m = Monitor::new("no-mtime", STARTED_AT);
        m.record_input("/src/ghost.txt", None);
        m.set_input_records(1);
        let r = m.report();
        assert_eq!(r.pillars.freshness.status, Status::Warn);
        assert!(r.pillars.freshness.reason.contains("no input mtimes"));
    }

    #[test]
    fn freshness_warn_no_inputs() {
        let m = Monitor::new("no-inputs", STARTED_AT);
        let r = m.report();
        assert_eq!(r.pillars.freshness.status, Status::Warn);
    }

    #[test]
    fn freshness_future_mtime_counts_as_zero_days() {
        // A file written after the run timestamp (clock skew, or a
        // fixed test timestamp older than the fixture) is fresh —
        // its age is zero days, never negative.
        let mut m = Monitor::new("future", STARTED_AT);
        m.record_input("/src/new.txt", Some(STARTED_AT + SECONDS_PER_DAY));
        m.set_input_records(1);
        let r = m.report();
        assert_eq!(r.pillars.freshness.status, Status::Ok);
        assert_eq!(r.pillars.freshness.details["newest_age_days"], 0);
        assert_eq!(r.pillars.freshness.details["oldest_age_days"], 0);
    }

    // -- Volume ---------------------------------------------------------

    #[test]
    fn volume_ok_healthy_run() {
        let r = healthy_monitor().report();
        assert_eq!(r.pillars.volume.status, Status::Ok);
        assert_eq!(r.pillars.volume.details["inputs"], 2);
    }

    #[test]
    fn volume_fail_zero_input_run() {
        // A run with zero input records must flag volume FAIL, not
        // silently succeed. Built from the constant: one below the
        // minimum is zero.
        let mut m = Monitor::new("empty", STARTED_AT);
        m.set_input_records(VOLUME_MIN_INPUT_RECORDS - 1);
        let r = m.report();
        assert_eq!(r.pillars.volume.status, Status::Fail);
    }

    #[test]
    fn volume_fail_no_inputs_at_all() {
        // No inputs recorded and no count set: input count falls back
        // to zero files, which is still a FAIL.
        let m = Monitor::new("nothing", STARTED_AT);
        assert_eq!(m.report().pillars.volume.status, Status::Fail);
    }

    #[test]
    fn volume_warn_at_drop_threshold() {
        let mut m = Monitor::new("drop", STARTED_AT);
        m.set_input_records(PERCENT_SCALE);
        // A drop of exactly the WARN percentage: 100 in, 10 out.
        let out = PERCENT_SCALE * (PERCENT_SCALE - VOLUME_DROP_WARN_PCT) / PERCENT_SCALE;
        m.record_stage("embed", PERCENT_SCALE, out, true);
        let r = m.report();
        assert_eq!(r.pillars.volume.status, Status::Warn);
        assert_eq!(r.pillars.volume.details["stages"][0]["drop_pct"], VOLUME_DROP_WARN_PCT);
    }

    #[test]
    fn volume_fail_total_drop_at_comparable_stage() {
        let mut m = Monitor::new("total-drop", STARTED_AT);
        m.set_input_records(5);
        m.record_stage("embed", 5, 0, true);
        let r = m.report();
        assert_eq!(r.pillars.volume.status, Status::Fail);
        assert!(r.pillars.volume.reason.contains("lost all 5 records"));
    }

    #[test]
    fn volume_ok_comparable_expansion_drops_nothing() {
        // chunk turns 2 docs into 4 filemeta+chunks: expansion is a
        // 0% drop, never an underflow panic. Found wiring the ingest
        // path (C8ing), whose chunk stage expands by construction —
        // the plain subtraction used to panic here in debug.
        let mut m = Monitor::new("expand", STARTED_AT);
        m.set_input_records(2);
        m.record_stage("chunk", 2, 4, true);
        let r = m.report();
        assert_eq!(r.pillars.volume.status, Status::Ok);
        assert_eq!(r.pillars.volume.details["stages"][0]["drop_pct"], 0);
    }

    #[test]
    fn volume_ignores_incomparable_drop() {
        // docs -> chunks is a unit change, not a loss: 100 docs in,
        // 0 chunks out is NOT a volume verdict (the quality pillar
        // catches zero-chunk docs via quarantine instead).
        let mut m = Monitor::new("units", STARTED_AT);
        m.set_input_records(PERCENT_SCALE);
        m.record_stage("parse", PERCENT_SCALE, 0, false);
        let r = m.report();
        assert_eq!(r.pillars.volume.status, Status::Ok);
    }

    // -- Schema ---------------------------------------------------------

    #[test]
    fn schema_ok_contracted() {
        let r = healthy_monitor().report();
        assert_eq!(r.pillars.schema.status, Status::Ok);
        assert_eq!(r.pillars.schema.details["contract"], "evidence-db@3.2.0");
    }

    #[test]
    fn schema_warn_uncontracted() {
        let m = Monitor::new("bare", STARTED_AT);
        let r = m.report();
        assert_eq!(r.pillars.schema.status, Status::Warn);
        assert!(r.pillars.schema.details["contract"].is_null());
    }

    #[test]
    fn schema_ok_multiple_contracts() {
        // The ingest path seals ten contracts (D2: file, filemeta,
        // chunk, entity, edge, quarantine, chained-line, run-params,
        // manifest, embedding): the pillar lists them sorted, with the
        // first kept in "contract" for single-contract consumers.
        // A duplicate ref is deduped, never double-counted.
        let mut m = Monitor::new("multi", STARTED_AT);
        m.set_contracts(&[
            ("manifest", "1.3.0"),
            ("chunk", "1.1.0"),
            ("chunk", "1.1.0"),
        ]);
        let r = m.report();
        assert_eq!(r.pillars.schema.status, Status::Ok);
        assert!(r.pillars.schema.reason.contains("2 contracts in force"));
        assert!(r.pillars.schema.reason.contains("chunk@1.1.0"));
        assert!(r.pillars.schema.reason.contains("manifest@1.3.0"));
        assert_eq!(r.pillars.schema.details["contracts"][0], "chunk@1.1.0");
        assert_eq!(r.pillars.schema.details["contracts"][1], "manifest@1.3.0");
        assert_eq!(
            r.pillars.schema.details["contracts"].as_array().unwrap().len(),
            2
        );
        assert_eq!(r.pillars.schema.details["contract"], "chunk@1.1.0");
    }

    #[test]
    fn set_contract_replaces_contract_list() {
        // Single-contract callers overwrite whatever was set before.
        let mut m = Monitor::new("replace", STARTED_AT);
        m.set_contracts(&[("chunk", "1.1.0"), ("manifest", "1.3.0")]);
        m.set_contract("evidence-db", "3.2.0");
        let r = m.report();
        assert_eq!(r.pillars.schema.details["contract"], "evidence-db@3.2.0");
        assert_eq!(
            r.pillars.schema.details["contracts"].as_array().unwrap().len(),
            1
        );
    }

    // -- Quality ----------------------------------------------------------

    #[test]
    fn quality_ok_no_quarantine() {
        let r = healthy_monitor().report();
        assert_eq!(r.pillars.quality.status, Status::Ok);
    }

    #[test]
    fn quality_warn_one_quarantine() {
        let mut m = Monitor::new("one-bad", STARTED_AT);
        m.set_input_records(PERCENT_SCALE);
        for _ in 0..QUALITY_QUARANTINE_WARN_COUNT {
            m.record_quarantine("binary content, not text");
        }
        let r = m.report();
        assert_eq!(r.pillars.quality.status, Status::Warn);
        assert_eq!(r.pillars.quality.details["quarantined_records"], 1);
        assert_eq!(
            r.pillars.quality.details["reasons"]["binary content, not text"],
            1
        );
    }

    #[test]
    fn quality_fail_at_quarantine_rate_threshold() {
        let mut m = Monitor::new("rotting", STARTED_AT);
        m.set_input_records(PERCENT_SCALE);
        // Exactly the FAIL percentage quarantined.
        for _ in 0..QUALITY_QUARANTINE_FAIL_PCT {
            m.record_quarantine("unparseable");
        }
        let r = m.report();
        assert_eq!(r.pillars.quality.status, Status::Fail);
        assert_eq!(
            r.pillars.quality.details["quarantine_rate_pct"].as_f64(),
            Some(10.0)
        );
    }

    #[test]
    fn quality_chunk_events_do_not_feed_rate() {
        // Sub-record events surface in the reasons map but must not
        // turn a clean doc-level run into a FAIL.
        let mut m = Monitor::new("chunky", STARTED_AT);
        m.set_input_records(2);
        m.record_quarantine_event("chunk too short", 50);
        let r = m.report();
        assert_eq!(r.pillars.quality.status, Status::Ok);
        assert_eq!(r.pillars.quality.details["quarantine_events"], 50);
        assert_eq!(r.pillars.quality.details["quarantined_records"], 0);
    }

    // -- Lineage --------------------------------------------------------

    #[test]
    fn lineage_ok_expected_order_and_verified_chain() {
        let r = healthy_monitor().report();
        assert_eq!(r.pillars.lineage.status, Status::Ok);
        assert_eq!(r.pillars.lineage.details["stages_executed"].as_array().unwrap().len(), 6);
    }

    #[test]
    fn lineage_fail_no_stages() {
        let m = Monitor::new("no-stages", STARTED_AT);
        assert_eq!(m.report().pillars.lineage.status, Status::Fail);
    }

    #[test]
    fn lineage_fail_chain_broken() {
        let mut m = healthy_monitor();
        m.set_chain_verified(false);
        assert_eq!(m.report().pillars.lineage.status, Status::Fail);
    }

    #[test]
    fn lineage_warn_order_mismatch() {
        let mut m = Monitor::new("shuffled", STARTED_AT);
        m.set_expected_order(&["a", "b", "c"]);
        m.record_stage("a", 1, 1, true);
        m.record_stage("c", 1, 1, true);
        m.record_stage("b", 1, 1, true);
        let r = m.report();
        assert_eq!(r.pillars.lineage.status, Status::Warn);
    }

    #[test]
    fn lineage_warn_duplicate_stage() {
        let mut m = Monitor::new("twice", STARTED_AT);
        m.record_stage("embed", 5, 5, true);
        m.record_stage("embed", 5, 5, true);
        assert_eq!(m.report().pillars.lineage.status, Status::Warn);
    }

    // -- Report shape ---------------------------------------------------

    #[test]
    fn worst_status_is_max_over_pillars() {
        // Healthy except uncontracted schema (WARN) -> worst WARN.
        let mut m = healthy_monitor();
        m.contracts.clear();
        assert_eq!(m.report().worst, Status::Warn);
        // Plus a FAIL pillar -> worst FAIL.
        let mut m2 = healthy_monitor();
        m2.set_input_records(VOLUME_MIN_INPUT_RECORDS - 1);
        assert_eq!(m2.report().worst, Status::Fail);
        // Fully healthy -> worst OK.
        assert_eq!(healthy_monitor().report().worst, Status::Ok);
    }

    #[test]
    fn reasons_are_single_line() {
        let r = healthy_monitor().report();
        for p in [
            &r.pillars.freshness,
            &r.pillars.quality,
            &r.pillars.volume,
            &r.pillars.schema,
            &r.pillars.lineage,
        ] {
            assert!(!p.reason.contains('\n'), "reason has newline: {}", p.reason);
        }
        // And on a failing report too.
        let r2 = Monitor::new("bad", STARTED_AT).report();
        for p in [
            &r2.pillars.freshness,
            &r2.pillars.quality,
            &r2.pillars.volume,
            &r2.pillars.schema,
            &r2.pillars.lineage,
        ] {
            assert!(!p.reason.contains('\n'), "reason has newline: {}", p.reason);
        }
    }

    #[test]
    fn report_serializes_to_monitors_json_shape() {
        let v = healthy_monitor().report().to_json();
        assert_eq!(v["run_id"], "test-run");
        assert_eq!(v["worst"], "ok");
        assert_eq!(v["pillars"]["freshness"]["status"], "ok");
        assert_eq!(v["pillars"]["quality"]["status"], "ok");
        assert_eq!(v["pillars"]["volume"]["status"], "ok");
        assert_eq!(v["pillars"]["schema"]["status"], "ok");
        assert_eq!(v["pillars"]["lineage"]["status"], "ok");
        assert!(v["pillars"]["volume"]["details"]["inputs"].is_number());
    }

    // -- Local-only: no network dependency, ever. ----------------------

    #[test]
    fn no_network_dependency() {
        // CHIMNEY's telemetry-zero is load-bearing (BENCHMARK §3): the
        // monitor crate must never gain an outbound call. This pins
        // the Cargo.toml to zero network crates.
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let text = std::fs::read_to_string(&manifest).expect("read own Cargo.toml");
        for banned in ["reqwest", "hyper", "ureq"] {
            assert!(
                !text.contains(banned),
                "etl-monitor Cargo.toml must not depend on {banned}"
            );
        }
    }
}
