//! Schema drift detection + drift-mode gating (CHIMNEY 10/10 E9,
//! R1 §1 steal #1 — Fivetran's automatic schema drift handling,
//! adapted to local-first fail-closed Rust).
//!
//! A contract pins a shape. The world moves: producers add a field,
//! drop a field, or change a field's type. This module answers two
//! questions, separately:
//!
//! 1. **What drifted?** [`Contract::detect_drift`] compares one
//!    record's observed shape against the pinned contract and returns
//!    a [`DriftReport`] listing added / removed / changed fields with
//!    counts. Drift is an observed FACT: it is reported whether or
//!    not the contract's `freeze` flag would reject it (a
//!    `freeze: false` contract still drifts — it just doesn't reject).
//! 2. **What do we do about it?** [`DriftMode`], configured per
//!    contract (`drift_mode` in the YAML, default `freeze`):
//!    - `freeze` — reject the record (the C5 behavior, UNCHANGED).
//!      [`Contract::validate_gated`] returns the same first
//!      violation [`Contract::validate`] would.
//!    - `warn` — accept the record and record the drift in the run's
//!      drift report ([`RunDriftReport`]).
//!    - `absorb` — accept + record + PROPOSE a contract bump
//!      ([`ContractBumpProposal`]). The proposal is a written
//!      artifact, never an auto-bump: no code path in this crate (or
//!      any caller) applies it. Auto-bumping a contract version is
//!      FORBIDDEN — a human edits the YAML and bumps the version.
//!
//! Two failures are NEVER drift-accepted, in any mode: a record that
//! is not a JSON object (no shape to absorb) and a vector-dimension
//! mismatch (corrupt data — the loader's DB enforces dims, so
//! accepting the row would only move the failure to the post-load
//! checks with a worse error). The drift report still RECORDS a dims
//! mismatch (as a `changed` entry, when run parameters pin dims) —
//! the gate rejects it, the report surfaces it.
//!
//! Detection mirrors validation exactly: [`detect_drift`] walks the
//! same structure as `validate_object`/`check_field` (required /
//! optional / unknown fields, nested `properties` / `item_shape` /
//! `value_types` / `value_shape`, the reserved `contract_version`
//! exemption, map keys never "unknown"), but collects EVERY drift
//! instead of failing on the first violation. Agreement property
//! (pinned by test): under a frozen contract,
//! `validate().is_ok() == detect_drift().is_empty()`.

use crate::{
    json_type_name, join_path, Contract, ContractSchema, ContractViolation, FieldSpec,
    FieldType, ValidationParams, CONTRACT_VERSION_FIELD,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

/// How one contract version responds to shape drift.
///
/// Configured per contract in the YAML (`drift_mode: warn`) or by a
/// run-time override ([`Contract::with_drift_mode`]). Default
/// [`DriftMode::Freeze`] — the C5 behavior, unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DriftMode {
    /// Reject the record (default).
    #[default]
    Freeze,
    /// Accept the record; record the drift in the run's drift report.
    Warn,
    /// Accept + record + propose a contract bump (a written artifact —
    /// never an auto-bump).
    Absorb,
}

impl DriftMode {
    /// Lowercase name, as written in YAML / on the CLI.
    pub fn name(self) -> &'static str {
        match self {
            DriftMode::Freeze => "freeze",
            DriftMode::Warn => "warn",
            DriftMode::Absorb => "absorb",
        }
    }

    /// True when drifted records are accepted (`warn` / `absorb`).
    pub fn accepts_drift(self) -> bool {
        !matches!(self, DriftMode::Freeze)
    }

    /// True when the mode proposes a contract bump (`absorb` only —
    /// `warn` records drift and never proposes).
    pub fn proposes_bump(self) -> bool {
        matches!(self, DriftMode::Absorb)
    }
}

impl FromStr for DriftMode {
    type Err = String;

    /// Parse `freeze` / `warn` / `absorb` (exact lowercase — a typo is
    /// a failure, never a silent default).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "freeze" => Ok(DriftMode::Freeze),
            "warn" => Ok(DriftMode::Warn),
            "absorb" => Ok(DriftMode::Absorb),
            other => Err(format!(
                "unknown drift mode '{other}' (expected freeze, warn, or absorb)"
            )),
        }
    }
}

impl std::fmt::Display for DriftMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// One drifted field: added, removed, or type-changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DriftKind {
    /// A field present in the record but not in the contract.
    Added,
    /// A field present in the contract but holding a different type
    /// (or vector length) in the record.
    Changed,
    /// A REQUIRED contract field absent from the record. An absent
    /// OPTIONAL field is not drift — optional means may-absent.
    Removed,
}

impl DriftKind {
    /// Lowercase name.
    pub fn name(self) -> &'static str {
        match self {
            DriftKind::Added => "added",
            DriftKind::Changed => "changed",
            DriftKind::Removed => "removed",
        }
    }
}

/// One drifted field, with the contract side and the observed side.
///
/// Convention: `expected` is the contract's side (a type description,
/// or a `vector[N]` length for dims drift); `found` is the observed
/// side (a JSON type name, or a `vector[N]` length). Added entries
/// have `expected: None`; removed entries have `found: None`.
/// `count` is the number of records merged into this entry (1 for a
/// per-record report; summed by [`DriftReport::merge`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriftEntry {
    /// Dotted path (`receipts[0].receipt_id`, `files["a.jsonl"].dims`).
    /// `"$"` is the record root (a non-object record).
    pub field: String,
    pub kind: DriftKind,
    pub expected: Option<String>,
    pub found: Option<String>,
    pub count: u64,
}

impl DriftEntry {
    /// Merge key: entries with the same key collapse into one entry
    /// with summed counts.
    fn key(&self) -> (&str, DriftKind, Option<&str>, Option<&str>) {
        (
            self.field.as_str(),
            self.kind,
            self.expected.as_deref(),
            self.found.as_deref(),
        )
    }
}

/// The drift observed between records and one contract.
///
/// A per-record report comes from [`Contract::detect_drift`]
/// (`records_checked == 1`); a run aggregates per-record reports
/// with [`DriftReport::merge`] (or [`RunDriftReport::record`]).
/// Entries are kept sorted by (field, kind, expected, found) so the
/// serialized report is deterministic.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DriftReport {
    /// Contract name (e.g. `"embedding"`).
    pub contract: String,
    /// Contract version the records were compared against.
    pub contract_version: String,
    /// The mode that governed the gate when this drift was observed.
    pub mode: DriftMode,
    /// Drifted fields, sorted by (field, kind, expected, found).
    #[serde(default)]
    pub entries: Vec<DriftEntry>,
    /// Records compared (1 for a per-record report).
    pub records_checked: u64,
    /// Records with at least one drifted field.
    pub records_with_drift: u64,
}

impl DriftReport {
    /// An empty report for one contract under one mode.
    pub fn new(contract: &str, contract_version: &str, mode: DriftMode) -> Self {
        DriftReport {
            contract: contract.to_string(),
            contract_version: contract_version.to_string(),
            mode,
            entries: Vec::new(),
            records_checked: 0,
            records_with_drift: 0,
        }
    }

    /// True when no field drifted.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total added-field occurrences (summed `count`s).
    pub fn added_count(&self) -> u64 {
        self.count_of(DriftKind::Added)
    }

    /// Total removed-field occurrences (summed `count`s).
    pub fn removed_count(&self) -> u64 {
        self.count_of(DriftKind::Removed)
    }

    /// Total changed-field occurrences (summed `count`s).
    pub fn changed_count(&self) -> u64 {
        self.count_of(DriftKind::Changed)
    }

    /// Total drifted-field occurrences across all kinds.
    pub fn total_drifted_fields(&self) -> u64 {
        self.entries.iter().map(|e| e.count).sum()
    }

    fn count_of(&self, kind: DriftKind) -> u64 {
        self.entries
            .iter()
            .filter(|e| e.kind == kind)
            .map(|e| e.count)
            .sum()
    }

    /// Merge another report for the SAME contract into this one:
    /// entries with the same (field, kind, expected, found) collapse
    /// with summed counts; record counters sum. The mode is kept from
    /// `self` (the mode is a run-level property — a mid-run mode
    /// change is a caller bug, and the first mode wins rather than
    /// silently switching). Merging reports for different contracts
    /// is a caller bug: the entries still merge (the fields are the
    /// data), but the contract name/version stay `self`'s — callers
    /// that aggregate across contracts use [`RunDriftReport`], which
    /// keys by contract name.
    pub fn merge(&mut self, other: DriftReport) {
        for entry in other.entries {
            match self.entries.iter_mut().find(|e| e.key() == entry.key()) {
                Some(existing) => existing.count += entry.count,
                None => self.entries.push(entry),
            }
        }
        self.entries.sort_by(|a, b| a.key().cmp(&b.key()));
        self.records_checked += other.records_checked;
        self.records_with_drift += other.records_with_drift;
    }
}

/// The run's drift report: one [`DriftReport`] per gated contract,
/// keyed by contract name. A contract with zero drift still appears
/// (with empty entries and its `records_checked`) — its presence
/// proves the gate ran; its absence would be ambiguous.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunDriftReport {
    #[serde(default)]
    pub contracts: BTreeMap<String, DriftReport>,
}

impl RunDriftReport {
    /// True when no contract drifted (empty reports still count as
    /// no drift — they prove the gate ran clean).
    pub fn is_empty(&self) -> bool {
        self.contracts.values().all(|r| r.is_empty())
    }

    /// Total records with drift across all contracts.
    pub fn total_records_with_drift(&self) -> u64 {
        self.contracts.values().map(|r| r.records_with_drift).sum()
    }

    /// Total drifted-field occurrences across all contracts.
    pub fn total_drifted_fields(&self) -> u64 {
        self.contracts
            .values()
            .map(|r| r.total_drifted_fields())
            .sum()
    }

    /// Merge one per-record (or per-batch) report into the run report,
    /// keyed by contract name. Empty reports merge too — they carry
    /// the `records_checked` count that proves the gate ran.
    pub fn record(&mut self, report: DriftReport) {
        match self.contracts.get_mut(&report.contract) {
            Some(existing) => existing.merge(report),
            None => {
                self.contracts.insert(report.contract.clone(), report);
            }
        }
    }
}

/// The outcome of the mode-aware gate
/// ([`Contract::validate_gated`]).
#[derive(Debug, Clone)]
pub enum GateOutcome {
    /// The record is accepted. Under `freeze` the drift is always
    /// empty (a drifted record is rejected); under `warn`/`absorb`
    /// it carries what drifted.
    Accepted { drift: DriftReport },
    /// The record is rejected. The violation is the same first
    /// violation [`Contract::validate`] reports (unchanged behavior
    /// under `freeze`); the drift report carries the FULL drift
    /// picture (every drifted field, not just the first).
    Rejected {
        violation: ContractViolation,
        drift: DriftReport,
    },
}

impl GateOutcome {
    /// True for [`GateOutcome::Accepted`].
    pub fn is_accepted(&self) -> bool {
        matches!(self, GateOutcome::Accepted { .. })
    }

    /// The drift report, on either outcome.
    pub fn drift(&self) -> &DriftReport {
        match self {
            GateOutcome::Accepted { drift } | GateOutcome::Rejected { drift, .. } => drift,
        }
    }

    /// The violation, when rejected.
    pub fn violation(&self) -> Option<&ContractViolation> {
        match self {
            GateOutcome::Accepted { .. } => None,
            GateOutcome::Rejected { violation, .. } => Some(violation),
        }
    }
}

/// MAJOR vs MINOR bump: removing a field or changing a type breaks
/// existing records (MAJOR); adding optional fields does not (MINOR).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BumpKind {
    Minor,
    Major,
}

/// One field the proposal adds (always OPTIONAL — existing records
/// lack it, so a required addition would break them).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProposedField {
    /// Dotted path (a top-level name, or a nested path like
    /// `usage.prompt_tokens` — a human applies it to the nested shape).
    pub path: String,
    /// Inferred ODCS `logicalType` from the observed JSON value.
    pub logical_type: String,
    /// True when the only observed value was `null` (the type is a
    /// guess — see `note`).
    pub nullable: bool,
    /// Caveat for the human applying the proposal, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// One field the proposal changes (a breaking change — the human
/// decides whether the new type is right).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChangedFieldProposal {
    pub field: String,
    /// The contract's declared type.
    pub from_type: String,
    /// The observed type.
    pub to_type: String,
}

/// A proposed contract bump, generated from an absorb-mode drift
/// report. A WRITTEN ARTIFACT ONLY: applying it means a human edits
/// the contract YAML, adds/removes/changes the fields, and bumps the
/// version. Nothing in this crate (or any caller) applies a proposal
/// — there is no code path from a proposal to a contract file, by
/// design. Auto-bumping a contract version is FORBIDDEN.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContractBumpProposal {
    pub contract: String,
    pub from_version: String,
    pub proposed_version: String,
    pub bump: BumpKind,
    /// Fields to ADD as optional (inferred types — a human verifies).
    #[serde(default)]
    pub added_fields: Vec<ProposedField>,
    /// Required fields the producer stopped sending (breaking).
    #[serde(default)]
    pub removed_fields: Vec<String>,
    /// Fields whose type changed (breaking).
    #[serde(default)]
    pub changed_fields: Vec<ChangedFieldProposal>,
    /// The run that observed the drift (may be empty when unknown).
    pub generated_by_run: String,
    /// Unix seconds when the proposal was generated.
    pub generated_at_unix: u64,
    /// The standing caveat, carried on every proposal.
    pub note: String,
}

impl ContractBumpProposal {
    /// The caveat every proposal carries: this file proposes, a human
    /// disposes.
    pub const PROPOSAL_NOTE: &'static str = "PROPOSAL ONLY — this file never applies itself. A human edits the contract YAML, applies the field changes, and bumps the version. Added fields are proposed as OPTIONAL (existing records lack them). Removed/changed fields are breaking changes: verify the producer really dropped/changed them before bumping MAJOR.";

    /// The artifact file name:
    /// `<contract>-<from>-to-<to>.proposal.json`.
    pub fn file_name(&self) -> String {
        format!(
            "{}-{}-to-{}.proposal.json",
            self.contract, self.from_version, self.proposed_version
        )
    }

    /// Build a proposal from an absorb-mode drift report, or `None`
    /// when there is nothing to propose: the report is empty, the
    /// mode is not `absorb` (`warn` records drift and never
    /// proposes), the only drift is metadata (a `contract_version`
    /// mismatch or a non-object record — neither is a field change),
    /// or the report's version is not semver (a hand-built report —
    /// contracts validate semver at parse, so this is unreachable
    /// for real reports; fail closed anyway).
    pub fn from_report(report: &DriftReport, run_id: &str) -> Option<Self> {
        if report.mode != DriftMode::Absorb || report.is_empty() {
            return None;
        }
        let mut added_fields: Vec<ProposedField> = Vec::new();
        let mut removed_fields: Vec<String> = Vec::new();
        let mut changed_fields: Vec<ChangedFieldProposal> = Vec::new();
        for entry in &report.entries {
            // Metadata, not fields: a contract_version mismatch is a
            // producer-version signal (the field is reserved metadata,
            // never a bumpable field), and "$" is a non-object record
            // (no shape to propose). Both stay in the drift report;
            // neither belongs in a bump proposal.
            if entry.field == CONTRACT_VERSION_FIELD || entry.field == "$" {
                continue;
            }
            match entry.kind {
                DriftKind::Added => {
                    let (logical_type, nullable, note) =
                        infer_proposed_type(entry.found.as_deref());
                    added_fields.push(ProposedField {
                        path: entry.field.clone(),
                        logical_type,
                        nullable,
                        note,
                    });
                }
                DriftKind::Removed => removed_fields.push(entry.field.clone()),
                DriftKind::Changed => changed_fields.push(ChangedFieldProposal {
                    field: entry.field.clone(),
                    from_type: entry.expected.clone().unwrap_or_default(),
                    to_type: entry.found.clone().unwrap_or_default(),
                }),
            }
        }
        if added_fields.is_empty() && removed_fields.is_empty() && changed_fields.is_empty() {
            return None;
        }
        let bump = if removed_fields.is_empty() && changed_fields.is_empty() {
            BumpKind::Minor
        } else {
            BumpKind::Major
        };
        let proposed_version = bump_semver(&report.contract_version, bump)?;
        Some(ContractBumpProposal {
            contract: report.contract.clone(),
            from_version: report.contract_version.clone(),
            proposed_version,
            bump,
            added_fields,
            removed_fields,
            changed_fields,
            generated_by_run: run_id.to_string(),
            generated_at_unix: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            note: Self::PROPOSAL_NOTE.to_string(),
        })
    }
}

/// Infer an ODCS `logicalType` for a proposed added field from the
/// observed JSON type name. `null` is uninferable: propose `string`
/// + nullable with a caveat (a human verifies the real type).
fn infer_proposed_type(found: Option<&str>) -> (String, bool, Option<String>) {
    match found {
        Some("string") => ("string".to_string(), false, None),
        Some("integer") => ("integer".to_string(), false, None),
        Some("number") => ("number".to_string(), false, None),
        Some("boolean") => ("boolean".to_string(), false, None),
        Some("array") => ("array".to_string(), false, None),
        Some("object") => ("object".to_string(), false, None),
        Some("null") | None => (
            "string".to_string(),
            true,
            Some("inferred from null — verify the type before applying".to_string()),
        ),
        Some(other) => (
            "string".to_string(),
            true,
            Some(format!("unrecognized observed type '{other}' — verify before applying")),
        ),
    }
}

/// `X.Y.Z` bumped MINOR (`X.(Y+1).0`) or MAJOR (`(X+1).0.0`).
/// `None` when the input is not `X.Y.Z` with numeric components.
fn bump_semver(version: &str, bump: BumpKind) -> Option<String> {
    let parts: Vec<&str> = version.split('.').collect();
    if parts.len() != 3 {
        return None;
    }
    let mut nums = [0u64; 3];
    for (i, p) in parts.iter().enumerate() {
        nums[i] = p.parse().ok()?;
    }
    match bump {
        BumpKind::Minor => Some(format!("{}.{}.0", nums[0], nums[1] + 1)),
        BumpKind::Major => Some(format!("{}.0.0", nums[0] + 1)),
    }
}

impl Contract {
    /// A copy of this contract with a different drift mode (run-time
    /// overrides — the shipped contract is never mutated, and the
    /// mode never changes the contract's version: a mode is a
    /// run-time response policy, not a contract change).
    pub fn with_drift_mode(&self, mode: DriftMode) -> Contract {
        let mut c = self.clone();
        c.drift_mode = mode;
        c
    }

    /// Compare one record's observed shape against this contract,
    /// with no run parameters. Returns the FULL drift picture (every
    /// drifted field), never just the first. See the module docs for
    /// the detection rules and the agreement property with
    /// [`Contract::validate`].
    pub fn detect_drift(&self, record: &serde_json::Value) -> DriftReport {
        self.detect_drift_with_params(record, &ValidationParams::default())
    }

    /// [`Contract::detect_drift`] with run parameters (vector dims).
    /// A dims mismatch surfaces as a `changed` entry
    /// (`vector[2048]` vs `vector[2]`) — recorded, and still a hard
    /// gate rejection in every mode (see the module docs).
    pub fn detect_drift_with_params(
        &self,
        record: &serde_json::Value,
        params: &ValidationParams,
    ) -> DriftReport {
        let mut report = DriftReport::new(&self.name, &self.version, self.drift_mode);
        report.records_checked = 1;
        let Some(obj) = record.as_object() else {
            // No shape to diff: one root entry (the gate rejects
            // non-object records in every mode).
            report.entries.push(DriftEntry {
                field: "$".to_string(),
                kind: DriftKind::Changed,
                expected: Some("object".to_string()),
                found: Some(json_type_name(record).to_string()),
                count: 1,
            });
            report.records_with_drift = 1;
            return report;
        };

        // Reserved version field (mirrors validate_with_params): a
        // declared version that differs from this contract's is a
        // `changed` entry — UNLESS this contract declares the field
        // itself (the quarantine dataset owns the name: its
        // contract_version is the violated contract's version, and
        // it is drift-checked as an ordinary field below).
        let declares_version = self
            .schema
            .required
            .iter()
            .chain(self.schema.optional.iter())
            .any(|f| f.name == CONTRACT_VERSION_FIELD);
        if !declares_version {
            if let Some(v) = obj.get(CONTRACT_VERSION_FIELD) {
                match v.as_str() {
                    Some(declared) if declared == self.version => {}
                    Some(declared) => report.entries.push(DriftEntry {
                        field: CONTRACT_VERSION_FIELD.to_string(),
                        kind: DriftKind::Changed,
                        expected: Some(self.version.clone()),
                        found: Some(declared.to_string()),
                        count: 1,
                    }),
                    None => report.entries.push(DriftEntry {
                        field: CONTRACT_VERSION_FIELD.to_string(),
                        kind: DriftKind::Changed,
                        expected: Some("string".to_string()),
                        found: Some(json_type_name(v).to_string()),
                        count: 1,
                    }),
                }
            }
        }

        detect_object_drift(&self.schema, obj, "", params, &mut report.entries);
        report.entries.sort_by(|a, b| a.key().cmp(&b.key()));
        if !report.entries.is_empty() {
            report.records_with_drift = 1;
        }
        report
    }

    /// The mode-aware gate: validate one record against this contract
    /// under its [`DriftMode`], with no run parameters. See
    /// [`Contract::validate_gated_with_params`].
    pub fn validate_gated(&self, record: &serde_json::Value) -> GateOutcome {
        self.validate_gated_with_params(record, &ValidationParams::default())
    }

    /// The mode-aware gate, with run parameters.
    ///
    /// - `freeze`: the C5 verdict, unchanged — [`Contract::validate`]
    ///   decides, and a rejection carries the same first violation.
    ///   The drift report rides along (the full picture, not just the
    ///   first violation) for the run's drift report.
    /// - `warn` / `absorb`: accept unless the record is not an object
    ///   or its vector dims mismatch (never drift-accepted — see the
    ///   module docs). Every other violation class is drift: the
    ///   record is accepted and the drift is reported.
    pub fn validate_gated_with_params(
        &self,
        record: &serde_json::Value,
        params: &ValidationParams,
    ) -> GateOutcome {
        let drift = self.detect_drift_with_params(record, params);
        match self.drift_mode {
            DriftMode::Freeze => match self.validate_with_params(record, params) {
                Ok(()) => GateOutcome::Accepted { drift },
                Err(violation) => GateOutcome::Rejected { violation, drift },
            },
            DriftMode::Warn | DriftMode::Absorb => {
                match self.validate_with_params(record, params) {
                    Err(v
                    @ (ContractViolation::NotAnObject
                    | ContractViolation::VectorDimensionMismatch { .. })) => {
                        GateOutcome::Rejected {
                            violation: v,
                            drift,
                        }
                    }
                    _ => GateOutcome::Accepted { drift },
                }
            }
        }
    }
}

/// Detect drift between one JSON object and one schema (top-level or
/// nested). Mirrors `validate_object`, collecting every drift instead
/// of failing on the first violation. NOTE: the added-field scan is
/// NOT gated on `freeze` — drift is observed fact; `freeze` only
/// governs the validation verdict.
fn detect_object_drift(
    schema: &ContractSchema,
    obj: &serde_json::Map<String, serde_json::Value>,
    base: &str,
    params: &ValidationParams,
    entries: &mut Vec<DriftEntry>,
) {
    for f in &schema.required {
        let path = join_path(base, &f.name);
        match obj.get(&f.name) {
            None => entries.push(DriftEntry {
                field: path,
                kind: DriftKind::Removed,
                expected: Some(f.types.describe()),
                found: None,
                count: 1,
            }),
            Some(v) => detect_field_drift(f, v, &path, params, entries),
        }
    }
    for f in &schema.optional {
        if let Some(v) = obj.get(&f.name) {
            let path = join_path(base, &f.name);
            detect_field_drift(f, v, &path, params, entries);
        }
    }

    let known: BTreeSet<&str> = schema
        .required
        .iter()
        .chain(schema.optional.iter())
        .map(|f| f.name.as_str())
        .collect();
    for key in obj.keys() {
        // The reserved version field is exempt at the top level only
        // (base is "" there); nested objects do not get it. Its
        // version-mismatch entry (if any) is added by the caller.
        if base.is_empty() && key == CONTRACT_VERSION_FIELD {
            continue;
        }
        if !known.contains(key.as_str()) {
            let found = obj
                .get(key)
                .map(json_type_name)
                .unwrap_or("null")
                .to_string();
            entries.push(DriftEntry {
                field: join_path(base, key),
                kind: DriftKind::Added,
                expected: None,
                found: Some(found),
                count: 1,
            });
        }
    }
}

/// Detect drift for one field value. Mirrors `check_field`: a wrong
/// type is one `changed` entry (no nested-shape walk — the value has
/// no shape to walk); a right-typed value recurses into its shape
/// constraints.
fn detect_field_drift(
    spec: &FieldSpec,
    v: &serde_json::Value,
    path: &str,
    params: &ValidationParams,
    entries: &mut Vec<DriftEntry>,
) {
    if v.is_null() {
        if !spec.nullable {
            entries.push(DriftEntry {
                field: path.to_string(),
                kind: DriftKind::Changed,
                expected: Some(spec.types.describe()),
                found: Some("null".to_string()),
                count: 1,
            });
        }
        return;
    }
    if !spec.types.matches(v) {
        entries.push(DriftEntry {
            field: path.to_string(),
            kind: DriftKind::Changed,
            expected: Some(spec.types.describe()),
            found: Some(json_type_name(v).to_string()),
            count: 1,
        });
        return;
    }
    // Vector length: the run parameter wins over the YAML
    // `dimensions`; with neither, any length is un-drifted.
    if spec.types.contains(FieldType::Vector) {
        if let serde_json::Value::Array(elems) = v {
            let expected = params.vector_dimensions.or(spec.dimensions);
            if let Some(d) = expected {
                if elems.len() != d {
                    entries.push(DriftEntry {
                        field: path.to_string(),
                        kind: DriftKind::Changed,
                        expected: Some(format!("vector[{d}]")),
                        found: Some(format!("vector[{}]", elems.len())),
                        count: 1,
                    });
                }
            }
        }
    }
    if let (Some(items), serde_json::Value::Array(elems)) = (&spec.items, v) {
        for (i, e) in elems.iter().enumerate() {
            if !items.matches(e) {
                entries.push(DriftEntry {
                    field: format!("{path}[{i}]"),
                    kind: DriftKind::Changed,
                    expected: Some(items.describe()),
                    found: Some(json_type_name(e).to_string()),
                    count: 1,
                });
            }
        }
    }
    if let (Some(props), serde_json::Value::Object(obj)) = (&spec.properties, v) {
        detect_object_drift(props, obj, path, params, entries);
    }
    if let (Some(shape), serde_json::Value::Array(elems)) = (&spec.item_shape, v) {
        for (i, e) in elems.iter().enumerate() {
            match e.as_object() {
                Some(obj) => {
                    detect_object_drift(shape, obj, &format!("{path}[{i}]"), params, entries)
                }
                None => entries.push(DriftEntry {
                    field: format!("{path}[{i}]"),
                    kind: DriftKind::Changed,
                    expected: Some("object".to_string()),
                    found: Some(json_type_name(e).to_string()),
                    count: 1,
                }),
            }
        }
    }
    if let (Some(value_types), serde_json::Value::Object(obj)) = (&spec.value_types, v) {
        for (k, val) in obj {
            if !value_types.matches(val) {
                entries.push(DriftEntry {
                    field: format!("{path}[\"{k}\"]"),
                    kind: DriftKind::Changed,
                    expected: Some(value_types.describe()),
                    found: Some(json_type_name(val).to_string()),
                    count: 1,
                });
            }
        }
    }
    if let (Some(shape), serde_json::Value::Object(obj)) = (&spec.value_shape, v) {
        for (k, val) in obj {
            match val.as_object() {
                Some(o) => {
                    detect_object_drift(shape, o, &format!("{path}[\"{k}\"]"), params, entries)
                }
                None => entries.push(DriftEntry {
                    field: format!("{path}[\"{k}\"]"),
                    kind: DriftKind::Changed,
                    expected: Some("object".to_string()),
                    found: Some(json_type_name(val).to_string()),
                    count: 1,
                }),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn widget_yaml(drift_mode: Option<&str>) -> String {
        let mode_line = drift_mode
            .map(|m| format!("drift_mode: {m}\n"))
            .unwrap_or_default();
        format!(
            "apiVersion: v3.2.0\nkind: DataContract\nid: test.widget\nname: widget\nversion: 1.2.3\nstatus: active\n{mode_line}schema:\n  required:\n    - name: id\n      logicalType: string\n    - name: count\n      logicalType: integer\n    - name: note\n      logicalType: string\n      nullable: true\n  optional:\n    - name: score\n      logicalType: number\n    - name: meta\n      logicalType: object\n      properties:\n        required:\n          - name: tag\n            logicalType: string\n"
        )
    }

    fn valid_record() -> serde_json::Value {
        json!({"id": "w1", "count": 3, "note": null, "score": 1.5, "meta": {"tag": "t"}})
    }

    fn entry_fields(report: &DriftReport) -> Vec<(String, DriftKind)> {
        report
            .entries
            .iter()
            .map(|e| (e.field.clone(), e.kind))
            .collect()
    }

    #[test]
    fn drift_mode_defaults_to_freeze_when_yaml_omits_it() {
        let c = Contract::from_yaml(&widget_yaml(None)).expect("parses");
        assert_eq!(c.drift_mode, DriftMode::Freeze);
        assert_eq!(c.drift_mode.name(), "freeze");
        assert!(!c.drift_mode.accepts_drift());
        assert!(!c.drift_mode.proposes_bump());
    }

    #[test]
    fn drift_mode_parses_from_yaml_and_rejects_unknown_values() {
        for (text, mode) in [
            ("freeze", DriftMode::Freeze),
            ("warn", DriftMode::Warn),
            ("absorb", DriftMode::Absorb),
        ] {
            let c = Contract::from_yaml(&widget_yaml(Some(text))).expect("parses");
            assert_eq!(c.drift_mode, mode, "{text}");
        }
        // An unknown mode fails the contract parse — fail closed, never
        // a silent default.
        assert!(Contract::from_yaml(&widget_yaml(Some("yolo"))).is_err());
        assert!(Contract::from_yaml(&widget_yaml(Some("WARN"))).is_err());
        // FromStr agrees with the YAML spelling.
        assert_eq!("warn".parse::<DriftMode>(), Ok(DriftMode::Warn));
        assert!("nope".parse::<DriftMode>().is_err());
    }

    #[test]
    fn with_drift_mode_clones_without_changing_version_or_shape() {
        let c = Contract::from_yaml(&widget_yaml(None)).expect("parses");
        let w = c.with_drift_mode(DriftMode::Warn);
        assert_eq!(w.drift_mode, DriftMode::Warn);
        assert_eq!(w.version, "1.2.3");
        assert_eq!(w.schema, c.schema);
        // The original is untouched.
        assert_eq!(c.drift_mode, DriftMode::Freeze);
    }

    #[test]
    fn added_field_detected_top_level_and_nested() {
        let c = Contract::from_yaml(&widget_yaml(None)).expect("parses");
        // A clean record has no drift.
        let clean = c.detect_drift(&valid_record());
        assert!(clean.is_empty());
        assert_eq!(clean.records_checked, 1);
        assert_eq!(clean.records_with_drift, 0);
        assert_eq!(clean.contract, "widget");
        assert_eq!(clean.contract_version, "1.2.3");
        // One added top-level field.
        let mut rec = valid_record();
        rec["surprise"] = json!(true);
        let r = c.detect_drift(&rec);
        assert_eq!(r.records_with_drift, 1);
        assert_eq!(r.added_count(), 1);
        assert_eq!(r.removed_count(), 0);
        assert_eq!(r.changed_count(), 0);
        assert_eq!(r.entries.len(), 1);
        assert_eq!(r.entries[0].field, "surprise");
        assert_eq!(r.entries[0].kind, DriftKind::Added);
        assert_eq!(r.entries[0].expected, None);
        assert_eq!(r.entries[0].found.as_deref(), Some("boolean"));
        assert_eq!(r.entries[0].count, 1);
        // An added NESTED field carries its dotted path.
        let mut rec2 = valid_record();
        rec2["meta"]["extra"] = json!("x");
        let r2 = c.detect_drift(&rec2);
        assert_eq!(
            entry_fields(&r2),
            vec![("meta.extra".to_string(), DriftKind::Added)]
        );
        assert_eq!(r2.entries[0].found.as_deref(), Some("string"));
    }

    #[test]
    fn removed_field_detected_only_for_required_fields() {
        let c = Contract::from_yaml(&widget_yaml(None)).expect("parses");
        // A missing REQUIRED field is removed drift.
        let r = c.detect_drift(&json!({"id": "w1", "note": null}));
        assert_eq!(r.removed_count(), 1);
        assert_eq!(r.entries[0].field, "count");
        assert_eq!(r.entries[0].kind, DriftKind::Removed);
        assert_eq!(r.entries[0].expected.as_deref(), Some("integer"));
        assert_eq!(r.entries[0].found, None);
        // A missing OPTIONAL field is NOT drift.
        let r2 = c.detect_drift(&json!({"id": "w1", "count": 1, "note": "n"}));
        assert!(r2.is_empty(), "optional absence is not drift: {r2:?}");
        // A missing nested required field carries its dotted path.
        let r3 = c.detect_drift(
            &json!({"id": "w1", "count": 1, "note": null, "meta": {}}),
        );
        assert_eq!(
            entry_fields(&r3),
            vec![("meta.tag".to_string(), DriftKind::Removed)]
        );
    }

    #[test]
    fn changed_field_detected_wrong_type_null_and_version() {
        let c = Contract::from_yaml(&widget_yaml(None)).expect("parses");
        // Wrong type.
        let r = c.detect_drift(&json!({"id": "w1", "count": "three", "note": null}));
        assert_eq!(r.changed_count(), 1);
        assert_eq!(r.entries[0].field, "count");
        assert_eq!(r.entries[0].expected.as_deref(), Some("integer"));
        assert_eq!(r.entries[0].found.as_deref(), Some("string"));
        // Null on a non-nullable field is a change (null on the
        // nullable `note` is fine).
        let r2 = c.detect_drift(&json!({"id": null, "count": 1, "note": null}));
        assert_eq!(
            entry_fields(&r2),
            vec![("id".to_string(), DriftKind::Changed)]
        );
        assert_eq!(r2.entries[0].found.as_deref(), Some("null"));
        // A contract_version mismatch is a change on the version field.
        let mut rec = valid_record();
        rec[CONTRACT_VERSION_FIELD] = json!("9.9.9");
        let r3 = c.detect_drift(&rec);
        assert_eq!(
            entry_fields(&r3),
            vec![("contract_version".to_string(), DriftKind::Changed)]
        );
        assert_eq!(r3.entries[0].expected.as_deref(), Some("1.2.3"));
        assert_eq!(r3.entries[0].found.as_deref(), Some("9.9.9"));
        // A matching version is not drift.
        let mut rec2 = valid_record();
        rec2[CONTRACT_VERSION_FIELD] = json!("1.2.3");
        assert!(c.detect_drift(&rec2).is_empty());
    }

    #[test]
    fn vector_dims_drift_reported_with_params() {
        let c = Contract::from_yaml(
            "apiVersion: v3.2.0\nkind: DataContract\nid: test.vec\nname: vec\nversion: 1.0.0\nschema:\n  required:\n    - name: v\n      logicalType: vector\n      items: number\n",
        )
        .expect("parses");
        // No params, no YAML dims: any length is un-drifted.
        assert!(c.detect_drift(&json!({"v": [0.1]})).is_empty());
        // Params pin the dims: a short vector is a changed entry.
        let params = ValidationParams::with_vector_dimensions(3);
        let r = c.detect_drift_with_params(&json!({"v": [0.1, 0.2]}), &params);
        assert_eq!(r.changed_count(), 1);
        assert_eq!(r.entries[0].field, "v");
        assert_eq!(r.entries[0].expected.as_deref(), Some("vector[3]"));
        assert_eq!(r.entries[0].found.as_deref(), Some("vector[2]"));
        // The right length is clean.
        assert!(c
            .detect_drift_with_params(&json!({"v": [0.1, 0.2, 0.3]}), &params)
            .is_empty());
    }

    #[test]
    fn non_object_record_is_a_root_changed_entry() {
        let c = Contract::from_yaml(&widget_yaml(None)).expect("parses");
        let r = c.detect_drift(&json!([1, 2]));
        assert_eq!(r.entries.len(), 1);
        assert_eq!(r.entries[0].field, "$");
        assert_eq!(r.entries[0].kind, DriftKind::Changed);
        assert_eq!(r.entries[0].expected.as_deref(), Some("object"));
        assert_eq!(r.entries[0].found.as_deref(), Some("array"));
        assert_eq!(r.records_with_drift, 1);
    }

    #[test]
    fn freeze_gate_rejects_with_the_same_first_violation_as_validate() {
        let c = Contract::from_yaml(&widget_yaml(None)).expect("parses");
        // Clean record: accepted, empty drift.
        assert!(c.validate_gated(&valid_record()).is_accepted());
        assert!(c.validate_gated(&valid_record()).drift().is_empty());
        // Drifted record: rejected with validate's exact violation —
        // and the drift report carries the FULL picture (both fields,
        // where validate reports only the first).
        let mut rec = valid_record();
        rec["surprise"] = json!(1);
        rec["count"] = json!("three");
        let outcome = c.validate_gated(&rec);
        let violation = outcome.violation().expect("rejected");
        assert_eq!(
            *violation,
            c.validate(&rec).expect_err("validate rejects too"),
            "freeze gate must report validate's first violation"
        );
        assert_eq!(outcome.drift().entries.len(), 2, "full picture: {outcome:?}");
        assert_eq!(outcome.drift().added_count(), 1);
        assert_eq!(outcome.drift().changed_count(), 1);
    }

    #[test]
    fn warn_gate_accepts_and_reports() {
        let c = Contract::from_yaml(&widget_yaml(Some("warn"))).expect("parses");
        let mut rec = valid_record();
        rec["surprise"] = json!(1);
        rec["count"] = json!("three");
        let outcome = c.validate_gated(&rec);
        assert!(outcome.is_accepted(), "warn accepts drift: {outcome:?}");
        assert_eq!(outcome.drift().added_count(), 1);
        assert_eq!(outcome.drift().changed_count(), 1);
        assert_eq!(outcome.drift().mode, DriftMode::Warn);
        // A missing required field is accepted too (the mode's
        // meaning: the run records it, it does not quarantine it).
        let outcome2 = c.validate_gated(&json!({"id": "w1", "note": null}));
        assert!(outcome2.is_accepted());
        assert_eq!(outcome2.drift().removed_count(), 1);
        // A clean record is accepted with empty drift.
        let outcome3 = c.validate_gated(&valid_record());
        assert!(outcome3.is_accepted());
        assert!(outcome3.drift().is_empty());
    }

    #[test]
    fn absorb_gate_accepts_and_never_auto_bumps() {
        let c = Contract::from_yaml(&widget_yaml(Some("absorb"))).expect("parses");
        let mut rec = valid_record();
        rec["surprise"] = json!("hello");
        let outcome = c.validate_gated(&rec);
        assert!(outcome.is_accepted(), "absorb accepts drift: {outcome:?}");
        assert_eq!(outcome.drift().added_count(), 1);
        // The contract is UNCHANGED by the gate: same version, same
        // fields — no auto-bump, anywhere.
        assert_eq!(c.version, "1.2.3");
        assert_eq!(c.drift_mode, DriftMode::Absorb);
        assert!(!c
            .schema
            .optional
            .iter()
            .any(|f| f.name == "surprise"));
        // Re-parsing the same YAML yields the same contract.
        let reparsed = Contract::from_yaml(&widget_yaml(Some("absorb"))).expect("parses");
        assert_eq!(c, reparsed);
    }

    #[test]
    fn non_object_and_dims_mismatch_reject_in_every_mode() {
        for mode in [DriftMode::Freeze, DriftMode::Warn, DriftMode::Absorb] {
            let c = Contract::from_yaml(&widget_yaml(None))
                .expect("parses")
                .with_drift_mode(mode);
            // Non-object: rejected in every mode.
            let outcome = c.validate_gated(&json!([1, 2]));
            assert!(!outcome.is_accepted(), "{mode} must reject non-object");
            assert_eq!(
                outcome.violation(),
                Some(&ContractViolation::NotAnObject)
            );
            // Dims mismatch (with params): rejected in every mode —
            // corrupt data, not drift.
            let vc = Contract::from_yaml(
                "apiVersion: v3.2.0\nkind: DataContract\nid: test.vec\nname: vec\nversion: 1.0.0\nschema:\n  required:\n    - name: v\n      logicalType: vector\n      items: number\n",
            )
            .expect("parses")
            .with_drift_mode(mode);
            let params = ValidationParams::with_vector_dimensions(3);
            let outcome2 =
                vc.validate_gated_with_params(&json!({"v": [0.1, 0.2]}), &params);
            assert!(!outcome2.is_accepted(), "{mode} must reject dims drift");
            assert!(matches!(
                outcome2.violation(),
                Some(ContractViolation::VectorDimensionMismatch { .. })
            ));
            // ...but the drift report still SURFACES the dims drift.
            assert_eq!(outcome2.drift().changed_count(), 1);
        }
    }

    #[test]
    fn validate_and_detect_agree_under_freeze() {
        // Agreement property: under a frozen contract, validate passes
        // exactly when detect finds no drift.
        let c = Contract::from_yaml(&widget_yaml(None)).expect("parses");
        assert!(c.freeze);
        let records = vec![
            valid_record(),
            json!({"id": "w1", "count": 3, "note": "hi"}),
            json!({"id": "w1", "count": 3, "note": null, "surprise": 1}),
            json!({"id": "w1", "note": null}),
            json!({"id": "w1", "count": "three", "note": null}),
            json!({"id": null, "count": 3, "note": null}),
            json!({"id": "w1", "count": 3, "note": null, "meta": {}}),
            json!({"id": "w1", "count": 3, "note": null, "meta": {"tag": 1}}),
            json!({"id": "w1", "count": 3, "note": null, "meta": {"tag": "t", "x": 1}}),
            json!({"id": "w1", "count": 3, "note": null, "score": "high"}),
            json!([1, 2]),
            json!("a string"),
            json!({"id": "w1", "count": 3, "note": null, "contract_version": "9.9.9"}),
            json!({"id": "w1", "count": 3, "note": null, "contract_version": "1.2.3"}),
            json!({}),
        ];
        for rec in &records {
            let validates = c.validate(rec).is_ok();
            let drifted = !c.detect_drift(rec).is_empty();
            assert_eq!(
                validates, !drifted,
                "validate/detect disagree on {rec}: validate_ok={validates}, drift={:?}",
                c.detect_drift(rec).entries
            );
        }
    }

    #[test]
    fn drift_reports_merge_with_summed_counts() {
        let c = Contract::from_yaml(&widget_yaml(Some("warn"))).expect("parses");
        let mut rec = valid_record();
        rec["surprise"] = json!(1);
        let r1 = c.detect_drift(&rec);
        let mut rec2 = valid_record();
        rec2["surprise"] = json!("text");
        let r2 = c.detect_drift(&rec2);
        // Same field, same kind, DIFFERENT observed type: two entries.
        let mut merged = r1.clone();
        merged.merge(r2);
        assert_eq!(merged.entries.len(), 2);
        assert_eq!(merged.records_checked, 2);
        assert_eq!(merged.records_with_drift, 2);
        // Same field, same kind, SAME observed type: one entry, count 2.
        let mut merged2 = r1.clone();
        merged2.merge(r1);
        assert_eq!(merged2.entries.len(), 1);
        assert_eq!(merged2.entries[0].count, 2);
        assert_eq!(merged2.records_checked, 2);
        assert_eq!(merged2.added_count(), 2);
    }

    #[test]
    fn run_drift_report_aggregates_per_contract() {
        let mut run = RunDriftReport::default();
        assert!(run.is_empty());
        let c = Contract::from_yaml(&widget_yaml(Some("warn"))).expect("parses");
        let mut rec = valid_record();
        rec["surprise"] = json!(1);
        run.record(c.detect_drift(&rec));
        run.record(c.detect_drift(&valid_record()));
        assert!(!run.is_empty());
        assert_eq!(run.contracts.len(), 1);
        let w = &run.contracts["widget"];
        assert_eq!(w.records_checked, 2);
        assert_eq!(w.records_with_drift, 1);
        assert_eq!(w.added_count(), 1);
        assert_eq!(run.total_records_with_drift(), 1);
        assert_eq!(run.total_drifted_fields(), 1);
        // A second contract merges under its own key.
        let mut other = DriftReport::new("chunk", "1.1.0", DriftMode::Freeze);
        other.records_checked = 5;
        run.record(other);
        assert_eq!(run.contracts.len(), 2);
        assert_eq!(run.contracts["chunk"].records_checked, 5);
    }

    #[test]
    fn absorb_proposal_minor_for_added_only() {
        let c = Contract::from_yaml(&widget_yaml(Some("absorb"))).expect("parses");
        let mut rec = valid_record();
        rec["surprise"] = json!("hello");
        rec["level"] = json!(7);
        let drift = c.detect_drift(&rec);
        let proposal =
            ContractBumpProposal::from_report(&drift, "run-1").expect("proposal");
        assert_eq!(proposal.contract, "widget");
        assert_eq!(proposal.from_version, "1.2.3");
        assert_eq!(proposal.proposed_version, "1.3.0");
        assert_eq!(proposal.bump, BumpKind::Minor);
        assert_eq!(proposal.added_fields.len(), 2);
        // Sorted by field: level, surprise.
        assert_eq!(proposal.added_fields[0].path, "level");
        assert_eq!(proposal.added_fields[0].logical_type, "integer");
        assert!(!proposal.added_fields[0].nullable);
        assert_eq!(proposal.added_fields[1].path, "surprise");
        assert_eq!(proposal.added_fields[1].logical_type, "string");
        assert!(proposal.removed_fields.is_empty());
        assert!(proposal.changed_fields.is_empty());
        assert_eq!(proposal.generated_by_run, "run-1");
        assert!(proposal.generated_at_unix > 0);
        assert!(proposal.note.contains("PROPOSAL ONLY"));
        assert_eq!(
            proposal.file_name(),
            "widget-1.2.3-to-1.3.0.proposal.json"
        );
    }

    #[test]
    fn absorb_proposal_major_for_removed_or_changed() {
        let c = Contract::from_yaml(&widget_yaml(Some("absorb"))).expect("parses");
        // Removed field -> MAJOR.
        let drift = c.detect_drift(&json!({"id": "w1", "note": null}));
        let p = ContractBumpProposal::from_report(&drift, "run-1").expect("proposal");
        assert_eq!(p.bump, BumpKind::Major);
        assert_eq!(p.proposed_version, "2.0.0");
        assert_eq!(p.removed_fields, vec!["count".to_string()]);
        // Changed field -> MAJOR, with from/to types.
        let drift2 =
            c.detect_drift(&json!({"id": "w1", "count": "three", "note": null}));
        let p2 = ContractBumpProposal::from_report(&drift2, "run-1").expect("proposal");
        assert_eq!(p2.bump, BumpKind::Major);
        assert_eq!(p2.proposed_version, "2.0.0");
        assert_eq!(p2.changed_fields.len(), 1);
        assert_eq!(p2.changed_fields[0].field, "count");
        assert_eq!(p2.changed_fields[0].from_type, "integer");
        assert_eq!(p2.changed_fields[0].to_type, "string");
    }

    #[test]
    fn warn_never_proposes_and_empty_never_proposes() {
        let c = Contract::from_yaml(&widget_yaml(Some("warn"))).expect("parses");
        let mut rec = valid_record();
        rec["surprise"] = json!(1);
        let drift = c.detect_drift(&rec);
        assert!(!drift.is_empty());
        assert!(
            ContractBumpProposal::from_report(&drift, "run-1").is_none(),
            "warn records drift and never proposes"
        );
        // Freeze never proposes either.
        let cf = Contract::from_yaml(&widget_yaml(None)).expect("parses");
        let driftf = cf.detect_drift(&rec);
        assert!(
            ContractBumpProposal::from_report(&driftf, "run-1").is_none(),
            "freeze never proposes"
        );
        // Empty absorb report: nothing to propose.
        let ca = Contract::from_yaml(&widget_yaml(Some("absorb"))).expect("parses");
        let clean = ca.detect_drift(&valid_record());
        assert!(ContractBumpProposal::from_report(&clean, "run-1").is_none());
        // Metadata-only drift (a version mismatch): no field change,
        // so no proposal — the drift stays in the report.
        let mut rec2 = valid_record();
        rec2[CONTRACT_VERSION_FIELD] = json!("9.9.9");
        let drift2 = ca.detect_drift(&rec2);
        assert!(!drift2.is_empty());
        assert!(ContractBumpProposal::from_report(&drift2, "run-1").is_none());
    }

    #[test]
    fn null_added_field_proposes_nullable_string_with_caveat() {
        let c = Contract::from_yaml(&widget_yaml(Some("absorb"))).expect("parses");
        let mut rec = valid_record();
        rec["mystery"] = json!(null);
        let drift = c.detect_drift(&rec);
        let p = ContractBumpProposal::from_report(&drift, "run-1").expect("proposal");
        assert_eq!(p.added_fields.len(), 1);
        assert_eq!(p.added_fields[0].logical_type, "string");
        assert!(p.added_fields[0].nullable);
        assert!(p.added_fields[0]
            .note
            .as_deref()
            .unwrap_or("")
            .contains("verify the type"));
    }

    #[test]
    fn drift_report_serializes_deterministically() {
        let c = Contract::from_yaml(&widget_yaml(Some("warn"))).expect("parses");
        let mut rec = valid_record();
        rec["zeta"] = json!(1);
        rec["alpha"] = json!("x");
        let drift = c.detect_drift(&rec);
        // Entries sorted by field: alpha before zeta.
        assert_eq!(drift.entries[0].field, "alpha");
        assert_eq!(drift.entries[1].field, "zeta");
        let json = serde_json::to_string(&drift).expect("serializes");
        let back: DriftReport = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(back, drift);
        // Same drift, same bytes (deterministic report).
        let drift2 = c.detect_drift(&rec);
        assert_eq!(
            serde_json::to_string(&drift2).expect("serializes"),
            json
        );
    }
}
