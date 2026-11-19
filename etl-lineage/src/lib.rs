//! OpenLineage-compatible run events for CHIMNEY (10/10 Wave D, D3).
//!
//! Every CHIMNEY run emits OpenLineage-spec `RunEvent` JSON — START,
//! then exactly one terminal event (COMPLETE or FAIL) — as local
//! JSONL (`openlineage.jsonl` in the run dir, next to the digest).
//! LOCAL ONLY: events are plain JSON lines in a local file. There is
//! no transport, no endpoint, no collector — lineage never leaves the
//! box unless the operator moves the file. A test pins that this
//! crate has no network dependency and no network call.
//!
//! Shape (OpenLineage spec, R4 §4): three primitives — Job (a process
//! consuming/producing datasets), Run (one occurrence, identified by
//! a UUID runId), Dataset (named within its datasource namespace).
//! Events carry `eventType` (START/COMPLETE/FAIL — the only three
//! this crate emits), `eventTime`, `run.runId`, `job` (namespace +
//! name), `producer`, `inputs`/`outputs` datasets, and `runFacets`.
//!
//! Run identity: CHIMNEY run ids (`ingest-<corpus>-<hex16>`, ...)
//! are not UUIDs, so the event `runId` is a deterministic UUID
//! derived from the run id ([`run_uuid`]) — same run id, same UUID,
//! across processes and machines. The literal run id rides in the
//! `lucidota_run` facet, so the linkage is exact, never guessed.
//!
//! Facets — only data that exists, never invented:
//! * `nominalTime` (standard): the run's logical start/end.
//! * `parent` (standard): present only when the caller supplies a
//!   parent run — no CHIMNEY run has one today, so it is omitted at
//!   all three run sites rather than invented.
//! * `errorMessage` (standard): FAIL events only, scrubbed (C1).
//! * `lucidota_run` (custom): `{run_id, manifest_id?}` — the
//!   manifest id exists only on COMPLETE (nothing is sealed on
//!   START, and a failed run seals nothing).
//! * `lucidota_run_version` (custom): D7's `RunVersion` verbatim.
//! * `lucidota_contracts` (custom): `{name, version}` refs from
//!   etl-schema — the contracts that governed the run, when any.
//! * `lucidota_monitors` (custom): the etl-monitor `MonitorReport`
//!   verbatim — reused, never recomputed.
//! * `lucidota_schema` (custom, per dataset): `{contract: {name,
//!   version}}` — a REFERENCE to the etl-schema contract, never a
//!   duplicated field list. Datasets with no governing contract
//!   carry no schema facet.
//!
//! Custom facets follow the R4 naming rule: `lucidota` prefix,
//! snake_case JSON key, `_schemaURL` pinned to an immutable commit
//! SHA (the repo blob URL at the run version's commit). The facet
//! schemas ship in `facets/` next to this crate. A tarball build
//! (commit `unknown`) omits `_schemaURL` rather than pinning a
//! branch — an unpinned pointer is worse than none.
//!
//! The emitter never reads the wall clock: every timestamp is
//! caller-supplied (unix seconds), so deterministic drivers stay
//! deterministic and tests use fixed times.

use chrono::{DateTime, Utc};
use etl_monitor::MonitorReport;
use etl_schema::{ContractRef, RunVersion};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// The lineage file name in every run dir.
pub const LINEAGE_FILE: &str = "openlineage.jsonl";

/// The job namespace for every CHIMNEY job.
pub const JOB_NAMESPACE: &str = "chimney";

/// The repo the producer string and custom-facet `_schemaURL`s point
/// at (the `origin` remote of this worktree).
pub const REPO_URL: &str = "https://github.com/mfspxz/lucidota-ingest-etl";

/// Published OpenLineage schema URLs for the standard facets we emit.
pub const NOMINAL_TIME_SCHEMA_URL: &str =
    "https://openlineage.io/spec/facets/NominalTimeRunFacet.json";
pub const PARENT_SCHEMA_URL: &str = "https://openlineage.io/spec/facets/ParentRunFacet.json";
pub const ERROR_MESSAGE_SCHEMA_URL: &str =
    "https://openlineage.io/spec/facets/ErrorMessageRunFacet.json";

/// The producer URI identifying this emitter: the repo + crate +
/// crate version. Stable across runs of one build; the run version
/// facet carries the exact commit.
pub fn producer() -> String {
    format!("{REPO_URL}/etl-lineage/{}", env!("CARGO_PKG_VERSION"))
}

/// The `_schemaURL` for one custom facet file, pinned to the
/// immutable commit SHA of the run version (R4 rule: a tag or SHA,
/// never a branch). `None` on a tarball build (commit `unknown`) —
/// the caller omits `_schemaURL` rather than pinning a branch.
fn custom_schema_url(run_version: &RunVersion, facet_file: &str) -> Option<String> {
    if run_version.is_known() {
        Some(format!(
            "{REPO_URL}/blob/{}/etl-lineage/facets/{facet_file}",
            run_version.commit
        ))
    } else {
        None
    }
}

/// Unix seconds → RFC 3339 UTC (`2025-11-13T02:13:20Z`). Out-of-range
/// inputs fall back to the epoch, never a panic.
pub fn iso_unix(secs: i64) -> String {
    DateTime::from_timestamp(secs, 0)
        .map(|dt: DateTime<Utc>| dt.to_rfc3339_opts(chrono::SecondsFormat::Secs, true))
        .unwrap_or_else(|| "1970-01-01T00:00:00Z".to_string())
}

/// The deterministic event `runId` for a CHIMNEY run id.
///
/// OpenLineage requires a UUID; CHIMNEY run ids are not UUIDs, so
/// this maps one to the other: SHA-256 over the domain separator +
/// the run id, first 16 bytes, version nibble 5, variant bits `10`,
/// formatted `8-4-4-4-12`. Same run id → same UUID, across processes
/// and machines; distinct run ids → distinct UUIDs (up to hash
/// collision). SHA-256, not SHA-1: the shape is what the spec
/// validates, and SHA-256 is the workspace hash. The mapping is
/// pinned by test, and the literal run id rides in the
/// `lucidota_run` facet so the linkage is exact.
pub fn run_uuid(run_id: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"chimney-openlineage-run/1");
    h.update(b"\x00");
    h.update(run_id.as_bytes());
    let digest = h.finalize();
    let mut b = [0u8; 16];
    b.copy_from_slice(&digest[..16]);
    b[6] = (b[6] & 0x0f) | 0x50; // version 5
    b[8] = (b[8] & 0x3f) | 0x80; // variant 10
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
        b[14], b[15]
    )
}

/// The three event types this crate emits. OpenLineage also defines
/// RUNNING, ABORT, and OTHER; CHIMNEY runs emit START + one terminal
/// event, and nothing else — a run that is interrupted without a
/// terminal event simply has no terminal event (the missing COMPLETE
/// is itself the signal; the monitor's lineage pillar says so).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EventType {
    #[serde(rename = "START")]
    Start,
    #[serde(rename = "COMPLETE")]
    Complete,
    #[serde(rename = "FAIL")]
    Fail,
}

impl EventType {
    pub fn as_str(self) -> &'static str {
        match self {
            EventType::Start => "START",
            EventType::Complete => "COMPLETE",
            EventType::Fail => "FAIL",
        }
    }
}

/// One dataset: a namespace + a name, per the OpenLineage model.
/// Namespaces in use: `file` (a filesystem path) and `sqlite` (a
/// SQLite database path). The name is scrubbed at construction (C1):
/// paths are operator-supplied and can carry a secret.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dataset {
    pub namespace: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub facets: Map<String, Value>,
}

impl Dataset {
    pub fn new(namespace: &str, name: &str) -> Self {
        Dataset {
            namespace: namespace.to_string(),
            name: etl_scrub::scrub(name).into_owned(),
            facets: Map::new(),
        }
    }

    /// A filesystem path, namespace `file`.
    pub fn file(path: &Path) -> Self {
        Self::new("file", &path.display().to_string())
    }

    /// A SQLite database path, namespace `sqlite`.
    pub fn sqlite(path: &Path) -> Self {
        Self::new("sqlite", &path.display().to_string())
    }

    /// Attach the `lucidota_schema` facet: a REFERENCE to the
    /// governing etl-schema contract (`{contract: {name, version}}`),
    /// never a duplicated field list. The full field list lives in
    /// the contract YAML; this facet says which contract, at which
    /// version, governed this dataset.
    pub fn with_contract(mut self, contract: &ContractRef, run_version: &RunVersion) -> Self {
        let facet = custom_facet(
            run_version,
            "lucidota-schema.json",
            json!({ "contract": { "name": contract.name, "version": contract.version } }),
        );
        self.facets.insert("lucidota_schema".to_string(), facet);
        self
    }
}

/// A parent run, for the standard `parent` facet (run linkage). The
/// parent's run id is mapped through [`run_uuid`] like any other —
/// parent run ids are CHIMNEY run ids too.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParentRun {
    pub run_id: String,
    pub job_namespace: String,
    pub job_name: String,
}

/// Everything the emitter needs to identify one run. Built once per
/// run, shared by its START and terminal events.
#[derive(Debug, Clone)]
pub struct RunContext {
    /// The job name: `ingest`, `etl-pipeline`, or
    /// `etl-load-embeddings`. The namespace is always [`JOB_NAMESPACE`].
    pub job_name: String,
    /// The run's own id (the literal id, not the UUID — the UUID is
    /// derived from this at event build).
    pub run_id: String,
    /// The parent run, when this run was launched by another run.
    /// `None` at all three run sites today — no CHIMNEY run has a
    /// parent on record, and the facet is omitted rather than
    /// invented.
    pub parent: Option<ParentRun>,
    /// The code version that produced the run (D7's type). On
    /// COMPLETE this is the sealed receipt's version; on START/FAIL
    /// it is [`RunVersion::current`] (no receipt exists yet, or ever).
    pub run_version: RunVersion,
}

impl RunContext {
    pub fn new(
        job_name: &str,
        run_id: &str,
        parent: Option<ParentRun>,
        run_version: RunVersion,
    ) -> Self {
        RunContext {
            job_name: job_name.to_string(),
            run_id: run_id.to_string(),
            parent,
            run_version,
        }
    }
}

/// The per-event inputs to [`RunEvent::new`]. Times are unix seconds,
/// caller-supplied (the emitter never reads the wall clock). The
/// optional fields are `None`/empty when the data does not exist —
/// the event omits the corresponding facet rather than inventing it.
#[derive(Debug, Clone, Default)]
pub struct EventSpec<'a> {
    /// When this event was emitted (unix seconds). Deterministic
    /// drivers pass their logical run time; wall-clock drivers pass
    /// now.
    pub event_time_unix: i64,
    /// The run's logical start (unix seconds).
    pub nominal_start_unix: i64,
    /// The run's logical end (unix seconds). `None` on START — the
    /// run has not ended yet.
    pub nominal_end_unix: Option<i64>,
    pub inputs: Vec<Dataset>,
    pub outputs: Vec<Dataset>,
    /// The sealed manifest/report id. Present on COMPLETE only:
    /// nothing is sealed on START, and a failed run seals nothing.
    pub manifest_id: Option<&'a str>,
    /// The contracts that governed the run (from the sealed receipt
    /// on COMPLETE; from the run's own contract loads where the
    /// driver can supply them on START/FAIL). Empty means the run
    /// carried no contracts — the facet is omitted.
    pub contracts: &'a [ContractRef],
    /// The five-pillar monitor report, reused verbatim — never
    /// recomputed. `None` when the run has no report (unmonitored
    /// runs, and START events, which precede any report).
    pub monitors: Option<&'a MonitorReport>,
    /// The failure message, FAIL events only. Scrubbed (C1) at event
    /// build: error text quotes paths and provider error bodies.
    pub error_message: Option<&'a str>,
}

impl<'a> EventSpec<'a> {
    /// The times every event carries; the rest defaults to
    /// absent/empty via struct-update syntax.
    pub fn new(event_time_unix: i64, nominal_start_unix: i64) -> Self {
        EventSpec {
            event_time_unix,
            nominal_start_unix,
            ..Default::default()
        }
    }
}

/// `{"runId": "<uuid>"}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunRef {
    #[serde(rename = "runId")]
    pub run_id: String,
}

/// `{"namespace": ..., "name": ...}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobRef {
    pub namespace: String,
    pub name: String,
}

/// One OpenLineage `RunEvent`, serialized exactly in the spec's shape
/// (`eventType`, `eventTime`, `run.runId`, `job`, `producer`,
/// `inputs`, `outputs`, `runFacets`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunEvent {
    #[serde(rename = "eventType")]
    pub event_type: EventType,
    #[serde(rename = "eventTime")]
    pub event_time: String,
    pub run: RunRef,
    pub job: JobRef,
    pub producer: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<Dataset>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<Dataset>,
    #[serde(rename = "runFacets", default, skip_serializing_if = "Map::is_empty")]
    pub run_facets: Map<String, Value>,
}

/// A standard facet: content + `_producer` + `_schemaURL`.
fn standard_facet(schema_url: &str, body: Value) -> Value {
    let mut obj = match body {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    obj.insert("_producer".to_string(), Value::String(producer()));
    obj.insert("_schemaURL".to_string(), Value::String(schema_url.to_string()));
    Value::Object(obj)
}

/// A custom `lucidota_*` facet: content + `_producer` + `_schemaURL`
/// pinned to the run version's commit (omitted on a tarball build).
fn custom_facet(run_version: &RunVersion, facet_file: &str, body: Value) -> Value {
    let mut obj = match body {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    obj.insert("_producer".to_string(), Value::String(producer()));
    if let Some(url) = custom_schema_url(run_version, facet_file) {
        obj.insert("_schemaURL".to_string(), Value::String(url));
    }
    Value::Object(obj)
}

impl RunEvent {
    /// Build one event. Facets are added only when their data exists:
    /// `nominalTime` always; `parent` when the context carries one;
    /// `errorMessage` on FAIL with a message; `lucidota_run` and
    /// `lucidota_run_version` always; `lucidota_contracts` when the
    /// run carried contracts; `lucidota_monitors` when a report was
    /// supplied.
    pub fn new(event_type: EventType, ctx: &RunContext, spec: EventSpec) -> Self {
        let mut facets = Map::new();

        // nominalTime (standard): the run's logical start/end. The
        // end is absent on START — the run has not ended yet.
        let mut nominal = Map::new();
        nominal.insert(
            "nominalStartTime".to_string(),
            Value::String(iso_unix(spec.nominal_start_unix)),
        );
        if let Some(end) = spec.nominal_end_unix {
            nominal.insert(
                "nominalEndTime".to_string(),
                Value::String(iso_unix(end)),
            );
        }
        facets.insert(
            "nominalTime".to_string(),
            standard_facet(NOMINAL_TIME_SCHEMA_URL, Value::Object(nominal)),
        );

        // parent (standard): run linkage, only when the caller
        // supplies a parent run. Never invented.
        if let Some(parent) = &ctx.parent {
            facets.insert(
                "parent".to_string(),
                standard_facet(
                    PARENT_SCHEMA_URL,
                    json!({
                        "run": { "runId": run_uuid(&parent.run_id) },
                        "job": { "namespace": parent.job_namespace, "name": parent.job_name },
                    }),
                ),
            );
        }

        // errorMessage (standard): FAIL events only, scrubbed.
        if event_type == EventType::Fail {
            if let Some(msg) = spec.error_message {
                facets.insert(
                    "errorMessage".to_string(),
                    standard_facet(
                        ERROR_MESSAGE_SCHEMA_URL,
                        json!({
                            "message": etl_scrub::scrub(msg).into_owned(),
                            "programmingLanguage": "rust",
                        }),
                    ),
                );
            }
        }

        // lucidota_run (custom): the run linkage — the literal run id
        // plus the sealed manifest id when one exists (COMPLETE).
        let mut run_body = Map::new();
        run_body.insert(
            "run_id".to_string(),
            Value::String(etl_scrub::scrub(&ctx.run_id).into_owned()),
        );
        if let Some(manifest_id) = spec.manifest_id {
            run_body.insert(
                "manifest_id".to_string(),
                Value::String(manifest_id.to_string()),
            );
        }
        facets.insert(
            "lucidota_run".to_string(),
            custom_facet(&ctx.run_version, "lucidota-run.json", Value::Object(run_body)),
        );

        // lucidota_run_version (custom): D7's RunVersion verbatim.
        facets.insert(
            "lucidota_run_version".to_string(),
            custom_facet(
                &ctx.run_version,
                "lucidota-run-version.json",
                json!({ "run_version": ctx.run_version }),
            ),
        );

        // lucidota_contracts (custom): the governing contracts, when
        // the run carried any.
        if !spec.contracts.is_empty() {
            facets.insert(
                "lucidota_contracts".to_string(),
                custom_facet(
                    &ctx.run_version,
                    "lucidota-contracts.json",
                    json!({ "contracts": spec.contracts }),
                ),
            );
        }

        // lucidota_monitors (custom): the etl-monitor report
        // verbatim — reused, never recomputed.
        if let Some(monitors) = spec.monitors {
            facets.insert(
                "lucidota_monitors".to_string(),
                custom_facet(&ctx.run_version, "lucidota-monitors.json", monitors.to_json()),
            );
        }

        RunEvent {
            event_type,
            event_time: iso_unix(spec.event_time_unix),
            run: RunRef {
                run_id: run_uuid(&ctx.run_id),
            },
            job: JobRef {
                namespace: JOB_NAMESPACE.to_string(),
                name: ctx.job_name.clone(),
            },
            producer: producer(),
            inputs: spec.inputs,
            outputs: spec.outputs,
            run_facets: facets,
        }
    }

    /// The event as a JSON value (the exact bytes the emitter writes,
    /// modulo key order — serde_json sorts map keys).
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }

    /// The event as one compact JSON line (no trailing newline — the
    /// emitter adds it).
    pub fn to_line(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }

    /// Validate this event against the shape [`validate_event_json`]
    /// enforces.
    pub fn validate(&self) -> Result<(), LineageError> {
        validate_event_json(&self.to_json())
    }
}

/// A lineage event that fails shape validation.
#[derive(Debug, Error)]
pub enum LineageError {
    #[error("invalid lineage event: {0}")]
    Invalid(String),
}

fn invalid(msg: &str) -> LineageError {
    LineageError::Invalid(msg.to_string())
}

/// True when `s` is UUID-shaped: 36 chars, hyphens at 8/13/18/23,
/// hex elsewhere. Shape only — version/variant bits are not checked
/// (a foreign emitter's UUIDs are still UUIDs).
fn is_uuid_shaped(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 36 {
        return false;
    }
    for (i, c) in b.iter().enumerate() {
        match i {
            8 | 13 | 18 | 23 => {
                if *c != b'-' {
                    return false;
                }
            }
            _ => {
                if !c.is_ascii_hexdigit() {
                    return false;
                }
            }
        }
    }
    true
}

/// Validate one event's JSON against the OpenLineage shape this crate
/// emits, plus the CHIMNEY rules on top of it:
///
/// * `eventType` is START, COMPLETE, or FAIL;
/// * `eventTime` is present and parses as RFC 3339;
/// * `run.runId` is present and UUID-shaped;
/// * `job.namespace` and `job.name` are present and non-empty;
/// * `producer` is present and non-empty;
/// * `inputs`/`outputs`, when present, are arrays of datasets with
///   non-empty `namespace` + `name`;
/// * `runFacets.lucidota_run.run_id` is present and non-empty (every
///   event references its run id);
/// * a FAIL event carries an `errorMessage` facet with a non-empty
///   message (the FAIL event is the most important one — a silent
///   FAIL is a contradiction);
/// * a COMPLETE event carries `manifest_id` in `lucidota_run` (a
///   completed run sealed a manifest; the event references it).
pub fn validate_event_json(v: &Value) -> Result<(), LineageError> {
    let obj = v.as_object().ok_or_else(|| invalid("event is not a JSON object"))?;
    match obj.get("eventType").and_then(|t| t.as_str()) {
        Some("START") | Some("COMPLETE") | Some("FAIL") => {}
        Some(other) => return Err(invalid(&format!("eventType '{other}' is not START/COMPLETE/FAIL"))),
        None => return Err(invalid("eventType is missing or not a string")),
    }
    let event_type = obj["eventType"].as_str().unwrap_or("");
    match obj.get("eventTime").and_then(|t| t.as_str()) {
        Some(ts) => {
            if chrono::DateTime::parse_from_rfc3339(ts).is_err() {
                return Err(invalid(&format!("eventTime '{ts}' is not RFC 3339")));
            }
        }
        None => return Err(invalid("eventTime is missing or not a string")),
    }
    match obj.get("run").and_then(|r| r.get("runId")).and_then(|i| i.as_str()) {
        Some(id) if is_uuid_shaped(id) => {}
        Some(id) => return Err(invalid(&format!("run.runId '{id}' is not UUID-shaped"))),
        None => return Err(invalid("run.runId is missing or not a string")),
    }
    for field in ["namespace", "name"] {
        match obj.get("job").and_then(|j| j.get(field)).and_then(|f| f.as_str()) {
            Some(s) if !s.is_empty() => {}
            _ => return Err(invalid(&format!("job.{field} is missing or empty"))),
        }
    }
    match obj.get("producer").and_then(|p| p.as_str()) {
        Some(s) if !s.is_empty() => {}
        _ => return Err(invalid("producer is missing or empty")),
    }
    for side in ["inputs", "outputs"] {
        if let Some(list) = obj.get(side) {
            let arr = list
                .as_array()
                .ok_or_else(|| invalid(&format!("{side} is not an array")))?;
            for (i, ds) in arr.iter().enumerate() {
                for field in ["namespace", "name"] {
                    match ds.get(field).and_then(|f| f.as_str()) {
                        Some(s) if !s.is_empty() => {}
                        _ => {
                            return Err(invalid(&format!(
                                "{side}[{i}].{field} is missing or empty"
                            )))
                        }
                    }
                }
            }
        }
    }
    let facets = obj
        .get("runFacets")
        .and_then(|f| f.as_object())
        .ok_or_else(|| invalid("runFacets is missing or not an object"))?;
    let run_facet = facets
        .get("lucidota_run")
        .and_then(|f| f.as_object())
        .ok_or_else(|| invalid("runFacets.lucidota_run is missing"))?;
    match run_facet.get("run_id").and_then(|r| r.as_str()) {
        Some(s) if !s.is_empty() => {}
        _ => return Err(invalid("runFacets.lucidota_run.run_id is missing or empty")),
    }
    if event_type == "FAIL" {
        match facets
            .get("errorMessage")
            .and_then(|f| f.get("message"))
            .and_then(|m| m.as_str())
        {
            Some(s) if !s.is_empty() => {}
            _ => return Err(invalid("FAIL event carries no errorMessage facet")),
        }
    }
    if event_type == "COMPLETE" {
        match run_facet.get("manifest_id").and_then(|m| m.as_str()) {
            Some(s) if !s.is_empty() => {}
            _ => return Err(invalid("COMPLETE event carries no manifest_id")),
        }
    }
    Ok(())
}

/// Appends lineage events to `openlineage.jsonl` in one run dir.
/// One emitter per run; the file is append-only (a second run in the
/// same dir appends its own events — each event carries its own
/// runId, so the file is the run dir's event log, not one run's).
#[derive(Debug, Clone)]
pub struct LineageEmitter {
    path: PathBuf,
}

impl LineageEmitter {
    /// The emitter for `run_dir/openlineage.jsonl`. The file is
    /// created on the first emit (parent dirs included) — a START
    /// emitted before the run's outputs exist still lands.
    pub fn new(run_dir: &Path) -> Self {
        LineageEmitter {
            path: run_dir.join(LINEAGE_FILE),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Append one event as one JSON line. Creates parent dirs and
    /// the file as needed. Callers warn on error and continue — a
    /// lineage write failure must never fail the run it observes.
    pub fn emit(&self, event: &RunEvent) -> io::Result<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut f = OpenOptions::new().create(true).append(true).open(&self.path)?;
        writeln!(f, "{}", event.to_line())?;
        Ok(())
    }

    /// Append one event, swallowing any error. For the FAIL path:
    /// the FAIL event is the most important one, but a failed write
    /// must never mask the original error.
    pub fn emit_best_effort(&self, event: &RunEvent) {
        let _ = self.emit(event);
    }
}

/// Read back the events in a lineage file: one JSON value per
/// non-empty line, in file order. A malformed line is an
/// `InvalidData` error (the file is append-only JSONL — a bad line
/// means corruption, not a different format).
pub fn read_events(path: &Path) -> io::Result<Vec<Value>> {
    let text = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        out.push(v);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use etl_monitor::Monitor;

    /// Fixed test time: 2025-11-13T02:13:20Z.
    const T0: i64 = 1_763_000_000;

    fn test_version() -> RunVersion {
        RunVersion::from_parts(
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            Some("aaaaaaa"),
            Some("chimney-10x-d3"),
            "0.1.0",
        )
    }

    fn test_ctx() -> RunContext {
        RunContext::new("ingest", "ingest-test-0123456789abcdef", None, test_version())
    }

    fn test_spec() -> EventSpec<'static> {
        EventSpec {
            event_time_unix: T0,
            nominal_start_unix: T0,
            nominal_end_unix: Some(T0 + 60),
            inputs: vec![Dataset::file(Path::new("/corpus"))],
            outputs: vec![Dataset::file(Path::new("/out/chunks.jsonl"))],
            manifest_id: Some("deadbeefdeadbeef"),
            contracts: &[],
            monitors: None,
            error_message: None,
        }
    }

    #[test]
    fn run_uuid_is_deterministic_uuid_shaped_and_versioned() {
        let a = run_uuid("ingest-test-0123456789abcdef");
        let b = run_uuid("ingest-test-0123456789abcdef");
        assert_eq!(a, b, "same run id must map to the same UUID");
        assert!(is_uuid_shaped(&a), "{a} is not UUID-shaped");
        // Version nibble 5 (first char of the third group), variant
        // bits 10 (first char of the fourth group is 8/9/a/b).
        assert_eq!(&a[14..15], "5", "{a}");
        assert!(matches!(&a[19..20], "8" | "9" | "a" | "b"), "{a}");
    }

    #[test]
    fn run_uuid_differs_per_run_id() {
        assert_ne!(run_uuid("run-a"), run_uuid("run-b"));
        assert_ne!(run_uuid("run-a"), run_uuid("run-a "));
    }

    #[test]
    fn iso_unix_formats_known_timestamps() {
        assert_eq!(iso_unix(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_unix(T0), "2025-11-13T02:13:20Z");
        // Out of range falls back to the epoch, never a panic.
        assert_eq!(iso_unix(i64::MAX), "1970-01-01T00:00:00Z");
    }

    #[test]
    fn start_event_shape() {
        let spec = EventSpec {
            nominal_end_unix: None,
            manifest_id: None,
            ..test_spec()
        };
        let e = RunEvent::new(EventType::Start, &test_ctx(), spec);
        assert!(e.validate().is_ok(), "{:?}", e.validate().unwrap_err());
        let v = e.to_json();
        assert_eq!(v["eventType"], "START");
        assert_eq!(v["eventTime"], "2025-11-13T02:13:20Z");
        assert_eq!(v["run"]["runId"], run_uuid("ingest-test-0123456789abcdef"));
        assert_eq!(v["job"]["namespace"], "chimney");
        assert_eq!(v["job"]["name"], "ingest");
        assert!(v["producer"].as_str().unwrap().contains("etl-lineage"));
        // nominalTime has a start and no end on START.
        assert_eq!(
            v["runFacets"]["nominalTime"]["nominalStartTime"],
            "2025-11-13T02:13:20Z"
        );
        assert!(v["runFacets"]["nominalTime"]["nominalEndTime"].is_null());
        // The run linkage: literal run id, no manifest yet.
        assert_eq!(
            v["runFacets"]["lucidota_run"]["run_id"],
            "ingest-test-0123456789abcdef"
        );
        assert!(v["runFacets"]["lucidota_run"]["manifest_id"].is_null());
        // The run version facet carries D7's type verbatim.
        assert_eq!(
            v["runFacets"]["lucidota_run_version"]["run_version"]["commit"],
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        );
        assert_eq!(
            v["runFacets"]["lucidota_run_version"]["run_version"]["branch"],
            "chimney-10x-d3"
        );
        // No parent (none supplied), no contracts (none carried), no
        // monitors (no report yet), no errorMessage (not a FAIL).
        assert!(v["runFacets"]["parent"].is_null());
        assert!(v["runFacets"]["lucidota_contracts"].is_null());
        assert!(v["runFacets"]["lucidota_monitors"].is_null());
        assert!(v["runFacets"]["errorMessage"].is_null());
    }

    #[test]
    fn complete_event_carries_manifest_contracts_and_monitors() {
        // Real contracts from etl-schema: the facet carries the real
        // name+version, never a hardcoded copy.
        let manifest = etl_schema::manifest_contract().expect("shipped manifest contract");
        let digest = etl_schema::digest_contract().expect("shipped digest contract");
        let contracts = vec![manifest.reference(), digest.reference()];
        // A real monitor report, built the way a run builds one.
        let mut monitor = Monitor::new("ingest-test-0123456789abcdef", T0);
        monitor.set_input_records(2);
        monitor.record_stage("walk", 0, 2, false);
        monitor.finish(T0 + 60);
        let report = monitor.report();
        let spec = EventSpec {
            contracts: &contracts,
            monitors: Some(&report),
            ..test_spec()
        };
        let e = RunEvent::new(EventType::Complete, &test_ctx(), spec);
        assert!(e.validate().is_ok(), "{:?}", e.validate().unwrap_err());
        let v = e.to_json();
        assert_eq!(v["eventType"], "COMPLETE");
        assert_eq!(v["runFacets"]["lucidota_run"]["manifest_id"], "deadbeefdeadbeef");
        assert_eq!(
            v["runFacets"]["nominalTime"]["nominalEndTime"],
            "2025-11-13T02:14:20Z"
        );
        let facet_contracts = v["runFacets"]["lucidota_contracts"]["contracts"]
            .as_array()
            .expect("contracts facet is a list");
        assert_eq!(facet_contracts.len(), 2);
        assert_eq!(facet_contracts[0]["name"], "manifest");
        assert_eq!(facet_contracts[0]["version"], manifest.version);
        assert_eq!(facet_contracts[1]["name"], "digest");
        assert_eq!(facet_contracts[1]["version"], digest.version);
        // The monitors facet is the report verbatim — reused, never
        // recomputed. The verdicts here are the monitor's own.
        assert_eq!(
            v["runFacets"]["lucidota_monitors"]["run_id"],
            "ingest-test-0123456789abcdef"
        );
        assert_eq!(
            v["runFacets"]["lucidota_monitors"]["worst"].as_str().unwrap(),
            match report.worst {
                etl_monitor::Status::Ok => "ok",
                etl_monitor::Status::Warn => "warn",
                etl_monitor::Status::Fail => "fail",
            }
        );
    }

    #[test]
    fn fail_event_carries_a_scrubbed_error_message() {
        let spec = EventSpec {
            manifest_id: None,
            error_message: Some("load failed: Authorization: Bearer abcdefghijklmnop"),
            ..test_spec()
        };
        let e = RunEvent::new(EventType::Fail, &test_ctx(), spec);
        assert!(e.validate().is_ok(), "{:?}", e.validate().unwrap_err());
        let v = e.to_json();
        assert_eq!(v["eventType"], "FAIL");
        let msg = v["runFacets"]["errorMessage"]["message"].as_str().unwrap();
        assert!(msg.contains("[REDACTED]"), "{msg}");
        assert!(!msg.contains("abcdefghijklmnop"), "{msg}");
        assert_eq!(v["runFacets"]["errorMessage"]["programmingLanguage"], "rust");
        // A failed run seals nothing: no manifest id.
        assert!(v["runFacets"]["lucidota_run"]["manifest_id"].is_null());
    }

    #[test]
    fn parent_facet_present_only_when_supplied() {
        let mut ctx = test_ctx();
        ctx.parent = Some(ParentRun {
            run_id: "parent-run-1".to_string(),
            job_namespace: "chimney".to_string(),
            job_name: "ingest".to_string(),
        });
        let e = RunEvent::new(EventType::Start, &ctx, test_spec());
        let v = e.to_json();
        assert_eq!(v["runFacets"]["parent"]["run"]["runId"], run_uuid("parent-run-1"));
        assert_eq!(v["runFacets"]["parent"]["job"]["name"], "ingest");
    }

    #[test]
    fn dataset_schema_facet_references_the_contract_not_its_fields() {
        let chunk = etl_schema::chunk_contract().expect("shipped chunk contract");
        let ds = Dataset::file(Path::new("/out/chunks.jsonl")).with_contract(
            &chunk.reference(),
            &test_version(),
        );
        let v = serde_json::to_value(&ds).expect("serializes");
        assert_eq!(v["namespace"], "file");
        assert_eq!(v["name"], "/out/chunks.jsonl");
        let facet = &v["facets"]["lucidota_schema"];
        assert_eq!(facet["contract"]["name"], "chunk");
        assert_eq!(facet["contract"]["version"], chunk.version);
        // No field list is duplicated into the facet, ever.
        assert!(facet.get("fields").is_none(), "{facet}");
        assert!(facet.get("required").is_none(), "{facet}");
    }

    #[test]
    fn custom_facet_schema_urls_pin_the_commit() {
        let e = RunEvent::new(EventType::Start, &test_ctx(), test_spec());
        let v = e.to_json();
        let url = v["runFacets"]["lucidota_run"]["_schemaURL"].as_str().unwrap();
        assert!(
            url.contains("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            "{url}"
        );
        assert!(url.ends_with("/etl-lineage/facets/lucidota-run.json"), "{url}");
        // Standard facets use the published OpenLineage schema URLs.
        assert_eq!(
            v["runFacets"]["nominalTime"]["_schemaURL"],
            NOMINAL_TIME_SCHEMA_URL
        );
    }

    #[test]
    fn tarball_build_omits_schema_url_rather_than_pinning_a_branch() {
        let ctx = RunContext::new(
            "ingest",
            "ingest-test-0123456789abcdef",
            None,
            RunVersion::unknown(),
        );
        let e = RunEvent::new(EventType::Start, &ctx, test_spec());
        let v = e.to_json();
        assert!(v["runFacets"]["lucidota_run"]["_schemaURL"].is_null());
        assert!(v["runFacets"]["lucidota_run"]["_producer"].is_string());
        // The event still validates: _schemaURL is an envelope extra,
        // never a required field.
        assert!(e.validate().is_ok());
    }

    #[test]
    fn validate_rejects_malformed_events() {
        let good = RunEvent::new(EventType::Complete, &test_ctx(), test_spec()).to_json();
        assert!(validate_event_json(&good).is_ok());

        let mut bad_type = good.clone();
        bad_type["eventType"] = json!("RUNNING");
        assert!(validate_event_json(&bad_type).is_err());

        let mut bad_uuid = good.clone();
        bad_uuid["run"]["runId"] = json!("not-a-uuid");
        assert!(validate_event_json(&bad_uuid).is_err());

        let mut bad_time = good.clone();
        bad_time["eventTime"] = json!("yesterday");
        assert!(validate_event_json(&bad_time).is_err());

        let mut no_job = good.clone();
        no_job["job"]["name"] = json!("");
        assert!(validate_event_json(&no_job).is_err());

        let mut no_run_id = good.clone();
        no_run_id["runFacets"]["lucidota_run"]
            .as_object_mut()
            .unwrap()
            .remove("run_id");
        assert!(validate_event_json(&no_run_id).is_err());

        // A FAIL without an errorMessage facet is a contradiction.
        let mut silent_fail =
            RunEvent::new(EventType::Fail, &test_ctx(), test_spec()).to_json();
        silent_fail["runFacets"]
            .as_object_mut()
            .unwrap()
            .remove("errorMessage");
        assert!(validate_event_json(&silent_fail).is_err());

        // A COMPLETE without a manifest id references nothing sealed.
        let mut no_manifest = good.clone();
        no_manifest["runFacets"]["lucidota_run"]
            .as_object_mut()
            .unwrap()
            .remove("manifest_id");
        assert!(validate_event_json(&no_manifest).is_err());
    }

    #[test]
    fn emitter_appends_and_reads_back_in_order() {
        let dir = std::env::temp_dir().join(format!(
            "etl_lineage_emit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let emitter = LineageEmitter::new(&dir);
        // The dir does not exist yet: the first emit creates it.
        let ctx = test_ctx();
        let start = RunEvent::new(
            EventType::Start,
            &ctx,
            EventSpec {
                nominal_end_unix: None,
                manifest_id: None,
                ..test_spec()
            },
        );
        let complete = RunEvent::new(EventType::Complete, &ctx, test_spec());
        emitter.emit(&start).expect("emit START");
        emitter.emit(&complete).expect("emit COMPLETE");
        // A second run in the same dir appends (the file is the run
        // dir's event log, not one run's).
        let ctx2 = RunContext::new("ingest", "second-run", None, test_version());
        emitter
            .emit(&RunEvent::new(
                EventType::Start,
                &ctx2,
                EventSpec {
                    nominal_end_unix: None,
                    manifest_id: None,
                    ..test_spec()
                },
            ))
            .expect("emit second START");
        let events = read_events(emitter.path()).expect("read back");
        assert_eq!(events.len(), 3);
        assert_eq!(events[0]["eventType"], "START");
        assert_eq!(events[1]["eventType"], "COMPLETE");
        assert_eq!(events[2]["eventType"], "START");
        assert_eq!(events[0]["run"]["runId"], events[1]["run"]["runId"]);
        assert_ne!(events[0]["run"]["runId"], events[2]["run"]["runId"]);
        for e in &events {
            assert!(validate_event_json(e).is_ok(), "{e}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
