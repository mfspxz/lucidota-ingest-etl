//! The signed run digest — "happy map and a salad" (CHIMNEY 10/10 B5,
//! BENCHMARK.md §5 steal #6, GX Data Docs idea, local and signed).
//!
//! Every run ends with a readable digest of what landed, what was
//! rejected, and what to do next:
//!
//! * `digest.txt` — human-readable text (the salad).
//! * `digest.json` — the machine-readable JSON twin carrying the SAME
//!   numbers ([`verify_twins`] proves the two agree).
//!
//! ## Sealing: the run's EXISTING seal, extended — never a second envelope
//!
//! A [`RunDigest`] carries the run's sealed `manifest_id` (the
//! `RunManifest` / `PipelineReceipt` id — the seal that already covers
//! the receipt chain) plus its own `digest_id`, computed exactly the
//! way a stage receipt computes its `receipt_id`: sha256 over the
//! canonical JSON of the payload (see `etl-pipeline` `receipt.rs`
//! `canonical_hash`). [`RunDigest::verify`] recomputes it; any edit
//! to the digest after sealing breaks the check, the same way a
//! tampered receipt breaks `verify()`. The digest is a derived view
//! of a sealed run, like the monitors section riding in the manifest
//! — it adds no new trust root.
//!
//! ## Inputs
//!
//! Callers build a [`DigestInput`] from their run's own evidence:
//! stage counts from the sealed receipts, landed counts from the
//! outputs, rejections from the quarantine (or the monitor's quality
//! details), and the five-pillar [`MonitorReport`] — reused as-is,
//! never recomputed here. Next steps are derived from the rejections
//! and the monitor verdicts (see [`derive_next_steps`]).
//!
//! Callers that scrub operator-supplied strings (C1: run ids, corpus
//! names, quarantine reasons) must scrub BEFORE building the input:
//! the seal covers the values as given, so scrubbing after sealing
//! would break `verify()`. Sealed digest files are written verbatim.

use etl_monitor::{MonitorReport, Status};
/// Re-exported so digest callers (e.g. `ingest`, which has no direct
/// etl-monitor edge) can build stage counts for a `DigestInput`.
pub use etl_monitor::StageCount;
/// Re-exported so digest callers read the sealed version's type from
/// here rather than adding an etl-schema edge of their own.
pub use etl_schema::RunVersion;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// One landed count: what arrived, and how many of it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LandedCount {
    pub label: String,
    pub count: u64,
}

/// One rejection reason and how many records it caught.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rejection {
    pub reason: String,
    pub count: u64,
}

/// Everything a digest is built from. Callers fill this from their
/// run's own evidence; [`RunDigest::seal`] sorts/merges the rejection
/// reasons and derives the next steps.
#[derive(Debug, Clone, Default)]
pub struct DigestInput {
    pub run_id: String,
    /// The sealed run's manifest id (RunManifest / PipelineReceipt).
    pub manifest_id: String,
    /// Whether the run's own seal verified at digest time.
    pub manifest_valid: bool,
    /// Per-stage in/out counts (from the sealed receipts).
    pub stages: Vec<StageCount>,
    /// What landed, in caller-chosen display order.
    pub landed: Vec<LandedCount>,
    /// Total rejected/quarantined records (doc-level unless the
    /// caller says otherwise in the reasons).
    pub rejected_total: u64,
    /// Rejection reasons with counts (merged + sorted at seal time).
    pub rejections: Vec<Rejection>,
    /// File holding the rejected records, when one exists
    /// (e.g. `"quarantine.jsonl"` on the ingest path). `None` when
    /// the run writes no rejects file — the reasons in the digest
    /// are the audit trail then.
    pub rejects_file: Option<String>,
    /// Five-pillar monitor verdicts (etl-monitor, reused as-is).
    /// `None` when the run was not monitored.
    pub monitors: Option<MonitorReport>,
}

/// A sealed run digest: the payload plus its `digest_id` (sha256 over
/// the canonical JSON of the payload — the receipt pattern).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunDigest {
    pub run_id: String,
    pub manifest_id: String,
    pub manifest_valid: bool,
    /// The code version that produced this digest (CHIMNEY 10/10 D7):
    /// git commit (full + short), branch, workspace version — captured
    /// at build time, covered by the digest seal. `#[serde(default)]`
    /// keeps pre-D7 digests deserializable (their `digest_id` was
    /// sealed without this field, so `verify()` on them is false —
    /// correctly: they predate version binding).
    #[serde(default)]
    pub run_version: RunVersion,
    pub stages: Vec<StageCount>,
    pub landed: Vec<LandedCount>,
    pub rejected_total: u64,
    pub rejections: Vec<Rejection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejects_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monitors: Option<MonitorReport>,
    /// Worst monitor verdict (`ok`/`warn`/`fail`), or `null` when
    /// the run was not monitored. Derived from `monitors` at seal.
    pub worst: Option<Status>,
    pub next_steps: Vec<String>,
    pub digest_id: String,
}

impl RunDigest {
    /// Seal a digest: merge + sort rejection reasons, derive the next
    /// steps, and compute `digest_id` over the canonical payload.
    pub fn seal(mut input: DigestInput) -> Self {
        // Merge duplicate reasons, then sort by count desc, reason asc
        // (deterministic: the same evidence always seals the same way).
        let mut merged: BTreeMap<String, u64> = BTreeMap::new();
        for r in input.rejections.drain(..) {
            *merged.entry(r.reason).or_default() += r.count;
        }
        let mut rejections: Vec<Rejection> = merged
            .into_iter()
            .map(|(reason, count)| Rejection { reason, count })
            .collect();
        rejections.sort_by(|a, b| b.count.cmp(&a.count).then(a.reason.cmp(&b.reason)));
        let worst = input.monitors.as_ref().map(|m| m.worst);
        let next_steps = derive_next_steps(
            input.manifest_valid,
            input.rejected_total,
            input.rejects_file.as_deref(),
            input.monitors.as_ref(),
        );
        let mut d = RunDigest {
            run_id: input.run_id,
            manifest_id: input.manifest_id,
            manifest_valid: input.manifest_valid,
            // The digest binds the running code's version (same
            // binary as the run it describes — no caller input).
            run_version: RunVersion::current(),
            stages: input.stages,
            landed: input.landed,
            rejected_total: input.rejected_total,
            rejections,
            rejects_file: input.rejects_file,
            monitors: input.monitors,
            worst,
            next_steps,
            digest_id: String::new(),
        };
        d.digest_id = d.canonical_hash();
        d
    }

    /// The canonical payload: every sealed field except `digest_id`.
    /// Built with `json!` (serde_json sorts map keys), so the bytes
    /// are deterministic — the same digest always hashes the same.
    fn canonical_payload(&self) -> Value {
        json!({
            "run_id": self.run_id,
            "manifest_id": self.manifest_id,
            "manifest_valid": self.manifest_valid,
            "run_version": self.run_version,
            "stages": self.stages,
            "landed": self.landed,
            "rejected_total": self.rejected_total,
            "rejections": self.rejections,
            "rejects_file": self.rejects_file,
            "monitors": self.monitors,
            "worst": self.worst,
            "next_steps": self.next_steps,
        })
    }

    fn canonical_hash(&self) -> String {
        sha256_hex(self.canonical_payload().to_string().as_bytes())
    }

    /// Recompute the seal: true only if nothing changed since sealing.
    pub fn verify(&self) -> bool {
        self.canonical_hash() == self.digest_id
    }

    /// The JSON twin: the canonical payload plus `digest_id`.
    pub fn to_json(&self) -> Value {
        let mut v = self.canonical_payload();
        v["digest_id"] = json!(self.digest_id);
        v
    }

    /// Verify a parsed `digest.json` value: the seal recomputes over
    /// the payload (everything except `digest_id`).
    pub fn verify_json(v: &Value) -> bool {
        let Some(id) = v.get("digest_id").and_then(|d| d.as_str()) else {
            return false;
        };
        let Some(obj) = v.as_object() else {
            return false;
        };
        let mut payload = obj.clone();
        payload.remove("digest_id");
        sha256_hex(Value::Object(payload).to_string().as_bytes()) == id
    }

    /// The human-readable text twin (the salad). Every number in the
    /// JSON twin appears here in a parseable `label: number` line, so
    /// [`verify_twins`] can prove the two agree.
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        s.push_str("CHIMNEY run digest\n");
        s.push_str(&format!("run: {}\n", self.run_id));
        s.push_str(&format!(
            "manifest: {} (seal verifies: {})\n",
            self.manifest_id,
            if self.manifest_valid { "yes" } else { "NO" }
        ));
        s.push_str(&format!("digest: {}\n", self.digest_id));
        // The code version, human-readable (D7). `verify_twins`
        // ignores this header line (it checks numbers + ids, and the
        // version is sealed in the JSON twin, not the text).
        s.push_str(&format!("version: {}\n", self.run_version.short_label()));
        match self.worst {
            Some(w) => s.push_str(&format!(
                "worst monitor verdict: {}\n",
                format!("{w:?}").to_uppercase()
            )),
            None => s.push_str("worst monitor verdict: not recorded\n"),
        }
        s.push_str("\nLanded\n");
        if self.landed.is_empty() {
            s.push_str("  nothing landed\n");
        } else {
            for l in &self.landed {
                s.push_str(&format!("  {}: {}\n", l.label, l.count));
            }
        }
        s.push_str("\nStages\n");
        if self.stages.is_empty() {
            s.push_str("  no stages recorded\n");
        } else {
            for st in &self.stages {
                s.push_str(&format!(
                    "  {}: {} in, {} out\n",
                    st.stage, st.records_in, st.records_out
                ));
            }
        }
        s.push_str("\nRejected / quarantined\n");
        s.push_str(&format!("  total rejected: {}\n", self.rejected_total));
        if self.rejections.is_empty() {
            s.push_str("  none — nothing was rejected or quarantined\n");
        } else {
            for r in &self.rejections {
                s.push_str(&format!("  {} (x{})\n", r.reason, r.count));
            }
        }
        // The rejects-file pointer only matters when something was
        // rejected; on a clean run it would just be noise under "none".
        if self.rejected_total > 0 {
            if let Some(f) = &self.rejects_file {
                s.push_str(&format!("  see {f}\n"));
            }
        }
        s.push_str("\nMonitors\n");
        match &self.monitors {
            Some(m) => {
                let p = &m.pillars;
                for (name, r) in [
                    ("freshness", &p.freshness),
                    ("quality", &p.quality),
                    ("volume", &p.volume),
                    ("schema", &p.schema),
                    ("lineage", &p.lineage),
                ] {
                    s.push_str(&format!(
                        "  {}: {} — {}\n",
                        name,
                        format!("{:?}", r.status).to_uppercase(),
                        r.reason
                    ));
                }
            }
            None => {
                s.push_str("  not recorded — this run was not monitored (no five-pillar verdicts)\n");
            }
        }
        s.push_str("\nNext steps\n");
        for (i, step) in self.next_steps.iter().enumerate() {
            s.push_str(&format!("  {}. {}\n", i + 1, step));
        }
        s
    }
}

/// Concrete next steps, derived from the rejections and the monitor
/// verdicts — never invented. Order: seal failure first (trust),
/// then quarantine, then one step per non-OK pillar (quality is
/// skipped when the quarantine step already covers it).
pub fn derive_next_steps(
    manifest_valid: bool,
    rejected_total: u64,
    rejects_file: Option<&str>,
    monitors: Option<&MonitorReport>,
) -> Vec<String> {
    let mut steps = Vec::new();
    if !manifest_valid {
        steps.push(
            "manifest seal FAILED — do not trust this run's outputs; re-run and check the receipt chain"
                .to_string(),
        );
    }
    if rejected_total > 0 {
        let noun = if rejected_total == 1 { "record" } else { "records" };
        match rejects_file {
            Some(f) => steps.push(format!(
                "{rejected_total} {noun} quarantined — see {f} for the rejected records"
            )),
            None => steps.push(format!(
                "{rejected_total} {noun} rejected — see the rejection reasons above"
            )),
        }
    }
    if let Some(m) = monitors {
        let p = &m.pillars;
        for (name, r) in [
            ("freshness", &p.freshness),
            ("quality", &p.quality),
            ("volume", &p.volume),
            ("schema", &p.schema),
            ("lineage", &p.lineage),
        ] {
            if r.status == Status::Ok {
                continue;
            }
            // The quarantine step already says what quality says.
            if name == "quality" && rejected_total > 0 {
                continue;
            }
            steps.push(format!(
                "{name} {} — {}",
                format!("{:?}", r.status).to_uppercase(),
                r.reason
            ));
        }
    }
    if steps.is_empty() {
        steps.push("no action required — run is clean".to_string());
    }
    steps
}

/// Write the digest twins next to a run's other outputs
/// (`digest.json` + `digest.txt`). Written verbatim — the seal covers
/// the bytes as rendered, so callers must not scrub or reformat
/// after this point (scrub inputs before sealing instead).
pub fn write_digest(dir: &Path, digest: &RunDigest) -> std::io::Result<()> {
    // `digest.to_json()` is a concrete Value, so serialization cannot
    // fail in practice — but a violated invariant is a typed io error
    // (C9), never a panic.
    let value = digest.to_json();
    // Schema-contract gate (CHIMNEY 10/10 D2): the digest validates
    // against its shipped ODCS contract before EITHER twin is
    // written — a drifted digest struct fails the run here, never a
    // bad digest.json on disk. This covers both callers (ingest
    // finish() and etl-pipeline), since both go through here.
    let contract = etl_schema::digest_contract().map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("shipped digest contract unusable: {e}"),
        )
    })?;
    if let Err(v) = contract.validate(&value) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "contract violation ({} v{}): {}",
                contract.name, contract.version, v
            ),
        ));
    }
    let json = serde_json::to_string_pretty(&value).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("serialize digest.json: {e}"),
        )
    })?;
    std::fs::write(dir.join("digest.json"), json)?;
    std::fs::write(dir.join("digest.txt"), digest.to_text())?;
    Ok(())
}

/// Prove the text twin and the JSON twin carry the SAME numbers:
/// parse the structured `label: number` lines out of the text and
/// compare them against the JSON, plus the header ids and the
/// monitor verdicts (status + reason verbatim).
pub fn verify_twins(text: &str, json: &Value) -> bool {
    let mut section = "";
    let mut landed: BTreeMap<String, u64> = BTreeMap::new();
    let mut stages: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut rejections: BTreeMap<String, u64> = BTreeMap::new();
    let mut rejected_total: Option<u64> = None;
    let mut monitors: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut header: BTreeMap<String, String> = BTreeMap::new();
    for line in text.lines() {
        match line {
            "Landed" | "Stages" | "Rejected / quarantined" | "Monitors" | "Next steps" => {
                section = line;
                continue;
            }
            _ => {}
        }
        let Some(body) = line.strip_prefix("  ") else {
            // Header lines (no indent): `run:`, `manifest:`, `digest:`,
            // `worst monitor verdict:`.
            if let Some((k, v)) = line.split_once(": ") {
                header.insert(k.to_string(), v.to_string());
            }
            continue;
        };
        match section {
            "Landed" => {
                if let Some((label, n)) = parse_count_line(body) {
                    landed.insert(label, n);
                }
            }
            "Stages" => {
                if let Some((stage, rin, rout)) = parse_stage_line(body) {
                    stages.insert(stage, (rin, rout));
                }
            }
            "Rejected / quarantined" => {
                if let Some(n) = body
                    .strip_prefix("total rejected: ")
                    .and_then(|s| s.parse().ok())
                {
                    rejected_total = Some(n);
                } else if let Some((reason, n)) = parse_rejection_line(body) {
                    rejections.insert(reason, n);
                }
            }
            "Monitors" => {
                if let Some((pillar, status, reason)) = parse_monitor_line(body) {
                    monitors.insert(pillar, (status, reason));
                }
            }
            _ => {}
        }
    }
    // Header ids.
    if header.get("run").map(String::as_str) != json.get("run_id").and_then(|v| v.as_str()) {
        return false;
    }
    let manifest_line = header.get("manifest").cloned().unwrap_or_default();
    let manifest_id = manifest_line.split(' ').next().unwrap_or("");
    if manifest_id != json.get("manifest_id").and_then(|v| v.as_str()).unwrap_or("") {
        return false;
    }
    if header.get("digest").map(String::as_str) != json.get("digest_id").and_then(|v| v.as_str()) {
        return false;
    }
    // Landed counts.
    let jlanded = json.get("landed").and_then(|v| v.as_array());
    let mut jlanded_map: BTreeMap<String, u64> = BTreeMap::new();
    if let Some(arr) = jlanded {
        for e in arr {
            if let (Some(l), Some(c)) = (
                e.get("label").and_then(|v| v.as_str()),
                e.get("count").and_then(|v| v.as_u64()),
            ) {
                jlanded_map.insert(l.to_string(), c);
            }
        }
    }
    if landed != jlanded_map {
        return false;
    }
    // Stage counts.
    let jstages = json.get("stages").and_then(|v| v.as_array());
    let mut jstage_map: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    if let Some(arr) = jstages {
        for e in arr {
            if let (Some(s), Some(i), Some(o)) = (
                e.get("stage").and_then(|v| v.as_str()),
                e.get("records_in").and_then(|v| v.as_u64()),
                e.get("records_out").and_then(|v| v.as_u64()),
            ) {
                jstage_map.insert(s.to_string(), (i, o));
            }
        }
    }
    if stages != jstage_map {
        return false;
    }
    // Rejections.
    if rejected_total != json.get("rejected_total").and_then(|v| v.as_u64()) {
        return false;
    }
    let jrej = json.get("rejections").and_then(|v| v.as_array());
    let mut jrej_map: BTreeMap<String, u64> = BTreeMap::new();
    if let Some(arr) = jrej {
        for e in arr {
            if let (Some(r), Some(c)) = (
                e.get("reason").and_then(|v| v.as_str()),
                e.get("count").and_then(|v| v.as_u64()),
            ) {
                jrej_map.insert(r.to_string(), c);
            }
        }
    }
    if rejections != jrej_map {
        return false;
    }
    // Monitor verdicts: status + reason verbatim, or both absent.
    match json.get("monitors") {
        Some(m) if !m.is_null() => {
            let pillars = match m.get("pillars") {
                Some(p) => p,
                None => return false,
            };
            for pillar in ["freshness", "quality", "volume", "schema", "lineage"] {
                let (Some(status), Some(reason)) = (
                    pillars
                        .get(pillar)
                        .and_then(|p| p.get("status"))
                        .and_then(|v| v.as_str()),
                    pillars
                        .get(pillar)
                        .and_then(|p| p.get("reason"))
                        .and_then(|v| v.as_str()),
                ) else {
                    return false;
                };
                match monitors.get(pillar) {
                    Some((ts, tr)) if ts == &status.to_uppercase() && tr == reason => {}
                    _ => return false,
                }
            }
            let worst = m.get("worst").and_then(|v| v.as_str()).unwrap_or("");
            if header.get("worst monitor verdict").map(String::as_str)
                != Some(&worst.to_uppercase())
            {
                return false;
            }
        }
        _ => {
            if !monitors.is_empty() {
                return false;
            }
            if header.get("worst monitor verdict").map(String::as_str)
                != Some("not recorded")
            {
                return false;
            }
        }
    }
    true
}

/// `  <label>: <n>` → (label, n).
fn parse_count_line(body: &str) -> Option<(String, u64)> {
    let (label, n) = body.rsplit_once(": ")?;
    Some((label.to_string(), n.trim().parse().ok()?))
}

/// `  <stage>: <in> in, <out> out` → (stage, in, out).
fn parse_stage_line(body: &str) -> Option<(String, u64, u64)> {
    let (stage, rest) = body.split_once(": ")?;
    let (rin, rout) = rest.split_once(" in, ")?;
    let rout = rout.strip_suffix(" out")?;
    Some((
        stage.to_string(),
        rin.trim().parse().ok()?,
        rout.trim().parse().ok()?,
    ))
}

/// `  <reason> (x<n>)` → (reason, n). The LAST ` (x..)` suffix wins,
/// so reasons containing parentheses still parse.
fn parse_rejection_line(body: &str) -> Option<(String, u64)> {
    let body = body.strip_suffix(')')?;
    let (reason, n) = body.rsplit_once(" (x")?;
    Some((reason.to_string(), n.parse().ok()?))
}

/// `  <pillar>: <STATUS> — <reason>` → (pillar, status, reason).
fn parse_monitor_line(body: &str) -> Option<(String, String, String)> {
    let (pillar, rest) = body.split_once(": ")?;
    let (status, reason) = rest.split_once(" — ")?;
    Some((
        pillar.to_string(),
        status.to_string(),
        reason.to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use etl_monitor::{PillarReport, Pillars};

    fn ok_pillar(reason: &str) -> PillarReport {
        PillarReport {
            status: Status::Ok,
            reason: reason.to_string(),
            details: json!({}),
        }
    }

    fn report_with(worst: Status, quality: PillarReport, freshness: PillarReport) -> MonitorReport {
        MonitorReport {
            run_id: "run-1".to_string(),
            started_at: 1_763_000_000,
            finished_at: Some(1_763_000_000),
            worst,
            pillars: Pillars {
                freshness,
                quality,
                volume: ok_pillar("2 records in, 2 out across 2 stages"),
                schema: ok_pillar("contract chunk@1.1.0 in force"),
                lineage: ok_pillar("2 stages executed in order, chain verified"),
            },
        }
    }

    fn dirty_input() -> DigestInput {
        DigestInput {
            run_id: "run-1".to_string(),
            manifest_id: "ab".repeat(32),
            manifest_valid: true,
            stages: vec![
                StageCount {
                    stage: "custody".to_string(),
                    records_in: 0,
                    records_out: 2,
                    comparable: false,
                },
                StageCount {
                    stage: "parse".to_string(),
                    records_in: 2,
                    records_out: 1,
                    comparable: true,
                },
            ],
            landed: vec![
                LandedCount { label: "docs discovered".to_string(), count: 2 },
                LandedCount { label: "docs indexed".to_string(), count: 1 },
                LandedCount { label: "chunks".to_string(), count: 3 },
            ],
            rejected_total: 1,
            rejections: vec![Rejection {
                reason: "unknown (no content markers)".to_string(),
                count: 1,
            }],
            rejects_file: None,
            monitors: Some(report_with(
                Status::Fail,
                PillarReport {
                    status: Status::Fail,
                    reason: "1 of 2 records quarantined (50%): unknown (no content markers) (x1)"
                        .to_string(),
                    details: json!({"quarantined_records": 1, "inputs": 2}),
                },
                ok_pillar("2 inputs, newest 0d old, oldest 0d old"),
            )),
        }
    }

    #[test]
    fn sealed_digest_verifies_and_json_verifies() {
        let d = RunDigest::seal(dirty_input());
        assert!(d.verify(), "fresh seal verifies");
        assert!(RunDigest::verify_json(&d.to_json()), "JSON twin verifies");
        assert_eq!(d.digest_id.len(), 64);
        assert!(d.digest_id.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn tampered_digest_fails_verify() {
        let d = RunDigest::seal(dirty_input());
        let mut v = d.to_json();
        v["rejected_total"] = json!(0);
        assert!(!RunDigest::verify_json(&v), "tampered count must fail");
        let mut v = d.to_json();
        v.as_object_mut().unwrap().remove("digest_id");
        assert!(!RunDigest::verify_json(&v), "missing seal must fail");
        let mut d2 = d.clone();
        d2.landed[0].count = 999;
        assert!(!d2.verify(), "tampered struct must fail");
    }

    #[test]
    fn sealed_digest_json_validates_against_digest_contract() {
        // D2: a sealed digest's JSON twin satisfies its shipped ODCS
        // contract — the shape write_digest gates on.
        let d = RunDigest::seal(dirty_input());
        let contract = etl_schema::digest_contract().expect("digest contract parses");
        contract
            .validate(&d.to_json())
            .expect("sealed digest must satisfy its contract");
        // A wrong-typed field fails with a named violation.
        let mut v = d.to_json();
        v["rejected_total"] = json!("one");
        let err = contract.validate(&v).unwrap_err();
        assert_eq!(err.kind(), "wrong_type");
        assert!(err.to_string().contains("rejected_total"), "{err}");
        // An unknown field fails under freeze.
        let mut v = d.to_json();
        v["surprise"] = json!(true);
        assert_eq!(contract.validate(&v).unwrap_err().kind(), "unknown_field");
    }

    #[test]
    fn write_digest_writes_twins_for_a_valid_digest() {
        // D2: the gate lets a valid digest through and writes both
        // twins (the gate itself is the same code path).
        let d = RunDigest::seal(dirty_input());
        let dir = std::env::temp_dir().join(format!(
            "etl_digest_gate_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_digest(&dir, &d).expect("valid digest writes");
        assert!(dir.join("digest.json").is_file());
        assert!(dir.join("digest.txt").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn text_and_json_twins_agree() {
        let d = RunDigest::seal(dirty_input());
        let text = d.to_text();
        assert!(verify_twins(&text, &d.to_json()), "twins must agree:\n{text}");
        // A drifted twin is caught: change one number in the text.
        let drifted = text.replace("docs indexed: 1", "docs indexed: 2");
        assert!(!verify_twins(&drifted, &d.to_json()), "drifted text must fail");
        let drifted = text.replace("total rejected: 1", "total rejected: 0");
        assert!(!verify_twins(&drifted, &d.to_json()), "drifted total must fail");
    }

    #[test]
    fn sealed_digest_binds_the_run_version() {
        // D7: every sealed digest records the code version that
        // produced it, and the seal covers it — tampering with any
        // version field breaks verify() (struct and JSON twin).
        let d = RunDigest::seal(dirty_input());
        assert!(d.verify());
        assert_eq!(d.run_version, RunVersion::current());
        assert!(!d.run_version.commit.is_empty());
        assert_eq!(d.run_version.workspace_version, "0.1.0");
        let json = d.to_json();
        assert_eq!(json["run_version"]["commit"], d.run_version.commit);
        let mut tampered = d.clone();
        tampered.run_version.commit = "0".repeat(40);
        assert!(!tampered.verify());
        let mut v = d.to_json();
        v["run_version"]["branch"] = json!("forged-branch");
        assert!(!RunDigest::verify_json(&v), "tampered version must fail");
        let mut tampered = d.clone();
        tampered.run_version.workspace_version = "9.9.9".to_string();
        assert!(!tampered.verify());
        // The text twin carries the version line, and the twins
        // still agree with it present.
        let text = d.to_text();
        assert!(
            text.contains(&format!("version: {}", d.run_version.short_label())),
            "{text}"
        );
        assert!(verify_twins(&text, &d.to_json()), "twins must agree:\n{text}");
    }

    #[test]
    fn pre_version_digest_deserializes_but_does_not_verify() {
        // D7: a pre-D7 digest (no run_version field) still parses —
        // with `unknown` git fields — and correctly fails verify().
        let d = RunDigest::seal(dirty_input());
        let mut v = d.to_json();
        v.as_object_mut().unwrap().remove("run_version");
        let parsed: RunDigest = serde_json::from_value(v).expect("old shape parses");
        assert!(!parsed.run_version.is_known());
        assert!(!parsed.verify());
    }

    #[test]
    fn text_carries_the_quarantine_and_the_seal() {
        let d = RunDigest::seal(dirty_input());
        let text = d.to_text();
        assert!(text.contains("total rejected: 1"), "{text}");
        assert!(text.contains("unknown (no content markers) (x1)"), "{text}");
        assert!(text.contains(&format!("manifest: {}", d.manifest_id)), "{text}");
        assert!(text.contains(&format!("digest: {}", d.digest_id)), "{text}");
        assert!(text.contains("worst monitor verdict: FAIL"), "{text}");
        assert!(text.contains("quality: FAIL — 1 of 2 records quarantined"), "{text}");
    }

    #[test]
    fn next_steps_point_at_the_rejects_file() {
        let mut input = dirty_input();
        input.rejects_file = Some("quarantine.jsonl".to_string());
        let d = RunDigest::seal(input);
        assert!(
            d.next_steps
                .iter()
                .any(|s| s.contains("1 record quarantined — see quarantine.jsonl")),
            "steps: {:?}",
            d.next_steps
        );
    }

    #[test]
    fn next_steps_name_a_stale_source() {
        let mut input = dirty_input();
        input.rejected_total = 0;
        input.rejections.clear();
        input.monitors = Some(report_with(
            Status::Fail,
            ok_pillar("no records quarantined"),
            PillarReport {
                status: Status::Fail,
                reason: "all 2 inputs older than 365d (newest 400d old) — archival, not current"
                    .to_string(),
                details: json!({"inputs": 2, "newest_age_days": 400}),
            },
        ));
        let d = RunDigest::seal(input);
        assert!(
            d.next_steps.iter().any(|s| s.contains("freshness FAIL")
                && s.contains("newest 400d old")),
            "steps: {:?}",
            d.next_steps
        );
    }

    #[test]
    fn clean_run_shows_zero_rejections_and_no_action() {
        let input = DigestInput {
            run_id: "run-clean".to_string(),
            manifest_id: "cd".repeat(32),
            manifest_valid: true,
            stages: vec![StageCount {
                stage: "parse".to_string(),
                records_in: 2,
                records_out: 2,
                comparable: true,
            }],
            landed: vec![LandedCount { label: "docs indexed".to_string(), count: 2 }],
            rejected_total: 0,
            rejections: vec![],
            rejects_file: Some("quarantine.jsonl".to_string()),
            monitors: Some(report_with(
                Status::Ok,
                ok_pillar("no records quarantined"),
                ok_pillar("2 inputs, newest 0d old, oldest 0d old"),
            )),
        };
        let d = RunDigest::seal(input);
        assert_eq!(d.rejected_total, 0);
        assert!(d.rejections.is_empty());
        assert_eq!(d.next_steps, vec!["no action required — run is clean"]);
        let text = d.to_text();
        assert!(text.contains("total rejected: 0"), "{text}");
        assert!(text.contains("none — nothing was rejected or quarantined"), "{text}");
        assert!(verify_twins(&text, &d.to_json()), "clean twins must agree");
    }

    #[test]
    fn unmonitored_run_renders_honestly() {
        let mut input = dirty_input();
        input.monitors = None;
        input.rejected_total = 0;
        input.rejections.clear();
        let d = RunDigest::seal(input);
        assert_eq!(d.worst, None);
        let text = d.to_text();
        assert!(text.contains("worst monitor verdict: not recorded"), "{text}");
        assert!(text.contains("not recorded — this run was not monitored"), "{text}");
        assert!(verify_twins(&text, &d.to_json()), "unmonitored twins must agree");
    }

    #[test]
    fn duplicate_reasons_merge_and_sort_by_count() {
        let mut input = dirty_input();
        input.rejections = vec![
            Rejection { reason: "b reason".to_string(), count: 1 },
            Rejection { reason: "a reason".to_string(), count: 3 },
            Rejection { reason: "b reason".to_string(), count: 2 },
        ];
        input.rejected_total = 6;
        let d = RunDigest::seal(input);
        assert_eq!(
            d.rejections,
            vec![
                Rejection { reason: "a reason".to_string(), count: 3 },
                Rejection { reason: "b reason".to_string(), count: 3 },
            ]
        );
        assert!(d.verify());
    }

    #[test]
    fn broken_manifest_seal_is_the_first_next_step() {
        let mut input = dirty_input();
        input.manifest_valid = false;
        let d = RunDigest::seal(input);
        assert!(
            d.next_steps[0].starts_with("manifest seal FAILED"),
            "steps: {:?}",
            d.next_steps
        );
        assert!(d.to_text().contains("seal verifies: NO"));
    }
}
