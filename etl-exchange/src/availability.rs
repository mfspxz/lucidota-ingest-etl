use crate::plan::EmbedProviderId;
use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use thiserror::Error;

// INTEGRATION: EmbedProviderId is the canonical enum from `crate::plan`
// (Nvidia/Gemini/Mistral/Cohere/Cloudflare). The factory unit defined its
// own {Nvidia, LiteBox, Subprocess, Other(String)} with no Gemini/Mistral/
// Cohere variants; it is dropped. Tests below use Gemini where the factory
// tests used LiteBox (same test logic: another provider's events must not
// leak into this provider's summary).

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum AvailabilityOutcome {
    Success,
    RateLimited,
    HttpError(u16),
    TransportError,
    AuthError,
    Rejected400,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvailabilityEvent {
    pub ts: f64,
    pub provider: EmbedProviderId,
    pub model: String,
    pub outcome: AvailabilityOutcome,
    pub latency_ms: Option<u64>,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvailabilityLog {
    pub path: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvailabilitySummary {
    pub provider: EmbedProviderId,
    pub window_start: f64,
    pub attempts: u64,
    pub successes: u64,
    pub rate_limited: u64,
    pub http_errors: u64,
    pub transport_errors: u64,
    pub mean_latency_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Error)]
pub enum LogError {
    #[error("io error: {0} Fix: check the availability log path's parent directory exists and is writable, then re-run")]
    Io(String),
    #[error("malformed line {line}: {detail} Fix: fix or delete the malformed line in the availability log file, then re-run")]
    MalformedLine { line: usize, detail: String },
}

impl LogError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            LogError::Io(_) => "check the availability log path's parent directory exists and is writable, then re-run",
            LogError::MalformedLine { .. } => "fix or delete the malformed line in the availability log file, then re-run",
        })
    }
}

impl From<std::io::Error> for LogError {
    fn from(e: std::io::Error) -> Self {
        LogError::Io(e.to_string())
    }
}

impl AvailabilityLog {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub fn append(&self, ev: &AvailabilityEvent) -> Result<(), LogError> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let line = serde_json::to_string(ev).map_err(|e| LogError::Io(e.to_string()))?;
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        f.write_all(line.as_bytes())?;
        f.write_all(b"\n")?;
        f.flush()?;
        Ok(())
    }

    pub fn read_all(&self) -> Result<Vec<AvailabilityEvent>, LogError> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let content = fs::read_to_string(&self.path)?;
        let mut out = Vec::new();
        for (idx, raw) in content.lines().enumerate() {
            let line_no = idx + 1;
            if raw.trim().is_empty() {
                continue;
            }
            let ev: AvailabilityEvent = serde_json::from_str(raw).map_err(|e| {
                LogError::MalformedLine {
                    line: line_no,
                    detail: e.to_string(),
                }
            })?;
            out.push(ev);
        }
        Ok(out)
    }

    pub fn summary(&self, provider: EmbedProviderId, since_ts: f64) -> AvailabilitySummary {
        let mut summary = AvailabilitySummary {
            provider: provider.clone(),
            window_start: since_ts,
            attempts: 0,
            successes: 0,
            rate_limited: 0,
            http_errors: 0,
            transport_errors: 0,
            mean_latency_ms: None,
        };
        let events = match self.read_all() {
            Ok(v) => v,
            Err(_) => return summary,
        };
        let mut latency_sum: u64 = 0;
        let mut latency_count: u64 = 0;
        for ev in events {
            if ev.provider != provider {
                continue;
            }
            if ev.ts < since_ts {
                continue;
            }
            summary.attempts += 1;
            match &ev.outcome {
                AvailabilityOutcome::Success => summary.successes += 1,
                AvailabilityOutcome::RateLimited => summary.rate_limited += 1,
                AvailabilityOutcome::HttpError(_) => summary.http_errors += 1,
                AvailabilityOutcome::TransportError => summary.transport_errors += 1,
                AvailabilityOutcome::AuthError => {}
                AvailabilityOutcome::Rejected400 => {}
            }
            if let Some(l) = ev.latency_ms {
                latency_sum += l;
                latency_count += 1;
            }
        }
        if latency_count > 0 {
            summary.mean_latency_ms = Some(latency_sum as f64 / latency_count as f64);
        }
        summary
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvailabilityRecord;

impl Organelle for AvailabilityRecord {
    fn name(&self) -> &str {
        "availability-record"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Text")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "AvailabilityRecord")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let raw = inputs
            .get(0)
            .and_then(|v| v.data.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        // Input is a JSON object describing an operation:
        // { "op": "append", "path": "...", "event": {...} }
        // { "op": "read_all", "path": "..." }
        // { "op": "summary", "path": "...", "provider": ..., "since_ts": ... }
        let req: serde_json::Value = serde_json::from_str(raw)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("invalid json: {e}")))?;
        let op = req
            .get("op")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing op".into()))?;
        let path = req
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing path".into()))?;
        let log = AvailabilityLog::new(PathBuf::from(path));

        let result = match op {
            "append" => {
                let ev_val = req
                    .get("event")
                    .ok_or_else(|| OrganelleError::ExecutionFailed("missing event".into()))?;
                let ev: AvailabilityEvent = serde_json::from_value(ev_val.clone())
                    .map_err(|e| OrganelleError::ExecutionFailed(format!("bad event: {e}")))?;
                log.append(&ev)
                    .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;
                serde_json::json!({ "ok": true })
            }
            "read_all" => {
                let events = log
                    .read_all()
                    .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;
                serde_json::to_value(&events)
                    .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?
            }
            "summary" => {
                let provider: EmbedProviderId = serde_json::from_value(
                    req.get("provider")
                        .cloned()
                        .ok_or_else(|| OrganelleError::ExecutionFailed("missing provider".into()))?,
                )
                .map_err(|e| OrganelleError::ExecutionFailed(format!("bad provider: {e}")))?;
                let since_ts = req
                    .get("since_ts")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| OrganelleError::ExecutionFailed("missing since_ts".into()))?;
                let summary = log.summary(provider, since_ts);
                serde_json::to_value(&summary)
                    .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?
            }
            other => {
                return Err(OrganelleError::ExecutionFailed(format!(
                    "unknown op: {other}"
                )))
            }
        };

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "AvailabilityRecord"),
            result,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    fn tmp_path(name: &str) -> PathBuf {
        let mut p = env::temp_dir();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        p.push(format!("avail_test_{name}_{nanos}.jsonl"));
        p
    }

    fn ev(ts: f64, provider: EmbedProviderId, outcome: AvailabilityOutcome, lat: Option<u64>) -> AvailabilityEvent {
        AvailabilityEvent {
            ts,
            provider,
            model: "m".into(),
            outcome,
            latency_ms: lat,
            detail: "d".into(),
        }
    }

    #[test]
    fn membrane_smoke() {
        let o = AvailabilityRecord;
        assert_eq!(o.name(), "availability-record");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn append_read_roundtrip() {
        let path = tmp_path("roundtrip");
        let log = AvailabilityLog::new(path.clone());
        let e1 = ev(1.0, EmbedProviderId::Nvidia, AvailabilityOutcome::Success, Some(10));
        let e2 = ev(2.0, EmbedProviderId::Gemini, AvailabilityOutcome::RateLimited, None);
        log.append(&e1).unwrap();
        log.append(&e2).unwrap();
        let all = log.read_all().unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].provider, EmbedProviderId::Nvidia);
        assert_eq!(all[1].outcome, AvailabilityOutcome::RateLimited);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn summary_counts_fixture() {
        let path = tmp_path("summary");
        let log = AvailabilityLog::new(path.clone());
        log.append(&ev(1.0, EmbedProviderId::Nvidia, AvailabilityOutcome::Success, Some(100))).unwrap();
        log.append(&ev(2.0, EmbedProviderId::Nvidia, AvailabilityOutcome::Success, Some(200))).unwrap();
        log.append(&ev(3.0, EmbedProviderId::Nvidia, AvailabilityOutcome::RateLimited, None)).unwrap();
        log.append(&ev(4.0, EmbedProviderId::Nvidia, AvailabilityOutcome::HttpError(500), Some(50))).unwrap();
        log.append(&ev(5.0, EmbedProviderId::Nvidia, AvailabilityOutcome::TransportError, None)).unwrap();
        log.append(&ev(6.0, EmbedProviderId::Gemini, AvailabilityOutcome::Success, Some(1))).unwrap();
        log.append(&ev(0.5, EmbedProviderId::Nvidia, AvailabilityOutcome::Success, Some(999))).unwrap();
        let s = log.summary(EmbedProviderId::Nvidia, 1.0);
        assert_eq!(s.attempts, 5);
        assert_eq!(s.successes, 2);
        assert_eq!(s.rate_limited, 1);
        assert_eq!(s.http_errors, 1);
        assert_eq!(s.transport_errors, 1);
        // latencies counted: 100, 200, 50 -> mean 116.666...
        let m = s.mean_latency_ms.unwrap();
        assert!((m - 116.666666).abs() < 0.01);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn empty_log_zero_summary() {
        let path = tmp_path("empty");
        let log = AvailabilityLog::new(path.clone());
        let s = log.summary(EmbedProviderId::Nvidia, 0.0);
        assert_eq!(s.attempts, 0);
        assert_eq!(s.successes, 0);
        assert_eq!(s.rate_limited, 0);
        assert_eq!(s.http_errors, 0);
        assert_eq!(s.transport_errors, 0);
        assert!(s.mean_latency_ms.is_none());
        let all = log.read_all().unwrap();
        assert!(all.is_empty());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn malformed_line_fails_loud() {
        let path = tmp_path("malformed");
        let log = AvailabilityLog::new(path.clone());
        log.append(&ev(1.0, EmbedProviderId::Nvidia, AvailabilityOutcome::Success, None)).unwrap();
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(b"not json\n").unwrap();
        }
        let err = log.read_all().unwrap_err();
        match err {
            LogError::MalformedLine { line, .. } => assert_eq!(line, 2),
            other => panic!("expected MalformedLine, got {other:?}"),
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn execute_append_and_read() {
        let path = tmp_path("exec");
        let o = AvailabilityRecord;
        let append_req = serde_json::json!({
            "op": "append",
            "path": path.to_string_lossy(),
            "event": {
                "ts": 1.0,
                "provider": "Nvidia",
                "model": "m",
                "outcome": "Success",
                "latency_ms": 5,
                "detail": "ok"
            }
        });
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(append_req.to_string()),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "AvailabilityRecord");

        let read_req = serde_json::json!({
            "op": "read_all",
            "path": path.to_string_lossy()
        });
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(read_req.to_string()),
        );
        let out = o.execute(&[input]).unwrap();
        let arr = out[0].data.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        let _ = fs::remove_file(&path);
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_log_errors() -> Vec<LogError> {
        vec![
            LogError::Io("io boom".to_string()),
            LogError::MalformedLine { line: 3, detail: "boom".to_string() },
        ]
    }

    #[test]
    fn log_error_suggestion_present() {
        for e in all_log_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn log_error_display_has_fix() {
        for e in all_log_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
