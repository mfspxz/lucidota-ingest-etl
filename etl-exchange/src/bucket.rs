//! WO-FB2-U1 NVIDIA token-bucket crate (Rust port of compute/nvidia_rpm.py).
//!
//! This is the CANONICAL TokenBucket for the whole etl-exchange crate (see
//! INTEGRATION-LOG.md §3): the plan, the per-provider constructors, and the
//! 429 hook all run on this type. The other units' local bucket variants
//! were dropped at integration.
//!
//! The JSONL op-protocol binary lives in `src/bin/etl-rpm-rs.rs`.
//!
//! NVIDIA ceiling: 39 RPM. This is a HARD MAXIMUM, not a target.
//! Provenance: POLICY (per allocate.py QuotaCoordinator limit_provenance "policy").
//! It is a POLICY ceiling, not a measured one.
//!
//! Rounding rule: we mirror Python's `round(x, 2)` using Rust's `round()`
//! (round-half-away-from-zero). Python uses round-half-to-even. Any case where
//! the two differ is recorded as a KNOWN divergence by the differential
//! harness with exact values; it is never silently ignored.

use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

/// NVIDIA policy ceiling: 39 RPM. HARD MAXIMUM, not a target.
/// Provenance: policy (allocate.py QuotaCoordinator limit_provenance "policy").
pub const NVIDIA_RPM_CEILING: u32 = 39;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BucketError {
    pub message: String,
}

impl std::fmt::Display for BucketError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)?;
        if let Some(s) = self.suggestion() {
            write!(f, " Fix: {s}")?;
        }
        Ok(())
    }
}

impl std::error::Error for BucketError {}

impl BucketError {
    /// Concrete next action for the user (B3). The message is an
    /// opaque io/json detail, so one suggestion covers all instances;
    /// it is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some("check the bucket state file path exists and is writable, then re-run")
    }
}

impl From<std::io::Error> for BucketError {
    fn from(e: std::io::Error) -> Self {
        BucketError { message: e.to_string() }
    }
}

impl From<serde_json::Error> for BucketError {
    fn from(e: serde_json::Error) -> Self {
        BucketError { message: e.to_string() }
    }
}

/// Persisted on-disk state. Mirrors Python's JSON state dict.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BucketState {
    pub tokens: f64,
    pub last_refill: f64,
    pub rpm_limit: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_set_at: Option<f64>,
}

/// Public view of bucket state, mirroring Python's state view dict.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateView {
    pub rpm_limit: u32,
    pub tokens_available: f64,
    pub retry_after_s: f64,
    pub observed_at: f64,
}

/// Token bucket with disk-persisted state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenBucket {
    pub state_path: PathBuf,
    pub default_rpm: u32,
}

/// Round to 2 decimals, mirroring Python `round(x, 2)`.
/// NOTE: Rust `round()` is round-half-away-from-zero; Python is round-half-to-even.
/// Divergences are recorded by the differential harness as KNOWN.
fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

impl TokenBucket {
    pub fn new(state_path: PathBuf, default_rpm: u32) -> Self {
        TokenBucket { state_path, default_rpm }
    }

    fn lock_path(&self) -> PathBuf {
        let mut p = self.state_path.clone();
        let name = p
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "state".to_string());
        p.set_file_name(format!("{}.lock", name));
        p
    }

    fn load(&self, now: f64) -> BucketState {
        // Mirror Python _load's except-Exception: any failure -> defaults.
        let rpm = self.default_rpm.max(1);
        match fs::read_to_string(&self.state_path) {
            Ok(s) => match serde_json::from_str::<BucketState>(&s) {
                Ok(mut st) => {
                    if st.rpm_limit == 0 {
                        st.rpm_limit = rpm;
                    }
                    st
                }
                Err(_) => BucketState {
                    tokens: rpm as f64,
                    last_refill: now,
                    rpm_limit: rpm,
                    limit_reason: None,
                    limit_set_at: None,
                },
            },
            Err(_) => BucketState {
                tokens: rpm as f64,
                last_refill: now,
                rpm_limit: rpm,
                limit_reason: None,
                limit_set_at: None,
            },
        }
    }

    fn save(&self, st: &BucketState) -> Result<(), BucketError> {
        let json = serde_json::to_string(st)?;
        let tmp = {
            let mut p = self.state_path.clone();
            let name = p
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "state".to_string());
            p.set_file_name(format!("{}.tmp", name));
            p
        };
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(json.as_bytes())?;
            f.sync_all().ok();
        }
        fs::rename(&tmp, &self.state_path)?;
        Ok(())
    }

    fn refill(st: &mut BucketState, now: f64) {
        let elapsed_min = ((now - st.last_refill) / 60.0).max(0.0);
        let rpm = st.rpm_limit as f64;
        st.tokens = (st.tokens + elapsed_min * rpm).min(rpm);
        // ALWAYS set last_refill to now, even when no time passed (mirror Python).
        st.last_refill = now;
    }

    fn view(st: &BucketState, now: f64) -> StateView {
        let rpm = st.rpm_limit as f64;
        let wait_s = if st.tokens >= 1.0 {
            0.0
        } else {
            (1.0 - st.tokens) / (rpm / 60.0)
        };
        StateView {
            rpm_limit: st.rpm_limit,
            tokens_available: round2(st.tokens),
            retry_after_s: round2(wait_s),
            observed_at: now,
        }
    }

    /// Acquire `n` tokens at time `now`. Returns (granted, view).
    pub fn acquire(&self, n: f64, now: f64) -> Result<(bool, StateView), BucketError> {
        let lock_path = self.lock_path();
        let lock_file = fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&lock_path)?;
        // fs2-style exclusive lock via flock on unix; on other platforms we
        // fall back to a best-effort no-op (single-process tests only).
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn flock(fd: i32, operation: i32) -> i32;
            }
            const LOCK_EX: i32 = 2;
            const LOCK_UN: i32 = 8;
            unsafe {
                flock(lock_file.as_raw_fd(), LOCK_EX);
            }
            let result = self.acquire_locked(n, now);
            unsafe {
                flock(lock_file.as_raw_fd(), LOCK_UN);
            }
            result
        }
        #[cfg(not(unix))]
        {
            let _ = &lock_file;
            self.acquire_locked(n, now)
        }
    }

    fn acquire_locked(&self, n: f64, now: f64) -> Result<(bool, StateView), BucketError> {
        let mut st = self.load(now);
        Self::refill(&mut st, now);
        let granted = st.tokens >= n;
        if granted {
            st.tokens -= n;
        }
        self.save(&st)?;
        let view = Self::view(&st, now);
        Ok((granted, view))
    }

    pub fn peek(&self, now: f64) -> StateView {
        let mut st = self.load(now);
        Self::refill(&mut st, now);
        Self::view(&st, now)
    }

    pub fn set_limit(&self, rpm: u32, reason: &str, now: f64) -> Result<StateView, BucketError> {
        let mut st = self.load(now);
        Self::refill(&mut st, now);
        let new_rpm = rpm.max(1);
        st.rpm_limit = new_rpm;
        st.tokens = st.tokens.min(new_rpm as f64);
        st.limit_reason = Some(reason.to_string());
        st.limit_set_at = Some(now);
        self.save(&st)?;
        Ok(Self::view(&st, now))
    }

    pub fn reset_for_tests(&self) {
        let _ = fs::remove_file(&self.state_path);
        let _ = fs::remove_file(self.lock_path());
    }
}

/// Organelle wrapper: reads a JSON op from Text input, executes it against a
/// token bucket, and emits the JSON result as Text.
///
/// Input JSON shape: `{"op": "acquire"|"peek"|"set_limit"|"reset"|"corrupt",
///                     "state": "<path>", "rpm": <u32>, "n": <f64>,
///                     "now": <f64>, "reason": "<str>"}`
/// Output JSON: the StateView (or `{"granted": bool, ...view}` for acquire).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NvidiaTokenBucket;

impl Organelle for NvidiaTokenBucket {
    fn name(&self) -> &str {
        "nvidia-token-bucket"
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
        vec![TypeRef::new(Layer::Global, "NvidiaTokenBucket")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let raw = inputs
            .get(0)
            .ok_or_else(|| OrganelleError::MembraneRejected("missing input".into()))?
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        let op: serde_json::Value = serde_json::from_str(raw)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad json: {}", e)))?;

        let op_name = op
            .get("op")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing op".into()))?;
        let state_path = op
            .get("state")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing state".into()))?;
        let rpm = op
            .get("rpm")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(NVIDIA_RPM_CEILING);
        let now = op.get("now").and_then(|v| v.as_f64()).unwrap_or(0.0);

        let bucket = TokenBucket::new(PathBuf::from(state_path), rpm);

        let result: serde_json::Value = match op_name {
            "acquire" => {
                let n = op.get("n").and_then(|v| v.as_f64()).unwrap_or(1.0);
                let (granted, view) = bucket
                    .acquire(n, now)
                    .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;
                serde_json::json!({
                    "granted": granted,
                    "rpm_limit": view.rpm_limit,
                    "tokens_available": view.tokens_available,
                    "retry_after_s": view.retry_after_s,
                    "observed_at": view.observed_at,
                })
            }
            "peek" => {
                let view = bucket.peek(now);
                serde_json::json!({
                    "rpm_limit": view.rpm_limit,
                    "tokens_available": view.tokens_available,
                    "retry_after_s": view.retry_after_s,
                    "observed_at": view.observed_at,
                })
            }
            "set_limit" => {
                let reason = op.get("reason").and_then(|v| v.as_str()).unwrap_or("");
                let view = bucket
                    .set_limit(rpm, reason, now)
                    .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;
                serde_json::json!({
                    "rpm_limit": view.rpm_limit,
                    "tokens_available": view.tokens_available,
                    "retry_after_s": view.retry_after_s,
                    "observed_at": view.observed_at,
                })
            }
            "reset" => {
                bucket.reset_for_tests();
                serde_json::json!({"ok": true})
            }
            "corrupt" => {
                let _ = fs::write(Path::new(state_path), b"not-json{{{");
                serde_json::json!({"ok": true})
            }
            other => {
                return Err(OrganelleError::ExecutionFailed(format!(
                    "unknown op: {}",
                    other
                )))
            }
        };

        // `result` is a concrete json! Value, so serialization cannot
        // fail in practice — but a violated invariant is a typed
        // error (C9), never a panic.
        let result_json = serde_json::to_string(&result).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("serialize bucket result: {e}"))
        })?;
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "NvidiaTokenBucket"),
            serde_json::json!(result_json),
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    fn tmp_path(name: &str) -> PathBuf {
        let mut p = env::temp_dir();
        p.push(format!("etl-rpm-test-{}-{}.json", name, std::process::id()));
        let _ = fs::remove_file(&p);
        p
    }

    #[test]
    fn membrane_smoke() {
        let o = NvidiaTokenBucket;
        assert_eq!(o.name(), "nvidia-token-bucket");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn acquire_boundary_at_39() {
        let path = tmp_path("boundary");
        let b = TokenBucket::new(path.clone(), NVIDIA_RPM_CEILING);
        b.reset_for_tests();
        // Fresh bucket: 39 tokens.
        let (ok, view) = b.acquire(39.0, 1000.0).unwrap();
        assert!(ok);
        assert_eq!(view.rpm_limit, 39);
        assert_eq!(view.tokens_available, 0.0);
        // Next acquire should fail.
        let (ok2, view2) = b.acquire(1.0, 1000.0).unwrap();
        assert!(!ok2);
        assert!(view2.retry_after_s > 0.0);
        b.reset_for_tests();
    }

    #[test]
    fn refill_math() {
        let path = tmp_path("refill");
        let b = TokenBucket::new(path.clone(), 60);
        b.reset_for_tests();
        let (ok, _) = b.acquire(60.0, 0.0).unwrap();
        assert!(ok);
        // 30 seconds later: 30 tokens refilled (60 rpm * 0.5 min).
        let view = b.peek(30.0);
        assert_eq!(view.tokens_available, 30.0);
        // 60 seconds later: full.
        let view = b.peek(60.0);
        assert_eq!(view.tokens_available, 60.0);
        b.reset_for_tests();
    }

    #[test]
    fn set_limit_clamps_tokens() {
        let path = tmp_path("setlimit");
        let b = TokenBucket::new(path.clone(), 60);
        b.reset_for_tests();
        let view = b.set_limit(10, "policy", 0.0).unwrap();
        assert_eq!(view.rpm_limit, 10);
        assert_eq!(view.tokens_available, 10.0);
        b.reset_for_tests();
    }

    #[test]
    fn corrupt_state_fallback() {
        let path = tmp_path("corrupt");
        let b = TokenBucket::new(path.clone(), 39);
        b.reset_for_tests();
        fs::write(&path, b"garbage{{{").unwrap();
        let view = b.peek(100.0);
        assert_eq!(view.rpm_limit, 39);
        assert_eq!(view.tokens_available, 39.0);
        b.reset_for_tests();
    }

    #[test]
    fn rounding_two_decimals() {
        assert_eq!(round2(1.234), 1.23);
        assert_eq!(round2(1.235), 1.24);
        assert_eq!(round2(0.0), 0.0);
    }

    #[test]
    fn organelle_acquire_roundtrip() {
        let path = tmp_path("organelle");
        let b = TokenBucket::new(path.clone(), 39);
        b.reset_for_tests();
        let o = NvidiaTokenBucket;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(format!(
                "{{\"op\":\"acquire\",\"state\":\"{}\",\"rpm\":39,\"n\":1.0,\"now\":1000.0}}",
                path.display()
            )),
        );
        let out = o.execute(&[input]).unwrap();
        let s = out[0].data.as_str().unwrap();
        let v: serde_json::Value = serde_json::from_str(s).unwrap();
        assert_eq!(v["granted"], true);
        assert_eq!(v["rpm_limit"], 39);
        b.reset_for_tests();
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    #[test]
    fn bucket_error_suggestion_present() {
        let e = BucketError { message: "boom".to_string() };
        assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
    }

    #[test]
    fn bucket_error_display_has_fix() {
        let e = BucketError { message: "boom".to_string() };
        let shown = e.to_string();
        assert!(shown.contains("Fix: "), "{shown}");
        assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
    }
}
