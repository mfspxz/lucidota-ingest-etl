//! Health tracking: the krx-health auto-disable DESIGN, adopted for ETL
//! (WO-128, Phase B).
//!
//! Verified against `~/workspace/krampus-express/krx-health/src/lib.rs`
//! 2026-11-18: `HealthMonitor` (register / ingest_receipts / disabled /
//! summary) is scraper-typed (`ScraperHealth`, fetch receipts) and
//! cannot be used directly for ETL components. What is adopted is the
//! DESIGN:
//!
//! * per-component consecutive-failure counting;
//! * auto-disable at `MAX_CONSECUTIVE_FAILURES = 5` (the krx-health
//!   constant — NOT the phase-11 u9 stub's threshold of 3);
//! * a disabled component stays disabled even if it recovers —
//!   re-enable is an explicit OPERATOR action (`re_enable`, with the
//!   operator recorded), never automatic;
//! * `disabled()` + `summary()` reporting (enabled/disabled counts).
//!
//! The stage's health components are its own dependencies: the working
//! DB, the FTS index, the vector store, and (in etl-embed's receipt,
//! not here) the NVIDIA provider. The tracker is in-run state: a fresh
//! run starts with all components enabled, and the run receipt carries
//! the closing summary. Cross-run persistence of disable state is a
//! future gate concern, not invented here.

use serde::{Deserialize, Serialize};

/// Consecutive failures before auto-disable — the krx-health constant
/// (`MAX_CONSECUTIVE_FAILURES`), adopted verbatim.
pub const MAX_CONSECUTIVE_FAILURES: u32 = 5;

/// One component's health state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentHealth {
    pub component: String,
    pub consecutive_failures: u32,
    pub disabled: bool,
    pub disabled_reason: Option<String>,
    /// Who re-enabled it last (operator action, never automatic).
    pub re_enabled_by: Option<String>,
}

/// The ETL health tracker: krx-health's design over ETL components.
#[derive(Debug, Clone, Default)]
pub struct HealthTracker {
    components: Vec<ComponentHealth>,
}

impl HealthTracker {
    pub fn new() -> Self {
        HealthTracker { components: vec![] }
    }

    /// Register a component (idempotent — re-registering a known
    /// component is a no-op, never a reset).
    pub fn register(&mut self, component: &str) {
        if !self.components.iter().any(|c| c.component == component) {
            self.components.push(ComponentHealth {
                component: component.to_string(),
                consecutive_failures: 0,
                disabled: false,
                disabled_reason: None,
                re_enabled_by: None,
            });
        }
    }

    fn get_mut(&mut self, component: &str) -> &mut ComponentHealth {
        // Total by construction (C9): position() finds a registered
        // component; otherwise register() pushes exactly one entry at
        // the end, so len()-1 is its index. No unwrap anywhere.
        match self.components.iter().position(|c| c.component == component) {
            Some(idx) => &mut self.components[idx],
            None => {
                self.register(component);
                let idx = self.components.len() - 1;
                &mut self.components[idx]
            }
        }
    }

    /// Record a success: resets the consecutive-failure count. A
    /// DISABLED component stays disabled (krx-health:
    /// "RECOVERED-BUT-DISABLED ... operator must re-enable").
    pub fn record_success(&mut self, component: &str) {
        let c = self.get_mut(component);
        c.consecutive_failures = 0;
    }

    /// Record a failure. At 5 consecutive failures the component
    /// auto-disables with the recorded reason. Returns true iff this
    /// failure disabled the component.
    pub fn record_failure(&mut self, component: &str, reason: &str) -> bool {
        let c = self.get_mut(component);
        c.consecutive_failures += 1;
        if !c.disabled && c.consecutive_failures >= MAX_CONSECUTIVE_FAILURES {
            c.disabled = true;
            c.disabled_reason = Some(format!(
                "auto-disabled after {} consecutive failures; last: {reason}",
                c.consecutive_failures
            ));
            return true;
        }
        false
    }

    /// Re-enable a disabled component. OPERATOR action only: the caller
    /// supplies the operator identity, which is recorded. Re-enabling
    /// an enabled component is a no-op returning false.
    pub fn re_enable(&mut self, component: &str, operator: &str) -> bool {
        let c = self.get_mut(component);
        if !c.disabled {
            return false;
        }
        c.disabled = false;
        c.consecutive_failures = 0;
        c.disabled_reason = Some(format!("manually re-enabled by {operator}"));
        c.re_enabled_by = Some(operator.to_string());
        true
    }

    pub fn is_disabled(&self, component: &str) -> bool {
        self.components
            .iter()
            .find(|c| c.component == component)
            .map(|c| c.disabled)
            .unwrap_or(false)
    }

    /// The disabled components (krx-health `disabled()`).
    pub fn disabled(&self) -> Vec<&ComponentHealth> {
        self.components.iter().filter(|c| c.disabled).collect()
    }

    /// The closing summary for the run receipt (krx-health `summary()`
    /// shape: enabled/disabled counts + per-component state).
    pub fn summary(&self) -> serde_json::Value {
        let total = self.components.len();
        let disabled = self.components.iter().filter(|c| c.disabled).count();
        serde_json::json!({
            "components": total,
            "enabled": total - disabled,
            "disabled": disabled,
            "detail": self.components,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_is_five_like_krx_health() {
        assert_eq!(MAX_CONSECUTIVE_FAILURES, 5);
        let mut t = HealthTracker::new();
        t.register("db");
        for _ in 0..4 {
            assert!(!t.record_failure("db", "boom"));
        }
        assert!(!t.is_disabled("db"), "4 failures must not disable");
        assert!(t.record_failure("db", "boom"));
        assert!(t.is_disabled("db"), "5th failure disables");
    }

    #[test]
    fn recording_on_a_never_registered_component_auto_registers() {
        // C9: get_mut used find().unwrap() after auto-registering; a
        // component that was never registered must still record
        // without panicking, and land in the tracker.
        let mut t = HealthTracker::new();
        assert!(!t.record_failure("fresh", "boom"));
        t.record_success("fresh");
        assert_eq!(t.components.len(), 1);
        assert_eq!(t.components[0].component, "fresh");
        assert_eq!(t.components[0].consecutive_failures, 0);
    }

    #[test]
    fn success_resets_the_count() {
        let mut t = HealthTracker::new();
        t.register("db");
        for _ in 0..4 {
            t.record_failure("db", "boom");
        }
        t.record_success("db");
        assert!(!t.record_failure("db", "boom"));
        assert!(!t.is_disabled("db"));
    }

    #[test]
    fn disabled_stays_disabled_on_recovery() {
        let mut t = HealthTracker::new();
        t.register("db");
        for _ in 0..5 {
            t.record_failure("db", "boom");
        }
        assert!(t.is_disabled("db"));
        t.record_success("db");
        assert!(t.is_disabled("db"), "recovery does NOT re-enable");
    }

    #[test]
    fn re_enable_flow() {
        let mut t = HealthTracker::new();
        t.register("db");
        assert!(!t.re_enable("db", "op"), "enabled component: no-op false");
        for _ in 0..5 {
            t.record_failure("db", "boom");
        }
        assert!(t.re_enable("db", "zack"), "disabled component: re-enable true");
        assert!(!t.is_disabled("db"));
        let detail = t.summary()["detail"][0].clone();
        assert_eq!(detail["re_enabled_by"], "zack");
        assert!(detail["disabled_reason"]
            .as_str()
            .unwrap()
            .contains("manually re-enabled by zack"));
    }

    #[test]
    fn summary_counts() {
        let mut t = HealthTracker::new();
        t.register("db");
        t.register("fts");
        for _ in 0..5 {
            t.record_failure("db", "boom");
        }
        let s = t.summary();
        assert_eq!(s["components"], 2);
        assert_eq!(s["enabled"], 1);
        assert_eq!(s["disabled"], 1);
        assert_eq!(t.disabled().len(), 1);
        assert_eq!(t.disabled()[0].component, "db");
    }

    #[test]
    fn register_is_idempotent() {
        let mut t = HealthTracker::new();
        t.register("db");
        t.record_failure("db", "boom");
        t.register("db");
        assert_eq!(t.summary()["components"], 1);
        assert_eq!(t.summary()["detail"][0]["consecutive_failures"], 1);
    }
}
