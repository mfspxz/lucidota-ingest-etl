//! Adapter: one crate wrapping any organelle-core unit as an
//! organelle-host organelle (integration programme §2).
//!
//! The unit's `execute()` is pure over TypedValue JSON; the adapter
//! supplies the manifest, checks the caller's authority against it,
//! translates op calls to `execute()`, and translates outputs back to
//! JSON. Host services (DB, filesystem, signing key, provider client)
//! are NOT passed through: adapted units stay pure. Units needing a
//! handle are rebuilt natively on organelle-host (programme Phase C).
//!
//! The adapter also fixes the P3 u2 ReadOnly lie at the adapter layer:
//! `from_unit` takes the mutation class explicitly, so a unit that
//! writes (RawLanding creates files) is adapted as Write even though
//! the unit itself declares ReadOnly.

use organelle_core::{Organelle as CoreOrganelle, TypedValue};
use organelle_host::{CallContext, HostRef, Organelle as HostOrganelle, OrganelleError};
use organelle_manifest::{
    Authority, Contract, MutationClass as ManifestMutation, OrganelleManifest, ReceiptPolicy,
    Transport, Valence, MANIFEST_SCHEMA_VERSION, RECEIPT_ALGORITHM,
};
use serde_json::Value;

pub mod host;

// The ETL host configuration (folded in from the `etl-host` crate,
// chimney-10x lane A3): the configured `organelle_host::Host` the
// pipeline stages share. Re-exported at the root so the stage crates
// keep one-token call sites (`organelle_core_adapter::build_host`).
pub use host::{
    build_host, flow_context, read_context, register_etl_organelles, CAP_CAS_WRITE, CAP_ETL_WRITE,
    CAP_KE_WRITE, EGRESS_HOSTS,
};

/// The only op an adapted unit exposes. organelle-core units have one
/// entry point (`execute`); the adapter does not invent more.
pub const OP_EXECUTE: &str = "execute";

/// Wraps one organelle-core unit for the organelle-host protocol.
pub struct CoreAdapter {
    inner: Box<dyn CoreOrganelle>,
    manifest: OrganelleManifest,
}

fn map_mutation(m: organelle_core::MutationClass) -> ManifestMutation {
    match m {
        organelle_core::MutationClass::ReadOnly => ManifestMutation::ReadOnly,
        organelle_core::MutationClass::Write => ManifestMutation::Write,
        organelle_core::MutationClass::ExternalEffect => ManifestMutation::ExternalEffect,
    }
}

/// Manifest names must be lowercase alphanumeric + hyphen, <= 64 chars.
fn sanitize_name(name: &str) -> String {
    let mut out: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' {
                c
            } else if c.is_ascii_uppercase() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    out.truncate(64);
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        out.push_str("unit");
    }
    out
}

/// Validate outputs with fan-out semantics.
///
/// organelle-core's default `validate_outputs` requires
/// `outputs.len() == declared.len()`, which rejects legitimate
/// fan-out: a unit with ONE declared output type (e.g. ChunkingSpec:
/// ParsedDoc -> N Chunk; EntityNormalization: Extraction -> N Entity;
/// EntitySplit: Entity -> N Entity) emits 0..N values of that type.
/// The adapter's own output translation (step 5 below) already
/// anticipates this (null / bare / array) — the validation step
/// contradicted it, so every multi-output fan-out failed with
/// "expected 1 outputs, got N" (found 2026-11-18 by etl-parse /
/// etl-extract; the fix is here, at the adapter layer, not in the
/// units and not by bypassing the adapter).
///
/// Rules:
/// * outputs.len() == declared.len(): the core positional check
///   (type of each output against its declared slot).
/// * exactly 1 declared output: fan-out — every output must match
///   that one type, including zero outputs (a legitimate empty
///   fan-out, e.g. an extraction with no mentions).
/// * otherwise: error (multi-output units keep exact arity).
fn validate_fanout_outputs(
    inner: &dyn CoreOrganelle,
    outputs: &[TypedValue],
) -> Result<(), organelle_core::OrganelleError> {
    let expected = inner.outputs();
    if outputs.len() == expected.len() {
        return inner.validate_outputs(outputs);
    }
    if expected.len() == 1 {
        for val in outputs {
            if val.type_ref != expected[0] {
                return Err(organelle_core::OrganelleError::TypeMismatch {
                    expected: expected[0].to_string(),
                    got: val.type_ref.to_string(),
                });
            }
        }
        return Ok(());
    }
    Err(organelle_core::OrganelleError::OutputInvalid(format!(
        "expected {} outputs, got {}",
        expected.len(),
        outputs.len()
    )))
}

impl CoreAdapter {
    /// Wrap `inner` with an explicitly built manifest. Use this when
    /// the manifest needs contracts or capabilities beyond the default
    /// single-`execute` contract.
    pub fn new(inner: Box<dyn CoreOrganelle>, manifest: OrganelleManifest) -> Self {
        CoreAdapter { inner, manifest }
    }

    /// Build the standard adapter manifest from the inner unit:
    /// one `execute` contract, authority from `mutation_class`
    /// (explicit so the adapter layer can correct a unit's lie),
    /// Native transport only, sha256 hash-chained receipts.
    ///
    /// `codon` must be 2 lowercase alphanumeric chars (manifest rule).
    /// `required_capability`: Some(cap) gates every call on the caller
    /// holding `cap`; None leaves the unit open (only valid for
    /// ReadOnly units — the manifest validator refuses a non-ReadOnly
    /// unit with no capability gate).
    pub fn from_unit(
        inner: Box<dyn CoreOrganelle>,
        codon: &str,
        mutation_class: organelle_core::MutationClass,
        required_capability: Option<String>,
    ) -> Self {
        let mc = map_mutation(mutation_class);
        let name = sanitize_name(inner.name());
        let inputs: Vec<String> = inner
            .inputs()
            .iter()
            .map(|t| t.to_string())
            .collect();
        let outputs: Vec<String> = inner
            .outputs()
            .iter()
            .map(|t| t.to_string())
            .collect();
        let manifest = OrganelleManifest {
            schema_version: MANIFEST_SCHEMA_VERSION.to_string(),
            name: name.clone(),
            codon: codon.to_string(),
            version: "0.1.0".to_string(),
            description: format!(
                "organelle-core unit {name} adapted to organelle-host; inputs {inputs:?}, outputs {outputs:?}"
            ),
            contracts: vec![Contract {
                op: OP_EXECUTE.to_string(),
                description: "Run the wrapped unit's execute() once.".to_string(),
                // No single JSON type is honest here: the adapter
                // accepts a bare value (single-input units, e.g. a
                // Text string), an object (contract structs), or an
                // array (multi-input units). The manifest checker
                // accepts only a single type string, so the adapter
                // declares no type rather than a false one. (Found by
                // the Phase A proof: {"type": ["object","array"]}
                // failed validate_manifest_json with "unknown JSON
                // type" — the checker takes t.as_str(), and an array
                // is not a string.)
                input_schema: serde_json::json!({}),
                mutation_class: Some(mc),
                required_capability: required_capability.clone(),
            }],
            authority: Authority {
                mutation_class: mc,
                declared_valence: Valence::Candidate,
                required_capability,
                granted_capabilities: vec![],
            },
            transports: vec![Transport::Native],
            receipt_policy: ReceiptPolicy {
                content_addressed: true,
                algorithm: RECEIPT_ALGORITHM.to_string(),
                chain: true,
            },
        };
        CoreAdapter { inner, manifest }
    }

    /// The wrapped unit's name.
    pub fn inner_name(&self) -> &str {
        self.inner.name()
    }
}

impl HostOrganelle for CoreAdapter {
    fn manifest(&self) -> OrganelleManifest {
        self.manifest.clone()
    }

    fn handle(
        &self,
        ctx: &CallContext,
        _host: &dyn HostRef,
        op: &str,
        input: Value,
    ) -> Result<Value, OrganelleError> {
        // 1. Only `execute` exists.
        if op != OP_EXECUTE {
            return Err(OrganelleError::not_found(format!(
                "unknown op {op:?} for adapted unit {}",
                self.inner.name()
            )));
        }
        // 2. Authority: the contract's capability gate wins, else the
        // manifest-level gate. Fail closed on a missing capability.
        let (_mc, required) = self.manifest.authority_for(op);
        if let Some(cap) = required {
            if !ctx.has(cap) {
                return Err(OrganelleError::denied(format!(
                    "caller {} lacks capability {cap:?} for op {op:?}",
                    ctx.caller
                )));
            }
        }
        // 3. Translate input JSON -> TypedValue per declared inputs.
        // Single-input unit: the whole input Value is that input's
        // data. Multi-input unit: input must be a JSON array with one
        // element per declared input, in order.
        let declared = self.inner.inputs();
        let data: Vec<Value> = match declared.len() {
            0 => {
                if input != Value::Null {
                    return Err(OrganelleError::failed(format!(
                        "unit {} takes no inputs, got {input}",
                        self.inner.name()
                    )));
                }
                vec![]
            }
            1 => vec![input],
            n => match input {
                Value::Array(items) if items.len() == n => items,
                other => {
                    return Err(OrganelleError::failed(format!(
                        "unit {} takes {n} inputs as a JSON array, got {other}",
                        self.inner.name()
                    )))
                }
            },
        };
        let typed: Vec<TypedValue> = declared
            .iter()
            .zip(data)
            .map(|(t, d)| TypedValue::new(t.clone(), d))
            .collect();
        // 4. Membrane -> execute -> validate, preserving error detail
        // (run() would swallow it into a Negative valence + stderr).
        if let Err(e) = self.inner.membrane(&typed) {
            return Err(OrganelleError::failed(format!("membrane: {e}")));
        }
        let outputs = match self.inner.execute(&typed) {
            Ok(o) => o,
            Err(e) => return Err(OrganelleError::failed(format!("execute: {e}"))),
        };
        // Fan-out-aware validation: the core default rejects
        // multi-output fan-out (see validate_fanout_outputs).
        if let Err(e) = validate_fanout_outputs(&*self.inner, &outputs) {
            return Err(OrganelleError::failed(format!(
                "output validation: {e}"
            )));
        }
        // 5. Translate outputs back: single output -> bare data;
        // multiple -> JSON array; zero -> null.
        let data: Vec<Value> = outputs.into_iter().map(|v| v.data).collect();
        match data.len() {
            0 => Ok(Value::Null),
            // len == 1, so next() is Some — but a violated invariant is
            // a typed error (C9), never a panic.
            1 => Ok(data.into_iter().next().ok_or_else(|| {
                OrganelleError::failed("single-output unit returned no output")
            })?),
            _ => Ok(Value::Array(data)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_core::{Layer, MutationClass as CoreMutation, TypeRef};

    /// Minimal organelle-core unit for adapter tests: echoes its Text
    /// input uppercased.
    struct Echo;

    impl CoreOrganelle for Echo {
        fn name(&self) -> &str {
            "echo-test"
        }
        fn layer(&self) -> Layer {
            Layer::Global
        }
        fn mutation_class(&self) -> CoreMutation {
            CoreMutation::ReadOnly
        }
        fn inputs(&self) -> Vec<TypeRef> {
            vec![TypeRef::global("Text")]
        }
        fn outputs(&self) -> Vec<TypeRef> {
            vec![TypeRef::global("Text")]
        }
        fn execute(
            &self,
            inputs: &[TypedValue],
        ) -> Result<Vec<TypedValue>, organelle_core::OrganelleError> {
            let s = inputs[0]
                .data
                .as_str()
                .ok_or_else(|| {
                    organelle_core::OrganelleError::ExecutionFailed(
                        "expected a JSON string".into(),
                    )
                })?
                .to_uppercase();
            Ok(vec![TypedValue::new(
                TypeRef::global("Text"),
                Value::String(s),
            )])
        }
    }

    struct NullHost;
    impl HostRef for NullHost {
        fn call_organelle(
            &self,
            _caller_codon: &str,
            _caller_trace: &str,
            _codon: &str,
            _op: &str,
            _input: Value,
        ) -> Result<Value, OrganelleError> {
            Err(OrganelleError::not_found("null host calls nothing"))
        }
        fn approve_write_path(
            &self,
            _raw: &str,
        ) -> Result<std::path::PathBuf, OrganelleError> {
            Err(OrganelleError::denied("null host approves no writes"))
        }
        fn approve_egress(&self, _url: &str) -> Result<(), OrganelleError> {
            Err(OrganelleError::denied("null host approves no egress"))
        }
    }

    fn ctx_with(caps: Vec<String>) -> CallContext {
        CallContext::new("test-caller", caps)
    }

    #[test]
    fn adapter_runs_unit_and_translates() {
        let a = CoreAdapter::from_unit(
            Box::new(Echo),
            "ec",
            CoreMutation::ReadOnly,
            None,
        );
        let out = a
            .handle(&ctx_with(vec![]), &NullHost, "execute", Value::String("hello".into()))
            .unwrap();
        assert_eq!(out, Value::String("HELLO".into()));
    }

    #[test]
    fn adapter_rejects_unauthorized_call() {
        let a = CoreAdapter::from_unit(
            Box::new(Echo),
            "ec",
            CoreMutation::Write,
            Some("etl.write".to_string()),
        );
        let err = a
            .handle(&ctx_with(vec![]), &NullHost, "execute", Value::String("x".into()))
            .unwrap_err();
        assert_eq!(err.code, "denied");
        // With the capability, the same call succeeds.
        let out = a
            .handle(
                &ctx_with(vec!["etl.write".to_string()]),
                &NullHost,
                "execute",
                Value::String("x".into()),
            )
            .unwrap();
        assert_eq!(out, Value::String("X".into()));
    }

    #[test]
    fn adapter_rejects_unknown_op() {
        let a = CoreAdapter::from_unit(
            Box::new(Echo),
            "ec",
            CoreMutation::ReadOnly,
            None,
        );
        let err = a
            .handle(&ctx_with(vec![]), &NullHost, "delete", Value::Null)
            .unwrap_err();
        assert_eq!(err.code, "not_found");
    }

    #[test]
    fn adapter_manifest_carries_unit_shape() {
        let a = CoreAdapter::from_unit(
            Box::new(Echo),
            "ec",
            CoreMutation::ReadOnly,
            None,
        );
        let m = a.manifest();
        assert_eq!(m.name, "echo-test");
        assert_eq!(m.codon, "ec");
        assert_eq!(m.contracts.len(), 1);
        assert_eq!(m.contracts[0].op, "execute");
        assert_eq!(m.receipt_policy.algorithm, "sha256");
        assert!(m.receipt_policy.chain);
    }

    #[test]
    fn adapter_type_mismatch_is_a_failed_error() {
        let a = CoreAdapter::from_unit(
            Box::new(Echo),
            "ec",
            CoreMutation::ReadOnly,
            None,
        );
        // Echo expects a JSON string; a number fails inside execute.
        let err = a
            .handle(&ctx_with(vec![]), &NullHost, "execute", Value::Number(42.into()))
            .unwrap_err();
        assert_eq!(err.code, "failed");
    }

    #[test]
    fn sanitize_name_handles_weird_names() {
        assert_eq!(sanitize_name("RawLanding"), "rawlanding");
        assert_eq!(sanitize_name("a b_c!d"), "a-b-c-d");
        assert_eq!(sanitize_name(""), "unit");
    }

    /// A fan-out unit: one Text in, two Text out (upper + lower).
    struct FanOut;

    impl CoreOrganelle for FanOut {
        fn name(&self) -> &str {
            "fanout-test"
        }
        fn layer(&self) -> Layer {
            Layer::Global
        }
        fn mutation_class(&self) -> CoreMutation {
            CoreMutation::ReadOnly
        }
        fn inputs(&self) -> Vec<TypeRef> {
            vec![TypeRef::global("Text")]
        }
        fn outputs(&self) -> Vec<TypeRef> {
            vec![TypeRef::global("Text")]
        }
        fn execute(
            &self,
            inputs: &[TypedValue],
        ) -> Result<Vec<TypedValue>, organelle_core::OrganelleError> {
            let s = inputs[0].data.as_str().unwrap_or("");
            Ok(vec![
                TypedValue::new(TypeRef::global("Text"), Value::String(s.to_uppercase())),
                TypedValue::new(TypeRef::global("Text"), Value::String(s.to_lowercase())),
            ])
        }
    }

    /// A fan-out unit that emits a wrong-typed value.
    struct WrongTypedFanOut;

    impl CoreOrganelle for WrongTypedFanOut {
        fn name(&self) -> &str {
            "wrong-typed-fanout-test"
        }
        fn layer(&self) -> Layer {
            Layer::Global
        }
        fn mutation_class(&self) -> CoreMutation {
            CoreMutation::ReadOnly
        }
        fn inputs(&self) -> Vec<TypeRef> {
            vec![TypeRef::global("Text")]
        }
        fn outputs(&self) -> Vec<TypeRef> {
            vec![TypeRef::global("Text")]
        }
        fn execute(
            &self,
            _inputs: &[TypedValue],
        ) -> Result<Vec<TypedValue>, organelle_core::OrganelleError> {
            Ok(vec![
                TypedValue::new(TypeRef::global("Text"), Value::String("ok".into())),
                TypedValue::new(TypeRef::global("Chunk"), Value::String("wrong".into())),
            ])
        }
    }

    /// A fan-out unit that emits nothing.
    struct EmptyOut;

    impl CoreOrganelle for EmptyOut {
        fn name(&self) -> &str {
            "empty-out-test"
        }
        fn layer(&self) -> Layer {
            Layer::Global
        }
        fn mutation_class(&self) -> CoreMutation {
            CoreMutation::ReadOnly
        }
        fn inputs(&self) -> Vec<TypeRef> {
            vec![TypeRef::global("Text")]
        }
        fn outputs(&self) -> Vec<TypeRef> {
            vec![TypeRef::global("Text")]
        }
        fn execute(
            &self,
            _inputs: &[TypedValue],
        ) -> Result<Vec<TypedValue>, organelle_core::OrganelleError> {
            Ok(vec![])
        }
    }

    #[test]
    fn adapter_allows_fanout_outputs() {
        // Regression: the core default validator rejected fan-out
        // ("expected 1 outputs, got N"). A single-declared-output
        // unit may emit many values of that type.
        let a = CoreAdapter::from_unit(Box::new(FanOut), "fo", CoreMutation::ReadOnly, None);
        let out = a
            .handle(&ctx_with(vec![]), &NullHost, "execute", Value::String("MiX".into()))
            .unwrap();
        assert_eq!(
            out,
            Value::Array(vec![Value::String("MIX".into()), Value::String("mix".into())])
        );
    }

    #[test]
    fn adapter_rejects_wrong_typed_fanout_output() {
        // Fan-out does not waive type checking: a wrong-typed value
        // in the fan-out still fails.
        let a = CoreAdapter::from_unit(
            Box::new(WrongTypedFanOut),
            "wt",
            CoreMutation::ReadOnly,
            None,
        );
        let err = a
            .handle(&ctx_with(vec![]), &NullHost, "execute", Value::String("x".into()))
            .unwrap_err();
        assert_eq!(err.code, "failed");
    }

    #[test]
    fn adapter_allows_zero_outputs() {
        // An empty fan-out (e.g. no mentions to normalize) is
        // legitimate and translates to null.
        let a = CoreAdapter::from_unit(Box::new(EmptyOut), "eo", CoreMutation::ReadOnly, None);
        let out = a
            .handle(&ctx_with(vec![]), &NullHost, "execute", Value::String("x".into()))
            .unwrap();
        assert_eq!(out, Value::Null);
    }
}
