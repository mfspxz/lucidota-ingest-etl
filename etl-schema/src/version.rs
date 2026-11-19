//! The run version bound into every sealed receipt (CHIMNEY 10/10
//! D7): the code version that produced the receipt — full git commit
//! hash, 7-char short hash, branch, and workspace version.
//!
//! Capture is build-time: `build.rs` runs `git rev-parse` in the
//! source tree and emits `CHIMNEY_GIT_*` env vars; [`RunVersion::current`]
//! reads them with `option_env!`. When the vars are absent (a build
//! from a source tarball without `.git`, or a build where the script
//! could not run git) every git field falls back to the literal
//! `"unknown"` — pinned by [`UNKNOWN_VERSION`] and by test, never a
//! panic. `workspace_version` comes from `CARGO_PKG_VERSION`: every
//! workspace crate is `0.1.0` and there is no `[workspace.package]`
//! version, so the etl-schema crate version IS the workspace version.
//! (If the workspace ever adopts `[workspace.package]`, this becomes
//! `version.workspace = true` and the value flows from there.)
//!
//! The version lives in `etl-schema` because this crate already
//! defines the receipt contracts (`manifest`, `digest`) that pin the
//! `run_version` shape — the type and its contract live together,
//! and all four receipt crates (`ingest-etl`, `etl-pipeline`,
//! `etl-load-embeddings`, `etl-digest`) already depend on etl-schema
//! (etl-pipeline gains the edge in D7).
//!
//! Shape contract for D3/D5 lanes: every sealed receipt carries
//! `run_version: {commit, commit_short, branch, workspace_version}`,
//! always present on newly sealed receipts, `#[serde(default)]` on
//! read so pre-D7 receipts still deserialize (with `unknown` git
//! fields — and their seals correctly fail `verify()`, since they
//! were sealed without the version; same precedent as the C5
//! `contracts` field).

use serde::{Deserialize, Serialize};

/// The fallback for an unknowable git field: a tarball build, a
/// missing `git` binary, a detached HEAD (branch only), or a repo
/// with no commits. Literal, pinned by test — never empty, never a
/// panic, never a guessed value.
pub const UNKNOWN_VERSION: &str = "unknown";

/// The code version that produced a receipt. Serialized as a nested
/// object under `run_version` in every sealed receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunVersion {
    /// Full commit hash (40 hex), or `"unknown"`.
    pub commit: String,
    /// 7-char short hash, or `"unknown"`.
    pub commit_short: String,
    /// Branch name, or `"unknown"` (detached HEAD / no git).
    pub branch: String,
    /// Workspace version (`CARGO_PKG_VERSION`, `0.1.0` today).
    pub workspace_version: String,
}

impl Default for RunVersion {
    fn default() -> Self {
        Self::unknown()
    }
}

impl RunVersion {
    /// All git fields `unknown`; the workspace version is still known
    /// (it comes from the crate metadata, not git).
    pub fn unknown() -> Self {
        RunVersion {
            commit: UNKNOWN_VERSION.to_string(),
            commit_short: UNKNOWN_VERSION.to_string(),
            branch: UNKNOWN_VERSION.to_string(),
            workspace_version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }

    /// The version of the running code, captured at build time by
    /// `build.rs` (`option_env!` — absent vars fall back to
    /// `unknown`, never a panic).
    pub fn current() -> Self {
        Self::from_parts(
            option_env!("CHIMNEY_GIT_COMMIT"),
            option_env!("CHIMNEY_GIT_COMMIT_SHORT"),
            option_env!("CHIMNEY_GIT_BRANCH"),
            env!("CARGO_PKG_VERSION"),
        )
    }

    /// Build from parts, applying the `unknown` fallback to every
    /// missing or empty field. A missing short hash is derived from
    /// the full hash (first 7 chars) when the full hash is known —
    /// the short form is a presentation of the commit, not a second
    /// source of truth.
    pub fn from_parts(
        commit: Option<&str>,
        commit_short: Option<&str>,
        branch: Option<&str>,
        workspace_version: &str,
    ) -> Self {
        let commit = non_empty_or_unknown(commit);
        let commit_short = match non_empty(commit_short) {
            Some(s) => s.to_string(),
            None => {
                if commit != UNKNOWN_VERSION && commit.len() >= 7 {
                    commit.chars().take(7).collect()
                } else {
                    UNKNOWN_VERSION.to_string()
                }
            }
        };
        let branch = non_empty_or_unknown(branch);
        let workspace_version = if workspace_version.is_empty() {
            UNKNOWN_VERSION.to_string()
        } else {
            workspace_version.to_string()
        };
        RunVersion {
            commit,
            commit_short,
            branch,
            workspace_version,
        }
    }

    /// True when the commit is known (a real git build, not a
    /// tarball). The branch may still be `unknown` (detached HEAD).
    pub fn is_known(&self) -> bool {
        self.commit != UNKNOWN_VERSION
    }

    /// One-line label for human-readable output (`digest.txt`):
    /// `abc1234 (branch)`, or `unknown` when the commit is unknown.
    pub fn short_label(&self) -> String {
        if self.is_known() {
            format!("{} ({})", self.commit_short, self.branch)
        } else {
            UNKNOWN_VERSION.to_string()
        }
    }
}

/// `Some(s)` when `s` is present and non-empty, else `None`.
fn non_empty(s: Option<&str>) -> Option<&str> {
    match s {
        Some(v) if !v.is_empty() => Some(v),
        _ => None,
    }
}

fn non_empty_or_unknown(s: Option<&str>) -> String {
    non_empty(s).unwrap_or(UNKNOWN_VERSION).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_is_the_literal_unknown() {
        // The tarball path, pinned: every missing part yields the
        // literal "unknown" — never empty, never a panic.
        let v = RunVersion::from_parts(None, None, None, "0.1.0");
        assert_eq!(v.commit, "unknown");
        assert_eq!(v.commit_short, "unknown");
        assert_eq!(v.branch, "unknown");
        assert_eq!(v.workspace_version, "0.1.0");
        assert!(!v.is_known());
        assert_eq!(v.short_label(), "unknown");
        assert_eq!(v, RunVersion::unknown());
        assert_eq!(v, RunVersion::default());
    }

    #[test]
    fn empty_strings_fall_back_to_unknown() {
        let v = RunVersion::from_parts(Some(""), Some(""), Some(""), "");
        assert_eq!(v.commit, "unknown");
        assert_eq!(v.commit_short, "unknown");
        assert_eq!(v.branch, "unknown");
        assert_eq!(v.workspace_version, "unknown");
    }

    #[test]
    fn short_hash_derives_from_full_when_missing() {
        let v = RunVersion::from_parts(
            Some("15a9b6dd360a6644b37bdf9292b3d585e94eff9a"),
            None,
            Some("chimney-10x-d7"),
            "0.1.0",
        );
        assert_eq!(v.commit_short, "15a9b6d");
        assert!(v.is_known());
        assert_eq!(v.short_label(), "15a9b6d (chimney-10x-d7)");
    }

    #[test]
    fn explicit_short_hash_is_kept() {
        let v = RunVersion::from_parts(
            Some("15a9b6dd360a6644b37bdf9292b3d585e94eff9a"),
            Some("15a9b6d"),
            Some("chimney-10x-d7"),
            "0.1.0",
        );
        assert_eq!(v.commit_short, "15a9b6d");
    }

    #[test]
    fn current_is_never_empty_and_matches_the_crate_version() {
        let v = RunVersion::current();
        assert!(!v.commit.is_empty());
        assert!(!v.commit_short.is_empty());
        assert!(!v.branch.is_empty());
        assert_eq!(v.workspace_version, env!("CARGO_PKG_VERSION"));
        // When git is present (this worktree), the commit is known
        // and the short form is its 7-char prefix. A tarball build
        // reports unknown here instead — that path is pinned by
        // fallback_is_the_literal_unknown, so this branch stays
        // conditional rather than failing tarball CI.
        if v.is_known() {
            assert_eq!(&v.commit[..7], v.commit_short);
            assert_eq!(v.commit.len(), 40);
            assert!(v.commit.chars().all(|c| c.is_ascii_hexdigit()));
        }
    }

    #[test]
    fn serde_round_trip() {
        let v = RunVersion::from_parts(
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            Some("aaaaaaa"),
            Some("main"),
            "0.1.0",
        );
        let json = serde_json::to_value(&v).expect("serializes");
        assert_eq!(json["commit"], "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
        assert_eq!(json["commit_short"], "aaaaaaa");
        assert_eq!(json["branch"], "main");
        assert_eq!(json["workspace_version"], "0.1.0");
        let back: RunVersion = serde_json::from_value(json).expect("deserializes");
        assert_eq!(back, v);
    }
}
