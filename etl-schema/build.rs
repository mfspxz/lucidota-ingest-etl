//! Build-time run-version capture (CHIMNEY 10/10 D7).
//!
//! Emits the git identity of the source tree as `cargo:rustc-env`
//! vars, read by `src/version.rs` via `option_env!`:
//!
//! * `CHIMNEY_GIT_COMMIT` — full commit hash (`git rev-parse HEAD`).
//! * `CHIMNEY_GIT_COMMIT_SHORT` — 7-char hash (`git rev-parse
//!   --short=7 HEAD`).
//! * `CHIMNEY_GIT_BRANCH` — branch (`git rev-parse --abbrev-ref
//!   HEAD`; `HEAD` on a detached checkout means "no branch").
//!
//! Every failure mode falls back to the literal `"unknown"` — never a
//! build failure, never a panic: a source tarball without `.git`, a
//! missing `git` binary, a detached HEAD (branch only), or a repo with
//! no commits all build fine and seal receipts with `unknown`.
//! `version.rs` pins that fallback with a test (`from_parts` with
//! `None` inputs yields `unknown`).
//!
//! Staleness: the vars are re-emitted when the git state moves —
//! `rerun-if-changed` on the git dir's `HEAD`, `packed-refs`, and the
//! current branch's ref file (resolved via `--absolute-git-dir`, so
//! linked worktrees resolve to their real git dir, not the `.git`
//! pointer file). A commit or a branch switch rebuilds etl-schema
//! and re-seals with the new identity; without these directives cargo
//! would reuse a stale build and receipts would name the wrong
//! commit.

use std::path::PathBuf;
use std::process::Command;

const UNKNOWN: &str = "unknown";

/// Run `git -C <dir> <args>`, returning trimmed stdout on success.
/// Any failure (no binary, not a repo, no commits) is `None` — the
/// caller falls back to `unknown`.
fn git(dir: &str, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let s = s.trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

fn main() {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string());

    let commit = git(&manifest_dir, &["rev-parse", "HEAD"]).unwrap_or_else(|| UNKNOWN.to_string());
    let short = git(&manifest_dir, &["rev-parse", "--short=7", "HEAD"])
        .unwrap_or_else(|| UNKNOWN.to_string());
    // `--abbrev-ref` prints `HEAD` on a detached checkout: no branch,
    // honestly `unknown` — the commit still identifies the code.
    let branch = match git(&manifest_dir, &["rev-parse", "--abbrev-ref", "HEAD"]) {
        Some(b) if b != "HEAD" => b,
        _ => UNKNOWN.to_string(),
    };

    println!("cargo:rustc-env=CHIMNEY_GIT_COMMIT={commit}");
    println!("cargo:rustc-env=CHIMNEY_GIT_COMMIT_SHORT={short}");
    println!("cargo:rustc-env=CHIMNEY_GIT_BRANCH={branch}");

    // Re-run when the git state moves, so a commit or branch switch
    // re-seals with the new identity (see the module docs).
    if let Some(git_dir) = git(&manifest_dir, &["rev-parse", "--absolute-git-dir"]) {
        let git_dir = PathBuf::from(git_dir);
        println!("cargo:rerun-if-changed={}", git_dir.join("HEAD").display());
        println!(
            "cargo:rerun-if-changed={}",
            git_dir.join("packed-refs").display()
        );
        if branch != UNKNOWN {
            println!(
                "cargo:rerun-if-changed={}",
                git_dir.join("refs").join("heads").join(&branch).display()
            );
        }
    }
}
