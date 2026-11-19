//! Fail-closed gate for the LadybugDB source build (E6).
//!
//! The `lbug` crate's build.rs defaults to downloading a prebuilt
//! `liblbug.a` from GitHub releases — "latest" when `LBUG_VERSION` is
//! unset, i.e. unpinned, and a network fetch at build time. Both
//! break E6 gates (pinned version; no network fetch at build time
//! after the initial crates.io fetch), so the `ladybug` feature is
//! only buildable with `LBUG_BUILD_FROM_SOURCE=1` (or its alias
//! `LBUG_RUST_BUILD_FROM_SOURCE=1`), which makes lbug compile the C++
//! core from the sources bundled in the published crate.
//!
//! The variable is set repo-wide in `.cargo/config.toml` `[env]`,
//! which cargo applies to every build script it spawns — including
//! lbug's. This gate is the second layer: if the variable is somehow
//! missing (a build outside this worktree, a `--config` override),
//! the build aborts here with the fix instead of silently linking an
//! unpinned prebuilt archive. The third layer is the runtime
//! assertion in `tests/smoke_ladybug.rs`:
//! `lbug::get_library_source() == "source"`.

fn main() {
    println!("cargo:rerun-if-env-changed=LBUG_BUILD_FROM_SOURCE");
    println!("cargo:rerun-if-env-changed=LBUG_RUST_BUILD_FROM_SOURCE");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_LADYBUG");
    if std::env::var("CARGO_FEATURE_LADYBUG").is_ok()
        && std::env::var("LBUG_BUILD_FROM_SOURCE").is_err()
        && std::env::var("LBUG_RUST_BUILD_FROM_SOURCE").is_err()
    {
        panic!(
            "etl-graph: the `ladybug` feature requires LBUG_BUILD_FROM_SOURCE=1, \
             so the LadybugDB C++ core builds from the sources bundled in the \
             pinned lbug crate instead of downloading an unpinned prebuilt \
             liblbug.a from GitHub releases. Fix: build inside this worktree \
             (.cargo/config.toml sets it) or export LBUG_BUILD_FROM_SOURCE=1 \
             before building. Refusing to build without it is deliberate: a \
             silent prebuilt download would break the E6 pinned-version and \
             no-network-at-build-time gates."
        );
    }
}
