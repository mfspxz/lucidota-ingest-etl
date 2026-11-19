# Vendored LadybugDB extensions

**Zero extensions are vendored here, because zero are used.**

The E6 traversal proof (multi-hop neighbourhood + shortest path over
the entity/edge graph) needs no LadybugDB extension: plain Cypher
over node/rel tables covers it. The backend issues no `INSTALL`
statement — tripwired by a test (`no_install_statements` in
`src/ladybug.rs` unit tests and `tests/smoke_ladybug.rs`) — so no
extension is ever downloaded at runtime, and the engine never touches
`~/.lbdb/extension/`.

## Why this directory exists anyway

R5 §1 flags the extension story as the one network touch in an
otherwise offline engine: `INSTALL vector` / `INSTALL fts` downloads
the extension over the network on first use (then caches under
`~/.lbdb/extension/`), and the `vector` extension dynamically links
system OpenSSL 3. The E6 gate requires vendored extensions — "vendor
what you use". What E6 uses is nothing, so this directory holds the
procedure instead of binaries, and the first lane that needs an
extension vendors it here rather than letting a first run hit the
network.

## Vendoring procedure (for the lane that needs `vector` / `fts`)

1. Download the extension **once**, from the LadybugDB extension
   registry, for the pinned engine version (`lbug =0.22.3` — the
   extension ABI tracks the engine version; a `vector` built for
   another minor may not load). Record the exact version + sha256 in
   `vendor/MANIFEST.md`.
2. Place the shared object under `vendor/<name>-<version>/`
   (e.g. `vendor/vector-0.22.3/libvector.so`).
3. Load it from the local path, never from the registry name:
   `INSTALL vector FROM 'vendor/vector-0.22.3/libvector.so'`
   (LadybugDB accepts a filesystem path in `INSTALL ... FROM`).
   The path must be resolved against the crate at runtime, not
   hardcoded — the backend's temp-dir staging is the pattern to copy.
4. Extend the `no_install_statements` tripwire: it must allow exactly
   the vendored `INSTALL ... FROM '<local path>'` forms and still
   forbid bare `INSTALL <name>` (registry download).
5. `vector` links OpenSSL 3 dynamically: the build already requires
   OpenSSL 3 headers (see `.cargo/config.toml`), and the runtime
   needs `libssl.so.3` / `libcrypto.so.3` present. Record the
   requirement in the crate docs when the extension lands.
6. Re-run the smoke test with the network stubs from `EVAL.md`
   (curl/wget/git shadowed): a vendored extension must load with no
   network touch, same as the build.

## Deliberately not vendored

- The `lbug` crate's C++ core is **not** vendored here: it ships
  inside the published `lbug` crate (`lbug-src/`) and is built from
  source by `LBUG_BUILD_FROM_SOURCE=1`. Cargo's registry cache +
  the exact `=0.22.3` pin + `Cargo.lock` is the pinning mechanism;
  a `cargo vendor` snapshot of the whole workspace is out of scope
  for E6 (no other lane does it).
- The `algo` extension (community detection): R5 §1 notes its
  contents are unverified for LadybugDB (Kuzu's had Louvain, not
  Leiden). Verify before depending on it for filing-strategy
  topology work — do not vendor it speculatively.
