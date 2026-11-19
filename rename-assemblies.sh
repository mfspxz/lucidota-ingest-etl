#!/usr/bin/env bash
# rename-assemblies.sh — give each wiring assembly a unique package name.
#
# WHY: all 16 factory assemblies are named `assembly v0.1.0`. Cargo
# refuses two same-name+version path packages in one lockfile
# ("package collision"), which makes it IMPOSSIBLE for any stage crate
# to depend on two phases' assemblies (e.g. etl-parse needs phases 4+5).
# The rename is build metadata only: no Rust code, no unit, no wire, no
# receipt is touched. Consumers keep importing via an alias
# (`assembly = { package = "assembly-phase-3", ... }`), so no .rs file
# changes either.
#
# IDEMPOTENT: re-running after a factory re-generation re-applies the
# rename (the sed pattern only matches the un-renamed name). If the
# factory ever re-runs a wiring assembly, run this script again before
# building the workspace.
#
# Recorded in ~/workspace/drive-archive-embed/INTEGRATION-NOTE.md §10.
set -euo pipefail
JOBS="$HOME/workspace/organelle/factory/jobs"
fail=0
for n in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
    f="$JOBS/etl-wire-phase-$n/assembly/Cargo.toml"
    sed -i 's/^name = "assembly"$/name = "assembly-phase-'"$n"'"/' "$f"
    grep -q "^name = \"assembly-phase-$n\"$" "$f" || { echo "FAIL: $f"; fail=1; }
done
f="$JOBS/etl-wire-epic/assembly/Cargo.toml"
sed -i 's/^name = "assembly"$/name = "assembly-epic"/' "$f"
grep -q '^name = "assembly-epic"$' "$f" || { echo "FAIL: $f"; fail=1; }
if [ "$fail" -eq 0 ]; then
    echo "rename-assemblies: all 16 assemblies uniquely named"
else
    echo "rename-assemblies: FAILURES above" >&2
    exit 1
fi
