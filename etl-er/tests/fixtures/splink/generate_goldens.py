#!/usr/bin/env python3
"""Generate Splink goldens for the etl-er differential test (TEST-ONLY).

Runs Splink 5.0.0 (PINNED) with the DuckDB backend over the shared
fixture (records.json) using the SAME model as Rust's Model::fixture()
— fixed m/u per field, prior 0.001, surname blocking — and writes
golden.json: candidate pairs with per-field and total weights, plus
clusterings at two thresholds.

This script is test tooling only. It is never a production dependency
and is never invoked at runtime; the Rust test compares against the
checked-in golden.json, so no Python is needed to run the test suite.

Environment: a venv with `pip install "splink==5.0.0"` (brings
DuckDB). The lane venv lives at ~/workspace/splink-venv (outside the
repo, not committed). Regenerate with:

    ~/workspace/splink-venv/bin/python tests/fixtures/splink/generate_goldens.py

Only regenerate when the fixture or the model changes deliberately,
with a recorded reason — and re-verify the Rust side still agrees
before committing.
"""

import json
import math
import sys
from datetime import date
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
RECORDS_JSON = HERE / "records.json"
GOLDEN_JSON = HERE / "golden.json"

# Pinned reference version. The script refuses to run against any
# other Splink — a drifting reference would silently re-golden the
# test to a different model.
SPLINK_PIN = "5.0.0"

# The model — identical to Rust's Model::fixture() in src/model.rs.
FIELDS = [
    ("first_name", 0.95, 0.02),
    ("surname", 0.90, 0.01),
    ("dob", 0.95, 0.001),
    ("postcode", 0.85, 0.005),
]
PRIOR = 0.001
BLOCKING_FIELD = "surname"

# Thresholds under test: the production match threshold (15.0, the
# false-merge-averse cutoff) and a low probe threshold (log2(99),
# p = 0.99) that exercises transitive closure — pairs that are only
# possible-matches at 15.0 become edges at 6.64, so the clusterings
# differ and both must match the Rust side.
MATCH_THRESHOLD_WEIGHT = 15.0
PROBE_THRESHOLD_WEIGHT = math.log2(99)  # 6.643856189774724


def main() -> int:
    import splink
    from splink import Linker, SettingsCreator, block_on
    from splink.internals.comparison_library import ExactMatch
    from splink.internals.duckdb.database_api import DuckDBAPI

    if splink.__version__ != SPLINK_PIN:
        print(
            f"REFUSING: splink {splink.__version__} installed, "
            f"goldens are pinned to {SPLINK_PIN}",
            file=sys.stderr,
        )
        return 1

    records = json.loads(RECORDS_JSON.read_text())
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE records (unique_id VARCHAR, first_name VARCHAR,"
        " surname VARCHAR, dob VARCHAR, postcode VARCHAR)"
    )
    for rec in records:
        f = rec["fields"]
        con.execute(
            "INSERT INTO records VALUES (?, ?, ?, ?, ?)",
            [
                rec["id"],
                f.get("first_name"),
                f.get("surname"),
                f.get("dob"),
                f.get("postcode"),
            ],
        )

    comparisons = [
        ExactMatch(name).configure(
            m_probabilities=[m, 1.0 - m], u_probabilities=[u, 1.0 - u]
        )
        for name, m, u in FIELDS
    ]
    settings = SettingsCreator(
        link_type="dedupe_only",
        comparisons=comparisons,
        blocking_rules_to_generate_predictions=[block_on(BLOCKING_FIELD)],
        probability_two_random_records_match=PRIOR,
        retain_intermediate_calculation_columns=True,
    )
    db_api = DuckDBAPI(con)
    sdf = db_api.table_to_splink_dataframe("records", "records")
    linker = Linker(sdf, settings, log_level=None)
    pred = linker.inference.predict()

    rel = pred.as_duckdbpyrelation()
    cols = rel.columns
    rows = rel.order("unique_id_l, unique_id_r").fetchall()
    pairs = []
    for row in rows:
        d = dict(zip(cols, row))
        field_weights = {}
        for name, _, _ in FIELDS:
            field_weights[name] = {
                "gamma": d[f"gamma_{name}"],
                "weight": d[f"mw_{name}"],
            }
        pairs.append(
            {
                "left": d["unique_id_l"],
                "right": d["unique_id_r"],
                "match_weight": d["match_weight"],
                "match_probability": d["match_probability"],
                "fields": field_weights,
            }
        )

    def clusters_at(threshold_weight: float):
        cl = linker.clustering.cluster_pairwise_predictions_at_threshold(
            pred, threshold_match_weight=threshold_weight
        )
        rel = cl.as_duckdbpyrelation()
        cols = rel.columns
        groups = {}
        for row in rel.fetchall():
            d = dict(zip(cols, row))
            groups.setdefault(d["cluster_id"], []).append(d["unique_id"])
        out = [sorted(members) for members in groups.values()]
        out.sort(key=lambda members: members[0])
        return out

    golden = {
        "reference": f"splink {SPLINK_PIN} (pinned), DuckDB {duckdb.__version__} backend",
        "generated": date.today().isoformat(),
        "generator": "generate_goldens.py",
        "model": {
            "fields": [
                {"name": name, "m": m, "u": u} for name, m, u in FIELDS
            ],
            "prior": PRIOR,
            "blocking": [BLOCKING_FIELD],
        },
        "pairs": pairs,
        "clusters_at_match_threshold": {
            "threshold_weight": MATCH_THRESHOLD_WEIGHT,
            "clusters": clusters_at(MATCH_THRESHOLD_WEIGHT),
        },
        "clusters_at_probe_threshold": {
            "threshold_weight": PROBE_THRESHOLD_WEIGHT,
            "clusters": clusters_at(PROBE_THRESHOLD_WEIGHT),
        },
    }
    GOLDEN_JSON.write_text(json.dumps(golden, indent=2, sort_keys=True) + "\n")
    print(
        f"wrote {GOLDEN_JSON}: {len(pairs)} pairs, "
        f"{len(golden['clusters_at_match_threshold']['clusters'])} clusters at "
        f"w={MATCH_THRESHOLD_WEIGHT}, "
        f"{len(golden['clusters_at_probe_threshold']['clusters'])} clusters at "
        f"w={PROBE_THRESHOLD_WEIGHT}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
