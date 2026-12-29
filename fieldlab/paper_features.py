"""Export the five numeric columns needed for offline replay, before attaching citation judgments."""

import argparse
from math import exp
from pathlib import Path

import numpy as np

from .io import require, read, write
from .weight_path import BASE, TABLE, PIN, verify_table
from .scholar_report import validate
from pairwise_rank import NAMES
from partial_rank import inputs, observe, posterior, expected_features


def build(folder):
    rows, states, w, nets = validate(folder, PIN)
    result = {}
    for q, record in rows.items():
        plan = states[q]
        ids = list(plan["positions"])
        x = inputs(plan["positions"], plan["evidence"])
        scores = {
            d: 1 / (1 + exp(-z)) for d, z in zip(record["called"], record["margins"], strict=True)
        }
        visible = observe(ids, record["called"], scores.__getitem__)
        shared = expected_features(ids, visible, posterior(x, visible, nets).mean(0))
        features = np.column_stack([x[:, :3], *shared])
        require(features.shape == (20, 5) and np.isfinite(features).all(), "Feature layout")
        result[q] = features.tolist()
    return rows, dict(
        predictions=PIN, columns=list(NAMES), fixed=[w[k] for k in NAMES[3:]], rows=result
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=BASE)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    target = args.folder / TABLE
    records, table = build(args.folder)
    verify_table(records, table)
    if args.record:
        require(not target.exists(), "Already exported")
        write(target, table)
    else:
        stored = read(target)
        verify_table(records, stored)
        for k in ("predictions", "columns", "fixed"):
            require(table[k] == stored[k], "Schema or weights changed")
        for q in table["rows"]:
            np.testing.assert_allclose(table["rows"][q], stored["rows"][q], rtol=0, atol=1e-12)
    print(
        len(records),
        "queries with identical static and dynamic rankings to the archived predictions",
    )
