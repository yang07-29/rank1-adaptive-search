"""Recompute eight-group attribution for the 12 unlabelled searches. No GPU or packages needed."""

import argparse
from functools import lru_cache
from math import fsum, isfinite
from pathlib import Path

from .adapter_math import rank, summarize
from .adapter_tree import CHECKS
from .examples import FILE
from .io import digest, read, require, write


def check(record, row):
    require(row["inputs"] == record["sha256"], "Input identity changed")
    require(row["segments"] == [4, 16, 64, 256], "Incomplete traversal")
    require(row["padded_positions"] == 10 * max(record["tokens"]), "Wrong batch shape")
    require(
        all(
            isfinite(row[k]) and row[k] > 0
            for k in ("traversal_ms", "setup_and_reference_ms", "peak_bytes")
        ),
        "Wrong measurement",
    )
    table = row["scores"]
    require(len(record["ids"]) == len(set(record["ids"])) == 10, "Repeated candidate")
    require(set(record["forward_ids"]) == set(record["ids"]), "Different candidate set")
    for vec in table:
        rank(vec)  # Reject malformed ten-way outputs before comparing the endpoints.
    require(
        len(table) == 256 and set(row["checks"]) == {str(k) for k in CHECKS},
        "Missing masks",
    )
    require(
        all(row["checks"][str(k)] == table[k] for k in CHECKS),
        "Independent checks do not match",
    )
    return summarize(record, table)


def calculate(raw):
    session = FILE.with_name("session.json")
    saved = read(session)
    meta = raw["meta"]
    require(
        meta["adapter"] == saved["adapter"]
        and meta["session"] == digest(session)
        and meta["portable"] == digest(FILE.parents[1] / "25-fields/portable.json")
        and meta["code"] == digest(Path(__file__).with_name("adapter_tree.py"))
        and meta["group_sizes"] == [28, 21] * 4
        and meta["adapter"]
        == read(FILE.parents[1] / "25-fields/training.json")["screened-42"][
            "adapter_sha256"
        ],
        "Different source, model, component split or question list",
    )
    cases = [
        check(ref, row) for ref, row in zip(saved["queries"], raw["rows"], strict=True)
    ]
    n = len(cases)
    require(n == 12 and sum(u["flip"] for u in cases) == 5, "Different top changes")
    return dict(
        queries=n,
        columns=8,
        pairs_in_table=n * 256 * 10,
        independent_full_pairs=n * len(CHECKS) * 10,
        decoder_layer_calls=n * 7 * sum(4**i for i in range(1, 5)),
        without_reuse=n * 28 * 256,
        separate_checks=n * len(CHECKS) * 28,
        traversal_ms=fsum(row["traversal_ms"] for row in raw["rows"]),
        reference_ms=fsum(row["setup_and_reference_ms"] for row in raw["rows"]),
        peak_bytes=max(row["peak_bytes"] for row in raw["rows"]),
        cases=cases,
    )


def report(folder, record=False):
    source = folder / "subsets.json.gz"
    summary = folder / "attribution.json"
    raw = read(source)
    obj = dict(archive=digest(source), **calculate(raw))
    if record:
        require(not summary.exists(), "Already reported")
        write(summary, obj)
    else:
        require(obj == read(summary), "Attribution changed")
    return obj, raw


@lru_cache(maxsize=1)
def load():
    return report(FILE.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=FILE.parent)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    out, _ = report(args.folder, args.record)
    print(
        "Query   doc A    doc B    base     tuned     eight average marginal contributions"
    )
    for i, case in enumerate(out["cases"], 1):
        values = "  ".join(f"{g['mean']:+7.4f}" for g in case["factors"])
        print(
            f"{i:>5} {case['a']:>8} {case['b']:>8} {case['start']:+8.4f} {case['end']:+8.4f}  {values}"
        )
    print({k: v for k, v in out.items() if k not in ("cases", "archive")})


if __name__ == "__main__":
    main()
