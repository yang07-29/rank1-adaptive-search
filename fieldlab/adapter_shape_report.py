"""Recompute the minimum group deletions, with and without a batch-shape constraint."""

import argparse
from functools import lru_cache
from math import isfinite
from pathlib import Path

from . import adapter_shapes
from .adapter_math import rank
from .adapter_report import FILE, report as probe
from .io import digest, read, require, write


def minimum(gaps):
    """Return every minimum-cardinality deletion with a strictly winning target."""
    require(len(gaps) == 256 and all(map(isfinite, gaps)), "Incomplete gap table")
    valid = [k for k, x in enumerate(gaps) if x > 0]
    count = min((8 - k.bit_count() for k in valid), default=None)
    return dict(
        feasible=len(valid),
        removed=count,
        masks=[k for k in valid if 8 - k.bit_count() == count],
    )


def inspect(tables, target):
    """Compare complete ten-way rankings and keep a strict gap against every competitor."""
    require(
        0 <= target < 10 and list(tables) == list(adapter_shapes.SHAPES),
        "Different task",
    )
    ref = tables[10]
    baseline = [rank(r) for r in ref]
    require(len(baseline) == 256, "Missing full batch setting")
    result, winners, gaps = {}, [], []
    for width, matrix in tables.items():
        require(len(matrix) == 256, "Missing state")
        orders = [rank(row) for row in matrix]
        margin = [r[target] - max(r[:target] + r[target + 1 :]) for r in matrix]
        gaps.append(margin)
        winners.append([o[0] for o in orders])
        result[str(width)] = dict(
            max_abs_change=max(
                abs(a - b)
                for x, y in zip(ref, matrix, strict=True)
                for a, b in zip(x, y, strict=True)
            ),
            first_changed=sum(
                o[0] != b[0] for o, b in zip(orders, baseline, strict=True)
            ),
            ranking_changed=sum(o != b for o, b in zip(orders, baseline, strict=True)),
            gap245=margin[245],
            **minimum(margin),
        )
    worst = [min(r) for r in zip(*gaps, strict=True)]
    joint = minimum(worst)
    joint["lower"] = [worst[k] for k in joint["masks"]]
    return dict(
        settings=result,
        shared=joint,
        switched=sum(len(set(v)) > 1 for v in zip(*winners, strict=True)),
    )


def calculate(folder):
    source = folder / "shapes.json.gz"
    raw = read(source)
    meta = raw["evidence"]
    prior, archive = probe(folder)
    record = read(FILE.with_name("session.json"))["queries"][adapter_shapes.INDEX]
    require(
        meta["target"] == adapter_shapes.TARGET
        and meta["question"] == adapter_shapes.INDEX + 1
        and meta["inputs"] == record["sha256"]
        and meta["source"] == prior["archive"]
        and meta["meta"] == archive["meta"]
        and meta["code"] == digest(Path(adapter_shapes.__file__)),
        "Different model, input, device, source or protocol",
    )
    sizes = sorted(record["tokens"])
    rows = raw["rows"]
    tables, batches, slots = {}, 0, 0
    for r, w in zip(rows, adapter_shapes.SHAPES, strict=True):
        groups = [sizes[i : i + w] for i in range(0, len(sizes), w)]
        require(
            r["width"] == w
            and r["shapes"] == [[len(g), max(g)] for g in groups]
            and isfinite(r["elapsed_ms"])
            and r["elapsed_ms"] > 0,
            "Batch dimensions or measurement changed",
        )
        batches += len(groups)
        slots += sum(len(g) * max(g) for g in groups)
        tables[w] = r["scores"]
    require(
        tables[10] == archive["rows"][adapter_shapes.INDEX]["scores"],
        "Rankings do not have identical raw scores at width ten",
    )
    return dict(
        archive=digest(source),
        full_batches=batches * 256,
        full_pairs=len(rows) * len(sizes) * 256,
        tokens=sum(sizes) * len(rows) * 256,
        padded=slots * 256,
        **inspect(tables, record["ids"].index(meta["target"])),
    )


def report(folder, record=False):
    result = calculate(folder)
    dest = folder / "shape-report.json"
    if record:
        require(not dest.exists(), "Already recorded")
        write(dest, result)
    else:
        require(result == read(dest), "Different intervention conclusion")
    return result


@lru_cache(maxsize=1)
def load():
    summary = report(FILE.parent)
    raw = read(FILE.with_name("shapes.json.gz"))
    return summary, {r["width"]: r["scores"] for r in raw["rows"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=FILE.parent)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    print(report(a.folder, a.record))
