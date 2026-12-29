"""Build or independently replay every forced-action explanation without judgments."""

import argparse
from pathlib import Path

from .decision import COUNTS, SCALE, exact
from .exchange import DEFAULT, DEPTHS, FILE, PIN, UNIT, actions, explain, load, sources, summarize
from .exchange_math import forced
from .io import GROUPS, digest, read, require, write


def analyze(entries):
    keys, reference, units = actions(entries)
    predicted = [entries[q]["values"]["decision"] for q in keys]
    require(
        SCALE == UNIT and COUNTS == DEPTHS and exact(predicted) == [DEPTHS[a] for a in reference],
        "Original plan or objective changed",
    )
    n = len(keys)
    traces = [[None] * 5 for _ in range(n)]
    for i, a, edits in forced(predicted, reference):
        traces[i][a] = [list(x) for x in edits] if edits is not None else None
    stats = summarize(
        [explain(keys, reference, units, i, a, edits) for a, edits in enumerate(row)]
        for i, row in enumerate(traces)
    )
    return traces, stats


def run(folder, expected, record=False):
    target = folder / FILE
    require(not record or not target.exists(), "Refuse to overwrite exchange evidence")
    data = load(folder, expected)
    traces, summary = {}, {}
    for g in GROUPS:
        traces[g], summary[g] = analyze(data[g])
        print(g, summary[g], flush=True)
    result = dict(
        pin=digest(folder / PIN),
        sources=sources(),
        depths=list(DEPTHS),
        unit=UNIT,
        traces=traces,
        summary=summary,
    )
    if record:
        write(target, result)
    else:
        require(read(target) == result, "Recomputed intervention differs")
    print("Verified", digest(target))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--expected", required=True)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    run(args.folder, args.expected, args.record)
