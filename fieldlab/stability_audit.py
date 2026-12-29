"""Replay two observed packings. Certify rank fusion conditional on numerical envelopes."""

import argparse
from fractions import Fraction
from pathlib import Path
from statistics import median

from .audit import DEFAULT
from .io import digest, fingerprint, read, require, write
from .packing import MODES
from .packing_cases import one_output, summarize
from .rank_stability import box_change, fused_winner, radius


def intact(values, cap):
    """Does the full reader order survive every perturbation of size at most cap?"""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    return all((values[a] - cap, -a) > (values[b] + cap, -b) for a, b in zip(order, order[1:]))


def one(a, b):
    keys = list(a["observed"])
    require(keys == list(b["observed"]) and keys, "Ranking supports must match")
    old, new = (tuple(map(Fraction, row["observed"].values())) for row in (a, b))
    errors = tuple(abs(left - right) for left, right in zip(old, new, strict=True))
    cap = max(errors)
    result = radius(old)
    witness = box_change(old, errors)
    immutable = result.distance is None
    before, after = result.winner, fused_winner(new)
    require(
        a["ids"][0] == keys[before] and b["ids"][0] == keys[after],
        "Cannot reproduce actual winners",
    )
    if not immutable:
        example = result.example
        movement = max(abs(v - t) for v, t in zip(old, example, strict=True))
        require(
            fused_winner(example) != before
            and movement >= result.distance
            and (movement == result.distance) == result.attained,
            "Invalid boundary example",
        )
    if witness is not None:
        require(
            all(abs(v - t) <= e for v, t, e in zip(old, witness, errors, strict=True))
            and fused_winner(witness) != before,
            "Invalid individual envelope example",
        )
    order = intact(old, cap)
    ball = result.protects(cap)
    box = witness is None
    require(order <= ball <= box <= (before == after), "Broken stability implication")
    return dict(
        depth=len(keys),
        initial=keys[before],
        final=keys[after],
        max_error=float(cap),
        order=order,
        uniform=ball,
        individual=box,
        radius=None if immutable else float(result.distance),
        attained=result.attained,
        at_infinity=immutable,
        changed=before != after,
        **(
            {
                "ids": keys,
                "before": list(map(float, old)),
                "after": list(map(float, new)),
                "example": list(map(str, result.example)),
            }
            if before != after
            else {}
        ),
    )


def evaluate(folder=DEFAULT):
    samples = summarize(folder)
    path = folder / "packing-live.json.gz"
    data = read(path)["experiments"]
    rows = {mode: {} for mode in MODES}
    for g, group in data.items():
        arms = one_output(group["rounds"])
        for mode in MODES:
            for q, a, b in zip(
                group["keys"], arms[mode + "/greedy"], arms[mode + "/cost"], strict=True
            ):
                key = g + "/" + q
                row = one(a, b)
                require(samples[mode]["cases"][key]["top"] == row["changed"], "Wrong transition")
                rows[mode][key] = row
    summary = {}
    for mode, items in rows.items():
        require(len(items) == 288, "Unexpected population")
        finite = [x["radius"] for x in items.values() if not x["at_infinity"]]
        counts = {
            k: sum(x[k] for x in items.values())
            for k in ("order", "uniform", "individual", "at_infinity", "attained", "changed")
        }
        summary[mode] = dict(
            trials=len(items),
            **counts,
            finite_median=median(finite),
            zero=finite.count(0),
            measured_median=median(x["max_error"] for x in items.values()),
            rows=fingerprint(items),
            changes={k: x for k, x in items.items() if x["changed"]},
        )
    return {"archive": digest(path), "summary": summary}, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--case", help="community/query")
    p.add_argument("--record", action="store_true", help="write once beside the local measurements")
    a = p.parse_args()
    result, rows = evaluate(a.folder)
    output = a.folder / "packing-stability.json"
    if a.record:
        require(not output.exists(), "Do not replace a recorded diagnostic")
        write(output, result)
    else:
        require(read(output) == result, "Numerical envelopes differ from published observations")
    for mode, info in result["summary"].items():
        print(mode, {k: v for k, v in info.items() if k not in ("rows", "changes")})
        if a.case:
            require(a.case in rows[mode], "Unknown forum/query ID")
            print(a.case, rows[mode][a.case])


if __name__ == "__main__":
    main()
