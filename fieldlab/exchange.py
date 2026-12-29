"""Inspect one budget edit from archived predictions with the standard library."""

import argparse
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import median

from .io import GROUPS, REPO, digest, read, require

FILE = "decision-exchange.json.gz"
PLAN = "decision-allocation.json.gz"
PIN = "decision-frozen.json"
DEFAULT = REPO / "reports" / "25-fields"
DEPTHS = (2, 4, 6, 8, 10)
UNIT = 1_000_000


def sources():
    pkg = Path(__file__).resolve().parent
    return {k: digest(pkg / (k + ".py")) for k in ("exchange_math", "exchange_build", "decision")}


def load(folder, expected=None):
    ref = read(folder / PIN)
    if expected is not None:
        require(expected == digest(folder / PIN), "Wrong original commitment")
    require(digest(folder / PLAN) == ref["files"][PLAN], "Changed allocation")
    return read(folder / PLAN)


def actions(entries):
    keys = sorted(entries)
    ref = []
    units = []
    for q in keys:
        count = entries[q]["counts"]["decision_dp"]
        data = entries[q]["values"]["decision"]
        require(type(count) is int and count in DEPTHS, "Bad archived depth")
        require(
            len(data) == 5 and all(isfinite(x) for x in data) and data[0] == 0,
            "Bad predicted values",
        )
        ref.append(DEPTHS.index(count))
        units.append([round(float(x) * UNIT) for x in data])
    require(sum(ref) == 2 * len(keys), "Reference budget not settled")
    return keys, ref, units


def explain(keys, ref, units, index, action, edits):
    """Recompute both objective terms and the bill from the sparse witness."""
    n = len(keys)
    require(type(index) is int and index in range(n), "Unknown item")
    require(type(action) is int and action in range(5), "Unknown action")
    feasible = 0 <= 2 * n - action <= 4 * (n - 1)
    require(feasible == (edits is not None), "Inconsistent reachability")
    if not feasible:
        return None
    changed = []
    gain = energy = cost = 0
    previous = -1
    for i, a in edits:
        require(
            type(i) is int
            and previous < i < n
            and type(a) is int
            and a in range(5)
            and a != ref[i],
            "Invalid or repeated change",
        )
        previous = i
        old = ref[i]
        before, after = DEPTHS[old], DEPTHS[a]
        delta = units[i][a] - units[i][old]
        changed.append(dict(qid=keys[i], before=before, after=after, predicted_delta=delta))
        cost += after - before
        gain += delta
        energy += (a - 2) ** 2 - (old - 2) ** 2
    focus = dict(edits).get(index, ref[index])
    require(focus == action and cost == 0, "Wrong intervention or unequal spend")
    penalty = -gain * (4 * n + 1) + energy
    require(penalty >= 0, "Witness beats the original optimum")
    require(action != ref[index] or not edits, "Unnecessary change")
    own = units[index][action] - units[index][ref[index]]
    return dict(
        query=keys[index],
        baseline=DEPTHS[ref[index]],
        forced=DEPTHS[action],
        changed=changed,
        focal_delta=own,
        others_delta=gain - own,
        predicted_delta=gain,
        penalty_delta=energy,
        objective_loss=penalty,
    )


def summarize(rows):
    """A count of actions is not a count of independent observations."""
    gaps = []
    ties = constrained = total = 0
    edits = Counter()
    for choices in rows:
        changed = [x for x in choices if x is not None and x["changed"]]
        total += 1
        if not changed:
            continue
        gaps.append(min(-x["predicted_delta"] for x in changed))
        constrained += any(x["focal_delta"] > 0 for x in changed)
        ties += any(x["objective_loss"] == 0 for x in changed)
        edits.update(len(x["changed"]) for x in changed)
    return dict(
        queries=total,
        alternatives=sum(edits.values()),
        locally_better=constrained,
        primary_tie=sum(x == 0 for x in gaps),
        production_tie=ties,
        changed_histogram={str(k): v for k, v in sorted(edits.items())},
        median_gap=median(gaps) if gaps else None,
    )


class Exchanges:
    def __init__(self, folder=DEFAULT):
        root = read(folder / FILE)
        require(root["sources"] == sources() and root["pin"] == digest(folder / PIN), "Stale proof")
        require(root["unit"] == UNIT and root["depths"] == list(DEPTHS), "Wrong units")
        self.plans = load(folder)
        self.views = {}
        self.index = {}
        self.traces = root["traces"]
        self.summary = root["summary"]
        require(
            set(GROUPS) == self.traces.keys() == self.plans.keys() == self.summary.keys(), "Forums"
        )
        for g, entries in self.plans.items():
            self.views[g] = view = actions(entries)
            self.index[g] = {q: i for i, q in enumerate(view[0])}
            require(len(self.traces[g]) == len(entries), "Wrong number of edited questions")

    def options(self, forum, q):
        require(forum in self.index and q in self.index[forum], "Unknown case")
        i = self.index[forum][q]
        witnesses = self.traces[forum][i]
        require(len(witnesses) == 5, "Expected five depth options")
        return [explain(*self.views[forum], i, a, trace) for a, trace in enumerate(witnesses)]

    def audit(self):
        for g in GROUPS:
            result = summarize(self.options(g, q) for q in self.views[g][0])
            require(result == self.summary[g], "Changed summary: " + g)
        return self.summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", nargs="?", help="community/qid")
    p.add_argument("--depth", type=int, choices=DEPTHS)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    a = p.parse_args()
    db = Exchanges(a.folder)
    if not a.key:
        require(a.depth is None, "Specify a case")
        info = db.audit()
        for name in ("queries", "alternatives", "locally_better", "primary_tie", "production_tie"):
            print(name, sum(x[name] for x in info.values()))
        return
    site, _, q = a.key.partition("/")
    options = db.options(site, q)
    print("Prediction changes in millionths of estimated summed gain. No relevance judgments.")
    for row in options:
        if row is None or a.depth and row["forced"] != a.depth:
            continue
        print(
            f"{site}/{q}  {row['baseline']} -> {row['forced']}  "
            f"self {row['focal_delta']:+d}  other {row['others_delta']:+d}  "
            f"total {row['predicted_delta']:+d}  secondary cost {row['penalty_delta']:+d}"
        )
        for edit in row["changed"]:
            print(
                f"    {edit['qid']:>8} {edit['before']:2} -> {edit['after']:2}  {edit['predicted_delta']:+d}"
            )


if __name__ == "__main__":
    main()
