"""Separate inherited balance changes from choices inconsistent with cached utilities.

Observed actions need not expose live internal reward vectors. With the Bellman continuation
table fixed, find the smallest integer L-infinity perturbation of the four free cached rewards
that can explain a particular action at a particular balance. The two-pair baseline stays zero.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from .io import REPO, digest, read, require
from .stream import WINDOW, SCALE, Tariff, Ledger, admissible, units
from .timing import window

DEFAULT = REPO / "reports/25-fields"


def minimum_change(tariff, reward, left, credit, target):
    choices = admissible(left, credit)
    require(
        len(reward) == 5 and reward[0] == 0 and all(type(x) is int for x in reward),
        "Use five integer rewards anchored at zero",
    )
    order = [j for j, _ in choices]
    require(target in order, "Unreachable action")
    denominator = tariff.size ** (left - 1)
    values = {j: denominator * reward[j] + tariff.table[left - 1][new] for j, new in choices}
    bound = 0
    for other in order:
        if other == target:
            continue
        # The first maximizer in CHOICES wins. To displace an earlier choice, exceed by one.
        needed = values[other] - values[target] + int(order.index(other) < order.index(target))
        speed = denominator * (int(target != 0) + int(other != 0))
        bound = max(bound, -(-needed // speed))

    def witness(amount):
        vector = tuple(
            0 if i == 0 else x + (amount if i == target else -amount) for i, x in enumerate(reward)
        )
        return tariff.select(vector, left, credit, "bellman")[0]

    require(
        witness(bound) == target and (not bound or witness(bound - 1) != target),
        "Invalid perturbation certificate",
    )
    return bound


def explain(tariff, vectors, cached_actions, real):
    n = len(real)
    require(n == len(vectors) == len(cached_actions) and 0 < n <= WINDOW, "Window alignment")
    old = Ledger(tariff, n)
    credit = 0
    rows = []
    for i, (vector, planned, paid) in enumerate(zip(vectors, cached_actions, real, strict=True)):
        require(paid in (2, 4, 6, 8, 10), "Bad observed depth")
        before = old.credit
        require(old.commit(vector) == planned, "Wrong cached trajectory")
        reward = units(vector)
        target = paid // 2 - 1
        options = dict(admissible(n - i, credit))
        require(target in options, "Live trajectory cannot settle")
        at_live = tariff.select(reward, n - i, credit, "bellman")[0]
        bound = minimum_change(tariff, reward, n - i, credit, target)
        require((at_live == target) == (bound == 0), "Zero change should recover cached action")
        rows.append(
            dict(
                position=i + 1,
                reference_balance=2 * before,
                actual_balance=2 * credit,
                archived=planned,
                given_live_balance=2 + 2 * at_live,
                observed=paid,
                min_units=bound,
                balance_changed=before != credit,
                depth_changed=planned != paid,
            )
        )
        credit = options[target]
    require(credit == old.credit == 0, "Unpaid final balance")
    return rows


def audit(folder):
    timing = read(folder / "timing-summary.json")
    inventory = read(folder / "stream-frozen.json")
    require(
        timing["files"]["stream-live.json"] == digest(folder / "stream-live.json")
        and inventory["decision"] == digest(folder / "decision-frozen.json")
        and inventory["scale"] == SCALE
        and inventory["window"] == WINDOW,
        "Changed source, window, or scale",
    )
    data = read(folder / "stream-live.json")
    require(data["stream"] == digest(folder / "stream-frozen.json"), "Wrong live reference")
    for d, names in [
        (inventory, ("stream-actions.json.gz", "stream-tariff.json")),
        (read(folder / "decision-frozen.json"), ("decision-allocation.json.gz",)),
    ]:
        require(all(digest(folder / x) == d["files"][x] for x in names), "Altered cached decisions")
    tariff = Tariff.load(read(folder / "stream-tariff.json")["tariff"])
    plans = read(folder / "stream-actions.json.gz")
    predictions = read(folder / "decision-allocation.json.gz")
    require(plans.keys() == predictions.keys() == data["forums"].keys(), "Different groups")
    results = []
    deltas = defaultdict(list)
    for group, records in data["forums"].items():
        selected = [r["qid"] for r in records]
        trace = plans[group]["42"]
        require(len(records) == WINDOW and selected == trace["keys"][:WINDOW], "Arrival mismatch")
        observed = []
        for mode in ("fixed6", "bellman"):
            paid = 0
            for j, record in enumerate(records, 1):
                items = record["results"]
                r = items[mode]
                paid = window(r, mode, j, paid, WINDOW)
                if mode == "bellman":
                    observed.append(r["reader_pairs"])
                    deltas[observed[-1]].append(r["total_ms"] - items["fixed6"]["total_ms"])
        values = [predictions[group][qid]["values"]["decision"] for qid in selected]
        rows = explain(tariff, values, trace["counts"]["bellman"][:WINDOW], observed)
        results.extend(dict(forum=group, qid=q, **v) for q, v in zip(selected, rows, strict=True))
    counts = Counter((v["depth_changed"], bool(v["min_units"])) for v in results)
    require(
        sum(v["depth_changed"] for v in results)
        == timing["stream"]["vs_archive"]["bellman"]["changed_depth"],
        "Different live action count",
    )
    times = [
        dict(
            depth=n,
            requests=len(ds),
            median_ms=median(ds),
            mean_ms=fmean(ds),
            faster=sum(x < 0 for x in ds),
        )
        for n, ds in sorted(deltas.items())
    ]
    return results, counts, times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--forum", help="Show every step of this forum's first window")
    args = parser.parse_args()
    rows, counts, times = audit(args.folder)
    if args.forum:
        require(args.forum in {x["forum"] for x in rows}, "Unknown community")
    print("By (changed depth vs archive, drift required at actual balance)", dict(counts))
    print(
        "forum/qid position archived_balance observed_balance old_depth conditional_depth actual_depth min_units"
    )
    for r in rows:
        visible = r["depth_changed"] or r["min_units"]
        if args.forum:
            visible = r["forum"] == args.forum
        if visible:
            print(
                r["forum"] + "/" + r["qid"],
                *(
                    r[k]
                    for k in (
                        "position",
                        "reference_balance",
                        "actual_balance",
                        "archived",
                        "given_live_balance",
                        "observed",
                        "min_units",
                    )
                ),
            )
    print("Observed latency differences in ms, descriptive strata only")
    for row in times:
        print(row)
