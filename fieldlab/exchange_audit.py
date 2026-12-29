"""Validate every forced-budget edit against individual locked ranks and the paired table.

Rows are linked interventions on the same query pool. Their frequencies are
descriptive counts, never independent samples or an alternative deployment rule.
"""

import argparse
from collections import Counter
import csv
from math import fsum, log2
from pathlib import Path

from .exchange import DEFAULT, DEPTHS, Exchanges
from .exchange_replay import reveal
from .io import GROUPS, digest, read, require


def direct(ids, permutation, relevant):
    """Compute DCG from positions of judged positives rather than iterating down the ranking."""
    require(
        len(ids) == len(set(ids)) >= 20
        and len(permutation) == len(set(permutation)) == 20
        and all(type(i) is int and 0 <= i < len(ids) for i in permutation)
        and len(relevant) == len(set(relevant)) > 0,
        "Malformed ranking or labels",
    )
    ranks = {ids[doc]: place + 1 for place, doc in enumerate(permutation)}
    positions = sorted(ranks[d] for d in relevant if d in ranks and ranks[d] <= 10)
    return fsum(1 / log2(p + 1) for p in positions) / fsum(
        1 / log2(i + 2) for i in range(min(len(relevant), 10))
    )


def validate_depth(front, selected, depth):
    """A row indexes a shared ID pool, but readers may only reorder the paid prefix."""
    require(
        depth in DEPTHS
        and len(front) == len(set(front)) == len(selected) == 20
        and set(selected[:depth]) == set(front[:depth])
        and selected[depth:] == front[depth:],
        "Reader changed the candidate prefix or unpaid tail",
    )


def sign(value):
    return "up" if value > 1e-12 else "down" if value < -1e-12 else "same"


def single(choice, plans, ranks, labels, reference):
    """Freeze one row, include every compensated query, and check both before/after positions."""
    obs = reveal(choice, plans, ranks, labels)
    expected = {item["qid"]: item["after"] for item in choice["changed"]} or {
        choice["query"]: choice["baseline"]
    }
    require(
        set(expected) == {r["qid"] for r in obs["rows"]}
        and obs["rows"][0]["qid"] == choice["query"],
        "Incomplete compensation",
    )
    for record in obs["rows"]:
        q = record["qid"]
        before, after = plans[q]["counts"]["decision_dp"], expected[q]
        require(
            abs(record["before"] - reference[q][before]) < 1e-12
            and abs(record["after"] - reference[q][after]) < 1e-12,
            "Forced action does not agree with the archived ranking",
        )
    focus = obs["rows"][0]["delta"]
    partners = fsum(r["delta"] for r in obs["rows"][1:])
    require(
        abs(focus + partners - obs["total"]) < 1e-12 and choice["predicted_delta"] <= 0,
        "Inconsistent policy advantage",
    )
    return dict(outcome=obs, edit=choice, focus=focus, others=partners, result=sign(obs["total"]))


def stream(folder=DEFAULT):
    db = Exchanges(folder)
    ref = read(folder / "frozen.json")
    judge = read(folder / "judgments.json.gz")
    require(judge["frozen"] == digest(folder / "frozen.json"), "Wrong labels")
    paired = {}
    with open(folder / "decision.csv", newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            key = row["forum"], row["qid"]
            require(key not in paired, "Repeated question in decision table")
            paired[key] = row
    for g in GROUPS:
        plans = db.plans[g]
        labels = judge["cqa"]["labels"][g]
        name = "rankings/" + g + ".json.gz"
        require(digest(folder / name) == ref["files"][name], "Changed rankings")
        ranks = read(folder / name)
        require(ranks["queries"].keys() == labels.keys() == plans.keys(), "Wrong group of queries")
        columns = {k: ranks["names"].index("fixed" + str(k)) for k in DEPTHS}
        marks = {}
        base = ranks["names"].index("fixed0")
        for q, row in ranks["queries"].items():
            for k, i in columns.items():
                validate_depth(row["ranks"][base], row["ranks"][i], k)
            marks[q] = {
                k: direct(row["ids"], row["ranks"][i], labels[q]) for k, i in columns.items()
            }
            current = plans[q]["counts"]["decision_dp"]
            csv_row = paired.pop((g, q))
            for method, amount in (("fixed6", 6), ("fixed10", 10), ("decision_dp", current)):
                require(
                    int(csv_row[method + "_calls"]) == amount
                    and abs(float(csv_row[method + "_ndcg10"]) - marks[q][amount]) <= 5.1e-11,
                    "Paired table does not match ranks and expenditure",
                )
        for q in plans:
            for change in db.options(g, q):
                require(change is not None, "Unreachable intervention")
                yield g, single(change, plans, ranks, labels, marks)
    require(not paired, "Unmatched decisions")


def profile(rows):
    totals, reverts, by_forum, other = Counter(), Counter(), Counter(), Counter()
    for forum, row in rows:
        choice = row["edit"]
        if not choice["changed"]:
            require(row["result"] == "same", "A no-op must preserve the score")
            totals["unchanged"] += 1
            continue
        totals[row["result"]] += 1
        by_forum[forum] += 1
        if choice["forced"] == 6:
            reverts[row["result"]] += 1
            other[sign(row["focus"]) + "_" + sign(row["others"])] += 1
    require(
        sum(by_forum.values()) == (len(DEPTHS) - 1) * totals["unchanged"]
        and sum(other.values()) == sum(reverts.values()),
        "Missing decisions",
    )
    return dict(
        all=dict(totals),
        forced_six=dict(reverts),
        focus_others=dict(other),
        by_forum=dict(by_forum),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    args = p.parse_args()
    for k, values in profile(stream(args.folder)).items():
        print(k, values)
