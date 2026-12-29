"""Recalculate headline results with Python's standard library. No GPU or dependencies."""

import argparse
from math import log2
from pathlib import Path
from statistics import fmean

from .io import GROUPS, REPO, digest, read, require

DEFAULT = REPO / "reports/25-fields"
METHODS = (
    "full_rrf",
    "full_bge",
    "prior_anchor",
    "pool",
    "mix-pool-title-masked-42",
    "joint",
    "fixed0",
    "fixed6",
    "probe6",
    "token_cap",
    "fixed10",
)


def score(order, rel):
    ideal = sum(1 / log2(i + 2) for i in range(min(10, len(rel))))
    return sum(1 / log2(i + 2) for i, d in enumerate(order[:10]) if d in rel) / ideal


def check(folder):
    frozen = read(folder / "frozen.json")
    for name, sha in frozen["files"].items():
        require(digest(folder / name) == sha, "File changed: " + name)
    labels = read(folder / "judgments.json.gz")
    require(digest(folder / "frozen.json") == labels["frozen"], "Unmatched judgment snapshot")
    return labels


def decode(names, row):
    require(len(names) == len(row["ranks"]) and len(set(names)) == len(names), "Invalid method table")
    out = {m: [row["ids"][i] for i in indices] for m, indices in zip(names, row["ranks"], strict=True)}
    require(all(len(r) == len(set(r)) == 20 for r in out.values()), "Repeated or missing document")
    return out


def explain(g, q, orders, rel, allocation):
    print("\n", g + "/" + q, "judged positive IDs", ", ".join(rel))
    print("method                         top1     first positive   nDCG@10")
    for m in METHODS:
        ranking = orders[m]
        first = next((i for i, d in enumerate(ranking, 1) if d in rel), "-")
        print(f"{m:30} {ranking[0]:>7} {str(first):>18} {score(ranking, rel):>10.5f}")
    print(
        "probe6 budget", allocation["counts"]["probe6"], "predicted gain", round(allocation["probe"], 6)
    )
    print("reader token lengths in call order", allocation["tokens"])


def audit(folder=DEFAULT, case=None):
    labels = check(folder)
    report = read(folder / "metrics.json")
    means = {m: [] for m in METHODS}
    effects = []
    total = cost = token6 = cap = 0
    seen = False
    for g in GROUPS:
        pred = read(folder / "rankings" / f"{g}.json.gz")
        truth = labels["cqa"]["labels"][g]
        require(truth.keys() == pred["queries"].keys() == pred["allocation"].keys(), "Query drift")
        values = {k: [] for k in METHODS}
        seed_delta = []
        calls = six = tokens = 0
        for q, rel in truth.items():
            row = pred["queries"][q]
            orders = decode(pred["names"], row)
            require(all(q not in v for v in orders.values()), "Self-retrieval detected")
            allocation = pred["allocation"][q]
            actual = allocation["counts"]
            for policy, limit in actual.items():
                require(
                    limit in (2, 6, 10) and orders[policy] == orders[f"fixed{limit}"],
                    "Illegal budget trace",
                )
            calls += actual["probe6"]
            six += sum(allocation["tokens"][:6])
            tokens += sum(allocation["tokens"][: actual["token_cap"]])
            for m in METHODS:
                values[m].append(score(orders[m], rel))
            seed_delta.append(
                fmean(
                    score(orders[f"pool-title-masked-{s}"], rel)
                    - score(orders[f"pool-title-point-{s}"], rel)
                    for s in (42, 137, 2026)
                )
            )
            if g + "/" + q == case:
                explain(g, q, orders, rel, allocation)
                seen = True
        require(calls == 6 * len(truth) and tokens <= six, "Budget overrun")
        total += len(truth)
        cost += calls
        token6 += six
        cap += tokens
        for m in METHODS:
            means[m].append(fmean(values[m]))
        effects.append(fmean(seed_delta))
    if case:
        require(seen, "Use a case from the new test cohort, e.g. a row of paired.csv")
    print(f"\n{total:,} held-out queries, {len(GROUPS)} equally weighted forums")
    for m, x in means.items():
        require(abs(fmean(x) - report["metrics"][m]["macro"]["ndcg10"]) < 1e-10, "Metric drift: " + m)
        print(f"{m:31} {fmean(x):.6f}")
    require(
        abs(fmean(effects) - report["contrasts"]["objective"]["delta"]) < 1e-10, "Seed effect drift"
    )
    print(f"Three-seed objective delta       {fmean(effects):+.6f}")
    print(f"Probe6 reader calls {cost:,}. Input-token policy {cap:,} <= uniform-six {token6:,}.")
    panel = read(folder / "manual-ranks.json.gz")
    manual = labels["manual"]["labels"]
    summary = read(folder / "panel-metrics.json")
    for split in ("dev", "test"):
        keys = [q for q, r in panel["queries"].items() if r["part"] == split and manual[q]]
        require(len(keys) == summary["splits"][split]["n"], "Wrong manual panel size")
        outcomes = {a: [] for a in panel["names"]}
        for q in keys:
            raw = decode(panel["names"], panel["queries"][q])
            for name, order in raw.items():
                require(order[10:] == raw["lucene"][10:], "Access beyond first ten")
                outcomes[name].append(score(order, manual[q]))
        for name, values in outcomes.items():
            require(
                abs(fmean(values) - summary["splits"][split]["metrics"][name][0]) < 1e-10,
                "Manual metric drift",
            )
        print("AskUbuntu", split, len(keys), "eligible panels,", len(outcomes), "rankings verified")
    print("All checks passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--case", help="forum/question ID from paired.csv")
    a = p.parse_args()
    audit(a.folder, a.case)
