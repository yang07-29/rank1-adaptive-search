"""Fit on 648 historic questions, then write rankings and reader budgets for every new query."""

import argparse
from pathlib import Path
from statistics import fmean

from .assemble import RELEASE, token_key
from .io import GROUPS, OUT, REPO, digest, fingerprint, read, require, write
from .matrix import EVIDENCE
from .policy import (
    CHEAP,
    FIXED,
    GRID,
    READERS,
    allocate_six,
    allocate_tokens,
    by_doc,
    cheap_order,
    estimate,
    mix,
    probe,
    regression,
    tune,
    utility,
)


def advance(key, row, config):
    """Build a probe from front-end data, lengths and exactly two reader lookups."""
    original = row["orders"]["joint"]
    front = cheap_order(row, config)
    reader = config["reader"]
    cost = by_doc(front[:10], original, row["tokens"][token_key(reader)])
    before = row["scores"][config["front"]] if config["front"] else [0.0] * 10

    def lookup(d):
        return row["scores"][reader][original.index(d)]

    return probe(key, front, original, row["fields"], before, cost, lookup)


def fit(dev, labels):
    require(set(dev) == set(labels) and len(labels) == 648, "Only historic labels permitted")
    methods = {}
    for arm, (_, _, pool) in EVIDENCE.items():
        orders = {k: r["orders"][pool] for k, r in dev.items()}
        scores = {k: r["scores"][arm] for k, r in dev.items()}
        methods[arm] = tune(orders, scores, labels)
    raw = fmean(utility(r["orders"]["joint"], labels[k]) for k, r in dev.items())
    front = max(CHEAP, key=lambda arm: methods[arm]["score"])
    config = dict(front=front, front_weight=methods[front]["weight"])
    if methods[front]["score"] <= raw:
        config = dict(front=None, front_weight=0.0)
    prior = {k: cheap_order(r, config) for k, r in dev.items()}
    options = {}
    for arm in READERS:
        scores = {
            k: by_doc(prior[k][:10], r["orders"]["joint"], r["scores"][arm]) for k, r in dev.items()
        }
        options[arm] = tune(prior, scores, labels, weights=GRID[1:])
    reader = max(READERS, key=lambda arm: options[arm]["score"])
    config.update(reader=reader, weight=options[reader]["weight"])
    probes = [advance(k, r, config) for k, r in dev.items()]
    gains = []
    for p in probes:
        r = dev[p.key]
        scores = by_doc(p.order[:10], r["orders"]["joint"], r["scores"][reader])
        short = utility(mix(p.order, p.visible, config["weight"]), labels[p.key])
        long = utility(mix(p.order, scores, config["weight"]), labels[p.key])
        gains.append(long - short)
    config.update(probe=regression(probes, gains, True), blind=regression(probes, gains, False))
    return dict(
        methods=methods,
        readers=options,
        unassisted=raw,
        config=config,
        labels_sha256=fingerprint(labels),
        targets=dict(
            positive=sum(x > 1e-12 for x in gains),
            negative=sum(x < -1e-12 for x in gains),
            mean=fmean(gains),
        ),
    )


def allocate(rows, config):
    probes = [advance(key, row, config) for key, row in rows.items()]
    after = estimate(probes, config["probe"])
    before = estimate(probes, config["blind"])
    rates = dict(
        probe6=allocate_six(probes, after),
        blind6=allocate_six(probes, before),
        token_cap=allocate_tokens(probes, after),
    )
    return {
        p.key: dict(
            counts={k: v[i] for k, v in rates.items()},
            blind=before[i],
            probe=after[i],
            tokens=list(p.lengths),
        )
        for i, p in enumerate(probes)
    }


def decisions(row, allocation, fit_result):
    """Exhaustive counterfactual grid, evaluated only *after* closing the call plan."""
    cfg = fit_result["config"]
    output = dict(row["orders"])
    for arm, (_, _, pool) in EVIDENCE.items():
        ids = row["orders"][pool]
        output[arm] = mix(ids, row["scores"][arm], 1.0)
        output["mix-" + arm] = mix(ids, row["scores"][arm], fit_result["methods"][arm]["weight"])
    front = cheap_order(row, cfg)
    for k in FIXED:
        visible = by_doc(front[:k], row["orders"]["joint"], row["scores"][cfg["reader"]])
        output[f"fixed{k}"] = mix(front, visible, cfg["weight"])
    for method, k in allocation["counts"].items():
        output[method] = output[f"fixed{k}"]
    require(all(len(v) == len(set(v)) == 20 for v in output.values()), "Invalid ordering")
    return output


def pack_orders(output):
    """Intern IDs within a question. The complete tail is recoverable, not only top-rank metrics."""
    ids = sorted(set().union(*output.values()))
    index = {d: i for i, d in enumerate(ids)}
    return dict(ids=ids, ranks=[[index[d] for d in order] for order in output.values()])


def unpack_orders(names, record):
    return {
        name: [record["ids"][i] for i in rank]
        for name, rank in zip(names, record["ranks"], strict=True)
    }


def predict_forum(rows, trained):
    allocation = allocate(rows, trained["config"])
    decisions_by_q = {}
    names = None
    for q, row in rows.items():
        answers = decisions(row, allocation[q], trained)
        if names is None:
            names = list(answers)
        require(names == list(answers), "Inconsistent policy catalog")
        decisions_by_q[q] = pack_orders(answers)
    return dict(names=names, allocation=allocation, queries=decisions_by_q)


def manual(panel):
    rows = {}
    for q, item in panel["panels"].items():
        # Raw Lucene and pure re-ranking. No tuning on either manual split.
        original = item["ids"]
        ranks = {"lucene": original}
        for arm, table in panel["scores"].items():
            ranks[arm] = mix(original, table[q], 1.0)
        rows[q] = dict(part=item["split"], **pack_orders(ranks))
    return dict(names=["lucene"] + list(panel["scores"]), queries=rows)


def source_hashes():
    folder = Path(__file__).parent
    files = [
        "assemble",
        "io",
        "policy",
        "matrix",
        "freeze",
        "index",
        "learn_pool",
        "pools",
        "predict",
        "shared",
        "manual",
        "decoder",
        "mine",
        "matched",
        "train",
        "ask",
        "qqp",
        "retriever",
        "split",
        "objectives",
        "diagnose",
        "provenance",
    ]
    return {n: digest(folder / (n + ".py")) for n in files}


def proof(folder, mode):
    names = [
        "split.json",
        "pool-dev.json",
        "joint-dev.json",
        "old-audit.json",
        "factorial.json.gz",
        "initialization.json",
        "development-lists.json.gz",
        "mining-evidence.json.gz",
        "training.json",
        "curves.json.gz",
        "cost.json",
        "ask-mining.json",
        "ask-audit.json",
        "manual.json.gz",
        "fitted.json",
        "manual-ranks.json.gz",
    ]
    names += [f"{stage}/{g}.json.gz" for g in GROUPS for stage in ["evidence", "rankings"]]
    proof = {}
    for name in names:
        if mode == "create":
            proof[name] = digest(folder / name)
        else:
            require(digest(folder / name) == mode[name], "Frozen file changed: " + name)
    return proof


def freeze(folder):
    splits = read(folder / "split.json")["groups"]
    labels = read(REPO / "reports/24-cqa/judgments.json")["positives"]
    dev = {}
    for g, s in splits.items():
        rows = read(folder / "evidence" / (g + ".json.gz"))
        dev.update({g + "/" + q: rows[q] for q in s["dev"]})
    trained = fit(dev, labels)
    write(folder / "fitted.json", trained)
    print("Front", trained["config"]["front"], "Reader", trained["config"]["reader"], flush=True)
    for g, s in splits.items():
        rows = read(folder / "evidence" / (g + ".json.gz"))
        pred = predict_forum({q: rows[q] for q in s["test"]}, trained)
        write(folder / "rankings" / (g + ".json.gz"), pred)
        print(g, len(pred["queries"]), len(pred["names"]), flush=True)
    write(folder / "manual-ranks.json.gz", manual(read(folder / "manual.json.gz")))
    files = proof(folder, "create")
    snapshot = dict(
        primary=["mix-pool-title-masked-42", "prior_anchor"],
        mechanism="pooled metric differences of masked vs point, seeds 42, 137, 2026",
        source=source_hashes(),
        files=files,
    )
    write(folder / "frozen.json", snapshot)
    print("Freeze SHA256", digest(folder / "frozen.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    a = p.parse_args()
    freeze(a.root / OUT / RELEASE)
