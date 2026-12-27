"""Follow a positive and a rival through the *same* two-stage ranking pipeline."""
import argparse
from collections import Counter
from math import fsum
import numpy as np

from cqa_audit import FOLDER, audit, need, read
from cqa_predict import BASE, evidence
from fusion import COLUMNS, context
from live_search import bundle, gate
from pairwise_rank import NAMES
from partial_rank import expected_features, inputs, observe, posterior, ranked

POLICIES = ("static", "context")


def partition(rows, truth):
    """Count queries (not documents). Labels are consulted only after ranking."""
    result = Counter()
    for q, record in rows.items():
        rel = set(truth[q])
        pools = record["order"]
        if not rel.intersection(pools["rrf"]):
            result["uncovered"] += 1
        elif rel.intersection(record["called"]):
            result["observed_positive"] += 1
        else:
            result["unobserved_only"] += 1
        bits = ["1" if rel.intersection(pools[k][:10]) else "0" for k in POLICIES]
        result["hit10_" + "".join(bits)] += 1
        result["same_order"] += int(pools["static"] == pools["context"])
        result["same_head"] += int(pools["static"][:10] == pools["context"][:10])
    return dict(sorted(result.items()))


def explain(key, docs, folder=FOLDER):
    audit(folder)
    rows = read(folder / "predictions.json")
    truth = read(folder / "judgments.json")["positives"]
    need(key in rows and len(docs) == len(set(docs)) == 2, "unknown query or duplicate docs")
    data, _ = evidence(folder)
    rec, obs = data[key]
    ids = list(rec["positions"])
    need(set(docs) <= set(ids), "document outside top 20")
    w, _, nets = bundle(BASE/"reports")
    x = inputs(rec["positions"], rec["evidence"])
    visible = observe(ids, rec["called"], obs.__getitem__)
    pmf = posterior(x, visible, nets).mean(0)
    common = expected_features(ids, visible, pmf)
    features = np.column_stack((x[:, :3], *common))
    trained = gate(BASE/"reports")
    z = (context(x) - trained["mean"]) / trained["scale"]
    print("Coverage and hit@10 (bit order static, context)", partition(rows, truth))
    print(key, "positives", list(truth[key]), "unclipped z", dict(zip(COLUMNS, z.round(3).tolist())))
    print("Contribution order", ", ".join(NAMES))
    table = {}
    for method in POLICIES:
        weights = [*rows[key]["weights"][method], *(w[k] for k in NAMES[3:])]
        parts = features * np.array(weights)
        scores = [fsum(v) for v in parts]
        order = ranked(ids, scores)
        need(order == rows[key]["order"][method], key)
        print(method, "weights", [round(v, 6) for v in weights])
        for doc in docs:
            i = ids.index(doc)
            print(" ", doc, "BM25/BGE ranks", rec["positions"][doc], "RRF", i + 1,
                  "read" if doc in obs else "estimated", "parts", parts[i].round(6).tolist(),
                  "total", round(scores[i], 6), "rank", order.index(doc)+1)
        diff = parts[ids.index(docs[0])] - parts[ids.index(docs[1])]
        print(" ", docs[0], "minus", docs[1], "margin", round(fsum(diff), 6),
              "contributions", diff.round(6).tolist())
        table[method] = diff
    change = table["context"]-table["static"]
    need(list(change[3:]) == [0, 0], "different classification evidence")
    print("Margin movement", round(fsum(change), 6), "by feature", change.round(6).tolist())
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="e.g. mathematica/15734")
    parser.add_argument("docs", nargs=2, help="two IDs in the pool, in subtraction order")
    a = parser.parse_args()
    explain(a.query, a.docs)
