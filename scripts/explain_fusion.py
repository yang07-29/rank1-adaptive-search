"""Reconstruct the ranking and show how the retrieval terms move a document."""
import argparse
from pathlib import Path

import numpy as np

from evaluate import digest, read_json
from fusion import rank_ten
from pairwise_rank import NAMES
from partial_rank import check, inputs, observe
from run_fusion import BASE, POLICIES, checked_rows, plan_for, ten_scores
from run_partial import resources


def explain(root, source, q):
    folder = root/"23-fusion"/source
    frozen, rows = checked_rows(root, folder, read_json(folder/"frozen.json")["predictions_sha256"])
    check(q in rows, "Unknown FiQA query")
    path = root/"21-ten-forward/scores.json" if source == "fresh" else None
    scores, sha = ten_scores(root, plan_for(root), path)
    model = root/"23-fusion/model.json"
    check(sha == frozen["scores_sha256"] and digest(model) == frozen["model_sha256"], "Source changed")
    pos, raw, w, _, _, nets = resources(root, root/"17-partial")
    x, ids = inputs(pos[q], raw[q]), list(pos[q])
    called = rows[q]["called"]
    visible = observe(ids, called, scores[q].__getitem__)
    replay = rank_ten(ids, x, called, scores[q], w, nets, read_json(model))
    for name, (order, coeff) in replay.items():
        check(order == rows[q]["order"][name] and np.allclose(coeff, rows[q]["weights"][name],
              atol=1e-10, rtol=0), "Different ranking or weights")
    print(q, frozen["source"], " | 10 measured pairs. '-' = estimated, no extra Qwen call.")
    print("Policy      BM25      BGE      RRF    (classifier terms unchanged)")
    for name, (_, coeff) in replay.items():
        print(f"{name:10}", *(f"{v:8.5f}" for v in coeff))
    print("docid      Qwen    oldRet   newRet", *(f"{n:>9}" for n in POLICIES))
    old, new = [x[:, :3] @ replay[n][1] for n in ("original", "anchor")]
    for d in replay["anchor"][0]:
        i = ids.index(d)
        score = "-" if np.isnan(visible[i]) else f"{visible[i]:.5f}"
        print(f"{d:<8} {score:>7} {old[i]:8.4f} {new[i]:8.4f}",
              *(f"{replay[n][0].index(d)+1:9}" for n in POLICIES))
    print("oldRet/newRet = retrieval terms only. Ranks use all five terms.")
    print("Fixed", {k: w[k] for k in NAMES[3:]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qid", required=True)
    p.add_argument("--source", choices=("archive", "fresh"), default="archive")
    p.add_argument("--reports", type=Path, default=BASE/"reports")
    a = p.parse_args()
    explain(a.reports, a.source, a.qid)
