"""Rebuild both batch schedules and check first-pass probability, rank and nDCG drift."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train_ext"))
from bench_batches import padded_slots, schedule, selected
from evaluate import digest, metrics, paired_bootstrap, read_json
from pairwise_rank import features, predict
from replay_transfer import reconstruct, require


def check(root):
    folder = root / "14-batches"
    record = read_json(folder / "timing.json")
    arm = record["arms"]
    require(digest(folder/"pairs.jsonl") == record["pairs_sha256"], "Changed pairs")
    require(digest(root/"06-fiqa-rrf-bf16/config.json") == record["config_sha256"], "Config mismatch")
    rows = [json.loads(s) for s in (folder/"pairs.jsonl").read_text().splitlines()]
    lengths = [row["length"] for row in rows]
    require(sum(lengths) == record["useful_tokens"] and len(rows) == record["pairs"], "Token counts")
    orders = reconstruct(root, "fiqa")
    positions = read_json(root/"11-pairwise/fiqa/positions.json")
    # The archived per-query position dict preserves the original hybrid order.
    run = {q: {d: -i for i, d in enumerate(docs)} for q, docs in positions.items()}
    expected = selected(run, record["queries"])
    require(expected == [(r["qid"], r["docid"]) for r in rows], "Sample or order mismatch")
    model = read_json(root/"11-pairwise/model.json")["full"]
    all_scores = {}
    count = record["repeats"]
    require(count % 2 == 0 and record["calls"] == ["original","bucketed","bucketed","original"]*(count//2),
            "Unexpected measurement order")
    for mode, pool in (("original", 0), ("bucketed", record["window"])):
        g = schedule(lengths, record["batch"], pool)
        a = arm[mode]
        require(padded_slots(lengths, g) == a["padded_slots"], "Padded count mismatch")
        require(len(a["seconds"]) == count and min(a["seconds"]) > 0 and
                statistics.median(a["seconds"]) == a["median_seconds"], "Timing mismatch")
        inputs = {}
        for r in rows:
            inputs.setdefault(r["qid"], {})[r["docid"]] = (r[mode],)
        feats = features({q: positions[q] for q in inputs}, inputs)
        all_scores[mode] = predict(feats, model)
    error = sorted(abs(r["original"]-r["bucketed"]) for r in rows)
    top1, top10, low, high = 0, 0, [], []
    for q in sorted(all_scores["original"]):
        ranks = []
        for mode, values in (("original", low), ("bucketed", high)):
            s = all_scores[mode][q]
            order = sorted(s, key=lambda d: (s[d], d), reverse=True)
            ranks.append(order)
            values.append(metrics(order, orders[q][1])["ndcg@10"])
        top1 += ranks[0][0] != ranks[1][0]
        top10 += ranks[0][:10] != ranks[1][:10]
    old, new = [arm[k]["median_seconds"] for k in ("original","bucketed")]
    return dict(scoring_speedup=old/new, padded_slot_reduction=1-arm["bucketed"]["padded_slots"]/arm["original"]["padded_slots"],
                original_pairs_s=len(rows)/old, bucketed_pairs_s=len(rows)/new,
                changed_probabilities=sum(e > 0 for e in error), mean_abs=statistics.mean(error),
                p95_abs=error[math.ceil(len(error)*.95)-1], max_abs=max(error), changed_first=top1,
                changed_ordered_top10=top10, original_ndcg=statistics.fmean(low), bucketed_ndcg=statistics.fmean(high),
                comparison=paired_bootstrap([b-a for a,b in zip(low,high)],5000,42))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    output = json.dumps(check(a.reports), indent=2, allow_nan=False)+"\n"
    if a.out:
        a.out.write_text(output, encoding="utf8", newline="\n")
    print(output, end="")
