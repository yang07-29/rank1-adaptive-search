"""Generate and check all unseen-domain rankings without accessing test labels."""
import argparse
from pathlib import Path
import sys
import math

import numpy as np

from cqa_setup import BASE, FOLDER, GROUPS, MANIFEST, N, TASK, require, save, selection
from evaluate import digest, read_json
from fusion import BASIC, FITTED, context, rank_ten
from live_index import RULES
from live_search import bundle, gate
from partial_rank import admission, inputs, ranked
from cqa_forward import BATCH, CAP, PARTS, read_calls
from replay_ten import check_scores

POLICIES = BASIC + FITTED
CONTROLS = ("rrf", "retrieval_only", "bge_only", "anchor_zero", "static_zero", "context_zero")
ALL = POLICIES + CONTROLS
FILES = ("docs/cqa-protocol.md", "assets/cqadupstack.json", "reports/23-fusion/model.json",
         "reports/17-partial/student.json", "reports/11-pairwise/model.json",
         "reports/06-fiqa-rrf-bf16/config.json", "scripts/fusion.py", "scripts/partial_rank.py",
         "scripts/cqa_setup.py", "scripts/cqa_retrieve.py", "scripts/cqa_predict.py",
         "train_ext/cqa_forward.py", "scripts/hybrid.py", "scripts/live_index.py",
         "train_ext/train_lora.py", "train_ext/score_labels.py")


def evidence(folder):
    chosen = selection(folder)
    bge = read_json(BASE/"reports/02-fiqa-hybrid/config.json")
    manifest = read_json(MANIFEST)
    result, totals = {}, {k:0 for k in ("calls","batches","useful_tokens","padded_slots","warmup_pairs")}
    totals["truncated"] = 0
    seen = set()
    for i in range(PARTS):
        meta = read_json(folder/"telemetry"/f"{i}.json")
        groups = GROUPS[i::PARTS]
        require(tuple(meta["groups"]) == groups and meta["part"] == i and
                meta["calls"] == 2*N*10 and meta["batch"] == BATCH and
                meta["batches"]*BATCH == meta["calls"] and meta["warmup_pairs"] == 0 and
                meta["device"] == "cpu" and meta["dtype"] == "float32" and
                meta["answer_ids"] == [895,830] and meta["task"] == TASK and meta["max_length"] == CAP and
                meta["source_sha256"] == digest(BASE/"train_ext/cqa_forward.py") and
                meta["model_config_sha256"] == digest(BASE/"reports/06-fiqa-rrf-bf16/config.json") and
                0 < meta["useful_tokens"] <= meta["padded_slots"] and meta["seconds"] > 0, "Wrong scoring shard")
        for key in ("calls","batches","useful_tokens","padded_slots","warmup_pairs"):
            totals[key] += meta[key]
        totals["truncated"] += len(meta["clipped"])
        for g in groups:
            require(g not in seen, "Duplicate forum")
            seen.add(g)
            source, fp = folder/"retrieval"/(g+".json"), folder/"scores"/(g+".json")
            require(meta["retrieval"][g] == digest(source) and meta["scores"][g] == digest(fp), "Trace changed")
            meta_g = read_json(source)
            corpus = next(f for f in manifest[g]["files"] if f["name"] == "corpus.jsonl")
            require(meta_g["rules"] == RULES and meta_g["model_sha256"] == bge["model_sha256"]
                    and meta_g["corpus_sha256"] == corpus["lfs_sha256"], "Different retrieval protocol")
            scores, calls = read_json(fp), read_calls(folder, g)
            check_scores(calls, scores)
            for q in chosen[g]:
                result[g+"/"+q] = meta_g["queries"][q], scores[q]
    require(seen == set(GROUPS) and len(result) == 648 and totals["calls"] == 6480, "Incomplete experiment")
    return result, totals


def fingerprints(folder):
    local = ["selection.json"] + [f"{d}/{g}.json" for d in ("retrieval","scores") for g in GROUPS]
    local += [f"telemetry/{i}.json" for i in range(PARTS)]
    return {p:digest(BASE/p) for p in FILES}, {p:digest(folder/p) for p in local}


def rankings(folder):
    data, totals = evidence(folder)
    w, retrieval, nets = bundle(BASE/"reports")
    fitted = gate(BASE/"reports")
    result = {}
    for key in sorted(data):
        row, observed = data[key]
        ids = list(row["positions"])
        x = inputs(row["positions"], row["evidence"])
        methods = rank_ten(ids, x, row["called"], observed, w, nets, fitted)
        order = {p:o for p,(o,_) in methods.items()}
        weights = {p:v for p,(_,v) in methods.items()}
        order["rrf"] = ids
        # Full underlying admission order is available without Qwen.
        order["retrieval_only"] = admission(ids, x, retrieval, 20)
        order["bge_only"] = ranked(ids, x[:,1])
        for policy in ("anchor","static","context"):
            coeff = weights[policy]
            order[policy+"_zero"] = ranked(ids, [math.fsum(a*b for a,b in zip(v,coeff,strict=True))
                                                 for v in x[:,:3]])
        raw = (context(x) - fitted["mean"])/fitted["scale"]
        result[key] = dict(called=row["called"], order=order, weights=weights,
                           clipped_context=[int(i) for i in np.flatnonzero(abs(raw)>4)])
    return result, totals


def predict(folder):
    out, totals = rankings(folder)
    path = folder/"predictions.json"
    save(path, out)
    code, inputs_ = fingerprints(folder)
    snap = dict(primary="context:static", queries=len(out), **totals, files=code, inputs=inputs_,
                python=sys.version.split()[0],numpy=np.__version__,predictions_sha256=digest(path))
    save(folder/"frozen.json", snap)
    print("Frozen before evaluation", snap["predictions_sha256"], totals)


def frozen(folder, expected):
    snap = read_json(folder/"frozen.json")
    path = folder/"predictions.json"
    require(snap["predictions_sha256"] == expected == digest(path), "Prediction fingerprint mismatch")
    require(fingerprints(folder) == (snap["files"],snap["inputs"]), "Code or input changed")
    rows = read_json(path)
    data, totals = evidence(folder)
    require(rows.keys() == data.keys() and all(snap[k] == v for k,v in totals.items()), "Missing records")
    for key, row in rows.items():
        source,_ = data[key]
        ids = list(source["positions"])
        require(row["called"] == source["called"] == row["order"]["retrieval_only"][:10] and
                ids == row["order"]["rrf"] and set(row["order"]) == set(ALL) and
                set(row["weights"]) == set(POLICIES) and
                all(sorted(seq)==sorted(ids) for seq in row["order"].values()), "Changed pool or call plan")
    return rows


def verify(folder):
    saved = frozen(folder, read_json(folder/"frozen.json")["predictions_sha256"])
    replay, _ = rankings(folder)
    for q, r in replay.items():
        prior = saved[q]
        require(r["order"] == prior["order"] and r["called"] == prior["called"] and
                r["clipped_context"] == prior["clipped_context"] and
                all(np.allclose(r["weights"][k], prior["weights"][k], rtol=0, atol=1e-12)
                    for k in POLICIES), "Replay drift: "+q)
    print("Verified",len(saved),"queries,",len(saved)*len(ALL),"orders and all shared inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["predict","verify"])
    p.add_argument("--folder", type=Path, default=BASE/"reports"/FOLDER)
    a = p.parse_args()
    (predict if a.stage == "predict" else verify)(a.folder)
