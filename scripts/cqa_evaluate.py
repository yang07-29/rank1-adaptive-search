"""Read pinned qrels only after validating a previously saved prediction digest."""
import argparse
import csv
import io
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from cqa_predict import ALL, BASE, FOLDER, frozen
from cqa_setup import GROUPS, N, file_for, require, save
from evaluate import digest, metrics, read_json

EPS = 1e-12
REPS = 10000
SEED = 42
COLUMNS = ("ndcg@10", "mrr@10", "recall@10", "top1")
A, B = "static", "context"


def labels(root, folder):
    proof, result = {}, {}
    for group in GROUPS:
        source = file_for(root, group, "qrels/test.tsv")
        wanted = read_json(folder/"selection.json")["groups"][group]["selected"]
        table = {qid:{} for qid in wanted}
        repeated = 0
        with source.open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream, delimiter="\t"):
                qid, did, grade = r["query-id"], r["corpus-id"], float(r["score"])
                require(qid and did and math.isfinite(grade) and grade.is_integer(), "Invalid judgment")
                if qid in table:
                    if did in table[qid]:
                        require(table[qid][did] == grade, "Conflicting duplicate")
                        repeated += 1
                    table[qid][did] = int(grade)
        proof[group] = dict(source_sha256=digest(source), repeated=repeated)
        for qid, pairs in table.items():
            active = {d:v for d,v in pairs.items() if v > 0}
            require(active and qid not in active, "Missing or self-positive: "+group+"/"+qid)
            result[group+"/"+qid] = active
    return dict(files=proof, positives=result)


def interval(samples):
    return np.quantile(samples, [.025,.975], method="linear").tolist()


def verdict(means, low):
    means = np.asarray(means, dtype=float)
    require(means.shape == (12,) and np.isfinite(means).all() and np.isfinite(low), "Expected twelve forums")
    loo = [fmean(np.delete(means, i)) for i in range(len(means))]
    checks = dict(lower_above_zero=bool(low > 0),
                  at_least_eight=bool((means > 0).sum() >= 8),
                  all_leave_one_out=bool(min(loo) > 0))
    return dict(checks=checks, stable=all(checks.values()), positive=int((means > 0).sum()),
                leave_one_out=dict(zip(GROUPS, loo, strict=True)))


def uncertainty(deltas, reps=REPS, seed=SEED):
    a = np.array(deltas, dtype=np.float64)
    require(a.shape == (len(GROUPS),N) and np.isfinite(a).all(), "Unbalanced data")
    rng = np.random.default_rng(seed)
    draws = np.zeros(reps)
    for group in a:
        draws += group[rng.integers(N, size=(reps,N))].mean(1)/len(a)
    band = interval(draws)
    means = np.array([fmean(group) for group in a])
    boot = means[rng.integers(len(a), size=(reps,len(a)))].mean(1)
    return dict(contrast="context - static", delta=fmean(means), stratified_ci=band,
                forum_resample_ci=interval(boot), seed=seed, replicates=reps, **verdict(means,band[0]))


def compare(delta):
    return {k:sum(int(p(v)) for v in delta) for k,p in [
        ("wins",lambda x:x>EPS), ("ties",lambda x:abs(x)<=EPS), ("losses",lambda x:x<-EPS)]}


def measurement(row, rel):
    scores = {p:metrics(row["order"][p], rel) for p in ALL}
    for item in scores.values():
        item["top1"] = int(item["first_rank"] == 1)
    return scores


def summary(rows, truth):
    require(set(rows) == set(truth) and len(rows) == len(GROUPS)*N, "Wrong judgment coverage")
    groups = {g:sorted(k for k in rows if k.startswith(g+"/")) for g in GROUPS}
    keys = [k for ks in groups.values() for k in ks]
    require(len(keys) == len(rows) and all(len(ks) == N for ks in groups.values()), "Missing forum")
    detail = {k:measurement(rows[k], truth[k]) for k in keys}
    d = {k:detail[k][B]["ndcg@10"]-detail[k][A]["ndcg@10"] for k in keys}
    top = {k:int(rows[k]["order"][A][0] != rows[k]["order"][B][0]) for k in keys}
    clip = {k:int(bool(rows[k]["clipped_context"])) for k in keys}

    def average(ks):
        return {p:{c:fmean(detail[k][p][c] for k in ks) for c in COLUMNS} for p in ALL}

    def totals(ks):
        return dict(n=len(ks),delta=fmean(d[k] for k in ks),**compare([d[k] for k in ks]),
                    top_changed=sum(top[k] for k in ks),clipped=sum(clip[k] for k in ks),
                    no_candidate=sum(1-detail[k][A]["candidate_hit"] for k in ks),
                    static_first=sum(detail[k][A]["top1"] for k in ks),
                    context_first=sum(detail[k][B]["top1"] for k in ks),
                    top_won=sum(detail[k][B]["top1"]>detail[k][A]["top1"] for k in ks),
                    top_lost=sum(detail[k][B]["top1"]<detail[k][A]["top1"] for k in ks))

    stats = uncertainty([[d[k] for k in ks] for ks in groups.values()])
    diag = {name:totals(ks) for name,ks in [
        ("clipped",[k for k in keys if clip[k]]), ("unclipped",[k for k in keys if not clip[k]]),
        ("both_top_equal",[k for k in keys if not top[k]]), ("top_changed",[k for k in keys if top[k]])] if ks}
    report = dict(primary=stats,overall=totals(keys),scores=average(keys),
                  candidate={name:fmean(detail[k][A][name] for k in keys)
                             for name in ["candidate_recall","candidate_hit","oracle_ndcg@10"]},
                  forums={g:dict(**totals(ks),scores=average(ks)) for g,ks in groups.items()},
                  diagnostic=diag)
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(["forum","qid","relevant","in_pool","static","context","delta",
                     "static_rank","context_rank","top_changed","clipped","static_bge","context_bge"])
    for k in keys:
        m = detail[k]
        writer.writerow([*k.split("/"),len(truth[k]),len(set(truth[k]) & set(rows[k]["order"][A])),
                         m[A]["ndcg@10"],m[B]["ndcg@10"],d[k],m[A]["first_rank"],m[B]["first_rank"],
                         top[k],clip[k],rows[k]["weights"][A][1],rows[k]["weights"][B][1]])
    return report, buf.getvalue()


def close(a,b):
    if type(a) is not type(b):
        return False
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b,strict=True))
    if isinstance(a,float):
        return abs(a-b)<1e-12
    return a==b


def main(stage, root, folder, expected):
    if stage == "evaluate":
        require(expected and len(expected)==64, "Provide the previously published prediction digest")
    else:
        expected = read_json(folder/"frozen.json")["predictions_sha256"]
    rows = frozen(folder, expected)
    path = folder/"judgments.json"
    if stage == "evaluate":
        save(path,labels(root,folder))
    judg = read_json(path)
    require(set(judg["files"])==set(GROUPS) and all(rels and all(type(v) is int and v>0
            for v in rels.values()) for rels in judg["positives"].values()), "Invalid positives")
    report, data = summary(rows,judg["positives"])
    report.update(predictions_sha256=expected,judgments_sha256=digest(path))
    target = folder/"paired.csv"
    if stage == "evaluate":
        if target.is_file():
            require(target.read_bytes()==data.encode("utf8"), "Refuse to overwrite paired.csv")
        else:
            target.write_bytes(data.encode("utf8"))
        save(folder/"metrics.json",report)
    require(close(report,read_json(folder/"metrics.json")), "Different evaluation")
    saved = list(csv.reader(io.StringIO(target.read_text(encoding="utf8"))))
    replay = list(csv.reader(io.StringIO(data)))
    require(len(replay)==len(saved) and replay[0]==saved[0],"Wrong CSV")
    for r,s in zip(replay[1:],saved[1:],strict=True):
        require(len(r)==len(s) and all(u==v or (i in (4,5,6,11,12) and abs(float(u)-float(v))<1e-12)
                                       for i,(u,v) in enumerate(zip(r,s,strict=True))),"CSV mismatch")
    print(report["overall"])
    print(report["primary"])
    print("Evaluation verified",expected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["evaluate","verify"])
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--folder",type=Path,default=BASE/"reports"/FOLDER)
    p.add_argument("--expected-sha256")
    a = p.parse_args()
    main(a.stage,a.root,a.folder,a.expected_sha256)
