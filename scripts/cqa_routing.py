"""Within-forum routing diagnostic using frozen evidence, no new Qwen calls."""
import argparse
from pathlib import Path
from statistics import fmean
import numpy as np

from cqa_evaluate import A, B, close, interval
from cqa_predict import BASE, FOLDER, evidence, frozen
from cqa_setup import GROUPS, N, require, save
from evaluate import digest, metrics, read_json
from live_search import bundle
from pairwise_rank import NAMES
from partial_rank import combine, expected_features, inputs, observe, posterior

REPS, SEED = 10000, 314159


def decompose(matrix, static, shared):
    m = np.asarray(matrix,dtype=np.float64)
    n = len(m)
    require(n>=2 and m.shape==(n,n) and np.isfinite(m).all() and len(static)==len(shared)==n,
            "Need one full square assignment matrix")
    dynamic = fmean(m.diagonal())
    expected = fmean(m.ravel())
    same = fmean(static)
    return dict(static=same,context=dynamic,uniform_reassignment=expected,
                excluding_diagonal=fmean(m[~np.eye(n,dtype=bool)]),forum_mean_weights=fmean(shared),
                context_minus_static=dynamic-same,assignment=dynamic-expected,
                weight_set=expected-same)


def reassign(matrices, actual, reps=REPS):
    """Independent permutations within each forum. The diagonal is one possible assignment."""
    rng = np.random.default_rng(SEED)
    draws = np.zeros(reps)
    for m in matrices:
        n=len(m)
        cols = rng.permuted(np.broadcast_to(np.arange(n),(reps,n)),axis=1)
        draws += m[np.arange(n),cols].mean(1)/len(matrices)
    return dict(permutations=reps,seed=SEED,reassignment_interval=interval(draws),
                fraction_at_least_actual=float((draws>=actual-1e-12).mean()),
                simulation_mean=float(draws.mean()))


def score(folder):
    primary=read_json(folder/"metrics.json")
    rows=frozen(folder,primary["predictions_sha256"])
    require(digest(folder/"judgments.json")==primary["judgments_sha256"],"Different judgments")
    truth=read_json(folder/"judgments.json")["positives"]
    data,_=evidence(folder)
    weights,_,nets=bundle(BASE/"reports")
    forums, matrices, details = {}, [], {}
    for g in GROUPS:
        keys = sorted(k for k in rows if k.startswith(g+"/"))
        coeff = np.asarray([rows[k]["weights"][B] for k in keys])
        require(coeff.shape==(N,3),"Incomplete weight table")
        alternatives = [{**weights,**dict(zip(NAMES[:3],v,strict=True))} for v in [*coeff,coeff.mean(0)]]
        m, static, mean = np.zeros((N,N)), [], []
        for i,k in enumerate(keys):
            item, obs = data[k]
            ids = list(item["positions"])
            x=inputs(item["positions"],item["evidence"])
            visible=observe(ids,item["called"],obs.__getitem__)
            dist=posterior(x,visible,nets).mean(0)
            common=expected_features(ids,visible,dist)
            orders=[combine(ids,x,w,common) for w in alternatives]
            require(orders[i]==rows[k]["order"][B],"Diagonal mismatch: "+k)
            vals=[metrics(order,truth[k])["ndcg@10"] for order in orders]
            static.append(metrics(rows[k]["order"][A],truth[k])["ndcg@10"])
            m[i]=vals[:N]
            mean.append(vals[-1])
        info=decompose(m,static,mean)
        require(abs(info["context_minus_static"]-primary["forums"][g]["delta"])<1e-12,"Wrong delta")
        forums[g]=info
        matrices.append(m)
        details[g]=dict(ids=keys,matrix=m.tolist(),static=static,forum_mean_weights=mean)
    total={k:fmean(p[k] for p in forums.values()) for k in forums[GROUPS[0]]}
    require(abs(total["context_minus_static"]-primary["primary"]["delta"])<1e-12,"Different headline")
    stats=dict(overall=total,forums=forums,assignment_positive_forums=sum(v["assignment"]>0
               for v in forums.values()),reassignment=reassign(matrices,total["context"]),
               primary_sha256=digest(folder/"metrics.json"),
               plan_sha256=digest(BASE/"docs/cqa-routing-plan.md"),cells=sum(m.size for m in matrices))
    return stats,details


def main(stage,folder):
    report,detail=score(folder)
    for name,obj in [("assignment.json",detail),("routing.json",report)]:
        if stage=="build":
            save(folder/name,obj)
        require(close(read_json(folder/name),obj),"Changed "+name)
    print(report["overall"])
    print(report["reassignment"])
    print("Verified",report["cells"],"cells across",len(report["forums"]),"forums")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["build","verify"])
    p.add_argument("--folder",type=Path,default=BASE/"reports"/FOLDER)
    a=p.parse_args()
    main(a.stage,a.folder)
