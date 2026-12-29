"""A physical two-pass reader with a hard batch cap. Never open cached scores or judgments."""

import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from .decision import allocate, HEADS
from .io import GROUPS, OUT, read, require, selected, questions, write
from .policy import finish, probe
from .runtime import Search, budgeted_read


def invoke(items, reader, cfg, model, arm="decision_dp"):
    require(len(items) > 0 and arm in HEADS, "Missing batch or decision rule")
    records = [{} for _ in items]

    def process(targets):
        work = []
        for i, (item, count) in enumerate(zip(items, targets, strict=True)):
            take = item["front"][len(records[i]) : count]
            work.extend((i, d, item["ids"][d]) for d in take)
        if not work:
            return 0
        values = reader([row for _, _, row in work])
        require(len(work) == len(values) and np.isfinite(values).all(), "Incomplete forward pass")
        for (i, d, _), margin in zip(work, values, strict=True):
            require(d not in records[i], "Read the same pair twice")
            records[i][d] = float(margin)
        return len(work)

    first = process([2] * len(items))
    start = perf_counter()
    probes = [
        probe(
            x["key"],
            x["front"],
            x["order"],
            x["fields"],
            x["cheap"],
            [len(x["ids"][d]) for d in x["front"][:10]],
            known.__getitem__,
        )
        for x, known in zip(items, records, strict=True)
    ]
    plans = allocate(probes, model)
    counts = [plans[o.key]["counts"][arm] for o in probes]
    latency = (perf_counter() - start) * 1000
    more = process(counts)
    require(first == 2 * len(items) and more == 4 * len(items), "Physical call barrier failed")
    output = []
    for p, count, rs in zip(probes, counts, records, strict=True):
        require(list(rs) == list(p.order[:count]), "Read unallocated input")
        ranking = finish(p, count, cfg["weight"], rs.__getitem__)
        output.append(dict(ids=ranking, bill=count, observed=rs, tokens=sum(p.lengths[:count])))
    return output, [first, more], latency


def rank(engine, texts, model, arm, keys=None):
    require(1 <= len(texts) <= 1024 and engine.cfg is not None, "Invalid live operation")
    start = perf_counter()
    docs = engine.retrieve(texts, exclude=keys)
    retrieved = perf_counter()
    items, front = engine.front(texts, docs)
    if keys is not None:
        for x, q in zip(items, keys, strict=True):
            x["key"] = q
    engine.tokenize(texts, items)
    ready = perf_counter()
    if arm == "fixed6":
        rows, passes = budgeted_read(items, engine.reader, arm, engine.cfg)
        plan_ms = 0.0
    else:
        rows, passes, plan_ms = invoke(items, engine.reader, engine.cfg, model, arm)
    stop = perf_counter()
    n = len(rows)
    require(n == len(texts) and sum(passes) == 6 * n, "Different cost")
    cost = dict(
        queries=n,
        passes=passes,
        reader_pairs=sum(passes),
        reader_tokens=sum(r["tokens"] for r in rows),
        front_pairs=front["pairs"],
        front_tokens=front["tokens"],
        depths=[sum(r["bill"] == k for r in rows) for k in (2, 4, 6, 8, 10)],
        retrieve_ms=1000 * (retrieved - start),
        prepare_ms=1000 * (ready - retrieved),
        plan_all_variants_ms=plan_ms,
        read_and_plan_ms=1000 * (stop - ready),
        total_ms=1000 * (stop - start),
    )
    return rows, cost


def benchmark(root, folder):
    import torch

    engine = Search(root, "cuda", release=folder).open("unix")
    model = read(folder / "decision-model.json")
    cfg = selected(root)
    q = cfg["unix"]["dev"][:3]
    texts = questions(root, "unix")
    rng = random.Random(42)
    arms = ["fixed6", "decision_dp"]
    for k in arms:
        rank(engine, [texts[i] for i in q], model, k, q)
    data = []
    for g in GROUPS:
        engine.open(g)
        docs = questions(root, g)
        ids = cfg[g]["test"][:24]
        examples = [docs[k] for k in ids]
        rng.shuffle(arms)
        times = {}
        for k in arms:
            _, times[k] = rank(engine, examples, model, k, ids)
        require(
            times["decision_dp"]["front_tokens"] == times["fixed6"]["front_tokens"],
            "Changed front-end work",
        )
        data.append(dict(forum=g, keys=ids, first=arms[0], times=times))
        print(g, *(round(times[m]["total_ms"]) for m in ("fixed6", "decision_dp")), flush=True)
    summary = {}
    for k in arms:
        events = [r["times"][k] for r in data]
        summary[k] = dict(
            reader_pairs=sum(x["reader_pairs"] for x in events),
            reader_tokens=sum(x["reader_tokens"] for x in events),
            front_pairs=sum(x["front_pairs"] for x in events),
            front_tokens=sum(x["front_tokens"] for x in events),
            median_total_ms=float(np.median([x["total_ms"] for x in events])),
            mean_total_ms=float(np.mean([x["total_ms"] for x in events])),
            median_plan_ms=float(np.median([x["plan_all_variants_ms"] for x in events])),
        )
    write(
        folder / "decision-live.json",
        dict(
            device=torch.cuda.get_device_name(), torch=torch.__version__, summary=summary, batches=data
        ),
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--release", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--benchmark", action="store_true")
    group.add_argument("--questions", nargs="+")
    p.add_argument("--forum", choices=GROUPS, default="unix")
    p.add_argument("--policy", choices=(*HEADS, "fixed6"), default="decision_dp")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    release = args.release or args.root / OUT / "release"
    if args.benchmark:
        benchmark(args.root, release)
    else:
        require(all(0 < len(s.strip()) <= 300 for s in args.questions), "Invalid question length")
        engine = Search(args.root, args.device, release=release).open(args.forum)
        rows, cost = rank(engine, args.questions, read(release / "decision-model.json"), args.policy)
        answer = [
            dict(question=q, count=r["bill"], results=[engine.data.titles[d] for d in r["ids"][:3]])
            for q, r in zip(args.questions, rows, strict=True)
        ]
        print(json.dumps(dict(results=answer, cost=cost), ensure_ascii=False))
