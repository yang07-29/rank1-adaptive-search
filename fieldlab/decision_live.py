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


class ReadSession:
    """Use the same two real passes for non-interactive service and the pauseable inspector."""

    def __init__(self, items, reader, cfg, model, arm="decision_dp"):
        require(len(items) > 0 and arm in HEADS, "Missing batch or decision rule")
        require(len({x["key"] for x in items}) == len(items), "Duplicate batch keys")
        self.items, self.reader, self.cfg = items, reader, cfg
        self.records = [{} for _ in items]
        self.closed = False
        self.first = self._read([2] * len(items))
        require(self.first == 2 * len(items), "Incorrect initial call count")
        start = perf_counter()
        self.probes = [
            probe(
                x["key"],
                x["front"],
                x["order"],
                x["fields"],
                x["cheap"],
                [len(x["ids"][d]) for d in x["front"][:10]],
                known.__getitem__,
            )
            for x, known in zip(items, self.records, strict=True)
        ]
        self.plans = allocate(self.probes, model)
        self.counts = tuple(self.plans[o.key]["counts"][arm] for o in self.probes)
        self.latency = (perf_counter() - start) * 1000
        require(sum(self.counts) == 6 * len(items), "Incorrect total before expansion")

    def _read(self, targets):
        work = []
        for i, (item, count) in enumerate(zip(self.items, targets, strict=True)):
            take = item["front"][len(self.records[i]) : count]
            work.extend((i, d, item["ids"][d]) for d in take)
        if not work:
            return 0
        values = self.reader([row for _, _, row in work])
        require(len(work) == len(values) and np.isfinite(values).all(), "Incomplete forward pass")
        for (i, d, _), margin in zip(work, values, strict=True):
            require(d not in self.records[i], "Read the same pair twice")
            self.records[i][d] = float(margin)
        return len(work)

    def expand(self):
        require(not self.closed, "This batch was already consumed")
        self.closed = True
        more = self._read(self.counts)
        require(more == 4 * len(self.items), "Physical call barrier failed")
        output = []
        for p, count, rs in zip(self.probes, self.counts, self.records, strict=True):
            require(list(rs) == list(p.order[:count]), "Read unallocated input")
            ranking = finish(p, count, self.cfg["weight"], rs.__getitem__)
            output.append(dict(ids=ranking, bill=count, observed=rs, tokens=sum(p.lengths[:count])))
        return output, [self.first, more], self.latency


def invoke(items, reader, cfg, model, arm="decision_dp"):
    return ReadSession(items, reader, cfg, model, arm).expand()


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
    for row, item in zip(rows, items, strict=True):
        row["initial"] = item["order"]
    return rows, cost


def serve(engine, texts, model, limit):
    """Use the same HTTP schema and three-phase clock as Search.rank."""
    answers, cost = rank(engine, texts, model, "decision_dp")
    results = []
    for row in answers:
        hits = [
            dict(
                id=d,
                title=engine.data.titles[d],
                rank=i + 1,
                initial_rank=row["initial"].index(d) + 1,
                read=d in row["observed"],
            )
            for i, d in enumerate(row["ids"][:limit])
        ]
        results.append(dict(hits=hits, reader_calls=row["bill"], reader_tokens=row["tokens"]))
    return dict(
        forum=engine.data.forum,
        policy="decision_dp",
        results=results,
        cost={
            k: cost[k]
            for k in ("front_pairs", "front_tokens", "passes", "reader_pairs", "reader_tokens")
        },
        milliseconds=dict(
            retrieve=cost["retrieve_ms"],
            prepare=cost["prepare_ms"],
            reader=cost["read_and_plan_ms"],
            total=cost["total_ms"],
        ),
    )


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
