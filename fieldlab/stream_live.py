"""Physical single-query interface for an announced stream. Never inspect future queries."""

import argparse
import json
import random
from math import isfinite
from pathlib import Path
from threading import Lock
from time import perf_counter
import numpy as np

from .decision import predict
from .io import GROUPS, OUT, digest, questions, read, require, selected, write
from .policy import finish, probe
from .stream import Ledger, Tariff, WINDOW, arrivals
from .stream_run import PIN, TARIFF


class ReaderWindow:
    """A failed model call terminates the window. Never silently retry paid work."""

    def __init__(self, tariff, size, model, cfg, reader, policy="bellman"):
        self.ledger = Ledger(tariff, size, policy)
        self.model, self.cfg, self.reader = model, cfg, reader
        self.ids = set()
        self.attempted = 0
        self.aborted = False
        self.lock = Lock()

    def one(self, item):
        require(self.lock.acquire(blocking=False), "Window busy")
        try:
            require(
                not self.aborted and self.ledger.left > 0, "Window no longer usable"
            )
            require(item["key"] not in self.ids, "Duplicate arrival")
            self.ids.add(item["key"])
            try:
                return self._accept(item)
            except BaseException:
                # The callback may have consumed work even if no scores came back.
                self.aborted = True
                raise
        finally:
            self.lock.release()

    def _accept(self, item):
        known = {}
        submitted = []
        docs = item["front"]
        require(len(set(docs)) == len(docs) == 20, "Bad candidate set")
        lengths = [len(item["ids"][d]) for d in docs[:10]]
        require(min(lengths) > 0, "Empty sequence")

        def read_to(count):
            targets = docs[len(known) : count]
            if not targets:
                return
            inputs = [item["ids"][d] for d in targets]
            submitted.append(len(inputs))
            self.attempted += len(inputs)
            require(self.attempted <= 6 * len(self.ids), "Credit overrun")
            output = self.reader(inputs)
            require(
                len(output) == len(inputs) and all(isfinite(x) for x in output),
                "Bad reader output",
            )
            known.update((d, float(v)) for d, v in zip(targets, output, strict=True))

        fixed = self.ledger.mode == "fixed6"
        # Let the fixed baseline pay for one six-pair call rather than splitting it artificially.
        read_to(6 if fixed else 2)
        start = perf_counter()
        p = probe(
            item["key"],
            docs,
            item["order"],
            item["fields"],
            item["cheap"],
            lengths,
            known.__getitem__,
        )
        predicted = [0.0] * 5 if fixed else predict([p], self.model)["decision"][0]
        count = self.ledger.commit(predicted)
        plan_ms = (perf_counter() - start) * 1000
        read_to(count)
        require(
            list(known) == list(p.order[:count])
            and self.attempted == self.ledger.pairs,
            "Paid reads do not match the irrevocable plan",
        )
        ranking = finish(p, count, self.cfg["weight"], known.__getitem__)
        return dict(
            ids=ranking,
            read=list(known),
            passes=submitted,
            reader_pairs=count,
            reader_tokens=sum(lengths[:count]),
            balance=2 * self.ledger.credit,
            cumulative=self.ledger.pairs,
            plan_ms=plan_ms,
        )


def start(engine, folder, size, mode="bellman"):
    pin = read(folder / PIN)
    require(
        digest(folder / TARIFF) == pin["files"][TARIFF]
        and digest(folder / "decision-frozen.json") == pin["decision"]
        and digest(folder / "decision-model.json")
        == read(folder / "decision-frozen.json")["files"]["decision-model.json"],
        "Changed model or tariff",
    )
    return ReaderWindow(
        Tariff.load(read(folder / TARIFF)["tariff"]),
        size,
        read(folder / "decision-model.json"),
        engine.cfg,
        engine.reader,
        mode,
    )


def answer(engine, session, text, key=None):
    require(text.strip(), "Empty query")
    tick = perf_counter()
    candidates = engine.retrieve([text], exclude=[key] if key is not None else None)
    ready = perf_counter()
    items, bill = engine.front([text], candidates)
    engine.tokenize([text], items)
    item = items[0]
    item["key"] = key if key is not None else str(len(session.ids))
    prepared = perf_counter()
    result = session.one(item)
    stop = perf_counter()
    return dict(
        **result,
        front_pairs=bill["pairs"],
        front_tokens=bill["tokens"],
        retrieve_ms=1000 * (ready - tick),
        prepare_ms=1000 * (prepared - ready),
        read_ms=1000 * (stop - prepared),
        total_ms=1000 * (stop - tick),
    )


def benchmark(root, folder):
    from .runtime import Search
    import torch

    engine = Search(root, "cuda", release=folder).open("unix")
    cfg = selected(root)
    modes = ["fixed6", "bellman"]
    warm = questions(root, "unix")
    for k in modes:
        window = start(engine, folder, 3, k)
        for q in cfg["unix"]["dev"][:3]:
            answer(engine, window, warm[q], q)
    data = {}
    rng = random.Random(42)
    for g in GROUPS:
        engine.open(g)
        docs = questions(root, g)
        keys = arrivals(42, g, cfg[g]["test"])[:WINDOW]
        sessions = {k: start(engine, folder, len(keys), k) for k in modes}
        examples = []
        for q in keys:
            rng.shuffle(modes)
            pair = {k: answer(engine, sessions[k], docs[q], q) for k in modes}
            require(
                pair["fixed6"]["front_tokens"] == pair["bellman"]["front_tokens"],
                "Different front ends",
            )
            examples.append(dict(qid=q, first=modes[0], results=pair))
        require(
            all(
                s.attempted == 6 * len(keys) and s.ledger.left == 0
                for s in sessions.values()
            ),
            "Open ledger",
        )
        data[g] = examples
        print(g, len(keys), "paired sequential requests", flush=True)
    summary = {}
    for name in modes:
        rows = [r["results"][name] for events in data.values() for r in events]
        summary[name] = dict(
            requests=len(rows),
            passes=sum(len(r["passes"]) for r in rows),
            **{
                key: sum(r[key] for r in rows)
                for key in (
                    "reader_pairs",
                    "reader_tokens",
                    "front_pairs",
                    "front_tokens",
                )
            },
            **{
                key: np.percentile([r[key] for r in rows], [50, 95]).tolist()
                for key in (
                    "retrieve_ms",
                    "prepare_ms",
                    "plan_ms",
                    "read_ms",
                    "total_ms",
                )
            },
        )
    write(
        folder / "stream-live.json",
        dict(
            stream=digest(folder / PIN),
            device=torch.cuda.get_device_name(),
            torch=torch.__version__,
            quantiles=[50, 95],
            summary=summary,
            forums=data,
        ),
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--release", type=Path)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--benchmark", action="store_true")
    op.add_argument("--requests", type=int, choices=range(1, WINDOW + 1))
    p.add_argument("--forum", choices=GROUPS, default="unix")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    folder = a.release or a.root / OUT / "release"
    if a.benchmark:
        benchmark(a.root, folder)
    else:
        from .runtime import Search

        engine = Search(a.root, a.device, release=folder).open(a.forum)
        window = start(engine, folder, a.requests)
        for i in range(a.requests):
            text = input(f"Query {i + 1}/{a.requests} > ")
            require(0 < len(text.strip()) <= 300, "Expected 1 to 300 characters")
            record = answer(engine, window, text)
            record["first_title"] = engine.data.titles[record["ids"][0]]
            print(json.dumps(record, ensure_ascii=False), flush=True)
