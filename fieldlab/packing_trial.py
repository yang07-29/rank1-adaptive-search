"""Measure a complete, balanced crossover. Training inputs calibrate shapes only; there are no qrels."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from . import packing
from .decision_live import rank
from .decoder import collate, margins
from .io import GROUPS, OUT, digest, fingerprint, questions, read, require, selected, write
from .predict import cached, plan
from .runtime import Search

RAW = "packing-live.json.gz"


def dev_example(root, split):
    example = []
    for g in GROUPS:
        calls = plan(root, g, "joint")
        inputs, _ = cached(root / OUT / "tokens" / "joint-full", g, calls)
        ix = {q: i for i, q in enumerate(calls)}
        for q in split[g]["dev"]:
            for row in inputs[ix[q] * 10 : ix[q] * 10 + 10]:
                if len(row) > len(example):
                    example = row
        if len(example) >= 4096:
            break
    require(len(example) >= 512, "Insufficient development material")
    return example


@torch.inference_mode()
def benchmark(engine, example):
    """Fit startup and length terms on real prefixes before processing any timed requests."""
    tok, base, head = engine.reranker
    base.eval()
    times = []
    widths = [64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
    for w in sorted({min(len(example), x) for x in widths}):
        maximum = min(packing.LIMIT, packing.SLOTS // w)
        for n in sorted({1, max(1, maximum // 4), max(1, maximum // 2), maximum}):
            repeats = [example[:w]] * n
            ms = []
            for i in range(4):
                torch.cuda.synchronize()
                t = perf_counter()
                ids, last = collate(repeats, tok.pad_token_id, head.device)
                values = margins(base, head, ids, last).cpu().tolist()
                torch.cuda.synchronize()
                elapsed = 1000 * (perf_counter() - t)
                require(len(values) == n, "Missing calibration output")
                if i:
                    ms.append(elapsed)
            times.append(dict(pairs=n, width=w, ms=ms))
    return times


class ReaderView:
    """Intercept only the already-admitted reader call, never the next decision."""

    def __init__(self, engine, mode, coefficients):
        self.engine = engine
        self.mode = mode
        self.baseline = packing.apply(engine, None)
        self.terminal = packing.apply(engine, coefficients)
        self.records = []

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def reader(self, rows):
        probe = self.mode == "decision_dp" and not self.records
        values, batches = (self.baseline if probe else self.terminal)(rows)
        self.records.append((rows, batches))
        return values

    def logs(self):
        require(
            len(self.records) == (2 if self.mode == "decision_dp" else 1), "Bad physical pass count"
        )
        result = []
        for rows, batches in self.records:
            lengths = list(map(len, rows))
            result.append(
                dict(lengths=lengths, inputs=fingerprint(rows), **packing.inspect(lengths, batches))
            )
        return result


def physical(engine, queries, keys, model, arm, coeff):
    mode, algo = arm.split("/")
    view = ReaderView(engine, mode, coeff if algo == "cost" else None)
    rows, timing = rank(view, queries, model, mode, keys)
    # Build audit traces after the measured operation. The solver itself is timed by rank().
    return dict(method=arm, bill=timing, stages=view.logs(), output=rows)


def run(root):
    folder = root / OUT / "release"
    dest = folder / RAW
    require(not dest.exists(), "Refuse to replace a completed benchmark")
    startup = perf_counter()
    split = selected(root)
    engine = Search(root, "cuda", release=folder).open("unix")
    model = read(folder / "decision-model.json")
    warm = questions(root, "unix")
    keys = split["unix"]["dev"][:3]
    for k in packing.MODES:
        rank(engine, [warm[q] for q in keys], model, k, keys)
    example = dev_example(root, split)
    calibration = benchmark(engine, example)
    coeff = packing.fit(calibration)
    config = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        fit_ms=(perf_counter() - startup) * 1000,
        profile=calibration,
        coefficients=coeff,
        example_length=len(example),
        example=fingerprint(example),
        source={
            n: digest(Path(__file__).with_name(n + ".py"))
            for n in ("packing", "packing_trial", "decision_live", "decoder", "runtime")
        },
        base=digest(folder / "frozen.json"),
        planner=digest(folder / "decision-frozen.json"),
    )
    print("Estimated ms per launch, thousand slots, million attention positions", coeff, flush=True)
    results = {}
    for i, g in enumerate(GROUPS):
        engine.open(g)
        keys = split[g]["test"][:24]
        doc = questions(root, g)
        queries = [doc[q] for q in keys]
        group = []
        for order in packing.sequence(i):
            events = []
            for arm in order:
                events.append(physical(engine, queries, keys, model, arm, coeff))
            print(g, [(r["method"], round(r["bill"]["total_ms"])) for r in events], flush=True)
            group.append(events)
        results[g] = dict(keys=keys, rounds=group)
        write(root / OUT / "pressure" / "packing" / (g + ".json.gz"), results[g])
    write(dest, dict(config=config, experiments=results))
    print("Live benchmark", digest(dest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    run(p.parse_args().root)
