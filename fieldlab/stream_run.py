"""Fit a tariff on historical requests only; commit all prefix-level actions before evaluation."""

import argparse
from pathlib import Path

from .decision import predict
from .decision_run import sources as controller_sources, training_data
from .freeze import advance
from .io import GROUPS, OUT, digest, read, require, write
from .stream import (
    CAPACITY,
    METHODS,
    PRIMARY,
    SCALE,
    SEEDS,
    WINDOW,
    arrivals,
    schedule,
    train,
    units,
)

TARIFF = "stream-tariff.json"
TRACE = "stream-actions.json.gz"
PIN = "stream-frozen.json"


def sources():
    return {
        name: digest(Path(__file__).with_name(name + ".py"))
        for name in (
            "stream",
            "stream_run",
            "stream_live",
            "stream_report",
            "statistics_ir",
            "decision",
            "decision_run",
            "policy",
            "freeze",
            "io",
        )
    }


def plan(entries, tariff, forum, seed):
    keys = arrivals(seed, forum, entries)
    require(len(keys) > 0, "No requests in forum")
    schedule_by_method = {name: [] for name in METHODS}
    for lo in range(0, len(keys), WINDOW):
        window = keys[lo : lo + WINDOW]
        actions = schedule([entries[q] for q in window], tariff)
        for name in METHODS:
            schedule_by_method[name].extend(actions[name])
    require(
        all(
            len(v) == len(keys) and sum(v) == 6 * len(keys)
            for v in schedule_by_method.values()
        ),
        "Incomplete action sequence",
    )
    return dict(keys=keys, counts=schedule_by_method)


def parents(folder):
    controller = read(folder / "decision-frozen.json")
    main = read(folder / "frozen.json")
    require(
        controller["frozen"] == digest(folder / "frozen.json")
        and controller["sources"] == controller_sources(),
        "Wrong decision freeze",
    )
    for spec in (main, controller):
        for name, sha in spec["files"].items():
            require(digest(folder / name) == sha, "Input changed " + name)
    return digest(folder / "decision-frozen.json")


def freeze(folder, verify=False):
    parent = parents(folder)
    cfg = read(folder / "fitted.json")["config"]
    model = read(folder / "decision-model.json")
    x, _, _ = training_data(folder)
    development = predict(x, model)["decision"].tolist()
    tariff = train(development)
    settings = dict(reference=development, tariff=tariff.serialize())
    recorded = read(folder / "decision-allocation.json.gz")
    split = read(folder / "split.json")["groups"]
    traces = {}
    for g in GROUPS:
        evidence = read(folder / "evidence" / (g + ".json.gz"))
        entries = {}
        for q in split[g]["test"]:
            # Simulate a single arriving probe. It cannot see a future query's activations.
            p = advance(q, evidence[q], cfg)
            score = predict([p], model)["decision"][0].tolist()
            old = recorded[g][q]["values"]["decision"]
            require(units(old) == units(score), "Single/batched action features differ")
            entries[q] = old
        traces[g] = {str(s): plan(entries, tariff, g, s) for s in SEEDS}
        print(g, len(entries), "requests", len(SEEDS), "orders", flush=True)
    config = dict(
        decision=parent,
        source=sources(),
        window=WINDOW,
        capacity=CAPACITY,
        scale=SCALE,
        methods=list(METHODS),
        seeds=list(SEEDS),
        primary=list(PRIMARY),
    )
    if verify:
        snap = read(folder / PIN)
        require(
            snap
            == {**config, "files": {k: digest(folder / k) for k in (TARIFF, TRACE)}},
            "Wrong release",
        )
        other = read(folder / TARIFF)
        require(
            settings["tariff"] == other["tariff"]
            and list(map(units, development)) == list(map(units, other["reference"])),
            "Different empirical continuation values",
        )
        require(
            traces == read(folder / TRACE),
            "Different sequential or lookahead decisions",
        )
        print(
            "Every tariff state, prefix decision, alternate order and budget verified."
        )
        return
    require(not (folder / PIN).exists(), "Refuse to replace frozen actions")
    write(folder / TARIFF, settings)
    write(folder / TRACE, traces)
    write(
        folder / PIN,
        {**config, "files": {k: digest(folder / k) for k in (TARIFF, TRACE)}},
    )
    print("Stream freeze", digest(folder / PIN), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--folder", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    freeze(a.folder or a.root / OUT / "release", a.verify)
