"""Replay the physical batching record. No inference code, network, or judgments are required."""

import argparse
from pathlib import Path
from statistics import median, fmean

import numpy as np

from . import packing
from .io import GROUPS, REPO, digest, read, require, write
from .policy import mix
from .replay import near
from .statistics_ir import grouped_bootstrap


def stage_check(row, coeff):
    sizes = row["lengths"]
    expected = packing.inspect(sizes, packing.partition(sizes, coeff))
    require(all(row[k] == v for k, v in expected.items()), "Unexplained shape or charge")
    return [row["inputs"], sizes]


def measure(entry, coeff):
    mode, scheme = entry["method"].split("/")
    bill = entry["bill"]
    rows = entry["output"]
    passes = entry["stages"]
    expected = [48, 96] if mode == "decision_dp" else [144]
    require(
        len(rows) == bill["queries"] == 24
        and bill["passes"] == expected
        and [len(r["lengths"]) for r in passes] == expected
        and bill["front_pairs"] == 240
        and sum(r["tokens"] for r in rows)
        == sum(s["tokens"] for s in passes)
        == bill["reader_tokens"]
        and sum(r["bill"] for r in rows) == bill["reader_pairs"] == 144,
        "Decision bill changed",
    )
    inputs = []
    for i, r in enumerate(passes):
        model = coeff if i == len(passes) - 1 and scheme == "cost" else None
        inputs.append(stage_check(r, model))
    for row in rows:
        scores = row["observed"]
        n = row["bill"]
        require(
            len(scores) == n
            and n in (2, 4, 6, 8, 10)
            and (mode == "decision_dp" or n == 6)
            and set(row["ids"]) == set(row["initial"])
            and len(set(row["ids"])) == 20
            and mix(list(scores), list(scores.values()), 0.5) == row["ids"][:n],
            "Wrong score support or final prefix",
        )
    timing = dict(
        total_ms=bill["total_ms"],
        reader_ms=bill["read_and_plan_ms"],
        tokens=bill["reader_tokens"],
        slots=sum(r["slots"] for r in passes),
        batches=sum(len(r["shapes"]) for r in passes),
    )
    return inputs, timing


def compare(before, after):
    changes = dict(top=0, order=0, threshold=0, absolute_error=0.0, max_error=0.0, pairs=0)
    for left, right in zip(before, after, strict=True):
        a, b = left["observed"], right["observed"]
        require(
            left["initial"] == right["initial"]
            and list(a) == list(b)
            and left["bill"] == right["bill"]
            and left["tokens"] == right["tokens"],
            "The reader received different documents",
        )
        changes["top"] += left["ids"][0] != right["ids"][0]
        changes["order"] += left["ids"] != right["ids"]
        for key, v in a.items():
            changes["threshold"] += (v > 0) != (b[key] > 0)
            gap = abs(v - b[key])
            changes["absolute_error"] += gap
            changes["max_error"] = max(changes["max_error"], gap)
            changes["pairs"] += 1
    return changes


def analyze(report, split, reps=10000):
    coeff = report["config"]["coefficients"]
    reread = packing.fit(report["config"]["profile"])
    np.testing.assert_allclose(reread, coeff, rtol=1e-5, atol=1e-5)
    rows = report["experiments"]
    require(tuple(rows) == tuple(GROUPS), "Benchmark incomplete")
    output = {mode: {} for mode in packing.MODES}
    for i, g in enumerate(GROUPS):
        record = rows[g]
        require(record["keys"] == split[g]["test"][:24], "Test slice changed")
        sample = {name: [] for name in packing.ARMS}
        align = {m: [] for m in packing.MODES}
        signatures = {}
        for order, cycle in zip(packing.sequence(i), record["rounds"], strict=True):
            require([r["method"] for r in cycle] == order, "Unbalanced order")
            pair = {}
            for item in cycle:
                arm = item["method"]
                mode = arm.split("/")[0]
                inputs, charges = measure(item, coeff)
                sample[arm].append(charges)
                pair[arm] = item["output"]
                sig = [inputs, item["bill"]["front_tokens"]]
                require(sig == signatures.setdefault(mode, sig), "Admission or token drift")
            for m in packing.MODES:
                align[m].append(compare(pair[m + "/greedy"], pair[m + "/cost"]))
        for m in packing.MODES:
            block = {}
            for kind in ("greedy", "cost"):
                series = sample[m + "/" + kind]
                block[kind] = {k: median(p[k] for p in series) for k in series[0]}
            block["saved_ms"] = block["greedy"]["total_ms"] - block["cost"]["total_ms"]
            block["changes"] = {
                k: (max if k == "max_error" else sum)(a[k] for a in align[m]) for k in align[m][0]
            }
            output[m][g] = block
    answer = {}
    for mode, table in output.items():
        delta = np.array([x["saved_ms"] for x in table.values()])
        ci = grouped_bootstrap([delta[:, None]], reps=reps, seed=42)[0].tolist()
        data = dict(
            saved_ms=float(delta.mean()),
            interval=ci,
            faster=int((delta > 0).sum()),
            communities=table,
            requests=24 * len(table) * 4,
            changes={
                k: (max if k == "max_error" else sum)(b["changes"][k] for b in table.values())
                for k in next(iter(table.values()))["changes"]
            },
        )
        for kind in ("greedy", "cost"):
            data[kind] = {
                k: (fmean if k.endswith("_ms") else sum)(x[kind][k] for x in table.values())
                for k in next(iter(table.values()))[kind]
            }
        data["fraction"] = data["saved_ms"] / data["greedy"]["total_ms"]
        answer[mode] = data
    return answer


def run(folder, record=False):
    path = folder / "packing-live.json.gz"
    raw = read(path)
    params = raw["config"]
    require(
        params["base"] == digest(folder / "frozen.json")
        and params["planner"] == digest(folder / "decision-frozen.json"),
        "Wrong parent",
    )
    require(
        all(
            digest(Path(__file__).with_name(name + ".py")) == sha
            for name, sha in params["source"].items()
        ),
        "Benchmark code mismatch",
    )
    result = analyze(raw, read(folder / "split.json")["groups"])
    out = folder / "packing-metrics.json"
    report = dict(archive=digest(path), primary="decision_dp", results=result)
    if record:
        require(not out.exists(), "Already recorded")
        write(out, report)
    else:
        require(near(report, read(out)), "Packing analysis differs")
    for mode, data in result.items():
        print(mode, {k: v for k, v in data.items() if k != "communities"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=REPO / "reports/25-fields")
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    run(a.folder, a.record)
