"""Recompute timing and validate live spending directly from warm A100 traces.

The three workloads have different units. Never pool a request with a batch.
The archive alignment checks are descriptive: BF16 need not reproduce a
particular score, chosen depth or ordering under another batch shape.
"""

import argparse
import json
from collections import defaultdict
from math import floor, isclose, isfinite
from pathlib import Path
import random
from statistics import fmean, median

from .io import GROUPS, REPO, digest, read, require, write
from .stream import arrivals

DEFAULT = REPO / "reports" / "25-fields"
TOTALS = ("reader_pairs", "reader_tokens", "front_pairs", "front_tokens")
DEPTHS = (2, 4, 6, 8, 10)
STREAM = ("fixed6", "bellman")
BATCH = ("fixed6", "decision_dp")


def percentile(data, p):
    a = sorted(data)
    t = (len(a) - 1) * p
    j = floor(t)
    return a[j] + (t - j) * (a[min(j + 1, len(a) - 1)] - a[j])


def match(saved, computed, path="summary"):
    """Exact counts and keys; limited tolerance for reduction order on clocks."""
    if isinstance(computed, dict):
        require(isinstance(saved, dict) and saved.keys() == computed.keys(), "Bad keys " + path)
        for k in computed:
            match(saved[k], computed[k], path + "." + k)
    elif isinstance(computed, list):
        require(isinstance(saved, list) and len(saved) == len(computed), "Bad shape " + path)
        for j, (a, b) in enumerate(zip(saved, computed, strict=True)):
            match(a, b, path + "." + str(j))
    elif isinstance(computed, float):
        require(
            type(saved) in (int, float)
            and isfinite(saved)
            and isclose(saved, computed, rel_tol=1e-11, abs_tol=1e-7),
            "Value mismatch " + path,
        )
    else:
        require(type(saved) is type(computed) and saved == computed, "Mismatched " + path)


def numeric(x):
    return type(x) in (float, int) and isfinite(x) and x >= 0


def charge(event, n, phases, total, plan=None):
    require(
        all(type(event[k]) is int and event[k] >= 0 for k in TOTALS)
        and event["front_pairs"] == 10 * n
        and event["front_tokens"] >= 10 * n
        and event["reader_tokens"] >= event["reader_pairs"]
        and (event["reader_tokens"] == 0) == (event["reader_pairs"] == 0),
        "Invalid token or pair bill",
    )
    passes = event["passes"]
    require(
        isinstance(passes, list)
        and all(type(k) is int and k > 0 for k in passes)
        and sum(passes) == event["reader_pairs"],
        "Invalid submitted batches",
    )
    require(
        all(numeric(event[k]) for k in (*phases, total)) and event[total] > 0,
        "Invalid time",
    )
    match(event[total], float(sum(event[k] for k in phases)), total)
    if plan is not None:
        require(
            numeric(event[plan]) and event[plan] <= event[phases[-1]] + 1e-7,
            "Plan clock outside reader time",
        )


def totals(rows):
    return {k: sum(x[k] for x in rows) for k in TOTALS}


def workload(data, forums):
    """12 x 5 batches, plus 12 x 6 x 3 separate requests."""
    rng = random.Random(42)
    blocks = defaultdict(list)
    logs = iter(data["logs"])
    require(data["batch"] == 24 and len(data["logs"]) == 23 * len(forums), "Bad trace size")
    fixed = {}
    for forum in forums:
        for n in [24] + [1] * 6:
            modes = ["fixed0", "fixed6", "fixed10"]
            if n == 24:
                modes += ["probe6", "token_cap"]
            rng.shuffle(modes)
            arms = {}
            for mode in modes:
                e = next(logs)
                require((e["group"], e["queries"], e["mode"]) == (forum, n, mode), "Bad run order")
                charge(e, n, ("retrieve", "prepare", "read"), "total")
                if mode.startswith("fixed"):
                    count = n * int(mode[5:])
                    match(e["passes"], [count] if count else [], "fixed passes")
                elif mode == "probe6":
                    match(e["passes"], [2 * n, 4 * n], "probe passes")
                else:
                    require(
                        e["passes"][0] == 2 * n
                        and len(e["passes"]) <= 2
                        and e["reader_pairs"] <= 10 * n
                        and (e["reader_pairs"] - 2 * n) % 8 == 0,
                        "Bad token-cap submissions",
                    )
                blocks[f"{mode}-{n}"].append(e)
                arms[mode] = e
            require(len({x["front_tokens"] for x in arms.values()}) == 1, "Changed front tokens")
            if n == 24:
                fixed[forum] = arms["fixed6"]
                require(
                    arms["token_cap"]["reader_tokens"] <= arms["fixed6"]["reader_tokens"],
                    "Exceeded fixed-six token cap",
                )
    rebuilt = {}
    for name, rows in blocks.items():
        rebuilt[name] = {}
        for k in ("total", "retrieve", "prepare", "read", "reader_pairs", "reader_tokens"):
            x = list(map(float, (r[k] for r in rows)))
            rebuilt[name][k] = dict(
                n=len(x), median=median(x), p95=percentile(x, 0.95), mean=fmean(x)
            )
        rebuilt[name]["qps"] = (
            1000 * sum(e["queries"] for e in rows) / sum(e["total"] for e in rows)
        )
    match(data["summary"], rebuilt, "latency")
    return fixed, {k: val["total"] for k, val in rebuilt.items()}


def compare(pairs, names):
    """Do not confuse the difference of medians with the median paired change."""
    delta = []
    by_order = defaultdict(list)
    by_forum = defaultdict(list)
    for forum, first, arm in pairs:
        d = arm[names[1]]["total_ms"] - arm[names[0]]["total_ms"]
        delta.append(d)
        by_order[first].append(d)
        by_forum[forum].append(d)

    def describe(d):
        return dict(n=len(d), median_ms=median(d), mean_ms=fmean(d), faster=sum(x < 0 for x in d))

    return dict(
        contrast=names[1] + " minus " + names[0],
        paired=describe(delta),
        by_first={k: describe(v) for k, v in sorted(by_order.items())},
        by_forum={k: describe(v) for k, v in by_forum.items()},
    )


def batch(data, groups, fixed):
    modes = list(BATCH)
    rng = random.Random(42)
    pairs = []
    for (forum, split), row in zip(groups.items(), data["batches"], strict=True):
        rng.shuffle(modes)
        arm = row["times"]
        require(
            row["forum"] == forum
            and row["keys"] == split["test"][:24]
            and len(set(row["keys"])) == 24
            and row["first"] == modes[0]
            and set(arm) == set(BATCH),
            "Wrong paired batch",
        )
        for k in BATCH:
            e = arm[k]
            charge(
                e,
                24,
                ("retrieve_ms", "prepare_ms", "read_and_plan_ms"),
                "total_ms",
                "plan_all_variants_ms",
            )
            match(e["passes"], [144] if k == "fixed6" else [48, 96], "batch submissions")
            h = e["depths"]
            require(
                e["queries"] == 24
                and len(h) == len(DEPTHS)
                and all(type(v) is int and v >= 0 for v in h)
                and sum(h) == 24
                and sum(v * j for v, j in zip(h, DEPTHS, strict=True)) == 144
                and (k != "fixed6" or h[2] == 24)
                and e["front_tokens"] == fixed[forum]["front_tokens"],
                "Bad depths or different front work",
            )
        match(totals([arm["fixed6"]]), totals([fixed[forum]]), "independent fixed-six run")
        pairs.append((forum, modes[0], arm))
    summary = {}
    for k in BATCH:
        rows = [a[k] for _, _, a in pairs]
        summary[k] = dict(
            **totals(rows),
            median_total_ms=median(x["total_ms"] for x in rows),
            mean_total_ms=fmean(x["total_ms"] for x in rows),
            median_plan_ms=median(x["plan_all_variants_ms"] for x in rows),
        )
    match(data["summary"], summary, "decision")
    return dict(arms=summary, **compare(pairs, BATCH))


def window(event, mode, i, paid, size):
    charge(event, 1, ("retrieve_ms", "prepare_ms", "read_ms"), "total_ms", "plan_ms")
    count = event["reader_pairs"]
    require(count in DEPTHS, "Invalid live depth")
    if mode == "fixed6":
        match(event["passes"], [6], "fixed submissions")
    else:
        match(event["passes"], [2, count - 2] if count > 2 else [2], "incremental submissions")
    ranking, seen = event["ids"], event["read"]
    require(
        len(set(ranking)) == len(ranking) == 20
        and len(seen) == len(set(seen)) == count
        and set(seen) == set(ranking[:count]),
        "Malformed ranked prefix",
    )
    paid += count
    reserve = 6 * i - paid
    require(
        type(event["balance"]) is int
        and type(event["cumulative"]) is int
        and event["balance"] == reserve
        and event["cumulative"] == paid
        and 0 <= reserve <= min(8, 4 * (size - i)),
        "Prefix cannot settle",
    )
    return paid


def stream(data, groups, traces, archives, size=32):
    require(set(data["forums"]) == set(groups) and data["quantiles"] == [50, 95], "Bad forums")
    modes = list(STREAM)
    rng = random.Random(42)
    pairs = []
    aligned = {
        k: dict(changed_depth=0, changed_input=0, changed_order=0, changed_top1=0, changed_tokens=0)
        for k in modes
    }
    for g, split in groups.items():
        bank = archives(g)
        rows = data["forums"][g]
        ref = traces[g]["42"]
        keys = arrivals(42, g, split["test"])[:size]
        require(
            [e["qid"] for e in rows] == ref["keys"][:size] == keys and len(set(keys)) == size,
            "Wrong arrival schedule",
        )
        paid = dict.fromkeys(STREAM, 0)
        for i, row in enumerate(rows, 1):
            rng.shuffle(modes)
            q = row["qid"]
            a = row["results"]
            require(
                row["first"] == modes[0]
                and set(a) == set(STREAM)
                and a["fixed6"]["front_tokens"] == a["bellman"]["front_tokens"],
                "Unpaired live stream",
            )
            r = bank["queries"][q]

            def decode(method):
                return [r["ids"][j] for j in r["ranks"][bank["names"].index(method)]]

            for k in STREAM:
                e = a[k]
                paid[k] = window(e, k, i, paid[k], size)
                count = e["reader_pairs"]
                order = decode(f"fixed{count}")
                diag = aligned[k]
                diag["changed_depth"] += count != ref["counts"][k][i - 1]
                diag["changed_input"] += e["read"] != decode("fixed0")[:count]
                diag["changed_order"] += e["ids"] != order
                diag["changed_top1"] += e["ids"][0] != order[0]
                diag["changed_tokens"] += e["reader_tokens"] != sum(
                    bank["allocation"][q]["tokens"][:count]
                )
            pairs.append((g, row["first"], a))
    summary = {}
    for k in STREAM:
        rows = [a[k] for _, _, a in pairs]
        summary[k] = dict(
            **totals(rows),
            requests=len(rows),
            passes=sum(len(e["passes"]) for e in rows),
            **{
                field: [percentile([e[field] for e in rows], p) for p in (0.50, 0.95)]
                for field in ("retrieve_ms", "prepare_ms", "plan_ms", "read_ms", "total_ms")
            },
        )
    match(data["summary"], summary, "stream")
    return dict(arms=summary, **compare(pairs, STREAM), vs_archive=aligned)


def calculate(folder, partial=False):
    source = ["latency.json", "decision-live.json"]
    if not partial:
        source.append("stream-live.json")
    details = [read(folder / name) for name in source]
    require(len({(b["torch"], b["device"]) for b in details}) == 1, "Mixed environments")
    groups = read(folder / "split.json")["groups"]
    require(list(groups) == list(GROUPS), "Bad forum order")
    fixed, latency = workload(details[0], groups)
    result = dict(
        files={k: digest(folder / k) for k in source},
        device=details[0]["device"],
        torch=details[0]["torch"],
        latency=latency,
        batch=batch(details[1], groups, fixed),
    )
    if not partial:
        require(details[-1]["stream"] == digest(folder / "stream-frozen.json"), "Changed stream")
        result["stream"] = stream(
            details[-1],
            groups,
            read(folder / "stream-actions.json.gz"),
            lambda g: read(folder / "rankings" / (g + ".json.gz")),
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=DEFAULT)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--partial", action="store_true", help="Exclude single-query stream")
    mode.add_argument("--record", action="store_true")
    args = cli.parse_args()
    out = calculate(args.folder, args.partial)
    if args.record:
        write(args.folder / "timing-summary.json", out)
    elif not args.partial:
        match(read(args.folder / "timing-summary.json"), out)
    print(json.dumps({key: out[key]["paired"] for key in ("batch", "stream") if key in out}))
