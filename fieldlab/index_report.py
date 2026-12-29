"""Post-freeze index comparison. Feed the public qrels snapshot from the main audit."""

import argparse
from pathlib import Path
import numpy as np

from .audit import DEFAULT
from .index_trial import sources
from .io import GROUPS, digest, fingerprint, read, require, write
from .statistics_ir import comparisons, measure, REPS


def time_stats(rows):
    result = {}
    for name in ("flat", "hnsw"):
        values = [r[name]["ms"] for r in rows]
        require(min(values) > 0 and np.isfinite(values).all(), "Bad timing observation")
        q = np.quantile(values, [0.5, 0.95])
        result[name] = dict(p50=float(q[0]), p95=float(q[1]), mean=float(np.mean(values)))
    result.update(
        n=len(rows),
        flat_first=sum(r["first"] == "flat" for r in rows),
        hnsw_faster=sum(r["flat"]["ms"] > r["hnsw"]["ms"] for r in rows),
        top1_changed=sum(r["flat"]["ids"][0] != r["hnsw"]["ids"][0] for r in rows),
        identical=sum(r["flat"]["ids"] == r["hnsw"]["ids"] for r in rows),
        overlap20=float(
            np.mean([len(set(r["flat"]["ids"]) & set(r["hnsw"]["ids"])) / 20 for r in rows])
        ),
    )
    return result


def accept(times, comparisons, limit):
    require(0 < limit < 1, "Bad practical margin")
    return bool(
        times["hnsw"]["p50"] < times["flat"]["p50"]
        and all(comparisons[k]["interval"][0] > -limit for k in ("ndcg10", "hit20"))
    )


def calculate(folder, expected, reps=REPS):
    require(digest(folder / "index-frozen.json") == expected, "Index predictions not pinned")
    pin = read(folder / "index-frozen.json")
    require(pin["sources"] == sources() and pin["tolerance"] == 0.001, "Wrong index procedure")
    require(
        pin["joint"] == fingerprint(read(folder / "joint-dev.json"))
        and pin["split"] == digest(folder / "split.json"),
        "Wrong index cohort",
    )
    for name, value in pin["files"].items():
        require(digest(folder / name) == value, "Wrong frozen ranking file")
    data = read(folder / "index-orders.json.gz")["rows"]
    judgments = read(folder / "judgments.json.gz")
    require(judgments["frozen"] == digest(folder / "frozen.json"), "Use the same public judgments")
    truth = judgments["cqa"]["labels"]
    deltas, labels, perf, means, aligned = {}, {}, {}, {}, {}
    total = []
    for g in GROUPS:
        rows = data[g]
        require(list(rows) == list(truth[g]), "Different queries")
        repeated = read(folder / "rankings" / (g + ".json.gz"))
        position = repeated["names"].index("joint")
        ok = 0
        measures = {}
        for name in ("flat", "hnsw"):
            observations = []
            for q, entry in rows.items():
                ids = entry[name]["ids"]
                require(q not in ids, "Self document")
                if name == "flat":
                    row = repeated["queries"][q]
                    ok += ids == [row["ids"][i] for i in row["ranks"][position]]
                observations.append(measure(ids, truth[g][q]))
            measures[name] = np.asarray(observations)
        aligned[g] = ok
        labels[g] = list(truth[g].values())
        delta = measures["hnsw"] - measures["flat"]
        deltas[g] = {"ndcg10": delta[:, 0], "hit20": delta[:, 4]}
        means[g] = {
            k: dict(ndcg10=float(x[:, 0].mean()), hit20=float(x[:, 4].mean()))
            for k, x in measures.items()
        }
        perf[g] = time_stats(list(rows.values()))
        total.extend(rows.values())
    overall = time_stats(total)
    contrasts = comparisons(deltas, labels, reps=reps)
    macro = {
        k: {m: float(np.mean([r[k][m] for r in means.values()])) for m in ("ndcg10", "hit20")}
        for k in ("flat", "hnsw")
    }
    return dict(
        frozen=expected,
        tolerance=pin["tolerance"],
        latency=overall,
        by_forum=perf,
        macro=macro,
        quality=means,
        contrasts=contrasts,
        equal_to_gpu=aligned,
        accept=accept(overall, contrasts, pin["tolerance"]),
        reps=reps,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--expected", required=True)
    p.add_argument("--record", action="store_true", help="Write a new report. Default only verifies.")
    a = p.parse_args()
    result = calculate(a.folder, a.expected)
    out = a.folder / "index-metrics.json"
    if a.record:
        require(not out.exists(), "Refuse to overwrite the index comparison")
        write(out, result)
    else:
        from .replay import near

        require(near(result, read(out)), "Index study mismatch")
    print(result["latency"], result["macro"], result["accept"])
