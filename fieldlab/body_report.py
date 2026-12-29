"""Read only previously frozen rankings and the released judgment snapshot."""

import argparse
from pathlib import Path
import numpy as np

from .audit import DEFAULT
from .freeze import unpack_orders
from .io import GROUPS, digest, fingerprint, read, require, write
from .no_banner import sources, train
from .replay import near
from .statistics_ir import comparisons, measure, metrics_summary, REPS

PAIRS = {
    "primary": ("hidden-refit", "hidden-rrf"),
    "vs_dense": ("hidden-refit", "hidden-dense"),
    "frozen_vs_rrf": ("hidden-fixed", "hidden-rrf"),
    "original_improvement": ("original-refit", "original-rrf"),
    "control_improvement": ("matched-refit", "matched-rrf"),
    "hidden_vs_original": ("hidden-fixed", "original-fixed"),
    "matched_vs_original": ("matched-fixed", "original-fixed"),
    "hidden_vs_matched": ("hidden-fixed", "matched-fixed"),
    "hidden_rrf": ("hidden-rrf", "original-rrf"),
    "hidden_dense": ("hidden-dense", "original-dense"),
    "repair": ("hidden-refit", "hidden-fixed"),
}


def checked(folder, sha, refit=True):
    proof = read(folder / "body-frozen.json")
    require(
        sha == digest(folder / "body-frozen.json") and proof["source"] == sources(),
        "Wrong perturbation study",
    )
    require(
        proof["primary"] == list(PAIRS["primary"])
        and proof["joint"] == fingerprint(read(folder / "joint-dev.json"))
        and proof["split"] == digest(folder / "split.json"),
        "Definition changed",
    )
    for name, val in proof["files"].items():
        require(digest(folder / name) == val, "Corrupt body perturbation snapshot")
    trace = read(folder / "body-retrieval.json.gz")
    if refit:
        trained = train(read(folder / "body-development.json.gz"))
        require(
            near(trained, trace["trained"], tolerance=1e-5), "Different slopes on the matched trials"
        )
    flags = read(folder / "flags.json.gz")
    lengths = []
    totals = {}
    for g, log in trace["groups"].items():
        pairs = log["pairs"]
        a, b = {r[0] for r in pairs}, {r[1] for r in pairs}
        require(
            len(a) == len(b) == len(pairs) == flags["metadata"][g]["banner_documents"]
            and a.isdisjoint(b),
            "Repeated or unmatched control documents",
        )
        lengths.extend([r[2:] for r in pairs])
        totals[g] = len(pairs)
    x = np.asarray(lengths)
    data = dict(
        n=len(x),
        counts=totals,
        mean_length=x.mean(0).tolist(),
        median_length=np.median(x, 0).tolist(),
        body_abs_gap=float(np.abs(x[:, 0] - x[:, 1]).mean()),
        title_abs_gap=float(np.abs(x[:, 2] - x[:, 3]).mean()),
    )
    return data


def clean(markings):
    found = {f for flags in markings.values() for f in flags}
    return found.isdisjoint({"body_phrase", "query_link", "equal_title"})


def calculate(folder, sha, reps=REPS):
    matching = checked(folder, sha)
    judged = read(folder / "judgments.json.gz")
    require(judged["frozen"] == digest(folder / "frozen.json"), "Judgment source mismatch")
    labels = judged["cqa"]["labels"]
    outputs = read(folder / "body-orders.json.gz")
    names = outputs["names"]
    flags = read(folder / "flags.json.gz")["rows"]
    groups, diff, truth, shared, keepers = {}, {}, {}, {}, {}
    reduced, partial = {}, {}
    for g in GROUPS:
        reference = read(folder / "rankings" / (g + ".json.gz"))
        idx = reference["names"].index("joint")
        agree = 0
        rows = outputs["queries"][g]
        tag = flags[g]
        require(list(rows) == list(labels[g]), "Incomplete test coverage")
        keep = np.asarray([clean(tag.get(q, {})) for q in rows])
        keepers[g] = int(keep.sum())
        values = []
        for q, row in rows.items():
            ranks = unpack_orders(names, row)
            base = reference["queries"][q]
            agree += ranks["original-fixed"] == [base["ids"][i] for i in base["ranks"][idx]]
            require(all(q not in r for r in ranks.values()), "Self-match")
            values.append([measure(r, labels[g][q]) for r in ranks.values()])
        shared[g] = agree
        groups[g] = np.asarray(values)
        u = {m: groups[g][:, i, 0] for i, m in enumerate(names)}
        delta = {counter: u[left] - u[right] for counter, (left, right) in PAIRS.items()}
        hit = groups[g][:, :, 4]
        delta["primary_hit20"] = hit[:, names.index("hidden-refit")] - hit[:, names.index("hidden-rrf")]
        diff[g] = delta
        truth[g] = list(labels[g].values())
        reduced[g] = {k: v[keep] for k, v in delta.items()}
        partial[g] = [labels[g][q] for q, ok in zip(rows, keep, strict=True) if ok]
    return dict(
        frozen=sha,
        pairs=PAIRS,
        reps=reps,
        matching=matching,
        aligned_gpu=shared,
        kept=keepers,
        metrics=dict(zip(names, metrics_summary(groups), strict=True)),
        contrasts=comparisons(diff, truth, reps=reps),
        without_direct_overlap=comparisons(reduced, partial, reps=reps),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--expected", required=True)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    d = calculate(a.folder, a.expected)
    out = a.folder / "body-metrics.json"
    if a.record:
        require(not out.exists(), "Refusing to replace an evaluated experiment")
        write(out, d)
    else:
        require(near(d, read(out)), "Different matched-body results")
    print("Matched article pairs", d["matching"]["n"])
    for k, v in d["contrasts"].items():
        print(k, round(v["delta"], 6), [round(c, 6) for c in v["interval"]])
