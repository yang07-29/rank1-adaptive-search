"""Report paired loss × gradient clipping interactions. Requires a separately published digest."""

import argparse
from pathlib import Path
from statistics import fmean

import numpy as np

from .clip_trial import ARMS, CHARGES, check_pair, energy, sources
from .io import GROUPS, REPO, digest, fingerprint, read, require, write
from .policy import mix, utility
from .statistics_ir import REPS, comparisons

SEEDS = (42, 137, 2026)


def interaction(values):
    """Subtract within seed AND question before any aggregation."""
    pairs = {}
    for seed in SEEDS:
        for flag in ("on", "off"):
            pairs[f"loss_{flag}_{seed}"] = (
                values[f"masked-{seed}"][flag] - values[f"point-{seed}"][flag]
            )
        pairs[f"interaction_{seed}"] = pairs[f"loss_off_{seed}"] - pairs[f"loss_on_{seed}"]
    out = {
        k: np.mean([pairs[f"{k}_{s}"] for s in SEEDS], axis=0)
        for k in ("interaction", "loss_on", "loss_off")
    }
    for kind in ("point", "masked"):
        rows = [values[f"{kind}-{s}"] for s in SEEDS]
        out[kind + "_off_minus_on"] = np.mean([r["off"] - r["on"] for r in rows], axis=0)
    return {**out, **pairs}


def describe(tables):
    by_matrix = [energy(v) for v in tables.values()]
    return dict(
        projections=len(tables),
        median_first_energy=float(np.median([x["first"] for x in by_matrix])),
        mean_rank90=fmean(x["rank90"] for x in by_matrix),
        combined_norm=float(np.linalg.norm([x["norm"] for x in by_matrix])),
    )


def optimization(folder):
    original = read(folder / "training.json")
    before = read(folder / "curves.json.gz")
    catalog = read(folder / "clip-training.json")
    after = read(folder / "clip-curves.json.gz")
    spectrum = read(folder / "clip-spectrum.json.gz")
    work = read(folder / "cost.json")["inference"]
    output = {}
    for key in ARMS:
        item = catalog[key]
        paired = check_pair(original[key], item["training"], before[key], after[key])
        require(paired == item["diagnostics"], "Unmatched trajectory")
        prefix = "pool+joint" if key.endswith("-42") else "pool"
        reference = work[f"{prefix}-title-{key}"]["forums"]
        for g in GROUPS:
            actual = item["inference"]["forums"][g]
            require(all(actual[k] == reference[g][k] for k in CHARGES), "Different batch shapes")
        report = {"comparison": paired}
        for how, curve in [("on", before[key]), ("off", after[key])]:
            tables = spectrum[key][how]
            layers = original[key]["layers"]
            require(
                set(tables) == set(spectrum[key]["on"])
                and len(tables) == 28 * len(layers)
                and all(len(v) == original[key]["rank"] for v in tables.values()),
                "Different LoRA layers",
            )
            by_layer = {}
            for layer in layers:
                blocks = {k: x for k, x in tables.items() if k.endswith("." + layer)}
                require(len(blocks) == 28, "Missing factors for " + layer)
                by_layer[layer] = describe(blocks)
            report[how] = dict(
                grad_quantiles=np.quantile([r["grad_norm"] for r in curve], [0.5, 0.95, 1.0]).tolist(),
                **describe(tables),
                by_projection=by_layer,
            )
        output[key] = report
    return output


def calculate(folder, sha, reps=REPS):
    spec = read(folder / "clip-frozen.json")
    require(
        sha == digest(folder / "clip-frozen.json") and spec["sources"] == sources(), "Clip pin changed"
    )
    require(spec["main"] == digest(folder / "frozen.json"), "Other underlying experiment")
    base = read(folder / "frozen.json")
    for data in (spec, base):
        for fname, wanted in data["files"].items():
            require(digest(folder / fname) == wanted, "Evidence changed: " + fname)
    train = optimization(folder)
    labels = read(folder / "judgments.json.gz")
    require(labels["frozen"] == spec["main"], "Other labels")
    extra = read(folder / "clip-scores.json.gz")
    split = read(folder / "split.json")["groups"]
    gold, contrasts, table = {}, {}, {}
    changed = {k: 0 for k in ARMS}
    for g in GROUPS:
        data = read(folder / "evidence" / (g + ".json.gz"))
        qs = split[g]["test"]
        truth = labels["cqa"]["labels"][g]
        require(set(qs) == set(truth) and len(qs) == len(truth), "Query mismatch")
        gold[g] = [truth[q] for q in qs]
        orig = [data[q]["orders"]["pool"] for q in qs]
        values = {}
        for k in ARMS:
            logs = extra[g][k]
            require(
                np.asarray(logs).shape == (len(qs), 10) and np.isfinite(logs).all(), "Missing logits"
            )
            ranks = {
                "on": [
                    mix(o, data[q]["scores"]["pool-title-" + k], 1.0)
                    for q, o in zip(qs, orig, strict=True)
                ],
                "off": [mix(o, v, 1.0) for o, v in zip(orig, logs, strict=True)],
            }
            require(fingerprint(ranks["off"]) == spec["order_sha256"][g][k], "Rank mismatch")
            values[k] = {
                z: np.array([utility(o, y) for o, y in zip(r, gold[g], strict=True)])
                for z, r in ranks.items()
            }
            changed[k] += sum(a[0] != b[0] for a, b in zip(ranks["on"], ranks["off"], strict=True))
        table[g] = {k: {how: float(arr.mean()) for how, arr in a.items()} for k, a in values.items()}
        contrasts[g] = interaction(values)
    macro = {
        k: {how: fmean(row[k][how] for row in table.values()) for how in ("on", "off")} for k in ARMS
    }
    return dict(
        frozen=sha,
        reps=reps,
        queries=sum(map(len, gold.values())),
        macro=macro,
        by_forum=table,
        top_changes=changed,
        optimization=train,
        contrasts=comparisons(contrasts, gold, reps=reps),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=REPO / "reports/25-fields")
    p.add_argument("--expected", required=True)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    result = calculate(a.folder, a.expected)
    file = a.folder / "clip-results.json"
    if a.record:
        require(not file.exists(), "Refuse to overwrite")
        write(file, result)
    else:
        from .replay import near

        require(near(result, read(file)), "Different clipping results")
    for k in ("loss_on", "loss_off", "interaction"):
        item = result["contrasts"][k]
        print(k, item["delta"], item["interval"])
