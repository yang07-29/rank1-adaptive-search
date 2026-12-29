"""Rebuild the response axes, store the exact new LoRA and evaluate it on the sealed inputs."""

import argparse
from collections import Counter
import gc
from pathlib import Path
from time import perf_counter

import numpy as np

from . import across as opt, rank_trial
from .clip_trial import CHARGES, load_adapter, predict
from .io import GROUPS, OUT, digest, fingerprint, read, require, write
from .policy import mix
from .rank_math import PARAMETERS, SEEDS, make_plan, select_rows, split

PIN = "across-frozen.json"
MODELS = "across-models.json.gz"
SCORES = "across-scores.json.gz"
PANELS = "across-panels.json.gz"
ARMS = tuple(f"across-{s}" for s in SEEDS)


def sources():
    return {
        **rank_trial.sources(),
        **{
            s: digest(Path(__file__).with_name(s + ".py")) for s in ("across", "across_trial", "io")
        },
    }


def summary(row, independent=False):
    out = opt.plan(row, independent=independent)
    ranks = out.pop("ranks")
    ref = make_plan(row["evidence"], "responsealloc")
    require(
        opt.error(row, ranks, "response") <= opt.error(row, ref, "response") + 1e-15,
        "Old feasible solution is better",
    )
    family = Counter()
    for k, d in ranks.items():
        family[k.split(".")[-1]] += d
    out.update(
        family=dict(family),
        changed=sum(ranks[k] != ref[k] for k in ranks),
        calibration=opt.error(row, ranks, "response"),
        check=opt.error(row, ranks, "check"),
        family_calibration=opt.error(row, ref, "response"),
        family_check=opt.error(row, ref, "check"),
    )
    return ranks, out


def rerun(root, src, row, saved, ranks):
    """Only read calibration prompts. Rebuild axes and verify saved common directions bitwise."""
    import torch
    from safetensors.numpy import load_file
    from .decoder import tokenize
    from .train import dataset

    tok, base, head = load_adapter(root, src)
    rank_trial.check_loaded(base, src, 2 * PARAMETERS)
    groups, _ = dataset(root)
    pairs = select_rows(groups)
    rows, _ = tokenize(tok, pairs, 256, source=True)
    require(
        fingerprint(pairs) == row["selection"]
        and fingerprint(rows) == row["sequences"]
        and sum(map(len, rows[:512])) == row["calibration_tokens"],
        "Different calibration input",
    )
    trained = rank_trial.moments(base, rows[:512], tok.pad_token_id)
    del base, head
    gc.collect()
    torch.cuda.empty_cache()
    weights = load_file(str(src / "adapter_model.safetensors"))
    common = load_file(str(saved / "adapter_model.safetensors"))
    require(set(trained) == set(ranks), "Inconsistent set of projections")
    factors = {}
    matched = 0
    worst = 0.0
    for name in sorted(trained):
        ka, kb = (rank_trial.BASE + name + ".lora_" + letter + ".weight" for letter in "AB")
        # The second moment passed into the diagnostic channel does not determine either basis.
        mats, log = split(weights[ka], weights[kb], trained[name], trained[name])
        now = np.array(log["response"]["response"])
        then = np.array(row["evidence"][name]["response"]["response"])
        worst = max(worst, float(np.abs(now - then).max()))
        require(np.allclose(now, then, rtol=1e-10, atol=1e-14), "Spectrum drift " + name)
        a, b = mats["response"]
        d = common[ka].shape[0]
        # Any ambiguity of eigenvector signs must agree with the original matrix product.
        for j in range(d):
            if np.dot(common[ka][j], a[j]) < 0:
                a[j] *= -1
                b[:, j] *= -1
        require(
            np.array_equal(a[:d].astype(np.float32), common[ka])
            and np.array_equal(b[:, :d].astype(np.float32), common[kb]),
            "Response axes changed after reload " + name,
        )
        matched += d
        factors[name] = (a, b)
    require(matched == 7 * 112, "Different reference ranks")
    return factors, matched, worst


def compress(root, seed, row, previous):
    folder = root / OUT
    src = folder / "models" / f"masked-{seed}"
    saved = folder / "rank-control/models" / f"responsealloc-{seed}"
    dest = folder / "rank-control/models" / f"across-{seed}"
    require(
        digest(src / "adapter_model.safetensors") == previous["parent_sha256"]
        and digest(saved / "adapter_model.safetensors") == previous["adapter_sha256"],
        "Original weights changed",
    )
    if (dest / "run.json").is_file():
        require(read(dest / "run.json")["sources"] == sources(), "Reused different build")
        return
    start = perf_counter()
    ranks, certificate = summary(row)
    elapsed = perf_counter() - start
    factors, matched, worst = rerun(root, src, row, saved, ranks)
    info = dict(
        seed=seed,
        sources=sources(),
        parent_sha256=previous["parent_sha256"],
        reference_sha256=previous["adapter_sha256"],
        checked_directions=matched,
        maximum_spectrum_difference=worst,
        certificate=certificate,
        plan_seconds=elapsed,
        projection_seconds=perf_counter() - start,
    )
    rank_trial.serialize(dest, src, info, factors, ranks)
    print(seed, "rebuilt", matched, "directions, max spectrum drift", worst, flush=True)


def parents(folder, expected):
    record = opt.inventory(folder, expected)
    pin = read(folder / "rank-frozen.json")
    require(
        pin["sources"] == rank_trial.sources() and pin["main"] == digest(folder / "frozen.json"),
        "Incompatible rank reference",
    )
    for name, sha in pin["files"].items():
        require(digest(folder / name) == sha, "Changed reference " + name)
    main = read(folder / "frozen.json")
    for key in ("manual.json.gz", "split.json", *("evidence/" + g + ".json.gz" for g in GROUPS)):
        require(digest(folder / key) == main["files"][key], "Wrong questions or candidate set")
    return record, read(folder / "rank-models.json.gz")


def run(root, expected):
    import torch

    folder = root / OUT / "release"
    require(not (folder / PIN).exists(), "Study already sealed")
    rows, old = parents(folder, expected)
    for s, arm in zip(SEEDS, ARMS, strict=True):
        compress(root, s, rows[str(s)], old[f"responsealloc-{s}"]["adapter"])
        gc.collect()
        torch.cuda.empty_cache()
        predict(root, arm, rank_study=True)


def validate(row, previous, item, independent):
    model = item["adapter"]
    old = previous["adapter"]
    ranks, cert = summary(row, independent)
    require(
        old["ranks"] == make_plan(row["evidence"], "responsealloc")
        and model["seed"] == row["seed"] == old["seed"]
        and model["parent_sha256"] == old["parent_sha256"]
        and model["reference_sha256"] == old["adapter_sha256"]
        and model["sources"] == sources()
        and ranks == model["ranks"]
        and cert == model["certificate"]
        and model["parameters"] == old["parameters"] == PARAMETERS
        and sum(v * row["dimensions"][k] for k, v in ranks.items()) == PARAMETERS
        and model["checked_directions"] == 784
        and 0 <= model["maximum_spectrum_difference"] < 1e-8
        and model["bytes"] >= 4 * PARAMETERS,
        "Unmatched allocation or projection",
    )
    for g in GROUPS:
        x, y = (m["inference"]["forums"][g] for m in (previous, item))
        require(all(x[k] == y[k] for k in CHARGES), "Changed reading work " + g)
    require(
        all(previous["manual"][k] == item["manual"][k] for k in CHARGES[:-1]),
        "Different external work",
    )


def audit(folder, parent, metadata, scores, panels, independent=False):
    rows, old = parents(folder, parent)
    require(
        list(metadata) == list(panels) == list(ARMS) and list(scores) == list(GROUPS),
        "Wrong arms or communities",
    )
    panel = read(folder / "manual.json.gz")["panels"]
    for seed, arm in zip(SEEDS, ARMS, strict=True):
        validate(rows[str(seed)], old[f"responsealloc-{seed}"], metadata[arm], independent)
        require(
            list(panels[arm]) == list(panel)
            and fingerprint(panels[arm]) == metadata[arm]["manual"]["scores_sha256"]
            and all(len(v) == 10 and np.isfinite(v).all() for v in panels[arm].values()),
            "Different manual panel",
        )
    groups = read(folder / "split.json")["groups"]
    outputs = {}
    for g in GROUPS:
        evidence = read(folder / "evidence" / (g + ".json.gz"))
        qs = groups[g]["test"]
        require(list(scores[g]) == list(ARMS), "Missing seed")
        outputs[g] = {}
        for arm in ARMS:
            values = scores[g][arm]
            require(
                np.shape(values) == (len(qs), 10) and np.isfinite(values).all(),
                "Wrong ordered scores",
            )
            outputs[g][arm] = fingerprint(
                [
                    mix(evidence[q]["orders"]["pool"], v, 1.0)
                    for q, v in zip(qs, values, strict=True)
                ]
            )
    return outputs


def freeze(root, parent):
    target = root / OUT / "rank-control"
    folder = root / OUT / "release"
    require(not (folder / PIN).exists(), "Study already sealed")
    metadata, panels, scores = {}, {}, {}
    for arm in ARMS:
        artifact = target / "models" / arm
        model = read(artifact / "run.json")
        require(
            digest(artifact / "adapter_model.safetensors") == model["adapter_sha256"]
            and digest(artifact / "adapter_config.json") == model["config_sha256"],
            "Weights changed",
        )
        prefix = "title-budget-" + arm
        manual = root / OUT / "ask"
        panels[arm] = read(manual / "scores" / (prefix + ".json.gz"))
        metadata[arm] = dict(
            adapter=model,
            inference=read(target / "scores" / arm / "run.json"),
            manual=read(manual / "cost" / (prefix + ".json")),
        )
    groups = read(folder / "split.json")["groups"]
    for g in GROUPS:
        evidence = read(folder / "evidence" / (g + ".json.gz"))
        scores[g] = {}
        for arm in ARMS:
            source = target / "scores" / arm / (g + ".json.gz")
            require(
                digest(source) == metadata[arm]["inference"]["forums"][g]["scores_sha256"],
                "Unmatched raw outputs",
            )
            table = read(source)
            require(
                list(table) == list(evidence)
                and all(
                    x["docs"] == evidence[q]["orders"]["pool"][:10]
                    and x["tokens"] == evidence[q]["tokens"]["pool-title-qwen"]
                    for q, x in table.items()
                ),
                "Candidate order or lengths changed",
            )
            scores[g][arm] = [table[q]["scores"] for q in groups[g]["test"]]
    hashes = audit(folder, parent, metadata, scores, panels, independent=True)
    files = {MODELS: metadata, PANELS: panels, SCORES: scores}
    for key, values in files.items():
        write(folder / key, values)
    write(
        folder / PIN,
        dict(
            rank=parent,
            sources=sources(),
            orders=hashes,
            files={name: digest(folder / name) for name in files},
        ),
    )
    print("Sealed cross-projection plan", digest(folder / PIN), flush=True)


def verify(folder, expected, independent=False):
    require(digest(folder / PIN) == expected, "Unrecognized allocation study")
    pin = read(folder / PIN)
    require(
        pin["sources"] == sources() and set(pin["files"]) == {MODELS, SCORES, PANELS},
        "Unknown implementation or inventory",
    )
    for file, sha in pin["files"].items():
        require(digest(folder / file) == sha, "Altered allocation evidence")
    data = [read(folder / k) for k in (MODELS, SCORES, PANELS)]
    require(audit(folder, pin["rank"], *data, independent) == pin["orders"], "Order mismatch")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "freeze", "verify"))
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--folder", type=Path, default=opt.FOLDER)
    p.add_argument("--parent", default=opt.PARENT)
    p.add_argument("--expected")
    args = p.parse_args()
    if args.action == "run":
        run(args.root, args.parent)
    elif args.action == "freeze":
        freeze(args.root, args.parent)
    else:
        require(bool(args.expected), "Supply --expected from the public pin")
        verify(args.folder, args.expected, independent=True)
        print("Independent counts, physical budget, and orders verified for all three seeds.")
