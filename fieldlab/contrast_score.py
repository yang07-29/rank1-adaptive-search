"""Run equal inference slates on the old forum task and a separate unkeyed contrast input."""

import argparse
import gc
from pathlib import Path
import torch

from . import contrast_data as data
from .contrast_train import model, source_proof
from .decoder import score
from .io import GROUPS, OUT, digest, fingerprint, read, require, write
from .policy import cheap_order, mix
from .predict import cached, plan


def scoring_sources():
    folder = Path(__file__).parent
    return {
        **source_proof(),
        **{
            n: digest(folder / (n + ".py"))
            for n in ("contrast_score", "contrast_proof", "predict", "policy", "provenance")
        },
    }


def guards(root):
    base = data.previous(root)
    frozen = read(base / "frozen.json")
    for path in ("fitted.json", "split.json", "training.json"):
        require(digest(base / path) == frozen["files"][path], "Primary data changed")
    requested = data.guard(read(base / "split.json")["groups"])
    cfg = read(base / "fitted.json")["config"]
    require(
        cfg["reader"] == "joint-full-" + data.DEPLOYED and cfg["weight"] == 0.5,
        "Reader selection changed",
    )
    audit, flat = {}, []
    for g in GROUPS:
        calls = plan(root, g, "joint")
        inputs, _ = cached(root / OUT / "tokens" / "joint-full", g, calls)
        file = "evidence/" + g + ".json.gz"
        require(digest(base / file) == frozen["files"][file], "Forum inventory changed")
        rows = read(base / file)
        positions = {q: i for i, q in enumerate(calls)}
        for q in requested[g]:
            before = cheap_order(rows[q], cfg)
            require(set(before[:10]) == set(calls[q]), "Candidate alignment drift")
            start = positions[q] * 10
            selected = [inputs[start + calls[q].index(d)] for d in before[:6]]
            flat.extend(selected)
            audit[g + "/" + q] = dict(before=before, lengths=list(map(len, selected)))
        print("Fixed prefix", g, len(requested[g]), flush=True)
    require(len(flat) == 9216, "Wrong held-out slice")
    return flat, audit


def single(root, name, current, old, guard, tokens):
    folder = root / data.RUN
    resume = folder / "outputs" / (name + ".json.gz")
    parent = read(data.previous(root) / "training.json")[data.DEPLOYED]["adapter_sha256"]
    if name == "parent":
        adapter = root / OUT / "models" / data.DEPLOYED
        sha = parent
    else:
        adapter = folder / "models" / name
        meta = read(adapter / "run.json")
        require(meta["sources"] == source_proof() and meta["parent"] == parent, "Training mismatch")
        sha = meta["adapter"]
    identity = dict(sources=scoring_sources(), adapter=sha, tokens=tokens)
    if resume.exists():
        require(read(resume)["identity"] == identity, "Incompatible scoring resume")
        print("Already scored", name, flush=True)
        return
    tok, wrapped, head = model(root, adapter, sha, trainable=False)
    base = wrapped.get_base_model()
    target, bill = score(base, head, current, tok.pad_token_id)
    saved, paid = score(base, head, old, tok.pad_token_id)
    require(len(target) == 4 * 1383 and len(saved) == 6 * len(guard) == 9216, "Incomplete run")
    rankings = []
    for n, item in enumerate(guard.values()):
        row = saved[n * 6 : n * 6 + 6]
        order = mix(item["before"], row, 0.5)
        rankings.append([item["before"].index(d) for d in order[:6]])
    write(
        resume,
        dict(
            identity=identity,
            nev=[target[i : i + 4] for i in range(0, len(target), 4)],
            forum=[saved[i : i + 6] for i in range(0, len(saved), 6)],
            rankings=rankings,
            bill=dict(new=bill, old=paid),
        ),
    )
    print("Scored", name, bill, paid, flush=True)


def run(root):
    from transformers import AutoTokenizer
    from .decoder import checkpoint

    folder = root / data.RUN
    require(not (folder / "release/frozen.json").exists(), "Study already sealed")
    unkeyed = read(folder / "unkeyed.json.gz")
    require(
        len(unkeyed) == 1383 and all(len(a) == len(b) == 2 for a, b in unkeyed),
        "Bad input inventory",
    )
    tok = AutoTokenizer.from_pretrained(checkpoint(root), local_files_only=True)
    current = [x for rows in data.encode(tok, unkeyed) for x in rows]
    old, guard = guards(root)
    tokens = dict(
        new=fingerprint(current),
        old=fingerprint(old),
        cases=fingerprint(guard),
        bare=fingerprint(unkeyed),
    )
    for name in data.NAMES:
        single(root, name, current, old, guard, tokens)
        gc.collect()
        torch.cuda.empty_cache()
    release = folder / "release"
    table, meta, traces = {}, {}, {}
    for name in data.NAMES:
        table[name] = read(folder / "outputs" / (name + ".json.gz"))
        if name != "parent":
            path = folder / "models" / name
            meta[name] = read(path / "run.json")
            require(meta[name]["curve"] == digest(path / "curve.json"), "History differs")
            traces[name] = read(path / "curve.json")
    pack = dict(guard=guard, lengths=list(map(len, current)), outputs=table)
    files = {"scores.json.gz": pack, "training.json": meta, "steps.json.gz": traces}
    for name, obj in files.items():
        write(release / name, obj)
    from .contrast_proof import projection_report, validate

    info = dict(
        main=data.PREVIOUS,
        projection_check=projection_report(traces),
        revision=data.REVISION,
        sources=scoring_sources(),
        inputs=tokens,
        arms=list(data.NAMES),
        primary=["step", "grad"],
        tolerance=0.01,
        files={name: digest(release / name) for name in files},
    )
    print(
        "Strict projection diagnostic, before scoring review", info["projection_check"], flush=True
    )
    validate(release, info, data.previous(root))
    pin = release / "frozen.json"
    write(pin, info)
    print("Sealed paired transfer", digest(pin), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    run(p.parse_args().root)
