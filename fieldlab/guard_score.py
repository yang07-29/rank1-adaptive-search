"""Score a separately trained stored-step control. Only blinded inputs are read."""

import argparse
import gc
from pathlib import Path

import torch

from . import contrast_data as data, contrast_proof as ref, guard_proof as proof
from .contrast_score import guards
from .contrast_train import model
from .decoder import checkpoint, score
from .io import digest, fingerprint, read, require, write
from .policy import mix


def evaluate(root, name, folder, inputs, current, old, panels, meta):
    dest = folder / "outputs" / (name + ".json.gz")
    adapter = folder / "models" / name
    sha = meta["adapter"]
    require(
        meta["sources"] == ref.check_source(proof.TRAIN)
        and digest(adapter / "adapter_model.safetensors") == sha,
        "Training identity changed",
    )
    signature = dict(sources=ref.check_source(proof.CODE), adapter=sha, tokens=inputs)
    if dest.exists():
        output = read(dest)
        require(output["identity"] == signature, "Wrong checkpoint resume")
        return output
    tok, wrapped, head = model(root, adapter, sha, trainable=False)
    base = wrapped.get_base_model()
    target, bill = score(base, head, current, tok.pad_token_id)
    saved, paid = score(base, head, old, tok.pad_token_id)
    require(len(target) == 5532 and len(saved) == 6 * len(panels) == 9216, "Incomplete run")
    rows = [saved[i : i + 6] for i in range(0, len(saved), 6)]
    rankings = []
    for item, row in zip(panels.values(), rows, strict=True):
        before = item["before"]
        order = mix(before, row, 0.5)
        rankings.append([before.index(d) for d in order[:6]])
    output = dict(
        identity=signature,
        nev=[target[i : i + 4] for i in range(0, len(target), 4)],
        forum=rows,
        rankings=rankings,
        bill=dict(new=bill, old=paid),
    )
    write(dest, output)
    print("Scored", name, bill, paid, flush=True)
    return output


def run(root):
    from transformers import AutoTokenizer

    base = root / data.RUN
    folder = base / "guard"
    release = base / "release"
    target = release / "guard-frozen.json"
    require(not target.exists(), "Already sealed")
    original = digest(release / "frozen.json")
    ref.inspect(release, original)
    unkeyed = read(base / "unkeyed.json.gz")
    tok = AutoTokenizer.from_pretrained(checkpoint(root), local_files_only=True)
    current = [x for rows in data.encode(tok, unkeyed) for x in rows]
    old, panels = guards(root)
    inputs = dict(
        new=fingerprint(current),
        old=fingerprint(old),
        cases=fingerprint(panels),
        bare=fingerprint(unkeyed),
    )
    require(inputs == read(release / "frozen.json")["inputs"], "Changed token ids or input panels")
    table, meta, traces = {}, {}, {}
    for name in proof.NAMES:
        path = folder / "models" / name
        meta[name] = read(path / "run.json")
        traces[name] = read(path / "curve.json")
        require(meta[name]["curve"] == fingerprint(traces[name]), "History differs")
        table[name] = evaluate(root, name, folder, inputs, current, old, panels, meta[name])
        gc.collect()
        torch.cuda.empty_cache()
    result = dict(guard=panels, lengths=list(map(len, current)), outputs=table)
    files = {
        "guard-scores.json.gz": result,
        "guard-training.json": meta,
        "guard-steps.json.gz": traces,
    }
    for name, obj in files.items():
        write(release / name, obj)
    info = dict(
        contrast=original,
        sources=ref.check_source(proof.CODE),
        inputs=inputs,
        arms=list(proof.NAMES),
        primary=["guard", "step"],
        files={name: digest(release / name) for name in files},
    )
    _, _, _, audit = proof.validate(release, info)
    print(audit, "numerical check", proof.passed(audit), flush=True)
    write(target, info)
    print("Sealed stored-step transfer", digest(target), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    run(p.parse_args().root)
