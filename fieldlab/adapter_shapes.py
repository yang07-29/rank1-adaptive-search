"""Re-score every setting of one unlabelled diagnostic with four batch shapes.

This deliberately uses the public decoder from its first to its final layer,
without the intervention tree's activation reuse. It requires the same BF16 GPU
setup as the recorded example and a privately prepared portable workspace.
"""

import argparse
from pathlib import Path
from time import perf_counter

from .adapter_tree import load, switches
from .io import corpus, digest, fingerprint, read, require, write

SHAPES = (10, 5, 2, 1)
INDEX = 8
TARGET = "130700"


def collect(width, seqs, forward, candidates, tok, base, head, groups):
    import torch

    from .decoder import batches, collate, margins

    parts = list(batches(seqs, 12288, max_pairs=width))
    ordered = [forward[i] for part in parts for i in part]
    perm = [ordered.index(k) for k in candidates]
    require(sorted(perm) == list(range(10)), "Misaligned reader inputs")
    prepared = [
        collate([seqs[i] for i in part], tok.pad_token_id, head.device)
        for part in parts
    ]
    dims = [list(ids.shape) for ids, _ in prepared]
    results = []
    torch.cuda.synchronize()
    begin = perf_counter()
    with switches(groups) as toggle, torch.inference_mode():
        for k in range(256):
            for level in range(4):
                toggle(level, (k >> (2 * level)) & 3)
            scores = torch.cat(
                [margins(base, head, ids, last) for ids, last in prepared]
            )
            results.append(scores[perm].cpu().tolist())
            if (k + 1) % 64 == 0:
                print("Batch cap", width, "checked", k + 1, "of 256", flush=True)
    require(
        not any(m.disable_adapters for g in groups for m in g), "Adapter state leaked"
    )
    return dict(
        width=width,
        shapes=dims,
        scores=results,
        elapsed_ms=1000 * (perf_counter() - begin),
    )


def run(root, table, output):
    from .decoder import tokenize

    archive = read(table)
    session, meta, tok, base, head, groups = load(root)
    require(
        archive["meta"] == meta, "Use the same model, device, and software versions"
    )
    record = session["queries"][INDEX]
    source = archive["rows"][INDEX]
    forward, candidates = record["forward_ids"], record["ids"]
    _, full = corpus(root, session["site"])
    seqs, _ = tokenize(tok, [(record["query"], full[d]) for d in forward], 4096)
    identity = fingerprint(list(zip(forward, seqs, strict=True)))
    require(identity == record["sha256"] == source["inputs"], "Input drift")
    require(
        [len(seqs[forward.index(d)]) for d in candidates] == record["tokens"],
        "Prompt lengths changed",
    )
    evidence = dict(
        meta=meta,
        source=digest(table),
        code=digest(Path(__file__)),
        inputs=identity,
        question=INDEX + 1,
        target=TARGET,
    )
    rows = []
    partials = output.with_name(output.name + ".work")
    for width in SHAPES:
        path = partials / f"cap-{width}.json.gz"
        if not path.exists():
            row = collect(width, seqs, forward, candidates, tok, base, head, groups)
            write(path, dict(evidence=evidence, row=row))
        part = read(path)
        row = part["row"]
        require(
            part["evidence"] == evidence
            and row["width"] == width
            and len(row["scores"]) == 256,
            "A partial result comes from a different run",
        )
        if width == 10:
            require(
                row["scores"] == source["scores"],
                "Independent full-depth results differ",
            )
        rows.append(row)
        print(
            "Completed",
            width,
            row["shapes"],
            round(row["elapsed_ms"]),
            "ms",
            flush=True,
        )
    write(output, dict(evidence=evidence, rows=rows))
    print("Complete", digest(output), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists() or not a.output.name.endswith(".json.gz"):
        p.error("Supply a new --output ending in .json.gz")
    run(a.root, a.table, a.output)
