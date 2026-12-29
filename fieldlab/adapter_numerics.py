"""Isolate packing, token positions and arithmetic on an observed BF16 reversal.

This script needs the private portable workspace plus the numerical recording
from adapter_shapes. No hidden state, token or question text is serialized.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path

from .adapter_shapes import INDEX, TARGET
from .adapter_tree import load, switches
from .io import corpus, digest, fingerprint, read, require, write

MASK = 245
OTHER = "4004"
PROBES = (TARGET, OTHER)
STYLES = ("ten", "five", "padded", "neighbours", "tail", "permuted")


def prepare(seqs, ids, which, pad, token):
    """Build fixed rows in pure Python. The last index always denotes a real token."""
    require(which in STYLES and token != pad, "Unknown treatment or same filler")
    require(len(ids) == len(set(ids)) == len(seqs) == 10, "Expected ten prompts")
    require(set(PROBES) <= set(ids), "Lost the tracked pair")
    order = sorted(range(10), key=lambda i: (len(seqs[i]), i))
    if which == "permuted":
        order.reverse()
    chunks = [order[:5], order[5:]] if which in ("five", "padded") else [order]
    groups = []
    for p in chunks:
        width = (
            max(map(len, seqs)) if which == "padded" else max(len(seqs[i]) for i in p)
        )
        rows = []
        for i in p:
            seq = seqs[i]
            if which == "neighbours" and ids[i] not in PROBES:
                seq = [token] * len(seq)
            rows.append(seq + [token if which == "tail" else pad] * (width - len(seq)))
        groups.append((p, rows, [len(seqs[i]) - 1 for i in p]))
    return groups


@contextmanager
def track(model, indices):
    """Observe precisely two last-token exits, never changing block outputs."""
    states = []
    handles = []

    def hook(_module, _args, out):
        y = out[0] if isinstance(out, tuple) else out
        states.append(y[indices].detach().clone())

    try:
        for layer in model.model.layers:
            handles.append(layer.register_forward_hook(hook))
        yield states
    finally:
        for h in handles:
            h.remove()


def forward(base, head, examples, ids, candidates):
    import torch

    from .decoder import margins

    captured = {}
    results = {}
    for indices, rows, last in examples:
        names = [ids[i] for i in indices]
        probes = [s for s in PROBES if s in names]
        require(probes, "Expected one or more probes per part")
        x = torch.tensor(rows, device=head.device, dtype=torch.long)
        tail = torch.tensor(last, device=head.device, dtype=torch.long)
        where = torch.tensor([names.index(s) for s in probes], device=head.device)
        with track(base, (where, tail[where])) as layers:
            values = margins(base, head, x, tail)
        require(len(layers) == 28, "Missing layer in trace")
        results.update(zip(names, values.cpu().tolist(), strict=True))
        y = torch.stack(layers).cpu()
        for j, doc in enumerate(probes):
            captured[doc] = y[:, j].double()
    return [results[k] for k in candidates], captured


def difference(ref, observed):
    import torch

    result = {}
    for doc in PROBES:
        a = ref[doc]
        change = observed[doc] - a
        largest = change.abs().amax(-1).tolist()
        norm = torch.linalg.vector_norm(a, dim=-1).clamp_min(1e-12)
        ratio = torch.linalg.vector_norm(change, dim=-1) / norm
        result[doc] = dict(
            absolute=largest,
            relative=ratio.tolist(),
            first=next((i for i, x in enumerate(largest) if x > 0), None),
        )
    return result


def series(base, head, settings, ids, candidates):
    import torch

    capture = {}
    for name, examples in settings.items():
        margins, observed = forward(base, head, examples, ids, candidates)
        repeat, second = forward(base, head, examples, ids, candidates)
        require(
            margins == repeat
            and all(torch.equal(observed[k], second[k]) for k in PROBES),
            "A repeated execution is not identical",
        )
        if name == "ten":
            reference = observed
        sizes = [[len(rows), len(rows[0])] for _, rows, _ in examples]
        capture[name] = dict(
            dimensions=sizes,
            margins=margins,
            probes=difference(reference, observed),
            repeated=True,
        )
        pair = [margins[candidates.index(k)] for k in PROBES]
        print(name, sizes, "target minus comparison", pair[0] - pair[1], flush=True)
    return capture


def run(root, table, output):
    import torch

    from .decoder import tokenize

    archive = read(table)
    session, meta, tok, base, head, groups = load(root)
    require(
        archive["evidence"]["meta"] == meta
        and archive["evidence"]["question"] == INDEX + 1,
        "Use the same model, device, and inputs",
    )
    record = session["queries"][INDEX]
    ids, candidates = record["forward_ids"], record["ids"]
    _, full = corpus(root, session["site"])
    seqs, _ = tokenize(tok, [(record["query"], full[d]) for d in ids], 4096)
    require(
        fingerprint(list(zip(ids, seqs, strict=True)))
        == record["sha256"]
        == archive["evidence"]["inputs"],
        "Prompt drift",
    )
    del full
    settings = {
        name: prepare(seqs, ids, name, tok.pad_token_id, seqs[0][0]) for name in STYLES
    }
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    require(
        not torch.backends.cuda.matmul.allow_tf32
        and base.config._attn_implementation == "sdpa",
        "Expected SDPA with TF32 disabled",
    )
    traces = {}
    with switches(groups) as toggle, torch.inference_mode():
        for step in range(4):
            toggle(step, (MASK >> (2 * step)) & 3)
        for mode in ("bf16", "fp32"):
            if mode == "fp32":
                torch.cuda.empty_cache()
                base.float()
                torch.cuda.empty_cache()
            dtype = torch.float32 if mode == "fp32" else torch.bfloat16
            require(
                all(
                    block.self_attn.q_proj.base_layer.weight.dtype == dtype
                    for block in base.model.layers
                )
                and head.dtype == torch.float32,
                "Different decoder or head precision",
            )
            print(mode, "active bytes", torch.cuda.memory_allocated(), flush=True)
            traces[mode] = series(base, head, settings, ids, candidates)
            if mode == "bf16":
                for n, name in enumerate(("ten", "five")):
                    require(
                        traces[mode][name]["margins"]
                        == archive["rows"][n]["scores"][MASK],
                        "Hooks or arithmetic changed the original symptom",
                    )
    write(
        output,
        dict(
            meta=meta,
            source=digest(table),
            code=digest(Path(__file__)),
            inputs=record["sha256"],
            probes=list(PROBES),
            mask=MASK,
            traces=traces,
        ),
    )
    print("Complete", digest(output), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists() or not a.output.name.endswith(".json.gz"):
        p.error("Use a new --output ending in .json.gz")
    run(a.root, a.table, a.output)
