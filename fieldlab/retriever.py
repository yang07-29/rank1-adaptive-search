"""Train a shared dual encoder. Use component labels only to filter likely false negatives."""

import argparse
import math
from pathlib import Path
import random
from time import monotonic

import torch
import torch.nn.functional as F
from .io import GROUPS, OUT, digest, fingerprint, require, write
from .index import dense_model, retrieve
from .train import dataset

VARIANTS = ("batch", "hard", "shielded")
BATCH = 64
EPOCHS = 2
TEMPERATURE = 0.05


def sample(rows, rng, include_negatives):
    """Exactly one designated positive per anchor, optionally one labeled hard negative."""
    anchors, positive, negative = [], [], []
    aq, ap, an = [], [], []
    for row in rows:
        components = row["components"]
        i, j = rng.randrange(len(row["positive"])), rng.randrange(len(row["negative"]))
        anchors.append(row["query"])
        positive.append(row["positive"][i])
        negative.append(row["negative"][j])
        aq.append(components[0])
        ap.append(components[1 + i])
        an.append(components[1 + len(row["positive"]) + j])
    require(aq == ap and all(a != b for a, b in zip(aq, an)), "Bad component annotation")
    if include_negatives:
        return anchors, positive + negative, aq, ap + an
    return anchors, positive, aq, ap


def exclusion_mask(left, right, device):
    """Block other batch members in the same positive component. Keep the diagonal target."""
    require(len(right) >= len(left) and left == right[: len(left)], "Positive row misalignment")
    codes = {key: i for i, key in enumerate(sorted(set(left + right)))}
    ids = torch.tensor([codes[k] for k in right], device=device)
    forbidden = ids[: len(left), None] == ids[None, :]
    forbidden.fill_diagonal_(False)
    return forbidden


def contrastive(q, d, mask=None):
    scores = (q @ d.T) / TEMPERATURE
    if mask is not None:
        scores = scores.masked_fill(mask, -torch.inf)
    return F.cross_entropy(scores, torch.arange(len(q), device=scores.device))


def train(root, variant, seed=42):
    from transformers import get_cosine_schedule_with_warmup, set_seed

    set_seed(seed)
    rng = random.Random(seed)
    start = monotonic()
    out = root / OUT / "models" / f"encoder-{variant}-{seed}"
    require(not (out / "run.json").exists(), "Encoder already trained")
    data, audit = dataset(root)
    tok, model = dense_model(root)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01, fused=True)
    steps = math.ceil(len(data) / BATCH) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, round(0.06 * steps), steps)
    curves, trace, tokens, matches = [], [], 0, 0
    for epoch in range(EPOCHS):
        order = list(range(len(data)))
        rng.shuffle(order)
        for k in range(0, len(order), BATCH):
            batch = [data[i] for i in order[k : k + BATCH]]
            q, d, left, right = sample(batch, rng, variant != "batch")
            trace.append(fingerprint([q, d]))
            inputs = tok(q + d, return_tensors="pt", padding=True, truncation=True, max_length=128)
            tokens += int(inputs["attention_mask"].sum())
            mask = exclusion_mask(left, right, model.device)
            matches += int(mask.sum())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw = model(**inputs.to(model.device)).last_hidden_state[:, 0, :]
            vectors = F.normalize(raw.float(), dim=1)
            loss = contrastive(
                vectors[: len(q)], vectors[len(q) :], mask if variant == "shielded" else None
            )
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            curves.append(dict(step=len(curves) + 1, loss=float(loss.detach()), grad_norm=float(grad)))
            if len(curves) % 50 == 0:
                print(variant, curves[-1], flush=True)
    model.eval()
    model.save_pretrained(out, safe_serialization=True)
    report = dict(
        variant=variant,
        seed=seed,
        epochs=EPOCHS,
        batch=BATCH,
        tau=TEMPERATURE,
        examples=len(data) * EPOCHS,
        steps=steps,
        tokens=tokens,
        off_diagonal_matches=matches,
        data_sha256=audit["groups_sha256"],
        batch_sha256=fingerprint(trace),
        weights_sha256=digest(out / "model.safetensors"),
        seconds=monotonic() - start,
        trainable=sum(v.numel() for v in model.parameters() if v.requires_grad),
        device=torch.cuda.get_device_name(),
    )
    write(out / "curve.json", curves)
    write(out / "run.json", report)
    print(report, flush=True)
    return tok, model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=VARIANTS)
    p.add_argument("--root", type=Path, default=Path("."))
    a = p.parse_args()
    pair = train(a.root, a.variant)
    for group in GROUPS:
        retrieve(a.root, group, a.variant, pair)
