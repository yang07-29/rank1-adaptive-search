"""Distil frozen Qwen scores on SciFact only. No target data or qrels required."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from evaluate import digest, load_scores, read_json
from partial_rank import COLS, GRID, admission, check, inputs, interpolate, posterior

SEEDS = (17, 42, 73)
EPOCHS = 40


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.item = nn.Linear(len(COLS), 32)
        self.hidden = nn.Linear(64, 32)
        self.out = nn.Linear(32, len(GRID))

    def forward(self, x):
        h = self.item(x).tanh()
        g = h.mean(dim=1, keepdim=True).expand_as(h)
        return self.out(self.hidden(torch.cat([h, g], -1)).tanh())


def load(root):
    table = root/"11-pairwise"
    files = {"positions": table/"scifact/positions.json", "model": table/"model.json",
             "scores": root/"06-scifact-rrf-bf16/scores.jsonl", "evidence": root/"15-evidence/scifact.json"}
    manifest = read_json(table/"manifest.json")
    hashes = {n: digest(f) for n, f in files.items()}
    check(hashes["model"] == manifest["model"] and all(hashes[k] == manifest["scifact"][k]
          for k in ("scores", "positions")), "Source snapshot changed")
    check(hashes["evidence"] == read_json(files["evidence"].with_name("manifest.json"))["scifact"]["scores_sha256"],
          "Evidence mismatch")
    positions, evidence, model = (read_json(files[k]) for k in ("positions", "evidence", "model"))
    raw = load_scores(files["scores"], positions)
    ids = sorted(raw, key=lambda q: hashlib.sha256(("student-17:"+q).encode()).digest())
    x, y, order = [], [], []
    for q in ids:
        docs = list(positions[q])
        check(docs == list(raw[q]), "Source alignment")
        f = inputs(positions[q], evidence[q])
        chosen = admission(docs, f, model["retrieval_only"]["full"]["weights"], 20)
        x.append(f)
        y.append([raw[q][d][0] for d in docs])
        order.append([chosen.index(d) for d in docs])
    check(len(ids) == 300, "Expected 300 source queries")
    return ids, np.array(x), np.array(y), np.array(order), hashes


def fit(x, p, rank, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = Student()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.01)
    x, p, rank = map(torch.as_tensor, (x, p, rank))
    target = torch.as_tensor(interpolate(p.numpy())).float()
    rank_rrf = torch.arange(20)[None, :]
    history = []
    for epoch in range(EPOCHS):
        total = 0.
        for idx in torch.randperm(len(x), generator=rng).split(30):
            n = len(idx)
            policy = torch.randint(3, (n, 1), generator=rng)
            random = torch.rand((n, 20), generator=rng).argsort(dim=1)
            priority = torch.where(policy == 0, rank[idx], torch.where(policy == 1, rank_rrf, random))
            seen = priority < 5*torch.randint(4, (n, 1), generator=rng)
            z = torch.cat((x[idx], seen[..., None], (p[idx]*seen)[..., None]), -1).float()
            logits = net(z)
            ce = -(target[idx]*logits.log_softmax(-1)).sum(-1)
            loss = ((ce * ~seen).sum(-1)/(~seen).sum(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.item()*n
        history.append(round(total/len(x), 7))
    state = {name: w.detach().double().numpy() for name, w in net.state_dict().items()}
    # Check the low-dependency deployment path against the trained PyTorch network.
    v = np.where(rank.numpy() < 10, p.numpy(), np.nan)
    z = np.concatenate([x.numpy(), np.isfinite(v)[..., None], np.nan_to_num(v)[..., None]], -1)
    with torch.inference_mode():
        ref = net(torch.as_tensor(z).float()).softmax(-1).numpy()
    check(np.max(np.abs(ref-posterior(x.numpy(), v, [state])[0])) < 2e-6, "Export changed predictions")
    return state, history


def diagnose(prob, target):
    point = prob @ GRID
    return {"mae": float(abs(point-target).mean()),
            "cross_entropy": float(-(interpolate(target)*np.log(prob.clip(1e-12))).sum(-1).mean()),
            "crps_grid": float(((np.cumsum(prob, -1)[:, :-1] -
                                 (target[:, None] <= GRID[:-1]))**2).mean())}


def train(root, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ids, x, y, ranks, hashes = load(root)
    nets = [fit(x[60:], y[60:], ranks[60:], seed)[0] for seed in SEEDS]
    mask = ranks[:60] < 10
    pred = posterior(x[:60], np.where(mask, y[:60], np.nan), nets).mean(0)[~mask]
    prior = interpolate(y[60:]).mean((0, 1))
    test = {"held_queries": ids[:60], "held_pairs": int((~mask).sum()),
            "conditional": diagnose(pred, y[:60][~mask]),
            "histogram": diagnose(np.broadcast_to(prior, pred.shape), y[:60][~mask])}
    states, histories = zip(*(fit(x, y, ranks, seed) for seed in SEEDS))
    out.mkdir(parents=True, exist_ok=True)
    saved = dict(columns=COLS, grid=GRID.tolist(), seeds=SEEDS, prior=interpolate(y).mean((0, 1)).tolist(),
                 states=[{k: v.tolist() for k, v in st.items()} for st in states])
    model = out/"student.json"
    model.write_text(json.dumps(saved, separators=(",", ":"), allow_nan=False)+"\n", encoding="utf8", newline="\n")
    info = dict(training="scifact", queries=len(x), epochs=EPOCHS, seeds=SEEDS, loss_history=histories,
                parameters_per_student=sum(v.size for v in states[0].values()), torch=str(torch.__version__),
                numpy=np.__version__, sha256=hashes, model_sha256=digest(model), validation=test)
    (out/"training.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    print(info["parameters_per_student"], test["conditional"], test["histogram"], digest(model))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT/"reports")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.reports, args.out)
