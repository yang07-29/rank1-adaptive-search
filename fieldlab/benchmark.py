"""Warm-device, batch and single-request checks with actual on-demand Qwen calls, no qrels."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
import random

import numpy as np
import torch
import torch.nn.functional as F

from .decoder import collate, LABELS
from .freeze import allocate
from .io import GROUPS, OUT, questions, read, require, selected, write
from .runtime import Search, budgeted_read

POLICIES = ("fixed0", "fixed6", "fixed10", "probe6", "token_cap")
BATCH = 24


def summarize(values):
    a = np.asarray(values, dtype=float)
    return dict(
        n=len(values), median=float(np.median(a)), p95=float(np.quantile(a, 0.95)), mean=float(a.mean())
    )


@torch.inference_mode()
def compare_projection(engine, items):
    """Fair reference: project the final valid hidden vector to all words, not all sequence positions."""
    tok, base, head = engine.reranker
    rows = [x["ids"][d] for x in items for d in x["front"][:10]]
    differences = []
    changed = top_changed = 0
    from .decoder import batches

    ref = np.empty(len(rows))
    new = np.empty(len(rows))
    states = []
    for idx in batches(rows, token_cap=8192):
        ids, last = collate([rows[j] for j in idx], tok.pad_token_id, base.device)
        h = base.model(input_ids=ids, use_cache=False).last_hidden_state
        one = h[torch.arange(len(idx), device=h.device), last]
        states.append(one.contiguous())
        logits = base.lm_head(one)[:, list(LABELS)].float()
        two = F.linear(one.float(), head)
        ref[idx] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
        new[idx] = (two[:, 1] - two[:, 0]).cpu().numpy()
        differences.extend((two.softmax(-1)[:, 1] - logits.softmax(-1)[:, 1]).abs().cpu().tolist())
    changed = int(((ref > 0) != (new > 0)).sum())
    top_changed = int((ref.reshape(-1, 10).argmax(1) != new.reshape(-1, 10).argmax(1)).sum())
    # Avoid comparing different decoder runs. The sole variable here is the output projection.
    x = torch.cat(states)[:64].contiguous()

    def measure(fn):
        for _ in range(8):
            fn()
        torch.cuda.synchronize()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        values = []
        for _ in range(12):
            begin.record()
            for _ in range(32):
                fn()
            end.record()
            end.synchronize()
            values.append(begin.elapsed_time(end) / 32)
        return summarize(values)

    return dict(
        pairs=len(rows),
        queries=len(items),
        absolute_probability_error=summarize(differences),
        max_probability_error=max(differences),
        binary_disagreements=changed,
        top1_changed=top_changed,
        benchmark_batch=len(x),
        vocabulary=base.lm_head.out_features,
        all_words_ms=measure(lambda: base.lm_head(x)[:, list(LABELS)].float()),
        two_rows_ms=measure(lambda: F.linear(x.float(), head)),
    )


def batch(engine, texts, keys, policy):
    start = perf_counter()
    retrieved = engine.retrieve(texts, exclude=keys)
    t1 = perf_counter()
    items, bill = engine.front(texts, retrieved)
    for x, k in zip(items, keys, strict=True):
        x["key"] = k
    if policy != "fixed0":
        engine.tokenize(texts, items)
    t2 = perf_counter()
    rows, passes = budgeted_read(items, engine.reader, policy, engine.cfg)
    torch.cuda.synchronize()
    end = perf_counter()
    result = dict(
        queries=len(keys),
        mode=policy,
        retrieve=1000 * (t1 - start),
        prepare=1000 * (t2 - t1),
        read=1000 * (end - t2),
        total=1000 * (end - start),
        front_pairs=bill["pairs"],
        front_tokens=bill["tokens"],
        reader_pairs=sum(passes),
        reader_tokens=sum(r["tokens"] for r in rows),
        passes=passes,
    )
    return result, items, rows


def run(root, folder):
    from .server import check

    start = perf_counter()
    engine = Search(root, "cuda", release=folder).open("unix")
    loading = perf_counter() - start
    check(engine)
    rng = random.Random(42)
    data = selected(root)
    logs, alignment, heads = [], {}, None
    config = engine.cfg
    torch.cuda.reset_peak_memory_stats()
    for g in GROUPS:
        engine.open(g)
        raw = questions(root, g)
        keys = data[g]["test"][:BATCH]
        texts = [raw[k] for k in keys]
        archived = read(folder / "evidence" / (g + ".json.gz"))
        source = {q: archived[q] for q in keys}
        plan = allocate(source, config)
        order = list(POLICIES)
        rng.shuffle(order)
        comparison = Counter()
        times = {}
        for policy in order:
            bill, items, rows = batch(engine, texts, keys, policy)
            logs.append(dict(group=g, **bill))
            times[policy] = bill
            for q, r, x in zip(keys, rows, items, strict=True):
                required = (
                    plan[q]["counts"][policy] if policy in ("probe6", "token_cap") else int(policy[5:])
                )
                comparison[policy + "_different_count"] += int(r["bill"] != required)
                if policy == "fixed10":
                    comparison["queries"] += 1
                    comparison["top20_same"] += int(source[q]["orders"]["joint"] == x["order"])
                    gold = source[q]["scores"][config["reader"]]
                    ref = source[q]["orders"]["joint"]
                    reference = dict(zip(ref[:10], gold, strict=True))
                    for d, score in r["observed"].items():
                        if d in reference:
                            comparison["shared_scores"] += 1
                            comparison["sum_abs_margin_error"] += abs(score - reference[d])
                            comparison["binary_changes"] += int((score > 0) != (reference[d] > 0))
            if policy == "fixed10" and heads is None:
                heads = compare_projection(engine, items)
        require(
            times["fixed6"]["reader_pairs"] == times["probe6"]["reader_pairs"] == 6 * BATCH,
            "Live pair budget mismatch",
        )
        require(
            times["token_cap"]["reader_tokens"] <= times["fixed6"]["reader_tokens"],
            "Live token overrun",
        )
        alignment[g] = dict(comparison)
        for i in range(6):
            # A one-query request under probe6 necessarily reverts to six. No 2+4 double pass needed.
            modes = ["fixed0", "fixed6", "fixed10"]
            rng.shuffle(modes)
            for policy in modes:
                bill, _, _ = batch(engine, texts[i : i + 1], keys[i : i + 1], policy)
                logs.append(dict(group=g, **bill))
        print(g, "controlled", comparison, flush=True)
    groups = defaultdict(list)
    for r in logs:
        groups[f"{r['mode']}-{r['queries']}"].append(r)
    summary = {}
    for name, rows in groups.items():
        summary[name] = {
            k: summarize([r[k] for r in rows])
            for k in ("total", "retrieve", "prepare", "read", "reader_pairs", "reader_tokens")
        }
        summary[name]["qps"] = sum(r["queries"] for r in rows) / sum(r["total"] for r in rows) * 1000
    report = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        batch=BATCH,
        initial_seconds=loading,
        peak_allocated=torch.cuda.max_memory_allocated(),
        reader=config["reader"],
        front=config["front"],
        summary=summary,
        alignment=alignment,
        projection=heads,
        logs=logs,
    )
    write(folder / "latency.json", report)
    print("Benchmark complete", round(perf_counter() - start, 2), "seconds", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--release", type=Path)
    a = p.parse_args()
    run(a.root, a.release or a.root / OUT / "release")
