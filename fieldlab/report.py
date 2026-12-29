"""Evaluation entry point. Require the exact previously published freeze fingerprint."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .assemble import RELEASE, SEEDS, token_key
from .ask import source
from .freeze import proof, source_hashes, unpack_orders
from .io import GROUPS, OUT, REPO, digest, file_for, read, require, write
from .policy import FIXED, VARIABLE
from .statistics_ir import REPS, comparisons, connected, measure, metrics_summary

PAIRS = {
    "primary": ("mix-pool-title-masked-42", "prior_anchor"),
    "context_static": ("prior_context", "prior_static"),
    "retrieval_only": ("joint", "full_rrf"),
    "retrieval_dense": ("joint", "full_bge"),
    "retrieval_prior": ("joint", "prior_anchor"),
    "retrieval_four_fields": ("linear_both", "linear_full"),
    "field_only": ("bge_title_0", "full_bge"),
    "title_training": ("pool", "bge_title_0"),
    "masking": ("pool-title-masked-42", "pool-title-softmax-42"),
    "graph_mask": ("shielded_title_0", "hard_title_0"),
    "explicit_negatives": ("hard_title_0", "batch_title_0"),
    "joint_qqp": ("joint-title-masked-42", "joint-title-base"),
    "reading_body": ("joint-full-base", "joint-title-base"),
    "mining": ("joint-full-mined-42", "joint-full-random-42"),
    "screening": ("joint-full-screened-42", "joint-full-mined-42"),
    "mining_net": ("joint-full-screened-42", "joint-full-random-42"),
    "switch_only": ("joint-full-screened-42", "joint-full-matched-42"),
    "fallback_only": ("joint-full-matched-42", "joint-full-mined-42"),
    "adapt_body": ("joint-full-screened-42", "joint-full-base"),
    "front_end": ("fixed0", "joint"),
    "reader_gain": ("fixed10", "fixed0"),
    "full_vs_prior": ("fixed10", "prior_anchor"),
    "cheap_vs_prior": ("fixed0", "prior_anchor"),
    "probe_vs_six": ("probe6", "fixed6"),
    "probe_vs_blind": ("probe6", "blind6"),
    "probe_vs_all": ("probe6", "fixed10"),
    "token_vs_six": ("token_cap", "fixed6"),
    "token_vs_all": ("token_cap", "fixed10"),
    "token_vs_front": ("token_cap", "fixed0"),
}
for seed in SEEDS:
    PAIRS[f"objective_{seed}"] = (f"pool-title-masked-{seed}", f"pool-title-point-{seed}")

PANEL_PAIRS = {
    "transfer": ("title-masked-42", "title-base"),
    "mining": ("full-mined-42", "full-random-42"),
    "screening": ("full-screened-42", "full-mined-42"),
    "mining_net": ("full-screened-42", "full-random-42"),
    "switch_only": ("full-screened-42", "full-matched-42"),
    "fallback_only": ("full-matched-42", "full-mined-42"),
    "vs_bge": ("full-screened-42", "full-bge"),
    "vs_lucene": ("full-screened-42", "lucene"),
}
for seed in SEEDS:
    PANEL_PAIRS[f"objective_{seed}"] = (f"title-masked-{seed}", f"title-point-{seed}")


def verify(folder, expected):
    require(
        len(expected) == 64 and digest(folder / "frozen.json") == expected, "Wrong public freeze hash"
    )
    snap = read(folder / "frozen.json")
    proof(folder, snap["files"])
    require(snap["source"] == source_hashes(), "Scoring code has changed since the freeze")
    require(snap["primary"] == list(PAIRS["primary"]), "Wrong primary comparison")


def cqa_labels(root, folder):
    splits = read(folder / "split.json")["groups"]
    out, checks = {}, {}
    for g, s in splits.items():
        p = file_for(root, g, "qrels/test.tsv")
        wanted = {q: {} for q in s["test"]}
        with p.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                q, d, v = r["query-id"], r["corpus-id"], float(r["score"])
                if q in wanted and v > 0:
                    require(q != d and v == 1.0, "Unexpected nonbinary judgment")
                    wanted[q][d] = 1
        require(all(wanted.values()), "Missing positive judgment")
        out[g] = wanted
        checks[g] = digest(p)
    return dict(labels=out, source_sha256=checks)


def manual_labels(root, folder):
    panel = read(folder / "manual.json.gz")["panels"]
    out, checks = {}, {}
    for part in ("dev", "test"):
        path = source(root, part + ".txt")
        with path.open(encoding="utf-8") as f:
            for line in f:
                q, positive, candidate, _ = line.rstrip("\r\n").split("\t")
                require(
                    panel[q]["ids"] == candidate.split() and panel[q]["split"] == part,
                    "Candidate mismatch",
                )
                rel = {d: 1 for d in positive.split()}
                require(set(rel) <= set(candidate.split()), "Out-of-panel judgment")
                out[q] = rel
        checks[part] = digest(path)
    require(len(out) == 400, "Incomplete manual qrels")
    return dict(labels=out, source_sha256=checks)


def differences(utility, pairs):
    d = {key: utility[left] - utility[right] for key, (left, right) in pairs.items()}
    d["objective"] = np.mean([d[f"objective_{s}"] for s in SEEDS], axis=0)
    return d


def budget(random_utility, allocations, front_cost, keys):
    u = random_utility
    n = len(keys)
    frac = (n // 2) / n
    chance = frac * (u["fixed2"] + u["fixed10"]) + (n % 2) * u["fixed6"] / n
    stats = {}
    lengths = np.asarray([allocations[q]["tokens"] for q in keys])
    for m in [f"fixed{k}" for k in FIXED] + list(VARIABLE):
        counts = np.array([allocations[q]["counts"][m] if m in VARIABLE else int(m[5:]) for q in keys])
        require(counts.max() <= 10 and min(counts) >= 0, "Bad call count")
        tokens = int((lengths * (np.arange(10) < counts[:, None])).sum())
        stats[m] = dict(
            queries=n,
            reader_calls=int(counts.sum()),
            reader_tokens=tokens,
            front_calls=n * 10 if front_cost else 0,
            front_tokens=front_cost,
            histogram={str(k): int((counts == k).sum()) for k in FIXED},
        )
    require(
        all(stats[m]["reader_calls"] == 6 * n for m in ("blind6", "probe6", "fixed6")),
        "Different pair budgets",
    )
    require(stats["token_cap"]["reader_tokens"] <= stats["fixed6"]["reader_tokens"], "Token overspend")
    # Perfect foresight for this precise 2/6/10 allocation family, including the odd singleton.
    increment = u["fixed10"] - u["fixed2"]
    half = n // 2
    sorted_delta = np.sort(increment)[::-1]
    if n % 2:
        base = sorted_delta[:half].sum()
        excluded = base - np.maximum(increment - sorted_delta[half], 0.0)
        extra = float(np.max(excluded + (u["fixed6"] - u["fixed2"])))
    else:
        extra = float(sorted_delta[:half].sum())
    return stats, chance, float(u["fixed2"].mean() + extra / n)


def metrics_block(pred, keys, labels):
    methods = pred["names"]
    values = []
    for q in keys:
        orders = unpack_orders(methods, pred["queries"][q])
        values.append([measure(orders[m], labels[q]) for m in methods])
    a = np.asarray(values, dtype=np.float64)
    utility = {name: a[:, i, 0] for i, name in enumerate(methods)}
    return a, utility


def forum_report(folder, judged, reps=REPS):
    groups, deltas, labels, keep = {}, {}, {}, {}
    old = read(REPO / "reports/24-cqa/judgments.json")["positives"]
    cfg = read(folder / "fitted.json")["config"]
    details, counts, ceilings = {}, {}, {}
    csv_file = io.StringIO()
    writer = csv.writer(csv_file, lineterminator="\n")
    saved = [
        "prior_anchor",
        "full_rrf",
        "full_bge",
        "pool",
        "mix-pool-title-masked-42",
        "joint",
        "fixed0",
        "fixed6",
        "fixed10",
        "probe6",
        "token_cap",
    ]
    writer.writerow(
        [
            "forum",
            "qid",
            "positives",
            "shared_with_dev",
            *saved,
            "masked_minus_point_mean",
            "probe_calls",
            "token_calls",
            "predicted_gain",
            "reader_gain_10_vs_2",
        ]
    )
    names = None
    for g in GROUPS:
        pred = read(folder / "rankings" / (g + ".json.gz"))
        if names is None:
            names = pred["names"]
        require(names == pred["names"], "Mismatched policy catalog")
        qs = list(pred["queries"])
        table = judged[g]
        require(qs == list(table), "Incomplete test judgments")
        labels[g] = [table[q] for q in qs]
        previous = {d for key, v in old.items() if key.startswith(g + "/") for d in v}
        keep[g] = np.array([set(y).isdisjoint(previous) for y in labels[g]])
        require(keep[g].any(), "No novel positive documents")
        a, u = metrics_block(pred, qs, table)
        groups[g] = a
        delta = differences(u, PAIRS)
        front = cfg["front"]
        front_cost = 0
        if front:
            rows = read(folder / "evidence" / (g + ".json.gz"))
            front_cost = sum(sum(rows[q]["tokens"][token_key(front)]) for q in qs)
        alloc = pred["allocation"]
        cost, chance, oracle = budget(u, alloc, front_cost, qs)
        delta["probe_vs_random"] = u["probe6"] - chance
        deltas[g] = delta
        ceilings[g] = dict(expected_random=float(chance.mean()), perfect_foresight=oracle)
        counts[g] = cost
        before = a[:, names.index("full_rrf"), 4] == 1
        after = a[:, names.index("joint"), 4] == 1
        details[g] = dict(
            n=len(qs),
            clusters=int(connected(labels[g]).max() + 1),
            shared_with_dev=int((~keep[g]).sum()),
            prior_hits=int(before.sum()),
            new_hits=int(after.sum()),
            recovered=int((after & ~before).sum()),
            lost=int((before & ~after).sum()),
            both_miss=int((~before & ~after).sum()),
            both_hit=int((before & after).sum()),
        )
        for i, q in enumerate(qs):
            writer.writerow(
                [
                    g,
                    q,
                    len(table[q]),
                    int(not keep[g][i]),
                    *(f"{u[m][i]:.10f}" for m in saved),
                    f"{delta['objective'][i]:.10f}",
                    alloc[q]["counts"]["probe6"],
                    alloc[q]["counts"]["token_cap"],
                    f"{alloc[q]['probe']:.10f}",
                    f"{u['fixed10'][i] - u['fixed2'][i]:.10f}",
                ]
            )
    aggregate = {k: sum(d[k] for d in details.values()) for k in next(iter(details.values()))}
    summary = dict(zip(names, metrics_summary(groups), strict=True))
    total_cost = {
        m: {
            k: sum(v[m][k] for v in counts.values())
            for k in ("queries", "reader_calls", "reader_tokens", "front_calls", "front_tokens")
        }
        for m in next(iter(counts.values()))
    }
    return dict(
        cohort=aggregate,
        groups=details,
        metrics=summary,
        reader=cfg["reader"],
        front=cfg["front"],
        contrasts=comparisons(deltas, labels, keep, reps=reps),
        pairs=PAIRS,
        reference=ceilings,
        cost=total_cost,
        cost_by_forum=counts,
        reps=reps,
    ), csv_file.getvalue()


def panel_report(folder, labels, reps=REPS):
    pred = read(folder / "manual-ranks.json.gz")
    report = {}
    for part in ("dev", "test"):
        items = [k for k, v in pred["queries"].items() if v["part"] == part]
        keys = [q for q in items if labels[q]]
        a, u = metrics_block(pred, keys, labels)
        delta = differences(u, PANEL_PAIRS)
        report[part] = dict(
            n=len(keys),
            excluded=len(items) - len(keys),
            positives=sum(len(labels[q]) for q in keys),
            metrics=dict(zip(pred["names"], a.mean(0).tolist(), strict=True)),
            contrasts=comparisons({part: delta}, {part: [labels[q] for q in keys]}, reps=reps),
        )
    from .statistics_ir import COLUMNS

    return dict(splits=report, columns=COLUMNS, pairs=PANEL_PAIRS, reps=reps)


def evaluate(root, expected):
    folder = root / OUT / RELEASE
    verify(folder, expected)
    judged = cqa_labels(root, folder)
    panels = manual_labels(root, folder)
    write(folder / "judgments.json.gz", dict(frozen=expected, cqa=judged, manual=panels))
    summary, csv_text = forum_report(folder, judged["labels"])
    write(folder / "metrics.json", summary)
    (folder / "paired.csv").write_bytes(csv_text.encode())
    write(folder / "panel-metrics.json", panel_report(folder, panels["labels"]))
    print("Test queries", summary["cohort"], flush=True)
    for k, v in summary["contrasts"].items():
        print(
            k,
            round(v["delta"], 6),
            [round(x, 6) for x in v["interval"]],
            v["positive_forums"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--expected", required=True, help="Published SHA-256 of frozen.json")
    a = p.parse_args()
    evaluate(a.root, a.expected)
