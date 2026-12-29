"""Reconstruct the laptop trial, or run the same twelve batches on the caller's GPU."""

import argparse
import json
from pathlib import Path
from statistics import median

from .batch_lab import PhysicalBatch
from .decision import allocate
from .examples import FILE
from .io import fingerprint, read, require, write
from .policy import mix, probe

ORDERS = ((0, 1, 3, 2), (2, 3, 1, 0), (1, 2, 0, 3))


def schedule():
    queries = read(FILE.with_name("session.json"))["queries"]
    names = [q["query"] for q in queries]
    a = [names.index(r["query"]) + 1 for r in read(FILE.with_name("batch.json"))["probe"]]
    b = [i for i in range(1, 13) if i not in a]
    require(len(a) == len(b) == 6, "Wrong partition")
    shapes = [a, b, a[::-1], b[::-1]]
    return queries, [(k, j, shapes[j]) for k, order in enumerate(ORDERS) for j in order]


def collect(root):
    import torch
    from .laptop import LaptopSearch
    from .portable import attach

    engine = attach(LaptopSearch(root, "cuda", True).open("unix"))
    refs, schedule_rows = schedule()

    def run(indices):
        return PhysicalBatch(engine, [refs[i - 1]["query"] for i in indices]).reveal()

    run(schedule_rows[0][-1])
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for k, j, questions in schedule_rows:
        test = run(questions)
        s = test.session
        rows.append(
            dict(
                shape=j,
                repeat=k,
                questions=questions,
                counts=list(s.counts),
                first_ms=test.first_ms,
                bill=test.summary,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                same_ids=[fingerprint(list(x["ids"].items())) for x in s.items],
                all_scores=[list(r.values()) for r in s.records],
                fields=[
                    dict(cheap=x["cheap"], field=x["fields"], initial=x["order"]) for x in s.items
                ],
                ranking_digest=[
                    fingerprint(test.cards[x["key"]]["orders"]["session"]) for x in s.items
                ],
            )
        )
    return rows


def verify(rows):
    refs, expected = schedule()
    spec = read(FILE)["config"]
    model = read(FILE.parents[1] / "25-fields/decision-model.json")
    drift, ranking_changes, count_changes, repeated, top_changes = [], 0, 0, 0, 0
    seen = {}
    for row, (k, j, questions) in zip(rows, expected, strict=True):
        require((row["repeat"], row["shape"], row["questions"]) == (k, j, questions), "Wrong batch")
        actual, single = [], []
        tokens = 0
        inputs = zip(
            questions,
            row["counts"],
            row["same_ids"],
            row["fields"],
            row["all_scores"],
            row["ranking_digest"],
            strict=True,
        )
        for i, (number, depth, digest, fields, scores, rank_digest) in enumerate(inputs):
            ref = refs[number - 1]
            original = fields["initial"]
            order = mix(original, fields["cheap"], spec["front_weight"])
            require(
                original[:10] == ref["ids"]
                and order[:10] == ref["forward_ids"]
                and digest == ref["sha256"],
                "Live and saved prompt identities differ",
            )
            require(len(scores) == depth and 2 <= depth <= 10, "Missing or extra scores")
            one = dict(zip(ref["ids"], ref["lora"], strict=True))
            lengths = [ref["tokens"][ref["ids"].index(d)] for d in order[:10]]
            tokens += sum(lengths[:depth])
            prefix = order[:depth]
            now = dict(zip(prefix, scores, strict=True))
            drift.extend(abs(v - one[d]) for d, v in now.items())
            for obs, target in ((now, actual), (one, single)):
                target.append(
                    probe(
                        f"{i:05d}",
                        order,
                        original,
                        fields["field"],
                        fields["cheap"],
                        lengths,
                        obs.__getitem__,
                    )
                )
            ranking = mix(order, scores, spec["weight"])
            require(fingerprint(ranking) == rank_digest, "Changed admitted ranking")
            alternate = mix(order, [one[d] for d in prefix], spec["weight"])
            ranking_changes += int(ranking != alternate)
            top_changes += int(ranking[0] != alternate[0])
        for obs in (actual, single):
            plan = allocate(obs, model)
            counts = [plan[x.key]["counts"]["decision_dp"] for x in obs]
            if obs is actual:
                require(counts == row["counts"], "Different budget from probes")
            else:
                count_changes += sum(a != b for a, b in zip(counts, row["counts"], strict=True))
        bill = row["bill"]
        require(
            bill["passes"] == [12, 24]
            and bill["total"] == sum(row["counts"]) == 36
            and bill["front"] == 60
            and bill["tokens"] == tokens
            and 0 < row["first_ms"] < bill["ms"],
            "Inconsistent laptop counters",
        )
        key = tuple(questions)
        identity = (row["all_scores"], row["ranking_digest"], row["counts"])
        if key in seen:
            repeated += int(identity != seen[key])
        else:
            seen[key] = identity
    return {
        "batches": len(rows),
        "unique_queries": len(refs),
        "probe_ms_median": median(r["first_ms"] for r in rows),
        "full_ms_median": median(r["bill"]["ms"] for r in rows),
        "full_ms_range": [fn(r["bill"]["ms"] for r in rows) for fn in (min, max)],
        "peak_allocated_mib_after_warmup": max(r["peak_mib"] for r in rows),
        "same_order_repeat_differences": repeated,
        "max_margin_change_vs_single": max(drift),
        "count_changes_vs_single": count_changes,
        "rankings_changed_at_same_depth": ranking_changes,
        "top_changes_at_same_depth": top_changes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, help="Run the real two-stage GPU passes, after one warmup")
    p.add_argument("--output", type=Path, help="A new file in a private directory")
    args = p.parse_args()
    if bool(args.root) != bool(args.output) or (args.output and args.output.exists()):
        p.error("Supply both --root and a new --output for a fresh run, or neither to verify")
    rows = collect(args.root) if args.root else read(FILE.with_name("laptop.json.gz"))
    result = verify(rows)
    if args.output:
        write(args.output, rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
