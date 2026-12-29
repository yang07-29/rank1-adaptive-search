"""Rebuild the two reader passes and verify the evidence displayed in the six-query demo."""

import argparse
import json
from math import fsum, isfinite

from .batch_lab import DEPTHS, small_dp
from .examples import FILE, merge
from .io import read, require


TITLES = (
    "从端口号反查进程",
    "停止命令，保留终端",
    "找回仍在打开的已删文件",
    "数一份文件有多少行",
    "确认正在使用的 Shell",
    "找出目录里最大的文件",
)


class Plan:
    def __init__(self):
        rows = read(FILE.with_name("batch.json"))["probe"]
        self.values = {i: r["predicted"] for i, r in enumerate(rows)}
        self.lengths = [r["lengths"] for r in rows]
        self.queries = [r["query"] for r in rows]
        self.record = [r["budget"] for r in rows]
        require(
            len(rows) == len(TITLES) and self.record == self.best(False), "Unexpected demo plan"
        )

    def best(self, ceiling):
        return list(small_dp(self.values, at_most=ceiling).values())

    def bill(self, choice):
        require(
            len(choice) == len(self.values) and all(n in DEPTHS for n in choice), "Wrong selection"
        )
        cost = [sum(s[:n]) for s, n in zip(self.lengths, choice, strict=True)]
        utility = fsum(self.values[i][DEPTHS.index(n)] for i, n in enumerate(choice))
        return sum(choice), sum(cost), utility, cost


def audit(batch, session, config, *, model=None):
    rows = batch["probe"]
    seen = {r["query"]: r for r in session["queries"]}
    require(len(rows) == len({r["query"] for r in rows}) == 6, "Wrong query count")
    planned, initial, tokens, largest = {}, 0, 0, 0
    probes = []
    for i, r in enumerate(rows):
        key = f"{i:05d}"
        q = seen[r["query"]]
        original, front = r["ids"], r["front"]
        require(
            len(original) == len(set(original)) == 20
            and q["ids"] == original[:10]
            and q["forward_ids"] == front[:10]
            and r["input_sha256"] == q["sha256"]
            and [r["lengths"][front.index(d)] for d in q["ids"]] == q["tokens"],
            "Batch and individual prompts differ",
        )
        cheap = dict(zip(original[:10], r["cheap"], strict=True))
        require(merge(original, cheap, config["front_weight"]) == front, "Front mismatch")
        require(list(r["seen"]) == front[:2], "Expected just two scores before allocation")
        require(all(isfinite(x) for x in r["seen"].values()), "Non-finite probe")
        planned[key] = r["predicted"]
        initial += sum(r["lengths"][:2])
        if model is not None:
            from .policy import probe

            probes.append(
                probe(
                    key,
                    front,
                    original,
                    r["fields"],
                    r["cheap"],
                    r["lengths"],
                    r["seen"].__getitem__,
                )
            )
    counts = small_dp(planned)
    require(list(counts.values()) == [r["budget"] for r in rows], "Bad plan")
    if model is not None:
        from .decision import allocate

        result = allocate(probes, model)
        for key in counts:
            require(
                counts[key] == result[key]["counts"]["decision_dp"]
                and all(
                    abs(x - y) <= 1e-9
                    for x, y in zip(planned[key], result[key]["values"]["decision"], strict=True)
                ),
                "Plan does not follow the released predictor",
            )
    # Admit the remainder only after the budgets are fixed.
    for r, a, n in zip(rows, batch["admitted"], counts.values(), strict=True):
        front, values = r["front"], a["seen"]
        require(
            list(values) == front[:n]
            and all(values[d] == x for d, x in r["seen"].items())
            and all(isfinite(x) for x in values.values()),
            "Read outside the authorised prefix or changed an initial score",
        )
        base = seen[r["query"]]
        for d, value in values.items():
            largest = max(largest, abs(value - base["lora"][base["ids"].index(d)]))
        tokens += sum(r["lengths"][:n])
        expected = merge(front, values, config["weight"])
        require(expected == a["order"], "Incorrect post-allocation ranking")
    bill = batch["second"]
    require(
        bill["total"] == sum(counts.values()) == 36
        and bill["passes"] == [12, 24]
        and bill["front"] == 60
        and bill["tokens"] == tokens,
        "Inconsistent bill",
    )
    return dict(
        budget=list(counts.values()),
        passes=bill["passes"],
        front=bill["front"],
        initial_tokens=initial,
        tokens=tokens,
        max_margin_change_vs_single=largest,
        model_recomputed=model is not None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", action="store_true", help="Also check the trained model with NumPy"
    )
    args = parser.parse_args()
    cfg = read(FILE)["config"]
    model = read(FILE.parents[1] / "25-fields/decision-model.json") if args.model else None
    result = audit(
        read(FILE.with_name("batch.json")), read(FILE.with_name("session.json")), cfg, model=model
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
