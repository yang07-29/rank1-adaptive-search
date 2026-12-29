"""Inspect a matched terminal / command regression using only numerical traces."""

import argparse
from math import isfinite, isclose
from pathlib import Path

from .adapter_shapes import INDEX, SHAPES, TARGET
from .contrast_data import NAMES, PUBLIC
from .io import REPO, digest, fingerprint, read, require

RIVAL = "4004"
QUESTIONS = (
    (
        "How do I stop a command without killing my terminal?",
        "How can I close my terminal without killing the running command?",
    ),
    (
        "How can I stop the command and keep the terminal alive?",
        "How can I stop the terminal and keep the command alive?",
    ),
    (
        "I want to keep the terminal running and stop the command.",
        "I want to keep the command running and stop the terminal.",
    ),
    (
        "The terminal must stay active. Only the command should exit.",
        "The command must stay active. Only the terminal should exit.",
    ),
)
MODELS = ("base", *NAMES)
DEFAULT = REPO / "reports/examples"
TRACE = "intent.json.gz"


def sources():
    folder = Path(__file__).parent
    return {
        k: digest(folder / (k + ".py"))
        for k in ("decoder", "adapter_tree", "adapter_shapes", "intent_inference")
    }


def contest(ids, first, second):
    """Contrast orientation is defined on two named documents, separately from top-1."""
    require(
        len(set(ids)) == len(ids) == len(first) == len(second)
        and {TARGET, RIVAL} <= set(ids)
        and all(isfinite(x) for row in (first, second) for x in row),
        "Invalid candidate or score table",
    )
    i, j = ids.index(TARGET), ids.index(RIVAL)
    a = first[i] - first[j]
    b = second[j] - second[i]
    direction, bias = (a + b) * 0.5, (a - b) * 0.5
    require(
        isclose(direction - abs(bias), min(a, b), abs_tol=1e-10),
        "Inconsistent worst-side decomposition",
    )
    return dict(
        a=a,
        b=b,
        direction=direction,
        bias=bias,
        weaker=min(a, b),
        passed=min(a, b) > 0,
        winners=[ids[max(range(len(ids)), key=row.__getitem__)] for row in (first, second)],
        top_strict=all(
            row[k] > max(v for h, v in enumerate(row) if k != h)
            for row, k in ((first, i), (second, j))
        ),
    )


def inputs(table, record):
    """The complete prompts of controlled pairs must have matching token histograms."""
    require(len(table) == 2 * len(QUESTIONS), "Missing a question")
    require(
        record["query"] == QUESTIONS[0][0]
        and table[0]["ids"] == record["sha256"]
        and table[0]["lengths"] == record["tokens"],
        "First query no longer matches the live reader",
    )
    require(
        len({x["ids"] for x in table}) == len(table)
        and all(
            len(x["ids"]) == len(x["bag"]) == 64
            and len(x["lengths"]) == 10
            and all(type(y) is int and 0 < y <= 4096 for y in x["lengths"])
            for x in table
        ),
        "Invalid token traces",
    )
    for k in range(2, len(table), 2):
        left, right = table[k : k + 2]
        require(
            left["bag"] == right["bag"] and left["lengths"] == right["lengths"],
            "Matched questions do not preserve all ten bags and counts",
        )


def outcomes(ids, scores):
    require(list(scores) == [str(w) for w in SHAPES], "Missing or duplicated batch cap")
    require(all(len(v) == 2 * len(QUESTIONS) for v in scores.values()), "Missing score rows")
    return [
        {w: contest(ids, *table[i : i + 2]) for w, table in scores.items()}
        for i in range(0, 2 * len(QUESTIONS), 2)
    ]


def counts(rows):
    """Do not pool related templates, devices, or seeds as independent test examples."""
    return dict(
        first=rows[0]["10"],
        original_all=all(x["a"] > 0 for x in rows[0].values()),
        paired_all=all(x["passed"] for x in rows[0].values()),
        swaps_at_ten=sum(row["10"]["passed"] for row in rows[1:]),
        swaps_all=sum(all(x["passed"] for x in row.values()) for row in rows[1:]),
    )


def check_endpoints(scores, reference):
    require([x["width"] for x in reference] == list(SHAPES), "Reference caps changed")
    for row in reference:
        for name, mask in (("base", 0), ("parent", 255)):
            require(
                scores[name][str(row["width"])][0] == row["scores"][mask],
                "Mismatch against previously observed terminal scores",
            )


def audit(folder=DEFAULT, training=REPO / PUBLIC):
    raw = read(folder / TRACE)
    session = read(folder / "session.json")
    record = session["queries"][INDEX]
    pinned = read(training / "frozen.json")
    require(
        digest(training / "training.json") == pinned["files"]["training.json"]
        and pinned["arms"] == list(NAMES),
        "Changed continuation manifest",
    )
    runs = read(training / "training.json")
    weights = {k: v["adapter"] for k, v in runs.items()}
    require(
        set(weights) == set(NAMES[1:])
        and len(set(weights.values())) == len(weights)
        and all(x["parent"] == session["adapter"] for x in runs.values()),
        "Missing adapter or wrong starting point",
    )
    require(
        raw["meta"] == read(folder / "subsets.json.gz")["meta"]
        and raw["sources"] == sources()
        and raw["questions"] == fingerprint(QUESTIONS)
        and raw["weights"] == {"base": None, "parent": session["adapter"], **weights}
        and raw["ids"] == record["ids"]
        and list(raw["scores"]) == list(MODELS),
        "Different reader, prompts, or checkpoint",
    )
    inputs(raw["inputs"], record)
    check_endpoints(raw["scores"], read(folder / "shapes.json.gz")["rows"])
    return raw, {key: outcomes(record["ids"], v) for key, v in raw["scores"].items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--training", type=Path, default=REPO / PUBLIC)
    args = p.parse_args()
    raw, full = audit(args.folder, args.training)
    print("Controlled pair diagnostic only. No benchmark qrels. A/B refer to the first wording.")
    print("checkpoint          A gap     B gap  top A/B       A all   AB all   swaps at ten/all")
    for name, rows in full.items():
        result = counts(rows)
        f = result["first"]
        print(
            f"{name:14s} {f['a']:+10.5f} {f['b']:+9.5f}  {'/'.join(f['winners']):14s}"
            f"   {int(result['original_all'])}       {int(result['paired_all'])}   "
            f"  {result['swaps_at_ten']}/3    {result['swaps_all']}/3"
        )
    print(
        "Reader pairs",
        len(full) * len(SHAPES) * len(raw["inputs"]) * len(raw["ids"]),
        "original scores cross-checked",
        2 * len(SHAPES) * len(raw["ids"]),
    )


if __name__ == "__main__":
    main()
