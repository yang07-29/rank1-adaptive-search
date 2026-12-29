"""Post-evaluation accounting. Never import this module for prediction or model selection."""

import argparse
from fractions import Fraction
from functools import lru_cache
from math import isclose
from pathlib import Path
from statistics import fmean

from .audit import DEFAULT, decode, score
from .fusion_ceiling import DEFAULT as CATALOGUE, dcg, load
from .io import GROUPS, digest, read, require, write

DEPTH = (6, 10)
NAME = "fusion-headroom.json"
COLUMNS = ("outside20", "entry10", "unread", "fusion", "reader", "observed")
value = lru_cache(maxsize=1024)(dcg)


def ideal(count):
    return value((1 << min(10, count)) - 1)


def explain(front, observed, truth, depth, catalogue):
    """Break 1 - observed into nonnegative, telescoping terms for one binary qrel set."""
    require(
        len(front) == len(set(front)) == len(observed) == 20 and len(truth) > 0, "Invalid slate"
    )
    require(
        set(front[:depth]) == set(observed[:depth]) and front[depth:] == observed[depth:],
        "The reader modified an unobserved position",
    )
    before = sum(1 << i for i, d in enumerate(front[:10]) if d in truth)
    actual = sum(1 << i for i, d in enumerate(observed[:10]) if d in truth)
    mask = before & ((1 << depth) - 1)
    best, order = catalogue[str(depth)][mask]
    tail = value(before ^ mask)
    normal = ideal(len(truth))
    levels = (
        normal,
        ideal(sum(d in truth for d in front)),
        ideal(before.bit_count()),
        ideal(mask.bit_count()) + tail,
        value(best) + tail,
        value(actual),
        Fraction(0),
    )
    require(
        all(larger >= smaller for larger, smaller in zip(levels, levels[1:])),
        "Broken order ceiling",
    )
    pieces = {name: float((a - b) / normal) for name, a, b in zip(COLUMNS, levels, levels[1:])}
    pieces["best"] = float(levels[4] / normal)
    require(isclose(pieces["observed"], score(observed, truth), abs_tol=1e-12), "Metric mismatch")
    return pieces, dict(
        positive_ranks=[i + 1 for i, d in enumerate(front) if d in truth],
        known=len(truth),
        best_reader=[front[i] for i in order],
        prefix_mask=mask,
    )


def aggregate(items):
    values = {k: fmean(row[k] for row in items) for k in (*COLUMNS, "best")}
    counts = {k: sum(row[k] > 0 for row in items) for k in COLUMNS}
    require(isclose(sum(values[k] for k in COLUMNS), 1, abs_tol=1e-12), "Loss is not additive")
    return dict(n=len(items), means=values, nonzero=counts)


def calculate(folder, book, focus=None):
    truth = read(folder / "judgments.json.gz")
    config = read(folder / "fitted.json")["config"]
    original = read(folder / "metrics.json")
    require(
        config["weight"] == 0.5 and truth["frozen"] == digest(folder / "frozen.json"),
        "Wrong deployment policy or judgments",
    )
    tables = load(book)
    summary = {str(d): {} for d in DEPTH}
    found = {}
    for group in GROUPS:
        labels = truth["cqa"]["labels"][group]
        pin = read(folder / "rankings" / (group + ".json.gz"))
        require(list(labels) == list(pin["queries"]), "Wrong population")
        samples = {k: [] for k in summary}
        for question, rel in labels.items():
            require(rel and set(rel.values()) == {1}, "Requires binary, positive-only relevance")
            ranks = decode(pin["names"], pin["queries"][question])
            front = ranks["fixed0"]
            require(
                set(ranks["joint"][:10]) == set(front[:10]) and ranks["joint"][10:] == front[10:],
                "Front admission changed",
            )
            for depth in DEPTH:
                pieces, details = explain(front, ranks[f"fixed{depth}"], rel, depth, tables)
                samples[str(depth)].append(pieces)
                if focus == group + "/" + question:
                    found[str(depth)] = dict(**details, **pieces)
            require(
                samples["10"][-1]["best"] >= samples["6"][-1]["best"],
                "Cannot extend the six-document witness",
            )
        for key, rows in samples.items():
            summary[key][group] = aggregate(rows)
    macro = {}
    for key, groups in summary.items():
        means = {k: fmean(v["means"][k] for v in groups.values()) for k in (*COLUMNS, "best")}
        counts = {k: sum(v["nonzero"][k] for v in groups.values()) for k in COLUMNS}
        n = sum(v["n"] for v in groups.values())
        ref = original["metrics"]["fixed" + key]["macro"]
        require(
            n == 12497
            and isclose(ref["ndcg10"], means["observed"], abs_tol=1e-12)
            and isclose(ref["oracle10"], 1 - means["outside20"], abs_tol=1e-12)
            and isclose(sum(means[k] for k in COLUMNS), 1, abs_tol=1e-12),
            "Original and decomposed metrics differ",
        )
        macro[key] = dict(n=n, means=means, nonzero=counts)
    require(focus is None or found, "Unknown forum/question")
    return dict(
        catalogue=digest(book),
        frozen=truth["frozen"],
        judgments=digest(folder / "judgments.json.gz"),
        groups=summary,
        macro=macro,
    ), found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--catalogue", type=Path, default=CATALOGUE)
    p.add_argument("--case")
    a = p.parse_args()
    report, found = calculate(a.folder, a.catalogue, a.case)
    dest = a.folder / NAME
    if a.record:
        require(not dest.exists(), "Will not overwrite recorded accounting")
        write(dest, report)
    else:
        saved = read(dest)
        require(
            saved.keys() == report.keys()
            and saved["catalogue"] == report["catalogue"]
            and saved["frozen"] == report["frozen"]
            and saved["judgments"] == report["judgments"],
            "Different evidence",
        )
        for name in ("groups", "macro"):
            require(report[name].keys() == saved[name].keys(), "Missing depth")
            for d in report[name]:
                pairs = [(report[name][d], saved[name][d])]
                if name == "groups":
                    src, other = pairs[0]
                    require(src.keys() == other.keys(), "Wrong domains")
                    pairs = [(src[g], other[g]) for g in src]
                for raw, archive in pairs:
                    require(
                        raw["n"] == archive["n"]
                        and raw["nonzero"] == archive["nonzero"]
                        and raw["means"].keys() == archive["means"].keys()
                        and all(
                            abs(x - archive["means"][k]) <= 1e-12 for k, x in raw["means"].items()
                        ),
                        "Wrong ranking gap",
                    )
    for k, v in report["macro"].items():
        print(k, "documents", v)
    if found:
        print(a.case, found)


if __name__ == "__main__":
    main()
