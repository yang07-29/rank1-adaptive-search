"""Show the signed contrasts from all registered studies, including failed and inconclusive tests. No new fitting."""

import argparse
import csv
import math
import sys

from .io import REPO, digest, read, require

FORUM = "25-fields"
PAIRED = "27-contrast"
PAPERS = "26-scholar"
RUNS = (
    ("main", "metrics", "primary", "title system - earlier anchor"),
    ("main", "metrics", "context_static", "dynamic - static"),
    ("main", "metrics", "objective", "masked - point"),
    ("main", "metrics", "retrieval_only", "learned pool - full RRF"),
    ("main", "metrics", "screening", "screened - mined"),
    ("main", "metrics", "adapt_body", "screened - base reader"),
    ("main", "metrics", "front_end", "cross encoder - pool"),
    ("main", "metrics", "reader_gain", "full reader - cross encoder"),
    ("main", "metrics", "full_vs_prior", "full system - earlier anchor"),
    ("body", "body-metrics", "primary", "body refit - RRF"),
    ("decision", "decision-metrics", "primary", "batch DP - fixed6"),
    ("stream", "stream-metrics", "primary", "Bellman - fixed6 (first order)"),
    ("clip", "clip-results", "interaction", "loss contrast: clip off - on"),
    ("rank", "rank-results", "primary", "response - weight"),
    ("across", "across-results", "primary", "global - per family"),
    ("index", "index-metrics", "ndcg10", "HNSW - flat"),
    ("index", "index-metrics", "hit20", "HNSW - flat"),
)
COLUMNS = ("study", "difference", "metric", "delta", "low95", "high95", "unit", "source", "key")


def effect(study, title, metric, rec, unit, path, key, stem=""):
    delta = rec[stem + "delta"]
    low, high = rec[stem + "interval"]
    require(
        all(type(x) in (float, int) and math.isfinite(x) for x in (delta, low, high))
        and low <= high,
        "Invalid estimate",
    )
    return (study, title, metric, delta, low, high, unit, path, key)


def rows(root):
    pins = read(root / "prediction-pins.json")
    for study, file, key, title in RUNS:
        path = f"{FORUM}/{file}.json"
        d = read(root / path)
        metric = "hit@20" if key == "hit20" else "nDCG@10"
        unit = "window" if study == "stream" else "query"
        yield effect(study, title, metric, d["contrasts"][key], unit, path, "contrasts." + key)
    path = PAPERS + "/metrics.json"
    d = read(root / path)
    yield effect(
        "scholar",
        "dynamic - static",
        "nDCG@10",
        d["comparisons"]["context_static"],
        "paper",
        path,
        "comparisons.context_static",
    )
    for study, file, title, field, key in (
        ("contrast", "metrics", "step - grad", "contrasts", "primary"),
        ("guard", "guard-results", "guard - step", "paired", "mean"),
    ):
        path = f"{PAIRED}/{file}.json"
        v = read(root / path)[field][key]
        for part, metric, unit in (
            ("paired", "both", "doc cluster"),
            ("forum", "nDCG@10", "query"),
        ):
            yield effect(
                study, title, metric, v, unit, path, field + "." + key + "." + part, part + "_"
            )
    require({s for s, *_ in RUNS} | {"scholar", "contrast", "guard"} == set(pins), "Missing study")


def show(table, stream=sys.stdout):
    print(
        f"{'Study':<10} {'First minus second':<31} {'Metric':<8} {'Delta':>10}    {'95% interval':<23} Resample",
        file=stream,
    )
    for study, label, metric, delta, low, high, unit, *_ in table:
        print(
            f"{study:<10} {label:<31} {metric:<8} {delta:>+10.6f}   [{low:+.6f}, {high:+.6f}]  {unit}",
            file=stream,
        )
    print(
        "Within-study differences only. A positive point estimate alone does not meet the study rules.",
        file=stream,
    )
    print(
        "See the corresponding protocol for margins, aggregation and additional checks.",
        file=stream,
    )


def render(table):
    import io

    stream = io.StringIO()
    csv.writer(stream, lineterminator="\n").writerows([COLUMNS, *table])
    return stream.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    root = REPO / "reports"
    outfile = root / "scorecard.csv"
    table = list(rows(root))
    show(table)
    content = render(table)
    if args.write:
        outfile.write_bytes(content.encode("ascii"))
    require(outfile.read_bytes() == content.encode("ascii"), "Scorecard and reports differ")
    print("CSV", digest(outfile))
