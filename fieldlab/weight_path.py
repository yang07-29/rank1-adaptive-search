"""Trace a weight change through every rank crossing. Only the Python standard library is required."""

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from math import fsum, isfinite, isclose
from pathlib import Path

from .io import REPO, digest, read, require

BASE = REPO / "reports" / "26-scholar"
PIN = "07ec5593562d295197dfc94275775b203b95062ec9bf50b133a032189052d890"
TABLE = "weight-features.json.gz"
COLUMNS = ["bm25_discount", "bge_discount", "rrf_discount", "classifier_discount", "p_true"]


def dot(rows, weights):
    require(len(weights) == 5 and all(isfinite(t) for t in weights), "Invalid coefficients")
    return [fsum(a * b for a, b in zip(row, weights, strict=True)) for row in rows]


def ordered(ids, values):
    require(len(set(ids)) == len(ids) == len(values) > 0, "Duplicate or missing documents")
    return [d for _, d in sorted(zip(values, ids, strict=True), reverse=True)]


def verify_table(records, table):
    require(
        table["predictions"] == PIN
        and table["columns"] == COLUMNS
        and len(table["fixed"]) == 2
        and list(records) == list(table["rows"]),
        "Query or feature schema mismatch",
    )
    for q, row in records.items():
        x = table["rows"][q]
        ids = row["orders"]["rrf"]
        require(
            len(ids) == len(x) == 20
            and len(set(row["called"])) == 10
            and set(row["called"]) <= set(ids),
            "Evidence layout",
        )
        for kind in ("static", "context"):
            values = dot(x, row["weights"][kind] + table["fixed"])
            require(
                all(isfinite(v) for v in values) and ordered(ids, values) == row["rankings"][kind],
                "Changed endpoint ordering",
            )


class PathTrace:
    """Line through the two rounded binary64 scores, exact along the chord.

    The path connects two independently evaluated endpoints. It does not
    predict the roundoff of every floating-point intermediate implementation.
    """

    def __init__(self, ids, static, target):
        ids = self.ids = list(ids)
        require(len(static) == len(target) == len(set(ids)) == len(ids) > 0, "Path shape")
        self.start = tuple(Fraction(s) for s in static)
        self.end = tuple(Fraction(s) for s in target)
        self.slope = tuple(b - a for a, b in zip(self.start, self.end, strict=True))
        flips = defaultdict(list)
        # Parallel or identical lines keep the document tie order.
        for i, j in combinations(range(len(ids)), 2):
            d = self.slope[i] - self.slope[j]
            if d == 0:
                continue
            t = (self.start[j] - self.start[i]) / d
            if 0 <= t <= 1:
                flips[t].append((ids[i], ids[j]))
        self.events = dict(sorted(flips.items()))
        self.boundaries = sorted({Fraction(0), Fraction(1), *self.events})
        self.middle = [(a + b) / 2 for a, b in zip(self.boundaries, self.boundaries[1:])]
        self._cache = {}

    def values(self, t):
        t = Fraction(t)
        require(0 <= t <= 1, "Mix outside segment")
        return [a + t * d for a, d in zip(self.start, self.slope, strict=True)]

    def order(self, t):
        t = Fraction(t)
        if t not in self._cache:
            self._cache[t] = tuple(ordered(self.ids, self.values(t)))
        return list(self._cache[t])

    def steps(self, k=10):
        """One sample per constant interval, plus exact ties when they affect the top k."""
        require(1 <= k <= len(self.ids), "Invalid cutoff")
        out = []
        previous = None
        for t in sorted(self.boundaries + self.middle):
            key = tuple(self.order(t)[:k])
            if key != previous:
                out.append(t)
                previous = key
        if out[-1] != 1:
            out.append(Fraction(1))
        return out

    def mass(self, evaluate):
        """Uniform-in-t average. Isolated exact ties have zero interval length."""
        return fsum(
            float(b - a) * evaluate(self.order((a + b) / 2))
            for a, b in zip(self.boundaries, self.boundaries[1:])
        )


class Library:
    def __init__(self, folder=BASE):
        self.folder = folder
        require(digest(folder / "frozen.json") == PIN, "Wrong study")
        locked = read(folder / "frozen.json")
        require(
            digest(folder / "scores.json.gz") == locked["files"]["scores.json.gz"],
            "Score archive changed",
        )
        self.records = read(folder / "scores.json.gz")
        require(
            digest(folder / TABLE)
            == "33f0098e723e65020c40d1d1e7d50e4b51051f2bf833a4986b78ce72cf27460b",
            "Use the released feature snapshot for exact path replay",
        )
        self.table = read(folder / TABLE)
        verify_table(self.records, self.table)
        self.keys = list(self.records)
        self.guide = read(folder / "notes.json") if (folder / "notes.json").is_file() else {}
        require(set(self.guide) <= set(self.keys), "Unknown editorial query")
        for q, entry in self.guide.items():
            require(
                isinstance(entry["topic"], str)
                and entry["topic"].strip()
                and set(entry["docs"]) <= set(self.records[q]["orders"]["rrf"])
                and all(isinstance(name, str) and name.strip() for name in entry["docs"].values()),
                "Unrecognized display note",
            )
        self.labels = self.report = self.diag = None

    def attach(self):
        data = read(self.folder / "judgments.json.gz")
        report = read(self.folder / "metrics.json")
        diag = read(self.folder / "assignments.json.gz")
        require(
            report["frozen"] == PIN
            and report["judgments_sha256"] == data["sha256"]
            and self.keys == list(diag) == list(data["relevant"]),
            "Unmatched citation judgments",
        )
        self.labels, self.report, self.diag = data["relevant"], report, diag
        for q, row in self.records.items():
            for method in ("static", "context"):
                observed = self.value(q, row["rankings"][method])
                require(
                    isclose(observed, self.diag[q][method], abs_tol=1e-12, rel_tol=0), "Score drift"
                )

    def value(self, q, order):
        from .audit import score

        require(self.labels is not None, "No labels attached")
        return score(order, self.labels[q]) if self.labels[q] else 0.0

    def trace(self, q, donor=None):
        d = donor or q
        require(q in self.records and d in self.records, "Unknown paper identifier")
        x = self.table["rows"][q]
        row = self.records[q]
        a = row["weights"]["static"] + self.table["fixed"]
        b = self.records[d]["weights"]["context"] + self.table["fixed"]
        return PathTrace(row["orders"]["rrf"], dot(x, a), dot(x, b))

    def find(self, query):
        query = query.strip().casefold()
        return [
            q
            for q in self.keys
            if query in q.casefold() or query in self.guide.get(q, {}).get("topic", "").casefold()
        ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=BASE)
    p.add_argument("--query", help="Query ID or unambiguous prefix")
    p.add_argument("--donor", help="Borrow the three coefficients of this query")
    p.add_argument("--judged", action="store_true", help="Also check the released citation labels")
    args = p.parse_args()
    lib = Library(args.folder)
    if args.judged:
        lib.attach()
    if args.query:

        def lookup(key):
            matches = lib.find(key)
            require(len(matches) == 1, "ID missing or ambiguous")
            return matches[0]

        q = lookup(args.query)
        target = lookup(args.donor) if args.donor else q
        path = lib.trace(q, target)
        print("Query", q, "dynamic coefficients from", target)
        print("Fixed reader calls", len(lib.records[q]["called"]))
        for t in path.steps():
            rank = path.order(t)
            print(
                f"t={float(t):.8f}",
                " ".join(d[:8] for d in rank[:10]),
                f"nDCG@10={lib.value(q, rank):.6f}" if args.judged else "",
            )
        if args.judged:
            print("Static / own / uniform donor", lib.diag[q])
    else:
        require(not args.donor, "Please also specify --query")
        n = events = shifts = 0
        for q, row in lib.records.items():
            trace = lib.trace(q)
            require(
                trace.order(0) == row["rankings"]["static"]
                and trace.order(1) == row["rankings"]["context"],
                "Endpoint mismatch",
            )
            n += 1
            events += len(trace.events)
            shifts += int(trace.order(0)[0] != trace.order(1)[0])
        if args.judged:
            require(shifts == lib.report["changed_first"], "First-place changes differ")
        print(
            n,
            "paths,",
            events,
            "distinct crossings within queries,",
            shifts,
            "different first documents",
        )


if __name__ == "__main__":
    main()
