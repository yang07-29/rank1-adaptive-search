"""Validate a single-case numerical diagnostic without needing model parameters or third-party packages."""

import argparse
from math import isfinite
from pathlib import Path

from . import adapter_numerics as diag
from .adapter_shape_report import FILE, report as shapes
from .io import digest, read, require


def inspect(row, reference, dims, where):
    require(
        row["dimensions"] == dims and row["repeated"] is True,
        "Inconsistent packing or unstable repeat",
    )
    margins = row["margins"]
    require(
        len(margins) == 10 and all(map(isfinite, margins)),
        "Missing candidate score",
    )
    require(list(row["probes"]) == list(diag.PROBES), "Different probe pair")
    first = []
    for item in row["probes"].values():
        a, b = item["absolute"], item["relative"]
        require(
            len(a) == len(b) == 28
            and all(isfinite(x) and x >= 0 for x in a + b)
            and all((x == 0) == (y == 0) for x, y in zip(a, b, strict=True))
            and item["first"] == next((i for i, x in enumerate(a) if x), None),
            "Inconsistent last-token trace",
        )
        first.append(item["first"])
    target, other = where
    return dict(
        probes=[margins[target], margins[other]],
        gap=margins[target] - margins[other],
        first=first,
        peak=max(abs(a - b) for a, b in zip(margins, reference, strict=True)),
    )


def report(folder):
    verified = shapes(folder)
    original = read(folder / "shapes.json.gz")
    record = read(FILE.with_name("session.json"))["queries"][diag.INDEX]
    archive = read(folder / "numerics.json.gz")
    require(
        archive["source"] == verified["archive"]
        and archive["meta"] == original["evidence"]["meta"]
        and archive["inputs"] == record["sha256"]
        and archive["mask"] == diag.MASK
        and archive["probes"] == list(diag.PROBES)
        and archive["code"] == digest(Path(diag.__file__))
        and list(archive["traces"]) == ["bf16", "fp32"],
        "Different measurement series",
    )
    where = [record["ids"].index(k) for k in diag.PROBES]
    sizes = sorted(record["tokens"])
    result = {}
    for mode, rows in archive["traces"].items():
        require(list(rows) == list(diag.STYLES), "Missing control")
        result[mode] = {}
        reference = rows["ten"]["margins"]
        for name, row in rows.items():
            dims = [[10, max(sizes)]]
            if name in ("five", "padded"):
                dims = [
                    [5, sizes[4] if name == "five" else max(sizes)],
                    [5, max(sizes)],
                ]
            values = inspect(row, reference, dims, where)
            if name == "ten":
                require(
                    values["first"] == [None, None], "Reference must agree with itself"
                )
            if mode == "bf16" and name in ("ten", "five"):
                index = 0 if name == "ten" else 1
                require(
                    row["margins"] == original["rows"][index]["scores"][diag.MASK],
                    "Did not reproduce the original reversal",
                )
            result[mode][name] = values
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=FILE.parent)
    a = p.parse_args()
    print(
        "              candidate #130700   candidate #4004    difference      first differing block"
    )
    for precision, table in report(a.folder).items():
        print(precision)
        for method, values in table.items():
            x, y = values["probes"]
            print(
                f"{method:<16} {x:+.8f}       {y:+.8f}       {x - y:+.8f}     {values['first']}"
            )
