"""Exercise the portable PEFT exporter on the source 1.5B model, or replay its numerical plan."""

import argparse
from math import fsum, isclose, isfinite
from pathlib import Path
import tempfile

from .across import BUDGET, FOLDER, PARENT, inventory, plan, solve
from .io import OUT, REPO, digest, fingerprint, pack, read, require, write

DEFAULT = REPO / "reports/examples/lora-cpu.json.gz"


def check(data, folder=FOLDER, expected=PARENT, independent=False):
    item = inventory(folder, expected)["42"]
    p = data["record"]
    require(
        p["device"] == "cpu"
        and p["widths"] == item["dimensions"]
        and data["calibration_source"] == item["sequences"]
        and p["usage"]["tokens"] == item["calibration_tokens"]
        and p["usage"]["rows"] == 512
        and p["usage"]["padded_slots"] >= p["usage"]["tokens"]
        and p["usage"]["batches"] > 0,
        "Calibration source, device or dimensions changed",
    )
    old = read(folder / "rank-models.json.gz")["responsealloc-42"]["adapter"]
    require(
        p["parameters"] == BUDGET
        and p["source_parameters"] == BUDGET * 2
        and old["parent_sha256"] == p["source"]["adapter_model.safetensors"]
        and p["weight_bytes"] >= BUDGET * 4
        and p["weight_bytes"] < p["source_weight_bytes"]
        and (p["rank"], p["target"], p["scale"]) == (8, 4, 2)
        and isfinite(p["first_hidden_l2_change"])
        and all(len(v) == 8 for v in p["spectrum"].values()),
        "Different model, rank, or representation",
    )
    result = solve(p["spectrum"], p["widths"], BUDGET, independent=independent)
    ranks = result.pop("ranks")
    require(ranks == p["ranks"] and result == p["solver"], "Saved plan differs from optimum")
    total = fsum(map(fsum, p["spectrum"].values()))
    for name, rule in (
        ("calibration_relative_error", ranks),
        ("equal_rank_relative_error", dict.fromkeys(ranks, 4)),
    ):
        loss = fsum(fsum(v[rule[k] :]) for k, v in p["spectrum"].items())
        require(isclose(loss / total, p[name], abs_tol=1e-14), "Mismatched calibration residual")
    require(p["calibration_relative_error"] <= p["equal_rank_relative_error"] + 1e-12, "Bad plan")
    gpu = plan(item)["ranks"]
    return dict(
        same_rank_as_bf16_calibration=sum(ranks[k] == gpu[k] for k in ranks),
        projections=len(ranks),
        parameters=p["parameters"],
        weight_bytes=p["weight_bytes"],
        calibration=p["calibration_relative_error"],
        uniform=p["equal_rank_relative_error"],
    )


def run(root, output, expected):
    import torch
    import peft
    import transformers
    from .decoder import checkpoint, tokenize
    from .export_lora import export
    from .rank_math import select_rows
    from .train import dataset

    require(not output.exists(), "Choose a new private directory")
    folder = root / OUT / "release"
    original = inventory(folder, expected)["42"]
    base = checkpoint(root)
    adapter = root / OUT / "models/masked-42"
    rows = select_rows(dataset(root)[0])
    tok = transformers.AutoTokenizer.from_pretrained(base, local_files_only=True)
    ids, _ = tokenize(tok, rows, 256, source=True)
    require(
        fingerprint(rows) == original["selection"] and fingerprint(ids) == original["sequences"],
        "Different input sequence",
    )
    print("Matched 640 prompts. Exporting with 512 calibration rows.", flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tokens = Path(tmp) / "calibration.jsonl"
        tokens.write_bytes(b"".join(pack(x) for x in ids[:512]))
        report = export(base, adapter, tokens, output, 4)
    require(report["samples"] == fingerprint(ids[:512]), "Wrong subset")
    data = dict(
        record=report,
        calibration_source=fingerprint(ids),
        parent=expected,
        versions=dict(
            torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__
        ),
        implementation=source_files(),
    )
    summary = check(data, folder, expected, independent=True)
    write(output / "lora-cpu.json.gz", data)
    print("Reopened an FP32 adapter in a new 1.5B base.", summary, flush=True)


def source_files():
    return {
        k: digest(Path(__file__).with_name(k + ".py"))
        for k in ("export_lora", "export_check", "decoder", "train", "rank_math", "across", "io")
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument(
        "--out", type=Path, help="New private adapter directory, requires original training inputs"
    )
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--recording", type=Path, default=DEFAULT)
    p.add_argument("--parent", default=PARENT)
    p.add_argument("--independent", action="store_true")
    args = p.parse_args()
    if args.out:
        run(args.root, args.out, args.parent)
    else:
        data = read(args.recording)
        require(
            data["implementation"] == source_files() and data["parent"] == args.parent,
            "Different release",
        )
        print(check(data, args.folder, args.parent, args.independent))
