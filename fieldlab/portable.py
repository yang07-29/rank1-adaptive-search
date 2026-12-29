"""Prepare a private, checked BF16 copy for a single laptop GPU. No new training or adapter merge."""

import argparse
from pathlib import Path
import shutil

from .io import OUT, digest, read, require, write
from .provenance import model_record

DEST = OUT / "portable"
INDEX = "model.safetensors.index.json"
MANIFEST = "portable.json"


def convert(path, dest, keys):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    require(not dest.exists(), "Use a new destination for the export")
    tmp = dest.with_name(dest.name + ".part")
    with safe_open(path, framework="pt", device="cpu") as src:
        require(set(src.keys()) == set(keys), "Wrong tensor catalog")
        data = {}
        total = elements = 0
        for name in sorted(keys):
            tensor = src.get_tensor(name)
            require(tensor.dtype == torch.float32, "Expected FP32 source")
            data[name] = tensor.bfloat16()
            elements += tensor.numel()
            total += data[name].nbytes
        del tensor
    save_file(data, str(tmp), metadata={"format": "pt"})
    del data
    with (
        safe_open(path, framework="pt", device="cpu") as src,
        safe_open(tmp, framework="pt", device="cpu") as dst,
    ):
        require(set(dst.keys()) == set(keys), "Export omitted weights")
        for name in sorted(keys):
            tensor = dst.get_tensor(name)
            require(
                tensor.dtype == torch.bfloat16
                and torch.equal(src.get_tensor(name).bfloat16(), tensor),
                "Export and deployment cast differ",
            )
        del tensor
    tmp.replace(dest)
    return dict(tensors=len(keys), elements=elements, bytes=total)


def export(root):
    from .decoder import checkpoint

    original = checkpoint(root)
    out = root / DEST
    require(not out.exists() or not any(out.iterdir()), "Destination is not empty")
    out.mkdir(parents=True, exist_ok=True)
    source = model_record(root)
    index = read(original / INDEX)
    size = 0
    shards = {}
    for name in sorted(source["files"]):
        if name.endswith(".safetensors"):
            keys = [k for k, f in index["weight_map"].items() if f == name]
            stats = convert(original / name, out / name, keys)
            size += stats["bytes"]
            shards[name] = stats
            print(name, stats, flush=True)
        elif name != INDEX:
            shutil.copyfile(original / name, out / name)
    require(2 * size == index["metadata"]["total_size"], "Unexpected shard size")
    index["metadata"]["total_size"] = size
    write(out / INDEX, index)
    meta = dict(
        kind="bf16-cast",
        source=source,
        shards=shards,
        files={name: digest(out / name) for name in source["files"]},
    )
    write(out / MANIFEST, meta)
    print("Export SHA256", digest(out / MANIFEST), flush=True)


def verify(root, release):
    """The caller supplies a pinned manifest from the experiment, outside the weight directory."""
    path = root / DEST
    info = read(release / MANIFEST)
    require(
        info["kind"] == "bf16-cast" and info["source"] == model_record(root), "Wrong export source"
    )
    require(info["files"].keys() == info["source"]["files"].keys(), "Missing model file")
    for name, sha in info["files"].items():
        require(Path(name).name == name and digest(path / name) == sha, "Wrong exported file")
    return path


def attach(engine, *, baseline=False):
    """Add the frozen front-end and reader to a retrieval-only Search in a trusted local workspace."""
    import torch
    from .decoder import answer_rows, load
    from .predict import load_ce

    require(
        engine.cfg is None and engine.device == "cuda" and torch.cuda.is_bf16_supported(),
        "Requires a retrieval-only instance on a BF16 GPU",
    )
    root, release = engine.root, engine.release
    cfg = (
        dict(front=None, front_weight=0.0, reader="joint-full-base", weight=1.0)
        if baseline
        else read(release / "fitted.json")["config"]
    )
    _, view, kind = cfg["reader"].split("-", 2)
    tok, base = load(verify(root, release), "cuda")
    if kind != "base":
        from peft import PeftModel

        record = read(release / "training.json")[kind]
        adapter = root / OUT / "models" / kind
        require(
            digest(adapter / "adapter_model.safetensors") == record["adapter_sha256"],
            "Wrong adapter",
        )
        wrapped = PeftModel.from_pretrained(
            base, adapter, is_trainable=False, local_files_only=True
        ).eval()
        base = wrapped.get_base_model()
        engine.disable_reader_adapter = wrapped.disable_adapter
    if cfg["front"]:
        _, engine.front_view, model = cfg["front"].split("-", 2)
        engine.ce = load_ce(root, model, engine.device)
    engine.cfg, engine.view, engine.reranker = cfg, view, (tok, base, answer_rows(base))
    return engine


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--export", action="store_true", required=True)
    export(p.parse_args().root)
