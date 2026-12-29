"""Stage QQP, AskUbuntu and two cross-encoders. Verify downloaded bytes before use."""

from pathlib import Path
import argparse
import subprocess

from .ask import MANIFEST
from .io import digest, read, require
from .qqp import SOURCE, SHA256


def acquire(path, url, expected):
    if path.is_file():
        require(digest(path) == expected, "Refusing to overwrite mismatched " + path.name)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    if not partial.is_file() or digest(partial) != expected:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--connect-timeout",
                "20",
                "--speed-time",
                "90",
                "--speed-limit",
                "1024",
                "-C",
                "-",
                "-o",
                str(partial),
                url,
            ],
            check=True,
        )
    require(digest(partial) == expected, "Different asset from manifest: " + path.name)
    partial.replace(path)
    print("Verified", path.name, flush=True)


def fetch(root, assets, endpoint):
    for asset in assets:
        if asset == "qqp":
            acquire(
                root / "data/qqp/train.parquet",
                SOURCE.replace("https://huggingface.co", endpoint),
                SHA256,
            )
        elif asset == "ask":
            spec = read(MANIFEST)
            for f in spec["files"]:
                url = f"https://raw.githubusercontent.com/taolei87/askubuntu/{spec['revision']}/{f['name']}"
                acquire(root / "data/askubuntu" / f["name"], url, f["sha256"])
        else:
            manifest = read(Path(__file__).with_name("cross-encoders.json"))[asset]
            model = manifest["model"]
            for f in manifest["files"]:
                url = f"{endpoint}/{model}/resolve/main/{f['name']}"
                acquire(root / "models" / model.split("/")[-1] / f["name"], url, f["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", nargs="+", choices=["qqp", "ask", "quora", "bge"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--endpoint", default="https://huggingface.co")
    a = p.parse_args()
    fetch(a.root, a.assets, a.endpoint.rstrip("/"))
