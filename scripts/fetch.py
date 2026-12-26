"""Fetch pinned public assets. Requires curl; verifies both LFS and regular Git blobs."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import sys

MANIFEST = json.loads((Path(__file__).resolve().parents[1] / "assets.json").read_text())


def verified(path, f):
    if not path.is_file() or path.stat().st_size != f["bytes"]:
        return False
    sha = f["lfs_sha256"]
    h = hashlib.sha256() if sha else hashlib.sha1()
    if not sha:
        h.update(f"blob {f['bytes']}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest() == (sha or f['git_blob'])


def download(task):
    root, endpoint, asset, f = task
    target = root / asset["target"] / f["name"]
    target.parent.mkdir(exist_ok=True, parents=True)
    if verified(target, f):
        print('already verified', target, flush=True)
        return
    if target.exists():
        raise ValueError(f"Refusing to overwrite mismatched file {target}")
    part = target.with_name(target.name + ".part")
    url = f"{endpoint}/{asset['repo']}/resolve/{asset['revision']}/{f['name']}"
    if not verified(part, f):
        args = ["curl", "-fLsS", "--retry", "3", "--retry-delay", "3",
                "--connect-timeout", "20", "--speed-limit", "512", "--speed-time", "90",
                "-C", "-", "-o", str(part), url]
        subprocess.run(args, check=True)
    if not verified(part, f):
        raise ValueError(f"Checksum mismatch: {part}")
    part.replace(target)
    print("verified", target, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", choices=list(MANIFEST), nargs="+")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    tasks = [(args.root, args.endpoint.rstrip("/"), MANIFEST[name], f)
             for name in dict.fromkeys(args.assets) for f in MANIFEST[name]["files"]]
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for future in concurrent.futures.as_completed(pool.submit(download, t) for t in tasks):
            try:
                future.result()
            except Exception as e:
                print(e, file=sys.stderr, flush=True)
                failures += 1
    if failures:
        sys.exit(f"{failures} asset(s) incomplete. Rerun to resume.")


if __name__ == "__main__":
    main()
