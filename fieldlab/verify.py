"""Check eight public prediction commitments, then replay as much as requested."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

from .io import REPO, digest, read, require

FIELDS = Path("reports/25-fields")
SCHOLAR = Path("reports/26-scholar")
REGISTER = Path("reports/prediction-pins.json")
PINS = {
    "main": FIELDS / "frozen.json",
    **{
        k: FIELDS / (k + "-frozen.json")
        for k in ("index", "body", "decision", "clip", "rank", "stream")
    },
    "scholar": SCHOLAR / "frozen.json",
}
PARENTS = {
    "decision": ("frozen", "main"),
    "rank": ("main", "main"),
    "clip": ("main", "main"),
    "stream": ("decision", "decision"),
}


def git_check(root, path, commit, sha):
    """Git objects are optional. A source ZIP has no history."""
    require(re.fullmatch(r"[0-9a-f]{40}", commit), "Invalid commit")
    data = subprocess.check_output(["git", "show", commit + ":" + path.as_posix()], cwd=root)
    require(hashlib.sha256(data).hexdigest() == sha, "Different historical pin: " + str(path))
    artifacts = [str((folder / "judgments.json.gz").as_posix()) for folder in (FIELDS, SCHOLAR)]
    present = subprocess.check_output(
        ["git", "ls-tree", "--name-only", commit, "--", *artifacts], cwd=root
    )
    require(not present, "Test judgments already in the published snapshot")
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=root, check=True)


def verify(root, history=False):
    pins = read(root / REGISTER)
    require(pins.keys() == PINS.keys(), "Unexpected or missing prediction study")
    counts = {}
    for name, path in PINS.items():
        item = pins[name]
        sha = item["sha256"]
        require(re.fullmatch(r"[0-9a-f]{40}", item["commit"]), "Invalid commit")
        require(sha == digest(root / path), "Wrong prediction pin: " + name)
        if history:
            git_check(root, path, item["commit"], sha)
        snap = read(root / path)
        if name in PARENTS:
            key, parent = PARENTS[name]
            require(snap[key] == pins[parent]["sha256"], "Wrong parent: " + name)
        if name == "scholar":
            require(
                snap["learner"] == digest(root / FIELDS / "joint-dev.json"),
                "Transfer learner changed",
            )
        base = (root / path.parent).resolve()
        require(snap["files"], "Empty evidence inventory")
        for file, expected in snap["files"].items():
            target = (base / file).resolve()
            require(target.is_relative_to(base), "Path leaves experiment folder")
            require(digest(target) == expected, f"Evidence drift: {name}/{file}")
        counts[name] = len(snap["files"])
    return pins, counts


def tasks(pins, deep=False):
    yield "audit", []
    yield "cases", []
    if not deep:
        return
    yield "replay", ["--refit", "--statistics"]
    for key in ("decision", "stream"):
        yield key + "_run", ["--folder", FIELDS.as_posix(), "--verify"]
    for key in ("index", "body", "decision", "clip", "rank", "stream", "scholar"):
        yield key + "_report", ["--expected", pins[key]["sha256"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--git", action="store_true", help="Also verify the exact historical Git objects")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pins-only", action="store_true", help="No test judgments needed")
    mode.add_argument("--deep", action="store_true", help="Refit, bootstrap and check every extension")
    a = p.parse_args()
    pins, counts = verify(REPO, a.git)
    print("Verified pre-evaluation inventories:", counts, flush=True)
    if a.pins_only:
        return
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for name, flags in tasks(pins, a.deep):
        command = [sys.executable] + (["-S"] if sys.flags.no_site else [])
        command += ["-m", "fieldlab." + name, *flags]
        print("Recomputing", name, flush=True)
        subprocess.run(command, cwd=REPO, env=env, check=True)
    print("All requested offline checks passed.")


if __name__ == "__main__":
    main()
