"""Check eleven public prediction commitments, then replay as much as requested."""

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
    "across": FIELDS / "across-frozen.json",
    "contrast": Path("reports/27-contrast/frozen.json"),
    "guard": Path("reports/27-contrast/guard-frozen.json"),
}
PARENTS = {
    "decision": ("frozen", "main"),
    "rank": ("main", "main"),
    "clip": ("main", "main"),
    "stream": ("decision", "decision"),
    "across": ("rank", "rank"),
    "contrast": ("main", "main"),
    "guard": ("contrast", "contrast"),
}


def member(root, name):
    """Register paths are repository-relative POSIX names, even on Windows."""
    path = Path(name)
    require(
        isinstance(name, str)
        and re.fullmatch(r"[A-Za-z0-9_./-]+", name)
        and path.as_posix() == name
        and not path.is_absolute()
        and ".." not in path.parts
        and not name.startswith("-")
        and (root / path).resolve().is_relative_to(root.resolve()),
        "Invalid evidence path",
    )
    return path


def sources(root, snap):
    mapping = snap.get("sources", snap.get("source"))
    require(isinstance(mapping, dict) and mapping, "No source inventory")
    tracked = []
    for key, sha in mapping.items():
        filename = key if "/" in key else "fieldlab/" + key + ".py"
        path = member(root, filename)
        require(path.parts[0] in ("fieldlab", "scripts", "reports"), "Unknown code root")
        require(digest(root / path) == sha, f"Source drift: {path}")
        tracked.append(path)
    return tracked


def git_check(root, path, commit, sha, tracked, archive):
    """Check the original pin and the complete public archive before any test outcomes."""
    require(all(re.fullmatch(r"[0-9a-f]{40}", k) for k in (commit, archive)), "Invalid commit")
    snapshot = subprocess.run(
        ["git", "show", commit + ":" + path.as_posix()], cwd=root, capture_output=True
    )
    require(snapshot.returncode == 0, "Missing historical inventory: " + path.as_posix())
    data = snapshot.stdout
    require(hashlib.sha256(data).hexdigest() == sha, "Different historical pin: " + str(path))
    artifacts = [
        (folder / name).as_posix()
        for folder in (FIELDS, SCHOLAR, Path("reports/27-contrast"))
        for name in ("judgments.json.gz", "metrics.json")
    ]
    earlier = subprocess.check_output(
        ["git", "rev-list", "-1", archive, "--", *artifacts], cwd=root
    )
    require(not earlier, "Test outcomes already in the published history")
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, archive], cwd=root, check=True)
    subprocess.run(["git", "merge-base", "--is-ancestor", archive, "HEAD"], cwd=root, check=True)
    keys = [p.as_posix() for p in sorted({*tracked, path})]
    blobs = subprocess.check_output(
        ["git", "ls-tree", "-r", "-z", archive, "--", "fieldlab", "scripts", "reports"], cwd=root
    )
    expected = {}
    for line in blobs.split(b"\0"):
        if not line:
            continue
        attrs, file = line.split(b"\t", 1)
        mode, kind, obj = attrs.split()
        if kind == b"blob" and mode in (b"100644", b"100755"):
            expected[file.decode("utf-8")] = obj
    actual = subprocess.check_output(
        ["git", "hash-object", "--no-filters", "--stdin-paths"],
        cwd=root,
        input=("\n".join(keys) + "\n").encode("ascii"),
    ).splitlines()
    for file, blob in zip(keys, actual, strict=True):
        require(expected.get(file) == blob, "Evidence absent or changed at commit: " + file)


def verify(root, history=False):
    if history:
        shallow = subprocess.check_output(["git", "rev-parse", "--is-shallow-repository"], cwd=root)
        require(shallow.strip() == b"false", "--git needs full history; fetch --unshallow first")
    pins = read(root / REGISTER)
    require(pins.keys() == PINS.keys(), "Unexpected or missing prediction study")
    counts = {}
    for name, path in PINS.items():
        item = pins[name]
        sha = item["sha256"]
        require(re.fullmatch(r"[0-9a-f]{40}", item["commit"]), "Invalid commit")
        require(sha == digest(root / path), "Wrong prediction pin: " + name)
        snap = read(root / path)
        tracked = sources(root, snap)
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
            name_in_folder = member(base, file)
            tracked.append(path.parent / name_in_folder)
            target = (base / name_in_folder).resolve()
            require(target.is_relative_to(base), "Path leaves experiment folder")
            require(digest(target) == expected, f"Evidence drift: {name}/{file}")
        if name == "scholar":
            tracked.append(FIELDS / "joint-dev.json")
        if history:
            git_check(root, path, item["commit"], sha, tracked, pins["guard"]["commit"])
        counts[name] = len(snap["files"])
    return pins, counts


def tasks(pins, deep=False):
    yield "audit", []
    for module in (
        "cases",
        "exchange",
        "exchange_audit",
        "intent",
        "tokenizer_check",
        "scorecard",
        "pair_review",
        "timing",
        "stability_audit",
        "fusion_ceiling",
        "ceiling_report",
        "stream_trace",
        "step_trace",
        "export_check",
        "example_audit",
        "example_batch",
        "adapter_report",
        "adapter_shape_report",
        "adapter_precision_report",
    ):
        yield module, []
    yield "weight_path", ["--judged"]
    yield "packing_cases", ["--judged"]
    yield "guard_proof", ["--expected", pins["guard"]["sha256"]]
    yield "update_report", ["--expected", pins["contrast"]["sha256"]]
    yield (
        "contrast_proof",
        [
            "--expected",
            pins["contrast"]["sha256"],
            "--receipt",
            "reports/examples/step-receipt.json",
        ],
    )
    if not deep:
        return
    yield "replay", ["--refit", "--statistics"]
    yield "packing_report", []
    yield "fusion_ceiling", ["--rebuild"]
    yield "ceiling_verify", []
    yield "redraw_report", []
    yield "paper_features", []
    yield "across_report", ["--expected", pins["across"]["sha256"]]
    yield "contrast_report", ["--expected", pins["contrast"]["sha256"]]
    yield "guard_report", ["--expected", pins["guard"]["sha256"]]
    yield "laptop_check", []
    yield "exchange_build", ["--expected", pins["decision"]["sha256"]]
    yield "example_batch", ["--model"]
    for key in ("decision", "stream"):
        yield key + "_run", ["--folder", FIELDS.as_posix(), "--verify"]
    for key in ("index", "body", "decision", "clip", "rank", "stream", "scholar"):
        yield key + "_report", ["--expected", pins[key]["sha256"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--git", action="store_true", help="Also verify the exact historical Git objects"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pins-only", action="store_true", help="No test judgments needed")
    mode.add_argument(
        "--deep", action="store_true", help="Refit, bootstrap and check every extension"
    )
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
