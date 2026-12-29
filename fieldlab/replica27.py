"""Register a separately trained parent for a new continuation study.

The original continuation is bound to three *measured* identifiers, including
the parent release (which contains timings). A fresh parent cannot share them.
Reconstruct the old-task slice from cached token IDs and frozen rankings,
then create a separate, auditable source tree in the private run directory.
Neither the published experiment nor its validators are edited in place.
"""

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

from . import contrast_data as data
from .audit import decode
from .io import GROUPS, OUT, REPO, digest, fingerprint, read, require, write

HERE = Path(__file__).resolve().parent
PRIVATE = Path("run/replica27")
OLD = "d2f78c16679a2772ed833a342e6bcd3ff3d3b78d676d8903d072b81b210ec7f1"
CASES = "d645192202d5873b45495b264acaedbd605ded743d8cadd6ab1795c596ddb7d2"
ORIGINAL = dict(parent=data.PREVIOUS, old=OLD, cases=CASES)


def independent_slice(root, expected):
    """Do not use contrast_score.guards; derive the prefix separately from stored ranks."""
    from .predict import cached, plan

    folder = root / OUT / "release"
    frozen = folder / "frozen.json"
    require(digest(frozen) == expected, "Wrong independent parent")
    inventory = read(frozen)
    for name, sha in inventory["files"].items():
        p = (folder / name).resolve()
        require(p.is_relative_to(folder.resolve()) and digest(p) == sha, "Parent evidence drift")
    config = read(folder / "fitted.json")["config"]
    require(
        config["reader"] == "joint-full-" + data.DEPLOYED
        and config["weight"] == config["front_weight"] == 0.5
        and config["front"] == "joint-full-bge",
        "Different development selection: this conditional replication does not apply",
    )
    model = root / OUT / "models" / data.DEPLOYED / "adapter_model.safetensors"
    require(
        digest(model) == read(folder / "training.json")[data.DEPLOYED]["adapter_sha256"],
        "Different continuation weights",
    )
    guard = data.guard(read(folder / "split.json")["groups"])
    table, all_rows = {}, []
    for group in GROUPS:
        ranking = read(folder / "rankings" / (group + ".json.gz"))
        calls = plan(root, group, "joint")
        prompts, _ = cached(root / OUT / "tokens" / "joint-full", group, calls)
        offsets = {qid: 10 * j for j, qid in enumerate(calls)}
        for qid in guard[group]:
            ref = decode(ranking["names"], ranking["queries"][qid])["fixed0"]
            require(set(ref[:10]) == set(calls[qid]), "Inconsistent front ten")
            offset = offsets[qid]
            by_id = dict(zip(calls[qid], prompts[offset : offset + 10], strict=True))
            rows = [by_id[k] for k in ref[:6]]
            lengths = list(map(len, rows))
            require(lengths == ranking["allocation"][qid]["tokens"][:6], "Prompt length drift")
            table[group + "/" + qid] = dict(before=ref, lengths=lengths)
            all_rows.extend(rows)
        del prompts
    require(len(table) == 1536 and len(all_rows) == 9216, "Wrong old-task budget")
    return dict(parent=expected, old=fingerprint(all_rows), cases=fingerprint(table))


def snapshot(bindings):
    """Only three 64-character identifiers can differ. All other bytes are copied."""
    require(
        bindings.keys() == ORIGINAL.keys()
        and all(re.fullmatch(r"[0-9a-f]{64}", value) for value in bindings.values()),
        "Bad replication identifiers",
    )
    files = {
        p.name: p.read_bytes()
        for p in sorted(HERE.iterdir())
        if p.is_file() and p.suffix in (".py", ".json") and p.name != "replica27.py"
    }
    for key, prior in ORIGINAL.items():
        name = "contrast_data.py" if key == "parent" else "contrast_proof.py"
        require(files[name].count(prior.encode()) == 1, f"Unrecognized contract: {key}")
        files[name] = files[name].replace(prior.encode(), bindings[key].encode())
    return files


def prepare(root, expected):
    dest = root / PRIVATE
    require(
        not dest.exists()
        and not (root / data.RUN).exists()
        and not any(
            (root / OUT / "release" / n).exists() for n in ("judgments.json.gz", "metrics.json")
        ),
        "Register in a new private run before the continuation or test evaluation",
    )
    bindings = independent_slice(root, expected)
    files = snapshot(bindings)
    dest.mkdir(parents=True, exist_ok=False)
    code = dest / "fieldlab"
    code.mkdir()
    for name, body in files.items():
        (code / name).write_bytes(body)
    record = dest / "lineage.json"
    write(
        record,
        dict(
            identifiers=bindings,
            original=ORIGINAL,
            builder=digest(Path(__file__)),
            code={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        ),
    )
    return digest(record)


def check(root, lock):
    dest = root / PRIVATE
    record = dest / "lineage.json"
    require(digest(record) == lock, "Not the registered independent study")
    meta = read(record)
    require(
        meta["original"] == ORIGINAL
        and meta["builder"] == digest(Path(__file__))
        and meta["identifiers"]["parent"] == digest(root / OUT / "release/frozen.json"),
        "Different parent or replication tool",
    )
    folder = dest / "fieldlab"
    files = snapshot(meta["identifiers"])
    require(
        set(files) == set(meta["code"]) == {p.name for p in folder.iterdir()},
        "Unexpected files in replication package",
    )
    for name, content in files.items():
        require(
            digest(folder / name) == meta["code"][name] == hashlib.sha256(content).hexdigest(),
            "Replication source drift: " + name,
        )
    return dest


def follow(root, lock, stage, seal):
    directory = check(root, lock)
    target = str(root / data.RUN / "release")
    archive = Path(target)
    additions = (
        "shadow",
        "shadow-check",
        "guard-train",
        "guard-score",
        "guard-proof",
        "guard-report",
    )
    if stage in ("proof", "report", *additions):
        require(seal is not None, "Pass your own continuation SHA-256 with --seal")
    if stage == "report":
        require((root / OUT / "release/judgments.json.gz").exists(), "Evaluate the parent first")
    if stage in additions:
        path = archive / (
            "guard-frozen.json" if stage in ("guard-proof", "guard-report") else "frozen.json"
        )
        require(path.is_file() and digest(path) == seal, "Wrong independent prediction commitment")
        if stage in ("shadow", "guard-train", "guard-score"):
            require(
                not any(
                    p.exists()
                    for p in (
                        root / OUT / "release/judgments.json.gz",
                        archive / "judgments.json.gz",
                        archive / "metrics.json",
                    )
                ),
                "Complete additional training before evaluation",
            )
        if stage == "guard-report":
            require(
                (archive / "judgments.json.gz").is_file() and (archive / "metrics.json").is_file(),
                "Evaluate the original contrast first",
            )
    tasks = {
        "shadow": ["update_replay", "--output", str(archive / "precision-replay.json.gz")],
        "shadow-check": ["update_report", "--folder", target, "--expected", seal, "--record"],
        "guard-train": ["guard_train"],
        "guard-score": ["guard_score"],
        "guard-proof": ["guard_proof", "--folder", target, "--expected", seal],
        "guard-report": ["guard_report", "--folder", target, "--expected", seal, "--record"],
        "smoke": ["contrast_train", "--smoke"],
        "train": ["contrast_train"],
        "score": ["contrast_score"],
        "proof": ["contrast_proof", "--folder", target, "--expected", seal],
        "report": [
            "contrast_report",
            "--folder",
            target,
            "--record-from",
            str(root),
            "--expected",
            seal,
        ],
    }
    module, *args = tasks[stage]
    child_env = dict(
        os.environ, PYTHONPATH=str(directory), RANK1_REPO=str(REPO), PYTHONDONTWRITEBYTECODE="1"
    )
    subprocess.run(
        [sys.executable, "-B", "-P", "-u", "-m", "fieldlab." + module, *args],
        cwd=root,
        env=child_env,
        check=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "audit",
            "prepare",
            "smoke",
            "train",
            "score",
            "proof",
            "report",
            "shadow",
            "shadow-check",
            "guard-train",
            "guard-score",
            "guard-proof",
            "guard-report",
        ),
    )
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--expected", help="Precommitted SHA-256 of your experiment 25")
    p.add_argument("--lock", help="Precommitted SHA-256 of the new lineage record")
    p.add_argument(
        "--seal",
        help="SHA-256 of your independent frozen.json, or guard-frozen.json for guard-proof and guard-report",
    )
    a = p.parse_args()
    root = a.root.resolve()
    if a.stage == "audit":
        require(independent_slice(root, data.PREVIOUS) == ORIGINAL, "Original slate drift")
        print("Reconstructed the original parent, 1,536 prefixes and 9,216 token sequences.")
    elif a.stage == "prepare":
        require(a.expected, "Give the frozen parent digest with --expected")
        print("Record this SHA-256 before continuing:", prepare(root, a.expected))
    else:
        require(a.lock, "Provide your independent lineage digest with --lock")
        follow(root, a.lock, a.stage, a.seal)


if __name__ == "__main__":
    main()
