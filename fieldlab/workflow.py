"""List or run the study in isolated Python subprocesses. Evaluation is always separate."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from .io import REPO, OUT, require

STAGES = {
    "source": ["split", "ask"],
    "index": ["index bm25", "index bge", "diagnose", "learn_pool", "pools old"],
    "encoders": ["retriever batch", "retriever hard", "retriever shielded", "pools build"],
    "qqp": [
        "train masked",
        "train point",
        "train softmax",
        "train masked --seed 137",
        "train point --seed 137",
        "train masked --seed 2026",
        "train point --seed 2026",
    ],
    "mining": [
        "mine",
        "matched",
        "train masked --source random",
        "train masked --source mined",
        "train masked --source screened",
        "train masked --source matched",
    ],
    "tokens": [
        "predict cache --pool old --view full",
        "predict cache --pool old",
        "predict cache --pool pool",
        "predict cache --pool joint",
        "predict cache --pool joint --view full",
    ],
    "scores": ["matrix"],
    "freeze": ["assemble", "freeze", "decision_run"],
    "optional": [
        "ann",
        "index_trial build",
        "index_trial pair",
        "contamination",
        "no_banner all",
        "catalog",
        "benchmark",
        "decision_live --benchmark",
    ],
}


def execute(root, stage, run):
    chosen = list(STAGES)[:-1] if stage == "all" else [stage]
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS=os.environ.get("SLURM_CPUS_PER_TASK", "4"),
    )
    for s in chosen:
        for step in STAGES[s]:
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "fieldlab." + step.split()[0],
                *step.split()[1:],
                "--root",
                str(root),
            ]
            print(f"[{s}]", *cmd, flush=True)
            if run:
                subprocess.run(cmd, cwd=REPO, env=env, check=True)
    if run and "freeze" in chosen:
        require((root / OUT / "release/frozen.json").is_file(), "Prediction freeze missing")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["all", *STAGES], default="all", nargs="?")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--run", action="store_true", help="Without this flag print the plan only.")
    args = p.parse_args()
    execute(args.root.resolve(), args.stage, args.run)
