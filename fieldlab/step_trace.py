"""A label-free index of training histories, for the desktop inspector and CPU-only exercises."""

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from pathlib import Path

from . import contrast_data as data
from .contrast_proof import projection_report, verify_receipt
from .guard_proof import trajectory
from .io import REPO, digest, fingerprint, read, require
from .update_report import calculate

ARMS = (*data.STUDIES, "guard")
METRICS = ("gradient", "proposal", "stored", "final", "counted", "band", "changed")
SCOPE = {"changed": ("guard",), "band": ("step", "guard")}


@dataclass(frozen=True)
class State:
    arm: str
    seed: int
    index: int  # one based
    row: dict
    replay: dict | None = None

    @property
    def final(self):
        return self.row["guard"]["dot"] if self.arm == "guard" else self.row["stored"]

    @property
    def scale(self):
        return self.row["m_norm"] * self.row["proposed_norm"]

    @property
    def threshold(self):
        return 1e-10 + 1e-6 * self.scale

    @property
    def band(self):
        return max(1e-8, 1e-4 * self.scale)

    def event(self, metric):
        require(metric in METRICS, "Unknown event")
        if self.arm not in SCOPE.get(metric, ARMS):
            return None
        if metric == "gradient":
            return self.row["gradient_dot"] < 0
        if metric == "proposal":
            return self.row["proposal"] > 0
        if metric == "stored":
            return self.row["stored"] > 0
        if metric == "final":
            return self.final > 0
        if metric == "counted":
            return self.final > self.threshold
        if metric == "band":
            # A comparison against the original limit, only on an actual projection.
            return self.row["proposal"] > 0 and abs(self.final) > self.band
        return self.row["guard"]["changed"] > 0


class History:
    def __init__(self, curves, replay=None):
        self.arms = ARMS if any(k.startswith("guard-") for k in curves) else data.STUDIES
        keys = {f"{arm}-{s}" for arm in self.arms for s in data.SEEDS}
        require(
            set(curves) == keys and all(len(x) == 120 for x in curves.values()),
            "Incomplete training panel",
        )
        self.rows = {}
        self.details = {}
        for s in data.SEEDS:
            if "guard" in self.arms:
                self.details[s] = trajectory(curves[f"guard-{s}"], curves[f"step-{s}"], 9232384)
            for method in self.arms:
                k = f"{method}-{s}"
                series = []
                for i, row in enumerate(curves[k], 1):
                    require(
                        row["i"] == i
                        and all(
                            isfinite(row[t])
                            for t in ("lr", "gradient_dot", "adjusted_dot", "proposal", "stored")
                        ),
                        "Corrupt training order",
                    )
                    other = None
                    if method == "step" and replay is not None:
                        trial = replay[k]
                        if not trial["different"] and trial["tensors"]["different"] == 0:
                            other = trial["diagnostics"][i - 1]
                            require(
                                other["stored"] == row["stored"]
                                and other["proposal"] == row["proposal"],
                                "Unmatched observer",
                            )
                    series.append(State(method, s, i, row, other))
                self.rows[method, s] = tuple(series)

    def state(self, method, seed, step):
        require(
            (method, seed) in self.rows and type(step) is int and 1 <= step <= 120,
            "Invalid model or step",
        )
        return self.rows[method, seed][step - 1]

    def events(self, method, seed, metric):
        series = self.rows[method, seed]
        if series[0].event(metric) is None:
            return None
        return tuple(t.index for t in series if t.event(metric))

    def counts(self, method, metric):
        """Keep the denominator and each seed, even when it contributes zero events."""
        panels = [self.events(method, s, metric) for s in data.SEEDS]
        if panels[0] is None:
            return None
        totals = tuple(map(len, panels))
        size = sum(len(self.rows[method, s]) for s in data.SEEDS)
        return sum(totals), size, totals

    def next(self, method, seed, metric, index, direction=1):
        """Skip empty seeds but never silently substitute a different method."""
        require(direction in (-1, 1), "Wrong navigation direction")
        self.state(method, seed, index)
        choices = [
            (data.SEEDS.index(s), i)
            for s in data.SEEDS
            for i in self.events(method, s, metric) or ()
        ]
        if not choices:
            return None
        current = (data.SEEDS.index(seed), index)
        if direction < 0:
            choices.reverse()
        picked = next(
            (u for u in choices if ((u > current) if direction == 1 else (u < current))), choices[0]
        )
        return self.state(method, data.SEEDS[picked[0]], picked[1])


@lru_cache(maxsize=2)
def load(repo=REPO):
    """Check the source logs and input identities. Never read the judgments or outcome metrics."""
    repo = Path(repo)
    path = repo / data.PUBLIC
    pins = read(repo / "reports/prediction-pins.json")

    def unpack(name, prefix):
        manifest = path / (prefix + "frozen.json")
        require(digest(manifest) == pins[name]["sha256"], "Unrecognized training manifest")
        signed = read(manifest)
        for f in ("steps.json.gz", "training.json"):
            require(
                digest(path / (prefix + f)) == signed["files"][prefix + f],
                "Training archive changed",
            )
        curves = read(path / (prefix + "steps.json.gz"))
        models = read(path / (prefix + "training.json"))
        require(
            set(curves) == set(models)
            and all(fingerprint(curves[k]) == item["curve"] for k, item in models.items()),
            "Wrong curve for model",
        )
        return signed, curves, models

    base, curves, models = unpack("contrast", "")
    alt, extra, runs = unpack("guard", "guard-")
    require(
        alt["contrast"] == pins["contrast"]["sha256"] and alt["inputs"] == base["inputs"],
        "Different study",
    )
    strict = projection_report(curves)
    require(strict == base["projection_check"], "Projection report differs")
    verify_receipt(strict, models, curves, read(repo / "reports/examples/step-receipt.json"))
    for s in data.SEEDS:
        m, r = models[f"step-{s}"], runs[f"guard-{s}"]
        require(
            r["reference"] == fingerprint(m)
            and all(
                m[k] == r[k] for k in ("parent", "order", "training", "trainable", "seed", "steps")
            ),
            "Wrong parent training",
        )
    log = read(path / "precision-replay.json.gz")
    audit = calculate(log, models, curves)
    report = read(path / "precision-report.json")
    require(
        report["replay"] == digest(path / "precision-replay.json.gz")
        and report["contrast"] == pins["contrast"]["sha256"]
        and all(report[k] == v for k, v in audit.items()),
        "Unrecognized precision log",
    )
    return History({**curves, **extra}, log["runs"])


if __name__ == "__main__":
    history = load()
    for method in history.arms:
        counts = {}
        for metric in METRICS:
            values = [history.events(method, s, metric) for s in data.SEEDS]
            if values[0] is not None:
                counts[metric] = sum(map(len, values))
        print(method, counts)
    print(len(history.rows) * 120, "stored updates checked without test labels.")
