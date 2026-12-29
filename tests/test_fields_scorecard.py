"""The short scorecard cannot silently drop a registered comparison or round the archived CSV."""

import csv
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from fieldlab import scorecard as s


class ResultIndexTests(unittest.TestCase):
    def setUp(self):
        self.root = Path("unused")
        self.files = {}
        pins = {k: {} for k in ("scholar", "contrast", "guard")}
        for study, filename, key, _ in s.RUNS:
            pins[study] = {}
            item = self.files.setdefault(f"{s.FORUM}/{filename}.json", {"contrasts": {}})
            item["contrasts"][key] = {"delta": -0.02, "interval": [-0.025, -0.003]}
        self.files["prediction-pins.json"] = pins
        self.files[s.PAPERS + "/metrics.json"] = {
            "comparisons": {"context_static": {"delta": 0.001, "interval": [-0.002, 0.002]}}
        }
        change = {
            "paired_delta": -1 / 4149,
            "paired_interval": [-0.01, 0.02],
            "forum_delta": 0.001234567890123,
            "forum_interval": [0.001, 0.003],
        }
        self.files[s.PAIRED + "/metrics.json"] = {"contrasts": {"primary": change}}
        self.files[s.PAIRED + "/guard-results.json"] = {"paired": {"mean": change}}

    def rows(self):
        def source(path):
            return self.files[path.relative_to(self.root).as_posix()]

        with patch.object(s, "read", side_effect=source):
            return list(s.rows(self.root))

    def test_pair_and_forum_units_are_not_interchangeable(self):
        rows = self.rows()
        self.assertEqual(len(rows), len(s.RUNS) + 5)
        by_id = {(r[0], r[1], r[2]): r for r in rows}
        self.assertEqual(len(by_id), len(rows))
        data = list(csv.DictReader(io.StringIO(s.render(rows))))
        self.assertEqual(
            [r["unit"] for r in data[-5:]],
            ["paper", "doc cluster", "query", "doc cluster", "query"],
        )
        self.assertEqual(float(data[-1]["delta"]), 0.001234567890123)
        self.assertEqual(float(data[-2]["delta"]), -1 / 4149)
        self.assertEqual(data[-2]["key"], "paired.mean.paired")
        self.assertEqual(data[-1]["source"], "27-contrast/guard-results.json")
        self.assertEqual({r["unit"] for r in data if r["study"] == "stream"}, {"window"})
        self.assertTrue(all(float(r["delta"]) < 0 for r in data[: len(s.RUNS)]))

    def test_missing_or_additional_study_cannot_disappear(self):
        pins = self.files["prediction-pins.json"]
        pins["additional"] = {}
        with self.assertRaisesRegex(ValueError, "Missing study"):
            self.rows()
        pins.pop("additional")
        pins.pop("guard")
        with self.assertRaisesRegex(ValueError, "Missing study"):
            self.rows()

    def test_invalid_estimates_rejected(self):
        for delta, lo, hi in ((float("nan"), 0, 1), (0, 0, float("inf")), (0, 2, 1), (True, 0, 1)):
            with self.subTest(delta=delta, lo=lo, hi=hi), self.assertRaises(ValueError):
                s.effect(
                    "x", "y", "z", dict(delta=delta, interval=[lo, hi]), "query", "file", "key"
                )
