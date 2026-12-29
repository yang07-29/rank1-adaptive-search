"""Exercise the pre-judgment audit without relying on full downloaded artifacts."""

from pathlib import Path
import tempfile
from unittest import TestCase

from fieldlab.io import digest, read, write
from fieldlab.scholar_report import retrieval_path
from fieldlab.verify import FIELDS, PARENTS, PINS, REGISTER, SCHOLAR, tasks, verify


class VerificationTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        write(self.root / FIELDS / "joint-dev.json", {"locked": True})
        pins = {}
        for name, path in PINS.items():
            path = self.root / path
            evidence = path.parent / (name + ".json.gz")
            write(evidence, [name])
            pin = {"files": {evidence.name: digest(evidence)}}
            if name in PARENTS:
                key, parent = PARENTS[name]
                pin[key] = pins[parent]["sha256"]
            if name == "scholar":
                pin["learner"] = digest(self.root / FIELDS / "joint-dev.json")
            write(path, pin)
            pins[name] = {"commit": "a" * 40, "sha256": digest(path)}
        self.pins = pins
        write(self.root / REGISTER, pins)

    def test_both_layouts_reuse_published_retriever(self):
        self.assertEqual(retrieval_path(SCHOLAR), FIELDS / "joint-dev.json")
        self.assertEqual(
            retrieval_path(Path("results/26-scholar/release")),
            Path("results/25-fields/release/joint-dev.json"),
        )

    def test_blind_check_and_read_only_tasks(self):
        pins, counts = verify(self.root)
        self.assertEqual(len(counts), 8)
        self.assertEqual(sum(counts.values()), 8)
        deep = list(tasks(pins, deep=True))
        self.assertEqual(len(deep), 12)
        self.assertEqual(deep[:2], list(tasks(pins)))
        for name, args in deep:
            self.assertFalse(any(a.startswith("--record") for a in args))
            if name.endswith("_run"):
                self.assertIn("--verify", args)

    def test_wrong_evidence_or_snapshot(self):
        target = self.root / PINS["index"]
        write(target.parent / "index.json.gz", ["reordered"])
        with self.assertRaisesRegex(ValueError, "Evidence drift"):
            verify(self.root)
        write(target, {})
        with self.assertRaisesRegex(ValueError, "Wrong prediction pin"):
            verify(self.root)

    def test_wrong_decision_parent_even_if_rehashed(self):
        path = self.root / PINS["stream"]
        snap = read(path)
        snap["decision"] = self.pins["main"]["sha256"]
        write(path, snap)
        self.pins["stream"]["sha256"] = digest(path)
        write(self.root / REGISTER, self.pins)
        with self.assertRaisesRegex(ValueError, "Wrong parent"):
            verify(self.root)

    def test_missing_study_or_different_fit(self):
        write(self.root / FIELDS / "joint-dev.json", {"locked": False})
        with self.assertRaisesRegex(ValueError, "Transfer learner"):
            verify(self.root)
        del self.pins["scholar"]
        write(self.root / REGISTER, self.pins)
        with self.assertRaisesRegex(ValueError, "missing prediction study"):
            verify(self.root)
