"""Exercise the pre-judgment audit without relying on full downloaded artifacts."""

from pathlib import Path
import tempfile
import shutil
import subprocess
from unittest import TestCase, skipUnless

from fieldlab.io import digest, read, write
from fieldlab.scholar_report import retrieval_path
from fieldlab.verify import FIELDS, PARENTS, PINS, REGISTER, SCHOLAR, tasks, verify


class VerificationTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        write(self.root / FIELDS / "joint-dev.json", {"locked": True})
        module = self.root / "fieldlab/demo.py"
        module.parent.mkdir()
        module.write_bytes(b"# measurement\n")
        pins = {}
        for name, path in PINS.items():
            path = self.root / path
            evidence = path.parent / (name + ".json.gz")
            write(evidence, [name])
            pin = {"files": {evidence.name: digest(evidence)}, "sources": {"demo": digest(module)}}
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
        self.assertEqual(len(counts), 11)
        self.assertEqual(sum(counts.values()), 11)
        deep = list(tasks(pins, deep=True))
        short = list(tasks(pins))
        self.assertEqual(len(short), 25)
        self.assertEqual(len(deep), 46)
        self.assertIn(("stability_audit", []), short)
        self.assertIn(("ceiling_report", []), short)
        self.assertIn(("ceiling_verify", []), deep)
        self.assertIn(("weight_path", ["--judged"]), short)
        self.assertIn(("intent", []), short)
        self.assertIn(("tokenizer_check", []), short)
        self.assertIn(("pair_review", []), short)
        self.assertIn(("exchange_audit", []), short)
        self.assertIn(("guard_proof", ["--expected", pins["guard"]["sha256"]]), short)
        self.assertIn(("guard_report", ["--expected", pins["guard"]["sha256"]]), deep)
        self.assertIn(("paper_features", []), deep)
        self.assertIn(("redraw_report", []), deep)
        self.assertEqual(deep[: len(short)], short)
        self.assertIn(("across_report", ["--expected", pins["across"]["sha256"]]), deep)
        self.assertIn(
            (
                "contrast_proof",
                [
                    "--expected",
                    pins["contrast"]["sha256"],
                    "--receipt",
                    "reports/examples/step-receipt.json",
                ],
            ),
            short,
        )
        self.assertIn(("contrast_report", ["--expected", pins["contrast"]["sha256"]]), deep)
        self.assertIn(("exchange_build", ["--expected", pins["decision"]["sha256"]]), deep)
        for name, args in deep:
            self.assertFalse(any(a.startswith("--record") for a in args))
            if name.endswith("_run"):
                self.assertIn("--verify", args)

    def test_source_mismatch_without_changing_predictions(self):
        (self.root / "fieldlab/demo.py").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "Source drift"):
            verify(self.root)

    def test_wrong_evidence_or_snapshot(self):
        target = self.root / PINS["index"]
        write(target.parent / "index.json.gz", ["reordered"])
        with self.assertRaisesRegex(ValueError, "Evidence drift"):
            verify(self.root)
        write(target, {})
        with self.assertRaisesRegex(ValueError, "Wrong prediction pin"):
            verify(self.root)

    @skipUnless(shutil.which("git"), "Local Git is optional")
    def test_publish_digest_first_then_archive_before_outcomes(self):
        def git(*args):
            return (
                subprocess.check_output(
                    [
                        "git",
                        "-c",
                        "user.name=Audit",
                        "-c",
                        "user.email=test@example.org",
                        "-c",
                        "commit.gpgSign=false",
                        "-c",
                        "core.autocrlf=false",
                        *args,
                    ],
                    cwd=self.root,
                )
                .decode()
                .strip()
            )

        def save():
            git("commit", "-q", "-m", "Local test")
            return git("rev-parse", "HEAD")

        git("init", "-q")
        git("add", "--", *(path.as_posix() for path in PINS.values()))
        first = save()
        git("add", "--", "reports", "fieldlab")
        complete = save()
        for item in self.pins.values():
            item["commit"] = complete
        self.pins["index"]["commit"] = first
        write(self.root / REGISTER, self.pins)
        verify(self.root, history=True)

        # Referring to an earlier digest is fine, but the last commitment must
        # have all of the files. A later change in the working copy cannot fill a gap.
        for item in self.pins.values():
            item["commit"] = first
        write(self.root / REGISTER, self.pins)
        with self.assertRaisesRegex(ValueError, "Evidence absent or changed"):
            verify(self.root, history=True)
        write(self.root / FIELDS / "judgments.json.gz", {})
        git("add", "--", (FIELDS / "judgments.json.gz").as_posix())
        judged = save()
        for item in self.pins.values():
            item["commit"] = judged
        write(self.root / REGISTER, self.pins)
        with self.assertRaisesRegex(ValueError, "Test outcomes"):
            verify(self.root, history=True)

    def test_wrong_decision_parent_even_if_rehashed(self):
        path = self.root / PINS["stream"]
        snap = read(path)
        snap["decision"] = self.pins["main"]["sha256"]
        write(path, snap)
        self.pins["stream"]["sha256"] = digest(path)
        write(self.root / REGISTER, self.pins)
        with self.assertRaisesRegex(ValueError, "Wrong parent"):
            verify(self.root)

    def test_wrong_continual_parent_even_if_rehashed(self):
        path = self.root / PINS["contrast"]
        snap = read(path)
        snap["main"] = self.pins["decision"]["sha256"]
        write(path, snap)
        self.pins["contrast"]["sha256"] = digest(path)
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
