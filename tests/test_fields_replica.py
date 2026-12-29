"""Independent runs must never rewrite, impersonate or silently share the historical study."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fieldlab import replica27 as r
from fieldlab.io import digest, write


class IndependentRun(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / r.OUT / "release" / "frozen.json"
        write(self.file, {"independent": True})
        self.new = dict(parent=digest(self.file), old="b" * 64, cases="c" * 64)

    def create(self):
        with patch.object(r, "independent_slice", return_value=self.new):
            return r.prepare(self.root, self.new["parent"])

    def test_substitution_is_explicit_and_private(self):
        snapshots = r.snapshot(r.ORIGINAL)
        copy = r.snapshot(self.new)
        changed = [k for k in copy if snapshots[k] != copy[k]]
        self.assertEqual(changed, ["contrast_data.py", "contrast_proof.py"])
        for name in changed:
            self.assertEqual(snapshots[name], (r.HERE / name).read_bytes())
            self.assertEqual(len(copy[name]), len(snapshots[name]))
        lock = self.create()
        path = r.check(self.root, lock)
        self.assertEqual(path, self.root / r.PRIVATE)
        env = dict(os.environ, PYTHONPATH=str(path), RANK1_REPO=str(r.REPO))
        args = [
            sys.executable,
            "-B",
            "-P",
            "-S",
            "-c",
            "from fieldlab import contrast_data as c; from fieldlab import contrast_proof; "
            "import json; print(json.dumps([c.PREVIOUS, c.__file__]))",
        ]
        parent, location = json.loads(subprocess.check_output(args, env=env, cwd=self.root))
        self.assertEqual(self.new["parent"], parent)
        self.assertTrue(Path(location).is_relative_to(path))
        self.assertEqual(r.check(self.root, lock), path)
        with self.assertRaisesRegex(ValueError, "new private run"):
            self.create()
        self.assertEqual(r.ORIGINAL["parent"], r.data.PREVIOUS)

    def test_lock_and_source_drift(self):
        lock = self.create()
        with self.assertRaisesRegex(ValueError, "registered independent study"):
            r.check(self.root, "0" * 64)
        path = r.check(self.root, lock) / "fieldlab" / "contrast_proof.py"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "source drift"):
            r.check(self.root, lock)

    def test_different_parent_and_early_report(self):
        lock = self.create()
        with self.assertRaisesRegex(ValueError, "continuation SHA"):
            r.follow(self.root, lock, "proof", None)
        with self.assertRaisesRegex(ValueError, "parent first"):
            r.follow(self.root, lock, "report", "d" * 64)
        write(self.file, {"independent": "replacement"})
        with self.assertRaisesRegex(ValueError, "Different parent"):
            r.check(self.root, lock)

    def test_guard_stages_stay_bound_to_two_distinct_manifests(self):
        lock = self.create()
        dest = self.root / r.data.RUN / "release"
        main = dest / "frozen.json"
        extra = dest / "guard-frozen.json"
        write(main, dict(arms=["step"]))
        write(extra, dict(contrast=digest(main)))
        with patch.object(r.subprocess, "run") as start:
            for stage, module in (
                ("shadow", "update_replay"),
                ("shadow-check", "update_report"),
                ("guard-train", "guard_train"),
                ("guard-score", "guard_score"),
                ("guard-proof", "guard_proof"),
            ):
                pin = digest(extra if stage == "guard-proof" else main)
                r.follow(self.root, lock, stage, pin)
                self.assertIn("fieldlab." + module, start.call_args.args[0])
                self.assertEqual(
                    start.call_args.kwargs["env"]["PYTHONPATH"], str(self.root / r.PRIVATE)
                )
                self.assertEqual(start.call_args.kwargs["cwd"], self.root)
            with self.assertRaisesRegex(ValueError, "commitment"):
                r.follow(self.root, lock, "guard-proof", digest(main))
            with self.assertRaisesRegex(ValueError, "original contrast first"):
                r.follow(self.root, lock, "guard-report", digest(extra))
            write(dest / "metrics.json", {})
            write(dest / "judgments.json.gz", {})
            for stage in ("shadow", "guard-train", "guard-score"):
                with self.assertRaisesRegex(ValueError, "before evaluation"):
                    r.follow(self.root, lock, stage, digest(main))
            r.follow(self.root, lock, "guard-report", digest(extra))
            self.assertIn("fieldlab.guard_report", start.call_args.args[0])
            self.assertEqual(start.call_count, 6)

    def test_already_judged_and_invalid_binding(self):
        write(self.file.with_name("judgments.json.gz"), {})
        with self.assertRaisesRegex(ValueError, "new private run"):
            self.create()
        with self.assertRaisesRegex(ValueError, "identifiers"):
            r.snapshot(dict(self.new, parent="other"))


if __name__ == "__main__":
    unittest.main()
