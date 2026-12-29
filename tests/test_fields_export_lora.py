"""Test the operator-facing exporter without downloading or distributing any model."""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
from unittest import TestCase, skipUnless

import numpy as np
import torch

from fieldlab.export_lora import (
    CONFIG,
    TARGETS,
    WEIGHTS,
    calibration,
    export,
    inspect,
    moments,
    opened,
    project,
    standard,
    tensor_key,
)
from fieldlab.io import digest, read
from fieldlab.lora_smoke import toy_rows


class ExportBoundary(TestCase):
    def test_unsupported_variants(self):
        conf = dict(
            r=8,
            lora_alpha=16,
            peft_type="LORA",
            task_type="CAUSAL_LM",
            bias="none",
            target_modules=sorted(TARGETS),
        )
        self.assertEqual(standard(conf, 4), (8, 2))
        for extra in (
            {"rank_pattern": {"a": 2}},
            {"use_dora": True},
            {"use_rslora": True},
            {"modules_to_save": ["head"]},
            {"base_model_name_or_path": "", "target_modules": ["q_proj"]},
            {"lora_alpha": 7},
            {"r": True},
            {"bias": "all"},
        ):
            with self.assertRaises(ValueError):
                standard(dict(conf, **extra), 4)
        for d in (-1, 0, 8, True):
            with self.assertRaises(ValueError):
                standard(conf, d)

    def test_disallow_empty_negative_and_boolean_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "data.jsonl"
            for bad in ("", "[]", "{}", "[true]", "[1,-1]", "[4]", "[1,2,3]"):
                p.write_text(bad, encoding="utf8")
                with self.assertRaises(ValueError):
                    calibration(p, 4, 2)
            p.write_text("[1,2]\n[3]\n", encoding="utf8")
            self.assertEqual(calibration(p, 4, 2), [[1, 2], [3]])

    def test_existing_outputs_never_clobbered(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "leave"
            target.write_bytes(b"valuable")
            with self.assertRaisesRegex(ValueError, "Refuse"):
                export(d, d, d, target, 2)
            self.assertEqual(target.read_bytes(), b"valuable")

    def test_local_residual_matches_dense_direct_calculation(self):
        rng = np.random.default_rng(45)
        stored, c, examples = {}, {}, {}
        for key, m in zip("xyz", (5, 6, 10), strict=True):
            a, b = rng.normal(size=(4, 6)), rng.normal(size=(m, 4))
            x = rng.normal(size=(6, 9))
            for alpha, mat in (("A", a), ("B", b)):
                stored[tensor_key(key, alpha)] = torch.from_numpy(mat)
            y = a @ x
            c[key] = y @ y.T / 9
            examples[key] = x, b @ y
        out, audit = project(stored, c, 2, 3)
        omitted = energy = 0.0
        for key, (x, wanted) in examples.items():
            a, b = [out[tensor_key(key, n)].double().numpy() for n in "AB"]
            omitted += np.square(wanted - b @ a @ x).sum()
            energy += np.square(wanted).sum()
        self.assertAlmostEqual(audit["calibration_relative_error"], omitted / energy, places=11)
        self.assertLessEqual(omitted / energy, audit["equal_rank_relative_error"] + 1e-10)

    def test_untrained_zero_adapter_does_not_claim_zero_error(self):
        tensors, moments = {}, {}
        for key, m in zip("xyz", (5, 6, 10), strict=True):
            tensors[tensor_key(key, "A")] = torch.ones(4, 6)
            tensors[tensor_key(key, "B")] = torch.zeros(m, 4)
            moments[key] = np.eye(4)
        with self.assertRaisesRegex(ValueError, "vanish"):
            project(tensors, moments, 2, 2)


@skipUnless(find_spec("peft") and find_spec("transformers"), "Needs PEFT and Transformers")
class OfflineRoundTrip(TestCase):
    def test_real_qwen2_smoke_and_nonempty_padding(self):
        from fieldlab.lora_smoke import run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = run(root)
            self.assertLess(summary["last_training_loss"], summary["initial_loss"])
            usage = summary["usage"]
            self.assertGreater(usage["padded_slots"], usage["tokens"])
            dest = root / "compressed"
            details = read(dest / "compression.json")
            self.assertEqual(details["saved"], {k: digest(dest / k) for k in (CONFIG, WEIGHTS)})
            self.assertNotIn(str(root), json.dumps(details))
            self.assertNotIn("input_ids", json.dumps(details))
            self.assertEqual(len(details["ranks"]), 21)
            self.assertGreater(len(summary["ranks"]), 1)
            with opened(root / "base", root / "source", "cpu") as model:
                mods = inspect(model, root / "source", 4, 2)
                before, _ = moments(model, mods, toy_rows(), 83)
                after, _ = moments(model, mods, toy_rows(), 6)
                for name in mods:
                    np.testing.assert_allclose(before[name], after[name], atol=1e-6, rtol=2e-5)
                    self.assertFalse(mods[name].lora_A["default"]._forward_hooks)
                with self.assertRaises(ValueError):
                    moments(model, mods, [[0, 1, 2]], 2)
                self.assertTrue(all(not m.lora_A["default"]._forward_hooks for m in mods.values()))
