"""Regression tests for the field experiment. No downloads or GPU required."""

import importlib.util
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldlab.split import partition
from fieldlab.qqp import build
from fieldlab.index import strip_self
from fieldlab.io import fingerprint

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch
    from fieldlab.decoder import batches, collate, margins, prompt
    from fieldlab.objectives import group_loss
    from fieldlab.retriever import exclusion_mask, contrastive
    from fieldlab.train import plan


class DataTests(unittest.TestCase):
    def test_all_dev_domains_excluded_before_selecting_test(self):
        texts = {"a": {"1": "FOO", "2": "X", "3": "x", "4": "Ａ"}, "b": {"1": "foo", "2": "bar"}}
        out = partition(texts, {"a": [], "b": ["1"]}, {"a"})
        self.assertEqual(out["a"], {"dev": [], "test": ["2"], "skipped": ["1", "3", "4"]})
        self.assertEqual(out["b"]["test"], ["2"])

    def test_do_not_infer_positive_edges_or_reverse_a_conflict(self):
        rows = [
            ("a", "b", 1),
            ("c", "b", 1),
            ("a", "c", 0),
            ("d", "a", 0),
            ("a", "e", 0),
            ("f", "a", 0),
            ("a", "F", 1),
            ("a", "g", 0),
            ("a", "A", 1),
        ]
        groups, counts = build(rows, {"g"})
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["positive"], ["b"])
        self.assertEqual(groups[0]["negative"], ["d", "e"])
        for k in ("direct_conflict", "same_component_negative", "blocked", "empty_or_self"):
            self.assertEqual(counts[k], 1)
        self.assertEqual(fingerprint(groups), fingerprint(build(reversed(rows), {"g"})[0]))

    def test_self_removed_before_truncating(self):
        self.assertEqual(strip_self("a", {"b": 3, "a": 2, "c": 1}, 2), {"b": 3, "c": 1})


@unittest.skipUnless(TORCH, "Training dependencies are optional for audit-only use")
class LossTests(unittest.TestCase):
    def test_padding_and_closed_form(self):
        x = torch.tensor([1.0, 0.0, 3.0, 2.0, -1.0], dtype=torch.float64, requires_grad=True)
        loss = group_loss(x, [2, 3], [1, 2], "masked")
        self.assertAlmostEqual(loss[0].item(), math.log1p(math.exp(-1)))
        self.assertAlmostEqual(loss[1].item(), sum(math.log1p(math.exp(-i)) for i in (3, 4)) / 2)
        loss.sum().backward()
        self.assertEqual((x.grad < 0).tolist(), [True, False, True, True, False])
        self.assertAlmostEqual(x.grad[2:].sum().item(), 0)
        # The second positive must never be pushed down to reward the first.
        y = torch.tensor([-5.0, 5.0, -2.0], requires_grad=True)
        for name, sign in (("softmax", 1), ("masked", -1)):
            (grad,) = torch.autograd.grad(group_loss(y, [3], [2], name).sum(), y)
            self.assertGreater(grad[1].item() * sign, 0)

    def test_shift_only_matters_to_pointwise_and_uneven_groups(self):
        x = torch.tensor([-0.2, 1.0, 2.0, -3.0, -1.0])
        y = x + torch.tensor([4, 4, -2, -2, -2])
        for kind in ("softmax", "masked", "point"):
            a, b = (group_loss(v, [2, 3], [1, 1], kind) for v in (x, y))
            self.assertEqual(torch.allclose(a, b, atol=1e-6), kind != "point")
        for n in (0, 2):
            with self.assertRaises(ValueError):
                group_loss(x[:2], [2], [n], "masked")
        with self.assertRaises(ValueError):
            group_loss(x[:2], [5], [1], "masked")

    def test_component_filter(self):
        mask = exclusion_mask([0, 0, 2], [0, 0, 2, 1, 2, 0], "cpu")
        self.assertEqual(mask[0].tolist(), [False, True, False, False, False, True])
        self.assertFalse(mask.diagonal().any())
        q, d = torch.eye(3), torch.eye(3)[[0, 0, 2, 1, 2, 0]]
        self.assertLess(contrastive(q, d, mask), contrastive(q, d))

    def test_readout_gathers_last_real_token(self):
        from types import SimpleNamespace

        def fake(input_ids, use_cache):
            return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))

        ids, last = collate([[0, 4, 2], [3]], 11, "cpu")
        out = margins(SimpleNamespace(model=fake), torch.tensor([[1.0], [3.0]]), ids, last)
        self.assertEqual(out.tolist(), [4, 6])
        self.assertTrue(prompt("A", "B").endswith("Passage: B\n"))
        self.assertEqual(list(batches([[1] * 3, [2] * 4, [3], [4] * 2], 6)), [[2, 3], [0], [1]])

    def test_optimizer_order_is_paired_and_exhaustive(self):
        data = [([[1] * k, [2]], 1) for k in range(1, 99)]
        a = plan(data, 42)
        self.assertEqual(a, plan(data, 42))
        self.assertNotEqual(a, plan(data, 137))
        self.assertEqual(sorted(sum(a, [])), list(range(98)))


if __name__ == "__main__":
    unittest.main()
