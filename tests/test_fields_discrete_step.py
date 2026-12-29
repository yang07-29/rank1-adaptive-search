import unittest
import torch

from fieldlab.contrast_math import dot, project
from fieldlab.discrete_step import diagnose, guard, EXPANSIONS, REFINEMENTS


class RoundedStep(unittest.TestCase):
    def setUp(self):
        self.before = torch.ones(2)
        self.eps = torch.finfo(torch.float32).eps
        self.adam = self.before + torch.tensor([self.eps, 0.0])
        self.memory = torch.tensor([1.0, 4.0])

    def test_corrected_in_isolation_but_not_after_write(self):
        theta, adam, m = self.before, self.adam, self.memory
        u = adam - theta
        projected = project(u, m, displacement=True)
        self.assertEqual(dot(projected, m), 0.0)
        self.assertTrue(torch.equal(theta + projected, adam))
        self.assertEqual(dot(theta + projected - theta, m), self.eps)
        verdict = diagnose(theta, adam, m, adam)
        self.assertEqual(verdict["addition"], self.eps)
        self.assertEqual(verdict["subtraction"], 0.0)
        self.assertEqual(verdict["unchanged"], 2)
        self.assertEqual(verdict["shadow"]["mode"], "search")
        self.assertTrue(verdict["shadow"]["moved"])
        self.assertLessEqual(verdict["shadow"]["dot"], 0.0)
        self.assertEqual(verdict["shadow"]["changed"], 1)

    def test_fallback_respects_budget_and_input_aliasing(self):
        t, s = guard(self.before, self.adam, self.memory, expansions=0)
        self.assertTrue(torch.equal(t, self.before))
        self.assertEqual(s, dict(mode="fallback", dot=0.0, extra=0, scale=None))
        t.zero_()
        self.assertEqual(self.before.tolist(), [1.0, 1.0])

    def test_negative_proposal_and_zero_reference_preserve_adam(self):
        for m in (-self.memory, torch.zeros_like(self.memory)):
            t, r = guard(self.before, self.adam, m)
            self.assertEqual(r["mode"], "adam")
            self.assertTrue(torch.equal(t, self.adam))
            self.assertNotEqual(t.data_ptr(), self.adam.data_ptr())

    def test_random_multi_scale_updates(self):
        generator = torch.Generator().manual_seed(7301)
        for n in (1, 2, 3, 31, 1000):
            for scale in (1.0, 1e-4, 1e-7, 1e-9):
                for _ in range(12):
                    before = torch.randn(n, generator=generator)
                    adam = before + scale * torch.randn(n, generator=generator)
                    m = torch.randn(n, generator=generator)
                    args = (before, adam, m)
                    orig = tuple(x.clone() for x in args)
                    updated, info = guard(*args)
                    self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, orig, strict=True)))
                    self.assertLessEqual(info["extra"], EXPANSIONS + REFINEMENTS)
                    self.assertEqual(info["dot"], dot(updated - before, m))
                    self.assertLessEqual(info["dot"], 0.0)
                    if dot(adam - before, m) <= 0:
                        self.assertTrue(torch.equal(updated, adam))

    def test_no_tolerance_for_a_wrong_parameter_snapshot(self):
        with self.assertRaisesRegex(ValueError, "reproduce"):
            diagnose(self.before, self.adam, self.memory, self.before)

    def test_malformed_vectors_and_unreasonable_budgets(self):
        for bad in (
            self.adam.double(),
            self.adam[:1],
            self.adam.reshape(1, 2),
            self.adam * torch.nan,
            self.adam * torch.inf,
        ):
            with self.assertRaises(ValueError):
                guard(self.before, bad, self.memory)
        for bad in (-1, 3.0, True, 1000):
            with self.assertRaises(ValueError):
                guard(self.before, self.adam, self.memory, expansions=bad)


if __name__ == "__main__":
    unittest.main()
