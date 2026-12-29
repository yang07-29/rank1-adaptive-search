import unittest
from unittest.mock import patch

import torch

from fieldlab.contrast_math import dot, step, vector
from fieldlab.guard_train import guarded_step


class TrainingWriteback(unittest.TestCase):
    def test_parameter_storage_and_momentum_are_decoupled(self):
        def init():
            p = [torch.nn.Parameter(torch.ones(n)) for n in (1, 1)]
            opt = torch.optim.AdamW(p, lr=torch.finfo(torch.float32).eps, weight_decay=0)
            return p, opt

        new = torch.tensor([-1.0, 0.0])
        memory = torch.tensor([1.0, 4.0])
        a, plain = init()
        b, probe = init()
        reference = step(a, plain, new, memory, "step")
        actual = guarded_step(b, probe, new, memory)
        final = actual.pop("guard")
        self.assertEqual(reference, actual)
        self.assertGreater(reference["stored"], 0)
        self.assertEqual(final["mode"], "search")
        self.assertEqual(dot(vector(b, gradients=False) - 1, memory), final["dot"])
        self.assertLessEqual(final["dot"], 0)
        self.assertFalse(torch.equal(a[1], b[1]))
        self.assertEqual(plain.state_dict(), probe.state_dict())
        before = vector(b, gradients=False)
        next_step = guarded_step(b, probe, new, memory)
        self.assertEqual(
            dot(vector(b, gradients=False) - before, memory), next_step["guard"]["dot"]
        )
        self.assertEqual(probe.state[b[0]]["step"].item(), 2)
        self.assertFalse(probe._optimizer_step_post_hooks)

    def test_no_budget_spent_if_original_is_feasible(self):
        for lr in (0.0, 0.2):
            p = [torch.nn.Parameter(torch.ones(4))]
            opt = torch.optim.AdamW(p, lr=lr)
            with patch("fieldlab.guard_train.guard", side_effect=AssertionError):
                row = guarded_step(p, opt, torch.ones(4), torch.ones(4))
            g = row["guard"]
            self.assertEqual([g[k] for k in ("extra", "changed", "distance")], [0, 0, 0])
            self.assertEqual(row["stored_norm"], g["norm"])
            self.assertEqual(g["moved"], bool(lr))
            self.assertEqual(g["mode"], "adam")

    def test_bad_repair_never_reaches_next_training_step(self):
        p = [torch.nn.Parameter(torch.ones(2))]
        opt = torch.optim.AdamW(p, lr=torch.finfo(torch.float32).eps, weight_decay=0)
        broken = (torch.full((2,), 2.0), dict(mode="search", dot=0))
        with patch("fieldlab.guard_train.guard", return_value=broken):
            with self.assertRaisesRegex(ValueError, "readback"):
                guarded_step(p, opt, torch.tensor([-1.0, 0.0]), torch.tensor([1.0, 4.0]))
        self.assertFalse(opt._optimizer_step_post_hooks)


if __name__ == "__main__":
    unittest.main()
