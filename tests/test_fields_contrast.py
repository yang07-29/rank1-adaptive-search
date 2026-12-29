"""Tests using no private data. In particular, a raw-gradient constraint can fail after Adam."""

from unittest import TestCase
import torch

from fieldlab import contrast_data as data
from fieldlab.contrast_math import dot, paired, project, step, vector
from fieldlab.contrast_train import backward, update


class Inputs(TestCase):
    def test_no_labels_in_canonicalized_problem(self):
        a = (["first", "second"], ["text one", "text two"])
        self.assertEqual(data.ordered(a), data.ordered((a[0], a[1][::-1])))
        self.assertEqual(data.ordered(a), data.ordered((a[0][::-1], a[1])))
        filtered, counts = data.clean([a, (["FOO", " ｆoo "], a[1]), (a[0], ["A  B", "a b"])])
        self.assertEqual(filtered, [a])
        self.assertEqual(counts, dict(kept=1, identical_queries=1, identical_documents=1))
        with self.assertRaisesRegex(ValueError, "revision"):
            data.checked(b"bad", "train")

    def test_memory_unique_even_at_short_step(self):
        first = data.schedule(947, 4096, 42)
        self.assertEqual(first, data.schedule(947, 4096, 42))
        self.assertNotEqual(first, data.schedule(947, 4096, 137))
        self.assertEqual(len(first), 120)
        self.assertEqual(len(first[59][0]), 3)
        self.assertEqual(len(set(j for _, mem in first for j in mem)), 960)
        for lo in (0, 60):
            self.assertEqual(
                sorted(j for batch, _ in first[lo : lo + 60] for j in batch), list(range(947))
            )

    def test_old_task_subset_cannot_depend_on_input_order(self):
        groups = {g: dict(test=list(map(str, range(140))), dev=["x"]) for g in data.GROUPS}
        before = data.guard(groups)
        for d in groups.values():
            d["test"].reverse()
        self.assertEqual(before, data.guard(groups))
        self.assertEqual(sum(map(len, before.values())), 1536)
        groups[data.GROUPS[0]]["dev"].append("1")
        with self.assertRaisesRegex(ValueError, "universe"):
            data.guard(groups)


class Objectives(TestCase):
    def test_symmetry_limits_and_weighting(self):
        z = torch.tensor([5.0, 0.0, 3.0, 0.0], dtype=torch.float64, requires_grad=True)
        hard = paired(z, "hard")
        mean = paired(z, "mean")
        self.assertGreater(hard.item(), mean.item())
        self.assertAlmostEqual(hard.item(), paired(z.flip(0), "hard").item())
        hard.backward()
        self.assertGreater(abs(z.grad[3]), abs(z.grad[0]))
        self.assertEqual(z.grad[0], -z.grad[1])
        self.assertEqual(z.grad[2], -z.grad[3])
        tie = torch.tensor([2.0, 1.0, -3.0, -2.0], dtype=torch.float64)
        self.assertAlmostEqual(paired(tie, "mean").item(), paired(tie, "hard").item())
        self.assertTrue(torch.autograd.gradcheck(lambda s: paired(s, "step"), (z,)))
        self.assertTrue(torch.isfinite(paired(z.detach() * 10000, "mix")).all())
        with self.assertRaises(ValueError):
            paired(z[:3], "mean")

    def test_opposite_signs_and_global_projection(self):
        g = torch.tensor([-2.0, 1.0])
        m = torch.tensor([1.0, 1.0])
        fixed = project(g, m, displacement=False)
        self.assertAlmostEqual(dot(fixed, m), 0)
        torch.testing.assert_close(fixed, torch.tensor([-1.5, 1.5]))
        self.assertIs(project(g, m, displacement=True), g)
        self.assertIs(project(g, 0 * m, displacement=False), g)
        with self.assertRaises(ValueError):
            project(g, m[:1], displacement=True)

    def test_adam_can_break_a_feasible_gradient(self):
        new, memory = torch.tensor([2.0, 1.0]), torch.tensor([1.0, -1.5])
        self.assertGreater(dot(new, memory), 0)
        results = {}
        for arm in ("hard", "grad", "step"):
            params = [
                torch.nn.Parameter(torch.tensor([0.0])),
                torch.nn.Parameter(torch.tensor([0.0])),
            ]
            opt = torch.optim.AdamW(params, lr=0.1, weight_decay=0.01)
            result = step(params, opt, new, memory, arm)
            moved = vector(params, gradients=False)
            self.assertAlmostEqual(dot(moved, memory), result["stored"])
            results[arm] = result
        self.assertEqual(results["hard"], results["grad"])
        self.assertGreater(results["grad"]["stored"], 0.049)
        self.assertLess(abs(results["step"]["stored"]), 2e-8)
        self.assertLess(results["step"]["stored_norm"], results["step"]["proposed_norm"])

    def test_decay_is_part_of_the_constraint(self):
        p = torch.nn.Parameter(torch.tensor([-2.0, 4.0]))
        opt = torch.optim.AdamW([p], lr=0.1, weight_decay=0.2)
        result = step([p], opt, torch.zeros(2), torch.tensor([1.0, 0.0]), "step")
        self.assertAlmostEqual(result["proposal"], 0.04, places=6)
        torch.testing.assert_close(p, torch.tensor([-2.0, 3.92]))

    def test_accumulation_and_replay_random_stream(self):
        class Output:
            def __init__(self, values):
                self.last_hidden_state = values

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.word = torch.nn.Embedding(9, 3)
                self.drop = torch.nn.Dropout(0.1)

            def model(self, input_ids, use_cache):
                return Output(self.drop(self.word(input_ids)))

        torch.manual_seed(82)
        base = Tiny()
        params = list(base.parameters())
        head = torch.randn(2, 3)
        target = [[[1], [1, 2], [3], [4]], [[3], [4], [5], [6]]] * 3
        old = [[[1], [5], [8]], [[2], [1], [4]]]
        base.eval()
        all_rows, stats = backward(base, head, params, target, 0, "mean")
        chunks = torch.stack([backward(base, head, params, [x], 0, "mean")[0] for x in target])
        torch.testing.assert_close(all_rows, chunks.mean(dim=0))
        self.assertEqual(stats["tokens"], 27)
        base.train()
        torch.manual_seed(71)
        backward(base, head, params, target, 0, "hard")
        expected = torch.rand(8)
        opt = torch.optim.AdamW(params, lr=0.01)
        torch.manual_seed(71)
        result = update(base, head, params, opt, target, old, 0, "step")
        torch.testing.assert_close(expected, torch.rand(8))
        self.assertEqual(result["replay"]["tokens"], 6)
        self.assertLessEqual(result["stored"], 1e-6)
