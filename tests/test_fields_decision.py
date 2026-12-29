import itertools
import unittest
import numpy as np

from fieldlab.decision import (
    COST,
    HEADS,
    COUNTS,
    constrained,
    append_reference,
    gain_gradient,
    objective,
    integral,
    exact,
    greedy,
    learn,
    allocate,
)
from fieldlab.decision_run import plan
from fieldlab.freeze import advance
from fieldlab.policy import CHEAP, READERS
from test_fields_policy import synthetic


def value(table, counts):
    return sum(table[i, COUNTS.index(n)] for i, n in enumerate(counts))


class OptimizerTests(unittest.TestCase):
    def test_price_is_implicit(self):
        rng = np.random.default_rng(970)
        v, y = rng.normal(0, 0.06, (2, 8, 5))
        p, price = constrained(v)
        self.assertAlmostEqual((p @ COST).sum(), 16.0)
        p2, price2 = constrained(v + COST * 0.2 + 1.35)
        self.assertAlmostEqual(price2 - price, 0.2)
        np.testing.assert_allclose(p, p2, atol=1.0e-11)
        _, g, _ = gain_gradient(v, y)
        np.testing.assert_allclose(g.sum(1), 0.0, atol=1.0e-11)
        self.assertAlmostEqual((g * COST).sum(), 0.0, places=10)
        eps = 1.0e-6
        for a, b in itertools.product(range(len(y)), range(5)):
            diff = np.zeros_like(v)
            diff[a, b] = eps
            grad = ((constrained(v + diff)[0] - constrained(v - diff)[0]) * y).sum() / (2 * eps)
            self.assertAlmostEqual(grad, g[a, b], places=7)

    def test_parameter_gradient_across_forums(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(13, 4))
        y = append_reference(rng.normal(size=(13, 4)))
        w = rng.normal(0, 0.04, (4, 4))
        args = (x, y, [np.arange(7), np.arange(7, 13)], w * 0.9)
        _, d = objective(w.ravel(), *args)
        for i in range(w.size):
            diff = np.zeros(w.size)
            diff[i] = 1.0e-6
            g = (objective(w.ravel() + diff, *args)[0] - objective(w.ravel() - diff, *args)[0]) / 2.0e-6
            self.assertAlmostEqual(d[i], g, places=6)

    def test_exhaustive_integer_and_hindsight(self):
        rng = np.random.default_rng(74)
        for n in range(1, 7):
            feasible = [c for c in itertools.product(COUNTS, repeat=n) if sum(c) == 6 * n]
            for rep in range(7):
                x = rng.normal(0, 0.2, (n, 5))
                if rep == 0:
                    x = x.round(1)
                z = integral(x)
                counts = exact(x)
                self.assertEqual(sum(counts), n * 6)
                self.assertEqual(value(z, counts), max(value(z, c) for c in feasible))
                self.assertGreaterEqual(value(z, counts), value(z, greedy(x)))
                self.assertAlmostEqual(
                    value(x, exact(x, quantized=False)), max(value(x, c) for c in feasible)
                )
            self.assertEqual(exact(np.zeros((n, 5))), [6] * n)

    def test_taking_a_negative_increment_unlocks_large_gain(self):
        values = np.array([[0.0, -0.03, 0.5, 0.49, 0.48], [0.0, 0.01, 0.02, 0.03, 0.04]])
        self.assertEqual(greedy(values), [2, 10])
        self.assertEqual(exact(values), [6, 6])
        with self.assertRaises(ValueError):
            exact([[1.0, 2.0, 3.0]])
        with self.assertRaises(ValueError):
            exact([[0.0, np.nan, 2.0, 1.0, 0.0]])

    def test_retraining_and_unread_replacement(self):
        data = {str(i): synthetic(i) for i in range(71)}
        cfg = dict(front=CHEAP[0], reader=READERS[1], weight=0.75, front_weight=0.5)
        probes = [advance(q, row, cfg) for q, row in data.items()]
        rng = np.random.default_rng(42)
        models = learn(
            probes,
            append_reference(rng.normal(0, 0.1, (len(data), 4))),
            [i % 3 for i in range(len(data))],
        )
        self.assertLessEqual(models["loss_after"], models["loss_before"])
        picked, cost = plan(data, cfg, models)
        self.assertEqual(cost["unread_replaced"], 568)
        self.assertEqual(allocate(probes[::-1], models), picked)
        for arm in HEADS:
            self.assertEqual(sum(row["counts"][arm] for row in picked.values()), 6 * len(data))

    def test_reader_is_physically_limited(self):
        from fieldlab.decision_live import invoke
        from fieldlab.policy import FEATURES, OBSERVED

        cfg = {"weight": 1}
        keys = list(FEATURES + OBSERVED)
        w = np.zeros((18, 4))
        w[1, 3] = 0.5
        model = dict(
            columns=keys,
            depths=list(COUNTS),
            scale=[1.0] * 17,
            mean=[0.0] * 17,
            ridge_heads=w.tolist(),
            decision_heads=w.tolist(),
        )
        items = [
            dict(
                key=str(i),
                order=list(range(20)),
                front=list(range(20)),
                cheap=[0.0] * 10,
                fields=[[1.0, 0.9 if not j else 0.9 - i * 0.05] for j in range(10)],
                ids={j: [i, j] for j in range(10)},
            )
            for i in range(9)
        ]
        seen = []

        def forward(rows):
            seen.append([tuple(r) for r in rows])
            return [float(j) for i, j in rows]

        output, bill, _ = invoke(items, forward, cfg, model)
        self.assertEqual(bill, [18, 36])
        self.assertTrue(all(j < 2 for i, j in seen[0]))
        self.assertTrue(all(j >= 2 for i, j in seen[1]))
        self.assertEqual(len(set(seen[0] + seen[1])), 54)
        for row in output:
            n = row["bill"]
            self.assertEqual(row["ids"], list(reversed(range(n))) + list(range(n, 20)))
            self.assertEqual(row["tokens"], 2 * n)

    def test_evaluator_recovers_known_ceiling(self):
        from fieldlab.decision_report import forum, NAMES
        from fieldlab.freeze import pack_orders

        keys = ["q1", "q2"]
        model = {
            q: dict(counts={h: 6 for h in HEADS}, values={a: [0.0] * 5 for a in ("decision", "ridge")})
            for q in keys
        }
        order = [str(i) for i in range(20)]
        seq = {"fixed" + str(k): list(reversed(order[:k])) + order[k:] for k in COUNTS}
        pred = dict(
            names=list(seq),
            queries={q: pack_orders(seq) for q in keys},
            allocation={q: dict(tokens=[1] * 10, counts={"probe6": 6}) for q in keys},
        )
        metrics, cost, _, which = forum(pred, model, {"q1": {"1": 1}, "q2": {"9": 1}})
        self.assertEqual(metrics[:, NAMES.index("hindsight"), 0].mean(), 1.0)
        self.assertEqual(which["hindsight"].tolist(), [0, 4])
        self.assertEqual(cost["decision_dp"]["reader_pairs"], 12)
