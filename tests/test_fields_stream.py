"""Compare the controller to independent small oracles and adversarial physical callbacks."""

import csv
import io
import itertools
import random
import unittest
from fractions import Fraction
from functools import lru_cache

import numpy as np
from fieldlab.stream import (
    CAPACITY,
    CAUSAL,
    METHODS,
    SEEDS,
    SCALE,
    WINDOW,
    Ledger,
    Tariff,
    admissible,
    balances,
    foresight,
    schedule,
    train,
    units,
)
from fieldlab.stream_live import ReaderWindow
from fieldlab.stream_report import PAIRS, intervals, one_forum
from fieldlab.stream_run import plan
from fieldlab.policy import FEATURES, OBSERVED

REF = [
    [0.0, 0.01, 0.01, 0.01, 0.06],
    [0.0, -0.04, 0.01, 0.12, 0.10],
    [0.0, 0.04, 0.05, 0.05, 0.05],
]


def ideal(values, bounded):
    best = -float("inf")
    for actions in itertools.product(range(5), repeat=len(values)):
        used = 0
        for i, j in enumerate(actions, 1):
            used += 2 + 2 * j
            if bounded and not 0 <= 6 * i - used <= 8:
                break
        else:
            if used == 6 * len(values):
                best = max(best, sum(x[j] for x, j in zip(values, actions)))
    return best


class StreamingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tariff = train(REF)

    def test_exact_empirical_bellman_values(self):
        rows = list(map(units, REF))

        @lru_cache(None)
        def independent(remaining, bank):
            if remaining == 0:
                return Fraction(0) if bank == 0 else None
            total = Fraction(0)
            for table in rows:
                choices = []
                for action in range(5):
                    after = bank + 2 - action
                    if not 0 <= after <= 4:
                        continue
                    more = independent(remaining - 1, after)
                    if more is not None:
                        choices.append(table[action] + more)
                if not choices:
                    return None
                total += max(choices)
            return total / len(rows)

        for h in range(6):
            for b in range(CAPACITY + 1):
                found = independent(h, b)
                if b >= len(self.tariff.table[h]):
                    self.assertIsNone(found)
                else:
                    self.assertEqual(
                        found, Fraction(self.tariff.table[h][b], len(rows) ** h)
                    )
        self.assertEqual(Tariff.load(self.tariff.serialize()), self.tariff)
        self.assertTrue(
            self.tariff.demand_at <= 2 * len(rows) < self.tariff.demand_before
        )

    def test_alternative_suffixes_cannot_change_the_past(self):
        for arm in CAUSAL:
            a, b = (Ledger(self.tariff, 12, arm) for _ in range(2))
            first = [REF[0], REF[2], REF[0]]
            changed = first + [[0.0, -100.0, -80.0, -50.0, 100.0]] * 9
            ref = first + [[0.0, 100.0, 20.0, 50.0, -100.0]] * 9
            results = [a.commit(v) for v in ref]
            replaced = [b.commit(v) for v in changed]
            self.assertEqual(results[:3], replaced[:3])
            self.assertEqual(sum(results), 72)
            self.assertEqual(sum(replaced), 72)
            with self.assertRaises(ValueError):
                a.commit(first[0])
            self.assertEqual(schedule(ref, self.tariff)[arm], results)
            self.assertEqual(schedule(changed, self.tariff)[arm], replaced)

    def test_compute_optima_by_enumeration(self):
        rng = random.Random(137)
        for n in range(1, 6):
            for _ in range(12):
                data = [[0, *[rng.randint(-4, 5) for j in range(4)]] for i in range(n)]
                for bounded in (True, False):
                    cp = foresight(data, bounded)
                    balances(cp, bounded)
                    self.assertEqual(
                        ideal(data, bounded),
                        sum(v[k // 2 - 1] for v, k in zip(data, cp)),
                    )

    def test_balance_governs_the_last_action(self):
        self.assertEqual(admissible(1, 0), ((2, 0),))
        self.assertEqual(admissible(1, 2), ((4, 0),))
        self.assertEqual(admissible(2, 4), ((4, 2),))
        with self.assertRaises(ValueError):
            admissible(1, 3)
        with self.assertRaises(ValueError):
            balances([10, 2])
        with self.assertRaises(ValueError):
            balances([2, 2, 2, 10, 10, 10])
        with self.assertRaises(ValueError):
            balances([2, 6])
        self.assertEqual(balances([2, 2, 10, 10]), [4, 8, 4, 0])
        for n in range(1, 33):
            a = schedule([REF[i % 3] for i in range(n)], self.tariff)
            for mode in METHODS:
                self.assertEqual(sum(a[mode]), 6 * n)
                if mode in CAUSAL:
                    self.assertLessEqual(a[mode][0], 6)
        bad = Ledger(self.tariff, 2)
        for row in ([0], [1, 2, 3, 4, 5], [0, 1, 2, 3, float("nan")]):
            with self.assertRaises(ValueError):
                bad.commit(row)
        self.assertEqual(bad.pairs, 0)
        self.assertEqual(units([0, 1e-6, 0.0, 0.1, -1]), (0, 1, 0, 100000, -SCALE))
        with self.assertRaises(ValueError):
            train([])
        with self.assertRaises(ValueError):
            Ledger(self.tariff, WINDOW + 1)

    def test_exact_zero_and_lookahead_gap(self):
        data = [[0] * 5] * 7
        self.assertEqual(
            set(map(tuple, schedule(data, train(data)).values())), {(6,) * 7}
        )
        rows = [[0, 0, 0, 0, 10], [0, 0, 0, 0, 0]]
        self.assertEqual(foresight(rows, False), [10, 2])
        self.assertEqual(foresight(rows, True), [6, 6])

    def test_tail_and_paired_inference(self):
        n = 35
        entries = {str(i): REF[i % 3] for i in range(n)}
        trace = {str(seed): plan(entries, self.tariff, "toy", seed) for seed in SEEDS}
        keys = list(entries)
        ids = [str(i) for i in range(20)]
        pred = dict(
            names=["fixed" + str(k) for k in (2, 4, 6, 8, 10)],
            queries={q: dict(ids=ids, ranks=[list(range(20))] * 5) for q in keys},
            allocation={q: dict(tokens=[12] * 10) for q in keys},
        )
        labels = {q: {str(i % 4): 1} for i, q in enumerate(keys)}
        plans = {q: dict(values=dict(decision=row)) for q, row in entries.items()}
        arr, truth, costs, deltas = one_forum(
            "toy", trace, plans, pred, labels, csv.writer(io.StringIO())
        )
        self.assertEqual(arr.shape, (35, len(METHODS), 8))
        self.assertEqual(costs["bellman"]["tokens"], 6 * 35 * 12)
        self.assertEqual(costs["bellman"]["interior"], 33)
        self.assertTrue(
            all(v == 0 for result in deltas.values() for v in result.values())
        )
        blocks = {str(k): {name: np.full(n, 0.1) for name in PAIRS} for k in range(12)}
        out = intervals(blocks, {g: truth for g in blocks}, reps=11)
        self.assertTrue(out["primary"]["passes_rule"])
        np.testing.assert_allclose(out["primary"]["interval"], [0.1, 0.1])
        trace["42"]["counts"]["bellman"][:2] = [10, 2]
        with self.assertRaises(ValueError):
            one_forum("toy", trace, plans, pred, labels, csv.writer(io.StringIO()))

    def make(self, reader, n=3, mode="bellman"):
        w = np.zeros((18, 4))
        w[1, 3] = 0.3
        model = dict(
            columns=list(FEATURES + OBSERVED),
            depths=[2, 4, 6, 8, 10],
            mean=[0.0] * 17,
            scale=[1.0] * 17,
            ridge_heads=w.tolist(),
            decision_heads=w.tolist(),
        )
        return ReaderWindow(self.tariff, n, model, {"weight": 1.0}, reader, mode)

    @staticmethod
    def example(i):
        return dict(
            key=str(i),
            order=list(range(20)),
            front=list(range(20)),
            cheap=[0.0] * 10,
            fields=[[1.0, 0.9 if j == 0 else 0.9 - 0.05 * i] for j in range(10)],
            ids={j: [i, j] for j in range(10)},
        )

    def test_charge_every_physical_pair_once(self):
        for arm in CAUSAL:
            log = []

            def reader(x):
                log.append(x)
                return [float(t[1]) for t in x]

            s = self.make(reader, mode=arm)
            for i in range(3):
                out = s.one(self.example(i))
                self.assertEqual(out["read"], list(range(out["reader_pairs"])))
                self.assertEqual(out["passes"][0], 6 if arm == "fixed6" else 2)
                self.assertEqual(out["balance"] + out["cumulative"], 6 * (i + 1))
                self.assertEqual(out["reader_tokens"], 2 * out["reader_pairs"])
                with self.assertRaises(ValueError):
                    s.one(self.example(i))
            self.assertEqual(s.attempted, 18)
            self.assertEqual(len({tuple(k) for batch in log for k in batch}), 18)
            with self.assertRaises(ValueError):
                s.one(self.example(10))

    def test_failed_expansion_cannot_be_retried(self):
        calls = []

        def reader(x):
            calls.append(len(x))
            if len(calls) == 2:
                raise RuntimeError("device failed")
            return [0.0] * len(x)

        s = self.make(reader, 1)
        with self.assertRaises(RuntimeError):
            s.one(self.example(1))
        self.assertTrue(s.aborted)
        with self.assertRaises(ValueError):
            s.one(self.example(2))
        self.assertEqual(calls, [2, 4])
        self.assertEqual(s.attempted, 6)

    def test_failed_probe_and_reentrant_request(self):
        def reader(x):
            with self.assertRaisesRegex(ValueError, "busy"):
                session.one(self.example(2))
            return [np.nan] * len(x)

        session = self.make(reader)
        with self.assertRaisesRegex(ValueError, "Bad reader"):
            session.one(self.example(0))
        with self.assertRaises(ValueError):
            session.one(self.example(1))
        self.assertEqual(session.attempted, 2)
        self.assertEqual(session.ledger.pairs, 0)
        self.assertTrue(session.aborted)
