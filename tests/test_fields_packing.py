"""Exhaustive small-instance check, production-order ties and end-to-end synthetic crossover."""

from collections import Counter
from itertools import permutations
import random
from unittest import TestCase

import numpy as np

from fieldlab import packing as p
from fieldlab.decoder import batches
from fieldlab.io import GROUPS
from fieldlab.packing_report import analyze


def set_partitions(n):
    if not n:
        yield []
        return
    for rest in set_partitions(n - 1):
        yield rest + [[n - 1]]
        for i, part in enumerate(rest):
            yield rest[:i] + [part + [n - 1]] + rest[i + 1 :]


class Layout(TestCase):
    def test_against_arbitrary_partitions(self):
        rng = random.Random(21)
        for _ in range(20):
            lengths = [rng.randrange(4, 60) for _ in range(6)]
            prices = [rng.random() * 4, rng.random() * 75, rng.random() * 300]

            def cost(plan):
                shapes = [(len(b), max(lengths[i] for i in b)) for b in plan]
                if any(n > 4 or n * w > 108 for n, w in shapes):
                    return float("inf")
                return sum(p.estimate(prices, n, w) for n, w in shapes)

            answer = p.partition(lengths, prices, cap=108, limit=4)
            self.assertAlmostEqual(cost(answer), min(map(cost, set_partitions(len(lengths)))))
            self.assertEqual(sorted(sum(answer, [])), list(range(len(lengths))))

    def test_same_as_real_greedy_even_with_length_ties(self):
        rng = random.Random(10)
        for n in (0, 1, 37, 278):
            rows = [range(rng.choice([1, 49, 80, 100, 500, 2048, 4096])) for _ in range(n)]
            self.assertEqual(list(batches(rows, 12288)), p.partition(list(map(len, rows))))
        self.assertEqual(p.partition([5] * 130, [2, 1, 0])[-1][-1], 129)
        for lengths in [[0], [-1], [20000]]:
            with self.assertRaises(ValueError):
                p.partition(lengths, [1, 1, 1])

    def test_no_lost_doubled_or_misplaced_scores(self):
        rows = [[i] * n for i, n in enumerate((12, 1, 4, 1, 7, 33, 10))]
        output, _ = p.execute(rows, lambda xs: [x[0] for x in xs], [1, 20, 4])
        self.assertEqual(output, list(range(len(rows))))
        with self.assertRaises(ValueError):
            p.execute(rows, lambda xs: [], None)
        with self.assertRaises(ValueError):
            p.inspect([1, 2], [[1, 1]])
        with self.assertRaises(ValueError):
            p.execute(rows, lambda xs: [np.nan] * len(xs), None)

    def test_position_and_transition_balance(self):
        for i in range(12):
            rounds = p.sequence(i)
            transitions = [v for row in rounds for v in zip(row, row[1:])]
            self.assertEqual(Counter(transitions), Counter(permutations(p.ARMS, 2)))
            self.assertTrue(all(set(block) == set(p.ARMS) for block in zip(*rounds)))

    def test_prediction_cost(self):
        model = [3.0, 1.0, 2.0]
        table = [
            dict(pairs=n, width=w, ms=[p.estimate(model, n, w)] * 3)
            for n, w in [(1, 128), (10, 64), (3, 512), (8, 768)]
        ]
        np.testing.assert_allclose(p.fit(table), model, rtol=1e-10)

    def test_replay_and_counterfeit_billing(self):
        lengths = [12, 58, 150] * 48
        coeff = [2.0, 2.0, 1.0]
        table = [
            dict(pairs=n, width=w, ms=[p.estimate(coeff, n, w)] * 3)
            for n, w in [(1, 128), (10, 64), (3, 512), (8, 768)]
        ]
        ids = list(map(str, range(20)))
        outcome = dict(
            ids=ids, initial=ids, observed={d: 0 for d in ids[:6]}, bill=6, tokens=sum(lengths[:6])
        )

        def event(label):
            mode, scheme = label.split("/")
            passes = [144] if mode == "fixed6" else [48, 96]
            bill = dict(
                queries=24,
                reader_pairs=144,
                passes=passes,
                front_pairs=240,
                front_tokens=5467,
                reader_tokens=sum(lengths),
                total_ms=5 + int(scheme == "greedy"),
                read_and_plan_ms=3,
            )
            chunks = []
            for i, n in enumerate(passes):
                xs = lengths[:n]
                cfg = coeff if i == len(passes) - 1 and scheme == "cost" else None
                chunks.append(
                    dict(lengths=xs, inputs="same", **p.inspect(xs, p.partition(xs, cfg)))
                )
            return dict(method=label, bill=bill, stages=chunks, output=[outcome] * 24)

        keys = list(range(24))
        split = {g: dict(test=keys) for g in GROUPS}
        trials = {
            g: dict(keys=keys, rounds=[[event(arm) for arm in row] for row in p.sequence(i)])
            for i, g in enumerate(GROUPS)
        }
        record = dict(config=dict(coefficients=coeff, profile=table), experiments=trials)
        summary = analyze(record, split, reps=40)
        self.assertEqual(summary["decision_dp"]["interval"], [1, 1])
        trials[GROUPS[0]]["rounds"][1][2]["stages"][0]["inputs"] = "tampered"
        with self.assertRaisesRegex(ValueError, "drift"):
            analyze(record, split, reps=40)
