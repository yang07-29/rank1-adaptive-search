"""Compare every feasible forced action with exhaustive constrained enumeration."""

from itertools import product
import random
from unittest import TestCase

from fieldlab.decision import exact
from fieldlab.exchange import DEPTHS, UNIT, actions, explain, summarize
from fieldlab.exchange_build import analyze
from fieldlab.exchange_math import forced


def brute(table, reference):
    """Separate tuple objective, no packed integer, recurrence, or production tie rules."""
    n = len(table)
    answers = {}
    for path in product(range(5), repeat=n):
        if sum(path) != 2 * n:
            continue
        key = (
            sum(round(table[i][a] * UNIT) for i, a in enumerate(path)),
            -sum((a - 2) ** 2 for a in path),
            -sum(a != b for a, b in zip(path, reference, strict=True)),
        )
        for i, a in enumerate(path):
            if (i, a) not in answers or answers[i, a] < key:
                answers[i, a] = key
    return answers


def sample(values):
    return {
        str(i): dict(counts={"decision_dp": d}, values={"decision": table})
        for i, (d, table) in enumerate(zip(exact(values), values, strict=True))
    }


class ForcedActionTest(TestCase):
    def test_all_interventions_with_ties_and_negative_gains(self):
        rng = random.Random(42)
        for n in range(1, 7):
            for scale in (0.0, 0.5e-6, 1e-6, 0.01, 0.00437):
                rows = [[0.0] + [scale * rng.randrange(-5, 6) for _ in range(4)] for _ in range(n)]
                ref = [DEPTHS.index(a) for a in exact(rows)]
                expected = brute(rows, ref)
                records = list(forced(rows, ref))
                self.assertEqual(len(records), 5 * n)
                self.assertEqual(len({(i, a) for i, a, _ in records}), 5 * n)
                for i, a, edits in records:
                    with self.subTest(n=n, scale=scale, i=i, action=a):
                        if (i, a) not in expected:
                            self.assertIsNone(edits)
                            continue
                        path = [dict(edits).get(j, b) for j, b in enumerate(ref)]
                        self.assertEqual(path[i], a)
                        self.assertEqual(sum(path), 2 * n)
                        obj = (
                            sum(round(rows[j][b] * UNIT) for j, b in enumerate(path)),
                            -sum((b - 2) ** 2 for b in path),
                            -len(edits),
                        )
                        self.assertEqual(obj, expected[i, a])
                        self.assertEqual(
                            [j for j, _ in edits], [j for j in range(n) if ref[j] != path[j]]
                        )

    def test_long_skips_and_global_compensation(self):
        # Preserve the summed predictions first. Moving two neighbours one step
        # each is preferable to moving one two steps under the second objective.
        rows = [[0.0] * 5 for _ in range(200)]
        ref = [2] * len(rows)
        plans = {(i, a): edits for i, a, edits in forced(rows, ref)}
        self.assertEqual(len(plans[0, 4]), 3)
        self.assertEqual(len(plans[199, 0]), 3)
        self.assertEqual(plans[173, 2], [])
        sample_rows = sample(rows)
        data, counts = analyze(sample_rows)
        self.assertEqual(counts["primary_tie"], 200)
        self.assertEqual(counts["production_tie"], 0)
        self.assertEqual(counts["changed_histogram"], {"2": 400, "3": 400})
        check = explain(*actions(sample_rows), 0, 4, data[0][4])
        self.assertEqual(check["predicted_delta"], 0)
        self.assertEqual(check["penalty_delta"], 6)

    def test_look_beyond_nearest_available_donor(self):
        # Forcing 4 -> 6 also moves a second query up while a third gives four.
        rows = [
            [0, 0.15, 0.12, -0.5, -0.5],
            [0, 0.01, -0.2, -0.3, -0.5],
            [0, 0.13, -0.2, 0.15, -0.5],
            [0, -0.1, -0.5, -0.5, 0.6],
        ]
        plans = sample(rows)
        t, counts = analyze(plans)
        self.assertEqual(counts["alternatives"], 16)
        self.assertEqual(exact(rows), [4, 2, 8, 10])
        self.assertEqual(t[0][2], [[0, 2], [1, 1], [2, 1]])
        view = actions(plans)
        book = [[explain(*view, i, a, v) for a, v in enumerate(line)] for i, line in enumerate(t)]
        self.assertEqual(summarize(book), counts)
        self.assertEqual(book[0][2]["predicted_delta"], -40000)
        for item in book:
            for r in item:
                self.assertEqual(r["focal_delta"] + r["others_delta"], r["predicted_delta"])
                self.assertLessEqual(r["predicted_delta"], 0)
                self.assertEqual(sum(v["after"] - v["before"] for v in r["changed"]), 0)

    def test_reject_extra_work_and_malformed_proofs(self):
        rows = sample([[0.0] * 5 for _ in range(3)])
        view = actions(rows)
        for fake in (None, [], [[0, 4]], [[0, 4], [0, 0]], [[1, 0], [0, 4]], [[0, 2]], [[0, True]]):
            with self.subTest(fake=fake), self.assertRaises(ValueError):
                explain(*view, 0, 4, fake)
        with self.assertRaisesRegex(ValueError, "reference"):
            list(forced([[0.0] * 5] * 2, [2, 1]))
        with self.assertRaisesRegex(ValueError, "not optimal"):
            list(forced([[0.0] * 5] * 2, [0, 4]))

    def test_singleton_is_not_a_transfer_opportunity(self):
        plans = sample([[0, 0.1, 0.3, 0.5, 1.0]])
        traces, counts = analyze(plans)
        self.assertEqual(traces, [[None, None, [], None, None]])
        self.assertIsNone(counts["median_gap"])
        self.assertEqual(counts["alternatives"], 0)

    def test_tertiary_overflow_is_rejected_before_creating_dp_tables(self):
        with self.assertRaisesRegex(ValueError, "Trace may overflow"):
            list(forced([[1.0e5] * 5] * 400, [2] * 400))

    def test_published_prediction_only_unix_exchange(self):
        from fieldlab.exchange import Exchanges

        book = Exchanges()
        claims = book.audit()
        self.assertEqual(sum(x["queries"] for x in claims.values()), 12497)
        self.assertEqual(sum(x["alternatives"] for x in claims.values()), 49988)
        self.assertEqual(sum(x["locally_better"] for x in claims.values()), 1002)
        self.assertEqual(sum(x["primary_tie"] for x in claims.values()), 0)
        counter = [
            sum(x["changed_histogram"].get(str(k), 0) for x in claims.values()) for k in range(2, 6)
        ]
        self.assertEqual(counter, [20823, 23226, 5249, 690])
        row = book.options("unix", "101392")[2]
        self.assertEqual(
            (row["focal_delta"], row["others_delta"], row["predicted_delta"]), (323, -2419, -2096)
        )
        self.assertEqual(
            [(r["qid"], r["before"], r["after"]) for r in row["changed"]],
            [("101392", 2, 6), ("28615", 10, 8), ("56836", 10, 8)],
        )
        self.assertEqual(
            [r["after"] for r in book.options("webmasters", "10012")[2]["changed"]], [6, 4, 4]
        )
