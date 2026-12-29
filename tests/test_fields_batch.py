import itertools
import math
import random
from types import SimpleNamespace
import unittest

from fieldlab.batch_lab import DEPTHS, FrozenBatch, PhysicalBatch, small_dp
from fieldlab.cases import metadata


class BudgetTests(unittest.TestCase):
    def test_counterfactual_matches_complete_integer_search(self):
        rng = random.Random(4)
        for n in range(2, 6):
            for k in (4, 6, 8):
                values = {str(i): [rng.randrange(-3, 8) / 100 for _ in DEPTHS] for i in range(n)}
                plan = small_dp(values, k)
                self.assertEqual(plan, small_dp(dict(reversed(list(values.items()))), k))
                self.assertEqual(sum(plan.values()), k * n)

                def utility(assignment):
                    return (
                        sum(
                            round(values[str(i)][DEPTHS.index(c)] * 1e6)
                            for i, c in enumerate(assignment)
                        ),
                        -sum((d - 6) ** 2 for d in assignment),
                    )

                best = max(utility(a) for a in itertools.product(DEPTHS, repeat=n) if sum(a) == k * n)
                self.assertEqual(utility(plan.values()), best)

    def test_prediction_requires_no_labels_or_full_reader_scores(self):
        archive = SimpleNamespace(
            flags={"unix/1": [], "unix/2": []},
            questions={},
            extra={
                "unix": {
                    "1": {"values": {"decision": [0, 0, 0, 0, 1]}},
                    "2": {"values": {"decision": [0, -1, -1, -1, -1]}},
                }
            },
        )
        first = FrozenBatch(archive, ["unix/1", "unix/2"], 6)
        self.assertEqual(first.counts, {"unix/1": 10, "unix/2": 2})
        self.assertFalse(first.revealed)
        self.assertFalse(first.cards)
        for lines in (["unix/1"], ["unix/1", "unix/1"], ["unix/2", "unix/3"]):
            with self.assertRaises(ValueError):
                FrozenBatch(archive, lines, 6)
        with self.assertRaises(ValueError):
            small_dp({"a": [0] * 5, "b": [math.nan] * 5}, 6)

    def test_python_matches_production_including_ties(self):
        from fieldlab.decision import exact

        rng = random.Random(7)
        for n in range(2, 7):
            for _ in range(30):
                values = {str(i): [rng.choice([0, 0, 1, -1, 2.5e-6]) for _ in DEPTHS] for i in range(n)}
                self.assertEqual(exact(list(values.values())), list(small_dp(values).values()))

    def test_physical_pause_then_expand(self):
        from fieldlab.policy import FEATURES, OBSERVED

        docs = list(map(str, range(20)))
        calls = []

        class Fake:
            data = SimpleNamespace(
                forum="unix", titles={d: d for d in docs}, full={d: d + "!" for d in docs}
            )
            cfg = {"weight": 1.0, "front": None}

            def retrieve(self, texts, exclude=None):
                return [docs[:] for _ in texts]

            def front(self, texts, candidates):
                return [
                    dict(
                        key=str(i),
                        order=ids,
                        front=ids[:],
                        cheap=[0.0] * 10,
                        fields=[[1.0, 0.9 if j == 0 else 0.9 - 0.1 * i] for j in range(10)],
                    )
                    for i, ids in enumerate(candidates)
                ], {"pairs": 0, "tokens": 0}

            def tokenize(self, texts, items):
                for i, x in enumerate(items):
                    x["ids"] = {d: [i, int(d)] for d in x["order"][:10]}
                return 0

            def reader(self, rows):
                calls.append([tuple(r) for r in rows])
                return [float(r[1]) for r in rows]

        w = [[0.0] * 4 for _ in range(18)]
        w[1][-1] = 1.0
        model = dict(
            columns=list(FEATURES + OBSERVED),
            depths=list(DEPTHS),
            mean=[0.0] * 17,
            scale=[1.0] * 17,
            ridge_heads=w,
            decision_heads=w,
        )
        trial = PhysicalBatch(Fake(), ["one", "two", "three", "four"], model=model)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], list(itertools.product(range(4), range(2))))
        self.assertFalse(trial.cards or trial.revealed)
        self.assertEqual(sum(trial.counts.values()), 24)
        trial.reveal()
        self.assertEqual(list(map(len, calls)), [8, 16])
        self.assertEqual(len(set(calls[0] + calls[1])), 24)
        self.assertEqual(trial.summary["tokens"], 48)
        for k, card in trial.cards.items():
            n = trial.counts[k]
            self.assertEqual(card["orders"]["session"][0], str(n - 1))
            for i in range(10):
                self.assertEqual(metadata(card, "session", str(i))["read"], i < n)
                if i >= n:
                    self.assertIsNone(card["details"][str(i)]["margin"])
        with self.assertRaises(ValueError):
            trial.reveal()
        self.assertEqual(len(calls), 2)

        from fieldlab.decision_live import serve

        api = serve(Fake(), ["one", "two", "three", "four"], model, 3)
        self.assertEqual(api["cost"]["passes"], [8, 16])
        self.assertEqual(sum(r["reader_calls"] for r in api["results"]), 24)
        self.assertEqual(
            [r["hits"][0]["id"] for r in api["results"]],
            [c["orders"]["session"][0] for c in trial.cards.values()],
        )
