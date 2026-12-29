"""Counterfactuals, including a scorer that raises on a third pre-allocation read."""

from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldlab.freeze import advance, allocate, decisions, fit, pack_orders, predict_forum, unpack_orders
from fieldlab.policy import (
    CHEAP,
    READERS,
    allocate_six,
    allocate_tokens,
    by_doc,
    estimate,
    finish,
    mix,
    probe,
    regression,
    utility,
)
from fieldlab.matrix import EVIDENCE
from fieldlab.assemble import token_key


def synthetic(i):
    rng = random.Random(i)
    ids = [str(1000 + j) for j in range(20)]
    scores = {k: [rng.gauss(0, 1) for _ in ids[:10]] for k in EVIDENCE}
    tokens = {token_key(k): [rng.randint(10, 200) for _ in ids[:10]] for k in EVIDENCE}
    fields = [[10.0 - j if rng.random() < 0.8 else None, 0.9 - j / 40, None, None] for j in range(10)]
    return dict(
        orders={k: ids for k in ("pool", "joint", "old")}, scores=scores, tokens=tokens, fields=fields
    )


def controller(rows):
    cfg = dict(front=CHEAP[0], front_weight=0.5, reader=READERS[0], weight=0.75)
    probes = [advance(k, r, cfg) for k, r in rows.items()]
    y = [(0.5 if i % 3 == 0 else -0.1) for i in range(len(probes))]
    cfg.update(probe=regression(probes, y, True), blind=regression(probes, y, False))
    return cfg, probes


class PolicyTests(unittest.TestCase):
    def test_direct_rank_and_ties(self):
        ids = list(range(20))
        self.assertEqual(mix(ids, [1, 1, 1], 1), ids)
        self.assertEqual(mix(ids, [1, 3, 2], 1), [1, 2, 0] + ids[3:])
        self.assertEqual(mix(ids, [1, 3, 2], 0), ids)
        self.assertEqual(utility(ids, {0: 1}), 1)
        self.assertAlmostEqual(utility(ids, {2: 1}), 0.5)
        self.assertEqual(utility(ids, {10: 1}), 0)
        with self.assertRaises(ValueError):
            mix(ids, [1] * 11, 0.5)

    def test_read_barrier(self):
        ids = list(range(20))
        seen = []

        def guarded(i):
            if i in seen or len(seen) >= 2:
                raise AssertionError("Unauthorized or repeated lookup")
            seen.append(i)
            return i

        p = probe("one", ids, ids, [[1, 0.4]] * 10, [1] * 10, [9] * 10, guarded)
        self.assertEqual(seen, [0, 1])
        self.assertEqual(finish(p, 2, 1, guarded)[:3], [1, 0, 2])

        def expand(i):
            if i in seen or len(seen) >= 6:
                raise AssertionError("Bad expansion")
            seen.append(i)
            return i

        self.assertEqual(finish(p, 6, 1, expand)[:7], [5, 4, 3, 2, 1, 0, 6])
        self.assertEqual(seen, list(range(6)))

    def test_thousands_of_counterfactual_future_scores_leave_action_unchanged(self):
        rows = {f"q{i}": synthetic(i) for i in range(301)}
        cfg, probes = controller(rows)
        initial = allocate(rows, cfg)
        for p in probes:
            r = rows[p.key]
            for d in p.order[2:10]:
                i = r["orders"]["joint"].index(d)
                r["scores"][cfg["reader"]][i] = 1e7 * (i - 5)
        self.assertEqual(allocate(rows, cfg), initial)
        for name in ("probe6", "blind6"):
            self.assertEqual(sum(a["counts"][name] for a in initial.values()), 6 * len(rows))
        self.assertEqual(sum(a["counts"]["probe6"] == 6 for a in initial.values()), 1)

    def test_nested_cost_caps_and_negative_value(self):
        for n in (1, 2, 7, 10, 103):
            rows = {f"q{i}": synthetic(i) for i in range(n)}
            cfg, probes = controller(rows)
            benefit = estimate(probes, cfg["probe"])
            exact = allocate_six(probes, benefit)
            greedy = allocate_tokens(probes, benefit)
            self.assertEqual(sum(exact), 6 * n)
            self.assertLessEqual(
                sum(sum(p.lengths[:k]) for p, k in zip(probes, greedy)),
                sum(sum(p.lengths[:6]) for p in probes),
            )
            self.assertTrue(all(k == 2 for k in allocate_tokens(probes, [-1] * n)))

    def test_document_alignment_and_interning(self):
        ids = [str(k) for k in range(20)]
        self.assertEqual(by_doc(["2", "7"], ids, list(range(10))), [2, 7])
        rows = {"a": ids, "b": ids[::-1]}
        self.assertEqual(unpack_orders(list(rows), pack_orders(rows)), rows)

    def test_fit_rejects_foreign_questions(self):
        with self.assertRaises(ValueError):
            fit({"dev": synthetic(1)}, {"test": {"1000": 1}})

    def test_complete_synthetic_walkthrough(self):
        dev = {f"d{i}": synthetic(i) for i in range(648)}
        labels = {k: {str(1000 + (i % 12)): 1} for i, k in enumerate(dev)}
        model = fit(dev, labels)
        rows = {f"t{i}": synthetic(i + 5000) for i in range(7)}
        packed = predict_forum(rows, model)
        for q in rows:
            out = unpack_orders(packed["names"], packed["queries"][q])
            allow = packed["allocation"][q]
            self.assertEqual(out, decisions(rows[q], allow, model))
            self.assertEqual(out["probe6"], out[f"fixed{allow['counts']['probe6']}"])
            self.assertEqual(out["fixed6"][6:], out["fixed0"][6:])
            self.assertIn("mix-pool-title-masked-42", out)


if __name__ == "__main__":
    unittest.main()
