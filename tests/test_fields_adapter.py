import unittest
from itertools import permutations
from math import factorial, fsum
from random import Random

from fieldlab.adapter_math import attribution, differences, rank, focus, summarize
from fieldlab.adapter_tree import CHECKS, tree, switches


class Groups(unittest.TestCase):
    def test_prefix_reuse_versus_256_independent_paths(self):
        results = {}

        def advance(x, level, state):
            return x * 11 + 3 * state - level

        sizes = tree(1, advance, results.__setitem__)
        self.assertEqual(sizes, [4, 16, 64, 256])
        self.assertEqual(len(results), 256)
        for k in range(256):
            expect = 1
            for level in range(4):
                expect = advance(expect, level, (k >> (2 * level)) & 3)
            self.assertEqual(results[k], expect)
        subset = {}
        self.assertEqual(tree(1, advance, subset.__setitem__, CHECKS), [4, 6, 6, 6])
        self.assertEqual(subset, {k: results[k] for k in CHECKS})
        for invalid in ([], [1, 1], [-1], [256], [0, True]):
            with self.assertRaises(ValueError):
                tree(1, advance, results.__setitem__, invalid)

    def test_flags_restored_on_exception(self):
        import torch

        class Branch:
            def __init__(self, off):
                self.disable_adapters = off
                self.lora_A = torch.nn.Linear(1, 1, bias=False)
                self.lora_B = torch.nn.Linear(1, 1, bias=False)
                self.lora_A.requires_grad_(False)

            def enable_adapters(self, enabled):
                self.disable_adapters = not enabled
                self.lora_A.requires_grad_(enabled)
                self.lora_B.requires_grad_(enabled)

        groups = [[Branch(i % 2 == 0)] for i in range(8)]
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            with switches(groups) as toggle:
                toggle(0, 1)
                self.assertFalse(groups[0][0].disable_adapters)
                self.assertTrue(groups[1][0].disable_adapters)
                raise RuntimeError("stopped")
        for i, (b,) in enumerate(groups):
            self.assertEqual(b.disable_adapters, i % 2 == 0)
            self.assertFalse(b.lora_A.weight.requires_grad)
            self.assertTrue(b.lora_B.weight.requires_grad)

    def test_average_over_all_orders_not_all_subsets(self):
        rng = Random(166)
        n = 6
        game = [rng.uniform(-3, 2) for _ in range(2**n)]
        brute = [[] for _ in range(n)]
        for order in permutations(range(n)):
            k = 0
            for j in order:
                key = k | (1 << j)
                brute[j].append(game[key] - game[k])
                k = key
        for j, row in enumerate(attribution(game)):
            self.assertAlmostEqual(row["mean"], fsum(brute[j]) / factorial(n))
            self.assertAlmostEqual(min(brute[j]), row["low"])
            self.assertAlmostEqual(max(brute[j]), row["high"])

    def test_synergy_cancelled_effects_and_dummy(self):
        # A and B contribute -2 alone, +6 jointly. Remaining groups do nothing.
        v = [5 + [0, -2, -2, 6][k & 3] for k in range(256)]
        result = attribution(v)
        self.assertEqual([r["mean"] for r in result], [3, 3] + [0] * 6)
        self.assertEqual(result[0]["last"], 8)
        self.assertEqual(result[0]["positive"], 64)
        self.assertEqual(differences(v)[:5], [5, -2, -2, 10, 0])
        for bad in ([], [1], [1, 2, 3], [0, float("nan")]):
            with self.assertRaises(ValueError):
                attribution(bad)

    def test_ahead_is_not_the_same_as_first(self):
        ref = dict(
            ids=list(map(str, range(10))),
            base=[3, 0] + [-1] * 8,
            lora=[1, 3] + [-1] * 8,
        )
        table = [ref["base"]] + [[0, 1, 2] + [0] * 7] * 254 + [ref["lora"]]
        case = summarize(ref, table)
        self.assertEqual(
            (case["ahead"], case["top_a"], case["other_top"]), (255, 1, 254)
        )
        self.assertEqual(focus(ref), (1, 0))
        self.assertEqual(rank([0.0] * 10), list(range(10)))
        ref["lora"] = ref["base"][:]
        self.assertEqual(focus(ref), (1, 0))
        with self.assertRaisesRegex(ValueError, "endpoints"):
            summarize(ref, table)

    def test_incomplete_interventions_and_crossed_input(self):
        from fieldlab.adapter_report import check

        ids = list(map(str, range(10)))
        base = list(range(10))
        scores = [base] * 256
        record = dict(
            ids=ids,
            forward_ids=ids[::-1],
            sha256="ok",
            tokens=[9] * 10,
            base=base,
            lora=base,
        )
        row = dict(
            inputs="ok",
            segments=[4, 16, 64, 256],
            padded_positions=90,
            traversal_ms=30,
            setup_and_reference_ms=5,
            peak_bytes=800,
            scores=scores,
            checks={str(k): base for k in CHECKS},
        )
        self.assertFalse(check(record, row)["flip"])
        for arg in (
            {"inputs": "other"},
            {"segments": [4, 16, 64, 255]},
            {"traversal_ms": float("inf")},
            {"padded_positions": 80},
            {"checks": {}},
            {"scores": scores[:4] + [[0.1] * 9] + scores[5:]},
            {"checks": dict(row["checks"], **{"85": base[::-1]})},
        ):
            with self.assertRaises(ValueError):
                check(record, dict(row, **arg))
        with self.assertRaisesRegex(ValueError, "Repeated candidate"):
            check(dict(record, ids=[ids[0]] * 10), row)

    def test_all_published_margins_if_available(self):
        from fieldlab.adapter_report import FILE, load
        from fieldlab.io import read

        if not (FILE.parent / "attribution.json").exists():
            self.skipTest("Optional 12-question archive absent")
        result, raw = load()
        public = read(FILE.with_name("session.json"))
        self.assertEqual(result["pairs_in_table"], 30720)
        self.assertEqual(result["independent_full_pairs"], 720)
        self.assertEqual(result["decoder_layer_calls"], 28560)
        self.assertEqual(result["without_reuse"], 86016)
        for q, case, row in zip(
            public["queries"], result["cases"], raw["rows"], strict=True
        ):
            a, b = [q["ids"].index(case[k]) for k in ("a", "b")]
            self.assertEqual((a, b), focus(q))
            v = [vec[a] - vec[b] for vec in row["scores"]]
            total = fsum(t["mean"] for t in case["factors"])
            self.assertAlmostEqual(total, v[-1] - v[0])
            self.assertEqual(case["ahead"], sum(x > 0 for x in v))
            self.assertEqual(
                case["top_a"], sum(x.index(max(x)) == a for x in row["scores"])
            )


if __name__ == "__main__":
    unittest.main()
