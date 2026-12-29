"""Test the citation transfer using invented candidate IDs and tiny score arrays only."""

from itertools import permutations
from math import fsum
from unittest import TestCase
import numpy as np

from fieldlab.scholar import filter_questions, format_prompt, predictions, ranking, tokenize, REPO
from fieldlab.scholar_report import assignment, decompose, matrix_row
from live_search import bundle, gate
from pairwise_rank import NAMES
from partial_rank import combine


class FakeTokenizer:
    def encode(self, text, **_):
        return list(text)

    def __call__(self, texts, **_):
        self.input_ids = [self.encode(t) for t in texts]
        return self


class Transfer(TestCase):
    def test_all_history_before_filtering(self):
        q = {"4": " xx  YY", "0": "Ａ b", "1": "xx yy", "3": "", "2": "unique"}
        kept, skipped = filter_questions(q, [("later", ["a    B"])])
        self.assertEqual(kept, {"1": "xx yy", "2": "unique"})
        self.assertEqual(skipped, {"0": "later", "3": "empty", "4": "within_scidocs"})
        self.assertEqual(
            (kept, skipped), filter_questions(dict(reversed(q.items())), [("later", ["a b"])])
        )

    def test_keep_prompt(self):
        tok = FakeTokenizer()
        cap = len(format_prompt("AAA", "123"))
        rows, n = tokenize(tok, [("AAA", "123456789")], cap)
        self.assertEqual(n, 1)
        self.assertEqual("".join(rows[0]), format_prompt("AAA", "123"))
        self.assertTrue("".join(rows[0]).endswith("123\n"))
        with self.assertRaises(ValueError):
            tokenize(tok, [("A" * 20, "long")], cap)

    def test_block_ranking_matches_direct_sort(self):
        rng = np.random.default_rng(401)
        ids = [f"paper-{v}" for v in rng.permutation(20)]
        for tie in [False, True]:
            x = rng.normal(size=(20, 9))
            y = rng.normal(size=(2, 20))
            if tie:
                x[3] = x[8]
                y[:, 3] = y[:, 8]
            coeff = rng.normal(size=(57, 3))
            w = dict(zip(NAMES, [0.5, 0.2, 0.3, 1.2, 0.1], strict=True))
            ranks = assignment(ids, x, y, coeff, w)
            for j, row in enumerate(coeff):
                params = {**w, **dict(zip(NAMES[:3], row, strict=True))}
                self.assertEqual([ids[k] for k in ranks[j]], combine(ids, x, params, y))

    def test_analytic_reassignment(self):
        m = np.array([[0.1, 0.3, 0.5], [0.2, 0.3, 0.0], [1.0, 0.0, 0.8]])
        out = decompose(m, [0.5, 0.3, 0.3])
        exact = [fsum(m[i, k] for i, k in enumerate(p)) / 3 for p in permutations(range(3))]
        self.assertAlmostEqual(out["uniform"], fsum(exact) / len(exact))
        self.assertAlmostEqual(out["assignment"] + out["weight_set"], out["total"])
        with self.assertRaises(ValueError):
            decompose(m[:2], [0, 1])

    def test_same_calls_and_published_model(self):
        w, previous, nets = bundle(REPO / "reports")
        dense = {str(i + 3): 1 - i / 110 for i in range(100)}
        bm = {str(i): 1 - i / 130 for i in range(100)}
        row, orders = ranking(bm, dense, previous, [1.0] * 10)
        result = predictions(row, list(range(-5, 5)), w, nets, gate(REPO / "reports"))
        self.assertEqual(set(orders["rrf"]), set(result["rankings"]["static"]))
        self.assertEqual(set(orders["rrf"]), set(result["rankings"]["context"]))
        actual = result["weights"]["context"]
        record = dict(called=orders["admission"][:10], margins=list(range(-5, 5)))
        ids, ranks = matrix_row(row, record, np.asarray([actual]), w, nets)
        self.assertEqual([ids[i] for i in ranks[0]], result["rankings"]["context"])
        with self.assertRaises(ValueError):
            predictions(row, [0] * 9, w, nets, gate(REPO / "reports"))
