"""Synthetic tests for label isolation, equal fusion, and evaluator compatibility."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import weighted_rrf as wf
from hybrid import fuse


class WeightedRRFTest(unittest.TestCase):
    def test_endpoints_and_equal_weight(self):
        sparse = wf.source_prefix({"a": 3, "b": 2, "c": 2, "d": 1}, 2, "q")
        dense = {"c": 0.7, "b": 0.2}
        self.assertEqual(list(wf.weighted(sparse, dense, 0).items()), [("a", 3), ("b", 2)])
        self.assertEqual(list(wf.weighted(sparse, dense, 1).items()), list(dense.items()))
        self.assertEqual(list(wf.weighted(sparse, dense, 0.5).items()),
                         list(fuse(sparse, dense, 60).items())[:2])
        self.assertEqual(list(wf.weighted(sparse, dense, 0.25)), ["b", "a"])
        self.assertEqual(list(wf.weighted(sparse, dense, 0.75)), ["b", "c"])
        self.assertAlmostEqual(wf.weighted(sparse, dense, 0.75)["c"], 1.5 / 61)
        with self.assertRaises(ValueError):
            wf.weighted(sparse, dense, 0.61)

    def test_balanced_order_invariant_folds_and_tie(self):
        ids = list(map(str, range(13)))
        folds = wf.make_folds(ids, 42)
        self.assertEqual(folds, wf.make_folds(ids[::-1], 42))
        self.assertEqual(sorted(list(folds.values()).count(i) for i in range(5)), [2, 2, 3, 3, 3])
        self.assertEqual(wf.select(dict.fromkeys(wf.GRID, 0.2)), 0.5)
        with self.assertRaises(ValueError):
            wf.make_folds(ids[:4], 42)

    def test_changing_heldout_labels_cannot_change_heldout_predictions(self):
        pairs = {str(i): ({"b": 1.0}, {"a": 1.0}) for i in range(10)}
        folds = wf.make_folds(pairs, 42)
        # Each fit set gets four sparse wins and four dense wins, then the held-out
        # labels swing the final full-source fit in opposite directions.
        train = [q for q in pairs if folds[q] != 0]
        rels = {q: {"a" if i < 4 else "b": 1} for i, q in enumerate(train)}
        held = [q for q in pairs if folds[q] == 0]
        first = wf.crossfit(pairs, {**rels, **{q: {"a": 1} for q in held}}, 42)
        second = wf.crossfit(pairs, {**rels, **{q: {"b": 1} for q in held}}, 42)
        self.assertNotEqual(first[2]["frozen_dense_weight"], second[2]["frozen_dense_weight"])
        self.assertEqual(first[2]["folds"][0]["dense_weight"], 0.5)
        for q in held:
            self.assertEqual(first[0][q], second[0][q])

    def test_fit_apply_and_evaluate(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            base = Path(td)
            source, target = base / "source", base / "target"
            qs = [str(i) for i in range(10)]
            bm, dense, labels = base / "bm.json", base / "dense.json", base / "source.tsv"
            bm.write_text(json.dumps({q: {"a": 4, "b": 2} for q in qs}))
            dense.write_text(json.dumps({q: {"b": 0.6, "a": 0.4} for q in qs}))
            labels.write_text("query-id\tcorpus-id\tscore\n" + "".join(f"{q}\ta\t1\n" for q in qs))
            wf.main(["fit", "--bm25", str(bm), "--dense", str(dense), "--qrels", str(labels),
                     "--top-k", "2", "--out-dir", str(source)])
            wf.ev.main(["--run", str(source / "oof.json"), "--qrels", str(labels), "--top-k", "2",
                        "--out-dir", str(base / "metrics")])
            cv = wf.ev.read_json(source / "cv.json")
            actual = wf.ev.read_json(base / "metrics/summary.json")["systems"]["initial"]
            self.assertEqual(cv["oof_ndcg@10"], actual["ndcg@10"])
            self.assertEqual(cv["frozen_dense_weight"], 0.25)
            bm.write_text('{"target":{"a":9,"b":1}}')
            dense.write_text('{"target":{"b":3,"c":1}}')
            labels.unlink()
            args = ["apply", "--bm25", str(bm), "--dense", str(dense),
                    "--weights", str(source / "weights.json"), "--out-dir", str(target)]
            with patch.object(wf.ev, "load_qrels", side_effect=AssertionError("target label access")):
                wf.main(args)
            self.assertEqual(list(wf.ev.read_json(target / "transfer.json")), ["target"])
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                wf.main(args + ["--qrels", str(labels)])
            dense.write_text('{"bad":{"a":3,"b":1}}')
            with self.assertRaisesRegex(ValueError, "query sets differ"):
                wf.load_inputs(bm, dense, 2)


if __name__ == "__main__":
    unittest.main()
