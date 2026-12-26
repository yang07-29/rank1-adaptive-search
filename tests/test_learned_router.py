"""Ridge model, fold isolation, target isolation and cached-score tests."""

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate as ev  # noqa: E402
import learned_router as lr  # noqa: E402


def sample(n, prefix="s"):
    return {f"{prefix}{i}": {"a": 4.0, "b": 4 - (i + 1) / (n + 1), "c": 1.0, "d": .5}
            for i in range(n)}


class RegressionTest(unittest.TestCase):
    def test_features_scale_invariance_and_constant_columns(self):
        first = sample(10)
        scaled = {q: {d: score * 41.0 for d, score in docs.items()} for q, docs in first.items()}
        _, x = lr.extract(first, 2, 4)
        _, y = lr.extract(scaled, 2, 4)
        np.testing.assert_allclose(x, y)
        _, empty = lr.extract({"q": {"a": 0.0, "b": 0.0, "c": 0.0}}, 2, 3)
        np.testing.assert_array_equal(empty, 0.0)
        model = lr.fit(x, np.ones(len(x)), 0.2)
        self.assertTrue(model["constant_target"])
        np.testing.assert_allclose(lr.predict(y, model), 1.0)
        with self.assertRaises(ValueError):
            lr.fit(x, np.ones(len(x)), 0.0)

    def test_learns_signal_and_serializes(self):
        _, x = lr.extract(sample(12), 2, 4)
        y = np.array([0, 1] * 6, dtype=float)
        y.sort()
        model = json.loads(json.dumps(lr.fit(x, y, 0.2)))
        predicted = lr.predict(x, model)
        self.assertGreater(predicted[-1], predicted[0])
        self.assertAlmostEqual(float(predicted.mean()), 0.5)
        model["features"].reverse()
        with self.assertRaises(ValueError):
            lr.predict(x, model)

    def test_holdout_labels_never_affect_own_predictions_or_quota(self):
        run = sample(23)
        qids = list(run)
        _, x = lr.extract(run, 2, 4)
        y = (np.arange(len(qids)) % 3).astype(float)
        kwargs = dict(folds=5, seed=42, fraction=Fraction(1, 5), l2=0.2)
        pred, chosen, _, prob, fold, _ = lr.out_of_fold(qids, x, y, **kwargs)
        self.assertEqual(int(chosen.sum()), 4)
        self.assertAlmostEqual(float(prob.sum()), 4.0)
        for f in range(5):
            held = fold == f
            changed = y.copy()
            changed[held] += 100
            pred2, chosen2, *_ = lr.out_of_fold(qids, x, changed, **kwargs)
            np.testing.assert_array_equal(pred[held], pred2[held])
            np.testing.assert_array_equal(chosen[held], chosen2[held])


class RouterCliTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.out = self.base / "out"
        self.source = self.base / "source.json"
        self.target = self.base / "target.json"
        self.qrels = self.base / "test.tsv"
        self.scores = self.base / "scores.jsonl"
        self.run = sample(10)
        evrun = sample(13, "t")
        lr.write_json(self.source, self.run)
        lr.write_json(self.target, evrun)
        labels = [f"s{i}\t{'a' if i < 5 else 'd'}\t1\n" for i in range(10)]
        self.qrels.write_text("query-id\tcorpus-id\tscore\n" + "".join(labels), encoding="utf-8")
        self.pairs = [json.dumps({"qid": q, "docid": d, "score": float(d == "d")})
                      for q, docs in self.run.items() for d in docs]
        self.scores.write_text("\n".join(self.pairs), encoding="utf-8")

    def invoke(self, *extra):
        argv = ["--source-run", self.source, "--target-run", self.target,
                "--source-qrels", self.qrels, "--out-dir", self.out, "--low-k", 2,
                "--high-k", 4, "--bootstrap", 100, *extra]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            lr.main(list(map(str, argv)))
        return ev.read_json(self.out / "summary.json")

    def test_source_model_unaffected_by_target(self):
        result = self.invoke()
        self.assertEqual(result["objective"], "candidate_recall")
        self.assertEqual(result["target"]["planned_pairs"], 30)
        self.assertFalse(result["target"]["labels_used"])
        self.assertEqual(result["source"]["positive"], 5)
        self.assertEqual(result["source"]["model_scored_pairs"], 0)
        model = ev.read_json(self.out / "model.json")
        policy = ev.read_json(self.out / "policy.json")
        self.assertEqual({q for q, k in policy.items() if k == 4}, {"t11", "t12"})
        with (self.out / "target_predictions.csv").open(encoding="utf-8") as f:
            self.assertNotIn("actual_gain", next(csv.DictReader(f)))
        lr.write_json(self.target, {"new": {"e": 1e8, "b": 1, "f": 0.1, "d": 0}})
        result2 = self.invoke()
        self.assertEqual(ev.read_json(self.out / "model.json"), model)
        self.assertEqual(result2["source_oof"], result["source_oof"])

    def test_real_scores_use_signed_gain_and_oof_replays(self):
        result = self.invoke("--scores", self.scores)
        self.assertEqual(result["objective"], "ndcg@10")
        self.assertEqual(result["source"]["model_scored_pairs"], 40)
        self.assertEqual(result["source"]["negative"], 5)
        self.assertEqual(result["source"]["positive"], 5)
        with redirect_stdout(io.StringIO()):
            ev.main(["--run", str(self.source), "--qrels", str(self.qrels),
                     "--policy", str(self.out / "oof_policy.json"), "--scores", str(self.scores),
                     "--top-k", "4", "--bootstrap", "100", "--out-dir", str(self.base)])
        replay = ev.read_json(self.base / "summary.json")
        self.assertAlmostEqual(result["source_oof"]["means"]["learned"],
                               replay["systems"]["policy"]["ndcg@10"])

    def test_bad_source_and_incomplete_cache_fail_closed(self):
        self.scores.write_text("\n".join(self.pairs[:-1]), encoding="utf-8")
        for opts in (("--target-run", self.source), ("--scores", self.scores),
                     ("--l2", "0"), ("--source-limit", "20"), ("--target-qrels", self.qrels)):
            with self.assertRaises(SystemExit):
                self.invoke(*opts)
        self.assertFalse((self.out / "policy.json").exists())
        report = self.invoke("--source-limit", "4", "--folds", "0", "--scores", self.scores)
        self.assertTrue(report["source"]["constant_target"])
        self.assertNotIn("source_oof", report)


if __name__ == "__main__":
    unittest.main()
