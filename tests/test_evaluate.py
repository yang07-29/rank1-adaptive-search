"""Run with python -m unittest discover -s tests from the repository root."""

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate  # noqa: E402


class MetricsTest(unittest.TestCase):
    def test_fusion_uses_both_ranks_and_keeps_prior_on_exact_ties(self):
        self.assertEqual(evaluate.blend_order(["x", "y"], ["y", "x"]), ["x", "y"])
        self.assertEqual(evaluate.blend_order(["a", "b", "c"], ["b", "c", "a"]), ["b", "a", "c"])
        for bad in (["b", "b"], ["a"], ["a", "x"]):
            with self.assertRaises(ValueError):
                evaluate.blend_order(["a", "b"], bad)

    def test_graded_gain_and_unretrieved_documents(self):
        result = evaluate.metrics(["a", "b"], {"a": 1, "b": 3, "c": 2, "d": 0})
        self.assertAlmostEqual(result["ndcg@10"], (1 + 3 * 0.630929754) / (3 + 2 * 0.630929754 + 0.5))
        self.assertAlmostEqual(result["candidate_recall"], 2 / 3)
        self.assertLess(result["oracle_ndcg@10"], 1)
        self.assertLess(result["ndcg@10"], result["oracle_ndcg@10"])

    def test_rank_eleven_is_outside_cutoff(self):
        result = evaluate.metrics([str(i) for i in range(11)], {"10": 1})
        self.assertEqual(result["first_rank"], 11)
        self.assertEqual(result["candidate_hit"], 1)
        for k in ("ndcg@10", "mrr@10", "recall@10"):
            self.assertEqual(result[k], 0)

    def test_no_hit_is_zero(self):
        row = evaluate.metrics(["a"], {"b": 1})
        self.assertIsNone(row["first_rank"])
        self.assertEqual(row["oracle_ndcg@10"], 0.0)
        with self.assertRaises(ValueError):
            evaluate.metrics(["a"], {"b": 0})

    def test_paired_bootstrap_is_reproducible(self):
        diffs = [0.1, 0.0, -0.1, 0.0]
        a = evaluate.paired_bootstrap(diffs, 500, 42)
        self.assertEqual(a, evaluate.paired_bootstrap(diffs, 500, 42))
        self.assertEqual(a["delta_ndcg@10"], 0.0)
        self.assertEqual([a["wins"], a["ties"], a["losses"]], [1, 2, 1])
        self.assertLess(a["ci95"][0], 0)
        self.assertGreater(a["ci95"][1], 0)
        self.assertEqual(evaluate.paired_bootstrap([0.4] * 4, 100, 0)["ci95"], [0.4, 0.4])


class CliTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.run = self.base / "run.json"
        self.run.write_text('{"z":{"a":0,"b":1},"a":{"1":2,"2":1}}', encoding="utf-8")
        self.qrels = self.base / "test.tsv"
        self.qrels.write_text("query-id\tcorpus-id\tscore\na\t1\t1\nz\ta\t1\n", encoding="utf-8")
        self.policy = self.base / "policy.json"
        self.policy.write_text('{"z":2,"a":0}', encoding="utf-8")
        self.scores = self.base / "scores.jsonl"
        self.pairs = [
            {"qid": "z", "docid": "a", "score": 1.0, "tokens": 3, "seconds": 0.1},
            {"qid": "z", "docid": "b", "score": 0.0, "tokens": 4, "seconds": 0.2},
            {"qid": "a", "docid": "1", "score": 0.5, "tokens": 5, "seconds": 0.4},
            {"qid": "a", "docid": "2", "score": 0.5, "tokens": 6, "seconds": 0.5},
        ]
        self.save_scores(self.pairs)

    def save_scores(self, pairs):
        self.scores.write_text("".join(json.dumps(r) + "\n" for r in pairs), encoding="utf-8")

    def invoke(self, *extra):
        opts = ["--run", self.run, "--qrels", self.qrels, "--top-k", "2",
                "--out-dir", self.base, "--bootstrap", "200", *extra]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            evaluate.main([str(v) for v in opts])
        report = json.loads((self.base / "summary.json").read_text(encoding="utf-8"))
        with (self.base / "per_query.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        return report, rows

    def test_full_cache_with_multiple_depths_and_skipped_query(self):
        result, rows = self.invoke("--scores", self.scores, "--policy", self.policy,
                                   "--depths", "1,2", "--reference", "rerank@2")
        systems = result["systems"]
        self.assertEqual(result["mode"], "rerank")
        self.assertEqual(len(rows), 8)
        self.assertEqual(systems["initial"]["scored_pairs"], 0)
        self.assertEqual(systems["rerank@1"]["candidate_hit_queries"], 1)
        self.assertEqual(systems["rerank@2"]["tokens"], 18)
        self.assertEqual(systems["policy"]["tokens"], 7)
        self.assertAlmostEqual(systems["policy"]["seconds"], 0.3)
        self.assertEqual(systems["policy"]["scored_pairs"], 2)
        self.assertEqual(systems["policy"]["ndcg@10"], 1.0)
        self.assertEqual(result["comparisons"]["policy"]["wins"], 1)
        # Final TREC ties prioritize text ID "2", putting relevant "1" second.
        row = next(r for r in rows if r["system"] == "rerank@2" and r["qid"] == "a")
        self.assertEqual(row["first_rank"], "2")

    def test_rank_fusion_preserves_candidates_and_cost_at_each_depth(self):
        result, rows = self.invoke("--scores", self.scores, "--depths", "1,2", "--blend-initial")
        self.assertEqual(result["fusion"]["constant"], 60)
        for k in (1, 2):
            plain = result["systems"][f"rerank@{k}"]
            fused = result["systems"][f"blend@{k}"]
            for metric in ("candidate_recall", "scored_pairs", "seconds", "tokens", "oracle_ndcg@10"):
                self.assertEqual(plain[metric], fused[metric])
        # The two queries move in opposite directions and cancel out in the mean.
        rank = {(r["system"], r["qid"]): r["first_rank"] for r in rows}
        for qid in ("z", "a"):
            self.assertEqual(rank["blend@2", qid], rank["initial", qid])
            self.assertNotEqual(rank["blend@2", qid], rank["rerank@2", qid])

    def test_fusion_needs_model_scores_and_fixed_depth(self):
        for args in ([], ["--scores", self.scores, "--policy", self.policy]):
            with self.assertRaises(SystemExit):
                self.invoke("--blend-initial", *args)

    def test_additional_margins_share_cost_and_require_full_candidate_identity(self):
        path = self.base / "margins.json"
        values = {"a": {"1": 2, "2": 0}, "z": {"a": 2, "b": 0}}
        path.write_text(json.dumps(values), encoding="utf8")
        args = ["--scores", self.scores, "--rank-scores", path, "--blend-initial"]
        result, _ = self.invoke(*args)
        self.assertEqual(result["systems"]["learned@2"]["ndcg@10"], 1)
        self.assertEqual(result["systems"]["learned@2"]["tokens"], 18)
        for flags in (["--limit", 1], ["--depths", "1,2"], ["--policy", self.policy]):
            with self.assertRaises(SystemExit):
                self.invoke(*args, *flags)
        for bad in ({"a": values["a"]}, {**values, "z": {"a": 1, "c": 0}},
                    {**values, "z": {"a": 0, "b": float("inf")}}):
            path.write_text(json.dumps(bad), encoding="utf8")
            with self.assertRaises(SystemExit):
                self.invoke(*args)

    def test_run_insertion_order_and_no_scores(self):
        report, rows = self.invoke("--limit", 1, "--depths", "1,2")
        self.assertEqual(report["mode"], "candidate_only")
        self.assertEqual({row["qid"] for row in rows}, {"z"})
        self.assertEqual(report["systems"]["candidate@2"]["scored_pairs"], 0)
        self.assertEqual(report["systems"]["candidate@2"]["planned_pairs"], 2)
        self.assertEqual(report["systems"]["candidate@1"]["candidate_recall"], 0)

    def test_sparse_policy_does_not_require_skipped_pairs(self):
        self.save_scores(self.pairs[:2])
        report, _ = self.invoke("--scores", self.scores, "--policy", self.policy)
        self.assertEqual(report["systems"]["policy"]["reranked_queries"], 1)
        with self.assertRaises(SystemExit):
            self.invoke("--scores", self.scores, "--policy", self.policy, "--depths", "2")

    def test_reject_missing_duplicate_and_nonfinite_scores(self):
        broken = [self.pairs[:-1], self.pairs + self.pairs[:1],
                  self.pairs[:3] + [dict(self.pairs[3], score=float("nan"))]]
        for pairs in broken:
            self.save_scores(pairs)
            with self.assertRaises(SystemExit):
                self.invoke("--scores", self.scores)
            self.assertFalse((self.base / "summary.json").exists())

    def test_unknown_telemetry_not_reported_as_free(self):
        del self.pairs[0]["tokens"]
        del self.pairs[0]["seconds"]
        self.save_scores(self.pairs)
        report, _ = self.invoke("--scores", self.scores)
        for k in ("tokens", "seconds"):
            self.assertIsNone(report["systems"]["rerank@2"][k])

    def test_reject_bad_depth_and_incomplete_policy(self):
        for option in (("--limit", 0), ("--limit", 3), ("--depths", "3"), ("--top-k", 3)):
            with self.assertRaises(SystemExit):
                self.invoke(*option)
        for value in ('{"z":2}', '{"z":true,"a":1}', '{"z":1,"z":2,"a":1}'):
            self.policy.write_text(value, encoding="utf-8")
            with self.assertRaises(SystemExit):
                self.invoke("--policy", self.policy)


if __name__ == "__main__":
    unittest.main()
