"""Validate the masked Qwen rerun independently with the Python standard library."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train_ext"))
import replay_ten as ten


class ReplayTenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calls, _, cls.fingerprints = ten.plan(ROOT/"reports")

    def test_disjoint_coverage_and_admission(self):
        plan = ten.read_json(ROOT/"reports/17-partial/plan.json")
        pairs = []
        for i in range(6):
            part = ten.partition(self.calls, i, 6)
            self.assertEqual(len(part), 108)
            for q, docs in part.items():
                self.assertEqual(docs, plan[q]["head"][:10])
                pairs.extend((q, d) for d in docs)
        self.assertEqual(len(pairs), 6480)
        self.assertEqual(len(set(pairs)), len(pairs))
        for invalid in (-1, 6):
            with self.assertRaises(ValueError):
                ten.partition(self.calls, invalid, 6)

    def test_batching_and_invalid_observations(self):
        lengths = {("a", "x"): 8, ("a", "y"): 9, ("b", "m"): 2}
        self.assertEqual(ten.batches(lengths, 2), [[("b", "m"), ("a", "x")], [("a", "y")]])
        q = "6800"
        docs = self.calls[q]
        row = dict.fromkeys(docs, 0.0)
        ten.check_scores({q: docs}, {q: row})
        for bad in (dict(row, other=.3), dict(list(row.items())[1:]), dict(reversed(row.items())),
                    {**row, docs[0]: float("nan")}, {**row, docs[1]: 1.5}):
            with self.assertRaises(ValueError):
                ten.check_scores({q: docs}, {q: bad})

    def test_merge_checks_integrity_before_publishing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for i in range(2):
                folder = out/"parts"/str(i)
                folder.mkdir(parents=True)
                tasks = ten.partition(self.calls, i, 2)
                scores = {q: dict.fromkeys(ds, .25) for q, ds in tasks.items()}
                ten.atomic_json(folder/"scores.json", scores)
                ten.atomic_json(folder/"meta.json", dict(
                    **self.fingerprints, scores_sha256=ten.digest(folder/"scores.json"),
                    shard=i, parts=2, queries=len(tasks), pairs=10*len(tasks), dtype="float32",
                    device="cpu", task_sha256="example", answer_ids=[0, 1], batch=2,
                    threads=32, torch="test", transformers="test", batches=5*len(tasks),
                    useful_tokens=10000, padded_slots=10010, seconds=1.))
            ten.merge(out, 2)
            scores_path = out/"scores.json"
            ten.check_scores(self.calls, ten.read_json(scores_path))
            ref = ten.digest(scores_path)
            path = out/"parts/0/scores.json"
            path.write_bytes(path.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError, "Shard mismatch"):
                ten.merge(out, 2)
            self.assertEqual(ref, ten.digest(scores_path))


    @unittest.skipUnless((ROOT/"reports/21-ten-forward/meta.json").exists(), "Run the independent forward pass first")
    def test_export_uses_exactly_the_frozen_requests(self):
        folder = ROOT/"reports/21-ten-forward"
        scores = ten.read_json(folder/"scores.json")
        meta = ten.read_json(folder/"meta.json")
        ten.check_scores(self.calls, scores)
        self.assertEqual(ten.digest(folder/"scores.json"), meta["scores_sha256"])
        self.assertEqual({k: meta[k] for k in self.fingerprints}, self.fingerprints)
        self.assertEqual((648, 6480, 3240), (meta["queries"], meta["pairs"], meta["batches"]))
        self.assertEqual((1, 0, 0), (meta["logits_to_keep"], meta["truncated_pairs"], meta["warmup_pairs"]))
        self.assertEqual([s["shard"] for s in meta["shards"]], list(range(6)))
        for name in ("queries", "pairs", "batches", "useful_tokens", "padded_slots", "seconds"):
            self.assertEqual(meta[name], sum(s[name] for s in meta["shards"]))
        for shard in meta["shards"]:
            self.assertTrue(shard["padded_slots"] >= shard["useful_tokens"] > 0)
            self.assertEqual((shard["batch"], shard["parts"], shard["device"], shard["dtype"]),
                             (2, 6, "cpu", "torch.float32"))
            self.assertEqual([895, 830], shard["answer_ids"])
            self.assertGreater(shard["seconds"], 0)
            tasks = ten.partition(self.calls, shard["shard"], 6)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"scores.json"
                ten.atomic_json(path, {q: scores[q] for q in tasks})
                data = path.read_bytes().replace(b"\r\n", b"\n")
                path.write_bytes(data)
                self.assertEqual(ten.digest(path), shard["scores_sha256"])


if __name__ == "__main__":
    unittest.main()
