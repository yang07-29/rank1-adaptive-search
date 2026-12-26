"""No network or model files are needed. The tensor tests use CPU PyTorch."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hybrid

try:
    import torch
except ImportError:
    torch = None


class FusionTests(unittest.TestCase):
    def test_fusion_uses_one_based_ranks_and_deduplicates(self):
        scores = hybrid.fuse(["a", "b", "b", "c"], ["b", "a", "z"])
        self.assertEqual(list(scores), ["b", "a", "z", "c"])
        self.assertAlmostEqual(scores["a"], 1 / 61 + 1 / 62)
        self.assertAlmostEqual(scores["c"], 1 / 63)

    def test_unknown_document_raises(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ["queries.jsonl", "corpus.jsonl"]:
                (root / name).write_text('{"_id":"1","text":"hello"}', encoding="utf-8")
            (root / "run.json").write_text('{"1":{"2":4.5}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown corpus ID"):
                hybrid.read_inputs(root, root / "run.json", 1)


@unittest.skipIf(torch is None, "Requires PyTorch")
class RetrievalTests(unittest.TestCase):
    def test_length_bucketing_preserves_source_ids(self):
        def tokens(lines, **kw):
            return {"x": torch.tensor([[float(len(s)), 1.] for s in lines])}
        def model(x):
            return SimpleNamespace(last_hidden_state=x.unsqueeze(1))
        x = hybrid.encode(["long", "a", "mid", "ok"], tokens, model,
                          batch_size=2, device="cpu", max_length=8)
        torch.testing.assert_close(x[:, 0] / x[:, 1], torch.tensor([4., 1., 3., 2.]))

    def test_exact_search_equals_brute_force_even_with_ties(self):
        corpus = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [1., 0.], [0., -1.]])
        queries = torch.tensor([[1., 0.], [0., 1.], [0., -1.]])
        qids = ["q1", "q2", "q3"]
        docids = ["3", "2", "5", "10", "8"]
        expected = {}
        for qid, q in zip(qids, queries):
            pairs = sorted(zip((corpus @ q).tolist(), docids), reverse=True)
            expected[qid] = [(d, s) for s, d in pairs[:3]]
        for size in [1, 2, 3, 10]:
            found = hybrid.exact_search(qids, queries, docids, corpus, depth=3,
                                        block_size=size, query_block=2)
            self.assertEqual({q: list(s.items()) for q, s in found.items()}, expected)

    def test_offline_pipeline_selects_query_subset_and_cuts_each_source(self):
        batches = []

        def tokenize(batch, **kwargs):
            batches.append(batch)
            self.assertEqual(kwargs, dict(truncation=True, padding=True,
                                          max_length=512, return_tensors="pt"))
            lookup = {"A text": [0., 1.], "B text": [4., 3.], "C text": [3., 0.],
                      "D text": [-1., 0.], hybrid.PREFIX + "needle": [2., 0.]}
            return {"input_ids": torch.tensor([lookup[v] for v in batch])}

        class FakeModel(torch.nn.Module):
            def forward(self, input_ids):
                # A distractor token makes mean pooling differ from CLS.
                states = torch.stack([input_ids, -input_ids + 1], dim=1)
                return SimpleNamespace(last_hidden_state=states)

        fake = SimpleNamespace(__version__="mock", AutoTokenizer=Mock(), AutoModel=Mock())
        fake.AutoTokenizer.from_pretrained.return_value = tokenize
        fake.AutoModel.from_pretrained.return_value = FakeModel()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "data/scifact"
            runs = root / "data/runs"
            model = root / "models/bge-small-en-v1.5"
            out = root / "out"
            for p in [data, runs, model]:
                p.mkdir(parents=True)
            (data / "queries.jsonl").write_text(
                '{"_id":"skip","text":"unused"}\n{"_id":"1","text":"needle"}\n', encoding="utf-8")
            (data / "corpus.jsonl").write_text("\n".join(
                json.dumps({"_id": d, "title": d, "text": "text"}) for d in "ABCD"
            ), encoding="utf-8")
            # A tied boundary must keep B instead of C in the lexical top two.
            (runs / "SciFact_default_predictions.json").write_text(
                '{"1":{"A":4.0,"B":3.0,"C":3.0}}', encoding="utf-8")
            with patch.dict(sys.modules, {"transformers": fake}):
                hybrid.main(["--root", str(root), "--out-dir", str(out), "--top-k", "2",
                             "--batch-size", "3", "--block-size", "1", "--save-union"])
            self.assertEqual([len(batch) for batch in batches], [3, 1, 1])
            self.assertTrue(fake.AutoModel.from_pretrained.call_args.kwargs["local_files_only"])
            self.assertTrue(fake.AutoTokenizer.from_pretrained.call_args.kwargs["local_files_only"])
            dense = json.loads((out / "dense.json").read_text(encoding="utf-8"))
            self.assertEqual(list(dense), ["1"])
            self.assertEqual(list(dense["1"]), ["C", "B"])
            self.assertAlmostEqual(dense["1"]["B"], 0.8)
            rrf = json.loads((out / "rrf.json").read_text(encoding="utf-8"))
            self.assertEqual(list(rrf["1"]), ["B", "C"])
            self.assertAlmostEqual(rrf["1"]["B"], 2 / 62)
            union = json.loads((out / "rrf_union.json").read_text(encoding="utf-8"))
            self.assertEqual(list(union["1"]), ["B", "C", "A"])
            config = json.loads((out / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["distinct_union_pairs"], 3)
            self.assertEqual(config["output_sha256"]["dense.json"], hybrid.digest(out / "dense.json"))


if __name__ == "__main__":
    unittest.main()
