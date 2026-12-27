"""Offline checks for the live English index, including alignment with the partial ranker."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import live_index as live
from partial_rank import inputs


class LiveIndexTest(unittest.TestCase):
    def test_bm25_hand_calculation_and_round_trip(self):
        self.assertEqual(live.tokenize("What's a 401(k)? Tax-free!"), ["what's", "a", "401", "k", "tax", "free"])
        ids = ["a", "10", "9", "x"]
        index = live.BM25.build(["Cash cash TAX", "tax", "TAX", "..."])
        # Three matching documents. Document a has three terms, mean length = 5/4.
        expected = math.log1p(1.5 / 3.5) * 2.2 / (1 + 1.2 * (.25 + .75 * 3 / 1.25))
        scores = index.search(ids, "TAX tax")
        self.assertAlmostEqual(scores["a"], expected)
        self.assertEqual(list(scores), ["9", "10", "a"])
        self.assertEqual(index.search(ids, "tax"), scores)
        self.assertEqual(index.search(ids, "unmatched"), {})
        cash = math.log1p(3.5 / 1.5) * 2.2 * 2 / (2 + 1.2 * (.25 + .75 * 3 / 1.25))
        self.assertAlmostEqual(index.search(ids, "cash tax")["a"], expected + cash)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "small.npz"
            index.save(path)
            self.assertEqual(live.BM25.load(path).search(ids, "tax"), scores)

    def test_short_sparse_run_and_source_cutoff(self):
        dense = {str(i): (100 - i) / 100 for i in range(1, 101)}
        dense["outside"] = -.1
        positions, evidence = live.candidates({"outside": 2.5, "1": 1.0}, dense)
        self.assertEqual(list(positions)[:2], ["1", "outside"])
        self.assertEqual(positions["outside"], [1, 0])
        self.assertEqual(evidence["outside"], [2.5, None])
        self.assertEqual(positions["1"], [2, 1])
        self.assertEqual(positions["2"], [0, 2])
        self.assertEqual(evidence["2"], [None, .98])
        self.assertEqual(inputs(positions, evidence).shape, (20, 9))
        pos, ev = live.candidates({}, dense)
        self.assertEqual(list(pos), [str(i) for i in range(1, 21)])
        self.assertTrue(all(v[0] is None for v in ev.values()))
        self.assertTrue(np.isfinite(inputs(pos, ev)).all())
        with self.assertRaises(ValueError):
            live.candidates({}, {"a": 1})
        with self.assertRaises(ValueError):
            live.candidates({"b": float("nan")}, dense)

    def test_shards_restore_every_row_and_check_integrity(self):
        ids = [str(i) for i in range(7)]
        vectors = np.eye(7, live.DIM, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "parts").mkdir()
            for k in range(3):
                np.savez(live.shard_file(folder, k, 3), ids=ids[k::3], vectors=vectors[k::3], config_sha256="ok")
            np.testing.assert_array_equal(live.merge_vectors(folder, ids, 3, "ok"), vectors)
            for seq, key in ((ids[::-1], "ok"), (ids, "wrong")):
                with self.assertRaisesRegex(ValueError, "Wrong config or document order"):
                    live.merge_vectors(folder, seq, 3, key)
            vectors[0, 0] = 0
            np.savez(live.shard_file(folder, 0, 3), ids=ids[::3], vectors=vectors[::3], config_sha256="ok")
            with self.assertRaisesRegex(ValueError, "Invalid CLS vectors"):
                live.merge_vectors(folder, ids, 3, "ok")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch needed for exact dense search")
    def test_small_index_from_corpus_to_features_without_model_or_labels(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp, patch.object(live, "DOCS", 101):
            root = Path(tmp)
            corpus = root / live.CORPUS
            corpus.parent.mkdir(parents=True)
            data = [{"_id": str(i), "title": "", "text": "tax" if i == 100 else "cash"} for i in range(101)]
            corpus.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf8")
            config = root / "config.json"
            live.write_json(config, dict(documents=101, prefix=live.PREFIX, max_length=512,
                                        embedding_dim=live.DIM, batch_size=live.BATCH, model_sha256={},
                                        input_sha256={"corpus.jsonl": live.digest(corpus)}))
            vectors = torch.eye(101, live.DIM)
            # Two interleaved shards. The query matches the last document exactly.
            with patch.object(live, "load_encoder", return_value=(None, None)), \
                    patch.object(live, "encode", side_effect=[vectors[::2], vectors[1::2], vectors[-1:]]) as enc:
                for k in range(2):
                    live.build_shard(root, config, k, 2)
                live.merge(root, config, 2)
                index = live.LiveIndex(root)
                pos, ev = index.retrieve("tax")
                self.assertTrue(enc.call_args.kwargs["query"])
                self.assertEqual(list(pos), list(ev))
                self.assertEqual(pos["100"], [1, 1])
                self.assertEqual(ev["100"][1], 1.0)
                self.assertEqual(inputs(pos, ev).shape, (20, 9))
                for bad in ("  ", "?!", None):
                    with self.assertRaisesRegex(ValueError, "English query"):
                        index.retrieve(bad)
                with (root / live.OUT / "ids.json").open("ab") as stream:
                    stream.write(b" ")
                with self.assertRaisesRegex(ValueError, "Index digest mismatch"):
                    live.LiveIndex(root)
                corpus.write_text("", encoding="utf8")
                with self.assertRaisesRegex(ValueError, "corpus mismatch"):
                    live.checked_corpus(root, config)


if __name__ == "__main__":
    unittest.main()
