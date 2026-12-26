"""The classifier cache must match everything except the candidate list."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from score_labels import cached_pairs


class CacheTest(unittest.TestCase):
    def test_other_run_same_model_and_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cfg = dict(source="bm25", model_files={"weights": "abc"}, corpus="a", pair_count=1)
            (path/"config.json").write_text(json.dumps(cfg))
            blob = json.dumps(dict(qid="1", docid="d", score=.33, tokens=1, seconds=1.)).encode()
            (path/"scores.jsonl").write_bytes(blob)
            sha = hashlib.sha256(blob).hexdigest()
            (path/"telemetry.json").write_text(json.dumps(dict(pairs=1, scores_sha256=sha)))
            rows, h = cached_pairs(path, dict(cfg, source="rrf"), [("1", "d"), ("2", "d")])
            self.assertEqual(list(rows), [("1", "d")])
            self.assertEqual(h, sha)
            with self.assertRaises(ValueError):
                cached_pairs(path, dict(cfg, corpus="b"), [])
            with self.assertRaises(ValueError):
                cached_pairs(path, dict(cfg, model_files={"weights":"xyz"}), [])
            (path/"scores.jsonl").write_bytes(blob + b"\n")
            with self.assertRaises(ValueError):
                cached_pairs(path, cfg, [])
