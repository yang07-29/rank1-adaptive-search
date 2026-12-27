"""Retrieval-only checks for the two raw-score columns. No corpus or model needed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import extract_evidence as ev


def fixture():
    # No overlap in the top 100. The best BGE hit is also present at BM25 rank 101.
    bm25 = {f"s{i:03}": -i for i in range(100)}
    bm25["d000"] = -100
    dense = {f"d{i:03}": -i / 100 for i in range(100)}
    positions = {}
    for i in range(10):
        positions[f"s{i:03}"] = [i + 1, 0]
        positions[f"d{i:03}"] = [0, i + 1]
    return {"q": positions}, {"q": bm25}, {"q": dense}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data) + "\n").encode())
    return ev.digest(path)


class EvidenceTest(unittest.TestCase):
    def test_real_zero_and_beyond_cutoff_are_distinct(self):
        pos, bm25, dense = fixture()
        scores, _ = ev.extract(pos, bm25, dense)
        self.assertEqual(list(scores["q"]), list(pos["q"]))
        self.assertEqual(scores["q"]["d000"], [None, 0.0])
        self.assertEqual(scores["q"]["s000"], [0.0, None])
        self.assertEqual(scores["q"]["d009"], [None, -.09])
        self.assertEqual(ev.check_rows(pos, scores), dict(queries=1, pairs=20, bm25_missing=10, bge_missing=10))
        scores["q"]["d000"][0] = -100.0
        with self.assertRaisesRegex(ValueError, "outside top 100"):
            ev.check_rows(pos, scores)

    def test_source_ties_and_bad_values(self):
        raw = {"10": 0.0, "9": 0.0, **{f"z{i}": -.5 for i in range(98)}}
        self.assertEqual(list(ev.prefix(raw))[:2], ["10", "9"])
        self.assertEqual(list(ev.prefix(raw, dense=True))[:2], ["9", "10"])
        for invalid in (True, float("nan"), float("inf"), 1.01, -1.01):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ev.prefix({**raw, "10": invalid}, dense=True)
        with self.assertRaises(ValueError):
            ev.prefix({"a": 1})

    def test_wrong_order_rank_or_mask_is_rejected(self):
        pos, bm25, dense = fixture()
        rows, _ = ev.extract(pos, bm25, dense)
        reversed_pos = {"q": dict(reversed(list(pos["q"].items())))}
        with self.assertRaisesRegex(ValueError, "RRF candidates"):
            ev.extract(reversed_pos, bm25, dense)
        with self.assertRaisesRegex(ValueError, "candidate order"):
            ev.check_rows(reversed_pos, rows)
        rows["q"]["d002"][1] = .3
        with self.assertRaisesRegex(ValueError, "score/rank conflict"):
            ev.check_rows(pos, rows)
        for bad in ([0, 101], [0, 0], [0, True]):
            pos["q"]["d000"] = bad
            with self.assertRaisesRegex(ValueError, "source rank mismatch"):
                ev.extract(pos, bm25, dense)

    def test_end_to_end_with_only_retrieval_files(self):
        pos, bm25, dense = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports, out = root / "reports", root / "scores"
            rrf = {"q": {doc: 1.0 / (60 + i) for i in range(1, 51)
                         for doc in (f"s{i-1:03}", f"d{i-1:03}")}}
            for short, name in ev.DATASETS.items():
                sparse_path = root / f"data/runs/{name}_default_predictions.json"
                dense_path = root / f"results/02-{short}-hybrid/dense.json"
                cfg = {"queries": 1, "top_k": 100, "rrf_k": 60,
                       "input_sha256": {sparse_path.name: write(sparse_path, bm25)},
                       "output_sha256": {"dense.json": write(dense_path, dense),
                                         "rrf.json": write(root / "expected.json", rrf)}}
                config = reports / f"02-{short}-hybrid/config.json"
                write(config, cfg)
                write(reports / f"11-pairwise/{short}/positions.json", pos)
            manifest = ev.build(root, reports, out)
            self.assertEqual(manifest, ev.verify(reports, out))
            self.assertEqual(manifest["fiqa"]["pairs"], 20)
            for source in (sparse_path, dense_path, out / "fiqa.json"):
                original = source.read_bytes()
                source.write_bytes(original + b" ")
                with self.subTest(source=source.name), self.assertRaises(ValueError):
                    if source.parent == out:
                        ev.verify(reports, out)
                    else:
                        ev.build(root, reports, out)
                source.write_bytes(original)
            cfg["output_sha256"]["rrf.json"] = "0" * 64
            write(config, cfg)
            with self.assertRaisesRegex(ValueError, "RRF digest mismatch"):
                ev.build(root, reports, out)

    def test_verify_published_scores(self):
        manifest = ev.verify(ROOT / "reports")
        for short, expected in (("scifact", (300, 6000, 227, 207)), ("fiqa", (648, 12960, 986, 1027))):
            self.assertEqual(tuple(manifest[short][k] for k in
                                   ("queries", "pairs", "bm25_missing", "bge_missing")), expected)


if __name__ == "__main__":
    unittest.main()
