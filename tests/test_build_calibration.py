"""Check the held-out split boundaries and preservation of all positive IDs."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_calibration import positive_labels, select


class CalibrationTest(unittest.TestCase):
    def test_higher_priority_ids_and_normalized_texts_are_excluded(self):
        texts = {"a": "Ｆoo  bar", "b": "FOO\tBar", "c": "ß", "d": "ss",
                 "e": "unique", "f": "second", "g": " foo BAR "}
        train = dict.fromkeys(["a", "c", "d", "e", "f", "g"])
        dev = dict.fromkeys(["a", "b", "c"])
        samples, stats = select(texts, {"a"}, train, dev, 1)
        self.assertEqual(samples["dev"], ["c"])
        expected = min(["e", "f"], key=lambda q: hashlib.sha256(
            ("fiqa-calibration-v1:"+q).encode()).digest())
        self.assertEqual(samples["train"], [expected])
        self.assertEqual((1, 1), (stats["dev"]["removed_id"], stats["dev"]["removed_text"]))
        self.assertEqual((2, 2), (stats["train"]["removed_id"], stats["train"]["removed_text"]))
        self.assertEqual(stats["train"]["available"], 2)
        reversed_train = dict(reversed(list(train.items())))
        self.assertEqual((samples, stats), select(texts, {"a"}, reversed_train, dev, 1))

    def test_all_positive_labels_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"train.tsv"
            p.write_text("query-id\tcorpus-id\tscore\n1\tp\t1\n1\tx\t0\n1\tz\t2\n1\tp\t1\n", "utf8")
            self.assertEqual(positive_labels(p), {"1": {"p", "z"}})
            p.write_text("query-id\tcorpus-id\tscore\n1\tdoc\t0\n", "utf8")
            with self.assertRaises(ValueError):
                positive_labels(p)


if __name__ == "__main__":
    unittest.main()
