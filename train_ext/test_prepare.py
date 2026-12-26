"""Run with python -m unittest discover -s train_ext -p 'test_*.py'."""

import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import prepare as prep
else:
    import prepare as prep


def example(q, p, label):
    return {"instruction": prep.INSTRUCTION, "input": f"Query: {q}\nPassage: {p}\n",
            "output": f"<think>\nFixture rationale.\n</think> {label}"}


def synthetic():
    positives = [example(f"blue whale {i}", f"blue whale {i} size", "true") for i in range(100)]
    negatives = [example(f"blue whale {i}", f"blue whale {i} unrelated", "false") for i in range(100)]
    negatives += [example(f"Blue  WHALE {i}", f"music unrelated {i}", "false") for i in range(100)]
    return positives + negatives  # Emulate the positive prefix in the upstream file.


class PrepareTests(unittest.TestCase):
    def setUp(self):
        # Keep temporary files in the test directory and let the context own their cleanup.
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "train.json"
        self.source.write_text(json.dumps(synthetic()), encoding="utf-8")
        self.exclude = self.root / "questions.jsonl"
        self.exclude.write_text('{"_id": "1", "text": " BLUE   WHALE 7 "}\n', encoding="utf-8")

    def run_arm(self, name, *opts):
        out = self.root / name
        args = prep.parser().parse_args(["--source", str(self.source), "--out-dir", str(out),
                                         "--exclude-queries", str(self.exclude), "--train-size", "60",
                                         "--dev-fraction", "0.25", *opts])
        return out, prep.prepare(args)

    def test_pairing_leakage_and_configs(self):
        out, meta = self.run_arm("plain")
        self.assertEqual(meta["counts"]["excluded"], 3)
        self.assertEqual(meta["splits"]["train"]["labels"], {"true": 20, "false": 40})
        qsets = []
        for split in ("train", "dev"):
            cot = list(prep.records(out / f"reasoning_{split}.jsonl"))
            lab = list(prep.records(out / f"label_{split}.jsonl"))
            self.assertEqual(len(cot), len(lab))
            qsets.append({prep.parse(r)[0] for r in cot})
            for a, b in zip(cot, lab):
                self.assertEqual(a["input"], b["input"])
                self.assertTrue(a["input"].endswith("\n"))
                self.assertEqual(b["output"], " " + prep.parse(a)[2])
        self.assertFalse(qsets[0] & qsets[1])
        self.assertNotIn("blue whale 7", qsets[0] | qsets[1])
        info = json.loads((out / "dataset_info.json").read_text(encoding="utf-8"))
        for mode in ("reasoning", "label"):
            raw = (out / f"{mode}.yaml").read_text(encoding="utf-8")
            cfg = {k: json.loads(v) for k, v in (s.split(": ", 1) for s in raw.splitlines())}
            self.assertEqual(cfg["add_special_tokens"], "<think>,</think>")
            self.assertEqual(cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"], 128)
            for key, split in [("dataset", "train"), ("eval_dataset", "dev")]:
                self.assertEqual(cfg[key], f"{mode}_{split}")
                self.assertTrue((out / info[cfg[key]]["file_name"]).is_file())
            self.assertFalse(cfg.get("val_size"))
        with self.assertRaises(FileExistsError):
            self.run_arm("plain")

    def test_mining_keeps_dev_and_positives_fixed(self):
        out, plain = self.run_arm("plain")
        alt, mined = self.run_arm("mined", "--hard-fraction", "1")
        self.assertEqual(plain["splits"]["dev"], mined["splits"]["dev"])
        self.assertEqual(plain["data_sha256"]["reasoning_dev"], mined["data_sha256"]["reasoning_dev"])
        self.assertEqual(plain["splits"]["train"]["labels"], mined["splits"]["train"]["labels"])
        self.assertGreater(mined["splits"]["train"]["mean_negative_dice"],
                           plain["splits"]["train"]["mean_negative_dice"])
        def positives(folder):
            return [r for r in prep.records(folder / "label_train.jsonl") if r["output"] == " true"]
        self.assertEqual(positives(out), positives(alt))

    def test_order_independence_and_conflicts(self):
        rows = synthetic() + [example("BLUE  whale 9", "BLUE whale 9 SIZE", "true"),
                              example("blue whale 8", "blue whale 8 size", "false")]
        self.source.write_text(json.dumps(rows), encoding="utf-8")
        _, a = self.run_arm("a")
        self.assertEqual(a["counts"]["duplicates"], 1)
        self.assertEqual(a["counts"]["conflicting_pairs"], 1)
        self.source.write_text(json.dumps(rows[::-1]), encoding="utf-8")
        _, b = self.run_arm("b")
        self.assertEqual(a["data_sha256"], b["data_sha256"])
        self.assertEqual(a["splits"], b["splits"])

    def test_array_boundaries_and_malformed_data(self):
        rows = [{"data": "X" * (1 << 20)}, {"x": 2}]
        self.source.write_text(json.dumps(rows), encoding="utf-8")
        self.assertEqual(list(prep.records(self.source)), rows)
        for text in ["[{},", "[{},]", "[{}] trailing", "[{", "", "{}", '[{"s":2} {}]']:
            self.source.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                list(prep.records(self.source))

    def test_exclusion_formats_and_errors(self):
        aux = self.root / "block.json"
        aux.write_text('{"queries":{"11":"question a","12":"question b"}}', encoding="utf-8")
        self.assertEqual(prep.excluded_queries([self.exclude, aux]), {"question a", "question b", "blue whale 7"})
        self.exclude.write_text("", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_arm("fail")
        self.exclude.write_text('{"text":"nonmatching query"}\n', encoding="utf-8")
        self.source.write_text(json.dumps(synthetic()[:50]), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_arm("single_class", "--exclude-queries", str(aux))
        with self.assertRaises(ValueError):
            prep.parse(example("a", "b", "false EXTRA"))


if __name__ == "__main__":
    unittest.main()
