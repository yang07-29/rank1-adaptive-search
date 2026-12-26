"""No downloads. The integration test builds its own random miniature Qwen2."""

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import score_labels as scorer
    from . import train_lora as ctl
    from .test_prepare import example
else:
    import score_labels as scorer
    import train_lora as ctl
    from test_prepare import example


def write_pairs(folder):
    rows = [example("a", "green", "true"), example("a", "red apple", "false"),
            example("b", "blue", "true"), example("b", "red " * 100, "false")]
    for split, subset in [("train", rows), ("dev", [example("c", "green", "true"),
                                                     example("c", "orange", "false")])]:
        for mode in ("label", "reasoning"):
            def row(r):
                return dict(r, output=" " + r["output"].split()[-1]) if mode == "label" else r
            (folder / f"{mode}_{split}.jsonl").write_text(
                "".join(json.dumps(row(r)) + "\n" for r in subset), encoding="utf-8")
    (folder / "manifest.json").write_text("{}", encoding="utf-8")


class Toy:
    eos_token_id = 99

    def encode(self, s, add_special_tokens=False):
        return [{"true": 3, "false": 4}.get(t, 9) for t in s.split()]


class TrainerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        write_pairs(self.root)

    def test_identical_filter_and_eos(self):
        a, da = ctl.load_pairs(self.root, "train", "reasoning", Toy(), 64)
        b, db = ctl.load_pairs(self.root, "train", "label", Toy(), 64)
        self.assertEqual((len(a), da, db), (3, 1, 1))
        self.assertEqual([p for p, _ in a], [p for p, _ in b])
        self.assertEqual([y[-2:] for _, y in a], [y for _, y in b])
        self.assertEqual(b[0][1], [3, 99])
        self.assertEqual(b[1][1], [4, 99])
        with self.assertRaises(ValueError):
            ctl.load_pairs(self.root, "train", "label", Toy(), 4)

    def test_label_prompt_preserves_task_and_newline(self):
        class Upstream:
            def return_prompt(self, q, d, task):
                return f"{task} {q}\nPassage: {d}\n<think>"
        self.assertEqual(scorer.prompt(Upstream, "Claim:", "a", "b"), "Claim: a\nPassage: b\n")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_next_token_mask(self):
        x, y = ctl.collate([([1, 2], [3, 4, 99]), ([6], [7, 99])], 0, "cpu")
        self.assertEqual(x["input_ids"].tolist(), [[1, 2, 3, 4], [0, 0, 6, 7]])
        self.assertEqual(x["attention_mask"].tolist(), [[1, 1, 1, 1], [0, 0, 1, 1]])
        self.assertEqual(x["position_ids"].tolist(), [[0, 1, 2, 3], [0, 0, 0, 1]])
        self.assertEqual(x["logits_to_keep"], 3)
        self.assertEqual(y.tolist(), [[3, 4, 99], [-100, 7, 99]])

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("torch", "peft", "transformers")),
                         "requires PyTorch, Transformers and PEFT")
    def test_tiny_qwen2_roundtrip(self):
        os.environ.update(USE_TF="0", USE_FLAX="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import (AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast,
                                  Qwen2Config, Qwen2ForCausalLM)
        from peft import PeftModel

        torch.manual_seed(1)
        words = ["<pad>", "<unk>", "<eos>", "true", "false", "think", "end", "a", "green", "red"]
        raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
        raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")
        for mode, tied in [("reasoning", True), ("label", False)]:
            base, out = self.root / ("base_" + mode), self.root / mode
            # Test both spare rows and a true vocabulary resize.
            cfg = Qwen2Config(vocab_size=len(tok) + (4 if tied else 0), hidden_size=24,
                              intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                              num_key_value_heads=1, tie_word_embeddings=tied, max_position_embeddings=128,
                              bos_token_id=2, eos_token_id=2, pad_token_id=0)
            Qwen2ForCausalLM(cfg).save_pretrained(base)
            tok.save_pretrained(base)
            args = ctl.parser().parse_args(["--data-dir", str(self.root), "--model", str(base), "--mode", mode,
                                           "--out-dir", str(out), "--cpu", "--merge", "--steps", "2",
                                           "--batch-size", "2", "--accumulation", "2", "--max-length", "64",
                                           "--rank", "2"])
            with contextlib.redirect_stdout(io.StringIO()):
                result = ctl.train(args)
            self.assertTrue(result["merged"])
            self.assertEqual(result["pairs_seen"], 8)
            self.assertEqual("binary_accuracy" in result["dev_after"], mode == "label")
            self.assertTrue(all(x > 0 for x in result["tag_delta_norm"]) if tied else result["tag_delta_norm"][-1] > 0)
            merged = AutoModelForCausalLM.from_pretrained(out / "merged", local_files_only=True)
            loaded_tok = AutoTokenizer.from_pretrained(out / "adapter", local_files_only=True)
            original = AutoModelForCausalLM.from_pretrained(base, local_files_only=True)
            if loaded_tok.vocab_size < len(loaded_tok) and len(loaded_tok) > cfg.vocab_size:
                original.resize_token_embeddings(len(loaded_tok), mean_resizing=False)
            adapter = PeftModel.from_pretrained(original, out / "adapter", local_files_only=True)
            sample = torch.tensor([[3, *loaded_tok.convert_tokens_to_ids(ctl.TAGS), 4]])
            with torch.no_grad():
                torch.testing.assert_close(merged(sample).logits, adapter(sample).logits, rtol=1e-4, atol=1e-5)
            if mode == "label":
                prompts = ["a", "red green"]
                batched = scorer.scores(merged, loaded_tok, prompts, 20)
                separate = [scorer.scores(merged, loaded_tok, [p], 20)[0] for p in prompts]
                torch.testing.assert_close(torch.tensor(batched), torch.tensor(separate))
                with self.assertRaises(ValueError):
                    scorer.scores(merged, loaded_tok, prompts, 2)


if __name__ == "__main__":
    unittest.main()
