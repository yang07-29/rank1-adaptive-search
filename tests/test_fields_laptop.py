from types import SimpleNamespace
from unittest.mock import patch
import unittest

from fieldlab import example_audit as audit
from fieldlab.io import read
from fieldlab.laptop import LaptopSearch
from fieldlab.runtime import Search


class LaptopTests(unittest.TestCase):
    def test_complete_numeric_session(self):
        session = read(audit.FILE.with_name("session.json"))
        brief = read(audit.FILE)
        record = audit.inspect(session, brief)
        self.assertEqual(record["pairs_per_arm"], 120)
        self.assertEqual(record["tokens_per_arm"], 22314)
        self.assertEqual(record["changed_first"], [1, 3, 6, 7, 9])
        row = session["queries"][0]
        row["lora"][2] += 0.001
        with self.assertRaisesRegex(ValueError, "disagree"):
            audit.inspect(session, brief)

    def test_session_never_substitutes_scores_or_candidates(self):
        session = read(audit.FILE.with_name("session.json"))
        brief = read(audit.FILE)
        row = session["queries"][4]
        row["base"][5] = float("nan")
        with self.assertRaisesRegex(ValueError, "Bad margins"):
            audit.inspect(session, brief)
        row["forward_ids"][-1] = row["forward_ids"][0]
        with self.assertRaisesRegex(ValueError, "common candidates"):
            audit.inspect(session, brief)

    def test_renumber_and_account_across_subbatches(self):
        search = LaptopSearch.__new__(LaptopSearch)

        def one(texts, candidates):
            self.assertEqual(len(texts), 1)
            text = texts[0]
            return [dict(key="00000", value=candidates[0])], dict(
                tokens=len(text), pairs=10, seconds=0.25
            )

        with patch.object(Search, "front", side_effect=one):
            items, bill = search.front(["port", "process", "shell"], [7, 8, 9])
            self.assertEqual([x["key"] for x in items], ["00000", "00001", "00002"])
            self.assertEqual([x["value"] for x in items], [7, 8, 9])
            self.assertEqual(bill, {"tokens": 16, "pairs": 30, "seconds": 0.75})
            with self.assertRaises(ValueError):
                search.front(["port"], [])

    def test_full_prompt_admitted_and_scores_preserved(self):
        search = LaptopSearch.__new__(LaptopSearch)
        search.reranker = (SimpleNamespace(pad_token_id=55), 1, 2)
        rows = [[5] * 4096, [2], [3] * 16]
        scores = [0.0, 2.5, 1.5]
        with patch("fieldlab.decoder.score", return_value=(scores, {})) as reader:
            self.assertEqual(search.batch_reader(rows), scores)
            reader.assert_called_once_with(1, 2, rows, 55, token_cap=4096)

    def test_reconstruct_both_physical_passes_with_and_without_numpy(self):
        from fieldlab.example_batch import audit as verify

        batch = read(audit.FILE.with_name("batch.json"))
        source = read(audit.FILE.with_name("session.json"))
        cfg = read(audit.FILE)["config"]
        model = read(audit.FILE.parents[1] / "25-fields/decision-model.json")
        pure = verify(batch, source, cfg)
        reconstructed = verify(batch, source, cfg, model=model)
        self.assertTrue(reconstructed.pop("model_recomputed"))
        self.assertFalse(pure.pop("model_recomputed"))
        self.assertEqual(reconstructed, pure)
        self.assertEqual(pure["passes"], [12, 24])
        self.assertEqual(sum(pure["budget"]), 36)
        before = batch["probe"][0]
        before["seen"][before["front"][2]] = 7.0
        with self.assertRaisesRegex(ValueError, "just two"):
            verify(batch, source, cfg)

    def test_default_release_loader_and_batch_specific_dispatch(self):
        from fieldlab.batch_lab import PhysicalBatch

        folder = audit.FILE.parents[1] / "25-fields"
        cfg = read(folder / "fitted.json")["config"]
        rows = read(audit.FILE.with_name("batch.json"))["probe"]
        calls = []

        class Minimal:
            release = folder

            def retrieve(self, texts):
                return [x["ids"] for x in rows]

            def front(self, texts, candidates):
                return [
                    dict(
                        key=f"{i:05d}",
                        order=x["ids"],
                        front=x["front"],
                        fields=x["fields"],
                        cheap=x["cheap"],
                    )
                    for i, x in enumerate(rows)
                ], {"pairs": 60}

            def tokenize(self, texts, inputs):
                for x, r in zip(inputs, rows, strict=True):
                    x["ids"] = {d: [i] * r["lengths"][i] for i, d in enumerate(r["front"][:10])}

            def batch_reader(self, inputs):
                calls.append(len(inputs))
                return [v for x in rows for v in x["seen"].values()]

            def reader(self, inputs):
                raise AssertionError("Must use the bounded execution path")

        engine = Minimal()
        engine.cfg = cfg
        trial = PhysicalBatch(engine, [x["query"] for x in rows])
        self.assertEqual(calls, [12])
        self.assertEqual(list(trial.counts.values()), [r["budget"] for r in rows])

    def test_measured_shapes_and_perturbations(self):
        from fieldlab.laptop_check import verify

        rows = read(audit.FILE.with_name("laptop.json.gz"))
        result = verify(rows)
        self.assertEqual(result["unique_queries"], 12)
        self.assertEqual(result["batches"], 12)
        self.assertGreater(result["max_margin_change_vs_single"], 0.17)
        self.assertEqual(result["count_changes_vs_single"], 0)
        self.assertEqual(result["rankings_changed_at_same_depth"], 0)
        again = read(audit.FILE.with_name("laptop-repeat.json.gz"))
        self.assertEqual(verify(again)["same_order_repeat_differences"], 0)
        for a, b in zip(rows, again, strict=True):
            for key in ("counts", "same_ids", "all_scores", "ranking_digest"):
                self.assertEqual(a[key], b[key])
        rows[0]["bill"]["tokens"] -= 1
        with self.assertRaisesRegex(ValueError, "counters"):
            verify(rows)

    def test_budget_is_a_ceiling_only_if_requested(self):
        from fieldlab.example_batch import Plan
        from fieldlab.batch_lab import DEPTHS, small_dp
        from itertools import product

        p = Plan()
        for ceiling, pairs, tokens in [(False, 36, 6826), (True, 30, 5216)]:
            picked = p.best(ceiling)
            self.assertEqual(p.bill(picked)[:2], (pairs, tokens))
            brute = max(
                sum(round(p.values[i][DEPTHS.index(n)] * 1_000_000) for i, n in enumerate(choices))
                for choices in product(DEPTHS, repeat=6)
                if sum(choices) == 36 or (ceiling and sum(choices) < 36)
            )
            self.assertEqual(
                brute,
                sum(round(p.values[i][DEPTHS.index(n)] * 1_000_000) for i, n in enumerate(picked)),
            )
        for ceiling in (False, True):
            self.assertEqual(
                list(small_dp({1: [0] * 5, 2: [0] * 5}, at_most=ceiling).values()), [6, 6]
            )


if __name__ == "__main__":
    unittest.main()
