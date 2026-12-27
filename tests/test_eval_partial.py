"""Exercise the blind evaluator entirely on synthetic queries and labels."""
import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_partial as ep


class PartialTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "frozen.jsonl"
        self.out = self.root / "out"
        self.docs = [str(i) for i in range(20)]
        self.rev = self.docs[::-1]
        self.pos = {q: {d: [i, 0] for i, d in enumerate(self.docs, 1)} for q in ("10", "2")}
        self.labels = {"10": {"positives": 2, "ranks": [1]}, "2": {"positives": 1, "ranks": [20]}}
        self.full = [dict(qid=q, system="full", order=self.rev, called=self.docs) for q in self.pos]

    def freeze(self, rows):
        self.file.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
        return ep.digest(self.file)

    def test_schema_coverage_and_hash(self):
        a, b = self.full
        for bad in ([], [a], [a, a, b], [a, b, dict(a, system="other_k20")], [None],
                    [dict(a, system="first_k20"), dict(b, system="first_k20")]):
            with self.subTest(rows=len(bad)), self.assertRaises(ValueError):
                ep.load_predictions(self.file, self.pos, self.freeze(bad))
        for change in (dict(qid=None), dict(qid="bad"), dict(system=" "), dict(system=None),
                       dict(order=self.docs[:-1]), dict(order=[self.docs[1]]+self.docs[1:]),
                       dict(called=None), dict(called=["unknown"]+self.docs[1:]),
                       dict(called=self.docs[1:]+["2"]), dict(called=self.docs[:19]),
                       dict(order=[None]+self.docs[1:]), dict(order=[[]]+self.docs[1:])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ep.load_predictions(self.file, self.pos, self.freeze([{**a, **change}, b]))
        old = self.freeze(self.full)
        self.file.write_bytes(self.file.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            ep.load_predictions(self.file, self.pos, old)
        self.file.write_text('{"qid":"x","qid":"y"}\n', encoding="utf8")
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            ep.load_predictions(self.file, self.pos)

    def test_budget_contracts(self):
        for k in (0, 5, 10, 15, 20):
            extra = [dict(r, system=f"other_k{k}", called=self.docs[:k]) for r in self.full]
            ep.load_predictions(self.file, self.pos, self.freeze(self.full + extra))
        for name, sizes in (("partial_k5", (4, 6)), ("partial_k12", (12, 12)), ("any", (0, 0)),
                            ("disagreement_half", (10, 10)), ("ridge_half", (0, 0)),
                            ("ridge_half", (20, 20)), ("ridge_half", (5, 15))):
            extra = [dict(r, system=name, called=self.docs[:n]) for r, n in zip(self.full, sizes)]
            with self.subTest(name=name, sizes=sizes), self.assertRaises(ValueError):
                ep.load_predictions(self.file, self.pos, self.freeze(self.full + extra))

    def test_corpus_denominators_and_top10_sets(self):
        rels = ep.judgments(self.pos, self.labels)
        systems = {"full": {q: (self.docs, 20) for q in self.pos},
                   "swap_k0": {q: (self.docs[1:10]+self.docs[:1]+self.docs[10:], 0) for q in self.pos}}
        summary, details = ep.score(systems, rels)
        first = details["full"]["10"]
        self.assertAlmostEqual(first["ndcg@10"], 1/(1+1/math.log2(3)))
        self.assertEqual((first["recall@10"], first["mrr@10"]), (.5, 1.0))
        self.assertEqual(details["full"]["2"]["mrr@10"], 0)
        self.assertEqual(summary["swap_k0"]["top1_agreement"], 0)
        self.assertEqual(summary["swap_k0"]["top10_overlap"], 1.0)
        for ranks in ([0], [21], [1, 1], [True], [2, 1], [1, 2, 3]):
            with self.assertRaises(ValueError):
                ep.judgments(self.pos, {**self.labels, "10": dict(positives=2, ranks=ranks)})

    def test_paired_direction_error_and_extremes(self):
        def sample(score):
            return {"ndcg@10": score, "first_rank": 1 if score else None}
        vals = [-.5, 0, .5]
        detail = {"x": {str(i): sample(.5+d) for i, d in enumerate(vals)},
                  "y": {str(i): sample(.5) for i in range(len(vals))}}
        result = ep.compare(detail, "x:y")
        self.assertEqual([result[k] for k in ("wins", "ties", "losses")], [1, 1, 1])
        self.assertEqual(result["delta_ndcg@10"], 0)
        self.assertAlmostEqual(result["standard_error"], .5/math.sqrt(3))
        self.assertEqual(result["ci95"], [-.5, .5])
        self.assertEqual([r["qid"] for r in result["worst"]], ["0"])
        self.assertEqual([r["qid"] for r in result["best"]], ["2"])
        self.assertEqual(detail["x"]["0"]["delta:x:y"], -.5)

    def snapshot(self):
        def save(name, obj):
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(obj), encoding="utf8")
            return ep.digest(p)
        pair, gate = "11-pairwise/", "13-query-gate/"
        positions = save(pair+"fiqa/positions.json", self.pos)
        margins = save(pair+"fiqa/margins.json", {q: {d: int(d) for d in self.docs} for q in self.pos})
        low = save(pair+"fiqa/retrieval_only.json", {q: {d: -int(d) for d in self.docs} for q in self.pos})
        save(pair+"manifest.json", {"fiqa": dict(positions=positions, rank_scores=margins, retrieval_only=low)})
        labels = save("10-fiqa-transfer/positive_ranks.json", self.labels)
        priority = save(gate+"priority.json", {"10": [1., 0.], "2": [1., 1.]})
        frozen = save(gate+"frozen.json", dict(columns=["ridge", "disagreement"], priority_sha256=priority))
        ideal = 1 + 1/math.log2(3)
        save(gate+"evaluation.json", dict(frozen_sha256=frozen, target_labels_sha256=labels, budgets=[
            {"percent": 50, "ndcg@10": {"ridge": 0., "disagreement": (1 + 1/ideal)/2}},
            {"percent": 100, "ndcg@10": {"ridge": .5}}]))

    def test_outputs_and_archived_reference_identity(self):
        self.snapshot()
        rows = list(self.full)
        for name, selected in (("ridge_half", "10"), ("disagreement_half", "2")):
            for row in self.full:
                selected_query = row["qid"] == selected
                rows.append(dict(row, system=name, order=self.rev if selected_query else self.docs,
                                 called=self.docs if selected_query else []))
        with patch.object(ep, "N_QUERIES", 2):
            specs = ["ridge_half:full", "disagreement_half:ridge_half"]
            result = ep.evaluate(self.root, self.file, self.out, specs, self.freeze(rows))
            self.assertEqual(result, ep.read_json(self.out / "metrics.json"))
            self.assertEqual(result["comparisons"][specs[0]]["delta_ndcg@10"], -.5)
            self.assertEqual(result["systems"]["ridge_half"]["qwen_pairs"], 20)
            with (self.out / "per_query.csv").open(encoding="utf8", newline="") as f:
                entries = list(csv.DictReader(f))
            self.assertEqual(len(entries), 6)
            self.assertEqual(sum(bool(r["delta:"+specs[0]]) for r in entries), 2)
            # Swapping two non-hits preserves every metric, but violates the reference order.
            for i in (0, 2, 5):
                bad = list(rows)
                bad[i] = dict(bad[i], order=self.rev[:2]+self.rev[3:4]+self.rev[2:3]+self.rev[4:])
                with self.assertRaisesRegex(ValueError, "differs|Gate mismatch"):
                    ep.evaluate(self.root, self.file, self.out, specs, self.freeze(bad))
            with self.assertRaisesRegex(ValueError, "Unknown comparison"):
                ep.evaluate(self.root, self.file, self.out, ["unknown:full"], self.freeze(rows))
            (self.root / "10-fiqa-transfer/positive_ranks.json").unlink()
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ep.evaluate(self.root, self.file, self.out, expected_sha256="0"*64)


if __name__ == "__main__":
    unittest.main()
