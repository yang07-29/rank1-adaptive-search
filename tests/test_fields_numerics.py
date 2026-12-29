import unittest
from copy import deepcopy

from fieldlab.adapter_numerics import PROBES, prepare, STYLES, track
from fieldlab.adapter_precision_report import inspect


class PrecisionControls(unittest.TestCase):
    def test_treatments_change_only_the_intended_rows(self):
        seqs = [[j + 3] * (j + 1) for j in reversed(range(10))]
        ids = [str(i) for i in range(10)]
        ids[2], ids[7] = PROBES
        for name in STYLES:
            rows = prepare(seqs, ids, name, 0, 1)
            order = [i for part, _, _ in rows for i in part]
            self.assertEqual(
                order,
                list(range(10)) if name == "permuted" else list(reversed(range(10))),
            )
            self.assertEqual(len(rows), 2 if name in ("padded", "five") else 1)
            max_len = 5 if name == "five" else 10
            self.assertEqual(len(rows[0][1][0]), max_len)
            for part, data, end in rows:
                for j, row, last in zip(part, data, end, strict=True):
                    self.assertEqual(last, len(seqs[j]) - 1)
                    expected = (
                        [1] * (last + 1)
                        if name == "neighbours" and ids[j] not in PROBES
                        else seqs[j]
                    )
                    self.assertEqual(row[: last + 1], expected)
                    self.assertTrue(
                        all(v == (1 if name == "tail" else 0) for v in row[last + 1 :])
                    )
        with self.assertRaises(ValueError):
            prepare(seqs, ids, "no", 1, 1)

    def test_first_difference_and_all_candidates(self):
        item = dict(
            absolute=[0.0] * 10 + [0.2] * 18,
            relative=[0.0] * 10 + [0.025] * 18,
            first=10,
        )
        row = dict(
            dimensions=[[10, 8]],
            repeated=True,
            margins=list(range(10)),
            probes={k: deepcopy(item) for k in PROBES},
        )
        a = inspect(row, [0] * 10, [[10, 8]], [0, 2])
        self.assertEqual((a["first"], a["peak"], a["gap"]), ([10, 10], 9, -2))
        row["probes"][PROBES[1]]["first"] = 11
        with self.assertRaisesRegex(ValueError, "last-token"):
            inspect(row, [0] * 10, [[10, 8]], [0, 2])

    def test_forward_hooks_removed_on_failure(self):
        import torch
        from types import SimpleNamespace

        layers = [torch.nn.Identity() for _ in range(28)]
        model = SimpleNamespace(model=SimpleNamespace(layers=layers))
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with track(model, ([1], [2])) as seen:
                for layer in layers:
                    layer(torch.ones(2, 3, 4))
                self.assertEqual(len(seen), 28)
                self.assertEqual(tuple(seen[0].shape), (1, 4))
                raise RuntimeError("abort")
        self.assertFalse(any(layer._forward_hooks for layer in layers))


if __name__ == "__main__":
    unittest.main()
