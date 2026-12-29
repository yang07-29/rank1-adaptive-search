import unittest
from random import Random

from fieldlab.adapter_shape_report import inspect, minimum
from fieldlab.adapter_shapes import SHAPES


class AdapterShapes(unittest.TestCase):
    def test_no_solution_ties_and_all_minima(self):
        for x in (-0.1, 0.0):
            self.assertEqual(
                minimum([x] * 256), dict(feasible=0, removed=None, masks=[])
            )
        positive = [1.0] * 256
        self.assertEqual(minimum(positive), dict(feasible=256, removed=0, masks=[255]))
        feasible = [0.0] * 256
        for mask in (0, 2, 7, 191, 253):
            feasible[mask] = 0.0001
        self.assertEqual(
            minimum(feasible), dict(feasible=5, removed=1, masks=[191, 253])
        )
        for bad in ([], [1.0] * 255, [float("nan")] + [0.0] * 255):
            with self.assertRaises(ValueError):
                minimum(bad)

    def test_third_competitor_invalidates_pairwise_story(self):
        tables = {
            width: [[1.0, 0.0, 2.0] + [-2] * 7 for _ in range(256)] for width in SHAPES
        }
        for width in SHAPES:
            tables[width][250][0] = 4
            tables[width][245][0] = 3
            tables[width][254][0] = (
                4 if width == 10 else 2
            )  # tie; target first by index only
        tables[2][245][2] = 3.001
        report = inspect(tables, 0)
        self.assertEqual(
            report["shared"], dict(feasible=1, removed=2, masks=[250], lower=[2])
        )
        self.assertEqual(report["switched"], 1)
        self.assertEqual(report["settings"]["10"]["masks"], [254])
        self.assertEqual(report["settings"]["2"]["masks"], [250])
        self.assertLess(report["settings"]["2"]["gap245"], 0)
        self.assertEqual(report["settings"]["1"]["first_changed"], 0)
        self.assertEqual(report["settings"]["1"]["feasible"], 2)
        self.assertEqual(report["settings"]["2"]["first_changed"], 1)
        with self.assertRaises(ValueError):
            inspect({k: v for k, v in tables.items() if k != 5}, 0)

    def test_joint_minima_by_exhaustive_deletion_sets(self):
        from itertools import combinations

        rng = Random(22)
        tables = {
            w: [[rng.random() for _ in range(10)] for _ in range(256)] for w in SHAPES
        }
        for i in (35, 55, 39, 194):
            for w in SHAPES:
                tables[w][i][9] = 2
        result = inspect(tables, 9)
        for d in range(9):
            valid = []
            for gone in combinations(range(8), d):
                k = 255 - sum(2**j for j in gone)
                if all(tables[w][k][9] > max(tables[w][k][:9]) for w in SHAPES):
                    valid.append(k)
            if valid:
                break
        self.assertEqual(result["shared"]["removed"], d)
        self.assertEqual(result["shared"]["masks"], sorted(valid))


if __name__ == "__main__":
    unittest.main()
