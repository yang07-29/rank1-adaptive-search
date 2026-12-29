"""Fault injection into the physical measurement audit. No relevance labels."""

from copy import deepcopy
from unittest import TestCase

from fieldlab.io import read
from fieldlab.timing import (
    DEFAULT,
    batch,
    calculate,
    charge,
    compare,
    match,
    percentile,
    window,
    workload,
)


def observation():
    return dict(
        ids=list(range(20)),
        read=list(range(4)),
        balance=2,
        cumulative=4,
        front_pairs=10,
        reader_pairs=4,
        front_tokens=1219,
        reader_tokens=837,
        passes=[2, 2],
        retrieve_ms=1.0,
        prepare_ms=2.0,
        plan_ms=5.0,
        read_ms=10.0,
        total_ms=13.0,
    )


class TimingChecks(TestCase):
    def test_partial_recomputed_without_judgments(self):
        result = calculate(DEFAULT, partial=True)
        self.assertEqual(result["latency"]["fixed6-1"]["n"], 72)
        self.assertEqual(result["batch"]["paired"]["n"], 12)
        self.assertEqual(result["batch"]["arms"]["decision_dp"]["reader_pairs"], 1728)

    def test_damaged_depth_histogram(self):
        data = read(DEFAULT / "decision-live.json")
        groups = read(DEFAULT / "split.json")["groups"]
        fixed, _ = workload(read(DEFAULT / "latency.json"), groups)
        data["batches"][0]["times"]["decision_dp"]["depths"] = [0, 0, 23, 1, 0]
        with self.assertRaisesRegex(ValueError, "depths"):
            batch(data, groups, fixed)

    def test_pairing_differs_from_difference_of_medians(self):
        x, y = [3, 100, 200], [1, 1000, 196]
        rows = [
            ("f", "a", {"a": {"total_ms": a}, "b": {"total_ms": b}})
            for a, b in zip(x, y, strict=True)
        ]
        self.assertEqual(compare(rows, ("a", "b"))["paired"]["median_ms"], -2)
        self.assertEqual(compare(rows, ("a", "b"))["paired"]["faster"], 2)
        self.assertAlmostEqual(percentile(x, 0.95), 190)

    def test_disallow_invalid_clocks_and_extra_plan_charge(self):
        for bad in ({"plan_ms": 15}, {"total_ms": 18}, {"total_ms": float("nan")}, {"read_ms": -1}):
            with self.subTest(change=bad), self.assertRaises(ValueError):
                charge(
                    observation() | bad,
                    1,
                    ("retrieve_ms", "prepare_ms", "read_ms"),
                    "total_ms",
                    "plan_ms",
                )

    def test_prefix_and_settlement(self):
        e = observation()
        self.assertEqual(window(e, "bellman", 1, 0, 2), 4)
        final = e | dict(
            read=list(range(8)), balance=0, cumulative=12, reader_pairs=8, passes=[2, 6]
        )
        self.assertEqual(window(final, "bellman", 2, 4, 2), 12)
        with self.assertRaisesRegex(ValueError, "settle"):
            window(e, "bellman", 1, 0, 1)
        with self.assertRaisesRegex(ValueError, "settle"):
            window(final | dict(balance=-2, cumulative=8), "bellman", 1, 0, 2)

    def test_unpaid_documents_and_repeated_work(self):
        e = observation()
        for bad in (
            {"read": [0, 1, 2, 8]},
            {"read": [0, 1, 2, 2]},
            {"passes": [4]},
            {"passes": [2, 4]},
            {"cumulative": 6},
            {"balance": 6},
        ):
            with self.subTest(change=bad), self.assertRaises(ValueError):
                window(e | bad, "bellman", 1, 0, 2)

    def test_tampered_summary_and_wrong_type(self):
        original = dict(count=2, times=[2.6, 3.1], by_first=dict(k=1))
        match(deepcopy(original), original)
        for bad in ({"count": 2.0}, {"times": [2.6]}, {"by_first": {"k": True}}, {"extra": 1}):
            with self.subTest(change=bad), self.assertRaises(ValueError):
                match(original | bad, original)
