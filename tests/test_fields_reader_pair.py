import unittest
from contextlib import contextmanager
from types import SimpleNamespace

from fieldlab.cases import metadata
from fieldlab.reader_pair import archived, BASE, TUNED, paired_card, physical


class FakeDevice:
    def __init__(self):
        self.cfg = dict(reader=TUNED)
        self.disabled = False
        self.calls = []
        self.fault = False

    @contextmanager
    def disable_reader_adapter(self):
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = False

    def reader(self, ids):
        assert self.disabled
        self.calls.append(ids)
        if self.fault:
            raise RuntimeError("interrupted extra pass")
        return [x[0] for x in ids]


class MatchedReaderTests(unittest.TestCase):
    def setUp(self):
        ids = list(map(str, range(20)))
        self.ids = ids
        front = ids[2:10] + ids[:2] + ids[10:]
        self.item = dict(
            key=None,
            forum="unix",
            question="one query",
            titles={},
            positives={},
            cfg=dict(reader=TUNED, front="ce"),
            details={d: dict(tokens=int(d) + 1, margin=0.0) for d in ids[:10]},
            reader_inputs={d: [int(d)] * (1 + int(d)) for d in front[:10]},
            orders=dict(joint=ids, fixed0=front, fixed10=front),
            allocation=dict(tokens=[int(d) + 1 for d in front[:10]]),
            costs=dict(reader_pairs=10),
        )

    def test_same_prompts_and_reader_only_ties(self):
        engine = FakeDevice()
        result = physical(engine, self.item)
        self.assertFalse(engine.disabled)
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(engine.calls[0], list(self.item["reader_inputs"].values()))
        self.assertEqual(result["orders"]["base"][:10], self.ids[:10][::-1])
        self.assertEqual(result["orders"]["lora"], self.ids)
        self.assertEqual(self.item["orders"]["fixed10"][0], "2")
        self.assertEqual(metadata(result, "base", "2")["margin"], 2)
        self.assertEqual(metadata(result, "lora", "2")["margin"], 0)
        self.assertIsNone(metadata(result, "base", "12")["margin"])
        self.assertNotIn("reader_inputs", result)

    def test_reject_misaligned_call_plan_before_gpu(self):
        engine = FakeDevice()
        for args in [
            dict(key="unix/12"),
            dict(costs=dict(reader_pairs=6)),
            dict(reader_inputs=dict(reversed(list(self.item["reader_inputs"].items())))),
            dict(allocation=dict(tokens=[1] * 10)),
            dict(cfg=dict(reader=BASE)),
        ]:
            with self.assertRaises(ValueError):
                physical(engine, {**self.item, **args})
        self.assertEqual(engine.calls, [])

    def test_device_restored_after_failure(self):
        device = FakeDevice()
        device.fault = True
        with self.assertRaises(RuntimeError):
            physical(device, self.item)
        self.assertFalse(device.disabled)
        with self.assertRaises(ValueError):
            paired_card(self.item, dict.fromkeys(self.ids[:10], float("nan")))

    def test_both_ranks_must_match_the_public_archive(self):
        ids = self.ids
        order = list(range(20))
        reverse = order[:10][::-1] + order[10:]
        data = dict(names=[BASE, TUNED], queries={"12": dict(ids=ids, ranks=[reverse, order])})
        evidence = {"12": {"scores": {BASE: list(range(10))}}}
        store = SimpleNamespace(data=lambda _: (data, evidence))
        row = {**self.item, "key": "unix/12", "costs": None}
        result = archived(store, row)
        self.assertEqual(result["orders"]["base"][0], "9")
        reverse[0], reverse[1] = reverse[1], reverse[0]
        with self.assertRaisesRegex(ValueError, "match archive"):
            archived(store, row)


if __name__ == "__main__":
    unittest.main()
