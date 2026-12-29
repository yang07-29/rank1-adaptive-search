from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import sys
from threading import Event, Thread
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldlab.runtime import budgeted_read, lexical, top_scores
from fieldlab.policy import FEATURES, OBSERVED
from fieldlab.matched import counterfactual
from live_index import BM25


class BehaviorTests(unittest.TestCase):
    def test_partial_lexical_search_matches_reference_with_boundary_ties(self):
        docs = ["zero one two"] * 130 + ["one"] * 40 + ["two"] * 20
        ids = [str(i) for i in range(len(docs))]
        index = BM25.build(docs)
        for text in ("one two", "two", "two two two", "unheard", "zero one", "one"):
            reference = index.search(ids, text, 101)
            reference.pop("4", None)
            result = lexical(index, ids, text, "4")
            self.assertEqual(list(result.items()), list(reference.items())[:100])
        self.assertEqual(
            list(top_scores(["2", "11", "3"], np.array([-0.1, -0.1, -0.1]), "3", 2)), ["2", "11"]
        )

    def test_matched_fallback_differs_only_for_switched_negatives(self):
        a = {str(i): ["p", "r", "x"] for i in range(3)}
        b = {str(i): ["p", "r", "y"] for i in range(3)}
        c = {"0": a["0"], "1": b["1"], "2": ["p", "r", "other"]}
        answer = counterfactual(a, b, c)
        self.assertEqual(answer, {"0": a["0"], "1": b["1"], "2": b["2"]})
        with self.assertRaises(ValueError):
            counterfactual(a, b, {"x": ["p", "r", "bad"]})

    def test_live_never_scores_an_unselected_sequence(self):
        n = len(FEATURES) + len(OBSERVED)
        config = dict(
            weight=1.0,
            probe=dict(reveal=True, mean=[0.0] * n, scale=[1.0] * n, weights=[0.0] * n, intercept=1.0),
        )
        items = [
            dict(
                key=str(i),
                order=list(range(20)),
                front=list(range(20)),
                fields=[[1.0, 0.3]] * 10,
                cheap=[0.0] * 10,
                ids={d: [i, d] * 5 for d in range(10)},
            )
            for i in range(5)
        ]
        for policy in ("probe6", "token_cap", "fixed6", "fixed0", "fixed10"):
            history = []

            def observe(rows):
                history.extend((r[0], r[1]) for r in rows)
                return [float(r[1]) for r in rows]

            result, passes = budgeted_read(items, observe, policy, config)
            self.assertEqual(len(set(history)), len(history))
            self.assertEqual(sum(passes), len(history))
            if policy == "probe6":
                self.assertEqual(passes, [10, 20])
                self.assertEqual([r["bill"] for r in result], [10, 10, 6, 2, 2])
            for i, r in enumerate(result):
                k = r["bill"]
                self.assertEqual(r["ids"], list(reversed(range(k))) + list(range(k, 20)))
                self.assertEqual([d for j, d in history if i == j], list(range(k)))
            if policy == "token_cap":
                self.assertLessEqual(sum(r["tokens"] for r in result), 300)


@unittest.skipUnless(find_spec("fastapi") and find_spec("httpx"), "Install requirements-api.txt")
class EndpointTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from fieldlab.server import create_app

        self.wait = Event()
        self.block = Event()

        def rank(queries, policy, limit):
            if queries == ["wait"]:
                self.block.set()
                self.wait.wait(5)
            if queries == ["bad"]:
                raise ValueError("internal detail")
            return dict(cost=dict(reader_pairs=0, reader_tokens=0, front_pairs=0))

        engine = SimpleNamespace(cfg=None, data=SimpleNamespace(forum="unix"), rank=rank)
        self.client = TestClient(create_app(engine))

    def request(self, query):
        return self.client.post("/v1/search", json={"queries": [query]})

    def test_no_qid_backdoor_and_releases_admission_on_error(self):
        self.assertEqual(
            self.client.post("/v1/search", json={"queries": ["x"], "qid": "12"}).status_code, 422
        )
        self.assertEqual(
            self.client.post("/v1/search", json={"queries": ["x"], "policy": "fixed6"}).status_code, 409
        )
        self.assertEqual(self.request("  ").status_code, 422)
        self.assertNotIn("internal detail", self.request("bad").text)
        self.assertEqual(self.request("ok").status_code, 200)
        self.assertEqual(self.client.get("/health").json()["counters"]["queries"], 1)

    def test_backpressure_and_recovery(self):
        thread = Thread(target=self.request, args=("wait",))
        thread.start()
        try:
            self.assertTrue(self.block.wait(3))
            response = self.request("next")
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.headers["Retry-After"], "1")
        finally:
            self.wait.set()
            thread.join(5)
        self.assertEqual(self.request("again").status_code, 200)


if __name__ == "__main__":
    unittest.main()
