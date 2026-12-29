import importlib.util
from unittest import skipUnless
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from types import SimpleNamespace
import random

import numpy as np

from fieldlab.backend import GRAPH, META, build, load, neighbors, source, verify_local, search
from fieldlab.io import digest, write
from fieldlab.index_report import time_stats, accept
from fieldlab.index_trial import paired


class IndexTests(TestCase):
    def test_bad_rows_self_document_and_negative_sentinel(self):
        ids = ["d1", "d2", "d3", "d4"]
        trie = neighbors(ids, [99.0, 2.0, 2.0, 3.0], [-1, 0, 1, 2], "d3", 2)
        self.assertEqual(list(trie), ["d2", "d1"])
        with self.assertRaises(ValueError):
            neighbors(ids, [1.0, 2.0], [1, 1], None, 2)
        with self.assertRaises(ValueError):
            neighbors(ids, [1.0, 2.0], [0, -2], None, 1)
        with self.assertRaises(ValueError):
            neighbors(ids, [float("nan")], [0], None, 1)

    def test_graph_binding(self):
        with TemporaryDirectory() as path:
            folder = Path(path)
            ids = ["A", "B"]
            for item in ("bm25-full.npz", "bge-full.npy", GRAPH):
                (folder / item).write_bytes(b"fixture")
            write(folder / META, dict(graph=digest(folder / GRAPH), source=source(folder, ids)))
            self.assertEqual(verify_local(folder, ids)["source"]["rows"], 2)
            with self.assertRaises(ValueError):
                verify_local(folder, ids[::-1])
            for item in ("bm25-full.npz", "bge-full.npy", GRAPH):
                (folder / item).write_bytes(b"replacement")
                with self.assertRaises(ValueError):
                    verify_local(folder, ids)
                (folder / item).write_bytes(b"fixture")

    def test_independent_work_per_arm(self):
        obs = []

        def retrieve(texts, excluded):
            obs.append((texts, excluded, engine.data.index))
            return [(list(map(str, range(20))), None)]

        engine = SimpleNamespace(data=SimpleNamespace(), retrieve=retrieve)
        row = paired(engine, {"flat": 1, "hnsw": 2}, "q", "self", random.Random(42))
        self.assertEqual({v[2] for v in obs}, {1, 2})
        self.assertEqual(len(obs), 2)
        self.assertEqual(obs[0][0], obs[1][0])
        row["hnsw"]["ms"], row["flat"]["ms"] = 3.0, 5.0
        t = time_stats([row])
        self.assertEqual(t["overlap20"], 1.0)
        ci = {"ndcg10": {"interval": [-0.00099, 0.0001]}, "hit20": {"interval": [0.0, 0.0]}}
        self.assertTrue(accept(t, ci, 0.001))
        ci["hit20"]["interval"][0] = -0.001
        self.assertFalse(accept(t, ci, 0.001))
        ci["hit20"]["interval"][0] = 0.0
        t["hnsw"]["p50"] = 5.0
        self.assertFalse(accept(t, ci, 0.001))

    @skipUnless(importlib.util.find_spec("faiss"), "Requires optional FAISS")
    def test_disk_roundtrip(self):
        with TemporaryDirectory() as path:
            folder = Path(path)
            x = np.random.default_rng(42).normal(size=(130, 384)).astype("float32")
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            ids = list(map(str, range(len(x))))
            np.save(folder / "bge-full.npy", x)
            (folder / "bm25-full.npz").write_bytes(b"postings")
            build(folder, ids, x)
            orders = []
            for name in ("flat", "hnsw"):
                index = load(folder, ids, x, name)
                (found,) = search(index, ids, x[:1], ["0"])
                self.assertNotIn("0", found)
                self.assertEqual(len(found), 100)
                orders.append(list(found))
            self.assertEqual(orders[0], orders[1])
