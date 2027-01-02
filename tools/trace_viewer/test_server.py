"""python3 -m unittest discover tools/trace_viewer   (synthetic recording with planted answers)"""
import json
import os
import struct
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from server import Api, BadRequest, Recording, handler

CODE = {"float16": "F16", "float32": "F32", "int32": "I32"}


def write_shard(path, tensors):
    head, at = {}, 0
    for k, v in tensors.items():
        head[k] = {"dtype": CODE[v.dtype.name], "shape": list(v.shape), "data_offsets": [at, at + v.nbytes]}
        at += v.nbytes
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(v.tobytes() for v in tensors.values()))


def synthetic(out, texts, layers=(10, 20, 30), width=64, n_expert=256, k=8, cut=0.6, seed=0):
    """Random activations for `texts` (lists of token strings), in two shards."""
    g = np.random.default_rng(seed)
    vocab = {t: i for i, t in enumerate(sorted({t for d in texts for t in d}))}
    emb = g.normal(size=(len(vocab), width))
    tok = np.array([vocab[t] for d in texts for t in d], np.int32)
    n = len(tok)
    cols = {"token": tok, "doc": np.repeat(np.arange(len(texts)), [len(d) for d in texts]).astype(np.int32), "pos": np.concatenate([np.arange(len(d)) for d in texts]).astype(np.int32)}
    x = emb[tok]
    for l in layers:
        x = x + g.normal(size=(n, width)) * 0.5
        cols[f"L{l}.hc_mixed_attn"] = x.astype(np.float16)
        pref = g.normal(size=(len(vocab), n_expert)) * 2 + g.normal(size=n_expert)
        logit = pref[tok] + g.normal(size=(n, n_expert)) * 0.3
        ids = np.argsort(-logit, axis=1)[:, :k]
        w = np.exp(np.take_along_axis(logit, ids, 1))
        cols[f"L{l}.moe_ids"] = ids.astype(np.int32)
        cols[f"L{l}.moe_wts"] = (w / w.sum(1, keepdims=True)).astype(np.float16)
    c = int(n * cut)
    for i, s in enumerate((slice(0, c), slice(c, n))):
        write_shard(os.path.join(out, f"acts-{i:05}.safetensors"), {name: np.ascontiguousarray(v[s]) for name, v in cols.items()})
    with open(os.path.join(out, "tokens.json"), "w") as f:
        json.dump({str(i): t for t, i in vocab.items()}, f)
    return cols


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cols = synthetic(cls.tmp.name, [["a", " b", " c", " d"] * 5, [" b", "<x>", " c"] * 4])
        cls.rec = Recording(cls.tmp.name)
        cls.api = Api(cls.rec)
        cls.x = cls.cols["L20.hc_mixed_attn"].astype(np.float32)
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), handler(cls.api))
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.tmp.cleanup()

    def get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.srv.server_port}{path}") as r:
            return json.load(r)

    def test_rows_across_the_shard_cut(self):
        self.assertEqual(self.rec.docs, {0: (0, 20), 1: (20, 32)})
        for a, b in ((0, 32), (18, 21), (19, 20), (5, 6)):  # the cut is at 19
            np.testing.assert_array_equal(self.rec.read(20, "hc_mixed_attn", a, b), self.x[a:b])

    def test_metrics(self):
        m = lambda **k: self.get("/api/metric?doc=1&layer=20&name=hc_mixed_attn&" + "&".join(f"{a}={b}" for a, b in k.items()))["values"]
        np.testing.assert_allclose(m(metric="norm"), np.linalg.norm(self.x[20:], axis=1), rtol=1e-5)
        np.testing.assert_allclose(m(metric="dim", dim=7), self.x[20:, 7])
        self.assertAlmostEqual(m(metric="cos", row=22)[2], 1, 5)
        e = np.array(m(metric="experts"))
        self.assertTrue(((e > 0.99) & (e < 8.01)).all())

    def test_layers(self):
        c = self.get("/api/layers?doc=0&name=hc_mixed_attn&metric=change")
        self.assertEqual(c["layers"], [20, 30])
        a, b = self.cols["L10.hc_mixed_attn"][3].astype(float), self.x[3].astype(float)
        self.assertAlmostEqual(c["values"][0][3], 1 - a @ b / np.linalg.norm(a) / np.linalg.norm(b), 4)

    def test_experts(self):
        ids = self.cols["L20.moe_ids"]
        u = self.get("/api/experts")["layers"][1]
        self.assertEqual(len(u["share"]), 256)
        np.testing.assert_allclose(u["share"], np.bincount(ids.ravel(), minlength=256) / 32)
        e = int(ids[21, 0])
        hits = self.get(f"/api/expert?layer=20&expert={e}")["hits"]
        self.assertEqual({h["row"] for h in hits}, set(np.flatnonzero((ids == e).any(1)).tolist()))
        v = [h["value"] for h in hits]
        self.assertEqual(v, sorted(v, reverse=True))

    def test_top_and_similar(self):
        for sign in (1, -1):
            h = self.get(f"/api/top?layer=20&name=hc_mixed_attn&dim=5&sign={sign}")["hits"][0]
            self.assertEqual(h["row"], int(np.argmax(self.x[:, 5] * sign)))
            self.assertAlmostEqual(h["value"], float(self.x[h["row"], 5]), 5)
        hits = self.get("/api/similar?row=21&layer=20&name=hc_mixed_attn")["hits"]
        self.assertNotIn(21, [h["row"] for h in hits])
        self.assertEqual({h["token"] for h in hits[:3]}, {"<x>"})
        self.assertEqual(hits[0]["doc"], 1)

    def test_bad_requests(self):
        for q in ("doc?doc=9", "token?row=99&layer=20&name=hc_mixed_attn", "top?layer=20&name=hc_mixed_attn&dim=64", "layers?x=1", "metric?doc=0&layer=11&name=hc_mixed_attn&metric=norm"):
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.get("/api/" + q)
            self.assertEqual(e.exception.code, 400)
            self.assertIn("error", json.load(e.exception))

    def test_features(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as s:
            synthetic(d, [["a", "b", "c"], ["a", "c"]])
            ids = np.array([[0, 1], [2, 1], [3, 0], [0, 2], [2, 3]], np.int32)
            val = np.array([[1, 2], [5, 0], [1, 4], [3, 1], [6, 0]], np.float16)
            write_shard(os.path.join(s, "features.safetensors"), {"ids": ids, "values": val})
            with open(os.path.join(s, "features.json"), "w") as f:
                json.dump({"n_features": 4, "lists": {"most used": [[0, 0.6]]}}, f)
            a = Api(Recording(d), s)
            self.assertTrue(a.meta()["sae"])
            r = a.feature(0)
            self.assertEqual([(h["row"], h["value"]) for h in r["hits"]], [(2, 4.0), (3, 3.0)])
            self.assertAlmostEqual(r["share"], 0.6)
            self.assertEqual(a.metric(0, 10, "hc_mixed_attn", "feature", 2)["values"], [0, 5, 0])
            self.assertEqual(a.token(1, 10, "hc_mixed_attn")["features"], [[2, 5.0]])
            with self.assertRaises(BadRequest):
                a.feature(4)
            with self.assertRaises(BadRequest):
                Api(Recording(d)).features()

    def test_previews_skip_a_shared_template(self):
        head = [f"<{i}>" for i in range(10)]
        for texts, want in (
            ([head + ["cat", "sat"], head + ["dog", "ran"]], ["catsat", "dogran"]),
            ([["the", "cat"], ["the", "dog"]], ["thecat", "thedog"]),
            ([head, head], ["<9>", "<9>"]),
        ):
            with tempfile.TemporaryDirectory() as d:
                synthetic(d, texts)
                self.assertEqual([x["preview"] for x in Api(Recording(d)).meta()["docs"]], want)


if __name__ == "__main__":
    unittest.main()
