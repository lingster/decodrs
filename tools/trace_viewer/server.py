#!/usr/bin/env python3
"""Browse activations recorded by the q4_record example. Needs numpy only.

  python3 tools/trace_viewer/server.py OUT_DIR [--sae SAE_DIR] [--port 8090]

Listens on 127.0.0.1. From another machine: ssh -L 8090:127.0.0.1:8090 SERVER
"""
import argparse
import functools
import glob
import json
import os
import struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlparse

import numpy as np

from sae import Features

DTYPES = {"F16": "<f2", "F32": "<f4", "I32": "<i4"}
BLOCK = 8192  # rows read at a time in a scan over the whole recording


def open_shard(path):
    """name -> memory-mapped array."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    head.pop("__metadata__", None)
    return {k: np.memmap(path, DTYPES[v["dtype"]], "r", 8 + n + v["data_offsets"][0], tuple(v["shape"])) for k, v in head.items()}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class BadRequest(Exception):
    pass


class Recording:
    """All shards of one directory as one table of rows (tokens)."""

    def __init__(self, path):
        files = sorted(glob.glob(os.path.join(path, "acts-*.safetensors")))
        if not files:
            raise SystemExit(f"no acts-*.safetensors in {path}")
        self.shards = [open_shard(f) for f in files]
        self.start = np.cumsum([0] + [len(s["token"]) for s in self.shards])
        self.token, self.doc, self.pos = (np.concatenate([s[k] for s in self.shards]) for k in ("token", "doc", "pos"))
        self.n = len(self.token)
        edges = np.flatnonzero(np.diff(self.doc)) + 1
        self.docs = {int(self.doc[a]): (int(a), int(b)) for a, b in zip([0, *edges], [*edges, self.n])}
        self.points = {}  # name -> {layer: width}
        for k, v in self.shards[0].items():
            if k[0] == "L" and "." in k:
                layer, name = k[1:].split(".", 1)
                self.points.setdefault(name, {})[int(layer)] = v.shape[1]
        names = os.path.join(path, "tokens.json")
        self.text = {}
        if os.path.exists(names):
            with open(names, encoding="utf-8") as f:
                self.text = json.load(f)

    def layers(self, name):
        return sorted(self.points.get(name, {}))

    def read(self, layer, name, a, b):
        if layer not in self.points.get(name, {}):
            raise BadRequest(f"L{layer}.{name} was not recorded")
        out = [s[f"L{layer}.{name}"][max(a - o, 0) : b - o] for s, o in zip(self.shards, self.start) if a < o + len(s["token"]) and b > o]
        x = np.concatenate(out)
        return x if x.dtype == np.int32 else x.astype(np.float32)

    def blocks(self):
        return ((a, min(a + BLOCK, self.n)) for a in range(0, self.n, BLOCK))

    def tok(self, row):
        t = int(self.token[row])
        return self.text.get(str(t), f"[{t}]")

    def span(self, doc):
        if doc not in self.docs:
            raise BadRequest(f"no document {doc}")
        return self.docs[doc]

    def shared_prefix(self):
        """Tokens every document starts with (a chat template), 0 if only a few."""
        spans = list(self.docs.values())
        if len(spans) < 2:
            return 0
        head = self.token[slice(*spans[0])]
        n = min(b - a for a, b in spans) - 1
        for a, _ in spans[1:]:
            n = min(n, next(iter(np.flatnonzero(self.token[a : a + n] != head[:n])), n))
        return int(n) if n >= 8 else 0

    def check_row(self, row):
        if not 0 <= row < self.n:
            raise BadRequest(f"no row {row}")
        return row

    def hit(self, row, value):
        a, b = self.docs[int(self.doc[row])]
        cut = lambda lo, hi: "".join(self.tok(r) for r in range(max(lo, a), min(hi, b)))
        return {"row": int(row), "doc": int(self.doc[row]), "pos": int(self.pos[row]), "value": float(value), "before": cut(row - 12, row), "token": self.tok(row), "after": cut(row + 1, row + 9)}

    def best(self, score, k, skip=None):
        """The k rows with the highest score(a, b) over the whole recording."""
        rows, vals = np.empty(0, int), np.empty(0, np.float32)
        for a, b in self.blocks():
            v = score(a, b)
            rows, vals = np.concatenate([rows, np.arange(a, b)]), np.concatenate([vals, v])
            keep = np.flatnonzero(np.isfinite(vals) & (rows != skip))
            keep = keep[np.argsort(-vals[keep], kind="stable")[:k]]
            rows, vals = rows[keep], vals[keep]
        return list(zip(rows.tolist(), vals.tolist()))


class Api:
    def __init__(self, rec, sae=None):
        self.r = rec
        self.sae = Features(sae, rec, open_shard, BadRequest) if sae else None

    def need_sae(self):
        if not self.sae:
            raise BadRequest("start the viewer with --sae to see features")
        return self.sae

    def features(self):
        return self.need_sae().lists()

    def feature(self, feature):
        return self.need_sae().top(feature)

    def meta(self):
        r, skip = self.r, self.r.shared_prefix()
        docs = [{"doc": d, "n": b - a, "preview": "".join(r.tok(i) for i in range(a + skip, min(b, a + skip + 14)))} for d, (a, b) in list(r.docs.items())[:5000]]
        return {"rows": r.n, "n_docs": len(r.docs), "docs": docs, "points": {n: {str(l): w for l, w in sorted(v.items())} for n, v in r.points.items()}, "text": bool(r.text), "sae": bool(self.sae)}

    def doc(self, doc):
        a, b = self.r.span(doc)
        return {"start": a, "tokens": [self.r.tok(i) for i in range(a, b)], "pos": self.r.pos[a:b].tolist()}

    def metric(self, doc, layer, name, metric, dim=0, row=-1):
        """One number per token of a document."""
        r, (a, b) = self.r, self.r.span(doc)
        if metric == "experts":  # effective number of experts: exp(entropy of the weights)
            w = r.read(layer, "moe_wts", a, b)
            return {"values": np.exp(-(w * np.log(np.maximum(w, 1e-12))).sum(1)).tolist()}
        if metric == "feature":
            return {"values": self.need_sae().column(self.sae.check(dim), a, b).tolist()}
        x = r.read(layer, name, a, b)
        if metric == "norm":
            v = np.linalg.norm(x, axis=1)
        elif metric == "dim":
            v = x[:, self.dim(layer, name, dim)]
        elif metric == "cos":
            r.check_row(row)
            v = unit(x) @ unit(r.read(layer, name, row, row + 1))[0]
        else:
            raise BadRequest(f"unknown metric {metric}")
        return {"values": v.tolist()}

    def dim(self, layer, name, dim):
        w = self.r.points.get(name, {}).get(layer, 0)
        if not 0 <= dim < w:
            raise BadRequest(f"L{layer}.{name} has dimensions 0 to {w - 1}")
        return dim

    def layers(self, doc, name, metric):
        """[layer][token]: the norm, or how far the direction turned since the layer before."""
        r, (a, b) = self.r, self.r.span(doc)
        out, used, prev = [], [], None
        for l in r.layers(name):
            x = r.read(l, name, a, b)
            if metric == "norm":
                out.append(np.linalg.norm(x, axis=1).tolist())
                used.append(l)
            else:
                x = unit(x)
                if prev is not None:
                    out.append((1 - (x * prev).sum(1)).tolist())
                    used.append(l)
                prev = x
        return {"layers": used, "values": out}

    @functools.lru_cache(maxsize=64)
    def experts(self, doc=-1):
        """Per layer: the share of tokens that used each expert."""
        r = self.r
        spans = list(r.blocks()) if doc < 0 else [r.span(doc)]
        n = sum(b - a for a, b in spans)
        counts = {l: sum((np.bincount(r.read(l, "moe_ids", a, b).ravel(), minlength=1024) for a, b in spans), np.zeros(1024, int)) for l in r.layers("moe_ids")}
        top = max((int(np.flatnonzero(c).max()) + 1 for c in counts.values()), default=0)
        width = next((w for w in (8, 64, 128, 256, 512) if w >= top), 1024)
        rows = []
        for l, c in counts.items():
            p = c[c > 0] / c.sum()
            rows.append({"layer": l, "share": (c[:width] / n).tolist(), "used": int((c > 0).sum()), "effective": float(np.exp(-(p * np.log(p)).sum()))})
        return {"tokens": n, "layers": rows}

    def expert(self, layer, expert):
        """The tokens that gave an expert the most weight."""
        r = self.r

        def score(a, b):
            on = r.read(layer, "moe_ids", a, b) == expert
            w = r.read(layer, "moe_wts", a, b) if layer in r.points.get("moe_wts", {}) else on.astype(np.float32)
            return np.where(on.any(1), (w * on).sum(1), -np.inf)

        return {"hits": [r.hit(*h) for h in r.best(score, 40)]}

    def top(self, layer, name, dim, sign=1):
        r, dim = self.r, self.dim(layer, name, dim)
        return {"hits": [r.hit(i, v * sign) for i, v in r.best(lambda a, b: r.read(layer, name, a, b)[:, dim] * sign, 40)]}

    def similar(self, row, layer, name):
        r = self.r
        q = unit(r.read(layer, name, r.check_row(row), row + 1))[0]
        return {"hits": [r.hit(*h) for h in r.best(lambda a, b: unit(r.read(layer, name, a, b)) @ q, 40, skip=row)]}

    def token(self, row, layer, name):
        r = self.r
        r.check_row(row)
        routes = []
        for l in r.layers("moe_ids"):
            ids = r.read(l, "moe_ids", row, row + 1)[0].tolist()
            w = r.read(l, "moe_wts", row, row + 1)[0].tolist() if l in r.points.get("moe_wts", {}) else None
            routes.append({"layer": l, "ids": ids, "weights": w})
        x = r.read(layer, name, row, row + 1)[0]
        top = np.argsort(-np.abs(x))[:12]
        return {"hit": r.hit(row, np.linalg.norm(x)), "id": int(r.token[row]), "routes": routes, "dims": [[int(i), float(x[i])] for i in top], "features": self.sae.active(row) if self.sae else []}


ROUTES = ("meta", "doc", "metric", "layers", "experts", "expert", "top", "similar", "token", "features", "feature")
TEXT = ("name", "metric")


def handler(api):
    page = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body, kind):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                with open(page, "rb") as f:
                    return self.reply(200, f.read(), "text/html; charset=utf-8")
            route = u.path.removeprefix("/api/")
            if not u.path.startswith("/api/") or route not in ROUTES:
                return self.reply(404, b'{"error": "not found"}', "application/json")
            try:
                args = {k: v if k in TEXT else int(v) for k, v in parse_qsl(u.query)}
                code, out = 200, getattr(api, route)(**args)
            except (BadRequest, TypeError, ValueError) as e:
                code, out = 400, {"error": str(e)}
            self.reply(code, json.dumps(out).encode(), "application/json")

        def log_message(self, *_):
            pass

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir")
    p.add_argument("--sae", help="output of tools/sae/features.py for this recording")
    p.add_argument("--port", type=int, default=8090)
    a = p.parse_args()
    rec = Recording(a.dir)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(Api(rec, a.sae)))
    print(f"{rec.n} tokens in {len(rec.docs)} documents: http://127.0.0.1:{srv.server_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
