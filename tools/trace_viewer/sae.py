"""The features of a sparse autoencoder (tools/sae/features.py) for the viewer. Needs numpy only."""
import json
import os

import numpy as np


class Features:
    def __init__(self, path, rec, open_shard, error):
        t = open_shard(os.path.join(path, "features.safetensors"))
        self.ids, self.values, self.r, self.error = t["ids"], t["values"], rec, error
        if len(self.ids) != rec.n:
            raise SystemExit(f"{path} has {len(self.ids)} tokens, the recording {rec.n}: made from another recording")
        with open(os.path.join(path, "features.json"), encoding="utf-8") as f:
            self.info = json.load(f)

    def check(self, feature):
        if not 0 <= feature < self.info["n_features"]:
            raise self.error(f"no feature {feature}")
        return feature

    def column(self, feature, a, b):
        """The feature's value on rows a..b, 0 where it is off."""
        on = np.asarray(self.ids[a:b]) == feature
        return (np.asarray(self.values[a:b], np.float32) * on).sum(1)

    def active(self, row):
        o = [[int(i), float(v)] for i, v in zip(self.ids[row], self.values[row]) if v > 0]
        return sorted(o, key=lambda x: -x[1])

    def lists(self):
        return {"n": self.info["n_features"], "lists": self.info["lists"]}

    def top(self, feature, k=30):
        """The strongest token of each of the k documents where the feature is strongest."""
        r = self.r
        x = np.concatenate([self.column(self.check(feature), a, b) for a, b in r.blocks()])
        best = [(a + int(x[a:b].argmax()), float(x[a:b].max())) for a, b in r.docs.values()]
        best = sorted((h for h in best if h[1] > 0), key=lambda h: -h[1])
        return {"share": float((x > 0).mean()), "docs": len(best), "hits": [r.hit(*h) for h in best[:k]]}
