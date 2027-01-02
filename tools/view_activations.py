#!/usr/bin/env python3
"""View shards written by the q4_record example (needs: pip install numpy safetensors).

  view_activations.py OUT_DIR                     tensors, shapes, activation norms
  view_activations.py OUT_DIR --doc 0             per token: norm and experts of every recorded block
  view_activations.py OUT_DIR --experts           most used experts per block
"""
import argparse, collections, glob, os
import numpy as np
from safetensors import safe_open

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("dir")
p.add_argument("--doc", type=int)
p.add_argument("--experts", action="store_true")
a = p.parse_args()
files = sorted(glob.glob(os.path.join(a.dir, "acts-*.safetensors")))
if not files:
    raise SystemExit(f"no acts-*.safetensors in {a.dir}")
used = collections.defaultdict(collections.Counter)
for path in files:
    with safe_open(path, "np") as f:
        names = sorted((k for k in f.keys() if k[0] == "L"), key=lambda k: (int(k[1:].split(".")[0]), k))
        if a.experts:
            for k in names:
                if k.endswith("moe_ids"):
                    used[k].update(f.get_tensor(k).ravel().tolist())
        elif a.doc is None:
            print(f"{os.path.basename(path)}: {len(f.get_tensor('token'))} tokens")
            for k in names:
                x = f.get_tensor(k)
                norm = "" if k.endswith("moe_ids") else f"  mean norm {np.linalg.norm(x.astype(np.float32), axis=1).mean():.3f}"
                print(f"  {k:24} {x.dtype} {x.shape}{norm}")
        else:
            rows = np.flatnonzero(f.get_tensor("doc") == a.doc)
            if not len(rows):
                continue
            tok, pos = f.get_tensor("token"), f.get_tensor("pos")
            t = {k: f.get_tensor(k)[rows] for k in names}
            for i, r in enumerate(rows):
                cells = [f"{k}={' '.join(map(str, x[i]))}" if k.endswith("moe_ids") else f"|{k}|={np.linalg.norm(x[i].astype(np.float32)):.2f}"
                         for k, x in t.items() if not k.endswith("moe_wts")]
                print(f"pos {pos[r]:5} token {tok[r]:6}  " + "  ".join(cells))
for k, c in used.items():
    n = sum(c.values())
    print(f"{k}: " + ", ".join(f"{e} ({100 * m / n:.1f}%)" for e, m in c.most_common(10)))
