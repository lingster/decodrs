#!/usr/bin/env python3
"""Cross-check decodrs-gguf's Q8_0 / Q4_K / Q6_K dequantisers on the real MTP
tensors against llama.cpp's gguf-py (numpy) implementation.

usage: check_dequant.py MODEL.gguf TENSOR_STATS_BINARY GGUF_PY_DIR [MAX_ROWS]

Runs the `tensor_stats` example for every blk.64 tensor that is not F32 and
compares sum, sum of squares, min, max and 32 sampled values.
"""
import json, subprocess, sys
import numpy as np

model, stats_bin, gguf_py = sys.argv[1], sys.argv[2], sys.argv[3]
max_rows = int(sys.argv[4]) if len(sys.argv) > 4 else 4096
sys.path.insert(0, gguf_py)
from gguf import quants, GGMLQuantizationType as T  # noqa: E402

NAMES = ["attn_k", "attn_v", "attn_output", "attn_q", "ffn_down", "ffn_gate", "ffn_up", "nextn.eh_proj", "nextn.embed_tokens"]
BLOCK = {8: (32, 34), 12: (256, 144), 14: (256, 210)}
bad = 0
for n in NAMES:
    name = f"blk.64.{n}.weight"
    st = json.loads(subprocess.check_output([stats_bin, model, name, str(max_rows)]))
    blk, nbytes = BLOCK[st["type"]]
    row_bytes = st["n_in"] // blk * nbytes
    with open(model, "rb") as f:
        f.seek(st["offset"])
        raw = np.frombuffer(f.read(row_bytes * st["rows"]), dtype=np.uint8)
    w = quants.dequantize(raw.reshape(st["rows"], row_bytes), T(st["type"])).astype(np.float32).reshape(-1)
    assert w.size == st["n"], (w.size, st["n"])
    ref = dict(sum=float(w.astype(np.float64).sum()), sumsq=float((w.astype(np.float64) ** 2).sum()), min=float(w.min()), max=float(w.max()))
    ok = True
    for k, v in ref.items():
        if abs(v - st[k]) > 1e-6 * max(1.0, abs(v)):
            ok = False
    worst = 0.0
    for i, v in st["samples"]:
        d = abs(float(w[i]) - v)
        worst = max(worst, d / max(abs(float(w[i])), 1e-12))
    if worst > 1e-6:
        ok = False
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {name:<36} type {st['type']:>2} rows {st['rows']:>6} rms {np.sqrt(ref['sumsq'] / w.size):.5f} "
          f"min {ref['min']:+.4f} max {ref['max']:+.4f} sample rel err {worst:.1e}")
sys.exit(1 if bad else 0)
