#!/usr/bin/env python3
"""Reference statistics of dequantised Inkling-2 tensors, from llama.cpp's
gguf-py (numpy), for crates/decodrs-model/tests/inkling_dequant.rs.

usage: inkling_dequant_fixture.py MODEL.gguf GGUF_PY_DIR OUT.json

For each (tensor, first row, row count) below it dequantises those rows with
gguf-py and records the f64 sum, sum of squares, min, max and 256 values at
fixed pseudo-random indices. The Rust test decodes the same rows with the
CPU reference's own row decoder (`inkling::mat::Mat`) and compares.
"""
import json
import sys

import numpy as np

model, gguf_py, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, gguf_py)
from gguf import GGUFReader, quants  # noqa: E402

# (name, first row, rows); a row is dims[0] weights, experts are stacked rows
CASES = [
    ("token_embd.weight", 0, 2048),
    ("token_embd.weight", 199000, 2024),  # past the unpadded vocabulary too
    ("output.weight", 100000, 1024),
    ("blk.0.attn_q.weight", 0, 3072),
    ("blk.5.attn_rel.weight", 0, 384),
    ("blk.5.attn_k_conv_proj.weight", 0, 32),
    ("blk.11.attn_sink_proj.weight", 0, 24),
    ("blk.0.ffn_gate_up_exps.weight", 0, 4608),  # NVFP4, experts 0-1
    ("blk.0.ffn_gate_up_exps.weight", 2304 * 127, 2304),  # NVFP4, expert 127
    ("blk.13.ffn_down_exps.weight", 2304 * 64, 2304),  # NVFP4, expert 64
    ("blk.21.ffn_gate_up_exps.weight", 2304 * 5, 2304),  # Q8_0 experts
    ("blk.23.ffn_down_exps.weight", 2304 * 127, 2304),  # Q8_0 experts
]

r = GGUFReader(model)
by_name = {t.name: t for t in r.tensors}
res = []
for name, row0, rows in CASES:
    t = by_name[name]
    n_in = int(t.shape[0])
    blk, nbytes = quants.GGML_QUANT_SIZES[t.tensor_type]
    row_bytes = n_in // blk * nbytes
    raw = np.asarray(t.data).reshape(-1).view(np.uint8)
    raw = raw[row0 * row_bytes:(row0 + rows) * row_bytes].reshape(rows, row_bytes)
    w = quants.dequantize(raw, t.tensor_type).astype(np.float32).reshape(-1)
    assert w.size == rows * n_in, (name, w.size)
    rng = np.random.default_rng(12345)
    idx = rng.integers(0, w.size, 256)
    w64 = w.astype(np.float64)
    res.append(dict(name=name, type=int(t.tensor_type), row0=row0, rows=rows, n_in=n_in,
                    sum=float(w64.sum()), sumsq=float((w64 ** 2).sum()),
                    min=float(w.min()), max=float(w.max()),
                    samples=[[int(i), float(w[i])] for i in idx]))
    print(f"{name:<34} type {int(t.tensor_type):>2} rows {row0}..{row0 + rows} rms {np.sqrt(res[-1]['sumsq'] / w.size):.5f}")
with open(out, "w") as f:
    json.dump(res, f, indent=0)
