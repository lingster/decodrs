#!/usr/bin/env python3
"""Reference statistics of dequantised qwen4exp tensors, from llama.cpp's
gguf-py (numpy), for crates/decodrs-model/tests/qwen4_dequant.rs.

usage: qwen4_dequant_fixture.py FIRST_SHARD.gguf GGUF_PY_DIR OUT.json

For every ggml type in the file (both shards) it takes the first tensor of
that type and dequantises a slice of rows at its start and, for a 3-D expert
tensor, a slice inside the last expert; for the n-gram table also slices at
two head offsets. It records the f64 sum, sum of squares, min, max and 256
values at fixed pseudo-random indices (method of tools/inkling_dequant_fixture.py).
"""
import json
import re
import sys

import numpy as np

first, gguf_py, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, gguf_py)
from gguf import GGUFReader, quants  # noqa: E402

readers = [GGUFReader(first)]
n_split = int(readers[0].fields["split.count"].contents()) if "split.count" in readers[0].fields else 1
for no in range(2, n_split + 1):
    readers.append(GGUFReader(re.sub(r"-00001-of-(\d{5})\.gguf$", lambda m: f"-{no:05d}-of-{m.group(1)}.gguf", first)))

tensors = [t for r in readers for t in r.tensors]
by_type = {}
for t in tensors:
    if len(t.shape) >= 2 and int(t.shape[1]) > 1:
        by_type.setdefault(int(t.tensor_type), t)
cases = []
for ty, t in sorted(by_type.items()):
    n_rows = int(np.prod([int(d) for d in t.shape[1:]]))
    rows = min(256, n_rows)
    cases.append((t, 0, rows))
    if len(t.shape) == 3:
        per = int(t.shape[1])
        cases.append((t, per * (int(t.shape[2]) - 1) + per // 2 - rows // 2, rows))
    elif n_rows > 4 * rows:
        cases.append((t, n_rows - rows, rows))
table = next((t for t in tensors if t.name == "per_layer_token_embd.weight"), None)
if table is not None:
    # the second and the last n-gram head (20000003 and 300001275 on Flash-Next)
    offs = [int(x) for x in readers[0].fields["qwen4exp.ple.head_offsets"].contents()]
    for off in (offs[1], offs[-1]):
        cases.append((table, off, 64))

res = []
for t, row0, rows in cases:
    n_in = int(t.shape[0])
    blk, nbytes = quants.GGML_QUANT_SIZES[t.tensor_type]
    row_bytes = n_in // blk * nbytes
    raw = np.asarray(t.data).reshape(-1).view(np.uint8)
    raw = raw[row0 * row_bytes:(row0 + rows) * row_bytes].reshape(rows, row_bytes)
    w = quants.dequantize(raw, t.tensor_type).astype(np.float32).reshape(-1)
    assert w.size == rows * n_in, (t.name, w.size)
    rng = np.random.default_rng(12345)
    idx = rng.integers(0, w.size, 256)
    w64 = w.astype(np.float64)
    res.append(dict(name=t.name, type=int(t.tensor_type), row0=int(row0), rows=rows, n_in=n_in,
                    sum=float(w64.sum()), sumsq=float((w64 ** 2).sum()),
                    min=float(w.min()), max=float(w.max()),
                    samples=[[int(i), float(w[i])] for i in idx]))
    print(f"{t.name:<36} {t.tensor_type.name:<8} rows {row0}..{row0 + rows} rms {np.sqrt(res[-1]['sumsq'] / w.size):.5f}")
with open(out, "w") as f:
    json.dump(res, f, indent=0)
