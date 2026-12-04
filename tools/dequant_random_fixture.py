#!/usr/bin/env python3
"""Random blocks of every format decodrs-gguf decodes for qwen4exp, with
llama.cpp gguf-py's dequantisation, for crates/decodrs-gguf/tests/dequant_gguf_py.rs.

usage: dequant_random_fixture.py GGUF_PY_DIR OUT.json

Block bytes are random except the f16 scale fields, which are set to finite
values so that every output is finite and exactly comparable.
"""
import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from gguf import quants  # noqa: E402
from gguf.constants import GGMLQuantizationType as T  # noqa: E402

# type -> byte offsets of f16 scale fields inside a block
CASES = {
    T.Q2_0: [0], T.Q4_0: [0], T.Q5_0: [0], T.IQ4_NL: [0],
    T.Q3_K: [108], T.Q5_K: [0, 2], T.IQ4_XS: [0],
    T.IQ2_S: [0], T.IQ3_XXS: [0], T.IQ3_S: [0],
}
rng = np.random.default_rng(4242)
res = []
for ty, scale_at in CASES.items():
    blk, nbytes = quants.GGML_QUANT_SIZES[ty]
    n_blocks = max(4, 1024 // blk)
    raw = rng.integers(0, 256, size=(n_blocks, nbytes), dtype=np.uint8)
    for b in range(n_blocks):
        for at in scale_at:
            d = np.float16(rng.uniform(-0.05, 0.05)).view(np.uint16)
            raw[b, at:at + 2] = np.frombuffer(np.uint16(d).tobytes(), dtype=np.uint8)
    w = quants.dequantize(raw, ty).astype(np.float32).reshape(-1)
    assert np.isfinite(w).all()
    res.append(dict(type=int(ty), name=ty.name, bytes=raw.tobytes().hex(),
                    values=[float(v) for v in w]))
    print(f"{ty.name:<8} {n_blocks} blocks of {blk}")
with open(sys.argv[2], "w") as f:
    json.dump(res, f)
