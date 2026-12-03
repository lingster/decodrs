#!/usr/bin/env python3
"""Compare llama-eval-callback output with an `inkling_trace` dump.

usage: inkling_cb_compare.py CALLBACK.log TRACE_DIR [NAME_REGEX]

For every tensor that both sides have (`Qcur-5`, `l_out-30`, `result_norm`,
...), prints the values llama-eval-callback printed (first/last 3 along each
axis), the matching values of the trace, the largest relative difference among
them, and both sums.
"""
import os
import re
import sys

import numpy as np

log, trace = sys.argv[1], sys.argv[2]
pat = re.compile(sys.argv[3]) if len(sys.argv) > 3 else None
HEAD = re.compile(r"common_debug_cb_eval:\s+(\S+) = \(f32\)\s+\w+\(.*\) = \{(\d+), (\d+), (\d+), (\d+)\}")
N = 3


def printed(ne):
    """Indices (i0, i1, i2) in the order common_debug_print_tensor prints them."""
    def axis(n):
        return list(range(n)) if n <= 2 * N else list(range(N)) + list(range(n - N, n))
    return [(i0, i1, i2) for i2 in axis(ne[2]) for i1 in axis(ne[1]) for i0 in axis(ne[0])]


blocks = {}
lines = open(log, errors="replace").read().splitlines()
i = 0
while i < len(lines):
    m = HEAD.search(lines[i])
    if not m or m.group(1) in blocks:
        i += 1
        continue
    name, ne = m.group(1), [int(m.group(k)) for k in range(2, 6)]
    vals, s = [], None
    i += 1
    while i < len(lines) and "sum =" not in lines[i]:
        if "common_debug_cb_eval" in lines[i]:
            break
        vals += [float(x) for x in re.findall(r"-?\d+\.\d+|nan|-?inf", lines[i].split("I ", 1)[-1]) if "[" not in x]
        i += 1
    if i < len(lines) and "sum =" in lines[i]:
        s = float(lines[i].split("sum =")[1])
    blocks[name] = (ne, vals, s)

for name, (ne, vals, s) in blocks.items():
    f = os.path.join(trace, name + ".f32")
    if not os.path.exists(f) or (pat and not pat.search(name)):
        continue
    mine = np.fromfile(f, dtype=np.float32)
    n = ne[0] * ne[1] * ne[2] * ne[3]
    if mine.size != n:
        print(f"{name:<20} size {mine.size} vs ref {ne}")
        continue
    a = mine.reshape(ne[3], ne[2], ne[1], ne[0])[0]
    idx = printed(ne)
    ours = np.array([a[i2, i1, i0] for (i0, i1, i2) in idx])
    ref = np.array(vals[: len(idx)])
    if ref.size != ours.size:
        print(f"{name:<20} parsed {ref.size} values, expected {ours.size}")
        continue
    scale = max(np.abs(ref).max(), 1e-6)
    err = np.abs(ours - ref).max() / scale
    print(f"{name:<20} ne {ne[:3]} max|d|/max|ref| {err:.2e}  sum mine {mine.astype(np.float64).sum():12.4f} ref {s:12.4f}")
