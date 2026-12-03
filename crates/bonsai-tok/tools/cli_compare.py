#!/usr/bin/env python3
"""Compare tokcheck output with the reference `llama-tokenize` binary (CPU only).
usage: cli_compare.py MODEL.gguf CORPUS_DIR OURS.tsv [LIMIT] [WORKERS]"""
import ast, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
model, corpus, ours_path = sys.argv[1:4]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
workers = int(sys.argv[5]) if len(sys.argv) > 5 else 8
BIN = "/data/cache/bonsai/ref/llama.cpp-up/build/bin"
env = dict(os.environ, LD_LIBRARY_PATH=BIN, CUDA_VISIBLE_DEVICES="")
ours = {}
for line in open(ours_path, encoding="utf-8"):
    name, ps, rt, ids = line.rstrip("\n").split("\t")
    ours[(name, int(ps))] = [int(x) for x in ids.split()]
keys = sorted(ours)[:limit]
def ref(key):
    name, ps = key
    cmd = [BIN + "/llama-tokenize", "-m", model, "-ngl", "0", "--ids", "--no-bos", "--no-escape",
           "-f", os.path.join(corpus, name + ".txt"), "--log-disable"] + ([] if ps else ["--no-parse-special"])
    out = subprocess.run(cmd, env=env, capture_output=True, text=True).stdout.strip().splitlines()
    return key, ast.literal_eval(out[-1]) if out else None
bad = 0
with ThreadPoolExecutor(workers) as ex:
    for key, r in ex.map(ref, keys):
        if r != ours[key]:
            bad += 1
            m = ours[key]
            i = next((j for j in range(min(len(r or []), len(m))) if r[j] != m[j]), min(len(r or []), len(m)))
            print("MISMATCH", key, "at", i, "ref", (r or [])[max(0, i-3):i+5], "ours", m[max(0, i-3):i+5])
print(f"compared {len(keys)} requests; mismatches={bad}")
