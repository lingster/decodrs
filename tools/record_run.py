#!/usr/bin/env python3
"""Record a greedy generation from a llama-server-compatible server.

usage: record_run.py URL TEXT_FILE N_PROMPT_TOKENS OUT.json [MAX_TOKENS]

Builds the benchmark chat prompt (the first N tokens of TEXT_FILE repeated,
plus "Summarise the above in detail."), renders it with the server's chat
template, generates greedily from the token ids and writes
{"prompt": [ids], "gen": [ids], "timings": {...}}.
"""
import json, sys, urllib.request

U, path, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
max_tokens = int(sys.argv[5]) if len(sys.argv) > 5 else 200

def post(p, b):
    r = urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=900))

txt = open(path).read()
toks = post("/tokenize", {"content": txt * 3})["tokens"][:n]
msgs = [{"role": "user", "content": post("/detokenize", {"tokens": toks})["content"] + "\n\nSummarise the above in detail."}]
prompt = post("/apply-template", {"messages": msgs})["prompt"]
ptoks = post("/tokenize", {"content": prompt, "parse_special": True, "add_special": False})["tokens"]
d = post("/completion", {"prompt": ptoks, "n_predict": max_tokens, "temperature": 0, "cache_prompt": False, "return_tokens": True})
t = d["timings"]
json.dump({"prompt": ptoks, "gen": d["tokens"], "timings": t, "content": d["content"]}, open(out, "w"))
print(f"prompt {len(ptoks)} tokens, generated {len(d['tokens'])}, decode {t['predicted_per_second']:.1f} tok/s, "
      f"draft {t.get('draft_n_accepted')}/{t.get('draft_n')}")
