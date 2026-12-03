#!/usr/bin/env python3
"""End-to-end speed check through an OpenAI-compatible server (decodrs-server or llama-server).

usage: python3 bench/qbench.py http://127.0.0.1:8899 [prompt-text-file]

Sends three prompts cut from the same text (64, 2048 and 8192 tokens of it, plus a short
instruction), asks for 200 tokens at temperature 0 with the prompt cache off, and prints the
server's own timings. Keep the text file fixed (bench/prompt.md) so runs are comparable.
"""
import json, os, sys, urllib.request

U = sys.argv[1]
TEXT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt.md")

def post(p, b):
    r = urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))

txt = open(TEXT).read()
for nprompt in (64, 2048, 8192):
    toks = post("/tokenize", {"content": txt * 3})["tokens"][:nprompt]
    msgs = [{"role": "user", "content": post("/detokenize", {"tokens": toks})["content"] + "\n\nSummarise the above in detail."}]
    d = post("/v1/chat/completions", {"model": "x", "messages": msgs, "max_tokens": 200, "temperature": 0, "cache_prompt": False})
    t = d["timings"]
    extra = f" | draft {t['draft_n_accepted']}/{t['draft_n']}" if t.get("draft_n") else ""
    print(f"prompt {t['prompt_n']:6d} prefill {t['prompt_per_second']:7.1f} tok/s | gen {t['predicted_n']:4d} decode {t['predicted_per_second']:6.1f} tok/s{extra}", flush=True)
