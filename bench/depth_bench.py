#!/usr/bin/env python3
"""Decode speed at a given context depth against a running decodrs/llama-server.

Builds a non-repetitive prompt from source files (Rust/PTX/Python under a repo), trims it to a target
token count with the server's /tokenize, asks for a summary (greedy, cache_prompt false) and prints
the server's own timings for each run.

Usage: depth_bench.py URL REPO_DIR TARGET_TOKENS RUNS
"""
import json
import pathlib
import statistics
import sys
import urllib.request

# Folders a reader creates while following docs/qwen4-mtp-vs-sudoingx.md section 4: not part of the prompt.
SKIP = {"target", "hf", "models", "qwen4-35b-mtp", ".venv", ".git"}


def call(url, body, timeout=3600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def corpus(repo, chars):
    parts, n = [], 0
    for p in sorted(pathlib.Path(repo).rglob("*")):
        rel = p.relative_to(repo).parts
        if p.suffix not in (".rs", ".ptx", ".py") or not p.is_file() or rel[0] in SKIP:
            continue
        text = p.read_text(errors="replace")
        parts.append(f"// ===== {p.relative_to(repo)} =====\n{text}\n")
        n += len(text)
        if n > chars:
            break
    return "".join(parts)


def main():
    url, repo, target, runs = sys.argv[1].rstrip("/"), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    text = corpus(repo, target * 5)
    toks = call(url + "/tokenize", {"content": text})["tokens"]
    if len(toks) < target:
        sys.exit(f"corpus only {len(toks)} tokens")
    text = call(url + "/detokenize", {"tokens": toks[:target]})["content"]
    question = ("\n\nAbove is source code from one repository. Name five architectural patterns it uses, "
                "each with one sentence, then give a two-sentence summary.")
    body = {"messages": [{"role": "user", "content": text + question}], "max_tokens": 256,
            "temperature": 0, "top_k": 1, "cache_prompt": False, "stream": False}
    speeds = []
    for i in range(1, runs + 1):
        t = call(url + "/v1/chat/completions", body)["timings"]
        dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
        acc = f", drafts {da}/{dn} ({da / dn:.0%})" if dn else ""
        print(f"run {i}  prompt {t['prompt_n']} tok at {t['prompt_per_second']:.0f} tok/s, "
              f"decode {t['predicted_n']} tok at {t['predicted_per_second']:.1f} tok/s{acc}", flush=True)
        speeds.append(t["predicted_per_second"])
    print(f"median decode {statistics.median(speeds):.1f} tok/s over {runs} runs")


if __name__ == "__main__":
    main()
