#!/usr/bin/env python3
"""Compare the decodrs-model CPU reference against a running reference llama-server.

Tokenises TEXT with the server (`POST /tokenize`, parse_special=true), asks it
for the top-20 logprobs of the next token (`POST /completion`, n_predict=1,
temperature=0, n_probs=20, cache_prompt=false), evaluates the same token ids
with the `cpu_eval` example and prints the differences.

    cargo build --release -p decodrs-model --example cpu_eval
    crates/decodrs-model/tools/compare_ref.py --model MODEL.gguf --text 'Hello'
    crates/decodrs-model/tools/compare_ref.py --model MODEL.gguf --file prompt.txt --stepwise
    crates/decodrs-model/tools/compare_ref.py --model MODEL.gguf --tokens 9419,11

Standard library only. Expect logprob differences around 1e-2 (more for
tokens deep in the tail): the reference quantises activations to 8 bits.
"""
import argparse
import json
import os
import subprocess
import urllib.request

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


def post(url, payload, timeout=3600):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.environ.get("DECODRS_MODEL"), help="GGUF path (default: $DECODRS_MODEL)")
    ap.add_argument("--url", default=os.environ.get("DECODRS_REF_URL", "http://127.0.0.1:8898"))
    ap.add_argument("--bin", default=os.path.join(REPO, "target", "release", "examples", "cpu_eval"))
    ap.add_argument("--numerics", choices=["exact", "ggml-cpu"], default="exact")
    ap.add_argument("--stepwise", action="store_true", help="feed tokens one at a time")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--file")
    src.add_argument("--tokens", help="comma separated token ids")
    args = ap.parse_args()
    if not args.model:
        ap.error("--model or $DECODRS_MODEL is required")

    if args.tokens:
        tokens = [int(t) for t in args.tokens.split(",")]
    else:
        text = args.text if args.text is not None else open(args.file).read()
        tokens = post(args.url + "/tokenize", {"content": text, "parse_special": True})["tokens"]

    ref = post(args.url + "/completion", {
        "prompt": tokens, "n_predict": 1, "temperature": 0, "n_probs": 20,
        "cache_prompt": False, "post_sampling_probs": False,
    })
    if ref["tokens_evaluated"] != len(tokens):
        raise SystemExit(f"server evaluated {ref['tokens_evaluated']} tokens, sent {len(tokens)} (BOS added?)")
    ref_top = [(t["id"], t["logprob"], t["token"]) for t in ref["completion_probabilities"][0]["top_logprobs"]]

    cmd = [args.bin, args.model, "--numerics", args.numerics, "--top", "5000"]
    if args.stepwise:
        cmd.append("--stepwise")
    cmd.append(",".join(map(str, tokens)))
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    mine = json.loads(out.stdout.strip().splitlines()[-1])
    logprob = {t["id"]: t["logprob"] for t in mine["top"]}
    mine_top = [t["id"] for t in mine["top"][:len(ref_top)]]

    print(f"{len(tokens)} tokens; reference {ref['timings']['prompt_ms'] / 1e3:.2f}s, cpu_eval {mine['seconds']:.2f}s "
          f"({args.numerics}{', stepwise' if args.stepwise else ''})")
    print(f"{'id':>7} {'token':<16} {'reference':>10} {'decodrs':>10} {'delta':>9}")
    deltas = []
    for tid, lp, text in ref_top:
        got = logprob.get(tid)
        if got is None:
            print(f"{tid:>7} {text!r:<16} {lp:>10.5f} {'(not in top 5000)':>20}")
            continue
        deltas.append(got - lp)
        print(f"{tid:>7} {text!r:<16} {lp:>10.5f} {got:>10.5f} {got - lp:>+9.5f}")
    overlap = len(set(t[0] for t in ref_top) & set(mine_top))
    print(f"argmax: reference {ref_top[0][0]}, decodrs {mine_top[0]} -> {'same' if ref_top[0][0] == mine_top[0] else 'DIFFERENT'}")
    print(f"top-{len(ref_top)} overlap {overlap}/{len(ref_top)}; "
          f"|dlogprob| mean {sum(map(abs, deltas)) / len(deltas):.5f} max {max(map(abs, deltas)):.5f}")


if __name__ == "__main__":
    main()
