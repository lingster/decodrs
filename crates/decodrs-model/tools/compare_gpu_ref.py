#!/usr/bin/env python3
"""Compare the decodrs-model GPU forward pass against a running reference llama-server.

Tokenises TEXT with the server (`POST /tokenize`, parse_special=true), lets
the server generate N tokens greedily with per-token top-20 logprobs
(`POST /completion`, n_predict=N, temperature=0, n_probs=20,
cache_prompt=false), runs the same token ids through the `gpu_eval` example
(`--tokens .. --gen N`) and prints the next-token logprob differences and
how far the two greedy continuations agree.

    cargo build --release -p decodrs-model --example gpu_eval
    crates/decodrs-model/tools/compare_gpu_ref.py --model MODEL.gguf --text 'Hello' --gen 60
    crates/decodrs-model/tools/compare_gpu_ref.py --model MODEL.gguf --chat 'What is the capital of France?'
    crates/decodrs-model/tools/compare_gpu_ref.py --model MODEL.gguf --tokens 9419,11 --stepwise

Standard library only. Expect next-token logprob differences around 1e-2
(more for tokens deep in the tail): the reference CPU backend quantises
activations to 8 bits. Greedy continuations therefore diverge wherever the
top two candidates are closer than that noise; the script reports the
reference's margin at the first difference.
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
    ap.add_argument("--bin", default=os.path.join(REPO, "target", "release", "examples", "gpu_eval"))
    ap.add_argument("--gen", type=int, default=1, help="tokens to generate greedily on both sides")
    ap.add_argument("--stepwise", action="store_true", help="feed the prompt one token at a time (exact f32 linears)")
    ap.add_argument("--n-ctx", type=int, default=4096)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--chat", help="user message; wrapped in the chat format with an empty think block")
    src.add_argument("--file")
    src.add_argument("--tokens", help="comma separated token ids")
    args = ap.parse_args()
    if not args.model:
        ap.error("--model or $DECODRS_MODEL is required")

    if args.tokens:
        tokens = [int(t) for t in args.tokens.split(",")]
    else:
        if args.chat is not None:
            text = f"<|im_start|>user\n{args.chat}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        else:
            text = args.text if args.text is not None else open(args.file).read()
        tokens = post(args.url + "/tokenize", {"content": text, "parse_special": True})["tokens"]

    ref = post(args.url + "/completion", {
        "prompt": tokens, "n_predict": args.gen, "temperature": 0, "n_probs": 20,
        "cache_prompt": False, "post_sampling_probs": False,
    })
    if ref["tokens_evaluated"] != len(tokens):
        raise SystemExit(f"server evaluated {ref['tokens_evaluated']} tokens, sent {len(tokens)} (BOS added?)")
    steps = ref["completion_probabilities"]
    ref_ids = [s["id"] for s in steps]
    ref_top = [(t["id"], t["logprob"], t["token"]) for t in steps[0]["top_logprobs"]]

    cmd = [args.bin, args.model, "--n-ctx", str(args.n_ctx), "--top", "5000", "--gen", str(args.gen)]
    if args.stepwise:
        cmd.append("--stepwise")
    cmd += ["--tokens", ",".join(map(str, tokens))]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"gpu_eval failed:\n{out.stdout}\n{out.stderr}")
    mine = json.loads(out.stdout.strip().splitlines()[-1])
    logprob = {t["id"]: t["logprob"] for t in mine["top"]}
    mine_top = [t["id"] for t in mine["top"][:len(ref_top)]]

    t = ref["timings"]
    print(f"{len(tokens)} prompt tokens; reference: prompt {t['prompt_ms'] / 1e3:.2f}s, "
          f"{t.get('predicted_per_second', 0):.1f} tok/s; gpu_eval prompt {mine['seconds']:.3f}s"
          f"{' (stepwise)' if args.stepwise else ''}")
    print(f"{'id':>7} {'token':<16} {'reference':>10} {'decodrs-gpu':>10} {'delta':>9}")
    deltas = []
    for tid, lp, text in ref_top:
        got = logprob.get(tid)
        if got is None:
            print(f"{tid:>7} {text!r:<16} {lp:>10.5f} {'(not in top 5000)':>20}")
            continue
        deltas.append(got - lp)
        print(f"{tid:>7} {text!r:<16} {lp:>10.5f} {got:>10.5f} {got - lp:>+9.5f}")
    overlap = len(set(t[0] for t in ref_top) & set(mine_top))
    print(f"argmax: reference {ref_top[0][0]}, decodrs-gpu {mine_top[0]} -> {'same' if ref_top[0][0] == mine_top[0] else 'DIFFERENT'}")
    print(f"top-{len(ref_top)} overlap {overlap}/{len(ref_top)}; "
          f"|dlogprob| mean {sum(map(abs, deltas)) / len(deltas):.5f} max {max(map(abs, deltas)):.5f}")

    if args.gen > 1:
        gen = mine["generated"]
        same = 0
        while same < min(len(gen), len(ref_ids)) and gen[same] == ref_ids[same]:
            same += 1
        print(f"greedy: reference generated {len(ref_ids)} tokens, decodrs-gpu {len(gen)}; first {same} identical")
        if same < min(len(gen), len(ref_ids)):
            top = steps[same]["top_logprobs"]
            alt = next((c for c in top if c["id"] == gen[same]), None)
            print(f"  first difference at step {same}: reference {ref_ids[same]} {top[0]['token']!r} "
                  f"(logprob {top[0]['logprob']:.4f}), decodrs-gpu {gen[same]}"
                  + (f" {alt['token']!r} (reference logprob {alt['logprob']:.4f}, margin {top[0]['logprob'] - alt['logprob']:.4f})"
                     if alt else " (not in the reference top-20)"))
        print("  reference :", repr(ref["content"]))
        text = next((l[6:] for l in out.stdout.splitlines() if l.startswith("text: ")), "")
        print("  decodrs-gpu:", text)


if __name__ == "__main__":
    main()
