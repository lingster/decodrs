#!/usr/bin/env python3
"""Same end-to-end speed test for any OpenAI-compatible server: decodrs-server,
llama.cpp's llama-server, or vLLM.

usage:
  bench_openai.py run URL --label NAME --out RUN.json [--text FILE] [--sizes 64,2048,8192]
                          [--gen 200] [--runs 3] [--model ID] [--salt S] [--no-warmup]
  bench_openai.py compare A.json B.json [C.json ...]

`run` times everything on the client from the response stream, so the three
servers are measured the same way:
  prefill tok/s = prompt tokens / time to the first streamed token
                  (includes computing that first token)
  decode  tok/s = (generated tokens - 1) / time from the first token to the last
Token counts come from the server's `usage`. Where the server also reports its
own timings (llama-server and decodrs-server do), they are stored next to the
client numbers. Each size runs `--runs` times; the median is reported.

Every prompt starts with a short tag, "[<salt>r<i>]" for repeat i, so that the
repeats inside one invocation cannot be answered from a prefix cache (vLLM
caches prefixes by default; llama-server is also told cache_prompt=false).
The tags are the same on every server, which keeps outputs comparable. If you
benchmark the same running vLLM server twice, restart it or pass a new
--salt (and use that salt for the servers you compare with).

Prompt sizes are in tokens of the text file. With a llama-style /tokenize
endpoint they are exact; otherwise the text is cut by a characters-per-token
ratio calibrated from one small request, and the real count is what `usage`
reports. Use the same --text file for every server.

`compare` prints the runs side by side and says where the generated text of
each run's first repeat first differs from the first file's (temperature is 0).
"""
import json, os, statistics, sys, time, urllib.request


def post(url, body, timeout=900):
    r = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def stream_chat(base, model, content, gen, llama):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": gen,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    if llama:
        body["cache_prompt"] = False
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    text, usage, timings = [], None, None
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            usage = ev.get("usage") or usage
            timings = ev.get("timings") or timings
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("reasoning_content") or d.get("reasoning") or "") + (d.get("content") or "")
                if piece:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    text.append(piece)
    if first is None or not usage:
        raise SystemExit("the server streamed no tokens or no usage; check that it supports stream_options.include_usage")
    n_p, n_g = usage["prompt_tokens"], usage["completion_tokens"]
    return {"prompt_tokens": n_p, "gen_tokens": n_g, "ttft_s": first - t0,
            "prefill_tok_s": n_p / (first - t0),
            "decode_tok_s": (n_g - 1) / (last - first) if n_g > 1 and last > first else 0.0,
            "server_timings": timings, "text": "".join(text)}


def cut_text(base, model, txt, sizes, llama):
    """Return one prompt body per size."""
    if llama:
        toks = post(base + "/tokenize", {"content": txt * (max(sizes) // max(len(txt) // 4, 1) + 2)})["tokens"]
        if len(toks) < max(sizes):
            raise SystemExit(f"text file gives only {len(toks)} tokens; need {max(sizes)}")
        return [post(base + "/detokenize", {"tokens": toks[:n]})["content"] for n in sizes]
    sample = txt[:4000]
    r = post(base + "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": sample}], "max_tokens": 1, "temperature": 0})
    cpt = len(sample) / max(r["usage"]["prompt_tokens"], 1)
    long = txt * (int(max(sizes) * cpt) // len(txt) + 2)
    return [long[: int(n * cpt)] for n in sizes]


def run(a):
    base = a[0].rstrip("/")
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    label, out = opt("--label", ""), opt("--out", "")
    if not label or not out:
        raise SystemExit("run needs --label and --out")
    text_file = opt("--text", "")
    if not text_file:
        raise SystemExit("run needs --text FILE (use the same file for every server, e.g. decodrs bench/prompt.md)")
    sizes = [int(s) for s in opt("--sizes", "64,2048,8192").split(",")]
    gen, runs, salt = opt("--gen", 200), opt("--runs", 3), opt("--salt", "")
    model = opt("--model", "")
    if not model:
        try:
            model = json.load(urllib.request.urlopen(base + "/v1/models", timeout=30))["data"][0]["id"]
        except Exception:
            model = "x"
    try:
        post(base + "/tokenize", {"content": "a"}, timeout=30)["tokens"]
        llama = True
    except Exception:
        llama = False
    txt = open(text_file).read()
    bodies = cut_text(base, model, txt, sizes, llama)
    ask = "\n\nSummarise the above in detail."
    if "--no-warmup" not in a:
        stream_chat(base, model, f"[{salt}w0] " + bodies[0] + ask, 16, llama)
    rows = []
    for size, body in zip(sizes, bodies):
        rs = [stream_chat(base, model, f"[{salt}r{i}] " + body + ask, gen, llama) for i in range(runs)]
        med = lambda k: statistics.median(r[k] for r in rs)
        row = {"size": size, "prompt_tokens": rs[0]["prompt_tokens"], "gen_tokens": rs[0]["gen_tokens"],
               "prefill_tok_s": med("prefill_tok_s"), "decode_tok_s": med("decode_tok_s"), "ttft_s": med("ttft_s"),
               "prefill_all": [r["prefill_tok_s"] for r in rs], "decode_all": [r["decode_tok_s"] for r in rs],
               "server_timings": rs[-1]["server_timings"], "texts": [r["text"] for r in rs]}
        rows.append(row)
        print(f"{label}: prompt {row['prompt_tokens']:6d} prefill {row['prefill_tok_s']:7.1f} tok/s | gen {row['gen_tokens']:4d} "
              f"decode {row['decode_tok_s']:6.1f} tok/s  (min-max decode {min(row['decode_all']):.1f}-{max(row['decode_all']):.1f})", flush=True)
    json.dump({"label": label, "url": base, "model": model, "exact_token_cut": llama, "gen": gen, "runs": runs,
               "text_file": os.path.abspath(text_file), "when": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows}, open(out, "w"), indent=1)
    print(f"wrote {out}")


def compare(files):
    runs = [json.load(open(f)) for f in files]
    ref = runs[0]
    print(f"{'server':28} {'prompt':>7} {'prefill tok/s':>14} {'decode tok/s':>13} {'vs ' + ref['label']:>22}  output")
    for r in runs:
        for i, row in enumerate(r["rows"]):
            base = ref["rows"][i] if i < len(ref["rows"]) else None
            rel = ""
            if base and r is not ref:
                rel = f"{row['prefill_tok_s'] / base['prefill_tok_s']:.2f}x / {row['decode_tok_s'] / base['decode_tok_s']:.2f}x"
            same = ""
            if base and r is not ref:
                if row["prompt_tokens"] != base["prompt_tokens"]:
                    same = f"prompt differs ({row['prompt_tokens']} vs {base['prompt_tokens']} tokens): not comparable"
                else:
                    x, y = row["texts"][0], base["texts"][0]
                    k = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), min(len(x), len(y)))
                    same = "identical" if x == y else f"differs at char {k} of {len(y)}"
            print(f"{r['label']:28} {row['prompt_tokens']:7d} {row['prefill_tok_s']:14.1f} {row['decode_tok_s']:13.1f} {rel:>22}  {same}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "run":
        run(sys.argv[2:])
    elif len(sys.argv) > 3 and sys.argv[1] == "compare":
        compare(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
