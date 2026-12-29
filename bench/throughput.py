#!/usr/bin/env python3
"""Aggregate-throughput benchmark for any OpenAI-compatible server (standard library only).

N streamed /v1/completions requests, either closed-loop with at most --concurrency in flight
or open-loop with Poisson arrivals at --rate requests per second.  Prompts are built from a
seeded mix of lengths out of common one-token English words, so every server sees the same
text; the real prompt length is whatever the server reports in `usage`.  Generation is
greedy with a fixed max_tokens and ignore_eos, so every server is asked for the same count.

  throughput.py URL --label NAME --out RUN.json [--n 256] [--concurrency 64 | --rate 20]
      [--seed 1] [--prompt-min 16 --prompt-max 512] [--gen-min 64 --gen-max 256]
      [--shared-prefix 1000] [--model ID] [--warmup 4]

Reported: aggregate generated tok/s (sum of generated tokens / wall time from first send to
last token), per-request decode tok/s (tokens-1 over first-to-last token), median and p95
time to first token, wall time, errors.
"""
import argparse, http.client, json, random, statistics, sys, threading, time, urllib.parse

WORDS = ("the of and to in is that it for as with was on be by at this have from or one had not but what all "
         "were when we there can an your which their said if do will each about how up out them then she many "
         "some so these would other into has more her two like him see time could no make than first been its "
         "who now people my made over did down only way find use may water long little very after words called "
         "just where most know get through back much before go good new write our used me man too any day same "
         "right look think also around another came come work three word must because does part even place well "
         "such here take why things help put years different away again off went old number great tell men say "
         "small every found still between name should home big give air line set own under read last never us "
         "left end along while might next sound below saw something thought both few those always show large "
         "often together asked house world going want school important until form food keep children feet land "
         "side without boy once animals life enough took sometimes four head above kind began almost live page "
         "got earth need far hand high year mother light country father let night picture being study second "
         "soon story since white ever paper hard near sentence better best across during today however sure").split()


def make_text(rng, n_tokens, tag):
    """About n_tokens tokens: a unique tag then random common words (one token each, with the space)."""
    return f"[{tag}]" + "".join(" " + rng.choice(WORDS) for _ in range(max(n_tokens - 4, 1)))


def build_requests(a):
    rng = random.Random(a.seed)
    prefix = make_text(random.Random(a.seed + 7), a.shared_prefix, "sys") + "\n\n" if a.shared_prefix else ""
    reqs = []
    for i in range(a.n):
        reqs.append({"id": i, "prompt": prefix + make_text(rng, rng.randint(a.prompt_min, a.prompt_max), f"r{i}"),
                     "max_tokens": rng.randint(a.gen_min, a.gen_max)})
    return reqs


def one_request(url, model, req):
    """Stream one completion; returns a result dict (never raises)."""
    u = urllib.parse.urlparse(url)
    res = {"id": req["id"], "max_tokens": req["max_tokens"], "error": None}
    t0 = time.perf_counter()
    conn = None
    try:
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600)
        body = {"model": model, "prompt": req["prompt"], "max_tokens": req["max_tokens"], "temperature": 0,
                "stream": True, "stream_options": {"include_usage": True}, "ignore_eos": True, "cache_prompt": True}
        conn.request("POST", u.path.rstrip("/") + "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {r.read()[:200]!r}")
        first = last = None
        chunks, usage = 0, None
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            d = json.loads(data)
            if d.get("error"):
                error = d["error"]
                raise RuntimeError(error.get("message", error) if isinstance(error, dict) else error)
            if d.get("usage"):
                usage = d["usage"]
            ch = d.get("choices") or []
            if ch and ch[0].get("text"):
                now = time.perf_counter()
                first = first or now
                last = now
                chunks += 1
        else:
            raise RuntimeError("stream ended without [DONE]")
        if first is None:
            raise RuntimeError("no tokens streamed")
        gen = (usage or {}).get("completion_tokens") or chunks
        res.update(ttft=first - t0, total=last - t0, gen=gen, prompt_tokens=(usage or {}).get("prompt_tokens"),
                   decode_tok_s=(gen - 1) / (last - first) if last > first and gen > 1 else None)
    except Exception as e:  # recorded, not fatal
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        if conn:
            conn.close()
    return res


def run_closed(a, reqs):
    results, lock, idx = [], threading.Lock(), [0]

    def worker():
        while True:
            with lock:
                if idx[0] >= len(reqs):
                    return
                r = reqs[idx[0]]; idx[0] += 1
            out = one_request(a.url, a.model, r)
            with lock:
                results.append(out)
    ts = [threading.Thread(target=worker) for _ in range(min(a.concurrency, len(reqs)))]
    [t.start() for t in ts]; [t.join() for t in ts]
    return results


def run_poisson(a, reqs):
    results, lock = [], threading.Lock()
    rng = random.Random(a.seed + 99)

    def go(r):
        out = one_request(a.url, a.model, r)
        with lock:
            results.append(out)
    ts, t0, at = [], time.perf_counter(), 0.0
    for r in reqs:
        at += rng.expovariate(a.rate)
        time.sleep(max(0, t0 + at - time.perf_counter()))
        t = threading.Thread(target=go, args=(r,)); t.start(); ts.append(t)
    [t.join() for t in ts]
    return results


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))] if xs else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url"); p.add_argument("--label", default="run"); p.add_argument("--out")
    p.add_argument("--model", default="default"); p.add_argument("--n", type=int, default=256)
    p.add_argument("--concurrency", type=int, default=64); p.add_argument("--rate", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--prompt-min", type=int, default=16); p.add_argument("--prompt-max", type=int, default=512)
    p.add_argument("--gen-min", type=int, default=64); p.add_argument("--gen-max", type=int, default=256)
    p.add_argument("--shared-prefix", type=int, default=0); p.add_argument("--warmup", type=int, default=4)
    a = p.parse_args()
    reqs = build_requests(a)
    for r in build_requests(argparse.Namespace(**{**vars(a), "n": a.warmup, "seed": a.seed + 1000}))[:a.warmup]:
        one_request(a.url, a.model, dict(r, max_tokens=8))  # warm-up (also loads the shared prefix once)
    t0 = time.perf_counter()
    results = run_poisson(a, reqs) if a.rate > 0 else run_closed(a, reqs)
    wall = time.perf_counter() - t0
    ok = [r for r in results if not r["error"]]
    gen = sum(r["gen"] for r in ok)
    ttft = [r["ttft"] for r in ok]
    dec = [r["decode_tok_s"] for r in ok if r["decode_tok_s"]]
    summary = {"label": a.label, "n": a.n, "concurrency": None if a.rate else a.concurrency, "rate": a.rate or None,
               "shared_prefix": a.shared_prefix, "seed": a.seed, "wall_s": wall, "errors": len(results) - len(ok),
               "generated_tokens": gen, "requested_tokens": sum(r["max_tokens"] for r in reqs),
               "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in ok), "aggregate_tok_s": gen / wall,
               "ttft_median_s": statistics.median(ttft) if ttft else None, "ttft_p95_s": pct(ttft, 0.95),
               "decode_tok_s_median": statistics.median(dec) if dec else None,
               "first_error": next((r["error"] for r in results if r["error"]), None)}
    print(json.dumps(summary, indent=1))
    if a.out:
        json.dump({"summary": summary, "args": vars(a), "results": sorted(results, key=lambda r: r["id"])},
                  open(a.out, "w"), indent=1)
    sys.exit(1 if summary["errors"] else 0)


if __name__ == "__main__":
    main()
