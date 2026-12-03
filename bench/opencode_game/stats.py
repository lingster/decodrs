"""Summarise one opencode game run from the server's timing lines.

usage: stats.py DIR   (DIR holds server-ts.log, start.ts, end.ts; see run.sh and tslog.py)
"""
import re
import sys
from pathlib import Path

LINE = re.compile(
    r"(\S+) slot print_timing: id\s+\d+ \| task (\d+) \|\s+"
    r"(prompt eval|eval|total) time =\s+([\d.]+) ms /\s+(\d+) tokens"
)


def load(path):
    reqs = {}
    for line in path.read_text(errors="replace").splitlines():
        m = LINE.match(line)
        if m:
            reqs.setdefault(int(m[2]), {"end": float(m[1])})[m[3]] = (float(m[4]), int(m[5]))
    return [r for r in reqs.values() if {"total", "eval", "prompt eval"} <= r.keys()]


def concurrency(reqs, t0, t1):
    """Seconds spent with k requests in flight (start = completion time - total time)."""
    events = []
    for r in reqs:
        events += [(r["end"] - r["total"][0] / 1000, 1), (r["end"], -1)]
    events.sort()
    hist, level, last = {}, 0, t0
    for t, d in events:
        hist[level] = hist.get(level, 0) + t - last
        last, level = t, level + d
    hist[0] = hist.get(0, 0) + t1 - last
    return hist


def median(xs):
    return sorted(xs)[len(xs) // 2] if xs else float("nan")


def main(d):
    d = Path(d)
    reqs = load(d / "server-ts.log")
    t0, t1 = float((d / "start.ts").read_text()), float((d / "end.ts").read_text())
    gen = sum(r["eval"][1] for r in reqs)
    prompt = sum(r["prompt eval"][1] for r in reqs)
    decode = sorted(r["eval"][1] / r["eval"][0] * 1000 for r in reqs if r["eval"][1] > 20)
    prefill = [r["prompt eval"][1] / r["prompt eval"][0] * 1000 for r in reqs if r["prompt eval"][1] > 500]
    hist = concurrency(reqs, t0, t1)
    print(f"requests {len(reqs)}  wall {t1 - t0:.0f} s")
    print(f"generated {gen}  prompt tokens evaluated {prompt}")
    print(f"largest completion {max(r['eval'][1] for r in reqs)} tokens")
    print(f"decode tok/s per request min/median/max {decode[0]:.1f} / {median(decode):.1f} / {decode[-1]:.1f}")
    print(f"prompt evaluation tok/s median {median(prefill):.0f} ({len(prefill)} requests over 500 tokens)")
    print(f"generated tok/s over the run {gen / (t1 - t0):.1f}")
    print("seconds with k requests in flight:", {k: round(v) for k, v in sorted(hist.items())})


if __name__ == "__main__":
    main(sys.argv[1])
