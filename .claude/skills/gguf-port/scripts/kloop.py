#!/usr/bin/env python3
"""One turn of the kernel tuning loop: check, measure, compare with the best so far, log.

usage:
  kloop.py --ledger DIR --name "what this change is" --match SUBSTRING
           --check 'COMMAND' [--check 'COMMAND' ...]
           --bench 'COMMAND that writes {json}' [--reps 3] [--noise 0.02]
  kloop.py --ledger DIR --show

Runs every --check command (correctness and resource tests); if one fails the
change is logged as FAIL and nothing is measured, because a fast wrong kernel
is not a result. Then runs the --bench command --reps times ({json} is replaced
by a temporary path) and keeps the fastest time of every kernel whose name
contains --match. The bench JSON is the format bonsai-gpu's `bench --json`
writes: {"kernels": [{"name": ..., "n_tok": ..., "us": ...}]}.

The verdict compares the summed time of the matched kernels with the best KEEP
in the ledger:
  KEEP    faster by more than --noise (default 2%): commit it
  NOISE   within --noise either way: not a result; revert unless it simplifies
  REVERT  slower by more than --noise
The first run for a --match is the BASE. Nothing is committed or reverted for
you. The ledger (DIR/ledger.tsv) is the record of what was tried, including the
failures; quote it in the final report.

Example (in the bonsai-rs checkout):
  kloop.py --ledger target/kloop --name "q4k: 2 CTAs/SM" --match q4k_matvec \
    --check 'cargo test --release -p bonsai-gpu --test linear --test resources' \
    --bench 'cargo run --release -p bonsai-gpu --example bench -- --json {json}'
"""
import json, os, subprocess, sys, tempfile, time


def args_of(a, key):
    return [a[i + 1] for i, x in enumerate(a) if x == key and i + 1 < len(a)]


def load(path):
    rows = []
    if os.path.exists(path):
        for line in open(path).read().splitlines()[1:]:
            p = line.split("\t")
            if len(p) >= 6:
                rows.append({"when": p[0], "match": p[1], "verdict": p[2], "us": float(p[3]), "delta": p[4], "name": p[5], "detail": p[6] if len(p) > 6 else ""})
    return rows


def main():
    a = sys.argv[1:]
    one = lambda k, d: type(d)(args_of(a, k)[0]) if args_of(a, k) else d
    ledger_dir = one("--ledger", "")
    if not ledger_dir:
        raise SystemExit(__doc__)
    os.makedirs(ledger_dir, exist_ok=True)
    path = os.path.join(ledger_dir, "ledger.tsv")
    rows = load(path)
    if "--show" in a:
        print(f"{'when':19} {'match':18} {'verdict':7} {'sum us':>10} {'vs best':>8}  change")
        for r in rows:
            print(f"{r['when']:19} {r['match']:18} {r['verdict']:7} {r['us']:10.2f} {r['delta']:>8}  {r['name']}")
        return
    name, match, bench = one("--name", ""), one("--match", ""), one("--bench", "")
    if not (name and match and bench):
        raise SystemExit("need --name, --match and --bench")
    reps, noise = one("--reps", 3), one("--noise", 0.02)

    def log(verdict, us, delta, detail):
        new = not os.path.exists(path)
        with open(path, "a") as f:
            if new:
                f.write("when\tmatch\tverdict\tsum_us\tvs_best\tchange\tdetail\n")
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{match}\t{verdict}\t{us:.3f}\t{delta}\t{name}\t{detail}\n")

    for cmd in args_of(a, "--check"):
        print(f"check: {cmd}", flush=True)
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if r.returncode != 0:
            tail = "\n".join((r.stdout + r.stderr).splitlines()[-25:])
            print(tail)
            # the last line says why (a failed assertion, or a command that could not even start)
            last = ((r.stdout + r.stderr).strip().splitlines() or [""])[-1].replace("\t", " ")[:200]
            log("FAIL", 0.0, "-", f"check failed: {cmd} :: {last}")
            print("\nFAIL: a check failed; fix or revert before measuring")
            sys.exit(1)

    best = {}
    for i in range(reps):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as t:
            out = t.name
        r = subprocess.run(bench.replace("{json}", out), shell=True, capture_output=True, text=True)
        if r.returncode != 0:
            print("\n".join((r.stdout + r.stderr).splitlines()[-25:]))
            log("FAIL", 0.0, "-", "bench command failed")
            sys.exit(1)
        for k in json.load(open(out))["kernels"]:
            if match in k["name"]:
                key = f"{k['name']} @n_tok={k.get('n_tok', 1)}"
                best[key] = min(best.get(key, float("inf")), k["us"])
        os.unlink(out)
    if not best:
        raise SystemExit(f"no kernel name contains '{match}' in the bench output; add a bench entry for the new kernel first")
    total = sum(best.values())
    for k, v in sorted(best.items()):
        print(f"  {k:60} {v:10.2f} us")

    prior = [r["us"] for r in rows if r["match"] == match and r["verdict"] in ("BASE", "KEEP")]
    detail = "; ".join(f"{k}={v:.2f}" for k, v in sorted(best.items()))
    if not prior:
        log("BASE", total, "-", detail)
        print(f"\nBASE: {total:.2f} us (sum of {len(best)} measurements, best of {reps})")
        return
    ref = min(prior)
    d = total / ref - 1
    verdict = "KEEP" if d < -noise else "REVERT" if d > noise else "NOISE"
    log(verdict, total, f"{d * 100:+.1f}%", detail)
    print(f"\n{verdict}: {total:.2f} us vs best {ref:.2f} us ({d * 100:+.1f}%, noise band {noise * 100:.0f}%)")


if __name__ == "__main__":
    main()
