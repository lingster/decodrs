#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = ["loguru"]
# ///
"""Run the prompts' checks on saved answers (evals/README.md).

  uv run evals/check.py OUT_DIR

Model-written code runs under bubblewrap: no network, no home directory, a
read-only system, and time and memory limits. Writes results.jsonl. Needs
`bwrap`, and `rustc` on PATH for the Rust prompts.
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from loguru import logger

BLOCK = re.compile(r"^[ \t]*```[ \t]*(\w*)[^\n]*\n(.*?)^[ \t]*```", re.S | re.M)
NAMES = {"python": ("python", "py", "python3"), "rust": ("rust", "rs")}
LIMITS = "ulimit -v 4000000 -t 15 -f 200000; "


def candidates(row):
    """The blocks of the language, and what to try: all together, then each alone, last first."""
    code = [b for name, b in BLOCK.findall(row["answer"]) if name.lower() in NAMES[row["lang"]]]
    return code, (["\n".join(code)] if len(code) > 1 else []) + code[::-1]


def sandbox(cmd, work, extra=()):
    ro = [x for d in ("/usr", "/bin", "/lib", "/lib64", "/etc/alternatives", *extra) if os.path.exists(d) for x in ("--ro-bind", d, d)]
    bw = ["bwrap", *ro, "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--bind", str(work), "/work", "--chdir", "/work",
          "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/tmp"]
    try:
        r = subprocess.run([*bw, "bash", "-c", LIMITS + cmd], capture_output=True, text=True, errors="replace", timeout=60)
        return r.returncode == 0, (r.stderr + r.stdout)[-1500:]
    except subprocess.TimeoutExpired:
        return False, "timeout"


def python(code, test, work):
    (work / "a.py").write_text(code + "\n" + test)
    return sandbox("python3 a.py", work)


def rust(code, test, work):
    root = subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True, check=True).stdout.strip()
    (work / "a.rs").write_text(f"#![allow(warnings)]\n{code}\n#[test]\nfn eval_check() {{\n{test}\n}}\n")
    return sandbox(f"{root}/bin/rustc --edition 2021 --test a.rs -o a && ./a --exact eval_check", work, [root])


def check(row):
    if "test" not in row:
        return None, ""
    failed, size = "no code block", 0
    blocks, tries = candidates(row)
    for code in tries:
        with tempfile.TemporaryDirectory() as d:
            ok, log = {"python": python, "rust": rust}[row["lang"]](row.get("setup", "") + code, row["test"], Path(d))
        if ok:
            return True, ""
        # report the longest block on its own: joined blocks may only clash
        if code in blocks and len(code) > size:
            failed, size = log, len(code)
    return False, failed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", type=Path)
    a = p.parse_args()
    for tool in ("bwrap", "rustc"):
        if not shutil.which(tool):
            sys.exit(f"{tool} is not on PATH")
    rows = [json.loads(x) for x in (a.dir / "answers.jsonl").read_text().splitlines()]
    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(check, rows))
    score = defaultdict(list)
    with open(a.dir / "results.jsonl", "w") as f:
        for r, (ok, log) in zip(rows, out):
            f.write(json.dumps({"id": r["id"], "lang": r["lang"], "category": r["category"], "pass": ok, "finish": r["finish"], "log": log}) + "\n")
            if ok is not None:
                score[r["lang"]].append(ok)
            if ok is False:
                logger.warning("{} failed: {}", r["id"], log.strip()[-300:])
    for lang, v in score.items():
        logger.info("{}: {}/{} passed", lang, sum(v), len(v))


if __name__ == "__main__":
    main()
