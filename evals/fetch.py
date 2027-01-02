#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = ["loguru", "pyarrow"]
# ///
"""Write public coding benchmarks as prompts for generate.py (docs/sae-dataset.md).

  uv run evals/fetch.py OUT.jsonl

HumanEval (MIT), MBPP sanitized (CC-BY-4.0, Google Research) and the Rust
translations of both in MultiPL-E (MIT), at fixed revisions.
"""
import hashlib, io, json, re, sys, urllib.request
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from loguru import logger

HUMANEVAL = "openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"
MBPP = "google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
MULTIPLE = "nuprl/MultiPL-E", "28441b6024e71d4a1c1c0f6bf171c935cd5a43f2"
HELD_OUT = 10  # percent of problems


def rows(source, path):
    url = f"https://huggingface.co/datasets/{source[0]}/resolve/{source[1]}/{path}-00000-of-00001.parquet"
    with urllib.request.urlopen(url, timeout=120) as r:
        return pq.read_table(io.BytesIO(r.read())).to_pylist()


def item(lang, suite, problem, prompt, test):
    """`problem` names the task in every language, and decides the split."""
    h = int(hashlib.sha256(problem.encode()).hexdigest(), 16) % 100
    return {"id": f"{'rs' if lang == 'rust' else 'py'}-{problem}", "pair": problem, "lang": lang, "category": suite,
            "split": "held-out" if h < HELD_OUT else "train", "prompt": prompt, "test": test}


def python_humaneval():
    for r in rows(HUMANEVAL, "openai_humaneval/test"):
        n = r["task_id"].split("/")[1]
        prompt = f"Complete this Python function.\n\n```python\n{r['prompt'].strip()}\n```"
        row = item("python", "humaneval", f"humaneval-{n}", prompt, f"{r['test']}\ncheck({r['entry_point']})\n")
        # imports and helpers the answer may leave out
        yield row | {"setup": r["prompt"][: r["prompt"].rindex(f"def {r['entry_point']}")]}


def python_mbpp():
    for split in ("train", "validation", "test", "prompt"):
        for r in rows(MBPP, f"sanitized/{split}"):
            prompt = f"{r['prompt'].strip()}\n\nIt must pass this test:\n\n```python\n{r['test_list'][0]}\n```"
            yield item("python", "mbpp", f"mbpp-{r['task_id']}", prompt, "\n".join([*r["test_imports"], *r["test_list"]]))


def rust():
    for suite in ("humaneval", "mbpp"):
        for r in rows(MULTIPLE, f"{suite}-rs/test"):
            # the translation turned "python" into "rsthon"
            code = re.sub("rsthon", "Rust", r["prompt"], flags=re.I).strip()
            body = re.search(r"fn main\(\) \{\n(.*)\n\}", r["tests"], re.S).group(1)
            prompt = f"Complete this Rust function.\n\n```rust\n{code}\n    // ...\n}}\n```"
            yield item("rust", suite, f"{suite}-{r['name'].split('_')[1]}", prompt, body)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = [*python_humaneval(), *python_mbpp(), *rust()]
    assert len({r["id"] for r in out}) == len(out), "duplicate ids"
    path = Path(sys.argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    logger.info("{} prompts in {}: {}", len(out), path, dict(Counter((r["lang"], r["split"]) for r in out)))


if __name__ == "__main__":
    main()
