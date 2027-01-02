#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = ["loguru"]
# ///
"""Ask a server every coding prompt and save the answers (evals/README.md).

  uv run evals/generate.py OUT_DIR [--url http://127.0.0.1:8080] [--max-tokens 12288]

Writes answers.jsonl for check.py. A server with /apply-template and /tokenize
(decodrs-server, llama-server) also gives docs.jsonl for q4_record: the token
ids of the templated prompt and the answer. Use --chat for any other
OpenAI-compatible server; it writes answers.jsonl only. Answers are saved as
they arrive, so a stopped run continues where it was when started again.
"""
import argparse, json, os, tomllib, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from loguru import logger

HERE = Path(__file__).resolve().parent


def prompts(args):
    if args.prompts:
        yield from map(json.loads, args.prompts.read_text().splitlines())
        return
    for path in sorted((HERE / args.suite).glob("*.toml")):
        for p in tomllib.loads(path.read_text())["prompt"]:
            yield {"lang": path.stem, **p}


class Server:
    def __init__(self, args):
        self.a = args

    def post(self, path, body):
        head = {"Content-Type": "application/json"}
        if key := os.environ.get("EVAL_API_KEY"):
            head["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(self.a.url.rstrip("/") + path, json.dumps(body).encode(), head)
        with urllib.request.urlopen(req, timeout=self.a.timeout) as r:
            return json.load(r)

    def sampling(self):
        s = {"max_tokens": self.a.max_tokens, "temperature": self.a.temperature, "seed": self.a.seed}
        return s | ({"model": self.a.model} if self.a.model else {})

    def chat(self, messages):
        """Any OpenAI-compatible server: the answer only."""
        c = self.post("/v1/chat/completions", {"messages": messages, **self.sampling()})["choices"][0]
        m = c["message"]
        return {"reasoning": m.get("reasoning_content"), "answer": m.get("content") or "", "finish": c["finish_reason"]}, None

    def raw(self, messages):
        """Template and complete separately, so the exact text is known."""
        prompt = self.post("/apply-template", {"messages": messages})["prompt"]
        c = self.post("/v1/completions", {"prompt": prompt, **self.sampling()})["choices"][0]
        think, sep, answer = c["text"].rpartition("</think>")
        if not sep and "<think>" in prompt[-20:] + c["text"]:
            think, sep, answer = answer, True, ""  # cut off while still thinking
        ids, n = (self.post("/tokenize", {"content": t})["tokens"] for t in (prompt + c["text"], prompt))
        return {"reasoning": think if sep else None, "answer": answer.strip(), "finish": c["finish_reason"]}, {"ids": ids, "prompt_tokens": len(n)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--suite", default="coding")
    p.add_argument("--prompts", type=Path, help="a .jsonl of prompts (fetch.py) in place of --suite")
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--model", help="model name, for servers that need one")
    p.add_argument("--chat", action="store_true")
    p.add_argument("--max-tokens", type=int, default=12288)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--timeout", type=float, default=900)
    a = p.parse_args()
    s = Server(a)
    ask = s.chat if a.chat else s.raw

    todo = list(prompts(a))
    order = {p["id"]: i for i, p in enumerate(todo)}
    a.out.mkdir(parents=True, exist_ok=True)
    part = a.out / "partial.jsonl"
    rows = [json.loads(x) for x in part.read_text().splitlines()] if part.exists() else []
    done = {r["id"] for r, _ in rows}

    def one(p):
        try:
            r, doc = ask([{"role": "user", "content": p["prompt"].strip()}])
        except (OSError, KeyError, ValueError) as e:
            logger.error("{}: {}", p["id"], e)
            return None
        return {**p, **r}, doc and {"id": p["id"], **doc}

    with ThreadPoolExecutor(a.jobs) as ex, open(part, "a") as f:
        for n in as_completed([ex.submit(one, p) for p in todo if p["id"] not in done]):
            if row := n.result():
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                logger.info("{}/{} {}: {}", len(rows), len(todo), row[0]["id"], row[0]["finish"])
    if len(rows) < len(todo):
        raise SystemExit(f"{len(todo) - len(rows)} prompts failed: run again to retry them")
    rows.sort(key=lambda x: order[x[0]["id"]])
    write(a.out / "answers.jsonl", [r for r, _ in rows])
    if not a.chat:
        write(a.out / "docs.jsonl", [d for _, d in rows])
    part.unlink()
    cut = [r["id"] for r, _ in rows if r["finish"] != "stop"]
    logger.info("{} answers in {}; cut off: {}", len(rows), a.out, cut or "none")


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


if __name__ == "__main__":
    main()
