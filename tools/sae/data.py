"""Recorded activations and their documents as tensors."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


def load(acts, name, device):
    """(activations [rows, width] f16 on `device`, doc index of every row)."""
    files = sorted(Path(acts).glob("acts-*.safetensors"))
    if not files:
        raise SystemExit(f"no acts-*.safetensors in {acts}")
    parts, docs = [], []
    for f in files:
        with safe_open(f, "pt") as s:
            parts.append(s.get_tensor(name).to(device))
            docs.append(s.get_tensor("doc"))
    return torch.cat(parts), torch.cat(docs).long()


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def documents(root, exclude=()):
    """One dict per document of a generate.py directory: id, lang, split, label, prompt_tokens."""
    root = Path(root)
    out = []
    for a, r, d in zip(jsonl(root / "answers.jsonl"), jsonl(root / "results.jsonl"), jsonl(root / "docs.jsonl"), strict=True):
        assert a["id"] == r["id"] == d["id"]
        label = None if r["finish"] != "stop" else r["pass"]  # a cut-off answer is not a wrong one
        out.append({"id": a["id"], "lang": a["lang"], "pair": a.get("pair"), "split": a.get("split", "extra"), "label": label,
                    "prompt_tokens": d["prompt_tokens"], "n": len(d["ids"]), "used": a["id"] not in exclude})
    return out


def rows_of(docs, doc_of_row, keep):
    """Row numbers of the documents for which keep(doc) holds."""
    return torch.from_numpy(np.array([d["used"] and keep(d) for d in docs]))[doc_of_row].nonzero().squeeze(1)
