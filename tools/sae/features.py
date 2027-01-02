#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy", "safetensors", "loguru"]
# ///
"""Encode a recording with a trained SAE and compare features between groups of documents.

  uv run tools/sae/features.py DATA_DIR SAE_DIR --acts acts-L20

Writes SAE_DIR/features.safetensors (ids and values of every token's active
features) and SAE_DIR/features.json (per-feature counts and the comparisons),
for `tools/trace_viewer/server.py DATA_DIR/ACTS --sae SAE_DIR`.
"""
import argparse, json
from pathlib import Path

import torch
from loguru import logger
from safetensors.torch import save_file

from contrast import auroc, scan
from data import documents, load
from model import TopK


@torch.no_grad()
def encode(m, x, batch=8192):
    v, i = zip(*(m.code(m.norm(b)) for b in x.split(batch)))
    return torch.cat(v), torch.cat(i)


def doc_rates(v, i, doc, use, n_docs, n_features):
    """[docs, features] share of a document's used tokens on which each feature fires."""
    on = (v > 0) & use[:, None]
    flat = (doc[:, None] * n_features + i)[on]
    c = torch.bincount(flat, minlength=n_docs * n_features).view(n_docs, n_features).float()
    return c / torch.bincount(doc[use], minlength=n_docs).clamp_min(1)[:, None]


def compare(rates, docs, keep, label):
    """Scan on the training documents; the same features scored again on the held-out ones."""
    dev = rates.device
    pick = lambda s: torch.tensor([n for n, d in enumerate(docs) if d["used"] and d["split"] == s and keep(d)], device=dev)
    y = torch.tensor([bool(label(d)) for d in docs], device=dev)
    a, b = pick("train"), pick("held-out")
    length = torch.tensor([float(d["n"] - d["prompt_tokens"]) for d in docs], device=dev)
    bins = torch.bucketize(length[a], length[a].quantile(torch.linspace(0.1, 0.9, 9, device=dev)))
    r = scan(rates[a], y[a], strata=bins)
    r["length_alone"] = auroc(length[a][:, None], y[a]).item()
    if 3 <= int(y[b].sum()) <= len(b) - 3:
        h = auroc(rates[b][:, [f for f, _ in r["best"]]], y[b])
        r["best"] = [[f, s, h[n].item()] for n, (f, s) in enumerate(r["best"])]
        r["n_held_out"] = [int(y[b].sum()), int((~y[b]).sum())]
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("sae", type=Path)
    p.add_argument("--acts", default="acts-L20")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    c = json.loads((a.sae / "metrics.json").read_text())["config"]
    docs = documents(a.data, c["exclude"].split(","))
    x, doc = load(a.data / a.acts, c["point"], a.device)
    m = TopK.load(a.sae / "sae.safetensors", c["k"], a.device)
    v, i = encode(m, x)
    del x
    save_file({"ids": i.int().cpu(), "values": v.half().cpu()}, a.sae / "features.safetensors")

    doc = doc.to(a.device)
    start = torch.cat([torch.zeros(1, dtype=torch.long, device=a.device), torch.bincount(doc).cumsum(0)[:-1]])
    pos = torch.arange(len(doc), device=a.device) - start[doc]
    # the prompts differ by construction: compare what the model wrote
    written = pos >= torch.tensor([d["prompt_tokens"] for d in docs], device=a.device)[doc]
    rates = doc_rates(v, i, doc, written, len(docs), len(m.dec))
    done = lambda d: d["label"] is not None
    out = {"rust against python": compare(rates, docs, done, lambda d: d["lang"] == "rust")}
    for lang in ("python", "rust"):
        out[f"{lang}: failed against passed"] = compare(rates, docs, lambda d: done(d) and d["lang"] == lang, lambda d: not d["label"])
    count = torch.bincount(i[v > 0], minlength=len(m.dec))
    common = count.argsort(descending=True)[:20]
    for name, r in out.items():
        logger.info("{} {}: best {:.3f}, answer length alone {:.3f}, chance at equal length reaches 0.5 +- {:.3f}, p {:.3f}; held-out {}", name, r["n"], r["best"][0][1], r["length_alone"], r["chance_best"] - 0.5, r["p"], r["best"][0][2:])
    lists = {"most used": [[int(f), count[f].item() / len(doc)] for f in common], **{k: r["best"] for k, r in out.items()}}
    (a.sae / "features.json").write_text(json.dumps({"n_features": len(m.dec), "count": count.tolist(), "lists": lists, "comparisons": out}))


if __name__ == "__main__":
    main()
