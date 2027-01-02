#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy", "safetensors", "loguru"]
# ///
"""Train a TopK sparse autoencoder on recorded activations (docs/sae.md).

  uv run tools/sae/train.py DATA_DIR OUT_DIR --acts acts-L20 --features 16384 [--extra OTHER_DATA_DIR/acts]

DATA_DIR is a generate.py + check.py directory holding the recording. Trains on
the documents of split "train"; reports on "held-out" and on --extra.
"""
import argparse, json, math, time
from pathlib import Path

import torch
from loguru import logger

from data import documents, load, rows_of
from model import TopK, evaluate, losses


def pca_baseline(x, train, test, k):
    """Variance explained by the best k fixed directions: what k numbers buy without sparsity."""
    d = x.shape[1]
    mean, cov = torch.zeros(d, device=x.device, dtype=torch.float64), torch.zeros(d, d, device=x.device, dtype=torch.float64)
    for r in train.split(65536):
        b = x[r.to(x.device)].double()
        mean += b.sum(0)
        cov += b.T @ b
    mean /= len(train)
    top = torch.linalg.eigh(cov / len(train) - torch.outer(mean, mean))[1][:, -k:]
    b = x[test.to(x.device)].double() - mean
    return 1 - ((b - b @ top @ top.T).pow(2).sum() / b.pow(2).sum()).item()


def fit(x, train, a):
    torch.manual_seed(a.seed)
    dev = x.device
    m = TopK(x.shape[1], a.features, a.k).to(dev)
    sample = torch.cat([x[r.to(dev)].float() for r in train[torch.randperm(len(train))[:200_000]].split(8192)])
    m.mean.copy_(sample.mean(0))
    m.scale.copy_(1 / (sample - m.mean).pow(2).mean().sqrt())
    opt = torch.optim.Adam(m.parameters(), lr=a.lr, betas=(0.9, 0.999))
    per = len(train) // a.batch
    steps, idle, t0 = per * a.epochs, torch.zeros(a.features, device=dev), time.time()
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 200, 1.0, max(steps - s, 0) / (0.2 * steps)))
    for s in range(steps):
        if s % per == 0:
            order = train[torch.randperm(len(train))].to(dev)  # rows of all documents mixed
        b = m.norm(x[order[s % per * a.batch : (s % per + 1) * a.batch]])
        main, aux, fired = losses(m, b, idle > a.dead_after)
        (main + aux / 32).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        m.unit()
        idle += len(b)
        idle[fired] = 0
        if s % 500 == 0 or s == steps - 1:
            if not math.isfinite(main.item()):
                raise SystemExit(f"the loss is {main.item()} at step {s}")
            logger.info("step {}/{} loss {:.4f} dead {} ({:.0f} s)", s, steps, main.item(), int((idle > a.dead_after).sum()), time.time() - t0)
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--acts", default="acts-L20")
    p.add_argument("--point", default="L20.hc_mixed_attn")
    p.add_argument("--extra", type=Path, help="another recording to evaluate on")
    p.add_argument("--exclude", default="", help="document ids to leave out, separated by commas")
    p.add_argument("--features", type=int, default=16384)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--dead-after", type=int, default=500_000, help="tokens without firing")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    docs = documents(a.data, a.exclude.split(","))
    x, doc = load(a.data / a.acts, a.point, a.device)
    train, held = (rows_of(docs, doc, lambda d, s=s: d["split"] == s) for s in ("train", "held-out"))
    logger.info("{} training and {} held-out tokens", len(train), len(held))
    m = fit(x, train, a)
    a.out.mkdir(parents=True, exist_ok=True)
    m.save(a.out / "sae.safetensors")
    res = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}}
    res["train"] = evaluate(m, x, train)
    res["held-out"] = evaluate(m, x, held)
    res["held-out"]["pca_same_k"] = pca_baseline(x, train, held, a.k)
    del x
    if a.extra:
        e, _ = load(a.extra, a.point, a.device)
        res["extra"] = evaluate(m, e, torch.arange(len(e)))
    (a.out / "metrics.json").write_text(json.dumps(res, indent=1))
    for k in ("train", "held-out", "extra"):
        if k in res:
            logger.info("{}: {}", k, {n: round(v, 4) for n, v in res[k].items()})


if __name__ == "__main__":
    main()
