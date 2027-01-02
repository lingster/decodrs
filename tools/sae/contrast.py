"""Which features separate two groups of documents, with a guard against chance."""
import torch


def ranks(x):
    """Average ranks (1-based) down each column, ties shared."""
    s, i = x.sort(dim=0)
    n = len(x)
    pos = torch.arange(1, n + 1, device=x.device, dtype=torch.float64)[:, None].expand_as(s)
    new = torch.ones_like(s, dtype=torch.bool)
    new[1:] = s[1:] != s[:-1]
    group = new.long().cumsum(0) - 1
    total = torch.zeros(s.shape, device=x.device, dtype=torch.float64).scatter_add_(0, group, pos)
    count = torch.zeros(s.shape, device=x.device, dtype=torch.float64).scatter_add_(0, group, torch.ones_like(pos))
    return torch.zeros_like(total).scatter_(0, i, (total / count.clamp_min(1)).gather(0, group))


def from_ranks(r, y):
    a, b = int(y.sum()), int((~y).sum())
    return (r[y].sum(0) - a * (a + 1) / 2) / (a * b)


def auroc(x, y):
    """Per column: the chance that a document with y scores above one without it (0.5 = no difference)."""
    return from_ranks(ranks(x), y)


def shuffled(y, strata, g):
    """y with its labels shuffled among the documents of the same stratum."""
    out = y.clone()
    for s in strata.unique():
        i = (strata == s).nonzero().squeeze(1)
        out[i] = y[i[torch.randperm(len(i), generator=g).to(y.device)]]
    return out


def scan(x, y, shuffles=500, top=20, seed=0, strata=None):
    """Most separating columns, and p: how often shuffled labels give a best column as good.

    With `strata` (say, bins of answer length) labels are shuffled inside each,
    so a column that only follows the strata is no better than chance.
    """
    strata = torch.zeros(len(y), dtype=torch.long, device=y.device) if strata is None else strata
    r, g = ranks(x), torch.Generator().manual_seed(seed)
    real = from_ranks(r, y)
    best = (real - 0.5).abs()
    null = torch.stack([(from_ranks(r, shuffled(y, strata, g)) - 0.5).abs().max() for _ in range(shuffles)])
    i = best.argsort(descending=True)[:top]
    return {"n": [int(y.sum()), int((~y).sum())], "p": ((null >= best.max()).sum().item() + 1) / (shuffles + 1),
            "chance_best": 0.5 + null.quantile(0.95).item(), "best": [[int(j), real[j].item()] for j in i]}
