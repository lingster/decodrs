"""A TopK sparse autoencoder (Gao et al., arXiv:2406.04093) with its auxiliary loss."""
import torch
from safetensors.torch import load_file, save_file
from torch import nn


class TopK(nn.Module):
    def __init__(self, width, features, k):
        super().__init__()
        self.k = k
        w = nn.functional.normalize(torch.randn(features, width), dim=1)
        self.dec = nn.Parameter(w)
        self.enc = nn.Parameter(w.clone())
        self.bias = nn.Parameter(torch.zeros(features))
        # the inputs are centred and scaled to unit variance per dimension on average
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(()))

    def norm(self, x):
        return (x.float() - self.mean) * self.scale

    def scores(self, x):
        """Pre-activations of normed inputs."""
        return x @ self.enc.T + self.bias

    def code(self, x):
        """(values, ids) of the k active features of normed inputs, highest first."""
        v, i = self.scores(x).topk(self.k, dim=1)
        return v.relu(), i

    def decode(self, v, i):
        return torch.zeros(len(v), len(self.dec), device=v.device, dtype=v.dtype).scatter_(1, i, v) @ self.dec

    @torch.no_grad()
    def unit(self):
        self.dec.data = nn.functional.normalize(self.dec.data, dim=1)

    def save(self, path):
        save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}, path, {"k": str(self.k)})

    @classmethod
    def load(cls, path, k, device):
        t = load_file(path)
        m = cls(t["dec"].shape[1], t["dec"].shape[0], k)
        m.load_state_dict(t)
        return m.to(device)


def losses(m, x, dead, aux_k=512):
    """(reconstruction loss, auxiliary loss, ids that fired): dead features learn from the residual."""
    s = m.scores(x)
    v, i = s.topk(m.k, dim=1)
    v = v.relu()
    err = x - m.decode(v, i)
    main = err.pow(2).mean()
    aux = x.new_zeros(())
    n = min(aux_k, int(dead.sum()))
    if n:
        av, ai = s.masked_fill(~dead, -torch.inf).topk(n, dim=1)
        e = err.detach()
        aux = (m.decode(av.relu(), ai) - e).pow(2).mean() / e.pow(2).mean().clamp_min(1e-8)
    return main, aux, i[v > 0]


@torch.no_grad()
def evaluate(m, x, rows, batch=8192):
    """Variance explained, active features per token, and features that never fire, over `rows`."""
    fired = torch.zeros(len(m.dec), dtype=torch.long, device=m.dec.device)
    err = tot = l0 = 0.0
    for r in rows.split(batch):
        b = m.norm(x[r.to(x.device)])
        v, i = m.code(b)
        err += (b - m.decode(v, i)).pow(2).sum().item()
        tot += b.pow(2).sum().item()
        l0 += (v > 0).sum().item()
        fired += torch.bincount(i[v > 0], minlength=len(fired))
    return {"tokens": len(rows), "variance_explained": 1 - err / tot, "l0": l0 / len(rows), "never_fired": int((fired == 0).sum()), "never_fired_share": (fired == 0).float().mean().item()}
