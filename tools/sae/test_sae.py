#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy", "safetensors", "loguru"]
# ///
"""uv run tools/sae/test_sae.py   (CPU, a few seconds)"""
import argparse, tempfile, unittest

import torch

from contrast import auroc, scan
from model import TopK, evaluate
from train import fit


class Test(unittest.TestCase):
    def test_recovers_planted_features(self):
        torch.manual_seed(0)
        true = torch.nn.functional.normalize(torch.randn(48, 32), dim=1)
        ids = torch.rand(40000, 48).topk(3, dim=1).indices
        x = (torch.zeros(40000, 48).scatter_(1, ids, torch.rand(40000, 3) + 1) @ true + 0.5).half()
        a = argparse.Namespace(features=96, k=3, lr=3e-3, batch=512, epochs=25, dead_after=20000, seed=1)
        m = fit(x, torch.arange(36000), a)
        r = evaluate(m, x, torch.arange(36000, 40000))
        self.assertGreater(r["variance_explained"], 0.9)
        self.assertLessEqual(r["l0"], 3)
        best = (true @ m.dec.detach().T).max(1).values
        self.assertGreater((best > 0.9).float().mean().item(), 0.9)
        with tempfile.TemporaryDirectory() as d:
            m.save(f"{d}/s.safetensors")
            self.assertEqual(evaluate(TopK.load(f"{d}/s.safetensors", 3, "cpu"), x, torch.arange(100)), evaluate(m, x, torch.arange(100)))

    def test_auroc(self):
        x = torch.tensor([[1.0, 4, 0], [2, 3, 0], [3, 2, 0], [4, 1, 0]])
        y = torch.tensor([False, False, True, True])
        self.assertEqual(auroc(x, y).tolist(), [1.0, 0.0, 0.5])

    def test_scan_finds_a_planted_difference_and_not_noise(self):
        g = torch.Generator().manual_seed(0)
        x, y = torch.rand(200, 300, generator=g), torch.rand(200, generator=g) < 0.3
        self.assertGreater(scan(x, y, 200)["p"], 0.05)
        x[:, 7] += y * 0.8
        r = scan(x, y, 200)
        self.assertLess(r["p"], 0.02)
        self.assertEqual(r["best"][0][0], 7)

    def test_strata_explain_away_a_confounder(self):
        g = torch.Generator().manual_seed(0)
        x, s = torch.rand(300, 100, generator=g), torch.arange(300) % 3
        y = torch.rand(300, generator=g) < torch.tensor([0.1, 0.5, 0.9])[s]  # the label follows the stratum
        x[:, 5] += s  # and so does this column, but not the label itself
        self.assertLess(scan(x, y, 200)["p"], 0.02)
        self.assertGreater(scan(x, y, 200, strata=s)["p"], 0.05)


if __name__ == "__main__":
    unittest.main()
