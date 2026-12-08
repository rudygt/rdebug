#!/usr/bin/env python3
"""Diagnostic test for our Phase 4 hypothesis:
Does smooth bilinear-basis initialization of textures fix the projection gradient-blindness
that caused naive randn-init HybridTexField to collapse on S7a_D64 (R^2 = -0.03)?
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from raster_learning.projections import HybridTexField, make_highd_dataset
from raster_learning.train_phase4 import make_schedule


def init_smooth_basis(model: HybridTexField):
    """Initialize each texture's 4 channels to smooth global 2D functions of (u, v) in [-1, 1]^2."""
    R = model.resolution
    lin = torch.linspace(-1.0, 1.0, R, device=model.textures.device)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")  # [R, R]
    basis = torch.stack([
        gx,
        gy,
        torch.sin(math.pi * gx),
        torch.cos(math.pi * gy),
    ], dim=0)  # [4, R, R]
    with torch.no_grad():
        for k in range(model.textures.shape[0]):
            # Random orthogonal mix per field so K fields don't start identical
            Q, _ = torch.linalg.qr(torch.randn(4, 4, device=model.textures.device))
            mixed = torch.einsum("ij,jhw->ihw", Q, basis) * 0.25
            model.textures[k].copy_(mixed)


def run_test(task: str, dim: int, smooth: bool, K: int = 8, res: int = 24, agg: str = "mlp", seeds=(0, 1, 2)):
    sp = make_highd_dataset(task, dim, n_train=16384, n_val=4096, n_test=16384, seed=2026 + dim, device="cuda")
    r2s = []
    for seed in seeds:
        sched = make_schedule(16384, 2048, 2000, seed, "cuda")
        torch.manual_seed(seed)
        m = HybridTexField(dim, num_fields=K, resolution=res, channels=4, agg=agg, readout_hidden=32).cuda()
        if smooth:
            init_smooth_basis(m)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=1e-4)
        lrs = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=1e-4)

        best_val = float("inf")
        best_sd = None
        for s in range(2000):
            idx = sched[s]
            opt.zero_grad(set_to_none=True)
            pred = m(sp.train_x[idx])
            t = m.textures
            tv = (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean() + (t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2).mean()
            loss = torch.mean((pred - sp.train_y[idx]) ** 2) + 1e-4 * tv
            loss.backward()
            opt.step()
            lrs.step()
            if (s + 1) % 200 == 0:
                m.eval()
                with torch.no_grad():
                    vm = float(torch.mean((m(sp.val_x) - sp.val_y) ** 2).item())
                    if vm < best_val:
                        best_val = vm
                        best_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
                m.train()
        m.load_state_dict(best_sd)
        m.eval()
        with torch.no_grad():
            tmse = float(torch.mean((m(sp.test_x) - sp.test_y) ** 2).item())
            tvar = float(torch.var(sp.test_y, unbiased=False).item())
            r2s.append(1.0 - tmse / tvar)
    return float(np.mean(r2s)), float(np.std(r2s)), r2s


def main():
    results = []
    print("=== Smooth-Basis Init Diagnostic (Fixing Projection Gradient-Blindness in 64D/128D) ===")
    for task, dim in [("S7a", 64), ("S7b", 64), ("S7b", 128), ("S8a", 16)]:
        for smooth in [False, True]:
            mean_r2, std_r2, all_r2 = run_test(task, dim, smooth=smooth, K=8, res=24, agg="mlp")
            tag = "smooth_basis_init" if smooth else "naive_randn_init "
            print(f"  {task}_D{dim:<3d} {tag} (K=8, lr=1e-2) | Test R² = {mean_r2:+.4f} ± {std_r2:.4f}  (seeds={[round(x, 3) for x in all_r2]})")
            results.append({"task": f"{task}_D{dim}", "smooth_init": smooth, "mean_r2": mean_r2, "std_r2": std_r2, "seeds": all_r2})

    Path("results/phase4/phase4_smooth_init.json").write_text(json.dumps({"records": results}, indent=2))
    print("\nSaved results/phase4/phase4_smooth_init.json")


if __name__ == "__main__":
    main()
