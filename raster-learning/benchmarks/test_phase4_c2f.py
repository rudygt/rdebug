#!/usr/bin/env python3
"""Test Prediction #2: Local texel memorization starves projection gradients in 64D.
Fix: Coarse-to-fine progressive texture resolution (train 4x4 for 600 steps -> bilinear upsample
to 12x12 for 600 steps -> bilinear upsample to 24x24 for 800 steps; identical 2,000 total steps!).
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from raster_learning.projections import HybridTexField, make_highd_dataset
from raster_learning.train_phase4 import make_schedule


def run_c2f(task: str, dim: int, K: int = 8, seeds=(0, 1, 2)):
    sp = make_highd_dataset(task, dim, n_train=16384, n_val=4096, n_test=16384, seed=2026 + dim, device="cuda")
    r2s = []
    train_r2s = []
    stages = [(4, 600, 1e-2, 1e-3), (12, 600, 1e-2, 3e-4), (24, 800, 5e-3, 1e-4)]

    for seed in seeds:
        sched = make_schedule(16384, 2048, 2000, seed, "cuda")
        torch.manual_seed(seed)
        m = HybridTexField(dim, num_fields=K, resolution=4, channels=4, agg="mlp", readout_hidden=32).cuda()
        step_idx = 0
        best_val = float("inf")
        best_state = None
        best_res = 4

        for res, n_steps, lr, tv_w in stages:
            if m.resolution != res:
                with torch.no_grad():
                    up = F.interpolate(m.textures.data, size=(res, res), mode="bilinear", align_corners=True)
                m.textures = nn.Parameter(up)
                m.resolution = res

            # Give projection matrix higher LR during coarse stage, lower during fine stage
            opt = torch.optim.AdamW([
                {"params": m.proj.parameters(), "lr": lr * (1.5 if res == 4 else 0.5), "weight_decay": 1e-3},
                {"params": [m.textures], "lr": lr, "weight_decay": 0.0},
                {"params": m.readout.parameters(), "lr": lr, "weight_decay": 1e-4},
            ])
            lrs = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)

            for s in range(n_steps):
                idx = sched[step_idx]
                step_idx += 1
                opt.zero_grad(set_to_none=True)
                pred = m(sp.train_x[idx])
                t = m.textures
                tv = (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean() + (t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2).mean()
                loss = torch.mean((pred - sp.train_y[idx]) ** 2) + tv_w * tv
                loss.backward()
                opt.step()
                lrs.step()

                if (s + 1) % 200 == 0 or s == n_steps - 1:
                    m.eval()
                    with torch.no_grad():
                        vm = float(torch.mean((m(sp.val_x) - sp.val_y) ** 2).item())
                        if vm < best_val:
                            best_val = vm
                            best_res = res
                            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
                    m.train()

        # Restore best checkpoint
        if m.resolution != best_res:
            m.textures = nn.Parameter(torch.empty_like(best_state["textures"]))
            m.resolution = best_res
        m.load_state_dict(best_state)
        m.eval()
        with torch.no_grad():
            tmse = float(torch.mean((m(sp.test_x) - sp.test_y) ** 2).item())
            tvar = float(torch.var(sp.test_y, unbiased=False).item())
            tr_mse = float(torch.mean((m(sp.train_x) - sp.train_y) ** 2).item())
            tr_var = float(torch.var(sp.train_y, unbiased=False).item())
            r2s.append(1.0 - tmse / tvar)
            train_r2s.append(1.0 - tr_mse / tr_var)

    return float(np.mean(r2s)), float(np.std(r2s)), r2s, float(np.mean(train_r2s))


def main():
    out = []
    print("=== Prediction #2: Coarse-to-Fine Progressive Textures (4x4 -> 12x12 -> 24x24, 2000 steps) ===")
    for task, dim in [("S7a", 16), ("S7a", 64), ("S7b", 64), ("S7b", 128), ("S8a", 16), ("S8b", 64)]:
        mr2, sr2, all_r2, tr_r2 = run_c2f(task, dim, K=8)
        print(f"  {task}_D{dim:<3d} c2f_hybrid_K8 | Test R² = {mr2:+.4f} ± {sr2:.4f} (train R²={tr_r2:+.3f}, seeds={[round(x,3) for x in all_r2]})")
        out.append({"task": f"{task}_D{dim}", "mean_r2": mr2, "std_r2": sr2, "train_r2": tr_r2, "seeds": all_r2})

    Path("results/phase4/phase4_c2f.json").write_text(json.dumps({"records": out}, indent=2))
    print("\nSaved results/phase4/phase4_c2f.json")


if __name__ == "__main__":
    main()
