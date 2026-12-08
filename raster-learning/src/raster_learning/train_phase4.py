#!/usr/bin/env python3
"""Phase 4 (§8) Training & Ablation Suite: S7a/S7b (16-128D latent) & S8a/S8b (negative controls)."""

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn

from raster_learning.projections import (
    HighDSplit,
    HybridTexField,
    LowRankMLP,
    MLPBaseline,
    count_params,
    make_highd_dataset,
)


def build_p4_model(name: str, in_dim: int, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    if name == "hybrid_K4_mlp":
        return HybridTexField(in_dim, num_fields=4, resolution=32, channels=4, agg="mlp", readout_hidden=32)
    if name == "hybrid_K8_mlp":
        return HybridTexField(in_dim, num_fields=8, resolution=24, channels=4, agg="mlp", readout_hidden=32)
    if name == "hybrid_K8_add":
        return HybridTexField(in_dim, num_fields=8, resolution=24, channels=4, agg="additive")
    if name == "hybrid_K8_gated":
        return HybridTexField(in_dim, num_fields=8, resolution=24, channels=4, agg="gated", readout_hidden=32)
    if name == "hybrid_K16_mlp":
        return HybridTexField(in_dim, num_fields=16, resolution=16, channels=4, agg="mlp", readout_hidden=32)
    if name == "hybrid_K8_frozen":
        return HybridTexField(in_dim, num_fields=8, resolution=24, channels=4, learn_proj=False, agg="mlp", readout_hidden=32)
    if name == "hybrid_K8_shared":
        return HybridTexField(in_dim, num_fields=8, resolution=64, channels=4, shared_tex=True, agg="mlp", readout_hidden=32)
    if name == "mlp_relu":
        return MLPBaseline(in_dim, hidden=128, depth=2, act="relu")
    if name == "mlp_gelu":
        return MLPBaseline(in_dim, hidden=128, depth=2, act="gelu")
    if name == "lowrank_mlp_r16":
        return LowRankMLP(in_dim, rank=16, hidden=128, depth=2)
    raise ValueError(f"Unknown model {name}")


MAIN_MODELS = [
    "hybrid_K4_mlp",
    "hybrid_K8_mlp",
    "hybrid_K8_add",
    "hybrid_K8_gated",
    "hybrid_K16_mlp",
    "mlp_relu",
    "mlp_gelu",
    "lowrank_mlp_r16",
]

ABLATION_MODELS = ["hybrid_K8_frozen", "hybrid_K8_shared"]

LR_GRID = {
    "hybrid_K4_mlp":   [3e-3, 1e-2, 3e-2],
    "hybrid_K8_mlp":   [3e-3, 1e-2, 3e-2],
    "hybrid_K8_add":   [3e-3, 1e-2, 3e-2],
    "hybrid_K8_gated": [3e-3, 1e-2, 3e-2],
    "hybrid_K16_mlp":  [3e-3, 1e-2, 3e-2],
    "hybrid_K8_frozen":[3e-3, 1e-2, 3e-2],
    "hybrid_K8_shared":[3e-3, 1e-2, 3e-2],
    "mlp_relu":        [1e-3, 3e-3, 1e-2],
    "mlp_gelu":        [1e-3, 3e-3, 1e-2],
    "lowrank_mlp_r16": [1e-3, 3e-3, 1e-2],
}


def make_schedule(n: int, bs: int, steps: int, seed: int, device: str) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(20000 + seed)
    chunks = []
    need = steps * bs
    while sum(c.numel() for c in chunks) < need:
        chunks.append(torch.randperm(n, generator=g))
    return torch.cat(chunks)[:need].reshape(steps, bs).to(device)


def train_one(name: str, sp: HighDSplit, sched: torch.Tensor, seed: int, lr: float, steps: int = 2000) -> Tuple[nn.Module, Dict]:
    m = build_p4_model(name, sp.dim, seed).to(sp.train_x.device)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    lrs = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 1e-2)

    best_val = float("inf")
    best_sd = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    m.train()
    for s in range(steps):
        idx = sched[s]
        bx = sp.train_x[idx]
        by = sp.train_y[idx]
        opt.zero_grad(set_to_none=True)
        pred = m(bx)
        loss = torch.mean((pred - by) ** 2)
        if isinstance(m, HybridTexField):
            # Very mild spatial smoothness prevents wild spikes in rare tail coordinates
            t = m.textures
            tv = (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean() + (t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2).mean()
            loss = loss + 1e-4 * tv
        loss.backward()
        opt.step()
        lrs.step()

        if (s + 1) % 200 == 0 or s == steps - 1:
            m.eval()
            with torch.no_grad():
                vmse = float(torch.mean((m(sp.val_x) - sp.val_y) ** 2).item())
                if vmse < best_val:
                    best_val = vmse
                    best_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
            m.train()

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    if best_sd is not None:
        m.load_state_dict(best_sd)
    m.eval()

    with torch.no_grad():
        tp = m(sp.test_x)
        test_mse = float(torch.mean((tp - sp.test_y) ** 2).item())
        test_var = float(torch.var(sp.test_y, unbiased=False).item())
        test_r2 = 1.0 - test_mse / max(test_var, 1e-12)
        test_rmse = math.sqrt(test_mse)
        vp = m(sp.val_x)
        val_mse = float(torch.mean((vp - sp.val_y) ** 2).item())

    fp = count_params(m)
    return m, {
        "task": sp.name,
        "dim": sp.dim,
        "model": name,
        "seed": seed,
        "lr": lr,
        "train_sec": elapsed,
        **fp,
        "val_mse": val_mse,
        "test_mse": test_mse,
        "test_rmse": test_rmse,
        "test_r2": test_r2,
    }


def main():
    out_dir = Path("results/phase4")
    out_dir.mkdir(parents=True, exist_ok=True)

    task_list = [
        ("S7a", 16),
        ("S7a", 64),
        ("S7b", 64),
        ("S7b", 128),
        ("S8a", 16),
        ("S8b", 64),
    ]
    seeds = [0, 1, 2]
    steps = 2000
    bs = 2048

    print("=== Phase 4 (§8): High-D Factorized Feature Fields (S7 & S8, 16D-128D) ===")
    print(f"Device: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
    print(f"Protocol: 16,384 train, 4,096 val, 16,384 test, {steps} steps, bs={bs}, 3 seeds\n")

    records = []
    for tname, dim in task_list:
        sp = make_highd_dataset(tname, dim, n_train=16384, n_val=4096, n_test=16384, seed=2026 + dim, device="cuda")
        print(f"=== {sp.name}: {sp.description} ===")
        scheds = {s: make_schedule(16384, bs, steps, s, "cuda") for s in seeds}

        models_here = list(MAIN_MODELS)
        if sp.name in ("S7a_D64", "S7b_D64"):
            models_here += ABLATION_MODELS

        for mname in models_here:
            best_lr = None
            best_val = float("inf")
            best_rec0 = None
            for lr in LR_GRID[mname]:
                _, rec = train_one(mname, sp, scheds[0], seed=0, lr=lr, steps=steps)
                if rec["val_mse"] < best_val:
                    best_val = rec["val_mse"]
                    best_lr = lr
                    best_rec0 = rec
            records.append(best_rec0)
            srecs = [best_rec0]
            for s in seeds[1:]:
                _, rec = train_one(mname, sp, scheds[s], seed=s, lr=best_lr, steps=steps)
                records.append(rec)
                srecs.append(rec)

            r2s = [r["test_r2"] for r in srecs]
            rmses = [r["test_rmse"] for r in srecs]
            ts = [r["train_sec"] for r in srecs]
            print(
                f"  {mname:17s} ({best_rec0['total_params']:6d}p, lr={best_lr:.0e}) | "
                f"Test R²={np.mean(r2s):+.4f}±{np.std(r2s):.4f}  "
                f"RMSE={np.mean(rmses):.4f}  train={np.mean(ts):.2f}s"
            )
        print()

    out_json = out_dir / "phase4_train.json"
    out_json.write_text(json.dumps({"records": records}, indent=2))
    print(f"Saved {out_json} ({len(records)} runs)")


if __name__ == "__main__":
    main()
