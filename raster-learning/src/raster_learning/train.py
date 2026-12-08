#!/usr/bin/env python3
"""Phase 1 (§11) Training Harness: S1-S4 across 7 models (~16K params) and 3 seeds.

- Identical probe batches across all models for each (task, seed).
- Equal 3-config validation-only hyperparameter budget per model on seed 0.
- Exports seed-0 trained textures/weights + test grids for native CUDA tex2D evaluation.
"""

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

from raster_learning.datasets import SyntheticSplit, make_dataset
from raster_learning.fields import (
    MultiResTexture,
    RegularMeshField,
    TextureField,
    TextureScalar,
    build_model,
    model_footprint,
)
from raster_learning.metrics import eval_metrics


MODELS = [
    "tex_scalar_128",
    "tex_rgba_64",
    "tex_multires",
    "mesh_reg_128",
    "mlp_relu_16k",
    "mlp_fourier_16k",
    "siren_16k",
]

# Equal 3-config validation tuning budget per model family
HPARAM_CANDIDATES: Dict[str, List[Dict[str, float]]] = {
    "tex_scalar_128":  [{"lr": 3e-2, "reg": 0.0}, {"lr": 3e-2, "reg": 1e-4}, {"lr": 1e-2, "reg": 3e-5}],
    "tex_rgba_64":     [{"lr": 3e-2, "reg": 0.0}, {"lr": 3e-2, "reg": 1e-4}, {"lr": 1e-2, "reg": 3e-5}],
    "tex_multires":    [{"lr": 2e-2, "reg": 0.0}, {"lr": 1e-2, "reg": 1e-4}, {"lr": 5e-3, "reg": 0.0}],
    "mesh_reg_128":    [{"lr": 3e-2, "reg": 0.0}, {"lr": 3e-2, "reg": 1e-4}, {"lr": 1e-2, "reg": 3e-5}],
    "mlp_relu_16k":    [{"lr": 1e-2, "reg": 0.0}, {"lr": 3e-3, "reg": 0.0}, {"lr": 1e-3, "reg": 0.0}],
    "mlp_fourier_16k": [{"lr": 1e-2, "reg": 0.0}, {"lr": 3e-3, "reg": 0.0}, {"lr": 1e-3, "reg": 0.0}],
    "siren_16k":       [{"lr": 1e-3, "reg": 0.0}, {"lr": 3e-4, "reg": 0.0}, {"lr": 1e-4, "reg": 0.0}],
}


def spatial_smoothness_loss(model: nn.Module) -> torch.Tensor:
    """Isotropic quadratic smoothness penalty on spatial grid parameters."""
    if isinstance(model, (TextureScalar, TextureField)):
        t = model.texture
        dx = t[:, :, :, 1:] - t[:, :, :, :-1]
        dy = t[:, :, 1:, :] - t[:, :, :-1, :]
        return dx.pow(2).mean() + dy.pow(2).mean()
    if isinstance(model, MultiResTexture):
        loss = torch.zeros((), device=model.levels[0].device)
        for t in model.levels:
            dx = t[:, :, :, 1:] - t[:, :, :, :-1]
            dy = t[:, :, 1:, :] - t[:, :, :-1, :]
            loss = loss + dx.pow(2).mean() + dy.pow(2).mean()
        return loss / len(model.levels)
    if isinstance(model, RegularMeshField):
        v = model.values
        dx = v[:, 1:] - v[:, :-1]
        dy = v[1:, :] - v[:-1, :]
        return dx.pow(2).mean() + dy.pow(2).mean()
    return torch.zeros((), device=next(model.parameters()).device)


def make_batch_schedule(n_train: int, batch_size: int, steps: int, seed: int, device: str) -> torch.Tensor:
    """Deterministic [steps, batch_size] index schedule shared by every model."""
    g = torch.Generator(device="cpu").manual_seed(10000 + seed)
    # Generate shuffled epoch chunks so every probe is visited evenly
    chunks = []
    total_needed = steps * batch_size
    while sum(c.numel() for c in chunks) < total_needed:
        chunks.append(torch.randperm(n_train, generator=g))
    all_idx = torch.cat(chunks)[:total_needed].reshape(steps, batch_size)
    return all_idx.to(device)


def train_one(
    model_name: str,
    split: SyntheticSplit,
    batch_schedule: torch.Tensor,
    seed: int,
    lr: float,
    reg: float,
    steps: int = 2000,
) -> Tuple[nn.Module, Dict]:
    device = split.train_xy.device
    model = build_model(model_name, seed=seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 1e-2)

    data_range = split.y_max - split.y_min
    best_val_mse = float("inf")
    best_state = None

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    model.train()
    for step in range(steps):
        idx = batch_schedule[step]
        bx = split.train_xy[idx]
        by = split.train_y[idx]

        opt.zero_grad(set_to_none=True)
        pred = model(bx)
        loss = torch.mean((pred - by) ** 2)
        if reg > 0.0:
            loss = loss + reg * spatial_smoothness_loss(model)
        loss.backward()
        opt.step()
        sched.step()

        if (step + 1) % 200 == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                vpred = model(split.val_xy)
                vmse = float(torch.mean((vpred - split.val_y) ** 2).item())
                if vmse < best_val_mse:
                    best_val_mse = vmse
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.train()

    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        m_val = eval_metrics(model(split.val_xy), split.val_y, data_range)
        m_rand = eval_metrics(model(split.test_rand_xy), split.test_rand_y, data_range)
        m_grid = eval_metrics(model(split.test_grid_xy), split.test_grid_y, data_range)

    fp = model_footprint(model)
    rec = {
        "task": split.name,
        "model": model_name,
        "seed": seed,
        "lr": lr,
        "reg": reg,
        "steps": steps,
        "train_sec": train_sec,
        **fp,
        "val": m_val,
        "test_rand": m_rand,
        "test_grid": m_grid,
    }
    return model, rec


def export_for_native(task: str, split: SyntheticSplit, trained_models: Dict[str, nn.Module], export_dir: Path):
    """Export trained textures, weights, and reference outputs for CUDA tex2D verification."""
    tdir = export_dir / task
    tdir.mkdir(parents=True, exist_ok=True)

    # Save test dense grid coords & ground truth
    np.save(tdir / "test_grid_xy.npy", split.test_grid_xy.cpu().numpy().astype(np.float32))
    np.save(tdir / "test_grid_y.npy", split.test_grid_y.cpu().numpy().astype(np.float32))
    np.save(tdir / "test_rand_xy.npy", split.test_rand_xy.cpu().numpy().astype(np.float32))
    np.save(tdir / "test_rand_y.npy", split.test_rand_y.cpu().numpy().astype(np.float32))

    # Save raw binary files easy to read from C++/CUDA
    split.test_grid_xy.cpu().numpy().astype(np.float32).tofile(tdir / "test_grid_xy.bin")
    split.test_grid_y.cpu().numpy().astype(np.float32).tofile(tdir / "test_grid_y.bin")
    split.test_rand_xy.cpu().numpy().astype(np.float32).tofile(tdir / "test_rand_xy.bin")
    split.test_rand_y.cpu().numpy().astype(np.float32).tofile(tdir / "test_rand_y.bin")

    meta = {"task": task, "grid_n": int(split.test_grid_xy.shape[0]),
            "rand_n": int(split.test_rand_xy.shape[0]),
            "y_min": split.y_min, "y_max": split.y_max}

    with torch.no_grad():
        # 1. TextureScalar (128x128x1)
        m_sc: TextureScalar = trained_models["tex_scalar_128"]
        tex_sc = m_sc.texture[0, 0].detach().cpu().numpy().astype(np.float32)  # [H, W]
        tex_sc.tofile(tdir / "tex_scalar_128.bin")
        m_sc(split.test_grid_xy).cpu().numpy().astype(np.float32).tofile(tdir / "tex_scalar_128_ref_grid.bin")
        m_sc(split.test_rand_xy).cpu().numpy().astype(np.float32).tofile(tdir / "tex_scalar_128_ref_rand.bin")
        meta["tex_scalar_128"] = {
            "res": m_sc.resolution,
            "min": float(tex_sc.min()),
            "max": float(tex_sc.max()),
        }

        # 2. TextureField (64x64x4 + Linear(4->1))
        m_rgba: TextureField = trained_models["tex_rgba_64"]
        # Store as interleaved RGBA [H, W, 4] for direct float4 cudaArray upload!
        tex_rgba = m_rgba.texture[0].permute(1, 2, 0).contiguous().detach().cpu().numpy().astype(np.float32)
        tex_rgba.tofile(tdir / "tex_rgba_64.bin")
        w = m_rgba.readout.weight[0].detach().cpu().numpy().astype(np.float32)  # [4]
        b = float(m_rgba.readout.bias[0].detach().cpu().item())
        m_rgba(split.test_grid_xy).cpu().numpy().astype(np.float32).tofile(tdir / "tex_rgba_64_ref_grid.bin")
        m_rgba(split.test_rand_xy).cpu().numpy().astype(np.float32).tofile(tdir / "tex_rgba_64_ref_rand.bin")
        meta["tex_rgba_64"] = {
            "res": m_rgba.resolution,
            "channels": m_rgba.channels,
            "readout_w": [float(x) for x in w],
            "readout_b": b,
            "min": float(tex_rgba.min()),
            "max": float(tex_rgba.max()),
        }

        # 3. RegularMeshField (128x128 vertices)
        m_mesh: RegularMeshField = trained_models["mesh_reg_128"]
        verts = m_mesh.values.detach().cpu().numpy().astype(np.float32)  # [G, G]
        verts.tofile(tdir / "mesh_reg_128.bin")
        m_mesh(split.test_grid_xy).cpu().numpy().astype(np.float32).tofile(tdir / "mesh_reg_128_ref_grid.bin")
        m_mesh(split.test_rand_xy).cpu().numpy().astype(np.float32).tofile(tdir / "mesh_reg_128_ref_rand.bin")
        meta["mesh_reg_128"] = {"grid_verts": m_mesh.grid_verts}

        # Save PyTorch checkpoints for all 7 models (seed 0) for inference latency benchmarking
        for name, m in trained_models.items():
            torch.save(m.state_dict(), tdir / f"{name}_seed0.pt")

    (tdir / "meta.json").write_text(json.dumps(meta, indent=2))


def main():
    out_dir = Path("results/phase1")
    export_dir = out_dir / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    tasks = ["S1", "S2", "S3", "S4"]
    seeds = [0, 1, 2]
    steps = 2000
    batch_size = 2048

    print("=== Phase 1 (§11) Training Lab: S1-S4 @ ~16K params, 3 seeds ===")
    print(f"Device: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
    print(f"Protocol: 8192 train, 2048 val, 256x256 dense test grid + 8192 rand test, {steps} steps, bs={batch_size}\n")

    all_records = []
    chosen_hparams = {}

    for task in tasks:
        split = make_dataset(task, n_train=8192, n_val=2048, n_test_rand=8192, grid_res=256, device="cuda")
        print(f"=== Task {task}: {split.description} (range [{split.y_min:.3f}, {split.y_max:.3f}]) ===")

        # Precompute identical batch schedules per seed
        schedules = {s: make_batch_schedule(8192, batch_size, steps, seed=s, device="cuda") for s in seeds}
        seed0_models: Dict[str, nn.Module] = {}

        for mname in MODELS:
            # 3-config validation selection on seed 0 (val set only!)
            best_hp = None
            best_val = float("inf")
            best_s0_model = None
            best_s0_rec = None

            for hp in HPARAM_CANDIDATES[mname]:
                m, rec = train_one(mname, split, schedules[0], seed=0, lr=hp["lr"], reg=hp["reg"], steps=steps)
                if rec["val"]["mse"] < best_val:
                    best_val = rec["val"]["mse"]
                    best_hp = hp
                    best_s0_model = m
                    best_s0_rec = rec

            chosen_hparams[f"{task}:{mname}"] = best_hp
            seed0_models[mname] = best_s0_model
            all_records.append(best_s0_rec)

            seed_recs = [best_s0_rec]
            for s in seeds[1:]:
                _, rec = train_one(mname, split, schedules[s], seed=s, lr=best_hp["lr"], reg=best_hp["reg"], steps=steps)
                all_records.append(rec)
                seed_recs.append(rec)

            grid_rmses = [r["test_grid"]["rmse"] for r in seed_recs]
            grid_psnrs = [r["test_grid"]["psnr"] for r in seed_recs]
            rand_rmses = [r["test_rand"]["rmse"] for r in seed_recs]
            t_secs = [r["train_sec"] for r in seed_recs]
            print(
                f"  {mname:16s} (lr={best_hp['lr']:.0e}, reg={best_hp['reg']:.0e}) | "
                f"Grid RMSE={np.mean(grid_rmses):.5f}±{np.std(grid_rmses):.5f}  "
                f"PSNR={np.mean(grid_psnrs):5.2f}±{np.std(grid_psnrs):.2f} dB | "
                f"Rand RMSE={np.mean(rand_rmses):.5f} | train={np.mean(t_secs):.2f}s"
            )

        export_for_native(task, split, seed0_models, export_dir)
        print()

    payload = {
        "environment": {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0),
        },
        "protocol": {
            "n_train": 8192,
            "n_val": 2048,
            "n_test_rand": 8192,
            "grid_res": 256,
            "steps": steps,
            "batch_size": batch_size,
            "seeds": seeds,
        },
        "chosen_hparams": chosen_hparams,
        "records": all_records,
    }
    out_json = out_dir / "train_results.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"Saved training results to {out_json} ({len(all_records)} runs)")


if __name__ == "__main__":
    main()
