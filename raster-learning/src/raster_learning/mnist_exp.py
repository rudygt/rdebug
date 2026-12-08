#!/usr/bin/env python3
"""Phase 4 (§8) Real Data Benchmark: MNIST (60K train / 10K test, 3 seeds).

Explicitly distinguishes where textures live (§8):
  1. CompactCNN        (~32.7K params) — standard spatial conv baseline
  2. CompactMLP        (~35.0K params) — parameter-matched dense MLP (784->44->10)
  3. MLP_109K          (~109K params)  — standard wider MLP reference (784->128->64->10)
  4. TexGlobal_C2F     (~32.4K params) — PERSISTENT learned feature textures (K=8, 24^2x4),
                                         global 784->16 learned projection, coarse-to-fine (4->12->24)
  5. TexGlobal_Naive   (~32.4K params) — same without coarse-to-fine (ablation of Phase 4 discovery)
  6. TexPatch_C2F      (~29.8K params) — PERSISTENT learned feature textures (K=4, 32^2x4) shared
                                         across 16 non-overlapping 7x7 patches (49->8 proj/patch)
  7. TexInputGlimpse   (~34.6K params) — INPUT ACTIVATION texture: coarse 7x7 glimpse predicts 64
                                         adaptive 2D coordinates to sample the 28x28 input image!

Exports seed-0 trained TexGlobal_C2F and TexPatch_C2F + 10K MNIST test set for native CUDA tex2D verification.
"""

import gzip
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


MNIST_DIR = Path("/home/rudy/repos/misc/learning/data/mnist")


def load_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, 1, rows, cols)
    return data.astype(np.float32) / 255.0


def load_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.astype(np.int64)


def load_mnist(device: str = "cuda"):
    x_tr = load_idx_images(MNIST_DIR / "train-images-idx3-ubyte.gz")
    y_tr = load_idx_labels(MNIST_DIR / "train-labels-idx1-ubyte.gz")
    x_te = load_idx_images(MNIST_DIR / "t10k-images-idx3-ubyte.gz")
    y_te = load_idx_labels(MNIST_DIR / "t10k-labels-idx1-ubyte.gz")
    # Standard MNIST normalization (fixed train mean/std)
    mean, std = 0.1307, 0.3081
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std
    return (
        torch.from_numpy(x_tr).to(device),
        torch.from_numpy(y_tr).to(device),
        torch.from_numpy(x_te).to(device),
        torch.from_numpy(y_te).to(device),
    )


# ---------------------------------------------------------------------------
# Models (~30K - 35K parameter budget + 109K MLP reference)
# ---------------------------------------------------------------------------

class CompactCNN(nn.Module):
    """3-layer compact CNN (~32.7K params)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),   # 14x14
            nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 7x7
            nn.Conv2d(48, 48, 3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(48, 10),
        )

    def forward(self, x):
        return self.net(x)


class CompactMLP(nn.Module):
    """Parameter-matched dense MLP (784 -> 44 -> 10 = 34,990 params)."""
    def __init__(self, hidden: int = 44):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, hidden), nn.GELU(),
            nn.Linear(hidden, 10),
        )

    def forward(self, x):
        return self.net(x)


class StandardMLP(nn.Module):
    """Wider dense MLP reference (784 -> 128 -> 64 -> 10 = 109,386 params)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128), nn.GELU(),
            nn.Linear(128, 64), nn.GELU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.net(x)


class TexGlobal(nn.Module):
    """PERSISTENT learned feature textures (K=8, R^2 x 4) + global 784->16 coordinate projection."""
    def __init__(self, K: int = 8, resolution: int = 24, channels: int = 4, hidden: int = 32):
        super().__init__()
        self.K = K
        self.resolution = resolution
        self.channels = channels
        self.proj = nn.Linear(784, 2 * K)
        with torch.no_grad():
            nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(784))
            nn.init.zeros_(self.proj.bias)
        self.textures = nn.Parameter(torch.randn(K, channels, resolution, resolution) * 0.05)
        self.readout = nn.Sequential(
            nn.Linear(K * channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 10),
        )

    def upsample_textures(self, new_res: int):
        if self.resolution == new_res:
            return
        with torch.no_grad():
            up = F.interpolate(self.textures.data, size=(new_res, new_res), mode="bilinear", align_corners=True)
        self.textures = nn.Parameter(up)
        self.resolution = new_res

    def forward(self, x):
        B = x.shape[0]
        xf = x.reshape(B, 784)
        uv = (2.0 * torch.sigmoid(self.proj(xf)) - 1.0).view(B, self.K, 2)
        uv_k = uv.permute(1, 0, 2).unsqueeze(2).contiguous()  # [K, B, 1, 2]
        z = F.grid_sample(self.textures, uv_k, mode="bilinear", padding_mode="border", align_corners=True)
        feats = z.squeeze(-1).permute(2, 0, 1).reshape(B, self.K * self.channels)
        return self.readout(feats)


class TexPatch(nn.Module):
    """PERSISTENT learned feature textures (K=4, R^2 x 4) shared across 16 non-overlapping 7x7 patches.
    Each 7x7 patch (49-D) is projected to K=4 learned 2D coordinates -> samples 4 persistent RGBA
    stroke/feature textures -> 16 feats/patch -> 256 -> 48 -> 10 (~29.8K params).
    """
    def __init__(self, K: int = 4, resolution: int = 32, channels: int = 4, hidden: int = 48):
        super().__init__()
        self.K = K
        self.resolution = resolution
        self.channels = channels
        self.patch_proj = nn.Linear(49, 2 * K)
        with torch.no_grad():
            nn.init.normal_(self.patch_proj.weight, std=1.0 / math.sqrt(49))
            nn.init.zeros_(self.patch_proj.bias)
        self.textures = nn.Parameter(torch.randn(K, channels, resolution, resolution) * 0.05)
        self.readout = nn.Sequential(
            nn.Linear(16 * K * channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 10),
        )

    def upsample_textures(self, new_res: int):
        if self.resolution == new_res:
            return
        with torch.no_grad():
            up = F.interpolate(self.textures.data, size=(new_res, new_res), mode="bilinear", align_corners=True)
        self.textures = nn.Parameter(up)
        self.resolution = new_res

    def forward(self, x):
        B = x.shape[0]
        # [B, 1, 28, 28] -> 4x4 grid of 7x7 patches -> [B, 16, 49]
        patches = x.unfold(2, 7, 7).unfold(3, 7, 7).contiguous().view(B * 16, 49)
        uv = (2.0 * torch.sigmoid(self.patch_proj(patches)) - 1.0).view(B * 16, self.K, 2)
        uv_k = uv.permute(1, 0, 2).unsqueeze(2).contiguous()  # [K, B*16, 1, 2]
        z = F.grid_sample(self.textures, uv_k, mode="bilinear", padding_mode="border", align_corners=True)
        feats = z.squeeze(-1).permute(2, 0, 1).reshape(B, 16 * self.K * self.channels)
        return self.readout(feats)


class TexInputGlimpse(nn.Module):
    """INPUT ACTIVATION texture: coarse 7x7 pooled image predicts M=64 adaptive 2D coordinates
    that sample the 28x28 input image via bilinear texture lookup (grid_sample), plus fixed
    learned base coordinates (residual deformable glimpse, ~34.6K params).
    """
    def __init__(self, n_glimpses: int = 64):
        super().__init__()
        self.M = n_glimpses
        self.base_coords = nn.Parameter(torch.rand(1, n_glimpses, 2) * 1.4 - 0.7)  # in [-0.7, 0.7]
        self.coord_net = nn.Sequential(
            nn.AvgPool2d(4),       # 28x28 -> 7x7 = 49
            nn.Flatten(),
            nn.Linear(49, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 2 * n_glimpses),
        )
        # Initialize coordinate offsets small so glimpses start well-spread
        with torch.no_grad():
            self.coord_net[-1].weight.mul_(0.1)
            self.coord_net[-1].bias.zero_()
        self.head = nn.Sequential(
            nn.Linear(n_glimpses * 3, 108),  # sampled intensity + (u, v) coords
            nn.GELU(),
            nn.Linear(108, 10),
        )

    def forward(self, x):
        B = x.shape[0]
        delta = 0.35 * torch.tanh(self.coord_net(x).view(B, self.M, 2))
        uv = torch.clamp(self.base_coords + delta, -1.0, 1.0)
        # Texture IS the input image x: [B, 1, 28, 28] sampled at B-specific adaptive coords!
        sampled = F.grid_sample(x, uv.unsqueeze(2), mode="bilinear", padding_mode="border", align_corners=True)
        vals = sampled[:, 0, :, 0]  # [B, M]
        feats = torch.cat([vals, uv.reshape(B, 2 * self.M)], dim=-1)
        return self.head(feats)


def count_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def train_model(
    name: str,
    x_tr: torch.Tensor, y_tr: torch.Tensor,
    x_te: torch.Tensor, y_te: torch.Tensor,
    seed: int = 0,
    epochs: int = 15,
    batch_size: int = 256,
) -> Tuple[nn.Module, Dict]:
    torch.manual_seed(seed)
    c2f_schedule = None
    if name == "CompactCNN":
        m = CompactCNN().cuda()
        lr = 2e-3
    elif name == "CompactMLP":
        m = CompactMLP(hidden=44).cuda()
        lr = 3e-3
    elif name == "StandardMLP_109K":
        m = StandardMLP().cuda()
        lr = 3e-3
    elif name == "TexGlobal_Naive":
        m = TexGlobal(K=8, resolution=24, channels=4, hidden=32).cuda()
        lr = 5e-3
    elif name == "TexGlobal_C2F":
        m = TexGlobal(K=8, resolution=4, channels=4, hidden=32).cuda()
        lr = 5e-3
        c2f_schedule = {0: 4, 4: 12, 8: 24}  # progressive mipmap resolution at epochs 0, 4, 8
    elif name == "TexPatch_C2F":
        m = TexPatch(K=4, resolution=4, channels=4, hidden=48).cuda()
        lr = 5e-3
        c2f_schedule = {0: 4, 4: 16, 8: 32}
    elif name == "TexInputGlimpse":
        m = TexInputGlimpse(n_glimpses=64).cuda()
        lr = 3e-3
    else:
        raise ValueError(name)

    N = x_tr.shape[0]
    g = torch.Generator(device="cuda").manual_seed(1000 + seed)

    def make_opt(cur_lr):
        return torch.optim.AdamW(m.parameters(), lr=cur_lr, weight_decay=1e-4)

    opt = make_opt(lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for ep in range(epochs):
        if c2f_schedule is not None and ep in c2f_schedule and ep > 0:
            m.upsample_textures(c2f_schedule[ep])
            cur_lr = sched.get_last_lr()[0]
            opt = make_opt(cur_lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - ep), eta_min=lr * 0.02)

        m.train()
        perm = torch.randperm(N, generator=g, device="cuda")
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            bx, by = x_tr[idx], y_tr[idx]
            opt.zero_grad(set_to_none=True)
            logits = m(bx)
            loss = F.cross_entropy(logits, by)
            if isinstance(m, (TexGlobal, TexPatch)):
                t = m.textures
                tv = (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean() + (t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2).mean()
                loss = loss + 1e-4 * tv
            loss.backward()
            opt.step()
        sched.step()

    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0

    m.eval()
    with torch.no_grad():
        tr_acc = float((m(x_tr).argmax(dim=-1) == y_tr).float().mean().item()) * 100.0
        te_logits = m(x_te)
        te_acc = float((te_logits.argmax(dim=-1) == y_te).float().mean().item()) * 100.0
        te_loss = float(F.cross_entropy(te_logits, y_te).item())

    nparams = count_params(m)
    return m, {
        "model": name,
        "seed": seed,
        "params": nparams,
        "fp32_bytes": nparams * 4,
        "train_sec": train_sec,
        "train_acc": tr_acc,
        "test_acc": te_acc,
        "test_loss": te_loss,
    }


def benchmark_latencies(models_s0: Dict[str, nn.Module]) -> list:
    """Measure PyTorch FP32 & FP16 inference latency at batch 1, 32, 256, 4096 (§8)."""
    recs = []
    for name, m in models_s0.items():
        m = m.cuda().eval()
        for fmt, dtype in [("pytorch_fp32", torch.float32), ("pytorch_fp16", torch.float16)]:
            m_use = m if dtype == torch.float32 else None
            if dtype == torch.float16:
                import copy
                m_use = copy.deepcopy(m).half().eval()
            for bs in [1, 32, 256, 4096]:
                x = torch.randn((bs, 1, 28, 28), device="cuda", dtype=dtype)
                with torch.inference_mode():
                    for _ in range(10):
                        m_use(x)
                    torch.cuda.synchronize()
                    ms = []
                    for _ in range(40):
                        s = torch.cuda.Event(enable_timing=True)
                        e = torch.cuda.Event(enable_timing=True)
                        s.record()
                        m_use(x)
                        e.record()
                        e.synchronize()
                        ms.append(float(s.elapsed_time(e)))
                med = float(np.percentile(ms, 50))
                p95 = float(np.percentile(ms, 95))
                recs.append({
                    "model": name, "backend": fmt, "batch": bs,
                    "median_ms": med, "p95_ms": p95,
                    "imgs_per_s": bs / (med * 1e-3),
                })
    return recs


def export_for_cuda(models_s0: Dict[str, nn.Module], x_te: torch.Tensor, y_te: torch.Tensor, out_dir: Path):
    """Export trained TexGlobal_C2F & TexPatch_C2F + 10K MNIST test set for native CUDA tex2D verification."""
    edir = out_dir / "exports"
    edir.mkdir(parents=True, exist_ok=True)

    # Save 10K test images [10000, 784] float32 + labels [10000] int32
    x_te.reshape(10000, 784).cpu().numpy().astype(np.float32).tofile(edir / "mnist_test_x.bin")
    y_te.cpu().numpy().astype(np.int32).tofile(edir / "mnist_test_y.bin")

    # Also save patchified test images [10000, 16, 49] float32
    patches = x_te.unfold(2, 7, 7).unfold(3, 7, 7).contiguous().view(10000, 16, 49)
    patches.cpu().numpy().astype(np.float32).tofile(edir / "mnist_test_patches.bin")

    meta = {}

    # 1. TexGlobal_C2F
    tg: TexGlobal = models_s0["TexGlobal_C2F"]
    tg_tex = tg.textures.permute(0, 2, 3, 1).contiguous().detach().cpu().numpy().astype(np.float32)  # [K, R, R, 4]
    tg_tex.tofile(edir / "tex_global_tex.bin")
    tg.proj.weight.detach().cpu().numpy().astype(np.float32).tofile(edir / "tex_global_pw.bin")       # [16, 784]
    tg.proj.bias.detach().cpu().numpy().astype(np.float32).tofile(edir / "tex_global_pb.bin")         # [16]
    tg.readout[0].weight.detach().cpu().numpy().astype(np.float32).tofile(edir / "tex_global_w1.bin") # [32, 32]
    tg.readout[0].bias.detach().cpu().numpy().astype(np.float32).tofile(edir / "tex_global_b1.bin")   # [32]
    tg.readout[2].weight.detach().cpu().numpy().astype(np.float32).tofile(edir / "tex_global_w2.bin") # [10, 32]
    tg.readout[2].bias.detach().cpu().numpy().astype(np.float32).tofile(edir / "tex_global_b2.bin")   # [10]
    meta["TexGlobal_C2F"] = {
        "K": tg.K, "res": tg.resolution, "hidden": 32,
        "tex_min": float(tg_tex.min()), "tex_max": float(tg_tex.max()),
    }

    # 2. TexPatch_C2F
    tp: TexPatch = models_s0["TexPatch_C2F"]
    tp_tex = tp.textures.permute(0, 2, 3, 1).contiguous().detach().cpu().numpy().astype(np.float32)  # [K, R, R, 4]
    tp_tex.tofile(edir / "tex_patch_tex.bin")
    tp.patch_proj.weight.detach().cpu().numpy().astype(np.float32).tofile(edir / "tex_patch_pw.bin")  # [8, 49]
    tp.patch_proj.bias.detach().cpu().numpy().astype(np.float32).tofile(edir / "tex_patch_pb.bin")    # [8]
    tp.readout[0].weight.detach().cpu().numpy().astype(np.float32).tofile(edir / "tex_patch_w1.bin")  # [48, 256]
    tp.readout[0].bias.detach().cpu().numpy().astype(np.float32).tofile(edir / "tex_patch_b1.bin")    # [48]
    tp.readout[2].weight.detach().cpu().numpy().astype(np.float32).tofile(edir / "tex_patch_w2.bin")  # [10, 48]
    tp.readout[2].bias.detach().cpu().numpy().astype(np.float32).tofile(edir / "tex_patch_b2.bin")    # [10]
    meta["TexPatch_C2F"] = {
        "K": tp.K, "res": tp.resolution, "hidden": 48,
        "tex_min": float(tp_tex.min()), "tex_max": float(tp_tex.max()),
    }

    (edir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Exported TexGlobal_C2F & TexPatch_C2F + 10K MNIST test set to {edir}")


def main():
    out_dir = Path("results/mnist")
    out_dir.mkdir(parents=True, exist_ok=True)
    x_tr, y_tr, x_te, y_te = load_mnist("cuda")

    print("=== Phase 4 (§8): Real Data MNIST Benchmark (60K train / 10K test, 15 epochs, 3 seeds) ===")
    print(f"Device: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}\n")

    model_names = [
        "CompactCNN",
        "CompactMLP",
        "StandardMLP_109K",
        "TexGlobal_Naive",
        "TexGlobal_C2F",
        "TexPatch_C2F",
        "TexInputGlimpse",
    ]
    train_recs = []
    models_s0 = {}

    for name in model_names:
        rs = []
        for s in (0, 1, 2):
            m, r = train_model(name, x_tr, y_tr, x_te, y_te, seed=s, epochs=15, batch_size=256)
            rs.append(r)
            if s == 0:
                models_s0[name] = m
        train_recs.extend(rs)
        accs = [r["test_acc"] for r in rs]
        tsecs = [r["train_sec"] for r in rs]
        print(
            f"  {name:18s} ({rs[0]['params']:6d}p, {rs[0]['fp32_bytes']/1024:5.1f} KB) | "
            f"Test Acc = {np.mean(accs):5.2f} ± {np.std(accs):.2f}%  (max={max(accs):.2f}%) | "
            f"Train={np.mean(tsecs):.2f}s"
        )

    print("\n--- Benchmarking PyTorch Inference Latency (Batch 1 / 32 / 256 / 4096) ---")
    lat_recs = benchmark_latencies(models_s0)
    for name in model_names:
        r1 = next(r["median_ms"] for r in lat_recs if r["model"] == name and r["backend"] == "pytorch_fp16" and r["batch"] == 1)
        r32 = next(r["median_ms"] for r in lat_recs if r["model"] == name and r["backend"] == "pytorch_fp16" and r["batch"] == 32)
        r256 = next(r["median_ms"] for r in lat_recs if r["model"] == name and r["backend"] == "pytorch_fp16" and r["batch"] == 256)
        r4k = next(r["median_ms"] for r in lat_recs if r["model"] == name and r["backend"] == "pytorch_fp16" and r["batch"] == 4096)
        print(f"  {name:18s} FP16 | bs=1: {r1:.3f}ms  bs=32: {r32:.3f}ms  bs=256: {r256:.3f}ms  bs=4096: {r4k:.3f}ms ({4096/(r4k*1e-3)/1e6:.2f}M img/s)")

    export_for_cuda(models_s0, x_te, y_te, out_dir)
    (out_dir / "mnist_results.json").write_text(json.dumps({
        "train": train_recs,
        "latency": lat_recs,
    }, indent=2))
    print(f"\nSaved {out_dir / 'mnist_results.json'}")


if __name__ == "__main__":
    main()
