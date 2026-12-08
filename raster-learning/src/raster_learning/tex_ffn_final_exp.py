#!/usr/bin/env python3
"""Trick #1 Final Evaluation (Part A — TinyStories 19.4 MB, 2 seeds, FP32 + UNORM16):
Compares Dense FFN baselines against Continuous-2D `TexFFN` and Multi-Scale N-gram `TexEngram`.

Models (4-layer causal byte Transformer, d_model=192, 6 heads, T=192, 2,000 steps, bs=64):
  1. DenseFFN_Small_256      (d_ff=256, 1.14M dense,  0.00M tex)
  2. DenseFFN_IsoDense_352   (d_ff=352, 1.28M dense,  0.00M tex)  [iso-dense-FLOP control]
  3. DenseFFN_Wide_768       (d_ff=768, 1.92M dense,  0.00M tex)  [3x wide FFN target]
  4. TexFFN_Cont2D_Grp12_64  (d_ff=256 + clean gradient-decoupled 12x 2D bilinear 8^2+64^2)
  5. TexEngram_64_NoGate     (d_ff=256 + 12x 64^2  n-gram tex2D, ungated, 1.17M dense)
  6. TexEngram_64_Gate       (d_ff=256 + 12x 64^2  n-gram tex2D + sigmoid context gate)
  7. TexEngram_128_Gate      (d_ff=256 + 12x 128^2 n-gram tex2D + sigmoid context gate)
  8. TexEngram_256_Gate      (d_ff=256 + 12x 256^2 n-gram tex2D + sigmoid context gate)

Also evaluates exact post-training UNORM16 quantization (per-layer affine [min, max] -> uint16 -> float)
and test-time texture ablation (zeroing texture output) for every texture model.
"""

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_PATH = Path("/home/rudy/repos/misc/learning/data/tinystories_valid.txt")

# Multi-scale byte n-gram hash spec (exact match to native/cuda_texture/tex_engram_bench.cu)
ENGRAM_PRIMES = [
    (2, 1315423911, 2654435761), (2, 2246822519, 3266489917),
    (3, 1315423911,  668265263), (3, 2246822519,  374761393), (3, 3266489917, 2654435761),
    (4, 1315423911,  374761393), (4, 2246822519,  668265263), (4, 2654435761, 1597334677),
    (5, 1315423911, 1597334677), (5, 3266489917,  374761393),
    (6, 2246822519, 1597334677), (6, 2654435761,  668265263),
]


def load_tinystories(device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw = DATA_PATH.read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    n = len(arr)
    n_tr, n_va = int(n * 0.90), int(n * 0.05)
    return (
        torch.from_numpy(arr[:n_tr]).to(device),
        torch.from_numpy(arr[n_tr : n_tr + n_va]).to(device),
        torch.from_numpy(arr[n_tr + n_va :]).to(device),
    )


@torch.no_grad()
def compute_ngram_tex_idx(x_u8: torch.Tensor, res: int) -> torch.Tensor:
    x = x_u8.long()
    mod = res * res
    shifts = [x]
    for k in range(1, 6):
        z = torch.zeros_like(x)
        z[:, k:] = x[:, :-k]
        shifts.append(z)
    idxs = []
    for n_len, p1, p2 in ENGRAM_PRIMES:
        h = torch.full_like(x, p2 & 0x7FFFFFFF)
        for k in range(n_len):
            h = (h * p1 + shifts[k] * (257 + 31 * k)) & 0x7FFFFFFF
        h = ((h ^ (h >> 15)) * 2246822519) & 0x7FFFFFFF
        idxs.append(h % mod)
    return torch.stack(idxs, dim=-1)  # [B, T, 12]


class CleanCont2DTexBranch(nn.Module):
    """Gradient-decoupled continuous 2D bilinear texture branch (grouped 16->2 + 8^2 smooth + 64^2 fine)."""

    def __init__(self, d_model: int = 192, n_groups: int = 12, fine_res: int = 64, coarse_res: int = 8, channels: int = 4):
        super().__init__()
        self.G, self.C, self.d_g = n_groups, channels, d_model // n_groups
        self.proj_w = nn.Parameter(torch.randn(n_groups, self.d_g, 2) / math.sqrt(self.d_g))
        self.proj_b = nn.Parameter(torch.zeros(n_groups, 2))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, coarse_res), torch.linspace(-1, 1, coarse_res), indexing="ij")
        basis = torch.stack([xx, yy, xx * yy, (xx ** 2 - yy ** 2) * 0.5], dim=0)
        self.tex_coarse = nn.Parameter(basis.unsqueeze(0).repeat(n_groups, 1, 1, 1) * 0.1)
        self.tex_fine = nn.Parameter(torch.zeros(n_groups, channels, fine_res, fine_res))
        self.out_proj = nn.Linear(n_groups * channels, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def forward(self, x: torch.Tensor, tex_idx=None, ablate_tex: bool = False) -> torch.Tensor:
        if ablate_tex:
            return torch.zeros_like(x)
        B, T, D = x.shape
        N = B * T
        xin = x.detach().view(N, self.G, self.d_g).float()
        logits = torch.einsum("ngd,gdk->ngk", xin, self.proj_w.float()) + self.proj_b.float()
        uv = torch.tanh(logits).permute(1, 0, 2).unsqueeze(2).contiguous()
        zc = F.grid_sample(self.tex_coarse.float(), uv, mode="bilinear", padding_mode="border", align_corners=True)
        zf = F.grid_sample(self.tex_fine.float(), uv.detach(), mode="bilinear", padding_mode="border", align_corners=True)
        feats = (zc + zf).squeeze(-1).permute(2, 0, 1).reshape(B, T, self.G * self.C).to(x.dtype)
        return self.out_proj(feats)

    @torch.no_grad()
    def quantize_unorm16_inplace(self):
        for p in (self.tex_coarse, self.tex_fine):
            lo, hi = p.data.min(), p.data.max()
            scale = max(float(hi - lo), 1e-8)
            q = torch.round((p.data - lo) / scale * 65535.0).clamp(0, 65535)
            p.data.copy_(q / 65535.0 * scale + lo)


class EngramTexBranch(nn.Module):
    """Multi-scale n-gram hash-addressed 2D texture memory branch (exact 1:1 with tex2DLayered UNORM16)."""

    def __init__(self, d_model: int = 192, n_groups: int = 12, res: int = 128, channels: int = 4, gated: bool = True):
        super().__init__()
        self.G, self.res, self.C = n_groups, res, channels
        self.tables = nn.Parameter(torch.zeros(n_groups * res * res, channels))
        self.register_buffer("g_offs", torch.arange(n_groups, dtype=torch.long) * (res * res))
        feat_dim = n_groups * channels
        self.norm = nn.RMSNorm(feat_dim)
        self.gate = nn.Linear(d_model, feat_dim, bias=True) if gated else None
        self.out_proj = nn.Linear(feat_dim, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def forward(self, x: torch.Tensor, tex_idx: torch.Tensor, ablate_tex: bool = False) -> torch.Tensor:
        if ablate_tex:
            return torch.zeros_like(x)
        B, T, _ = x.shape
        flat_idx = (tex_idx + self.g_offs).reshape(-1)
        z = F.embedding(flat_idx, self.tables).view(B, T, self.G * self.C).to(x.dtype)
        z = self.norm(z)
        if self.gate is not None:
            z = z * torch.sigmoid(self.gate(x))
        return self.out_proj(z)

    @torch.no_grad()
    def quantize_unorm16_inplace(self):
        # Single affine [lo, hi] per layer matching cudaTextureObject_t tex_scale / tex_offset
        lo, hi = self.tables.data.min(), self.tables.data.max()
        scale = max(float(hi - lo), 1e-8)
        q = torch.round((self.tables.data - lo) / scale * 65535.0).clamp(0, 65535)
        self.tables.data.copy_(q / 65535.0 * scale + lo)


class HybridBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, mode: str = "none", res: int = 64, gated: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.attn_proj = nn.Linear(d_model, d_model, bias=False)
        self.n_heads = n_heads
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        if mode == "cont2d":
            self.tex = CleanCont2DTexBranch(d_model, 12, fine_res=res)
        elif mode == "engram":
            self.tex = EngramTexBranch(d_model, 12, res=res, gated=gated)
        else:
            self.tex = None

    def forward(self, x: torch.Tensor, tex_idx=None, ablate_tex: bool = False) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
        x = x + self.attn_proj(y.transpose(1, 2).contiguous().view(B, T, C))
        h = self.ln2(x)
        out = self.ffn(h) + (self.tex(h, tex_idx, ablate_tex=ablate_tex) if self.tex is not None else 0.0)
        return x + out


class HybridLM(nn.Module):
    def __init__(self, d_ff: int = 256, mode: str = "none", res: int = 64, gated: bool = True):
        super().__init__()
        self.mode, self.res = mode, res
        self.emb = nn.Embedding(256, 192)
        self.pos = nn.Parameter(torch.randn(1, 256, 192) * 0.02)
        self.blocks = nn.ModuleList([HybridBlock(192, 6, d_ff, mode, res, gated) for _ in range(4)])
        self.ln_f = nn.LayerNorm(192)
        self.head = nn.Linear(192, 256)

    def forward(self, x_u8: torch.Tensor, ablate_tex: bool = False) -> torch.Tensor:
        tex_idx = compute_ngram_tex_idx(x_u8, self.res) if self.mode == "engram" else None
        h = self.emb(x_u8.long()) + self.pos[:, : x_u8.shape[1], :]
        for blk in self.blocks:
            h = blk(h, tex_idx, ablate_tex=ablate_tex)
        return self.head(self.ln_f(h))

    def quantize_textures_unorm16(self):
        for blk in self.blocks:
            if blk.tex is not None:
                blk.tex.quantize_unorm16_inplace()


def sample_batch(data: torch.Tensor, bs: int, seq_len: int, g: torch.Generator) -> torch.Tensor:
    starts = torch.randint(0, len(data) - seq_len - 1, (bs,), generator=g, device=data.device)
    offs = torch.arange(seq_len + 1, device=data.device)
    return data[starts[:, None] + offs[None, :]]


@torch.no_grad()
def eval_bpb(m: nn.Module, data: torch.Tensor, ablate_tex: bool = False, n_batches: int = 60) -> Tuple[float, float]:
    m.eval()
    g = torch.Generator(device=data.device).manual_seed(77777)
    losses, accs = [], []
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(n_batches):
            bx = sample_batch(data, 64, 192, g)
            lg = m(bx[:, :-1], ablate_tex=ablate_tex)
            tgt = bx[:, 1:].long()
            losses.append(float(F.cross_entropy(lg.reshape(-1, 256), tgt.reshape(-1)).item()))
            accs.append(float((lg.argmax(-1) == tgt).float().mean().item()))
    return float(np.mean(losses)) / math.log(2.0), float(np.mean(accs)) * 100.0


def run_one(name: str, d_ff: int, mode: str, res: int, gated: bool, tr, va, te, steps: int = 2000, seed: int = 0):
    torch.manual_seed(seed)
    m = HybridLM(d_ff=d_ff, mode=mode, res=res, gated=gated).cuda()
    tex_p, dense_p = [], []
    for n, p in m.named_parameters():
        if "tables" in n or "tex_fine" in n or "tex_coarse" in n:
            tex_p.append(p)
        else:
            dense_p.append(p)
    lr = 2.0e-3
    groups = [{"params": dense_p, "lr": lr, "weight_decay": 1e-2}]
    if tex_p:
        tex_lr = 8.0e-3 if mode == "engram" else 6.0e-3
        tex_wd = 0.0 if mode == "engram" else 1e-3
        groups.append({"params": tex_p, "lr": tex_lr, "weight_decay": tex_wd})
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    g = torch.Generator(device="cuda").manual_seed(100 + seed)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        bx = sample_batch(tr, 64, 192, g)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m(bx[:, :-1]).reshape(-1, 256), bx[:, 1:].long().reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense_p, 1.0)
        if tex_p:
            torch.nn.utils.clip_grad_norm_(tex_p, 1.0)
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0

    tr_bpb, _ = eval_bpb(m, tr, n_batches=30)
    va_bpb, _ = eval_bpb(m, va, n_batches=40)
    te_bpb, te_acc = eval_bpb(m, te, n_batches=60)
    abl_bpb, _ = eval_bpb(m, te, ablate_tex=True, n_batches=60) if mode != "none" else (te_bpb, te_acc)

    # Sample story snippet before quantizing
    m.eval()
    prompt = te[0:96].unsqueeze(0).clone().long()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(100):
            lg = m(prompt[:, -192:])[:, -1, :] / 0.8
            nxt = torch.multinomial(F.softmax(lg.float(), dim=-1), 1)
            prompt = torch.cat([prompt, nxt], dim=1)
    samp = bytes(prompt[0, 96:].cpu().tolist()).decode("utf-8", errors="replace").replace("\n", " / ")

    # Exact post-training UNORM16 quantization eval
    if mode != "none":
        m.quantize_textures_unorm16()
        te_u16_bpb, te_u16_acc = eval_bpb(m, te, n_batches=60)
    else:
        te_u16_bpb, te_u16_acc = te_bpb, te_acc

    tot = sum(p.numel() for p in m.parameters())
    tn = sum(p.numel() for p in tex_p)
    return {
        "model": name, "seed": seed, "mode": mode, "res": res,
        "dense_params": int(tot - tn), "tex_params": int(tn), "total_params": int(tot),
        "train_sec": train_sec, "train_bpb": tr_bpb, "val_bpb": va_bpb,
        "test_bpb": te_bpb, "test_acc_pct": te_acc,
        "test_u16_bpb": te_u16_bpb, "test_u16_acc_pct": te_u16_acc,
        "u16_delta_bpb": te_u16_bpb - te_bpb,
        "ablate_tex_bpb": abl_bpb, "tex_contrib_bpb": abl_bpb - te_bpb,
        "sample": samp,
    }


def main():
    out_dir = Path("results/tex_ffn")
    out_dir.mkdir(parents=True, exist_ok=True)
    tr, va, te = load_tinystories("cuda")

    print("=== Trick #1 Final Eval: DenseFFN vs Continuous-2D TexFFN vs Multi-Scale TexEngram ===", flush=True)
    print(f"TinyStories 19.4 MB | 2,000 steps, bs=64, T=192 | 2 seeds + exact UNORM16 eval\n", flush=True)

    specs = [
        ("DenseFFN_Small_256",     256, "none",    0, False),
        ("DenseFFN_IsoDense_352",  352, "none",    0, False),
        ("DenseFFN_Wide_768",      768, "none",    0, False),
        ("TexFFN_Cont2D_Grp12_64", 256, "cont2d", 64, False),
        ("TexEngram_64_NoGate",    256, "engram", 64, False),
        ("TexEngram_64_Gate",      256, "engram", 64, True),
        ("TexEngram_128_Gate",     256, "engram",128, True),
        ("TexEngram_256_Gate",     256, "engram",256, True),
    ]

    records = []
    for name, dff, mode, res, gated in specs:
        rs = [run_one(name, dff, mode, res, gated, tr, va, te, steps=2000, seed=s) for s in (0, 1)]
        records.extend(rs)
        r0 = rs[0]
        te_m, te_s = float(np.mean([r["test_bpb"] for r in rs])), float(np.std([r["test_bpb"] for r in rs]))
        u16_m = float(np.mean([r["test_u16_bpb"] for r in rs]))
        acc_m = float(np.mean([r["test_acc_pct"] for r in rs]))
        tr_m = float(np.mean([r["train_bpb"] for r in rs]))
        abl_m = float(np.mean([r["ablate_tex_bpb"] for r in rs]))
        print(
            f"  {name:24s} | dense={r0['dense_params']/1e6:.2f}M tex={r0['tex_params']/1e6:5.2f}M | "
            f"Tr={tr_m:.4f} Te={te_m:.4f}±{te_s:.4f} (U16={u16_m:.4f}, d={u16_m-te_m:+.5f}) Acc={acc_m:5.2f}% | Abl={abl_m:.3f}",
            flush=True,
        )
        print(f"    sample: \"{r0['sample'][:100]}\"", flush=True)

    out_path = out_dir / "tex_ffn_final_results.json"
    out_path.write_text(json.dumps({"records": records}, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
