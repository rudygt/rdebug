#!/usr/bin/env python3
"""Diagnostic ablation for Trick #1 (TexFFN on TinyStories 19.4 MB).

Tests WHY v1 TexFFN_Parallel degraded vs DenseFFN_Small (1.4125 vs 1.3924 BPB):
  1. Bug fix: NEVER reset AdamW state for dense Transformer params (separate opt_tex or fixed 2-level mipmap).
  2. Clean residual init: zero-init out_proj + RMSNorm/LN on retrieved texture features.
  3. Disjoint 16-D slice vs Full-context (192->2G) coordinate addressing.
  4. Capacity scaling (G=12 vs G=24, 2-level mipmap 8^2 + 64^2 vs single-level 64^2).
  5. Iso-dense control (DenseFFN_Iso352) + eval-time texture ablation (zeroing textures at test time)
     to prove whether the sparse texture tables genuinely contribute beyond dense params!
"""

import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_PATH = Path("/home/rudy/repos/misc/learning/data/tinystories_valid.txt")


def load_tinystories(device: str = "cuda"):
    raw = DATA_PATH.read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    n = len(arr)
    n_tr, n_va = int(n * 0.90), int(n * 0.05)
    return (
        torch.from_numpy(arr[:n_tr]).to(device),
        torch.from_numpy(arr[n_tr : n_tr + n_va]).to(device),
        torch.from_numpy(arr[n_tr + n_va :]).to(device),
    )


class TexMemoryBranch(nn.Module):
    """Hardware-compatible 2D texture memory branch (1-level or 2-level mipmap).
    Supports either:
      - grouped_proj=True:  disjoint slices (d_model/G -> 2), matching zero-overhead grouped proj
      - grouped_proj=False: full-context Linear(d_model -> 2*G) so every texture sees full hidden state
    Uses 2-level mipmap (coarse 8^2 + fine R^2) when mipmap=True — zero optimizer resets needed!
    """

    def __init__(
        self,
        d_model: int = 192,
        n_groups: int = 12,
        fine_res: int = 64,
        coarse_res: int = 8,
        channels: int = 4,
        grouped_proj: bool = True,
        mipmap: bool = True,
        gated: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.G = n_groups
        self.channels = channels
        self.grouped_proj = grouped_proj
        self.mipmap = mipmap
        self.gated = gated

        if grouped_proj:
            assert d_model % n_groups == 0
            self.d_g = d_model // n_groups
            self.proj_w = nn.Parameter(torch.randn(n_groups, self.d_g, 2) / math.sqrt(self.d_g))
            self.proj_b = nn.Parameter(torch.zeros(n_groups, 2))
        else:
            self.proj = nn.Linear(d_model, n_groups * 2)

        # Persistent 2D RGBA textures (in hardware: 1 or 2 tex2DLayered lookups per group)
        self.tex_fine = nn.Parameter(torch.randn(n_groups, channels, fine_res, fine_res) * 0.1)
        if mipmap:
            self.tex_coarse = nn.Parameter(torch.randn(n_groups, channels, coarse_res, coarse_res) * 0.1)
        else:
            self.tex_coarse = None

        feat_dim = n_groups * channels
        self.feat_norm = nn.LayerNorm(feat_dim)
        self.gate_proj = nn.Linear(d_model, feat_dim) if gated else None
        self.out_proj = nn.Linear(feat_dim, d_model)
        # Zero-init out_proj so model starts IDENTICAL to DenseFFN_Small at step 0!
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, ablate_tex: bool = False) -> torch.Tensor:
        if ablate_tex:
            return torch.zeros_like(x)
        B, T, D = x.shape
        N = B * T
        if self.grouped_proj:
            xg = x.view(N, self.G, self.d_g)
            logits = torch.einsum("ngd,gdk->ngk", xg.float(), self.proj_w.float()) + self.proj_b.float()
        else:
            logits = self.proj(x).float().view(N, self.G, 2)

        # Map (-inf, inf) -> (-1, 1) smoothly via tanh (wider linear regime than sigmoid*2-1)
        uv = torch.tanh(logits)  # [N, G, 2]
        uv_g = uv.permute(1, 0, 2).unsqueeze(2).contiguous()  # [G, N, 1, 2]

        z = F.grid_sample(self.tex_fine.float(), uv_g, mode="bilinear", padding_mode="border", align_corners=True)
        if self.tex_coarse is not None:
            zc = F.grid_sample(self.tex_coarse.float(), uv_g, mode="bilinear", padding_mode="border", align_corners=True)
            z = z + zc

        feats = z.squeeze(-1).permute(2, 0, 1).reshape(B, T, self.G * self.channels).to(x.dtype)
        feats = self.feat_norm(feats)
        if self.gate_proj is not None:
            feats = feats * F.silu(self.gate_proj(x))
        return self.out_proj(feats)


class HybridBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, tex_cfg: dict | None = None):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.attn_proj = nn.Linear(d_model, d_model, bias=False)
        self.n_heads = n_heads
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = (
            nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
            if d_ff > 0 else None
        )
        self.tex_mem = TexMemoryBranch(d_model=d_model, **tex_cfg) if tex_cfg else None

    def forward(self, x: torch.Tensor, ablate_tex: bool = False) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
        x = x + self.attn_proj(y.transpose(1, 2).contiguous().view(B, T, C))
        h2 = self.ln2(x)
        out = 0.0
        if self.ffn is not None:
            out = out + self.ffn(h2)
        if self.tex_mem is not None:
            out = out + self.tex_mem(h2, ablate_tex=ablate_tex)
        return x + out


class HybridLM(nn.Module):
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6,
                 d_ff: int = 256, tex_cfg: dict | None = None):
        super().__init__()
        self.emb = nn.Embedding(256, d_model)
        self.pos = nn.Parameter(torch.randn(1, 256, d_model) * 0.02)
        self.blocks = nn.ModuleList([HybridBlock(d_model, n_heads, d_ff, tex_cfg) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 256)

    def forward(self, x_u8: torch.Tensor, ablate_tex: bool = False) -> torch.Tensor:
        T = x_u8.shape[1]
        h = self.emb(x_u8.long()) + self.pos[:, :T, :]
        for blk in self.blocks:
            h = blk(h, ablate_tex=ablate_tex)
        return self.head(self.ln_f(h))


def sample_batch(data: torch.Tensor, bs: int, seq_len: int, g: torch.Generator) -> torch.Tensor:
    starts = torch.randint(0, len(data) - seq_len - 1, (bs,), generator=g, device=data.device)
    offs = torch.arange(seq_len + 1, device=data.device)
    return data[starts[:, None] + offs[None, :]]


@torch.no_grad()
def eval_bpb(m: nn.Module, data: torch.Tensor, ablate_tex: bool = False, n_batches: int = 50, bs: int = 64):
    m.eval()
    g = torch.Generator(device=data.device).manual_seed(77777)
    losses, accs = [], []
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(n_batches):
            bx = sample_batch(data, bs, 192, g)
            logits = m(bx[:, :-1], ablate_tex=ablate_tex)
            tgt = bx[:, 1:].long()
            losses.append(float(F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1)).item()))
            accs.append(float((logits.argmax(dim=-1) == tgt).float().mean().item()))
    return float(np.mean(losses)) / math.log(2.0), float(np.mean(accs)) * 100.0


def run_one(name: str, d_ff: int, tex_cfg: dict | None, tr, va, te, tex_lr_mult: float = 2.0, steps: int = 2000, seed: int = 0):
    torch.manual_seed(seed)
    m = HybridLM(d_model=192, n_layers=4, n_heads=6, d_ff=d_ff, tex_cfg=tex_cfg).cuda()
    lr = 2.0e-3
    tex_p, dense_p = [], []
    for n, p in m.named_parameters():
        if "tex_fine" in n or "tex_coarse" in n:
            tex_p.append(p)
        else:
            dense_p.append(p)
    groups = [{"params": dense_p, "lr": lr, "weight_decay": 1e-2}]
    if tex_p:
        groups.append({"params": tex_p, "lr": lr * tex_lr_mult, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    g = torch.Generator(device="cuda").manual_seed(100 + seed)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        bx = sample_batch(tr, 64, 192, g)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = m(bx[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, 256), bx[:, 1:].long().reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0

    tr_bpb, _ = eval_bpb(m, tr, n_batches=30)
    te_bpb, te_acc = eval_bpb(m, te, n_batches=50)
    abl_bpb, _ = eval_bpb(m, te, ablate_tex=True, n_batches=50) if tex_cfg else (te_bpb, te_acc)
    total = sum(p.numel() for p in m.parameters())
    tex_n = sum(p.numel() for p in tex_p)
    print(
        f"  {name:26s} | dense={(total-tex_n)/1e6:.2f}M tex={tex_n/1e6:.2f}M | "
        f"Train={tr_bpb:.4f} Test={te_bpb:.4f} (Acc={te_acc:5.2f}%) | "
        f"AblateTex={abl_bpb:.4f} (d={abl_bpb - te_bpb:+.4f}) | {train_sec:.1f}s",
        flush=True,
    )
    return {
        "model": name, "seed": seed, "dense_params": total - tex_n, "tex_params": tex_n,
        "train_bpb": tr_bpb, "test_bpb": te_bpb, "test_acc_pct": te_acc,
        "ablate_tex_bpb": abl_bpb, "tex_contrib_bpb": abl_bpb - te_bpb, "train_sec": train_sec,
    }


def main():
    tr, va, te = load_tinystories("cuda")
    print("=== TexFFN Diagnostic Ablation (TinyStories 19.4 MB, 2,000 steps, seed=0) ===\n", flush=True)
    configs = [
        ("DenseFFN_Small_256",       256, None),
        ("DenseFFN_IsoDense_352",    352, None),
        ("DenseFFN_Wide_768",        768, None),
        ("TexFFN_Grp12_Mip64",       256, dict(n_groups=12, fine_res=64, coarse_res=8, grouped_proj=True,  mipmap=True,  gated=False)),
        ("TexFFN_Full12_Mip64",      256, dict(n_groups=12, fine_res=64, coarse_res=8, grouped_proj=False, mipmap=True,  gated=False)),
        ("TexFFN_Full24_Mip64",      256, dict(n_groups=24, fine_res=64, coarse_res=8, grouped_proj=False, mipmap=True,  gated=False)),
        ("TexFFN_Full24_Mip64_Gate", 256, dict(n_groups=24, fine_res=64, coarse_res=8, grouped_proj=False, mipmap=True,  gated=True)),
        ("TexFFN_Full24_Single64",   256, dict(n_groups=24, fine_res=64, coarse_res=8, grouped_proj=False, mipmap=False, gated=False)),
    ]
    recs = [run_one(n, dff, tc, tr, va, te, seed=0) for n, dff, tc in configs]
    out = Path("results/tex_ffn/tex_ffn_diag.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"records": recs}, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
