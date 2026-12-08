#!/usr/bin/env python3
"""Trick #1 Experiment (Part A — Real Language Modeling Quality on TinyStories 19.4 MB):
Transformer FFN + Parallel Sparse Texture Memory Branch (`TexFFN_Parallel`)!

Compares 4 Byte-Level Causal Transformers (4 layers, d_model=192, 6 heads, T=192 bytes)
on `tinystories_valid.txt` (19.4 MB: 17.4M train / 1.0M val / 1.0M test bytes):
  1. DenseFFN_Small   — compact FFN (192 -> 256 -> 192), 1.05M params (low-FLOP baseline)
  2. DenseFFN_Wide    — standard 4x FFN (192 -> 768 -> 192), 1.92M params (2.5x more FFN FLOPs)
  3. TexFFN_Parallel  — SAME compact FFN (192 -> 256 -> 192) + parallel Grouped Texture Memory:
                        G=12 groups of 16-D -> 12 learned 2D coords -> 12x (64^2 x 4) textures
                        (786K sparse memory params across 4 layers, coarse-to-fine 8->24->64,
                        only 4 texels touched per group -> O(1) compute!) -> Linear(48 -> 192)
  4. TexFFN_LargeMem  — SAME compact FFN (192 -> 256 -> 192) + 12x (128^2 x 4) textures
                        (+3.15M sparse memory params in 6.3 MB UNORM16, SAME O(1) compute!)
  5. TexFFN_NoDense   — Ablation: Texture Memory branch ONLY (no dense FFN inside blocks)

All trained for 2,000 steps (bs=64, 192B = 24.6M bytes seen), BF16 AMP, AdamW + cosine.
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


def load_tinystories(device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw = DATA_PATH.read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    n = len(arr)
    n_tr = int(n * 0.90)
    n_va = int(n * 0.05)
    return (
        torch.from_numpy(arr[:n_tr]).to(device),
        torch.from_numpy(arr[n_tr : n_tr + n_va]).to(device),
        torch.from_numpy(arr[n_tr + n_va :]).to(device),
    )


class GroupedTexMemory(nn.Module):
    """Grouped Multi-Head 2D Texture Memory Branch (Trick #1 + Trick #3):
    Splits h in R^{d_model} into G groups of d_g = d_model // G (16-D).
    Each group projects d_g -> 2 coords (u, v) via sigmoid -> samples its own R x R x 4 texture
    -> concatenates G*4 features -> Linear(G*4 -> d_model) with learned residual gate.
    """
    def __init__(self, d_model: int = 192, n_groups: int = 12, init_res: int = 8, channels: int = 4):
        super().__init__()
        assert d_model % n_groups == 0
        self.d_model = d_model
        self.G = n_groups
        self.d_g = d_model // n_groups  # 16
        self.res = init_res
        self.channels = channels

        # Grouped projection weights: [G, d_g, 2] + bias [G, 2] -> only 12*16*2 = 384 params!
        self.proj_w = nn.Parameter(torch.randn(n_groups, self.d_g, 2) / math.sqrt(self.d_g))
        self.proj_b = nn.Parameter(torch.zeros(n_groups, 2))
        # Persistent learned 2D RGBA textures: [G, 4, R, R]
        self.textures = nn.Parameter(torch.randn(n_groups, channels, init_res, init_res) * 0.05)
        self.out_proj = nn.Linear(n_groups * channels, d_model)
        # Initialize out_proj small so parallel residual starts clean and doesn't destabilize attention
        with torch.no_grad():
            self.out_proj.weight.mul_(0.3)
            self.out_proj.bias.zero_()

    def upsample(self, new_res: int):
        if self.res == new_res:
            return
        with torch.no_grad():
            up = F.interpolate(self.textures.data, size=(new_res, new_res), mode="bilinear", align_corners=True)
        self.textures = nn.Parameter(up)
        self.res = new_res

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model]
        B, T, D = x.shape
        N = B * T
        xg = x.view(N, self.G, self.d_g)  # [N, G, 16]
        # Grouped tiny projection in FP32 for clean coordinate precision
        logits = torch.einsum("ngd,gdk->ngk", xg.float(), self.proj_w.float()) + self.proj_b.float()  # [N, G, 2]
        uv = 2.0 * torch.sigmoid(logits) - 1.0  # [N, G, 2] in (-1, 1)
        uv_g = uv.permute(1, 0, 2).unsqueeze(2).contiguous()  # [G, N, 1, 2]
        # Batched hardware-compatible bilinear lookup across all G textures
        z = F.grid_sample(self.textures.float(), uv_g, mode="bilinear", padding_mode="border", align_corners=True)
        # z: [G, 4, N, 1] -> [N, G*4]
        feats = z.squeeze(-1).permute(2, 0, 1).reshape(B, T, self.G * self.channels).to(x.dtype)
        return self.out_proj(feats)


class HybridTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, tex_groups: int = 0, tex_init_res: int = 8):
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
        self.tex_mem = (
            GroupedTexMemory(d_model, n_groups=tex_groups, init_res=tex_init_res, channels=4)
            if tex_groups > 0 else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
            out = out + self.tex_mem(h2)
        return x + out


class TexFFNByteLM(nn.Module):
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6,
                 d_ff: int = 256, tex_groups: int = 0, tex_init_res: int = 8):
        super().__init__()
        self.emb = nn.Embedding(256, d_model)
        self.pos = nn.Parameter(torch.randn(1, 256, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            HybridTransformerBlock(d_model, n_heads, d_ff, tex_groups, tex_init_res)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 256)

    def upsample_textures(self, new_res: int):
        for blk in self.blocks:
            if blk.tex_mem is not None:
                blk.tex_mem.upsample(new_res)

    def forward(self, x_u8: torch.Tensor) -> torch.Tensor:
        T = x_u8.shape[1]
        h = self.emb(x_u8.long()) + self.pos[:, :T, :]
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h))


def sample_batch(data: torch.Tensor, bs: int, seq_len: int, g: torch.Generator) -> torch.Tensor:
    starts = torch.randint(0, len(data) - seq_len - 1, (bs,), generator=g, device=data.device)
    offs = torch.arange(seq_len + 1, device=data.device)
    return data[starts[:, None] + offs[None, :]]


@torch.no_grad()
def eval_bpb(m: nn.Module, data: torch.Tensor, seq_len: int = 192, n_batches: int = 50, bs: int = 64) -> Tuple[float, float]:
    m.eval()
    g = torch.Generator(device=data.device).manual_seed(77777)
    losses, accs = [], []
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(n_batches):
            bx = sample_batch(data, bs, seq_len, g)
            logits = m(bx[:, :-1])
            tgt = bx[:, 1:].long()
            loss = F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1))
            losses.append(float(loss.item()))
            accs.append(float((logits.argmax(dim=-1) == tgt).float().mean().item()))
    return float(np.mean(losses)) / math.log(2.0), float(np.mean(accs)) * 100.0


def count_params_breakdown(m: TexFFNByteLM) -> Dict[str, int]:
    total = sum(p.numel() for p in m.parameters())
    tex = sum(blk.tex_mem.textures.numel() for blk in m.blocks if blk.tex_mem is not None)
    return {"total_params": int(total), "dense_params": int(total - tex), "tex_params": int(tex)}


def run_model(name: str, tr: torch.Tensor, va: torch.Tensor, te: torch.Tensor, steps: int = 2000, bs: int = 64, seed: int = 0):
    torch.manual_seed(seed)
    c2f = {}
    if name == "DenseFFN_Small":
        m = TexFFNByteLM(d_model=192, n_layers=4, n_heads=6, d_ff=256, tex_groups=0).cuda()
    elif name == "DenseFFN_Wide":
        m = TexFFNByteLM(d_model=192, n_layers=4, n_heads=6, d_ff=768, tex_groups=0).cuda()
    elif name == "TexFFN_Parallel_64":
        m = TexFFNByteLM(d_model=192, n_layers=4, n_heads=6, d_ff=256, tex_groups=12, tex_init_res=8).cuda()
        c2f = {400: 24, 900: 64}
    elif name == "TexFFN_Parallel_128":
        m = TexFFNByteLM(d_model=192, n_layers=4, n_heads=6, d_ff=256, tex_groups=12, tex_init_res=8).cuda()
        c2f = {400: 32, 900: 128}
    elif name == "TexFFN_NoDense_64":
        m = TexFFNByteLM(d_model=192, n_layers=4, n_heads=6, d_ff=0, tex_groups=12, tex_init_res=8).cuda()
        c2f = {400: 24, 900: 64}
    else:
        raise ValueError(name)

    lr = 2.0e-3
    def make_opt(cur_lr):
        # Slightly higher LR for sparse texture tables so visited texels adapt fast!
        tex_p, dense_p = [], []
        for n, p in m.named_parameters():
            if "textures" in n:
                tex_p.append(p)
            else:
                dense_p.append(p)
        groups = [{"params": dense_p, "lr": cur_lr, "weight_decay": 1e-2}]
        if tex_p:
            groups.append({"params": tex_p, "lr": cur_lr * 3.0, "weight_decay": 0.0})
        return torch.optim.AdamW(groups)

    opt = make_opt(lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    g = torch.Generator(device="cuda").manual_seed(100 + seed)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    m.train()

    for step in range(steps):
        if step in c2f:
            m.upsample_textures(c2f[step])
            cur_lr = sched.get_last_lr()[0]
            opt = make_opt(cur_lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps - step), eta_min=lr * 0.05)

        bx = sample_batch(tr, bs, 192, g)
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
    va_bpb, va_acc = eval_bpb(m, va, 192, n_batches=40, bs=64)
    te_bpb, te_acc = eval_bpb(m, te, 192, n_batches=60, bs=64)
    fp = count_params_breakdown(m)

    # Quick generated story snippet
    m.eval()
    prompt = te[0:96].unsqueeze(0).clone().long()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(100):
            lg = m(prompt[:, -192:])[:, -1, :] / 0.8
            nxt = torch.multinomial(F.softmax(lg.float(), dim=-1), 1)
            prompt = torch.cat([prompt, nxt], dim=1)
    samp = bytes(prompt[0, 96:].cpu().tolist()).decode("utf-8", errors="replace").replace("\n", " / ")

    return {
        "model": name,
        "seed": seed,
        **fp,
        "train_sec": train_sec,
        "val_bpb": va_bpb,
        "test_bpb": te_bpb,
        "test_acc_pct": te_acc,
        "sample": samp,
    }


def main():
    out_dir = Path("results/tex_ffn")
    out_dir.mkdir(parents=True, exist_ok=True)
    tr, va, te = load_tinystories("cuda")

    print("=== Trick #1 (Part A): Transformer FFN + Parallel Texture Memory on TinyStories (19.4 MB) ===")
    print(f"Splits: train={len(tr):,}B, val={len(va):,}B, test={len(te):,}B | 2,000 steps, bs=64, T=192\n")

    models = [
        "DenseFFN_Small",
        "DenseFFN_Wide",
        "TexFFN_Parallel_64",
        "TexFFN_Parallel_128",
        "TexFFN_NoDense_64",
    ]
    records = []
    for name in models:
        rs = [run_model(name, tr, va, te, steps=2000, bs=64, seed=s) for s in (0, 1)]
        records.extend(rs)
        bpbs = [r["test_bpb"] for r in rs]
        accs = [r["test_acc_pct"] for r in rs]
        r0 = rs[0]
        print(
            f"  {name:20s} | dense={r0['dense_params']/1e6:.2f}M  tex={r0['tex_params']/1e6:.2f}M | "
            f"Test BPB={np.mean(bpbs):.4f}±{np.std(bpbs):.4f}  Acc={np.mean(accs):5.2f}% | train={np.mean([r['train_sec'] for r in rs]):.1f}s"
        )
        print(f"    sample: \"{r0['sample'][:100]}\"")

    (out_dir / "tex_ffn_lm_results.json").write_text(json.dumps({"records": records}, indent=2))
    print(f"\nSaved {out_dir / 'tex_ffn_lm_results.json'}")


if __name__ == "__main__":
    main()
