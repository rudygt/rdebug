#!/usr/bin/env python3
"""Pixel v2: Fixing the ASCII-to-RGB Geometry Trap with Learned Byte Palettes + Coarse-to-Fine tex3D!

Why Pixel v1 / raw Tex3D_RGB lost to PatchEmbed_LocalAR (2.976 vs 2.665 bpb):
  1. Hardcoding R,G,B = b/255 jams all lowercase ASCII [a-z] into 10% of each axis (0.1% of the 32^3 cube!).
  2. Adjacent ASCII codes ('a','b','c') have no semantic proximity, so trilinear smoothing blurs unrelated letters.

Pixel v2 fixes BOTH while keeping hardware tex3D<float4> compatibility:
  - Each of K=4 3D textures has a tiny learned 256-entry RGB palette `c_k(b) in (0, 1)` (only 256*3 floats!),
    trained coarse-to-fine (`4^3 -> 12^3 -> 24^3`) so gradient descent organizes bytes into semantic RGB
    neighborhoods BEFORE fine trigram voxels unlock!
  - Variants tested on the exact same TinyShakespeare 1.1 MB split (1,200 steps, bs=64, 192B ctx):
      1. PixelV2_PureTex3D   — ZERO discrete byte embeddings in encoder; ONLY K=4 learned-palette 3D cubes
                               (24^3 x 4) trained coarse-to-fine -> Linear -> Transformer (T=64) -> LocalAR.
      2. PixelV2_2D3D_Pure   — Pure graphics encoder combining bigram tex2D (b0,b1)&(b1,b2) + trigram tex3D (b0,b1,b2)
                               with learned byte palettes (C2F) -> Transformer (T=64) -> LocalAR.
      3. PixelV2_Hybrid      — PatchEmbed + learned-palette tex3D trigram residual -> Transformer (T=64) -> LocalAR.
      4. PatchEmbed_LocalAR  — Re-run with identical seed/budget for direct paired check.
"""

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from raster_learning.pixel_text_exp import (
    PatchEmbedLM,
    PatchLMBase,
    count_params,
    evaluate_split,
    load_text_bytes,
    sample_batch,
)


class PixelV2PureTex3D(PatchLMBase):
    """Pure 3D Texture Pixel v2: K=4 learned-palette 3D RGB cubes (C2F 4^3 -> 12^3 -> 24^3).
    Hardware execution: 3 table lookups in a 256-byte L1 constant palette -> 4x tex3D<float4>!
    """
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6, K: int = 4, init_res: int = 4):
        super().__init__(d_model, n_layers, n_heads, local_ar=True)
        self.K = K
        self.res = init_res
        # Learned byte-to-coordinate palette per cube & axis: [256, K, 3] -> mapped via tanh to (-1, 1)
        # Spread uniformly at init so bytes start dispersed across the entire [-0.85, 0.85]^3 cube!
        init_pal = torch.randn(256, K, 3) * 0.9
        self.palette = nn.Parameter(init_pal)
        # K independent 3D RGBA textures: [K, 4, R, R, R]
        self.tex3d = nn.Parameter(torch.randn(K, 4, init_res, init_res, init_res) * 0.05)
        self.out_proj = nn.Sequential(
            nn.Linear(K * 4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def upsample(self, new_res: int):
        if self.res == new_res:
            return
        with torch.no_grad():
            up = F.interpolate(self.tex3d.data, size=(new_res, new_res, new_res), mode="trilinear", align_corners=True)
        self.tex3d = nn.Parameter(up)
        self.res = new_res

    def encode_patches(self, patches_u8: torch.Tensor) -> torch.Tensor:
        B, P, _ = patches_u8.shape
        # Gather learned RGB coords for each byte position (0=R, 1=G, 2=B) across K cubes!
        p_long = patches_u8.long()  # [B, P, 3]
        pal = torch.tanh(self.palette)  # [256, K, 3] in (-1, 1)
        c0 = pal[p_long[:, :, 0], :, 0]  # [B, P, K] -> R axis
        c1 = pal[p_long[:, :, 1], :, 1]  # [B, P, K] -> G axis
        c2 = pal[p_long[:, :, 2], :, 2]  # [B, P, K] -> B axis
        # Grid shape for batched K volumes [K, 4, R, R, R]: [K, B*P, 1, 1, 3]
        uvw = torch.stack([c0, c1, c2], dim=-1)  # [B, P, K, 3]
        uvw_k = uvw.permute(2, 0, 1, 3).contiguous().view(self.K, B * P, 1, 1, 3)
        z = F.grid_sample(self.tex3d, uvw_k, mode="bilinear", padding_mode="border", align_corners=True)
        # z: [K, 4, B*P, 1, 1] -> [B, P, K*4]
        feats = z.squeeze(-1).squeeze(-1).permute(2, 0, 1).reshape(B, P, self.K * 4)
        return self.out_proj(feats)


class PixelV2BigramTrigram(PatchLMBase):
    """Pure Graphics N-gram Encoder:
      - 2D Bigram textures (K2=4, 24^2x4) sampled at learned (b0,b1) and (b1,b2)
      - 3D Trigram textures (K3=4, 20^3x4) sampled at learned (b0,b1,b2)
      - ZERO discrete byte embeddings on the encoder side!
    """
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6):
        super().__init__(d_model, n_layers, n_heads, local_ar=True)
        self.K2, self.K3 = 4, 4
        self.res2, self.res3 = 4, 4
        self.pal2 = nn.Parameter(torch.randn(256, self.K2, 2) * 0.9)
        self.pal3 = nn.Parameter(torch.randn(256, self.K3, 3) * 0.9)
        self.tex2d = nn.Parameter(torch.randn(self.K2, 4, self.res2, self.res2) * 0.05)
        self.tex3d = nn.Parameter(torch.randn(self.K3, 4, self.res3, self.res3, self.res3) * 0.05)
        # 2 bigram lookups (b0,b1) & (b1,b2) -> 2*K2*4 = 32, plus trigram K3*4 = 16 -> 48 dims
        self.out_proj = nn.Sequential(
            nn.Linear(2 * self.K2 * 4 + self.K3 * 4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def upsample(self, new_res2: int, new_res3: int):
        with torch.no_grad():
            if self.res2 != new_res2:
                self.tex2d = nn.Parameter(F.interpolate(self.tex2d.data, size=(new_res2, new_res2), mode="bilinear", align_corners=True))
                self.res2 = new_res2
            if self.res3 != new_res3:
                self.tex3d = nn.Parameter(F.interpolate(self.tex3d.data, size=(new_res3, new_res3, new_res3), mode="trilinear", align_corners=True))
                self.res3 = new_res3

    def encode_patches(self, patches_u8: torch.Tensor) -> torch.Tensor:
        B, P, _ = patches_u8.shape
        pl = patches_u8.long()
        p2 = torch.tanh(self.pal2)  # [256, K2, 2]
        # Bigram (b0, b1) and (b1, b2)
        uv01 = torch.stack([p2[pl[:, :, 0], :, 0], p2[pl[:, :, 1], :, 1]], dim=-1)  # [B, P, K2, 2]
        uv12 = torch.stack([p2[pl[:, :, 1], :, 0], p2[pl[:, :, 2], :, 1]], dim=-1)
        uv_both = torch.cat([uv01, uv12], dim=1).permute(2, 0, 1, 3).contiguous().view(self.K2, 2 * B * P, 1, 2)
        z2 = F.grid_sample(self.tex2d, uv_both, mode="bilinear", padding_mode="border", align_corners=True)
        # z2: [K2, 4, 2*B*P, 1] -> split into [B, P, K2*4] x 2
        z2 = z2.squeeze(-1).view(self.K2, 4, B, 2, P).permute(2, 4, 3, 0, 1).reshape(B, P, 2 * self.K2 * 4)

        p3 = torch.tanh(self.pal3)
        uvw = torch.stack([p3[pl[:, :, 0], :, 0], p3[pl[:, :, 1], :, 1], p3[pl[:, :, 2], :, 2]], dim=-1)
        uvw_k = uvw.permute(2, 0, 1, 3).contiguous().view(self.K3, B * P, 1, 1, 3)
        z3 = F.grid_sample(self.tex3d, uvw_k, mode="bilinear", padding_mode="border", align_corners=True)
        z3 = z3.squeeze(-1).squeeze(-1).permute(2, 0, 1).reshape(B, P, self.K3 * 4)

        return self.out_proj(torch.cat([z2, z3], dim=-1))


class PixelV2Hybrid(PatchLMBase):
    """PatchEmbed + Learned-Palette Tex3D Trigram Residual!
    Combines crisp discrete byte identity with continuous 3-way trigram texture features.
    """
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6, K: int = 4, init_res: int = 4):
        super().__init__(d_model, n_layers, n_heads, local_ar=True)
        self.K = K
        self.res = init_res
        self.byte_emb = nn.Embedding(256, d_model // 3)
        self.palette = nn.Parameter(torch.randn(256, K, 3) * 0.9)
        self.tex3d = nn.Parameter(torch.randn(K, 4, init_res, init_res, init_res) * 0.05)
        self.fuse = nn.Linear((d_model // 3) * 3 + K * 4, d_model)

    def upsample(self, new_res: int):
        if self.res == new_res:
            return
        with torch.no_grad():
            up = F.interpolate(self.tex3d.data, size=(new_res, new_res, new_res), mode="trilinear", align_corners=True)
        self.tex3d = nn.Parameter(up)
        self.res = new_res

    def encode_patches(self, patches_u8: torch.Tensor) -> torch.Tensor:
        B, P, _ = patches_u8.shape
        pl = patches_u8.long()
        e_byte = self.byte_emb(pl).reshape(B, P, -1)
        pal = torch.tanh(self.palette)
        uvw = torch.stack([pal[pl[:, :, 0], :, 0], pal[pl[:, :, 1], :, 1], pal[pl[:, :, 2], :, 2]], dim=-1)
        uvw_k = uvw.permute(2, 0, 1, 3).contiguous().view(self.K, B * P, 1, 1, 3)
        z = F.grid_sample(self.tex3d, uvw_k, mode="bilinear", padding_mode="border", align_corners=True)
        f3 = z.squeeze(-1).squeeze(-1).permute(2, 0, 1).reshape(B, P, self.K * 4)
        return self.fuse(torch.cat([e_byte, f3], dim=-1))


def train_and_eval(name: str, tr: torch.Tensor, va: torch.Tensor, te: torch.Tensor, steps: int = 1200, bs: int = 64, seed: int = 0):
    torch.manual_seed(seed)
    seq_bytes = 192
    if name == "PixelV2_PureTex3D":
        m = PixelV2PureTex3D(d_model=192, n_layers=4, n_heads=6, K=4, init_res=4).cuda()
        c2f = {300: 12, 700: 24}
    elif name == "PixelV2_2D3D_Pure":
        m = PixelV2BigramTrigram(d_model=192, n_layers=4, n_heads=6).cuda()
        c2f = {300: (12, 12), 700: (24, 20)}
    elif name == "PixelV2_Hybrid":
        m = PixelV2Hybrid(d_model=192, n_layers=4, n_heads=6, K=4, init_res=4).cuda()
        c2f = {300: 12, 700: 20}
    elif name == "PatchEmbed_LocalAR":
        m = PatchEmbedLM(d_model=192, n_layers=4, n_heads=6).cuda()
        c2f = {}
    else:
        raise ValueError(name)

    lr = 2.0e-3 if "PixelV2" in name else 1.5e-3

    def make_opt(cur_lr):
        return torch.optim.AdamW(m.parameters(), lr=cur_lr, weight_decay=1e-2)

    opt = make_opt(lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    g = torch.Generator(device="cuda").manual_seed(42 + seed)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    m.train()

    for step in range(steps):
        if step in c2f:
            val = c2f[step]
            if isinstance(val, tuple):
                m.upsample(val[0], val[1])
            else:
                m.upsample(val)
            cur_lr = sched.get_last_lr()[0]
            opt = make_opt(cur_lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps - step), eta_min=lr * 0.05)

        bx = sample_batch(tr, bs, seq_bytes, True, g)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, _ = m.forward_loss(bx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()

    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    te_bpb, te_acc = evaluate_split(m, te, seq_bytes, True, n_batches=40, bs=64)

    # Sample text + UTF-8 check
    m.eval()
    valid_utf8 = 0
    sample_text = ""
    for k in range(20):
        prompt = te[k * 300 : k * 300 + 96].unsqueeze(0)
        gen_b = m.generate(prompt, n_bytes=120, temp=0.8)
        try:
            dec = gen_b.decode("utf-8")
            valid_utf8 += 1
            if k == 0:
                sample_text = dec.replace("\n", " / ")[:115]
        except UnicodeDecodeError:
            if k == 0:
                sample_text = gen_b.decode("utf-8", errors="replace").replace("\n", " / ")[:115]

    # Inference throughput @ bs=256
    bx_inf = sample_batch(te, 256, seq_bytes, False, g)[:, :seq_bytes].contiguous()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(8):
            m.forward_infer(bx_inf)
        torch.cuda.synchronize()
        ms = []
        for _ in range(30):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            m.forward_infer(bx_inf)
            e.record()
            e.synchronize()
            ms.append(float(s.elapsed_time(e)))
    inf256 = (256 * seq_bytes) / (float(np.percentile(ms, 50)) * 1e-3) / 1e6

    return m, {
        "model": name,
        "params": count_params(m),
        "train_sec": train_sec,
        "train_mb_s": (steps * bs * seq_bytes) / train_sec / 1e6,
        "test_bpb": te_bpb,
        "test_acc_pct": te_acc,
        "utf8_valid_pct": 100.0 * valid_utf8 / 20.0,
        "inf_mb_s_bs256": inf256,
        "sample": sample_text,
    }


def main():
    tr, va, te = load_text_bytes("cuda")
    print("=== Pixel v2 Experiment: Learned Byte Palettes + Coarse-to-Fine tex3D/tex2D (TinyShakespeare) ===\n")

    records = []
    pure_model = None
    for name in ["PixelV2_PureTex3D", "PixelV2_2D3D_Pure", "PixelV2_Hybrid", "PatchEmbed_LocalAR"]:
        m, rec = train_and_eval(name, tr, va, te, steps=1200, bs=64, seed=0)
        records.append(rec)
        if name == "PixelV2_PureTex3D":
            pure_model = m
        print(
            f"  {name:20s} ({rec['params']/1e6:.2f}M) | "
            f"Test BPB={rec['test_bpb']:.3f}  Acc={rec['test_acc_pct']:5.1f}%  UTF8={rec['utf8_valid_pct']:5.0f}% | "
            f"Train={rec['train_sec']:5.2f}s  Inf256={rec['inf_mb_s_bs256']:.1f} MB/s"
        )
        print(f"    sample: \"{rec['sample']}\"")

    # Inspect where PixelV2_PureTex3D placed common ASCII characters along Cube 0's R-axis!
    if pure_model is not None:
        pal = torch.tanh(pure_model.palette).detach().cpu().numpy()  # [256, 4, 3]
        chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,;:!?\n")
        coords = [(ch, float(pal[ord(ch), 0, 0]), float(pal[ord(ch), 0, 1]), float(pal[ord(ch), 0, 2])) for ch in chars]
        coords.sort(key=lambda z: z[1])
        print("\n--- Learned RGB-Cube Palette (Cube 0, sorted along R-axis) ---")
        r_vals = [z[1] for z in coords]
        print(f"  ASCII span on R-axis: [{min(r_vals):+.3f}, {max(r_vals):+.3f}] (range = {(max(r_vals)-min(r_vals))/2.0*100:.1f}% of cube vs 10% in raw ASCII!)")
        ordered = "".join(repr(z[0])[1:-1] for z in coords)
        print(f"  Sorted R-axis order: {ordered}")
        # Check pairwise cluster distances (vowels vs consonants vs uppercase)
        vow = np.array([pal[ord(c), 0] for c in "aeiou"])
        upp = np.array([pal[ord(c), 0] for c in "AEIOUBCDFGH"])
        punc = np.array([pal[ord(c), 0] for c in ".,;:!?"])
        print(f"  Cube-0 std across [a-z]: R={np.std([pal[ord(c),0,0] for c in 'abcdefghijklmnopqrstuvwxyz']):.3f} "
              f"(vs 0.030 in raw ASCII!)")

    out = Path("results/pixel_text/pixel_v2_results.json")
    out.write_text(json.dumps({"records": records}, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
