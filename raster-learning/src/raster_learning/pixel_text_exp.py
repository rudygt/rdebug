#!/usr/bin/env python3
"""Phase 4 (§8) Pixel-Inspired Byte-Patch Text Experiment on TinyShakespeare (1.1 MB).

Compares 5 models at matched context (192 bytes) and matched backbone (~1.8M params):
  1. ByteLM             — Standard byte-level causal Transformer (T=192 tokens)
  2. Pixel_RGB_Indep    — Literal Pixel: 3 UTF-8 bytes -> RGB [0,1]^3 -> Linear -> Transformer (T=64)
                          -> independent 3-byte prediction (exposes independence penalty!)
  3. Pixel_RGB_LocalAR  — Same RGB [0,1]^3 input, but with exact Local Autoregressive 3-byte decoder
  4. PatchEmbed_LocalAR — Learned per-byte embeddings concatenated per 3-byte patch + Local AR (MEGABYTE baseline)
  5. Tex3D_RGB_LocalAR  — Graphics-native: 3 UTF-8 bytes -> 3D (R,G,B) coordinate sampling a trainable
                          multiresolution 3D RGB-cube texture (16^3x16 + 32^3x4 via trilinear grid_sample)
                          -> Transformer (T=64) -> Local AR 3-byte decoder!

Metrics (§8):
  - Held-out test Bits Per Byte (bpb = NLL / ln 2)
  - Held-out next-byte completion accuracy (%)
  - Generated text quality & Valid UTF-8 rate (%)
  - Training speed (K bytes/s) & Equal-time (15s) bpb comparison
  - Inference throughput (K bytes/s) at batch 32 & 256
"""

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DATA_PATH = Path("/home/rudy/repos/misc/learning/data/tinyshakespeare.txt")


def load_text_bytes(device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw = DATA_PATH.read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    n = len(arr)
    n_tr = int(n * 0.90)
    n_va = int(n * 0.05)
    # Trim each split to multiple of 3 for clean 3-byte patching
    tr = torch.from_numpy(arr[: (n_tr // 3) * 3]).to(device)
    va = torch.from_numpy(arr[n_tr : n_tr + (n_va // 3) * 3]).to(device)
    te = torch.from_numpy(arr[n_tr + n_va : n_tr + n_va + ((n - n_tr - n_va) // 3) * 3]).to(device)
    return tr, va, te


# ---------------------------------------------------------------------------
# Shared Compact Causal Transformer Backbone
# ---------------------------------------------------------------------------
class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.n_heads = n_heads
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        x = x + self.mlp(self.ln2(x))
        return x


class CausalTransformer(nn.Module):
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6, max_len: int = 256):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        h = x + self.pos[:, :T, :]
        for blk in self.blocks:
            h = blk(h)
        return self.ln_f(h)


class LocalAR3ByteDecoder(nn.Module):
    """Exact joint autoregressive decoder for a 3-byte patch (b0, b1, b2) conditioned on patch state h.
    Predicts:
      p(b0 | h)
      p(b1 | h, b0)
      p(b2 | h, b0, b1)
    Guarantees exact chain-rule bits-per-byte comparable to byte-level LMs (§8).
    """
    def __init__(self, d_model: int, b_emb: int = 64):
        super().__init__()
        self.byte_emb = nn.Embedding(256, b_emb)
        self.head0 = nn.Linear(d_model, 256)
        self.head1 = nn.Sequential(nn.Linear(d_model + b_emb, d_model), nn.GELU(), nn.Linear(d_model, 256))
        self.head2 = nn.Sequential(nn.Linear(d_model + 2 * b_emb, d_model), nn.GELU(), nn.Linear(d_model, 256))

    def forward(self, h: torch.Tensor, target_bytes: torch.Tensor) -> torch.Tensor:
        # h: [B, P, D], target_bytes: [B, P, 3] long
        e0 = self.byte_emb(target_bytes[:, :, 0])
        e1 = self.byte_emb(target_bytes[:, :, 1])
        l0 = self.head0(h)
        l1 = self.head1(torch.cat([h, e0], dim=-1))
        l2 = self.head2(torch.cat([h, e0, e1], dim=-1))
        return torch.stack([l0, l1, l2], dim=2)  # [B, P, 3, 256]

    @torch.no_grad()
    def sample_patch(self, h_last: torch.Tensor, temp: float = 0.8) -> torch.Tensor:
        # h_last: [B, D] -> returns [B, 3] long
        l0 = self.head0(h_last) / temp
        b0 = torch.multinomial(F.softmax(l0, dim=-1), 1).squeeze(-1)
        e0 = self.byte_emb(b0)
        l1 = self.head1(torch.cat([h_last, e0], dim=-1)) / temp
        b1 = torch.multinomial(F.softmax(l1, dim=-1), 1).squeeze(-1)
        e1 = self.byte_emb(b1)
        l2 = self.head2(torch.cat([h_last, e0, e1], dim=-1)) / temp
        b2 = torch.multinomial(F.softmax(l2, dim=-1), 1).squeeze(-1)
        return torch.stack([b0, b1, b2], dim=-1)


# ---------------------------------------------------------------------------
# The 5 Models
# ---------------------------------------------------------------------------

class ByteLM(nn.Module):
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6):
        super().__init__()
        self.emb = nn.Embedding(256, d_model)
        self.tr = CausalTransformer(d_model, n_layers, n_heads, max_len=256)
        self.head = nn.Linear(d_model, 256)

    def forward_loss(self, x_bytes: torch.Tensor) -> Tuple[torch.Tensor, float]:
        # x_bytes: [B, L+1] uint8 -> predict x[:, 1:] from x[:, :-1]
        inp = x_bytes[:, :-1].long()
        tgt = x_bytes[:, 1:].long()
        logits = self.head(self.tr(self.emb(inp)))
        loss = F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1))
        acc = float((logits.argmax(dim=-1) == tgt).float().mean().item())
        return loss, acc

    def forward_infer(self, x_bytes: torch.Tensor) -> torch.Tensor:
        return self.head(self.tr(self.emb(x_bytes.long())))

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, n_bytes: int, temp: float = 0.8) -> bytes:
        seq = prompt.clone().long()  # [1, L]
        for _ in range(n_bytes):
            ctx = seq[:, -192:]
            logits = self.head(self.tr(self.emb(ctx)))[:, -1, :] / temp
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            seq = torch.cat([seq, nxt], dim=1)
        return bytes(seq[0, prompt.shape[1]:].cpu().tolist())


class PatchLMBase(nn.Module):
    """Base class for 3-byte patch LMs (T = L/3 patches)."""
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6, local_ar: bool = True):
        super().__init__()
        self.d_model = d_model
        self.local_ar = local_ar
        self.tr = CausalTransformer(d_model, n_layers, n_heads, max_len=128)
        if local_ar:
            self.decoder = LocalAR3ByteDecoder(d_model, b_emb=64)
        else:
            self.indep_head = nn.Linear(d_model, 3 * 256)

    def encode_patches(self, patches_u8: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward_loss(self, x_bytes: torch.Tensor) -> Tuple[torch.Tensor, float]:
        # x_bytes: [B, (P+1)*3] uint8 -> predict patch 1..P from patch 0..P-1
        B = x_bytes.shape[0]
        patches = x_bytes.view(B, -1, 3)
        inp_p = patches[:, :-1, :]       # [B, P, 3]
        tgt_p = patches[:, 1:, :].long() # [B, P, 3]
        h = self.tr(self.encode_patches(inp_p))
        if self.local_ar:
            logits = self.decoder(h, tgt_p)  # [B, P, 3, 256]
        else:
            logits = self.indep_head(h).view(B, -1, 3, 256)
        loss = F.cross_entropy(logits.reshape(-1, 256), tgt_p.reshape(-1))
        acc = float((logits.argmax(dim=-1) == tgt_p).float().mean().item())
        return loss, acc

    def forward_infer(self, x_bytes: torch.Tensor) -> torch.Tensor:
        B = x_bytes.shape[0]
        patches = x_bytes.view(B, -1, 3)
        h = self.tr(self.encode_patches(patches))
        if self.local_ar:
            return self.decoder(h, patches.long())
        return self.indep_head(h)

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, n_bytes: int, temp: float = 0.8) -> bytes:
        # prompt: [1, L] multiple of 3
        p_len = (prompt.shape[1] // 3) * 3
        seq = prompt[:, :p_len].view(1, -1, 3).clone()
        n_patches = (n_bytes + 2) // 3
        for _ in range(n_patches):
            ctx = seq[:, -64:, :]
            h_last = self.tr(self.encode_patches(ctx))[:, -1, :]
            if self.local_ar:
                nxt = self.decoder.sample_patch(h_last, temp=temp).unsqueeze(1).to(torch.uint8)
            else:
                logits = self.indep_head(h_last).view(1, 3, 256) / temp
                probs = F.softmax(logits, dim=-1).view(3, 256)
                nxt = torch.multinomial(probs, 1).view(1, 1, 3).to(torch.uint8)
            seq = torch.cat([seq, nxt], dim=1)
        gen = seq[0, p_len // 3 :, :].reshape(-1)[:n_bytes].cpu().tolist()
        return bytes(gen)


class PixelRGBLM(PatchLMBase):
    """Pixel-style raw RGB triplet [b0, b1, b2] / 255 -> Linear(3 -> d)."""
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6, local_ar: bool = False):
        super().__init__(d_model, n_layers, n_heads, local_ar=local_ar)
        self.rgb_in = nn.Sequential(
            nn.Linear(3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def encode_patches(self, patches_u8: torch.Tensor) -> torch.Tensor:
        rgb = patches_u8.to(torch.float32) * (2.0 / 255.0) - 1.0  # [-1, 1]^3
        return self.rgb_in(rgb)


class PatchEmbedLM(PatchLMBase):
    """Learned discrete byte embeddings concatenated per 3-byte patch (MEGABYTE-style baseline)."""
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6):
        super().__init__(d_model, n_layers, n_heads, local_ar=True)
        self.byte_emb = nn.Embedding(256, d_model // 3)
        self.patch_proj = nn.Linear((d_model // 3) * 3, d_model)

    def encode_patches(self, patches_u8: torch.Tensor) -> torch.Tensor:
        B, P, _ = patches_u8.shape
        e = self.byte_emb(patches_u8.long()).reshape(B, P, -1)
        return self.patch_proj(e)


class Tex3DRGBLM(PatchLMBase):
    """Graphics-native 3D RGB-Cube Texture Encoder:
    Treats each 3-byte UTF-8 triplet (b0, b1, b2) as a 3D coordinate in [0, 1]^3 and
    trilinearly samples a multiresolution 3D texture volume (16^3 x 16 + 32^3 x 4,
    mapping directly to 5 hardware tex3D<float4> fetches!) -> Linear(20 -> d).
    ZERO discrete byte embedding table on the encoder side!
    """
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6):
        super().__init__(d_model, n_layers, n_heads, local_ar=True)
        # 5 hardware float4 3D textures: 4x (16^3 x 4) + 1x (32^3 x 4) = 196,608 texel params
        self.tex16 = nn.Parameter(torch.randn(1, 16, 16, 16, 16) * 0.05)
        self.tex32 = nn.Parameter(torch.randn(1, 4, 32, 32, 32) * 0.05)
        self.out_proj = nn.Linear(20, d_model)

    def encode_patches(self, patches_u8: torch.Tensor) -> torch.Tensor:
        B, P, _ = patches_u8.shape
        # Map bytes 0..255 -> [-1, 1]^3 matching CUDA tex3D(b/255*(D-1) + 0.5)
        uvw = (patches_u8.to(torch.float32) * (2.0 / 255.0) - 1.0).reshape(1, B * P, 1, 1, 3)
        z16 = F.grid_sample(self.tex16, uvw, mode="bilinear", padding_mode="border", align_corners=True)
        z32 = F.grid_sample(self.tex32, uvw, mode="bilinear", padding_mode="border", align_corners=True)
        f16 = z16[0, :, :, 0, 0].T  # [B*P, 16]
        f32 = z32[0, :, :, 0, 0].T  # [B*P, 4]
        feats = torch.cat([f16, f32], dim=-1).reshape(B, P, 20)
        return self.out_proj(feats)


def count_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def sample_batch(data: torch.Tensor, batch_size: int, seq_bytes: int, is_patch: bool, g: torch.Generator) -> torch.Tensor:
    extra = 3 if is_patch else 1
    total = seq_bytes + extra
    max_start = (len(data) - total) // 3
    starts = torch.randint(0, max_start, (batch_size,), generator=g, device=data.device) * 3
    offsets = torch.arange(total, device=data.device)
    return data[starts[:, None] + offsets[None, :]]


@torch.no_grad()
def evaluate_split(m: nn.Module, data: torch.Tensor, seq_bytes: int, is_patch: bool, n_batches: int = 32, bs: int = 64):
    m.eval()
    g = torch.Generator(device=data.device).manual_seed(99999)
    losses, accs = [], []
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(n_batches):
            bx = sample_batch(data, bs, seq_bytes, is_patch, g)
            loss, acc = m.forward_loss(bx)
            losses.append(float(loss.item()))
            accs.append(acc)
    mean_loss = float(np.mean(losses))
    bpb = mean_loss / math.log(2.0)
    return bpb, float(np.mean(accs)) * 100.0


def run_one(name: str, tr: torch.Tensor, va: torch.Tensor, te: torch.Tensor, steps: int = 1200, bs: int = 64, seed: int = 0):
    torch.manual_seed(seed)
    seq_bytes = 192
    is_patch = (name != "ByteLM")

    if name == "ByteLM":
        m = ByteLM(d_model=192, n_layers=4, n_heads=6).cuda()
    elif name == "Pixel_RGB_Indep":
        m = PixelRGBLM(d_model=192, n_layers=4, n_heads=6, local_ar=False).cuda()
    elif name == "Pixel_RGB_LocalAR":
        m = PixelRGBLM(d_model=192, n_layers=4, n_heads=6, local_ar=True).cuda()
    elif name == "PatchEmbed_LocalAR":
        m = PatchEmbedLM(d_model=192, n_layers=4, n_heads=6).cuda()
    elif name == "Tex3D_RGB_LocalAR":
        m = Tex3DRGBLM(d_model=192, n_layers=4, n_heads=6).cuda()
    else:
        raise ValueError(name)

    lr = 1.5e-3 if name != "Tex3D_RGB_LocalAR" else 2.0e-3
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    g = torch.Generator(device="cuda").manual_seed(42 + seed)

    # Track equal-wall-clock snapshot at t = 8.0s as well as final equal-step result!
    bpb_at_8s = None
    steps_at_8s = 0

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    m.train()
    for step in range(steps):
        bx = sample_batch(tr, bs, seq_bytes, is_patch, g)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, _ = m.forward_loss(bx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()

        if bpb_at_8s is None and (step + 1) % 50 == 0:
            torch.cuda.synchronize()
            if (time.perf_counter() - t0) >= 8.0:
                bpb_at_8s, _ = evaluate_split(m, va, seq_bytes, is_patch, n_batches=16, bs=64)
                steps_at_8s = step + 1
                m.train()

    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    if bpb_at_8s is None:
        bpb_at_8s, _ = evaluate_split(m, va, seq_bytes, is_patch, n_batches=16, bs=64)
        steps_at_8s = steps

    te_bpb, te_acc = evaluate_split(m, te, seq_bytes, is_patch, n_batches=40, bs=64)

    # Check UTF-8 validity across 20 generated 120-byte samples from held-out prompts
    valid_utf8 = 0
    sample_text = ""
    m.eval()
    for k in range(20):
        prompt = te[k * 300 : k * 300 + 96].unsqueeze(0)
        gen_b = m.generate(prompt, n_bytes=120, temp=0.8)
        try:
            decoded = gen_b.decode("utf-8")
            valid_utf8 += 1
            if k == 0:
                sample_text = decoded.replace("\n", " / ")[:110]
        except UnicodeDecodeError:
            if k == 0:
                sample_text = gen_b.decode("utf-8", errors="replace").replace("\n", " / ")[:110]
    utf8_pct = 100.0 * valid_utf8 / 20.0

    # Benchmark inference throughput (BF16 forward on 192-byte windows, bs=32 & bs=256)
    inf_kb_s = {}
    for ibs in [32, 256]:
        bx_inf = sample_batch(te, ibs, seq_bytes, False, g)[:, :seq_bytes].contiguous()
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
        med_ms = float(np.percentile(ms, 50))
        inf_kb_s[ibs] = (ibs * seq_bytes) / (med_ms * 1e-3) / 1e6  # MB/s

    train_mbytes_s = (steps * bs * seq_bytes) / train_sec / 1e6
    rec = {
        "model": name,
        "params": count_params(m),
        "train_sec": train_sec,
        "train_mb_s": train_mbytes_s,
        "test_bpb": te_bpb,
        "test_acc_pct": te_acc,
        "val_bpb_at_8s": bpb_at_8s,
        "steps_at_8s": steps_at_8s,
        "utf8_valid_pct": utf8_pct,
        "inf_mb_s_bs32": inf_kb_s[32],
        "inf_mb_s_bs256": inf_kb_s[256],
        "sample": sample_text,
    }
    return m, rec


def main():
    out_dir = Path("results/pixel_text")
    exp_dir = out_dir / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    tr, va, te = load_text_bytes("cuda")
    print("=== Phase 4 (§8) Pixel Byte-Patch Text Experiment (TinyShakespeare 1.1 MB) ===")
    print(f"Splits: train={len(tr):,}B, val={len(va):,}B, test={len(te):,}B | Context=192B (64 RGB patches)\n")

    models = [
        "ByteLM",
        "Pixel_RGB_Indep",
        "Pixel_RGB_LocalAR",
        "PatchEmbed_LocalAR",
        "Tex3D_RGB_LocalAR",
    ]
    records = []
    tex_model = None

    for name in models:
        m, rec = run_one(name, tr, va, te, steps=1200, bs=64, seed=0)
        records.append(rec)
        if name == "Tex3D_RGB_LocalAR":
            tex_model = m
        print(
            f"  {name:20s} ({rec['params']/1e6:.2f}M) | "
            f"Test BPB={rec['test_bpb']:.3f}  Acc={rec['test_acc_pct']:5.1f}%  UTF8={rec['utf8_valid_pct']:5.0f}% | "
            f"Train={rec['train_sec']:5.2f}s ({rec['train_mb_s']:.2f} MB/s)  Inf256={rec['inf_mb_s_bs256']:.1f} MB/s"
        )
        print(f"    sample: \"{rec['sample']}\"")

    # Export trained Tex3D_RGB_LocalAR 32^3x4 texture + test RGB byte triplets for native CUDA tex3D verification!
    if tex_model is not None:
        # tex32: [1, 4, 32, 32, 32] -> [32, 32, 32, 4] float32
        t32 = tex_model.tex32[0].permute(1, 2, 3, 0).contiguous().detach().cpu().numpy().astype(np.float32)
        t32.tofile(exp_dir / "tex32_rgb.bin")
        # Export test 3-byte triplets [N_triplets, 3] float32 in [0, 1] + PyTorch trilinear reference output!
        te_triplets = te[: (len(te) // 3) * 3].view(-1, 3)
        uvw = (te_triplets.to(torch.float32) * (2.0 / 255.0) - 1.0).reshape(1, -1, 1, 1, 3)
        with torch.no_grad():
            ref = F.grid_sample(tex_model.tex32, uvw, mode="bilinear", padding_mode="border", align_corners=True)
            ref_out = ref[0, :, :, 0, 0].T.contiguous().cpu().numpy().astype(np.float32)  # [N, 4]
        (te_triplets.to(torch.float32) / 255.0).cpu().numpy().astype(np.float32).tofile(exp_dir / "test_rgb_coords.bin")
        ref_out.tofile(exp_dir / "tex32_ref_out.bin")
        (exp_dir / "meta.json").write_text(json.dumps({
            "n_triplets": int(te_triplets.shape[0]),
            "D": 32, "min": float(t32.min()), "max": float(t32.max()),
        }, indent=2))
        print(f"\nExported trained 32^3x4 RGB-cube texture ({te_triplets.shape[0]} test triplets) to {exp_dir}")

    (out_dir / "pixel_text_results.json").write_text(json.dumps({"records": records}, indent=2))
    print(f"Saved {out_dir / 'pixel_text_results.json'}")


if __name__ == "__main__":
    main()
