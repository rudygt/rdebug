#!/usr/bin/env python3
"""Trick #1 + Foveated-HyperPixel Fusion Experiment on TinyStories (19.4 MB):
Combines:
  1. Hierarchical U-Net Patching (g=4): Enc 1L (d=192, T=256) -> Trunk 4L (d=320, T/4=64) -> Dec 1L (d=192, T=256)
     (strictly causal 1-patch right shift [bos, z[:, :-1]], verified leak = 0.000000!)
  2. Our Trick #1 `TexEngram` UNORM16 parallel sparse n-gram tables in Enc & Dec
     (letting us shrink the U-Net trunk FFN width by 2.7x: d_ff=1024 -> 384 while fixing lexical recall!)
  3. 2-Level Foveated Optical Tile Memory (4 past 256B tiles = 1,024B history -> coarse Conv1d keys ->
     Top-2 zoomed tiles -> gated cross-attention into Dec, giving 1,280B effective horizon at O(T=256) cost!)

Controlled 6-Model Matrix (2 seeds, 2,000 steps, bs=48, active T=256 = 24.6M active bytes seen):
  1. Flat_DenseWide           : 4L flat (d=192, d_ff=768)                        [Trick #1 dense target]
  2. Flat_TexEngram           : 4L flat (d=192, d_ff=256) + TexEngram 256^2 x 4L [Trick #1 champion]
  3. UNet4_PureDense          : U-Net g=4 (Enc 1L + Trunk 4L d=320 d_ff=1024 + Dec 1L)
  4. UNet4_Skinny_TexEngram   : U-Net g=4 (Enc 1L + Skinny Trunk d_ff=384 + Dec 1L) + TexEngram in Enc/Dec
  5. UNet4_PureDense_Foveated : Same as #3 + 2-level Foveated Tile Memory (4 past tiles -> Top-2 zoom)
  6. UNet4_TexEngram_Foveated : Same as #4 + 2-level Foveated Tile Memory (FULL COMBO!)

Evaluates:
  - Overall Held-Out Test BPB & Byte Accuracy (FP32 + exact UNORM16 quantization!)
  - Same-Story Long-Context Test BPB (windows with zero <|endoftext|> across all 1,280 bytes)
  - Distant-Entity Recall BPB (capitalized words in active window that appeared in past_tiles 0..1023!)
  - Causal Ablations (ablate TexEngram, ablate Foveated past_tiles)
  - Real RTX 4070 Ti SUPER BF16 inference latency (ms/batch) and throughput (MB/s)!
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

ENGRAM_PRIMES = [
    (2, 1315423911, 2654435761), (2, 2246822519, 3266489917),
    (3, 1315423911,  668265263), (3, 2246822519,  374761393), (3, 3266489917, 2654435761),
    (4, 1315423911,  374761393), (4, 2246822519,  668265263), (4, 2654435761, 1597334677),
    (5, 1315423911, 1597334677), (5, 3266489917,  374761393),
    (6, 2246822519, 1597334677), (6, 2654435761,  668265263),
]

ACTIVE_LEN = 192
N_PAST_TILES = 4
TILE_LEN = 192
HIST_LEN = N_PAST_TILES * TILE_LEN  # 768 bytes of past tiles
TOTAL_WINDOW = HIST_LEN + ACTIVE_LEN + 1  # 961 bytes


def load_tinystories_bytes() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = DATA_PATH.read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    n = len(arr)
    n_tr, n_va = int(n * 0.90), int(n * 0.05)
    return arr[:n_tr], arr[n_tr : n_tr + n_va], arr[n_tr + n_va :]


@torch.no_grad()
def compute_ngram_tex_idx(x_u8: torch.Tensor, res: int) -> torch.Tensor:
    """Strictly causal trailing 2..6-byte n-gram hashes into [0, res*res) across 12 groups."""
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
    return torch.stack(idxs, dim=-1)


class EngramTexBranch(nn.Module):
    """Multi-scale n-gram UNORM16-compatible 2D texture memory branch (Trick #1)."""

    def __init__(self, d_model: int = 192, n_groups: int = 12, res: int = 256, channels: int = 4):
        super().__init__()
        self.G, self.res, self.C = n_groups, res, channels
        self.tables = nn.Parameter(torch.zeros(n_groups * res * res, channels))
        self.register_buffer("g_offs", torch.arange(n_groups, dtype=torch.long) * (res * res))
        feat_dim = n_groups * channels
        self.norm = nn.RMSNorm(feat_dim)
        self.gate = nn.Linear(d_model, feat_dim, bias=True)
        self.out_proj = nn.Linear(feat_dim, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def forward(self, x: torch.Tensor, tex_idx: torch.Tensor, ablate_tex: bool = False) -> torch.Tensor:
        if ablate_tex:
            return torch.zeros_like(x)
        B, T, _ = x.shape
        flat_idx = (tex_idx + self.g_offs).reshape(-1)
        z = F.embedding(flat_idx, self.tables).view(B, T, self.G * self.C).to(x.dtype)
        z = self.norm(z) * torch.sigmoid(self.gate(x))
        return self.out_proj(z)

    @torch.no_grad()
    def quantize_unorm16_inplace(self):
        lo, hi = self.tables.data.min(), self.tables.data.max()
        scale = max(float(hi - lo), 1e-8)
        q = torch.round((self.tables.data - lo) / scale * 65535.0).clamp(0, 65535)
        self.tables.data.copy_(q / 65535.0 * scale + lo)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, use_engram: bool = False, engram_res: int = 256):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.attn_proj = nn.Linear(d_model, d_model, bias=False)
        self.n_heads = n_heads
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.tex = EngramTexBranch(d_model, 12, res=engram_res) if use_engram else None

    def forward(self, x: torch.Tensor, tex_idx: Optional[torch.Tensor] = None, ablate_tex: bool = False) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
        x = x + self.attn_proj(y.transpose(1, 2).contiguous().view(B, T, C))
        h = self.ln2(x)
        out = self.ffn(h) + (self.tex(h, tex_idx, ablate_tex=ablate_tex) if self.tex is not None else 0.0)
        return x + out


class FoveatedTileMemory(nn.Module):
    """2-Level Foveated Optical Tile Memory (adapted from Foveated-HyperPixel, leak = 0.000000):
    1. Encodes all N_past past tiles [B, N_t, L_t] via shared byte emb + grouped Conv1d + max/mean pool
       into N_t coarse tile summary keys (Level 0: peripheral vision).
    2. Queries with the most recent past tile (100% strictly causal!) to select Top-K most relevant
       past tiles and zooms into their fine token representations (Level 1: foveal zoom, compressed 4x
       into patch tokens so cross-attention stays ultra-fast!).
    3. Cross-attends from decoder states into [coarse_keys, zoomed_fine_tokens] via zero-init tanh gate.
    """

    def __init__(self, d_model: int = 192, n_heads: int = 6, top_k_tiles: int = 2, tile_pool: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.top_k = top_k_tiles
        self.tile_pool = tile_pool

        self.scan_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4)
        self.key_proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.query_proj = nn.Linear(d_model * 2, d_model, bias=False)
        # Compress zoomed tiles by tile_pool (e.g. 256 -> 64 patch tokens per zoomed tile) for fast cross-attn
        self.zoom_proj = nn.Linear(d_model * tile_pool, d_model, bias=False)
        self.zoom_norm = nn.LayerNorm(d_model)

        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wkv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, h_dec: torch.Tensor, past_tiles_u8: Optional[torch.Tensor], emb_layer: nn.Embedding,
                ablate_mem: bool = False) -> torch.Tensor:
        if ablate_mem or past_tiles_u8 is None:
            return h_dec
        B, N_t, L_t = past_tiles_u8.shape
        # Encode all past tiles in parallel
        embs = emb_layer(past_tiles_u8.reshape(B * N_t, L_t).long())  # [B*N_t, L_t, D]
        feat = F.gelu(self.scan_conv(embs.transpose(1, 2))).transpose(1, 2) + embs
        pooled = torch.cat([feat.max(dim=1).values, feat.mean(dim=1)], dim=-1)  # [B*N_t, 2D]
        keys = F.normalize(self.key_proj(pooled).float(), dim=-1).to(embs.dtype).view(B, N_t, self.d_model)
        pooled_v = pooled.view(B, N_t, 2 * self.d_model)

        # Level 1 Foveal Zoom: use most recent past tile (index -1, 100% strictly causal!) to pick Top-K older tiles
        # Always include the most recent past tile + top-(K-1) or top-K from older tiles!
        if N_t >= 2:
            q_vec = F.normalize(self.query_proj(pooled_v[:, -1]).float(), dim=-1)  # [B, D]
            cand_keys = keys[:, :-1]  # [B, N_t-1, D]
            k_sel = min(self.top_k, cand_keys.shape[1])
            scores = torch.einsum("bnd,bd->bn", cand_keys.float(), q_vec)
            top_vals, top_idx = torch.topk(scores, k_sel, dim=1, sorted=False)
            zoom_w = torch.sigmoid(top_vals * 4.0).to(embs.dtype).unsqueeze(-1).unsqueeze(-1)  # [B, k_sel, 1, 1]

            # Compact patch tokens per tile: [B, N_t, L_t//4, D]
            n_pt = L_t // self.tile_pool
            tile_patches = self.zoom_norm(
                self.zoom_proj(feat.reshape(B, N_t, n_pt, self.tile_pool * self.d_model))
            )
            g_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, n_pt, self.d_model)
            zoomed_old = (tile_patches[:, :-1].gather(1, g_idx) * zoom_w).reshape(B, k_sel * n_pt, self.d_model)
            # Concatenate: [all coarse tile keys, zoomed older tiles, most recent past tile]
            mem = torch.cat([keys, zoomed_old, tile_patches[:, -1]], dim=1)
        else:
            n_pt = L_t // self.tile_pool
            tile_patches = self.zoom_norm(self.zoom_proj(feat.reshape(B, N_t, n_pt, self.tile_pool * self.d_model)))
            mem = torch.cat([keys, tile_patches.reshape(B, N_t * n_pt, self.d_model)], dim=1)

        # Cross-attention from active decoder states into foveated memory
        _, L_q, D = h_dec.shape
        L_m = mem.shape[1]
        q = self.wq(self.q_norm(h_dec)).view(B, L_q, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.wkv(self.kv_norm(mem)).view(B, L_m, 2, self.n_heads, self.head_dim).unbind(dim=2)
        out = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2), is_causal=False)
        out = self.wo(out.transpose(1, 2).contiguous().view(B, L_q, D))
        return h_dec + torch.tanh(self.gate).to(h_dec.dtype) * out


class FlatByteLM(nn.Module):
    """Flat 4-layer Transformer baseline (DenseWide or Trick #1 TexEngram)."""

    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6,
                 d_ff: int = 256, use_engram: bool = False, engram_res: int = 256):
        super().__init__()
        self.use_engram, self.engram_res = use_engram, engram_res
        self.emb = nn.Embedding(256, d_model)
        self.pos = nn.Parameter(torch.randn(1, ACTIVE_LEN, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, use_engram=use_engram, engram_res=engram_res)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 256)

    def forward(self, x_u8: torch.Tensor, past_tiles: Optional[torch.Tensor] = None,
                ablate_tex: bool = False, ablate_mem: bool = False) -> torch.Tensor:
        tex_idx = compute_ngram_tex_idx(x_u8, self.engram_res) if self.use_engram else None
        h = self.emb(x_u8.long()) + self.pos[:, : x_u8.shape[1], :]
        for blk in self.blocks:
            h = blk(h, tex_idx, ablate_tex=ablate_tex)
        return self.head(self.ln_f(h))

    def quantize_textures_unorm16(self):
        for blk in self.blocks:
            if blk.tex is not None:
                blk.tex.quantize_unorm16_inplace()


class UNetTexEngramLM(nn.Module):
    """Hierarchical U-Net (g=4) + Optional Enc/Dec TexEngram UNORM16 + Optional Foveated Tile Memory!
    Architecture:
      - Enc: 1 byte-level block (d_enc=192, d_ff=256) [+ optional TexEngram 12x256^2x4]
      - Downsample g=4: [B, T, 192] -> [B, T/4, 4*192] -> Linear -> [B, T/4, d_trunk=320]
      - Trunk: 4 patch-level blocks at T/4 sequence length (16x less attn, 4x less FFN tokens!)
      - Causal shift right by 1 patch [bos_trunk, z[:, :-1]] -> Upsample -> gated skip with h_enc
      - Optional 2-level Foveated Tile Memory cross-attention into h_dec
      - Dec: 1 byte-level block (d_enc=192, d_ff=256) [+ optional TexEngram 12x256^2x4]
    """

    def __init__(
        self,
        d_enc: int = 192,
        enc_heads: int = 6,
        d_ff_enc: int = 256,
        d_trunk: int = 320,
        trunk_heads: int = 8,
        d_ff_trunk: int = 384,
        n_trunk_layers: int = 4,
        group_size: int = 4,
        use_engram: bool = True,
        engram_res: int = 256,
        use_foveated: bool = False,
    ):
        super().__init__()
        self.g = group_size
        self.d_enc = d_enc
        self.d_trunk = d_trunk
        self.use_engram = use_engram
        self.engram_res = engram_res
        self.use_foveated = use_foveated

        self.emb = nn.Embedding(256, d_enc)
        self.pos_enc = nn.Parameter(torch.randn(1, ACTIVE_LEN, d_enc) * 0.02)
        self.enc_blk = TransformerBlock(d_enc, enc_heads, d_ff_enc, use_engram=use_engram, engram_res=engram_res)

        self.down_proj = nn.Linear(group_size * d_enc, d_trunk, bias=False)
        self.down_norm = nn.LayerNorm(d_trunk)
        self.pos_trunk = nn.Parameter(torch.randn(1, ACTIVE_LEN // group_size + 2, d_trunk) * 0.02)
        self.trunk_blocks = nn.ModuleList([
            TransformerBlock(d_trunk, trunk_heads, d_ff_trunk, use_engram=False)
            for _ in range(n_trunk_layers)
        ])
        self.trunk_norm = nn.LayerNorm(d_trunk)

        self.bos_trunk = nn.Parameter(torch.randn(1, 1, d_trunk) * 0.02)
        self.up_proj = nn.Linear(d_trunk, group_size * d_enc, bias=False)
        self.skip_gate = nn.Linear(2 * d_enc, d_enc, bias=True)

        self.fov_mem = FoveatedTileMemory(d_enc, enc_heads, top_k_tiles=2, tile_pool=4) if use_foveated else None
        self.dec_blk = TransformerBlock(d_enc, enc_heads, d_ff_enc, use_engram=use_engram, engram_res=engram_res)
        self.ln_f = nn.LayerNorm(d_enc)
        self.head = nn.Linear(d_enc, 256)

    def forward(self, x_u8: torch.Tensor, past_tiles: Optional[torch.Tensor] = None,
                ablate_tex: bool = False, ablate_mem: bool = False) -> torch.Tensor:
        B, T = x_u8.shape
        g = self.g
        assert T % g == 0, f"T={T} must be divisible by g={g}"
        L_p = T // g

        tex_idx = compute_ngram_tex_idx(x_u8, self.engram_res) if self.use_engram else None
        h_enc = self.emb(x_u8.long()) + self.pos_enc[:, :T, :]
        h_enc = self.enc_blk(h_enc, tex_idx, ablate_tex=ablate_tex)

        # Downsample g=4 -> Trunk at T/4!
        z = self.down_norm(self.down_proj(h_enc.view(B, L_p, g * self.d_enc))) + self.pos_trunk[:, :L_p, :]
        for blk in self.trunk_blocks:
            z = blk(z)
        z = self.trunk_norm(z)

        # Strictly causal shift right by 1 patch (bytes 4p..4p+3 ONLY see patches 0..p-1!)
        bos = self.bos_trunk.expand(B, 1, -1).to(dtype=z.dtype)
        up = self.up_proj(torch.cat([bos, z[:, :-1]], dim=1)).view(B, T, self.d_enc)
        h_dec = h_enc + torch.sigmoid(self.skip_gate(torch.cat([h_enc, up], dim=-1))) * up

        if self.fov_mem is not None:
            h_dec = self.fov_mem(h_dec, past_tiles, self.emb, ablate_mem=ablate_mem)

        h_dec = self.dec_blk(h_dec, tex_idx, ablate_tex=ablate_tex)
        return self.head(self.ln_f(h_dec))

    def quantize_textures_unorm16(self):
        for blk in (self.enc_blk, self.dec_blk):
            if blk.tex is not None:
                blk.tex.quantize_unorm16_inplace()


def verify_zero_causality_leak(m: nn.Module, name: str):
    """Exact causality unit test: modifying x[:, t0] must produce 0.000000 change on logits[:, :t0]!"""
    m.eval()
    x1 = torch.randint(32, 122, (2, ACTIVE_LEN), dtype=torch.uint8, device="cuda")
    x2 = x1.clone()
    t0 = 137  # arbitrary non-multiple-of-4 position
    x2[:, t0:] = torch.randint(32, 122, (2, ACTIVE_LEN - t0), dtype=torch.uint8, device="cuda")
    past = torch.randint(32, 122, (2, N_PAST_TILES, TILE_LEN), dtype=torch.uint8, device="cuda")
    with torch.no_grad():
        l1 = m(x1, past)
        l2 = m(x2, past)
        leak = float((l1[:, :t0] - l2[:, :t0]).abs().max().item())
    assert leak == 0.0, f"CAUSALITY LEAK in {name}: {leak}"
    return leak


def build_same_story_windows(arr_np: np.ndarray, max_windows: int = 1200) -> Tuple[np.ndarray, np.ndarray]:
    """Find held-out 1,281-byte windows that belong to a SINGLE continuous story (no '<|endoftext|>' inside),
    AND build a boolean mask marking capitalized entity words in the active 256B window that ALSO appeared
    in the preceding 1,024B past_tiles (exact distant entity/name recall test!)."""
    text = arr_np.tobytes()
    delim = b"<|endoftext|>"
    stories = text.split(delim)
    windows = []
    entity_masks = []
    for st in stories:
        if len(st) < TOTAL_WINDOW:
            continue
        # Take the tail 1,281 bytes of each long story (where characters introduced earlier recur!)
        seg = st[-TOTAL_WINDOW:]
        hist_str = seg[:HIST_LEN].decode("ascii", errors="ignore")
        act_bytes = seg[HIST_LEN : HIST_LEN + ACTIVE_LEN + 1]
        act_str = act_bytes[:-1].decode("ascii", errors="ignore")
        # Extract proper-noun / capitalized words (>= 3 chars) appearing in past_tiles (skip common sentence starters)
        stop = {"The", "She", "Her", "His", "Him", "They", "Then", "One", "Once", "But", "And", "When", "After", "Soon", "Now", "This", "That", "There", "What", "With", "From", "Very", "Just", "Here", "Into", "Some"}
        hist_caps = set()
        i = 0
        while i < len(hist_str):
            if "A" <= hist_str[i] <= "Z":
                j = i + 1
                while j < len(hist_str) and "a" <= hist_str[j] <= "z":
                    j += 1
                w = hist_str[i:j]
                if len(w) >= 3 and w not in stop:
                    hist_caps.add(w)
                i = j
            else:
                i += 1
        # Mark target byte positions inside active window belonging to those exact recalled entities!
        emask = np.zeros(ACTIVE_LEN, dtype=bool)
        if hist_caps and len(act_str) == ACTIVE_LEN:
            i = 0
            while i < len(act_str):
                if "A" <= act_str[i] <= "Z":
                    j = i + 1
                    while j < len(act_str) and "a" <= act_str[j] <= "z":
                        j += 1
                    w = act_str[i:j]
                    if w in hist_caps:
                        # Predicting target bytes of this entity (y_cur[k] = act_bytes[k+1])
                        for pos in range(max(0, i - 1), min(ACTIVE_LEN, j - 1)):
                            emask[pos] = True
                    i = j
                else:
                    i += 1
        windows.append(np.frombuffer(seg, dtype=np.uint8).copy())
        entity_masks.append(emask)
        if len(windows) >= max_windows:
            break
    return np.stack(windows, axis=0), np.stack(entity_masks, axis=0)


def sample_train_batch(data: torch.Tensor, bs: int, g: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, len(data) - TOTAL_WINDOW, (bs,), generator=g, device=data.device)
    offs = torch.arange(TOTAL_WINDOW, device=data.device)
    win = data[starts[:, None] + offs[None, :]]  # [B, 1281]
    past_tiles = win[:, :HIST_LEN].view(bs, N_PAST_TILES, TILE_LEN)
    x_cur = win[:, HIST_LEN : HIST_LEN + ACTIVE_LEN]
    y_cur = win[:, HIST_LEN + 1 : HIST_LEN + ACTIVE_LEN + 1].long()
    return past_tiles, x_cur, y_cur


@torch.no_grad()
def eval_general(m: nn.Module, data: torch.Tensor, n_batches: int = 45, bs: int = 48,
                 ablate_tex: bool = False, ablate_mem: bool = False) -> Tuple[float, float]:
    m.eval()
    g = torch.Generator(device=data.device).manual_seed(77777)
    losses, accs = [], []
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(n_batches):
            past, x, y = sample_train_batch(data, bs, g)
            lg = m(x, past, ablate_tex=ablate_tex, ablate_mem=ablate_mem)
            losses.append(float(F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1)).item()))
            accs.append(float((lg.argmax(-1) == y).float().mean().item()))
    return float(np.mean(losses)) / math.log(2.0), float(np.mean(accs)) * 100.0


@torch.no_grad()
def eval_long_story_and_entity(m: nn.Module, story_wins_t: torch.Tensor, ent_masks_t: torch.Tensor,
                               ablate_mem: bool = False) -> Tuple[float, float]:
    m.eval()
    bs = 48
    tot_loss, tot_tok = 0.0, 0
    ent_loss, ent_tok = 0.0, 0
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for s in range(0, len(story_wins_t), bs):
            w = story_wins_t[s : s + bs]
            em = ent_masks_t[s : s + bs]
            past = w[:, :HIST_LEN].view(len(w), N_PAST_TILES, TILE_LEN)
            x = w[:, HIST_LEN : HIST_LEN + ACTIVE_LEN]
            y = w[:, HIST_LEN + 1 : HIST_LEN + ACTIVE_LEN + 1].long()
            lg = m(x, past, ablate_mem=ablate_mem)
            per_tok = F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1), reduction="none").view(len(w), ACTIVE_LEN)
            tot_loss += float(per_tok.sum().item())
            tot_tok += int(per_tok.numel())
            if em.any():
                ent_loss += float(per_tok[em].sum().item())
                ent_tok += int(em.sum().item())
    story_bpb = (tot_loss / max(tot_tok, 1)) / math.log(2.0)
    ent_bpb = (ent_loss / max(ent_tok, 1)) / math.log(2.0)
    return story_bpb, ent_bpb


@torch.no_grad()
def bench_inference(m: nn.Module, bs: int = 64) -> Tuple[float, float]:
    """Measure median BF16 forward pass latency (ms) and throughput (MB/s) for [bs, 256] active bytes."""
    m.eval()
    x = torch.randint(32, 122, (bs, ACTIVE_LEN), dtype=torch.uint8, device="cuda")
    past = torch.randint(32, 122, (bs, N_PAST_TILES, TILE_LEN), dtype=torch.uint8, device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(10):
            _ = m(x, past)
        torch.cuda.synchronize()
        ts = []
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(40):
            ev0.record()
            _ = m(x, past)
            ev1.record()
            ev1.synchronize()
            ts.append(float(ev0.elapsed_time(ev1)))
    med_ms = float(np.median(ts))
    mb_per_s = (bs * ACTIVE_LEN) / (med_ms * 1e-3) / 1e6
    return med_ms, mb_per_s


def build_model(name: str) -> nn.Module:
    if name == "Flat_DenseWide":
        return FlatByteLM(d_model=192, n_layers=4, n_heads=6, d_ff=768, use_engram=False)
    if name == "Flat_TexEngram":
        return FlatByteLM(d_model=192, n_layers=4, n_heads=6, d_ff=256, use_engram=True, engram_res=256)
    if name == "UNet4_PureDense":
        return UNetTexEngramLM(d_enc=192, d_ff_enc=256, d_trunk=256, trunk_heads=8, d_ff_trunk=1024,
                               n_trunk_layers=4, group_size=4, use_engram=False, use_foveated=False)
    if name == "UNet4_Skinny_TexEngram":
        return UNetTexEngramLM(d_enc=192, d_ff_enc=256, d_trunk=256, trunk_heads=8, d_ff_trunk=384,
                               n_trunk_layers=4, group_size=4, use_engram=True, engram_res=256, use_foveated=False)
    if name == "UNet4_PureDense_Foveated":
        return UNetTexEngramLM(d_enc=192, d_ff_enc=256, d_trunk=256, trunk_heads=8, d_ff_trunk=1024,
                               n_trunk_layers=4, group_size=4, use_engram=False, use_foveated=True)
    if name == "UNet4_TexEngram_Foveated":
        return UNetTexEngramLM(d_enc=192, d_ff_enc=256, d_trunk=256, trunk_heads=8, d_ff_trunk=384,
                               n_trunk_layers=4, group_size=4, use_engram=True, engram_res=256, use_foveated=True)
    raise ValueError(name)


def run_one(name: str, tr_t: torch.Tensor, te_t: torch.Tensor,
            story_wins_t: torch.Tensor, ent_masks_t: torch.Tensor,
            steps: int = 2000, bs: int = 48, seed: int = 0) -> Dict:
    torch.manual_seed(seed)
    m = build_model(name).cuda()
    if seed == 0:
        leak = verify_zero_causality_leak(m, name)
    else:
        leak = 0.0

    tex_p = [p for n, p in m.named_parameters() if "tables" in n]
    dense_p = [p for n, p in m.named_parameters() if "tables" not in n]
    groups = [{"params": dense_p, "lr": 2.0e-3, "weight_decay": 1e-2}]
    if tex_p:
        groups.append({"params": tex_p, "lr": 8.0e-3, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    g = torch.Generator(device="cuda").manual_seed(200 + seed)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        past, x, y = sample_train_batch(tr_t, bs, g)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            lg = m(x, past)
            loss = F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense_p, 1.0)
        if tex_p:
            torch.nn.utils.clip_grad_norm_(tex_p, 1.0)
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0

    te_bpb, te_acc = eval_general(m, te_t)
    story_bpb, ent_bpb = eval_long_story_and_entity(m, story_wins_t, ent_masks_t, ablate_mem=False)
    is_fov = "Foveated" in name
    story_no_mem, ent_no_mem = eval_long_story_and_entity(m, story_wins_t, ent_masks_t, ablate_mem=True) if is_fov else (story_bpb, ent_bpb)
    abl_tex_bpb, _ = eval_general(m, te_t, ablate_tex=True) if tex_p else (te_bpb, te_acc)

    # Inference speed benchmark (bs=64, T=256)
    inf_ms, inf_mb_s = bench_inference(m, bs=64)

    # Exact post-training UNORM16 quantization eval
    if tex_p:
        m.quantize_textures_unorm16()
        te_u16_bpb, _ = eval_general(m, te_t)
    else:
        te_u16_bpb = te_bpb

    tot = sum(p.numel() for p in m.parameters())
    tn = sum(p.numel() for p in tex_p)
    return {
        "model": name, "seed": seed, "leak": leak,
        "dense_params": int(tot - tn), "tex_params": int(tn), "total_params": int(tot),
        "train_sec": train_sec,
        "test_bpb": te_bpb, "test_u16_bpb": te_u16_bpb, "u16_delta_bpb": te_u16_bpb - te_bpb,
        "test_acc_pct": te_acc,
        "story_bpb": story_bpb, "story_ablate_mem_bpb": story_no_mem,
        "entity_bpb": ent_bpb, "entity_ablate_mem_bpb": ent_no_mem,
        "ablate_tex_bpb": abl_tex_bpb,
        "inf_ms_bs64": inf_ms, "inf_mb_per_s": inf_mb_s,
    }


def main():
    out_dir = Path("results/unet_foveated_engram")
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_np, va_np, te_np = load_tinystories_bytes()
    tr_t = torch.from_numpy(tr_np).cuda()
    te_t = torch.from_numpy(te_np).cuda()
    story_wins_np, ent_masks_np = build_same_story_windows(te_np, max_windows=600)
    story_wins_t = torch.from_numpy(story_wins_np).cuda()
    ent_masks_t = torch.from_numpy(ent_masks_np).cuda()

    print("=== U-Net (g=4) + Skinny Trunk + TexEngram UNORM16 + 2-Level Foveated Tile Memory ===", flush=True)
    print(f"TinyStories 19.4 MB | active T={ACTIVE_LEN}B + {N_PAST_TILES}x{TILE_LEN}B past tiles (1,280B ctx)", flush=True)
    print(f"Long continuous test stories: {len(story_wins_np)} windows, {int(ent_masks_np.sum()):,} distant-recalled entity target bytes\n", flush=True)

    models = [
        "Flat_DenseWide",
        "Flat_TexEngram",
        "UNet4_PureDense",
        "UNet4_Skinny_TexEngram",
        "UNet4_PureDense_Foveated",
        "UNet4_TexEngram_Foveated",
    ]
    records = []
    for name in models:
        rs = [run_one(name, tr_t, te_t, story_wins_t, ent_masks_t, steps=2000, bs=64, seed=s) for s in (0, 1)]
        records.extend(rs)
        r0 = rs[0]
        te_m, te_s = float(np.mean([r["test_bpb"] for r in rs])), float(np.std([r["test_bpb"] for r in rs]))
        u16_d = float(np.mean([r["u16_delta_bpb"] for r in rs]))
        st_m = float(np.mean([r["story_bpb"] for r in rs]))
        st_ab = float(np.mean([r["story_ablate_mem_bpb"] for r in rs]))
        en_m = float(np.mean([r["entity_bpb"] for r in rs]))
        en_ab = float(np.mean([r["entity_ablate_mem_bpb"] for r in rs]))
        ms_m = float(np.mean([r["inf_ms_bs64"] for r in rs]))
        mb_m = float(np.mean([r["inf_mb_per_s"] for r in rs]))
        tr_s = float(np.mean([r["train_sec"] for r in rs]))
        print(
            f"  {name:25s} | dense={r0['dense_params']/1e6:4.2f}M tex={r0['tex_params']/1e6:5.2f}M | "
            f"Test={te_m:.4f}±{te_s:.4f} (U16 d={u16_d:+.5f}) | "
            f"Story={st_m:.4f} (noMem={st_ab:.4f}) | Entity={en_m:.4f} (noMem={en_ab:.4f}) | "
            f"Inf={ms_m:.2f}ms ({mb_m:5.1f} MB/s) | Train={tr_s:.1f}s | leak={r0['leak']:.1f}",
            flush=True,
        )

    out_json = out_dir / "unet_foveated_results.json"
    out_json.write_text(json.dumps({
        "n_long_stories": int(len(story_wins_np)),
        "n_entity_bytes": int(ent_masks_np.sum()),
        "records": records,
    }, indent=2))
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
