"""Phase 4 (§3D, §8): High-Dimensional Factorized Feature Fields & S7/S8 Benchmarks.

Tasks (all rotated by a random orthogonal matrix Q in R^{D x D}):
  - S7a (D=16, D=64):  Single hidden 2D nonlinear manifold embedded in D dimensions.
  - S7b (D=64, D=128): Compositional 6D latent structure (3 coupled 2D charts) in D dims.
  - S8a (D=16):        Negative control — rotated 6-way continuous parity product (zero 2D marginals).
  - S8b (D=64):        Negative control — high-rank 32D cross-dimensional interactions.

Models (parameter-matched around ~20K-35K params depending on D):
  - HybridTexField: learned or frozen-random projection x -> K 2D coords -> K textures (independent or shared)
                    -> additive / MLP / gated aggregation.
  - MLPBaseline:    standard ReLU and GELU MLPs.
  - LowRankMLP:     D -> (2K) bottleneck -> MLP (isolates low-rank projection from texture fields!).
"""

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HighDSplit:
    name: str
    dim: int
    description: str
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    y_std: float


def _random_orthogonal(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return (Q * signs).astype(np.float64)


def _chart_fn_a(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return (
        0.55 * np.sin(2.5 * u) * np.cos(2.5 * v)
        + 0.45 * np.exp(-((u - 0.5) ** 2 + (v + 0.4) ** 2) / 0.35)
        + 0.30 * np.cos(4.0 * u - 3.0 * v)
    )


def _chart_fn_b(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return 0.6 * np.sin(3.0 * u + 1.5 * v) - 0.4 * np.exp(-((u + 0.6) ** 2 + (v - 0.3) ** 2) / 0.4)


def _chart_fn_c(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return 0.5 * np.cos(2.0 * u * v) + 0.4 * np.tanh(1.5 * (u - v))


def make_highd_dataset(
    task: str,
    dim: int,
    n_train: int = 16384,
    n_val: int = 4096,
    n_test: int = 16384,
    seed: int = 2026,
    device: str = "cuda",
) -> HighDSplit:
    rng = np.random.default_rng(seed)
    Q = _random_orthogonal(dim, seed + 777)

    # Inputs drawn from isotropic N(0, 1)^D so random orthogonal rotation Q is exact symmetry
    x_tr = rng.standard_normal((n_train, dim))
    x_va = rng.standard_normal((n_val, dim))
    x_te = rng.standard_normal((n_test, dim))

    if task == "S7a":
        desc = f"Hidden 2D nonlinear field rotated into {dim}D"
        def fn(X):
            Z = X @ Q
            return _chart_fn_a(Z[:, 0], Z[:, 1])
    elif task == "S7b":
        desc = f"Compositional 6D (3 coupled 2D charts) rotated into {dim}D"
        def fn(X):
            Z = X @ Q
            f1 = _chart_fn_a(Z[:, 0], Z[:, 1])
            f2 = _chart_fn_b(Z[:, 2], Z[:, 3])
            f3 = _chart_fn_c(Z[:, 4], Z[:, 5])
            return f1 + f2 + f3 + 0.45 * (f1 * f2)
    elif task == "S8a":
        desc = f"NEGATIVE CONTROL: Rotated 6-way continuous parity product in {dim}D"
        def fn(X):
            Z = X @ Q
            prod = np.ones(len(X), dtype=np.float64)
            for j in range(6):
                prod *= np.tanh(1.6 * Z[:, j])
            return prod * 4.0
    elif task == "S8b":
        desc = f"NEGATIVE CONTROL: High-rank {dim}D irreducible pairwise+cubic interactions"
        rng_t = np.random.default_rng(seed + 999)
        W1 = rng_t.standard_normal((dim, 32)) / math.sqrt(dim)
        W2 = rng_t.standard_normal((32, 32)) / math.sqrt(32)
        w3 = rng_t.standard_normal((32,)) / math.sqrt(32)
        n_pairs = min(dim // 2, 24)
        c_pair = rng_t.uniform(-1.0, 1.0, size=(n_pairs,)) / math.sqrt(n_pairs)
        def fn(X):
            Z = X @ Q
            # Sum of many rotated bilinear products + full-rank sinusoidal teacher
            pair_sum = np.zeros(len(X), dtype=np.float64)
            for p in range(n_pairs):
                pair_sum += c_pair[p] * np.sin(1.5 * Z[:, 2 * p] * Z[:, 2 * p + 1])
            h = np.sin(1.8 * (X @ W1))
            h2 = np.tanh(h @ W2)
            return pair_sum + 0.6 * (h2 @ w3)
    else:
        raise ValueError(f"Unknown high-D task {task}")

    y_tr = fn(x_tr).reshape(-1, 1)
    y_va = fn(x_va).reshape(-1, 1)
    y_te = fn(x_te).reshape(-1, 1)

    # Normalize target to unit variance (using train stats only) so R^2 / MSE are comparable across tasks
    mu = float(y_tr.mean())
    sd = float(max(y_tr.std(), 1e-8))
    y_tr = (y_tr - mu) / sd
    y_va = (y_va - mu) / sd
    y_te = (y_te - mu) / sd

    def to_t(a):
        return torch.from_numpy(a.astype(np.float32)).to(device)

    return HighDSplit(
        name=f"{task}_D{dim}",
        dim=dim,
        description=desc,
        train_x=to_t(x_tr), train_y=to_t(y_tr),
        val_x=to_t(x_va),   val_y=to_t(y_va),
        test_x=to_t(x_te),  test_y=to_t(y_te),
        y_std=1.0,
    )


class HybridTexField(nn.Module):
    """Factorized Feature Field: D-dim input -> K 2D coordinate projections -> K textures -> aggregation.

    Supports all §8 ablations:
      - learn_proj: True (learned) vs False (frozen random orthogonal/Gaussian)
      - shared_tex: False (K independent textures) vs True (1 shared texture)
      - agg: "additive" (Linear(4K->1)), "mlp" (Linear(4K->32)->GELU->Linear(32->1)),
             "gated" (pairwise product gating + Linear)
    """

    def __init__(
        self,
        in_dim: int,
        num_fields: int = 8,
        resolution: int = 24,
        channels: int = 4,
        learn_proj: bool = True,
        shared_tex: bool = False,
        agg: str = "mlp",
        readout_hidden: int = 32,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.K = num_fields
        self.resolution = resolution
        self.channels = channels
        self.shared_tex = shared_tex
        self.agg = agg

        self.proj = nn.Linear(in_dim, 2 * num_fields)
        # Initialize projection rows with normalized scale so sigmoid(A x + b) spreads nicely over [0.1, 0.9]
        with torch.no_grad():
            nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(in_dim))
            nn.init.zeros_(self.proj.bias)
        if not learn_proj:
            self.proj.weight.requires_grad_(False)
            self.proj.bias.requires_grad_(False)

        n_tex = 1 if shared_tex else num_fields
        self.textures = nn.Parameter(torch.randn(n_tex, channels, resolution, resolution) * 0.05)

        feat_dim = num_fields * channels
        if agg == "additive":
            self.readout = nn.Linear(feat_dim, 1)
        elif agg == "mlp":
            self.readout = nn.Sequential(
                nn.Linear(feat_dim, readout_hidden),
                nn.GELU(),
                nn.Linear(readout_hidden, 1),
            )
        elif agg == "gated":
            # Bilinear gating between pairs of fields + linear residual
            self.gate_proj = nn.Linear(feat_dim, readout_hidden)
            self.val_proj = nn.Linear(feat_dim, readout_hidden)
            self.out_proj = nn.Linear(readout_hidden, 1)
        else:
            raise ValueError(f"Unknown agg {agg}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]
        # Map R^D -> K 2D coordinates in [-1, 1] directly via tanh (equivalent to 2*sigmoid(2z)-1!)
        # Using 2*sigmoid(u) - 1 matches §3D u_k = sigmoid(A_k x + b_k) exactly.
        coords = 2.0 * torch.sigmoid(self.proj(x)) - 1.0  # [N, 2K] in (-1, 1)
        coords = coords.view(N, self.K, 2)                # [N, K, 2]

        if self.shared_tex:
            # Sample 1 shared texture at all N*K coordinates in one batched grid_sample!
            uv = coords.reshape(1, N * self.K, 1, 2)
            z = F.grid_sample(self.textures, uv, mode="bilinear", padding_mode="border", align_corners=True)
            feats = z[0, :, :, 0].T.reshape(N, self.K * self.channels)
        else:
            # Batched K-texture lookup: textures [K, C, R, R], uv [K, N, 1, 2] -> [K, C, N, 1]
            uv = coords.permute(1, 0, 2).unsqueeze(2).contiguous()  # [K, N, 1, 2]
            z = F.grid_sample(self.textures, uv, mode="bilinear", padding_mode="border", align_corners=True)
            # z: [K, C, N, 1] -> [N, K*C]
            feats = z.squeeze(-1).permute(2, 0, 1).reshape(N, self.K * self.channels)

        if self.agg == "gated":
            h = F.silu(self.gate_proj(feats)) * self.val_proj(feats)
            return self.out_proj(h)
        return self.readout(feats)


class MLPBaseline(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, depth: int = 2, act: str = "gelu"):
        super().__init__()
        act_cls = nn.GELU if act == "gelu" else nn.ReLU
        layers = [nn.Linear(in_dim, hidden), act_cls()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), act_cls()]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LowRankMLP(nn.Module):
    """Low-rank / factorized MLP matching HybridTexField's exact D -> 2K projection rank."""

    def __init__(self, in_dim: int, rank: int = 16, hidden: int = 128, depth: int = 2):
        super().__init__()
        layers = [nn.Linear(in_dim, rank), nn.Linear(rank, hidden), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_params(model: nn.Module) -> Dict[str, int]:
    learn = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"learnable_params": int(learn), "total_params": int(total), "fp32_bytes": int(total * 4)}
