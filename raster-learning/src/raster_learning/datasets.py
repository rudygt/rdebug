"""Deterministic synthetic 2D datasets (S1-S4) for Phase 1 Raster Learning.

All coordinates live in [0, 1]^2. Every dataset provides explicit, non-overlapping:
  - train probes (random uniform in [0, 1]^2)
  - validation probes (random uniform in [0, 1]^2)
  - test random probes (random uniform in [0, 1]^2)
  - held-out dense test grid (256 x 256)
"""

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np
from scipy.spatial import Delaunay
import torch


@dataclass
class SyntheticSplit:
    name: str
    description: str
    train_xy: torch.Tensor       # [N_train, 2] float32
    train_y: torch.Tensor        # [N_train, 1] float32
    val_xy: torch.Tensor         # [N_val, 2] float32
    val_y: torch.Tensor          # [N_val, 1] float32
    test_rand_xy: torch.Tensor   # [N_test_rand, 2] float32
    test_rand_y: torch.Tensor    # [N_test_rand, 1] float32
    test_grid_xy: torch.Tensor   # [G*G, 2] float32
    test_grid_y: torch.Tensor    # [G*G, 1] float32
    grid_res: int
    y_min: float
    y_max: float


def _s1_smooth(xy: np.ndarray) -> np.ndarray:
    """S1: sin(2*pi*x) * cos(2*pi*y) — smooth interpolation."""
    x, y = xy[:, 0], xy[:, 1]
    return np.sin(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y)


def _s2_multifreq(xy: np.ndarray) -> np.ndarray:
    """S2: Sum of sinusoids at multiple frequencies — multiresolution capacity."""
    x, y = xy[:, 0], xy[:, 1]
    val = (
        0.50 * np.sin(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y)
        + 0.30 * np.sin(8.0 * np.pi * x + 6.0 * np.pi * y)
        + 0.20 * np.cos(16.0 * np.pi * x - 14.0 * np.pi * y)
        + 0.12 * np.sin(26.0 * np.pi * (x * 0.7 + y * 0.7))
    )
    return val


def _s3_localized_peaks(xy: np.ndarray) -> np.ndarray:
    """S3: Localized Gaussian peaks + smooth background — adaptive spatial allocation."""
    x, y = xy[:, 0], xy[:, 1]
    bg = 0.25 * np.sin(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y)
    # 6 deterministic narrow peaks (positive and negative)
    peaks = [
        (0.22, 0.28,  0.95, 0.032),
        (0.75, 0.25, -0.85, 0.028),
        (0.52, 0.55,  1.00, 0.040),
        (0.20, 0.78, -0.75, 0.024),
        (0.82, 0.76,  0.90, 0.035),
        (0.45, 0.18,  0.70, 0.020),
    ]
    out = bg.copy()
    for cx, cy, amp, sig in peaks:
        r2 = (x - cx) ** 2 + (y - cy) ** 2
        out += amp * np.exp(-0.5 * r2 / (sig * sig))
    return out


class _IrregularMeshTarget:
    """S4: Piecewise-affine field on a deterministic irregular Delaunay mesh."""

    def __init__(self, n_interior: int = 80, seed: int = 2026):
        rng = np.random.default_rng(seed)
        # Include corners + boundary points so convex hull covers [0, 1]^2 exactly
        b = np.linspace(0.0, 1.0, 7)
        boundary = np.vstack([
            np.column_stack([b, np.zeros_like(b)]),
            np.column_stack([b, np.ones_like(b)]),
            np.column_stack([np.zeros(len(b) - 2), b[1:-1]]),
            np.column_stack([np.ones(len(b) - 2), b[1:-1]]),
        ])
        interior = rng.uniform(0.03, 0.97, size=(n_interior, 2))
        self.verts = np.vstack([boundary, interior]).astype(np.float64)
        self.tri = Delaunay(self.verts)
        # Vertex scalar values in [-1, 1]
        self.values = rng.uniform(-1.0, 1.0, size=(len(self.verts),)).astype(np.float64)

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        pts = np.clip(xy.astype(np.float64), 0.0, 1.0)
        simplex = self.tri.find_simplex(pts)
        # Clamp any rare numerical boundary miss to nearest simplex via small eps inward
        miss = simplex < 0
        if np.any(miss):
            pts_in = np.clip(pts[miss], 1e-9, 1.0 - 1e-9)
            simplex[miss] = self.tri.find_simplex(pts_in)
        # Compute barycentric coordinates using Delaunay affine transform
        T = self.tri.transform[simplex, :2, :]      # [N, 2, 2]
        r = self.tri.transform[simplex, 2, :]       # [N, 2]
        diff = pts - r                               # [N, 2]
        b01 = np.einsum("nij,nj->ni", T, diff)       # [N, 2]
        b2 = 1.0 - b01[:, 0] - b01[:, 1]
        bary = np.column_stack([b01, b2])            # [N, 3]
        v_idx = self.tri.simplices[simplex]          # [N, 3]
        vals = self.values[v_idx]                    # [N, 3]
        return np.sum(bary * vals, axis=1)


_S4_TARGET = _IrregularMeshTarget(n_interior=80, seed=2026)

TASK_SPECS: Dict[str, Tuple[str, Callable[[np.ndarray], np.ndarray]]] = {
    "S1": ("sin(2pi*x)*cos(2pi*y) [smooth]", _s1_smooth),
    "S2": ("Multi-frequency sinusoids [multires]", _s2_multifreq),
    "S3": ("Localized Gaussian peaks + smooth bg [adaptive]", _s3_localized_peaks),
    "S4": ("Piecewise-affine irregular Delaunay mesh [geometric]", _S4_TARGET),
}


def make_dataset(
    task: str,
    n_train: int = 8192,
    n_val: int = 2048,
    n_test_rand: int = 8192,
    grid_res: int = 256,
    data_seed: int = 12345,
    device: str = "cuda",
) -> SyntheticSplit:
    if task not in TASK_SPECS:
        raise ValueError(f"Unknown task {task}; expected one of {list(TASK_SPECS)}")
    desc, fn = TASK_SPECS[task]
    rng = np.random.default_rng(data_seed)

    train_xy = rng.uniform(0.0, 1.0, size=(n_train, 2)).astype(np.float64)
    val_xy = rng.uniform(0.0, 1.0, size=(n_val, 2)).astype(np.float64)
    test_rand_xy = rng.uniform(0.0, 1.0, size=(n_test_rand, 2)).astype(np.float64)

    # Dense test grid at pixel centers (i + 0.5) / G to match graphics convention
    lin = (np.arange(grid_res, dtype=np.float64) + 0.5) / float(grid_res)
    gx, gy = np.meshgrid(lin, lin, indexing="xy")
    test_grid_xy = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    train_y = fn(train_xy).reshape(-1, 1)
    val_y = fn(val_xy).reshape(-1, 1)
    test_rand_y = fn(test_rand_xy).reshape(-1, 1)
    test_grid_y = fn(test_grid_xy).reshape(-1, 1)

    y_min = float(min(train_y.min(), val_y.min(), test_grid_y.min()))
    y_max = float(max(train_y.max(), val_y.max(), test_grid_y.max()))

    def to_t(arr):
        return torch.from_numpy(arr.astype(np.float32)).to(device)

    return SyntheticSplit(
        name=task,
        description=desc,
        train_xy=to_t(train_xy),
        train_y=to_t(train_y),
        val_xy=to_t(val_xy),
        val_y=to_t(val_y),
        test_rand_xy=to_t(test_rand_xy),
        test_rand_y=to_t(test_rand_y),
        test_grid_xy=to_t(test_grid_xy),
        test_grid_y=to_t(test_grid_y),
        grid_res=grid_res,
        y_min=y_min,
        y_max=y_max,
    )
