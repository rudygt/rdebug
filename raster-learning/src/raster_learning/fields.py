"""Phase 1 reference models (~16K parameter budget):
  - TextureScalar: 128x128x1 scalar texture (no readout), 16,384 params
  - TextureField: 64x64x4 RGBA texture + Linear(4->1) readout, 16,389 params
  - MultiResTexture: 16^2x4 + 32^2x4 + 48^2x4 textures + Linear(12->32->1), 14,785 params
  - RegularMeshField: 128x128 fixed regular triangulated mesh (barycentric), 16,384 params
  - MLPReLU: 2 -> 128 -> 128 -> 1, 17,025 params
  - MLPFourier: fixed random Fourier features (64 freq -> 128D) -> 104 -> 40 -> 1, 17,609 params
  - SIREN: 2 -> 128 -> 128 -> 1 with sinusoidal activations, 17,025 params

All models take xy: [N, 2] in [0, 1] and return y: [N, 1].
Coordinate convention: align_corners=True (u=0 -> index 0, u=1 -> index W-1),
matching CUDA tex2D(u*(W-1) + 0.5) with cudaAddressModeClamp.
"""

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextureScalar(nn.Module):
    """Scalar 2D trainable texture without a readout network."""

    def __init__(self, resolution: int = 128):
        super().__init__()
        self.resolution = resolution
        self.texture = nn.Parameter(torch.zeros(1, 1, resolution, resolution))

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        uv = (2.0 * xy - 1.0).reshape(1, -1, 1, 2)
        z = F.grid_sample(
            self.texture, uv, mode="bilinear", padding_mode="border", align_corners=True
        )
        return z[0, 0, :, 0].unsqueeze(-1)


class TextureField(nn.Module):
    """Vector-valued 2D trainable texture (RGBA) + linear readout (Roadmap §5)."""

    def __init__(self, resolution: int = 64, channels: int = 4):
        super().__init__()
        self.resolution = resolution
        self.channels = channels
        self.texture = nn.Parameter(torch.randn(1, channels, resolution, resolution) * 0.01)
        self.readout = nn.Linear(channels, 1)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        uv = (2.0 * xy - 1.0).reshape(1, -1, 1, 2)
        z = F.grid_sample(
            self.texture, uv, mode="bilinear", padding_mode="border", align_corners=True
        )
        return self.readout(z[0, :, :, 0].T)


class MultiResTexture(nn.Module):
    """Multiresolution 2D texture hierarchy + compact MLP readout."""

    def __init__(self, resolutions=(16, 32, 48), channels: int = 4, hidden: int = 32):
        super().__init__()
        self.resolutions = tuple(resolutions)
        self.channels = channels
        self.levels = nn.ParameterList([
            nn.Parameter(torch.randn(1, channels, r, r) * 0.01) for r in self.resolutions
        ])
        in_dim = len(self.resolutions) * channels
        self.readout = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        uv = (2.0 * xy - 1.0).reshape(1, -1, 1, 2)
        feats = []
        for tex in self.levels:
            z = F.grid_sample(
                tex, uv, mode="bilinear", padding_mode="border", align_corners=True
            )
            feats.append(z[0, :, :, 0].T)
        return self.readout(torch.cat(feats, dim=-1))


class RegularMeshField(nn.Module):
    """Fixed regular triangulated 2D mesh with piecewise-affine barycentric interpolation.

    Grid has (G x G) vertices covering [0, 1]^2, forming (G-1) x (G-1) quads, each
    split along the (0,0)-(1,1) diagonal into two triangles (matching CUDA/OpenGL).
    """

    def __init__(self, grid_verts: int = 128):
        super().__init__()
        self.grid_verts = grid_verts
        self.values = nn.Parameter(torch.zeros(grid_verts, grid_verts))

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        G = self.grid_verts
        Gm1 = G - 1
        xy_c = xy.clamp(0.0, 1.0)
        gx = xy_c[:, 0] * Gm1
        gy = xy_c[:, 1] * Gm1

        x0 = torch.floor(gx).to(torch.long).clamp(0, Gm1 - 1)
        y0 = torch.floor(gy).to(torch.long).clamp(0, Gm1 - 1)
        fx = gx - x0.to(gx.dtype)
        fy = gy - y0.to(gy.dtype)

        # Vertices of cell (x0, y0)
        v00 = self.values[y0, x0]
        v10 = self.values[y0, x0 + 1]
        v01 = self.values[y0 + 1, x0]
        v11 = self.values[y0 + 1, x0 + 1]

        # Lower-right triangle (fx >= fy): (0,0), (1,0), (1,1)
        out_lr = (1.0 - fx) * v00 + (fx - fy) * v10 + fy * v11
        # Upper-left triangle (fx < fy): (0,0), (1,1), (0,1)
        out_ul = (1.0 - fy) * v00 + fx * v11 + (fy - fx) * v01
        out = torch.where(fx >= fy, out_lr, out_ul)
        return out.unsqueeze(-1)


class MLPReLU(nn.Module):
    """Standard ReLU MLP baseline (2 -> 128 -> 128 -> 1 = 17,025 params)."""

    def __init__(self, hidden: int = 128, depth: int = 2):
        super().__init__()
        layers = [nn.Linear(2, hidden), nn.ReLU(inplace=True)]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU(inplace=True)]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        return self.net(2.0 * xy - 1.0)


class MLPFourier(nn.Module):
    """Random Fourier Features + ReLU MLP baseline (~16.6K learnable params)."""

    def __init__(self, n_freqs: int = 64, sigma: float = 6.0, hidden1: int = 96, hidden2: int = 40):
        super().__init__()
        # Fixed Gaussian frequency matrix B (buffer, counted separately in memory)
        B = torch.randn(2, n_freqs) * sigma
        self.register_buffer("B", B)
        self.net = nn.Sequential(
            nn.Linear(2 * n_freqs, hidden1),
            nn.ReLU(inplace=True),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden2, 1),
        )

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * math.pi * (xy @ self.B)
        feats = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return self.net(feats)


class SineLayer(nn.Module):
    def __init__(self, in_f: int, out_f: int, omega_0: float = 30.0, is_first: bool = False):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_f, out_f)
        with torch.no_grad():
            if is_first:
                bound = 1.0 / in_f
            else:
                bound = math.sqrt(6.0 / in_f) / omega_0
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN(nn.Module):
    """SIREN sinusoidal INR baseline (2 -> 128 -> 128 -> 1 = 17,025 params)."""

    def __init__(self, hidden: int = 128, depth: int = 2, omega_0: float = 15.0):
        super().__init__()
        layers = [SineLayer(2, hidden, omega_0=omega_0, is_first=True)]
        for _ in range(depth - 1):
            layers.append(SineLayer(hidden, hidden, omega_0=omega_0, is_first=False))
        final = nn.Linear(hidden, 1)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden) / omega_0
            final.weight.uniform_(-bound, bound)
        layers.append(final)
        self.net = nn.Sequential(*layers)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        return self.net(2.0 * xy - 1.0)


def model_footprint(model: nn.Module) -> Dict[str, int]:
    """Count learnable params, fixed buffers, and raw serialized bytes (FP32)."""
    learnable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    learnable_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    buffer_params = sum(b.numel() for b in model.buffers())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return {
        "learnable_params": int(learnable_params),
        "buffer_params": int(buffer_params),
        "total_bytes_fp32": int(learnable_bytes + buffer_bytes),
        "adam_state_bytes": int(learnable_bytes * 2),  # m and v tensors
    }


def build_model(name: str, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    if name == "tex_scalar_128":
        return TextureScalar(resolution=128)         # 16,384 params
    if name == "tex_rgba_64":
        return TextureField(resolution=64, channels=4)  # 16,389 params
    if name == "tex_multires":
        return MultiResTexture(resolutions=(16, 32, 48), channels=4, hidden=32)  # 14,785 params
    if name == "mesh_reg_128":
        return RegularMeshField(grid_verts=128)      # 16,384 params
    if name == "mlp_relu_16k":
        return MLPReLU(hidden=128, depth=2)          # 17,025 params
    if name == "mlp_fourier_16k":
        return MLPFourier(n_freqs=64, sigma=6.0, hidden1=96, hidden2=40)  # 16,329 params (+128 buf)
    if name == "siren_16k":
        return SIREN(hidden=128, depth=2, omega_0=15.0)  # 17,025 params
    raise ValueError(f"Unknown model {name}")
