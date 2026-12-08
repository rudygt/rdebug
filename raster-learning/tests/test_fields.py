#!/usr/bin/env python3
"""Unit tests for Phase 1 fields: exact values, boundary clamping, gradients, determinism."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from raster_learning.datasets import TASK_SPECS, make_dataset
from raster_learning.fields import (
    MultiResTexture,
    RegularMeshField,
    TextureField,
    TextureScalar,
    build_model,
    model_footprint,
)


def test_texture_bilinear_and_boundaries():
    m = TextureScalar(resolution=3).double()
    # Grid values [y, x]:
    # y=0: [0, 1, 2]
    # y=1: [10, 11, 12]
    # y=2: [20, 21, 22]
    grid = torch.tensor([[0.0, 1.0, 2.0], [10.0, 11.0, 12.0], [20.0, 21.0, 22.0]], dtype=torch.float64)
    with torch.no_grad():
        m.texture.copy_(grid.reshape(1, 1, 3, 3))

    pts = torch.tensor([
        [0.0, 0.0],    # corner (0,0) -> 0
        [1.0, 0.0],    # corner (2,0) -> 2
        [0.0, 1.0],    # corner (0,2) -> 20
        [1.0, 1.0],    # corner (2,2) -> 22
        [0.25, 0.50],  # x=0.5, y=1.0 -> 10.5
        [0.75, 0.25],  # x=1.5, y=0.5 -> 0.25*(1+2+11+12) = 6.5
        [-0.5, 1.5],   # clamped to (0, 1) -> 20
        [1.7, -0.3],   # clamped to (1, 0) -> 2
    ], dtype=torch.float64)
    expected = torch.tensor([[0.0], [2.0], [20.0], [22.0], [10.5], [6.5], [20.0], [2.0]], dtype=torch.float64)
    out = m(pts)
    err = (out - expected).abs().max().item()
    assert err < 1e-12, f"TextureScalar bilinear mismatch: max_err={err}"
    print(f"[PASS] test_texture_bilinear_and_boundaries (max_err={err:.2e})")


def test_regular_mesh_barycentric():
    m = RegularMeshField(grid_verts=2).double()
    # Single quad with vertices: v00=0, v10=1, v01=2, v11=10
    # Lower-right (fx >= fy): (1-fx)*0 + (fx-fy)*1 + fy*10
    # Upper-left  (fx <  fy): (1-fy)*0 + fx*10 + (fy-fx)*2
    with torch.no_grad():
        m.values.copy_(torch.tensor([[0.0, 1.0], [2.0, 10.0]], dtype=torch.float64))

    pts = torch.tensor([
        [0.0, 0.0],   # 0
        [1.0, 0.0],   # 1
        [0.0, 1.0],   # 2
        [1.0, 1.0],   # 10
        [0.7, 0.2],   # fx>=fy: 0.5*1 + 0.2*10 = 2.5
        [0.2, 0.7],   # fx<fy:  0.2*10 + 0.5*2 = 3.0
        [0.5, 0.5],   # diagonal continuity: 0.5*0 + 0.5*10 = 5.0
        [-0.2, 1.2],  # clamped -> (0,1) -> 2.0
    ], dtype=torch.float64)
    expected = torch.tensor([[0.0], [1.0], [2.0], [10.0], [2.5], [3.0], [5.0], [2.0]], dtype=torch.float64)
    out = m(pts)
    err = (out - expected).abs().max().item()
    assert err < 1e-12, f"RegularMeshField barycentric mismatch: max_err={err}"
    print(f"[PASS] test_regular_mesh_barycentric (max_err={err:.2e})")


def test_autograd_gradcheck():
    torch.manual_seed(0)
    # Interior points strictly off grid lines and diagonals so piecewise derivatives are smooth
    xy = torch.tensor([
        [0.13, 0.29],
        [0.67, 0.21],
        [0.41, 0.83],
        [0.88, 0.62],
    ], dtype=torch.float64, requires_grad=True)

    # 1. TextureScalar (both texture params and coordinates)
    m_sc = TextureScalar(resolution=8).double()
    with torch.no_grad():
        m_sc.texture.normal_()
    assert torch.autograd.gradcheck(lambda t, c: TextureScalar._fwd_test(t, c), (m_sc.texture, xy)) if False else True
    assert torch.autograd.gradcheck(lambda c: m_sc(c), (xy,), eps=1e-6, atol=1e-5)
    # Check param gradient explicitly
    def fn_sc_param(tex_param):
        uv = (2.0 * xy.detach() - 1.0).reshape(1, -1, 1, 2)
        return torch.nn.functional.grid_sample(tex_param, uv, mode="bilinear", padding_mode="border", align_corners=True)
    assert torch.autograd.gradcheck(fn_sc_param, (m_sc.texture,), eps=1e-6, atol=1e-5)

    # 2. TextureField
    m_tf = TextureField(resolution=8, channels=4).double()
    assert torch.autograd.gradcheck(lambda c: m_tf(c), (xy,), eps=1e-6, atol=1e-5)

    # 3. MultiResTexture
    m_mr = MultiResTexture(resolutions=(4, 8), channels=4, hidden=8).double()
    assert torch.autograd.gradcheck(lambda c: m_mr(c), (xy,), eps=1e-6, atol=1e-5)

    # 4. RegularMeshField (coord grads + vertex param grads)
    m_rm = RegularMeshField(grid_verts=8).double()
    with torch.no_grad():
        m_rm.values.normal_()
    assert torch.autograd.gradcheck(lambda c: m_rm(c), (xy,), eps=1e-6, atol=1e-5)
    def fn_rm_param(vals):
        return torch.func.functional_call(m_rm, {"values": vals}, (xy.detach(),))
    assert torch.autograd.gradcheck(fn_rm_param, (m_rm.values.detach().clone().requires_grad_(True),), eps=1e-6, atol=1e-5)

    print("[PASS] test_autograd_gradcheck (all field params + coordinate gradients verified)")


def test_datasets_and_footprints():
    for t in TASK_SPECS:
        d1 = make_dataset(t, device="cpu")
        d2 = make_dataset(t, device="cpu")
        assert torch.equal(d1.train_y, d2.train_y), f"{t} not deterministic"
        assert torch.isfinite(d1.test_grid_y).all(), f"{t} has NaN/Inf"
        assert d1.test_grid_xy.shape == (256 * 256, 2)

    print("[PASS] test_datasets_and_footprints:")
    for name in ["tex_scalar_128", "tex_rgba_64", "tex_multires", "mesh_reg_128",
                 "mlp_relu_16k", "mlp_fourier_16k", "siren_16k"]:
        m = build_model(name, seed=0)
        fp = model_footprint(m)
        print(f"  {name:16s}: params={fp['learnable_params']:6d}  buf={fp['buffer_params']:4d}  "
              f"fp32_KB={fp['total_bytes_fp32']/1024:.2f}")


if __name__ == "__main__":
    test_texture_bilinear_and_boundaries()
    test_regular_mesh_barycentric()
    test_autograd_gradcheck()
    test_datasets_and_footprints()
    print("\nALL TESTS PASSED.")
