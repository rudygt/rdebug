#!/usr/bin/env python3
"""Export seed-0 trained MultiResTexture weights and reference outputs for CUDA Phase 3."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from raster_learning.fields import MultiResTexture, build_model


def main():
    export_root = Path("results/phase1/exports")
    for task in ["S1", "S2", "S3", "S4"]:
        tdir = export_root / task
        m: MultiResTexture = build_model("tex_multires", seed=0).cuda().eval()
        sd = torch.load(tdir / "tex_multires_seed0.pt", map_location="cuda", weights_only=True)
        m.load_state_dict(sd)

        grid_xy = torch.from_numpy(np.load(tdir / "test_grid_xy.npy")).cuda()
        rand_xy = torch.from_numpy(np.load(tdir / "test_rand_xy.npy")).cuda()

        with torch.no_grad():
            ref_grid = m(grid_xy).cpu().numpy().astype(np.float32)
            ref_rand = m(rand_xy).cpu().numpy().astype(np.float32)

        ref_grid.tofile(tdir / "tex_multires_ref_grid.bin")
        ref_rand.tofile(tdir / "tex_multires_ref_rand.bin")

        level_meta = []
        for idx, (res, lvl) in enumerate(zip(m.resolutions, m.levels)):
            # Interleaved [H, W, 4] for float4 cudaArray upload
            arr = lvl[0].permute(1, 2, 0).contiguous().detach().cpu().numpy().astype(np.float32)
            arr.tofile(tdir / f"tex_multires_l{idx}.bin")
            level_meta.append({
                "res": int(res),
                "min": float(arr.min()),
                "max": float(arr.max()),
            })

        # Readout: Linear(12->32) + ReLU + Linear(32->1)
        w1 = m.readout[0].weight.detach().cpu().numpy().astype(np.float32)  # [32, 12]
        b1 = m.readout[0].bias.detach().cpu().numpy().astype(np.float32)    # [32]
        w2 = m.readout[2].weight.detach().cpu().numpy().astype(np.float32)  # [1, 32]
        b2 = float(m.readout[2].bias.detach().cpu().item())

        w1.tofile(tdir / "tex_multires_w1.bin")
        b1.tofile(tdir / "tex_multires_b1.bin")
        w2.tofile(tdir / "tex_multires_w2.bin")

        meta = json.loads((tdir / "meta.json").read_text())
        meta["tex_multires"] = {
            "levels": level_meta,
            "hidden": 32,
            "b2": b2,
        }
        (tdir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"Exported tex_multires for {task}: levels={[l['res'] for l in level_meta]}, b2={b2:.5f}")


if __name__ == "__main__":
    main()
