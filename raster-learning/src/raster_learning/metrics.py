"""Evaluation metrics for Phase 1 synthetic function approximation."""

import math
from typing import Dict

import torch


@torch.no_grad()
def eval_metrics(pred: torch.Tensor, target: torch.Tensor, data_range: float) -> Dict[str, float]:
    diff = (pred - target).to(torch.float64)
    mse = float(torch.mean(diff * diff).item())
    mae = float(torch.mean(torch.abs(diff)).item())
    max_err = float(torch.max(torch.abs(diff)).item())
    rmse = math.sqrt(mse)
    psnr = 20.0 * math.log10(max(data_range, 1e-12) / max(rmse, 1e-12))
    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "max_err": max_err,
        "psnr": psnr,
    }
