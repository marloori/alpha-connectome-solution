"""Training losses."""
from __future__ import annotations

import torch

from core.constants import CLIP

# Quiet regime: chunk-mean a3 above the upper tercile of validation sequences (tools/regime_probe.py); the model
# scores 0.56 there vs 0.71-0.75 elsewhere.
A3_COL, A3_QUIET = 107, -0.218


def quiet_weights(x, k):
    """Per-sequence loss weights (B,) of a chunk x (B, T, N_FEAT): 1 + k in the quiet regime, else 1."""
    return 1.0 + k * (x[:, :, A3_COL].mean(1) > A3_QUIET).float()


def weighted_mse_loss(pred, y, seq_w=None):
    """MSE on clipped targets, each row weighted by |clipped target| like the metric.

    seq_w (B,), optional: multiplies the weights of whole sequences (LitModel's quiet_weight).
    """
    target = y.clamp(-CLIP, CLIP)
    w = target.abs()
    if seq_w is not None:
        w = w * seq_w[:, None, None]
    return (w * (pred - target) ** 2).sum() / (w.sum() + 1e-8)


def weighted_corr_loss(pred, y):
    """Negative batch Weighted Pearson (|clipped y| weights, pooled over the chunk's rows), averaged over targets.

    It ignores the scale and offset of the predictions, as the metric does, so on its own it is worse than the
    MSE; LitModel's `mix` loss adds the MSE back as an anchor.
    """
    y = y.clamp(-CLIP, CLIP)
    w = y.abs()
    total = w.sum(dim=(0, 1)) + 1e-8
    ym = (w * y).sum(dim=(0, 1)) / total
    pm = (w * pred).sum(dim=(0, 1)) / total
    yc, pc = y - ym, pred - pm
    cov = (w * yc * pc).sum(dim=(0, 1))
    vy = (w * yc * yc).sum(dim=(0, 1))
    vp = (w * pc * pc).sum(dim=(0, 1))
    return -(cov / torch.sqrt(vy * vp + 1e-12)).mean()


def aux_loss(pred, target):
    """MSE on the scaled auxiliary targets, ignoring rows without a full horizon (NaN)."""
    ok = ~torch.isnan(target)
    return ((pred - torch.nan_to_num(target)) ** 2 * ok).sum() / ok.sum().clamp_min(1)
