"""Auxiliary targets: the upcoming change of the i0 order book, for LitModel's training-only head.

The rows of a sequence are all in the training data, so these targets are free. For each of the first 44
features (22 price-like + 22 volume-like) and horizon h: mean(x[t+1 .. t+h]) - x[t].
"""
from __future__ import annotations

import numpy as np

AUX_FEATURES = np.arange(44)
AUX_HORIZONS = (10, 100)
AUX_DIM = len(AUX_FEATURES) * len(AUX_HORIZONS)


def aux_targets(x_ahead, n_rows, scale):
    """Future-change targets for the first `n_rows` rows of `x_ahead` (B, n_rows + max h, F).

    Rows whose horizon runs past the end of the sequence get NaN (masked in the
    loss). `scale` divides each output by its typical size so all count equally.
    """
    x = x_ahead[..., AUX_FEATURES].astype(np.float32)
    csum = np.concatenate([np.zeros_like(x[:, :1]), np.cumsum(x, axis=1)], axis=1)
    out = []
    for h in AUX_HORIZONS:
        a = np.full((x.shape[0], n_rows, x.shape[2]), np.nan, np.float32)
        ok = min(n_rows, x.shape[1] - h)
        if ok > 0:
            a[:, :ok] = (csum[:, h + 1:h + 1 + ok] - csum[:, 1:1 + ok]) / h - x[:, :ok]
        out.append(a)
    return np.concatenate(out, axis=-1) / scale


def aux_scale(xs):
    """Per-output standard deviation of the auxiliary targets over sequences xs (n, SEQ_LEN, F)."""
    a = aux_targets(xs, xs.shape[1], 1.0)
    return np.nanstd(a.reshape(-1, AUX_DIM), axis=0).astype(np.float32) + 1e-6
