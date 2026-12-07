"""The competition metric: global clipped Weighted Pearson (METRIC.md), accumulated over batches."""
from __future__ import annotations

import numpy as np

from core.constants import CLIP


class WPAccumulator:
    """Global clipped Weighted Pearson via raw weighted moment sums (float64)."""

    def __init__(self):
        self.s = np.zeros((6, 2))  # W, Sy, Sp, Syy, Spp, Syp

    def add(self, y, p):
        y = np.clip(y.astype(np.float64), -CLIP, CLIP)
        p = np.clip(p.astype(np.float64), -CLIP, CLIP)
        w = np.abs(y)
        self.s += np.stack([w.sum(0), (w * y).sum(0), (w * p).sum(0),
                            (w * y * y).sum(0), (w * p * p).sum(0), (w * y * p).sum(0)])

    def result(self):
        """(mean over targets, per-target array)."""
        W, Sy, Sp, Syy, Spp, Syp = self.s
        with np.errstate(divide='ignore', invalid='ignore'):
            cov = Syp / W - Sy * Sp / W ** 2
            vy = Syy / W - (Sy / W) ** 2
            vp = Spp / W - (Sp / W) ** 2
            r = cov / np.sqrt(vy * vp)
        return float(r.mean()), r
