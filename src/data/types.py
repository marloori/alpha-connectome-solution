"""Sequence types: every target value of a sequence is a whole multiple of one step size, and the step size takes
four values (EXPERIMENTS.md, "Label structure"). The type of a sequence is the index of its step in STEPS.

Types are read off the targets, so `sequence_types` is for training and analysis only. At inference the type is
recognised from the warm-up rows (submit/routed.py). Results are cached in <repo>/cache/types_<split>.npy.
"""
from __future__ import annotations

import numpy as np

from core.paths import ROOT

STEPS = (0.12543314, 0.24132973, 0.46853607, 0.65686767)
CACHE = ROOT / 'cache'


def sequence_types(split, batch=256):
    """Type of every sequence of a data.parquet.Split (int8, index into STEPS)."""
    path = CACHE / f'types_{split.path.stem}.npy'
    if path.exists():
        types = np.load(path)
        if len(types) == split.n:
            return types
    steps = np.array(STEPS, np.float64)
    types = np.zeros(split.n, np.int8)
    for s in range(0, split.n, batch):
        idx = np.arange(s, min(s + batch, split.n))
        for i, y in zip(idx, split.targets(idx)[0]):
            u = np.unique(y.astype(np.float64))
            misfit = np.array([np.abs(u / st - np.round(u / st)).max() for st in steps])
            fits = np.flatnonzero(misfit < 0.02)
            if not len(fits):
                raise ValueError(f'{split.path.name} sequence {i}: targets fit none of the steps {STEPS}')
            if len(fits) > 1:  # e.g. only even multiples of a finer step: take the step closest to the smallest gap
                d = np.diff(u)
                d = d[d > 1e-6]
                fits = fits[[np.abs(steps[fits] - d.min()).argmin()]] if len(d) else fits[:1]
            types[i] = fits[0]
    CACHE.mkdir(exist_ok=True)
    np.save(path, types)
    return types
