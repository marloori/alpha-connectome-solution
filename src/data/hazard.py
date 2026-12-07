"""Training labels for the hazard head: time to the next target change and the size of that change.

The targets are piecewise constant: they change only on some two-sided i0 price events, and the model scores worst
far from the next change. These labels ask the model, at every row t and for each target, (1) how many rows k_t
until the target next changes, as a discrete-time survival problem over the bins

    [1], (1, 10], (10, 100], (100, 1000], > 1000 rows,

right-censored at the end of the sequence, and (2) the jump dy_t = y(after the next change) - y_t, both on clipped
targets. They read the future of the sequence, so they exist only in training: a group's sequences are decoded in
full before their chunks are streamed, so every chunk sees its rows' futures (like data/auxiliary.py).

Survival encoding, per row and target (training.hazard_module.hazard_nll): `s` is the number of bins the row is known
to survive and `e` whether the change is observed inside bin `s` (s < 4). Observed change in bin j < 4: s = j, e = 1.
Observed change after 1,000 rows: s = 4, e = 0 (the last bin is open-ended). Censored with `left` rows to the end and
no change among them (k > left): s = number of bin upper edges <= left, e = 0.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.utils.data import DataLoader

from core.constants import CLIP, SEQ_LEN
from data.auxiliary import AUX_HORIZONS, aux_targets
from data.datamodule import GroupStream, SequenceData

HZ_EDGES = np.array([1, 10, 100, 1000])  # upper edges of bins 0-3; bin 4 is > 1000 rows
N_HZ = len(HZ_EDGES)  # hazards per target (the last bin needs none)


def hazard_labels(y):
    """y (B, T, K) targets -> s (B, T, K) int8, e (B, T, K) bool, dy (B, T, K) float32 (NaN when censored), k.

    k (B, T, K) int32: rows until the next change (>= 1) where observed, else -(rows left + 1) (a censored lower
    bound, k > rows left).
    """
    B, T, K = y.shape
    t = np.arange(T)[None, :, None]
    ch = np.zeros(y.shape, bool)
    ch[:, 1:] = y[:, 1:] != y[:, :-1]
    first = np.minimum.accumulate(np.where(ch, t, T)[:, ::-1], axis=1)[:, ::-1]  # first change row >= t
    nxt = np.concatenate([first[:, 1:], np.full((B, 1, K), T)], 1)  # first change row > t (T: none)
    observed = nxt < T
    k = nxt - t
    left = T - 1 - t  # rows after t
    s_obs = np.searchsorted(HZ_EDGES, k, side='left')  # bin of k: 1 -> 0, 2..10 -> 1, ..., > 1000 -> 4
    s_cen = np.searchsorted(HZ_EDGES, np.broadcast_to(left, k.shape), side='right')  # bins fully survived
    s = np.where(observed, s_obs, s_cen).astype(np.int8)
    e = observed & (s_obs < N_HZ)
    yc = np.clip(y, -CLIP, CLIP).astype(np.float32)
    after = np.take_along_axis(yc, np.minimum(nxt, T - 1), axis=1)
    dy = np.where(observed, after - yc, np.nan).astype(np.float32)
    return s, e, dy, np.where(observed, k, -(left + 1)).astype(np.int32)


def dy_scale(Y):
    """|clipped y|-weighted RMS of dy over targets Y (n, T, 2), so the dy loss starts near 1."""
    _, _, dy, _ = hazard_labels(Y)
    w = np.abs(np.clip(Y, -CLIP, CLIP)) * ~np.isnan(dy)
    return float(np.sqrt((w * np.nan_to_num(dy) ** 2).sum() / w.sum()))


class HazardGroupStream(GroupStream):
    """GroupStream whose items also hold the hazard labels: hz_s (B, chunk, 2) int8, hz_e (B, chunk, 2) bool and
    dy (B, chunk, 2) float32 (dy / `dy_scale`, NaN where censored), computed once per group on whole sequences."""

    def __init__(self, groups, chunk, threads=4, aux_scale=None, groups_per_epoch=None, offset=0, dy_scale=1.0):
        super().__init__(groups, chunk, threads, aux_scale, groups_per_epoch, offset)
        self.dy_scale = dy_scale

    def __iter__(self):
        if not self.groups:
            return
        with ThreadPoolExecutor(self.threads) as pool:
            pending = self.groups[0][0].load(self.groups[0][1], pool)
            for k in range(len(self.groups)):
                X, Y, M = pending.result()
                if k + 1 < len(self.groups):
                    pending = self.groups[k + 1][0].load(self.groups[k + 1][1], pool)
                hz_s, hz_e, dy, _ = hazard_labels(Y)
                dy /= self.dy_scale
                for s in range(0, SEQ_LEN, self.chunk):
                    e = min(s + self.chunk, SEQ_LEN)
                    group = self.offset + k + e / SEQ_LEN
                    item = {'x': torch.from_numpy(np.ascontiguousarray(X[:, s:e])),
                            'y': torch.from_numpy(np.ascontiguousarray(Y[:, s:e])),
                            'first': s == 0, 'start': s, 'group': group, 'epoch': group / self.groups_per_epoch,
                            'hz_s': torch.from_numpy(np.ascontiguousarray(hz_s[:, s:e])),
                            'hz_e': torch.from_numpy(np.ascontiguousarray(hz_e[:, s:e])),
                            'dy': torch.from_numpy(np.ascontiguousarray(dy[:, s:e]))}
                    if M is not None:
                        item['mask'] = torch.from_numpy(np.ascontiguousarray(M[:, s:e]))
                    if self.aux_scale is not None:
                        item['aux'] = torch.from_numpy(aux_targets(X[:, s:e + max(AUX_HORIZONS)], e - s,
                                                                   self.aux_scale))
                    yield item


class HazardData(SequenceData):
    """SequenceData whose training stream adds the hazard labels (validation is unchanged: it never needs them).

    Same arguments, groups and data order as SequenceData, so the training budget is unchanged.
    """

    def setup(self, stage):
        super().setup(stage)
        if stage == 'fit':
            idx = np.sort(np.random.default_rng(0).choice(self.train.n, 64, replace=False))
            self.dy_scale = dy_scale(self.train.targets(idx, self.threads)[0])

    def train_dataloader(self):
        start = self.trainer.current_epoch * self.groups_per_epoch
        stream = HazardGroupStream(self.train_groups[start:start + self.groups_per_epoch], self.chunk, self.threads,
                                   self.aux_scale, self.groups_per_epoch, offset=start, dy_scale=self.dy_scale)
        return DataLoader(stream, batch_size=None, pin_memory=torch.cuda.is_available())

