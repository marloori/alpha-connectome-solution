"""Batches for stateful truncated BPTT, streamed from the parquet files (see data/parquet.py).

Sequences are split into groups of `batch`, and each group is streamed through all SEQ_LEN rows in consecutive
`chunk`-row pieces, so the model carries its state across chunks exactly as at inference. A thread pool decodes
the next group while the current one trains. One Lightning epoch is one pass over the training sequences,
reshuffled at every pass; the group order of all `epochs` passes is drawn up front, so it depends only on the seed,
and a fractional `epochs` makes the last Lightning epoch a partial pass.
"""
from __future__ import annotations

import math
import warnings
from concurrent.futures import ThreadPoolExecutor

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from core.constants import SEQ_LEN
from data.auxiliary import AUX_HORIZONS, aux_scale, aux_targets
from data.parquet import Split
from data.types import sequence_types

# The streams decode with threads in the main process (see data/parquet.py), so Lightning's advice to add DataLoader
# worker processes does not apply, and their __len__ is exact.
warnings.filterwarnings('ignore', r'.*does not have many workers.*')
warnings.filterwarnings('ignore', r'.*`IterableDataset` has `__len__` defined.*')


def shuffled_groups(parts, batch, n_groups, rng):
    """`n_groups` groups of `batch` sequences, from repeated passes over `parts`, a list of (split, seq_idx).

    Each pass shuffles the sequences into groups (within one split, dropping the remainder) and then shuffles
    the groups.
    """
    groups = []
    while len(groups) < n_groups:
        epoch = []
        for split, seq_idx in parts:
            order = rng.permutation(seq_idx)
            epoch += [(split, np.sort(order[i:i + batch])) for i in range(0, len(order) - batch + 1, batch)]
        groups += [epoch[i] for i in rng.permutation(len(epoch))]
    return groups[:n_groups]


class GroupStream(IterableDataset):
    """Chunks of groups of sequences, in order. Each item is a dict:

    x (B, chunk, N_FEAT) features, y (B, chunk, 2) targets, first (the chunk starts a group: reset the state),
    start (row of the chunk's first row), group (groups done after this chunk, fractional, counted from
    `offset`), epoch (passes done), plus mask (B, chunk) is_scored when the split has it and aux (B, chunk,
    AUX_DIM) with `aux_scale`.
    """

    def __init__(self, groups, chunk, threads=4, aux_scale=None, groups_per_epoch=None, offset=0):
        self.groups, self.chunk, self.threads, self.aux_scale = groups, chunk, threads, aux_scale
        self.groups_per_epoch, self.offset = groups_per_epoch or len(groups), offset

    def __len__(self):
        return len(self.groups) * math.ceil(SEQ_LEN / self.chunk)

    def __iter__(self):
        if not self.groups:
            return
        with ThreadPoolExecutor(self.threads) as pool:
            pending = self.groups[0][0].load(self.groups[0][1], pool)
            for k in range(len(self.groups)):
                X, Y, M = pending.result()
                if k + 1 < len(self.groups):
                    pending = self.groups[k + 1][0].load(self.groups[k + 1][1], pool)
                for s in range(0, SEQ_LEN, self.chunk):
                    e = min(s + self.chunk, SEQ_LEN)
                    group = self.offset + k + e / SEQ_LEN
                    item = {'x': torch.from_numpy(np.ascontiguousarray(X[:, s:e])),
                            'y': torch.from_numpy(np.ascontiguousarray(Y[:, s:e])),
                            'first': s == 0, 'start': s, 'group': group, 'epoch': group / self.groups_per_epoch}
                    if M is not None:
                        item['mask'] = torch.from_numpy(np.ascontiguousarray(M[:, s:e]))
                    if self.aux_scale is not None:
                        item['aux'] = torch.from_numpy(aux_targets(X[:, s:e + max(AUX_HORIZONS)], e - s,
                                                                   self.aux_scale))
                    yield item


class SequenceData(L.LightningDataModule):
    """Training groups over `epochs` passes (train, plus valid with `with_valid`) and a fixed validation subset.

    data_dir: directory with train.parquet / valid.parquet (None: paths.DATASETS, i.e. $ALPHA_DATASETS).
    n_train: train on a random subset of this many sequences (0 = all). n_eval: validation sequences scored at
    each evaluation (0 = all), drawn with `eval_seed` from `eval_split`: 'all' validation sequences, or only half 'A'
    (even row-group index) or 'B' (odd), so that experiments can keep one half out of every choice made in training.
    types: train and evaluate only on sequences of these types (data/types.py; empty = all), for the per-type
    specialists of the routed submissions.
    aux: also yield auxiliary targets (LitModel.aux_weight).
    dtype: feature precision in memory; float16 halves the RAM of a group.
    """

    def __init__(self, data_dir=None, batch=128, chunk=1000, epochs=3.0, n_train=0, with_valid=False, n_eval=300,
                 eval_seed=123, eval_batch=64, eval_chunk=2000, threads=4, dtype='float16', aux=False, seed=0,
                 eval_split='all', types=()):
        super().__init__()
        self.data_dir, self.batch, self.chunk, self.epochs = data_dir, batch, chunk, epochs
        self.n_train, self.with_valid, self.n_eval, self.eval_seed = n_train, with_valid, n_eval, eval_seed
        self.eval_batch, self.eval_chunk, self.threads, self.dtype = eval_batch, eval_chunk, threads, dtype
        self.aux, self.seed = bool(aux), seed
        if eval_split not in ('all', 'A', 'B'):
            raise ValueError(f'unknown eval_split {eval_split!r}')
        self.eval_split = eval_split
        self.types = list(types or [])

    def setup(self, stage):
        self.valid = Split('valid', self.dtype, self.data_dir)
        pool = np.arange(self.valid.n)
        if self.eval_split != 'all':
            pool = pool[pool % 2 == (self.eval_split == 'B')]
        pool = self.of_types(self.valid, pool)
        eval_idx = (pool if not self.n_eval or self.n_eval >= len(pool)
                    else np.random.default_rng(self.eval_seed).choice(pool, self.n_eval, replace=False))
        self.eval_groups = [(self.valid, np.sort(eval_idx[i:i + self.eval_batch]))
                            for i in range(0, len(eval_idx), self.eval_batch)]
        if stage != 'fit':
            return
        self.train = Split('train', self.dtype, self.data_dir)
        rng = np.random.default_rng(self.seed)
        train_idx = (np.arange(self.train.n) if not self.n_train
                     else rng.choice(self.train.n, self.n_train, replace=False))
        parts = [(self.train, self.of_types(self.train, train_idx))]
        if self.with_valid:
            parts.append((self.valid, self.of_types(self.valid, np.arange(self.valid.n))))
        self.groups_per_epoch = sum(len(idx) // self.batch for _, idx in parts)
        self.train_groups = shuffled_groups(parts, self.batch, math.ceil(self.epochs * self.groups_per_epoch), rng)
        self.aux_scale = aux_scale(self.sample()) if self.aux else None

    def of_types(self, split, idx):
        return idx[np.isin(sequence_types(split)[idx], self.types)] if self.types else idx

    def sample(self, n_seq=64, seed=0):
        """Training sequences (n_seq, SEQ_LEN, N_FEAT) to calibrate data-dependent scales on."""
        idx = np.sort(np.random.default_rng(seed).choice(self.train.n, n_seq, replace=False))
        return self.train.read_many(idx, self.threads)[0]

    @property
    def total_steps(self):
        """Training steps over the whole run (the cosine schedule's length), fractional last pass included."""
        return len(self.train_groups) * math.ceil(SEQ_LEN / self.chunk)

    def train_dataloader(self):
        """The current Lightning epoch's pass (needs trainer.reload_dataloaders_every_n_epochs=1)."""
        start = self.trainer.current_epoch * self.groups_per_epoch
        stream = GroupStream(self.train_groups[start:start + self.groups_per_epoch], self.chunk, self.threads,
                             self.aux_scale, self.groups_per_epoch, offset=start)
        return DataLoader(stream, batch_size=None, pin_memory=torch.cuda.is_available())

    def val_dataloader(self):
        stream = GroupStream(self.eval_groups, self.eval_chunk, self.threads)
        return DataLoader(stream, batch_size=None, pin_memory=torch.cuda.is_available())
