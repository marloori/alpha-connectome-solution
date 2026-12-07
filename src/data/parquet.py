"""Whole sequences read straight from the competition parquet files (no torch, so the scorer env can use it).

Each parquet row group is exactly one sequence, so a sequence is one independent read. Decoding one takes
~20 ms on one core and pyarrow releases the GIL while it decodes, so a few threads keep up with training (~0.7 s
per group of 128 sequences with 4 threads, against ~4.5 s of GPU time per group). This replaced a 58 GB memmap
cache that had to be built before training.

The footer metadata of train.parquet alone takes ~0.9 GB of RAM. A Split parses it once and its per-thread
readers share it; worker processes would each parse it again, so decode with threads.
"""
from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from core.constants import N_FEAT, SEQ_LEN
from core.paths import DATASETS, ROOT

sys.path.insert(0, str(ROOT))
from utils import FEATURE_COLUMNS  # noqa: E402

pa.set_memory_pool(pa.system_memory_pool())


class Split:
    """One split's parquet file (train or valid); sequence i is row group i.

    Features are returned in `dtype`: float16 halves the memory of a training group, float32 is exactly what
    the scorer feeds.
    """

    def __init__(self, name, dtype='float32', data_dir=None):
        self.path = Path(data_dir or DATASETS) / f'{name}.parquet'
        self.meta = pq.ParquetFile(self.path).metadata
        self.n = self.meta.num_row_groups
        names = self.meta.schema.to_arrow_schema().names
        self.has_mask = 'is_scored' in names
        self.columns = FEATURE_COLUMNS + ['t0', 't1'] + ['is_scored'] * self.has_mask
        self.dtype = np.dtype(dtype)
        self._local = threading.local()

    def _file(self):
        pf = getattr(self._local, 'pf', None)
        if pf is None:
            pf = self._local.pf = pq.ParquetFile(self.path, metadata=self.meta)
        return pf

    def read(self, i, x=None):
        """Sequence i: features (SEQ_LEN, N_FEAT) in `dtype` (written into `x` if given), targets (SEQ_LEN, 2)
        float32, and the is_scored mask (SEQ_LEN,) bool or None."""
        table = self._file().read_row_group(int(i), columns=self.columns, use_threads=False)
        assert table.num_rows == SEQ_LEN
        if x is None:
            x = np.empty((SEQ_LEN, N_FEAT), self.dtype)
        for j, c in enumerate(FEATURE_COLUMNS):
            x[:, j] = table[c].to_numpy()
        y = np.column_stack([table['t0'].to_numpy(), table['t1'].to_numpy()]).astype(np.float32)
        m = table['is_scored'].to_numpy(zero_copy_only=False).astype(bool) if self.has_mask else None
        return x, y, m

    def load(self, idx, pool):
        """Start decoding sequences `idx` on a thread pool; `.result()` waits and returns the stacked arrays."""
        return Loading(self, idx, pool)

    def read_many(self, idx, threads=4):
        """Sequences `idx` stacked: X (n, SEQ_LEN, N_FEAT), Y (n, SEQ_LEN, 2), M (n, SEQ_LEN) or None."""
        with ThreadPoolExecutor(threads) as pool:
            return self.load(idx, pool).result()

    def targets(self, idx, threads=4):
        """Targets (n, SEQ_LEN, 2) and is_scored (n, SEQ_LEN) or None of sequences `idx`, skipping the features."""
        cols = ['t0', 't1'] + ['is_scored'] * self.has_mask

        def one(i):
            table = self._file().read_row_group(int(i), columns=cols, use_threads=False)
            y = np.column_stack([table['t0'].to_numpy(), table['t1'].to_numpy()]).astype(np.float32)
            return y, table['is_scored'].to_numpy(zero_copy_only=False).astype(bool) if self.has_mask else None

        with ThreadPoolExecutor(threads) as pool:
            out = list(pool.map(one, idx))
        return np.stack([y for y, _ in out]), np.stack([m for _, m in out]) if self.has_mask else None

    def seq_ix(self, i):
        """The competition's seq_ix of sequence i (from the row group statistics, without reading it)."""
        k = self.meta.schema.to_arrow_schema().get_field_index('seq_ix')
        stats = self.meta.row_group(int(i)).column(k).statistics
        if stats is not None and stats.has_min_max:
            return int(stats.min)
        return int(self._file().read_row_group(int(i), columns=['seq_ix'])['seq_ix'][0].as_py())


class Loading:
    """Sequences being decoded in the background (see Split.load)."""

    def __init__(self, split, idx, pool):
        n = len(idx)
        self.X = np.empty((n, SEQ_LEN, N_FEAT), split.dtype)
        self.Y = np.empty((n, SEQ_LEN, 2), np.float32)
        self.M = np.empty((n, SEQ_LEN), bool) if split.has_mask else None
        self.jobs = [pool.submit(self._read, split, i, k) for k, i in enumerate(idx)]

    def _read(self, split, i, k):
        _, self.Y[k], m = split.read(i, self.X[k])
        if m is not None:
            self.M[k] = m

    def result(self):
        for job in self.jobs:
            job.result()
        return self.X, self.Y, self.M
