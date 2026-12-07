"""Official step-by-step scoring of a submission directory, parallel over sequences.

Each worker imports the submission's solution.py, feeds it rows exactly like
utils.ScorerStepByStep (exact float32 parquet inputs, one DataPoint per row),
and returns predictions; the parent merges them with utils.GlobalAccumulator.

    python -m submit.score [--dir ../submission] [--n_seq N]   (scorer env is enough)
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pyarrow.parquet as pq

from core.paths import DATASETS, ROOT  # noqa: E402

sys.path.insert(0, str(ROOT))
from utils import (FEATURE_COLUMNS, SEQUENCE_LENGTH, TARGET_COLUMNS, DataPoint,  # noqa: E402
                   GlobalAccumulator, validate_sequence)

_ctx = {}


def _init(sub_dir, dataset):
    spec = importlib.util.spec_from_file_location('solution', Path(sub_dir) / 'solution.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _ctx['model'] = module.PredictionModel()
    _ctx['pf'] = pq.ParquetFile(dataset)


def _run(group):
    table = _ctx['pf'].read_row_group(group, use_threads=False)
    seq, need = validate_sequence(table)
    features = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    targets = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
    predictions = np.full((SEQUENCE_LENGTH, 2), np.nan, dtype=np.float32)
    model = _ctx['model']
    for step in range(SEQUENCE_LENGTH):
        value = model.predict(DataPoint(seq, step, bool(need[step]), features[step]))
        if need[step]:
            predictions[step] = np.asarray(value, dtype=np.float32)
        elif value is not None:
            raise ValueError('warm-up rows must return None')
    mask = table['is_scored'].to_numpy(zero_copy_only=False).astype(bool) & need
    return group, targets, predictions, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=str(ROOT / 'submission'))
    ap.add_argument('--dataset', default=str(DATASETS / 'valid.parquet'))
    ap.add_argument('--n_seq', type=int, default=0, help='first N sequences only (0 = all)')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    n = pq.ParquetFile(args.dataset).metadata.num_row_groups
    groups = range(args.n_seq or n)
    results = {}
    with Pool(args.workers, _init, (args.dir, args.dataset)) as pool:
        for group, *rest in pool.imap_unordered(_run, groups):
            results[group] = rest
    acc, acc_all = GlobalAccumulator(), GlobalAccumulator()
    for group in groups:
        targets, predictions, mask = results[group]
        acc.add(targets, predictions, mask)
        need = np.arange(SEQUENCE_LENGTH) >= 99
        acc_all.add(targets, np.where(need[:, None], predictions, 0), need)
    res = acc.result()
    print({'wp_mask': res['weighted_pearson'], 't0': res['t0'], 't1': res['t1'],
           'wp_all': acc_all.result()['weighted_pearson'], 'sequences': len(groups)})


if __name__ == '__main__':
    main()
