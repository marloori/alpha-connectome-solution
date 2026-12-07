"""Check an exported submission: ONNX-vs-PyTorch parity and per-step latency.

    python -m submit.check [--dir ../submission]

Run pinned to one core (e.g. `taskset -c 2` on Linux) to mimic the 1 vCPU scorer.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from core.paths import ROOT
from data.parquet import Split
from models import MeanEnsemble, load_model

sys.path.insert(0, str(ROOT))
from utils import DataPoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=str(ROOT / 'submission'))
    ap.add_argument('--n_seq', type=int, default=2)
    args = ap.parse_args()
    sub = Path(args.dir)
    spec = importlib.util.spec_from_file_location('solution', sub / 'solution.py')
    solution = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solution)
    model = solution.PredictionModel()

    torch.set_num_threads(1)
    models = [load_model(c) for c in json.loads((sub / 'model.json').read_text())['checkpoints']]
    net = models[0] if len(models) == 1 else MeanEnsemble(models)
    valid = Split('valid')
    worst, elapsed, steps = 0.0, 0.0, 0
    for seq in range(args.n_seq):
        x = valid.read(seq)[0]  # float32, exactly what the scorer feeds
        with torch.no_grad():
            ref = net(torch.from_numpy(x)[None])[0][0].numpy()
        out = np.zeros_like(ref)
        t0 = time.perf_counter()
        for s in range(len(x)):
            value = model.predict(DataPoint(1000 + seq, s, s >= 99, x[s]))
            if s >= 99:
                out[s] = value
            elif value is not None:
                raise ValueError('warm-up rows must return None')
        elapsed += time.perf_counter() - t0
        steps += len(x)
        worst = max(worst, float(np.abs(out[99:] - ref[99:]).max()))
    us = elapsed / steps * 1e6
    size = sum(f.stat().st_size for f in sub.iterdir() if f.is_file()) / 2**20
    print(f'max |onnx - torch| = {worst:.2e}; {us:.1f} us/step -> {us * 39.4e6 / 1e6 / 60:.1f} min on test; '
          f'{size:.2f} MB')


if __name__ == '__main__':
    main()
