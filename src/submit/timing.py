"""Time a solution.py without importing torch.

Reports the minimum over several repeats: on a laptop, background load and
frequency scaling inflate single measurements by up to 2x.

    python -m submit.timing ../submission [n_rows]   (scorer env is enough)
"""
import importlib.util
import sys
import time
from pathlib import Path

from core.paths import ROOT
from data.parquet import Split

sys.path.insert(0, str(ROOT))
from utils import DataPoint  # noqa: E402

path = Path(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
spec = importlib.util.spec_from_file_location('solution', path / 'solution.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
model = mod.PredictionModel()
X = Split('valid').read(0)[0][:n]
best = float('inf')
for repeat in range(5):
    t0 = time.perf_counter()
    for s in range(n):
        model.predict(DataPoint(repeat, s, s >= 99, X[s]))
    best = min(best, time.perf_counter() - t0)
us = best / n * 1e6
print(f'{path.name}: {us:.1f} us/step -> {us * 39.4:.1f} s = {us * 39.4 / 60:.1f} min on test')
