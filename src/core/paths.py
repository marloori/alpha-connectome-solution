"""Data locations, overridable with environment variables (no heavy imports, so torch-free scripts can use it).

ALPHA_DATASETS: directory with the competition's train.parquet / valid.parquet (default <repo>/datasets).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASETS = Path(os.environ.get('ALPHA_DATASETS') or ROOT / 'datasets').expanduser()
