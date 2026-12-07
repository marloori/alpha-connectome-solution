"""Shapes of the competition data and constants of the metric (docs/data_overview.md, METRIC.md).

Plain Python, so the torch-free scripts that run in the scorer env can import it.
"""
SEQ_LEN = 20_000  # rows per sequence
WARMUP = 99  # rows 0-98 need no prediction
N_FEAT = 112  # utils.FEATURE_COLUMNS, in that order
CLIP = 2.0  # the metric clips targets and predictions to [-CLIP, CLIP]
