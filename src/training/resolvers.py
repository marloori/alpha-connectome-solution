"""OmegaConf resolvers used in configs/; train.py and evaluate.py import this before Hydra composes the config."""
from __future__ import annotations

import math

import torch
from omegaconf import OmegaConf

from core.constants import SEQ_LEN
from core.paths import ROOT

# ${root:}: the repo root, with forward slashes so it also works inside URIs on Windows.
OmegaConf.register_new_resolver('root', lambda: ROOT.as_posix())
# ${group_steps:G,chunk}: training steps in G groups of sequences (one step per chunk).
OmegaConf.register_new_resolver('group_steps', lambda groups, chunk: groups * -(-SEQ_LEN // chunk))
# ${ceil:x}: Lightning epochs for a fractional number of passes (the last one is partial).
OmegaConf.register_new_resolver('ceil', lambda x: math.ceil(x))
# ${amp:}: fp16 mixed precision on CUDA; full precision elsewhere (CPU, Apple MPS).
OmegaConf.register_new_resolver('amp', lambda: '16-mixed' if torch.cuda.is_available() else '32-true')
