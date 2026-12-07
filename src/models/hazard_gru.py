"""GRUNet whose output head also reads the predicted hazards of the next target change (preset gru128_hazard_head).

A hazard head on the top GRU output predicts, per target, the discrete-time hazards of the next target change over
the bins [1], (1, 10], (10, 100], (100, 1000] rows (data/hazard.py; the last bin, > 1000 rows, needs no hazard). It
is trained by the censored survival likelihood (training.hazard_module). The prediction head then reads the GRU
output and the 8 hazard probabilities, so how close the next change is enters the prediction through a small
learned nonlinearity. With `hazard_stop_grad`, the target loss does not reach the hazard head (its probabilities are
a fixed feature for the output head, shaped only by the survival loss); without it, the hazard head is also part of
the prediction path.

Only the head changes, so GRUNet.forward and its exported step (GRUStep calls `net.head`) work unchanged; the
detach is the identity in the traced graph. Extra cost per row: one (128 x 8) MatMul, a sigmoid, a concat and 8 more
inputs to the head.
"""
from __future__ import annotations

import torch
from torch import nn

from data.hazard import N_HZ
from models.gru import GRUNet

N_TARGETS = 2


class HazardHead(nn.Module):
    """pred = out([h, sigmoid(hazard(h))]); `hazard_logits(h)` (..., 2, N_HZ) for the survival loss."""

    def __init__(self, n_in, stop_grad=True):
        super().__init__()
        self.stop_grad = stop_grad
        self.hazard = nn.Linear(n_in, N_TARGETS * N_HZ)
        self.out = nn.Linear(n_in + N_TARGETS * N_HZ, N_TARGETS)

    def hazard_logits(self, h):
        return self.hazard(h).unflatten(-1, (N_TARGETS, N_HZ))

    def forward(self, h):
        p = torch.sigmoid(self.hazard(h))
        if self.stop_grad:
            p = p.detach()
        return self.out(torch.cat([h, p.to(h.dtype)], -1))


class HazardGRUNet(GRUNet):
    """GRUNet (same arguments) with a HazardHead as its prediction head."""

    def __init__(self, hazard_stop_grad=True, **gru):
        super().__init__(**gru)
        self.cfg['hazard_stop_grad'] = hazard_stop_grad
        self.head = HazardHead(self.out_dim, hazard_stop_grad)

    def hazard_logits(self, hidden):
        return self.head.hazard_logits(hidden)
