"""LitModel with the hazard losses: time to the next target change and the jump at that change.

Two extra losses on the model's hidden features (labels from data/hazard.py, which uses the future, so training only):

- hazard (weight `hz_weight`): discrete-time survival negative log-likelihood of the rows until the next change of
  each target, over the bins [1], (1, 10], (10, 100], (100, 1000], > 1000, right-censored at the sequence end
  (`hazard_nll`); mean over rows and targets. The hazard head is a training-only Linear on this module (preset
  gru128_hazard) or, when the model has its own (models.hazard_gru.HazardGRUNet, preset gru128_hazard_head), the
  model's head.
- jump (weight `dy_weight`, default `hz_weight`): |clipped y|-weighted MSE of a training-only Linear head on
  dy = y(after the next change) - y, scaled by its weighted RMS (data/hazard.py), masked where censored. Its sign
  and size are both in the regression target.

Training-only heads are attributes of this module, not of the model, so read_checkpoint drops them and
submit/export.py never sees them (like LitModel.aux_head). Everything else is LitModel.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch import nn

from core.constants import CLIP
from data.hazard import N_HZ
from models import detach_state
from training.losses import aux_loss
from training.module import LitModel


def hazard_nll(logits, s, e):
    """Mean censored survival NLL. logits (..., N_HZ) hazard logits per bin; s (...) int: bins survived (0..N_HZ);
    e (...) 0/1: the change is observed in bin s (only when s < N_HZ).

    With hazards h_j = sigmoid(logit_j), the log-likelihood is sum_{j < s} log(1 - h_j) + e * log(h_s).
    """
    log_h, log_1mh = F.logsigmoid(logits), F.logsigmoid(-logits)
    cum = torch.cat([torch.zeros_like(log_1mh[..., :1]), log_1mh.cumsum(-1)], -1)  # (..., N_HZ + 1)
    s = s.long()[..., None]
    ll = cum.gather(-1, s)[..., 0] + e.to(logits.dtype) * log_h.gather(-1, s.clamp_max(N_HZ - 1))[..., 0]
    return -ll.mean()


def dy_loss(pred, dy, y):
    """|clipped y|-weighted MSE of pred on the scaled jump dy (NaN = censored, masked)."""
    w = y.clamp(-CLIP, CLIP).abs() * ~torch.isnan(dy)
    return (w * (pred - torch.nan_to_num(dy)) ** 2).sum() / (w.sum() + 1e-8)


class HazardLitModel(LitModel):
    """LitModel + hazard and jump losses (see the module docstring). Needs data.hazard.HazardData batches."""

    def __init__(self, model, lr=2e-3, weight_decay=1e-4, warmup=300, aux_weight=0.0, loss='mse', mix_weight=0.1,
                 quiet_weight=0.0, hz_weight=0.0, dy_weight=None, init=None):
        if isinstance(model, DictConfig):  # plain containers in the saved hyperparameters (see LitModel)
            model = OmegaConf.to_container(model, resolve=True)
        super().__init__(model, lr, weight_decay, warmup, aux_weight, loss, mix_weight, quiet_weight, init)
        self.dy_w = hz_weight if dy_weight is None else dy_weight
        in_model = hasattr(self.model, 'hazard_logits')
        self.hz_head = nn.Linear(self.model.out_dim, 2 * N_HZ) if hz_weight and not in_model else None
        self.dy_head = nn.Linear(self.model.out_dim, 2) if self.dy_w else None

    def hazard_logits(self, hidden):
        if self.hz_head is None:
            return self.model.hazard_logits(hidden)
        return self.hz_head(hidden).unflatten(-1, (2, N_HZ))

    def training_step(self, batch, batch_idx):
        if batch['first']:
            self.state = None
        x = batch['x'].float()
        pred, state, hidden = self.model(x, self.state)
        self.state = detach_state(state)
        main = self.target_loss(pred.float(), batch['y'], x)
        loss, logs = main, {'train/main': main}
        if self.aux_head is not None:
            loss = loss + self.hparams.aux_weight * aux_loss(self.aux_head(hidden).float(), batch['aux'])
        if self.hparams.hz_weight:
            hz = hazard_nll(self.hazard_logits(hidden).float(), batch['hz_s'], batch['hz_e'])
            loss, logs['train/hazard'] = loss + self.hparams.hz_weight * hz, hz
        if self.dy_head is not None:
            dy = dy_loss(self.dy_head(hidden).float(), batch['dy'], batch['y'])
            loss, logs['train/dy'] = loss + self.dy_w * dy, dy
        self.log_dict({'train/loss': loss, **logs, 'group': float(batch['group']),
                       'train/epoch': float(batch['epoch']), 'lr': self.lr_schedulers().get_last_lr()[0]})
        return loss
