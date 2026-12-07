"""LightningModule for stateful truncated-BPTT training and evaluation of any models.StatefulModel."""
from __future__ import annotations

import math

import lightning as L
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch import nn

from core.constants import WARMUP
from core.metric import WPAccumulator
from data.auxiliary import AUX_DIM
from models import detach_state
from models.base import read_aux_head, read_checkpoint
from training.losses import aux_loss, quiet_weights, weighted_corr_loss, weighted_mse_loss


class LitModel(L.LightningModule):
    """Fits a StatefulModel on (t0, t1), one data.datamodule.GroupStream chunk per step.

    The model's state is carried across the chunks of a group, detached at every chunk (truncated BPTT) and
    reset when a group starts, so the model sees each sequence as it will at inference. Validation streams the
    validation subset the same way and logs the global Weighted Pearson on the scored rows (val/wp_mask), on
    all required rows (val/wp_all) and their mean (val/score, used to pick the best checkpoint).

    model: a model config (`_target_` + arguments, stored in the checkpoints so load_model can rebuild it) or,
    for evaluation only, a model instance. aux_weight: weight of a training-only head that predicts upcoming
    order-book changes from the model's hidden features (data/auxiliary.py); it is not part of the model, so
    submit/export.py never sees it. Learning rate: linear warm-up over `warmup` steps, then cosine decay to zero.
    init: start from the weights of this checkpoint (and its auxiliary head, when it has one and aux_weight is
    set): fine-tuning, e.g. the per-type specialists (configs/experiment/specialist.yaml).

    loss: 'mse' (|y|-weighted MSE on clipped targets), 'corr' (negative batch Weighted Pearson) or 'mix'
    (corr + mix_weight * mse). quiet_weight (mse only): chunks of sequences in the quiet regime, where the model
    scores worst (training.losses.quiet_weights), get loss weight 1 + quiet_weight.
    """

    def __init__(self, model, lr=2e-3, weight_decay=1e-4, warmup=300, aux_weight=0.0, loss='mse', mix_weight=0.1,
                 quiet_weight=0.0, init=None):
        super().__init__()
        if loss not in ('mse', 'corr', 'mix'):
            raise ValueError(f'unknown loss {loss!r}')
        if quiet_weight and loss != 'mse':
            raise ValueError('quiet_weight only applies to the mse loss')
        if isinstance(model, nn.Module):
            self.save_hyperparameters(ignore=['model'])
        else:
            if isinstance(model, DictConfig):
                model = OmegaConf.to_container(model, resolve=True)
            self.save_hyperparameters()
            model = instantiate(model, _convert_='all')
        self.model = model
        self.aux_head = nn.Linear(model.out_dim, AUX_DIM) if aux_weight else None
        if init:
            self.load_init(init)
        self.state = self.val_state = None

    def load_init(self, path):
        """Weights (and auxiliary head) from a checkpoint of the same model configuration."""
        _, state = read_checkpoint(path)
        self.model.load_state_dict(state)
        if self.aux_head is not None:
            head = read_aux_head(path)
            if head is not None:
                self.aux_head.load_state_dict(head)

    def setup(self, stage):
        if stage == 'fit':
            self.model.calibrate(self.trainer.datamodule.sample)

    def training_step(self, batch, batch_idx):
        if batch['first']:
            self.state = None
        x = batch['x'].float()
        pred, state, hidden = self.model(x, self.state)
        self.state = detach_state(state)
        loss = self.target_loss(pred.float(), batch['y'], x)
        if self.aux_head is not None:
            loss = loss + self.hparams.aux_weight * aux_loss(self.aux_head(hidden).float(), batch['aux'])
        self.log_dict({'train/loss': loss, 'group': float(batch['group']), 'train/epoch': float(batch['epoch']),
                       'lr': self.lr_schedulers().get_last_lr()[0]})
        return loss

    def target_loss(self, pred, y, x):
        hp = self.hparams
        if hp.loss == 'mse':
            return weighted_mse_loss(pred, y, quiet_weights(x, hp.quiet_weight) if hp.quiet_weight else None)
        if hp.loss == 'corr':
            return weighted_corr_loss(pred, y)
        return weighted_corr_loss(pred, y) + hp.mix_weight * weighted_mse_loss(pred, y)

    def on_validation_epoch_start(self):
        self.acc_mask, self.acc_all = WPAccumulator(), WPAccumulator()

    def validation_step(self, batch, batch_idx):
        if batch['first']:
            self.val_state = None
        pred, self.val_state, _ = self.model(batch['x'].float(), self.val_state)
        p, y = pred.float().cpu().numpy(), batch['y'].cpu().numpy()
        need = np.arange(batch['start'], batch['start'] + y.shape[1]) >= WARMUP
        self.acc_all.add(y[:, need].reshape(-1, 2), p[:, need].reshape(-1, 2))
        if 'mask' in batch:
            m = batch['mask'].cpu().numpy() & need
            self.acc_mask.add(y[m], p[m])

    def on_validation_epoch_end(self):
        wp_mask, r_mask = self.acc_mask.result()
        wp_all, r_all = self.acc_all.result()
        self.log_dict({'val/wp_mask': wp_mask, 'val/wp_all': wp_all, 'val/score': 0.5 * (wp_mask + wp_all),
                       'val/wp_mask_t0': r_mask[0], 'val/wp_mask_t1': r_mask[1],
                       'val/wp_all_t0': r_all[0], 'val/wp_all_t1': r_all[1]})

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        # Lightning's estimate assumes every epoch is a full pass, which overcounts a fractional last epoch.
        total = getattr(self.trainer.datamodule, 'total_steps', None) or self.trainer.estimated_stepping_batches
        warm = max(1, min(self.hparams.warmup, total // 20))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, total) / total)))
        return {'optimizer': opt, 'lr_scheduler': {'scheduler': sched, 'interval': 'step'}}
