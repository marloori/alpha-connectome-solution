"""Score one checkpoint, or the mean ensemble of several, on validation (configs/evaluate.yaml).

    python evaluate.py 'checkpoints=[../runs/gru128_hawkes/avg_ema_last4.pt]' [n_seq=300 raw=true]

Full validation in fp32 reproduces the official step-by-step scorer to ~1e-6.
"""
from __future__ import annotations

import hydra
import lightning as L
import torch
from hydra.utils import instantiate

import training.resolvers  # noqa: F401
from models import MeanEnsemble, load_model
from training.module import LitModel


@hydra.main(config_path='../configs', config_name='evaluate', version_base='1.3')
def main(cfg):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models = [load_model(path, cfg.raw) for path in cfg.checkpoints]
    module = LitModel(models[0] if len(models) == 1 else MeanEnsemble(models))
    trainer = L.Trainer(accelerator=cfg.accelerator, devices=1, precision=cfg.precision, logger=False)
    trainer.validate(module, datamodule=instantiate(cfg.data))


if __name__ == '__main__':
    main()
