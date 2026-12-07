"""Train a model. Everything is configured in configs/ (Hydra); see src/README.md.

    python train.py experiment=gru128_hawkes name=my_run [seed=1 data.n_train=512 ...]
"""
from __future__ import annotations

import hydra
import lightning as L
from hydra.utils import instantiate
from omegaconf import OmegaConf

import training.resolvers  # noqa: F401  (registers ${root:}, ${group_steps:...}, ${amp:})


@hydra.main(config_path='../configs', config_name='train', version_base='1.3')
def main(cfg):
    L.seed_everything(cfg.seed)
    callbacks = [instantiate(c) for c in cfg.callbacks.values() if c is not None]
    trainer = instantiate(cfg.trainer, callbacks=callbacks)
    for logger in trainer.loggers:
        logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
    trainer.fit(instantiate(cfg.module), datamodule=instantiate(cfg.data), ckpt_path=cfg.get('resume'))


if __name__ == '__main__':
    main()
