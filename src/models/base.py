"""The contract between a model and the rest of the pipeline.

Any `StatefulModel` can be trained by train.py (through training.module.LitModel), scored by evaluate.py and
shipped by submit/export.py. A model is chosen with a Hydra config (configs/model/*.yaml: a `_target_` class plus
its keyword arguments). That config is stored in every checkpoint, so `load_model` can rebuild the model anywhere.
"""
from __future__ import annotations

import torch
from hydra.utils import instantiate
from torch import nn


class StatefulModel(nn.Module):
    """A causal (t0, t1) regressor that carries state from row to row.

    Subclasses implement:

    forward(x, state=None) -> (pred, state, hidden)
        x: (B, T, N_FEAT) consecutive rows of B sequences, all at the same step. state: what the model carries
        from the rows before (None at the first row of a sequence); tensors in nested tuples/lists, with None
        allowed (see `detach_state`). pred: (B, T, 2). hidden: (B, T, out_dim), the representation the
        prediction head reads; training-only heads (LitModel's auxiliary head) read it too.

    step(fast_only=False) -> nn.Module
        The single-row graph submit/export.py traces to ONNX: (features (1, 1, N_FEAT), *states) -> (prediction (1, 2),
        *new states), with an attribute `state_specs`, a list of (name, shape). solution.py starts the states
        whose name begins with 'prev' at the sequence's first row and all others at zero.

    and may override `out_dim`, `fast_path_blocks` and `calibrate`.
    """

    out_dim = 0  # width of `hidden`
    # None, or two feature column blocks [start, end): on rows where the raw values of either block are unchanged
    # from the previous row, step(fast_only=True) must give the same result as step(). submit/export.py also ships
    # that cheaper graph, and solution.py runs it on those rows.
    fast_path_blocks = None

    def calibrate(self, sample):
        """Set data-dependent buffers before training. `sample()` returns training sequences (n, SEQ_LEN, N_FEAT)."""

    def step(self, fast_only=False):
        raise NotImplementedError


def detach_state(state):
    """Cut the gradient history of a model state (truncated BPTT) without changing its structure."""
    if isinstance(state, (tuple, list)):
        return type(state)(detach_state(s) for s in state)
    return None if state is None else state.detach()


class MeanEnsemble(StatefulModel):
    """Mean prediction of several models; the state is the tuple of the members' states."""

    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)
        blocks = [m.fast_path_blocks for m in models if m.fast_path_blocks is not None]
        if any(b != blocks[0] for b in blocks):
            raise ValueError('ensemble members disagree on their fast-path blocks')
        self.fast_path_blocks = blocks[0] if blocks else None

    def forward(self, x, state=None):
        state = state or (None,) * len(self.models)
        outs = [m(x, s) for m, s in zip(self.models, state)]
        return torch.stack([o[0] for o in outs]).mean(0), tuple(o[1] for o in outs), None

    def step(self, fast_only=False):
        return EnsembleStep([m.step(fast_only) for m in self.models])


class EnsembleStep(nn.Module):
    """Single-row graph of a MeanEnsemble: member i's states get the suffix _m{i}."""

    def __init__(self, steps):
        super().__init__()
        self.steps = nn.ModuleList(steps)
        self.state_specs = [(f'{name}_m{i}', shape) for i, s in enumerate(steps) for name, shape in s.state_specs]

    def forward(self, x, *states):
        preds, outs, k = [], [], 0
        for s in self.steps:
            n = len(s.state_specs)
            pred, *new = s(x, *states[k:k + n])
            preds.append(pred)
            outs.extend(new)
            k += n
        return (torch.stack(preds).mean(0), *outs)


def read_checkpoint(path, raw=False):
    """(model config, model weights) of a checkpoint.

    Reads the Lightning checkpoints of train.py, whose weights are the EMA weights when the run used EMA (`raw`
    takes the trained weights instead), the averages written by training/average.py ({'model', 'state'}), and
    checkpoints of the GRU from before the Lightning pipeline ({'cfg', 'state'[, 'ema_state']}).
    """
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if 'hyper_parameters' in ckpt:
        state = ckpt.get('current_model_state', ckpt['state_dict']) if raw else ckpt['state_dict']
        # The LitModel's own weights minus the training-only heads.
        return ckpt['hyper_parameters']['model'], {k[len('model.'):]: v for k, v in state.items()
                                                    if k.startswith('model.')}
    if 'model' in ckpt:
        return ckpt['model'], ckpt['state']
    from models.gru import legacy_config
    state = ckpt['state'] if raw or ckpt.get('ema_state') is None else ckpt['ema_state']
    return legacy_config(ckpt['cfg']), {k: v for k, v in state.items() if not k.startswith('aux_head.')}


def read_aux_head(path, raw=False):
    """The training-only auxiliary head's weights stored in a checkpoint ({'weight', 'bias'}), or None."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if 'hyper_parameters' in ckpt:
        state = ckpt.get('current_model_state', ckpt['state_dict']) if raw else ckpt['state_dict']
    elif 'model' in ckpt:
        state = ckpt.get('aux_head', {})
    else:
        state = ckpt['state'] if raw or ckpt.get('ema_state') is None else ckpt['ema_state']
    head = {k.split('.', 1)[1]: v for k, v in state.items() if k.startswith('aux_head.')}
    return head or None


def load_model(path, raw=False):
    """Rebuild a model from a checkpoint (see read_checkpoint), in eval mode."""
    cfg, state = read_checkpoint(path, raw)
    model = instantiate(cfg, _convert_='all')
    model.load_state_dict(state)
    return model.eval()
