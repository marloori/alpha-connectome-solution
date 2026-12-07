"""Load the organizers' baseline ONNX GRU into GRUNet and save it as a checkpoint, to score it like our models.

    python -m tools.baseline                                   # -> ../runs/baseline/baseline.pt
    python evaluate.py 'checkpoints=[../runs/baseline/baseline.pt]'
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

from core.paths import ROOT
from models.gru import GRUNet

CONFIG = {'_target_': 'models.gru.GRUNet', 'hidden': 128, 'layers': 2}


def load_baseline():
    graph = onnx.load(str(ROOT / 'baseline' / 'baseline.onnx')).graph
    init = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    grus = [n for n in graph.node if n.op_type == 'GRU']
    head_w = next(init[n.input[1]] for n in graph.node if n.op_type == 'MatMul')
    head_b = init['reg_head.bias']
    model = GRUNet(hidden=128, layers=2)
    # ONNX gate order is (z, r, h); PyTorch is (r, z, n).
    reorder = lambda a: np.concatenate([a[128:256], a[:128], a[256:]])  # noqa: E731
    sd = {}
    for layer, node in enumerate(grus):
        W, R, B = (init[name][0] for name in node.input[1:4])
        sd[f'rnn.weight_ih_l{layer}'] = reorder(W)
        sd[f'rnn.weight_hh_l{layer}'] = reorder(R)
        sd[f'rnn.bias_ih_l{layer}'] = reorder(B[:384])
        sd[f'rnn.bias_hh_l{layer}'] = reorder(B[384:])
    sd['head.weight'] = head_w.T
    sd['head.bias'] = head_b
    model.load_state_dict({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in sd.items()})
    return model


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'runs' / 'baseline' / 'baseline.pt'))
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': CONFIG, 'state': load_baseline().state_dict()}, args.out)
    print(args.out)
