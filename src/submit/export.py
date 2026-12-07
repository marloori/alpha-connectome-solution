"""Export trained checkpoint(s) to a stateful single-step ONNX submission.

    python -m submit.export ../runs/<name>/avg_ema_last4.pt [more checkpoints] --int8 [--fused] --out ../submission

The ONNX graph maps (features, *state) -> (prediction, *new_state). Each model defines its own single-row graph
and state (StatefulModel.step); all recurrent state, including the previous row needed for event features, is
passed through the graph, so solution.py only shuttles opaque tensors. Several checkpoints are exported as one
graph whose prediction is the mean. By default each member keeps its own subgraph, at the latency cost of every
member; `--fused` (GRUNets of one size, Hawkes allowed, no event clock) runs every operation once for all members
(models.gru.FusedGRUStep), so three 2x128 members cost about as much as two unfused ones.

Models with fast-path blocks (the two-clock GRU) also get `model_fast.onnx`, the same graph without the part that
only changes when both blocks change, whose state passes through. solution.py runs it on the other rows, where
the full graph would hold that state anyway, so that part costs time only on the rows that need it.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from core.constants import N_FEAT
from core.paths import ROOT
from models import MeanEnsemble, load_model
from models.gru import FusedGRUStep

FAST_GRAPH = 'model_fast.onnx'


def export(ckpts, out_dir, int8=False, fast_graph=True, fused=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = [load_model(c) for c in ckpts]
    model = models[0] if len(models) == 1 else MeanEnsemble(models)
    step = (FusedGRUStep(models) if fused else model.step()).eval()
    specs = step.state_specs
    graphs = {'model.onnx': step}
    if fast_graph and not fused and model.fast_path_blocks is not None:
        graphs[FAST_GRAPH] = model.step(fast_only=True).eval()
    (out_dir / FAST_GRAPH).unlink(missing_ok=True)  # never ship a stale fast graph
    # Fused graphs take the row as (1, F), the others as (1, 1, F); solution.py reads the shape from the graph.
    dummy = (torch.zeros(1, N_FEAT) if fused else torch.zeros(1, 1, N_FEAT), *(torch.zeros(s) for _, s in specs))
    for name, module in graphs.items():
        path = out_dir / name
        torch.onnx.export(module, dummy, str(path), dynamo=False, opset_version=17,
                          input_names=['features', *[n for n, _ in specs]],
                          output_names=['prediction', *[f'{n}_out' for n, _ in specs]])
        if int8:
            import onnx
            from onnxruntime.quantization import QuantType, quantize_dynamic
            exact = getattr(module, 'exact_weights', ())
            skip = [n.name for n in onnx.load(str(path)).graph.node if n.op_type == 'MatMul' and n.input[1] in exact]
            quantize_dynamic(str(path), str(path), weight_type=QuantType.QInt8, nodes_to_exclude=skip)
    meta = {'states': specs, 'checkpoints': [str(c) for c in ckpts], 'int8': int8}
    if fused:
        meta.update(fused=True, prev_f16=step.hawkes)  # prev_f16: solution.py rounds the first row to float16
    if FAST_GRAPH in graphs:
        meta['fast_graph'] = {'file': FAST_GRAPH, 'event_blocks': model.fast_path_blocks}
    (out_dir / 'model.json').write_text(json.dumps(meta, indent=1))
    shutil.copy(ROOT / 'submission_template' / 'solution.py', out_dir / 'solution.py')
    return out_dir


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoints', nargs='+')
    ap.add_argument('--out', default=str(ROOT / 'submission'))
    ap.add_argument('--int8', action='store_true')
    ap.add_argument('--fused', action='store_true',
                    help='one fused graph for an ensemble of GRUNets (models.gru.FusedGRUStep); faster per row')
    ap.add_argument('--single_graph', action='store_true',
                    help='models with a fast path: run the full graph on every row instead of adding model_fast.onnx')
    args = ap.parse_args()
    print(export(args.checkpoints, args.out, args.int8, not args.single_graph, args.fused))
