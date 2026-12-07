"""Export a routed submission: one fused ensemble per sequence type plus a general one.

    python -m submit.routed --out ../submissions/<name> --int8 --router_splits train valid \\
        --general a.pt b.pt c.pt --type0 ... --type1 ... --type2 ... --type3 ...
    python -m submit.routed --check ../submissions/<name> [--n_per_type 2]

Every sequence belongs to one of four types (data/types.py) that score very differently, and the type can be
recognised from the 99 warm-up rows, which need no prediction. submission_template/solution_routed.py stores those
rows, recognises the type with a softmax regression on their per-column mean, standard deviation and change rate
(trained here on the given splits), picks the fused graph of that type's members and replays the stored rows through
it. When the classifier is not confident, or the rows lie further from the type's centre than anything seen in
training, it uses the general graph (model.onnx) instead. All graphs must share one set of state tensors: the same
member sizes, and a Hawkes member in all of them or in none.

--check runs the archive's solution.py row by row on validation sequences of every type and compares it with the
PyTorch members of the route it should take (fp32 archives match to ~1e-5; int8 ones differ by ~0.1, as usual).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from core.constants import SEQ_LEN, WARMUP
from core.paths import ROOT
from data.parquet import Split
from data.types import STEPS, sequence_types
from models import MeanEnsemble, load_model
from submit.export import export as export_fused

MIN_CONFIDENCE = 0.9
MIN_ROWS = 50
# A sequence whose warm-up features lie further from its type's centre than this multiple of the 99.5th
# percentile seen in training is treated as unknown and gets the general graph.
DISTANCE_MARGIN = 2.0


def warmup_features(x):
    """x: (rows, 112) float32, the first rows of a sequence rounded to float16."""
    return np.concatenate([x.mean(0), x.std(0), (np.diff(x, axis=0) != 0).mean(0)]).astype(np.float32)


def warmup_rows(split, batch=64):
    """(n, WARMUP, 112) float32 warm-up rows of every sequence, rounded to float16."""
    out = np.zeros((split.n, WARMUP, 112), np.float32)
    for s in range(0, split.n, batch):
        idx = np.arange(s, min(s + batch, split.n))
        out[idx] = split.read_many(idx)[0][:, :WARMUP].astype(np.float16).astype(np.float32)
    return out


def train_router(split_names, seed=0):
    F, y = [], []
    for name in split_names:
        split = Split(name, 'float16')
        F.append(np.stack([warmup_features(x) for x in warmup_rows(split)]))
        y.append(sequence_types(split).astype(int))
    F, y = np.concatenate(F), np.concatenate(y)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    torch.manual_seed(seed)
    A, yt = torch.tensor((F - mu) / sd), torch.tensor(y)
    W = torch.zeros(A.shape[1], len(STEPS), requires_grad=True)
    b = torch.zeros(len(STEPS), requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.02)
    for _ in range(600):
        loss = torch.nn.functional.cross_entropy(A @ W + b, yt) + 1e-3 * (W ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    Z = ((F - mu) / sd).astype(np.float32)
    C = np.stack([Z[y == c].mean(0) for c in range(len(STEPS))])
    d = ((Z - C[y]) ** 2).mean(1)
    thr = np.array([DISTANCE_MARGIN * np.quantile(d[y == c], 0.995) for c in range(len(STEPS))], np.float32)
    return dict(W=W.detach().numpy(), b=b.detach().numpy(), mu=mu.astype(np.float32), sd=sd.astype(np.float32),
                C=C, thr=thr)


def route(router, x):
    """Type index, confidence and whether the specialist graph is used, for warm-up rows x (rows, 112), exactly as
    solution_routed.py computes them."""
    f = warmup_features(x.astype(np.float16).astype(np.float32)).astype(np.float64)
    u = (f - router['mu']) / router['sd']
    z = u @ router['W'].astype(np.float64) + router['b']
    p = np.exp(z - z.max())
    p /= p.sum()
    k = int(p.argmax())
    known = float(((u - router['C'][k]) ** 2).mean()) <= float(router['thr'][k])
    return k, float(p.max()), bool(p.max() >= MIN_CONFIDENCE and known)


def export(general, by_type, out_dir, int8, router_splits):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, specs, prev_f16, ckpts = [], None, None, {}
    for name, members in [('model.onnx', general)] + [(f'model_t{c}.onnx', m) for c, m in enumerate(by_type)]:
        with tempfile.TemporaryDirectory() as tmp:
            export_fused(members, tmp, int8, fused=True)
            meta = json.loads((Path(tmp) / 'model.json').read_text())
            assert specs in (None, meta['states']) and prev_f16 in (None, meta['prev_f16']), \
                'all graphs must share the same state tensors (same member sizes, Hawkes member in all or none)'
            specs, prev_f16 = meta['states'], meta['prev_f16']
            shutil.move(str(Path(tmp) / 'model.onnx'), out_dir / name)
        ckpts[name] = [str(m) for m in members]
        files.append(name)
    router = train_router(router_splits)
    np.savez(out_dir / 'router.npz', **router)
    (out_dir / 'model.json').write_text(json.dumps(
        {'states': specs, 'int8': int8, 'fused': True, 'prev_f16': prev_f16,
         'routes': [f'model_t{c}.onnx' for c in range(len(by_type))],
         'router': {'file': 'router.npz', 'rows': WARMUP, 'min_rows': MIN_ROWS, 'min_confidence': MIN_CONFIDENCE,
                    'trained_on': list(router_splits)},
         'files': files[1:] + ['router.npz'], 'checkpoints': ckpts}, indent=1))
    shutil.copy(ROOT / 'submission_template' / 'solution_routed.py', out_dir / 'solution.py')
    valid = Split('valid', 'float16')
    types = sequence_types(valid).astype(int)
    got = [route(router, x) for x in warmup_rows(valid)]
    k, sure = np.array([g[0] for g in got]), np.array([g[2] for g in got])
    print(f'router on validation{" (in sample)" if "valid" in router_splits else ""}: {np.mean(k == types):.4f} '
          f'correct; specialist used on {sure.mean():.4f} of sequences, {int(((k != types) & sure).sum())} of them '
          f'with the wrong type')
    return out_dir


@torch.no_grad()
def check(sub, n_per_type):
    sys.path.insert(0, str(ROOT))
    from utils import DataPoint
    sub = Path(sub)
    meta = json.loads((sub / 'model.json').read_text())
    router = dict(np.load(sub / meta['router']['file']))
    spec = importlib.util.spec_from_file_location('solution', sub / 'solution.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    solution = mod.PredictionModel()
    valid = Split('valid', 'float32')
    types = sequence_types(valid).astype(int)
    cache = {}
    worst = 0.0
    for c in range(len(STEPS)):
        for i in np.flatnonzero(types == c)[:n_per_type]:
            x = valid.read_many([i])[0][0]
            k, conf, use = route(router, x[:WARMUP])
            name = meta['routes'][k] if use else 'model.onnx'
            if name not in cache:
                models = [load_model(p) for p in meta['checkpoints'][name]]
                cache[name] = models[0] if len(models) == 1 else MeanEnsemble(models)
            want = cache[name](torch.from_numpy(x)[None])[0][0].numpy()
            got = np.zeros((SEQ_LEN, 2), np.float32)
            for s in range(SEQ_LEN):
                p = solution.predict(DataPoint(int(i), s, s >= WARMUP, x[s]))
                assert (p is None) == (s < WARMUP)
                if p is not None:
                    got[s] = p
            diff = np.abs(got[WARMUP:] - want[WARMUP:]).max()
            worst = max(worst, diff)
            print(f'sequence {i}: type {c}, routed to {name} (confidence {conf:.3f}), max |onnx - torch| = {diff:.2e}')
    print(f'largest difference: {worst:.2e}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', help='check this exported routed submission instead of exporting one')
    ap.add_argument('--n_per_type', type=int, default=2)
    ap.add_argument('--out')
    ap.add_argument('--general', nargs='+')
    for c in range(len(STEPS)):
        ap.add_argument(f'--type{c}', nargs='+')
    ap.add_argument('--router_splits', nargs='+', default=['train'])
    ap.add_argument('--int8', action='store_true')
    args = ap.parse_args()
    if args.check:
        check(args.check, args.n_per_type)
    else:
        by_type = [getattr(args, f'type{c}') for c in range(len(STEPS))]
        if not args.out or not args.general or any(m is None for m in by_type):
            ap.error('export needs --out, --general and --type0 .. --type3')
        print(export(args.general, by_type, args.out, args.int8, args.router_splits))
