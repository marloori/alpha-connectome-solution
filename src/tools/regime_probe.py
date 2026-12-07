"""Regime probe: where does the model score well or badly, across validation sequences?

The sequence ids are random (uniform in [0, 2^31) for both train and valid), so
there is no time order to hold out a "recent" slice. Instead this script asks
whether the score depends on the kind of sequence, which would make the test
score depend on the test set's mix of regimes:

1. per-sequence moment sums on the scoring mask, so any group of sequences can
   be scored exactly as the official metric would score it;
2. simple per-sequence descriptors (book activity, trade activity, target
   activity, quietness features a2/a3/a6);
3. WP by tercile of each descriptor, and each tercile's share of the metric weight;
4. a bootstrap over sequences: how much the full-validation WP moves when the
   set of sequences changes, i.e. how far a test set of the same size could land
   from validation by composition alone.

Usage (from src/): python -m tools.regime_probe ckpt [ckpt ...] --out ../runs/regime_probe
    --n_seq 8 scores only the first 8 validation sequences (a smoke test).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from core.constants import CLIP, SEQ_LEN, WARMUP
from data.parquet import Split
from models import load_model


def moments(y, p):
    """Weighted moment sums (W, Sy, Sp, Syy, Spp, Syp) per target, as WPAccumulator."""
    y = np.clip(y.astype(np.float64), -CLIP, CLIP)
    p = np.clip(p.astype(np.float64), -CLIP, CLIP)
    w = np.abs(y)
    return np.stack([w.sum(0), (w * y).sum(0), (w * p).sum(0),
                     (w * y * y).sum(0), (w * p * p).sum(0), (w * y * p).sum(0)])


def wp(s):
    """Mean over targets of the weighted Pearson from summed moments s [6, 2]."""
    W, Sy, Sp, Syy, Spp, Syp = s
    cov = Syp / W - Sy * Sp / W ** 2
    vy = Syy / W - (Sy / W) ** 2
    vp = Spp / W - (Sp / W) ** 2
    return float((cov / np.sqrt(vy * vp)).mean())


def descriptors(x, y, m):
    """x [T, 112] float32, y [T, 2], m [T] bool scoring mask."""
    moved = np.abs(np.diff(x, axis=0)) > 1e-3
    return {
        'i0 book events / row': float(moved[:, 0:44].any(1).mean()),
        'i0 trade events / row': float(moved[:, 44:52].any(1).mean()),
        'i1 book events / row': float(moved[:, 52:96].any(1).mean()),
        'target changes / row': float((np.abs(np.diff(y[:, 0])) > 0).mean()),
        'mean |target|': float(np.abs(np.clip(y, -CLIP, CLIP)).mean()),
        'a2 mean': float(x[:, 106].mean()),
        'a3 mean': float(x[:, 107].mean()),
        'a6 mean': float(x[:, 110].mean()),
        'scored rows': float(m.sum()),
    }


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpts', nargs='+', help='one or more checkpoints; predictions are averaged')
    ap.add_argument('--out', default='../runs/regime_probe')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--n_seq', type=int, default=0, help='first validation sequences to use (0 = all 1,873)')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # CPU beats MPS for these GRUs on Apple silicon; fp16 autocast on CUDA only.
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    nets = [load_model(c).to(device) for c in args.ckpts]
    valid = Split('valid')
    n = min(args.n_seq, valid.n) if args.n_seq else valid.n
    S = np.zeros((n, 6, 2))
    D = []
    need = np.arange(SEQ_LEN) >= WARMUP
    for i in range(0, n, args.batch):
        g = np.arange(i, min(i + args.batch, n))
        xs, y, mk = valid.read_many(g)  # fp32 features, as the scorer feeds them
        x = torch.from_numpy(xs).to(device)
        preds = []
        for net in nets:
            state, ps = None, []
            for s in range(0, SEQ_LEN, 2000):
                with torch.autocast(device, dtype=torch.float16, enabled=device == 'cuda'):
                    p, state, _ = net(x[:, s:s + 2000], state)
                ps.append(p.float())
            preds.append(torch.cat(ps, 1))
        p = torch.stack(preds).mean(0).cpu().numpy()
        mk = mk & need
        for j in range(len(g)):
            S[g[j]] = moments(y[j][mk[j]], p[j][mk[j]])
            D.append(descriptors(xs[j], y[j], mk[j]))
        if i % 320 == 0:
            print(f'  {i}/{n}  {(time.time() - t0) / 60:.1f} min', flush=True)

    total = wp(S.sum(0))
    res = {'models': args.ckpts, 'wp_mask': total, 'by_tercile': {}}
    print(f'wp_mask (all {n} sequences): {total:.5f}')
    W = S[:, 0].sum(1)
    for k in D[0]:
        v = np.array([d[k] for d in D])
        edges = np.quantile(v, [1 / 3, 2 / 3])
        b = np.digitize(v, edges)
        rows = []
        for t in range(3):
            sel = b == t
            rows.append({'range': [float(v[sel].min()), float(v[sel].max())], 'wp': wp(S[sel].sum(0)),
                         'weight_share': float(W[sel].sum() / W.sum())})
        res['by_tercile'][k] = rows
        print(f'{k:24s}' + ''.join(f'  T{t + 1} {r["wp"]:.4f} ({r["weight_share"]:.0%})'
                                   for t, r in enumerate(rows)))

    rng = np.random.default_rng(0)
    boot = np.array([wp(S[rng.integers(0, n, n)].sum(0)) for _ in range(args.n_boot)])
    res['bootstrap'] = {'n_seq': n, 'std': float(boot.std()),
                        'p05': float(np.quantile(boot, 0.05)), 'p95': float(np.quantile(boot, 0.95))}
    # Spread of a single sequence's score, among sequences with enough scored weight.
    ok = W > np.quantile(W, 0.25)
    per_seq = np.array([wp(S[i]) for i in np.where(ok)[0]])
    res['per_sequence_wp'] = {k: float(f(per_seq)) for k, f in
                              [('median', np.median), ('p10', lambda a: np.quantile(a, .1)),
                               ('p90', lambda a: np.quantile(a, .9))]}
    print('bootstrap over sequences:', res['bootstrap'])
    print('per-sequence WP (top 75% by weight):', res['per_sequence_wp'])
    np.save(out / 'moments.npy', S)
    (out / 'descriptors.json').write_text(json.dumps(D))
    res['minutes'] = (time.time() - t0) / 60
    (out / 'results.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
