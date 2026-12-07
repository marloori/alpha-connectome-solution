"""Analytical order-book forecasts: alone, and blended with the GRU ensemble.

Queue-imbalance models from the market-microstructure literature, fitted on
300 training sequences and scored on full validation (out of sample):

- M1 linear imbalance: |y|-weighted least squares on the 22 i0 volume columns.
  The columns are transformed and mixed (no single bid/ask pair reaches WP
  0.1), so the imbalance direction is fitted instead of read off one level.
- M2 gambler's-ruin shape: for two equal-rate queues, P(next move up) =
  q_bid / (q_bid + q_ask), so 2P - 1 = tanh((log q_bid - log q_ask) / 2);
  with log-scaled volumes this is tanh(c * M1), c chosen on train.
- M3 micro-price table (Stoikov): |y|-weighted mean target per (imbalance
  bucket, time-since-mid-move bucket from a6), the conditional mean that the
  micro-price Markov chain estimates.
- M4 filtered imbalance: M1 plus exponential averages of the volumes over
  10 and 100 rows (a state-space-style smoother).

Blend: GRU ensemble (train-only aux + mix + quiet) + w * model, w per target
fitted on one half of the validation sequences and scored on the other.
Writes runs/analytical_probe.json.

Usage (from src/): python -m tools.analytical_probe [--members ckpt ...] [--out ../runs/analytical_probe.json]
    --n_train 4 --n_seq 8 fits on 4 training sequences and scores the first 8 validation ones (a smoke test).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import lfilter

from core.constants import CLIP, SEQ_LEN, WARMUP
from core.paths import ROOT
from data.parquet import Split
from models import load_model

VOL, A6 = slice(22, 44), 110
# The GRU ensemble members, all trained on train only.
MEMBERS = [str(ROOT / 'runs' / n / 'avg_ema_last4.pt') for n in ('gru128_aux1.0', 'gru128_mix1.0', 'gru128_quiet1.0')]


def ema(z, tau):
    """Causal exponential average along axis 0 (rows), starting at the first row."""
    a = 1.0 / tau
    out = lfilter([a], [1, -(1 - a)], z, axis=0, zi=(1 - a) * z[:1])[0]
    return out


def feats(x):
    """x [T, 112] float32 -> base volume columns [T, 22], a6 [T]."""
    return x[:, VOL], x[:, A6]


def wls(Z, y):
    """|y|-weighted least squares of y on [Z, 1]."""
    w = np.abs(y)
    Z1 = np.c_[Z, np.ones(len(Z))]
    return np.linalg.lstsq(Z1 * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]


def wp(p, y):
    """Weighted Pearson of one target (y already clipped)."""
    w = np.abs(y)
    W = w.sum()
    my = (w * y).sum() / W
    mp = (w * p).sum() / W
    cov = (w * (y - my) * (p - mp)).sum() / W
    return cov / np.sqrt(((w * (y - my) ** 2).sum() / W) * ((w * (p - mp) ** 2).sum() / W))


def fit(tr, idx, t0, batch=32):
    """Fit M1-M4 on every 8th row from step 99 of training sequences `idx`; returns predict_all(x)."""
    Vs, Ys, A6s, E10, E100 = [], [], [], [], []
    sl = slice(WARMUP, None, 8)
    for b in range(0, len(idx), batch):
        X, Yb, _ = tr.read_many(idx[b:b + batch])
        for x, y in zip(X, Yb):
            v, a6 = feats(x)
            # Copies, so the kept rows do not pin the whole decoded batch in memory.
            Vs.append(v[sl].copy())
            Ys.append(y[sl].copy())
            A6s.append(a6[sl].copy())
            E10.append(ema(v, 10)[sl].copy())
            E100.append(ema(v, 100)[sl].copy())
        del X, Yb
    V, Y, A6v = np.concatenate(Vs), np.clip(np.concatenate(Ys), -CLIP, CLIP), np.concatenate(A6s)
    E10, E100 = np.concatenate(E10), np.concatenate(E100)
    mu, sd = V.mean(0), V.std(0)
    Zn = (V - mu) / sd
    B1 = np.stack([wls(Zn, Y[:, k]) for k in range(2)], 1)  # M1: linear imbalance [23, 2]
    s1 = np.c_[Zn, np.ones(len(Zn))] @ B1
    scales = {}
    for k in range(2):  # M2: tanh(c * s1), c from a grid on train
        sdk = s1[:, k].std()
        scales[k] = max([(wp(np.tanh(c * s1[:, k] / sdk), Y[:, k]), c / sdk)
                         for c in [0.25, 0.5, 1, 1.5, 2, 3, 5]])[1]
    # M3: microprice-style table E[y | imbalance bucket (20), time-since-mid-move bucket (5)]
    qb = [np.quantile(s1[:, k], np.linspace(0, 1, 21)[1:-1]) for k in range(2)]
    qa = np.quantile(A6v, [0.2, 0.4, 0.6, 0.8])
    tab = np.zeros((2, 20, 5))
    for k in range(2):
        bi, ba = np.digitize(s1[:, k], qb[k]), np.digitize(A6v, qa)
        w = np.abs(Y[:, k])
        for i in range(20):
            for j in range(5):
                m = (bi == i) & (ba == j)
                tab[k, i, j] = (w[m] * Y[m, k]).sum() / max(w[m].sum(), 1e-9)  # |y|-weighted mean, as the loss
    # M4: filtered imbalance: linear on [now, ema10, ema100] volumes
    Z4 = np.c_[Zn, (E10 - mu) / sd, (E100 - mu) / sd]
    B4 = np.stack([wls(Z4, Y[:, k]) for k in range(2)], 1)
    print(f'fitted on {len(Y):,} train rows, {(time.time() - t0) / 60:.1f} min', flush=True)

    def predict_all(x):
        v, a6 = feats(x)
        zn = (v - mu) / sd
        m1 = np.c_[zn, np.ones(len(zn))] @ B1
        m2 = np.stack([np.tanh(scales[k] * m1[:, k]) for k in range(2)], 1)
        m3 = np.stack([tab[k][np.digitize(m1[:, k], qb[k]), np.digitize(a6, qa)] for k in range(2)], 1)
        z4 = np.c_[zn, (ema(v, 10) - mu) / sd, (ema(v, 100) - mu) / sd, np.ones(len(zn))]
        return {'M1 linear imbalance': m1, 'M2 tanh (gambler ruin shape)': m2, 'M3 microprice table': m3,
                'M4 filtered imbalance': z4 @ B4}

    return predict_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--members', nargs='+', default=MEMBERS, help='GRU ensemble checkpoints (predictions averaged)')
    ap.add_argument('--n_train', type=int, default=300, help='training sequences the analytical models are fitted on')
    ap.add_argument('--n_seq', type=int, default=0, help='first validation sequences to score (0 = all 1,873)')
    ap.add_argument('--out', default=str(ROOT / 'runs' / 'analytical_probe.json'))
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # CPU beats MPS for these GRUs on Apple silicon; fp16 autocast on CUDA only.
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    nets = [load_model(c).to(device) for c in args.members]  # loaded first, to fail before the fit

    # ---- fit on train ----
    tr = Split('train')
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(tr.n, args.n_train, replace=False))
    predict_all = fit(tr, idx, t0)
    del tr

    # ---- validation: GRU ensemble + analytical predictions on scored rows ----
    va = Split('valid')
    n = min(args.n_seq, va.n) if args.n_seq else va.n
    P = {'GRU ensemble': []}
    Yv, Sq = [], []
    need = np.arange(SEQ_LEN) >= WARMUP
    with torch.no_grad():
        for i0 in range(0, n, 32):
            g = np.arange(i0, min(i0 + 32, n))
            xs, yb, mb = va.read_many(g)  # fp32 features, as the scorer feeds them
            xb = torch.from_numpy(xs).to(device)
            preds = []
            for net in nets:
                st, ps = None, []
                for s in range(0, SEQ_LEN, 2000):
                    with torch.autocast(device, dtype=torch.float16, enabled=device == 'cuda'):
                        p, st, _ = net(xb[:, s:s + 2000], st)
                    ps.append(p.float())
                preds.append(torch.cat(ps, 1))
            pg = torch.stack(preds).mean(0).cpu().numpy()
            for j, sq in enumerate(g):
                mk = mb[j] & need
                P['GRU ensemble'].append(pg[j][mk])
                for k, v in predict_all(xs[j]).items():
                    P.setdefault(k, []).append(v[mk].astype(np.float32))
                Yv.append(yb[j][mk])
                Sq.append(np.full(mk.sum(), sq, np.int32))
            if i0 % 320 == 0:
                print(f'  valid {i0}/{n}  {(time.time() - t0) / 60:.1f} min', flush=True)
    P = {k: np.concatenate(v) for k, v in P.items()}
    Yv = np.clip(np.concatenate(Yv), -CLIP, CLIP)
    Sq = np.concatenate(Sq)

    def score(p, sel=slice(None)):
        return float(np.mean([wp(p[sel, k], Yv[sel, k]) for k in range(2)]))

    res = {name: {'alone': score(p)} for name, p in P.items()}
    g = P['GRU ensemble']
    half = Sq % 2 == 0
    for name, p in P.items():
        if name == 'GRU ensemble':
            continue
        # blend weight per target on one half of the sequences, scored on the other half (both ways)
        blend = np.zeros_like(g)
        for fit_rows, ev in [(half, ~half), (~half, half)]:
            for k in range(2):
                ws = np.linspace(-0.5, 0.5, 101) * g[fit_rows, k].std() / max(p[fit_rows, k].std(), 1e-9)
                best = max(ws, key=lambda w: wp(g[fit_rows, k] + w * p[fit_rows, k], Yv[fit_rows, k]))
                blend[ev, k] = g[ev, k] + best * p[ev, k]
        res[name]['blend with GRU'] = score(blend)
        res[name]['blend gain'] = score(blend) - score(g)
        res[name]['corr with GRU'] = float(np.mean([np.corrcoef(p[:, k], g[:, k])[0, 1] for k in range(2)]))
    print(json.dumps(res, indent=1))
    out.write_text(json.dumps(res, indent=1))
    print(f'{(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
