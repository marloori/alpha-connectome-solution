"""Experiment: is there predictable signal left that the GRU misses, and where is the signal?

Model: the weight-averaging GRU trained on train only (runs/gru128_e6_ema_snap/avg_ema_last4.pt, `--model`),
so every validation row is out of sample for it.

1. Residual probe. On sampled scored validation rows (steps >= 1,000), gradient-boosted trees
   (LightGBM, |y|-weighted, one model per target) are fitted on half of the validation sequences
   and scored on a disjoint 35%; 15% is used for early stopping. Feature sets:
     A  GRU prediction only (nonlinear recalibration; the reference for B)
     B  GRU prediction + ~490 hand-made features (raw row, deviations from 10/100/1000-row means,
        Hawkes event features, activity levels, position in the sequence)
     C  the hand-made features alone (what a classical pipeline gets without the GRU)
   B - A is the signal the GRU leaves on the table, as far as trees on these features can see.
2. Group ablation.
   - Permutation: each input group's columns are replaced by the same columns of another
     validation sequence (marginals and time structure kept, relation to the target broken),
     and the GRU is scored on all validation sequences. The drop is how much the GRU relies on it.
   - Drop-group probe: model C refitted without one group's features.
3. Lead-lag. A one-dimensional price proxy per instrument (first principal component of the
   one-row changes of its 22 price-like columns): cross-correlation of i1 and i0 moves at lags
   -20..20, and WP of past i0 / i1 moves over 10/100/1000 rows with the targets.

    python -m tools.signal_probe [--rows_per_seq 100] [--model ckpt]   # from src/
    python -m tools.signal_probe --n_seq 8 --out /tmp/probe            # smoke test: first 8 validation sequences
Results: runs/signal_probe/results.json. Steps 1 and 2b need lightgbm, which is not in the pixi environment.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from core.constants import CLIP, SEQ_LEN, WARMUP
from core.metric import WPAccumulator
from core.paths import ROOT
from data.parquet import Split
from models import load_model
from models.features import N_GROUPS, hawkes_dim, hawkes_features
from tools.visualize import predict

sys.path.insert(0, str(ROOT))
from utils import weighted_pearson  # noqa: E402

GRU = ROOT / 'runs' / 'gru128_e6_ema_snap' / 'avg_ema_last4.pt'
GROUPS = {'i0 price': range(0, 22), 'i0 volume': range(22, 44), 'i0 trades': range(44, 52),
          'i1 price': range(52, 74), 'i1 volume': range(74, 96), 'i1 trades': range(96, 104),
          'a0-a7': range(104, 112)}
COL_GROUP = np.empty(112, object)
for _name, _cols in GROUPS.items():
    COL_GROUP[list(_cols)] = _name
# hawkes_features event groups (see EVENT_GROUPS) mapped to the input groups above
EVENT_GROUP = ['i0 price', 'i0 price', 'i0 volume', 'i0 volume', 'i0 trades',
               'i1 price', 'i1 price', 'i1 volume', 'i1 volume', 'i1 trades']
WINDOWS = (10, 100, 1000)
MIN_STEP = 1000


def sequence_features(x):
    """x: (SEQ_LEN, 112) float32 -> (SEQ_LEN, n_feat) features, causal at every row, and their groups."""
    csum = np.concatenate([np.zeros((1, x.shape[1]), np.float64), np.cumsum(x, 0, dtype=np.float64)])
    t = np.arange(SEQ_LEN)
    feats, groups = [x], list(COL_GROUP)
    for h in WINDOWS:
        lo = np.maximum(t + 1 - h, 0)
        mean = (csum[t + 1] - csum[lo]) / (t + 1 - lo)[:, None]
        feats.append((x - mean).astype(np.float32))
        groups += list(COL_GROUP)
    with torch.no_grad():
        xt = torch.from_numpy(x)[None]
        hk = hawkes_features(xt, xt[:, 0], None)[0][0].numpy()
    feats.append(hk)
    groups += [EVENT_GROUP[i % N_GROUPS] for i in range(N_GROUPS)]  # log1p(since) per group
    groups += [EVENT_GROUP[i % N_GROUPS] for i in range(hawkes_dim() - N_GROUPS)]  # rates, tau-major
    absd = np.abs(np.diff(x, axis=0, prepend=x[:1]))
    for name, cols in (('i0 price', slice(0, 22)), ('i1 price', slice(52, 74))):
        a = np.concatenate([[0.0], np.cumsum(absd[:, cols].mean(1), dtype=np.float64)])
        for h in (100, 1000):
            lo = np.maximum(t + 1 - h, 0)
            feats.append(((a[t + 1] - a[lo]) / (t + 1 - lo))[:, None].astype(np.float32))
            groups.append(name)
    feats.append((t / SEQ_LEN)[:, None].astype(np.float32))
    groups.append('position')
    return np.concatenate(feats, 1), np.array(groups)


def sample(valid, preds, rows_per_seq, rng, batch=32):
    """Sampled scored rows of validation sequences 0..len(preds)-1: features, GRU predictions, targets,
    sequence ids; plus feature groups. Sequences are decoded in batches but visited in order, so `rng` draws
    the same rows as a sequence-by-sequence loop."""
    F, P, Y, S = [], [], [], []
    n = len(preds)
    for i in range(0, n, batch):
        X, Yb, M = valid.read_many(np.arange(i, min(i + batch, n)))  # fp32 features
        for j in range(len(X)):
            s = i + j
            ok = np.flatnonzero(M[j] & (np.arange(SEQ_LEN) >= MIN_STEP))
            rows = np.sort(rng.choice(ok, min(rows_per_seq, len(ok)), replace=False))
            f, groups = sequence_features(X[j])
            F.append(f[rows])
            P.append(preds[s, rows])
            Y.append(Yb[j, rows])
            S.append(np.full(len(rows), s))
            if s % 200 == 0:
                print(f'  features {s}/{n}', flush=True)
    return np.concatenate(F), np.concatenate(P), np.concatenate(Y), np.concatenate(S), groups


def wp(y, p):
    return float(np.mean([weighted_pearson(y[:, k], p[:, k]) for k in range(2)]))


def fit_predict(X, y, fit, stop, test, seed=0):
    """|y|-weighted LightGBM regression on clipped y; returns test predictions and the booster."""
    import lightgbm as lgb  # here, not at the top: not in the pixi env, and only steps 1 and 2b need it

    yc = np.clip(y, -CLIP, CLIP)
    params = dict(objective='regression', learning_rate=0.05, num_leaves=63, min_data_in_leaf=500,
                  feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
                  num_threads=16, verbose=-1, seed=seed)
    dfit = lgb.Dataset(X[fit], yc[fit], weight=np.abs(yc[fit]), free_raw_data=False)
    dstop = lgb.Dataset(X[stop], yc[stop], weight=np.abs(yc[stop]), reference=dfit)
    booster = lgb.train(params, dfit, 3000, valid_sets=[dstop],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    return booster.predict(X[test], num_iteration=booster.best_iteration), booster


def probe(X, Y, fit, stop, test):
    preds, boosters = [], []
    for k in range(2):
        p, b = fit_predict(X, Y[:, k], fit, stop, test)
        preds.append(p)
        boosters.append(b)
    return np.stack(preds, 1), boosters


def bootstrap_diff(y, pa, pb, seqs, rng, n=200):
    uniq = np.unique(seqs)
    by_seq = {s: np.flatnonzero(seqs == s) for s in uniq}
    diffs = []
    for _ in range(n):
        pick = np.concatenate([by_seq[s] for s in rng.choice(uniq, len(uniq))])
        diffs.append(wp(y[pick], pb[pick]) - wp(y[pick], pa[pick]))
    return float(np.mean(diffs)), float(np.std(diffs))


@torch.no_grad()
def permutation_scores(valid, n, model, device, rng, batch=64, chunk=2000):
    """WP (scored rows) of the GRU on validation sequences 0..n-1 with each input group taken from another
    sequence.

    Each batch and its donor sequences are decoded once and reused for every group; every group's
    accumulator still receives the batches in order, so its sums are those of one pass per group.
    """
    net = load_model(model).to(device).eval()
    donor = rng.permutation(n)
    tests = [('none', [])] + [(name, list(c)) for name, c in GROUPS.items()]
    accs = {name: WPAccumulator() for name, _ in tests}
    for i in range(0, n, batch):
        g = np.arange(i, min(i + batch, n))
        X, Y, M = valid.read_many(g)  # fp32 features
        D = valid.read_many(donor[g])[0]  # D[j]: the donor of sequence g[j]
        for name, cols in tests:
            state = None
            for s in range(0, SEQ_LEN, chunk):
                x = X[:, s:s + chunk].copy()
                if cols:
                    x[..., cols] = D[:, s:s + chunk][..., cols]
                p, state, _ = net(torch.from_numpy(x).to(device), state)
                m = M[:, s:s + chunk] & (np.arange(s, s + chunk) >= WARMUP)
                accs[name].add(Y[:, s:s + chunk][m], p.cpu().numpy()[m])
    results = {}
    for name, _ in tests:
        results[name] = accs[name].result()[0]
        print(f'  permuted {name}: {results[name]:.4f}', flush=True)
    return results


def lead_lag(valid, n, rng, n_seq=300, batch=64):
    """Price proxies per instrument and how their moves relate to each other and to the targets."""
    seqs = np.sort(rng.choice(n, min(n_seq, n), replace=False))
    price_cols = {'i0': slice(0, 22), 'i1': slice(52, 74)}
    # Only the two price blocks are kept: ~1 GB for 300 sequences instead of 2.7 GB for all columns.
    prices = {name: np.empty((len(seqs), SEQ_LEN, 22), np.float32) for name in price_cols}
    Y = np.empty((len(seqs), SEQ_LEN, 2), np.float32)
    M = np.empty((len(seqs), SEQ_LEN), bool)
    for i in range(0, len(seqs), batch):
        x, y, m = valid.read_many(seqs[i:i + batch])  # fp32 features
        Y[i:i + len(x)], M[i:i + len(x)] = y, m
        for name, cols in price_cols.items():
            prices[name][i:i + len(x)] = x[..., cols]
    del x
    proxies = {}
    for name in price_cols:
        d = np.diff(prices.pop(name), axis=1)
        flat = d.reshape(-1, d.shape[-1])
        nz = flat[np.abs(flat).sum(1) > 0]
        sub = nz[rng.choice(len(nz), min(200_000, len(nz)), replace=False)]
        _, sv, vt = np.linalg.svd(sub - sub.mean(0), full_matrices=False)
        level = np.concatenate([np.zeros((len(seqs), 1)), np.cumsum(d @ vt[0], axis=1)], axis=1)
        proxies[name] = {'level': level, 'explained': float(sv[0] ** 2 / (sv ** 2).sum())}
    # Orient both proxies so that past moves correlate positively with t0.
    rows = M & (np.arange(SEQ_LEN) >= MIN_STEP)
    for name in proxies:
        lv = proxies[name]['level']
        past = lv - np.roll(lv, 100, axis=1)
        if weighted_pearson(Y[..., 0][rows], past[rows]) < 0:
            proxies[name]['level'] = -lv
    d0 = np.diff(proxies['i0']['level'], axis=1)
    d1 = np.diff(proxies['i1']['level'], axis=1)
    xcorr = {}
    for k in range(-20, 21):  # corr(d1[t], d0[t + k]): k > 0 means i1 moves first
        a, b = (d1[:, :d1.shape[1] - k], d0[:, k:]) if k >= 0 else (d1[:, -k:], d0[:, :k])
        xcorr[k] = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    past_wp = {}
    for name in proxies:
        lv = proxies[name]['level']
        for h in WINDOWS:
            past = lv - np.roll(lv, h, axis=1)
            past_wp[f'{name} move over last {h} rows'] = [float(weighted_pearson(Y[..., k][rows], past[rows]))
                                                          for k in range(2)]
    return {'proxy_variance_explained': {n: p['explained'] for n, p in proxies.items()},
            'xcorr_i1_leads_i0': xcorr, 'past_move_wp_t0_t1': past_wp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows_per_seq', type=int, default=100)
    ap.add_argument('--out', default=str(ROOT / 'runs' / 'signal_probe'))
    ap.add_argument('--model', default=str(GRU), help='GRU checkpoint, trained on train only')
    ap.add_argument('--n_seq', type=int, default=0, help='first validation sequences to use (0 = all 1,873)')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    valid = Split('valid')
    n = min(args.n_seq, valid.n) if args.n_seq else valid.n
    device = 'cuda' if torch.cuda.is_available() else 'cpu'  # CPU beats MPS for these GRUs on Apple silicon
    t0 = time.time()
    res = {'model': args.model, 'settings': vars(args)}

    print('3. lead-lag', flush=True)
    res['lead_lag'] = lead_lag(valid, n, np.random.default_rng(1))

    print('2a. permutation importance (GRU, full validation)', flush=True)
    res['permutation_wp'] = permutation_scores(valid, n, args.model, device, np.random.default_rng(2))

    print('1. residual probe', flush=True)
    cache = out / 'probe_rows.npz'
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        F, P, Y, S, groups = d['F'], d['P'], d['Y'], d['S'], d['groups']
    else:
        preds = predict(args.model, valid, np.arange(n), out / 'cache')
        F, P, Y, S, groups = sample(valid, preds, args.rows_per_seq, rng)
        del preds
        np.savez(cache, F=F, P=P, Y=Y, S=S, groups=groups)
    seq_perm = np.random.default_rng(3).permutation(n)
    part = np.empty(n, int)
    part[seq_perm[:int(0.5 * n)]] = 0
    part[seq_perm[int(0.5 * n):int(0.65 * n)]] = 1
    part[seq_perm[int(0.65 * n):]] = 2
    fit, stop, test = (np.flatnonzero(part[S] == i) for i in range(3))
    print(f'  rows: fit {len(fit):,}, early stop {len(stop):,}, test {len(test):,}; {F.shape[1]} features',
          flush=True)
    yt = Y[test]
    probes = {}
    pa, _ = probe(P, Y, fit, stop, test)
    XB = np.concatenate([P, F], 1)
    pb, boosters_b = probe(XB, Y, fit, stop, test)
    pc, _ = probe(F, Y, fit, stop, test)
    probes['GRU prediction as is'] = wp(yt, P[test])
    probes['A: trees on GRU prediction (recalibration)'] = wp(yt, pa)
    probes['B: trees on GRU prediction + features'] = wp(yt, pb)
    probes['C: trees on features only (no GRU)'] = wp(yt, pc)
    probes['mean of GRU and C'] = wp(yt, 0.5 * (P[test] + pc))
    res['probe_wp'] = probes
    res['probe_B_minus_A'] = dict(zip(('mean', 'std'), bootstrap_diff(yt, pa, pb, S[test], rng)))
    print(json.dumps(probes, indent=1), flush=True)

    # Where model B finds its signal: gain importance summed by group.
    names = np.array(['GRU'] * 2 + list(groups))
    gain = sum(b.feature_importance('gain') for b in boosters_b)
    res['probe_B_gain_share'] = {g: float(gain[names == g].sum() / gain.sum()) for g in np.unique(names)}

    print('2b. drop-group probe (model C without one group)', flush=True)
    drop = {}
    for g in GROUPS:
        keep = groups != g
        p, _ = probe(F[:, keep], Y, fit, stop, test)
        drop[g] = wp(yt, p)
        print(f'  without {g}: {drop[g]:.4f}', flush=True)
    res['probe_C_without_group'] = drop
    res['minutes'] = (time.time() - t0) / 60
    (out / 'results.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
