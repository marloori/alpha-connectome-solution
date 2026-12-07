"""Checks of the hazard labels and loss (CPU, a few training sequences; never validation).

    python -m tools.hazard_check [--n_seq 8]     # from src/

1. data.hazard.hazard_labels agrees with an independent rows-to-change computation and with a
   direct per-row loop for dy and the survival encoding;
2. training.hazard_module.hazard_nll equals -log of the bin probability (observed) or of the survival probability
   (censored) computed from the hazards directly;
3. label statistics: bin shares, censoring share, dy scale.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from core.constants import CLIP
from data.hazard import HZ_EDGES, N_HZ, dy_scale, hazard_labels
from data.parquet import Split
from training.hazard_module import hazard_nll


def rows_to_change(y):
    """(T, 2) targets -> (T, 2) rows until the next change (negative: censored lower bound, -(rows left))."""
    T = len(y)
    out = np.empty((T, 2), np.int32)
    t = np.arange(T)
    for k in range(2):
        ch = np.zeros(T, bool)
        ch[1:] = y[1:, k] != y[:-1, k]
        first_at_or_after = np.minimum.accumulate(np.where(ch, t, T)[::-1])[::-1]
        nxt = np.append(first_at_or_after[1:], T)  # first change row > t (T: none)
        out[:, k] = np.where(nxt < T, nxt - t, -(T - t))
    return out


def loop_labels(y):
    """Reference implementation, one row at a time, for one sequence y (T, 2)."""
    T = len(y)
    yc = np.clip(y, -CLIP, CLIP)
    s = np.zeros((T, 2), int)
    e = np.zeros((T, 2), bool)
    dy = np.full((T, 2), np.nan)
    for k in range(2):
        change_rows = np.flatnonzero(y[1:, k] != y[:-1, k]) + 1
        j = 0
        for t in range(T):
            while j < len(change_rows) and change_rows[j] <= t:
                j += 1
            if j < len(change_rows):
                c = change_rows[j]
                kk = c - t
                b = int(np.searchsorted(HZ_EDGES, kk, side='left'))
                s[t, k], e[t, k], dy[t, k] = b, b < N_HZ, yc[c, k] - yc[t, k]
            else:
                left = T - 1 - t
                s[t, k] = int((HZ_EDGES <= left).sum())
    return s, e, dy


def nll_reference(logits, s, e):
    h = torch.sigmoid(logits.double())
    surv = torch.cat([torch.ones_like(h[..., :1]), torch.cumprod(1 - h, -1)], -1)  # P(survive bins < j)
    probs = torch.cat([surv[..., :-1] * h, surv[..., -1:]], -1)  # P(change in bin j), j = 0..N_HZ
    out = []
    for lg, si, ei, sv, pr in zip(logits.reshape(-1, N_HZ), s.reshape(-1), e.reshape(-1),
                                  surv.reshape(-1, N_HZ + 1), probs.reshape(-1, N_HZ + 1)):
        out.append(-torch.log(pr[si]) if ei else -torch.log(sv[si]))
    return torch.stack(out).mean()


def main(n_seq):
    train = Split('train', 'float32')
    idx = np.sort(np.random.default_rng(1).choice(train.n, n_seq, replace=False))
    Y = train.targets(idx)[0]
    s, e, dy, k = hazard_labels(Y)
    res = {'n_seq': n_seq}
    res['k_matches_rows_to_change'] = bool(all((k[i] == rows_to_change(Y[i])).all() for i in range(n_seq)))
    ok = True
    for i in range(min(n_seq, 3)):
        rs, re, rdy = loop_labels(Y[i])
        ok &= (rs == s[i]).all() and (re == e[i]).all() and np.allclose(rdy, dy[i], equal_nan=True)
    res['labels_match_loop'] = bool(ok)
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(4, 500, 2, N_HZ, generator=g) * 2
    ss, ee = torch.from_numpy(s[:4, -500:].astype(np.int64)), torch.from_numpy(e[:4, -500:])
    res['nll_matches_reference'] = bool(torch.allclose(hazard_nll(logits, ss, ee).double(),
                                                       nll_reference(logits, ss, ee), atol=1e-5))
    obs = ~np.isnan(dy)
    res['censored_share'] = float(1 - obs.mean())
    res['bin_share_observed'] = [float((s[obs] == b).mean()) for b in range(N_HZ + 1)]
    res['dy_scale'] = dy_scale(Y)
    # Baseline NLL: the same marginal hazards on every row (what the head must beat).
    marg = np.array([((s == j) & e).sum() / max((s >= j).sum() - ((s == j) & ~e).sum(), 1) for j in range(N_HZ)])
    res['marginal_hazards'] = marg.tolist()
    lg = torch.logit(torch.tensor(marg, dtype=torch.float32)).expand(*s.shape, N_HZ)
    res['nll_marginal'] = float(hazard_nll(lg, torch.from_numpy(s.astype(np.int64)), torch.from_numpy(e)))
    print(json.dumps(res, indent=1))
    assert res['k_matches_rows_to_change'] and res['labels_match_loop'] and res['nll_matches_reference']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_seq', type=int, default=8)
    main(ap.parse_args().n_seq)
