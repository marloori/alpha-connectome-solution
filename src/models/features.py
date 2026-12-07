"""Stateful input features: Hawkes-style order-book event rates and the two-sided i0 price event clock.

Every feature here has two code paths that must agree (fp32 parity ~1e-6): a closed-form multi-row path for
training chunks and a single-row recurrence for the ONNX export, selected by the number of rows in `x`.
"""
from __future__ import annotations

import numpy as np
import torch

from core.constants import N_FEAT

# Hawkes-style event features. An event of group g happens on a row when any
# of the group's columns differs from the previous row. Columns are compared
# after rounding to float16, the precision of the training data, so float32
# test inputs produce the same events as training.
EVENT_GROUPS = ((0, 11), (11, 22), (22, 33), (33, 44), (44, 52),  # i0: bid/ask price, bid/ask volume, trades
                (52, 63), (63, 74), (74, 85), (85, 96), (96, 104))  # i1: same layout; a0-a7 change every row
HAWKES_TAUS = (10, 100, 1000)  # decay time scales, in rows
N_GROUPS = len(EVENT_GROUPS)
_EVENT_MATRIX = torch.zeros(N_FEAT, N_GROUPS)
for _g, (_a, _b) in enumerate(EVENT_GROUPS):
    _EVENT_MATRIX[_a:_b, _g] = 1.0
HAWKES_BLOCK = 1024  # rows per kernel block in the multi-row path (bounds memory on long inputs)
# The targets change only on rows where the i0 bid and ask price blocks (groups 0 and 1) both change, so
# this two-sided event is their clock. `both` adds it as event group N_GROUPS; the event-clock averages of
# the i0 price columns and the slow GRU of the two-clock model advance on it.
EMA_COLS = 22  # i0 price-like columns, bid block then ask block
EMA_CLIP = 10.0


def hawkes_dim(both=False):
    return (N_GROUPS + bool(both)) * (1 + len(HAWKES_TAUS))


def hawkes_features(x, last, state, both=False, ema_taus=(), ema_scale=None):
    """Event intensities and rows since the last event, per event group.

    For each group g and time scale tau (c = 1 - 1 / tau):
        rate_t = c * rate_(t-1) + (1 - c) * event_t   (exponentially decaying event count, a Hawkes-style
                                                       intensity estimate in events per row)
        since_t = 0 if event_t else since_(t-1) + 1   (rows since the last event)
    Both start at 0 on the first row of a sequence, which has no event.
    Model inputs: log1p(since) / 4 (G) and the rates (G * len(HAWKES_TAUS), tau-major), with G = N_GROUPS,
    plus one for the two-sided event with `both`.

    With `ema_taus`, also event-clock averages of the i0 price columns, per column and time scale tau (in
    two-sided events, a = 1 / tau):
        m_t = m_(t-1) + a * e_t * (x_t - m_(t-1))     (e_t: two-sided event on row t)
    They move only when the targets' clock ticks, so a quiet book does not wash out the recent price path.
    The inputs are (x_t - m_t) / ema_scale, clipped (raw if ema_scale is None). d_t = x_t - m_t follows
    d_t = (1 - a e_t) (d_(t-1) + x_t - x_(t-1)) and starts at 0 (m starts at the first row). Like the
    events, they are computed on float16-rounded values so float32 test inputs match the training data.

    x: (B, T, F) rows; last: (B, F) row preceding x[:, 0]; state: (since (B, G), rate (B, G * taus)[,
    d (B, EMA_COLS * len(ema_taus))]) or None. Returns the inputs, the new state and, with `both`, the clock:
    (two-sided event (B, T), rows since the previous two-sided event counted at each row (B, T)), else None.
    One row at a time (exported to ONNX) the recurrences run directly; over a training chunk they are
    solved in closed form (cumulative max for `since`, a lower-triangular decay kernel for `rate`, a
    parallel scan for `d`).
    """
    with torch.autocast(x.device.type, enabled=False):
        x, last = x.float(), last.float()
        xr, lr = x.half().float(), last.half().float()
        before = torch.cat([lr[:, None], xr[:, :-1]], dim=1)
        ev = (((xr != before).float() @ _EVENT_MATRIX.to(x)) > 0.5).float()  # (B, T, G)
        two = ev[..., :2].amin(-1, keepdim=True)  # (B, T, 1): i0 bid and ask price blocks both changed
        if both:
            ev = torch.cat([ev, two], -1)
        n_groups = ev.shape[-1]
        evr = ev.repeat(1, 1, len(HAWKES_TAUS))
        decay = torch.tensor([1.0 - 1.0 / tau for tau in HAWKES_TAUS], device=x.device)
        decay = decay.repeat_interleave(n_groups)
        if state is None:
            state = (x.new_zeros(x.shape[0], n_groups), x.new_zeros(x.shape[0], n_groups * len(HAWKES_TAUS)))
            state += (x.new_zeros(x.shape[0], EMA_COLS * len(ema_taus)),) if ema_taus else ()
        since0, rate0 = state[:2]
        if x.shape[1] == 1:
            since = ((since0 + 1.0) * (1.0 - ev[:, 0]))[:, None]
            rate = (decay * rate0 + (1.0 - decay) * evr[:, 0])[:, None]
        else:
            idx = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)[None, :, None]
            last_event = torch.where(ev > 0.5, idx, torch.full_like(ev, -1e9)).cummax(1).values
            since = idx - torch.maximum(last_event, (-1.0 - since0)[:, None])
            rates, r = [], rate0
            for s in range(0, x.shape[1], HAWKES_BLOCK):
                e = evr[:, s:s + HAWKES_BLOCK]
                t = torch.arange(e.shape[1], device=x.device, dtype=x.dtype)
                lag = t[:, None] - t[None, :]
                block = []
                for j, tau in enumerate(HAWKES_TAUS):
                    c = 1.0 - 1.0 / tau
                    kernel = torch.where(lag >= 0, (1.0 - c) * c ** lag.clamp_min(0), torch.zeros_like(lag))
                    cols = slice(j * n_groups, (j + 1) * n_groups)
                    block.append(torch.einsum('tk,bkg->btg', kernel, e[..., cols])
                                 + c ** (t + 1.0)[None, :, None] * r[:, None, cols])
                rates.append(torch.cat(block, -1))
                r = rates[-1][:, -1]
            rate = torch.cat(rates, 1)
        parts, new_state = [torch.log1p(since) * 0.25, rate], (since[:, -1], rate[:, -1])
        if ema_taus:
            d = event_ema(xr, before, two, state[2], ema_taus)
            parts.append(d if ema_scale is None else (d / ema_scale).clamp(-EMA_CLIP, EMA_CLIP))
            new_state += (d[:, -1],)
        clock = None
        if both:
            since_before = torch.cat([since0[:, None], since[:, :-1]], 1)[..., -1]
            clock = (two[..., 0], since_before + 1.0)
        return torch.cat(parts, -1), new_state, clock


def event_ema(xr, before, two, d0, taus):
    """Deviations d_t = x_t - m_t from the event-clock averages of the i0 price columns (see hawkes_features).

    xr, before: (B, T, F) rounded rows and their predecessors; two: (B, T, 1) two-sided events; d0: (B,
    EMA_COLS * len(taus)) deviations of the row before. Returns (B, T, EMA_COLS * len(taus)), tau-major.
    """
    dx = (xr[..., :EMA_COLS] - before[..., :EMA_COLS]).repeat(1, 1, len(taus))
    alpha = torch.tensor([1.0 / tau for tau in taus], device=xr.device).repeat_interleave(EMA_COLS)
    a = 1.0 - alpha * two
    if xr.shape[1] == 1:
        return a * (d0[:, None] + dx)
    return linear_scan(a, a * dx, d0)


def linear_scan(a, b, h0):
    """All h_t of the recurrence h_t = a_t * h_(t-1) + b_t along dim 1, from h_(-1) = h0.

    Hillis-Steele scan: log2(T) rounds of elementwise products and sums, with no division, so it stays
    accurate in float32 whatever the a_t (unlike closed forms that divide by cumulative products).
    """
    step = 1
    while step < a.shape[1]:
        b = torch.cat([b[:, :step], b[:, step:] + a[:, step:] * b[:, :-step]], 1)
        a = torch.cat([a[:, :step], a[:, step:] * a[:, :-step]], 1)
        step *= 2
    return b + a * h0[:, None]


def ema_scale(xs, taus):
    """Root mean square of each raw event-clock deviation (see hawkes_features) over sequences xs (n, T, F)."""
    total = torch.zeros(EMA_COLS * len(taus), dtype=torch.float64)
    for seq in xs:
        x = torch.from_numpy(np.asarray(seq, dtype=np.float32))[None]
        d = hawkes_features(x, x[:, 0], None, False, taus)[0][0, :, -total.numel():]
        total += (d.double() ** 2).sum(0)
    return (total / (len(xs) * xs.shape[1])).sqrt().float() + 1e-6
