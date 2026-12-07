"""GRU regressor on the raw features, optionally with Hawkes event features and a second, event-clocked GRU.

GRUs are exported as explicit MatMul/Sigmoid/Tanh cells rather than the ONNX GRU op. Single-row latency is bound
by streaming the weights from memory, and MatMul nodes can be int8-quantized (submit/export.py --int8), which cuts that
traffic 4x.
"""
from __future__ import annotations

import torch
from torch import nn

from core.constants import N_FEAT
from models.features import EMA_COLS, EVENT_GROUPS, HAWKES_TAUS, N_GROUPS, ema_scale, hawkes_dim, hawkes_features
from models.base import StatefulModel


class GRUNet(StatefulModel):
    """Stateful GRU regressor for (t0, t1).

    Inputs are the raw 112 features. `hawkes` adds event features (see `models.features.hawkes_features`): decaying
    counts of order-book events and rows since the last event, which need the previous row and the counters as
    state. On top of it, `both_event` adds the two-sided i0 price event (the clock of the targets) as an extra
    event group and `event_ema` adds moving averages of the i0 price columns that advance only on that clock
    (time scales in events), scaled by their RMS on training data (`calibrate`).

    `slow_hidden` makes a two-clock model: a second GRU (`slow`) updates only on two-sided events, from the row's
    inputs, the fast GRU's output and the gap since the previous event, and holds its state in between, so its
    memory runs on the targets' clock instead of the rows'. The head reads both GRUs.

    State: (fast GRU state, slow GRU state or None, last row, event counters or None).
    """

    def __init__(self, hidden=128, layers=2, dropout=0.0, hawkes=False, both_event=False, event_ema=(),
                 slow_hidden=0, slow_layers=1):
        super().__init__()
        if (both_event or event_ema or slow_hidden) and not hawkes:
            raise ValueError('both_event, event_ema and slow_hidden need hawkes')
        if slow_hidden and not both_event:
            raise ValueError('the two-clock model (slow_hidden) needs both_event')
        self.cfg = dict(hidden=hidden, layers=layers, dropout=dropout, hawkes=hawkes, both_event=both_event,
                        event_ema=list(event_ema), slow_hidden=slow_hidden, slow_layers=slow_layers)
        n_in = N_FEAT + hawkes_dim(both_event) * bool(hawkes) + EMA_COLS * len(event_ema)
        if event_ema:
            # Per-input scale of the event-clock deviations, set from training data (see calibrate).
            self.register_buffer('ema_scale', torch.ones(EMA_COLS * len(event_ema)))
        self.rnn = nn.GRU(n_in, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden + slow_hidden, 2)
        self.slow = nn.GRU(n_in + hidden + 1, slow_hidden, slow_layers, batch_first=True) if slow_hidden else None
        self.out_dim = hidden + slow_hidden
        if slow_hidden:
            self.fast_path_blocks = [list(g) for g in EVENT_GROUPS[:2]]  # rows without a two-sided event

    def calibrate(self, sample):
        if self.cfg['event_ema']:
            self.ema_scale.copy_(ema_scale(sample(), self.cfg['event_ema']))

    def features(self, x, last, events):
        """x: (B, T, F) raw rows; last: (B, F) row preceding x[:, 0]; events: event counters or None at step 0.

        Returns the model inputs, the new event counters and the two-sided event clock (see
        `hawkes_features`; None without `both_event`).
        """
        if not self.cfg['hawkes']:
            return x, None, None
        z, events, clock = hawkes_features(x, last, events, self.cfg['both_event'], self.cfg['event_ema'],
                                           self.ema_scale if self.cfg['event_ema'] else None)
        return torch.cat([x, z.to(x.dtype)], dim=-1), events, clock

    def forward(self, x, state=None):
        fast, slow, last, events = state if state is not None else (None, None, x[:, 0], None)
        z, events, clock = self.features(x, last, events)
        out, fast = self.rnn(z, fast)
        if self.slow is not None:
            gap = (torch.log1p(clock[1]) * 0.25)[..., None]
            held, slow = self.slow_clock(torch.cat([z, out.to(z.dtype), gap.to(z.dtype)], -1), clock[0], slow)
            out = torch.cat([out, held.to(out.dtype)], -1)
        return self.head(out), (fast, slow, x[:, -1], events), out

    def slow_clock(self, inp, ev, h0):
        """Run the slow GRU on the rows where `ev` is 1 and hold its output in between.

        inp: (B, T, F); ev: (B, T) 0/1; h0: (layers, B, H) or None. Each sequence's event rows are packed to
        the front, in order, and run as one variable-length batch, so training costs one GRU step per event.
        Row t then reads the top-layer output of the last event at or before t (before the first one, h0's
        top layer). Returns the (B, T, H) outputs and the new state. One row at a time, the exported graph
        computes the same thing as h = h + ev * (GRU(inp, h) - h).
        """
        b, t, _ = inp.shape
        if h0 is None:
            h0 = inp.new_zeros(self.cfg['slow_layers'], b, self.cfg['slow_hidden'])
        counts = ev.sum(1).long()
        k = int(counts.max())
        if k == 0:
            return h0[-1][:, None].expand(b, t, -1), h0
        order = torch.argsort(1.0 - ev, dim=1, stable=True)[:, :k]  # event rows first, in time order
        packed = inp.gather(1, order[..., None].expand(-1, -1, inp.shape[-1]))
        # Sequences without an event in this chunk run one dummy step; its output is never read and their
        # state is restored below.
        seqs = nn.utils.rnn.pack_padded_sequence(packed, counts.clamp_min(1).cpu(), batch_first=True,
                                                 enforce_sorted=False)
        out, h = self.slow(seqs, h0)
        out = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=k)[0]
        h = torch.where((counts == 0)[None, :, None], h0.to(h.dtype), h)
        table = torch.cat([h0[-1][:, None].to(out.dtype), out], 1)
        idx = ev.long().cumsum(1)  # events so far in the chunk; 0 reads h0
        return table.gather(1, idx[..., None].expand(-1, -1, table.shape[-1])), h

    def step(self, fast_only=False):
        return GRUStep(self, fast_only)


class GRUCellStep(nn.Module):
    """One time step of a trained multi-layer `nn.GRU`, as plain tensor ops."""

    def __init__(self, rnn):
        super().__init__()
        self.layers = rnn.num_layers
        for l in range(self.layers):
            self.register_buffer(f'wi{l}', getattr(rnn, f'weight_ih_l{l}').detach().T.contiguous())
            self.register_buffer(f'wh{l}', getattr(rnn, f'weight_hh_l{l}').detach().T.contiguous())
            self.register_buffer(f'bi{l}', getattr(rnn, f'bias_ih_l{l}').detach().clone())
            self.register_buffer(f'bh{l}', getattr(rnn, f'bias_hh_l{l}').detach().clone())

    def forward(self, x, hs):
        new = []
        for l in range(self.layers):
            h = hs[l]
            ir, iz, i_n = (x @ getattr(self, f'wi{l}') + getattr(self, f'bi{l}')).chunk(3, -1)
            hr, hz, hn = (h @ getattr(self, f'wh{l}') + getattr(self, f'bh{l}')).chunk(3, -1)
            r = torch.sigmoid(ir + hr)
            z = torch.sigmoid(iz + hz)
            n = torch.tanh(i_n + r * hn)
            x = n + z * (h - n)
            new.append(x)
        return x, new


class GRUStep(nn.Module):
    """One row of a GRUNet. With `fast_only`, the slow GRU is skipped and its state passes through unchanged
    (the graph for rows without a two-sided i0 price event, where the full graph holds that state anyway)."""

    def __init__(self, net, fast_only=False):
        super().__init__()
        self.net, self.fast_only = net, fast_only
        self.cell = GRUCellStep(net.rnn)
        self.slow_cell = GRUCellStep(net.slow) if net.slow is not None else None
        cfg = net.cfg
        specs = [(f'h_{l}', [1, cfg['hidden']]) for l in range(cfg['layers'])]
        if cfg['hawkes']:
            groups = N_GROUPS + bool(cfg['both_event'])
            specs += [('prev', [1, N_FEAT]),  # solution.py starts it at the first row
                      ('hsince', [1, groups]), ('hrate', [1, groups * len(HAWKES_TAUS)])]
            if cfg['event_ema']:
                specs.append(('hema', [1, EMA_COLS * len(cfg['event_ema'])]))
        if net.slow is not None:
            specs += [(f'slow_{l}', [1, cfg['slow_hidden']]) for l in range(cfg['slow_layers'])]
        self.state_specs = specs

    def forward(self, x, *states):
        cfg, states = self.net.cfg, list(states)
        x = x.reshape(1, N_FEAT)
        hs = [states.pop(0) for _ in range(cfg['layers'])]
        last, events = x, None
        if cfg['hawkes']:
            last = states.pop(0)
            events = tuple(states.pop(0) for _ in range(2 + bool(cfg['event_ema'])))
        z, events, clock = self.net.features(x[:, None], last, events)
        z = z[:, 0]
        h, hs = self.cell(z, hs)
        outs = list(hs)
        if cfg['hawkes']:
            outs += [x, *events]
        if self.slow_cell is not None:
            ss = [states.pop(0) for _ in range(cfg['slow_layers'])]
            if not self.fast_only:
                event, gap = clock  # (1, 1) each
                _, new = self.slow_cell(torch.cat([z, h, torch.log1p(gap) * 0.25], -1), ss)
                ss = [s + event * (n - s) for s, n in zip(ss, new)]
            outs += ss
            h = torch.cat([h, ss[-1]], -1)
        return (self.net.head(h), *outs)


class FusedGRUStep(nn.Module):
    """One row of the mean ensemble of K GRUNets, with every operation run once for all members.

    Same maths as MeanEnsemble(nets).step() (fp32 parity ~1e-5), in a third of the ONNX nodes. At one row per
    call, the time goes into the int8 MatMuls and a fixed overhead of roughly 0.5 us per graph node in ONNX
    Runtime, so this fits three 2x128 members in the time of two unfused ones (EXPERIMENTS.md, "fused export"):

    - layer-0 input projection: one MatMul x (1, F) @ (F, K * 3H), whose 1-D bias also holds the recurrent
      biases of the r and z gates (ORT fuses it into the int8 MatMul);
    - recurrent and deeper-layer projections: batched MatMuls (K, 1, H) @ (K, H, 3H);
    - gate nonlinearities on (K, 1, H) tensors;
    - head and mean folded into one MatMul (1, K * H) @ (K * H, 2).

    The features input is (1, F) (solution.py reads the input shape from the graph) and the state is one
    (K, 1, H) tensor per layer. Members must share hidden size and depth and use no event clock (both_event,
    event_ema, slow_hidden). Hawkes members are supported: the event features have no learned parameters, so
    they are computed once per row for the whole ensemble, in 15 nodes, and plain members get zero input weights
    on those columns. The state `prev` then holds the previous row already rounded to float16, so only the new
    row is rounded (solution.py rounds the first row on reset when model.json says `prev_f16`). Merging gate
    blocks with zero-padded weights (fewer nodes, a third more multiply-adds) and packing all state into one
    tensor were both measured and were not faster.
    """

    def __init__(self, nets):
        super().__init__()
        cfgs = [n.cfg for n in nets]
        for n in nets:
            if not isinstance(n, GRUNet) or n.cfg['both_event'] or n.cfg['event_ema'] or n.cfg['slow_hidden']:
                raise ValueError(f'cannot fuse member {type(n).__name__} {n.cfg if isinstance(n, GRUNet) else ""}')
        self.hawkes = any(c['hawkes'] for c in cfgs)
        n_in = N_FEAT + hawkes_dim() * self.hawkes
        self.K, self.H, self.L = len(nets), cfgs[0]['hidden'], cfgs[0]['layers']
        if any(c['hidden'] != self.H or c['layers'] != self.L for c in cfgs):
            raise ValueError('fused members must share hidden size and number of layers')
        H = self.H

        def pad(w):  # plain members: zero weights on the event columns
            return torch.cat([w, w.new_zeros(n_in - w.shape[0], w.shape[1])])

        def stack(t):
            return torch.stack(t).contiguous()

        def weights(rnn, l):
            """Torch GRU layer l (rows r, z, n) -> input (in, 3H), recurrent (H, 3H), input and recurrent biases.
            b_hr and b_hz move into the input bias; the recurrent bias keeps only b_hn, which r multiplies."""
            wi, wh, bi, bh = (getattr(rnn, f'{k}_l{l}').detach()
                              for k in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh'))
            return (wi.T, wh.T, torch.cat([bi[:2 * H] + bh[:2 * H], bi[2 * H:]]),
                    torch.cat([bh.new_zeros(2 * H), bh[2 * H:]]))

        ws = [[weights(net.rnn, l) for l in range(self.L)] for net in nets]
        self.register_buffer('wx', torch.cat([pad(w[0][0]) for w in ws], 1).contiguous())  # (n_in, K * 3H)
        self.register_buffer('bx', torch.cat([w[0][2] for w in ws]))  # (K * 3H)
        self.register_buffer('wh0', stack([w[0][1] for w in ws]))  # (K, H, 3H)
        self.register_buffer('bh0', stack([w[0][3] for w in ws])[:, None])  # (K, 1, 3H)
        for l in range(1, self.L):
            self.register_buffer(f'wi{l}', stack([w[l][0] for w in ws]))
            self.register_buffer(f'bi{l}', stack([w[l][2] for w in ws])[:, None])
            self.register_buffer(f'wh{l}', stack([w[l][1] for w in ws]))
            self.register_buffer(f'bh{l}', stack([w[l][3] for w in ws])[:, None])
        self.register_buffer('wo', torch.cat([n.head.weight.detach().T for n in nets], 0) / self.K)  # (K * H, 2)
        self.register_buffer('bo', torch.stack([n.head.bias.detach() for n in nets]).mean(0))
        if self.hawkes:
            # Same features as models.features.hawkes_features, one row at a time. Event on group g <=> some
            # column of g changed <=> fewer than size_g columns equal: noev (1, G) = (equal @ E > size_g - 0.5).
            # since = (since0 + 1) noev; rate = c rate0 + (1 - c) (1 - noev tiled over the time scales).
            G = N_GROUPS
            E = torch.zeros(N_FEAT, G)
            for g, (a, b) in enumerate(EVENT_GROUPS):
                E[a:b, g] = 1.0
            c = torch.tensor([1.0 - 1.0 / t for t in HAWKES_TAUS]).repeat_interleave(G)  # (G * taus), tau-major
            self.register_buffer('E', E)
            self.register_buffer('size', E.sum(0) - 0.5)
            self.register_buffer('decay', c[None])
            self.register_buffer('tile', -torch.eye(G).repeat(1, len(HAWKES_TAUS)) * (1.0 - c))  # (G, G * taus)
            self.register_buffer('rate_bias', (1.0 - c)[None])
        self.state_specs = [(f'h_{l}', [self.K, 1, self.H]) for l in range(self.L)]
        if self.hawkes:
            self.state_specs += [('prev', [1, N_FEAT]), ('hsince', [1, N_GROUPS]),
                                 ('hrate', [1, N_GROUPS * len(HAWKES_TAUS)])]

    # Weights of the MatMuls that int8 quantization must skip (submit/export.py): E is 0/1, but per-tensor int8
    # would distort the 0.001 decay increment of the slowest rate in `tile` by ~20%.
    exact_weights = ('E', 'tile')

    @staticmethod
    def gates(gi, gh, h):
        ir, iz, i_n = gi.chunk(3, -1)
        hr, hz, hn = gh.chunk(3, -1)
        r = torch.sigmoid(ir + hr)
        z = torch.sigmoid(iz + hz)
        n = torch.tanh(i_n + r * hn)
        return n + z * (h - n)

    def forward(self, x, *states):
        hs, extra = states[:self.L], []
        u = x  # (1, F)
        if self.hawkes:
            prev, since0, rate0 = states[self.L:]
            xr = x.half().float()  # events on float16-rounded rows, as in training
            noev = (((xr == prev).float() @ self.E) > self.size).float()
            since = (since0 + 1.0) * noev
            rate = self.decay * rate0 + (noev @ self.tile + self.rate_bias)
            u = torch.cat([x, torch.log1p(since) * 0.25, rate], 1)
            extra = [xr, since, rate]
        h = self.gates((u @ self.wx + self.bx).reshape(self.K, 1, -1), hs[0] @ self.wh0 + self.bh0, hs[0])
        new = [h]
        for l in range(1, self.L):
            h = self.gates(h @ getattr(self, f'wi{l}') + getattr(self, f'bi{l}'),
                           hs[l] @ getattr(self, f'wh{l}') + getattr(self, f'bh{l}'), hs[l])
            new.append(h)
        pred = h.reshape(1, self.K * self.H) @ self.wo + self.bo
        return (pred, *new, *extra)


def legacy_config(cfg):
    """Model config for a checkpoint of the GRU `Net` from before the Lightning pipeline (same weight names)."""
    dropped = {'proj': 0, 'use_diff': False, 'cell': 'gru', 'norm_tau': 0}
    for key, default in dropped.items():
        if cfg.get(key, default) != default:
            raise ValueError(f'checkpoint uses {key}={cfg[key]}, which is no longer supported')
    keep = ('hidden', 'layers', 'dropout', 'hawkes', 'both_event', 'event_ema', 'slow_hidden', 'slow_layers')
    return {'_target_': f'{__name__}.GRUNet', **{k: cfg[k] for k in keep if k in cfg}}
