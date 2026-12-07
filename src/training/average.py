"""Average the weights of training snapshots (snapshot_every in configs/train.yaml).

Averaging weights from one run's trajectory (stochastic weight averaging)
lands in a flatter region of the loss surface than any single iterate.
Snapshots must come from the same run: independently trained networks have
unaligned hidden units, so their weights cannot be averaged.

Usage (from src/):
    python -m training.average ../runs/<name> --last 4 --ema     # -> ../runs/<name>/avg_ema_last4.pt
    python -m training.average ../runs/<name>/snapshots/g04*.ckpt --out avg.pt [--ema]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from models.base import read_aux_head, read_checkpoint


def average(paths, ema):
    ckpts = [read_checkpoint(p, raw=not ema) for p in paths]
    cfg = ckpts[0][0]
    if any(c != cfg for c, _ in ckpts):
        raise ValueError('snapshots have different model configurations')
    out = {'model': cfg, 'state': mean([s for _, s in ckpts]),
           'averaged': {'snapshots': [str(p) for p in paths], 'ema': ema}}
    heads = [read_aux_head(p, raw=not ema) for p in paths]
    if all(h is not None for h in heads):  # kept so that fine-tuning (LitModel init) can start from it
        out['aux_head'] = {f'aux_head.{k}': v for k, v in mean(heads).items()}
    return out


def mean(states):
    return {k: sum(s[k].double() for s in states).div(len(states)).to(states[0][k].dtype) for k in states[0]}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('snapshots', nargs='+', help='snapshot files, or one run directory with --last')
    ap.add_argument('--last', type=int, default=0, help='with a run directory: average its last N snapshots')
    ap.add_argument('--out', help='output file (default with --last: <run>/avg_<ema|raw>_last<N>.pt)')
    ap.add_argument('--ema', action='store_true', help='average the EMA weights instead of the raw weights')
    args = ap.parse_args()
    if args.last:
        run = Path(args.snapshots[0])
        paths = sorted((run / 'snapshots').glob('g*.ckpt'))[-args.last:]
        if len(paths) < args.last:
            raise SystemExit(f'{run} has only {len(paths)} snapshots')
        out = args.out or run / f'avg_{"ema" if args.ema else "raw"}_last{args.last}.pt'
    elif args.out:
        paths, out = sorted(Path(p) for p in args.snapshots), args.out
    else:
        raise SystemExit('give --out, or a run directory with --last')
    torch.save(average(paths, args.ema), out)
    print(f'averaged {len(paths)} snapshots ({", ".join(p.name for p in paths)}) -> {out}')
