"""Visual comparison of trained models against the target moves.

Loads checkpoints and their training histories, predicts on validation
sequences and writes a self-contained HTML report (charts + tables) that
breaks the Global Weighted Pearson score down by the size of the target move:
the metric weights rows by |target|, so large moves dominate the score.

Usage (from src/):
    python -m tools.visualize --model old=../runs/a/avg_ema_last4.pt --model new=../runs/b/avg_ema_last4.pt
    python -m tools.visualize --model new=../runs/b/best.ckpt --n_seq 300   # faster, on a validation subset

Predictions are cached under <out>/cache keyed by checkpoint path and mtime.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from core.constants import CLIP, SEQ_LEN, WARMUP  # noqa: E402
from core.metric import WPAccumulator  # noqa: E402
from core.paths import ROOT  # noqa: E402
from data.parquet import Split  # noqa: E402
from models import load_model  # noqa: E402

# |clipped target| buckets; the metric weight of a row is its |clipped target|.
BUCKETS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0 + 1e-6]
BUCKET_LABELS = ['0-0.25', '0.25-0.5', '0.5-1', '1-1.5', '1.5-2']
LARGE = 1.0  # |target| at or above this counts as a large move
# Rows until the target value next changes; targets are staircases, and far
# from the next step the move they announce has not started yet.
HORIZONS = [(1, 10), (10, 50), (50, 200), (200, 1000), (1000, SEQ_LEN + 1)]
HORIZON_LABELS = ['1-10', '10-50', '50-200', '200-1000', '1000+']

COLORS = ['#2a78d6', '#eb6834', '#1baf7a']
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#9a9893', '#e6e5e1'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
    'axes.titlecolor': INK, 'legend.frameon': False, 'lines.linewidth': 1.6,
})


# ---------------------------------------------------------------- predictions

@torch.no_grad()
def predict(path, split, seqs, cache_dir, batch=64, chunk=2000):
    """fp32 stateful predictions for `seqs`, shape (len(seqs), SEQ_LEN, 2); cached on disk."""
    path = Path(path).resolve()
    key = hashlib.sha1(f'{path}:{path.stat().st_mtime_ns}:{seqs.tobytes().hex()}'.encode()).hexdigest()[:16]
    cache = cache_dir / f'{key}.npy'
    if cache.exists():
        return np.load(cache)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = load_model(path).to(device)
    out = np.zeros((len(seqs), SEQ_LEN, 2), np.float32)
    for i in range(0, len(seqs), batch):
        X = split.read_many(seqs[i:i + batch])[0]
        state = None
        for s in range(0, SEQ_LEN, chunk):
            p, state, _ = net(torch.from_numpy(np.ascontiguousarray(X[:, s:s + chunk])).to(device), state)
            out[i:i + len(X), s:s + chunk] = p.cpu().numpy()
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    return out


# ---------------------------------------------------------------- metric breakdown

def wp_parts(y, p):
    """Global WP of one target plus each row's contribution to it.

    WP = sum_i w_i (y_i - ybar)(p_i - pbar) / (W * sd_y * sd_p), so summing the
    per-row terms over any subset gives that subset's share of the score in WP
    units (shares over a partition add up to WP).
    """
    y = np.clip(y.astype(np.float64), -CLIP, CLIP)
    p = np.clip(p.astype(np.float64), -CLIP, CLIP)
    w = np.abs(y)
    W = w.sum()
    yc = y - (w * y).sum() / W
    pc = p - (w * p).sum() / W
    sd_y = np.sqrt((w * yc * yc).sum() / W)
    sd_p = np.sqrt((w * pc * pc).sum() / W)
    contrib = w * yc * pc / (W * sd_y * sd_p)
    return contrib.sum(), contrib, yc, pc


def breakdown(Y, P, M, keep_rows=True, block=100):
    """Per-target bucket statistics on the rows selected by mask M (n_seq, SEQ_LEN).

    Streams over blocks of sequences in two passes (global weighted moments,
    then per-bucket contributions), so the full validation set fits in memory.
    keep_rows keeps the row-level targets and standardized predictions (for the
    calibration plot).
    """
    res = []
    blocks = range(0, len(Y), block)

    def rows(i, k):
        m = M[i:i + block]
        y = np.clip(Y[i:i + block, :, k][m].astype(np.float64), -CLIP, CLIP)
        p = np.clip(P[i:i + block, :, k][m].astype(np.float64), -CLIP, CLIP)
        return y, p, np.abs(y)

    for k in range(2):
        s = np.zeros(6)  # W, Swy, Swp, Swyy, Swpp, Swyp
        for i in blocks:
            y, p, w = rows(i, k)
            s += [w.sum(), (w * y).sum(), (w * p).sum(), (w * y * y).sum(), (w * p * p).sum(), (w * y * p).sum()]
        W, ybar, pbar = s[0], s[1] / s[0], s[2] / s[0]
        sd_y = np.sqrt(s[3] / W - ybar ** 2)
        sd_p = np.sqrt(s[4] / W - pbar ** 2)
        norm = W * sd_y * sd_p
        nb = len(BUCKET_LABELS)
        n, wsum, contrib, hits = np.zeros(nb), np.zeros(nb), np.zeros(nb), np.zeros(nb)
        keep_y, keep_pc = [], []
        for i in blocks:
            y, p, w = rows(i, k)
            yc, pc = y - ybar, p - pbar
            c = w * yc * pc / norm
            hit = np.sign(pc) == np.sign(y)
            idx = np.digitize(w, BUCKETS) - 1
            for b in range(nb):
                sel = (idx == b) & (w > 0)
                n[b] += sel.sum()
                wsum[b] += w[sel].sum()
                contrib[b] += c[sel].sum()
                hits[b] += hit[sel].sum()
            if keep_rows:
                keep_y.append(y.astype(np.float32))
                keep_pc.append(pc.astype(np.float32))
        large = np.array([lo >= LARGE for lo in BUCKETS[:-1]])
        entry = dict(wp=contrib.sum(),
                     buckets=[dict(bucket=BUCKET_LABELS[b], rows=int(n[b]), weight_share=wsum[b] / W,
                                   wp_contrib=contrib[b], hit=hits[b] / n[b] if n[b] else np.nan)
                              for b in range(nb)],
                     large_hit=hits[large].sum() / n[large].sum(), large_contrib=contrib[large].sum(),
                     large_share=wsum[large].sum() / W)
        if keep_rows:
            entry['y'] = np.concatenate(keep_y)
            entry['pz'] = np.concatenate(keep_pc) / sd_p  # in units of the weighted prediction std
        res.append(entry)
    return res


def per_sequence_wp(Y, P, M):
    out = np.full(len(Y), np.nan)
    for i in range(len(Y)):
        if M[i].sum() > 20:
            out[i] = np.mean([wp_parts(Y[i, :, k][M[i]], P[i, :, k][M[i]])[0] for k in range(2)])
    return out


def rows_to_change(y):
    """For each row of each sequence (n_seq, SEQ_LEN): rows until the value next changes."""
    out = np.empty(y.shape, dtype=np.int32)
    steps = np.arange(SEQ_LEN)
    for i in range(len(y)):
        change = np.flatnonzero(np.diff(y[i]) != 0) + 1
        nxt = np.searchsorted(change, steps, side='right')
        out[i] = np.where(nxt < len(change), change[np.minimum(nxt, len(change) - 1)], SEQ_LEN) - steps
    return out


def horizon_breakdown(Y, Ps, M, block=100):
    """Global WP per (model, target, horizon bin) on the rows selected by M, plus row counts."""
    acc = [[[WPAccumulator() for _ in HORIZONS] for _ in range(2)] for _ in Ps]
    rows = np.zeros((2, len(HORIZONS)), dtype=np.int64)
    for i in range(0, len(Y), block):
        m = M[i:i + block]
        for k in range(2):
            dist = rows_to_change(Y[i:i + block, :, k])
            for h, (lo, hi) in enumerate(HORIZONS):
                sel = m & (dist >= lo) & (dist < hi)
                rows[k, h] += sel.sum()
                y = Y[i:i + block, :, k][sel]
                for a, P in zip(acc, Ps):
                    a[k][h].add(y[:, None], P[i:i + block, :, k][sel][:, None])
    wp = np.array([[[a[k][h].result()[0] if rows[k, h] else np.nan for h in range(len(HORIZONS))]
                    for k in range(2)] for a in acc])
    return wp, rows


# ---------------------------------------------------------------- figures

def fig_to_html(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def snapshot_window(path):
    """(run dir, snapshot groups averaged) for a checkpoint made by average.py."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    groups = [int(re.search(r'g(\d+)\.(?:pt|ckpt)', s).group(1))
              for s in ckpt.get('averaged', {}).get('snapshots', [])]
    return Path(path).resolve().parent, groups


def training_history(run):
    """Evaluations on the validation subset as [{'epoch', 'wp_mask', 'wp_all'}] and epochs per group, from the
    run's metrics.csv (or history.json for runs from before the Lightning pipeline); None if neither exists."""
    if (run / 'metrics.csv').exists():
        rows = list(csv.DictReader((run / 'metrics.csv').open()))
        train = next(r for r in reversed(rows) if r.get('train/epoch'))
        per_step = float(train['train/epoch']) / (int(train['step']) + 1)
        hist = [{'epoch': (int(r['step']) + 1) * per_step, 'wp_mask': float(r['val/wp_mask']),
                 'wp_all': float(r['val/wp_all'])} for r in rows if r.get('val/wp_mask')]
        return hist, float(train['train/epoch']) / float(train['group'])
    if (run / 'history.json').exists():
        hist = json.loads((run / 'history.json').read_text())['history']
        return hist, hist[-1]['epoch'] / hist[-1]['group']
    return None


def plot_training(models):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={'wspace': 0.25})
    for (label, path), color in zip(models, COLORS):
        run, groups = snapshot_window(path)
        history = training_history(run)
        if history is None:
            continue
        hist, per_group = history
        ep = [h['epoch'] for h in hist]
        for ax, key in zip(axes, ['wp_mask', 'wp_all']):
            ax.plot(ep, [h[key] for h in hist], color=color, label=f'{label} ({run.name})')
            if groups:
                ax.axvspan(min(groups) * per_group, max(groups) * per_group, color=color, alpha=0.10, lw=0)
    for ax, title in zip(axes, ['Scored rows (official mask)', 'All required rows']):
        ax.set_title(f'Training curve: {title}', loc='left')
        ax.set_xlabel('epoch')
        ax.set_ylabel('WP on the 300-sequence eval subset')
        lo = min(line.get_ydata()[min(2, len(line.get_ydata()) - 1):].min()  # skip the first evaluations
                 for line in ax.get_lines()) if ax.get_lines() else 0
        ax.set_ylim(lo - 0.003, None)
    axes[0].legend(fontsize=8, loc='lower right')
    fig.text(0.01, -0.04, 'Shaded: training window whose snapshots were averaged into the evaluated weights.',
             fontsize=8, color=INK2)
    return fig_to_html(fig)


def plot_contrib(stats, labels):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={'wspace': 0.3})
    x = np.arange(len(BUCKET_LABELS))
    width = 0.8 / len(labels)
    for k, ax in enumerate(axes[:2]):
        for m, (label, color) in enumerate(zip(labels, COLORS)):
            vals = [b['wp_contrib'] for b in stats[m][k]['buckets']]
            ax.bar(x + (m - (len(labels) - 1) / 2) * width, vals, width * 0.92, color=color, label=label, zorder=3)
        ax.set_xticks(x, BUCKET_LABELS)
        ax.set_xlabel('|target| bucket (clipped)')
        ax.set_ylabel('contribution to WP')
        ax.set_title(f't{k}: where the score comes from', loc='left')
    axes[0].legend(fontsize=8)
    ax = axes[2]
    if len(labels) > 1:
        for k, hatch in zip(range(2), [None, '///']):
            d = [stats[-1][k]['buckets'][b]['wp_contrib'] - stats[0][k]['buckets'][b]['wp_contrib']
                 for b in range(len(x))]
            ax.bar(x + (k - 0.5) * 0.4, d, 0.37, color=COLORS[len(labels) - 1], hatch=hatch,
                   edgecolor='white', label=f't{k}', zorder=3)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, BUCKET_LABELS)
        ax.set_xlabel('|target| bucket (clipped)')
        ax.set_title(f'Change: {labels[-1]} minus {labels[0]}', loc='left', fontsize=9)
        ax.legend(fontsize=8)
    else:
        ax.axis('off')
    return fig_to_html(fig)


def plot_hits(stats, labels):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={'wspace': 0.25})
    for k, ax in enumerate(axes):
        for m, (label, color) in enumerate(zip(labels, COLORS)):
            ax.plot(BUCKET_LABELS, [b['hit'] for b in stats[m][k]['buckets']], color=color, marker='o', ms=5,
                    label=label)
        ax.axhline(0.5, color=MUTED, lw=0.8, ls='--')
        ax.set_ylabel('direction hit rate')
        ax.set_xlabel('|target| bucket (clipped)')
        ax.set_title(f't{k}: sign(prediction - mean) == sign(move)', loc='left')
    axes[0].legend(fontsize=8)
    return fig_to_html(fig)


def plot_calibration(stats, labels):
    # Wide bins: targets sit on per-sequence discrete grids, so narrow bins mix grids unevenly.
    edges = np.array([-2.0, -1.5, -1.0, -0.5, -0.05, 0.05, 0.5, 1.0, 1.5, 2.0])
    centers = np.array([-1.75, -1.25, -0.75, -0.275, 0.0, 0.275, 0.75, 1.25, 1.75])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={'wspace': 0.25})
    for k, ax in enumerate(axes):
        for m, (label, color) in enumerate(zip(labels, COLORS)):
            y, pz = stats[m][k]['y'], stats[m][k]['pz']
            idx = np.clip(np.digitize(np.clip(y, -2, 2), edges) - 1, 0, len(centers) - 1)
            means = np.array([pz[idx == b].mean() if np.any(idx == b) else np.nan for b in range(len(centers))])
            q = [np.percentile(pz[idx == b], [25, 75]) if np.sum(idx == b) > 10 else (np.nan, np.nan)
                 for b in range(len(centers))]
            ax.plot(centers, means, color=color, marker='o', ms=4, label=label)
            ax.fill_between(centers, [a for a, _ in q], [b for _, b in q], color=color, alpha=0.08, lw=0)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel('target (clipped), binned')
        ax.set_ylabel('standardized prediction')
        ax.set_title(f't{k}: mean prediction per target bin (band: 25-75%)', loc='left')
    axes[0].legend(fontsize=8)
    return fig_to_html(fig)


def plot_sequences(seq_wp, large_w, labels):
    a, b = seq_wp[0], seq_wp[-1]
    ok = np.isfinite(a) & np.isfinite(b)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={'wspace': 0.25})
    ax = axes[0]
    size = 6 + 60 * large_w[ok] / large_w[ok].max()
    ax.scatter(a[ok], b[ok], s=size, color=COLORS[len(labels) - 1], alpha=0.35, lw=0)
    lim = [np.nanmin([a[ok], b[ok]]), np.nanmax([a[ok], b[ok]])]
    ax.plot(lim, lim, color=INK2, lw=0.8)
    ax.set_xlabel(f'per-sequence WP: {labels[0]}')
    ax.set_ylabel(f'per-sequence WP: {labels[-1]}')
    ax.set_title('Each dot is a sequence (size = large-move weight)', loc='left')
    ax = axes[1]
    d = b[ok] - a[ok]
    ax.hist(d, bins=60, color=COLORS[len(labels) - 1], zorder=3)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.axvline(np.median(d), color=INK, lw=1.2, ls='--')
    ax.set_xlabel('per-sequence WP difference (later minus earlier)')
    ax.set_ylabel('sequences')
    ax.set_title(f'Median {np.median(d):+.4f}; better in {np.mean(d > 0):.0%} of sequences', loc='left')
    return fig_to_html(fig)


def plot_examples(Y, Ps, M, seq_ids, seq_wp, labels, n_each=2, half=600):
    diff = seq_wp[-1] - seq_wp[0] if len(labels) > 1 else seq_wp[0]
    order = np.argsort(np.where(np.isfinite(diff), diff, 0))
    picks = [(i, 'loses most') for i in order[:n_each]] + [(i, 'gains most') for i in order[::-1][:n_each]]
    if len(labels) == 1:
        picks = [(i, 'example') for i in order[::-1][:n_each * 2]]
    html_out = []
    for i, why in picks:
        a = np.abs(np.clip(Y[i], -CLIP, CLIP)).max(1)
        a[:WARMUP] = 0
        c = int(np.argmax(np.convolve(a, np.ones(200), 'same')))  # densest large-move region
        lo, hi = max(WARMUP, c - half), min(SEQ_LEN, c + half)
        t = np.arange(lo, hi)
        fig, axes = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True, gridspec_kw={'hspace': 0.3})
        for k, ax in enumerate(axes):
            yk = Y[i, lo:hi, k]
            ax.plot(t, np.clip(yk, -2.5, 2.5), color=MUTED, lw=1.0, label=f'target t{k}')
            for m, (label, color) in enumerate(zip(labels, COLORS)):
                ax.plot(t, Ps[m][i, lo:hi, k], color=color, lw=1.3, label=label)
            big = np.abs(yk) >= LARGE
            ax.scatter(t[big], np.full(big.sum(), -2.45), marker='|', s=16, color=INK, lw=0.6,
                       label=f'|target| >= {LARGE}')
            sc = M[i, lo:hi]
            ax.scatter(t[sc], np.full(sc.sum(), 2.45), marker='|', s=16, color=COLORS[2], lw=0.6,
                       label='scored row')
            ax.set_ylim(-2.6, 2.6)
            ax.set_ylabel(f't{k}')
        axes[0].legend(fontsize=7.5, ncol=5, loc='lower left', bbox_to_anchor=(0, 1.0))
        axes[1].set_xlabel('step in sequence')
        title = (f'Validation sequence {seq_ids[i]} - {why} ('
                 + ', '.join(f'{lab}: {w[i]:.3f}' for lab, w in zip(labels, seq_wp)) + ' per-sequence WP)')
        fig.suptitle(title, x=0.125, ha='left', fontsize=9.5, fontweight='bold', y=1.04)
        html_out.append(fig_to_html(fig))
    return '\n'.join(html_out)


# ---------------------------------------------------------------- report

def plot_horizon(wp_mask, wp_all, labels):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={'wspace': 0.25})
    for k, ax in enumerate(axes):
        for m, (label, color) in enumerate(zip(labels, COLORS)):
            ax.plot(HORIZON_LABELS, wp_mask[m, k], color=color, marker='o', ms=5, label=f'{label} (scored)')
            ax.plot(HORIZON_LABELS, wp_all[m, k], color=color, marker='o', ms=4, ls='--', lw=1.1,
                    label=f'{label} (all rows)')
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xlabel('rows until the target value next changes')
        ax.set_ylabel('WP within the bin')
        ax.set_title(f't{k}: accuracy vs time to the next target change', loc='left')
    axes[0].legend(fontsize=7.5)
    return fig_to_html(fig)


def table(headers, rows):
    head = ''.join(f'<th>{html.escape(h)}</th>' for h in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)
    return f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


CSS = """
:root { --ink:#0b0b0b; --ink2:#52514e; --rule:#e6e5e1; --tint:#f3f6fb; --bg:#fcfcfb; }
body { font-family: system-ui, -apple-system, 'Segoe UI', sans-serif; color: var(--ink); background: var(--bg);
       max-width: 1240px; margin: 0 auto; padding: 24px 16px 64px; line-height: 1.5; }
h1 { font-size: 24px; margin-bottom: 4px; } h2 { font-size: 18px; margin-top: 36px; }
p.lead, p.note { color: var(--ink2); max-width: 900px; }
img { max-width: 100%; height: auto; display: block; margin: 8px 0 4px; }
table { border-collapse: collapse; font-size: 13px; margin: 8px 0 16px; font-variant-numeric: tabular-nums; }
th, td { padding: 4px 10px; border-bottom: 1px solid var(--rule); text-align: right; }
th { background: var(--tint); } th:first-child, td:first-child { text-align: left; }
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', action='append', default=[], help='label=checkpoint path (repeatable, up to 3)')
    ap.add_argument('--n_seq', type=int, default=0, help='validation sequences to use (0 = all 1,873)')
    ap.add_argument('--out', default=str(ROOT / 'runs' / 'viz'))
    args = ap.parse_args()
    models = [tuple(m.split('=', 1)) for m in args.model]
    if not 1 <= len(models) <= 3:
        raise SystemExit('give 1 to 3 models as --model label=checkpoint')
    labels = [lab for lab, _ in models]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    valid = Split('valid')
    seqs = (np.arange(valid.n) if not args.n_seq
            else np.sort(np.random.default_rng(7).choice(valid.n, args.n_seq, replace=False)))
    print(f'predicting {len(seqs)} validation sequences for {len(models)} model(s)...', flush=True)
    Ps = [predict(path, valid, seqs, out / 'cache') for _, path in models]
    Y, M = valid.targets(seqs)
    need = np.arange(SEQ_LEN) >= WARMUP
    M_mask = M & need
    M_all = np.broadcast_to(need, M_mask.shape)

    stats_mask = [breakdown(Y, P, M_mask) for P in Ps]
    stats_all = [breakdown(Y, P, M_all, keep_rows=False) for P in Ps]
    seq_wp = [per_sequence_wp(Y, P, M_mask) for P in Ps]
    large_w = (np.abs(np.clip(Y, -CLIP, CLIP)) * (np.abs(Y) >= LARGE) * M_mask[..., None]).sum((1, 2))
    hz_mask, hz_rows = horizon_breakdown(Y, Ps, M_mask)
    hz_all, _ = horizon_breakdown(Y, Ps, M_all)
    seq_ids = np.array([valid.seq_ix(i) for i in seqs])

    def summary_rows(stats):
        rows = []
        for lab, st in zip(labels, stats):
            wp = (st[0]['wp'] + st[1]['wp']) / 2
            rows.append([html.escape(lab), f'{wp:.4f}', f"{st[0]['wp']:.4f}", f"{st[1]['wp']:.4f}",
                         f"{(st[0]['large_contrib'] + st[1]['large_contrib']) / 2:.4f}",
                         f"{(st[0]['large_contrib'] + st[1]['large_contrib']) / (st[0]['wp'] + st[1]['wp']):.0%}",
                         f"{(st[0]['large_hit'] + st[1]['large_hit']) / 2:.1%}"])
        return rows

    headers = ['model', 'WP', 't0', 't1', f'WP from |y| >= {LARGE}', 'share of WP', f'hit rate |y| >= {LARGE}']
    share = stats_mask[0][0]['large_share'], stats_mask[0][1]['large_share']
    bucket_rows = []
    for lab, st in zip(labels, stats_mask):
        for k in range(2):
            for b in st[k]['buckets']:
                bucket_rows.append([html.escape(lab), f't{k}', b['bucket'], f"{b['rows']:,}", f"{b['weight_share']:.1%}",
                                    f"{b['wp_contrib']:.4f}", f"{b['hit']:.1%}"])
    horizon_rows = [[f't{k}', HORIZON_LABELS[h], f'{hz_rows[k, h]:,}']
                    + [f'{hz_mask[m, k, h]:.3f} / {hz_all[m, k, h]:.3f}' for m in range(len(labels))]
                    for k in range(2) for h in range(len(HORIZONS))]
    model_list = ''.join(f'<li><b>{html.escape(lab)}</b>: <code>{html.escape(str(p))}</code></li>' for lab, p in models)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Large-move diagnostics</title>
<style>{CSS}</style></head><body>
<h1>Large-move diagnostics</h1>
<p class="lead">How the models score on the target moves that dominate the metric. {len(seqs):,} validation
sequences; scores are fp32, Global Weighted Pearson (rows weighted by |clipped target|). On the scored rows,
moves with |target| >= {LARGE} carry {share[0]:.0%} (t0) and {share[1]:.0%} (t1) of the metric weight.</p>
<ul>{model_list}</ul>
<h2>Summary</h2>
<p class="note">Scored rows (official validation mask):</p>{table(headers, summary_rows(stats_mask))}
<p class="note">All required rows (steps 99-19,999):</p>{table(headers, summary_rows(stats_all))}
<h2>1. Training curves</h2>{plot_training(models)}
<h2>2. Where the score comes from</h2>
<p class="note">Each bar is the part of the WP score earned by rows in that |target| bucket; the bars of a
model add up to its WP. The right panel shows which buckets the later model gains or loses.</p>
{plot_contrib(stats_mask, labels)}
<h2>3. Direction hit rate by move size</h2>
<p class="note">How often the prediction (relative to its weighted mean) points the same way as the move.</p>
{plot_hits(stats_mask, labels)}
<h2>4. Calibration: prediction vs target</h2>
<p class="note">Mean standardized prediction for each target bin, on scored rows. A steeper, monotone curve
separates large moves better; a flat tail means large moves are under-predicted.</p>
{plot_calibration(stats_mask, labels)}
<h2>5. Per-sequence comparison</h2>
<p class="note">Within-sequence WP on scored rows. A broad shift moves the whole cloud; a concentrated regression
shows up as a few far-off dots.</p>
{plot_sequences(seq_wp, large_w, labels) if len(labels) > 1 else ''}
<h2>6. Largest moves in the sequences that change most</h2>
<p class="note">Windows around the densest large-move region of each sequence.</p>
{plot_examples(Y, Ps, M_mask, seq_ids, seq_wp, labels)}
<h2>7. Accuracy by time until the target changes</h2>
<p class="note">Targets are staircases: they hold a value until the price move they describe happens. WP within
each bin of rows-until-the-next-change. Far from the change, the move has not started yet; a model that gains
there is extracting information the others miss.</p>
{plot_horizon(hz_mask, hz_all, labels)}
{table(['target', 'rows until change', 'scored rows'] + [f'{lab}: WP scored / all' for lab in labels], horizon_rows)}
<h2>Bucket table (scored rows)</h2>
{table(['model', 'target', '|target|', 'rows', 'weight share', 'WP contribution', 'hit rate'], bucket_rows)}
</body></html>"""
    path = out / 'large_moves_report.html'
    path.write_text(page)
    print(path)


if __name__ == '__main__':
    main()
