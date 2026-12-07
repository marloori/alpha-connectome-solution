# Experiment log

All scores are Global Weighted Pearson on the **full validation set**
(1,873 sequences), computed in fp32 with the batched GPU evaluator
(`src/eval_full.py`), which reproduces the official step-by-step scorer
(baseline: 0.617054 here vs 0.617052 official).

Pipeline note (2026-11-12): every result below came from the argparse pipeline
(memmap cache, `train.py --flags`, `eval_full.py`; last at commit 5d5bf7f). The code
now uses PyTorch Lightning + Hydra + MLflow and streams the parquet files
directly; see `src/README.md`. The GRU, the losses and both exports are
numerically unchanged (checked: the fused export is byte-identical to
`export_fused.py`'s, the losses are bitwise equal), and for a given seed the
training groups come in the same order. `src/evaluate.py` replaces `eval_full.py`
and reads fp32 inputs. Old flags and scripts map to:

| Old (argparse pipeline) | Now (from `src/`) |
|---|---|
| `train.py --epochs 6 --ema 0.999 --snapshot_every 41` | `python train.py experiment=gru128_e6_ema_snap` (presets in `configs/experiment/`) |
| `--aux_weight 1.0`, `--hawkes` | `module.aux_weight=1.0`, `model.hawkes=true` (presets `gru128_aux`, `gru128_hawkes`) |
| `--loss mix --mix_weight 1.0`, `--loss corr` | `module.loss=mix module.mix_weight=1.0` (preset `gru128_mix`), `module.loss=corr` |
| `--quiet_weight 1.0` | `module.quiet_weight=1.0` (preset `gru128_quiet`) |
| `--with_valid --snapshot_every 48` | `data.with_valid=true snapshot_every=48` (presets `<recipe>_trainval`) |
| `--both_event`, `--event_ema`, `--slow_hidden` | `model.both_event`, `model.event_ema`, `model.slow_hidden` (presets `gru128_evfeat`, `gru128_twoclock`) |
| `average.py`, `eval_full.py`, `check_submission.py`, `score_parallel.py`, `time_solution.py`, `package.py` | `python -m training.average`, `evaluate.py`, `python -m submit.check`, `submit.score`, `submit.timing`, `submit.package` |
| `export.py`, `export_fused.py` | `python -m submit.export [--fused]` |
| `visualize.py`, `regime_probe.py`, `analytical_probe.py`, `signal_probe.py` | `python -m tools.<name>` |
| `train.py --types T --finetune CKPT --lr 5e-4 --batch 64 --ema 0.995` (type specialists) | `python train.py experiment=<recipe> +finetune=specialist data.types=[T] module.init=CKPT` |
| `export_routed.py`, `check_routed.py` | `python -m submit.routed`, `python -m submit.routed --check` |
| `train.py --init` (weight soups), `--norm_tau`, `--use_diff`, `--proj`, `--bootstrap`, `--crop`, `--splice`, `--input_noise`, `--vol_jitter`, `--group_drop`, `--label_aux`, LSTM, `teacher.py`, `timestral_eval.py` | not ported (negative or neutral results); last at commit 5d5bf7f |
| `label_probe.py`, `type_scoreboard.py`, `specialist_eval.py`, `ctrw_probe.py`, `orderflow_probe.py`, `simulator.py` | not ported; one-off analyses whose results are logged below (`runs/*.log`, `runs/*.json`); last at commit 55d82a1 |

Run names: `gru128_aux1.0`, `gru128_mix1.0` and `gru128_quiet1.0` (and their
`_trainval` versions) below correspond to the presets `gru128_aux`, `gru128_mix`
and `gru128_quiet` (and `gru128_aux_trainval`, ...).

Who ran what (column "Run by"): every result was run by Lorenzo (marloori), whose
commits carry them, except the event-clock runs and their same-machine Hawkes
reference (last section), which Leonardo implemented (commit 4d1ffec) and trained
on the M1 Max (Lorenzo also trained both on the GPU laptop, with the same
conclusion). Leonardo also wrote the Lightning + Hydra pipeline, merged with
Lorenzo's work on 2026-11-12.

- `wp_mask`: the competition metric (rows with `need_prediction AND is_scored`).
- `wp_all`: same metric on *all* required rows. The test mask is hidden, so
  this guards against overfitting to the visible validation mask.

Latency is relative to the baseline, measured interleaved on one pinned core
(absolute numbers on the development laptop, an RTX 3050 Ti with 4 GB, drift by up to
50% between runs).

| Run | Model | Loss | Epochs | wp_mask | wp_all | Run by | Notes |
|---|---|---|---:|---:|---:|---|---|
| baseline (organizers) | GRU 2x128 | ? | ? | 0.6171 | 0.4402 | organizers | reference; test 0.59353 (28 min 17 s on the scorer) |
| gru128_mse | GRU 2x128, raw features | weighted MSE | 3 | 0.6763 | 0.5041 | Lorenzo | same size as baseline; stateful TBPTT, chunk 1000, batch 128 |
| gru256_mse | GRU 2x256 | weighted MSE | 3 | 0.6776 | 0.5067 | Lorenzo | 3.5x params for +0.001: capacity is not the bottleneck |
| **gru128_e6_ema** | GRU 2x128 | weighted MSE, EMA 0.999 | 6 | **0.6774** | **0.5065** | Lorenzo | final model; official step-by-step scorer: fp32 0.67743, **shipped int8 build 0.67739** (t0 0.6732, t1 0.6816), ~15% faster than baseline |
| gru128_e6_ema_snap, avg | GRU 2x128, same recipe | weighted MSE, EMA 0.999 + snapshot averaging | 6 | 0.6785 | 0.5066 | Lorenzo | previous submission (commit d927984; test 0.65155): mean of the EMA weights at groups 369, 410, 451, 492 (last 1.5 epochs); official step-by-step scorer, int8: 0.67855 (t0 0.6740, t1 0.6831), wp_all 0.5064 |
| gru128_norm1000, avg | GRU 2x128 + running within-sequence z-scores (tau 1000) | weighted MSE, EMA 0.999 + snapshot averaging | 6 | 0.6772 | 0.5071 | Lorenzo | previous submission (commit cb0bf8f): mean of the EMA snapshots at groups 205-328 (epochs 2.5-4); official step-by-step scorer, int8: 0.67715 (t0 0.6724, t1 0.6819), wp_all 0.50711; ~1.25x baseline per-step time; test 0.65007 |
| **gru128_aux1.0, avg** | GRU 2x128 + auxiliary head (training only) | weighted MSE + 1.0 x auxiliary MSE on upcoming order-book changes, EMA 0.999 + snapshot averaging | 6 | **0.6799** | **0.5094** | Lorenzo | previous submission (commit f21ee28): same recipe as gru128_e6_ema_snap (mean of the EMA weights at groups 369-492); official step-by-step scorer, int8: 0.67967 (t0 0.6751, t1 0.6843), wp_all 0.50931; ~0.86x baseline per-step time; test 0.65138 |
| gru128_hawkes, avg | GRU 2x128 + Hawkes-style event features (40 inputs) | weighted MSE, EMA 0.999 + snapshot averaging | 6 | 0.6800 | 0.5104 | Lorenzo | previous submission (commit cd725fc): gru128_e6_ema_snap recipe (mean of the EMA weights at groups 369-492); official step-by-step scorer, int8: 0.67989 (t0 0.6755, t1 0.6842), wp_all 0.51033; ~1.3x baseline per-step time; test 0.65084 |
| **gru128_e6_ema_snap_trainval, avg** | GRU 2x128, weight-averaging recipe | weighted MSE, EMA 0.999 + snapshot averaging | 6 | (0.6850) | (0.5237) | Lorenzo | test 0.65257; gru128_e6_ema_snap trained on train + validation (`--with_valid`, 18% more data); snapshots every 48 groups (half an epoch of 96 groups), mean of the last 4 EMA snapshots (groups 432-576); validation scores are in-sample, a sanity check only; ~0.84x baseline per-step time |
| gru128_hawkes (local rerun), avg | GRU 2x128 + Hawkes-style event features (40 inputs) | weighted MSE, EMA 0.999 + snapshot averaging | 6 | 0.6789 | 0.5098 | Leonardo | gru128_hawkes retrained in the Lightning pipeline on the M1 Max; same-machine reference for the event-clock runs |
| gru128_evfeat, avg | gru128_hawkes + two-sided event group + event-clock price averages (4/32/256 events) | weighted MSE, EMA 0.999 + snapshot averaging | 6 | 0.6776 | 0.5081 | Leonardo | negative (-0.0014 vs the local reference); official int8 0.67753 (t0 0.6723, t1 0.6827), wp_all 0.50798; ~1.5x baseline per-step time |
| gru128_twoclock, avg | gru128_evfeat + slow GRU 1x128 updated only on two-sided events | weighted MSE, EMA 0.999 + snapshot averaging | 6 | 0.6769 | 0.5072 | Leonardo | negative (-0.0021 vs the local reference); official int8 0.67678 (t0 0.6723, t1 0.6812), wp_all 0.50713; ~1.7x baseline per-step time (two graphs) |
| ensemble | mean of gru128_mse, gru128_diff, gru256_mse | | | 0.6791 | 0.5090 | Lorenzo | only +0.0015 over best member: targets are noise-limited, so distillation has little to recover |

## Ablations (300-sequence validation subset, fp16 eval, final epoch)

| Run | Change vs gru128_mse | wp_mask | wp_all |
|---|---|---:|---:|
| gru128_mse | (reference) | 0.6657 | 0.4978 |
| gru128_corr | loss = negative batch weighted Pearson | 0.6513 | 0.4837 |
| gru128_diff | + one-step difference features (224 inputs) | 0.6656 | 0.4960 |
| gru128_c2000_b64 | TBPTT chunk 2000, batch 64, EMA (3 ep) | 0.6659 | 0.4979 |
| gru128_drop_e6 | dropout 0.15 between layers, EMA (6 ep) | 0.6668 | 0.5012 |
| gru128_e6_ema | EMA 0.999, 6 epochs | 0.6671 | 0.5011 |

Other checks (gru128_e6_ema, 300 validation sequences): accuracy does not
degrade early in sequences, and even an oracle per-sequence rescaling of the
predictions would add only +0.008, so calibration is already good.

## Inference cost

Single-step latency is bound by streaming weights from memory, so it scales
with parameter count (2x128 GRU = 192k params ~ baseline cost; 2x192 ~ 1.8x;
2x256 ~ 2.6x). int8 dynamic quantization of the MatMul-based cell export
cuts weight traffic 4x: int8 2x192 ~ 1.0x baseline, int8 2x256 ~ 1.3x.

int8 accuracy check (official step-by-step semantics, `src/score_parallel.py`,
first 200 validation sequences, gru128_mse): fp32 0.68694 vs int8 0.68710 WP
-- quantization costs nothing measurable.

## Weight averaging across training

`train.py --snapshot_every 41` saves raw and EMA weights every half epoch;
`average.py` averages snapshots of one run. Same recipe and seed as
gru128_e6_ema, retrained with snapshots (gru128_e6_ema_snap). Full validation,
fp32 GPU evaluator:

| Weights | wp_mask | wp_all |
|---|---:|---:|
| final EMA (last.pt) | 0.67818 | 0.50569 |
| raw, last 2 snapshots | 0.67778 | 0.50491 |
| EMA, last 2 snapshots | 0.67838 | 0.50599 |
| raw, last 4 snapshots | 0.67827 | 0.50579 |
| **EMA, last 4 snapshots** | **0.67854** | **0.50656** |
| raw, last 6 snapshots | 0.67828 | 0.50677 |
| EMA, last 6 snapshots | 0.67832 | 0.50654 |
| raw, last 8 snapshots | 0.67802 | 0.50642 |
| EMA, last 8 snapshots | 0.67782 | 0.50630 |

Averaging adds +0.0004 (mask) / +0.0009 (all rows) over the final EMA weights
of the same run: small, consistent, and free at inference. The retrained run's
final EMA (0.6782) also differs from the original run (0.6774) by run-to-run
GPU nondeterminism, so of the +0.0012 gain over the previous submission, only
the within-run part is attributable to averaging.

## Running within-sequence normalization (`--norm_tau`)

Motivation: the test score (0.65155) is below validation (0.6785), which
suggests the test period differs. The model also receives each feature as a
causal z-score against running per-sequence statistics: exact cumulative
mean/variance for the first tau rows, then an exponential window of ~tau
rows. The statistics are recurrent state, computed inside the ONNX graph
(235k parameters vs 192k). Same recipe as the previous submission (6 epochs,
EMA 0.999, half-epoch snapshots). Full validation, fp32 GPU evaluator:

| Model | EMA snapshots averaged | wp_mask | wp_all |
|---|---|---:|---:|
| no normalization (previous submission) | last 4 (epochs 4.5-6) | 0.67854 | 0.50656 |
| no normalization | groups 205-328 (epochs 2.5-4) | 0.67634 | 0.50491 |
| tau 1000 | last 4 | 0.67712 | 0.50427 |
| **tau 1000 (submitted, test 0.65007)** | **groups 205-328** | **0.67715** | **0.50715** |
| tau 5000 | last 4 | 0.67559 | 0.50334 |
| tau 5000 | groups 205-328 | 0.67620 | 0.50526 |

The normalized models learn faster (subset WP 0.631 vs 0.606 after half an
epoch) but start to overfit after ~3.5 epochs, so their best weights are the
mid-training snapshots (window chosen on validation). On validation,
normalization is neutral: at equal snapshot windows it gains +0.0008 (mask)
/ +0.0022 (all rows), but it is 0.0014 below the previous submission on the
mask. Whether it is more robust to a shift in the test period can only be
measured on the leaderboard.

Cost: int8 per-step time ~1.2-1.3x the baseline on an idle core (~30 min
projected for the test set on this laptop vs ~24 min for the baseline); the
27 extra graph nodes for the statistics add ~10 us/row of ONNX Runtime
overhead.

## Auxiliary targets: predicting upcoming order-book changes (`--aux_weight`)

Idea borrowed from forecasting models such as Timestral, without the model:
during training, a second linear head on the top GRU layer also predicts how
the order book will move next, as an extra loss. The rows of a sequence are all
in the training data, so these targets are free. The head is
dropped at export, so the submitted graph, its size and its latency are
unchanged.

Auxiliary targets, at every row t: for each of the first 44 input features and
h in (10, 100), the mean of x[t+1..t+h] minus x[t], divided by its standard
deviation on 64 training sequences (88 outputs). Rows whose window runs past the
end of the sequence are masked out of the loss. Loss = weighted MSE on
(t0, t1) + aux_weight x mean MSE on the auxiliary targets. Everything else is
the gru128_e6_ema_snap recipe (6 epochs, EMA 0.999, snapshots every 41 groups,
average of the last 4 EMA snapshots).

| Run | aux_weight | wp_mask | wp_all |
|---|---:|---:|---:|
| gru128_e6_ema_snap, avg (reference, test 0.65155) | 0 | 0.6785 | 0.5066 |
| gru128_aux0.3, avg | 0.3 | 0.6787 | 0.5083 |
| **gru128_aux1.0, avg** (test 0.65138) | 1.0 | **0.6799** | **0.5094** |

On the 300-sequence subset, aux 1.0 was ahead of the reference at every
evaluation from epoch 2 on (final EMA 0.6700 vs 0.6658). The gain is small
(+0.0014 wp_mask, +0.0028 wp_all), which is about the size of the test/validation
noise, but it is the first change that improves both metrics. By rows until the
target changes (`runs/viz_aux/large_moves_report.html`, section 7), the gain is
spread over the bins: +0.003 within 1-10 rows of the change and roughly flat at
10-1,000 rows. The largest relative gain is on t0 1,000+ rows ahead
(0.175 -> 0.336), but that bin holds only 0.5% of the scored rows. Each run
took about 40 minutes (two in parallel on the laptop GPU).

## Hawkes-style event features (`--hawkes`)

The test set scored the auxiliary-target submission at 0.65138, against 0.65155
for weight averaging alone. So this feature goes on top of plain weight averaging.

Observation on 20 validation sequences: the targets change **only** on rows
where i0 price-like columns change (probability 0 otherwise). Given that the
bid and ask price blocks both move, t0 changes with probability 0.37. When only
one side moves (about 1% of rows each), it never changes. The 22 i0 price
columns split cleanly into two blocks of 11 (columns 0-10 and 11-21) that change
independently: the two sides of the book.

Features (`hawkes_features` in `src/common.py`). There are 10 event groups:
bid price, ask price, bid volume, ask volume and trades, for each of i0 and i1.
a0-a7 change on every row and are left out. A group has an event when any of its
columns differs from the previous row. Values are rounded to float16 first, in
training and inside the ONNX graph, so float32 test inputs give the same events
as the fp16 training cache. Per group, the inputs are:

- three decaying event rates, r = c r + (1 - c) e with c = 1 - 1/tau, for tau 10/100/1000 rows;
- log1p(rows since the last event) / 4.

That makes 40 inputs on top of the 112 raw ones. They are carried as recurrent
state (`prev`, `hsince`, `hrate`) and computed in closed form over training
chunks. fp32 ONNX/torch parity is 8e-7.

Full validation, same recipe as gru128_e6_ema_snap (6 epochs, EMA 0.999,
average of the last 4 EMA snapshots):

| Run | wp_mask | wp_all |
|---|---:|---:|
| gru128_e6_ema_snap, avg (seed 0, test 0.65155) | 0.6785 | 0.5066 |
| gru128_e6_ema_snap_seed1, avg (same recipe, seed 1) | 0.6776 | 0.5072 |
| **gru128_hawkes, avg** (test 0.65084) | **0.6800** | **0.5104** |

The gain over the mean of the two reference seeds is +0.0019 wp_mask and +0.0035
wp_all. The seed spread is about 0.001. By rows until the target changes
(`runs/viz_hawkes/large_moves_report.html`, section 7), every bin gains a little
(t0: 1-10 rows 0.840 -> 0.841, 10-50 0.701 -> 0.704, 200-1000 0.232 -> 0.233 on
scored rows; somewhat more on all rows). The long plateaus are not fixed.
Latency: ~1.3x baseline per step, interleaved with the baseline (45-49 vs 35-44
us), about 30 min on test. The run took 31 min alongside the seed-1 run.

## Final fit on train + validation (`--with_valid`)

Test scores so far: 0.64965 (EMA), **0.65155** (weight averaging), 0.65007
(tau normalization), 0.65138 (aux targets), 0.65084 (Hawkes). Validation gains
of +0.001-0.002 have not carried over to test. So the next submission retrains
the best test model (weight averaging) on train + validation: 12,480 sequences
instead of 10,607 (+18%).

The recipe is unchanged, except that the snapshot interval goes from 41 to 48
groups so snapshots stay half an epoch apart (96 groups per epoch instead of 82).
The submission is the mean of the last 4 EMA snapshots (epochs 4.5-6), as before.
Training took 21 min.

There is no held-out set left, so validation scores are in-sample: 0.6850
wp_mask / 0.5237 wp_all (official int8 0.68500), vs 0.6785 / 0.5066 out of
sample for the same recipe trained on train only. The small gap suggests the
model does not memorize sequences. Only the test score can tell whether the
extra data helps.

**Test: 0.65257**, the best so far (+0.0010 over the same recipe on train only).
More data is the only change so far that has improved the test score.

### Ensembles (one ONNX graph, mean of the members' predictions)

Train-only members, full validation (out of sample):

| Ensemble | wp_mask | wp_all |
|---|---:|---:|
| weight averaging, seed 0 (single model) | 0.67854 | 0.50656 |
| seed 0 + seed 1 | 0.67986 | 0.51011 |
| seed 0 + aux 1.0 | **0.68158** | 0.51197 |
| seed 0 + Hawkes | 0.68109 | 0.51200 |
| seed 0 + seed 1 + aux 1.0 | 0.68157 | 0.51274 |

Mixing different recipes gains about twice as much as mixing seeds. A 2-model
2x128 ensemble costs ~1.7x the baseline's per-step time (~40 min on the test
set), within the 60-minute limit; 3 models would be too tight.

Submissions built from train + validation members:

- `submissions/ens2_trainval_seeds`: weight averaging seeds 0 and 1
  (in-sample official 0.68764). **Test: 0.65456**, the best so far: +0.0020
  over seed 0 alone (0.65257), more than the +0.0014 the same kind of
  ensemble gained on validation. Ensembling carries over to test.
- `submissions/ens2_trainval_wavg_aux`: weight averaging seed 0 + aux 1.0
  (both trained on train + validation, weight-averaging recipe). In-sample
  official 0.68667 (t0 0.6828, t1 0.6906), wp_all 0.5261; in-sample scores
  are not comparable with the seeds ensemble (the aux member fits the
  training targets less tightly). On train-only members this pair beat the
  seed pair by +0.0017 on validation. Same per-step time as the seeds
  ensemble (~1.7x baseline, timed interleaved).
  **Test: 0.65519**, the best so far (+0.0006 over the seed pair). The
  validation ranking of the two ensembles held on test.

## Correlation + MSE loss (`--loss mix --mix_weight`)

The metric is a weighted Pearson correlation, which ignores the scale and
offset of the predictions; the training loss is |y|-weighted MSE. Pure batch
correlation loss was tried early (ablation table: 0.6513 vs 0.6657, worse).
The mix adds the weighted MSE back as an anchor: loss = -(batch weighted
Pearson) + k * weighted MSE. Weight-averaging recipe, train only, full
validation, fp32:

| Model | wp_mask | wp_all |
|---|---:|---:|
| MSE (gru128_e6_ema_snap, reference) | 0.67854 | 0.50656 |
| corr + 1.0 MSE (gru128_mix1.0) | **0.67901** | 0.50770 |
| corr + 0.1 MSE (gru128_mix0.1) | 0.67875 | **0.50844** |
| MSE + mix1.0 ensemble | 0.68026 | 0.50985 |
| MSE + aux 1.0 ensemble | 0.68158 | 0.51197 |
| aux 1.0 + mix1.0 ensemble | **0.68171** | **0.51240** |

+0.0005 for a single model, inside seed noise (~0.001), and a member about as
useful in an ensemble as the plain MSE model (aux + mix 0.68171 vs aux + MSE
0.68158). Consistent with the earlier finding that calibration is already
good: the loss was not leaving much on the table.

## Experiment: score by regime (`tools/regime_probe.py`)

Question: validation scores ~0.68 but test ~0.65 for the same models. Is test
from a different period? The sequence ids cannot tell: they are random,
uniform in [0, 2^31) for both train and valid, so there is no time order to
hold out a "recent" slice. Instead, score the train-only weight-averaging model
(test 0.65155) per validation sequence and group sequences by simple
descriptors. Results: `runs/regime_probe/results.json`.

WP by tercile of each descriptor (share of the metric weight in brackets):

| Descriptor | T1 (low) | T2 | T3 (high) |
|---|---|---|---|
| i0 book events / row | 0.642 (29%) | 0.672 (39%) | 0.718 (31%) |
| i0 trade events / row | 0.603 (24%) | 0.651 (41%) | 0.745 (35%) |
| i1 book events / row | 0.436 (39%) | 0.726 (39%) | 0.786 (22%) |
| target changes / row | 0.600 (21%) | 0.654 (39%) | 0.731 (40%) |
| mean abs target | 0.673 (33%) | 0.699 (34%) | 0.664 (33%) |
| a2 mean | 0.732 (29%) | 0.699 (39%) | 0.587 (33%) |
| a3 mean | 0.753 (28%) | 0.708 (37%) | 0.558 (36%) |
| a6 mean | 0.707 (38%) | 0.705 (36%) | 0.586 (27%) |

- The score depends strongly on how active the sequence is: 0.44 when i1
  barely moves, 0.56 in the quietest a3 tercile, 0.75-0.79 in busy sequences.
- Bootstrap over the 1873 validation sequences: std 0.0063 (90% interval
  0.668-0.689). A test set of similar size would land within about +-0.01 of
  validation by composition alone; a 0.03 gap means test is most likely
  quieter on average than validation, not just a different draw.
- Calibration is fine in every regime: the regression slope of target on
  prediction is 0.89-1.00 in all terciles, and predicted means match target
  means. Quiet sequences are not mis-scaled; they carry less information.
  So per-regime rescaling or a regime-specific head has nothing to fix.
- Single sequences vary widely: per-sequence WP has median 0.667, 10th
  percentile 0.30, 90th percentile 0.84.

### Up-weighting the quiet regime (`--quiet_weight`)

If the test set is quieter, more training weight on quiet sequences could
help there. `--quiet_weight 1.0` doubles the MSE weight of chunks whose mean
a3 is above the validation upper tercile (-0.218). Train only, weight-averaging
recipe, full validation:

| Model | wp_mask | quietest a3 tercile | wp_all |
|---|---:|---:|---:|
| MSE (reference) | 0.67851 | 0.5584 | 0.50656 |
| quiet weight 1.0 | **0.67909** | 0.5587 | 0.50951 |
| aux + MSE ensemble | 0.68158 | | 0.51197 |
| aux + mix1.0 ensemble | 0.68171 | | 0.51240 |
| aux + quiet ensemble | **0.68193** | | **0.51347** |

The quiet tercile itself does not improve (0.5584 -> 0.5587); the small overall
gain (+0.0006) is spread over all regimes and is within seed noise. Doubling
the weight of quiet data does not extract more from it, which fits the
calibration result: quiet sequences are limited by information, not by how
much the loss attends to them.

Submissions from these experiments (both members trained on train + validation):

- `submissions/ens2_trainval_aux_mix`: aux 1.0 + corr/MSE mix 1.0. In-sample
  official 0.68709; ~1.5x baseline per-step time. **Test: 0.65559**
  (+0.0004 over aux + MSE).
- `submissions/ens2_trainval_aux_quiet`: aux 1.0 + quiet weight 1.0. In-sample
  official 0.68826; ~1.5-1.6x baseline per-step time. **Test: 0.65606**, the
  best so far (+0.0009 over aux + MSE). Both ran in about 40 min on the
  scorer (organizers' report), so a 2-model 2x128 ensemble uses about 2/3
  of the 60-minute budget.

### Three-model ensemble and a fused export (`export_fused.py`, now `submit.export --fused`)

Validation with train-only members: aux + mix1.0 + quiet = 0.68214 wp_mask /
0.51368 wp_all, vs 0.68193 / 0.51347 for the best pair (aux + quiet).

Exported the usual way (`export.py`, one subgraph per member), the
three-model ensemble takes 1.48x the time of a two-model one: ~59 min on the
scorer given the 40 min measured there for two models. Too close to the limit.

At one row per call, the time goes into per-operation overhead in ONNX
Runtime, not arithmetic (a 2x128 member holds ~192 KB of int8 weights, which
fits in cache). `export_fused.py` exports K plain GRU members as one graph in
which every operation runs once for all members: one input MatMul
[112, K*384], batched recurrent MatMuls [K, 1, 128] @ [K, 128, 384], gates on
[K, 1, 128] tensors, and the head plus the mean folded into one
[K*128, 2] MatMul. State is one [K, 1, 128] tensor per layer. Same maths:
fp32 parity 1.3e-5.

| Export (3 members, int8) | ONNX nodes | per-step time vs 2-model | official score (in-sample) |
|---|---:|---:|---:|
| `export.py` (one subgraph per member) | 366 | 1.36-1.54x | 0.68867 |
| `export_fused.py` | 124 | **1.02-1.15x** | 0.68860 |

(timed interleaved with the baseline and the 2-model `ens2_trainval_aux_quiet`,
3 rounds of 3000 rows.) The fused three-model ensemble costs about as much as
the current two-model archives, ~43 min expected on the scorer.

- `submissions/ens3f_trainval_aux_mix_quiet`: aux 1.0 + mix1.0 + quiet 1.0,
  all on train + validation, fused int8 export. **Test: 0.65644**, the best so
  far (+0.0004 over aux + quiet), scored in about 43 min on the scorer.

### More members in the same time budget

Validation, train-only members (full validation, fp32):

| Ensemble | wp_mask | wp_all |
|---|---:|---:|
| aux + mix + quiet (basis of the 0.65644 submission) | 0.68214 | 0.51368 |
| + weight averaging seed 0 | 0.68203 | 0.51333 |
| + weight averaging seed 1 | 0.68198 | 0.51385 |
| + both seeds | 0.68193 | 0.51354 |
| + Hawkes | **0.68261** | **0.51487** |

Extra plain members add nothing: they are too similar to the ones already in.
The Hawkes model, whose inputs differ, adds +0.0005.

Fused timing with 2x128 members, interleaved with the 3-member archive: 4
members 1.12-1.36x (~53 min expected on the scorer), 5 members ~1.4x (~60
min). Smaller members, timed with random weights (fused int8, relative to the
3 x 2x128 archive): 4 x 2x96 0.80x, 5 x 2x96 0.93x, 4 x 2x80 0.83x,
5 x 2x80 0.85x, 4 x 2x64 0.63x, 4 x 2x112 0.96x.

Size penalty: plain weight averaging at 2x96 scores 0.67783 / 0.50664 vs
0.67854 / 0.50656 at 2x128 (-0.0007, within seed noise).

`export_fused.py` now also fuses Hawkes members: the event features have no
learned parameters, so they are computed once per row for the whole ensemble
and plain members get zero input weights on those columns (fp32 parity
6.9e-6 for aux + mix + quiet + Hawkes).

Composition check, train-only 2x128 members: aux + quiet + Hawkes scores
0.68266 / 0.51512, as good as all four (0.68261 / 0.51487). The corr/MSE
member is redundant once Hawkes is in.

Members retrained at 2x96 on train + validation (weight-averaging recipe,
`--snapshot_every 48`): gru96_aux1.0_trainval, gru96_mix1.0_trainval,
gru96_quiet1.0_trainval, gru96_hawkes_trainval. Timing on an idle machine,
4 interleaved rounds, relative to the 3 x 2x128 archive (43 min on the scorer):

| Fused archive | time vs ens3f | expected on scorer |
|---|---:|---:|
| 3 x 2x96: aux + quiet + Hawkes | 0.98-1.07x | ~44 min |
| 4 x 2x96: aux + mix + quiet + Hawkes | 1.12-1.16x | ~49 min |
| 3 x 2x128: aux + quiet + Hawkes (not kept) | 1.27-1.39x | ~58 min |

The Hawkes features cost about as much as a whole 2x96 member, and a 2x128
Hawkes member is markedly slower than a 2x96 one.

- `submissions/ens3f96_trainval_aux_quiet_hawkes`: in-sample official
  0.68763; same time budget as the
  current best submission. **Test: 0.65619** (-0.0003 vs ens3f).
- `submissions/ens4f96_trainval_aux_mix_quiet_hawkes`: in-sample official
  0.68771; ~49 min expected. **Test: 0.65621** (-0.0002 vs ens3f).

Neither beat the 3 x 2x128 archive. This is what validation predicted once
the size penalty is counted: aux + quiet + Hawkes at 2x128 (0.68266) minus
the 2x96 penalty (~0.0007) gives ~0.6820, slightly below aux + mix + quiet at
2x128 (0.68214). The Hawkes gain was spent on the smaller members. Hawkes at
2x128 would need the per-step time to drop by about 15-20% (58 -> under 50 min).

## Validation vs test: what transfers

Gains over the weight-averaging model (validation 0.67854, train-only
members; test of the same recipe on train + validation 0.65257). For the
2x96 archives, validation is the 2x128 proxy minus the 0.0007 size penalty.

| Submission (train + validation members) | validation gain | test gain |
|---|---:|---:|
| ens2 seeds | +0.0013 | +0.0020 |
| ens2 weight averaging + aux | +0.0030 | +0.0026 |
| ens2 aux + mix | +0.0032 | +0.0030 |
| ens2 aux + quiet | +0.0034 | +0.0035 |
| ens3f aux + mix + quiet | +0.0036 | **+0.0039** |
| ens3f96 aux + quiet + Hawkes (estimated) | +0.0034 | +0.0036 |
| ens4f96 aux + mix + quiet + Hawkes (estimated) | +0.0034 | +0.0036 |
| ens3f aux + quiet + Hawkes, 2x128 (faster fused export) | +0.0041 | **+0.0045** |

For ensembles, validation gains carry over to test about one for one
(residual ~0.0003), and the validation ranking held within ~0.0003.

Single train-only models transferred worse: aux (+0.0014 on validation, -0.0002
on test) and Hawkes (+0.0015, -0.0007) did not hold up, while EMA only
(-0.0011, -0.0019) and tau normalization (-0.0014, -0.0015) did. A single
model's score carries ~0.001 of seed noise, the same size as those gains.
The same aux and Hawkes recipes did transfer as ensemble members. Decide on
ensemble-level validation comparisons, not on single runs.

The whole ensemble route so far is worth +0.0039 on test, and each further
step has added +0.0003-0.0005. Reaching 0.67 needs about +0.014 more, so it
cannot come from adding members alone.

### The organizers' baseline on test

The baseline archive scored **0.59353** on test (validation 0.6171) and ran in
28 min 17 s on the scorer. Its drop from validation to test (0.0236) is close
to ours, and as a ratio it is nearly the same:

| Model (train-only unless noted) | validation | test | drop | test / validation |
|---|---:|---:|---:|---:|
| baseline (organizers) | 0.6171 | 0.59353 | 0.0236 | 0.962 |
| EMA only | 0.67743 | 0.64965 | 0.0278 | 0.959 |
| weight averaging | 0.67854 | 0.65155 | 0.0270 | 0.960 |
| aux targets | 0.67967 | 0.65138 | 0.0283 | 0.958 |
| Hawkes | 0.67989 | 0.65084 | 0.0291 | 0.957 |
| ens3f aux + mix + quiet (train + validation members; train-only validation) | 0.68214 | 0.65644 | 0.0257 | 0.962 |

The test period is harder for every model, by about 4% of the score. At most
~0.001-0.002 of our drop is specific to our models (the train-only singles
keep 95.7-96.0% against the baseline's 96.2%), so robustness to the shift can
not close the gap to the leaderboard. At the same ratio, a test score of 0.67
corresponds to ~0.696 on our validation, ~0.014 above our best ensemble.

Scorer timing: ens3f (43 min) costs 1.52x the baseline on the scorer, so the
60-minute limit is ~2.1x the baseline.

## Faster fused export: Hawkes at 2x128 within the budget

Goal: fit aux + quiet + Hawkes with 2x128 members (validation 0.68266 on
train-only members, vs 0.68214 for the 0.65644 submission) inside the
60-minute limit. With the previous export it took 1.27-1.39x the time of the
43-minute archive (~58 min).

Where the time goes (ORT profiler, `export_fused.py` int8 graphs after ORT's
own optimizations): the 2x128 aux + quiet + Hawkes graph had 69 nodes, the
plain 3-member graph 36. The Hawkes features alone took 33 nodes (Unsqueeze,
Gather, Tile, Concat and Cast chains from the torch trace). Microbenchmarks on
this laptop: ~0.4-0.5 us per graph node, ~2 us per extra state input/output
pair, and the int8 MatMuls are a large share (a single [3, 1, 128] @
[3, 128, 384] MatMul ~14 us above an empty run), so arithmetic matters as
much as node count.

Changes to `export_fused.py` (same maths; fp32 parity with the torch members
<= 1.8e-6 on 2 x 2000 validation rows, for plain, Hawkes and 2x96 sets):

- Hawkes features rewritten for one row in 15 nodes: event per group =
  "fewer than size_g columns equal" (Equal, Cast, MatMul by the 0/1 group
  matrix, Greater); since and rate as elementwise updates; the rate's tiling
  over the three time scales folded into one MatMul with the decay constants.
  The state prev now holds the previous row already rounded to float16, so the
  graph rounds only the new row (model.json `prev_f16`; solution.py rounds
  the first row on reset).
- The recurrent biases of the r and z gates are folded into layer 0's input
  bias, which ORT fuses into the int8 MatMul.
- The features input is [1, F] instead of [1, 1, F] (one Reshape fewer);
  solution.py reads the input shape from the graph, so older archives are
  unchanged (checked: identical output with the old and new template).
- The two Hawkes MatMuls are excluded from int8 quantization: per-tensor int8
  would distort the 0.001 decay increment of the slowest rate by ~20%.

Result: 69 -> 50 nodes for aux + quiet + Hawkes (36 -> 34 plain). Official
step-by-step score on the first 200 validation sequences: new int8 0.6980946,
old int8 0.6980937, new fp32 0.6981456 (int8 costs 0.00005, as before).

Tried and dropped (measured slower or not faster, interleaved timing):

| Variant | aux + mix + quiet | aux + quiet + Hawkes |
|---|---:|---:|
| previous export | 72.4 us | 95.0 us |
| new export (kept) | 70.9 us | 84.6 us |
| + all state packed into one [1, S] tensor | ~71 us | 85.5 us |
| + 4H gate layout, layer 0 (zero-padded blocks, fewer nodes) | ~78 us | ~98 us |
| + 4H gate layout, all layers | ~95 us | ~108 us |

(laptop under GPU-eval load, 4 rounds each; only the ranking matters here).
Block-diagonal 2-D weights (pre-packed by ORT, 3x the multiply-adds) and one
2-D MatMul per member were also slower than the batched 3-D MatMuls on random
weights.

On an idle laptop, 6 interleaved rounds against the 43-minute archive:

| Archive | us / row | vs ens3f | expected on scorer |
|---|---:|---:|---:|
| ens3f_trainval_aux_mix_quiet (test 0.65644, 43 min measured) | 60.2-65.1 | 1.00x | 43 min |
| ens3f96_trainval_aux_quiet_hawkes (test 0.65619) | 63.5-72.9 | 1.02-1.12x | ~45 min |
| **ens3f_trainval_aux_quiet_hawkes** (new export) | 73.4-75.8 | 1.16-1.24x | ~50-53 min |

- `submissions/ens3f_trainval_aux_quiet_hawkes`: aux 1.0 + quiet 1.0 +
  Hawkes, 2x128, all on train + validation, new fused int8 export. In-sample
  official 0.68922 (t0 0.6855, t1 0.6929), wp_all 0.5299 (vs 0.68860 for the
  0.65644 archive and 0.68763 for ens3f96). Expected test from validation,
  with the one-for-one transfer of ensemble gains: about +0.0005 over 0.65644.
  Time margin: ~7-10 min under the limit.

## Weight soups: branches of one run, weights averaged (`train.py --init`)

Idea: ensembling transfers to test, but each member costs inference time.
Branches trained from a shared snapshot may stay in one basin, so their
weights could be averaged into a single model at the cost of one (a "model
soup"). `--init <snapshot>` loads the raw and EMA weights of a snapshot and
resumes at its group on the same cosine schedule, with a fresh optimizer and a
100-step LR re-warmup; `--seed` changes the data order. Each branch then takes
the usual mean of its last 4 EMA snapshots. Base: gru128_e6_ema_snap (weight
averaging, train only); two branches per branch point (seeds 1, 2). Full
validation, fp32:

| Model | from epoch 3 | from epoch 1 |
|---|---:|---:|
| original run (reference) | 0.67854 | 0.67854 |
| branch seed 1 | 0.67798 | 0.67762 |
| branch seed 2 | 0.67799 | 0.67783 |
| soup: weights of original + 2 branches averaged | 0.67824 | 0.67734 |
| ensemble: predictions of original + 2 branches averaged | 0.67844 | 0.67920 |
| (for comparison) ensemble of 2 independent seeds | 0.67986 | |

Negative. Branches from epoch 3 stay close enough to average, but they are
too alike to gain anything: even their prediction ensemble scores no better
than the original. Branches from epoch 1 diverge enough to ensemble (+0.0007),
but then their weights no longer average (the soup is below every member). A
6-epoch run has no branch point that gets both. Free variance reduction at
inference stays limited to averaging snapshots along one run.

## Experiment: analytical order-book models (`tools/analytical_probe.py`)

Question: can a closed-form market-microstructure model, as a cheap extra
ensemble member (a few graph nodes), add something the GRU misses? Candidates:
queue-imbalance models (Cont-de Larrard: with equal arrival and depletion rates,
P(next mid move up) = q_bid / (q_bid + q_ask)), Stoikov's micro-price (a Markov
chain on imbalance and spread states), and a filtered imbalance. MCMC was ruled
out for inference (90 us per row budget); for offline fitting, any such model
ends up as a cheap recursive filter at inference anyway.

First finding: the i0 volume columns are transformed and mixed, not clean
levels. On 200 training sequences no single column correlates with the targets
above |WP| 0.15, columns of the same side carry opposite signs, and the best
bid-minus-ask column pair reaches only WP 0.09. So the imbalance direction is
fitted (|y|-weighted least squares on the 22 volume columns) instead of read
off the best level.

Fitted on 300 training sequences (746k rows), full validation, scored rows:

| Model | alone | blended with GRU | blend gain | corr. with GRU |
|---|---:|---:|---:|---:|
| GRU ensemble, train-only aux + mix + quiet (reference) | 0.68212 | | | |
| M1 linear imbalance | 0.4334 | 0.68209 | -0.00003 | 0.61 |
| M2 tanh(c M1), gambler's-ruin shape | 0.4379 | 0.68202 | -0.00010 | 0.60 |
| M3 micro-price table (20 imbalance x 5 a6 buckets) | 0.4253 | 0.68215 | +0.00003 | 0.59 |
| M4 imbalance + 10/100-row volume averages | 0.4768 | 0.68206 | -0.00006 | 0.68 |

(blend weight per target fitted on even sequences, scored on odd, and the
other way round.)

The current book imbalance alone is a strong signal (WP 0.43-0.48, about
70% of the organizers' baseline GRU at 0.617), but the GRU already contains
all of it: no blend gains more than 0.0001, far below the 0.0005 that would
justify a member. The GRU's 0.20 lead over the best analytical model comes
from the sequence's history (events, trades, a0-a7), which these models
leave out. Same conclusion as the tree probe: the remaining gap is not in
features a closed-form model can supply.

## Experiment: how much signal is left? (`tools/signal_probe.py`)

Model: the weight-averaging GRU trained on train only (test 0.65155), so all
validation rows are out of sample for it. Results: `runs/signal_probe/results.json`
(44 min). Needs `lightgbm` (installed in the dev env only, not used by the submission).

**Residual probe.** Sample: 100 scored rows per validation sequence at steps
>= 1,000. Gradient-boosted trees (|y|-weighted) were fitted on 50% of the
sequences, early-stopped on 15% and scored on the other 35% (65,596 rows). The
hand-made features (493): raw row, deviations from the 10/100/1000-row means,
Hawkes event features, activity levels and position in the sequence.

| Predictor (held-out sequences) | WP |
|---|---:|
| GRU prediction as is | 0.7276 |
| A: trees on the GRU prediction only (recalibration) | 0.7245 |
| B: trees on the GRU prediction + features | 0.7300 |
| C: trees on the features only | 0.7032 |
| mean of GRU and C | 0.7277 |

(WP is higher than the 0.678 on the full mask because of the sampled rows.)
B - A = +0.0056 +- 0.0011 (bootstrap over sequences). Measured against the raw
GRU, B gains only +0.0024. Trees on hand-made features reach 0.703 without the
GRU, and averaging them with it adds nothing (0.7277). Their signal is already
inside the GRU. The leftover the trees find comes mainly from i0 price (14% of
B's gain), i0 volume (12%) and i1 volume (6%) features. Conclusion: little
signal is left in these inputs. The remaining gap is of the same size as the
validation gains that did not carry over to test.

**Group ablation.** Permutation: each group is taken from another sequence, and
the GRU is scored on full validation (reference 0.6785). Drop-group: model C
refitted without the group's features (reference 0.7032).

| Group | GRU, permuted | drop | trees C, without group | drop |
|---|---:|---:|---:|---:|
| i0 volume | 0.5594 | -0.119 | 0.6693 | -0.034 |
| a0-a7 | 0.6380 | -0.041 | 0.7028 | -0.000 |
| i0 price | 0.6426 | -0.036 | 0.6901 | -0.013 |
| i1 trades | 0.6550 | -0.024 | 0.6983 | -0.005 |
| i0 trades | 0.6572 | -0.021 | 0.6920 | -0.011 |
| i1 volume | 0.6744 | -0.004 | 0.7026 | -0.001 |
| i1 price | 0.6767 | -0.002 | 0.7031 | -0.000 |

i0's book volumes carry most of the signal (the queue sizes behind imbalance).
i1 matters only through its trades. Its prices are nearly useless. The GRU
relies on a0-a7 (-0.041), but the trees do not need them: the same information
is also available from other columns.

**Lead-lag.** Price proxy per instrument: the first principal component of
one-row price-column changes (70% / 54% of the variance for i0 / i1), on 300
sequences. The cross-correlation of i1 and i0 moves is below 0.003 in absolute
value at every lag from -20 to +20 rows. The largest values (-0.003) are at i1
leading by 1-2 rows. There is no usable price lead-lag at row resolution. Past
moves predict the targets weakly: WP of past i0 moves is at most 0.09 (t0) and
0.10 (t1), with opposite signs for the two targets. For past i1 moves it is at
most 0.05.

## Model-size test: GRU 3x512 (not submittable)

Question: is the 2x128 network too small to capture the large, persistent
target moves? Same recipe, data and seed as the previous submission (6 epochs,
EMA 0.999, half-epoch snapshots, mean of the last 4 EMA snapshots), with
3 layers x 512 units: 4.1M parameters (21x), about 81 min of training. Far too
slow for the 1-CPU scorer; trained only to measure. Full validation, fp32:

| Model | params | wp_mask | wp_all |
|---|---:|---:|---:|
| GRU 2x128 (previous submission) | 192k | **0.67854** | **0.50656** |
| GRU 3x512, last 4 EMA snapshots | 4.1M | 0.67753 | 0.50510 |
| GRU 3x512, last 6 EMA snapshots | 4.1M | 0.67753 | 0.50497 |
| GRU 3x512, final EMA | 4.1M | 0.67726 | 0.50457 |

WP by rows until the target value next changes (`visualize.py` section 7),
scored rows, 2x128 / 3x512:

| rows until change | t0 | t1 |
|---|---|---|
| 1-10 | 0.840 / 0.839 | 0.846 / 0.845 |
| 10-50 | 0.701 / 0.700 | 0.710 / 0.708 |
| 50-200 | 0.404 / 0.399 | 0.421 / 0.422 |
| 200-1000 | 0.232 / 0.234 | 0.239 / 0.235 |
| 1000+ (~18k rows, noisy) | 0.175 / 0.212 | 0.296 / 0.270 |

The larger network matches the 2x128 model in every bin, including the long
plateaus far from the next target change, and is slightly lower overall.
Together with the 2x256 result (+0.001) and the small ensemble gain, this rules
out model size as the bottleneck: accuracy is limited by how much information
about the coming move is in the data, which drops sharply with the distance
to the move.

## Experiment: Timestral-209M (Mistral AI) out of the box

`src/timestral_eval.py`, run in a separate `timestral` env (torch 2.6 +
`timestral` 1.0.0 from github.com/mistralai/timestral + pyarrow), weights
`mistralai/Timestral-209M` (209.3M parameters, fp32). Not a submission.

Timestral is a zero-shot forecaster of a series' own future, so it is used the
only causal way the task allows: at sampled rows, it forecasts the next 256
rows of the 22 i0 price-like features from the sequence's own past 2,048 rows.
The targets cannot be its context (never available at inference; past targets
already contain future price moves), and training sequences cannot be the
history of a validation sequence. Forecast changes (mean predicted level over
the next 8/32/128/256 rows minus the current level, 88 features) go through a
|target|-weighted ridge readout fitted on training rows, the only use of the
training data. Sample: 1,600 training rows (400 sequences x 4) and 2,400 scored
validation rows (600 sequences x 4, steps >= 2,048); about 0.8 s per forecast on
the 4 GB laptop GPU (batch 8; larger batches do not fit), 54 min in total.

GWP on the same 2,400 validation rows (bootstrap std over sequences ~0.018):

| Predictor | ridge lambda 10 (default) | best lambda (1000, chosen on validation) |
|---|---:|---:|
| **GRU 2x128 (previous submission)** | **0.733** | - |
| Timestral-209M forecasts + linear readout | 0.242 | 0.355 |
| past-only momentum features + linear readout (control) | 0.154 | 0.256 |
| Timestral + momentum + linear readout | 0.188 | 0.313 |
| best single Timestral feature (picked on train) | 0.241 | - |

(The GRU scores higher here than on the full mask, 0.678, because of the
sample: steps >= 2,048 and 4 rows per sequence.)

Out of the box, Timestral's forecasts contain some signal about the coming
move (better than simple momentum), but even with an optimistic readout they
reach under half of the GRU's GWP. A general forecaster sees only the price
path, not the order-book state that the task-trained GRU learns to read, and
its inference cost (0.8 s per forecast on a GPU vs ~40 us per row on one CPU
core for the GRU) rules it out for the submission's 90 us-per-row budget.


## Event clock: two-sided event features and a two-clock model (trained on both machines: no gain)

Motivation: the targets change only on two-sided i0 price events (rows where the
bid and ask price blocks both change, ~29% of rows), and WP is weakest far from
the next target change (0.23 at 200-1,000 rows). A row-clock GRU's memory of the
recent price path fades with every row, including the many rows on which the
targets' clock does not tick. These options give the model that clock
explicitly. All need `--hawkes`:

- `--both_event`: the two-sided event as an 11th event group (+4 inputs).
- `--event_ema 4 32 256`: for each i0 price column and time scale (in two-sided
  events), x - m, where m is an average that moves only on two-sided events.
  Each input is divided by its RMS on 64 training sequences (+66 inputs). It is
  computed on float16-rounded values like the events. Over training chunks it
  runs as a parallel scan of d_t = (1 - a e_t)(d_(t-1) + x_t - x_(t-1)).
- `--slow_hidden N`: the two-clock model. A second GRU updates only on
  two-sided event rows, from the inputs, the fast GRU's output and log1p(rows
  since the previous event) / 4, and holds its state in between. The head
  reads both GRUs. Training packs each sequence's event rows into a
  variable-length batch (cuDNN). The export adds `model_fast.onnx` (no slow
  GRU, state passed through), which solution.py runs on rows without a
  two-sided event. A raw-byte comparison of the two price blocks catches every
  event the graph sees.

Checks, on synthetic sequences with the measured event rates (random weights,
CPU; the macOS checkout has no data and no GPU):

- Existing configurations (Hawkes, diff + running norm, plain) give
  bit-identical torch and ONNX outputs before and after the change.
- Chunk invariance: one call, 1,000-row chunks, odd chunks and row-by-row
  agree to <= 4.4e-6, including chunks without any two-sided event.
- fp32 ONNX vs torch: <= 4.2e-6. The two-graph solution equals the single graph
  exactly and runs the full graph on every two-sided event row.
- int8 vs fp32: correlation >= 0.9995, the same order as the shipped Hawkes
  config's int8 error under the same test. Confirm on real data with
  `score_parallel.py` (fp32 vs int8) before submitting.
- Not checked here: CUDA training (fp16 autocast with packed sequences) and
  `ema_scale` on the real cache.

Latency, int8, M1 Pro, one thread, best of 7-9 interleaved repeats, two runs
(synthetic rows with 26% two-sided events). This machine puts the current
submission at 1.5x the baseline, against ~1.3x on the Linux laptop, so
re-measure there with `time_solution.py` before submitting:

| Model | params | x baseline |
|---|---:|---:|
| current submission (2x128 + Hawkes) | 208k | 1.49-1.51 |
| A: 2x128 + both_event + event_ema 4 32 256 | 234k | 1.78-1.83 |
| B: A + slow 1x128 (two graphs) | 419k | 2.09-2.13 |
| B, single graph | 419k | 2.39-2.44 |
| C: 1x128 + slow 1x128 + event features (two graphs) | 320k | 1.64-1.76 |
| D: A + slow 2x128 (two graphs) | 519k | 2.22-2.27 |

Of B's +19 us per row for running the slow GRU, the second graph keeps only the
share on event rows. B's fast graph alone costs ~3 us more than A (more state
I/O, wider head). The event features add 17 graph nodes, most of A's
+9 us.

Planned runs, gru128_hawkes recipe (6 epochs, EMA 0.999, `--snapshot_every 41`,
mean of the last 4 EMA snapshots), compared with gru128_hawkes (0.6800 /
0.5104) and the ~0.001 seed spread, and per bin of rows until the target changes
(`visualize.py` section 7), where an effect should show if there is one:

```bash
python train.py experiment=gru128_evfeat
python train.py experiment=gru128_twoclock
```

If the two-clock model helps but B is too slow on the scorer, C
(`model.layers=1 model.slow_hidden=128`) is the cheaper variant.

### Results (run by Lorenzo on the RTX 3050 Ti laptop, 4 GB)

Both planned runs ran as written, with the default batch of 128 and no
out-of-memory errors: the event-feature model uses ~2.8 GB of GPU memory and
trains in 17 min, the two-clock model in 39 min. The only fix needed was a
missing `ema_scale` import in `train.py` (so `--event_ema` had never run on
real data). Train only, mean of the last
4 EMA snapshots, full validation, fp32:

| Model | wp_mask | wp_all |
|---|---:|---:|
| plain weight averaging (gru128_e6_ema_snap) | 0.67854 | 0.50656 |
| Hawkes (gru128_hawkes) | **0.67996** | **0.51036** |
| A: Hawkes + both_event + event_ema 4 32 256 (gru128_evfeat) | 0.67733 | 0.50776 |
| B: A + slow GRU 1x128 (gru128_twoclock) | 0.67628 | 0.50732 |

As a fourth member of the train-only aux + mix + quiet ensemble (0.68214 /
0.51368):

| Fourth member | wp_mask | wp_all |
|---|---:|---:|
| Hawkes | **0.68261** | 0.51487 |
| A (evfeat) | 0.68243 | 0.51493 |
| B (twoclock) | 0.68239 | **0.51509** |

and aux + quiet + A scores 0.68230 / 0.51505 vs 0.68266 / 0.51512 for
aux + quiet + Hawkes.

WP by rows until the target value next changes (scored rows; t0 row counts
1.69M, 936k, 622k, 265k, 17k):

| Model | t0: 1-10 | 10-50 | 50-200 | 200-1000 | 1000+ | t1: 1-10 | 10-50 | 50-200 | 200-1000 | 1000+ |
|---|---|---|---|---|---|---|---|---|---|---|
| plain | 0.840 | 0.701 | 0.404 | 0.232 | 0.175 | 0.846 | 0.710 | 0.421 | 0.239 | 0.296 |
| Hawkes | 0.841 | 0.704 | 0.406 | 0.233 | 0.172 | 0.847 | 0.710 | 0.422 | 0.242 | 0.303 |
| A (evfeat) | 0.840 | 0.700 | 0.400 | 0.224 | 0.108 | 0.846 | 0.709 | 0.420 | 0.239 | 0.227 |
| B (twoclock) | 0.838 | 0.699 | 0.402 | 0.229 | 0.157 | 0.845 | 0.708 | 0.420 | 0.232 | 0.107 |

Negative. Neither variant improves the long stretches before a target change
that they were designed for: in the 200-1000 bin they match or trail the plain
model, and the 1000+ bin (17k rows, noisy) is worse. Overall both score below
the Hawkes model they extend, by 0.0026 and 0.0037, more than the ~0.001 seed
spread. The row-clock GRU with Hawkes features already holds what the event
clock offers; the low scores far from a change look like missing information,
not fading memory (the same picture as the 3x512 model test).

Inference, int8 `export.py`, single model, interleaved with the 43-minute
archive (ens3f_trainval_aux_mix_quiet = 1.00x): Hawkes 0.75x, A 0.90x,
B 1.05x (two graphs; `check_submission.py` int8 deviation 8.1e-2, as for the
other int8 exports). Official step-by-step score of A on 200 validation
sequences: fp32 0.68948, int8 0.68946. Neither is submitted: both are slower
and score lower than the Hawkes member they would replace, and `export_fused.py`
does not support these options.

### Results (run by Leonardo on the M1 Max CPU, Lightning pipeline)

`python train.py experiment=gru128_evfeat` (2026-11-01 ~20:30 to 2026-11-02
00:42, ~4 h) and `experiment=gru128_twoclock` (2026-11-02 00:42 to 12:57,
~12 h), CPU fp32, seed 0, mean of the last 4 EMA snapshots (groups 369-492),
evaluated 2026-11-12. The gru128_hawkes run logged above came from the Linux GPU
(fp16 autocast), so the reference is the same recipe retrained in the Lightning
pipeline on this machine. Full validation, fp32 (`evaluate.py`); official int8
step-by-step score on full validation (`submit.score`); int8 latency relative to
the baseline (`submit.timing`, 3 interleaved rounds of 3,000 rows, this Mac):

| Model | wp_mask | wp_all | official int8 (t0, t1) | int8 wp_all | x baseline |
|---|---:|---:|---:|---:|---:|
| gru128_hawkes, logged (Linux GPU, cd725fc) | 0.6800 | 0.5104 | 0.67989 (0.6755, 0.6842) | 0.51033 | ~1.3 (Linux) |
| gru128_hawkes, rerun here (reference) | 0.67894 | 0.50983 | | | |
| A: gru128_evfeat | 0.67757 | 0.50806 | 0.67753 (0.6723, 0.6827) | 0.50798 | 1.48-1.51 |
| B: gru128_twoclock | 0.67687 | 0.50716 | 0.67678 (0.6723, 0.6812) | 0.50713 | 1.70-1.74 |

Negative. Against the same-machine reference, A loses 0.0014 wp_mask and
0.0018 wp_all, B 0.0021 and 0.0027, both beyond the ~0.001 seed spread (one seed
each), and both cost more per row. The explicit event clock does not help in
this form. int8 costs <= 0.0001 for both (fp32 vs int8 parity check: max
|diff| 0.099 / 0.097, as for the other int8 exports). Not run: variant C
(1x128 + slow) and the per-bin breakdown by rows until the target changes
(`python -m tools.visualize`). Checkpoints and int8 exports:
`runs/gru128_{evfeat,twoclock}/avg_ema_last4.pt`, `.../export_int8/`; the
reference is `runs/gru128_hawkes_m1max/`.

## Model study: five changes against the Hawkes GRU, and a hazard-head ensemble

Five changes to the Hawkes GRU, each trained with exactly the `gru128_hawkes` recipe and budget (6 epochs,
9,840 optimizer updates) on an Apple M1 Max. Protocol:

- **Reference.** `gru128_hawkes` trained on the same machine, seeds 0-2: full validation 0.67894, 0.67810 and
  0.67907 (wp_all 0.50983, 0.50838, 0.51002).
- **Held-out half.** Validation was split into half A (even row groups) and half B (odd). Recipes were chosen on A;
  B was scored once, at the end.
- **Win criterion, fixed in advance.** A mean gain >= 0.002 on B whose 95% paired-bootstrap interval (over B
  sequences, one resample shared by all seeds) excludes 0.
- **Correctness checks on every candidate.** The fp32 ONNX export run row by row matches the PyTorch forward pass
  (1e-4); perturbing rows after t leaves the predictions up to t unchanged; the state resets between sequences; the
  int8 export builds and runs.

| Change (best variant, seeds) | A wp | B wp | B gain [95% CI] | int8 p50 / p99 µs (M1 Max) | params |
|---|---:|---:|---|---|---:|
| reference `gru128_hawkes` (3) | 0.67930 | 0.67805 | - | 35.8 / 38.8 | 207,618 |
| slow GRU on the target clock with GRU-D decay (1) | 0.67932 | 0.67855 | +0.0000 [-0.0013, +0.0013] | 41.1 / 44.7 | 208,130 |
| **hazard + jump heads, training only, `gru128_hazard` (3)** | 0.68183 | 0.68088 | **+0.0028 [+0.0018, +0.0039]** | 35.8 / 38.8 | 207,618 |
| hazards fed to the output head, `gru128_hazard_head` (1) | 0.68254 | 0.68076 | +0.0022 [+0.0008, +0.0036] | 37.2 / 40.2 | 208,666 |
| i1 event counts + learned accumulator + FiLM (1) | 0.68027 | 0.67852 | -0.0000 [-0.0015, +0.0012] | 44.0 / 47.7 | 215,618 |
| **distillation from the aux + quiet + Hawkes ensemble (3)** | 0.68124 | 0.68117 | **+0.0031 [+0.0025, +0.0037]** | 35.7 / 38.8 | 207,618 |
| linear recurrent unit (LRU) side channel (1) | 0.67954 | 0.67800 | -0.0005 [-0.0019, +0.0006] | 40.5 / 44.1 | 242,114 |

- **What worked: changing the training signal.** The hazard heads (`src/data/hazard.py`,
  `src/training/hazard_module.py`) predict, per target, the discrete-time hazard of the next target change over the
  bins [1], (1, 10], (10, 100], (100, 1000], > 1000 rows (censored at the sequence end), plus the size of that
  change. Distillation regresses on a blend of the targets and the ensemble's predictions. Both are training-only,
  so the exported graph is the plain GRU and costs nothing at inference. Per-seed B gains: hazard +0.0023, +0.0033,
  +0.0029; distillation +0.0025, +0.0039, +0.0029. wp_all gain on B: +0.0045 and +0.0041. Loss weight 0.3 gained
  less than 1.0 on A (+0.0015 against +0.0037, seed 0).
- **What did not: new views of the same inputs.** The three architecture changes (a slow event-gated cell, i1 event
  features, a long-memory recurrence) changed nothing on either half and cost 13-23% latency, in line with the
  earlier findings on capacity, the event clock and trees on hand-made features. They were stopped after one seed.
- **Feeding the hazards to the output head** (`gru128_hazard_head`) is not better than the training-only heads and
  cannot be fused with plain members.
- **The >= 1000-rows bucket is noise.** It holds 0.7% of the weight: the hazard gain there was +0.14 on A and -0.008
  on B.
- The distillation code is not part of this repository.

**Ensemble check.** Train-only members, mean of fp32 predictions, against aux + quiet + Hawkes (A 0.68272,
B 0.68254):

| Members | A wp | B wp | B gain [95% CI] |
|---|---:|---:|---|
| aux + mix + quiet (recipe of the best pooled test submission) | 0.68197 | 0.68224 | -0.0003 [-0.0008, +0.0003] |
| aux + hazard s0 + hazard s1 | 0.68463 | 0.68345 | +0.0009 [+0.0001, +0.0017] |
| aux + hazard s1 + hazard s2 | 0.68409 | 0.68344 | +0.0009 [+0.0001, +0.0016] |
| aux + quiet + hazard s0 + hazard s1 (too slow) | 0.68426 | 0.68370 | +0.0012 [+0.0006, +0.0018] |

- **A overstated the gain.** On A, two hazard members gained about +0.0019; on B the gain halved, because A was used
  to choose and seed 0 was the luckiest seed. In an ensemble the hazard gain shrinks to about a third of the
  single-model gain.

**Submission `submissions/ens3f_trainval_aux_hazard2`** (0.44 MB zip):

- **Members.** A fused int8 graph of `gru128_aux1.0_trainval` and two `gru128_hazard_trainval` models (seeds 0 and
  1), all fitted on train + validation (6 epochs, snapshots every 48 groups, mean of the last 4 EMA snapshots).
- **Checks.** fp32 export parity 1.05e-5; int8 max |diff| 0.096 (as for the other int8 exports); int8 against fp32
  on 96 A sequences (train-only members): +0.0002. The official scorer runs it in the torch-free env.
- **Latency.** `submit.timing`, interleaved: 40.5 min, against 35.1 for `ens3f_trainval_aux_mix_quiet` (43 min
  measured on the scorer), so about 50 min on the scorer. p50/p99 62.5/67.8 µs per row on the M1 Max.
- **Expected test.** About +0.0012 over 0.65644, so about 0.6576. It was not scored on the test set.

## Experiment: bootstrap resampling (bagging)

`train.py --bootstrap K` trains on a resample of the training sequences drawn
with replacement (same count, seeded by K). Sequences are drawn whole, never
cut or joined, so every training sequence is one of the provided ones. A
resample of 10,607 draws holds 6,681 distinct sequences (63%). The aux, mix
and quiet members were retrained on train only with seeds 1, 2 and 3 and the
usual recipe (6 epochs, EMA 0.999, mean of the EMA snapshots at groups
369-492). Full validation (`runs/bootstrap_eval.log`):

| Member | original | bootstrap | change |
|---|---:|---:|---:|
| aux 1.0 | 0.67994 | 0.67728 | -0.0027 |
| mix 1.0 | 0.67901 | 0.67367 | -0.0053 |
| quiet 1.0 | 0.67909 | 0.67251 | -0.0066 |
| ensemble aux + mix + quiet | **0.68214** | 0.68038 | -0.0018 |
| all six (original + bootstrap) | | 0.68223 | +0.0001 at twice the cost |

Negative. A resample repeats sequences instead of adding new ones and drops
37% of the distinct ones; each member loses 0.003-0.007, and the extra
diversity between members recovers only part of it. The lower final training
loss of the bootstrap mix member (0.79 vs 0.90) shows it fitting the repeats.
The result also confirms that distinct sequences are what matter: removing a
third of them costs about as much as all the ensemble gains so far.

Side result: the auxiliary targets are now computed on the GPU from the
streamed chunk plus 100 rows ahead (`aux_targets_torch`; equal to the CPU
version within 2.4e-6; `--cpu_aux` keeps the old path). The aux member trains
in 13 min instead of 108, because the CPU loader thread had been the
bottleneck. All members now train in about 13 min on this laptop (2.6 GB GPU memory).

## Experiment: data perturbation and generation (strategies 2-4)

Three ways to make more training data from the provided sequences, each first
screened on the aux member (train only, usual recipe; full validation; the
plain aux member scores 0.67994 / 0.50940, seed noise ~0.001):

| Strategy | `train.py` option | wp_mask | wp_all | change |
|---|---|---:|---:|---:|
| 3: cut (state reset mid-sequence) | `--crop 0.05` per sequence and chunk boundary | 0.68005 | 0.51016 | +0.0001 |
| 3: splice (another sequence's future after a random chunk boundary) | `--splice 0.5` of groups | 0.67937 | 0.50842 | -0.0006 |
| 4: Gaussian input noise | `--input_noise 0.1` (inputs are standardized) | 0.67902 | 0.50905 | -0.0009 |
| 4: volume rescaling | `--vol_jitter 0.3` per sequence and volume block | 0.67884 | 0.50773 | -0.0011 |
| 4: feature-group dropout | `--group_drop 0.1` per sequence and chunk | 0.67813 | 0.50843 | -0.0018 |

None of them is a gain on its own: cutting is within seed noise, the rest lose
0.0006-0.0018. Targets (and auxiliary targets) always come from the clean rows;
the quiet member's sequence weights read the clean a3 column.

Ensemble check (aux + mix + quiet, every member trained with the option;
reference 0.68214 / 0.51368, `runs/ens34_eval.log`):

| Ensemble | wp_mask | wp_all | change |
|---|---:|---:|---:|
| cut (`--crop 0.05`) | 0.68179 | 0.51367 | -0.0003 |
| input noise (`--input_noise 0.1`) | 0.68113 | 0.51255 | -0.0010 |

No gain at ensemble level either; no submission was built.

Strategy 2, the fitted simulator (`src/simulator.py`): three next-row
generators were trained on train only and sampled from a 200-row real prefix.
None stays on the range of the real data, so no model was trained on synthetic
sequences:

| Generator | spread of values, rows 200-2000 | rows 15000-20000 | share of values at the +-5.2 clip |
|---|---:|---:|---:|
| real data | 1.05 | 1.05 | 0.6% |
| diagonal Gaussian deltas | 3.04 | 3.56 | 13-20% |
| low-rank Gaussian deltas per block | 3.07 | 3.20 | 11-12% |
| event-conditioned mixture of low-rank Gaussians | 3.17 | 3.78 | 14-23% |

## Label structure: four sequence types (`src/label_probe.py`)

Looked at the targets themselves for the first time. Validation split, with
the predictions of the train-only aux + mix + quiet ensemble (0.68212 here).
Full output: `runs/label_probe.log`, `runs/label_probe.json`.

**The targets are whole multiples of a per-sequence step.** Every value of t0
and t1 is an integer number of steps (largest deviation 0.0003 steps), t0 and
t1 share the step, and the step takes only four values. So every sequence
belongs to one of four types:

| Step | Sequences | Scored rows | Metric weight | wp_mask in type | wp_all in type | Pooled gain if this type alone improves by 0.01 |
|---|---:|---:|---:|---:|---:|---:|
| 0.1254 | 398 (21%) | 28.1% | 28.2% | 0.7957 | 0.5830 | +0.0030 |
| 0.2413 | 347 (19%) | 15.2% | 15.8% | 0.7664 | 0.5055 | +0.0015 |
| 0.4685 | 431 (23%) | 8.1% | 8.3% | 0.7260 | 0.3664 | +0.0008 |
| 0.6569 | 697 (37%) | 48.6% | 47.7% | **0.4279** | 0.2646 | +0.0026 |

The coarse-step type holds almost half of the metric weight and scores 0.43;
the other three score 0.73-0.80. The pooled score hides this. A test set with a
different mix of types would move every model's score, which fits the
organizers' baseline losing the same 4% from validation to test as our models.

**The type is known before the first prediction.** A softmax regression on
the column means, spreads and change rates of the 99 warm-up rows recognises
the type with 99.8% accuracy (5-fold).

**Step counts.** In the coarse-step type t0 takes -3 (14%), -1 (33%), 0 (37%),
+1 (9%), +2 (4%), and the pairs are (0,-1) 37%, (-1,0) 32%, (+1,-3) 9%,
(-3,+1) 8%, (+2,-3) 4%, (-3,+2) 3%. The step counts of t0 and t1 have the same
distribution in every type, with the roles swapped: the labels are mirror
images of each other. The finer-step types spread over more values (down to
-11 and up to +12 and beyond).

**t0 + t1 is minus the current spread.** On rows where neither target is at -3
steps or below, a linear fit on the 44 i0 book columns of the current row
reproduces t0 + t1 exactly on 98.8% / 99.6% / 99.9% / 100.0% of held-out rows
(fine to coarse step). So the price columns are linear in book prices, and the
two targets share one unknown: a future reference price F, with
t0 = bid - F and t1 = F - ask in ticks (the result of selling, or buying, now).
A floor near -3 steps acts like a stop: when one side is at the floor, the sum
is lower than minus the spread on 35-61% of rows. The rule that sets F and the
stop is not decoded yet. Rows whose target is 0 have zero weight in the metric,
so in the coarse-step type the score is decided by the larger moves and the
stops, not by the next half-tick.

**float16 storage drops order-flow detail, most in the coarse-step type.**
The cache equals the float32 parquet rounded to float16. Share of row-to-row
changes of the i0 volume columns that the rounding erases, two sequences per
type: step 0.1254: 3.4% / 7.8%; 0.2413: 13.9% / 7.4%; 0.4685: 9.2% / 5.1%;
0.6569: **20.0% / 9.8%**, where a further 12% are squeezed into a single
float16 step (median change 11-20 float16 steps, against 89-166 in the fine-step
type). Row-level events are all kept.

**Ruled out by the same probe.**
- Rescaling the outputs per type: the fitted factors are 0.95-1.03 and the
  pooled score does not move (0.68199).
- Online per-sequence rescaling: the slope of target on prediction in the first
  half of a sequence says nothing about the second half (correlation 0.05), and
  applying it lowers the score (0.68055). The +0.02 of an in-sample per-sequence
  oracle is fitted noise.
- Swapping bid and ask columns by index as a mirror augmentation: bid column i
  and ask column i are not counterparts (different value ranges and
  correlation structure), so a mirror needs the column mixing to be solved
  first.

## Per-type scoreboard and member selection per type (`src/type_scoreboard.py`)

Point 1 of the tier list. `common.sequence_types` gives the type of every
sequence from its targets (cached in `cache/<split>/types.npy`; steps
0.12543314, 0.24132973, 0.46853607, 0.65686767). The script dumps the
validation predictions of all 40 train-only models plus the organizers'
baseline, scores them per type, and selects members per type. Full output:
`runs/type_scoreboard.log`, `runs/type_scoreboard.json`.

**The type mix differs between the splits.** Share of sequences per type, fine
to coarse step: train 12.3% / 11.9% / 32.9% / 43.0%; validation 21.2% / 18.5% /
23.0% / 37.2%.

**Every model has the same profile across types.** wp_mask, full validation:

| Model | pooled | step 0.125 | 0.241 | 0.469 | 0.657 |
|---|---:|---:|---:|---:|---:|
| organizers' baseline | 0.61705 | 0.6922 | 0.6803 | 0.6720 | 0.4129 |
| weight averaging (plain) | 0.67854 | 0.7909 | 0.7608 | 0.7198 | 0.4249 |
| aux 1.0 | 0.67994 | 0.7941 | 0.7644 | 0.7222 | 0.4232 |
| mix 1.0 | 0.67901 | 0.7914 | 0.7618 | 0.7224 | 0.4251 |
| quiet 1.0 | 0.67909 | 0.7921 | 0.7611 | 0.7229 | 0.4245 |
| Hawkes | 0.67996 | 0.7919 | 0.7635 | 0.7250 | 0.4260 |
| event features | 0.67733 | 0.7882 | 0.7630 | 0.7229 | 0.4219 |
| two-clock | 0.67628 | 0.7872 | 0.7609 | 0.7214 | 0.4199 |
| tau 1000 normalization | 0.67712 | 0.7890 | 0.7611 | 0.7226 | 0.4213 |
| GRU 2x256 (3 epochs) | 0.67734 | 0.7901 | 0.7608 | 0.7203 | 0.4219 |
| GRU 3x512 | 0.67753 | 0.7891 | 0.7604 | 0.7221 | 0.4224 |
| aux + mix + quiet (best submission) | 0.68214 | 0.7957 | 0.7664 | 0.7260 | 0.4279 |

- No model is a specialist: within a type, all our recent models are within
  ~0.003 of each other, and the order is nearly the same in every type.
- The 3x512 network is not better in any type (it gains 0.002 in step 0.469
  and loses 0.002 in steps 0.125 and 0.657), so model size is not the limit in
  any type at this training budget.
- All our progress over the organizers' baseline is in the three finer-step
  types (+0.05 to +0.10). In the coarse-step type the baseline scores 0.413 and
  our best ensemble 0.428: nothing we have built moves that type.

**Selecting members per type does not help.** Selection on half of the
sequences (alternating within type), scored on the other half, both ways;
paired bootstrap over sequences against aux + mix + quiet (0.68214):

| Budget | One set for all types | One set per type | Chosen on all data (optimistic) |
|---|---:|---:|---:|
| same time as today: up to 3 plain members (4,991 sets) | -0.0009 | -0.0006 (90% interval -0.0012 .. +0.0001) | +0.0002 / +0.0007 |
| ~50-53 min: one Hawkes member or 4 plain (36,953 sets) | -0.0002 | -0.0002 (-0.0008 .. +0.0003) | +0.0007 / +0.0010 |
| any 4 models, ignoring time (82,992 sets) | +0.0008 | +0.0003 (-0.0006 .. +0.0011) | +0.0014 / +0.0017 |

The two halves never chose the same set for any type, and the gains seen when
choosing on all data vanish on held-out sequences. No routed submission was
built: aux + mix + quiet for every type is as good as anything selectable.

**A different type mix explains the validation-to-test drop.** Validation
predictions re-weighted to a type mix, against the test scores of the five
submissions whose members never saw validation:

| Model | test | validation mix | training mix | best-fitting mix |
|---|---:|---:|---:|---:|
| organizers' baseline | 0.59353 | 0.61705 | 0.58058 | 0.59351 |
| EMA only | 0.64965 | 0.67743 | 0.63178 | 0.64945 |
| weight averaging | 0.65155 | 0.67854 | 0.63337 | 0.65078 |
| aux 1.0 | 0.65138 | 0.67994 | 0.63426 | 0.65180 |
| Hawkes | 0.65084 | 0.67996 | 0.63488 | 0.65202 |
| rms error | | 0.0273 | 0.0165 | 0.0007 |

A mix of 20% / 22.5% / 5% / 52.5% reproduces all five test scores within
0.0012. The mix is not pinned down (72 of 12,341 grid mixes fit within 0.001
rms; the first three shares can trade against each other), but every one of
them has 30-62% of coarse-step sequences. This assumes each type behaves on
test as on validation; it is an explanation that fits, not a measurement.

**Where a gain pays.** Pooled gain when one type alone improves by 0.01
(aux + mix + quiet):

| Type mix | step 0.125 | 0.241 | 0.469 | 0.657 |
|---|---:|---:|---:|---:|
| validation | +0.0030 | +0.0015 | +0.0008 | +0.0026 |
| training | +0.0020 | +0.0011 | +0.0013 | +0.0035 |
| best fit to the test scores | +0.0025 | +0.0016 | +0.0002 | +0.0034 |
| all mixes that fit the test scores | 0 .. +0.0039 | 0 .. +0.0047 | 0 .. +0.0024 | +0.0030 .. +0.0035 |

The coarse-step type is the only one whose weight on test is certain, and it
is the one where every model, the baseline included, sits at 0.41-0.43.

## Experiment: continuous-time random walk state (`src/ctrw_probe.py`)

Question: could an analytical CTRW layer (jumps of i0's mid price separated by
random waiting times, with or without memory) add information to the GRU? Such
a layer can only pass on functions of the walk's state: the age of the current
plateau, the previous waiting times and the previous jumps. The probe measures
that information directly. A jump is a row where both i0 price blocks change
and a6 is at its floor; every target change falls on one (100.0%). Validation,
`runs/ctrw_probe.log`, `runs/ctrw_probe.json`.

**The walk is CTRW-like.** Waiting times in rows:

| Step (type) | jumps per 1,000 rows | wait median / 99% / 99.9% | tail exponent | next jump reverses the last | chance of a jump within 10 rows at age 0-3 / 100-300 / 1000+ |
|---|---:|---|---:|---:|---|
| 0.125 | 231 | 2 / 45 / 172 | 1.66 | 59.0% | 0.910 / 0.117 / 0.016 |
| 0.241 | 143 | 3 / 69 / 197 | 2.13 | 79.0% | 0.815 / 0.147 / 0.014 |
| 0.469 | 63 | 3 / 194 / 554 | 2.19 | 92.8% | 0.690 / 0.105 / 0.028 |
| 0.657 | 227 | 2 / 53 / 347 | 1.19 | 99.6% | 0.956 / 0.071 / 0.018 |

Heavy-tailed waiting times, a hazard that falls steeply with the age of the
plateau, and strong one-step memory of the jump direction (the bid-ask bounce;
almost deterministic in the coarse-step type). Waiting time and jump size are
nearly independent (correlation +0.03 to +0.08).

**Its state adds nothing to the GRU.** Trees on 200 sampled scored rows per
sequence (steps >= 1,000), fitted on 50% of the sequences, early-stopped on
15%, scored on 35% (130,627 rows). Walk state: 40 features (age in rows and on
the a6 clock, last 5 waiting times on both clocks, last 5 jumps as 3 principal
components each, jump counts, path sums, alternation rate). GRU: aux + mix +
quiet.

| Predictor (held-out sequences) | WP | step 0.125 | 0.241 | 0.469 | 0.657 |
|---|---:|---:|---:|---:|---:|
| GRU ensemble as is | 0.7247 | 0.8110 | 0.7824 | 0.7526 | 0.4778 |
| A: trees on GRU prediction + type | 0.7237 | 0.8102 | 0.7835 | 0.7498 | 0.4729 |
| B: A + walk state | 0.7220 | 0.8078 | 0.7832 | 0.7478 | 0.4697 |
| C: walk state + type, no GRU | 0.5144 | 0.5969 | 0.5869 | 0.4157 | 0.1438 |

B - A = -0.0017 +- 0.0014 (bootstrap over sequences), and it is not positive
in any type (-0.0024, -0.0002, -0.0018, -0.0031). The GRU already holds the
walk's state: a6 is the age on the data's own clock and every jump is in its
inputs. Together with the two-clock model (a GRU whose state advances on the
jump clock: -0.0037 alone, +0.0003 as a fourth member) both the information
and the architecture version of the idea are negative. Not built.

## Experiment: order-flow features at full precision, per type (`src/orderflow_probe.py`)

Point 3 of the tier list, probed before building anything. One sequence type
at a time; inputs from the float32 parquet; 300 sampled scored rows per
sequence (steps >= 1,000); trees cross-fitted over three folds of sequences,
so every sequence is scored out of fold. GRU: aux + mix + quiet. Features
(840): for the i0 price, i0 volume, i0 trade and i1 trade columns and windows
of 1/5/20/100/500 rows, the net change, the number of up-changes minus
down-changes and the number of changes, plus the current values. Output:
`runs/orderflow_probe_type{0..3}.log/.json`.

| Step (type) | GRU as is | A: trees on GRU | B16: + flow, float16 inputs | B32: + flow, float32 inputs | C32: flow alone | B32 - A | B32 - B16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.125 | 0.8088 | 0.8048 | 0.8111 | 0.8110 | 0.7890 | +0.0062 +- 0.0011 | -0.0001 +- 0.0003 |
| 0.241 | 0.7807 | 0.7796 | 0.7831 | 0.7829 | 0.7621 | +0.0032 +- 0.0010 | -0.0003 +- 0.0004 |
| 0.469 | 0.7525 | 0.7500 | 0.7519 | 0.7530 | 0.7262 | +0.0029 +- 0.0010 | +0.0010 +- 0.0006 |
| 0.657 | 0.4720 | 0.4634 | 0.4597 | 0.4620 | 0.4359 | -0.0014 +- 0.0024 | +0.0024 +- 0.0011 |

(+- is the bootstrap standard deviation over sequences.)

- **Coarse-step type: nothing left.** Order-flow features add nothing to the
  GRU prediction (-0.0014 +- 0.0024), and even the best tree model stays 0.010
  below the GRU as it is. Full precision helps the trees a little there
  (+0.0024 +- 0.0011, positive in 98% of resamples) but not enough to matter.
  Trees on the flow features alone reach 0.436 against the GRU's 0.472 on the
  same rows: every method lands in the same narrow band in this type.
- **Float16 is not the handicap.** Share of i0 volume changes erased by the
  float16 cache over all sequences of a type: 3.8% / 8.9% / 7.6% / 5.2% (the
  20% quoted in the label-structure section came from two sequences). Full
  precision adds nothing in the two finer types and +0.001 in step 0.469. A
  float32 training pipeline is not worth building.
- **Finer types: a small residual exists.** Trees with these features beat
  trees on the GRU prediction by +0.006 / +0.003 / +0.003, and the raw GRU
  prediction by +0.0023 / +0.0024 / +0.0005. In the finest type the signal
  comes mostly from the current i0 price values (20% of split gain), in step
  0.241 from i0 volume flows. With the per-type leverage on validation this is
  worth about +0.001 pooled, the same size as the pooled residual found by
  `signal_probe.py` (+0.0024 over the raw GRU).

## Experiment: auxiliary targets taken from the labels (`train.py --label_aux`)

Point 6 of the tier list. Eleven extra training-only targets per row, read off
the labels (`common.label_aux_targets`, cached in `cache/<split>/label_aux.f16`,
4.7 GB for train): t0 and t1 in steps (unweighted, clipped to +-16), the current
spread in steps on rows where neither target is at -3 steps or below, the
clipped t0 and t1 of the rows 10, 100 and 1000 ahead, and the log of the rows
until each target next changes. Added to the aux member (88 order-book targets
+ 11 label targets, both weights 1.0), same recipe; 16 min of training. wp_mask
on full validation; +- is a paired bootstrap over sequences (it does not include
run-to-run noise):

| | pooled | step 0.125 | 0.241 | 0.469 | 0.657 |
|---|---:|---:|---:|---:|---:|
| aux 1.0 | 0.67994 | 0.7941 | 0.7644 | 0.7222 | 0.4232 |
| aux 1.0 + label targets | 0.67964 | 0.7958 | 0.7640 | 0.7208 | 0.4213 |
| change | -0.0003 +- 0.0004 | +0.0016 +- 0.0006 | -0.0005 +- 0.0006 | -0.0014 +- 0.0008 | -0.0018 +- 0.0015 |
| change inside aux + mix + quiet | -0.00004 +- 0.00015 | +0.0007 +- 0.0002 | -0.0001 | -0.0003 | -0.0007 +- 0.0005 |

No pooled gain: the label targets help the finest type and cost the coarser
ones. Not used.

## Type specialists and a routed submission (`train.py --types --finetune`, `export_routed.py`)

Point 2 of the tier list. A specialist is a pooled member fine-tuned on the
training sequences of one type: `--finetune <member's averaged EMA weights>
--types <t>`, the member's own loss, fresh cosine schedule, batch 64, EMA 0.995,
final EMA weights. A fine-tune takes 1-4 min. `specialist_eval.py` compares
member sets per type and pooled, with a paired bootstrap over sequences (+-).

**The aux member gains in every type.** Change of the within-type wp_mask
against the pooled aux member, full validation:

| Fine-tune of the aux member | step 0.125 | 0.241 | 0.469 | 0.657 |
|---|---:|---:|---:|---:|
| lr 2e-4, 3 epochs | +0.0017 +- 0.0002 | +0.0026 +- 0.0002 | | |
| lr 5e-4, 3 epochs | +0.0026 +- 0.0002 | +0.0039 +- 0.0003 | **+0.0027 +- 0.0005** | **+0.0027 +- 0.0016** |
| lr 2e-4, 8 epochs | +0.0027 +- 0.0003 | +0.0041 +- 0.0004 | | |
| lr 1e-3, 4 epochs | +0.0033 +- 0.0004 | +0.0051 +- 0.0005 | | |
| lr 5e-4, 8 epochs | **+0.0038 +- 0.0006** | **+0.0048 +- 0.0005** | | |

Recipe kept (bold): lr 5e-4, 8 epochs for the two finer types and 3 epochs for
the two coarser ones. With its four specialists the aux member alone scores
0.68265 (+0.0027 +- 0.0005), as much as the pooled aux + quiet + Hawkes ensemble.
A specialist started from the aux + label-targets member gains the same in the
finest type (+0.0036).

**The other members do not fine-tune as well.** Same recipe:

| Member | step 0.125 | 0.241 | 0.469 | 0.657 | pooled |
|---|---:|---:|---:|---:|---:|
| aux | +0.0038 | +0.0048 | +0.0027 | +0.0027 | +0.0027 |
| mix | +0.0011 | -0.0010 | +0.0003 | -0.0008 | +0.0002 |
| quiet | -0.0002 | -0.0055 | -0.0003 | -0.0041 | -0.0022 |
| quiet, gentle (lr 2e-4, 3 epochs, all types) | +0.0016 | +0.0014 | +0.0002 | -0.0029 | -0.0002 |

On step 0.241, attaching a fresh auxiliary head to the quiet member while
fine-tuning removes the damage (0.0000 +- 0.0008) but does not give the aux
member's gain; the mix member with a fresh head gets +0.0005 +- 0.0008. The
auxiliary head trained with the pooled model is what lets the aux member
specialise without overfitting 1,300 sequences.

**Routed ensembles**, against pooled aux + mix + quiet (0.68214):

| Members used for each type | wp_mask | change | wp_all change |
|---|---:|---:|---:|
| aux specialists + pooled mix + pooled quiet | 0.68334 | +0.0012 +- 0.0002 | +0.0020 |
| **aux specialists + mix specialists + pooled quiet** | **0.68403** | **+0.0019 +- 0.0003** | +0.0026 |
| aux + mix + quiet specialists | 0.68392 | +0.0018 +- 0.0005 | +0.0012 |
| aux + mix specialists + gentle quiet specialists | 0.68403 | +0.0019 +- 0.0005 | +0.0024 |

The chosen set gains in every type (+0.0029 / +0.0033 / +0.0017 / +0.0013) and
under every type mix (training mix +0.0017, best fit to the test scores +0.0018).
The mix specialists are not better alone but add to the ensemble.

**Routing at inference** (`submission_template/solution_routed.py`). The 99
warm-up rows need no prediction, so they are only stored; on the first required
row a softmax regression on their per-column mean, standard deviation and
change rate (336 features) names the type, the fused graph of that type's
members is chosen and the stored rows are replayed through it. The general graph
(the pooled ensemble) is used when the classifier's confidence is under 0.9 or
the features are further from the type's centre than twice the 99.5th percentile
seen in training (an unknown kind of sequence). Trained on train, the router
names 99.89% of validation sequences correctly; 18 of 1,873 go to the general
graph and none is routed to a wrong specialist. `check_routed.py`: step-by-step
ONNX equals the PyTorch members of the chosen route to 6e-6 in fp32, replay
included (int8: 6-9e-2, as for every int8 archive).

**End-to-end check with train-only members.** Official step-by-step scorer on
full validation, int8, exact float32 inputs: **0.68393** (wp_all 0.51589),
against 0.68214 for the pooled members: +0.0018 out of sample.

**Submission** `submissions/ens3r_trainval_aux_mix_quiet` (2.15 MB): members
trained on train + validation, specialists fine-tuned on the train + validation
sequences of their type (`runs/spv_aux_t*`, `runs/spv_mix_t*`), pooled quiet
member, general graph = the members of the 0.65644 submission. Official scorer
on the first 300 validation sequences (in sample): 0.69684, against 0.69044 for
`ens3f_trainval_aux_mix_quiet`. Time per row, interleaved on one core: 0.98-1.00x
that archive, so about 43 min on the scorer.

**Follow-up: more aux-style members.** Specialists (same recipe) were also made
from two other train-only members that have a trained auxiliary head: aux +
label targets (`sp_auxlab_*`) and the aux member trained with state resets
(`s3_aux_crop`, `sp_auxcrop_*`). Alone, with their four specialists: 0.68145 and
0.68276 (aux: 0.68265). Routed ensembles against pooled aux + mix + quiet
(0.68214):

| Members used for each type | wp_mask | change | at the test-fit mix |
|---|---:|---:|---:|
| aux + mix specialists + pooled quiet (submitted archive) | 0.68403 | +0.0019 | +0.0018 |
| aux + aux-label + aux-crop specialists | 0.68373 | +0.0016 | +0.0014 |
| aux + aux-label specialists + pooled quiet | 0.68415 | +0.0020 | +0.0019 |
| aux + mix + aux-label specialists | 0.68443 | +0.0023 | +0.0021 |
| aux + mix + aux-crop specialists | 0.68437 | +0.0022 | +0.0021 |
| 4 members: aux + mix + aux-label specialists + pooled quiet | 0.68451 | +0.0024 | +0.0022 |
| 4 members: aux + mix + aux-label + aux-crop specialists | 0.68460 | +0.0025 | +0.0023 |

Replacing the pooled quiet member by a second aux-style set of specialists is
worth a further +0.0004, a fourth member +0.0001 to +0.0002 more at ~1.2x the
time. Three aux-style members without the mix member are worse: the mix
specialists carry the diversity. Not built: it needs a new pooled train +
validation parent (16 min) and its four specialists (14 min) for +0.0004.

## Routed ensemble with the Hawkes member (`submissions/ens3r_trainval_aux_mix_hawkes`)

`ens3f_trainval_aux_quiet_hawkes` scored **0.65708** on test, the new best
(+0.0006 over aux + mix + quiet; validation had predicted +0.0005). Routed
member sets were therefore compared with pooled aux + quiet + Hawkes
(validation 0.68266):

| Members used for each type | wp_mask | change | wp_all change | at the test-fit mix |
|---|---:|---:|---:|---:|
| aux + mix specialists + pooled quiet (`ens3r_trainval_aux_mix_quiet`) | 0.68403 | +0.0014 +- 0.0004 | +0.0011 | +0.0013 |
| aux specialists + pooled quiet + pooled Hawkes | 0.68382 | +0.0012 +- 0.0002 | +0.0019 | +0.0011 |
| **aux + mix specialists + pooled Hawkes** | **0.68446** | **+0.0018 +- 0.0003** | +0.0019 | +0.0017 |
| aux + aux-label specialists + pooled Hawkes | 0.68444 | +0.0018 +- 0.0004 | +0.0028 | +0.0016 |
| aux + aux-crop specialists + pooled Hawkes | 0.68431 | +0.0017 +- 0.0004 | +0.0019 | +0.0016 |
| aux + mix + aux-label specialists | 0.68443 | +0.0018 +- 0.0005 | +0.0016 | +0.0016 |
| aux + mix + Hawkes specialists | 0.68441 | +0.0018 | +0.0014 | |

Specialists of the Hawkes member (same recipe) are worse than the pooled Hawkes
member alone (-0.0008 +- 0.0005; -0.0030 in the coarse-step type) and change
nothing inside the ensemble (-0.00005 +- 0.00018), like the quiet member: it has
no auxiliary head from pooled training. The pooled Hawkes member is kept.

`export_routed.py` and `solution_routed.py` now accept a Hawkes member (it must
be in every graph, so that all share the state tensors; fp32 parity with
PyTorch 6.4e-6 including the Hawkes state and the replay of the warm-up rows).

- Train-only members, official step-by-step scorer, int8, full validation:
  **0.68423** (wp_all 0.51669): +0.0016 over pooled aux + quiet + Hawkes and
  +0.0003 over the routed aux + mix + quiet archive (0.68393).
- `submissions/ens3r_trainval_aux_mix_hawkes` (2.2 MB): per type the train +
  validation aux and mix specialists plus the pooled Hawkes member; general
  graph = the members of the 0.65708 submission. Official scorer on the first
  300 validation sequences (in sample): 0.69686, against 0.69138 for
  `ens3f_trainval_aux_quiet_hawkes`. All five graphs have the same 142 operators
  and weight shapes as that archive's graph, so the time per row is the same;
  the replay adds under 1%.

### Test score of the first routed archive: what transfers

`ens3r_trainval_aux_mix_quiet` scored **0.65729** on test in about 43 min (the
new best); `ens3f_trainval_aux_quiet_hawkes` (0.65708) took almost 53 min.

| Change, relative to `ens3f_trainval_aux_mix_quiet` (0.65644) | validation | test |
|---|---:|---:|
| swap the mix member for the Hawkes member (pooled) | +0.0005 | +0.0006 |
| route to aux and mix specialists | +0.0018 (official scorer) | +0.0009 |

The routing gain arrived at about half of its validation size. A different mix
of types on test does not explain it: re-weighting validation to every mix on a
2.5% grid, the predicted routing gain is never below +0.0013 (and +0.0016 to
+0.0020 for the mixes that fit the five train-only test scores), while the
member swap is predicted at +0.0004 to +0.0006 under every mix and came in at
+0.0006. So gains from a different member carry over in full, as before, and
gains from fitting a type carry over about half; forecasts for
specialist-based archives should halve the specialist part.

Train-only versions of the next two archives, official step-by-step scorer on
full validation (int8): routed aux + mix specialists + pooled Hawkes **0.68423**;
routed aux + mix + Hawkes-with-aux-head specialists **0.68459** (batched fp32:
0.68446 and 0.68500). Against the routed aux + mix + quiet archive (0.68393)
that is +0.0003 and +0.0007. The Hawkes member with an auxiliary head
(`gru128_hawkes_aux1.0`, 24 min) scores 0.68060 pooled (Hawkes: 0.67996) and
0.68269 with its four specialists (+0.0021 +- 0.0005).

**`submissions/ens3r_trainval_aux_mix_hawkesaux`** (2.14 MB): per type the train +
validation aux, mix and Hawkes-with-aux-head specialists (`runs/spv_aux_t*`,
`runs/spv_mix_t*`, `runs/spv_hawkesaux_t*`, the last fine-tuned from
`gru128_hawkes_aux1.0_trainval`, 27 min); general graph = the members of the
0.65708 submission. Official scorer on the first 300 validation sequences (in
sample): 0.69731 (routed aux + mix + pooled Hawkes: 0.69686). All five graphs
have the structure of the scored Hawkes archive's graph. `solution_routed.py`
no longer copies every row (only the stored warm-up rows): interleaved on an
idle core the archive now takes 0.95-1.01x the time of
`ens3f_trainval_aux_quiet_hawkes` (1.01-1.03x before), i.e. about 53 min on
the scorer.

**Test: `ens3r_trainval_aux_mix_hawkes` scored 0.65768 in about 53 min** (new
best), +0.0004 over the routed aux + mix + quiet archive (0.65729). Validation
had given +0.0003 (official scorer) to +0.0004 (batched), so the member swap
carried over in full inside a routed ensemble too.

**Test: `ens3r_trainval_aux_mix_hawkesaux` scored 0.65749** (about 53 min), 0.0002
below the routed aux + mix + pooled Hawkes archive (0.65768) although validation
gave +0.0004. Its gain on validation sits in the two finer types (+0.0016,
+0.0012) and is zero or negative in the coarser ones (0.0000, -0.0005), like the
routing gain that arrived at half size; the pooled Hawkes swap, whose gain sits
in the coarser types, arrived in full both times. The public test rewards the
coarser types.

## Last day: controls and the per-type hybrid (`submissions/ens3r_trainval_hybrid`)

**Is the specialists' gain specialisation or extra training?** A second cycle
on ALL training sequences (fine-tune the pooled member,
lr 5e-4, 3 epochs, batch 64, EMA 0.995), wp_mask against the pooled member:

| Member | pooled | step 0.125 | 0.241 | 0.469 | 0.657 |
|---|---:|---:|---:|---:|---:|
| aux | **+0.0010 +- 0.0004** | +0.0014 | +0.0000 | +0.0014 | +0.0016 |
| Hawkes | -0.0011 +- 0.0005 | -0.0003 | -0.0006 | -0.0014 | -0.0028 |
| mix | -0.0006 +- 0.0006 | +0.0009 | -0.0003 | -0.0007 | -0.0032 |

Extra training helps only the member with the auxiliary head, and about a
third of the aux specialists' gain (+0.0027) is this generic effect. It does
not stack: aux specialists restarted from the second-cycle model are no better
than the current ones (-0.0004 +- 0.0003), and the second-cycle Hawkes member
changes nothing inside the routed ensemble (-0.00004).

**Other checks, all without gain.** Weight averages of several aux fine-tunes
of one type, or of a specialist with its parent, are 0.0004-0.0014 below the
single specialist in the two finer types. Full precision instead of int8 is
worth +0.0001 (official scorer, same 400 validation sequences, routed aux + mix
+ Hawkes: 0.69746 against 0.69736). Other three-member sets around the Hawkes
member (two Hawkes-type members, pooled instead of specialist members) are
0.0003-0.0027 below the best set. Timing: four plain members cost 1.19-1.26x
the plain three (about 53 min on the scorer); three plain members plus the
Hawkes one 1.39-1.47x (about 61 min, over the limit).

**Per-type hybrid.** The two Hawkes-based routed archives differ by type: on
validation the Hawkes-with-aux-head specialists are better in the two finer
types (+0.0016, +0.0012) and the pooled Hawkes member in the two coarser ones
(0.0000, +0.0005), which carried the public test. The hybrid uses each where it
is stronger:

| Type | Members |
|---|---|
| step 0.125, 0.241 | aux, mix and Hawkes-aux specialists (as `ens3r_trainval_aux_mix_hawkesaux`) |
| step 0.469, 0.657 | aux and mix specialists + pooled Hawkes (as `ens3r_trainval_aux_mix_hawkes`) |
| uncertain sequences | pooled aux + quiet + Hawkes (the 0.65708 members) |

| Train-only members, full validation | batched fp32 | official scorer, int8 |
|---|---:|---:|
| pooled aux + quiet + Hawkes | 0.68266 | |
| routed aux + mix specialists + pooled Hawkes (test 0.65768) | 0.68446 | 0.68423 |
| routed aux + mix + Hawkes-aux specialists (test 0.65749) | 0.68500 | 0.68459 |
| **per-type hybrid** | **0.68513** | **0.68467** |

Against the 0.65768 archive's members the hybrid gains +0.0007 +- 0.0002 on
validation (positive in every resample; training mix +0.0005), all of it in
the two finer types; in the two coarser types the two are the same model.
`submissions/ens3r_trainval_hybrid` (2.17 MB) needed no training: its general
graph, coarse-type graphs and router are byte-identical (sha256) to those of
`ens3r_trainval_aux_mix_hawkes`, its fine-type graphs and solution.py to those
of `ens3r_trainval_aux_mix_hawkesaux`. Official scorer on the first 300
validation sequences from the unzipped archive (in sample): 0.69750.

**Cost of a wrong route.** Train-only members, wp_mask per type against pooled
aux + quiet + Hawkes, when the aux and mix specialists of ONE type are applied
to every sequence (pooled Hawkes kept):

| Specialists used everywhere | step 0.125 | 0.241 | 0.469 | 0.657 |
|---|---:|---:|---:|---:|
| of step 0.657 | -0.0027 | -0.0012 | -0.0048 | +0.0013 (own type) |
| of step 0.125 | +0.0027 (own type) | -0.0035 | -0.0068 | -0.0068 |

A wrong specialist is 0.001-0.007 worse than the pooled ensemble within the
affected type: mild, but it is the one way a routed archive can fall below a
pooled one (unknown kinds of sequences that the router assigns with confidence;
the distance rule sends the ones that look unfamiliar to the general graph).

**Final picks for the private re-scoring** (the organizers guarantee that an
archive that ran in time on the test set will not time out there, so running
time is no longer a criterion): `ens3r_trainval_aux_mix_hawkes` (0.65768, best
public), `ens3r_trainval_hybrid` (best on validation, same as the first on the
coarser types) and, as the hedge without any routing,
`ens3f_trainval_aux_quiet_hawkes` (0.65708, pooled).

## Final scores

Public test: `ens3f_trainval_aux_hazard2` 0.65772 (the hazard-head ensemble, scored after the routed archives) and
`ens3r_trainval_hybrid` **0.65797**, the best public score, against 0.65768 for `ens3r_trainval_aux_mix_hawkes`. As
expected, the hybrid's gain over that archive is small: it differs only on the two finer-step types.

Private final dataset (three chosen submissions per participant): the best was `ens3f_trainval_aux_hazard2`,
**0.66757**. The private scores of the other chosen submissions are not known.
