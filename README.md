# Alfa Connectome: stateful GRU ensembles for order-book prediction

A solution to the Alfa Connectome competition by Wunder Fund: predict `t0` and `t1`, two indicators of the future
price movement of instrument `i0`, from a stream of limit-order-book snapshots of two instruments, one row at a
time, on one CPU core.

The final submissions are ensembles of small stateful GRUs (2 layers x 128 units), each ensemble fused into one int8
ONNX graph. The best on the private final dataset, which decides the ranking, is an ensemble of GRUs trained with
training-only hazard heads: **0.66757**. The best on the public test set routes every sequence to an ensemble made for
its type, recognised from the warm-up rows: **0.65797** (organizers' baseline: 0.59353).

## Results

Global Weighted Pearson (the competition metric, below). Validation scores use members trained on the training
split only; the submitted archives were refitted on train + validation. Only the four archives in bold are kept in
`submissions/`; the others are in the git history and can be rebuilt from their recipes (src/README.md). Each
participant chose three submissions for the private re-scoring; only the best private score is known.

| Submission | What it is | Validation | Public test | Private |
|---|---|---:|---:|---:|
| organizers' baseline | GRU 2x128 | 0.6171 | 0.59353 | |
| single GRU, weight averaging | one 2x128 GRU, EMA + snapshot averaging | 0.6785 | 0.65155 | |
| `ens3f_trainval_aux_mix_quiet` | 3 GRUs fused: auxiliary targets, correlation + MSE loss, quiet-regime weighting | 0.6821 | 0.65644 | |
| `ens3f_trainval_aux_quiet_hawkes` | 3 GRUs fused, one with Hawkes-style event features | 0.6827 | 0.65708 | |
| `ens3r_trainval_aux_mix_quiet` | routed: aux and mix members fine-tuned per sequence type | 0.6839 | 0.65729 | |
| **`ens3r_trainval_aux_mix_hawkesaux`** | routed, Hawkes member with auxiliary head and specialists | 0.6846 | 0.65749 | |
| **`ens3r_trainval_aux_mix_hawkes`** | routed: aux and mix specialists + Hawkes member | 0.6842 | 0.65768 | |
| **`ens3f_trainval_aux_hazard2`** | 3 GRUs fused: the aux member and two GRUs trained with hazard heads | 0.6835 (held-out half) | 0.65772 | **0.66757** |
| **`ens3r_trainval_hybrid`** | per type, the better of the two routed archives above | 0.6847 | **0.65797** | |

The full record, including the many ideas that did not help, is in [EXPERIMENTS.md](EXPERIMENTS.md).

## What worked

- **Stateful truncated BPTT** on |y|-weighted MSE, so the network sees each sequence exactly as at inference.
- **Weight averaging:** an EMA of the weights plus the mean of the last four EMA snapshots of a run.
- **Training-only auxiliary heads:** predicting upcoming order-book changes (and, in the hazard models, when and by
  how much the targets next change) improves the shared representation at no inference cost.
- **Diverse ensemble members fused into one graph** (`submit.export --fused`): every operation runs once for all
  members, so three 2x128 GRUs cost about as much per row as two separate ones.
- **Routing by sequence type:** targets are whole multiples of a per-sequence step that takes four values. The type
  is recognised from the warm-up rows (99.9% accuracy), and members fine-tuned on one type's sequences replace the
  pooled ones.

Model size, tree models on hand-made features, analytical order-book models, data augmentation and synthetic data
did not help (EXPERIMENTS.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Training (PyTorch Lightning + Hydra + MLflow), evaluation, export and analysis code; see [src/README.md](src/README.md) |
| `configs/` | Hydra configs: data, models, one preset per training recipe (`experiment/`), the specialist fine-tune (`finetune/`) |
| `submission_template/` | The inference-side `solution.py` (pooled) and `solution_routed.py` (one ensemble per sequence type) |
| `submissions/` | The four best archives (ONNX graphs, `model.json`, `solution.py`) |
| `runs/` | Final averaged weights of a few members and the logs of the analyses cited in EXPERIMENTS.md |
| `EXPERIMENTS.md` | Experiment log: every result, with validation and test scores |
| `baseline/` | The organizers' baseline (inference only) |
| `docs/`, `METRIC.md`, `utils.py` | Competition documentation, metric reference and scorer types, from the organizers' starter pack |

## Getting started

The data is not included: put the competition's `train.parquet`, `valid.parquet` and `valid_mask.parquet` in
`datasets/` (or point `$ALPHA_DATASETS` at them). Environments are managed with [pixi](https://pixi.sh): `default`
for training (CUDA on Linux and Windows, MPS or CPU on macOS) and `scorer`, which mirrors the competition's
inference environment.

```bash
pixi install
cd src
pixi run python train.py experiment=gru128_hawkes                  # -> ../runs/gru128_hawkes/
pixi run python -m training.average ../runs/gru128_hawkes --last 4 --ema
pixi run python evaluate.py 'checkpoints=[../runs/gru128_hawkes/avg_ema_last4.pt]'
pixi run python -m submit.export ../runs/gru128_hawkes/avg_ema_last4.pt --int8 --out ../submission
pixi run python -m submit.score                                    # official step-by-step score
```

[src/README.md](src/README.md) covers ensembles, routed submissions, configuration and how to add a model.

## The competition

Each row holds 112 float32 features: for `i0` and `i1`, 11 price-like and 11 volume-like features on each side of
the book plus 8 trade features, and 8 additional columns `a0`-`a7`. Sequences have 20,000 rows; rows 0-98 are
warm-up, predictions are required from row 99 on, and state must be reset between sequences.

| Dataset | Sequences | Rows |
|---|---:|---:|
| Train | 10,607 | 212,140,000 |
| Validation | 1,873 | 37,460,000 |

**Metric: Global Weighted Pearson (WP).** On rows selected by `need_prediction AND is_scored`, targets and
predictions are clipped to [-2, 2], the Pearson correlation is weighted by |clipped target|, computed separately for
each target over all selected rows, and averaged over the two targets. See [METRIC.md](METRIC.md).

**Submission.** A ZIP with `solution.py` at its root, defining `PredictionModel` with `predict(data_point)`, which
returns `None` during warm-up and `[t0, t1]` afterwards. Limits: 1 vCPU, no GPU, 16 GB RAM, 60 minutes for the
whole test set, 20 MB per ZIP, no internet. See [docs/submission_guide.md](docs/submission_guide.md).

## Authors

Lorenzo ([marloori](https://github.com/marloori)) and Leonardo Alchieri.
