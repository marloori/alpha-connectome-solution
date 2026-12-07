# Training pipeline

PyTorch Lightning for training, Hydra for configuration (`../configs/`), MLflow for tracking. Everything runs
from `src/` in the pixi `default` env (`pixi run python ...`, or the `pixi run <task>` shortcuts in
`pixi.toml`). The scorer-side tools only need the `scorer` env.

## Layout

| Path | Role |
|---|---|
| `train.py` | Hydra entry point: fit a model (`configs/train.yaml`) |
| `evaluate.py` | Hydra entry point: score checkpoint(s) on validation (`configs/evaluate.yaml`) |
| `core/` | torch-free basics: `constants.py` (shapes, metric clip), `paths.py` (repo root, `$ALPHA_DATASETS`), `metric.py` (`WPAccumulator`) |
| `data/` | `parquet.py`: torch-free sequence reader (`Split`). `auxiliary.py`: auxiliary targets. `hazard.py`: hazard-head labels and `HazardData`. `types.py`: the four sequence types. `datamodule.py`: Lightning `SequenceData` and the TBPTT `GroupStream` |
| `models/` | `base.py`: the `StatefulModel` interface, `MeanEnsemble`, `load_model`. `features.py`: Hawkes / event-clock features. `gru.py`: `GRUNet` and its ONNX step |
| `training/` | `module.py`: `LitModel`. `losses.py`. `resolvers.py`: OmegaConf resolvers for the configs. `average.py`: snapshot averaging (CLI) |
| `submit/` | Checkpoint to `submission.zip`: `export` (`--fused` for GRU ensembles), `routed` (one ensemble per sequence type), `check`, `score`, `timing`, `package` (CLIs) |
| `tools/` | `visualize.py`: HTML diagnostics report. `baseline.py`: the organizers' baseline GRU as a checkpoint. Experiment probes (results in `EXPERIMENTS.md`): `regime_probe.py` (score by sequence regime), `analytical_probe.py` (closed-form order-book models vs the GRU), `signal_probe.py` (residual trees, group ablation, lead-lag; needs `lightgbm`, not in the pixi env), `hazard_check.py` (checks of the hazard labels and loss) |

Scripts inside packages run as modules from `src/`: `python -m submit.export ...`.

## Data

Training streams the competition parquet files directly; there is no conversion step. They are read from
`$ALPHA_DATASETS` (default `../datasets/`). Each parquet row group is one sequence and decodes in ~20 ms;
4 threads decode a 128-sequence group in ~0.7 s, against ~4.5 s of GPU time per group. Opening
`train.parquet` costs ~0.9 GB of RAM for its footer, so decoding uses threads, not DataLoader workers.

## Workflow

```bash
python train.py experiment=gru128_hawkes                     # -> ../runs/gru128_hawkes/
python -m training.average ../runs/gru128_hawkes --last 4 --ema   # -> avg_ema_last4.pt (last 4 EMA snapshots)
python evaluate.py 'checkpoints=[../runs/gru128_hawkes/avg_ema_last4.pt]'   # full validation, fp32
python -m submit.export ../runs/gru128_hawkes/avg_ema_last4.pt --int8 --out ../submission
python -m submit.check                                        # ONNX vs PyTorch parity + latency
python -m submit.score                                        # official step-by-step score (wp_mask, wp_all)
python -m submit.timing ../submission                         # per-row latency, no torch
python -m submit.package                                      # -> ../submission.zip
```

Ensembles: pass several checkpoints to `submit.export`; their mean is one graph. With `--fused` (GRUNets of one
size, Hawkes members allowed, no event clock) every operation runs once for all members, so three 2x128 members
cost about as much per row as two unfused ones. The best pooled submission (test 0.65644) was built this way:

```bash
for e in gru128_aux_trainval gru128_mix_trainval gru128_quiet_trainval; do
  python train.py experiment=$e && python -m training.average ../runs/$e --last 4 --ema; done
python -m submit.export ../runs/gru128_{aux,mix,quiet}_trainval/avg_ema_last4.pt --int8 --fused \
  --out ../submissions/ens3f_trainval_aux_mix_quiet
python -m submit.check --dir ../submissions/ens3f_trainval_aux_mix_quiet
```

## Routed submissions (one ensemble per sequence type)

Every sequence belongs to one of four types, set by the step size of its targets (`data/types.py`; EXPERIMENTS.md,
"Label structure"), and the type can be recognised from the 99 warm-up rows. A routed submission holds one fused
ensemble per type plus a general one; `submission_template/solution_routed.py` stores the warm-up rows, recognises
the type and replays the rows through that type's graph. `ens3r_trainval_aux_mix_hawkes` (public test 0.65768)
routes to aux and mix specialists, members fine-tuned on one type's sequences, plus the pooled Hawkes member:

```bash
for m in aux mix; do for t in 0 1 2 3; do
  ep=$([ $t -le 1 ] && echo 8 || echo 3)
  python train.py experiment=gru128_${m}_trainval +finetune=specialist name=spv_${m}_t$t data.types=[$t] \
      epochs=$ep module.init=../runs/gru128_${m}_trainval/avg_ema_last4.pt
done; done
H=../runs/gru128_hawkes_trainval/avg_ema_last4.pt
python -m submit.routed --out ../submissions/ens3r_trainval_aux_mix_hawkes --int8 --router_splits train valid \
  --general ../runs/gru128_{aux,quiet}_trainval/avg_ema_last4.pt $H \
  $(for t in 0 1 2 3; do echo --type$t ../runs/spv_{aux,mix}_t$t/last.ckpt $H; done)
python -m submit.routed --check ../submissions/ens3r_trainval_aux_mix_hawkes
python -m submit.package --dir ../submissions/ens3r_trainval_aux_mix_hawkes --out ../submission.zip
```

`data.types` restricts training and the in-training evaluation to those types; `module.init` starts from a trained
checkpoint, including its auxiliary head (the aux member's specialists gain mostly because they keep it). All graphs
of a routed archive must share one set of state tensors: members of one size, and a Hawkes member in all of them or
in none.

## Configuration (Hydra)

`configs/train.yaml` composes `data/parquet.yaml` (`SequenceData`) and `model/gru.yaml` (`GRUNet`), then an
optional `experiment/*.yaml` preset. Override anything on the command line:

```bash
python train.py experiment=gru128_hawkes name=gru128_hawkes_s1 seed=1
python train.py experiment=gru128_twoclock model.slow_hidden=64 data.n_train=2048 epochs=2 name=tc_small
python train.py experiment=gru128_aux callbacks.ema=null name=aux_no_ema         # drop a callback
python train.py -m experiment=gru128_hawkes seed=0,1,2       # sweep -> ../runs/gru128_hawkes/seed=0, ...
python train.py experiment=gru128_hawkes --cfg job           # print the composed config
```

Presets (`configs/experiment/`): `gru128_e6_ema_snap` (6 epochs, EMA 0.999, snapshots every half epoch),
`gru128_aux` (+ auxiliary head), `gru128_hawkes` (+ Hawkes features), `gru128_mix` (correlation + 1.0 x MSE
loss), `gru128_quiet` (double MSE weight on quiet chunks), `gru128_evfeat` (+ the two-sided event clock),
`gru128_twoclock` (+ slow event-clocked GRU). `<preset>_trainval` (for e6_ema_snap, aux, mix, quiet, hawkes) fits
the same recipe on train + validation with snapshots every 48 groups (half of the 96 groups per epoch); these are
the members of the ensemble submissions. The 2x96 members were the same with `model.hidden=96`, the seed-1 member
with `seed=1` (pass a new `name=` for each). `gru128_hazard` adds training-only heads that predict when and by how
much the targets next change (`gru128_hazard_trainval` for the final fit, `gru128_hazard_head` feeds the predicted
hazards to the output head).

Main keys: `epochs` (passes over the training sequences, fractional allowed), `eval_every` and
`snapshot_every` (in groups of `data.batch` sequences; 82 groups per epoch on train), `data.chunk`
(TBPTT length), `data.n_train`, `data.with_valid` (also fit on validation), `data.eval_split` (`all`, or only
half `A`/`B` of validation for the in-training evaluation), `resume` (continue an interrupted run from a
checkpoint), `module.lr`,
`module.aux_weight`, `module.loss` (`mse`, `corr` or `mix` = corr + `module.mix_weight` x mse),
`module.quiet_weight` (mse only: chunks with mean a3 above -0.218 get loss weight 1 + k),
`callbacks.ema.decay`, and every `model.*` argument.

Defaults: GRU 2x128, batch 128, chunk 1000, AdamW lr 2e-3 wd 1e-4, warm-up then cosine, gradient clipping
at 1.0, |y|-weighted MSE, EMA 0.999, fp16 mixed precision on CUDA (fp32 elsewhere), seed 0. For the same
seed the training groups come out in the same order as in the pre-Lightning pipeline.

## Run outputs

`../runs/<name>/` holds `best.ckpt` (best `val/score` = mean of `wp_mask` and `wp_all` on a fixed
300-sequence validation subset), `last.ckpt`, `snapshots/g<group>.ckpt`, `metrics.csv`, `train.log` and
the resolved config (`.hydra/config.yaml`). With EMA, a checkpoint's `state_dict` holds the EMA weights
and `current_model_state` the raw ones; `load_model(path, raw=True)` and `evaluate.py raw=true` read the
latter. Metrics and the full config also go to MLflow (`../mlflow.db`); browse them with
`pixi run mlflow-ui`.

`load_model` also reads `average.py` outputs and checkpoints from the pre-Lightning pipeline
(`{'cfg', 'state'}`), so old runs can still be evaluated, exported and visualized.

## Adding a model

1. Subclass `models.base.StatefulModel` in a new `models/<name>.py`: `forward(x, state)` returns
   `(pred, state, hidden)` on chunks of rows, and `step(fast_only=False)` returns the single-row module that
   `submit/export.py` traces to ONNX, with its `state_specs`. Optional: `out_dim` (needed by the auxiliary
   head), `calibrate(sample)` for data-dependent buffers, `fast_path_blocks`.
2. Add `configs/model/<name>.yaml` with its `_target_` and arguments.
3. Train with `python train.py model=<name> name=<run>`. Export, check and scoring work unchanged.

Every stateful feature needs a multi-row path for training and a single-row path for the export, and they
must agree (fp32 parity ~1e-6, `python -m submit.check`). Exact-equality tests on inputs must round to
float16 first, because training data is held in float16 by default (`data.dtype`) while the scorer feeds
float32.

## Platforms

pixi resolves the `default` env for linux-64, win-64 and osx-arm64. On Linux and Windows, torch is the
CUDA 12.6 build from PyTorch's index (any CUDA 12 driver; PyPI's Linux build needs CUDA 13); on macOS,
Lightning's `accelerator: auto` picks MPS. On an Apple-silicon Mac, a training step of the GRU 2x128 took
2.7x longer on MPS than on the CPU (the two-clock model was about even), so pass `trainer.accelerator=cpu`.
`taskset` (pinning to one core for latency checks) is Linux-only.
