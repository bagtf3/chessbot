# Pretraining trainer plan

New script for the next-gen model on the v2 pretrain shards
(`D:/Data/chessbot_data/training_data/pretrain_shards`, 21,072 `.pkl.zst`
shards, 107.9M positions). Built as a new script, renamed later. Reference:
`scripts/train/bootstrap_model_async_sparse_pkl.py`.

## Model
- Candidate: `m137_4g10t_d256s` (`build_pt_m137_franken`, `xc0-bpa`,
  `xc0h_K=6`, `head_proj=True`: trunk stays at 256; a 256 -> 512 linear feeds
  the policy head, the value head reads 256).
- Value head changes (done, in `model.py`):
  - WDL and MCH per-square sums scaled by `V_SCALE = SEQ_LEN ** -0.5` (1/8).
  - `mch_bias` removed; `v_bias` kept.
- To do: expose the pre-tanh MCH logit z for training; `tanh(z)` stays at
  export / inference.
- `project_params()` after every optimizer step (clamps PReLU slopes).
- First: a ~1M param model of the same family to tune the LR / patience setup
  on the real data (see Test run).

## Data
- Shards read with `pretrain_data.read_shard` / `shard_policy`.
- No subsampling or drops in the trainer. The build already trimmed the data.
- Val: 1% of shards (~211 shards, ~1.08M positions), a seeded random pick.
  The pick is saved in the run state and reused on resume.
- Async, columnar numpy pools:
  - train pool 512,000, val pool 64,000
  - 2-4 gatherer threads read shards into the pools
  - 2-3 chunks staged ready for the model at all times

## Losses
- `loss = 1.0 * policy + 1.0 * value + 0.5 * mch`
- Policy: masked CE over the model's 1858 logits.
  - The mask is the sparse policy's indices: `pol_idx` holds exactly the legal
    moves, so a missing index is illegal.
  - Not `target > 0` as in `train_pytorch.legal_log_softmax`: legal unvisited
    moves sit in the shards at 0.0 and must stay in the softmax.
  - Same `MASK_LOGIT` fill, fp32 log-softmax.
- Value: WDL CE.
- No gate loss.

### MCH target
- Hill function, k = 7, p = 3:
  `target = sign(md) / (1 + (|md| / 7) ^ 3)`
  (M1 1.00, M3 0.93, M5 0.73, M7 0.50, M10 0.26, M15 0.09)
- k and p are `MCH_K` and `MCH_P` in `chessbot/config.py`.
- Signs checked: shard md and WDL are both STM-POV; the head is
  `tanh(V_SCALE * sum of gated per-square logits)`, no bias, no flip, so +1 =
  STM mates.
- Loss: BCE-with-logits on `2z` against `(target + 1) / 2`, fp32.

### MCH sample weights
```
q_abs = (wdl[:, 0] - wdl[:, 2]).abs()
u = (q_abs / 0.9).clamp(0.0, 1.0)
w = 0.02 + 0.98 * (u ** 6)
w = torch.where(md != 0, MCH_MATE_W, w)
w = w * len(w) / w.sum()
```
- `MCH_MATE_W` 3.0 (was 1.0): at 1.0 mates held ~13% of the MCH weight and
  mate MAE stalled. Under A/B on the test model.
- Computed once per staged chunk; weights average 1.0 over the chunk.
- Per batch: `mch_loss = mean(w * bce)`.

## Schedule
- Length in passes over the train shards (~106.8M samples each):
  `MIN_PASSES` 2 (~214M) must complete; `MAX_PASSES` 3.5 (~374M) always stops.
- Batch size 256, no grad accumulation. Staged chunk 10,240 (40 steps).
- Grad clip on at the start, switched off once it proves stable (old
  arm/disarm logic).
- Dropout: 0.10 until 106M samples seen, then 0.05. Set on the `nn.Dropout`
  modules directly (the builder's `dr` default is 0.05).

### LR
- Warmup: 409,600 samples (1,600 steps) up to 1e-3.
- Levels: `sqrt(10)` apart to 1e-4, then linear down to 1e-5 in steps of
  `LR_LINEAR_STEP` 1.5e-5:
  `1e-3 -> 3.16e-4 -> 1e-4 -> 8.5e-5 -> 7e-5 -> 5.5e-5 -> 4e-5 -> 2.5e-5 -> 1e-5`.
  The linear tail keeps the LR up through the middle of the run and saves the
  big cuts for the end.
- A 3.16e-3 start won on the 4.7M test model, but on the 27.6M model it shut
  the conv gates (~96% below 0.02) and most attention gates and grew the trunk
  output past 1,700 within 500k samples. Back to 1e-3 with a 2x warmup.
- AdamW weight decay 0.05 on 2D+ weights (no decay on biases / norm gains),
  to hold back trunk and value growth.
- Level share: (min_samples - samples at the level start) / levels left,
  recomputed at each level start, so a long level shrinks the later ones.
- Drops: a level drops when patience runs out, but only after it has run
  `LEVEL_MIN_X` (0.85) of its share. `LEVEL_MAX_X` (2.5) of its share forces a
  drop. The same minimum applies before patience can stop the last level.
- The last level never drops.
- Stop: past `MIN_PASSES`, running out of patience on the last level ends the
  run; `MAX_PASSES` ends it regardless.
- Every new best on the last level saves `pretrain/ckpt_best.pt` (model +
  optimizer + scaler). The final model is always `ckpt_best` when it exists, so
  at most patience - 1 failed check-ins old.

### Val check-ins and patience
- Every 102,400 training samples: score 10,240 fresh val positions from the 128k
  val pool.
- Patience runs on an EMA of val loss (alpha 0.2).
- Patience: check-ins without the EMA beating its best by `min_delta` 5e-4.
  The limit is 20 at L0 and grows 5 per level (L8: 60).
- On each LR drop: patience reset, best EMA re-baselined.
- Warmup check-ins do not count toward patience.
- Draw noise and min_delta get measured on the ~1M model.
- MCH diagnostics at every check-in: mate-only MCH MAE and sign accuracy;
  hard-negative (`|Q| >= 0.9`, md == 0) false-positive share (`|mch| > 0.3`);
  weighted MCH loss.

## Resume
Must restore exactly:
- val shard list (and the seed)
- LR level, patience counter, best val EMA, current val EMA, samples seen at
  this LR level
- total samples seen (drives warmup, the dropout step and the stop target)
- model, optimizer, scaler

Not restored: pool contents.

## Seeding the selfplay buffers
- As the old script: replay to `REPLAY_SEED_SHARDS` (288), primary to
  `PRIMARY_SEED_SHARDS` (280), live to 80% of `LIVE_BUFFER_SIZE`. Shard size
  is 5,120 project-wide (`replay_buffer.SHARD_SIZE`).
- Source is the trainer's pools, not shard files: val pool first, 5,120 at a
  time, then the train pool.
- Shard size 5,120. Written in the new format; selfplay gets adapted after
  this model is trained.
- replay and primary: `.pkl.zst` shards in `buffers/replay/` and
  `buffers/primary/`; live: one plain pickle, `buffers/live_buffer.pkl`.

## Removed from the old script
- SWA
- gate loss
- draw / decided drops
- reforge LR restart
- dropout duty schedule
- loading checkpoints from a changed architecture

## Lineage layout
`--lineage NAME` creates the new lineage folder (`XERCES_DECEMBER_UPGRADE.md`
item 9) under `SP_DIR`. The path logic lives in the pretrain script.
```
selfplay_dir/<lineage>/
    config.yaml          copied from m137_8c8t_selfplay17 for now
    pretrain/            pretrain.pt, ckpt_latest.pt, ckpt_lr{L}_end.pt,
                         run_state.json
    models/              player, backup, end_of_last_run, run_minus5
                         (.pt, all = the pretrain model), player_opt.pt
    csv/                 eval_progress.csv, pretrain_progress.csv
    buffers/             live_buffer.pkl, replay/, primary/ (seeded at exit)
    runs/run1/           created empty
```
- Models are `.pt` (state dict + arch) only; no ONNX / TS / TRT here.

## Output
### Files
- `pretrain/run_state.json`: config + exact resume metadata (`model`, seed,
  val shards, `lr_level`, `patience`, `val_ema`, `best_val_ema`,
  `level_samples`, `total_samples`, `dropout`, `mch_k`, `mch_p`, clip state).
- `csv/eval_progress.csv` and `csv/pretrain_progress.csv`: one row each per
  val check-in, joined on `samples`.
- `pretrain/ckpt_latest.pt`: rolling resume checkpoint (model + opt + scaler
  + state), overwritten atomically at every val check-in.
- `pretrain/ckpt_lr{L}_end.pt`: persistent snapshot saved right before each LR
  drop.
- `pretrain/ckpt_prev.pt`: the previous check-in's `ckpt_latest`.
- NaN guard: at each check-in, non-finite train loss, val loss or weights stops
  the run before anything is saved, so `ckpt_latest` stays the last good one.
- No other checkpoints are kept.
- At completion: `pretrain/pretrain.pt`; `models/` gets player, backup,
  end_of_last_run, run_minus5 and `player_opt.pt`.

### CSVs (logged on val check-ins only)
Two files, both keyed on `samples` (training samples seen).

#### `eval_progress.csv`: shared with selfplay
Metrics that mean the same in pretraining and selfplay retraining. The
selfplay retrainer gets rewritten to log this same set.
- **Key / health:** `samples`, `lr`, `grad_norm_mean`
- **Train (window mean since the last check-in):** `train_loss`,
  `train_policy_ce`, `train_value_ce`, `train_mch_ce`
- **Val:**
  - Losses: `val_loss`, `value_ce`, `policy_ce`, `mch_ce`
  - Value: `value_wdl_kl`, `value_q_mse`, `value_q_corr`
  - Policy: `policy_kl`, `top1_exact` (argmax accuracy), `avg_max_prob`,
    `top1_mass` (model prob on target top-1), `top3_mass` (sum of model probs
    on target top-3, masking illegal moves in `-labels` before `argpartition`)
  - MCH: `mch_mate_mae`, `mch_mate_sign`, `mch_hn_fp` (`|Q| >= 0.9`, `md == 0`,
    `|mch| > 0.3`), `mch_quiet_abs` (`|Q| < 0.5`, `md == 0`)

#### `pretrain_progress.csv`: pretraining only
Schedule, patience and throughput.
- `samples`, `wall_s`, `samp_s`, `lr_level`, `dropout`, `patience`,
  `val_ema`, `best_val_ema`, `amp_scale`, `clip_armed`

Feeder health, also in `pretrain_progress.csv`: `fetch_wait_s` (trainer time
blocked on the staged queue since the last check-in), `train_pool`,
`val_pool` (fill), `ready_q` (staged chunks waiting), `shards_read_s`.

Gate and activation monitors, also in `pretrain_progress.csv`, from forward
hooks on the check-in's val pass only: per gate group (attn, conv, wdl, mch)
the mean and the shares below 0.02 / above 0.98; the largest |block output|
and its block; the largest |policy logit| and |WDL logit|.

### Console
- Every staged chunk (10,240 samples): one short line, train losses (total,
  policy, value, MCH), samples seen, chunk time, fetch wait.
- Every check-in (102,400 samples): the full block, progress / ETA / LR /
  patience / dropout / val losses, then policy / value / MCH metrics, grad
  norm, feeder health and timing.
- One-line event banners: `[LR DROP]`, `[DROPOUT]`, `[CLIP]`, `[SEED]`.
  No prints for checkpoint or model saves.

## Test run
A `--test` profile on a ~1M model that runs in about 10 minutes and exercises
every part of the trainer.
- Model: `m137s_2g4t_d64`, same franken builder: D 64, D2 128, 4 heads,
  ff 256, 2 gated convs, 4 SwiGLU blocks, `head_proj=True`. Added to
  `model.py`; the param count is checked at build.
- Schedule, scaled down:

  | | test | full |
  |---|---|---|
  | check-in every | 51,200 | 102,400 |
  | warmup | 102,400 | 204,800 |
  | min samples per LR level | 409,600 | 10,240,000 |
  | max samples per LR level | 1,536,000 | 102,400,000 |
  | patience | 5 | 20 |
  | dropout step | half the total | 106,000,000 |
  | total | ~4M (set after the first run's speed) | ~265M |

- It must exercise:
  - shard reader, gatherers, both pools and the staged queue keeping up with
    a fast model (feeder health columns show it)
  - val check-ins, both CSVs, the EMA and patience
  - at least one patience LR drop and one forced (max) drop
  - the dropout step
  - grad clip switching off
  - checkpoint every check-in, pre-drop snapshots, final export
  - resume: kill mid-run, restart, confirm val shards, LR level, patience
    and EMA come back
  - selfplay buffer seeding into the test run dir
- Same data and val split as the full run.

### Baseline: LR start 1e-3 (test model, MCH_MATE_W 3.0)
At L1 (3.16e-4), from the console (the run's CSVs are gone):

| samples | val | ema | policy | value | mch | exact | corr | mae | fp |
|---|---|---|---|---|---|---|---|---|---|
| 2,150,400 | 3.0957 | 3.1202 | 2.0219 | 0.7584 | 0.6308 | 0.412 | 0.748 | 0.163 | 0.043 |
| 2,252,800 | 3.0817 | 3.1074 | 2.0134 | 0.7529 | 0.6307 | 0.407 | 0.756 | 0.148 | 0.027 |
| 2,355,200 | 3.1050 | 3.1064 | 2.0334 | 0.7589 | 0.6253 | 0.410 | 0.758 | 0.138 | 0.051 |
| 2,457,600 | 3.0812 | 3.0984 | 2.0210 | 0.7430 | 0.6344 | 0.423 | 0.754 | 0.153 | 0.053 |
| 2,508,800 | 3.1221 | 3.1031 | 2.0600 | 0.7502 | 0.6239 | 0.401 | 0.745 | 0.186 | 0.036 |

grad ~2.8-3.2, amp 32768 throughout, clip on, ~3,030 samp/s.

## Open
- Nothing blocking the build.

## Next Pretrain Iteration (Planned — Not Yet Coded)
Changes to apply to `scripts/train/pretrain_v2.py` after the current `m137_4g10t_d256s` pretrain finishes, based on L0–L7 run data:

### 1. LR Schedule (7 levels, `SMA(10)` patience, no `level_max`)
- Replace the 9-level linear-step ladder (where `1.0e-4 -> 8.5e-5` was a wasted 15% drop) with 7 geometric-ish levels (35%–70% drops at every step).
- Drop `level_max`: let `SMA(10)` patience drive transitions naturally, with simple linear formulas by level index `k` (`0..6`):
  - `min(k) = (10 + 5 * k) M`
  - `patience(k) = 20 + 5 * k`
- Keep the final-level emergency rollover straight to L6 at `target_samples - min(6)` (`target_samples - 40M`).
- Strict `<` comparison on `SMA(10)` (no `MIN_DELTA`); global `best` never resets on LR drops, `patience` resets to `0` on each drop.

| Level | LR | Drop % | `min` | `SMA(10)` patience |
|---|---:|---:|---:|---:|
| L0 | `1.0e-3` | — | 10M | 20 |
| L1 | `3.0e-4` | −70% | 15M | 25 |
| L2 | `1.0e-4` | −67% | 20M | 30 |
| L3 | `6.5e-5` | −35% | 25M | 35 |
| L4 | `4.0e-5` | −38% | 30M | 40 |
| L5 | `2.2e-5` | −45% | 35M | 45 |
| L6 | `1.0e-5` | −55% | 40M | 50 |

Sum of `min`s: `175M`.

### 2. Weight-Decay Hysteresis Controller
Automates the manual `0.05 -> 0.025 -> 0.01` WD reductions needed as LR drops, keeping trunk activations in the `[25, 60]` sweet spot without chattering:
- **Start:** `WD = 0.05`, bounds `[0.003, 0.08]`, **20-check-in cooldown** between adjustments.
- **Signals:** `sma10(act_trunk_max)` and `sma10(grad_norm_mean)`.
- **Deadband (hold):** `act_trunk_max` in `[25, 60]` and `grad_norm_mean <= 3.8`.
- **Step UP (`WD *= 1.25`):** `sma10(act_trunk_max) > 60`.
- **Step DOWN (`WD *= 0.80`):** `sma10(act_trunk_max) < 25` or `sma10(grad_norm_mean) > 3.8`.
- Log `wd` to `pretrain_progress.csv` and print a `[WD]` banner on each adjustment.
