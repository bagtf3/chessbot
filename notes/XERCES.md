# How Xerces Works

Reference for the pipeline, model and search. Rules and preferences for
agents live in `CLAUDE.md`.

## Board Encoding
xc0-bpa: one uint8 row per position, always STM-as-white. The model has no other
input; lc0 planes exist only for the lc0 workers. Layout in pyfastchess
`backend.hpp`.

- `HISTORY_K` frames of 12 piece bitboards (current position first)
- attack counts per square for both sides
- halfmove clock, en passant square, repetition flags, side to move, castling,
  and which history frames are present
- History planes beat no-history head-to-head. Do not resurrect the no-history
  variant.

## Active Model Architecture
`m137_4g10t_d256s`, built by `build_model` (`models/registry.py`):
- xc0-bpa stem -> gated expandy convs -> add pos -> SwiGLU tx blocks
- Per-channel PReLU; every attention output gated by a sigmoid of its query
- Policy: 1858 logits, unmasked, so training masks illegal moves in the loss
- Value: WDL 3-class (STM-POV) and a tanh MCH head
- PyTorch fp16 autocast
- Inference: ORT+TRT fp16 via `infer_ort_trt.py`
- Dims, block counts and init values live in `models/m137_4g10t_d256s.py` (a path
  for when a task needs them, not an instruction to go look)

## MCTS
- `MCTSTree` extends C++ `fasttree`, adds Python-side move sampling, effort-scaled per-move params, and game-state helpers (Dirichlet root noise runs in C++ via `apply_root_noise`)
- `best()` returns 3-tuple: `(move_uci, method, xerces_top_if_sampled_diff)`
- Stopping: the search controller (C++, two-head ONNX model, a check-in every
  `CTRL_CHECK_EVERY` root visits). Stops are `ctrl` (heads agree) or `lock`
  (visit dominance). A low-quality lock starts the move over on the warm cache up
  to `ctrl_ext_rebuilds` times (any lock does with `ctrl_rebuild_lock`), then is
  extended up to `ctrl_ext_max` times.
- With `sticky_bounds`, a search also stops once a proven root move leads in
  visits (`proven`), or the only move not proven lost does (`only_survivor`).
  With no other stop a search runs to `sims_max` (`full`).
- Sims: `sims_ceiling`, `sims_schedule` by ply, scaled per move by
  the effort table; the controller's `ctrl_min_stop` is the floor
- c_puct scalar or `{ply: value}`; dirichlet noise per move

## Training Loop
- Workers play N games concurrently, batch NN inference centrally
- Finished games -> `Rescorer.start_game()` -> `SFServer` -> `Rescorer.finalize_game()` (post-hoc SF analysis per ply; split across `analysis/{rescore,targets,mates,admission,lc0_corrections,game_records,rescore_report}.py`)
- Policy target: the ply's raw visits over its legal moves, as the pretrain
  shards store it. A move is legal when it is in the sparse policy; 0.0 is legal
  but unvisited. `prior_clip_max` flattens search priors only. A blunder is not trained on directly; it goes to the lc0 teacher instead
- Value target: half game result, half search WDL. A later blunder or sampled
  move can replace the result half. A known mate is a flat win or loss
- `Admission.admit()` (`analysis/admission.py`, called via `Rescorer.offer()`) samples which plies enter the live buffer, which writes
  `SHARD_SIZE` record shards into `primary_buffer`
- Buffer and draw constants are at the top of `replay_buffer.py`

## lc0 Server
One process (`lc0/server.py`) runs the lc0 net and searches single positions on
request, from two queues: `vs_leela` moves first, then blunder checks and other
teacher positions. A blunder check follows lc0's line for up to `LC0_BRP_PLIES`
plies (`lc0/confirm.py`). Search settings come from the yaml at
`LC0_REPLAY_CONFIG`, whose `vs_leela` section goes on top for those moves; any
setting it leaves out is taken from the run's `config.yaml`.

## Retrain Cycle
Code: `src/xerces/training/retrain_worker.py`; launch and polling in
`selfplay_runner.py`. The worker is spawned fresh each cycle to reclaim VRAM.

1. Launch: `primary_buffer` holds `PRIMARY_TRIGGER_SHARDS` shards.
2. Draw:
   - **B**: `HISTORIC_VAL_DRAW_SHARDS` forever-holdout shards from
     `buffers/historic_val/` (read-only forgetting canary).
   - **C**: `RETRAIN_HOLDOUT_SHARDS` unseen non-`no-swap-` primary shards
     left in `primary` after the retrain.
   - **A.1 / A.2 / A.3**: `RETRAIN_*_SHARDS` from `primary`, `replay`, and
     `last_chance`. All sources (including teacher samples) flow through
     `live_buffer` into `primary`.
3. Predict (streamed): a background reader feeds shards (`B -> C -> A.1 -> A.2
   -> A.3`) into the TRT inference server, `RETRAIN_SLOTS` batches in flight (PyTorch
   fallback) while selfplay keeps running; lc0 is paused from launch. Out-of-sample metrics come from this
   pass: `B -> eval_historic.csv`, non-`no-swap-` `A.1 -> eval_overall.csv`,
   and the same `A.1` records split by source, each written when it has at least
   `VAL_{XC0,LC0,SF}_MIN` records -> `eval_{xc0,lc0,sf}.csv`.
   `D_SAMPLE_PER_BUFFER` samples per buffer (`D.1/D.2/D.3`) keep their
   before-predictions for post-train comparison.
4. Reweight: all training records are ranked by miss, KL(target || net),
   separately for policy and value, and weighted by `MISS_TIERS` / `MISS_FLOOR`.
   A stored weight at or under `KEEP_WEIGHT_MAX` is multiplied; any other is
   replaced. A stored `pwht == 0.0` (losing side's plies on a proven-mate PV)
   stays `0.0` through miss weighting and bounded-mean normalization, and is
   excluded from policy miss tiers and policy eval metrics. Miss weights are
   not written to disk; `pwht`, `vwht`, and `mch_w` are mean-1 normalized.
   Shards store the raw mate distance; the MCH target is built from it here
   with `MCH_K` and `MCH_P` (`config.py`).
5. Pause: `A.1` and `A.2` shards are shuffled and rewritten, the worker sends
   `retrain_ready`, selfplay drops the GPU, main sends `go`.
6. Train & post-eval: `retrain_pt` trains 1 pass from `trainer.pt` (Muon +
   SWA), scores `C` and `D.1/D.2/D.3` on the new SWA weights (before -> after
   deltas + free `tier_tracking.csv` from `D`), updates hysteresis `wd` (probed
   on `B`), and rotates `trainer.pt` / `player.pt`.
7. Rotate: `A.1 -> replay -> last_chance -> deleted`. `B` and `C` stay in place.
8. Report and resume: all `eval_*.csv` (including full training vitals, C/D
   before/after loss and before KL) and `validation_latest.png` saved, TRT
   rebuilt, selfplay unpauses.

A failed retrain retries once primary has more shards than at launch, and the
epoch does not advance. A failure after `retrain_pt` has saved (rotation or
reporting) still leaves the new weights in place.

## Buffer Seeding
`seed_selfplay_buffers` in `scripts/train/pretrain_v2.py` fills a new lineage
from the pretrain pools: `historic_val` (unseen val shards), `live_buffer`,
`primary`, `replay` and `last_chance`. Primary shards built from pretrain's
train pool carry the `no-swap-` prefix, which keeps them out of set C and the
`A.1` metrics. The prefix is dropped when they rotate to replay.

## Game Curriculum
- Scenarios: startpos, UHO, pre_opened, pre_opened_mini, vs_stockfish, vs_leela,
  random_init, piece_odds, piece_training
- UHO = Unbalanced Human Openings (UHO_XXL_2022_+100_+129.pgn)
- The mix is `game_probs` in the run's `config.yaml` (a path for when a task
  needs it, not an instruction to go look)
- Bootstrapped by pretraining on the historic corpus (older xc0 + lc0)

## Rescore
- Move quality is TSL (1000 x expected-score loss vs SF's best); CPL is secondary
- SF searches are time-based, with decided / busy / normal time tiers (constants
  at the top of `rescore.py`); its fixed-depth searches (controller plies, SF-ply
  checks) stop at `MAX_MOVETIME_RESCORE`. The moves SF plays have no time limit
- Also writes the search controller's training shards to `buffers/ctrl`
- SF plies of `vs_stockfish` games train on xc0's visits. Where SF played another
  move, SF scores both at its game depth + `SF_CHECK_EXTRA_DEPTH`: the two moves'
  shares swap by what SF's move gains (fully at `rescore_esl_blunder`), a bad SF move
  cuts the value target as an xc0 blunder does, and xc0's proofs override SF

## Validation Ladder
- Paired games from UHO positions (each played as both colors)
- Played every `validate_every_n_retrains` retrains against fixed-depth Stockfish
- Stockfish moves up a depth after two batches in a row scoring over 0.5, or one
  dominant batch (`dominant` in `validation.py`)
