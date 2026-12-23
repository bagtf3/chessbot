# How Xerces Works

Reference for the pipeline, model and search. Rules and preferences for
agents live in `CLAUDE.md`.

## Board Encoding (the sauce)
64 integer tokens, one per square, always in STM-as-white orientation (flip via `sq ^ 56`).

| Token | Meaning |
|---|---|
| 0 | Empty |
| 1-5 | STM pawn, knight, bishop, rook, queen |
| 6 | STM king, no castling rights |
| 7 | STM king, kingside only |
| 8 | STM king, queenside only |
| 9 | STM king, both sides (BASE=9) |
| 10-18 | OPP pieces (same structure, +9 offset) |
| 19 | En passant square |

- Castling rights encoded into the king token — no separate planes needed
- EP encoded as a token ON the ep square — model gets spatial/file context for free
- History planes ARE used: `encoding_type=xc0h` with `history_K` past-ply boards stacked
  into the position embedding. The "AZ history planes are cargo cult" hypothesis was
  tested head-to-head against a no-history encoding and rejected decisively — history
  helps. Do not resurrect the no-history variant as a default.
- vocab_size=21 in all models

## Active Model Architecture
m137_8c8t: `build_pt_expandy_swiglu` (registry key `m13-7-8c8t-d256`):
- xc0h stem -> plain + gated expandy convs -> add pos -> FF + SwiGLU tx blocks,
  LayerNorm throughout
- Gated expandy: grouped 3x3 + 1x1 pointwise, sigmoid gate per square/channel
- Per-channel PReLU; tanh-gated attention on SwiGLU blocks
- Global accumulator tokens for W/D/L, SmartGate and from/to policy
- SmartGate: policy - scale * sigmoid(gate_raw), suppress-only, legality BCE gate loss
- PyTorch fp16 autocast
- Policy: 1858 legal logits scattered to 4288 flat
- Value: WDL 3-class softmax, STM-POV
- Inference: ORT+TRT fp16 via `infer_ort_trt.py` / `prepare_trt`
- Dims, block counts and init values live in the builder in `model.py` (a path
  for when a task needs them, not an instruction to go look)

## MCTS
- `MCTSTree` extends C++ `fasttree`, adds Python-side noise, sampling and per-move params
- `best()` returns 3-tuple: `(move_uci, method, xerces_top_if_sampled_diff)`
- Stopping: the search controller (C++, two-head ONNX model, check-ins every 100
  root visits). Stops are `ctrl` (heads agree) or `lock` (visit dominance); a
  low-quality lock is extended up to `ctrl_ext_max` times. It is the only stop
  rule; without it a search runs to `sims_max`. Design: `SEARCH_CONTROLLER.md`.
- Sims: `sims_ceiling`, `sims_schedule` by ply, scaled per move by
  the effort table; the controller's `ctrl_min_stop` is the floor
- c_puct scalar or `{ply: value}`; dirichlet noise per move

## Training Loop
- Workers play N games concurrently, batch NN inference centrally
- Finished games -> `Rescorer.analyze_and_rescore()` (post-hoc SF analysis per ply)
- Blunder detection -> visit redistribution -> flat 4288-dim policy targets
- `Rescorer.admit()` samples which plies enter the live buffer, which writes
  `SHARD_SIZE` record shards into `primary_buffer`
- Buffer and draw constants are at the top of `replay_buffer.py`

## Retrain Cycle
Code: `src/chessbot/retrain_worker.py`; launch and polling in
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
   replaced. Miss weights are not written to disk; `pwht`, `vwht`, and `mch_w`
   are mean-1 normalized.
5. Pause: `A.1` and `A.2` shards are shuffled and rewritten, the worker sends
   `retrain_ready`, selfplay drops the GPU, main sends `go`.
6. Train & post-eval: `retrain_pt` trains 1 pass from `trainer.pt` (Muon +
   SWA), scores `C` and `D.1/D.2/D.3` on the new SWA weights (before -> after
   deltas + free `tier_tracking.csv` from `D`), updates hysteresis `wd` (probed
   on `B`), and rotates `trainer.pt` / `player.pt`.
7. Rotate: `A.1 -> replay -> last_chance -> deleted`. `B` and `C` stay in place.
8. Report and resume: all `eval_*.csv` (including full training vitals + C/D
   before/after) and `validation_latest.png` saved, TRT rebuilt, selfplay
   unpauses.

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
- Scenarios: startpos, UHO, pre_opened, pre_opened_mini, vs_stockfish,
  random_init, piece_odds, piece_training
- UHO = Unbalanced Human Openings (UHO_XXL_2022_+100_+129.pgn)
- The mix is `game_probs` in the run's `config.yaml` (a path for when a task
  needs it, not an instruction to go look)
- Bootstrapped by pretraining on the historic corpus (older xc0 + lc0)

## Rescore
- Move quality is TSL (1000 x expected-score loss vs SF's best); CPL is secondary
- SF searches are time-based, with decided / busy / normal time tiers (constants
  at the top of `rescore.py`)

## Validation Ladder
- Paired games from UHO positions (each played as both colors)
- Score > 0.5 vs Stockfish fixed depth → increment depth
