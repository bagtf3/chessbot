# Rescoring & Retraining

## Rescoring Overview

Raw selfplay games contain noisy outcome labels and visit distributions from the current model. Before any game enters the training buffers, `Rescorer` (`src/chessbot/rescore.py`) submits it as a **whole-game bundle** to the unified `SFServer`, which analyzes the game sequentially on a single Stockfish engine so consecutive plies reuse the transposition table (TT).

## Stockfish Analysis & MCH Labels

- **Sequential TT-local rescoring**: `SFServer` runs `SFRescoreThread.rescore_game()` over the full move sequence, keeping PV-skip, forced-move skip, and decided/normal/busy time tiers while preempting between plies if a validation move is waiting.
- **WDL value targets**: each ply's value target blends game outcome and Stockfish WDL (`0.5 * z_wdl + 0.5 * sf_wdl`), falling back to `z_wdl` if SF analysis is unavailable.
- **MCH (Mate-Closeness Head) labels**: `ply_md()` merges exact proven mate distances from Stockfish (`mate_distance`), game-line mate propagation (`consolidate_mates`), and Xerces's own exact C++ mate proofs (`xc0_mate_distance`, proven `lo == hi` only). Backed-up heuristic `mch` values never leak into `md` training labels. `mch_target(md)` converts signed mate distance to a soft target in `[-1, 1]`.

## Blunder Handling & Lc0 Teacher Chains

After Stockfish scores each ply against its best move:

- **Clean moves**: train on Xerces's own de-boosted MCTS visit distribution (`visits - boosted_N`).
- **True blunders**: routed to `Lc0Confirmer` (`lc0_server.py`), which runs multi-ply Leela confirmation chains on the blunder position. Confirmed teacher targets are written into dedicated correction shards (`lc0-*.pkl.zst`) so the network learns the refutation directly from a strong neural prior.
- **Unconfirmable blunders**: fall back to blending the visit policy toward Stockfish's best move when the mover did not win anyway.

## 3-Stage Buffer Rotation & Holdouts

Training samples are flushed from `live_buffer` and `correction_buffer` into zstd-compressed shards (`5,120` records/shard, `xc0-bpa` `uint8` format) and rotate through three buffer stages (`src/chessbot/replay_buffer.py`):

1. **`buffers/primary/`**: fresh selfplay + correction (`lc0-`) shards. When `primary/` hits its trigger count (288 shards), a retrain launches, draws a batch of primary shards (capping correction shards per draw), and moves trained shards into `replay/` (stripping `lc0-` / `no-swap-` prefixes).
2. **`buffers/replay/`**: second-pass training shards; once trained a second time, rotated into `last_chance/`.
3. **`buffers/last_chance/`**: third and final training pass before discard.

### Holdouts & `fit_checkin`
- **`buffers/fit_checkin.pkl.zst`**: long-running unseen holdout shard (`10,240` records) tracked across retrains.
- **Per-retrain primary holdout**: `sample_holdout_primary` draws unseen primary shards outside the training draw, explicitly excluding both `lc0-` correction shards and `no-swap-` pretrain-seeded shards so holdout metrics stay unbiased.
- **`mix_holdout_shards`**: mixes a small fraction of unseen held-out primary records into `fit_checkin` so the long-run holdout tracks the evolving selfplay distribution without ever leaking trained records.

## Retrain Worker & Explicit 1:1 Model Ownership

When `primary/` triggers a retrain, `SelfPlayRunner` spawns `retrain_worker.py` in a fresh process:

1. **Preload** (while selfplay still runs): loads `replay`, `last_chance`, `historic`, and `historic_val` (skipping empty optional directories cleanly) in CPU RAM.
2. **Pause & train**: signals the runner to pause `xc0`/`lc0` and release `xc0_server` VRAM, then runs `retrain_pt()` (`src/chessbot/train_pytorch.py`) under fp16 autocast with masked policy CE, WDL CE, and fp32 MCH BCE-with-logits (`2z`).
3. **SWA shadow & model rotation**: `retrain_pt()` trains `trainer.pt`, updates the SWA shadow (`swa_state.pt`), and exports the SWA weights to `player.pt`. `rotate_models()` maintains `backup.pt`, `end_of_last_run.pt` (every 10 epochs), and `run_minus5.pt` (every 50 epochs).
4. **Explicit 1:1 ownership (no hidden auto-swaps)**: `player.pt`, `trainer.pt`, `swa_state.pt`, and `player_opt.pt` are loaded strictly 1:1. Swapping `player.pt` affects *only* `player.pt` — retrain never silently auto-reseeds or overwrites `trainer.pt` / `swa_state.pt` / `player_opt.pt` from `player.pt`. If an operator wants to swap the trainer too, they swap `trainer.pt` (and sidecars) explicitly.
5. **Failure backoff**: if a retrain fails, `retrain_worker` prints the full traceback, leaves epoch/CSVs/weights untouched, skips the TRT rebuild, and waits for new primary shards before retrying.
