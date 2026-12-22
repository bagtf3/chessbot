# Selfplay Suite

## Orchestration

`scripts/run_selfplay.py <run_tag>` starts a lineage run. All long-lived orchestration lives in `SelfPlayRunner` (`src/chessbot/selfplay_runner.py`), whose main loop manages worker health, game queueing, validation batches, rescoring, and retraining from one coordinator process.

### Lineage Layout (`LineageLayout`)
Every model lineage lives in its own self-contained folder under `SP_DIR/<lineage>/` (`src/chessbot/layout.py`):

- `config.yaml` and `validation_config.yaml` (required for validation rounds; no silent fallback to selfplay settings).
- `models/`: `player.pt` (active SWA model for gameplay/TRT), `trainer.pt`, `swa_state.pt`, `player_opt.pt`, plus rotation snapshots (`pretrain.pt`, `backup.pt`, `end_of_last_run.pt`, `run_minus5.pt`).
- `buffers/`: 3-stage replay pipeline (`primary/`, `replay/`, `last_chance/`, `historic_val/`, plus `live_buffer.pkl`, `correction_buffer.pkl`, `fit_checkin.pkl.zst`).
- `runs/run0`, `runs/run1`, ...: scored game logs grouped into 10-epoch macro-runs.
- `csv/`: `eval_overall.csv`, `validation_history.jsonl`, and training telemetry.
- `trt_cache/`: cached ONNX and fp16 TensorRT engine files.

### Processes & Servers
The runner coordinates a clean multi-process / multi-server fleet:

- **`xc0_server` (`infer_server.py`)**: owns the fp16 TensorRT sessions for `player.pt` and serves batched GPU inference to all `xc0` worker processes over IPC pipes. Released cleanly before each retrain so training gets the full GPU.
- **`xc0` workers (`looper.py`)**: each runs `GameLooper` over up to `games_at_once` concurrent games, delegating GPU inference to `xc0_server` and Stockfish/Lc0 moves to `SFServer` / `Lc0Server`.
- **Unified `SFServer` (`sf_server.py`)**: one thread-pooled Stockfish server owned by the runner that services **all** Stockfish work — paired validation moves, `vs_stockfish` gameplay moves, and whole-game rescoring bundles:
  - **Dynamic priority**: while any validation move is queued or in-flight, priority is `validation > rescore > selfplay`; otherwise `selfplay > rescore` (with worker-0 anti-starvation pulling rescore first when backlog ≥ 100). Between plies of a rescore game, workers immediately preempt to serve any waiting validation move.
  - **Dynamic scaling**: starts at `rescore_n_sf_workers` (4 base workers), scales up to 5 at 100+ rescore or play backlog, up to 6 at 200+, and retires extra workers cleanly back to 4 once both backlogs drop below 10.
  - **In-flight watchdog**: times only active in-flight work (refreshing per ply during rescore), force-closes hung engines via non-blocking `close()`, and retries up to `MAX_RETRIES` with worker ownership checks so no game or rescore job can hang.
- **`Lc0Server` (`lc0_server.py` + `RequestRouter`)**: owns the distilled Leela TRT engine on a separate priority queue (`vs_leela` gameplay moves ahead of teacher blunder-confirmation chains).
- **Retrain worker (`retrain_worker.py`)**: spawned fresh as a separate process when `primary/` reaches its shard trigger, so Windows WDDM tears down the training CUDA context cleanly when the retrain exits.

### Queueing & Validation Priority
Selfplay games and paired validation games ride `game_q` (with `vs_stockfish` games routed to `sf_q`). When a validation batch fires (256 paired UHO games at `SF17d15+` using `validation_config.yaml`), all 256 validation specs are queued first and `val_draining_to_workers` holds back selfplay refills until every validation game has been picked up by workers.

### Quick Validation Mode (`--quick-validation`)
`python scripts/run_selfplay.py <run_tag> --quick-validation` runs a dedicated Elo benchmark of `models/player.pt`:

- Queues one full validation batch immediately (bypassing warmup and epoch cadence) and queues zero selfplay games.
- Skips spawning `Lc0Server` and disables retrains.
- Keeps Stockfish rescoring enabled so finished validation games report full `CPL`, `TSL`, `KLv`, and `KLp`.
- Auto-stops cleanly once all validation games and their rescoring complete, writing the result to `csv/validation_history.jsonl`.

![Selfplay telemetry](../images/selfplay_telemetry.JPG)

## GameLooper

`GameLooper` manages up to `games_at_once` concurrent `ChessGame` instances registered with a single C++ `MCTSForest` (`pyfastchess`), which owns leaf collection, `xc0-bpa` board encoding, and cache resolution across all games at once.

Each loop iteration:

1. `forest.resolve_all_inflight()` — expand and backprop leaves whose NN results arrived last iteration.
2. `tree.collect_many_leaves(this_mbs, max_fastpath)` — gather new leaf nodes needing NN evaluation. Cache hits, proven sticky-bound nodes, and terminals resolve entirely in C++.
3. `forest.get_all_encoded()` — one C++ call returns `(keys_np, enc_np)` (`uint8 [N, 1349]` `xc0-bpa` rows).
4. `format_and_predict()` — sends `macro_batch` chunks to `xc0_server`, receiving `(policy_logits [B, 1858], wdl [B, 3], mch [B, 1])`, and bulk-inserts them into the C++ raw cache (`raw_cache_bulk_insert_np`).
5. Finished games are serialized to `staging/raw_games/` and sent on `recent_q` for `Rescorer` + `SFServer` processing, and `pull_from_queue()` refills the worker's active slots.

**Pause & reload.** At a retrain boundary, the runner pauses `xc0` + `lc0`, waits for `xc0_server` to release its TRT sessions so VRAM is free for training, then rebuilds the TRT engine on the updated `player.pt` and unpauses the fleet with the new epoch number.
