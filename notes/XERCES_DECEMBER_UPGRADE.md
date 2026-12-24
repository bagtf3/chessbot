# Xerces December Upgrade

The current model is past epoch 800 and is improving too slowly and is not
strong enough. The next run tags bring a new model, new data and a cleaner
pipeline. No head-to-head gating: the new model becomes the model. If it
underperforms, try something else.

## Locked decisions
- Masked policy CE.
- Encoding: xc0-bpa (bit planes + attack counts, uint8). See
  `ROADMAP_MODEL.md`.
- No gating against sp14: pretrain, then go straight to selfplay.
- MCH labels: one best-known mate distance per ply plus its source (SF, xc0
  or lc0). Sources are treated as equal once the mate scout and sticky bounds
  are trusted. Mate distance is tracked for both the best and played move.

## Work items

1. **Controller retraining pipeline.** Save ~20% of positions at random
   during gameplay; rescore downsamples to ~10% by usefulness.
   - **NOT DONE (2026-12-15).** `ctrl_record` keeps all check-ins or none.
2. **Remove Qmm** everywhere, including the controller.
   - **DONE (2026-12-15)** in C++ and Python. The controller keeps the Qmm
     slots (slot 5 = Q, `lead[4]` = 0) until it is retrained (item 7).
3. **Architecture.** `m137_4g10t_d256s` won the speed test; results in
   `ROADMAP_MODEL.md`.
   - **DONE (2026-12-15).** Locked and pretraining.
4. **Encoding.** Locked: xc0-bpa. **DONE (2026-12-15)** for the pretrain corpus and model.
5. **Pretraining data post-process.** Full rebuild from raw sources; design
   in `PRETRAIN_DATA_BUILD.md`.
   - Backfill mate distances and convert to MCH labels.
   - Acceptance-sample to a denser set from the previous model's KL plus
     common positions.
   - **DONE (2026-12-15).** Shards built 2026-12-13 (commit 62ab775) with MCH
     labels and KL acceptance; shard size 5,120.
6. **Pretrain the next-gen model** (3-4 days).
   - **IN PROGRESS (2026-12-15).** `scripts/train/pretrain_v2.py` on lineage
     `m137_4g10t_d256s`: step-LR levels with patience, 2-pass minimum
     (213.6M samples), 3.5-pass cap (373.8M). Past 141M samples, at L3.
     Design in `PRETRAIN_TRAINER_PLAN.md`.
7. **Retrain the controller** on the new model. **NOT DONE (2026-12-15).**
8. **Selfplay pipeline update.**
   - Rescore cleanup.
   - Config cleanup.
   - SFServer: a single process with multiple engine threads.
     - Rescore submits whole games as bundles, so each engine reuses its TT
       across a game's positions.
     - Single positions from any sender other than rescore (gameplay moves)
       jump the queue.
     - Every request carries its own settings (depth, time limit, MultiPV,
       ...) over server defaults.
     - Lost or unanswered requests must never hang a game in play or a game
       under review: timeouts plus resubmit or fallback.
   - Retire the analyze pkls and the staging -> combined rebuild. Scored
     games are queryable as soon as rescore writes them, with no merge step.
     Store TBD (SQLite per run is a candidate).
   - Runner commands: tighten them so behavior does not depend on what else
     is happening when a command arrives.
   - MCH labels per ply going forward.
   - Mandatory adjudication: when either side proves a mate, stop the game
     and generate synthetic data that plays the mate out. More throughput and
     more MCH data.
   - **Status (2026-12-15):** MCH plumbing done end to end (ONNX `mch_out` ->
     infer -> raw cache -> node / `FlatEntry`; `root_mch_nn` and per-child
     `mch` in the ply log). Qmm / vscale / `scout_gate` keys out of
     `config.py`. Not started: rescore cleanup, SFServer, analyze-pkl
     retirement, runner commands, mandatory adjudication.
9. **Data migration.**
   - New layout, one folder per model lineage (`src/chessbot/layout.py`,
     `LineageLayout`):
     ```
     selfplay_dir/<lineage>/
         config.yaml        one per lineage
         runs/run0, run1, ...
         game_indices/game_index_run0.json, ...
         analysis/df_run0.parquet, ...
         models/
         csv/
         buffers/primary|replay|last_chance|historic_val
         staging/raw_games|analysis_staging
         ...
     ```
   - A run is 10 epochs: `run_for_epoch(epoch)` starts at `run0` (epochs 0..10,
     then `(epoch - 1) // 10` for 11+). Writers roll to the next `runN` folder
     on their own at the boundary. A bad run can be dropped whole.
   - Models (`models/`):
     - `pretrain.pt`: the model at pretraining exit, fixed.
     - `trainer.pt`: live Muon+AdamW stepped trainer weights.
     - `player.pt` + `swa_state.pt`: single live SWA player dragger (2.05M
       sample window).
     - `player_opt.pt`, `muon_opt.pt`, `wd_state.json`: optimizer & WD
       hysteresis state for `trainer.pt`.
     - `backup.pt`, `end_of_last_run.pt`, `run_minus5.pt`: trainer backups
       rotated from `trainer.pt` on each retrain (`epoch % 50 == 0` rotates
       `backup` to `run_minus5`; `epoch % 10 == 0` copies `trainer` to
       `end_of_last_run`; old `trainer` rotates to `backup`).
   - Paths: `init_paths` removed from `config.py`; `LineageLayout` owns all
     paths.
   - Game ids stay UUIDs; game logs use `.pkl.zst`, move-level SF analysis
     uses per-run `analysis/df_runN.parquet` (merged async from
     `staging/analysis_staging/` every 100 chunks).
   - **DONE (2026-12-21).** `LineageLayout`, trainer-only backup rotation,
     per-run `game_index_runN.json` and `analysis/df_runN.parquet`, and full
     backfill of all 6 legacy families (`16m_precond`, `16m_xc0hK6`,
     `20m_wdl3`, `18m_6c4t`, `18m_10c6t`, `m137_8c8t` — 2.01M games, 222M
     analyzed moves) are complete.
10. **pyfastchess.**
    - MCH + |Q| triggers mate scouts. Start from rough estimates, tune in
      selfplay.
    - Remove Qmm on the C++ side.
    - MCH atop Q replaces vscale, which also simplifies W_nt / W_t.
    - **DONE (2026-12-15)** except the trigger: scouts gate on parent MCH only
      (`scout_mch_gate` 0.12); the |Q| gate was removed. Also done: 128 B
      `MCTSNode` and `FlatEntry`, root-only stats moved to the tree,
      move-list signature on cache hits. CPU tests: 132 pass.
11. **Openings.** Find more unbalanced books; possibly generate them.
12. **Maybe: resumable games.**

## Order

### Phase 0: decisions that fix formats
- Encoding (4) and architecture (3): they set what 5 and 9 write and what 6
  trains.
- Qmm removal (2): changes controller inputs and what 1 saves.
- New data format: parquet schema, MCH label fields, directory layout. Fixed
  now so 5 and 9 write it once.

### Phase 1: start the pretrain (critical path)
- Post-process (5) and historic migration (9) in one pass into the new
  format.
- Pretrain (6). Phase 2 runs during it.

### Phase 2: during the pretrain
- Config cleanup first; everything else reads it.
- Rescore cleanup and SFServer together: rescore becomes an SFServer client,
  with MCH labels and parquet output built in.
- pyfastchess (10): Qmm out, MCH scout trigger, mandatory adjudication with
  synthetic playout.
- Controller data pipeline (1), with features matching the new model's
  outputs (MCH included).
- Directory layout, runner commands, ONNX/TRT export for the new
  architecture.

### Phase 3: new model online
- Start selfplay with the new model.
- Retrain the controller (7). The old controller does not fit the new
  model's inputs, so it needs a bootstrap. Open choice:
  - Run without a controller at a reduced `sims_max` while collecting
    controller data, or
  - Run the collector on the new model first, then train.
- Tune MCH scout thresholds in selfplay.

### Phase 4: ongoing
- Unbalanced openings, found or generated.
- Resumable games, if wanted.
