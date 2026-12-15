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
   - New layout, one folder per model lineage (December starts a new one):
     ```
     selfplay_dir/<lineage>/
         config.yaml        one per lineage
         runs/run1, run2, ...
         models/
         csv/
         buffers            one live + replay set, spanning runs
         ...
     ```
   - A run is 10 epochs: `run = epoch // 10 + 1`. Writers roll to the next
     `runN` folder on their own at the boundary. A bad run can be dropped
     whole.
   - Models: 5 files plus 1 optimizer checkpoint (for `player` only; a
     rollback to any other model restarts the optimizer).
     - `pretrain`: the model at pretraining exit, fixed.
     - `player`: current.
     - `backup`: the player before the last retrain.
     - `end_of_last_run`: the player at the last run boundary.
     - `run_minus5`: refreshed every 5 runs.
     - After pretraining, all 5 start as the pretrain model.
   - After a successful retrain, in this order:
     1. `epoch % 50 == 0`: old `backup` -> `run_minus5`
     2. `epoch % 10 == 0`: old `player` -> `end_of_last_run`
     3. old `player` -> `backup`
     4. new model (`.tmp`) -> `player`
     - `backup` and `end_of_last_run` share weights for one epoch after each
       run boundary. Accepted.
   - Paths: `init_paths` and the path logic in `config.py` go away, replaced
     by one layout helper used by every entry point.
   - Game ids stay UUIDs. Game pkls move to zstd (or whatever times fastest).
   - Old runs migrate by hand: `selfplayN` -> `runN`, some kept as test runs.
   - Historic shards are rebuilt from old games (new sample format, MCH) at
     the current historic location; the old set is deleted.
   - Open: scored-game store, game log retention.
   - **PARTIAL (2026-12-15).** The `m137_4g10t_d256s` lineage folder exists
     (`config.yaml`, `runs/run1`, `models/`, `csv/`, `buffers/primary|replay`,
     `pretrain/`). The layout helper, model rotation and run rolling are not
     built; `init_paths` is still in `config.py`.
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
