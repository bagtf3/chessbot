# December upgrade: high-level review

## Context
sp14 is past epoch 800 and improving too slowly. December brings a new model
(25-30M, smolgen / d512, masked CE, MCH head), new pretraining data and a
cleaner pipeline. Goals: play better chess, and a codebase the user can read
and hold in their head again by the end of the month. This pass looks for
blind spots and underestimated effort in `XERCES_DECEMBER_UPGRADE.md`, and
notes chances to simplify. Read-only; nothing was run.

## Blind spots and big underestimates

1. **Pretrain does not use masked CE.** `scripts/train/
   bootstrap_model_async_sparse_pkl.py:780-795` uses plain `F.cross_entropy`
   plus the old gate BCE. Only retrain (`train_pytorch.py:874-885`) is
   masked. Fix: one trainer module used by both pretrain and retrain
   (the two paths also duplicate checkpoint load, LR schedules and densify
   helpers).
   - **Status 2026-12-15: masked CE DONE** in `scripts/train/pretrain_v2.py`
     (masked to legal). The old pretrainer is deleted. Shared trainer module
     with retrain: NOT DONE (pretrain_v2 and `train_pytorch.py` are separate).

2. **The historic corpus cannot be post-processed in place.** The 12,237
   shards (~20 GB) at `training_data/pretrain_shards` hold only
   `(x, policy, wdl, source)`: no FEN, no game id, no mate info. MCH backfill,
   KL-based acceptance sampling and any encoding change all need a
   **rebuild from the source per-game pkls** (17 run tags plus the lc0
   sources), via `scripts/data/build_pretrain_shards.py`. This is the largest
   hidden job and sits on the critical path.
   - **Status 2026-12-15: DONE.** Rebuilt from source game pkls + lc0 by
     `scripts/data/build_pretrain_shards_v2.py` (commit 62ab775, 2026-12-13);
     xc0-bpa rows, MCH from mate distances, KL acceptance sampling. Design
     and test results in `PRETRAIN_DATA_BUILD.md`.
   - Mate labels can come from the pyfastchess mate scout run offline (CPU,
     no NN, no SF), plus the SF mate fields already in the game records.
   - Previous-model KL needs one GPU inference pass over the whole corpus.
   - The acceptance rule (`Rescorer.admit`, `rescore.py:849-866`) is
     15 lines. Lift it into a pure function shared by rescore and the
     corpus build.

3. **The sample format has no room for MCH.** Samples are positional tuples
   (7-tuple live, 4-tuple pretrain, told apart by length,
   `replay_buffer.py:149-160`). Replace them with named fields in one format
   for live shards, pretrain shards and the migration. Decide this before
   item 2.
   - **Status 2026-12-15: PARTIAL.** Pretrain shards have the new format
     (`.pkl.zst`, `pretrain_data.py`). Live selfplay shards are still the
     7-tuple pkl.gz.

4. **The model output layout is hardcoded end to end.** Adding MCH touches
   `forward` (2-tuple), both losses, `make_pt_infer`, `export_ts_to_onnx`
   (`train_pytorch.py:1133-1180`), `infer_ort_trt.py:79-100`, and in C++ the
   `raw_cache_bulk_insert*` bindings, `RawEntry`, `CacheEntry` (48-byte
   `static_assert`, `cache.hpp:44-50`) and a node field set in
   `apply_result` and on the cache fast path (`mcts.cpp:792`). Do it once,
   with named outputs.
   - **Status 2026-12-15: DONE except named outputs.** MCH flows through the
     model, `make_pt_infer`, ONNX export (`mch_out`), ORT/TRT, the infer
     server, `raw_cache_bulk_insert*`, `RawEntry`, `FlatEntry` and the node.
     Outputs are still a tuple, told apart by length (2 = old model).

5. **An encoding change goes deeper than Python.** `HISTORY_K` and widths are
   compile-time C++ constants (`backend.hpp:49-82`). `xc0h_K=6` is
   repeated in every VARIANT. `opening_counts` keys on `x`, so its counts
   reset. Opening counts and the corpus rebuild both follow from this
   decision.
   - **Status 2026-12-15: DECIDED** (xc0-bpa) and used by the pretrain corpus and
     `m137_4g10t_d256s`. Selfplay-side bring-up not verified yet.

6. **Controller retraining on live data is more than logging.**
   - `ctrl_record` (`binding.cpp:882-940`) already captures the 48-value
     context and the 64-value check-ins, but not the per-child N/Q that
     collector.py logs.
   - Stability labels need the search continued past where the controller
     stopped (collector.py runs to a stage ceiling). Sampled plies need a
     forced longer search, which costs throughput.
   - Quality labels need SF evals of each check-in leader, so this depends
     on SFServer.
   - The new network changes 12 of the 48 context values and removing Qmm
     drops 5 of the 64 check-in values (`CTRL_FEATURE_VERSION` bump). The
     current controller cannot run on the new model. Plan the bootstrap
     explicitly (see Order).
   - **Status 2026-12-15: NOT DONE.** Qmm is gone from C++; its check-in slots
     are kept for the 64-feature controller (slot 5 = Q, `lead[4]` = 0).
     `ctrl_record` still captures every check-in; no 20% sampling and no
     per-child N/Q yet. Controller retrain pending.

7. **Mate adjudication needs a training-target definition.**
   - The playout can follow `proof_move` node to node or through MateTT.
   - Still undefined: the targets for proven plies (value 1/0/0, single-move
     policy; listed in ROADMAP_SEARCH as not done).
   - Also undefined: how adjudicated games count in stats, the controller
     data and validation games against SF.
   - The hook goes in `mcts_utils.py` after `best()` returns `"proven"`
     (:163), next to the resign and max-length logic.
   - **Status 2026-12-15: NOT DONE.**

8. **The MCH scout trigger reads the parent node.** The scout runs before the
   leaf's own NN eval (`mcts.cpp:2449-2453`, called at :783/:804), so the
   trigger needs MCH stored on the parent node or taken from the cache entry.
   That is why item 4 must add MCH to the node.
   - **Status 2026-12-15: DONE.** MCH is on the node (`nn_mch`, backed-up
     `M_sum`) and in `FlatEntry`. The scout gates on the parent's mean MCH
     only (`scout_mch_gate`, default 0.12); the |Q| gate (`scout_gate`) is
     removed.

9. **SFServer has two different live clients.**
   - The rescore threads: movetime tiers, backlog autoscaling, and the runner's
     `add/kill sf worker` commands.
   - The per-worker `StockfishThread`: fixed-depth play with the depth ladder
     (`sync_sf_depth`), MultiPV explore, and a hash clear on model reload.
   - Both, plus the autoscaling, move into the server.
   - Shape (decided): one SFServer process, multiple engine threads.
     Rescore sends whole games as bundles for TT reuse. Single positions
     from other senders get priority. Each request can override the server
     defaults (depth, time limit, MultiPV, ...).
   - Robustness means no hangs, not exception logging. A lost or unanswered
     request must not stall a game in play or a game under review: per-request
     timeouts, resubmit or fallback, and no client waits forever.
   - **Status 2026-12-15: NOT STARTED.**

10. **The parquet migration has many readers.**
    - `analyze_results_combined.pkl` and `game_index.json` are read by
      rescore crash recovery (`get_unprocessed`, which relies on a
      write → index → delete order), the runner, `review.GameViewer`,
      `val_test`, `run_validation_only`, the data scripts and
      `experimentation/corpus.py`. (`review_cli` deleted 2026-12-15.)
    - Design the schema first: per-game rows plus per-ply rows that carry
      the MCH fields, best/played mate distance and source.
    - `rescore.init_analyzer` loads the combined pkl only to build
      `games_seen`.
    - **Status 2026-12-15: NOT STARTED.**

11. **No regression net for a rewrite of this size.** Add CPU-only golden
    tests before refactoring rescore and the runner: a few saved game logs →
    expected training samples, lean records and index rows. Without them the
    rewrite can silently change the training data.
    - **Status 2026-12-15: NOT DONE.** pyfastchess has CPU tests for the MCH /
      128 B layout work (`tests/test_mch_and_layout.py`); chessbot golden
      tests do not exist yet.

## Simplification opportunities

**Delete (dead today):**
- `model.py:462-2155`, about 1,700 lines of old architectures, plus
  `FALLBACK_ARCH` in `train_pytorch.py:21`.
  - **2026-12-15: KEPT by decision.** `model.py` stays as is; m137_8c8t must
    still run. `FALLBACK_ARCH` is still there.
- `legacy_models.py` (TF only) and `tf_thread.py` (not imported).
  - **DONE 2026-12-15.** Both deleted.
- TF/tfrec paths: `pretrain.py:81-200`, `replay_buffer.py:163-195`, the
  hang workaround at `retrain_worker.py:180`, and
  `bootstrap_model_async_tfrec_pt.py`.
  - **DONE 2026-12-15.** `pretrain.py` deleted whole (with its 4 importers:
    `bootstrap_model_async_sparse_pkl.py`, `fp16_harden_finetune.py`,
    `gatereg_finetune_exp.py`, `repair_sidestream.py`; pretrain_v2 replaces
    them). `read_tfrec_gz_shard` removed from `replay_buffer.py`; shards are
    pkl.gz (selfplay) or pkl.zst (pretrain). The `os._exit(0)` in
    `retrain_worker.py` is kept by decision; its comment no longer cites TF.
    No TensorFlow import is left in chessbot.
- About 15 stale scripts: the tfrec builders/converters, `int8/` POCs,
  one-off finetunes and benches.
  - **DONE 2026-12-15.** Gone: the `tfrec_to_delete/` folder (10 tfrec-era
    scripts incl. `bootstrap_model_async_tfrec_pt.py`, `legacy_models.py`),
    the one-off finetunes above and `scripts/bench/infer_server_poc.py`.
    int8 POCs (`scripts/int8`, `src/chessbot/int8`) deleted 2026-12-15.
    Benches stay by decision.
- `utils.py:711-990` analysis helpers and the review.py SF analysis helpers.
  Their only callers are archived scripts.
- The debug pkl dump at `train_pytorch.py:956`.
  - **NOT DONE 2026-12-15** (still at `train_pytorch.py:957`).

**Delete (with the upgrade):**
- Qmm everywhere: 3 params, 5 node fields, the forced-visit slot,
  `mcts.cpp:1057-1136`, and the per-backup update that costs time even with
  the feature off.
  - **DONE 2026-12-15.** C++ (params, node fields, force slot, backup update),
    bindings, `config.py`, `mcts_utils.py`, collector and tests. Left:
    the Qmm column in `review.py` (now always blank).
- vscale, once MCH sits atop Q. This also simplifies the W_nt / W_t
  bookkeeping and the `vscale_gate_q` config.
  - **DONE 2026-12-15.** PUCT uses (W + M) / n; W_nt / W_t merged into W_sum.
    Left: `review.py:771` still checks `vscale_gate_q` and prints a stale
    note on every new log.
- Encodings other than the live one and the new one:
  `stacked_planes`, `encode_64_tokens`, `lc0_features`, the list version of
  `raw_cache_bulk_insert`, and the 1858 debug mask.
  - **NOT DONE 2026-12-15.**
- The bench/emulate functions in `mcts.cpp:2486-2599`.
  - **NOT DONE 2026-12-15** (`emulate_nn_result` was updated for MCH, not removed).

**Deduplicate:**
- `combine_analysis_staging` (rescore and review). Goes away with parquet.
- `random_init` and `short_fen`.
- Mate helpers, and the WDL/score conversions split between `utils.py` and
  `rescore.py`: one small `scoring` module.

**Split or move:**
- `rescore.py` (2,362) becomes: SF analysis client, targets + admission,
  game finalize + records, reports.
- `RecordKeeper` moves out of `review.py` into a telemetry module next to
  `console.py`. `review.py` keeps only the viewer.
- `selfplay_runner.py` (1,881): move commands into their own module with one
  state table, so each command's behavior is explicit per state (held,
  retraining, validating). Fleet/holds and retrain handoff become separate
  pieces.
- `model.py`: after the deletions it holds the live builder plus the
  candidates. Fold `build_pt_m137_franken` into the expandy builder as a
  width option instead of a second copy (2,688-2,972).
- `mcts.cpp` (2,600): selection/backup, controller features, introspection.
- `utils.py` (grab-bag) is spread into the modules that use it.

**Config (about 107 keys):**
- Move paths and runtime state out (`init_paths`, `run_tag`,
  `sampled_params`, ...) into a run-layout helper. That matches the new
  directory layout.
- Remove dead keys: `lc0_distill_batch_size`, `use_material_diff` (check in
  C++ first), `checkin_break`.
  - **2026-12-15:** the Qmm, vscale and `scout_gate` keys are removed from
    `config.py` (`scout_mch_gate` added). The keys listed here are not.
    The `m137_4g10t_d256s` and `selfplay17` `config.yaml` files still hold
    the removed keys and will not load until cleaned.
- About 30 keys are forwarded to C++ generically through `SEARCH_FIELDS`.
  Keep one list in C++ (`SEARCH_PARAMS`, `mcts.hpp:126-175`) as the source
  of truth.
- Off-by-default knobs to cut or move to experimental: the Qmm params, `dynamic_mbs*` and `value_bootstrap_at_sample` if unused.
  Sharp and contempt are live, so keep them.

**Prod vs experimental (not locked):**
- The C++ params already sit in one list, so the cut line is easy:
  production = core + ctrl + sticky bounds/scout + sharp + contempt.
- Python: `experimentation/` (3,500 lines, imported by nothing in the loop)
  plus the `sampleable` sweep machinery become the experimental side.
- A lighter alternative to two builds: one build, with experimental
  features in clearly marked modules/flags that prod config never sets.
  Decide once Qmm is gone and the remainder is visible.

**Working-knowledge aids:**
- One short ARCHITECTURE.md replacing `docs/`: the process diagram, data
  flow game → rescore → shard → retrain, and file roles.
- A module docstring at the top of each rewritten file.

## Revised order
0. **Decisions that fix formats:**
   - encoding;
   - architecture: smolgen vs d512, both already in model.py;
   - Qmm out;
   - **the sample format with named fields** (blind spot 3);
   - **the parquet game/ply schema** with the MCH fields;
   - the directory layout;
   - the proven-ply target definition.
1. **Groundwork (CPU, can start now):**
   - dead-code deletions;
   - golden tests;
   - the shared trainer with masked CE (blind spot 1);
   - named model outputs + MCH head in PyTorch/ONNX/ORT.
2. **Corpus rebuild (critical path):**
   - from the source game pkls into the new format;
   - offline scout mate labels;
   - previous-model KL inference (GPU, after the sp14 validation);
   - shared admit() rule;
   - opening counts rebuilt.
3. **Pretrain (3-4 days).** During it:
   - config rework;
   - rescore split + SFServer + parquet;
   - runner command state table;
   - pyfastchess: Qmm out, MCH through cache/node, MCH atop Q replacing
     vscale (simplifies W_nt / W_t), the MCH+|Q| scout trigger,
     adjudication + synthetic playout;
   - controller live-data capture with per-child N/Q and forced continuation
     on sampled plies;
   - TRT export;
   - historic run migration to the new layout.
4. **Bring-up.** The new model needs a controller before it can stop
   searches. Options:
   - run without a controller at reduced `sims_max` while collecting,
     then train;
   - or one collector pass on the new model first.

   Then tune the MCH scout thresholds in selfplay.
5. **Ongoing:** openings; resumable games maybe.

## Verification
- Golden tests pass before and after each refactor, CPU only.
- The corpus rebuild is spot-checked: sample counts, MCH label coverage, and
  the KL/admit distribution against live sp14 shards.
- The new trainer reproduces the current retrain loss on one sp14 shard.
- MCH plumbing: an ONNX → cache → node round-trip test in pyfastchess tests.
- End to end: a short selfplay smoke run on a val_test fork once the GPU is
  free.
