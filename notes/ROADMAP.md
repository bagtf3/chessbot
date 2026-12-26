# Xerces Roadmap

Active, open work only. Completed features live in `notes/CHANGELOG.md` and git
history.

## Search

### Search controller (`notes/SEARCH_CONTROLLER.md`, `notes/CTRL_SELFPLAY_DATA.md`)
- **Retrain v3 64-feature controller (`top priority`):** live `m137_4g10t_d256s`
  is collecting `context48-v1/checkin64-v3` trajectories into `buffers/ctrl/`
  while still running the interim 59-feature model trained on `m137_8c8t`.
  Retrain once enough shards accumulate, then keep retraining periodically so
  the controller stays aligned with the current network.
- **Post-retrain tuning:**
  - `ctrl_ext_max` A/B (0 vs 2) on the same scenarios to measure direct value.
  - `ctrl_ext_q0` sweep (0.7 / 0.8 / 0.9) and check `ctrl_qual` / `ctrl_rej` on
    lock blunders (just above the bar vs 0.95+ blind spots).

### Mate scout & proofs (`notes/MATE_SCOUT_SPEEDUP.md`)
- **Next speed / depth ideas:** defender killers + TT refutation move, L2
  per-call scratch TT, and a checks-only deepening pass. df-pn is cancelled.
- **Trigger & budgeting:**
  - Gate beyond parent backed-up `|mch|` (e.g. `max(parent |mch|, leaf NN |mch|)`
    or scouting top-K root children) to catch quiet moves walking into mates.
  - Higher time budget or soft/hard depth-finishing cap on high-`|mch|` leaves.
  - Log per-game scout counts and the proof / disproof / timeout split.
- **Play & completeness:**
  - `naive_loser`: play normal MCTS when proven lost until mate distance drops
    below a threshold, avoiding sac-everything survival lines.
  - Perpetual-check draws; Syzygy inside proofs if lookup latency allows.
  - Reviewable log fields: `cd.nn_mch`, child NN WDL, proven bounds `lo`/`hi`,
    `end_plies`, `select_q`, keep `sims_max` in lean records, check per-child
    `visit_share > 1.0`.
  - Clean stale `qmm_*` and `vscale*` doc comments in `pyfastchess/src/mcts.hpp`.

### C++ search & cache performance (`scripts/bench/speedtest/`)
- **CPU/GPU overlap (main remaining win):** release the GIL around long C++
  calls (`collect_many_leaves`, `resolve_all_inflight`, batch encoders) and
  double-buffer GPU inference against the next leaf-collection batch.
- **Drop full 1858-float rows from `RawPolicyCache`:** gather legal logits
  directly from the numpy output buffer, cutting per-row copies, cache RAM, and
  the fp32 upcast in `infer_ort_trt.py`.
- **`expand_with_uniform_priors` -> `expand`:** store legal moves without
  writing unused uniform priors.
- **Micro-optimizations:** benchmark `/fp:fast` and `/GL` + `/LTCG` (recapture
  determinism baselines), gate the `back_up_along_path` chain-integrity
  `fprintf` behind debug, tune `n_fastpath`.
- **Async leaf prefetch:** side thread to warm cache (mainly useful for
  single-game / TCEC play).

## Model & Data

- **More unbalanced openings:** find or generate books beyond UHO (+99..+149)
  to keep curriculum pressure high.
- **Named model outputs:** replace length-2/3 output tuples with named outputs
  across `forward`, losses, `make_pt_infer`, ONNX export, and `infer_ort_trt.py`.
- **lc0 teacher monitoring:** track per-scenario blunder rates next to
  `eval_lc0.csv` so curriculum shifts are not mistaken for teacher drift.
- **Next pretrain iteration (`notes/PRETRAIN_TRAINER_PLAN.md`):** apply the
  7-level geometric LR ladder (`SMA(10)` patience, no `level_max`) and
  automated weight-decay hysteresis to `scripts/train/pretrain_v2.py` before
  the next fresh pretrain, and partition val shards disjointly in
  `seed_selfplay_buffers`.

## Infra & Finish-Up

### Rename leftovers
- Rename GitHub repo `chessbot` -> `xerces`, update `origin` remote and
  `mkdocs.yml` URLs.
- Spyder `save_dir` / `PYTHONPATH` still to check; `repos\chessbot` is a plain
  leftover folder.
- Push and archive `xerces_training` (`4cc98e9`), then `pip uninstall
  xerces_training`. Smoke-test `playxerces` on CPU.

### Config & orchestration
- **Config override rework:** single `config.yaml` with `validation_overrides`
  and `extension_overrides`, resolved once at game creation; single source of
  truth for `SEARCH_PARAMS` (`pyfastchess/src/mcts.hpp`); remove dead keys
  (`lc0_distill_batch_size`, `use_material_diff`, `checkin_break`, unused
  off-by-default knobs).
- **Rescore tuning:** add Syzygy to Z-correction for non-TB games; scale SF
  movetime by material rather than only decided / busy tiers.
- **Retrain worker robustness:** send incremental `saved` -> `rotated` ->
  `done` messages so a late crash never hides whether new weights or shard
  rotations landed; save `player_scaler.pt` atomically via `.tmp` + replace.
- **Runner command audit:** explicit state table (held / retraining /
  validating) for stdin commands, fleet holds, and retrain handoff in
  `selfplay_runner.py`.

### Code structure & cleanup (deletions require approval by name)
- **Split large files:** move `RecordKeeper` out of `analysis/review.py`; split
  `selfplay_runner.py` (commands / fleet / retrain handoff), `utils.py`, and
  `pyfastchess/src/mcts.cpp` (selection/backup, controller features,
  introspection).
- **Shared trainer helpers:** deduplicate checkpoint load, LR/WD, and densify
  helpers between `scripts/train/pretrain_v2.py` and `training/train_pytorch.py`.
- **RAM hygiene:** trim top-level heavy imports (`review`, `pyplot`, `pandas`,
  `IPython.display`, `chess.svg`) in `run_selfplay.py`, `looper.py`,
  `rescore.py`, and `utils.py` (~1 GB across worker processes).
- **Dead-code candidates:**
  - `scripts/train/pretrain_v2_wsd_swa_experiment.py` (already merged into
    `pretrain_v2.py`).
  - Audit `scripts/run_validation_only.py` for removed constants.
  - `analysis/review.py`: blank Qmm column and stale `vscale_gate_q` warning.
  - `training/train_pytorch.py`: unused `shorten_path`, `cpu_state`,
    `cpu_opt_state`, `enforce_pytorch_gpu_or_die`, `FALLBACK_ARCH`.
  - `selfplay/looper.py`: legacy `StockfishThread` fallback.
  - `pyfastchess`: unused encoders (`stacked_planes`, `encode_64_tokens`, list
    `raw_cache_bulk_insert`, 1858 debug mask) and bench/emulate helpers in
    `mcts.cpp` (verify callers first; lc0 teacher still needs `lc0_features`).
- **Docs rebuild:** replace stale markdown pages under `docs/` (keep
  `docs/images/` for `README.md`).

### Resumable games (soft shutdown, maybe)
- Save in-progress games at search boundaries and replay moves on restart so no
  games are lost on shutdown and remaining validation games can be consolidated.
- Hard requirement: 100% identical training data to an uninterrupted game; skip
  if that cannot be guaranteed.

## Parked Ideas (Not on the Agenda)

- **Non-blocking controller oracle thread:** dedicated C++ thread serving
  controller check-ins asynchronously while workers wait on GPU inference.
- **Dynamic game generation:** mine recent games (contested, under-explored, or
  miscalibrated lines) to build targeted selfplay starts.
- **Decided against (for now):** `playxerces` auto-following the newest run,
  `playxerces` ponder switch, C++ sim budget cap for `expert_move_sims`.
