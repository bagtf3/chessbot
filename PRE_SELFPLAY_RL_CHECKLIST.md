# Pre-Selfplay RL Checklist (Post-442M WSD+Muon Milestone)

Milestone achieved (2026-12-22): `wsd_swa_exp1` finished 400M+ `1e-4` Muon
`swa_shelf` at `442.8M` (`best_swa_kl = 0.5056` @ `437.7M`) and scored
**3493.7 Elo** (`111/126/19`, `CPL 1.43`, `TSL 3.57`) against `SF17d15` on
`val_test --quick-validation` with pure pretrain weights.

---

## Remaining

### 1. Validate MCH Training Data Quality in Live Selfplay Buffers
- Audit MCH targets, `md` coverage, mate-distance sign/magnitude, PV-generated
  plies vs normal plies, and quiet-position distribution in live `val_test`
  selfplay shards before scaling RL.

### 2. Re-evaluate Stockfish Rescore Reviewer Strength *(Partial)*
- **Done so far:** bumped `val_test/config.yaml` to `120ms / 180ms`, raised
  `RESCORE_SCALE_UP_1_BACKLOG` to `75` (`SCALE_UP_2_BACKLOG = 200`), and moved
  all SF moves & rescoring onto unified `SFServer` (`aef5a75`).
- **Remaining:** check if `120ms / 180ms` is strong enough against `438M+`
  Xerces (previously `-0.23` CPL on White vs `160ms` SF17) and sync `config.py`
  defaults once settled.

### 3. Retrain & Reshape Search Controller *(Mostly Done — Collecting Data)*
- **Done so far:** trained, verified, and deployed the 59-feat interim model
  (`controller_M_two_head_1024_noqmm.ctrl`); built & installed C++ v3 64-feat
  layout (`s1_d..s4_d`, `lead_contenders`, name-based column selection); wired
  live selfplay controller trajectory collection (`buffers/ctrl/`, `1,483/1,483`
  valid records); updated `collector.py` to v3.
- **Remaining:** let selfplay accumulate enough `buffers/ctrl/` trajectories,
  then train and promote the new 64-feat v3 controller.

### 4. Pretrain Script & Artifact Cleanup *(Partial)*
- **Done so far:** inventoried all pretrain checkpoints/CSVs (`pretrain_inventory.md`)
  and deleted `decay_exp_300m/` + `m137_4g10t_d256s` intermediates (10.35 GB freed).
- **Remaining:** reconcile the pretraining CSV narrative into one clean CSV and
  model set (`300M -> 400M -> 1e-4 Muon shelf`), update `pretrain_v2.py` with
  WSD + Muon + WD hysteresis + SWA shelf (remove dead Adam cosine + `fit_checkin`
  paths), and retire temporary side scripts (`decay_test_experimentation.py`, etc.).

### 5. Finish `val_test` Stress Test (Epoch 10 SF Validation) *(In Progress)*
- **Done so far:** 8 full selfplay + Muon retrain epochs (`ep 0 -> 7`) completed
  cleanly (`1,600 samp/s` pure fit, `gn 0.74–0.79`, `act_max 63.4`, 0 clips/skips;
  `vs_stockfish` scored `37W/97D/8L = 0.602` vs SF17 d15).
- **Remaining:** verify retrain #8 on the new streaming TRT + A/B/C/D pipeline,
  let `val_test` reach epoch 10 SF validation to confirm Elo gain, commit the
  latest working tree in `chessbot` + `pyfastchess`, and update
  `scripts/data/build_pretrain_shards_v2.py` paths if ever re-run.

---

## ALREADY DONE

### 1. [DONE] 2M vs 4M SWA Window Confirmatory Test
- Passed (`+2.05M -> +4.71M` steady state: `top1_exact` `-0.015%`,
  `value_q_corr` `-0.00015`, `total_KL` `+0.0011` — keeps ~84% of the 4M SWA
  bonus at half the RL lag).
- Throwaway script, watcher, and CSV deleted.

### 2. [DONE] Enspeedify `mate_scout` + `sign(mch)` One-Siding (`pyfastchess`)
- 1.28–1.31x speedup via `CheckInfo` (1.25x) + king-first `is_checkmated`
  (1.03x); 0 mismatches across 88M moves / 7.6M positions; `kClockEvery = 32`;
  `finish_depth` tested and removed (4–11x slowdown, 360ms stall).
- Added `sign(mch)` one-siding (`ScoutLimits.side`, white-POV `mch_mean` ->
  STM-POV): `+9.1` extra proofs (+2.1%) at `100us` warm TT with `0.21%` prod
  wrong-sign rate (4–11x below break-even). Rebuilt & installed.

### 3. [DONE] Selfplay Retrainer End-to-End Verification & Speedups
- Verified live across 8 full `val_test` retrains: `trainer.pt` + `player_swa`
  + `adam` + `muon` (`ga=4, ns=5`) + `wd_state.json` restored cleanly with `0`
  skips, `0` clips, `gn 0.74–0.79`, `act_max 63.4`, `9` SWA updates/epoch
  (`368,640` samples/epoch at `1,600 samp/s`).
- Added `cudnn.benchmark = True`, background `VRAM_CHUNK` prefetch, removed 3x
  per-microbatch `.item()` syncs, raised `MAX_GRAD_SCALE` to `2**16`, and
  removed dead `train_on_stockfish`.

### 4. [DONE] Endgame Search Dynamics Audit & Fixes
- Completed full audit (`endgame_dynamics_audit.md`) of `Q`, `mch`,
  `StickyBounds`, `MateLock`, and `forced_visits`.
- Implemented & built: `mch_lambda` (`1.0` default — A/B sweep showed `-10.8%`
  CPL `4.851 -> 4.327` at 0 extra sims), proven-root stop once `proof_move`
  leads in visits, `only_survivor` stop, expert-turn spin-loop fix, and C++
  cleanups (`MateTT` before `FlatCache`, proven root child seeding,
  `proven_lost` before `must_visit`, `cached_root_details`).
- Verified live across 833 games: `0 / 218` wrong-sign `|root_mch| >= 0.5` plies.

### 5. [DONE] Mandatory `proven_mate` Adjudicator with Full Mate-Line Training Data
- Implemented, built, and installed `MCTSTree::proven_pv()` and
  `pyfastchess.extract_proven_pv(..., first_move_uci=...)` (with 2ms fallback
  scout cap and checkmate verification guard).
- Wired selfplay adjudication (xc0, SF, and lc0 proofs) with pristine PV WDL,
  `md`, and policy (`pwht=1` attacker / `0` defender), unconditional `admit()`
  for any `md != 0`, and validation win-only adjudication (no PV appended).
- Verified live in `val_test`: **126 `proven_mate` vs 1 `checkmate`** (99.2% of
  mates caught early), 0 issues across all game logs; sample M13 and M15 proofs
  matched SF17 depth 63–69's exact #1 move within 2–3 moves of optimal mate.

### 6. [DONE] Retrain Pipeline, Validation CSVs, Buffers & `explore.py` Refactor
- Streamed background shard reader -> TRT inference server for `B` (2/50
  forever-holdout `historic_val`), `C` (2 unseen primary), and `A.1/A.2/A.3`
  (24 each = 368K); per-source floors (`xc0 >= 5120`, `lc0/sf >= 2048`),
  `no-swap-` excluded from `eval_overall.csv`.
- Post-train SWA before/after tracking on `C` and `D.1/D.2/D.3` (`10,240` per
  buffer) + free `tier_tracking.csv` from `D` (written after save) + full
  training vitals (`train_policy/value/mch_ce`, `lr`, `wd`, `act_trunk_max`,
  `grad_norm_mean/max`, `clips`, `nan_skips`, `amp_scale`, `fit_samp_s`).
- Removed `correction_buffer` / `lc0-` fast-track shards and `fit_checkin`;
  migrated `val_test` (50 forever-val shards seeded, `live + corr` merged).
- Fixed old CSV column names, added MCH / before→after / health panels to
  `plot_utils.py`, merged `explore_new_layout.py` -> `scratch/explore.py`,
  updated `XERCES.md`, and verified `16/16` CPU tests passing.
