# Pre-Selfplay RL Checklist (Post-442M WSD+Muon Milestone)

Milestone achieved (2026-12-22): `wsd_swa_exp1` finished 400M+ `1e-4` Muon
`swa_shelf` at `442.8M` (`best_swa_kl = 0.5056` @ `437.7M`) and scored
**3493.7 Elo** (`111/126/19`, `CPL 1.43`, `TSL 3.57`) against `SF17d15` on
`val_test --quick-validation` with pure pretrain weights.

---

## Remaining

### 1. Audit Validation & CSV Schemes for Retrainer
- Audit `csv/eval_overall.csv`, `eval_historic.csv`, `eval_xc0.csv`,
  `eval_lc0.csv`, `eval_sf.csv`, `tier_tracking.csv`, and
  `validation_history.jsonl` for consistency across the pretrain-to-RL handoff.
- Clean up retired/stale artifacts (`patience_tracking.csv`, `samples` counter
  continuity, and whether to seed `buffers/historic_val` with 40 unseen pretrain
  val shards).

### 2. Validate MCH Training Data Quality in Live Selfplay Buffers
- Audit MCH targets, `md` coverage, mate-distance sign/magnitude, PV-generated
  plies vs normal plies, and quiet-position distribution in live `val_test`
  selfplay shards before scaling RL.

### 3. Re-evaluate Stockfish Rescore Reviewer Strength *(Partial)*
- **Done so far:** bumped `val_test/config.yaml` to `120ms / 180ms` and raised
  `RESCORE_SCALE_UP_1_BACKLOG` to `75` (`SCALE_UP_2_BACKLOG` kept at `200`).
- **Remaining:** check if `120ms / 180ms` is strong enough against `438M+`
  Xerces (previously `-0.23` CPL on White vs `160ms` SF17) and sync `config.py`
  defaults once settled.

### 4. Retrain & Reshape Search Controller
- Update controller feature shape now that `qmm` is removed.
- Design a repeatable controller retraining scheme on the new `xc0-bpa` + MCH
  lineage data.

### 5. Pretrain Script & Artifact Cleanup *(Partial)*
- **Done so far:** inventoried all pretrain checkpoints/CSVs (`pretrain_inventory.md`)
  and deleted `decay_exp_300m/` + `m137_4g10t_d256s` intermediates (10.35 GB freed).
- **Remaining:** reconcile the pretraining CSV narrative into one clean CSV and
  model set (`300M -> 400M -> 1e-4 Muon shelf`), update `pretrain_v2.py` with
  WSD + Muon + WD hysteresis + SWA shelf (remove dead Adam cosine paths), and
  retire temporary side scripts (`decay_test_experimentation.py`, etc.).

### 6. Finish `val_test` Stress Test (Epoch 10 SF Validation) *(In Progress)*
- **Done so far:** 6 full selfplay + Muon retrain epochs (`ep 0 -> 5`) completed
  cleanly overnight (`ep 0` SF17 d15 validation scored **3489.04 Elo**; `val_loss`
  dropped `2.846 -> 2.603`; `top1` climbed `53.2% -> 58.3%`).
- **Remaining:** let `val_test` reach epoch 10 SF validation to confirm Elo gain,
  commit the working tree in `chessbot` + `pyfastchess`, and update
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
- Verified live across 6 full `val_test` retrains (better than a mock):
  `trainer.pt` + `player_swa` + `adam` + `muon` (`ga=4, ns=5`) + `wd_state.json`
  (`wd 0.0152`) restored cleanly with `0` skips, `0` clips, `gn 0.74–0.79`,
  `act_max 65.8`, and `9` SWA updates per epoch (`368,640` samples/epoch).
- Added `cudnn.benchmark = True`, background `VRAM_CHUNK` prefetch, removed 3x
  per-microbatch `.item()` syncs, and raised `MAX_GRAD_SCALE` to `2**16`.
- Removed dead `train_on_stockfish` flag.

### 4. [DONE] Endgame Search Dynamics Audit & Fixes
- Completed full audit (`endgame_dynamics_audit.md`) of `Q`, `mch`,
  `StickyBounds`, `MateLock`, and `forced_visits`.
- Implemented & built: `mch_lambda` (`1.0` default, clamped `[0, 1]`),
  proven-root stop once `proof_move` leads in visits, `only_survivor` stop,
  expert-turn spin-loop fix (`looper.py`), and 4 C++/Python cleanups (`MateTT`
  before `FlatCache`, proven root child seeding, `proven_lost` before
  `must_visit`, `cached_root_details`).
- Verified live across 833 games: `0 / 218` wrong-sign `|root_mch| >= 0.5` plies,
  and MCTS backprop crushed every raw `mch_nn` hallucination to `cpl = 0`.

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
