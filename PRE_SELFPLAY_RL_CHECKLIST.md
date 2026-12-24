# Pre-Selfplay RL Checklist (Post-442M WSD+Muon Milestone)

Milestone achieved (2026-12-22): `wsd_swa_exp1` finished 400M+ `1e-4` Muon
`swa_shelf` at `442.8M` (`best_swa_kl = 0.5056` @ `437.7M`) and scored
**3493.7 Elo** (`111/126/19`, `CPL 1.43`, `TSL 3.57`) against `SF17d15` on
`val_test --quick-validation` with pure pretrain weights.

`m137_4g10t_d256s` (`10t` / `27M`) aligned and ready for live selfplay RL!

---

## Remaining

### 1. Final Script Cleanup & Git Commit
- Delete approved temporary pretrain / experiment scripts (`pretrain_v2_wsd_swa_experiment.py`,
  `decay_test_experimentation.py`, `rollback_l6_to_sma10.py`, etc.).
- Remove `ctrl_debug/` reviewable-pkl writer once Claude verifies the collected
  `buffers/ctrl/` shards.
- Commit the working tree in `chessbot`.

---

## ALREADY DONE

### 1. [DONE] 2M vs 4M SWA Window Confirmatory Test
- Passed (`+2.05M -> +4.71M` steady state: keeps ~84% of the 4M SWA bonus at
  half the RL lag). Throwaway script, watcher, and CSV deleted.

### 2. [DONE] Enspeedify `mate_scout` + `sign(mch)` One-Siding (`pyfastchess`)
- 1.28–1.31x speedup via `CheckInfo` + king-first `is_checkmated`, 0 mismatches
  across 88M moves; `sign(mch)` one-siding (`+9.1` extra proofs at `100us` warm TT).

### 3. [DONE] Selfplay Retrainer End-to-End Verification & Speedups
- Verified across `val_test` retrains (`1,655 samp/s` pure fit, `0` clips/skips,
  `gn 0.74–0.79`, `act_max 63–66`, `9` SWA updates/epoch).

### 4. [DONE] Endgame Search Dynamics Audit & Fixes
- Implemented & built `mch_lambda`, proven-root stop, `only_survivor` stop,
  expert-turn spin-loop fix, and C++ cleanups (`0/218` wrong-sign `|root_mch| >= 0.5`).

### 5. [DONE] Mandatory `proven_mate` Adjudicator with Full Mate-Line Training Data
- Built `MCTSTree::proven_pv()` + `extract_proven_pv()`, wired pristine PV WDL /
  `md` / policy targets (`126 proven_mate` vs `1 checkmate`, 99.2% caught early).

### 6. [DONE] Retrain Pipeline, Validation CSVs, Buffers & `explore.py` Refactor
- Streamed TRT upfront `B/C/A.1/A.2/A.3` (4-slot `infer_ahead` + GPU scoring),
  post-train SWA `C` & `D.1/D.2/D.3` before/after + free `tier_tracking.csv`,
  full training vitals in `eval_overall.csv`, `correction_buffer` & `fit_checkin`
  removed, `plot_utils.py` updated, `explore_new_layout.py` merged into `scratch/explore.py`.

### 7. [DONE] Live MCH Buffer Quality & Stockfish Rescore Reviewer Strength
- Live MCH metrics verified healthy (`mch_mate_sign 99–100%`, `mch_hn_fp ~0.3%`,
  `mch_quiet_abs ~0.003`); SF rescore bumped to `130ms / 200ms` on unified `SFServer`.

### 8. [DONE] Search Controller (59-feat Prod + v3 64-feat Collection)
- Deployed 59-feat interim prod model (`controller_M_two_head_1024_noqmm.ctrl`);
  built v3 64-feat C++ layout; moved 395 MB of live `buffers/ctrl/` trajectories
  into `10t` (retrain v3 64-feat once enough shards accumulate).

### 9. [DONE] Pretrain CSV Reconciliation & `pretrain_v2.py` WSD+Muon Merge
- Exported unbroken `512K -> 442.8M` (`1,478` rows) `eval_historic.csv` into
  `10t/csv/` (`last_total_samples = 442,777,600`, `next_model_epoch = 0`).
- Merged `pretrain_v2_wsd_swa_experiment.py` into `scripts/train/pretrain_v2.py`
  with hardcoded WSD + Muon (`BS 1024 = 256 x ga4`, `ns=5`, WD hysteresis, SWA
  shelf), updated buffer seeding (`50` `historic_val`, `40` `live_buffer`), and
  automatic `eval_historic.csv` export.

### 10. [DONE] `val_test` Stress Test & `10t` (`m137_4g10t_d256s`) Launch Prep
- `val_test` completed ep 10 SF17 d15 validation at **122/124/10 (`0.719`, 110–0 as White)**;
  lowered dominance threshold to `>= 0.675` (`n >= 30`).
- `10t` synced with `val_test` configs (`n_epochs=1000`, `prior_clip_max=0.9`),
  all 6 `437.7M` `wsd_swa_exp1/models/` files, and clean zero-overlap buffers
  (`50` `historic_val`, `40` `live`, `121+147 no-swap-` `primary`, `288` `replay`, `288` `last_chance`).
