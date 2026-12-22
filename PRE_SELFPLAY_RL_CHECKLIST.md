# Pre-Selfplay RL Checklist (Post-442M WSD+Muon Milestone)

Milestone achieved (2026-12-22): `wsd_swa_exp1` finished 400M+ `1e-4` Muon
`swa_shelf` at `442.8M` (`best_swa_kl = 0.5056` @ `437.7M`) and scored
**3493.7 Elo** (`111/126/19`, `CPL 1.43`, `TSL 3.57`) against `SF17d15` on
`val_test --quick-validation` with pure pretrain weights.

---

## Completed

### 1. [DONE] 2M vs 4M SWA Window Confirmatory Test
- Passed (`+2.05M -> +4.71M` steady state: `top1_exact` `-0.015%`, `value_q_corr` `-0.00015`, `total_KL` `+0.0011` — keeps ~84% of 4M SWA bonus at half the RL lag).
- Throwaway script, watcher, and CSV deleted.

### 2. [DONE] Enspeedify `mate_scout` (C++ `pyfastchess`, with Receipts)
- 1.28–1.31x speedup via `CheckInfo` (1.25x) + king-first `is_checkmated` (1.03x); 0 mismatches across 88M moves / 7.6M positions; `kClockEvery` kept at 32; `finish_depth` tested and removed (4–11x avg slowdown, 360ms stall).
- Added `sign(mch)` one-siding (`ScoutLimits.side`, white-POV `mch_mean` -> STM-POV): `+9.1` extra proofs (+2.1%) at `100us` warm TT with `0.21%` prod wrong-sign rate (4–11x below break-even). Rebuilt & installed.

---

## Queued

### 3. Mock-Test Selfplay Retrainer End-to-End
- Mock `train_pytorch.py` with pretraining shards to verify Muon (`grad_accum=4`,
  `ns_steps=5`), `player_opt.pt` + `muon_opt.pt` restore, `wd_state.json`
  hysteresis carry-over, `2.05M` SWA player dragger, and trainer-only backup
  rotation hold up cleanly over multiple retrains.

### 4. Review Validation & CSV Schemes for Retrainer
- Audit `csv/eval_overall.csv`, `eval_historic.csv`, `eval_xc0.csv`,
  `eval_lc0.csv`, `eval_sf.csv`, `patience_tracking.csv`, `tier_tracking.csv`,
  and `validation_history.jsonl` for consistency across pretrain-to-RL handoff.

### 5. Re-evaluate Stockfish Rescore Reviewer Strength
- `438M` Xerces averaged `-0.23` CPL (better than the `160ms` SF17 rescorer)
  over 51 White games and `1.43` CPL overall — the reviewer is now a peer at
  best, not a true expert.
- Evaluate raising `rescore_movetime_ms` / `rescore_movetime_validation_ms`
  (or depth/threads) and check throughput impact on `SFServer`.

### 6. Retrain & Reshape Search Controller
- Update controller feature shape now that `qmm` is removed.
- Design a repeatable controller retraining scheme on the new `xc0-bpa` + MCH
  lineage data.

### 7. Validate MCH Training Data Quality
- Audit MCH targets, `md` coverage, mate-distance sign/magnitude, and quiet
  position distribution in live selfplay buffers before scaling RL.

### 8. Understand & Audit Endgame Search Dynamics
- Trace how `Q`, `mch`, `StickyBounds`, `MateLock++`, and `forced_visits`
  interact in endgames and long mating nets; verify no edge-case stalls or
  blunder loops.

### 9. Mandatory `proven_mate` Adjudicator with Full Mate-Line Training Data
- Build a non-optional `proven_mate` adjudicator (policy, not a config flag)
  that also generates training records all the way from root proof to
  checkmate so selfplay doesn't lose high-value MCH endgame/mate data.

### 10. Pretrain Script & Artifact Cleanup
- Reconcile the pretraining CSV narrative into one clean CSV and model set
  (`300M -> 400M -> 1e-4 Muon shelf`).
- Update `pretrain_v2.py` with all WSD + Muon + WD hysteresis + SWA shelf
  learnings (remove dead Adam cosine paths).
- Delete unused intermediate pretrain checkpoints (landmines that shouldn't
  be accidentally loaded or shipped) and retire temporary side scripts
  (`decay_test_experimentation.py`, `swa_2m_confirmatory.py`, etc.).

### 11. Final End-to-End Review (5+ `val_test` Epochs)
- Run 5+ full selfplay + retrain + validation epochs in `val_test` to stress
  test the entire upgraded stack (`Muon` retrainer, `WD` hysteresis, `2M` SWA,
  `SFServer`, async `analysis/df_runN.parquet`, `mate_scout`) before going live.
- Also update `scripts/data/build_pretrain_shards_v2.py` if ever re-run
  (now that old `m137_8c8t_selfplay0..17` folders are merged into `m137_8c8t`).
