# Retrain & Validation Pipeline Refactor Plan

Clean, from-scratch retrain validation and buffer pipeline for selfplay RL.

---

## 1. Buffer & Shard Cleanup

- **Drop `correction_buffer` / `lc0-` fast-track shards**
  - All blunder-corrector and teacher samples route straight into `live_buffer` and regular primary shards.
  - Remove `CORRECTION_SHARD_PREFIX`, `is_correction_shard`, `correction_buffer.pkl`, and priority-draw logic in `replay_buffer.py`, `rescore.py`, `selfplay_runner.py`, `layout.py`.
- **Drop `fit_checkin` (rolling shard)**
  - Remove `fit_checkin.pkl.zst`, `ensure_fit_checkin_shard`, `mix_holdout_shards`, `HOLDOUT_MIX_FRAC`, and all `checkin_*` code in `replay_buffer.py`, `retrain_worker.py`, `train_pytorch.py`, `layout.py`.
- **Historic forever-holdout (`buffers/historic_val/`)**
  - Change `HISTORIC_VAL_SEED_SHARDS` from `40` → **`50`** (sampled from the 211 pretrain val shards, never trained on; remaining 161 seed the buffers).
  - Change `HISTORIC_VAL_DRAW_SHARDS` from `3` → **`2`** (`10,240` samples per retrain).
- **Proven-mate PV source tags**
  - Already tagged `'xc0'`, `'lc0'`, or `'sf'` by `proven_by` in `rescore.py` — keep as-is.

---

## 2. Upfront Prediction Sets (Before Training, Streamed on TRT)

All shards are read in a fixed order by a background reader thread and fed into `ServerModel` (TRT inference server, PyTorch fallback) as soon as each shard is read — zero randomization needed, order tracks buffer and source cleanly:

| Set | Source | Shards | Samples | Purpose |
|---|---|---:|---:|---|
| **B** | `buffers/historic_val/` | 2 of 50 | `10,240` | Forever-holdout forgetting canary → `eval_historic.csv` |
| **C** | `primary` (not in A.1, not `no-swap-`) | 2 | `10,240` | Unseen primary before → after generalization check (left in `primary` for a later retrain) |
| **A.1** | `primary` | 24 | `122,880` | Train + full unseen primary val (`eval_overall.csv`) + per-source val (`eval_xc0/lc0/sf.csv`) |
| **A.2** | `replay` | 24 | `122,880` | Train + miss weights |
| **A.3** | `last_chance` | 24 | `122,880` | Train + miss weights |

### Memory-safe streaming
- Score each shard chunk as it comes off TRT into compact per-sample scalar arrays (loss, KL, top-k, WDL, MCH) — never hold dense `(368K, 1858)` logits in RAM.
- From **A.1, A.2, A.3**, draw **`D.1`, `D.2`, `D.3`** (`10,240` random indices per buffer, source-agnostic, `30,720` total) and keep their before-preds (`wdl0`, `logits0`, `mch0`) + global `tier_p` / `tier_v` for the post-train comparison.

### Before-training validation rules
- **B** → full metrics → `eval_historic.csv`.
- **All of A.1** (`122,880`) → full metrics → `eval_overall.csv`.
- **A.1 split by source** → score and append when count meets floor (else skip that epoch; `model_epoch` column marks gaps cleanly):
  - `xc0`: floor **`5,120`** → `eval_xc0.csv`
  - `lc0`: floor **`2,048`** → `eval_lc0.csv`
  - `sf`: floor **`2,048`** → `eval_sf.csv`
- **C** → compute and hold before-metrics (`holdout_before_*`).

---

## 3. Weighting & Training Pass

- Compute `MISS_TIERS` / `MISS_FLOOR` over all `368,640` (`A.1 + A.2 + A.3`), combine with stored `pwht` / `vwht`.
- Guarantee mean-1 normalization on `pwht`, `vwht`, and `mch_w`.
- 1-pass Muon (`bs=256`, `ga=4` → eff `1,024`, `ns=5`, flat `lr=1e-4`, hysteresis `wd`) + SWA (`50×40K`).
- Capture full training vitals in `out_stats`:
  - `train_loss`, `train_policy_ce`, `train_value_ce`, `train_mch_ce`
  - `lr`, `wd`, `act_trunk_max`, `grad_norm_mean`, `grad_norm_max`, `clips`, `nan_skips`, `amp_scale`
  - `fit_s`, `fit_samp_s`, `prep_s`, `post_go_s`

---

## 4. After Training (New SWA Weights)

Repredict **`C` (`10,240`)** and **`D.1`, `D.2`, `D.3` (`10,240` each)** on the new SWA weights (~4s on GPU):

- **C before → after:** unseen primary generalization (`loss`, `policy`, `value`, `mch`).
- **D.1 / D.2 / D.3 before → after:** in-sample learning by buffer age (`primary`, `replay`, `last_chance` — `loss`, `policy`, `value`, `mch`).
- **`tier_tracking.csv` (free):** computed directly from `D.1 + D.2 + D.3` (`30,720` samples) using their global `tier_p` / `tier_v` — zero extra GPU predictions.
- Rotate buffers (`A.1 → replay`, `A.2 → last_chance`, `A.3 → discard`; `C` stays in `primary`).
- Write all CSVs atomically at the end of the retrain (no partial rows if training fails).

---

## 5. CSV Schema Summary

| File | Scope | Key Columns |
|---|---|---|
| `eval_historic.csv` | **B** (`10,240` forever-val) | `samples`, `model_epoch`, `n_val`, unified `pretrain_v2` policy/value/MCH cols |
| `eval_xc0.csv` | **A.1** (`source=='xc0'`, floor `5,120`) | same unified schema |
| `eval_lc0.csv` | **A.1** (`source.startswith('lc0')`, floor `2,048`) | same unified schema |
| `eval_sf.csv` | **A.1** (`source=='sf'`, floor `2,048`) | same unified schema |
| `eval_overall.csv` | **All of A.1** + train vitals + **C** & **D.1/2/3** before/after | unified A.1 metrics + `n_predicted` + train vitals + `holdout_before/after_*` + `d_primary/d_replay/d_last_chance_before/after_*` |
| `tier_tracking.csv` | **D.1 + D.2 + D.3** (`30,720`) | before/after by global miss tier (`top5`, `mid`, etc.) |

---

## 6. Plotting & `scratch/explore.py`

- **`src/chessbot/plot_utils.py`:**
  - Add **MCH** panel figure (KL, mate MAE, mate sign, HN FP, quiet abs) + MCH row in `plot_source_comparison`.
  - Add **Before → After** panel (unseen `C` + `D.1/D.2/D.3` deltas by buffer age).
  - Add **Training Health** panel (`train vs val`, `wd` + `act_trunk_max`, `grad_norm_mean/max`, `fit_samp_s`).
  - Drop dead `mass_on_legal` panel.
- **`C:\Users\bryan\repos\scratch\explore.py`:**
  - Merge `explore_new_layout.py` into `explore.py` and delete `explore_new_layout.py`.
  - Fix `"xc0"` source curve to load `layout.eval_xc0_csv` (not `eval_overall.csv`), and include `eval_historic.csv` when it has selfplay rows.
  - Keep clean `LineageLayout` loader, `RUNS` slice, validation color/sampleable splits, interactive Game Picker, One Game By ID, and All-Time Elo plot.

---

## 7. Files to Touch & Verification

1. `src/chessbot/layout.py` — remove `correction_buffer_file` & `fit_checkin_shard`.
2. `src/chessbot/replay_buffer.py` — remove correction buffer & `fit_checkin` helpers; update `HISTORIC_VAL_SEED_SHARDS=50`, `HISTORIC_VAL_DRAW_SHARDS=2`, source floors.
3. `src/chessbot/rescore.py` & `src/chessbot/selfplay_runner.py` — route blunder-corrector samples into `live_buffer`; remove `correction_buffer` save/load.
4. `src/chessbot/train_pytorch.py` — drop `checkin` arg; return full training vitals in `out_stats`; score `C` and `D.1/D.2/D.3` on new SWA weights + free `tier_tracking` from `D`.
5. `src/chessbot/retrain_worker.py` — streaming reader → `ServerModel` prediction for `B, C, A.1, A.2, A.3`; source-split scoring with floors; pass `C` & `D.1/D.2/D.3` to `retrain_pt`; write all CSVs at end.
6. `src/chessbot/eval_metrics.py` — accept pre-scored blocks / `before_after` / full `train_stats` / `n_predicted`; write unified CSVs.
7. `src/chessbot/plot_utils.py` & `C:\Users\bryan\repos\scratch\explore.py` — new panels + merge `explore_new_layout.py` → `explore.py`.

**CPU-only verification (no GPU):**
- Syntax/import check on all touched modules.
- CPU synthetic end-to-end test of streaming predictor + `A/B/C/D` scoring + CSV writing + `tier_tracking` + `plot_utils` rendering (Agg backend).
