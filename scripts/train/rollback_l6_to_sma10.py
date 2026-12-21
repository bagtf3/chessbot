"""Roll back a pretrain lineage to the end of L6 (ckpt_lr6_end.pt) and backfit
SMA(10) patience/best/window state into ckpt_latest.pt + CSVs.

Safe by default: runs in dry-run mode unless --apply is passed.
Stop the live pretrain process BEFORE running with --apply!

Usage:
    python scripts/train/rollback_l6_to_sma10.py --lineage m137_4g10t_d256s
    python scripts/train/rollback_l6_to_sma10.py --lineage m137_4g10t_d256s --apply
"""
import argparse
import json
import os
import shutil

import pandas as pd
import torch

from chessbot.config import Config

VAL_SMA_WINDOW = 10
WARMUP_SAMPLES = 409_600


def backfit_sma(ev_df, pre_df, window=VAL_SMA_WINDOW):
    """Recompute val_sma, best_val_sma, and patience across all rows up to
    the cutoff, resetting patience on each LR level transition."""
    vals = ev_df["val_loss"].astype(float).tolist()
    samps = ev_df["samples"].astype(int).tolist()
    levels = pre_df["lr_level"].astype(int).tolist()

    sma_col = []
    best_col = []
    pat_col = []

    win = []
    best = None
    pat = 0
    prev_lvl = None

    for i, (vl, smp, lvl) in enumerate(zip(vals, samps, levels)):
        if prev_lvl is not None and lvl != prev_lvl:
            pat = 0
        prev_lvl = lvl

        win.append(vl)
        if len(win) > window:
            win = win[-window:]
        sma = float(sum(win) / len(win))
        sma_col.append(sma)

        if smp > WARMUP_SAMPLES:
            if best is None or sma < best:
                best = sma
                pat = 0
            else:
                pat += 1
        best_col.append(best if best is not None else float("nan"))
        pat_col.append(pat)

    return sma_col, best_col, pat_col, win


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lineage", default="m137_4g10t_d256s")
    ap.add_argument("--apply", action="store_true",
                    help="Actually write patched ckpt_latest.pt and CSVs (stop pretrain first!)")
    args = ap.parse_args()

    root = os.path.join(Config().selfplay_dir, args.lineage)
    pre_dir = os.path.join(root, "pretrain")
    csv_dir = os.path.join(root, "csv")

    ckpt_l6 = os.path.join(pre_dir, "ckpt_lr6_end.pt")
    ckpt_latest = os.path.join(pre_dir, "ckpt_latest.pt")
    state_json = os.path.join(pre_dir, "run_state.json")
    eval_csv = os.path.join(csv_dir, "eval_progress.csv")
    pre_csv = os.path.join(csv_dir, "pretrain_progress.csv")

    if not os.path.exists(ckpt_l6):
        raise FileNotFoundError(f"Missing {ckpt_l6}")

    ck = torch.load(ckpt_l6, map_location="cpu", weights_only=False)
    s = ck["state"]
    cutoff = int(s["total_samples"])

    ev = pd.read_csv(eval_csv)
    pre = pd.read_csv(pre_csv)
    ev_cut = ev[ev["samples"] <= cutoff].copy().reset_index(drop=True)
    pre_cut = pre[pre["samples"] <= cutoff].copy().reset_index(drop=True)

    assert len(ev_cut) == len(pre_cut), (
        f"CSV row mismatch: eval={len(ev_cut)} vs pretrain={len(pre_cut)}"
    )
    assert int(ev_cut["samples"].iloc[-1]) == cutoff, (
        f"Last CSV sample {ev_cut['samples'].iloc[-1]} != ckpt cutoff {cutoff}"
    )

    sma_col, best_col, pat_col, last_win = backfit_sma(ev_cut, pre_cut)
    new_sma = sma_col[-1]
    new_best = best_col[-1]
    new_pat = pat_col[-1]

    print(f"Lineage:         {root}")
    print(f"Checkpoint:      {ckpt_l6}")
    print(f"Cutoff samples:  {cutoff:,}  (checkins={s['checkins']}, lr_level=L{s['lr_level']}, "
          f"level_samples={s['level_samples']:,})")
    print(f"Rows dropped:    {len(ev) - len(ev_cut)} L7 check-ins ({len(ev)} -> {len(ev_cut)})")
    print(f"Old (EMA) state: val_ema={s['val_ema']:.6f}  best={s['best_val_ema']:.6f}  "
          f"patience={s['patience']}")
    print(f"New (SMA10):     val_sma={new_sma:.6f}  best={new_best:.6f}  "
          f"patience={new_pat}/50")
    print(f"Last 10 vals:    {[round(x, 4) for x in last_win]}")

    if not args.apply:
        print("\n[DRY RUN] No files modified. Stop the live pretrain, then re-run with --apply.")
        return

    bak_dir = os.path.join(pre_dir, "backup_before_sma10_rollback")
    os.makedirs(bak_dir, exist_ok=True)
    for src in (ckpt_latest, ckpt_l6, state_json, eval_csv, pre_csv):
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(bak_dir, os.path.basename(src)))
    print(f"\n[BACKUP] Saved originals to {bak_dir}")

    # Patch CSVs
    pre_cut["val_ema"] = sma_col
    pre_cut["best_val_ema"] = best_col
    pre_cut["patience"] = pat_col
    ev_cut.to_csv(eval_csv, index=False)
    pre_cut.to_csv(pre_csv, index=False)

    # Patch checkpoint state from ckpt_lr6_end.pt and install as ckpt_latest.pt
    s["val_window"] = [float(x) for x in last_win]
    s["val_ema"] = float(new_sma)
    s["best_val_ema"] = float(new_best)
    s["patience"] = int(new_pat)
    tmp_ckpt = ckpt_latest + ".tmp"
    torch.save(ck, tmp_ckpt)
    os.replace(tmp_ckpt, ckpt_latest)

    # Keep run_state.json in sync
    with open(state_json, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)

    # Archive old EMA ckpt_lr6_end.pt so L6 writes a fresh one when SMA(10) drops
    ema_l6 = os.path.join(pre_dir, "ckpt_lr6_end_ema.pt")
    if not os.path.exists(ema_l6):
        os.replace(ckpt_l6, ema_l6)

    print("[APPLY] Done! Ready to restart pretrain_v2.py --lineage", args.lineage)


if __name__ == "__main__":
    main()
