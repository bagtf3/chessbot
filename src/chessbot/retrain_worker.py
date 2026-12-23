"""Retrain worker process. Spawned fresh (ctx.Process) for each retrain
cycle and torn down after -- a deliberate VRAM-reclaim policy, not an
artifact of the old subprocess-script approach it replaces. See
replay_buffer_redesign.md for the full design and message protocol.

Message protocol (msg_q, main -> worker):
  {"cmd": "preload"}
  {"cmd": "start"}
      Both sent back to back the moment the worker is spawned, which only
      happens once primary_buffer is full at PRIMARY_TRIGGER_SHARDS. The
      worker draws the replay and historic shards on preload and the primary
      and holdout shards on start. Once training has saved the model, the
      worker moves the trained primary shards to replay and deletes the drawn
      replay shards.
  {"cmd": "go"}
      Every selfplay worker has dropped its GPU sessions (or main gave up
      waiting). Training allocates only after this, or after GO_TIMEOUT_S.

Message protocol (result_q, worker -> main):
  {"cmd": "retrain_ready"}
      validation predicted, dataset built, about to train. Main pauses
      selfplay workers on receipt of this.
  {"cmd": "retrain_done", "ok": bool, "error": str or None,
   "train_stats": {"train_loss": float, "gn_mean": float}}
      training, save, and the validation report (console, csv rows with
      train_stats folded in, validation_latest.png) finished, or failed.
      Main rebuilds TRT and unpauses selfplay workers on receipt of this.
"""
import math
import os
import queue
import random
import sys
import time
import traceback
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from chessbot.config import Config
from chessbot.opening_counts import apply_historic_dup_weights
from chessbot.replay_buffer import (
    discard_files, ensure_fit_checkin_shard, is_correction_shard, list_shard_files,
    mix_holdout_shards, read_shard, rotate_to_last_chance,
    rotate_to_replay, sample_files, sample_holdout_primary, sample_records,
    sample_retrain_primary, stack_policies, write_shard_as,
    HISTORIC_VAL_DRAW_SHARDS, RETRAIN_HISTORIC_SHARDS, RETRAIN_HOLDOUT_SHARDS,
    RETRAIN_LAST_CHANCE_SHARDS, RETRAIN_PRIMARY_SHARDS, RETRAIN_REPLAY_SHARDS,
    SEED_SOURCE, SHARD_SIZE, VAL_HISTORIC_RECORDS, VAL_LC0_RECORDS,
    VAL_PRIMARY_RECORDS, VAL_SF_RECORDS, SF_SOURCE,
)
from chessbot.eval_metrics import last_total_samples, report_validation
from chessbot.utils import policy_metric_rows

# above the runner's RETRAIN_RELEASE_TIMEOUT_S so main's go normally wins
GO_TIMEOUT_S = 120.0
# validation rows predicted and scored per pass; the only dense
# (rows, POLICY_DIM) arrays ever held are this tall
VAL_CHUNK = 2048
# in-sample records scored at each patience eval: from the trained primary
# shards (correction shards excluded) and from the drawn replay shards
TRACK_RECORDS = 5_120
# training weights by the start weights' miss, KL(target || net), ranked over
# the whole training set per head: (top fraction, multiplier), a narrower
# tier overriding a wider one, and the bottom MISS_FLOOR (fraction,
# multiplier) for the smallest misses. A record whose stored weight is at or
# under KEEP_WEIGHT_MAX keeps it, times the multiplier; any other record takes
# the multiplier as its weight. retrain_pt then pins each head's mean to 1.
MISS_TIERS = ((0.25, 1.25), (0.15, 1.5), (0.10, 2.0), (0.05, 2.5))
MISS_FLOOR = (0.10, 0.5)
KEEP_WEIGHT_MAX = 0.5
# training-set records scored by score_tiers, start vs picked weights
TIER_RECORDS = 20_480


def tier_names():
    """Miss tier labels, bottom first: MISS_FLOOR, the middle, then one per
    MISS_TIERS entry, widest first."""
    fracs = [f for f, _ in MISS_TIERS] + [0.0]
    names = [f"bot{MISS_FLOOR[0] * 100:g}", "mid"]
    for hi, lo in zip(fracs, fracs[1:]):
        names.append(f"{lo * 100:g}-{hi * 100:g}" if lo else f"top{hi * 100:g}")
    return names


def load_records(paths):
    records = []
    for path in paths:
        records.extend(read_shard(path))
    return records


def shuffle_rewrite_primary(paths, records):
    """Shuffle already-loaded primary records across file boundaries and
    rewrite them, split evenly, back into the same filenames. Takes the records the caller already read rather than re-reading from
    disk. Returns the shuffled record list -- already the exact primary
    portion of the retrain set."""
    all_records = list(records)
    random.shuffle(all_records)
    bounds = np.linspace(0, len(all_records), len(paths) + 1).astype(int)
    for p, a, b in zip(paths, bounds[:-1], bounds[1:]):
        write_shard_as(all_records[a:b], p)
    return all_records


def miss_tiers(miss):
    """Each record's tier_names index from its start-weight miss."""
    tier = np.ones(len(miss), dtype=np.int8)
    tier[miss <= np.quantile(miss, MISS_FLOOR[0])] = 0
    for k, (frac, _) in enumerate(MISS_TIERS):
        tier[miss >= np.quantile(miss, 1.0 - frac)] = k + 2
    return tier


def miss_weights(tier, stored):
    """One head's training weights from its miss tiers (MISS_TIERS,
    MISS_FLOOR)."""
    mult = np.array([MISS_FLOOR[1], 1.0] + [m for _, m in MISS_TIERS])[tier]
    return np.where(stored <= KEEP_WEIGHT_MAX, stored * mult, mult).astype(np.float32)


def validate_slice(samples, wdl_pred, logits, mch_pred=None):
    """Value, policy, and optional MCH predictions for one validation slice
    from its start-pass predictions, VAL_CHUNK rows at a time. Input to
    eval_metrics.report_validation."""
    wdl, policy, top_target = [], defaultdict(list), []
    for i in range(0, len(samples), VAL_CHUNK):
        part = samples[i:i + VAL_CHUNK]
        w = wdl_pred[i:i + VAL_CHUNK]
        labels = stack_policies(part)
        for k, v in policy_metric_rows(logits[i:i + VAL_CHUNK], labels,
                                       labels > 0).items():
            policy[k].append(v)
        top_target.append(labels.max(axis=1))
        wdl.append(w)
    out = {
        "wdl_pred": np.concatenate(wdl) if wdl else np.zeros((0, 3), np.float32),
        "wdl_true": np.array([r[3] for r in samples],
                             dtype=np.float64).reshape(-1, 3),
        "source": [r[6] for r in samples],
        "policy": {k: np.concatenate(v) for k, v in policy.items()},
        "top_prob_target": np.concatenate(top_target) if top_target else np.zeros(0),
        "md_true": np.array([r[7] if len(r) > 7 and r[7] is not None else 0
                             for r in samples], dtype=np.int8),
    }
    if mch_pred is not None:
        out["mch_pred"] = np.asarray(mch_pred, dtype=np.float32)
    return out


def records_to_arrays(records):
    # x keeps its native dtype (uint8 for xc0-bpa/lc0, int16 for xc0h) and
    # x_to_device converts at the GPU boundary.
    X = np.stack([r[0] for r in records])
    # policies stay in record form (sparse or dense, mixed); retrain_pt
    # densifies one VRAM chunk at a time so the full (N, 1858) float32 stack
    # never exists
    P = [r[2] for r in records]
    Y = np.array([r[3] for r in records], dtype=np.float32)
    vwht = np.array([r[4] for r in records], dtype=np.float32)
    pwht = np.array([r[5] for r in records], dtype=np.float32)
    md = np.array([r[7] if len(r) > 7 and r[7] is not None else 0 for r in records],
                  dtype=np.int8)
    return X, P, Y, vwht, pwht, md


def wait_for_go(msg_q):
    """Block until main reports the fleet off the GPU. The timeout is a
    backstop only; main sends go after its own shorter one."""
    try:
        msg_q.get(timeout=GO_TIMEOUT_S)
    except queue.Empty:
        print("[retrain] no go from main, training anyway", flush=True)


def run_retrain_worker(run_dir, msg_q, result_q, epoch):
    try:
        retrain_worker_body(run_dir, msg_q, result_q, epoch)
    except Exception as e:
        traceback.print_exc()
        result_q.put({"cmd": "retrain_done", "ok": False, "error": str(e)})
    # os._exit skips the queue's feeder thread; flush it or retrain_done is lost
    result_q.close()
    result_q.join_thread()
    sys.stdout.flush()
    sys.stderr.flush()
    # hard-exit so interpreter shutdown can never hang the worker
    os._exit(0)


def retrain_worker_body(run_dir, msg_q, result_q, epoch):
    t_worker_start = time.monotonic()
    import torch
    from chessbot.layout import LineageLayout
    from chessbot.train_pytorch import load_pt_model, retrain_pt, start_pass

    layout = LineageLayout(run_dir)
    cfg = Config.from_yaml(layout.config_yaml)

    msg_q.get()
    hist_val_all = (list_shard_files(layout.historic_val_dir)
                    if os.path.isdir(layout.historic_val_dir) else [])
    hist_val_paths = (sample_files(layout.historic_val_dir, HISTORIC_VAL_DRAW_SHARDS)
                      if hist_val_all else [])
    replay_paths = sample_files(layout.replay_buffer_dir, RETRAIN_REPLAY_SHARDS)
    replay_records = load_records(replay_paths)
    last_chance_all = (list_shard_files(layout.last_chance_buffer_dir)
                       if os.path.isdir(layout.last_chance_buffer_dir) else [])
    last_chance_paths = (sample_files(layout.last_chance_buffer_dir, RETRAIN_LAST_CHANCE_SHARDS)
                         if last_chance_all else [])
    last_chance_records = load_records(last_chance_paths)
    historic_records = apply_historic_dup_weights(load_records(
        sample_files(layout.historic_dir, RETRAIN_HISTORIC_SHARDS)))

    msg_q.get()
    fit_shard = layout.fit_checkin_shard
    if ensure_fit_checkin_shard(layout.primary_buffer_dir, fit_shard):
        print(f"[retrain] auto-seeded {os.path.basename(fit_shard)} "
              f"({RETRAIN_HOLDOUT_SHARDS * SHARD_SIZE:,} records)", flush=True)
    primary = list_shard_files(layout.primary_buffer_dir)
    primary_paths = sample_retrain_primary(primary, RETRAIN_PRIMARY_SHARDS)

    model, arch = load_pt_model(layout.player_model)
    corr_paths = [p for p in primary_paths if is_correction_shard(p)]
    normal_records = load_records([p for p in primary_paths if p not in corr_paths])
    primary_records = normal_records + load_records(corr_paths)
    held_paths = sample_holdout_primary(primary, primary_paths, RETRAIN_HOLDOUT_SHARDS)
    held_out = load_records(held_paths)
    checkin = load_records([fit_shard]) if os.path.exists(fit_shard) else None

    # every sampled set is indices into all_records: primary (correction
    # shards last), replay, last_chance, historic
    all_records = primary_records + replay_records + last_chance_records + historic_records
    n_prim = len(primary_records)
    n_non_hist = n_prim + len(replay_records) + len(last_chance_records)
    del normal_records
    sources = [r[6] for r in all_records]

    def pick(idx, n, pred=None):
        pool = [i for i in idx if pred is None or pred(sources[i])]
        return sorted(sample_records(pool, n))

    prim_idx = range(n_prim)
    # per-source validation slices; empty slices are skipped on CSV write.
    # Historic validation draws 3 shards from buffers/historic_val/, remixes
    # and rewrites them in place, and scores VAL_HISTORIC_RECORDS (unseen).
    val_idx = {
        "xc0": pick(prim_idx, VAL_PRIMARY_RECORDS, lambda s: s == 'xc0'),
        "historic": [],
        "lc0": pick(prim_idx, VAL_LC0_RECORDS,
                    lambda s: s is not None and s.startswith('lc0')),
        "sf": pick(prim_idx, VAL_SF_RECORDS, lambda s: s == SF_SOURCE),
    }
    tier_idx = pick(range(len(all_records)), TIER_RECORDS)

    X, P, Y, vwht, pwht, md = records_to_arrays(all_records)
    # one start-weight pass over the training set: miss weights, validation
    # slices, and the tier sample all come from it
    keep = sorted(set(tier_idx).union(*val_idx.values()))
    sp = start_pass(model, X, P, Y, cfg.retrain_batch_size, cfg.encoding_type, keep, md=md)
    row = {i: k for k, i in enumerate(keep)}
    sp_mch = sp.get("mch")
    val = {}
    for name, idx in val_idx.items():
        rows = [row[i] for i in idx]
        val[name] = validate_slice(
            [all_records[i] for i in idx],
            sp["wdl"][rows], sp["logits"][rows],
            sp_mch[rows] if sp_mch is not None else None,
        )
    if hist_val_paths:
        hist_pool = shuffle_rewrite_primary(hist_val_paths, load_records(hist_val_paths))
        hist_val_recs = hist_pool[:VAL_HISTORIC_RECORDS]
        if hist_val_recs:
            hX, hP, hY, _, _, hmd = records_to_arrays(hist_val_recs)
            hsp = start_pass(model, hX, hP, hY, cfg.retrain_batch_size, cfg.encoding_type,
                             range(len(hist_val_recs)), md=hmd)
            val["historic"] = validate_slice(
                hist_val_recs, hsp["wdl"], hsp["logits"], hsp.get("mch"),
            )
            del hX, hP, hY, hmd, hsp, hist_val_recs
        del hist_pool
    tier_p = miss_tiers(sp["lp"] - sp["hp"])
    tier_v = miss_tiers(sp["lv"] - sp["hv"])
    pwht = miss_weights(tier_p, pwht)
    vwht = miss_weights(tier_v, vwht)
    rows = [row[i] for i in tier_idx]
    tiers = {"X": X[tier_idx], "Y": Y[tier_idx],
             "P": stack_policies([P[i] for i in tier_idx], index=None).astype(np.float16),
             "wdl0": sp["wdl"][rows], "logits0": sp["logits"][rows],
             "tier_p": tier_p[tier_idx], "tier_v": tier_v[tier_idx],
             "names": tier_names()}
    del model, sp
    torch.cuda.empty_cache()

    # the shards keep their stored weights; the miss weights live only here
    shuffle_rewrite_primary(primary_paths, primary_records)
    if replay_paths:
        shuffle_rewrite_primary(replay_paths, replay_records)
    # X and the arrays are copies; P holds only the policy objects
    del all_records, primary_records, replay_records, last_chance_records, historic_records

    result_q.put({"cmd": "retrain_ready"})
    wait_for_go(msg_q)
    t0 = time.monotonic()

    args = SimpleNamespace(batch_size=cfg.retrain_batch_size)
    timings = {}
    # the held-out shard is scored unweighted; model=None lets retrain_pt load
    # trainer.pt (falling back to player.pt on epoch 0) and export SWA -> player.pt
    hX, hP, hY, hv, hp, hmd = records_to_arrays(held_out)
    train_stats = retrain_pt(layout.player_model, X, P, Y, vwht, pwht, cfg, epoch, args,
                             timings=timings,
                             holdout=(hX, hP, hY, np.ones_like(hv), np.ones_like(hp), hmd),
                             checkin=records_to_arrays(checkin) if checkin else None,
                             tiers=tiers, md=md)
    # 3-buffer rotation: primary -> replay -> last_chance -> discard
    rotate_to_replay(primary_paths, layout.replay_buffer_dir)
    rotate_to_last_chance(replay_paths, layout.last_chance_buffer_dir)
    discard_files(last_chance_paths)
    mixed = mix_holdout_shards(held_paths, fit_shard)
    print(f"[retrain] holdout mix: {mixed} records swapped with the long-run shard",
          flush=True)

    dt = time.monotonic() - t0
    n = timings["samples"]
    fit_s = timings.get("fit", 0.0)
    fit_sps = n / fit_s if fit_s > 0 else 0.0
    prep_s = t0 - t_worker_start
    uptime_s = time.monotonic() - t_worker_start
    print(f"[retrain] {epoch} done: fit {fit_s:.1f}s ({fit_sps:.0f} samp/s)  "
          f"post_go {dt:.0f}s ({SHARD_SIZE * dt / n:.1f}s/{SHARD_SIZE})  "
          f"worker_uptime {uptime_s:.0f}s (prep {prep_s:.0f}s)", flush=True)

    del X, P, Y, vwht, pwht
    torch.cuda.empty_cache()
    total_samples = last_total_samples(layout.csv_dir) + int(n)
    checkin_stats = train_stats.pop("checkin", None)
    report_validation(epoch, layout.csv_dir, val, train_stats,
                      samples=total_samples, checkin_stats=checkin_stats)
    sys.stdout.flush()

    result_q.put({"cmd": "retrain_done", "ok": True, "error": None,
                  "train_stats": train_stats})
