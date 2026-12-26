"""Retrain worker process. Spawned fresh (ctx.Process) for each retrain
cycle and torn down after -- a deliberate VRAM-reclaim policy.

Message protocol (msg_q, main -> worker):
  {"cmd": "preload"}
  {"cmd": "start"}
      Sent back to back once primary_buffer reaches PRIMARY_TRIGGER_SHARDS.
      The worker streams shard reads (B, C, A.1, A.2, A.3) on a background
      thread into the TRT inference server (or PyTorch fallback) while
      selfplay keeps running.
  {"cmd": "go"}
      Every selfplay worker has dropped its GPU sessions (or main gave up
      waiting). Training allocates only after this, or after GO_TIMEOUT_S.

Message protocol (result_q, worker -> main):
  {"cmd": "retrain_ready"}
      Upfront predictions and dataset built; main pauses selfplay workers.
  {"cmd": "retrain_done", "ok": bool, "error": str or None,
   "train_stats": dict}
      Training, post-train SWA scoring (C + D.1/D.2/D.3 + tier_tracking),
      buffer rotation, and unified CSV/plot writes finished (or failed).
"""
import os
import queue
import random
import sys
import threading
import time
import traceback
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from xerces.config import Config
from xerces.training.eval_metrics import (
    MCH_W, POLICY_W, VALUE_W, combine_slices, metrics_block,
    last_total_samples, report_validation,
)
from xerces.inference.infer_server import make_remote_infer
from xerces.training.replay_buffer import (
    D_SAMPLE_PER_BUFFER, HISTORIC_VAL_DRAW_SHARDS, RETRAIN_HOLDOUT_SHARDS,
    RETRAIN_LAST_CHANCE_SHARDS, RETRAIN_PRIMARY_SHARDS, RETRAIN_REPLAY_SHARDS,
    SF_SOURCE, VAL_LC0_MIN, VAL_SF_MIN, VAL_XC0_MIN,
    discard_files, is_no_swap_shard, list_shard_files, read_shard,
    rotate_to_last_chance, rotate_to_replay, sample_files,
    sample_holdout_primary, sample_retrain_primary, stack_policies,
    write_shard_as,
)
from xerces.utils import LOG_WIDTH, policy_metric_rows

# above the runner's RETRAIN_RELEASE_TIMEOUT_S so main's go normally wins
GO_TIMEOUT_S = 120.0
# validation rows scored per chunk so dense (rows, POLICY_DIM) stays small
VAL_CHUNK = 2048
# training weights by the start weights' miss, KL(target || net), ranked over
# all 368K training records per head: (top fraction, multiplier), plus the
# bottom MISS_FLOOR for the smallest misses.
MISS_TIERS = ((0.25, 1.25), (0.15, 1.5), (0.10, 2.0), (0.05, 2.5))
MISS_FLOOR = (0.10, 0.5)
KEEP_WEIGHT_MAX = 0.5
# inference server slots, so this many batches are in flight at once
RETRAIN_SLOTS = 4
# shards sent to the server ahead of the one being scored
PREDICT_AHEAD = 8


def tier_names():
    """Miss tier labels, bottom first: MISS_FLOOR, the middle, then one per
    MISS_TIERS entry, widest first."""
    fracs = [f for f, _ in MISS_TIERS] + [0.0]
    names = [f"bot{MISS_FLOOR[0] * 100:g}", "mid"]
    for hi, lo in zip(fracs, fracs[1:]):
        names.append(f"{lo * 100:g}-{hi * 100:g}" if lo else f"top{hi * 100:g}")
    return names


def infer_ahead(items, slots):
    """Run each stream_shards item through the inference server, one batch in
    flight per slot, keeping PREDICT_AHEAD shards ahead of the consumer.
    Yields (item, futures), one (logits, wdl, mch) future per batch; no
    futures without slots."""
    if not slots:
        for item in items:
            yield item, []
        return
    bs = slots[0]["shapes"]["enc"][0][0]
    idle = queue.Queue()
    for slot in slots:
        idle.put(make_remote_infer(slot))

    def run(x):
        infer = idle.get()
        try:
            return infer((x,))
        finally:
            idle.put(infer)

    with ThreadPoolExecutor(len(slots)) as pool:
        pending = deque()
        for item in items:
            arrays = item[3]
            X = arrays[0] if arrays is not None else ()
            pending.append(
                (item, [pool.submit(run, X[i:i + bs]) for i in range(0, len(X), bs)]))
            if len(pending) > PREDICT_AHEAD:
                yield pending.popleft()
        while pending:
            yield pending.popleft()


class ServedModel:
    """start_pass's model over outputs the inference server already returned,
    handed back batch by batch. The softmaxed WDL comes back as log
    probabilities."""
    mch_logit = False

    def __init__(self, outputs, has_mch):
        self.outputs = iter(outputs)
        self.has_mch = has_mch
        self.device = None

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def __call__(self, x):
        import torch
        logits, wdl, mch = next(self.outputs)
        out = (torch.from_numpy(logits).to(self.device),
               torch.from_numpy(wdl).to(self.device).clamp_min(1e-12).log())
        if self.has_mch:
            out += (torch.from_numpy(mch).to(self.device).unsqueeze(-1),)
        return out


def predictor(slots, cfg, model_path):
    """start_pass over one set of weights, on the GPU: scoring the server's
    outputs for a shard, or running model_path in PyTorch when there are none
    (or once the server fails). waits["server"] totals the seconds spent
    blocked on the server."""
    from xerces.training.train_pytorch import load_pt_model, start_pass
    local = None
    backend = ["server" if slots else "pytorch"]
    waits = {"server": 0.0}

    def predict(X, P, Y, keep, md, futures):
        nonlocal local
        if futures and backend[0] == "server":
            try:
                t0 = time.monotonic()
                outputs = [f.result() for f in futures]
                waits["server"] += time.monotonic() - t0
                bs, has_mch = slots[0]["shapes"]["enc"][0][0], "mch" in slots[0]["shapes"]
                return start_pass(ServedModel(outputs, has_mch), X, P, Y, bs,
                                  keep, md=md)
            except (EOFError, OSError) as e:
                print(f"[retrain] inference server failed ({e!r}), using pytorch",
                      flush=True)
                backend[0] = "pytorch"
        if local is None:
            local = load_pt_model(model_path)[0]
        return start_pass(local, X, P, Y, cfg.retrain_batch_size,
                          keep, md=md)

    return predict, backend, waits


def shuffle_rewrite_primary(paths, records):
    """Shuffle already-loaded records across file boundaries and rewrite them,
    split evenly, back into the same filenames."""
    all_records = list(records)
    random.shuffle(all_records)
    bounds = np.linspace(0, len(all_records), len(paths) + 1).astype(int)
    for p, a, b in zip(paths, bounds[:-1], bounds[1:]):
        write_shard_as(all_records[a:b], p)
    return all_records


def miss_tiers(miss, active=None):
    """Each record's tier_names index from its start-weight miss.
    Records with active == False get -1 and are excluded from quantiles."""
    miss = np.asarray(miss)
    n = len(miss)
    mask = np.ones(n, dtype=bool) if active is None else np.asarray(active, dtype=bool)
    tier = np.full(n, -1, dtype=np.int8)
    if not np.any(mask):
        return tier
    m = miss[mask]
    t = np.ones(len(m), dtype=np.int8)
    t[m <= np.quantile(m, MISS_FLOOR[0])] = 0
    for k, (frac, _) in enumerate(MISS_TIERS):
        t[m >= np.quantile(m, 1.0 - frac)] = k + 2
    tier[mask] = t
    return tier


def miss_weights(tier, stored):
    """One head's training weights from its miss tiers (MISS_TIERS,
    MISS_FLOOR). Inactive rows (tier < 0) always get 0.0."""
    tier = np.asarray(tier)
    stored = np.asarray(stored, dtype=np.float32)
    table = np.array([MISS_FLOOR[1], 1.0] + [m for _, m in MISS_TIERS])
    mult = table[np.clip(tier, 0, len(table) - 1)]
    w = np.where(stored <= KEEP_WEIGHT_MAX, stored * mult, mult)
    return np.where(tier < 0, 0.0, w).astype(np.float32)


def validate_slice(samples, wdl_pred, logits, mch_pred=None):
    """Value, policy, and optional MCH predictions for one validation slice,
    VAL_CHUNK rows at a time. Input to eval_metrics.report_validation."""
    wdl, policy, top_target = [], defaultdict(list), []
    for i in range(0, len(samples), VAL_CHUNK):
        part = samples[i:i + VAL_CHUNK]
        w = wdl_pred[i:i + VAL_CHUNK]
        labels = stack_policies(part)
        legal, labels = labels >= 0, np.maximum(labels, 0)
        for k, v in policy_metric_rows(logits[i:i + VAL_CHUNK], labels, legal).items():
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
        "policy_valid": np.array([r[5] > 0 for r in samples], dtype=bool),
        "md_true": np.array([r[7] if len(r) > 7 and r[7] is not None else 0
                             for r in samples], dtype=np.int8),
    }
    if mch_pred is not None:
        out["mch_pred"] = np.asarray(mch_pred, dtype=np.float32)
    return out


def slice_eval_dict(d, mask):
    """Sub-slice a validate_slice dict by boolean mask."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return None
    out = {
        "wdl_pred": d["wdl_pred"][idx],
        "wdl_true": d["wdl_true"][idx],
        "source": [d["source"][i] for i in idx],
        "policy": {k: v[idx] for k, v in d["policy"].items()},
        "top_prob_target": d["top_prob_target"][idx],
        "md_true": d["md_true"][idx],
    }
    if "policy_valid" in d:
        out["policy_valid"] = d["policy_valid"][idx]
    if "mch_pred" in d:
        out["mch_pred"] = d["mch_pred"][idx]
    return out


def records_to_arrays(records):
    X = np.stack([r[0] for r in records])
    P = [r[2] for r in records]
    Y = np.array([r[3] for r in records], dtype=np.float32)
    vwht = np.array([r[4] for r in records], dtype=np.float32)
    pwht = np.array([r[5] for r in records], dtype=np.float32)
    md = np.array([r[7] if len(r) > 7 and r[7] is not None else 0 for r in records],
                  dtype=np.int8)
    return X, P, Y, vwht, pwht, md


def stream_shards(plan, maxsize=4):
    """Read shards on a background thread in plan order: [(tag, idx, path), ...].
    Yields (tag, idx, recs, arrays) so disk decompression overlaps TRT preds."""
    q = queue.Queue(maxsize=maxsize)

    def reader():
        try:
            for tag, idx, path in plan:
                recs = read_shard(path)
                arrays = records_to_arrays(recs) if recs else None
                q.put((tag, idx, recs, arrays))
        except Exception as exc:
            q.put(("ERROR", exc, None, None))
        finally:
            q.put(None)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    try:
        while True:
            item = q.get()
            if item is None:
                break
            if item[0] == "ERROR":
                raise item[1]
            yield item
    finally:
        t.join(timeout=5.0)


def per_shard_quotas(n_shards, total):
    """Split total evenly across n_shards so sum(quotas) == total."""
    if n_shards <= 0:
        return []
    bounds = np.linspace(0, total, n_shards + 1).astype(int)
    return [int(bounds[i + 1] - bounds[i]) for i in range(n_shards)]


def format_report(epoch, stats, report, pred_s, total_s):
    """The end-of-retrain console block, from retrain_pt's stats and report."""
    nan = float("nan")

    def get(key):
        return stats.get(key, nan)

    def change(label, prefix, key):
        a, b = get(f"{prefix}_before_{key}"), get(f"{prefix}_after_{key}")
        return f"  {label:<26}{a:>8.4f}{b:>9.4f}{b - a:>+9.4f}"

    tiers = {(r["head"], r["tier"]): r for r in report["tier_rows"]}
    names = tier_names()
    groups = (names[-1], names[1])

    def cells(head, fmt):
        out = []
        for name in groups:
            row = tiers.get((head, name))
            out.append(fmt(row) if row else "-")
        return f"{out[0]:<17}{out[1]}"

    def pct(key):
        return lambda r: (f"{100 * r[key + '_before']:>4.1f} -> "
                          f"{100 * r[key + '_after']:>4.1f}%")

    title = f" RETRAIN  epoch {epoch} "
    lines = [
        "",
        title.center(LOG_WIDTH, "="),
        f"{report['opt']}    lr {get('lr'):.1e}    wd {get('wd'):.4f}    "
        f"scale {get('amp_scale'):.0f}",
        "loaded: " + (", ".join(report["loaded"]) or "nothing"),
    ]
    if report["wd_note"]:
        lines.append(report["wd_note"])
    lines += [
        "",
        f"{'LOSS (lower is better)':<28}{'before':>8}{'after':>9}{'change':>9}",
        change("unseen positions", "holdout", "loss"),
        change("trained, 1st pass", "d_primary", "loss"),
        change("trained, 2nd pass", "d_replay", "loss"),
        change("trained, 3rd pass", "d_last_chance", "loss"),
        "",
        f"{'UNSEEN SAMPLES':<28}{'before':>8}{'after':>9}{'change':>9}",
        change("policy", "holdout", "policy"),
        change("value", "holdout", "value"),
        change("mate", "holdout", "mch"),
        "",
        f"{'POLICY':<30}{'worst 5%':<17}typical",
        f"  {'picks target best move':<28}{cells('policy', pct('top1_exact'))}",
        f"  {'weight on target top 3':<28}{cells('policy', pct('top3_mass'))}",
        "",
        f"{'VALUE':<30}{'worst 5%':<17}typical",
        f"  {'error vs target (W-L)':<28}"
        + cells("value", lambda r: f"{r['gap_before']:.3f} -> {r['gap_after']:.3f}"),
        f"  {'positions that got closer':<28}"
        + cells("value", lambda r: f"{r['toward']:>9.0%}"),
        "",
        "HEALTH",
        f"  {'train loss (weighted)':<24}{get('train_loss'):<11.4f}"
        f"{'trunk peak':<17}{get('act_trunk_max'):.1f}",
        f"  {'grad norm mean / max':<24}"
        f"{get('grad_norm_mean'):.2f}/{get('grad_norm_max'):<6.2f}"
        f"{'clips / skips':<17}{stats.get('clips', 0)} / {stats.get('nan_skips', 0)}",
        "",
        f"TIME    predict {pred_s:.0f}s    train {get('fit_s'):.0f}s "
        f"({get('fit_samp_s'):.0f}/s)    total {total_s:.0f}s",
        "=" * LOG_WIDTH,
    ]
    return "\n".join(lines)


def wait_for_go(msg_q):
    """Block until main reports the fleet off the GPU. The timeout is a
    backstop only; main sends go after its own shorter one."""
    try:
        msg_q.get(timeout=GO_TIMEOUT_S)
    except queue.Empty:
        print("[retrain] no go from main, training anyway", flush=True)


def run_retrain_worker(run_dir, msg_q, result_q, epoch, remote=None):
    try:
        retrain_worker_body(run_dir, msg_q, result_q, epoch, remote)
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


def retrain_worker_body(run_dir, msg_q, result_q, epoch, remote):
    t_worker_start = time.monotonic()
    import torch
    from xerces.layout import LineageLayout
    from xerces.training.train_pytorch import loss_summary_from_preds, retrain_pt

    layout = LineageLayout(run_dir)
    cfg = Config.from_yaml(layout.config_yaml)

    # Runner sends preload and start back-to-back at launch
    msg_q.get()
    msg_q.get()

    # Select all upfront shard sets: B (historic_val), C (unseen primary),
    # A.1 (primary), A.2 (replay), A.3 (last_chance)
    hist_val_all = (list_shard_files(layout.historic_val_dir)
                    if os.path.isdir(layout.historic_val_dir) else [])
    b_paths = (sample_files(layout.historic_val_dir,
                            min(HISTORIC_VAL_DRAW_SHARDS, len(hist_val_all)))
               if hist_val_all else [])
    primary_all = list_shard_files(layout.primary_buffer_dir)
    a1_paths = sample_retrain_primary(primary_all, RETRAIN_PRIMARY_SHARDS)
    c_paths = sample_holdout_primary(primary_all, a1_paths, RETRAIN_HOLDOUT_SHARDS)
    a2_paths = sample_files(layout.replay_buffer_dir, RETRAIN_REPLAY_SHARDS)
    lc_all = (list_shard_files(layout.last_chance_buffer_dir)
              if os.path.isdir(layout.last_chance_buffer_dir) else [])
    a3_paths = (sample_files(layout.last_chance_buffer_dir, RETRAIN_LAST_CHANCE_SHARDS)
                if lc_all else [])

    plan = (
        [("B", i, p) for i, p in enumerate(b_paths)]
        + [("C", i, p) for i, p in enumerate(c_paths)]
        + [("A1", i, p) for i, p in enumerate(a1_paths)]
        + [("A2", i, p) for i, p in enumerate(a2_paths)]
        + [("A3", i, p) for i, p in enumerate(a3_paths)]
    )

    d_quotas = {
        "A1": per_shard_quotas(len(a1_paths), D_SAMPLE_PER_BUFFER),
        "A2": per_shard_quotas(len(a2_paths), D_SAMPLE_PER_BUFFER),
        "A3": per_shard_quotas(len(a3_paths), D_SAMPLE_PER_BUFFER),
    }

    slots = remote if isinstance(remote, list) else [remote] if remote else []
    predict, backend, waits = predictor(slots, cfg, layout.player_model)
    t_pred0 = time.monotonic()

    b_slices, c_slices, a1_slices = [], [], []
    b_X = []
    c_X, c_P, c_Y, c_pw, c_md = [], [], [], [], []
    primary_records, replay_records = [], []
    train_X, train_P, train_Y, train_vw, train_pw, train_md = [], [], [], [], [], []
    lp_parts, lv_parts, hp_parts, hv_parts = [], [], [], []

    # Per-buffer D accumulators: D.1 (primary), D.2 (replay), D.3 (last_chance)
    buf_map = {"A1": "primary", "A2": "replay", "A3": "last_chance"}
    d_buf = {
        name: {"X": [], "P": [], "Y": [], "pw": [], "md": [], "wdl0": [], "logits0": [],
               "mch0": [], "gidx": []}
        for name in ("primary", "replay", "last_chance")
    }
    train_offset = 0
    n_predicted = 0

    for (tag, sidx, recs, arrays), futures in infer_ahead(stream_shards(plan), slots):
        if not recs:
            continue
        sX, sP, sY, svw, spw, smd = arrays
        n_s = len(recs)
        n_predicted += n_s

        if tag == "B":
            sp = predict(sX, sP, sY, range(n_s), smd, futures)
            b_slices.append(validate_slice(recs, sp["wdl"], sp["logits"], sp.get("mch")))
            b_X.append(sX)
        elif tag == "C":
            sp = predict(sX, sP, sY, range(n_s), smd, futures)
            c_slices.append(validate_slice(recs, sp["wdl"], sp["logits"], sp.get("mch")))
            c_X.append(sX)
            c_P.extend(sP)
            c_Y.append(sY)
            c_pw.append(spw)
            c_md.append(smd)
        else:
            bname = buf_map[tag]
            q = min(d_quotas[tag][sidx], n_s)
            d_local = sorted(random.sample(range(n_s), q)) if q > 0 else []
            keep = range(n_s) if tag == "A1" else d_local
            sp = predict(sX, sP, sY, keep, smd, futures)

            if tag == "A1":
                if not is_no_swap_shard(a1_paths[sidx]):
                    a1_slices.append(validate_slice(
                        recs, sp["wdl"], sp["logits"], sp.get("mch")))
                primary_records.extend(recs)
                d_rows = d_local
            else:
                if tag == "A2":
                    replay_records.extend(recs)
                d_rows = list(range(len(d_local)))

            if d_local:
                db = d_buf[bname]
                db["X"].append(sX[d_local])
                db["P"].extend(sP[i] for i in d_local)
                db["Y"].append(sY[d_local])
                db["pw"].append(spw[d_local])
                db["md"].append(smd[d_local])
                db["wdl0"].append(sp["wdl"][d_rows].astype(np.float32))
                db["logits0"].append(sp["logits"][d_rows].astype(np.float16))
                if "mch" in sp:
                    db["mch0"].append(sp["mch"][d_rows].astype(np.float32))
                db["gidx"].extend(train_offset + i for i in d_local)

            train_X.append(sX)
            train_P.extend(sP)
            train_Y.append(sY)
            train_vw.append(svw)
            train_pw.append(spw)
            train_md.append(smd)
            lp_parts.append(sp["lp"])
            lv_parts.append(sp["lv"])
            hp_parts.append(sp["hp"])
            hv_parts.append(sp["hv"])
            train_offset += n_s

    pred_s = time.monotonic() - t_pred0
    print(f"[retrain] predicted {n_predicted:,} via {backend[0]} in {pred_s:.0f}s "
          f"(B {sum(len(s['wdl_pred']) for s in b_slices):,}, "
          f"C {sum(len(s['wdl_pred']) for s in c_slices):,}, "
          f"A {train_offset:,}; waited on server {waits['server']:.0f}s)",
          flush=True)
    del predict
    torch.cuda.empty_cache()

    # Build validation slices: B -> historic, A.1 -> overall + per-source
    overall_a1 = combine_slices(a1_slices)
    val = {"historic": combine_slices(b_slices)}
    if overall_a1 is not None:
        src_arr = overall_a1["source"]
        val["xc0"] = slice_eval_dict(
            overall_a1, np.array([s == "xc0" for s in src_arr]))
        val["lc0"] = slice_eval_dict(
            overall_a1, np.array([s is not None and s.startswith("lc0") for s in src_arr]))
        val["sf"] = slice_eval_dict(
            overall_a1, np.array([s == SF_SOURCE for s in src_arr]))
    del b_slices, a1_slices

    # Set C before-metrics from its upfront pass
    c_combined = combine_slices(c_slices)
    c_blk = metrics_block(c_combined) if c_combined is not None else None
    holdout_pack = None
    if c_X and c_blk is not None:
        holdout_pack = {
            "X": np.concatenate(c_X),
            "P": c_P,
            "Y": np.concatenate(c_Y),
            "policy_valid": np.concatenate(c_pw) > 0,
            "md": np.concatenate(c_md),
            "before": {
                "loss": c_blk["val_loss"],
                "policy": c_blk["policy_ce"],
                "value": c_blk["value_ce"],
                "mch": c_blk.get("mch_ce", float("nan")),
                "kl": (POLICY_W * c_blk["policy_kl"] + VALUE_W * c_blk["value_wdl_kl"]
                       + MCH_W * c_blk.get("mch_kl", 0.0)),
                "policy_kl": c_blk["policy_kl"],
                "value_kl": c_blk["value_wdl_kl"],
                "mch_kl": c_blk.get("mch_kl", float("nan")),
            },
        }
    del c_slices, c_combined, c_X, c_P, c_Y, c_pw, c_md

    # Combine training arrays and compute global miss-tier weights
    X = np.concatenate(train_X)
    P = train_P
    Y = np.concatenate(train_Y)
    vwht = np.concatenate(train_vw)
    pwht = np.concatenate(train_pw)
    md = np.concatenate(train_md)
    lp_all = np.concatenate(lp_parts)
    lv_all = np.concatenate(lv_parts)
    hp_all = np.concatenate(hp_parts)
    hv_all = np.concatenate(hv_parts)
    del train_X, train_Y, train_vw, train_pw, train_md, lp_parts, lv_parts, hp_parts, hv_parts

    tier_p = miss_tiers(lp_all - hp_all, active=pwht > 0)
    tier_v = miss_tiers(lv_all - hv_all, active=vwht > 0)
    pwht = miss_weights(tier_p, pwht)
    vwht = miss_weights(tier_v, vwht)
    del lp_all, lv_all, hp_all, hv_all

    # Pack D.1 / D.2 / D.3 for post-train SWA scoring + free tier_tracking
    d_X_parts, d_P_all, d_Y_parts, d_pv_parts, d_md_parts = [], [], [], [], []
    d_w0_parts, d_l0_parts, d_gidx = [], [], []
    d_slices = {}
    d_before = {}
    cursor = 0
    for bname in ("primary", "replay", "last_chance"):
        db = d_buf[bname]
        if not db["X"]:
            d_slices[bname] = (cursor, cursor)
            continue
        bx = np.concatenate(db["X"])
        bp = db["P"]
        by = np.concatenate(db["Y"])
        bpv = np.concatenate(db["pw"]) > 0
        bmd = np.concatenate(db["md"])
        bw0 = np.concatenate(db["wdl0"])
        bl0 = np.concatenate(db["logits0"])
        bm0 = np.concatenate(db["mch0"]) if db["mch0"] else None
        nb = len(bx)
        d_slices[bname] = (cursor, cursor + nb)
        cursor += nb
        d_before[bname] = loss_summary_from_preds(
            bw0, bl0, bm0, by, stack_policies(bp, index=None).astype(np.float64), bmd,
            policy_valid=bpv,
        )
        d_X_parts.append(bx)
        d_P_all.extend(bp)
        d_Y_parts.append(by)
        d_pv_parts.append(bpv)
        d_md_parts.append(bmd)
        d_w0_parts.append(bw0)
        d_l0_parts.append(bl0)
        d_gidx.extend(db["gidx"])
    del d_buf

    d_set = None
    if d_X_parts:
        gidx = np.array(d_gidx, dtype=np.int64)
        d_set = {
            "X": np.concatenate(d_X_parts),
            "P": d_P_all,
            "Y": np.concatenate(d_Y_parts),
            "policy_valid": np.concatenate(d_pv_parts),
            "md": np.concatenate(d_md_parts),
            "wdl0": np.concatenate(d_w0_parts),
            "logits0": np.concatenate(d_l0_parts),
            "tier_p": tier_p[gidx],
            "tier_v": tier_v[gidx],
            "names": tier_names(),
            "slices": d_slices,
            "before": d_before,
        }
    del d_X_parts, d_Y_parts, d_pv_parts, d_md_parts, d_w0_parts, d_l0_parts, tier_p, tier_v

    # Shards keep their stored weights on disk; miss weights live only in RAM
    shuffle_rewrite_primary(a1_paths, primary_records)
    if a2_paths:
        shuffle_rewrite_primary(a2_paths, replay_records)
    del primary_records, replay_records

    result_q.put({"cmd": "retrain_ready"})
    wait_for_go(msg_q)
    t0 = time.monotonic()

    args = SimpleNamespace(batch_size=cfg.retrain_batch_size)
    timings = {}
    wd_probe_X = np.concatenate(b_X) if b_X else None
    del b_X
    post_eval = {"holdout": holdout_pack, "d_set": d_set, "wd_probe_X": wd_probe_X}
    train_stats = retrain_pt(
        layout.player_model, X, P, Y, vwht, pwht, cfg, epoch, args,
        timings=timings, post_eval=post_eval, md=md,
    )

    # 3-buffer rotation: A.1 -> replay -> last_chance -> discard; C stays in primary
    rotate_to_replay(a1_paths, layout.replay_buffer_dir)
    rotate_to_last_chance(a2_paths, layout.last_chance_buffer_dir)
    discard_files(a3_paths)

    dt = time.monotonic() - t0
    n = timings["samples"]
    fit_s = timings.get("fit", 0.0)
    fit_sps = n / fit_s if fit_s > 0 else 0.0
    prep_s = t0 - t_worker_start
    uptime_s = time.monotonic() - t_worker_start
    report = train_stats.pop("report")

    train_stats["fit_s"] = fit_s
    train_stats["fit_samp_s"] = fit_sps
    train_stats["prep_s"] = prep_s
    train_stats["post_go_s"] = dt

    del X, P, Y, vwht, pwht, md, post_eval, holdout_pack, d_set
    torch.cuda.empty_cache()
    total_samples = last_total_samples(layout.csv_dir) + int(n)
    min_counts = {
        "xc0": VAL_XC0_MIN,
        "lc0": VAL_LC0_MIN,
        "sf": VAL_SF_MIN,
        "historic": 1,
    }
    report_validation(
        epoch, layout.csv_dir, val, train_stats,
        samples=total_samples, overall_slice=overall_a1,
        n_predicted=n_predicted, min_counts=min_counts,
    )
    print(format_report(epoch, train_stats, report, pred_s, uptime_s), flush=True)

    result_q.put({"cmd": "retrain_done", "ok": True, "error": None,
                  "train_stats": train_stats})
