"""3-arm WSD Decay Experimentation off a saved L2 Stable snapshot (e.g. 300M).

Completely isolated from `pretrain_v2_wsd_swa_experiment.py`, `wsd_swa_exp1/`,
and `m137_4g10t_d256s/`. Reads the snapshot read-only and writes each arm into
its own directory under `SP_DIR/decay_exp_300m/<arm>/` with identical CSV
schemas (`eval_progress.csv`, `pretrain_progress.csv`, `swa_sweep.csv`) so any
arm's CSV can be stitched directly onto `wsd_swa_exp1/csv/*.csv` at the stub
sample count.

Arms:
  1. muon_decay : Muon + AdamW (grad_accum=4, B=1024, ns=5)
                  L3=1.2e-4 (>=25M, pat 50) -> L4=3.0e-5 (>=25M, pat 50)
                  dropout=0.05, patience on trainer SMA(10) total_KL
  2. adam_decay : Full-model fused AdamW (grad_accum=1, B=256, 512K trunk warmup)
                  L3=6.0e-5 (>=25M, pat 50) -> L4=1.5e-5 (>=25M, pat 50)
                  dropout=0.05, patience on trainer SMA(10) total_KL
  3. swa_shelf  : Full-model fused AdamW (grad_accum=1, B=256, 512K trunk warmup)
                  Single RL-ready shelf L3=5.0e-5 (>=25M, pat 50)
                  dropout=0.05, patience on swa_long SMA(5) total_KL

Usage:
  python scripts/train/decay_test_experimentation.py --arm all
  python scripts/train/decay_test_experimentation.py --arm muon_decay
  python scripts/train/decay_test_experimentation.py --arm adam_decay
  python scripts/train/decay_test_experimentation.py --arm swa_shelf
"""

import argparse
import copy
import faulthandler
import gc
import glob
import json
import math
import os
import queue
import shutil
import sys
import threading
import time
import numpy as np
import torch
from torch.amp import GradScaler, autocast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pretrain_v2_wsd_swa_experiment as wsd
from chessbot.model import PT_BUILDERS, VARIANTS
from chessbot.muon import split_muon_params

DEFAULT_STUB = r"D:\Data\chessbot_data\selfplay_runs\wsd_swa_exp1\pretrain\ckpt_stable_300M.pt"
DEFAULT_EXP_NAME = "decay_exp_300m"
TRUNK_ADAM_WARMUP = 512_000     # 2,000 steps @ B=256 to warm Adam v on 127 trunk matrices
MAX_AMP_SCALE = 131_072.0       # cap GradScaler at 2^17 so fp16 can't double to 524288 & NaN
EXP_CHECKIN = 204_800           # half the 102.4K decay check-in rate (every 20 chunks)
EXP_WD_SMA = 5                  # 5 * 204.8K = 1.024M (matches 10 * 102.4K)
EXP_WD_COOLDOWN = 30            # 30 * 204.8K = 6.14M (matches 60 * 102.4K)
EXP_WD_RELAX_COOLDOWN = 50      # 50 * 204.8K = 10.24M (matches 100 * 102.4K)

ARMS = {
    "muon_decay": {
        "optimizer": "muon",
        "grad_accum": 4,
        "ns_steps": 5,
        "lrs": [1.2e-4, 3.0e-5],
        "dropout": 0.05,
        "min_samples": 20_000_000,
        "best_stop_samples": 25_000_000,
        "max_samples": 30_000_000,
        "patience": 20,
        "patience_target": "trainer",
        "sma_win": 5,
    },
    "swa_shelf": {
        "optimizer": "muon",
        "grad_accum": 4,
        "ns_steps": 5,
        "lrs": [6.0e-5],
        "dropout": 0.05,
        "min_samples": 20_000_000,
        "best_stop_samples": 25_000_000,
        "max_samples": 30_000_000,
        "patience": 20,
        "patience_target": "swa_long",
        "sma_win": 3,
    },
}


def total_kl(ev):
    return float(ev["policy_kl"]) + float(ev["value_wdl_kl"]) + 0.5 * float(ev["mch_kl"])


def make_arm_dirs(sp_dir, exp_name, arm_name):
    root = os.path.join(sp_dir, exp_name, arm_name)
    paths = {"root": root}
    for sub in ("pretrain", "models", "csv"):
        paths[sub] = os.path.join(root, sub)
        os.makedirs(paths[sub], exist_ok=True)
    cfg = os.path.join(root, "config.yaml")
    tmpl = os.path.join(sp_dir, wsd.CONFIG_TEMPLATE, "config.yaml")
    if not os.path.exists(cfg) and os.path.exists(tmpl):
        shutil.copy2(tmpl, cfg)
    return paths


def make_adam_transition_opt(model, lr, wd):
    """3-group fused AdamW:
      group 0: stem/pos/head 2D (preserves saved 300M AdamW moments)
      group 1: 1D/0D no_decay (preserves saved 300M AdamW moments)
      group 2: 127 trunk 2D/4D transitioning from Muon (warms LR over 512K)
    """
    trunk_2d, adam_2d, adam_1d = split_muon_params(model)
    return torch.optim.AdamW(
        [{"params": adam_2d, "weight_decay": wd},
         {"params": adam_1d, "weight_decay": 0.0},
         {"params": trunk_2d, "weight_decay": wd}],
        lr=lr, betas=(0.9, wsd.ADAM_BETA2), fused=True,
    )


def load_adam_subset_into_transition_opt(opt, saved_opt_sd):
    """Copy saved 218-param AdamW state (groups 0 and 1) into our 3-group AdamW,
    leaving group 2 (the 127 trunk matrices transitioning from Muon) fresh."""
    if len(saved_opt_sd["param_groups"]) < 2:
        return 0
    g0_old = saved_opt_sd["param_groups"][0]["params"]
    g1_old = saved_opt_sd["param_groups"][1]["params"]
    if len(g0_old) != len(opt.param_groups[0]["params"]) or len(g1_old) != len(opt.param_groups[1]["params"]):
        return 0

    new_groups = []
    new_state = {}
    next_id = 0
    copied = 0
    for gi in (0, 1):
        meta = {k: v for k, v in saved_opt_sd["param_groups"][gi].items() if k != "params"}
        old_ids = saved_opt_sd["param_groups"][gi]["params"]
        new_ids = []
        for oid in old_ids:
            new_ids.append(next_id)
            if oid in saved_opt_sd["state"]:
                new_state[next_id] = copy.deepcopy(saved_opt_sd["state"][oid])
                copied += 1
            next_id += 1
        meta["params"] = new_ids
        new_groups.append(meta)

    # Group 2: fresh trunk_2d params
    g2_meta = {k: v for k, v in opt.param_groups[2].items() if k != "params"}
    g2_ids = list(range(next_id, next_id + len(opt.param_groups[2]["params"])))
    g2_meta["params"] = g2_ids
    new_groups.append(g2_meta)

    opt.load_state_dict({"state": new_state, "param_groups": new_groups})
    return copied


def export_standard_adam_opt_sd(model, opt):
    """Repackage 3-group transition AdamW into the standard 2-group [decay, no_decay]
    format expected by `train_pytorch.py` (`decay_groups(model, wd)`)."""
    if len(opt.param_groups) != 3:
        return opt.state_dict()
    std_decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    std_no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    state_by_ptr = {id(p): opt.state[p] for g in opt.param_groups for p in g["params"] if p in opt.state}

    new_state = {}
    new_groups = []
    next_id = 0
    for gi, plist in enumerate((std_decay, std_no_decay)):
        meta = {k: v for k, v in opt.param_groups[gi].items() if k != "params"}
        ids = []
        for p in plist:
            ids.append(next_id)
            st = state_by_ptr.get(id(p))
            if st:
                new_state[next_id] = {
                    k: (v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v))
                    for k, v in st.items()
                }
            next_id += 1
        meta["params"] = ids
        new_groups.append(meta)
    return {"state": new_state, "param_groups": new_groups}


def set_arm_wd(opt, muon_opt, new_wd):
    opt.param_groups[0]["weight_decay"] = new_wd
    if len(opt.param_groups) >= 3:
        opt.param_groups[2]["weight_decay"] = new_wd
    if muon_opt is not None:
        muon_opt.param_groups[0]["weight_decay"] = new_wd


def train_chunk_arm(model, opt, scaler, c, s, cur_lr, scan,
                    muon_opt=None, grad_accum=1, trunk_warmup=0):
    device = c["x"].device
    n = c["x"].shape[0]
    perm = torch.randperm(n, device=device)
    model.train()
    sums, norms = [], []
    grad_accum = max(1, int(grad_accum))
    n_micro = (n + wsd.BATCH - 1) // wsd.BATCH
    opt.zero_grad(set_to_none=True)
    if muon_opt is not None:
        muon_opt.zero_grad(set_to_none=True)

    for micro_idx, i in enumerate(range(0, n, wsd.BATCH)):
        idx = perm[i:i + wsd.BATCH]
        b = {k: v[idx] for k, v in c.items()}
        with autocast("cuda"):
            pol, wdl, z = model(b["x"])
        lp, lv, lm, _ = wsd.sample_losses(pol, wdl, z, b)
        lp, lv, lm = lp.mean(), lv.mean(), (lm * b["mch_w"]).mean()
        loss = wsd.POLICY_W * lp + wsd.VALUE_W * lv + wsd.MCH_W * lm
        scaler.scale(loss / grad_accum if grad_accum > 1 else loss).backward()
        floor = (b["mch_h"] * b["mch_w"]).mean()
        sums.append(torch.stack([loss.detach(), lp.detach(), lv.detach(), lm.detach(),
                                 lm.detach() - floor]))
        s["total_samples"] += len(idx)
        s["level_samples"] += len(idx)

        is_step = ((micro_idx + 1) % grad_accum == 0) or (micro_idx + 1 == n_micro)
        if not is_step:
            continue

        # LR assignment (with short warmup on group 2 when transitioning trunk Muon -> AdamW)
        opt.param_groups[0]["lr"] = cur_lr
        opt.param_groups[1]["lr"] = cur_lr
        if len(opt.param_groups) >= 3:
            tlr = cur_lr
            if trunk_warmup > 0:
                prog = s["total_samples"] - s.get("arm_start_samples", 0)
                if prog < trunk_warmup:
                    tlr = cur_lr * max(0.05, prog / trunk_warmup)
            opt.param_groups[2]["lr"] = tlr
        if muon_opt is not None:
            muon_opt.param_groups[0]["lr"] = cur_lr

        if scan:
            scaler.unscale_(opt)
            if muon_opt is not None:
                scaler.unscale_(muon_opt)
            max_norm = wsd.CLIP_NORM if s["clip"]["on"] else float("inf")
            norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm))
        scaler.step(opt)
        if muon_opt is not None:
            scaler.step(muon_opt)
        scaler.update()
        if scaler._scale is not None:
            scaler._scale.clamp_(max=MAX_AMP_SCALE)
        model.project_params()
        opt.zero_grad(set_to_none=True)
        if muon_opt is not None:
            muon_opt.zero_grad(set_to_none=True)

    means = torch.stack(sums).mean(0).cpu().numpy()
    gn = torch.stack(norms).float().cpu().numpy() if norms else None
    return means, gn


def run_arm(arm_name, cfg, stub_path, shard_dir, sp_dir, exp_name,
            min_override=None, max_override=None, patience_override=None):
    paths = make_arm_dirs(sp_dir, exp_name, arm_name)
    done_file = os.path.join(paths["pretrain"], "done.json")
    if os.path.exists(done_file):
        with open(done_file) as f:
            info = json.load(f)
        print(f"[arm:{arm_name}] already finished (best swa_kl={info.get('best_swa_kl')}, "
              f"best swa_val={info.get('best_swa_val')} at {info.get('best_swa_samples')}); skipping.",
              flush=True)
        return info

    min_samples = min_override if min_override is not None else cfg["min_samples"]
    best_stop_samples = cfg.get("best_stop_samples")
    max_samples = max_override if max_override is not None else cfg.get("max_samples")
    pat_limit = patience_override if patience_override is not None else cfg["patience"]
    lrs = list(cfg["lrs"])
    sma_win = cfg["sma_win"]
    pat_target = cfg["patience_target"]
    grad_accum = cfg["grad_accum"]

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    all_files = sorted(glob.glob(os.path.join(shard_dir, "*" + wsd.SHARD_SUFFIX)))
    if not all_files:
        raise RuntimeError(f"no {wsd.SHARD_SUFFIX} shards in {shard_dir}")

    ckpt_latest = os.path.join(paths["pretrain"], "ckpt_latest.pt")
    ckpt_prev = os.path.join(paths["pretrain"], "ckpt_prev.pt")
    resuming = os.path.exists(ckpt_latest)
    load_path = ckpt_latest if resuming else stub_path
    ck = torch.load(load_path, map_location="cpu", weights_only=False)
    s = copy.deepcopy(ck["state"])
    name = ck["arch"]
    missing = [f for f in s["val_files"] if not os.path.exists(f)]
    if missing:
        raise RuntimeError(f"{len(missing)} saved val shards missing, e.g. {missing[0]}")

    val_set = set(s["val_files"])
    train_files = [f for f in all_files if f not in val_set]

    if not resuming:
        s["arm_name"] = arm_name
        s["arm_start_samples"] = int(s["total_samples"])
        s["arm_step_idx"] = 0               # 0 -> L3, 1 -> L4
        s["lr_level"] = wsd.DECAY_LEVEL_START
        s["level_samples"] = 0
        s["patience"] = 0
        s["dropout"] = cfg["dropout"]
        s["best_pat_kl"] = None
        s["best_trainer_kl"] = None
        s["best_swa_kl"] = None
        s["best_swa_val"] = None
        s["val_window"] = []
        s["swa_window"] = []
        s["tr_kl_window"] = []
        s["swa_kl_window"] = []
        s["act_window"] = []
        s["gn_window"] = []
        s["wd_cooldown"] = 0
        s["early_stopped"] = False

    model = PT_BUILDERS[name](VARIANTS[name], log_params=True).to(device)
    model.mch_logit = True
    model.load_state_dict(ck["model"])
    wsd.set_dropout(model, s["dropout"])

    cur_lr = lrs[s["arm_step_idx"]]
    muon_opt = None
    if cfg["optimizer"] == "muon":
        opt, muon_opt = wsd.make_muon_opts(model, cur_lr, muon_lr_mult=1.0, ns_steps=cfg["ns_steps"])
        opt.load_state_dict(ck["optimizer"])
        if "muon_optimizer" in ck:
            muon_opt.load_state_dict(ck["muon_optimizer"])
        else:
            raise RuntimeError(f"{load_path} has no muon_optimizer for muon_decay arm")
    else:
        opt = make_adam_transition_opt(model, cur_lr, float(s.get("wd", wsd.WEIGHT_DECAY)))
        if resuming and len(ck["optimizer"]["param_groups"]) == 3:
            opt.load_state_dict(ck["optimizer"])
        else:
            copied = load_adam_subset_into_transition_opt(opt, ck["optimizer"])
            print(f"[arm:{arm_name}] Muon->AdamW transition: preserved {copied} AdamW states, "
                  f"127 trunk matrices warming over {wsd.compact_count(TRUNK_ADAM_WARMUP)}", flush=True)

    set_arm_wd(opt, muon_opt, float(s.get("wd", wsd.WEIGHT_DECAY)))
    scaler = GradScaler("cuda", init_scale=2 ** 15)
    sc_sd = dict(ck["scaler"])
    if sc_sd.get("scale", 0) > MAX_AMP_SCALE:
        sc_sd["scale"] = MAX_AMP_SCALE
        sc_sd["_growth_tracker"] = 0
    scaler.load_state_dict(sc_sd)

    swa_sds = ck.get("swa_models") or {}
    model_params = list(model.parameters())
    swa_models, swa_params = {}, {}
    for aname, _, _, _ in wsd.SWA_ARMS:
        sm = copy.deepcopy(model)
        if aname in swa_sds:
            sm.load_state_dict(swa_sds[aname])
        sm.eval()
        for p in sm.parameters():
            p.requires_grad_(False)
        swa_models[aname] = sm
        swa_params[aname] = list(sm.parameters())
    del ck, swa_sds

    print("=" * 88)
    print(f"[arm:{arm_name}] {'RESUMING' if resuming else 'STARTING'} from {load_path}")
    print(f"[arm:{arm_name}] dir       {paths['root']}")
    print(f"[arm:{arm_name}] samples   {s['total_samples']:,}  wd {s['wd']:.4f}  dropout {s['dropout']:.2f}")
    print(f"[arm:{arm_name}] opt       {cfg['optimizer']}  grad_accum {grad_accum} (B={wsd.BATCH * grad_accum})  "
          f"lrs {[f'{x:.1e}' for x in lrs]}")
    print(f"[arm:{arm_name}] stopping  min {wsd.compact_count(min_samples)}/step  "
          f"patience {pat_limit} @ {wsd.compact_count(EXP_CHECKIN)} on {pat_target} SMA({sma_win}) total_KL")
    print("=" * 88, flush=True)

    train_pool, val_pool = wsd.Pool(wsd.TRAIN_POOL, "train"), wsd.Pool(wsd.VAL_POOL, "val")
    train_stream, val_stream = wsd.ShardStream(train_files), wsd.ShardStream(s["val_files"])
    wsd.STOP.clear()
    threads = ([threading.Thread(target=wsd.gatherer, args=(train_stream, train_pool), daemon=True)
                for _ in range(wsd.N_TRAIN_GATHERERS)]
               + [threading.Thread(target=wsd.gatherer, args=(val_stream, val_pool), daemon=True)
                  for _ in range(wsd.N_VAL_GATHERERS)])
    ready = queue.Queue(maxsize=wsd.READY_CHUNKS)
    stage_stop = threading.Event()
    stage_t = threading.Thread(target=wsd.stager, args=(train_pool, ready, stage_stop), daemon=True)
    for t in threads:
        t.start()
    stage_t.start()

    eval_csv = os.path.join(paths["csv"], "eval_progress.csv")
    pre_csv = os.path.join(paths["csv"], "pretrain_progress.csv")
    swa_csv = os.path.join(paths["csv"], "swa_sweep.csv")
    ckpt_trainer_best = os.path.join(paths["pretrain"], "ckpt_trainer_best.pt")
    ckpt_swa_best = os.path.join(paths["pretrain"], "ckpt_swa_long_best.pt")
    begin = time.time() - s["wall_s"]
    win = {"t": time.time(), "samples": s["total_samples"], "wait": 0.0,
           "reads": 0, "loss": [], "gn": []}
    print("[pool] filling", flush=True)

    try:
        while not s.get("early_stopped"):
            cur_lr = lrs[s["arm_step_idx"]]
            t0 = time.time()
            c = ready.get()
            wait = time.time() - t0
            win["wait"] += wait
            report = (s["total_samples"] + wsd.CHUNK) % EXP_CHECKIN == 0
            scan = s["clip"]["on"] or report
            g = wsd.to_gpu(c, device)
            t1 = time.time()
            means, gn = train_chunk_arm(
                model, opt, scaler, g, s, cur_lr, scan,
                muon_opt=muon_opt, grad_accum=grad_accum,
                trunk_warmup=(TRUNK_ADAM_WARMUP if cfg["optimizer"] == "adam" else 0),
            )
            s["chunks_done"] += 1

            with torch.no_grad():
                for aname, every_chunks, span, _ in wsd.SWA_ARMS:
                    if s["chunks_done"] % every_chunks == 0:
                        alpha = 2.0 / (span + 1.0)
                        torch._foreach_lerp_(swa_params[aname], model_params, alpha)

            win["loss"].append(means)
            if gn is not None:
                win["gn"].extend(gn.tolist())
                banner = wsd.update_clip(s["clip"], (gn > wsd.CLIP_NORM) | ~np.isfinite(gn), report)
                if banner:
                    print(banner, flush=True)
            print(f"[{arm_name}] loss {means[0]:.3f}  p {means[1]:.3f}  v {means[2]:.3f}  "
                  f"m {means[3]:.4f}  samples {s['total_samples']:>11,}  "
                  f"{time.time() - t1:5.2f}s  wait {wait:4.2f}s", flush=True)

            if s["total_samples"] % EXP_CHECKIN:
                continue

            vc = val_pool.take(wsd.VAL_SAMPLES_DECAY)
            val_pool.take(2 * wsd.VAL_SAMPLES_DECAY)
            val_gpu = wsd.to_gpu(wsd.prep_chunk(vc), device)
            ev = wsd.evaluate(model, val_gpu, use_probe=True)
            ev_arms = {aname: wsd.evaluate(swa_models[aname], val_gpu, use_probe=rp)
                       for aname, _, _, rp in wsd.SWA_ARMS}
            s["checkins"] += 1
            vl = ev["val_loss"]
            ev_long = ev_arms["swa_long"]

            bad = [k for k, ok in (
                ("train loss", np.isfinite(np.asarray(win["loss"])).all()),
                ("val loss", np.isfinite(vl)),
                ("weights", torch.stack([torch.isfinite(p).all()
                                         for p in model.parameters()]).all().item()),
            ) if not ok]
            if bad:
                print(f"[NAN] {', '.join(bad)} non-finite at {s['total_samples']:,}; stopping arm", flush=True)
                return None

            tr_kl = total_kl(ev)
            sw_kl = total_kl(ev_long)

            for wkey, val_v, wlen in (
                ("val_window", float(vl), sma_win),
                ("swa_window", float(ev_long["val_loss"]), sma_win),
                ("tr_kl_window", tr_kl, sma_win),
                ("swa_kl_window", sw_kl, sma_win),
            ):
                arr = s.setdefault(wkey, [])
                arr.append(val_v)
                if len(arr) > wlen:
                    del arr[:-wlen]

            s["val_ema"] = float(sum(s["val_window"]) / len(s["val_window"]))
            s["swa_ema"] = float(sum(s["swa_window"]) / len(s["swa_window"]))
            tr_kl_sma = float(sum(s["tr_kl_window"]) / len(s["tr_kl_window"]))
            sw_kl_sma = float(sum(s["swa_kl_window"]) / len(s["swa_kl_window"]))

            pat_metric = sw_kl_sma if pat_target == "swa_long" else tr_kl_sma
            mark = " "
            if s["best_pat_kl"] is None or pat_metric < s["best_pat_kl"]:
                s["best_pat_kl"] = pat_metric
                s["best_val_ema"] = s["swa_ema"] if pat_target == "swa_long" else s["val_ema"]
                s["patience"] = 0
                mark = "+"
            else:
                s["patience"] = s.get("patience", 0) + 1
                mark = "-"

            # Save best trainer & best swa_long checkpoints by total_KL SMA
            if s["best_trainer_kl"] is None or tr_kl_sma < s["best_trainer_kl"]:
                s["best_trainer_kl"] = tr_kl_sma
                s["best_trainer_val"] = s["val_ema"]
                s["best_trainer_samples"] = s["total_samples"]
                wsd.save_ckpt(ckpt_trainer_best, model, opt, scaler, s, name, muon_opt=muon_opt)
            if s["best_swa_kl"] is None or sw_kl_sma < s["best_swa_kl"]:
                s["best_swa_kl"] = sw_kl_sma
                s["best_swa_val"] = s["swa_ema"]
                s["best_swa_samples"] = s["total_samples"]
                wsd.save_ckpt(ckpt_swa_best, swa_models["swa_long"], opt, scaler, s, name)

            decay_drop = False
            drop_reason = None
            hit_patience = s["level_samples"] >= min_samples and s["patience"] >= pat_limit
            hit_best_after = (best_stop_samples is not None
                              and s["level_samples"] >= best_stop_samples
                              and mark == "+")
            hit_cap = max_samples is not None and s["level_samples"] >= max_samples
            if hit_patience or hit_best_after or hit_cap:
                if hit_patience:
                    drop_reason = "patience"
                elif hit_best_after:
                    drop_reason = f"new best >= {best_stop_samples / 1e6:.0f}M"
                else:
                    drop_reason = f"cap {max_samples / 1e6:.0f}M"
                if s["arm_step_idx"] < len(lrs) - 1:
                    decay_drop = True
                else:
                    s["early_stopped"] = True

            now = time.time()
            el = now - win["t"]
            s["wall_s"] = now - begin
            samp_s = (s["total_samples"] - win["samples"]) / max(el, 1e-9)
            lm = np.mean(win["loss"], axis=0)
            reads = train_stream.reads + val_stream.reads
            gn_mean = wsd.finite_mean(win["gn"])

            # Write identical stitchable CSV rows
            row_e = {"samples": s["total_samples"], "lr": cur_lr,
                     "grad_norm_mean": gn_mean,
                     "train_loss": lm[0], "train_policy_ce": lm[1], "train_value_ce": lm[2],
                     "train_mch_ce": lm[3], "train_mch_kl": lm[4], **ev}
            row_p = {"samples": s["total_samples"], "wall_s": s["wall_s"], "samp_s": samp_s,
                     "lr_level": s["lr_level"], "dropout": s["dropout"],
                     "patience": s.get("patience", 0), "val_ema": s["val_ema"],
                     "best_val_ema": s["best_val_ema"], "amp_scale": scaler.get_scale(),
                     "clip_armed": int(s["clip"]["on"]), "fetch_wait_s": win["wait"],
                     "train_pool": train_pool.n, "val_pool": val_pool.n,
                     "ready_q": ready.qsize(), "shards_read_s": (reads - win["reads"]) / max(el, 1e-9),
                     "mch_w_mate": ev["mch_w_mate"], "mch_w_hn": ev["mch_w_hn"],
                     "mch_w_rest": ev["mch_w_rest"],
                     **{k: v for k, v in ev.items() if k.startswith(("gate_", "act_"))},
                     "wd": s.get("wd", wsd.WEIGHT_DECAY),
                     "swa_val_loss": ev_long["val_loss"],
                     "swa_policy_ce": ev_long["policy_ce"],
                     "swa_value_ce": ev_long["value_ce"],
                     "swa_mch_ce": ev_long["mch_ce"],
                     "swa_top1_exact": ev_long["top1_exact"],
                     "swa_value_q_corr": ev_long["value_q_corr"],
                     "swa_mch_mate_mae": ev_long["mch_mate_mae"]}
            best_arm = min(wsd.SWA_ARMS, key=lambda a: ev_arms[a[0]]["val_loss"])[0]
            row_s = {"samples": s["total_samples"], "wall_s": s["wall_s"], "lr": cur_lr,
                     "lr_level": s["lr_level"], "wd": s.get("wd", wsd.WEIGHT_DECAY),
                     "grad_norm_mean": gn_mean, "train_loss": lm[0],
                     "best_swa_arm": best_arm, "best_swa_ckpt": "ckpt_swa_long_best.pt"}
            for prefix, ev_d, probed in [("trainer", ev, True)] + [
                    (n, ev_arms[n], pr) for n, _, _, pr in wsd.SWA_ARMS]:
                for k in wsd.SWA_METRIC_KEYS:
                    row_s[f"{prefix}_{k}"] = ev_d[k]
                if probed:
                    for k in wsd.PROBE_KEYS:
                        if k in ev_d:
                            row_s[f"{prefix}_{k}"] = ev_d[k]

            wsd.append_csv(eval_csv, wsd.EVAL_COLS, row_e)
            wsd.append_csv(pre_csv, wsd.PRETRAIN_COLS, row_p)
            wsd.append_csv(swa_csv, wsd.SWA_SWEEP_COLS, row_s)

            head = (f"== [{arm_name}] ck {s['checkins']} == {s['total_samples']:,} == "
                    f"L{s['lr_level']} ({cur_lr:.1e}) ")
            print()
            print(head + "=" * max(2, 89 - len(head)))
            cap_str = f"-{max_samples / 1e6:.0f}" if max_samples is not None else ""
            print(f"  {pat_target}_KL sma{sma_win} {pat_metric:.4f}{mark}  best {s['best_pat_kl']:.4f}   "
                  f"patience {s['patience']}/{pat_limit} ({s['level_samples'] / 1e6:.1f}/{min_samples / 1e6:.0f}{cap_str}M)   "
                  f"wd {s['wd']:.4f}   grad {gn_mean:.2f}   amp {scaler.get_scale():.0f}")
            print(f"  {'model':<11}{'val':>8}{'tot_KL':>8}{'pol_kl':>8}{'val_kl':>8}{'mch_kl':>8}"
                  f"{'exact':>7}{'q_cor':>7}{'act':>6}")
            print(f"  {'trainer':<11}{vl:>8.4f}{tr_kl:>8.4f}{ev['policy_kl']:>8.4f}"
                  f"{ev['value_wdl_kl']:>8.4f}{ev['mch_kl']:>8.4f}"
                  f"{ev['top1_exact']:>7.3f}{ev['value_q_corr']:>7.3f}"
                  f"{ev.get('act_trunk_max', float('nan')):>6.1f}")
            print(f"  {'swa_long':<11}{ev_long['val_loss']:>8.4f}{sw_kl:>8.4f}{ev_long['policy_kl']:>8.4f}"
                  f"{ev_long['value_wdl_kl']:>8.4f}{ev_long['mch_kl']:>8.4f}"
                  f"{ev_long['top1_exact']:>7.3f}{ev_long['value_q_corr']:>7.3f}"
                  f"{ev_long.get('act_trunk_max', float('nan')):>6.1f}")
            print(f"  clip {'on' if s['clip']['on'] else 'off'}  dropout {s['dropout']:.2f}  |  "
                  f"{samp_s:,.0f}/s  wait {win['wait']:.2f}s  ready {ready.qsize()}", flush=True)

            wd_banner = wsd.update_wd(
                s, opt, ev.get("act_trunk_max"), gn_mean,
                sma_win=EXP_WD_SMA,
                wd_cooldown=EXP_WD_COOLDOWN,
                wd_relax_cooldown=EXP_WD_RELAX_COOLDOWN,
                muon_opt=muon_opt,
            )
            if wd_banner:
                set_arm_wd(opt, muon_opt, float(s["wd"]))
                print(wd_banner, flush=True)

            if decay_drop:
                prev_lvl = s["lr_level"]
                path = os.path.join(paths["pretrain"], f"ckpt_lr{prev_lvl}_end.pt")
                wsd.save_ckpt(path, model, opt, scaler, s, name, swa_models=swa_models, muon_opt=muon_opt)
                s["arm_step_idx"] += 1
                s["lr_level"] = prev_lvl + 1
                s["level_samples"] = 0
                s["patience"] = 0
                s["best_pat_kl"] = None
                s["val_window"] = []
                s["swa_window"] = []
                s["tr_kl_window"] = []
                s["swa_kl_window"] = []
                print(f"[{arm_name} DECAY DROP ({drop_reason})] L{prev_lvl} ({cur_lr:.1e}) -> "
                      f"L{s['lr_level']} ({lrs[s['arm_step_idx']]:.1e}) at {s['total_samples']:,}",
                      flush=True)

            if os.path.exists(ckpt_latest):
                os.replace(ckpt_latest, ckpt_prev)
            wsd.save_ckpt(ckpt_latest, model, opt, scaler, s, name, swa_models=swa_models, muon_opt=muon_opt)
            wsd.save_state_json(paths["pretrain"], s)
            win = {"t": now, "samples": s["total_samples"], "wait": 0.0,
                   "reads": reads, "loss": [], "gn": []}
    finally:
        stage_stop.set()
        wsd.STOP.set()

    # Export selfplay-ready models/ from ckpt_swa_long_best.pt
    best_swa_ck = torch.load(ckpt_swa_best, map_location="cpu", weights_only=False)
    swa_models["swa_long"].load_state_dict(best_swa_ck["model"])
    sd = {"model": swa_models["swa_long"].state_dict(), "arch": name}
    for m in wsd.LINEAGE_MODELS:
        torch.save(sd, os.path.join(paths["models"], f"{m}.pt"))
    torch.save(export_standard_adam_opt_sd(model, opt), os.path.join(paths["models"], "player_opt.pt"))

    summary = {
        "arm": arm_name,
        "stub": stub_path,
        "start_samples": s["arm_start_samples"],
        "end_samples": s["total_samples"],
        "best_swa_kl": s.get("best_swa_kl"),
        "best_swa_val": s.get("best_swa_val"),
        "best_swa_samples": s.get("best_swa_samples"),
        "best_trainer_kl": s.get("best_trainer_kl"),
        "best_trainer_val": s.get("best_trainer_val"),
        "best_trainer_samples": s.get("best_trainer_samples"),
    }
    with open(done_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[arm:{arm_name}] DONE -> best swa_long total_KL={summary['best_swa_kl']:.4f} "
          f"(val={summary['best_swa_val']:.4f} @ {summary['best_swa_samples']:,}), "
          f"models exported to {paths['models']}", flush=True)
    return summary


def main():
    faulthandler.enable()
    from dotenv import load_dotenv
    load_dotenv()
    from chessbot import SP_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["muon_decay", "swa_shelf", "all"],
                    default="all", help="which decay arm to run (default: all sequentially)")
    ap.add_argument("--stub", default=DEFAULT_STUB,
                    help="path to L2 stable snapshot checkpoint (default: ckpt_stable_300M.pt)")
    ap.add_argument("--exp-name", default=DEFAULT_EXP_NAME,
                    help="experiment parent dir under SP_DIR (default: decay_exp_300m)")
    ap.add_argument("--shard-dir", default=wsd.DEFAULT_SHARD_DIR)
    ap.add_argument("--min-samples", type=int, default=None,
                    help="override min samples per decay step (default: 20M)")
    ap.add_argument("--max-samples", type=int, default=None,
                    help="override max samples cap per decay step (default: 30M)")
    ap.add_argument("--patience", type=int, default=None,
                    help="override patience check-ins at 204.8K (default: 20)")
    args = ap.parse_args()

    if not SP_DIR:
        ap.error("SP_DIR is not set")
    if not os.path.exists(args.stub):
        ap.error(f"stub checkpoint not found: {args.stub}")

    to_run = list(ARMS.keys()) if args.arm == "all" else [args.arm]
    results = []
    for arm_name in to_run:
        res = run_arm(
            arm_name, ARMS[arm_name], args.stub, args.shard_dir, SP_DIR, args.exp_name,
            min_override=args.min_samples, max_override=args.max_samples,
            patience_override=args.patience,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if res:
            results.append(res)

    if len(results) > 1:
        print("\n" + "=" * 84)
        print("3-ARM DECAY EXPERIMENTATION SUMMARY")
        print(f"{'arm':<14} {'end_M':>7} {'best_swa_KL':>12} {'best_swa_val':>13} {'at_M':>7} {'best_tr_KL':>11}")
        for r in results:
            print(f"{r['arm']:<14} {r['end_samples']/1e6:>7.1f} {r['best_swa_kl']:>12.4f} "
                  f"{r['best_swa_val']:>13.4f} {r['best_swa_samples']/1e6:>7.1f} {r['best_trainer_kl']:>11.4f}")
        print("=" * 84, flush=True)


if __name__ == "__main__":
    main()
