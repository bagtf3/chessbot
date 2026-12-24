"""Production pretrainer: WSD + Muon (BS 1024 = 256 x ga4, ns=5) + WD hysteresis + SWA shelf.

Schedule:
  - Warmup: 409.6K -> L0 (1.0e-3)
  - L0 (1.0e-3): 0 -> 10.24M samples
  - L1 (4.0e-4): 10.24M -> 25.60M samples
  - L2 (2.0e-4, stable): 25.60M -> 400M samples (dropout 0.10 -> 0.05 at 350M)
  - L3 (1.0e-4, swa_shelf): 400M+, >=30M min, patience 25 or new best >=40M (dropout 0.025)

All winning hyperparameters are hardcoded at the top of this file (no YAML config).
Exports player.pt (SWA), trainer.pt, swa_state.pt, player_opt.pt, muon_opt.pt,
wd_state.json, csv/eval_historic.csv, and selfplay buffers on completion.

Usage:
    python scripts/train/pretrain_v2.py --lineage <run_tag>
"""
import argparse
import copy
import csv
import faulthandler
import glob
import json
import math
import os
import pickle
import queue
import random
import shutil
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

from xerces.model import PT_BUILDERS, VARIANTS
from xerces.config import MCH_K, MCH_P
from xerces.training.replay_buffer import SHARD_SIZE
from xerces.utils import compact_count
from xerces.training.pretrain_data import (
    SHARD_SUFFIX, XC0BPA_WIDTH, mch_target, new_shard_path, read_shard,
    write_shard,
)

DEFAULT_SHARD_DIR = r"D:\Data\chessbot_data\training_data\pretrain_shards"
CONFIG_TEMPLATE = "m137_8c8t_selfplay17"
LINEAGE_MODELS = ("pretrain", "player", "backup", "end_of_last_run", "run_minus5")
DEFAULT_MODEL = "m137_4g10t_d256s"
TEST_MODEL = "m137s_2g4t_d64"

NPOL = 1858
PMAX = 224               # padded policy width; a position has at most 218 legal moves
CHUNK = 10_240
BATCH = 256
GRAD_ACCUM = 4           # effective batch size = 1,024
USE_MUON = True
MUON_NS_STEPS = 5
MUON_LR_MULT = 1.0
MUON_WARMUP = 2_048_000
EVAL_BATCH = 1_024
TRAIN_POOL = 512_000
VAL_POOL = 256_000
VAL_BURN = 2 * CHUNK     # extra val positions discarded per check-in to churn val shards faster
POOL_MIN_FRAC = 0.5      # after the first fill, draws wait until the pool is this full
READY_CHUNKS = 3
N_TRAIN_GATHERERS = 3
N_VAL_GATHERERS = 1
VAL_FRACTION = 0.01
SPLIT_SEED = 0

PROTECTED_LINEAGES = {"m137_4g10t_d256s", "wsd_swa_exp1"}

LR_MAX = 1e-3
# WSD schedule: L0/L1 warmup -> L2 Stable (to 400M) -> L3 swa_shelf (1e-4, >=30M, pat 25 or new best >=40M)
LR_LEVELS = [1.0e-3, 4.0e-4, 2.0e-4, 1.0e-4]
DECAY_LEVEL_START = 3                    # index of swa_shelf level in LR_LEVELS
L0_END = 10_240_000                      # 10M (20 check-ins of 512K)
L1_END = 25_600_000                      # +15M (30 check-ins of 512K)
DECAY_START = 400_000_000                # start swa_shelf phase here
DECAY_MIN_SAMPLES = 30_000_000           # >=30M in swa_shelf
DECAY_BEST_STOP_SAMPLES = 40_000_000     # stop on first new best >=40M
DECAY_PATIENCE = 25                      # check-ins at 204.8K cadence (~5.12M)
SNAPSHOT_EVERY = 50_000_000              # save ckpt_stable_{M}M.pt during L2
MAX_AMP_SCALE = 131_072.0                # cap GradScaler at 2^17 so fp16 can't double to 524288 & NaN

ADAM_BETA2 = 0.95
WEIGHT_DECAY = 0.05
WD_MIN, WD_MAX = 0.003, 0.08
WD_ACT_LO, WD_ACT_RELAX, WD_ACT_HI = 25.0, 65.0, 90.0
WD_GN_HI = 3.8
WD_UP, WD_DOWN, WD_RELAX = 1.08, 0.90, 0.95
# Stable cadence (256K check-ins): 24 * 256K = 6.1M cooldown, 40 * 256K = 10.2M relax
WD_COOLDOWN_STABLE = 24
WD_RELAX_COOLDOWN_STABLE = 40
VAL_SMA_STABLE = 10
VAL_SAMPLES_STABLE = int(1.5 * CHUNK)    # 15,360 val samples per 256K check-in
# Shelf cadence (204.8K check-ins): 30 * 204.8K = 6.14M cooldown, 50 * 204.8K = 10.24M relax
DECAY_CHECKIN = 20 * CHUNK               # 204,800 samples
WD_SMA_DECAY = 5
WD_COOLDOWN_DECAY = 30
WD_RELAX_COOLDOWN_DECAY = 50
VAL_SMA_DECAY = 7                        # SMA(7) on swa_long total_KL for shelf patience
VAL_SAMPLES_DECAY = CHUNK                # 10,240 val samples per 204.8K check-in
DROPOUT_L2_STEP = 350_000_000            # drop 0.10 -> 0.05 at 350M
DROPOUT = (0.10, 0.05, 0.025)            # <350M: 0.10, 350M-400M: 0.05, swa_shelf: 0.025

# Active SWA shadow bank: (name, update_every_chunks, span_updates, run_probes)
SWA_ARMS = [
    ("swa_long", 4, 100, True),    # every 40,960, span 100 -> 4.10M window (probed)
]
# Keep retired arms in CSV header so historical rows stay intact
CSV_SWA_ARMS = [
    ("swa_short",  True),
    ("swa_mid",    False),
    ("swa_coarse", False),
    ("swa_long",   True),
    ("swa_xl",     True),
]
VAL_BURN = 2 * VAL_SAMPLES_STABLE  # 2x burn-and-churn (scaled per phase below)

POLICY_W, VALUE_W, MCH_W = 1.0, 1.0, 0.5
MASK_LOGIT = -1e4
MCH_Q_FULL = 0.9
MCH_W_FLOOR = 0.02
MCH_W_POW = 6
MCH_MATE_W = 3.0         # weight on md != 0 before the chunk renormalization
HN_Q = 0.9
HN_MCH = 0.3
QUIET_Q = 0.5

GATE_GROUPS = ("attn", "conv", "wdl", "mch")
GATE_LO, GATE_HI = 0.02, 0.98

CLIP_NORM = 5.0
CLIP_CALM_STEPS = 1000
CLIP_CALM_MAX = 2
CLIP_REARM_CLIPS = 10

PROFILES = {
    "full": dict(checkin=25 * CHUNK, warmup=409_600,
                 max_samples=500_000_000),
    "test": dict(checkin=10 * CHUNK, warmup=102_400,
                 max_samples=4_096_000),
}

SWA_METRIC_KEYS = [
    "val_loss", "policy_ce", "value_ce", "mch_ce", "mch_kl",
    "value_wdl_kl", "value_q_mse", "value_q_corr",
    "policy_kl", "top1_exact", "avg_max_prob", "top1_mass", "top3_mass",
    "mch_mate_mae", "mch_mate_sign", "mch_hn_fp", "mch_quiet_abs",
]
PROBE_KEYS = (
    [f"gate_{g}_{k}" for g in GATE_GROUPS
     for k in ("mean", "lo", "hi", "shut", "open", "units")]
    + ["act_trunk_max", "act_trunk_blk", "act_pol_max", "act_wdl_max"]
)


def build_swa_sweep_cols():
    cols = ["samples", "wall_s", "lr", "lr_level", "wd", "grad_norm_mean", "train_loss",
            "best_swa_arm", "best_swa_ckpt"]
    for prefix, probed in [("trainer", True)] + CSV_SWA_ARMS:
        for k in SWA_METRIC_KEYS:
            cols.append(f"{prefix}_{k}")
        if probed:
            for k in PROBE_KEYS:
                cols.append(f"{prefix}_{k}")
    return cols


SWA_SWEEP_COLS = build_swa_sweep_cols()

EVAL_COLS = [
    "samples", "lr", "grad_norm_mean",
    "train_loss", "train_policy_ce", "train_value_ce", "train_mch_ce", "train_mch_kl",
    "val_loss", "value_ce", "policy_ce", "mch_ce", "mch_kl",
    "value_wdl_kl", "value_q_mse", "value_q_corr",
    "policy_kl", "top1_exact", "avg_max_prob", "top1_mass", "top3_mass",
    "mch_mate_mae", "mch_mate_sign", "mch_hn_fp", "mch_quiet_abs",
]
PRETRAIN_COLS = [
    "samples", "wall_s", "samp_s", "lr_level", "dropout", "patience",
    "val_ema", "best_val_ema", "amp_scale", "clip_armed",
    "fetch_wait_s", "train_pool", "val_pool", "ready_q", "shards_read_s",
    "mch_w_mate", "mch_w_hn", "mch_w_rest",
    *[f"gate_{g}_{k}" for g in GATE_GROUPS
      for k in ("mean", "lo", "hi", "shut", "open", "units")],
    "act_trunk_max", "act_trunk_blk", "act_pol_max", "act_wdl_max",
    "wd", "swa_val_loss", "swa_policy_ce", "swa_value_ce", "swa_mch_ce",
    "swa_top1_exact", "swa_value_q_corr", "swa_mch_mate_mae",
]

STOP = threading.Event()


def shard_to_block(sh):
    """Columnar shard -> padded-policy block for the pools."""
    off = sh["pol_off"].astype(np.int64)
    cnt = np.diff(off)
    n = len(cnt)
    if cnt.max() > PMAX:
        raise ValueError(f"{cnt.max()} legal moves > PMAX {PMAX}")
    rows = np.repeat(np.arange(n), cnt)
    cols = np.arange(off[-1]) - np.repeat(off[:-1], cnt)
    pidx = np.zeros((n, PMAX), np.int16)
    pval = np.zeros((n, PMAX), np.float16)
    pidx[rows, cols] = sh["pol_idx"]
    pval[rows, cols] = sh["pol_val"]
    return {"x": sh["x"], "pidx": pidx, "pval": pval, "nleg": cnt.astype(np.int16),
            "wdl": sh["wdl"], "md": sh["md"]}


def block_to_shard(b):
    """Padded-policy block -> columnar shard (pretrain_data format)."""
    nleg = b["nleg"].astype(np.int64)
    keep = np.arange(PMAX)[None, :] < nleg[:, None]
    return {"x": b["x"], "pol_off": np.concatenate([[0], np.cumsum(nleg)]).astype(np.int32),
            "pol_idx": b["pidx"][keep], "pol_val": b["pval"][keep],
            "wdl": b["wdl"], "md": b["md"]}


class ShardStream:
    """Shared shard order for a pool's gatherers, reshuffled every pass."""

    def __init__(self, files):
        self.files = list(files)
        self.order = []
        self.lock = threading.Lock()
        self.reads = 0

    def next(self):
        with self.lock:
            if not self.order:
                self.order = random.sample(self.files, len(self.files))
            self.reads += 1
            return self.order.pop()


class Pool:
    """Columnar draining pool: gatherers append, take() removes a random k."""

    KEYS = ("x", "pidx", "pval", "nleg", "wdl", "md")

    def __init__(self, cap, name):
        self.cap, self.name, self.n = cap, name, 0
        self.a = {"x": np.empty((cap, XC0BPA_WIDTH), np.uint8),
                  "pidx": np.zeros((cap, PMAX), np.int16),
                  "pval": np.zeros((cap, PMAX), np.float16),
                  "nleg": np.zeros(cap, np.int16),
                  "wdl": np.zeros((cap, 3), np.float16),
                  "md": np.zeros(cap, np.int8)}
        self.cond = threading.Condition()
        self.warm = False
        self.rng = np.random.default_rng()

    def add(self, blk):
        m = len(blk["md"])
        with self.cond:
            while self.n + m > self.cap:
                self.warm = True
                self.cond.notify_all()
                if not self.cond.wait(0.1) and STOP.is_set():
                    return
            for k in self.KEYS:
                self.a[k][self.n:self.n + m] = blk[k]
            self.n += m
            self.cond.notify_all()

    def take(self, k, stop=STOP):
        with self.cond:
            while not (self.warm and self.n >= max(k, int(self.cap * POOL_MIN_FRAC))):
                if stop.is_set():
                    return None
                self.cond.wait(0.1)
            n = self.n
            sel = np.sort(self.rng.choice(n, k, replace=False))
            out = {key: self.a[key][sel] for key in self.KEYS}
            tail = n - k
            holes = sel[sel < tail]
            fill = np.ones(k, bool)
            fill[sel[sel >= tail] - tail] = False
            src = np.arange(tail, n)[fill]
            for key in self.KEYS:
                self.a[key][holes] = self.a[key][src]
            self.n = tail
            self.cond.notify_all()
        return out


def gatherer(stream, pool):
    while not STOP.is_set():
        path = stream.next()
        try:
            blk = shard_to_block(read_shard(path))
        except Exception as e:
            print(f"[pool-{pool.name}] read fail {os.path.basename(path)}: {e}", flush=True)
            continue
        pool.add(blk)


def prep_chunk(c):
    """Targets and per-chunk MCH weights (mean 1.0 over the chunk)."""
    wdl = c["wdl"].astype(np.float32)
    md = c["md"]
    u = np.clip(np.abs(wdl[:, 0] - wdl[:, 2]) / MCH_Q_FULL, 0.0, 1.0)
    w = MCH_W_FLOOR + (1 - MCH_W_FLOOR) * u ** MCH_W_POW
    w = np.where(md != 0, MCH_MATE_W, w).astype(np.float32)
    c["mch_w"] = w * len(w) / w.sum()
    c["mch_t"] = mch_target(md).astype(np.float32)
    p = np.clip((c["mch_t"] + 1) / 2, 1e-7, 1 - 1e-7)
    # BCE floor per sample: the entropy of its soft target
    c["mch_h"] = (-(p * np.log(p) + (1 - p) * np.log(1 - p))).astype(np.float32)
    c["wdl"] = wdl
    return c


def stager(pool, ready, stop):
    while not stop.is_set():
        c = pool.take(CHUNK, stop)
        if c is None:
            return
        c = prep_chunk(c)
        while not stop.is_set():
            try:
                ready.put(c, timeout=0.5)
                break
            except queue.Full:
                continue


def to_gpu(c, device):
    """Chunk -> device tensors with a dense policy target and legal mask."""
    g = {k: torch.from_numpy(np.ascontiguousarray(c[k])).to(device, non_blocking=True)
         for k in ("x", "pidx", "pval", "nleg", "wdl", "md", "mch_t", "mch_w", "mch_h")}
    n = g["x"].shape[0]
    valid = torch.arange(PMAX, device=device)[None, :] < g["nleg"][:, None].long()
    idx = torch.where(valid, g["pidx"].long(), 0)
    g["ptgt"] = torch.zeros(n, NPOL, device=device).scatter_add_(
        1, idx, torch.where(valid, g["pval"].float(), 0.0))
    g["legal"] = torch.zeros(n, NPOL, device=device).scatter_add_(
        1, idx, valid.float()) > 0
    return g


def sample_losses(pol, wdl, z, b):
    """Per-sample policy CE (masked to legal), WDL CE and MCH BCE on 2z."""
    logp = pol.float().masked_fill(~b["legal"], MASK_LOGIT).log_softmax(-1)
    lp = -(b["ptgt"] * logp).sum(-1)
    lv = -(b["wdl"] * wdl.float().log_softmax(-1)).sum(-1)
    lm = F.binary_cross_entropy_with_logits(
        2 * z.float().squeeze(-1), (b["mch_t"] + 1) / 2, reduction="none")
    return lp, lv, lm, logp


def set_dropout(model, p):
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = p


def make_opt(model, lr):
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, ADAM_BETA2), fused=True)


def make_muon_opts(model, lr, muon_lr_mult=1.0, ns_steps=5):
    """Hybrid optimizer: Fast batched Muon on hidden 2D/4D trunk matrices,
    fused AdamW on stem, positional embeddings, output heads, and 1D/0D params."""
    from xerces.training.muon import Muon, split_muon_params
    muon_params, adam_decay, adam_no_decay = split_muon_params(model)
    adam_opt = torch.optim.AdamW(
        [{"params": adam_decay, "weight_decay": WEIGHT_DECAY},
         {"params": adam_no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, ADAM_BETA2), fused=True)
    muon_opt = Muon(
        muon_params, lr=lr * muon_lr_mult, weight_decay=WEIGHT_DECAY,
        momentum=0.95, nesterov=True, ns_steps=ns_steps, rms_scale=0.2)
    return adam_opt, muon_opt


def extract_adam_subset(model, full_opt_sd, adam_opt):
    """When transitioning from a full-model AdamW checkpoint to Muon+AdamW,
    preserve the exact saved AdamW moments for every param staying in AdamW."""
    if (len(full_opt_sd["param_groups"]) == len(adam_opt.param_groups)
            and all(len(g1["params"]) == len(g2["params"])
                    for g1, g2 in zip(full_opt_sd["param_groups"], adam_opt.param_groups))):
        adam_opt.load_state_dict(full_opt_sd)
        return sum(len(g["params"]) for g in adam_opt.param_groups)
    full_decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    full_no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    if (len(full_opt_sd["param_groups"]) != 2
            or len(full_opt_sd["param_groups"][0]["params"]) != len(full_decay)
            or len(full_opt_sd["param_groups"][1]["params"]) != len(full_no_decay)):
        return 0
    old_id_by_ptr = {}
    for p, oid in zip(full_decay, full_opt_sd["param_groups"][0]["params"]):
        old_id_by_ptr[id(p)] = oid
    for p, oid in zip(full_no_decay, full_opt_sd["param_groups"][1]["params"]):
        old_id_by_ptr[id(p)] = oid

    new_groups = []
    new_state = {}
    next_id = 0
    copied = 0
    for gi, pg in enumerate(adam_opt.param_groups):
        g_meta = {k: v for k, v in full_opt_sd["param_groups"][gi].items() if k != "params"}
        new_ids = []
        for p in pg["params"]:
            oid = old_id_by_ptr.get(id(p))
            new_ids.append(next_id)
            if oid is not None and oid in full_opt_sd["state"]:
                new_state[next_id] = full_opt_sd["state"][oid]
                copied += 1
            next_id += 1
        g_meta["params"] = new_ids
        new_groups.append(g_meta)
    adam_opt.load_state_dict({"state": new_state, "param_groups": new_groups})
    return copied


def muon_lr_now(s, prof, muon_lr_mult=1.0, muon_warmup=0):
    base = lr_now(s, prof) * muon_lr_mult
    if muon_warmup > 0:
        prog = s["total_samples"] - s.get("muon_start_samples", 0) + BATCH
        if prog < muon_warmup:
            return base * max(0.0, prog / muon_warmup)
    return base


def update_clip(clip, clipped, report):
    """Clip arm / disarm. Returns a banner when the state flips."""
    if clip["on"]:
        for c in clipped:
            clip["steps"] += 1
            clip["clips"] += int(c)
            if clip["clips"] > CLIP_CALM_MAX:
                clip["steps"] = clip["clips"] = 0
        if clip["steps"] >= CLIP_CALM_STEPS:
            clip["on"] = False
            return f"[CLIP] off: {CLIP_CALM_STEPS} steps with <= {CLIP_CALM_MAX} clips"
    elif report and int(clipped.sum()) >= CLIP_REARM_CLIPS:
        clip.update(on=True, steps=0, clips=0)
        return f"[CLIP] on: {int(clipped.sum())}/{len(clipped)} steps clipped"
    return None


def wsd_level(total_samples, current_level=0, decay_start=DECAY_START):
    if current_level >= DECAY_LEVEL_START:
        return current_level
    if total_samples < L0_END:
        return 0
    if total_samples < L1_END:
        return 1
    if total_samples < decay_start:
        return 2
    return DECAY_LEVEL_START


def total_kl(ev):
    return float(ev["policy_kl"]) + float(ev["value_wdl_kl"]) + 0.5 * float(ev["mch_kl"])


def expected_dropout(total_samples, lr_level):
    if lr_level >= DECAY_LEVEL_START:
        return DROPOUT[2]
    if total_samples >= DROPOUT_L2_STEP:
        return DROPOUT[1]
    return DROPOUT[0]


def phase_params(s, prof):
    """Cadence parameters for Stable (256K) vs swa_shelf (204.8K)."""
    if s["lr_level"] >= DECAY_LEVEL_START:
        return {
            "checkin": DECAY_CHECKIN,
            "val_samples": VAL_SAMPLES_DECAY,
            "val_burn": 2 * VAL_SAMPLES_DECAY,
            "sma_win": VAL_SMA_DECAY,
            "wd_sma_win": WD_SMA_DECAY,
            "wd_cooldown": WD_COOLDOWN_DECAY,
            "wd_relax_cooldown": WD_RELAX_COOLDOWN_DECAY,
        }
    return {
        "checkin": prof["checkin"],
        "val_samples": VAL_SAMPLES_STABLE,
        "val_burn": 2 * VAL_SAMPLES_STABLE,
        "sma_win": VAL_SMA_STABLE,
        "wd_sma_win": VAL_SMA_STABLE,
        "wd_cooldown": WD_COOLDOWN_STABLE,
        "wd_relax_cooldown": WD_RELAX_COOLDOWN_STABLE,
    }


def lr_now(s, prof):
    if s["total_samples"] < prof["warmup"]:
        return LR_MAX * (s["total_samples"] + BATCH) / prof["warmup"]
    return LR_LEVELS[s["lr_level"]]


def train_chunk(model, opt, scaler, c, s, prof, scan,
                muon_opt=None, muon_lr_mult=1.0, muon_warmup=0,
                grad_accum=1):
    """One staged chunk. Returns (loss means [4], grad norms or None)."""
    device = c["x"].device
    n = c["x"].shape[0]
    perm = torch.randperm(n, device=device)
    model.train()
    sums, norms = [], []
    grad_accum = max(1, int(grad_accum))
    n_micro = (n + BATCH - 1) // BATCH
    opt.zero_grad(set_to_none=True)
    if muon_opt is not None:
        muon_opt.zero_grad(set_to_none=True)
    for micro_idx, i in enumerate(range(0, n, BATCH)):
        idx = perm[i:i + BATCH]
        b = {k: v[idx] for k, v in c.items()}
        with autocast("cuda"):
            pol, wdl, z = model(b["x"])
        lp, lv, lm, _ = sample_losses(pol, wdl, z, b)
        lp, lv, lm = lp.mean(), lv.mean(), (lm * b["mch_w"]).mean()
        loss = POLICY_W * lp + VALUE_W * lv + MCH_W * lm
        scaler.scale(loss / grad_accum if grad_accum > 1 else loss).backward()
        floor = (b["mch_h"] * b["mch_w"]).mean()
        sums.append(torch.stack([loss.detach(), lp.detach(), lv.detach(), lm.detach(),
                                 lm.detach() - floor]))
        s["total_samples"] += len(idx)
        s["level_samples"] += len(idx)

        is_step = ((micro_idx + 1) % grad_accum == 0) or (micro_idx + 1 == n_micro)
        if not is_step:
            continue

        lr = lr_now(s, prof)
        for pg in opt.param_groups:
            pg["lr"] = lr
        if muon_opt is not None:
            mlr = muon_lr_now(s, prof, muon_lr_mult=muon_lr_mult, muon_warmup=muon_warmup)
            for pg in muon_opt.param_groups:
                pg["lr"] = mlr
        if scan:
            scaler.unscale_(opt)
            if muon_opt is not None:
                scaler.unscale_(muon_opt)
            max_norm = CLIP_NORM if s["clip"]["on"] else float("inf")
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


class Probe:
    """Forward hooks over one eval pass. Per gate group: the mean, the shares of
    gate values below GATE_LO / above GATE_HI, and the units (a channel; a square
    for the value gates) shut or open on every square of every position. Per
    trunk block: the largest |output|."""

    def __init__(self, model):
        self.handles, self.gates, self.acts, self.units = [], {}, {}, {}
        for blk in getattr(model, "convs", []):
            if hasattr(blk, "c_gate"):
                self.hook(blk.c_gate, self.gate("conv", unit=1))
            else:   # end-split block: the second half of p2 is the gate
                self.hook(blk.p2, self.gate("conv", lambda o: o[:, o.shape[1] // 2:], 1))
        for blk in getattr(model, "blocks", []):
            self.hook(blk.attn.g, self.gate("attn", unit=-1))
        if hasattr(model, "v_out"):
            self.hook(model.v_out, self.gate("wdl", lambda o: o[..., 4], -1))
            self.hook(model.v_out, self.gate("mch", lambda o: o[..., 5], -1))
        trunk = ([(f"c{i}", b) for i, b in enumerate(getattr(model, "convs", []))]
                 + [(f"t{i}", b) for i, b in enumerate(getattr(model, "blocks", []))])
        for name, blk in trunk:
            self.hook(blk, self.act(name))

    def hook(self, mod, fn):
        self.handles.append(mod.register_forward_hook(fn))

    def gate(self, name, pick=None, unit=-1):
        def fn(mod, inp, out):
            g = torch.sigmoid((out if pick is None else pick(out)).double())
            a = torch.stack([g.sum(), (g < GATE_LO).sum(), (g > GATE_HI).sum(),
                             torch.tensor(g.numel(), dtype=torch.float64, device=g.device)])
            self.gates[name] = self.gates[name] + a if name in self.gates else a
            per = g.movedim(unit, 0).flatten(1)
            hi, lo = per.amax(1), per.amin(1)
            key = (name, id(mod))
            if key in self.units:
                hi, lo = (torch.maximum(self.units[key][0], hi),
                          torch.minimum(self.units[key][1], lo))
            self.units[key] = (hi, lo)
        return fn

    def act(self, name):
        def fn(mod, inp, out):
            v = out.detach().abs().amax().float()
            self.acts[name] = torch.maximum(self.acts[name], v) if name in self.acts else v
        return fn

    def read(self):
        for h in self.handles:
            h.remove()
        out = {}
        for k, (tot, lo, hi, n) in ((k, v.tolist()) for k, v in self.gates.items()):
            out.update({f"gate_{k}_mean": tot / n, f"gate_{k}_lo": lo / n,
                        f"gate_{k}_hi": hi / n})
        for k in self.gates:
            ext = [v for (g, _), v in self.units.items() if g == k]
            hi = torch.cat([e[0] for e in ext])
            lo = torch.cat([e[1] for e in ext])
            out.update({f"gate_{k}_shut": int((hi < GATE_LO).sum()),
                        f"gate_{k}_open": int((lo > GATE_HI).sum()),
                        f"gate_{k}_units": hi.numel()})
        if self.acts:
            names = list(self.acts)
            vals = torch.stack([self.acts[k] for k in names]).tolist()
            i = int(np.argmax(vals))
            out.update({"act_trunk_max": vals[i], "act_trunk_blk": names[i]})
        return out


@torch.no_grad()
def evaluate(model, c, use_probe=True):
    """Val losses and metrics over one eval batch (20,480 positions)."""
    model.eval()
    n = c["x"].shape[0]
    acc = {k: [] for k in ("lp", "lv", "lm", "hp", "hv", "t1", "maxp", "m1", "m3",
                           "pq", "tq", "mch", "pol_max", "wdl_max")}
    probe = Probe(model) if use_probe else None
    for i in range(0, n, EVAL_BATCH):
        b = {k: v[i:i + EVAL_BATCH] for k, v in c.items()}
        with autocast("cuda"):
            pol, wdl, z = model(b["x"])
        acc["pol_max"].append(pol.detach().float().abs().amax().view(1))
        acc["wdl_max"].append(wdl.detach().float().abs().amax().view(1))
        lp, lv, lm, logp = sample_losses(pol, wdl, z, b)
        p = logp.exp()
        t = b["ptgt"]
        t1 = t.argmax(-1, keepdim=True)
        top3 = t.masked_fill(~b["legal"], -1.0).topk(3, dim=-1).indices
        wp = wdl.float().softmax(-1)
        wt = b["wdl"]
        acc["lp"].append(lp)
        acc["lv"].append(lv)
        acc["lm"].append(lm * b["mch_w"])
        acc["hp"].append(-(t * t.clamp_min(1e-12).log()).sum(-1))
        acc["hv"].append(-(wt * wt.clamp_min(1e-12).log()).sum(-1))
        acc["t1"].append((p.argmax(-1, keepdim=True) == t1).float().squeeze(-1))
        acc["maxp"].append(p.max(-1).values)
        acc["m1"].append(p.gather(-1, t1).squeeze(-1))
        acc["m3"].append(p.gather(-1, top3).sum(-1))
        acc["pq"].append(wp[:, 0] - wp[:, 2])
        acc["tq"].append(wt[:, 0] - wt[:, 2])
        acc["mch"].append(torch.tanh(z.float().squeeze(-1)))
    a = {k: torch.cat(v).double().cpu().numpy() for k, v in acc.items()}
    probed = probe.read() if probe is not None else {}
    md = c["md"].cpu().numpy()
    mt = c["mch_t"].cpu().numpy()
    mw = c["mch_w"].double().cpu().numpy()
    floor = float((c["mch_h"].double().cpu().numpy() * mw).mean())
    mate = md != 0
    hn = (np.abs(a["tq"]) >= HN_Q) & ~mate
    whn = (np.abs(a["tq"]) >= MCH_Q_FULL) & ~mate
    quiet = (np.abs(a["tq"]) < QUIET_Q) & ~mate
    pce, vce, mce = a["lp"].mean(), a["lv"].mean(), a["lm"].mean()

    def mean_or_nan(x):
        return float(x.mean()) if len(x) else float("nan")

    return {
        "val_loss": POLICY_W * pce + VALUE_W * vce + MCH_W * mce,
        "value_ce": vce, "policy_ce": pce, "mch_ce": mce, "mch_kl": mce - floor,
        "mch_w_mate": float(mw[mate].sum() / mw.sum()),
        "mch_w_hn": float(mw[whn].sum() / mw.sum()),
        "mch_w_rest": float(mw[~mate & ~whn].sum() / mw.sum()),
        "value_wdl_kl": vce - a["hv"].mean(),
        "value_q_mse": float(((a["pq"] - a["tq"]) ** 2).mean()),
        "value_q_corr": float(np.corrcoef(a["pq"], a["tq"])[0, 1]),
        "policy_kl": pce - a["hp"].mean(),
        "top1_exact": a["t1"].mean(), "avg_max_prob": a["maxp"].mean(),
        "top1_mass": a["m1"].mean(), "top3_mass": a["m3"].mean(),
        "mch_mate_mae": mean_or_nan(np.abs(a["mch"][mate] - mt[mate])),
        "mch_mate_sign": mean_or_nan(np.sign(a["mch"][mate]) == np.sign(md[mate])),
        "mch_hn_fp": mean_or_nan(np.abs(a["mch"][hn]) > HN_MCH),
        "mch_quiet_abs": mean_or_nan(np.abs(a["mch"][quiet])),
        "act_pol_max": float(a["pol_max"].max()), "act_wdl_max": float(a["wdl_max"].max()),
        **probed,
    }


def append_csv(path, cols, row):
    new = not os.path.exists(path)
    if not new:
        with open(path, newline="") as f:
            old = list(csv.DictReader(f))
            header = list(old[0].keys()) if old else cols
        if header != cols:   # columns added since the file was started
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                w.writerows(old)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                    for k, v in row.items()})


def save_ckpt(path, model, opt, scaler, s, name, swa_models=None, muon_opt=None):
    tmp = path + ".tmp"
    payload = {"model": model.state_dict(), "optimizer": opt.state_dict(),
               "scaler": scaler.state_dict(), "state": s, "arch": name}
    if muon_opt is not None:
        payload["muon_optimizer"] = muon_opt.state_dict()
    if swa_models is not None:
        payload["swa_models"] = {k: m.state_dict() for k, m in swa_models.items()}
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_state_json(d, s):
    tmp = os.path.join(d, "run_state.json.tmp")
    with open(tmp, "w") as f:
        json.dump(s, f, indent=1)
    os.replace(tmp, os.path.join(d, "run_state.json"))


def finite_mean(x):
    """Mean over finite values; fp16 overflow steps report inf grad norms."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def update_wd(s, opt, act_max, grad_norm, sma_win=VAL_SMA_STABLE,
              wd_cooldown=WD_COOLDOWN_STABLE,
              wd_relax_cooldown=WD_RELAX_COOLDOWN_STABLE,
              muon_opt=None):
    """Downward-seeking WD controller with upper activation guardrail.
    - act_sma > WD_ACT_HI (90): gentle +8% nudge, wait ~6M samples.
    - act_sma < WD_ACT_LO (25) or gn_sma > WD_GN_HI (3.8): -10% step, wait ~6M.
    - act_sma < WD_ACT_RELAX (65) and wd > WD_MIN: gentle -5% gravity toward
      WD_MIN, wait ~10M samples so WD never ratchets high and chokes training."""
    act_w = s.setdefault("act_window", [])
    gn_w = s.setdefault("gn_window", [])
    if act_max is not None and math.isfinite(act_max):
        act_w.append(float(act_max))
        if len(act_w) > sma_win:
            del act_w[:-sma_win]
    if grad_norm is not None and math.isfinite(grad_norm):
        gn_w.append(float(grad_norm))
        if len(gn_w) > sma_win:
            del gn_w[:-sma_win]

    if s.get("wd_cooldown", 0) > 0:
        s["wd_cooldown"] -= 1
        return None
    if len(act_w) < sma_win or len(gn_w) < sma_win:
        return None

    act_sma = sum(act_w) / len(act_w)
    gn_sma = sum(gn_w) / len(gn_w)
    old_wd = float(s.get("wd", WEIGHT_DECAY))
    if act_sma > WD_ACT_HI:
        new_wd = min(WD_MAX, old_wd * WD_UP)
        cd = wd_cooldown
        why = f"act_sma {act_sma:.1f} > {WD_ACT_HI:.0f}"
    elif act_sma < WD_ACT_LO or gn_sma > WD_GN_HI:
        new_wd = max(WD_MIN, old_wd * WD_DOWN)
        cd = wd_cooldown
        why = f"act_sma {act_sma:.1f}, gn_sma {gn_sma:.2f}"
    elif act_sma < WD_ACT_RELAX and old_wd > WD_MIN + 1e-7:
        new_wd = max(WD_MIN, old_wd * WD_RELAX)
        cd = wd_relax_cooldown
        why = f"relax (act_sma {act_sma:.1f} < {WD_ACT_RELAX:.0f})"
    else:
        return None

    if abs(new_wd - old_wd) < 1e-7:
        return None
    s["wd"] = new_wd
    s["wd_cooldown"] = cd
    opt.param_groups[0]["weight_decay"] = new_wd
    if muon_opt is not None:
        muon_opt.param_groups[0]["weight_decay"] = new_wd
    return f"[WD] {old_wd:.4f} -> {new_wd:.4f} ({why}, cd={cd})"


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def count_shards(d):
    return len(glob.glob(os.path.join(d, "*" + SHARD_SUFFIX)))


def make_lineage(sp_dir, lineage):
    """Lineage folder tree and config.yaml. Returns the paths the trainer uses."""
    root = os.path.join(sp_dir, lineage)
    p = {"root": root}
    for k, sub in (("pretrain", "pretrain"), ("models", "models"), ("csv", "csv"),
                   ("buffers", "buffers"), ("replay", "buffers/replay"),
                   ("last_chance", "buffers/last_chance"),
                   ("historic_val", "buffers/historic_val"),
                   ("primary", "buffers/primary"), ("run0", "runs/run0")):
        p[k] = os.path.join(root, *sub.split("/"))
        os.makedirs(p[k], exist_ok=True)
    for fname in ("config.yaml", "validation_config.yaml"):
        dst_cfg = os.path.join(root, fname)
        src_cfg = os.path.join(sp_dir, CONFIG_TEMPLATE, fname)
        if not os.path.exists(dst_cfg) and os.path.exists(src_cfg):
            shutil.copy(src_cfg, dst_cfg)
            print(f"[lineage] {fname} copied from {CONFIG_TEMPLATE}", flush=True)
    return p


def save_lineage_models(paths, swa_model, opt, name, trainer_model=None, muon_opt=None):
    sd = {"model": swa_model.state_dict(), "arch": name}
    for m in LINEAGE_MODELS:
        torch.save(sd, os.path.join(paths["models"], f"{m}.pt"))
    torch.save(swa_model.state_dict(), os.path.join(paths["models"], "swa_state.pt"))
    if trainer_model is not None:
        torch.save({"model": trainer_model.state_dict(), "arch": name},
                   os.path.join(paths["models"], "trainer.pt"))
    torch.save(opt.state_dict(), os.path.join(paths["models"], "player_opt.pt"))
    if muon_opt is not None:
        torch.save(muon_opt.state_dict(), os.path.join(paths["models"], "muon_opt.pt"))


def seed_selfplay_buffers(paths, val_pool, train_pool, val_budget):
    """historic_val (HISTORIC_VAL_SEED_SHARDS val), live (30 val = 75%),
    primary (remaining val + no-swap- train to 280), replay (288), last_chance (288)."""
    from xerces.training.replay_buffer import (
        HISTORIC_VAL_SEED_SHARDS, LAST_CHANCE_SEED_SHARDS, LIVE_BUFFER_SIZE,
        NO_SWAP_SHARD_PREFIX, PRIMARY_SEED_SHARDS, REPLAY_SEED_SHARDS,
    )
    used = {"val": 0}

    def draw(k):
        """(block, from_val)"""
        if used["val"] + k <= val_budget:
            used["val"] += k
            return val_pool.take(k), True
        return train_pool.take(k), False

    status = []
    need_hv = max(0, HISTORIC_VAL_SEED_SHARDS - count_shards(paths["historic_val"]))
    for _ in range(need_hv):
        blk, _ = draw(SHARD_SIZE)
        write_shard(block_to_shard(blk), new_shard_path(paths["historic_val"]))
    status.append(f"historic_val +{need_hv} (target {HISTORIC_VAL_SEED_SHARDS})")
    live = os.path.join(paths["buffers"], "live_buffer.pkl")
    if os.path.exists(live):
        status.append("live skipped (present)")
    else:
        n = LIVE_BUFFER_SIZE // SHARD_SIZE * SHARD_SIZE
        parts = [draw(SHARD_SIZE)[0] for _ in range(n // SHARD_SIZE)]
        blk = {k: np.concatenate([p[k] for p in parts]) for k in Pool.KEYS}
        with open(live + ".tmp", "wb") as f:
            pickle.dump(block_to_shard(blk), f, protocol=5)
        os.replace(live + ".tmp", live)
        status.append(f"live {n:,}")
    for sub, target in (("primary", PRIMARY_SEED_SHARDS),
                        ("replay", REPLAY_SEED_SHARDS),
                        ("last_chance", LAST_CHANCE_SEED_SHARDS)):
        need = max(0, target - count_shards(paths[sub]))
        n_no_swap = 0
        for _ in range(need):
            blk, from_val = draw(SHARD_SIZE)
            path = new_shard_path(paths[sub])
            if sub == "primary" and not from_val:
                path = os.path.join(paths[sub],
                                    NO_SWAP_SHARD_PREFIX + os.path.basename(path))
                n_no_swap += 1
            write_shard(block_to_shard(blk), path)
        status.append(f"{sub} +{need} (target {target}, no-swap {n_no_swap})")
    for line in status + [f"from val pool {used['val']:,}"]:
        print(f"[SEED] {line}", flush=True)


def main():
    faulthandler.enable()   # native crashes print every thread's stack
    from dotenv import load_dotenv
    load_dotenv()
    from xerces import SP_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--lineage", required=True,
                    help="lineage folder under SP_DIR")
    ap.add_argument("--test", action="store_true", help="quick smoke-test profile on test model")
    ap.add_argument("--model", default=None)
    ap.add_argument("--shard-dir", default=DEFAULT_SHARD_DIR)
    ap.add_argument("--stable-lr", type=float, default=LR_LEVELS[2],
                    help="L2 Stable LR (default: 2.0e-4)")
    ap.add_argument("--total-samples", type=int, default=None)
    ap.add_argument("--decay-start", type=int, default=DECAY_START,
                    help="sample count to trigger L2 -> L3 decay (default: 400M)")
    ap.add_argument("--decay-min", type=int, default=DECAY_MIN_SAMPLES,
                    help="min samples per decay step before patience can drop/stop (default: 30M)")
    ap.add_argument("--no-muon", dest="muon", action="store_false", default=USE_MUON,
                    help="disable Muon and fall back to AdamW")
    ap.add_argument("--muon-lr-mult", type=float, default=MUON_LR_MULT,
                    help="multiplier on schedule LR for Muon (default: 1.0, RMS-matched to AdamW)")
    ap.add_argument("--muon-warmup", type=int, default=MUON_WARMUP,
                    help="linear LR warmup samples for Muon on transition/start (default: 2.05M)")
    ap.add_argument("--muon-ns-steps", type=int, default=MUON_NS_STEPS,
                    help="Newton-Schulz iterations per Muon step (default: 5)")
    ap.add_argument("--grad-accum", type=int, default=GRAD_ACCUM,
                    help="micro-batches of 256 per optimizer step (4 -> eff batch 1024)")
    ap.add_argument("--no-seed", dest="seed", action="store_false", default=True,
                    help="skip seeding selfplay buffers at end")
    args = ap.parse_args()

    if args.lineage in PROTECTED_LINEAGES:
        ap.error(f"refusing to write into protected lineage {args.lineage!r}")
    LR_LEVELS[2] = args.stable_lr

    prof = dict(PROFILES["test" if args.test else "full"])
    if not SP_DIR:
        ap.error("SP_DIR is not set")
    paths = make_lineage(SP_DIR, args.lineage)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    all_files = sorted(glob.glob(os.path.join(args.shard_dir, "*" + SHARD_SUFFIX)))
    if not all_files:
        ap.error(f"no {SHARD_SUFFIX} shards in {args.shard_dir}")
    ckpt_latest = os.path.join(paths["pretrain"], "ckpt_latest.pt")
    ckpt_prev = os.path.join(paths["pretrain"], "ckpt_prev.pt")
    resume = os.path.exists(ckpt_latest)

    if resume:
        ck = torch.load(ckpt_latest, map_location="cpu", weights_only=False)
        s = ck["state"]
        name = ck["arch"]
        missing = [f for f in s["val_files"] if not os.path.exists(f)]
        if missing:
            raise RuntimeError(f"{len(missing)} saved val shards missing, e.g. {missing[0]}")
    else:
        name = args.model or (TEST_MODEL if args.test else DEFAULT_MODEL)
        n_val = max(1, round(VAL_FRACTION * len(all_files)))
        val_files = sorted(random.Random(SPLIT_SEED).sample(all_files, n_val))
        s = {"model": name, "profile": "test" if args.test else "full",
             "split_seed": SPLIT_SEED, "val_files": val_files,
             "target_samples": prof["max_samples"], "total_samples": 0, "checkins": 0,
             "chunks_done": 0, "lr_level": 0, "level_samples": 0, "patience": 0,
             "val_ema": None, "best_val_ema": None, "val_window": [],
             "wd": WEIGHT_DECAY, "wd_cooldown": 0, "act_window": [], "gn_window": [],
             "dropout": DROPOUT[0], "clip": {"on": True, "steps": 0, "clips": 0},
             "mch_k": MCH_K, "mch_p": MCH_P, "mch_mate_w": MCH_MATE_W,
             "wall_s": 0.0, "last_snapshot_m": 0}
    val_set = set(s["val_files"])
    train_files = [f for f in all_files if f not in val_set]
    if args.total_samples:
        s["target_samples"] = args.total_samples
    prev_lvl_init = s.get("lr_level", 0)
    s["lr_level"] = wsd_level(s["total_samples"], prev_lvl_init, decay_start=args.decay_start)
    if s["lr_level"] != prev_lvl_init and s["lr_level"] >= DECAY_LEVEL_START:
        s["level_samples"] = 0
        s["patience"] = 0
        s["dropout"] = DROPOUT[1]
        s["best_val_ema"] = None
        s["val_window"] = []
        s["swa_window"] = []
        s["act_window"] = []
        s["gn_window"] = []
        s["wd_cooldown"] = 0
        print(f"[WSD DECAY] L{prev_lvl_init} ({LR_LEVELS[prev_lvl_init]:.1e}) -> "
              f"L{s['lr_level']} ({LR_LEVELS[s['lr_level']]:.1e}) on resume at {s['total_samples']:,} "
              f"(switching to {DECAY_CHECKIN:,} check-ins, val {VAL_SAMPLES_DECAY:,}, "
              f"wd_cooldown {WD_COOLDOWN_DECAY}, dropout {s['dropout']:.2f})", flush=True)
    s.setdefault("swa_window", [])
    s.setdefault("swa_ema", None)
    s.setdefault("best_trainer_ema", None)
    s.setdefault("best_swa_ema", None)

    model = PT_BUILDERS[name](VARIANTS[name], log_params=True).to(device)
    model.mch_logit = True
    muon_opt = None
    if args.muon:
        opt, muon_opt = make_muon_opts(model, LR_MAX, muon_lr_mult=args.muon_lr_mult,
                                       ns_steps=args.muon_ns_steps)
    else:
        opt = make_opt(model, LR_MAX)
    scaler = GradScaler("cuda", init_scale=2 ** 15)
    swa_sds = {}
    if resume:
        model.load_state_dict(ck["model"])
        if muon_opt is not None:
            if "muon_optimizer" in ck:
                opt.load_state_dict(ck["optimizer"])
                muon_opt.load_state_dict(ck["muon_optimizer"])
                for pg in muon_opt.param_groups:
                    pg["ns_steps"] = args.muon_ns_steps
                s.setdefault("muon_start_samples", 0)
            else:
                copied = extract_adam_subset(model, ck["optimizer"], opt)
                s["muon_start_samples"] = s["total_samples"]
                print(f"[muon] transitioning from AdamW at {s['total_samples']:,}: "
                      f"preserved {copied} AdamW states, {len(muon_opt.param_groups[0]['params'])} "
                      f"trunk matrices -> Muon (warmup {compact_count(args.muon_warmup)}, "
                      f"lr_mult {args.muon_lr_mult:.2f})", flush=True)
        else:
            opt_sd = ck["optimizer"]
            if (len(opt_sd["param_groups"]) == 2
                    and len(opt_sd["param_groups"][1]["params"]) + 1 == len(opt.param_groups[1]["params"])
                    and hasattr(model, "policy_scale")):
                no_decay_names = [n for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
                idx = no_decay_names.index("policy_scale")
                next_id = max(max(g["params"]) for g in opt_sd["param_groups"] if g["params"]) + 1
                p_ids = list(opt_sd["param_groups"][1]["params"])
                p_ids.insert(idx, next_id)
                opt_sd["param_groups"][1]["params"] = p_ids
            opt.load_state_dict(opt_sd)
        s.setdefault("wd", WEIGHT_DECAY)
        s.setdefault("wd_cooldown", 0)
        s.setdefault("chunks_done", s["total_samples"] // CHUNK)
        s.setdefault("last_snapshot_m", 0)
        opt.param_groups[0]["weight_decay"] = float(s["wd"])
        if muon_opt is not None:
            muon_opt.param_groups[0]["weight_decay"] = float(s["wd"])
        sc_sd = dict(ck["scaler"])
        if sc_sd.get("scale", 0) > MAX_AMP_SCALE:
            sc_sd["scale"] = MAX_AMP_SCALE
            sc_sd["_growth_tracker"] = 0
        scaler.load_state_dict(sc_sd)
        swa_sds = ck.get("swa_models") or {}
        del ck
        if "val_window" not in s:
            s["val_window"] = [s["val_ema"]] if s["val_ema"] is not None else []
        ph0 = phase_params(s, prof)
        ema, best = (v if v is not None else float("nan")
                     for v in (s["val_ema"], s["best_val_ema"]))
        print(f"[resume] samples {s['total_samples']:,}  level L{s['lr_level']}  "
              f"wd {s['wd']:.4f}  val_shards {len(s['val_files'])}")
        print(f"[resume] val_sma({len(s['val_window'])}/{ph0['sma_win']}) {ema:.4f}  "
              f"best {best:.4f}  patience {s.get('patience', 0)}  "
              f"swa_arms restored {len(swa_sds)}/{len(SWA_ARMS)}",
              flush=True)
    s["dropout"] = expected_dropout(s["total_samples"], s["lr_level"])
    set_dropout(model, s["dropout"])

    model_params = list(model.parameters())
    swa_models = {}
    swa_params = {}
    for arm_name, _, _, _ in SWA_ARMS:
        sm = copy.deepcopy(model)
        if arm_name in swa_sds:
            sm.load_state_dict(swa_sds[arm_name])
        sm.eval()
        for p in sm.parameters():
            p.requires_grad_(False)
        swa_models[arm_name] = sm
        swa_params[arm_name] = list(sm.parameters())
    del swa_sds

    print(f"[wsd] model    {name}  profile {s['profile']}")
    print(f"[wsd] lineage  {paths['root']}")
    print(f"[wsd] shards   train {len(train_files):,}  val {len(s['val_files']):,}")
    print(f"[wsd] schedule warmup {compact_count(prof['warmup'])}  "
          f"L0 {LR_LEVELS[0]:.1e} -> {compact_count(L0_END)}  "
          f"L1 {LR_LEVELS[1]:.1e} -> {compact_count(L1_END)}  "
          f"L2 {LR_LEVELS[2]:.1e} -> {compact_count(s['target_samples'])} (continuous)")
    print(f"[wsd] checkin  every {compact_count(prof['checkin'])} "
          f"({prof['checkin'] // CHUNK} chunks)  val {VAL_SAMPLES_STABLE:,} samples")
    print("[wsd] swa arms " + ", ".join(
        f"{n}(every {compact_count(ec * CHUNK)}, span {sp}, win {compact_count(ec * sp * CHUNK)}"
        f"{', probe' if pr else ''})"
        for n, ec, sp, pr in SWA_ARMS
    ), flush=True)

    train_pool, val_pool = Pool(TRAIN_POOL, "train"), Pool(VAL_POOL, "val")
    train_stream, val_stream = ShardStream(train_files), ShardStream(s["val_files"])
    threads = ([threading.Thread(target=gatherer, args=(train_stream, train_pool), daemon=True)
                for _ in range(N_TRAIN_GATHERERS)]
               + [threading.Thread(target=gatherer, args=(val_stream, val_pool), daemon=True)
                  for _ in range(N_VAL_GATHERERS)])
    ready = queue.Queue(maxsize=READY_CHUNKS)
    stage_stop = threading.Event()
    stage_t = threading.Thread(target=stager, args=(train_pool, ready, stage_stop), daemon=True)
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
    print(f"[wsd] decay_start {compact_count(args.decay_start)}  "
          f"swa_shelf L3={LR_LEVELS[3]:.1e}  min {compact_count(args.decay_min)}  "
          f"best_stop {compact_count(DECAY_BEST_STOP_SAMPLES)}  "
          f"patience {DECAY_PATIENCE} @ {compact_count(DECAY_CHECKIN)} on swa_long SMA({VAL_SMA_DECAY}) total_KL",
          flush=True)
    print("[pool] filling", flush=True)

    while s["total_samples"] < s["target_samples"] and not s.get("early_stopped"):
        ph = phase_params(s, prof)
        t0 = time.time()
        c = ready.get()
        wait = time.time() - t0
        win["wait"] += wait
        report = (s["total_samples"] + CHUNK) % ph["checkin"] == 0
        scan = s["clip"]["on"] or report
        g = to_gpu(c, device)
        t1 = time.time()
        prev_lvl = s["lr_level"]
        means, gn = train_chunk(model, opt, scaler, g, s, prof, scan,
                                muon_opt=muon_opt, muon_lr_mult=args.muon_lr_mult,
                                muon_warmup=args.muon_warmup,
                                grad_accum=args.grad_accum)
        s["chunks_done"] += 1
        new_lvl = wsd_level(s["total_samples"], s["lr_level"], decay_start=args.decay_start)

        with torch.no_grad():
            for arm_name, every_chunks, span, _ in SWA_ARMS:
                if s["chunks_done"] % every_chunks == 0:
                    alpha = 2.0 / (span + 1.0)
                    torch._foreach_lerp_(swa_params[arm_name], model_params, alpha)

        win["loss"].append(means)
        if gn is not None:
            win["gn"].extend(gn.tolist())
            banner = update_clip(s["clip"], (gn > CLIP_NORM) | ~np.isfinite(gn), report)
            if banner:
                print(banner, flush=True)
        print(f"[chunk] loss {means[0]:.3f}  p {means[1]:.3f}  v {means[2]:.3f}  "
              f"m {means[3]:.4f}  samples {s['total_samples']:>11,}  "
              f"{time.time() - t1:5.2f}s  wait {wait:4.2f}s", flush=True)

        if new_lvl != prev_lvl:
            path = os.path.join(paths["pretrain"], f"ckpt_lr{prev_lvl}_end.pt")
            save_ckpt(path, model, opt, scaler, s, name, swa_models=swa_models, muon_opt=muon_opt)
            s["lr_level"] = new_lvl
            s["level_samples"] = 0
            s["patience"] = 0
            if new_lvl >= DECAY_LEVEL_START:
                s["dropout"] = expected_dropout(s["total_samples"], new_lvl)
                set_dropout(model, s["dropout"])
                s["best_val_ema"] = None
                s["best_pat_kl"] = None
                s["best_swa_kl"] = None
                s["best_trainer_kl"] = None
                s["val_window"] = []
                s["swa_window"] = []
                s["tr_kl_window"] = []
                s["swa_kl_window"] = []
                s["act_window"] = []
                s["gn_window"] = []
                s["wd_cooldown"] = 0
                print(f"[WSD SHELF] L{prev_lvl} ({LR_LEVELS[prev_lvl]:.1e}) -> "
                      f"L{new_lvl} ({LR_LEVELS[new_lvl]:.1e}) at {s['total_samples']:,} "
                      f"(switching to {DECAY_CHECKIN:,} check-ins, val {VAL_SAMPLES_DECAY:,}, "
                      f"wd_cooldown {WD_COOLDOWN_DECAY}, dropout {s['dropout']:.3f}, "
                      f"patience {DECAY_PATIENCE} on swa_long SMA({VAL_SMA_DECAY}) total_KL)", flush=True)
            else:
                print(f"[LR STEP] L{prev_lvl} ({LR_LEVELS[prev_lvl]:.1e}) -> "
                      f"L{new_lvl} ({LR_LEVELS[new_lvl]:.1e}) at {s['total_samples']:,}",
                      flush=True)
            ph = phase_params(s, prof)
        else:
            want_dr = expected_dropout(s["total_samples"], s["lr_level"])
            if abs(want_dr - float(s["dropout"])) > 1e-9:
                old_dr = float(s["dropout"])
                s["dropout"] = want_dr
                set_dropout(model, want_dr)
                print(f"[DROPOUT] {old_dr:.3f} -> {want_dr:.3f} at {s['total_samples']:,}", flush=True)

        if s["total_samples"] % ph["checkin"] and s["total_samples"] < s["target_samples"]:
            continue

        vc = val_pool.take(ph["val_samples"])
        if ph["val_burn"]:
            val_pool.take(ph["val_burn"])
        val_gpu = to_gpu(prep_chunk(vc), device)
        ev = evaluate(model, val_gpu, use_probe=True)
        ev_arms = {}
        for arm_name, _, _, run_probe in SWA_ARMS:
            ev_arms[arm_name] = evaluate(swa_models[arm_name], val_gpu, use_probe=run_probe)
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
            print(f"[NAN] {', '.join(bad)} non-finite at {s['total_samples']:,}; "
                  f"nothing saved, stopping", flush=True)
            stage_stop.set()
            STOP.set()
            return

        sma_win = ph["sma_win"]
        tr_kl = total_kl(ev)
        sw_kl = total_kl(ev_long)
        for wkey, wval in (
            ("val_window", float(vl)),
            ("swa_window", float(ev_long["val_loss"])),
            ("tr_kl_window", tr_kl),
            ("swa_kl_window", sw_kl),
        ):
            arr = s.setdefault(wkey, [])
            arr.append(wval)
            if len(arr) > sma_win:
                del arr[:-sma_win]
        s["val_ema"] = float(sum(s["val_window"]) / len(s["val_window"]))
        s["swa_ema"] = float(sum(s["swa_window"]) / len(s["swa_window"]))
        tr_kl_sma = float(sum(s["tr_kl_window"]) / len(s["tr_kl_window"]))
        sw_kl_sma = float(sum(s["swa_kl_window"]) / len(s["swa_kl_window"]))

        in_decay = s["lr_level"] >= DECAY_LEVEL_START
        decay_drop = False
        stop_reason = None
        mark = " "
        if in_decay:
            if s.get("best_pat_kl") is None or sw_kl_sma < s["best_pat_kl"]:
                s["best_pat_kl"] = sw_kl_sma
                s["best_val_ema"] = s["swa_ema"]
                s["patience"] = 0
                mark = "+"
            else:
                s["patience"] = s.get("patience", 0) + 1
                mark = "-"

            if s.get("best_trainer_kl") is None or tr_kl_sma < s["best_trainer_kl"]:
                s["best_trainer_kl"] = tr_kl_sma
                s["best_trainer_ema"] = s["val_ema"]
                s["best_trainer_samples"] = s["total_samples"]
                save_ckpt(ckpt_trainer_best, model, opt, scaler, s, name, muon_opt=muon_opt)
            if s.get("best_swa_kl") is None or sw_kl_sma < s["best_swa_kl"]:
                s["best_swa_kl"] = sw_kl_sma
                s["best_swa_ema"] = s["swa_ema"]
                s["best_swa_samples"] = s["total_samples"]
                save_ckpt(ckpt_swa_best, swa_models["swa_long"], opt, scaler, s, name)

            hit_patience = s["level_samples"] >= args.decay_min and s["patience"] >= DECAY_PATIENCE
            hit_best_after = (s["level_samples"] >= DECAY_BEST_STOP_SAMPLES and mark == "+")
            if hit_patience or hit_best_after:
                stop_reason = "patience" if hit_patience else f"new best >= {DECAY_BEST_STOP_SAMPLES / 1e6:.0f}M"
                if s["lr_level"] < len(LR_LEVELS) - 1:
                    decay_drop = True
                else:
                    s["early_stopped"] = True
                    print(f"[SHELF STOP ({stop_reason})] L{s['lr_level']} at {s['total_samples']:,} "
                          f"(level {s['level_samples'] / 1e6:.1f}M, swa_KL sma{sma_win}={sw_kl_sma:.4f})",
                          flush=True)
        elif s["total_samples"] > prof["warmup"]:
            if s["best_val_ema"] is None or s["val_ema"] < s["best_val_ema"]:
                s["best_val_ema"] = s["val_ema"]
                s["patience"] = 0
                mark = "+"
            else:
                mark = "-"

        now = time.time()
        el = now - win["t"]
        s["wall_s"] = now - begin
        samp_s = (s["total_samples"] - win["samples"]) / max(el, 1e-9)
        lm = np.mean(win["loss"], axis=0)
        reads = train_stream.reads + val_stream.reads
        cur_lr = lr_now(s, prof)
        gn_mean = finite_mean(win["gn"])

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
                 "wd": s.get("wd", WEIGHT_DECAY),
                 "swa_val_loss": ev_long["val_loss"],
                 "swa_policy_ce": ev_long["policy_ce"],
                 "swa_value_ce": ev_long["value_ce"],
                 "swa_mch_ce": ev_long["mch_ce"],
                 "swa_top1_exact": ev_long["top1_exact"],
                 "swa_value_q_corr": ev_long["value_q_corr"],
                 "swa_mch_mate_mae": ev_long["mch_mate_mae"]}
        best_arm = min(SWA_ARMS, key=lambda a: ev_arms[a[0]]["val_loss"])[0]
        best_swa_fname = "ckpt_swa_long_best.pt" if in_decay else ""

        row_s = {"samples": s["total_samples"], "wall_s": s["wall_s"], "lr": cur_lr,
                 "lr_level": s["lr_level"], "wd": s.get("wd", WEIGHT_DECAY),
                 "grad_norm_mean": gn_mean, "train_loss": lm[0],
                 "best_swa_arm": best_arm, "best_swa_ckpt": best_swa_fname}
        for prefix, ev_d, probed in [("trainer", ev, True)] + [
                (n, ev_arms[n], pr) for n, _, _, pr in SWA_ARMS]:
            for k in SWA_METRIC_KEYS:
                row_s[f"{prefix}_{k}"] = ev_d[k]
            if probed:
                for k in PROBE_KEYS:
                    if k in ev_d:
                        row_s[f"{prefix}_{k}"] = ev_d[k]

        append_csv(eval_csv, EVAL_COLS, row_e)
        append_csv(pre_csv, PRETRAIN_COLS, row_p)
        append_csv(swa_csv, SWA_SWEEP_COLS, row_s)

        if in_decay:
            best_kl = s.get("best_pat_kl") if s.get("best_pat_kl") is not None else float("nan")
            pat_str = (f"   patience {s.get('patience', 0)}/{DECAY_PATIENCE} "
                       f"({s['level_samples'] / 1e6:.1f}/{args.decay_min / 1e6:.0f}-{DECAY_BEST_STOP_SAMPLES / 1e6:.0f}M)")
            head = (f"== checkin {s['checkins']} == {s['total_samples']:,} == wall "
                    f"{fmt_time(s['wall_s'])} == L{s['lr_level']} ({cur_lr:.1e}) [SHELF] ")
            print()
            print(head + "=" * max(2, 89 - len(head)))
            print(f"  swa_KL {sw_kl:.4f}{mark}  sma{sma_win} {sw_kl_sma:.4f}   "
                  f"best {best_kl:.4f}{pat_str}   wd {s.get('wd', WEIGHT_DECAY):.4f}   "
                  f"grad {gn_mean:.2f}   amp {scaler.get_scale():.0f}")
        else:
            best = s["best_val_ema"] if s["best_val_ema"] is not None else float("nan")
            head = (f"== checkin {s['checkins']} == {s['total_samples']:,} == wall "
                    f"{fmt_time(s['wall_s'])} == L{s['lr_level']} ({cur_lr:.1e}) ")
            print()
            print(head + "=" * max(2, 89 - len(head)))
            print(f"  val {vl:.4f}{mark}  sma{sma_win} {s['val_ema']:.4f}   "
                  f"best {best:.4f}   wd {s.get('wd', WEIGHT_DECAY):.4f}   "
                  f"grad {gn_mean:.2f}   amp {scaler.get_scale():.0f}")
        print()
        print(f"  {'model':<11}{'val':>8}{'diff':>8}{'pol':>8}{'val_ce':>8}{'mch':>8}"
              f"{'exact':>7}{'q_cor':>7}{'m_mae':>7}{'act':>6}")
        print(f"  {'trainer':<11}{vl:>8.4f}{'':>8}{ev['policy_ce']:>8.4f}"
              f"{ev['value_ce']:>8.4f}{ev['mch_ce']:>8.4f}"
              f"{ev['top1_exact']:>7.3f}{ev['value_q_corr']:>7.3f}"
              f"{ev['mch_mate_mae']:>7.3f}{ev.get('act_trunk_max', float('nan')):>6.1f}")
        for arm_name, _, _, run_probe in SWA_ARMS:
            ea = ev_arms[arm_name]
            act_str = f"{ea['act_trunk_max']:>6.1f}" if run_probe and "act_trunk_max" in ea else f"{'-':>6}"
            print(f"  {arm_name:<11}{ea['val_loss']:>8.4f}{ea['val_loss'] - vl:>+8.4f}"
                  f"{ea['policy_ce']:>8.4f}{ea['value_ce']:>8.4f}{ea['mch_ce']:>8.4f}"
                  f"{ea['top1_exact']:>7.3f}{ea['value_q_corr']:>7.3f}"
                  f"{ea['mch_mate_mae']:>7.3f}{act_str}")
        print(f"  {'train':<11}{lm[0]:>8.4f}{'':>8}{lm[1]:>8.4f}{lm[2]:>8.4f}{lm[3]:>8.4f}")
        groups = [g for g in GATE_GROUPS if f"gate_{g}_mean" in ev]
        if groups:
            print()
            print(f"  {'gate':<6}  {'tr_mean':>7}{'tr_shut':>8}{'tr_open':>8}  |  "
                  f"{'swa_mean':>8}{'swa_shut':>9}{'swa_open':>9}  {'units':>7}")
            for g in groups:
                print(f"  {g:<6}  {ev[f'gate_{g}_mean']:>7.3f}{ev[f'gate_{g}_shut']:>8,}"
                      f"{ev[f'gate_{g}_open']:>8,}  |  "
                      f"{ev_long.get(f'gate_{g}_mean', float('nan')):>8.3f}"
                      f"{ev_long.get(f'gate_{g}_shut', 0):>9,}"
                      f"{ev_long.get(f'gate_{g}_open', 0):>9,}"
                      f"{ev[f'gate_{g}_units']:>7,}")
        print()
        pol_rng_str = ""
        if hasattr(model, "policy_scale"):
            hd = model.promo_from.in_features
            pol_rng_str = f"  pol_rng +-{model.policy_scale.item() * (hd ** 0.5):.2f}"
        muon_str = ""
        if muon_opt is not None:
            mlr = muon_lr_now(s, prof, muon_lr_mult=args.muon_lr_mult, muon_warmup=args.muon_warmup)
            muon_str = f"  muon_lr {mlr:.1e}"
        print(f"  clip {'on' if s['clip']['on'] else 'off'}  dropout {s['dropout']:.3f}{pol_rng_str}{muon_str}  |  "
              f"{samp_s:,.0f}/s  wait {win['wait']:.2f}s  ready {ready.qsize()}",
              flush=True)

        wd_banner = update_wd(s, opt, ev.get("act_trunk_max"), gn_mean,
                              sma_win=ph["wd_sma_win"], wd_cooldown=ph["wd_cooldown"],
                              wd_relax_cooldown=ph["wd_relax_cooldown"],
                              muon_opt=muon_opt)
        if wd_banner:
            print(wd_banner, flush=True)

        snap_m = s["total_samples"] // SNAPSHOT_EVERY * (SNAPSHOT_EVERY // 1_000_000)
        if snap_m > s.get("last_snapshot_m", 0) and s["lr_level"] == 2:
            snap_path = os.path.join(paths["pretrain"], f"ckpt_stable_{snap_m}M.pt")
            s["last_snapshot_m"] = snap_m
            save_ckpt(snap_path, model, opt, scaler, s, name, swa_models=swa_models, muon_opt=muon_opt)
            print(f"[SNAPSHOT] {snap_path}", flush=True)

        if decay_drop:
            prev_lvl = s["lr_level"]
            path = os.path.join(paths["pretrain"], f"ckpt_lr{prev_lvl}_end.pt")
            save_ckpt(path, model, opt, scaler, s, name, swa_models=swa_models, muon_opt=muon_opt)
            s["lr_level"] = prev_lvl + 1
            s["level_samples"] = 0
            s["patience"] = 0
            s["best_val_ema"] = None
            s["val_window"] = []
            s["swa_window"] = []
            print(f"[DECAY DROP] L{prev_lvl} ({LR_LEVELS[prev_lvl]:.1e}) -> "
                  f"L{s['lr_level']} ({LR_LEVELS[s['lr_level']]:.1e}) at {s['total_samples']:,}",
                  flush=True)

        if os.path.exists(ckpt_latest):
            os.replace(ckpt_latest, ckpt_prev)
        save_ckpt(ckpt_latest, model, opt, scaler, s, name, swa_models=swa_models, muon_opt=muon_opt)
        save_state_json(paths["pretrain"], s)
        win = {"t": now, "samples": s["total_samples"], "wait": 0.0,
               "reads": reads, "loss": [], "gn": []}

    stage_stop.set()
    if not os.path.exists(ckpt_trainer_best):
        save_ckpt(ckpt_trainer_best, model, opt, scaler, s, name, muon_opt=muon_opt)
    if not os.path.exists(ckpt_swa_best):
        save_ckpt(ckpt_swa_best, swa_models["swa_long"], opt, scaler, s, name)
    print(f"[wsd] done: {s['total_samples']:,} samples, {fmt_time(s['wall_s'])}", flush=True)
    print(f"[wsd] saved trainer best:  {ckpt_trainer_best} "
          f"(kl={s.get('best_trainer_kl')}, val={s.get('best_trainer_ema')}, at {s.get('best_trainer_samples')})", flush=True)
    print(f"[wsd] saved swa_long best: {ckpt_swa_best} "
          f"(kl={s.get('best_swa_kl')}, val={s.get('best_swa_ema')}, at {s.get('best_swa_samples')})", flush=True)
    # Export lineage models/player.pt (+ swa_state.pt) from swa_long_best and
    # models/trainer.pt (+ player_opt.pt, muon_opt.pt) from trainer_best
    best_swa_ck = torch.load(ckpt_swa_best, map_location="cpu", weights_only=False)
    swa_models["swa_long"].load_state_dict(best_swa_ck["model"])
    best_tr_ck = torch.load(ckpt_trainer_best, map_location="cpu", weights_only=False)
    model.load_state_dict(best_tr_ck["model"])
    save_lineage_models(paths, swa_models["swa_long"], opt, name,
                        trainer_model=model, muon_opt=muon_opt)
    wd_state_path = os.path.join(paths["models"], "wd_state.json")
    with open(wd_state_path, "w", encoding="utf-8") as f:
        json.dump({
            "wd": float(s.get("wd", WEIGHT_DECAY)),
            "act_window": [float(v) for v in s.get("act_window", [])[-5:]],
            "gn_window": [float(v) for v in s.get("gn_window", [])[-5:]],
            "wd_cooldown_samples": 0,
        }, f, indent=2)
    print(f"[wsd] exported player.pt, trainer.pt, swa_state.pt, player_opt.pt"
          f"{', muon_opt.pt' if muon_opt is not None else ''}, wd_state.json to {paths['models']}", flush=True)
    # Export csv/eval_historic.csv from eval_progress.csv so selfplay continues seamlessly
    eval_prog = os.path.join(paths["csv"], "eval_progress.csv")
    eval_hist = os.path.join(paths["csv"], "eval_historic.csv")
    if os.path.exists(eval_prog) and not os.path.exists(eval_hist):
        import pandas as pd
        eh_df = pd.read_csv(eval_prog)
        eh_df.insert(1, "model_epoch", np.nan)
        eh_df.insert(2, "n_val", VAL_SAMPLES_DECAY)
        eh_df.to_csv(eval_hist, index=False)
        print(f"[pretrain] exported {eval_hist} ({len(eh_df)} rows)", flush=True)
    if args.seed:
        seed_selfplay_buffers(paths, val_pool, train_pool,
                              len(s["val_files"]) * SHARD_SIZE)
    STOP.set()


if __name__ == "__main__":
    main()
