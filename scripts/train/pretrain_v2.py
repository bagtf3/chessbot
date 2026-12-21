"""Pretraining trainer for the next-gen model on the v2 pretrain shards.

Plan: PRETRAIN_TRAINER_PLAN.md. Gatherer threads read .pkl.zst shards into
columnar train / val pools; a stager thread draws random chunks out of the
train pool (drawn records leave it) and keeps READY_CHUNKS staged for the
trainer. LR warms up, then steps down LR_LEVELS on patience over an EMA of
the val loss. Each level has static min / max bounds from the midpoint of
[min_samples, target_samples] over len(LR_LEVELS); if total_samples reaches
target_samples - level_min before the last level, LR jumps straight to the
final level for a guaranteed final anneal.

Creates the lineage folder under SP_DIR:
    <lineage>/config.yaml   copied from CONFIG_TEMPLATE's run dir
    <lineage>/pretrain/     pretrain.pt, ckpt_latest.pt, ckpt_lr{L}_end.pt,
                            run_state.json
    <lineage>/models/       LINEAGE_MODELS (all the pretrain model), player_opt.pt
    <lineage>/csv/          eval_historic.csv, pretrain_progress.csv
    <lineage>/buffers/      live_buffer.pkl, replay/, primary/
    <lineage>/runs/run0/

Usage:
    python scripts/train/pretrain_v2.py --lineage NAME [--test] [--model NAME]
        [--shard-dir DIR] [--total-samples N] [--no-seed]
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

from chessbot.model import PT_BUILDERS, VARIANTS
from chessbot.replay_buffer import SHARD_SIZE
from chessbot.utils import compact_count
from chessbot.pretrain_data import (
    MCH_K, MCH_P, SHARD_SUFFIX, XC0BPA_WIDTH, mch_target, new_shard_path, read_shard,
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

LR_MAX = 1e-3
LR_LINEAR_STEP = 1.5e-5
LR_LEVELS = ([LR_MAX * 10 ** (-k / 2) for k in range(3)]
             + [LR_MAX / 10 - LR_LINEAR_STEP * k for k in range(1, 7)])
ADAM_BETA2 = 0.95
WEIGHT_DECAY = 0.01
WD_MIN, WD_MAX = 0.003, 0.08
WD_ACT_LO, WD_ACT_HI = 25.0, 60.0
WD_GN_HI = 3.8
WD_UP, WD_DOWN = 1.25, 0.80
WD_COOLDOWN = 20        # check-ins between WD hysteresis adjustments
LEVEL_MIN_X = 0.85      # level min / max as multiples of its even budget share
LEVEL_MAX_X = 2.5
VAL_SMA_WINDOW = 10     # simple moving average window over recent val check-ins
SWA_SPAN = 400          # EMA span in chunks (10,240 samples/chunk) for SWA shadow model
SWA_ALPHA = 2.0 / (SWA_SPAN + 1)
DROPOUT = (0.10, 0.05)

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
    "full": dict(checkin=102_400, warmup=409_600, patience=20, patience_step=5,
                 dropout_step=106_000_000,
                 min_samples=None, max_samples=None),
    "test": dict(checkin=51_200, warmup=204_800, patience=5, patience_step=2,
                 dropout_step=None,
                 min_samples=3_379_200, max_samples=4_096_000),
}
# A run must reach min_samples (MIN_PASSES over the train shards unless the
# profile sets it); past that, patience on the last LR level stops it. It always
# stops at max_samples (MAX_PASSES). The final model is ckpt_best, the last
# level's best val EMA, when there is one.
MIN_PASSES = 2.0
MAX_PASSES = 3.5

EVAL_COLS = [
    "samples", "model_epoch", "n_val", "lr", "grad_norm_mean",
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


def level_bounds(s):
    """Static min / max samples per LR level from the midpoint of
    [min_samples, target_samples] divided evenly across LR_LEVELS."""
    mid = 0.5 * (s["min_samples"] + s["target_samples"])
    share = mid / len(LR_LEVELS)
    return math.floor(LEVEL_MIN_X * share), math.floor(LEVEL_MAX_X * share)


def patience_limit(s, prof):
    return prof["patience"] + s["lr_level"] * prof["patience_step"]


def lr_now(s, prof):
    if s["total_samples"] < prof["warmup"]:
        return LR_MAX * (s["total_samples"] + BATCH) / prof["warmup"]
    return LR_LEVELS[s["lr_level"]]


def train_chunk(model, opt, scaler, c, s, prof, scan):
    """One staged chunk. Returns (loss means [4], grad norms or None)."""
    device = c["x"].device
    n = c["x"].shape[0]
    perm = torch.randperm(n, device=device)
    model.train()
    sums, norms = [], []
    for i in range(0, n, BATCH):
        lr = lr_now(s, prof)
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = perm[i:i + BATCH]
        b = {k: v[idx] for k, v in c.items()}
        opt.zero_grad(set_to_none=True)
        with autocast("cuda"):
            pol, wdl, z = model(b["x"])
        lp, lv, lm, _ = sample_losses(pol, wdl, z, b)
        lp, lv, lm = lp.mean(), lv.mean(), (lm * b["mch_w"]).mean()
        loss = POLICY_W * lp + VALUE_W * lv + MCH_W * lm
        scaler.scale(loss).backward()
        if scan:
            scaler.unscale_(opt)
            max_norm = CLIP_NORM if s["clip"]["on"] else float("inf")
            norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm))
        scaler.step(opt)
        scaler.update()
        model.project_params()
        floor = (b["mch_h"] * b["mch_w"]).mean()
        sums.append(torch.stack([loss.detach(), lp.detach(), lv.detach(), lm.detach(),
                                 lm.detach() - floor]))
        s["total_samples"] += len(idx)
        s["level_samples"] += len(idx)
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
def evaluate(model, c):
    """Val losses and metrics over one 10,240 chunk."""
    model.eval()
    n = c["x"].shape[0]
    acc = {k: [] for k in ("lp", "lv", "lm", "hp", "hv", "t1", "maxp", "m1", "m3",
                           "pq", "tq", "mch", "pol_max", "wdl_max")}
    probe = Probe(model)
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
    probed = probe.read()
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


def save_ckpt(path, model, opt, scaler, s, name, swa_model=None):
    tmp = path + ".tmp"
    payload = {"model": model.state_dict(), "optimizer": opt.state_dict(),
               "scaler": scaler.state_dict(), "state": s, "arch": name}
    if swa_model is not None:
        payload["swa_model"] = swa_model.state_dict()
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


def update_wd(s, opt, act_max, grad_norm):
    """Hysteresis controller on weight decay using 10-check-in SMAs of trunk
    act_max and grad_norm. Returns a banner string when WD changes, else None."""
    act_w = s.setdefault("act_window", [])
    gn_w = s.setdefault("gn_window", [])
    if act_max is not None and math.isfinite(act_max):
        act_w.append(float(act_max))
        if len(act_w) > VAL_SMA_WINDOW:
            del act_w[:-VAL_SMA_WINDOW]
    if grad_norm is not None and math.isfinite(grad_norm):
        gn_w.append(float(grad_norm))
        if len(gn_w) > VAL_SMA_WINDOW:
            del gn_w[:-VAL_SMA_WINDOW]

    if s.get("wd_cooldown", 0) > 0:
        s["wd_cooldown"] -= 1
        return None
    if len(act_w) < VAL_SMA_WINDOW or len(gn_w) < VAL_SMA_WINDOW:
        return None

    act_sma = sum(act_w) / len(act_w)
    gn_sma = sum(gn_w) / len(gn_w)
    old_wd = float(s.get("wd", WEIGHT_DECAY))
    if act_sma > WD_ACT_HI:
        new_wd = min(WD_MAX, old_wd * WD_UP)
        why = f"act_sma {act_sma:.1f} > {WD_ACT_HI:.0f}"
    elif act_sma < WD_ACT_LO or gn_sma > WD_GN_HI:
        new_wd = max(WD_MIN, old_wd * WD_DOWN)
        why = f"act_sma {act_sma:.1f}, gn_sma {gn_sma:.2f}"
    else:
        return None

    if abs(new_wd - old_wd) < 1e-7:
        return None
    s["wd"] = new_wd
    s["wd_cooldown"] = WD_COOLDOWN
    opt.param_groups[0]["weight_decay"] = new_wd
    return f"[WD] {old_wd:.4f} -> {new_wd:.4f} ({why})"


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


def save_lineage_models(paths, model, opt, name):
    sd = {"model": model.state_dict(), "arch": name}
    for m in LINEAGE_MODELS:
        torch.save(sd, os.path.join(paths["models"], f"{m}.pt"))
    torch.save(opt.state_dict(), os.path.join(paths["models"], "player_opt.pt"))


def seed_selfplay_buffers(paths, val_pool, train_pool, val_budget):
    """fit_checkin (2 val), historic_val (40 val), live (30 val = 75%),
    primary (remaining val + no-swap- train to 280), replay (288), last_chance (288)."""
    from chessbot.replay_buffer import (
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
    fit_path = os.path.join(paths["buffers"], "fit_checkin.pkl.zst")
    if os.path.exists(fit_path):
        status.append("fit_checkin skipped (present)")
    else:
        n_fit = 2 * SHARD_SIZE
        parts = [draw(SHARD_SIZE)[0] for _ in range(2)]
        blk = {k: np.concatenate([p[k] for p in parts]) for k in Pool.KEYS}
        write_shard(block_to_shard(blk), fit_path)
        status.append(f"fit_checkin {n_fit:,}")
    need_hv = max(0, HISTORIC_VAL_SEED_SHARDS - count_shards(paths["historic_val"]))
    for _ in range(need_hv):
        blk, _ = draw(SHARD_SIZE)
        write_shard(block_to_shard(blk), new_shard_path(paths["historic_val"]))
    status.append(f"historic_val +{need_hv} (target {HISTORIC_VAL_SEED_SHARDS})")
    live = os.path.join(paths["buffers"], "live_buffer.pkl")
    if os.path.exists(live):
        status.append("live skipped (present)")
    else:
        n = int(0.75 * LIVE_BUFFER_SIZE) // SHARD_SIZE * SHARD_SIZE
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
    from chessbot import SP_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--lineage", required=True, help="new lineage folder under SP_DIR")
    ap.add_argument("--test", action="store_true", help="~10 min profile on the test model")
    ap.add_argument("--model", default=None)
    ap.add_argument("--shard-dir", default=DEFAULT_SHARD_DIR)
    ap.add_argument("--total-samples", type=int, default=None)
    ap.add_argument("--no-seed", action="store_true", help="skip selfplay buffer seeding")
    args = ap.parse_args()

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
    ckpt_best = os.path.join(paths["pretrain"], "ckpt_best.pt")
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
             "target_samples": None, "total_samples": 0, "checkins": 0,
             "lr_level": 0, "level_samples": 0, "patience": 0,
             "val_ema": None, "best_val_ema": None, "val_window": [],
             "wd": WEIGHT_DECAY, "wd_cooldown": 0, "act_window": [], "gn_window": [],
             "dropout": DROPOUT[0], "clip": {"on": True, "steps": 0, "clips": 0},
             "mch_k": MCH_K, "mch_p": MCH_P, "mch_mate_w": MCH_MATE_W, "wall_s": 0.0}
    val_set = set(s["val_files"])
    train_files = [f for f in all_files if f not in val_set]
    per_pass = len(train_files) * SHARD_SIZE
    if s.get("min_samples") is None:
        s["min_samples"] = prof["min_samples"] or int(MIN_PASSES * per_pass)
    if s["target_samples"] is None:
        s["target_samples"] = prof["max_samples"] or int(MAX_PASSES * per_pass)
    if args.total_samples:
        s["target_samples"] = args.total_samples
    dropout_step = prof["dropout_step"] or s["target_samples"] // 2

    model = PT_BUILDERS[name](VARIANTS[name], log_params=True).to(device)
    model.mch_logit = True
    opt = make_opt(model, LR_MAX)
    scaler = GradScaler("cuda", init_scale=2 ** 15)
    swa_sd = None
    if resume:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        s.setdefault("wd", WEIGHT_DECAY)
        s.setdefault("wd_cooldown", 0)
        opt.param_groups[0]["weight_decay"] = float(s["wd"])
        scaler.load_state_dict(ck["scaler"])
        swa_sd = ck.get("swa_model")
        del ck
        if "val_window" not in s:
            s["val_window"] = [s["val_ema"]] if s["val_ema"] is not None else []
        ema, best = (v if v is not None else float("nan")
                     for v in (s["val_ema"], s["best_val_ema"]))
        print(f"[resume] samples {s['total_samples']:,}  level {s['lr_level']}  "
              f"patience {s['patience']}  wd {s['wd']:.4f}  val_shards {len(s['val_files'])}")
        print(f"[resume] val_sma({len(s['val_window'])}/{VAL_SMA_WINDOW}) {ema:.4f}  "
              f"best {best:.4f}  swa {'restored' if swa_sd is not None else 'init from model'}",
              flush=True)
    set_dropout(model, s["dropout"])
    swa_model = copy.deepcopy(model)
    if swa_sd is not None:
        swa_model.load_state_dict(swa_sd)
        del swa_sd
    swa_model.eval()
    for p in swa_model.parameters():
        p.requires_grad_(False)
    model_params = list(model.parameters())
    swa_params = list(swa_model.parameters())

    print(f"[train] model    {name}  profile {s['profile']}")
    print(f"[train] lineage  {paths['root']}")
    print(f"[train] shards   train {len(train_files):,}  val {len(s['val_files']):,}")
    print(f"[train] samples  min {s['min_samples']:,}  max {s['target_samples']:,}  "
          f"checkin {prof['checkin']:,}")
    lmin, lmax = level_bounds(s)
    print(f"[train] schedule warmup {compact_count(prof['warmup'])}  "
          f"dropout step {compact_count(dropout_step)}  "
          f"level min/max {compact_count(lmin)}/{compact_count(lmax)}  "
          f"final anneal at {compact_count(s['target_samples'] - lmin)}")
    print("[train] lr       " + " ".join(f"{lr:.2e}" for lr in LR_LEVELS), flush=True)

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

    eval_csv = os.path.join(paths["csv"], "eval_historic.csv")
    pre_csv = os.path.join(paths["csv"], "pretrain_progress.csv")
    begin = time.time() - s["wall_s"]
    win = {"t": time.time(), "samples": s["total_samples"], "wait": 0.0,
           "reads": 0, "loss": [], "gn": []}
    print("[pool] filling", flush=True)

    while s["total_samples"] < s["target_samples"] and not s.get("early_stopped"):
        t0 = time.time()
        c = ready.get()
        wait = time.time() - t0
        win["wait"] += wait
        report = (s["total_samples"] + CHUNK) % prof["checkin"] == 0
        scan = s["clip"]["on"] or report
        g = to_gpu(c, device)
        t1 = time.time()
        means, gn = train_chunk(model, opt, scaler, g, s, prof, scan)
        with torch.no_grad():
            torch._foreach_lerp_(swa_params, model_params, SWA_ALPHA)
        win["loss"].append(means)
        if gn is not None:
            win["gn"].extend(gn.tolist())
            banner = update_clip(s["clip"], (gn > CLIP_NORM) | ~np.isfinite(gn), report)
            if banner:
                print(banner, flush=True)
        print(f"[chunk] loss {means[0]:.3f}  p {means[1]:.3f}  v {means[2]:.3f}  "
              f"m {means[3]:.4f}  samples {s['total_samples']:>11,}  "
              f"{time.time() - t1:5.2f}s  wait {wait:4.2f}s", flush=True)

        if s["dropout"] != DROPOUT[1] and s["total_samples"] >= dropout_step:
            s["dropout"] = DROPOUT[1]
            set_dropout(model, s["dropout"])
            print(f"[DROPOUT] {DROPOUT[0]} -> {DROPOUT[1]} at {s['total_samples']:,}",
                  flush=True)

        if s["total_samples"] % prof["checkin"] and s["total_samples"] < s["target_samples"]:
            continue

        vc = val_pool.take(CHUNK)
        if VAL_BURN:
            val_pool.take(VAL_BURN)
        val_gpu = to_gpu(prep_chunk(vc), device)
        ev = evaluate(model, val_gpu)
        ev_swa = evaluate(swa_model, val_gpu)
        s["checkins"] += 1
        vl = ev["val_loss"]
        bad = [k for k, ok in (
            ("train loss", np.isfinite(np.asarray(win["loss"])).all()),
            ("val loss", np.isfinite(vl)),
            ("weights", torch.stack([torch.isfinite(p).all()
                                     for p in model.parameters()]).all().item()),
        ) if not ok]
        if bad:
            print(f"[NAN] {', '.join(bad)} non-finite at {s['total_samples']:,}; "
                  f"nothing saved, stopping", flush=True)
            print("[NAN] ckpt_latest is the last good check-in, ckpt_prev the one "
                  "before", flush=True)
            stage_stop.set()
            STOP.set()
            return
        win_vals = s.setdefault("val_window", [])
        win_vals.append(float(vl))
        if len(win_vals) > VAL_SMA_WINDOW:
            del win_vals[:-VAL_SMA_WINDOW]
        s["val_ema"] = float(sum(win_vals) / len(win_vals))
        drop = None
        next_level = None
        mark = " "
        if s["total_samples"] > prof["warmup"]:
            if s["best_val_ema"] is None or s["val_ema"] < s["best_val_ema"]:
                s["best_val_ema"] = s["val_ema"]
                s["patience"] = 0
                mark = "+"
            else:
                s["patience"] += 1
                mark = "-"
            last_level = len(LR_LEVELS) - 1
            level_min, level_max = level_bounds(s)
            patience_out = (s["level_samples"] >= level_min
                            and s["patience"] >= patience_limit(s, prof))
            if s["lr_level"] < last_level:
                if s["total_samples"] >= s["target_samples"] - level_min:
                    drop, next_level = "final anneal", last_level
                elif s["level_samples"] >= level_max:
                    drop, next_level = "max samples", s["lr_level"] + 1
                elif patience_out:
                    drop, next_level = "patience", s["lr_level"] + 1
            else:
                if mark == "+":
                    s["best_ckpt_samples"] = s["total_samples"]
                    save_ckpt(ckpt_best, model, opt, scaler, s, name)
                if s["total_samples"] >= s["min_samples"] and patience_out:
                    s["early_stopped"] = True

        now = time.time()
        el = now - win["t"]
        s["wall_s"] = now - begin
        samp_s = (s["total_samples"] - win["samples"]) / max(el, 1e-9)
        lm = np.mean(win["loss"], axis=0)
        reads = train_stream.reads + val_stream.reads
        row_e = {"samples": s["total_samples"], "model_epoch": "", "n_val": CHUNK,
                 "lr": lr_now(s, prof),
                 "grad_norm_mean": finite_mean(win["gn"]),
                 "train_loss": lm[0], "train_policy_ce": lm[1], "train_value_ce": lm[2],
                 "train_mch_ce": lm[3], "train_mch_kl": lm[4], **ev}
        row_p = {"samples": s["total_samples"], "wall_s": s["wall_s"], "samp_s": samp_s,
                 "lr_level": s["lr_level"], "dropout": s["dropout"],
                 "patience": s["patience"], "val_ema": s["val_ema"],
                 "best_val_ema": s["best_val_ema"], "amp_scale": scaler.get_scale(),
                 "clip_armed": int(s["clip"]["on"]), "fetch_wait_s": win["wait"],
                 "train_pool": train_pool.n, "val_pool": val_pool.n,
                 "ready_q": ready.qsize(), "shards_read_s": (reads - win["reads"]) / max(el, 1e-9),
                 "mch_w_mate": ev["mch_w_mate"], "mch_w_hn": ev["mch_w_hn"],
                 "mch_w_rest": ev["mch_w_rest"],
                 **{k: v for k, v in ev.items() if k.startswith(("gate_", "act_"))},
                 "wd": s.get("wd", WEIGHT_DECAY),
                 "swa_val_loss": ev_swa["val_loss"],
                 "swa_policy_ce": ev_swa["policy_ce"],
                 "swa_value_ce": ev_swa["value_ce"],
                 "swa_mch_ce": ev_swa["mch_ce"],
                 "swa_top1_exact": ev_swa["top1_exact"],
                 "swa_value_q_corr": ev_swa["value_q_corr"],
                 "swa_mch_mate_mae": ev_swa["mch_mate_mae"]}
        append_csv(eval_csv, EVAL_COLS, row_e)
        append_csv(pre_csv, PRETRAIN_COLS, row_p)

        eta = (s["target_samples"] - s["total_samples"]) / max(samp_s, 1e-9)
        best = s["best_val_ema"] if s["best_val_ema"] is not None else float("nan")
        head = (f"== checkin {s['checkins']} == {s['total_samples']:,} == wall "
                f"{fmt_time(s['wall_s'])} == eta (max) {fmt_time(eta)} ")
        print()
        print(head + "=" * max(2, 89 - len(head)))
        print(f"  SWA {ev_swa['val_loss']:.4f}   val {vl:.4f}{mark}  "
              f"sma{VAL_SMA_WINDOW} {s['val_ema']:.4f}   best (SMA) {best:.4f}   "
              f"patience {s['patience']}/{patience_limit(s, prof)}   "
              f"lr {row_e['lr']:.1e} (L{s['lr_level']})")
        lmin, lmax = level_bounds(s)
        lstart = s["total_samples"] - s["level_samples"]
        if s["lr_level"] < len(LR_LEVELS) - 1:
            rem = max(0, lmin - s["level_samples"])
            if rem == 0:
                gate = "next drop via patience"
            else:
                n_chk = math.ceil(rem / prof["checkin"])
                gate = f"drop in {n_chk} check-in{'s' if n_chk != 1 else ''}"
            cap_at = lstart + lmax
            anneal_at = s["target_samples"] - lmin
            print(f"  level {s['level_samples'] / 1e6:.1f}M / {lmin / 1e6:.1f}M min ({gate})   "
                  f"cap {cap_at / 1e6:.1f}M   final L{len(LR_LEVELS) - 1} {anneal_at / 1e6:.1f}M")
        else:
            stop_at = max(s["min_samples"], lstart + lmin)
            rem = max(0, stop_at - s["total_samples"])
            if rem == 0:
                gate = "next stop via patience"
            else:
                n_chk = math.ceil(rem / prof["checkin"])
                gate = f"stop in {n_chk} check-in{'s' if n_chk != 1 else ''}"
            print(f"  level {s['level_samples'] / 1e6:.1f}M / {lmin / 1e6:.1f}M min ({gate})   "
                  f"max {s['target_samples'] / 1e6:.1f}M")
        print()
        print(f"  {'':<9}{'total':>9}{'policy':>9}{'value':>9}{'mch':>9}")
        print(f"  {'val':<9}{vl:>9.4f}{ev['policy_ce']:>9.4f}{ev['value_ce']:>9.4f}"
              f"{ev['mch_ce']:>9.4f}")
        print(f"  {'swa':<9}{ev_swa['val_loss']:>9.4f}{ev_swa['policy_ce']:>9.4f}"
              f"{ev_swa['value_ce']:>9.4f}{ev_swa['mch_ce']:>9.4f}")
        print(f"  {'train':<9}{lm[0]:>9.4f}{lm[1]:>9.4f}{lm[2]:>9.4f}{lm[3]:>9.4f}")
        print()
        print(f"  {'policy':<9}t1   {ev['top1_mass']:.3f}   t3   {ev['top3_mass']:.3f}   "
              f"kl {ev['policy_kl']:.3f}   exact {ev['top1_exact']:.3f}   "
              f"maxp {ev['avg_max_prob']:.3f}")
        print(f"  {'value':<9}corr {ev['value_q_corr']:.3f}   mse  {ev['value_q_mse']:.3f}   "
              f"kl {ev['value_wdl_kl']:.3f}")
        print(f"  {'mch':<9}sign {ev['mch_mate_sign']:.3f}   mae  {ev['mch_mate_mae']:.3f}   "
              f"kl {ev['mch_kl']:.3f}   fp    {ev['mch_hn_fp']:.3f}   "
              f"quiet {ev['mch_quiet_abs']:.3f}")
        print(f"  {'mch wt':<9}mate {ev['mch_w_mate']:.2f}    hn   {ev['mch_w_hn']:.2f}    "
              f"rest {ev['mch_w_rest']:.2f}")
        print()
        groups = [g for g in GATE_GROUPS if f"gate_{g}_mean" in ev]
        if groups:
            print(f"  {'gate':<9}{'mean':>6}{'shut':>8}{'open':>8}{'units':>8}")
            for g in groups:
                print(f"  {g:<9}{ev[f'gate_{g}_mean']:>6.2f}{ev[f'gate_{g}_shut']:>8,}"
                      f"{ev[f'gate_{g}_open']:>8,}{ev[f'gate_{g}_units']:>8,}")
        if "act_trunk_max" in ev:
            print(f"  {'act max':<9}trunk {ev['act_trunk_max']:.0f} "
                  f"(blk {ev['act_trunk_blk']})   pol {ev['act_pol_max']:.1f}   "
                  f"wdl {ev['act_wdl_max']:.1f}")
        print()
        print(f"  grad {row_e['grad_norm_mean']:.2f}  amp {scaler.get_scale():.0f}  "
              f"clip {'on' if s['clip']['on'] else 'off'}  wd {s.get('wd', WEIGHT_DECAY):.4f}  "
              f"dropout {s['dropout']:.2f}  |  "
              f"{samp_s:,.0f}/s  wait {win['wait']:.2f}s  ready {ready.qsize()}",
              flush=True)

        wd_banner = update_wd(s, opt, ev.get("act_trunk_max"), row_e["grad_norm_mean"])
        if wd_banner:
            print(wd_banner, flush=True)

        if drop:
            path = os.path.join(paths["pretrain"], f"ckpt_lr{s['lr_level']}_end.pt")
            save_ckpt(path, model, opt, scaler, s, name)
            old = LR_LEVELS[s["lr_level"]]
            s["lr_level"] = next_level
            s["level_samples"] = 0
            s["patience"] = 0
            print(f"[LR DROP] {drop}: {old:.3e} -> {LR_LEVELS[s['lr_level']]:.3e} (L{s['lr_level']})",
                  flush=True)
        if os.path.exists(ckpt_latest):
            os.replace(ckpt_latest, ckpt_prev)
        save_ckpt(ckpt_latest, model, opt, scaler, s, name, swa_model=swa_model)
        save_state_json(paths["pretrain"], s)
        win = {"t": now, "samples": s["total_samples"], "wait": 0.0,
               "reads": reads, "loss": [], "gn": []}
        if s.get("early_stopped"):
            break

    stage_stop.set()
    print(f"[train] done: {s['total_samples']:,} samples, {fmt_time(s['wall_s'])}",
          flush=True)
    if s.get("early_stopped"):
        print(f"[STOP] patience {s['patience']}/{patience_limit(s, prof)} on the last level",
              flush=True)
    if os.path.exists(ckpt_best):
        ck = torch.load(ckpt_best, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        del ck
        print(f"[FINAL] best from {s['best_ckpt_samples']:,} samples", flush=True)
    save_lineage_models(paths, model, opt, name)

    if not args.no_seed:
        seed_selfplay_buffers(paths, val_pool, train_pool,
                              len(s["val_files"]) * SHARD_SIZE)
    STOP.set()


if __name__ == "__main__":
    main()
