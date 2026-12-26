"""Build next-gen pretraining shards (xc0-bpa) from lc0 V6/V7 games and xc0
selfplay game logs.

Main walks the sources lazily, round-robin, and keeps the work queue
N_WORKERS * 2 bundles of BUNDLE_SIZE games ahead. Workers replay every game
through pyfastchess, label each ply and send blocks of BLOCK_SIZE finished
positions back. xc0 plies with TSL > BLUNDER_TSL go to the teacher (bt4, one
forward pass, no search) instead. Main runs acceptance sampling, keeps a
BUFFER_CAP shuffle buffer and hands SHARD_SIZE shards to async writers.

Usage:
    python scripts/data/build_pretrain_shards_v2.py --xc0 m137_8c8t_selfplay1
        --lc0 D:/.../training-run2--20251215-0917.tar --per-source 2000
        --out-dir D:/.../pretrain_shards_test
"""
import argparse
import ast
import gzip
import json
import multiprocessing as mp
import os
import queue
import random
import tarfile
import threading
import time
from collections import Counter, deque

import numpy as np

from xerces import SF_LOC, SP_DIR
from xerces.training.pretrain_data import XC0BPA_WIDTH, new_shard_path, write_shard
from xerces.analysis.targets import (
    blend_wdl_stm, blunder_cut_outcomes, deviation_outcomes,
)
from xerces.utils import (
    cp_to_value_tanh, expected_score_loss, scalar_to_wdl, stm_to_white_wdl)

TD = r"D:\Data\chessbot_data\training_data"
OUT_DIR = os.path.join(TD, "pretrain_shards")
LC0_DIR = os.path.join(TD, "lc0")

XC0_SOURCES = (["20m_wdl3_pretrain", "20m_wdl3_selfplay0", "m137_8c8t_pretrain0"]
               + [f"m137_8c8t_selfplay{k}" for k in range(18)])
LC0_SOURCES = [os.path.join(LC0_DIR, f"training-{b}.tar") for b in (
    "run1--20230415-1317", "run1--20230505-0217", "run1--20230505-0917",
    "run1--20240819-1917", "run1--20250209-1017", "run2--20251215-0917",
    "run2--20251215-1017")]

N_WORKERS = 8
BUNDLE_SIZE = 128
BLOCK_SIZE = 1024
BUFFER_CAP = 512_000
SHARD_SIZE = 5120
N_WRITERS = 3
REPORT_S = 15.0
TEACHER_TIMEOUT_S = 300

# xc0 labels
BLUNDER_TSL = 120
MATE_CLIP_CP = 1200
WDL_DECIDED = 0.97
SF_CHECK_S = 0.150
# replay pauses while this many games wait on a worker's SF
SF_MAX_PENDING_GAMES = 8
WORKER_STATS_S = 5.0

# teacher: bt4, one forward pass per blunder position, in its own TRT cache
TEACHER_MODEL = "bt4"
TEACHER_BATCH = 256
TEACHER_TRT_CACHE = r"D:\Data\chessbot_data\lc0\trt_cache_pretrain"
# sampled-move (deviation) cuts, as rescore's value_bootstrap_at_sample
DEVIATION_CUTS = True

# acceptance
ACCEPT_TSL_GOOD = 50
ACCEPT_KL_FLOOR = 0.4
ACCEPT_FLOOR = 0.05
ACCEPT_DRAW_P = 0.8
ACCEPT_ONE_LEGAL_P = 0.2
ACCEPT_MATE_FLOOR = 0.8
LC0_TARGET_ACCEPT = 0.75
KL_WARMUP = 2000
KL_Q = 0.8
# per-block multiplicative step of the running p80s
KL_Q_LR = 0.05
LC0_RATE_EMA = 0.05
# opening table: no decay over the whole corpus, so bigger than rescore's and
# saturating uint16 counts; the weight multiplies after ACCEPT_FLOOR
FREQ_BITS = 26
FREQ_MASK = (1 << FREQ_BITS) - 1
FREQ_MAX_PLY = 15
FREQ_BOUNDS = np.array([5, 9, 20, 50, 100, 250, 1000], dtype=np.float32)
FREQ_WEIGHTS = np.array([1.00, 0.90, 0.75, 0.55, 0.40, 0.25, 0.12, 0.01],
                        dtype=np.float32)

# per-scenario p98 of game mean TSL / mean CPL (m137_8c8t_selfplay0-17)
GAME_TSL_P98 = {
    "startpos": 16.1, "UHO": 19.0, "vs_stockfish": 12.7, "pre_opened": 17.1,
    "pre_opened_mini": 16.4, "vs_leela": 16.7, "random_init": 17.5,
    "paired_validation": 9.8, "piece_training": 27.8,
}
GAME_CPL_P98 = {
    "startpos": 20.9, "UHO": 25.4, "vs_stockfish": 23.1, "pre_opened": 21.5,
    "pre_opened_mini": 20.5, "vs_leela": 33.1, "random_init": 25.3,
    "paired_validation": 22.4, "piece_training": 29.5, "piece_odds": 23.8,
}

# lc0 V6 record; V7 appends 40 bytes
LC0_V6 = np.dtype([
    ("version", "<i4"), ("input_format", "<i4"), ("probs", "<f4", 1858),
    ("planes", "<u8", 104), ("us_ooo", "u1"), ("us_oo", "u1"),
    ("them_ooo", "u1"), ("them_oo", "u1"), ("stm", "u1"), ("rule50", "u1"),
    ("invariance", "u1"), ("dummy", "i1"),
    ("root_q", "<f4"), ("best_q", "<f4"), ("root_d", "<f4"), ("best_d", "<f4"),
    ("root_m", "<f4"), ("best_m", "<f4"), ("plies_left", "<f4"),
    ("result_q", "<f4"), ("result_d", "<f4"),
    ("played_q", "<f4"), ("played_d", "<f4"), ("played_m", "<f4"),
    ("orig_q", "<f4"), ("orig_d", "<f4"), ("orig_m", "<f4"),
    ("visits", "<u4"), ("played_idx", "<u2"), ("best_idx", "<u2"),
    ("policy_kld", "<f4"), ("reserved", "<u4"),
])
LC0_V7 = np.dtype({"names": LC0_V6.names, "formats": [LC0_V6.fields[n][0] for n in LC0_V6.names],
                   "offsets": [LC0_V6.fields[n][1] for n in LC0_V6.names],
                   "itemsize": LC0_V6.itemsize + 40})
LC0_PROVEN = 8
# lc0 encodes castling as king-takes-rook, xc0 as the king's destination
CASTLE_SWAP = np.array([99, 97, 103, 102])
CASTLE_SLOTS = np.array([97, 99, 102, 103])
STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
TEACHER_SOURCE = "xc0_lc0"


# SF-ply policy: SF's share of the blend when SF's move is not the search's
# top move, by game outcome from SF's side
SF_POLICY_W_WON = 0.8
SF_POLICY_W_OTHER = 0.5
# SF's move as a policy target: this share on SF's move, the rest flat
SF_MOVE_SHARE = 0.8


def sf_move_target(ucis, mv):
    """SF_MOVE_SHARE on mv, the rest spread evenly over the other moves in
    ucis; 1.0 when mv is the only move. Aligned to ucis."""
    n = len(ucis)
    if n == 1:
        return np.ones(1)
    p = np.full(n, (1.0 - SF_MOVE_SHARE) / (n - 1))
    p[ucis.index(mv)] = SF_MOVE_SHARE
    return p


def wdl_from_qd(q, d):
    return np.array([0.5 * (1 - d + q), d, 0.5 * (1 - d - q)], dtype=np.float32)


def kl(p, q, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, None)
    q = np.clip(np.asarray(q, dtype=np.float64), eps, None)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def mate_from_plies(q, m):
    """lc0 best_m (plies) -> fullmoves, STM-POV."""
    m = max(int(round(m)), 1)
    return (m + 1) // 2 if q > 0 else -(m // 2)


def clamp_md(m):
    return int(np.clip(int(m), -127, 127))


def mate_after(p):
    """Mate distance after a move along a mating line from a position of p."""
    return -(p - 1) if p > 0 else -p


def hard_wdl(md):
    return np.array([1, 0, 0] if md > 0 else [0, 0, 1], dtype=np.float32)


def opening_key(board, ply_from_start):
    """Table key for a position up to FREQ_MAX_PLY plies from the startpos;
    -1 past it, or for a game that did not begin at the startpos (None)."""
    if ply_from_start is None or ply_from_start > FREQ_MAX_PLY:
        return -1
    return int(board.hash() & FREQ_MASK)


# sources (main)

def lc0_tag(path):
    return "lc0_" + os.path.basename(path).replace(".tar", "").split("--")[-1]


def lc0_items(path):
    """(kind, ref) per game: a dir yields file paths, a tar yields member
    (offset, size), read lazily header by header."""
    if os.path.isdir(path):
        for e in os.scandir(path):
            if e.name.startswith("training.") and e.name.endswith(".gz"):
                yield ("lc0", e.path)
        return
    with tarfile.open(path, "r:") as tf:
        while True:
            m = tf.next()
            if m is None:
                break
            if m.isfile() and os.path.basename(m.name).startswith("training."):
                yield ("lc0", (path, m.offset_data, m.size))


def game_filtered(g):
    sc = g.get("scenario")
    if g.get("mean_esl") is not None and sc in GAME_TSL_P98:
        return 1000 * g["mean_esl"] > GAME_TSL_P98[sc]
    if g.get("mean_cpl") is not None and sc in GAME_CPL_P98:
        return g["mean_cpl"] > GAME_CPL_P98[sc]
    return False


def xc0_items(tag, analysis, stats):
    """Game-index lines that pass the game filter, with that game's SF rows.
    The log path is rebuilt under the run's game_logs: older indexes carry a
    pre-move drive prefix."""
    logs = os.path.join(SP_DIR, tag, "game_logs")
    with open(os.path.join(SP_DIR, tag, "game_index.json")) as f:
        for line in f:
            g = json.loads(line)
            if game_filtered(g):
                stats["xc0_game_filtered"] += 1
                continue
            path = os.path.join(logs, os.path.basename(g["pkl_file"]))
            yield ("xc0", (path, analysis.rows(g["game_id"])))


def sampled(it, n, rng):
    """Reservoir sample of n items from a generator (testing only)."""
    out = []
    for i, x in enumerate(it):
        if len(out) < n:
            out.append(x)
        else:
            j = rng.randrange(i + 1)
            if j < n:
                out[j] = x
    rng.shuffle(out)
    return iter(out)


class RunAnalysis:
    """One xc0 run's SF analysis (df_all.parquet), indexed by game id."""

    def __init__(self, tag):
        import pyarrow.parquet as pq
        path = os.path.join(SP_DIR, tag, "df_all.parquet")
        self.slices = {}
        if not os.path.exists(path):
            print(f"[main] {tag}: no df_all.parquet, TSL falls back to the logs",
                  flush=True)
            return
        t = pq.read_table(path, columns=["game_id", "move_num", "best_absolute",
                                         "played_absolute"])
        gid = t.column("game_id").combine_chunks().dictionary_encode()
        codes = gid.indices.to_numpy()
        best = t.column("best_absolute").to_numpy(zero_copy_only=False).astype(np.float64)
        played = t.column("played_absolute").to_numpy(zero_copy_only=False).astype(np.float64)
        # rows without both evals (NaN) are left out; those plies fall back to
        # the log's esl / cpl
        ok = np.isfinite(best) & np.isfinite(played)
        order = np.flatnonzero(ok)[np.argsort(codes[ok], kind="stable")]
        codes = codes[order]
        self.move = t.column("move_num").to_numpy(zero_copy_only=False)[order].astype(np.int16)
        self.best = np.clip(best[order], -32000, 32000).astype(np.int16)
        self.played = np.clip(played[order], -32000, 32000).astype(np.int16)
        bounds = np.flatnonzero(np.diff(codes)) + 1
        starts = np.concatenate([[0], bounds])
        ends = np.concatenate([bounds, [len(codes)]])
        names = gid.dictionary.to_pylist()
        for s, e in zip(starts, ends):
            self.slices[names[codes[s]]] = (s, e)

    def rows(self, game_id):
        s = self.slices.get(game_id)
        if s is None:
            return None
        a, b = s
        return (self.move[a:b].copy(), self.best[a:b].copy(), self.played[a:b].copy())


def tagged(items, tag):
    """(kind, ref) -> (kind, ref, tag), with tag bound now, not at read time."""
    for kind, ref in items:
        yield kind, ref, tag


def round_robin(iters, size):
    iters = list(iters)
    bundle = []
    while iters:
        alive = []
        for it in iters:
            item = next(it, None)
            if item is None:
                continue
            alive.append(it)
            bundle.append(item)
            if len(bundle) == size:
                yield bundle
                bundle = []
        iters = alive
    if bundle:
        yield bundle


# worker

class SFChecker(threading.Thread):
    """One SF engine per worker, async. A job is one game's tail: per ply its
    FEN, the move played and whether it needs a mate check. When SF finds a
    mate, the plies that follow its PV in the game inherit the distance
    (decremented each move) without another check."""

    def __init__(self):
        super().__init__(daemon=True)
        self.in_q = queue.Queue()
        self.done = deque()
        self.n = 0
        self.n_pv = 0
        self.busy_s = 0.0

    def run(self):
        import chess
        import chess.engine
        eng = chess.engine.SimpleEngine.popen_uci(SF_LOC)
        eng.configure({"Threads": 1, "Hash": 64})
        while True:
            item = self.in_q.get()
            if item is None:
                break
            tag, plies = item
            md = {}
            i = 0
            while i < len(plies):
                fen, mv, flagged = plies[i]
                if not flagged:
                    i += 1
                    continue
                t0 = time.time()
                info = eng.analyse(chess.Board(fen), chess.engine.Limit(time=SF_CHECK_S))
                self.busy_s += time.time() - t0
                self.n += 1
                sc = info["score"].relative
                m = clamp_md(sc.mate()) if sc.is_mate() else 0
                if not m:
                    i += 1
                    continue
                md[i] = m
                pv = [p.uci() for p in info.get("pv", [])]
                k = i
                while k + 1 < len(plies) and k - i < len(pv) and plies[k][1] == pv[k - i]:
                    nxt = mate_after(md[k])
                    if not nxt:
                        break
                    md[k + 1] = nxt
                    self.n_pv += 1
                    k += 1
                i = k + 1
            self.done.append((tag, md))
        eng.quit()


class Worker:
    def __init__(self, wid, src_ids, result_q, teacher_q):
        import pyfastchess as pf
        self.pf = pf
        self.wid = wid
        self.src_ids = src_ids
        self.result_q = result_q
        self.teacher_q = teacher_q
        self.out = []
        self.pending = {}
        self.n_tag = 0
        self.stats = Counter()
        self.t_stats = time.time()
        self.sf = SFChecker()
        self.sf.start()

    # labels: (x, pol_idx, pol_val, wdl, md, klv, klp, tsl, outcome, nlegal, key, src)
    def emit(self, s):
        if (s[2] < 0).any():
            v = np.clip(s[2].astype(np.float32), 0.0, None)
            s = (s[0], s[1], (v / max(v.sum(), 1e-12)).astype(np.float16)) + tuple(s[3:])
            self.stats["policy_clamped"] += 1
        self.out.append(s)
        if len(self.out) >= BLOCK_SIZE:
            self.send_block()

    def worker_stats(self):
        stats = dict(self.stats)
        stats["sf_checks"] = self.sf.n
        stats["sf_pv_plies"] = self.sf.n_pv
        stats["sf_busy_s"] = self.sf.busy_s
        stats["sf_pending"] = len(self.pending)
        stats["sf_pending_plies"] = sum(len(v) for v in self.pending.values())
        stats["sf_queue"] = self.sf.in_q.qsize()
        return stats

    def send_block(self, final=False):
        s = self.out
        self.out = []
        self.t_stats = time.time()
        stats = self.worker_stats()
        if not s:
            self.result_q.put(("stats", self.wid, None, stats, final))
            return
        blk = {
            "x": np.stack([a[0] for a in s]),
            "pol_off": np.concatenate([[0], np.cumsum([len(a[1]) for a in s])]).astype(np.int32),
            "pol_idx": np.concatenate([a[1] for a in s]).astype(np.int16),
            "pol_val": np.concatenate([a[2] for a in s]).astype(np.float16),
            "wdl": np.stack([a[3] for a in s]).astype(np.float16),
            "md": np.array([a[4] for a in s], dtype=np.int8),
            "klv": np.array([a[5] for a in s], dtype=np.float32),
            "klp": np.array([a[6] for a in s], dtype=np.float32),
            "tsl": np.array([a[7] for a in s], dtype=np.float32),
            "outcome": np.array([a[8] for a in s], dtype=np.int8),
            "nlegal": np.array([a[9] for a in s], dtype=np.int16),
            "key": np.array([a[10] for a in s], dtype=np.int64),
            "src": np.array([a[11] for a in s], dtype=np.int16),
        }
        self.result_q.put(("block", self.wid, blk, stats, final))

    def send_stats(self):
        self.t_stats = time.time()
        self.result_q.put(("stats", self.wid, None, self.worker_stats(), False))

    def hold_game(self, held, sf_plies):
        """A game's tail waiting on SF. held: per ply (sample or None,
        teacher request or None); md and WDL are filled in from SF's answer.
        Replay waits here while SF_MAX_PENDING_GAMES are already queued."""
        t0 = time.time()
        while len(self.pending) >= SF_MAX_PENDING_GAMES:
            time.sleep(0.005)
            self.collect_sf()
        self.stats["sf_wait_s"] += time.time() - t0
        self.n_tag += 1
        self.pending[self.n_tag] = held
        self.sf.in_q.put((self.n_tag, sf_plies))

    def collect_sf(self):
        if time.time() - self.t_stats >= WORKER_STATS_S:
            self.send_stats()
        while self.sf.done:
            tag, md = self.sf.done.popleft()
            for k, (s, teacher) in enumerate(self.pending.pop(tag)):
                if s is None:
                    continue
                m = md.get(k, 0)
                if m and not s[4]:
                    s = list(s)
                    s[4] = m
                    s[3] = hard_wdl(m)
                    s = tuple(s)
                    self.stats["sf_mates"] += 1
                if teacher is not None:
                    self.send_teacher(s, teacher)
                else:
                    self.emit(s)

    def send_teacher(self, s, req):
        req["meta"] = {"x": s[0], "md": s[4], "outcome": s[8],
                       "nlegal": s[9], "t_sent": time.time()}
        self.teacher_q.put(req)
        self.stats["teacher_sent"] += 1

    def run(self, work_q):
        while True:
            t0 = time.time()
            bundle = work_q.get()
            self.stats["idle_s"] += time.time() - t0
            if bundle is None:
                break
            for kind, ref, tag in bundle:
                t1 = time.time()
                try:
                    if kind == "lc0":
                        self.lc0_game(ref, self.src_ids[tag])
                    else:
                        self.xc0_game(ref, self.src_ids["xc0"])
                except Exception as e:
                    self.stats[f"{kind}_error"] += 1
                    if self.stats[f"{kind}_error"] <= 3:
                        print(f"[w{self.wid}] {kind} error {ref if kind == 'lc0' else ref[0]}: "
                              f"{type(e).__name__}: {e}", flush=True)
                self.stats[f"{kind}_busy_s"] += time.time() - t1
                self.collect_sf()
        while self.pending:
            time.sleep(0.05)
            self.collect_sf()
        self.sf.in_q.put(None)
        self.send_block(final=True)

    # lc0

    def lc0_game(self, ref, src):
        if isinstance(ref, tuple):
            path, off, size = ref
            with open(path, "rb") as f:
                f.seek(off)
                raw = gzip.decompress(f.read(size))
        else:
            with gzip.open(ref, "rb") as f:
                raw = f.read()
        if len(raw) < 8:
            self.stats["lc0_empty"] += 1
            return
        ver = int(np.frombuffer(raw[:4], dtype="<i4")[0])
        dt = LC0_V7 if ver == 7 else LC0_V6
        recs = np.frombuffer(raw[:len(raw) // dt.itemsize * dt.itemsize], dtype=dt)
        if (recs["input_format"] != 1).any():
            self.stats["lc0_bad_format"] += 1
            return
        # bit N of each plane is square N with lc0's files mirrored
        le = recs["planes"].astype("<u8").view(np.uint8).reshape(len(recs), 104, 8)
        bits = np.unpackbits(le, axis=2, bitorder="little").reshape(len(recs), 104, 8, 8)
        bits = bits[..., ::-1].reshape(len(recs), 104, 64)
        board = self.pf.Board()
        samples = []
        for i, r in enumerate(recs):
            x = board.encode("xc0-bpa")
            fb = np.unpackbits(x[:96].reshape(12, 8), axis=1, bitorder="little").reshape(12, 64)
            if not (bits[i, :12] == fb).all():
                self.stats["lc0_skip_non_startpos" if i == 0 else "lc0_drop_mismatch"] += 1
                return
            legal = board.legal_moves()
            idx = np.array(board.moves_to_indices(legal), dtype=np.int64)
            probs = r["probs"].copy()
            castle = bool(r["us_oo"] or r["us_ooo"])
            if castle:
                probs[CASTLE_SLOTS] = probs[CASTLE_SWAP]
            if not np.array_equal(np.sort(np.flatnonzero(probs >= 0)), np.sort(idx)):
                self.stats["lc0_drop_legal"] += 1
                return
            played = int(r["played_idx"])
            if castle and played in (97, 99, 102, 103):
                played = int(CASTLE_SWAP[CASTLE_SLOTS == played][0])
            mv = dict(zip(idx.tolist(), legal)).get(played)
            if mv is None:
                self.stats["lc0_drop_played"] += 1
                return
            vals = probs[idx]
            tot = vals.sum()
            if tot <= 0:
                self.stats["lc0_ply_zero_policy"] += 1
            elif i > 0 or board.fen() != STARTPOS:
                vals = vals / tot
                md = 0
                if r["invariance"] & LC0_PROVEN and abs(r["best_q"]) > 0.999:
                    md = clamp_md(mate_from_plies(r["best_q"], r["best_m"]))
                if md:
                    wdl = hard_wdl(md)
                    self.stats["lc0_mates"] += 1
                else:
                    wdl = (0.5 * wdl_from_qd(r["result_q"], r["result_d"])
                           + 0.5 * wdl_from_qd(r["best_q"], r["best_d"]))
                # orig_q / orig_d are NaN on some records
                klv = kl(wdl_from_qd(r["root_q"], r["root_d"]), wdl_from_qd(r["orig_q"], r["orig_d"]))
                klv = klv if np.isfinite(klv) else 0.0
                klp = float(r["policy_kld"]) if np.isfinite(r["policy_kld"]) else 0.0
                rq = float(r["result_q"])
                outcome = 1 if rq > 0.5 else (-1 if rq < -0.5 else 0)
                samples.append((x, idx.astype(np.int16), vals.astype(np.float16), wdl, md, klv,
                                klp, 0.0, outcome, len(legal),
                                opening_key(board, i), src))
            board.push_uci(mv)
        for s in samples:
            self.emit(s)
        self.stats["lc0_games"] += 1
        self.stats["lc0_plies"] += len(samples)

    # xc0

    def xc0_game(self, ref, src):
        import pickle
        path, rows = ref
        with gzip.open(path, "rb") as f:
            rec = pickle.load(f)
        h, plies = rec["header"], rec["plies"]
        hist = h.get("history_uci") or []
        if isinstance(hist, str):
            hist = ast.literal_eval(hist)
        sp = h.get("start_ply") or 0
        init_fen = h.get("init_fen") or h.get("start_fen") or STARTPOS
        board = self.pf.Board(init_fen)
        from_start = board.fen() == STARTPOS
        prefix = list(hist[:sp])
        for u in prefix:
            board.push_uci(u)
        result = h.get("result") or 0
        sf_color = h.get("stockfish_color")
        vs_sf = bool(h.get("vs_stockfish")) and sf_color is not None
        white_first = board.white_to_move()
        sf_rows = {}
        if rows is not None:
            for mn, b, p in zip(*rows):
                sf_rows[int(mn)] = (int(b), int(p))

        # pass 1: replay, per-ply board facts and TSL
        info = []
        for j, ply in enumerate(plies):
            mv = ply["move_played"]
            white = board.white_to_move()
            legal = board.legal_moves()
            if mv not in legal:
                self.stats["xc0_drop_illegal"] += 1
                return
            sel = ply.get("sel_method")
            if sel == "stockfish" or (vs_sf and white == bool(sf_color)):
                kind = "sf"
            elif sel == "lc0":
                kind = "lc0"
            else:
                kind = "xc0"
            best_stm = tsl = None
            if j in sf_rows:
                b, p = sf_rows[j]
                best_stm, played_stm = (b, p) if white else (-b, -p)
                tsl = 1000 * expected_score_loss(best_stm, played_stm)
            elif ply.get("esl") is not None:
                tsl = 1000 * ply["esl"]
            elif ply.get("cpl") is not None:
                tsl = 1000 * expected_score_loss(0, -ply["cpl"])
                self.stats["xc0_tsl_from_cpl"] += 1
            if kind != "xc0":
                tsl = 0.0
            lc0 = (np.asarray(board.lc0_features())
                   if kind == "xc0" and (tsl or 0.0) > BLUNDER_TSL
                   and self.teacher_q is not None else None)
            info.append({
                "x": board.encode("xc0-bpa"), "legal": legal, "lc0": lc0,
                "idx": np.array(board.moves_to_indices(legal), dtype=np.int64),
                "white": white, "fen": board.fen(), "best_stm": best_stm,
                "tsl": tsl or 0.0, "kind": kind,
                "key": opening_key(board, sp + j if from_start else None),
            })
            board.push_uci(mv)
        mated_end = board.in_check() and not board.legal_moves()

        # cliff walker: blunder cuts at TSL > BLUNDER_TSL, SF's WDL before it
        cut_white = {}
        for j, (ply, inf) in enumerate(zip(plies, info)):
            if inf["kind"] != "xc0" or inf["tsl"] <= BLUNDER_TSL:
                continue
            w = ply.get("sf_wdl")
            if w is None and inf["best_stm"] is not None:
                w = scalar_to_wdl(cp_to_value_tanh(inf["best_stm"]))
            if w is not None:
                cut_white[j] = stm_to_white_wdl(w, inf["white"])
        outcomes = deviation_outcomes(plies, white_first, result, DEVIATION_CUTS)
        cuts = blunder_cut_outcomes(plies, cut_white, DEVIATION_CUTS)

        # pass 2: labels; a ply is (sample or None, teacher request or None)
        held, sf_plies = [], []
        for j, (ply, inf) in enumerate(zip(plies, info)):
            white = inf["white"]
            z = result if white else -result
            outcome = stm_to_white_wdl(cuts.get(j, outcomes[j]), white)
            if inf["kind"] == "sf":
                sw = ply.get("sf_wdl")
                if sw is None and ply.get("sf_value") is not None:
                    sw = scalar_to_wdl(ply["sf_value"])
                wdl = outcome if sw is None else 0.5 * outcome + 0.5 * np.asarray(sw, dtype=np.float32)
            else:
                wdl = blend_wdl_stm(outcome, ply.get("best_wdl"))
            idx, legal = inf["idx"], inf["legal"]
            vals = np.zeros(len(idx), dtype=np.float64)
            rv = ply.get("raw_visits")
            if rv is not None and len(rv[0]):
                pos = {k: n for n, k in enumerate(idx.tolist())}
                for k, v in zip(rv[0], rv[1]):
                    n = pos.get(int(k))
                    if n is not None:
                        vals[n] = float(v)
            has_policy = vals.sum() > 0
            if has_policy:
                vals /= vals.sum()
                if inf["kind"] == "sf":
                    mv = ply["move_played"]
                    if mv != legal[int(np.argmax(vals))]:
                        sf_won = (result != 0 and sf_color is not None
                                  and (result > 0) == bool(sf_color))
                        w = SF_POLICY_W_WON if sf_won else SF_POLICY_W_OTHER
                        vals = w * sf_move_target(legal, mv) + (1 - w) * vals

            # a proven or logged mate is final; None is not trusted as "no mate"
            md, flagged = 0, False
            logged = ply.get("mate_distance") or ply.get("xc0_mate_distance")
            if logged:
                md = clamp_md(logged)
            elif j == len(plies) - 1 and mated_end:
                md = 1
            elif inf["best_stm"] is not None:
                flagged = abs(inf["best_stm"]) >= MATE_CLIP_CP
            elif ply.get("sf_value") is not None:
                flagged = abs(ply["sf_value"]) >= WDL_DECIDED
            elif ply.get("best_wdl") is not None:
                bw = ply["best_wdl"]
                flagged = bw[0] >= WDL_DECIDED or bw[2] >= WDL_DECIDED
            if md:
                wdl = hard_wdl(md)

            teacher = None
            if inf["kind"] == "xc0" and inf["tsl"] > BLUNDER_TSL and self.teacher_q is not None:
                teacher = {"feats": inf["lc0"], "idx": idx}
                self.stats["xc0_blunders"] += 1
            s = None
            if has_policy or teacher is not None:
                s = (inf["x"], idx.astype(np.int16), vals.astype(np.float16),
                     np.asarray(wdl, dtype=np.float32), md, float(ply.get("kl_value") or 0.0),
                     float(ply.get("kl") or 0.0), float(inf["tsl"]), int(np.sign(z)),
                     len(legal), inf["key"], src)
            if not has_policy:
                self.stats["xc0_ply_no_visits"] += 1
            held.append((s, teacher))
            sf_plies.append((inf["fen"], ply["move_played"], flagged))

        first = next((j for j, p in enumerate(sf_plies) if p[2]), len(plies))
        for s, teacher in held[:first]:
            if teacher is not None:
                self.send_teacher(s, teacher)
            elif s is not None:
                self.emit(s)
        if first < len(plies):
            self.stats["sf_games"] += 1
            self.stats["sf_flagged"] += sum(p[2] for p in sf_plies[first:])
            self.hold_game(held[first:], sf_plies[first:])
        self.stats["xc0_games"] += 1
        self.stats["xc0_plies"] += len(plies)


def worker_main(wid, src_ids, work_q, result_q, teacher_q):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    code = 1
    try:
        Worker(wid, src_ids, result_q, teacher_q).run(work_q)
        code = 0
    finally:
        # os._exit skips the queue feeder threads; flush them or the last
        # block is lost. A normal exit can hang on leftover threads.
        for q in (result_q, teacher_q):
            if q is not None:
                q.close()
                q.join_thread()
        os._exit(code)


# teacher (one bt4 forward pass per position, no search)

def teacher_cache():
    """The builder's TRT cache, seeded with the shared cache's bt4 ONNX, engine
    and profile so the shared cache is never rebuilt."""
    import shutil
    src = os.getenv("LC0_DISTILL_TRT_CACHE", "")
    os.makedirs(TEACHER_TRT_CACHE, exist_ok=True)
    if not (src and os.path.isdir(src)):
        return
    for name in os.listdir(src):
        if name.startswith(TEACHER_MODEL) or name.endswith(".timing"):
            a, b = os.path.join(src, name), os.path.join(TEACHER_TRT_CACHE, name)
            if not os.path.exists(b):
                shutil.copy2(a, b)


def teacher_main(req_q, reply_q, stop_ev):
    """Batches worker requests (lc0 planes + legal indices) through bt4 and
    replies with (meta, idx, policy over the legal moves, WDL)."""
    from xerces.lc0.utils import make_lc0_infer, make_lc0_trt_session
    sess = make_lc0_trt_session(os.path.join(TEACHER_TRT_CACHE, f"{TEACHER_MODEL}.onnx"),
                                TEACHER_MODEL, TEACHER_TRT_CACHE, TEACHER_BATCH, 512)
    infer = make_lc0_infer(sess)
    while not stop_ev.is_set():
        try:
            batch = [req_q.get(timeout=0.5)]
        except queue.Empty:
            continue
        while len(batch) < TEACHER_BATCH:
            try:
                batch.append(req_q.get_nowait())
            except queue.Empty:
                break
        logits, wdl = infer((np.stack([r["feats"] for r in batch]),))
        out = []
        for i, r in enumerate(batch):
            lg = logits[i, r["idx"]].astype(np.float64)
            pol = np.exp(lg - lg.max())
            w = wdl[i].astype(np.float64)
            if abs(w.sum() - 1) > 1e-3:
                w = np.exp(w - w.max())
            w = np.clip(w, 0.0, None)
            out.append((r["meta"], r["idx"], pol / pol.sum(), w / w.sum()))
        reply_q.put(out)
    reply_q.close()
    reply_q.join_thread()
    os._exit(0)


class Teacher:
    """Spawns the bt4 process and turns its replies into accepted samples."""

    def __init__(self, ctx, src_id):
        teacher_cache()
        self.req_q = ctx.Queue()
        self.reply_q = ctx.Queue()
        self.stop_ev = ctx.Event()
        self.proc = ctx.Process(target=teacher_main, daemon=True,
                                args=(self.req_q, self.reply_q, self.stop_ev))
        self.proc.start()
        self.src_id = src_id
        self.n_recv = self.n_fail = self.n_batches = 0
        self.lat = deque(maxlen=200)

    def drain(self, out):
        """Replies -> samples appended to out (bypass acceptance)."""
        while True:
            try:
                batch = self.reply_q.get_nowait()
            except queue.Empty:
                return
            self.n_batches += 1
            for meta, idx, pol, wdl in batch:
                self.n_recv += 1
                self.lat.append(time.time() - meta["t_sent"])
                md = meta["md"]
                w = hard_wdl(md) if md else wdl.astype(np.float32)
                out.append((meta["x"], idx.astype(np.int16), pol.astype(np.float16), w, md,
                            0.0, 0.0, 0.0, meta["outcome"], meta["nlegal"], -1, self.src_id))

    def stop(self):
        self.stop_ev.set()
        self.proc.join(timeout=30)
        if self.proc.is_alive():
            self.proc.terminate()


# main: acceptance, buffer, writers

class Acceptor:
    def __init__(self, src_names):
        self.names = src_names
        self.counts = np.zeros(1 << FREQ_BITS, dtype=np.uint16)
        self.warm = {i: ([], []) for i in range(len(src_names))}
        self.p80 = {i: (None, None) for i in range(len(src_names))}
        self.scale = {i: 1.0 for i in range(len(src_names))}
        self.rate = {i: LC0_TARGET_ACCEPT for i in range(len(src_names))}
        self.n_in = Counter()
        self.n_acc = Counter()
        self.n_mates = Counter()

    def bump(self, keys):
        """Saturating uint16 counts; every sighting bumps before the roll."""
        u, c = np.unique(keys, return_counts=True)
        self.counts[u] = np.minimum(self.counts[u].astype(np.int64) + c, 65535)

    def update_p80(self, s, klv, klp):
        """Running p80 per source: the first KL_WARMUP values seed it, then
        each block nudges it toward where 20% of values sit above."""
        if self.p80[s][0] is None:
            wv, wp = self.warm[s]
            wv.extend(klv.tolist())
            wp.extend(klp.tolist())
            if len(wv) >= KL_WARMUP:
                self.p80[s] = (max(np.percentile(wv, 100 * KL_Q), 1e-6),
                               max(np.percentile(wp, 100 * KL_Q), 1e-6))
                self.warm[s] = None
            return
        out = []
        for q, x in zip(self.p80[s], (klv, klp)):
            above = float((x > q).mean())
            lr = KL_Q_LR * len(x) / BLOCK_SIZE
            out.append(max(q * np.exp(lr * (above - (1 - KL_Q)) / (1 - KL_Q)), 1e-6))
        self.p80[s] = tuple(out)

    def accept(self, blk, rng):
        blk["klv"] = np.nan_to_num(blk["klv"], nan=0.0, posinf=0.0, neginf=0.0)
        blk["klp"] = np.nan_to_num(blk["klp"], nan=0.0, posinf=0.0, neginf=0.0)
        src = blk["src"]
        n = len(src)
        p = np.ones(n, dtype=np.float64)
        keys = blk["key"]
        has = keys >= 0
        if has.any():
            self.bump(keys[has])
        freq = np.ones(n, dtype=np.float32)
        freq[has] = FREQ_WEIGHTS[np.searchsorted(FREQ_BOUNDS, self.counts[keys[has]],
                                                 side="left")]
        for s in np.unique(src):
            m = src == s
            s = int(s)
            self.update_p80(s, blk["klv"][m], blk["klp"][m])
            v80, p80 = self.p80[s]
            if v80 is None:
                continue
            klm = np.clip(np.maximum(blk["klv"][m] / v80, blk["klp"][m] / p80),
                          ACCEPT_KL_FLOOR, 1.0)
            draw = np.where(blk["outcome"][m] == 0, ACCEPT_DRAW_P, 1.0)
            ps = np.maximum(ACCEPT_FLOOR, draw * klm)
            # lc0 plies carry TSL 0, so a high-KL lc0 ply takes this too
            ps = np.where((blk["tsl"][m] <= ACCEPT_TSL_GOOD) & (klm >= 1.0), 1.0, ps)
            ps = ps * freq[m]
            if self.names[s].startswith("lc0"):
                ps = np.minimum(1.0, ps * self.scale[s])
            ps = np.where(blk["nlegal"][m] == 1, ACCEPT_ONE_LEGAL_P, ps)
            ps = np.where(blk["md"][m] != 0, np.maximum(ps, ACCEPT_MATE_FLOOR), ps)
            p[m] = ps
        acc = rng.random(n) < p
        for s in np.unique(src):
            m = src == s
            s = int(s)
            self.n_in[s] += int(m.sum())
            self.n_acc[s] += int(acc[m].sum())
            self.n_mates[s] += int((acc[m] & (blk["md"][m] != 0)).sum())
            if self.names[s].startswith("lc0") and self.p80[s][0] is not None:
                w = LC0_RATE_EMA * m.sum() / BLOCK_SIZE
                self.rate[s] += w * (acc[m].mean() - self.rate[s])
                self.scale[s] = float(np.clip(
                    self.scale[s] * (LC0_TARGET_ACCEPT / max(self.rate[s], 0.01)) ** w,
                    0.2, 5.0))
        return acc


class ShuffleBuffer:
    def __init__(self, cap):
        self.cap = cap
        self.x = np.zeros((cap, XC0BPA_WIDTH), dtype=np.uint8)
        self.wdl = np.zeros((cap, 3), dtype=np.float16)
        self.md = np.zeros(cap, dtype=np.int8)
        self.pol = [None] * cap
        self.free = list(range(cap - 1, -1, -1))

    def __len__(self):
        return self.cap - len(self.free)

    def add(self, blk, sel, emit_shard, rng):
        sel = np.flatnonzero(sel)
        off = blk["pol_off"]
        k = 0
        while k < len(sel):
            if not self.free:
                emit_shard(self.draw(SHARD_SIZE, rng))
            take = sel[k:k + len(self.free)]
            slots = np.array([self.free.pop() for _ in range(len(take))])
            self.x[slots] = blk["x"][take]
            self.wdl[slots] = blk["wdl"][take]
            self.md[slots] = blk["md"][take]
            for sl, i in zip(slots.tolist(), take.tolist()):
                self.pol[sl] = (blk["pol_idx"][off[i]:off[i + 1]], blk["pol_val"][off[i]:off[i + 1]])
            k += len(take)

    def draw(self, n, rng):
        used = np.setdiff1d(np.arange(self.cap), np.array(self.free, dtype=np.int64),
                            assume_unique=True) if self.free else np.arange(self.cap)
        n = min(n, len(used))
        pick = rng.choice(used, size=n, replace=False)
        pols = [self.pol[i] for i in pick]
        shard = {
            "x": self.x[pick].copy(), "wdl": self.wdl[pick].copy(), "md": self.md[pick].copy(),
            "pol_off": np.concatenate([[0], np.cumsum([len(a) for a, _ in pols])]).astype(np.int32),
            "pol_idx": np.concatenate([a for a, _ in pols]).astype(np.int16),
            "pol_val": np.concatenate([b for _, b in pols]).astype(np.float16),
        }
        for i in pick.tolist():
            self.pol[i] = None
        self.free.extend(pick.tolist())
        return shard


def writer_main(q, out_dir, stats, lock):
    while True:
        shard = q.get()
        if shard is None:
            return
        nbytes = write_shard(shard, new_shard_path(out_dir))
        with lock:
            stats["shards"] += 1
            stats["written"] += len(shard["md"])
            stats["bytes"] += nbytes


def fmt_t(s):
    s = int(s)
    return f"{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xc0", nargs="*", default=XC0_SOURCES, help="xc0 run tags")
    ap.add_argument("--lc0", nargs="*", default=LC0_SOURCES, help="lc0 batch dirs or tars")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=N_WORKERS)
    ap.add_argument("--per-source", type=int, default=0,
                    help="random games per source (0 = all); for testing")
    ap.add_argument("--per-lc0", type=int, default=None,
                    help="random games per lc0 batch (default: --per-source)")
    ap.add_argument("--no-teacher", action="store_true")
    ap.add_argument("--buffer", type=int, default=BUFFER_CAP)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    prng = random.Random(args.seed)
    ctx = mp.get_context("spawn")

    names = [lc0_tag(p) for p in args.lc0] + (["xc0"] if args.xc0 else []) + [TEACHER_SOURCE]
    src_ids = {n: i for i, n in enumerate(names)}
    gstats = Counter()

    print(f"[main] sources: {names}", flush=True)
    iters, totals = [], {}
    for p in args.lc0:
        tag = lc0_tag(p)
        it = tagged(lc0_items(p), tag)
        n_lc0 = args.per_source if args.per_lc0 is None else args.per_lc0
        if n_lc0:
            it = sampled(it, n_lc0, prng)
            totals[tag] = n_lc0
        iters.append(it)
    for tag in args.xc0:
        t0 = time.time()
        an = RunAnalysis(tag)
        print(f"[main] {tag}: analysis for {len(an.slices):,} games in {time.time() - t0:.1f}s",
              flush=True)
        it = tagged(xc0_items(tag, an, gstats), "xc0")
        if args.per_source:
            it = sampled(it, args.per_source, prng)
            totals[tag] = args.per_source
        iters.append(it)
    n_total = sum(totals.values()) if totals else None
    counted = {"n": None}

    def count_games():
        n = sum(1 for p in args.lc0 for _ in lc0_items(p))
        for tag in args.xc0:
            with open(os.path.join(SP_DIR, tag, "game_index.json")) as f:
                n += sum(1 for _ in f)
        counted["n"] = n

    if n_total is None:
        threading.Thread(target=count_games, daemon=True).start()

    teacher = None
    teacher_q = None
    if args.xc0 and not args.no_teacher:
        teacher = Teacher(ctx, src_ids[TEACHER_SOURCE])
        teacher_q = teacher.req_q

    work_q = ctx.Queue(maxsize=args.workers * 2)
    result_q = ctx.Queue(maxsize=args.workers * 4)
    procs = [ctx.Process(target=worker_main, args=(w, src_ids, work_q, result_q, teacher_q))
             for w in range(args.workers)]
    for pr in procs:
        pr.start()

    disp = {"bundles": 0, "games": 0, "done": False}

    def dispatcher():
        for bundle in round_robin(iters, BUNDLE_SIZE):
            work_q.put(bundle)
            disp["bundles"] += 1
            disp["games"] += len(bundle)
        for _ in procs:
            work_q.put(None)
        disp["done"] = True

    threading.Thread(target=dispatcher, daemon=True).start()

    wstats = {}
    write_q = queue.Queue(maxsize=N_WRITERS * 2)
    wlock = threading.Lock()
    out_stats = Counter()
    writers = [threading.Thread(target=writer_main, args=(write_q, args.out_dir, out_stats, wlock),
                                daemon=True) for _ in range(N_WRITERS)]
    for t in writers:
        t.start()

    acc = Acceptor(names)
    buf = ShuffleBuffer(args.buffer)
    teacher_out = []
    t_start = time.time()
    last = t_start
    finished = set()
    hist_acc = deque(maxlen=20)
    teacher_seen = [0, time.time()]
    workers_done_at = None

    def emit_shard(shard):
        write_q.put(shard)

    def report(final=False):
        el = time.time() - t_start
        tot = Counter()
        for st in wstats.values():
            tot.update(st)
        games = tot["lc0_games"] + tot["xc0_games"]
        n_in = sum(acc.n_in.values())
        n_ac = sum(acc.n_acc.values())
        rate = (hist_acc[-1][1] - hist_acc[0][1]) / max(hist_acc[-1][0] - hist_acc[0][0], 1e-6) \
            if len(hist_acc) > 1 else n_ac / max(el, 1e-6)
        eta = "n/a"
        if n_total is None and counted["n"] is not None:
            total = counted["n"] - gstats["xc0_game_filtered"]
        else:
            total = n_total
        if total and games:
            eta = fmt_t(el / games * max(total - games, 0))
        print(f"\n=== pretrain build [{fmt_t(el)}] {'FINAL' if final else ''} ===", flush=True)
        print(f"  games {games:,}/{total or '?'} (dispatched {disp['games']:,})  "
              f"positions in {n_in:,}  accepted {n_ac:,} ({n_ac / max(n_in, 1):.1%})  "
              f"acc/s {rate:,.0f}  in/s {n_in / max(el, 1e-6):,.0f}  ETA {eta}", flush=True)
        print(f"  buffer {len(buf):,}/{buf.cap:,}  shards {out_stats['shards']:,} "
              f"({out_stats['written']:,} pos, {out_stats['bytes'] / 1e6:,.0f} MB)  "
              f"write_q {write_q.qsize()}  work_q {work_q.qsize()}", flush=True)
        print(f"  {'source':<22}{'in':>11}{'acc':>11}{'rate':>7}{'mates':>8}"
              f"{'KLv p80':>9}{'KLp p80':>9}{'scale':>7}", flush=True)
        for i, nm in enumerate(names):
            if not acc.n_in[i]:
                continue
            v, p = acc.p80[i]
            print(f"  {nm:<22}{acc.n_in[i]:>11,}{acc.n_acc[i]:>11,}"
                  f"{acc.n_acc[i] / acc.n_in[i]:>7.1%}{acc.n_mates[i]:>8,}"
                  f"{(f'{v:.3f}' if v else '-'):>9}{(f'{p:.3f}' if p else '-'):>9}"
                  f"{acc.scale[i]:>7.2f}", flush=True)
        busy = sum(tot[k] for k in ("lc0_busy_s", "xc0_busy_s"))
        wd = max(el * len(procs), 1e-6)
        print(f"  workers: busy {busy / wd:.0%}  idle(wait work) {tot['idle_s'] / wd:.0%}  "
              f"replay waiting on SF {tot['sf_wait_s'] / wd:.0%}", flush=True)
        n_sf = tot["sf_checks"]
        print(f"  SF: checks {n_sf:,} ({n_sf / max(el, 1e-6):.1f}/s, "
              f"{tot['sf_busy_s'] / max(n_sf, 1) * 1000:.0f} ms avg)  busy {tot['sf_busy_s'] / wd:.0%}  "
              f"flagged plies {tot['sf_flagged']:,}  mates {tot['sf_mates']:,} "
              f"(check hit rate {(tot['sf_mates'] - tot['sf_pv_plies']) / max(n_sf, 1):.0%}, via PV {tot['sf_pv_plies']:,})  "
              f"backlog: games {tot['sf_pending']:,} / plies held {tot['sf_pending_plies']:,} / "
              f"engine queue {tot['sf_queue']:,}", flush=True)
        drops = {k: v for k, v in tot.items() if "drop" in k or "skip" in k or "error" in k
                 or "filtered" in k or "no_visits" in k or "from_cpl" in k or "zero_policy" in k or "clamped" in k}
        drops.update({k: v for k, v in gstats.items()})
        print(f"  lc0 games {tot['lc0_games']:,} plies {tot['lc0_plies']:,} mates {tot['lc0_mates']:,} | "
              f"xc0 games {tot['xc0_games']:,} plies {tot['xc0_plies']:,} | drops {drops}", flush=True)
        if teacher is not None:
            sent = tot["teacher_sent"]
            infl = sent - teacher.n_recv
            lat = np.mean(teacher.lat) if teacher.lat else 0.0
            fill = teacher.n_recv / max(teacher.n_batches, 1)
            print(f"  teacher ({TEACHER_MODEL}): sent {sent:,}  recv {teacher.n_recv:,}  "
                  f"backlog {infl:,}  latency {lat:.2f}s  "
                  f"rate {teacher.n_recv / max(el, 1e-6):.1f}/s  "
                  f"avg batch {fill:.0f}/{TEACHER_BATCH}", flush=True)

    while True:
        try:
            msg = result_q.get(timeout=0.5)
        except queue.Empty:
            msg = None
        if msg is not None:
            _, wid, blk, st, final = msg
            wstats[wid] = st
            if final:
                finished.add(wid)
            if blk is not None:
                sel = acc.accept(blk, rng)
                buf.add(blk, sel, emit_shard, rng)
        if teacher is not None:
            teacher.drain(teacher_out)
            if len(teacher_out) >= 256 or (teacher_out and len(finished) == len(procs)):
                s = teacher_out
                teacher_out = []
                blk = {
                    "x": np.stack([a[0] for a in s]),
                    "pol_off": np.concatenate([[0], np.cumsum([len(a[1]) for a in s])]).astype(np.int32),
                    "pol_idx": np.concatenate([a[1] for a in s]),
                    "pol_val": np.concatenate([a[2] for a in s]),
                    "wdl": np.stack([a[3] for a in s]).astype(np.float16),
                    "md": np.array([a[4] for a in s], dtype=np.int8),
                }
                tid = src_ids[TEACHER_SOURCE]
                acc.n_in[tid] += len(s)
                acc.n_acc[tid] += len(s)
                acc.n_mates[tid] += int((blk["md"] != 0).sum())
                buf.add(blk, np.ones(len(s), dtype=bool), emit_shard, rng)
        now = time.time()
        hist_acc.append((now, sum(acc.n_acc.values())))
        if now - last >= REPORT_S:
            last = now
            report()
        for i, pr in enumerate(procs):
            if i not in finished and not pr.is_alive() and result_q.empty():
                print(f"[main] worker {i} exited without finishing (code {pr.exitcode})",
                      flush=True)
                finished.add(i)
        if len(finished) == len(procs) and result_q.empty():
            if teacher is None:
                break
            if workers_done_at is None:
                workers_done_at = now
                teacher_seen[1] = now
            sent = sum(st.get("teacher_sent", 0) for st in wstats.values())
            if teacher.n_recv >= sent and not teacher_out:
                break
            if teacher.n_recv != teacher_seen[0]:
                teacher_seen[:] = [teacher.n_recv, now]
            elif now - teacher_seen[1] > TEACHER_TIMEOUT_S:
                print(f"[main] teacher silent {TEACHER_TIMEOUT_S}s with "
                      f"{sent - teacher.n_recv} in flight; finishing without them", flush=True)
                break

    while len(buf):
        emit_shard(buf.draw(SHARD_SIZE, rng))
    for _ in writers:
        write_q.put(None)
    for t in writers:
        t.join()
    for pr in procs:
        pr.join(timeout=10)
        if pr.is_alive():
            pr.terminate()
    if teacher is not None:
        teacher.stop()
    report(final=True)
    os._exit(0)


if __name__ == "__main__":
    mp.freeze_support()
    main()
