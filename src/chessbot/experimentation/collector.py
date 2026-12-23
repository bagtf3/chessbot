"""Search-controller training-data collector.

One corpus position is one trajectory: one tree, searched without noise
under the elo_test-style search and controller params, with every check-in
recorded in the compiled v3 feature layout (see search_controller_model.md).

Each search stops the way live selfplay does: the loaded controller (e.g.
the 59-feature model) plus the sims schedule, rebuilds, and extensions.
Once the search finishes, the tree is released and one restricted MultiPV
Stockfish search scores the baseline, every check-in leader, and the final
leader, producing two per-check-in targets:
- stability: the check-in leader is in xc0's equivalence set (visits within
  5%, Q within 0.02) of the final leader;
- quality: the check-in leader is SF-equivalent to SF's best.
"""
import itertools
import json
import multiprocessing as mp
import os
import pickle
import queue
import random
import subprocess
import sys
import threading
import time
import zlib
from collections import Counter

import chess
import chess.engine
import numpy as np
import pandas as pd
import yaml
from pyfastchess import (
    BOARD_FEATURE_NAMES, CHECK_IN_FEATURE_NAMES, CTRL_FEATURE_VERSION,
    NN_FEATURE_NAMES, MCTSForest, load_search_controller,
    raw_cache_bulk_insert_np)

from chessbot import CTRL_MODEL, SF_LOC
from chessbot.config import Config
from chessbot.ctrl_data import (
    EXPERT_RULE, SCHEMA_VERSION, XC0_EQUIV_RULE, Output, build_targets,
    expert_set, iter_shard, read_shard_ids, restricted_infos, shard_paths,
    xc0_equiv_set)
from chessbot.effort_scale import bin_key
from chessbot.experimentation.corpus import CORPUS_DIR
from chessbot.experimentation.runner import (
    SfEval, Unpickler, is_equiv, position_boards, sf_eval_from_score,
    start_server)
from chessbot.mcts_utils import PROVEN_STOPS, MCTSTree, micro_batch_for
from chessbot.utils import compact_count, compact_span

FEATURE_VERSION = CTRL_FEATURE_VERSION
CONTINUATION_POLICY = "none"
COLLECTIONS_DIR = r"D:\Data\chessbot_data\experiments\collections"
# every collection's search params, over Config defaults
SEARCH_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "ctrl_search.yaml")
# collection yaml keys outside DEFAULTS; model is a dir holding model.json
# (onnx file name and encoding_type) beside the onnx and its TRT engine cache
RUN_KEYS = ("name", "model", "corpus", "resume")
# deepest SF eval per (full FEN, move) across every collection
SF_CACHE = os.path.join(COLLECTIONS_DIR, "sf_cache.pkl")
POS_FIELDS = ["init_fen", "uci_path", "fen", "short_fen", "best_move",
              "best_cp", "played_move", "played_cp", "cpl_depth", "game_id",
              "abs_ply", "parentQ_white", "parent_p_draw", "run_tag", "stratum"]
WORKER_TELEMETRY_S = 5.0
STATUS_EVERY = 100

DEFAULTS = {
    "check_every": 100,
    # how the corpus picked its positions: close, random or hard; rows from the
    # corpus "random" stratum are tagged random regardless
    "position_selection": None,
    "limit": None,                 # sample this many corpus positions
    # SF depth per worker, steered by its eval backlog with hysteresis:
    # over high -> min; over mid -> at most min + 1; under mid -> at least
    # min + 1; under low -> max. New trajectories take the depth
    # current when they start.
    "teacher_depth": 17,
    "teacher_depth_min": 16,
    "teacher_depth_max": 18,
    "teacher_backlog_low": 10,
    "teacher_backlog_mid": 50,
    "teacher_backlog_high": 100,
    "sf_engines": 2,               # SF engines per worker
    "sf_hash": 512,                # MB per engine
    # corpus rows' own SF evals at this depth or deeper seed the teacher
    "corpus_eval_min_depth": 17,
    "xc0_equiv_visits": 0.05,      # share of the winner's visits
    "xc0_equiv_q": 0.02,
    "xc0_equiv_window": 3,         # check-ins whose leaders are candidates
    "shard_size": 5000,
    "max_live": 256,               # searching trajectories per worker
    "max_trees": None,             # searching trees cap; None: 2 * max_live
    "chunk_size": 64,
    "n_workers": 3,
    "server_threads": 2,
    "seed": 1,
}


def next_teacher_depth(depth, backlog, coll):
    """The worker's teacher depth after seeing backlog (see DEFAULTS)."""
    lo, hi = coll["teacher_depth_min"], coll["teacher_depth_max"]
    mid = lo + 1
    if backlog > coll["teacher_backlog_high"]:
        return lo
    if backlog > coll["teacher_backlog_mid"]:
        return min(depth, mid)
    if backlog < coll["teacher_backlog_low"]:
        return hi
    if backlog < coll["teacher_backlog_mid"]:
        return max(depth, mid)
    return depth


def eval_depth(val):
    """Depth of a cached eval: an SfEval, or a baseline (uci, SfEval)."""
    return (val[1] if isinstance(val, tuple) and not isinstance(val, SfEval) else val).depth


def keep_deepest(cache, key, val):
    """Store val under key unless the cache already holds one as deep.
    Returns True when it was stored."""
    have = cache.get(key)
    if have is not None and eval_depth(have) >= eval_depth(val):
        return False
    cache[key] = val
    return True


def read_eval_log(path, cache):
    """Fold an eval log ((fen, uci or None), value) stream into cache,
    deepest kept. A partial record left by a crash ends the read."""
    with open(path, "rb") as f:
        while True:
            try:
                key, val = Unpickler(f).load()
            except (EOFError, pickle.UnpicklingError):
                return
            keep_deepest(cache, key, val)


def load_sf_cache():
    if not os.path.exists(SF_CACHE):
        return {}
    with open(SF_CACHE, "rb") as f:
        return Unpickler(f).load()


def sync_sf_cache():
    """Fold every collection's per-worker eval logs into the shared SF
    cache, deepest eval per (full FEN, move) kept, and save it. Returns its
    size."""
    cache = load_sf_cache()
    for run in os.listdir(COLLECTIONS_DIR):
        run_dir = os.path.join(COLLECTIONS_DIR, run)
        if os.path.isdir(run_dir):
            for f in os.listdir(run_dir):
                if f.startswith("sf_evals_") and f.endswith(".pkl"):
                    read_eval_log(os.path.join(run_dir, f), cache)
    tmp = SF_CACHE + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, SF_CACHE)
    return len(cache)


class Teacher:
    """SF teacher for one worker: n engines on threads. Each position is
    pinned to one engine, so all of its searches share that engine's TT.

    Urgent requests (baselines, stage approvals) are singletons on their
    engine's queue. Other requests (check-in leaders) are stowed in a bundle
    per position; an engine with no urgent work takes one of its bundles and
    scores all its moves in one MultiPV search restricted to them, preferring
    the position it just searched (warm TT), then flushed bundles (search
    over, labels awaited), then the oldest.

    evals holds the deepest eval per (full FEN, move), seeded from the
    shared cache; a lookup takes any eval at the asked depth or deeper.
    baseline(key, depth): (best uci, SfEval) from an unrestricted search.
    move(key, uci, depth): SfEval of the search restricted to that move.
    Every value is side-to-move POV, as SfEval documents. New evals are
    appended to log_path as they land."""

    def __init__(self, sf_config, n_engines, seed=None, log_path=None, hash_mb=None):
        self.queues = [queue.Queue() for _ in range(n_engines)]
        self.res_q = queue.Queue()
        self.stop_ev = threading.Event()
        self.evals = dict(seed or {})   # (key, uci or None) -> SfEval or (uci, SfEval)
        self.pending = {}               # (key, uci, depth) -> urgent
        self.bundles = {}               # (key, depth) -> stowed non-urgent moves
        self.lock = threading.Lock()
        self.n_evals = 0
        self.err = None
        self.log = open(log_path, "ab") if log_path else None
        self.seq = itertools.count()
        config = dict(sf_config, **({"Hash": hash_mb} if hash_mb else {}))
        self.threads = [threading.Thread(target=self.run, args=(config, i), daemon=True)
                        for i in range(n_engines)]
        for t in self.threads:
            t.start()

    def engine_of(self, key):
        return zlib.crc32(key.encode()) % len(self.queues)

    def backlog(self):
        return len(self.pending)

    def lookup(self, key, uci, depth):
        val = self.evals.get((key, uci))
        return val if val is not None and eval_depth(val) >= depth else None

    def seed_corpus(self, key, pos, min_depth):
        """The corpus row's own SF evals, when cpl_depth reaches min_depth:
        its best move as the baseline and its played move. Kept only where
        nothing as deep is held, and never logged to the shared cache."""
        d = pos.get("cpl_depth")
        if d is None or not np.isfinite(d) or d < min_depth:
            return
        d = int(d)
        if isinstance(pos.get("best_move"), str) and np.isfinite(pos.get("best_cp", np.nan)):
            keep_deepest(self.evals, (key, None),
                         (pos["best_move"], SfEval(cp_stm=int(pos["best_cp"]), mate_stm=None,
                                                   depth=d, source="corpus")))
        if (isinstance(pos.get("played_move"), str)
                and np.isfinite(pos.get("played_cp", np.nan))):
            keep_deepest(self.evals, (key, pos["played_move"]),
                         SfEval(cp_stm=int(pos["played_cp"]), mate_stm=None, depth=d,
                                source="corpus"))

    def request(self, key, board, uci, depth, urgent=False):
        k = (key, uci, depth)
        if (self.lookup(key, uci, depth) is not None or self.pending.get(k, False)
                or (k in self.pending and not urgent)):
            return
        self.pending[k] = urgent
        if urgent:
            self.queues[self.engine_of(key)].put((k, board.copy(stack=True)))
            return
        with self.lock:
            b = self.bundles.get((key, depth))
            if b is None:
                b = self.bundles[(key, depth)] = {
                    "board": board.copy(stack=True), "moves": set(), "flushed": False,
                    "seq": next(self.seq)}
            b["moves"].add(uci)

    def flush(self, key, depth):
        """The search is over: its labels are now waited on."""
        with self.lock:
            b = self.bundles.get((key, depth))
            if b is not None:
                b["flushed"] = True

    def take_bundle(self, engine, last_key):
        with self.lock:
            mine = [bk for bk in self.bundles if self.engine_of(bk[0]) == engine]
            if not mine:
                return None
            bk = min(mine, key=lambda bk: (bk[0] != last_key,
                                           not self.bundles[bk]["flushed"],
                                           self.bundles[bk]["seq"]))
            return bk, self.bundles.pop(bk)

    def baseline(self, key, depth):
        return self.lookup(key, None, depth)

    def move(self, key, uci, depth):
        return self.lookup(key, uci, depth)

    def drain(self):
        while True:
            try:
                k, val = self.res_q.get_nowait()
            except queue.Empty:
                return
            if k == "__error__":
                raise RuntimeError("[collect] SF teacher failed") from self.err
            key, uci, _ = k
            if keep_deepest(self.evals, (key, uci), val):
                self.n_evals += 1
                if self.log is not None:
                    pickle.dump(((key, uci), val), self.log,
                                protocol=pickle.HIGHEST_PROTOCOL)
                    self.log.flush()
            self.pending.pop(k, None)

    def close(self):
        self.stop_ev.set()
        for t in self.threads:
            t.join()
        if self.log is not None:
            self.log.close()

    def run(self, sf_config, engine):
        eng = chess.engine.SimpleEngine.popen_uci(SF_LOC, timeout=60)
        eng.configure(sf_config)
        last_key = None
        try:
            while not self.stop_ev.is_set():
                try:
                    k, board = self.queues[engine].get(timeout=0.01)
                except queue.Empty:
                    job = self.take_bundle(engine, last_key)
                    if job is None:
                        continue
                    (last_key, depth), b = job
                    self.run_bundle(eng, last_key, depth, b)
                    continue
                last_key = k[0]
                self.res_q.put((k, self.search(eng, board, k[1], k[2])))
        except Exception as e:
            self.err = e
            self.res_q.put(("__error__", None))
        finally:
            eng.quit()

    @staticmethod
    def search(eng, board, uci, depth):
        """Values are stored at the asked depth: SF reports less when it stops
        early on a forced line, and that must still satisfy the ask."""
        if uci is None:
            info = eng.analyse(board, chess.engine.Limit(depth=depth))
            return info["pv"][0].uci(), sf_eval_from_score(info["score"], depth)
        info = eng.analyse(board, chess.engine.Limit(depth=depth),
                           root_moves=[chess.Move.from_uci(uci)])
        return sf_eval_from_score(info["score"], depth)

    def run_bundle(self, eng, key, depth, b):
        """A baseline in the bundle runs first; its moves then share one
        MultiPV search restricted to them, which at a fixed depth scores
        every line exactly. A move MultiPV does not report runs alone."""
        board, moves = b["board"], b["moves"]
        if None in moves:
            self.res_q.put(((key, None, depth), self.search(eng, board, None, depth)))
        ucis = sorted(m for m in moves
                      if m is not None and self.lookup(key, m, depth) is None)
        infos = restricted_infos(eng, board, ucis, chess.engine.Limit(depth=depth))
        for uci, info in infos.items():
            self.res_q.put(((key, uci, depth), sf_eval_from_score(info["score"], depth)))


class Trajectory:
    """One position's search under live controller + sims schedule, from its
    first check-in to its stop, followed by one restricted MultiPV SF bundle
    for quality labels. state: searching -> labelling -> finished."""

    def __init__(self, spec, cfg, coll, teacher, forest, depth=None):
        self.spec = spec
        self.coll = coll
        self.cfg = cfg
        self.teacher = teacher
        self.forest = forest
        self.pos = pos = spec["pos"]
        self.tid = spec["trajectory_id"]
        # teacher evals key on the full FEN: counters change SF's answer
        self.key = pos["fen"]
        self.interval = coll["check_every"]
        self.t0 = time.time()
        self.fb, self.cb = position_boards(pos)

        self.tree = MCTSTree(self.fb.clone(), cfg)
        scale = float(self.tree.effort_lut.get(spec["effort_bin"], 1.0))
        mp_ = self.tree.move_params(scale)
        self.min_decision = mp_["ctrl_min_stop"]
        self.ceiling = mp_["sims_max"]
        self.initial_ceiling = self.ceiling
        self.c_puct = mp_["c_puct"]
        self.tree.set_params(**mp_, checkin_break=True,
                             ctrl_record=bool(cfg.ctrl_enable))
        self.tree.reset_early_stop()
        forest.add_tree(self.tree)

        # the asked depth; any eval at it or deeper satisfies it, so a deep
        # cached or corpus baseline is used as is
        self.depth = depth or coll["teacher_depth"]
        teacher.seed_corpus(self.key, pos, coll["corpus_eval_min_depth"])
        self.moves = sorted(self.fb.legal_moves())
        self.col = {m: i for i, m in enumerate(self.moves)}

        self.state = "searching"
        self.boundary = self.interval
        self.context = None
        self.snaps = {}
        self.rows = []
        self.stages = [{"stage_id": 0, "start_sims": self.interval,
                        "ceiling": self.initial_ceiling, "reference": None,
                        "approved": None, "expert": None}]
        self.continuation = None
        self.end_reason = None

    def root_n(self):
        return int(self.tree.root().N)

    def snapshot_children(self, root_n):
        """Record per-move visit/Q arrays at root_n without touching C++'s
        controller check-in state (features come from get_ctrl_record)."""
        root = self.tree.root()
        details = self.tree.root_child_details()
        flip = 1.0 if self.fb.white_to_move() else -1.0
        n_arr = np.zeros(len(self.moves), np.int32)
        d_arr = np.zeros(len(self.moves), np.int32)
        q_arr = np.zeros(len(self.moves), np.float32)
        for cd in details:
            i = self.col[cd.uci]
            n_arr[i], d_arr[i], q_arr[i] = cd.N, cd.n_done, flip * cd.Q
        self.snaps[root_n] = {
            "n_done": int(root.n_done),
            "move": details[0].uci,
            "child_n": n_arr,
            "child_n_done": d_arr,
            "child_q": q_arr,
        }

    def step(self, max_new):
        """One bounded collect: never past the next check-in boundary, so
        cache-hit and terminal runs stop there too. Returns CollectResults,
        or None when this trajectory is not searching."""
        if self.state != "searching":
            return None
        left = self.boundary - self.root_n()
        a = max(1, min(max_new, left))
        res = self.tree.collect_many_leaves(a, left - a + 1)
        n = self.root_n()
        stop_reason = self.tree.es_stop_reason
        if stop_reason == "rebuild":
            # Drop pre-rebuild check-ins: C++ rebuild_root() also clears its
            # ctrl_record rows, keeping root_visits strictly monotonic.
            self.tree.rebuild_root()
            self.boundary = self.interval
            self.snaps.clear()
            return res
        if n > self.boundary:
            raise RuntimeError(f"[collect] {self.tid}: root N {n} passed check-in "
                               f"{self.boundary}")
        if n == self.boundary:
            self.snapshot_children(n)
            self.boundary += self.interval
        sims_max = int(self.tree.get_params("sims_max")["sims_max"])
        if stop_reason or n >= sims_max:
            self.finish_search(stop_reason or "ceiling", n)
        return res

    def finish_search(self, reason, root_n):
        root = self.tree.root()
        # a proven mate is set aside unlabelled in skipped_w<id>.jsonl
        if reason in PROVEN_STOPS or (root.lo == root.hi and root.lo != 0):
            self.end_reason = reason
            self.final_sims = root_n
            self.forest.pop_tree(self.tree)
            self.tree = None
            self.state = "skipped"
            return
        details = self.tree.root_child_details()
        winner = details[0].uci
        # Pull exact features/context/leaders seen by the C++ controller so we
        # never double-advance C++'s check-in state.
        ctrl_rec = self.tree.get_ctrl_record() if self.cfg.ctrl_enable else None
        if ctrl_rec is not None and len(ctrl_rec["root_n"]) > 0:
            self.context = np.asarray(ctrl_rec["context"], np.float32)
            feats = np.asarray(ctrl_rec["features"], np.float32)
            for i, rn in enumerate(ctrl_rec["root_n"]):
                rn_int = int(rn)
                snap = self.snaps.get(rn_int)
                if snap is None:
                    self.snapshot_children(rn_int)
                    snap = self.snaps[rn_int]
                leader = ctrl_rec["leader"][i] or snap["move"]
                self.rows.append({
                    "features": feats[i],
                    "root_n": rn_int,
                    "n_done": snap["n_done"],
                    "move": leader,
                    "stage_id": 0,
                    "child_n": snap["child_n"],
                    "child_n_done": snap["child_n_done"],
                    "child_q": snap["child_q"],
                })
        else:
            # Stopped before the first 100-sim check-in (e.g. fast proven root)
            # or ctrl_enable=False: record one check-in directly.
            self.context = np.asarray(self.tree.search_context_features(), np.float32)
            feats0 = np.asarray(self.tree.search_check_in_features(), np.float32)
            if root_n not in self.snaps:
                self.snapshot_children(root_n)
            snap = self.snaps[root_n]
            self.rows.append({
                "features": feats0,
                "root_n": root_n,
                "n_done": snap["n_done"],
                "move": winner,
                "stage_id": 0,
                "child_n": snap["child_n"],
                "child_n_done": snap["child_n_done"],
                "child_q": snap["child_q"],
            })

        window = self.coll["xc0_equiv_window"]
        recent = [r["move"] for r in self.rows[-window:]]
        flip = 1.0 if self.fb.white_to_move() else -1.0
        stats = {cd.uci: (cd.N, cd.n_done, flip * cd.Q) for cd in details}
        stage = self.stages[0]
        stage["final_ceiling"] = int(self.tree.get_params("sims_max")["sims_max"])
        stage["reference"] = {
            "checkin": len(self.rows) - 1, "sims": root_n,
            "how": reason, "winner": winner,
            "recent_leaders": recent,
            "children": {m: stats[m] for m in self.moves if m in stats},
            "xc0_set": xc0_equiv_set(winner, recent, stats,
                                     self.coll["xc0_equiv_visits"],
                                     self.coll["xc0_equiv_q"]),
        }
        # Queue baseline + every check-in leader + final leader into one
        # restricted MultiPV bundle, then flush and release the tree.
        self.teacher.request(self.key, self.cb, None, self.depth, urgent=False)
        for m in sorted({r["move"] for r in self.rows} | {winner}):
            self.teacher.request(self.key, self.cb, m, self.depth, urgent=False)
        self.end_search(reason)

    def poll(self):
        """Advance on teacher evals that have landed."""
        if self.state == "labelling" and self.labels_ready():
            self.state = "finished"

    def end_search(self, reason):
        self.end_reason = reason
        self.teacher.flush(self.key, self.depth)
        self.final_sims = self.root_n()
        self.forest.pop_tree(self.tree)
        self.tree = None
        self.state = "labelling"

    def labels_ready(self):
        if self.teacher.baseline(self.key, self.depth) is None:
            return False
        return all(self.teacher.move(self.key, m, self.depth) is not None
                   for m in {r["move"] for r in self.rows})

    def record(self):
        base = self.teacher.baseline(self.key, self.depth)
        cands = sorted({r["move"] for r in self.rows})
        evals = {m: self.teacher.move(self.key, m, self.depth) for m in cands}
        evals = {m: ev for m, ev in evals.items() if ev is not None}
        expert = expert_set(base, evals) if base is not None else set()
        moves = [r["move"] for r in self.rows]
        stage_ids = np.array([r["stage_id"] for r in self.rows], np.int32)
        stage_sets = [s["reference"]["xc0_set"] if s["reference"] else None
                      for s in self.stages]
        targets, valid = build_targets(moves, stage_ids, stage_sets, expert,
                                       set(evals) if base is not None else set())
        pos = self.pos
        return {
            "schema_version": SCHEMA_VERSION,
            "trajectory_id": self.tid,
            "position_group_id": self.spec["position_group_id"],
            "effort_bin": self.spec["effort_bin"],
            "position_selection_id": self.spec["position_selection_id"],
            "position": {k: pos[k] for k in POS_FIELDS},
            "moves": self.moves,
            "context": self.context,
            "checkins": np.stack([r["features"] for r in self.rows]),
            "root_visits": np.array([r["root_n"] for r in self.rows], np.int32),
            "completed_backups": np.array([r["n_done"] for r in self.rows], np.int32),
            "checkpoint_move": moves,
            "stage_id": stage_ids,
            "child_n": np.stack([r["child_n"] for r in self.rows]),
            "child_n_done": np.stack([r["child_n_done"] for r in self.rows]),
            "child_q": np.stack([r["child_q"] for r in self.rows]),
            "targets": targets,
            "target_valid": valid,
            "stages": self.stages,
            "continuation": self.continuation,
            "end_reason": self.end_reason,
            "final_sims": self.final_sims,
            "teacher": {"depth": self.depth, "rule": EXPERT_RULE,
                        "baseline_move": base[0] if base else None,
                        "baseline": base[1] if base else None, "evals": evals,
                        "expert_set": sorted(expert)},
            "xc0_equiv_rule": XC0_EQUIV_RULE,
            "search": {"c_puct": self.c_puct, "min_decision": int(self.min_decision),
                       "initial_ceiling": self.initial_ceiling},
            "wall_s": time.time() - self.t0,
        }


def worker_main(wid, cfg, coll, remote, job_q, res_q, out_dir):
    """Process target. Searching trajectories count toward max_live; ones
    waiting only on teacher labels have released their trees and do not,
    so the GPU stays fed while SF catches up. Records go straight to this
    worker's shards; the main process only gets their summaries."""
    from chessbot.infer_server import make_remote_infer
    if cfg.ctrl_enable and CTRL_MODEL:
        load_search_controller(CTRL_MODEL)
    infer = make_remote_infer(remote)
    out = Output(out_dir, coll["shard_size"], f"w{wid}")
    macro = cfg.macro_batch
    forest = MCTSForest()
    enc = cfg.encoding_type
    if enc == "xc0-bpa":
        batch_encoder = forest.get_all_leaf_rows
    elif enc == "xc0h":
        batch_encoder = forest.get_all_history_tokens
    elif enc == "lc0":
        batch_encoder = forest.get_all_lc0_features
    else:
        batch_encoder = forest.get_all_encoded
    teacher = Teacher(cfg.sf_config, coll["sf_engines"], seed=load_sf_cache(),
                      log_path=os.path.join(out_dir, f"sf_evals_w{wid}.pkl"),
                      hash_mb=coll["sf_hash"])
    live, labelling = [], []
    depth = coll["teacher_depth"]
    no_more = False
    tel = Counter()
    tel_t0 = time.time()
    try:
        while True:
            # refill on searching count, so trajectories paused on SF never
            # take search slots; max_trees bounds the trees kept alive
            searching = sum(t.state == "searching" for t in live)
            while (not no_more
                   and searching + coll["chunk_size"] <= coll["max_live"]
                   and len(live) + coll["chunk_size"] <= coll["max_trees"]):
                try:
                    chunk = job_q.get_nowait()
                except queue.Empty:
                    break
                if chunk is None:
                    no_more = True
                    break
                live += [Trajectory(spec, cfg, coll, teacher, forest, depth)
                         for spec in chunk]
                searching += len(chunk)
            if not live and not labelling:
                if no_more:
                    break
                time.sleep(0.05)
                continue

            teacher.drain()
            depth = next_teacher_depth(depth, teacher.backlog(), coll)
            for tr in live + labelling:
                tr.poll()

            forest.resolve_all_inflight()
            filled = 0
            for tr in live:
                if tr.state != "searching":
                    continue
                res = tr.step(min(micro_batch_for(tr.tree, cfg), macro - filled))
                if res is None:
                    continue
                filled += res.count_new
                tel["new"] += res.count_new
                tel["cached"] += res.count_cached
                tel["terminal"] += res.count_terminal
                if filled >= macro:
                    break

            keys_np, enc_np = batch_encoder()
            for i in range(0, len(keys_np), macro):
                out_nn = infer((enc_np[i:i + macro],))
                if len(out_nn) == 3:
                    pol, wdl, mch = out_nn
                else:
                    pol, wdl = out_nn
                    mch = None
                raw_cache_bulk_insert_np(keys_np[i:i + macro], wdl, pol, mch)
                tel["batches"] += 1
                tel["batch_n"] += len(keys_np[i:i + macro])

            for tr in [t for t in live if t.state == "skipped"]:
                live.remove(tr)
                with open(os.path.join(out_dir, f"skipped_w{wid}.jsonl"), "a") as f:
                    f.write(json.dumps({"trajectory_id": tr.tid, "reason": tr.end_reason,
                                        "root_n": tr.final_sims}) + "\n")
            for tr in [t for t in live if t.state in ("labelling", "finished")]:
                live.remove(tr)
                labelling.append(tr)
            for tr in [t for t in labelling if t.state == "finished"]:
                labelling.remove(tr)
                rec = tr.record()
                out.write(rec)
                res_q.put({"worker": wid, "summary": summary_of(rec)})

            now = time.time()
            if now - tel_t0 >= WORKER_TELEMETRY_S:
                leaves = tel["new"] + tel["cached"] + tel["terminal"]
                res_q.put({"worker": wid, "telemetry": {
                    "lps": leaves / (now - tel_t0), "new": tel["new"],
                    "cached": tel["cached"], "terminal": tel["terminal"],
                    "batch": tel["batch_n"] / max(tel["batches"], 1),
                    "searching": sum(t.state == "searching" for t in live),
                    "labelling": len(labelling),
                    "sf_backlog": teacher.backlog(), "sf_evals": teacher.n_evals,
                    "sf_depth": depth}})
                tel, tel_t0 = Counter(), now
    finally:
        teacher.close()
        res_q.put({"worker": wid, "worker_done": True})


def build_specs(coll, corpus_name):
    """Trajectory specs, with positions under two legal moves set aside.
    Returns (specs, excluded).

    position_group_id is the source game and ply ("<game_id>:<abs_ply>"),
    effort_bin the looper's (phase, |Q|, p_draw) bin, position_selection_id
    how the corpus picked its positions ("close" or "random"); a corpus
    "random" stratum row is always "random"."""
    from pyfastchess import Board
    selection = coll.get("position_selection")
    if selection is None:
        if "close" not in corpus_name:
            raise ValueError(f"[collect] set position_selection for corpus {corpus_name}")
        selection = "close"
    corpus = pd.read_pickle(os.path.join(CORPUS_DIR, f"{corpus_name}.pkl.gz"))
    if coll.get("limit"):
        corpus = corpus.sample(n=min(coll["limit"], len(corpus)),
                               random_state=coll["seed"])
    specs, excluded = [], []
    for pos_id, row in corpus.iterrows():
        pos = {f: row[f] for f in POS_FIELDS}
        tid = f"{corpus_name}:{int(pos_id)}"
        if len(Board(pos["fen"]).legal_moves()) < 2:
            excluded.append({"trajectory_id": tid, "reason": "under_two_legal_moves"})
            continue
        specs.append({"trajectory_id": tid, "pos_id": int(pos_id), "pos": pos,
                      "position_group_id": f"{pos['game_id']}:{int(pos['abs_ply'])}",
                      "effort_bin": bin_key(int(pos["abs_ply"]),
                                            float(pos["parentQ_white"]),
                                            float(pos["parent_p_draw"])),
                      "position_selection_id": ("random" if pos["stratum"] == "random"
                                                else selection)})
    return specs, excluded


def check_settings(coll):
    k = coll["check_every"]
    if k <= 0:
        raise ValueError(f"[collect] check_every must be > 0, got {k}")


def git_rev(path):
    try:
        rev = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", path, "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def done_trajectory_ids(out_dir):
    """Recorded trajectories plus the proven-mate ones set aside."""
    done = {tid for path in shard_paths(out_dir) for tid in read_shard_ids(path)}
    for f in os.listdir(out_dir):
        if f.startswith("skipped_") and f.endswith(".jsonl"):
            with open(os.path.join(out_dir, f)) as fh:
                done |= {json.loads(line)["trajectory_id"] for line in fh if line.strip()}
    return done


def iter_records(out_dir):
    """Every trajectory record in a collection dir, one at a time, shard by
    shard, so a reader never holds more than one full record."""
    for path in shard_paths(out_dir):
        yield from iter_shard(path)


def load_records(out_dir):
    """Every trajectory record in a collection dir."""
    return list(iter_records(out_dir))


def summary_of(rec):
    """The few numbers the status line needs."""
    return {"end_reason": rec["end_reason"], "checkins": len(rec["root_visits"]),
            "sims": rec["final_sims"], "stages": len(rec["stages"]),
            "quality_valid": float(rec["target_valid"][:, 1].mean()),
            "depth": rec["teacher"]["depth"]}


class Status:
    def __init__(self, n_total):
        self.n_total = n_total
        self.n = 0
        self.ends = Counter()
        self.checkins = []
        self.sims = []
        self.stages = []
        self.valid_q = []
        self.depths = []
        self.workers = {}

    def add(self, summary):
        self.n += 1
        self.ends[summary["end_reason"]] += 1
        self.checkins.append(summary["checkins"])
        self.sims.append(summary["sims"])
        self.stages.append(summary["stages"])
        self.valid_q.append(summary["quality_valid"])
        self.depths.append(summary["depth"])

    def line(self, elapsed):
        w = list(self.workers.values())
        rate = self.n / max(elapsed, 1e-9)
        eta = compact_span((self.n_total - self.n) / rate) if rate > 0 else "--"
        ends = "  ".join(f"{k} {v}" for k, v in sorted(self.ends.items()))
        return "\n".join([
            f"[collect] {self.n}/{self.n_total} trajectories   eta {eta}",
            f"      speed     {compact_count(sum(t['lps'] for t in w))} lps   "
            f"batch {np.mean([t['batch'] for t in w]) if w else 0:.0f}   "
            f"{rate * 60:.0f} traj/m",
            f"      live      searching {sum(t['searching'] for t in w)}   "
            f"labelling {sum(t['labelling'] for t in w)}",
            f"      sf        evals {sum(t['sf_evals'] for t in w)}   "
            f"backlog {sum(t['sf_backlog'] for t in w)}   "
            f"depth now {'/'.join(str(t['sf_depth']) for t in w) or '-'}   "
            f"avg {np.mean(self.depths) if self.depths else 0:.2f}",
            f"      ends      {ends}",
            f"      per traj  check-ins {np.mean(self.checkins) if self.checkins else 0:.1f}   "
            f"sims {np.mean(self.sims) if self.sims else 0:.0f}   "
            f"stages {np.mean(self.stages) if self.stages else 0:.2f}   "
            f"quality valid {100 * np.mean(self.valid_q) if self.valid_q else 0:.1f}%",
        ])


def load_net(model_dir):
    """model.json from model_dir, with its onnx path made absolute."""
    with open(os.path.join(model_dir, "model.json")) as f:
        net = json.load(f)
    net["model_dir"] = model_dir
    net["onnx"] = os.path.join(model_dir, net["onnx"])
    if not os.path.exists(net["onnx"]):
        raise FileNotFoundError(net["onnx"])
    return net


def load_search(net):
    """SEARCH_CONFIG over Config defaults, with the network's encoding.
    Returns (cfg, the search config's own keys)."""
    with open(SEARCH_CONFIG) as f:
        search = yaml.safe_load(f)
    cfg = Config.from_dict(search)
    cfg.update({"encoding_type": net["encoding_type"]})
    if cfg.dirichlet_eps or cfg.sampleable:
        raise ValueError(f"[collect] {SEARCH_CONFIG}: no root noise or sampleables")
    if cfg.ctrl_enable:
        meta = load_search_controller(CTRL_MODEL)
        for k in ("qema_span", "qdelta_span"):
            if meta[k] != getattr(cfg, k):
                raise ValueError(f"[collect] {k} {getattr(cfg, k)} != the "
                                 f"controller's {meta[k]} ({CTRL_MODEL})")
    return cfg, search


def collection_meta(coll, net, search, n_specs, excluded):
    here = os.path.dirname(os.path.abspath(__file__))
    import pyfastchess
    return {
        "schema_version": SCHEMA_VERSION, "feature_version": FEATURE_VERSION,
        "context_feature_names": list(NN_FEATURE_NAMES) + list(BOARD_FEATURE_NAMES),
        "checkin_feature_names": list(CHECK_IN_FEATURE_NAMES),
        "rules": {"continuation": CONTINUATION_POLICY, "xc0_equiv": XC0_EQUIV_RULE,
                  "expert": EXPERT_RULE},
        "collection": coll, "n_trajectories": n_specs, "excluded": excluded,
        "nn": net, "ctrl_model": CTRL_MODEL,
        "code": {"chessbot": git_rev(here),
                 "pyfastchess": git_rev(os.path.dirname(os.path.dirname(
                     os.path.dirname(pyfastchess.__file__))))},
        "search_overrides": search,
    }


def run_collection(path):
    with open(path) as f:
        raw = yaml.safe_load(f)
    extra = sorted(set(raw) - set(DEFAULTS) - set(RUN_KEYS))
    if extra:
        raise ValueError(f"[collect] unknown collection keys: {extra}")
    coll = {**DEFAULTS, **{k: v for k, v in raw.items() if k in DEFAULTS}}
    check_settings(coll)
    if coll["max_trees"] is None:
        coll["max_trees"] = 2 * coll["max_live"]
    net = load_net(raw["model"])
    cfg, search = load_search(net)

    if raw.get("resume"):
        out_dir = os.path.join(COLLECTIONS_DIR, raw["resume"])
        meta_path = os.path.join(out_dir, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                old_meta = json.load(f)
            if old_meta.get("feature_version") != FEATURE_VERSION:
                raise ValueError(
                    f"[collect] cannot resume {raw['resume']}: existing "
                    f"feature_version {old_meta.get('feature_version')!r} != "
                    f"{FEATURE_VERSION!r}"
                )
    else:
        out_dir = os.path.join(COLLECTIONS_DIR,
                               f"{raw['name']}_{time.strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(out_dir)
    done_ids = done_trajectory_ids(out_dir)
    print(f"[collect] SF cache: {sync_sf_cache()} evals", flush=True)
    specs, excluded = build_specs(coll, raw["corpus"])
    specs = [s for s in specs if s["trajectory_id"] not in done_ids]
    random.Random(coll["seed"]).shuffle(specs)
    with open(os.path.join(out_dir, "collection.yaml"), "w") as f:
        yaml.safe_dump(raw, f)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(collection_meta(coll, net, search, len(specs), excluded), f,
                  indent=1, default=str)

    ctx = mp.get_context("spawn")
    n_workers = coll["n_workers"]
    server, ctrl, slots = start_server(ctx, net["onnx"], cfg, n_workers,
                                       coll["server_threads"])
    job_q, res_q = ctx.Queue(), ctx.Queue()
    job_q.cancel_join_thread()
    for i in range(0, len(specs), coll["chunk_size"]):
        job_q.put(specs[i:i + coll["chunk_size"]])
    for _ in range(n_workers):
        job_q.put(None)
    workers = [ctx.Process(target=worker_main,
                           args=(w, cfg, coll, slots[w], job_q, res_q, out_dir),
                           daemon=True)
               for w in range(n_workers)]
    for p in workers:
        p.start()
    print(f"[collect] {len(specs)} trajectories ({len(done_ids)} done, "
          f"{len(excluded)} excluded) -> {n_workers} workers, output {out_dir}",
          flush=True)

    t0 = time.time()
    status = Status(len(specs))
    n_done = 0
    try:
        while n_done < n_workers:
            try:
                msg = res_q.get(timeout=1.0)
            except queue.Empty:
                if not any(p.is_alive() for p in workers):
                    raise RuntimeError("[collect] every worker died")
                continue
            if msg.get("worker_done"):
                n_done += 1
            elif "telemetry" in msg:
                status.workers[msg["worker"]] = msg["telemetry"]
            else:
                status.add(msg["summary"])
                if status.n % STATUS_EVERY == 0:
                    print("\n" + status.line(time.time() - t0), flush=True)
        print("\n" + status.line(time.time() - t0), flush=True)
    finally:
        ctrl.send({"cmd": "stop"})
        server.join(timeout=30)
        for p in workers:
            p.join(timeout=10)
        print(f"[collect] SF cache: {sync_sf_cache()} evals", flush=True)
    print(f"[collect] done: {status.n} trajectories in {time.time() - t0:.0f}s", flush=True)
    return out_dir


if __name__ == "__main__":
    from chessbot.experimentation import collector
    code = 1
    try:
        collector.run_collection(sys.argv[1])
        code = 0
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
