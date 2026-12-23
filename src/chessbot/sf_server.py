"""Unified priority Stockfish server: one pool of SF workers servicing
validation gameplay, vs_stockfish gameplay, and rescoring.

Dynamic priority tiers (strict FIFO within each tier):
  - While validation tasks are queued/active:
      PRIO_VAL (0) > PRIO_RESCORE (2) > PRIO_VS (1)
    (favors validation and drains rescore ahead of selfplay while validation runs)
  - When no validation tasks are queued/active:
      PRIO_VS (1) > PRIO_RESCORE (2)

Rescoring cache locality:
  Rescore jobs are submitted and executed as full game bundles on a single SF
  engine so consecutive plies reuse the transposition table. Between plies of a
  rescore game, a worker yields to serve any waiting PRIO_VAL move immediately.

Dynamic worker scaling & anti-starvation:
  Base pool size is `n_workers` (e.g. 4).
  - If queued rescore > 75 OR queued (val + vs) >= 100: scale up to base + 1 (5)
    (worker 0 prioritizes rescore when rescore >= 100 and no val is waiting).
  - If queued rescore >= 200 OR queued (val + vs) >= 200: scale up to base + 2 (6).
  - When BOTH queued rescore < 5 AND queued (val + vs) < 5: retire extra
    workers cleanly back down to base (4) after their current job finishes.

Failover & retries:
  Every request is tracked in `outstanding` by `rid`. If a Stockfish engine
  crashes or a request exceeds its timeout (`MOVE_TIMEOUT_S` / `RESCORE_TIMEOUT_S`),
  the engine is recycled and the request is re-queued at its original priority
  up to `MAX_RETRIES`. After `MAX_RETRIES`, a sentinel reply (`res_tup=None` /
  empty results) is delivered so no game or rescore job can ever deadlock.
"""

from collections import deque
import itertools
import queue
import random
import threading
import time
import traceback

import chess
import chess.engine

from chessbot import SF_LOC
from chessbot.rescore import (
    BUSY_EXTRA_MS,
    DECIDED_TIME_FRAC,
    SFRescoreThread,
)
from chessbot.utils import score_to_value_stm_pov_tanh, sf_eval

PRIO_VAL = 0
PRIO_VS = 1
PRIO_RESCORE = 2

MOVE_TIMEOUT_S = 45.0
RESCORE_TIMEOUT_S = 180.0
MAX_RETRIES = 3
PLAY_SCALE_UP_1_BACKLOG = 100     # +1 worker on val + vs move backlog >= 100
RESCORE_SCALE_UP_1_BACKLOG = 75   # +1 worker on rescore backlog > 75
SCALE_UP_2_BACKLOG = 200          # +2 workers (e.g. 4 -> 6)
SCALE_DOWN_BACKLOG = 5            # retire extra workers back to base when both < 5
RESCORE_HIGH_WATER = 100          # anti-starvation threshold for worker 0

SF_EXPLORE_MULTIPV = 3
SF_EXPLORE_CP_WINDOW = 25
SF_EXPLORE_MIN_LEGAL = 4


class SFServer:
    """Thread-pooled priority Stockfish server owned by the runner process.

    Clients:
      - Remote xc0 worker processes attach via `add_client(cid)` and send
        `{"client": cid, "req": {...}}` on `in_q`, receiving replies on their
        per-client `reply_q`.
      - In-process `Rescorer` submits games via `sf_game_q` (same tuple format
        as `SFRescoreThread`: `(gid, positions, info)`) and reads completed
        games from `sf_res_q`.
    """

    def __init__(self, ctx, cfg, sf_game_q, sf_res_q, n_workers=None):
        self.ctx = ctx
        self.cfg = cfg
        self.sf_game_q = sf_game_q
        self.sf_res_q = sf_res_q
        self.base_workers = max(1, int(n_workers if n_workers is not None else cfg.rescore_n_sf_workers))
        self.n_workers = self.base_workers
        self.sf_config = dict(cfg.sf_config)
        self.movetime_ms = int(cfg.rescore_movetime_ms)
        self.max_depth = 24

        # Multiprocessing ingress queue for xc0 gameplay workers
        self.in_q = ctx.Queue()
        self.client_qs = {}

        # Per-tier FIFO queues under self._cond
        self._cond = threading.Condition()
        self._queues = {
            PRIO_VAL: deque(),
            PRIO_VS: deque(),
            PRIO_RESCORE: deque(),
        }
        self._rids = itertools.count()

        # rid -> dict(client, req, submitted_at, sent_at, retries, timeout_s,
        #             in_flight, queued, worker_wid)
        self._outstanding = {}
        self.external_rescore_backlog = 0
        self.done_counts = {PRIO_VAL: 0, PRIO_VS: 0, PRIO_RESCORE: 0}
        self.retries_total = 0
        self.failures_total = 0

        self._stop_ev = threading.Event()
        self._clear_hash_gen = 0
        self._next_wid = 0
        self._workers = []      # list of {"wid": int, "t": Thread, "retire_ev": Event}
        self._retiring = []
        self._worker_engines = {}   # wid -> active SimpleEngine
        self._threads = []

    # Client management (mirrors RequestRouter)

    def add_client(self, client, reply_q=None):
        q = reply_q if reply_q is not None else self.ctx.Queue()
        with self._cond:
            self.client_qs[client] = q
        return q

    def prune_clients(self, live):
        with self._cond:
            dead = [c for c in self.client_qs if c not in live]
            for c in dead:
                del self.client_qs[c]
            for rid in [r for r, e in self._outstanding.items() if e["client"] in dead]:
                del self._outstanding[rid]
        return dead

    def update_config(self, cfg):
        self.cfg = cfg
        self.movetime_ms = int(cfg.rescore_movetime_ms)

    def clear_hash(self):
        """Request every SF worker to clear its transposition table."""
        with self._cond:
            self._clear_hash_gen += 1
            self._cond.notify_all()

    # Lifecycle

    def _spawn_worker_locked(self):
        """Spawn one SF worker thread. Caller must hold self._cond."""
        wid = self._next_wid
        self._next_wid += 1
        retire_ev = threading.Event()
        t = threading.Thread(
            target=self._worker_loop, args=(wid, retire_ev),
            daemon=True, name=f"sf-worker-{wid}",
        )
        t.start()
        self._workers.append({"wid": wid, "t": t, "retire_ev": retire_ev})
        self.n_workers = len(self._workers)
        return wid

    def _reap_retiring_locked(self):
        self._retiring = [w for w in self._retiring if w["t"].is_alive()]

    def _queued_counts_locked(self):
        """Exact counts of queued (not yet in-flight) requests from _outstanding."""
        rescore_q = 0
        play_q = 0
        for e in self._outstanding.values():
            if e["in_flight"]:
                continue
            if e["req"]["priority"] == PRIO_RESCORE:
                rescore_q += 1
            else:
                play_q += 1
        return rescore_q, play_q

    def set_rescore_backlog(self, n):
        """Report total rescore backlog (Rescorer intake + pending) from runner."""
        with self._cond:
            self.external_rescore_backlog = max(0, int(n))
            self._maybe_scale_workers_locked()

    def add_worker(self, why="operator"):
        with self._cond:
            wid = self._spawn_worker_locked()
            self._cond.notify_all()
            print(f"[sf_server] added sf{wid} ({why}), now {len(self._workers)} workers",
                  flush=True)
            return f"sf{wid}"

    def retire_worker(self, why="operator"):
        with self._cond:
            if len(self._workers) <= 1:
                print("[sf_server] refusing to retire the last worker", flush=True)
                return None
            w = self._workers.pop()
            w["retire_ev"].set()
            self._retiring.append(w)
            self.n_workers = len(self._workers)
            self._cond.notify_all()
            print(f"[sf_server] retiring sf{w['wid']} ({why}), {len(self._workers)} workers left",
                  flush=True)
            return f"sf{w['wid']}"

    def reset_workers(self, why="full clear"):
        with self._cond:
            cur = len(self._workers)
            while len(self._workers) > self.base_workers:
                w = self._workers.pop()
                w["retire_ev"].set()
                self._retiring.append(w)
            while len(self._workers) < self.base_workers:
                self._spawn_worker_locked()
            self.n_workers = len(self._workers)
            if self.n_workers != cur:
                print(f"[sf_server] reset workers {cur} -> {self.n_workers} ({why})",
                      flush=True)
                self._cond.notify_all()

    def _maybe_scale_workers_locked(self):
        """Dynamic scaling on backlog:
          >= 200 rescore OR >= 200 (val + vs) -> base + 2 (e.g. 6)
          > 75 rescore OR >= 100 (val + vs)   -> at least base + 1 (e.g. 5)
          < 5 rescore AND < 5 (val + vs)      -> back down to base (e.g. 4)
        Caller must hold self._cond.
        """
        if self._stop_ev.is_set() or not self._workers:
            return
        self._reap_retiring_locked()
        rescore_q, play_q = self._queued_counts_locked()
        rescore_total = max(rescore_q, self.external_rescore_backlog)
        cur = len(self._workers)
        peak = max(rescore_total, play_q)

        if peak >= SCALE_UP_2_BACKLOG:
            target = self.base_workers + 2
        elif rescore_total > RESCORE_SCALE_UP_1_BACKLOG or play_q >= PLAY_SCALE_UP_1_BACKLOG:
            target = max(cur, self.base_workers + 1)
        elif rescore_total < SCALE_DOWN_BACKLOG and play_q < SCALE_DOWN_BACKLOG:
            target = self.base_workers
        else:
            return

        if target > cur:
            while len(self._workers) < target:
                self._spawn_worker_locked()
            print(f"[sf_server] scaled UP {cur} -> {len(self._workers)} workers "
                  f"(rescore={rescore_total}, play_q={play_q})", flush=True)
            self._cond.notify_all()
        elif target < cur:
            while len(self._workers) > target:
                w = self._workers.pop()
                w["retire_ev"].set()
                self._retiring.append(w)
            self.n_workers = len(self._workers)
            print(f"[sf_server] scaled DOWN {cur} -> {len(self._workers)} workers "
                  f"(rescore={rescore_total}, play_q={play_q})", flush=True)
            self._cond.notify_all()

    def start(self):
        self._stop_ev.clear()
        for target, name in (
            (self._ingress_moves, "sf-ingress-moves"),
            (self._ingress_rescore, "sf-ingress-rescore"),
            (self._watchdog_loop, "sf-watchdog"),
        ):
            t = threading.Thread(target=target, daemon=True, name=name)
            t.start()
            self._threads.append(t)

        with self._cond:
            for _ in range(self.base_workers):
                self._spawn_worker_locked()

    def close(self):
        self._stop_ev.set()
        with self._cond:
            all_w = list(self._workers) + list(self._retiring)
            for w in all_w:
                w["retire_ev"].set()
            self._cond.notify_all()
        for w in all_w:
            w["t"].join(timeout=5.0)

    # Submission & priority queue

    def submit_move(self, client, req):
        prio = int(req.get("priority", PRIO_VS))
        if prio not in (PRIO_VAL, PRIO_VS):
            prio = PRIO_VS
        now = time.monotonic()
        with self._cond:
            rid = next(self._rids)
            req = dict(req)
            req["rid"] = rid
            req["kind"] = "move"
            req["priority"] = prio
            self._outstanding[rid] = {
                "client": client,
                "req": req,
                "submitted_at": now,
                "sent_at": None,
                "retries": 0,
                "timeout_s": MOVE_TIMEOUT_S,
                "in_flight": False,
                "queued": True,
                "worker_wid": None,
            }
            self._queues[prio].append(rid)
            self._maybe_scale_workers_locked()
            self._cond.notify()
        return rid

    def submit_rescore_game(self, gid, positions, info=None):
        now = time.monotonic()
        with self._cond:
            rid = next(self._rids)
            req = {
                "rid": rid,
                "kind": "rescore_game",
                "priority": PRIO_RESCORE,
                "gid": gid,
                "positions": positions,
                "info": dict(info or {}),
            }
            self._outstanding[rid] = {
                "client": "__rescore__",
                "req": req,
                "submitted_at": now,
                "sent_at": None,
                "retries": 0,
                "timeout_s": RESCORE_TIMEOUT_S,
                "in_flight": False,
                "queued": True,
                "worker_wid": None,
            }
            self._queues[PRIO_RESCORE].append(rid)
            self._maybe_scale_workers_locked()
            self._cond.notify()
        return rid

    def _ingress_moves(self):
        while not self._stop_ev.is_set():
            try:
                msg = self.in_q.get(timeout=0.2)
            except queue.Empty:
                continue
            except Exception:
                if self._stop_ev.is_set():
                    return
                continue
            if msg is None:
                continue
            self.submit_move(msg["client"], msg["req"])

    def _ingress_rescore(self):
        while not self._stop_ev.is_set():
            try:
                item = self.sf_game_q.get(timeout=0.2)
            except queue.Empty:
                continue
            except Exception:
                if self._stop_ev.is_set():
                    return
                continue
            if item is None:
                continue
            gid, positions, info = item
            self.submit_rescore_game(gid, positions, info)

    def _pop_from_tier_locked(self, prio):
        q = self._queues[prio]
        while q:
            rid = q.popleft()
            entry = self._outstanding.get(rid)
            if entry is not None and not entry["in_flight"]:
                return rid, entry
        return None, None

    def _has_queued_locked(self, prio):
        q = self._queues[prio]
        while q:
            entry = self._outstanding.get(q[0])
            if entry is None or entry["in_flight"]:
                q.popleft()
            else:
                return True
        return False

    def _pop_next(self, wid, retire_ev=None, val_only=False):
        """Pop the next valid request under lock:
          - If validation tasks are queued:  PRIO_VAL > PRIO_RESCORE > PRIO_VS
          - Otherwise (no validation):       PRIO_VS  > PRIO_RESCORE
          - Anti-starvation: when rescore_q >= 100 and no validation is queued,
            worker 0 pulls PRIO_RESCORE first.
        """
        with self._cond:
            while not self._stop_ev.is_set():
                if retire_ev is not None and retire_ev.is_set() and not val_only:
                    return None

                if val_only:
                    rid, entry = self._pop_from_tier_locked(PRIO_VAL)
                    if rid is None:
                        return None
                    entry["in_flight"] = True
                    entry["queued"] = False
                    entry["worker_wid"] = wid
                    entry["sent_at"] = time.monotonic()
                    return rid, entry["req"]

                has_val = self._has_queued_locked(PRIO_VAL)
                has_vs = self._has_queued_locked(PRIO_VS)
                has_rs = self._has_queued_locked(PRIO_RESCORE)
                if not (has_val or has_vs or has_rs):
                    self._maybe_scale_workers_locked()
                    if retire_ev is not None and retire_ev.is_set():
                        return None
                    self._cond.wait(timeout=0.2)
                    continue

                val_active = has_val or any(
                    e["req"]["priority"] == PRIO_VAL for e in self._outstanding.values()
                )
                rescore_q, _ = self._queued_counts_locked()
                rescore_total = max(rescore_q, self.external_rescore_backlog)
                first_wid = self._workers[0]["wid"] if self._workers else 0
                if val_active:
                    order = (PRIO_VAL, PRIO_RESCORE, PRIO_VS)
                elif (wid == first_wid and len(self._workers) > 1
                      and rescore_total >= RESCORE_HIGH_WATER):
                    order = (PRIO_RESCORE, PRIO_VS)
                else:
                    order = (PRIO_VS, PRIO_RESCORE)

                rid = entry = None
                for prio in order:
                    rid, entry = self._pop_from_tier_locked(prio)
                    if rid is not None:
                        break
                if rid is None:
                    continue

                entry["in_flight"] = True
                entry["queued"] = False
                entry["worker_wid"] = wid
                entry["sent_at"] = time.monotonic()
                self._maybe_scale_workers_locked()
                return rid, entry["req"]
            return None

    def _deliver_reply(self, rid, payload):
        with self._cond:
            entry = self._outstanding.pop(rid, None)
            if entry is None:
                return
            prio = entry["req"]["priority"]
            self.done_counts[prio] = self.done_counts.get(prio, 0) + 1
            client = entry["client"]
            q = self.client_qs.get(client) if client != "__rescore__" else None

        if client == "__rescore__":
            self.sf_res_q.put(payload)
        elif q is not None:
            q.put(payload)

    def _touch_in_flight(self, rid):
        """Refresh sent_at for an active rescore game between plies."""
        with self._cond:
            entry = self._outstanding.get(rid)
            if entry is not None and entry["in_flight"]:
                entry["sent_at"] = time.monotonic()

    def _requeue_or_fail(self, rid, why="", expected_wid=None):
        """Retry an interrupted or timed-out request up to MAX_RETRIES, else
        deliver a failsafe reply so callers never hang.

        If `expected_wid` is set (worker error path), only retry when `rid` is
        still owned by that worker -- prevents double-retrying a job the
        watchdog already reclaimed and re-dispatched.
        """
        fail_payload = None
        fail_client = None
        fail_q = None
        with self._cond:
            entry = self._outstanding.get(rid)
            if entry is None:
                return
            if expected_wid is not None and entry.get("worker_wid") != expected_wid:
                return
            entry["retries"] += 1
            entry["in_flight"] = False
            entry["worker_wid"] = None
            entry["sent_at"] = None
            req = entry["req"]
            if entry["retries"] <= MAX_RETRIES:
                self.retries_total += 1
                if not entry.get("queued"):
                    entry["queued"] = True
                    self._queues[req["priority"]].append(rid)
                self._maybe_scale_workers_locked()
                self._cond.notify()
                print(f"[sf_server] retry {entry['retries']}/{MAX_RETRIES} rid={rid} "
                      f"kind={req['kind']} ({why})", flush=True)
                return

            # Exhausted retries: pop and send failsafe reply
            self._outstanding.pop(rid, None)
            self.failures_total += 1
            fail_client = entry["client"]
            fail_q = self.client_qs.get(fail_client) if fail_client != "__rescore__" else None
            print(f"[sf_server] FAIL rid={rid} kind={req['kind']} after {MAX_RETRIES} retries ({why})",
                  flush=True)
            if req["kind"] == "move":
                fail_payload = {
                    "rid": rid,
                    "meta": req.get("meta"),
                    "res_tup": None,
                    "elapsed": 0.0,
                    "error": why,
                }
            else:
                fail_payload = (req["gid"], [])

        if fail_client == "__rescore__":
            self.sf_res_q.put(fail_payload)
        elif fail_q is not None:
            fail_q.put(fail_payload)

    def _watchdog_loop(self):
        while not self._stop_ev.wait(timeout=5.0):
            now = time.monotonic()
            timed_out = []
            engines_to_kill = []
            with self._cond:
                # Replace any worker thread that died unexpectedly
                dead = [w for w in self._workers if not w["t"].is_alive()]
                if dead and not self._stop_ev.is_set():
                    self._workers = [w for w in self._workers if w["t"].is_alive()]
                    for _ in dead:
                        self._spawn_worker_locked()
                    print(f"[sf_server] replaced {len(dead)} dead worker(s), "
                          f"now {len(self._workers)} active", flush=True)
                    self._cond.notify_all()

                self._maybe_scale_workers_locked()
                for rid, e in list(self._outstanding.items()):
                    if not e["in_flight"] or e["sent_at"] is None:
                        continue
                    if now - e["sent_at"] > e["timeout_s"]:
                        timed_out.append((rid, f"timeout>{e['timeout_s']:.0f}s"))
                        wid = e.get("worker_wid")
                        eng = self._worker_engines.pop(wid, None) if wid is not None else None
                        if eng is not None:
                            engines_to_kill.append(eng)
            for eng in engines_to_kill:
                self._kill_engine(eng)
            for rid, why in timed_out:
                self._requeue_or_fail(rid, why=why)

    # Worker loop & Stockfish execution

    def _open_engine(self):
        eng = chess.engine.SimpleEngine.popen_uci(SF_LOC, timeout=180)
        eng.configure(self.sf_config)
        return eng

    def _close_engine(self, eng):
        if eng is not None:
            try:
                eng.quit()
            except Exception:
                pass

    def _kill_engine(self, eng):
        """Non-blocking force close for hung engines (avoids blocking watchdog on quit())."""
        if eng is not None:
            try:
                eng.close()
            except Exception:
                pass

    def explore_move(self, eng, board, depth):
        try:
            if board.legal_moves.count() <= SF_EXPLORE_MIN_LEGAL:
                return None
            infos = eng.analyse(
                board, chess.engine.Limit(depth=depth),
                multipv=SF_EXPLORE_MULTIPV, info=chess.engine.INFO_ALL,
            )
            lines = []
            for info in infos:
                score, pv = info.get("score"), info.get("pv")
                if score is None or not pv:
                    continue
                cp = score.relative.score()
                if cp is None:
                    return None  # mate in sight: play best line
                lines.append((cp, pv[0], info))
            if len(lines) < 2:
                return None
            best_cp = lines[0][0]
            close = [l for l in lines if best_cp - l[0] <= SF_EXPLORE_CP_WINDOW]
            if len(close) < 2:
                return None
            _, chosen_move, chosen_info = random.choice(close)
            val = score_to_value_stm_pov_tanh(chosen_info["score"])
            wdl = chosen_info.get("wdl")
            wdl_t = tuple(wdl.relative) if wdl is not None else None
            return (val, chosen_move.uci(), wdl_t, 0)
        except Exception:
            return None

    def _run_move(self, eng, req):
        board = chess.Board(req["fen"])
        depth = int(req.get("depth") or self.cfg.sf_validation_depth)
        explore = bool(req.get("explore", False))
        t0 = time.monotonic()
        res_tup = None
        if explore:
            res_tup = self.explore_move(eng, board, depth)
        if res_tup is None:
            res_tup = sf_eval(
                board, score_fn=score_to_value_stm_pov_tanh,
                depth=depth, engine=eng,
            )
        return {
            "rid": req["rid"],
            "meta": req.get("meta"),
            "res_tup": res_tup,
            "elapsed": time.monotonic() - t0,
        }

    def _run_rescore_game(self, wid, eng, req, helper):
        """Run SFRescoreThread's exact sequential TT-local rescore_game()
        (keeping PV-skip, forced-move skip, and tier time budgets), while
        preempting between search() calls for any waiting PRIO_VAL move."""
        helper.eng = eng
        helper.active_rid = req["rid"]
        info = req["info"]
        movetime_ms = int(info.get("movetime_ms") or self.movetime_ms)
        helper.movetime_ms = movetime_ms
        helper.max_depth = self.max_depth

        def timed(ms):
            return (chess.engine.Limit(time=ms / 1000.0, depth=helper.max_depth),
                    chess.engine.Limit(time=(ms + 20) / 1000.0, depth=helper.max_depth))

        tiers = {
            None: timed(movetime_ms),
            "decided": timed(movetime_ms * DECIDED_TIME_FRAC),
            "busy": timed(movetime_ms + BUSY_EXTRA_MS),
        }

        gid = req["gid"]
        positions = req["positions"]
        if info.get("moves") is None:
            results = [helper.search(pos[0], pos[1], pos[2], tiers[None])
                       for pos in positions]
        else:
            results = helper.rescore_game(positions, info["moves"], tiers)
        return (gid, results)

    def _make_rescore_helper(self, wid):
        server = self

        class PreemptingHelper(SFRescoreThread):
            def search(self_h, ply_idx, board, xerces_uci, limits, side=None):
                active_rid = getattr(self_h, "active_rid", None)
                if active_rid is not None:
                    server._touch_in_flight(active_rid)
                # Serve any waiting PRIO_VAL validation move before starting this ply
                val_job = server._pop_next(wid, val_only=True)
                while val_job is not None:
                    v_rid, v_req = val_job
                    try:
                        v_reply = server._run_move(self_h.eng, v_req)
                        server._deliver_reply(v_rid, v_reply)
                    except Exception as e:
                        server._requeue_or_fail(v_rid, why=f"val_preempt:{e}", expected_wid=wid)
                        raise
                    if active_rid is not None:
                        server._touch_in_flight(active_rid)
                    val_job = server._pop_next(wid, val_only=True)
                res = super().search(ply_idx, board, xerces_uci, limits, side=side)
                if active_rid is not None:
                    server._touch_in_flight(active_rid)
                return res

        return PreemptingHelper(self.sf_game_q, self.sf_res_q, self.cfg)

    def _worker_loop(self, wid, retire_ev):
        eng = None
        seen_hash_gen = 0
        helper = self._make_rescore_helper(wid)
        try:
            eng = self._open_engine()
            with self._cond:
                self._worker_engines[wid] = eng
            while not self._stop_ev.is_set() and not retire_ev.is_set():
                job = self._pop_next(wid, retire_ev=retire_ev)
                if job is None:
                    continue
                rid, req = job

                if self._clear_hash_gen != seen_hash_gen:
                    seen_hash_gen = self._clear_hash_gen
                    try:
                        eng.configure({"Clear Hash": None})
                    except Exception:
                        pass

                try:
                    if req["kind"] == "move":
                        reply = self._run_move(eng, req)
                    else:
                        reply = self._run_rescore_game(wid, eng, req, helper)
                    if reply is not None:
                        self._deliver_reply(rid, reply)
                except Exception as e:
                    traceback.print_exc()
                    with self._cond:
                        self._worker_engines.pop(wid, None)
                    self._close_engine(eng)
                    eng = None
                    self._requeue_or_fail(rid, why=str(e), expected_wid=wid)
                    if not self._stop_ev.is_set() and not retire_ev.is_set():
                        try:
                            eng = self._open_engine()
                            with self._cond:
                                self._worker_engines[wid] = eng
                        except Exception:
                            traceback.print_exc()
                            time.sleep(1.0)
        finally:
            with self._cond:
                self._worker_engines.pop(wid, None)
            self._close_engine(eng)

    def stats(self):
        with self._cond:
            out_by_prio = {PRIO_VAL: 0, PRIO_VS: 0, PRIO_RESCORE: 0}
            for e in self._outstanding.values():
                p = e["req"]["priority"]
                out_by_prio[p] = out_by_prio.get(p, 0) + 1
            return {
                "workers": self.n_workers,
                "outstanding": out_by_prio,
                "done": dict(self.done_counts),
                "retries": self.retries_total,
                "failures": self.failures_total,
            }
