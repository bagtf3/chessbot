"""
lc0 server: one process owns the lc0 model and a persistent C++ cache, and
searches single positions on request. It plays no games of its own.

Clients (the runner, xc0 loopers) send a position as start_fen + ucis. The
server rebuilds the board, searches it in its forest and replies with the
result. Requests come on two queues: priority (vs_leela moves) and normal
(blunder fixes and other teacher probes).

Request: {"rid", "fen", "moves", "mode", "priority", "meta"}; mode picks the
search config ("teacher" or "vs_leela"), priority the queue, and meta rides
back untouched. The rid is the router's (request_router.py).
Reply:   {"rid", "fen", "moves", "mode", "meta", "record"}; record is the ply
record an xc0 move logs. Clients never ask about a finished position; one
that arrives anyway, or whose root has no moves, is answered with record None.
"""
import os
import sys
import time
import traceback
from queue import Empty

from pyfastchess import Board as fastboard

from xerces.selfplay.game_utils import GameSpec
from xerces.lc0.replay import (VS_LEELA_SECTION, create_lc0_replay_config,
                                 lc0_config_yaml)
from xerces.selfplay.looper import GameLooper
from xerces.selfplay.mcts_utils import ChessGame

LC0_SCENARIO = "lc0_position"
TEACHER, VS_LEELA = "teacher", VS_LEELA_SECTION
# priority searches may run this far past games_at_once
PRIORITY_OVERFILL = 32
# half-second idle polls the run loop makes before returning to the outer loop
IDLE_WAIT = 600

# throttle: park before each pickup while the EMA of priority (vs_leela)
# search time is under PARK_TARGET_S, so requests pile up and run as larger
# batches. Blunder searches don't feed the EMA. No park when
# PARK_LEAVES_PER_TASK x active fills macro_batch, when the last pickup hit
# its cap, or at/over target. PARK_SHORT_S applies at PARK_NEAR_FRAC of the
# target and up, PARK_LONG_S below it.
PARK_TARGET_S = 1.5
PARK_EMA_SPAN = 10
PARK_LEAVES_PER_TASK = 4
PARK_NEAR_FRAC = 0.7
PARK_SHORT_S = 0.015
PARK_LONG_S = 0.030


def lc0_mode_configs(cfg):
    """Search config per request mode: the teacher base, and the base with the
    yaml's vs_leela section on top."""
    base = create_lc0_replay_config(cfg)
    base.telemetry_kind = "lc0"
    vs = base.copy()
    vs.update(lc0_config_yaml(cfg).get(VS_LEELA_SECTION) or {})
    return {TEACHER: base, VS_LEELA: vs}


class PositionSearch(ChessGame):
    """One position, searched once. The move is recorded, never pushed."""

    def __init__(self, req, cfg):
        meta = {"scenario": LC0_SCENARIO, "vs_stockfish": False,
                "stockfish_is_white": False}
        super().__init__(GameSpec(fen=req["fen"], moves=req["moves"],
                                  meta=meta, cfg=cfg))
        self.req = req
        self.priority = bool(req.get("priority"))

    def make_move_from_tree(self):
        if not self.tree.root().is_expanded:
            return False
        mv, method, xc0_mv = self.tree.best()
        if not mv:
            return True
        self.collect_tree_search_data(mv, method, xc0_mv)
        r = self.tree.root()
        rec = self.tree_data.get(self.plies)
        if rec is not None and self.config.sticky_bounds and r.lo == r.hi != 0:
            rec["proven_winner"] = int(r.lo)
            rec["proven_by"] = "lc0"
            rec["proven_pv"] = (
                self.tree.proven_pv() if hasattr(self.tree, "proven_pv") else []
            )
        return True


class Lc0Server(GameLooper):
    """GameLooper over PositionSearch items fed from the request queues."""

    def __init__(self, mode_cfgs, telem_q, msg_q, priority_q, normal_q, reply_q):
        self.mode_cfgs = mode_cfgs
        self.priority_q = priority_q
        self.normal_q = normal_q
        self.reply_q = reply_q
        self.search_s_ema = 0.0
        self.behind = False
        super().__init__(model=None, cfg=mode_cfgs[TEACHER], recent_q=None,
                         telem_q=telem_q, msg_q=msg_q)

    def park_s(self):
        ema = self.search_s_ema
        full = PARK_LEAVES_PER_TASK * len(self.active_games) >= self.config.macro_batch
        if full or self.behind or ema >= PARK_TARGET_S:
            return 0.0
        return PARK_SHORT_S if ema >= PARK_NEAR_FRAC * PARK_TARGET_S else PARK_LONG_S

    def pull_from_queue(self):
        """Priority requests go in behind the last priority search and may
        overfill by PRIORITY_OVERFILL; normal requests go to the back."""
        park = self.park_s()
        if park:
            time.sleep(park)
        cap = self.config.games_at_once
        self.behind = False
        while True:
            if len(self.active_games) >= cap + PRIORITY_OVERFILL:
                self.behind = True
                break
            req = take(self.priority_q)
            if req is None:
                break
            self.add_request(req, at=sum(g.priority for g in self.active_games))
        while True:
            if len(self.active_games) >= cap:
                self.behind = True
                break
            req = take(self.normal_q)
            if req is None:
                break
            self.add_request(req)

    def add_request(self, req, at=None):
        if not is_searchable(req["fen"], req["moves"]):
            self.reply(req, None)
            return
        ps = PositionSearch(req, self.mode_cfgs[req["mode"]])
        ps.t_start = time.time()
        if at is None:
            self.active_games.append(ps)
        else:
            self.active_games.insert(at, ps)
        self.forest.add_tree(ps.tree)

    def finalize_game_data(self, game):
        self.games_finished += 1
        if game.priority:
            dt = time.time() - game.t_start
            self.search_s_ema += 2.0 / (PARK_EMA_SPAN + 1) * (dt - self.search_s_ema)
        self.reply(game.req, game.tree_data.get(0))
        self.update_partial_telemetry()
        game.recents.clear()

    def reply(self, req, record):
        self.reply_q.put({"rid": req["rid"], "fen": req["fen"],
                          "moves": req["moves"], "mode": req["mode"],
                          "meta": req.get("meta"), "record": record})

    def drop_caches(self):
        """The lc0 net never changes, so its cache outlives a pause."""


def is_searchable(fen, moves):
    """False for a finished position: mate, stalemate or a draw by rule."""
    board = fastboard(fen)
    for uci in moves:
        board.push_uci(uci)
    return not board.is_terminal()


def take(q):
    try:
        return q.get_nowait()
    except Empty:
        return None


def lc0_server_main(mode_cfgs, stop_ev, telem_q, msg_q, priority_q, normal_q,
                    reply_q, release_ev=None):
    """mp.Process target. The run loop returns after an idle spell; the
    server goes straight back to waiting until stop_ev, or until a
    drain_and_stop has emptied it.

    Exits with os._exit once the outgoing queues are flushed: a normal
    interpreter exit can hang on CUDA/TRT teardown, which would keep the
    process alive and the run from ending."""
    code = 1
    try:
        server = Lc0Server(mode_cfgs, telem_q, msg_q, priority_q, normal_q,
                           reply_q)
        server.release_ev = release_ev
        with server:
            while not stop_ev.is_set():
                server.run(stop_ev, wait_time=IDLE_WAIT)
                if server.stop_at_empty and not server.active_games:
                    break
        code = 0
    except Exception:
        traceback.print_exc()
    finally:
        # os._exit skips the queues' feeder threads; flush them or the last
        # replies are lost
        for q in (reply_q, telem_q):
            q.close()
            q.join_thread()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
