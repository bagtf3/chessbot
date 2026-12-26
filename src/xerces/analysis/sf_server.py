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

from xerces import SF_LOC
from xerces.selfplay.ctrl_data import restricted_infos, sf_ctrl_evals
from xerces.experimentation.runner import sf_eval_from_score
from xerces.utils import (
    cp_to_value_tanh, mate_after, mate_key, pov_mate, score_cp_stm_pov,
    score_cp_white_pov, score_to_value_stm_pov_tanh, sf_eval, stm_to_white_wdl)

# Rescore shortcuts. A position reached along an earlier search's PV, where
# xc0's move and the move played are both the PV's, is not searched, at most
# PV_SKIP_MAX in a row: CPL 0, scored at the bookend's eval (cp and WDL).
# The bookend is the next position searched on the line; it confirms the
# skips when SF's expected score there is within PV_CONFIRM_ES of the
# origin's, else every skipped position is searched. A move off the PV is
# always searched. Rescore's "decided" tier gets DECIDED_TIME_FRAC of the
# movetime and its "busy" tier BUSY_EXTRA_MS more. An extended controller
# search that changed its leader has both moves scored in one multipv search
# at PAIR_TIME_MULT of the movetime. A controller ply searches to
# ctrl_data_depth instead, within MAX_MOVETIME_RESCORE.
PV_CONFIRM_ES = 0.02
PV_SKIP_MAX = 3
DECIDED_TIME_FRAC = 0.8
BUSY_EXTRA_MS = 20
PAIR_TIME_MULT = 2.25
# seconds: the cap on rescore's fixed-depth searches. The moves SF plays, in
# vs_stockfish and paired validation games, never have a time limit.
MAX_MOVETIME_RESCORE = 2.5


def sf_wdl_stm(info):
    """SF's WDL head from an analyse() info, STM-POV, or None."""
    w = info.get('wdl')
    if w is None:
        return None
    r = w.relative
    return (r.wins / 1000.0, r.draws / 1000.0, r.losses / 1000.0)


def white_score(res):
    """White's expected score at a searched result: SF's WDL as W + D/2,
    or the cp eval's when SF gave no WDL."""
    w = res.get('best_wdl')
    if w is None:
        return 0.5 * (1.0 + float(cp_to_value_tanh(res['best_abs'])))
    w = stm_to_white_wdl(w, res['white'])
    return float(w[0] + 0.5 * w[1])


def white_mate_sign(res, key):
    """+1 white has a mate, -1 black has, 0 neither, at a searched result's
    STM-POV mate distance under key."""
    m = res[key]
    return 0 if not m else (1 if (m > 0) == res['white'] else -1)


class SFRescoreThread:
    """
    SF worker that processes one game at a time for TT locality.
    submit_game() enqueues a whole game; the thread processes positions
    sequentially in ply order and returns a batch result.

    positions: [(ply_idx, board_copy, xerces_uci, tier, side, ctrl), ...];
    the lc0 audit's positions are (ply_idx, board_copy, xerces_uci)
    """

    def __init__(self, sf_game_q, sf_res_q, cfg):
        self.game_q = sf_game_q
        self.res_q  = sf_res_q

        # SF stops on whichever binds first: the time budget or MAX_DEPTH.
        # MAX_DEPTH is a backstop, not the primary limit -- a depth-bound call
        # returns immediately instead of spending the rest of the budget, which
        # mostly catches warm-TT positions (endgames, the single-root-move
        # rerun) that would otherwise run away.
        self.max_depth = 24
        self.movetime_ms = cfg.rescore_movetime_ms
        self.ctrl_depth = cfg.ctrl_data_depth
        self.sf_config = {'Threads': 1, 'Hash': 256, 'UCI_ShowWDL': True}
        self.stop_ev = threading.Event()
        self.t = None
        self.eng = None
        # assigned by the runner, which owns the fleet and its numbering
        self.id = None

    def submit_game(self, gid, positions, movetime_ms=None):
        info = {"movetime_ms": movetime_ms} if movetime_ms is not None else {}
        self.game_q.put((gid, positions, info))

    def update_config(self, cfg):
        self.movetime_ms = cfg.rescore_movetime_ms
        self.ctrl_depth = cfg.ctrl_data_depth

    def start(self):
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def close(self):
        # each thread checks its own stop_ev; no shared-queue sentinel needed
        self.stop_ev.set()  
        if self.t is not None:
            self.t.join()
        if self.eng is not None:
            try:
                self.eng.quit()
            except Exception:
                pass
            self.eng = None

    def search(self, ply_idx, board, xerces_uci, limits, side=None):
        """Best move and xc0's move under limits, a (pass1, pass2) pair. side
        is (extension's rejected leader, rebuild's rejected leader), either
        None; those that differ from xc0's move are scored side by side with
        it in one search at PAIR_TIME_MULT of the movetime."""
        pass1_limit, pass2_limit = limits
        elapsed = 0.0
        depths = []
        t0 = time.time()
        info = self.eng.analyse(board, pass1_limit, info=chess.engine.INFO_ALL)
        elapsed += time.time() - t0
        depth = info.get('depth', 0)
        pv = [str(m) for m in info.get('pv', [])]
        best_uci = pv[0]
        best_cp = score_cp_stm_pov(info['score'])
        best_abs = score_cp_white_pov(info['score'])
        best_wdl = sf_wdl_stm(info)
        best_mate = pov_mate(info['score'])

        # pass 2: score xerces's move only if it differs from best
        rerun = xerces_uci != best_uci
        if rerun:
            t0 = time.time()
            info2 = self.eng.analyse(board, pass2_limit, info=chess.engine.INFO_ALL,
                                     root_moves=[chess.Move.from_uci(xerces_uci)])
            elapsed += time.time() - t0
            depths.append(info2.get('depth', 0))
            played_cp = score_cp_stm_pov(info2['score'])
            played_abs = score_cp_white_pov(info2['score'])
            played_wdl = sf_wdl_stm(info2)
            played_mate = pov_mate(info2['score'])
        else:
            played_cp, played_abs, played_wdl = best_cp, best_abs, best_wdl
            played_mate = best_mate
            depths.append(depth)

        pairs = [None, None]
        others = [m for m in dict.fromkeys(side or ()) if m and m != xerces_uci]
        if others:
            moves = [xerces_uci] + others
            t0 = time.time()
            infos = self.eng.analyse(
                board, chess.engine.Limit(time=self.movetime_ms * PAIR_TIME_MULT / 1000.0,
                                          depth=self.max_depth),
                multipv=len(moves),
                root_moves=[chess.Move.from_uci(m) for m in moves])
            elapsed += time.time() - t0
            cps = {str(i['pv'][0]): score_cp_stm_pov(i['score'])
                   for i in infos if i.get('pv')}
            for j, m in enumerate(side):
                if m in others and xerces_uci in cps and m in cps:
                    pairs[j] = (cps[xerces_uci], cps[m])

        return {
            'pair_cp':    pairs[0],   # (xc0's move, extension's rejected leader)
            'rb_pair_cp': pairs[1],   # (xc0's move, rebuild's rejected leader)
            'ply_idx':    ply_idx,
            'white':      board.turn == chess.WHITE,
            'best_uci':   best_uci,
            'pv_ucis':    pv[:3],
            'pv':         pv,
            'best_cp':    best_cp,
            'best_abs':   best_abs,
            'played_cp':  played_cp,
            'played_abs': played_abs,
            'best_wdl':   best_wdl,   # SF WDL head, STM-POV
            'played_wdl': played_wdl,
            # STM-POV mate distances: SF's best line, the move played, and the
            # position (the better of the two, as when xc0's move beats the
            # pass-1 pick)
            'best_mate':  best_mate,
            'played_mate': played_mate,
            'mate':       max(best_mate, played_mate, key=mate_key),
            'elapsed':    elapsed,
            'best_depth': depth,      # pass 1, the free search
            'depth':      depths[0],  # pass 2, the played move
            'depths':     depths,
            'rerun':      rerun,
        }

    def search_ctrl(self, ply_idx, board, xerces_uci, side, ctrl_moves):
        """A controller ply's search, to ctrl_depth within
        MAX_MOVETIME_RESCORE, in place of search(): the unrestricted search,
        then one MultiPV search restricted to xc0's move, the check-in leaders
        and the rejected leaders. Fills every field search() does, plus
        ctrl_baseline (best uci, SfEval) and ctrl_evals (uci -> SfEval) for
        the labels."""
        depth = self.ctrl_depth
        limit = chess.engine.Limit(depth=depth, time=MAX_MOVETIME_RESCORE)
        t0 = time.time()
        info = self.eng.analyse(board, limit, info=chess.engine.INFO_ALL)
        pv = [str(m) for m in info.get('pv', [])]
        best_uci = pv[0]
        others = [m for m in dict.fromkeys(side or ()) if m and m != xerces_uci]
        infos = restricted_infos(self.eng, board, [xerces_uci, *ctrl_moves, *others],
                                 limit, info=chess.engine.INFO_ALL)
        elapsed = time.time() - t0
        rerun = xerces_uci != best_uci
        src = infos[xerces_uci] if rerun else info
        cps = {m: score_cp_stm_pov(i['score']) for m, i in infos.items()}
        pairs = [None, None]
        for j, m in enumerate(side or ()):
            if m in others and m in cps:
                pairs[j] = (cps[xerces_uci], cps[m])
        best_mate = pov_mate(info['score'])
        played_mate = pov_mate(src['score'])
        return {
            'pair_cp': pairs[0], 'rb_pair_cp': pairs[1],
            'ply_idx': ply_idx, 'white': board.turn == chess.WHITE,
            'best_uci': best_uci, 'pv_ucis': pv[:3], 'pv': pv,
            'best_cp': score_cp_stm_pov(info['score']),
            'best_abs': score_cp_white_pov(info['score']),
            'played_cp': score_cp_stm_pov(src['score']),
            'played_abs': score_cp_white_pov(src['score']),
            'best_wdl': sf_wdl_stm(info), 'played_wdl': sf_wdl_stm(src),
            'best_mate': best_mate, 'played_mate': played_mate,
            'mate': max(best_mate, played_mate, key=mate_key),
            'elapsed': elapsed, 'best_depth': info.get('depth', 0),
            'depth': src.get('depth', 0), 'depths': [src.get('depth', 0)],
            'rerun': rerun,
            'ctrl_baseline': (best_uci, sf_eval_from_score(info['score'], depth)),
            'ctrl_evals': sf_ctrl_evals(infos, depth),
        }

    def search_check(self, ply_idx, board, sf_uci, xc0_uci, depth):
        """SF's move and xc0's pick on an SF ply, scored in one search to
        depth within MAX_MOVETIME_RESCORE: (STM cp, white cp, STM WDL) of
        each, SF's first."""
        infos = restricted_infos(self.eng, board, [sf_uci, xc0_uci],
                                 chess.engine.Limit(depth=depth, time=MAX_MOVETIME_RESCORE),
                                 info=chess.engine.INFO_ALL)
        return {'ply_idx': ply_idx, 'sf_check': [
            (score_cp_stm_pov(i['score']), score_cp_white_pov(i['score']), sf_wdl_stm(i))
            for i in (infos[sf_uci], infos[xc0_uci])]}

    def search_pos(self, pos, tiers):
        """One queued position: the controller form when it carries
        controller moves, else search() at its tier."""
        k, board, xerces_uci, tier, side, ctrl = pos
        if ctrl:
            return self.search_ctrl(k, board, xerces_uci, side, ctrl)
        return self.search(k, board, xerces_uci, tiers[tier], side)

    @staticmethod
    def unsearched(ply_idx, board, xerces_uci, src, pv, why):
        """A result scored without a search: xc0's move is the best move, at
        the eval (white-POV cp and WDL) and depth of src, the searched result
        it is taken from. Its mate distances are unknown."""
        white = board.turn == chess.WHITE
        abs_cp = src['best_abs']
        cp = abs_cp if white else -abs_cp
        wdl = src.get('best_wdl')
        if wdl is not None:
            wdl = tuple(float(x) for x in
                        stm_to_white_wdl(stm_to_white_wdl(wdl, src['white']), white))
        return {
            'ply_idx': ply_idx, 'white': white, 'best_uci': xerces_uci,
            'pv_ucis': pv[:3], 'pv': pv,
            'best_cp': cp, 'best_abs': abs_cp, 'played_cp': cp, 'played_abs': abs_cp,
            'best_wdl': wdl, 'played_wdl': wdl,
            'best_mate': None, 'played_mate': None, 'mate': None,
            'elapsed': 0.0, 'best_depth': src['best_depth'], 'depth': src['best_depth'],
            'depths': [], 'rerun': False, 'skipped': why,
        }

    def rescore_game(self, positions, moves, tiers, checks=()):
        """One game's positions in ply order. Forced moves are not searched;
        they take the last searched eval. A position the game reaches along
        the PV of the last searched position, where xc0's move and the move
        played are both the PV's, is not searched either, up to PV_SKIP_MAX
        in a row. The bookend is the next searched position still on the
        PV's line; if its SF expected score is within PV_CONFIRM_ES of the
        origin's, the skipped positions get CPL 0 at the bookend's eval, else
        they are searched. With no such position (the game ends) the last
        skipped position is searched as the bookend. The ends must also
        agree on which side, if either, has a mate, and the bookend's mate
        may be no slower than the origin's counted forward to it.

        checks: search_check's arguments for SF's plies, in ply order, each
        searched ahead of the positions after it; their results come last."""
        out = {}
        checks, checked = deque(checks), []
        origin = None   # (ply, result) whose PV the game is following
        chain = []      # positions on origin's PV, not searched yet
        last = None     # the last searched result

        def on_line(k):
            # the game reached k along origin's PV
            o_ply, o_res = origin
            off = k - o_ply
            return 0 < off <= len(o_res['pv']) and moves[o_ply:k] == o_res['pv'][:off]

        def on_pv(k, xerces_uci):
            off = k - origin[0]
            pv = origin[1]['pv']
            return (on_line(k) and off < len(pv)
                    and xerces_uci == pv[off] == moves[k])

        def settle(k=None, book=None):
            if not chain:
                return
            if book is None or not on_line(k):
                end = chain.pop()
                book = self.search(end[0], end[1], end[2], tiers[end[3]])
                out[end[0]] = book
            o_res = origin[1]
            # the ends agree on SF's expected score, on who, if anyone, has a
            # mate, and the bookend's mate is no slower than the origin's
            # counted forward to it (shorter only means the origin's bound
            # was loose); skipped positions get no mate distance of their own
            agree = (abs(white_score(o_res) - white_score(book)) <= PV_CONFIRM_ES
                     and white_mate_sign(o_res, 'best_mate')
                     == white_mate_sign(book, 'mate'))
            if agree and book['mate']:
                expect = o_res['best_mate']
                for _ in range(book['ply_idx'] - origin[0]):
                    expect = mate_after(expect)
                agree = expect != 0 and abs(book['mate']) <= abs(expect)
            for c, board, xerces_uci, tier, _, _ in chain:
                off = c - origin[0]
                out[c] = (self.unsearched(c, board, xerces_uci, book,
                                          o_res['pv'][off:], "pv")
                          if agree
                          else self.search(c, board, xerces_uci, tiers[tier]))
            chain.clear()

        for pos in positions:
            k, board, xerces_uci, tier, side, ctrl = pos
            while checks and checks[0][0] < k:
                checked.append(self.search_check(*checks.popleft()))
            if board.legal_moves.count() == 1:
                out[k] = (self.unsearched(k, board, xerces_uci, last, [], "forced")
                          if last is not None else
                          self.search(k, board, xerces_uci, tiers[tier]))
                continue
            # a rejected leader needs its own score and a controller ply its
            # labels, so neither is ever skipped
            if (origin is not None and not side and not ctrl
                    and len(chain) < PV_SKIP_MAX and on_pv(k, xerces_uci)):
                chain.append(pos)
                continue
            r = self.search_pos(pos, tiers)
            settle(k, r)
            out[k] = r
            last = r
            origin = (k, r) if r['pv'] else None
        settle()
        checked += [self.search_check(*c) for c in checks]
        return [out[k] for k in sorted(out)] + checked

    def run(self):
        self.eng = chess.engine.SimpleEngine.popen_uci(SF_LOC, timeout=180)
        self.eng.configure(self.sf_config)

        while not self.stop_ev.is_set():
            try:
                item = self.game_q.get(timeout=0.01)
            except queue.Empty:
                continue
            if item is None:
                break
            gid, positions, info = item
            results = []

            movetime_ms = info.get("movetime_ms", self.movetime_ms)

            def timed(ms):
                # longer search for pass2 because Xc0 move may be better
                return (chess.engine.Limit(time=ms / 1000.0, depth=self.max_depth),
                        chess.engine.Limit(time=(ms + 20) / 1000.0, depth=self.max_depth))

            tiers = {None: timed(movetime_ms),
                     "decided": timed(movetime_ms * DECIDED_TIME_FRAC),
                     "busy": timed(movetime_ms + BUSY_EXTRA_MS)}

            try:
                if info.get("moves") is None:
                    results = [self.search(pos[0], pos[1], pos[2], tiers[None])
                               for pos in positions]
                else:
                    results = self.rescore_game(
                        positions, info["moves"], tiers, info.get("sf_checks", ()))
            except Exception as e:
                self.res_q.put(('__error__', e))
                self.stop_ev.set()
                return

            # whole game done — push batch so Rescorer can finalize in one shot
            self.res_q.put((gid, results))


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
        # SF's WDL head is a value target, so it is on whatever the run's yaml has
        self.sf_config = {**cfg.sf_config, 'UCI_ShowWDL': True}
        self.movetime_ms = int(cfg.rescore_movetime_ms)
        self.ctrl_depth = int(cfg.ctrl_data_depth)
        self.max_depth = 24

        # Multiprocessing ingress queue for xc0 gameplay workers
        self.in_q = ctx.Queue()
        self.client_qs = {}

        # Per-tier FIFO queues under self.cond
        self.cond = threading.Condition()
        self.queues = {
            PRIO_VAL: deque(),
            PRIO_VS: deque(),
            PRIO_RESCORE: deque(),
        }
        self.rids = itertools.count()

        # rid -> dict(client, req, submitted_at, sent_at, retries, timeout_s,
        #             in_flight, queued, worker_wid)
        self.outstanding = {}
        self.external_rescore_backlog = 0
        self.done_counts = {PRIO_VAL: 0, PRIO_VS: 0, PRIO_RESCORE: 0}
        self.retries_total = 0
        self.failures_total = 0

        self.stop_ev = threading.Event()
        self.clear_hash_gen = 0
        self.next_wid = 0
        self.workers = []      # list of {"wid": int, "t": Thread, "retire_ev": Event}
        self.retiring = []
        self.worker_engines = {}   # wid -> active SimpleEngine
        self.threads = []

    # Client management (mirrors RequestRouter)

    def add_client(self, client, reply_q=None):
        q = reply_q if reply_q is not None else self.ctx.Queue()
        with self.cond:
            self.client_qs[client] = q
        return q

    def prune_clients(self, live):
        with self.cond:
            dead = [c for c in self.client_qs if c not in live]
            for c in dead:
                del self.client_qs[c]
            for rid in [r for r, e in self.outstanding.items() if e["client"] in dead]:
                del self.outstanding[rid]
        return dead

    def update_config(self, cfg):
        self.cfg = cfg
        self.movetime_ms = int(cfg.rescore_movetime_ms)
        self.ctrl_depth = int(cfg.ctrl_data_depth)

    def clear_hash(self):
        """Request every SF worker to clear its transposition table."""
        with self.cond:
            self.clear_hash_gen += 1
            self.cond.notify_all()

    # Lifecycle

    def spawn_worker_locked(self):
        """Spawn one SF worker thread. Caller must hold self.cond."""
        wid = self.next_wid
        self.next_wid += 1
        retire_ev = threading.Event()
        t = threading.Thread(
            target=self.worker_loop, args=(wid, retire_ev),
            daemon=True, name=f"sf-worker-{wid}",
        )
        t.start()
        self.workers.append({"wid": wid, "t": t, "retire_ev": retire_ev})
        self.n_workers = len(self.workers)
        return wid

    def reap_retiring_locked(self):
        self.retiring = [w for w in self.retiring if w["t"].is_alive()]

    def queued_counts_locked(self):
        """Exact counts of queued (not yet in-flight) requests from outstanding."""
        rescore_q = 0
        play_q = 0
        for e in self.outstanding.values():
            if e["in_flight"]:
                continue
            if e["req"]["priority"] == PRIO_RESCORE:
                rescore_q += 1
            else:
                play_q += 1
        return rescore_q, play_q

    def set_rescore_backlog(self, n):
        """Report total rescore backlog (Rescorer intake + pending) from runner."""
        with self.cond:
            self.external_rescore_backlog = max(0, int(n))
            self.maybe_scale_workers_locked()

    def add_worker(self, why="operator"):
        with self.cond:
            wid = self.spawn_worker_locked()
            self.cond.notify_all()
            print(f"[sf_server] added sf{wid} ({why}), now {len(self.workers)} workers",
                  flush=True)
            return f"sf{wid}"

    def retire_worker(self, why="operator"):
        with self.cond:
            if len(self.workers) <= 1:
                print("[sf_server] refusing to retire the last worker", flush=True)
                return None
            w = self.workers.pop()
            w["retire_ev"].set()
            self.retiring.append(w)
            self.n_workers = len(self.workers)
            self.cond.notify_all()
            print(f"[sf_server] retiring sf{w['wid']} ({why}), {len(self.workers)} workers left",
                  flush=True)
            return f"sf{w['wid']}"

    def reset_workers(self, why="full clear"):
        with self.cond:
            cur = len(self.workers)
            while len(self.workers) > self.base_workers:
                w = self.workers.pop()
                w["retire_ev"].set()
                self.retiring.append(w)
            while len(self.workers) < self.base_workers:
                self.spawn_worker_locked()
            self.n_workers = len(self.workers)
            if self.n_workers != cur:
                print(f"[sf_server] reset workers {cur} -> {self.n_workers} ({why})",
                      flush=True)
                self.cond.notify_all()

    def maybe_scale_workers_locked(self):
        """Dynamic scaling on backlog:
          >= 200 rescore OR >= 200 (val + vs) -> base + 2 (e.g. 6)
          > 75 rescore OR >= 100 (val + vs)   -> at least base + 1 (e.g. 5)
          < 5 rescore AND < 5 (val + vs)      -> back down to base (e.g. 4)
        Caller must hold self.cond.
        """
        if self.stop_ev.is_set() or not self.workers:
            return
        self.reap_retiring_locked()
        rescore_q, play_q = self.queued_counts_locked()
        rescore_total = max(rescore_q, self.external_rescore_backlog)
        cur = len(self.workers)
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
            while len(self.workers) < target:
                self.spawn_worker_locked()
            print(f"[sf_server] scaled UP {cur} -> {len(self.workers)} workers "
                  f"(rescore={rescore_total}, play_q={play_q})", flush=True)
            self.cond.notify_all()
        elif target < cur:
            while len(self.workers) > target:
                w = self.workers.pop()
                w["retire_ev"].set()
                self.retiring.append(w)
            self.n_workers = len(self.workers)
            print(f"[sf_server] scaled DOWN {cur} -> {len(self.workers)} workers "
                  f"(rescore={rescore_total}, play_q={play_q})", flush=True)
            self.cond.notify_all()

    def start(self):
        self.stop_ev.clear()
        for target, name in (
            (self.ingress_moves, "sf-ingress-moves"),
            (self.ingress_rescore, "sf-ingress-rescore"),
            (self.watchdog_loop, "sf-watchdog"),
        ):
            t = threading.Thread(target=target, daemon=True, name=name)
            t.start()
            self.threads.append(t)

        with self.cond:
            for _ in range(self.base_workers):
                self.spawn_worker_locked()

    def close(self):
        self.stop_ev.set()
        with self.cond:
            all_w = list(self.workers) + list(self.retiring)
            for w in all_w:
                w["retire_ev"].set()
            self.cond.notify_all()
        for w in all_w:
            w["t"].join(timeout=5.0)

    # Submission & priority queue

    def submit_move(self, client, req):
        prio = int(req.get("priority", PRIO_VS))
        if prio not in (PRIO_VAL, PRIO_VS):
            prio = PRIO_VS
        now = time.monotonic()
        with self.cond:
            rid = next(self.rids)
            req = dict(req)
            req["rid"] = rid
            req["kind"] = "move"
            req["priority"] = prio
            self.outstanding[rid] = {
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
            self.queues[prio].append(rid)
            self.maybe_scale_workers_locked()
            self.cond.notify()
        return rid

    def submit_rescore_game(self, gid, positions, info=None):
        now = time.monotonic()
        with self.cond:
            rid = next(self.rids)
            req = {
                "rid": rid,
                "kind": "rescore_game",
                "priority": PRIO_RESCORE,
                "gid": gid,
                "positions": positions,
                "info": dict(info or {}),
            }
            self.outstanding[rid] = {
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
            self.queues[PRIO_RESCORE].append(rid)
            self.maybe_scale_workers_locked()
            self.cond.notify()
        return rid

    def ingress_moves(self):
        while not self.stop_ev.is_set():
            try:
                msg = self.in_q.get(timeout=0.2)
            except queue.Empty:
                continue
            except Exception:
                if self.stop_ev.is_set():
                    return
                continue
            if msg is None:
                continue
            self.submit_move(msg["client"], msg["req"])

    def ingress_rescore(self):
        while not self.stop_ev.is_set():
            try:
                item = self.sf_game_q.get(timeout=0.2)
            except queue.Empty:
                continue
            except Exception:
                if self.stop_ev.is_set():
                    return
                continue
            if item is None:
                continue
            gid, positions, info = item
            self.submit_rescore_game(gid, positions, info)

    def pop_from_tier_locked(self, prio):
        q = self.queues[prio]
        while q:
            rid = q.popleft()
            entry = self.outstanding.get(rid)
            if entry is not None and not entry["in_flight"]:
                return rid, entry
        return None, None

    def has_queued_locked(self, prio):
        q = self.queues[prio]
        while q:
            entry = self.outstanding.get(q[0])
            if entry is None or entry["in_flight"]:
                q.popleft()
            else:
                return True
        return False

    def pop_next(self, wid, retire_ev=None, val_only=False):
        """Pop the next valid request under lock:
          - If validation tasks are queued:  PRIO_VAL > PRIO_RESCORE > PRIO_VS
          - Otherwise (no validation):       PRIO_VS  > PRIO_RESCORE
          - Anti-starvation: when rescore_q >= 100 and no validation is queued,
            worker 0 pulls PRIO_RESCORE first.
        """
        with self.cond:
            while not self.stop_ev.is_set():
                if retire_ev is not None and retire_ev.is_set() and not val_only:
                    return None

                if val_only:
                    rid, entry = self.pop_from_tier_locked(PRIO_VAL)
                    if rid is None:
                        return None
                    entry["in_flight"] = True
                    entry["queued"] = False
                    entry["worker_wid"] = wid
                    entry["sent_at"] = time.monotonic()
                    return rid, entry["req"]

                has_val = self.has_queued_locked(PRIO_VAL)
                has_vs = self.has_queued_locked(PRIO_VS)
                has_rs = self.has_queued_locked(PRIO_RESCORE)
                if not (has_val or has_vs or has_rs):
                    self.maybe_scale_workers_locked()
                    if retire_ev is not None and retire_ev.is_set():
                        return None
                    self.cond.wait(timeout=0.2)
                    continue

                val_active = has_val or any(
                    e["req"]["priority"] == PRIO_VAL for e in self.outstanding.values()
                )
                rescore_q, _ = self.queued_counts_locked()
                rescore_total = max(rescore_q, self.external_rescore_backlog)
                first_wid = self.workers[0]["wid"] if self.workers else 0
                if val_active:
                    order = (PRIO_VAL, PRIO_RESCORE, PRIO_VS)
                elif (wid == first_wid and len(self.workers) > 1
                      and rescore_total >= RESCORE_HIGH_WATER):
                    order = (PRIO_RESCORE, PRIO_VS)
                else:
                    order = (PRIO_VS, PRIO_RESCORE)

                rid = entry = None
                for prio in order:
                    rid, entry = self.pop_from_tier_locked(prio)
                    if rid is not None:
                        break
                if rid is None:
                    continue

                entry["in_flight"] = True
                entry["queued"] = False
                entry["worker_wid"] = wid
                entry["sent_at"] = time.monotonic()
                self.maybe_scale_workers_locked()
                return rid, entry["req"]
            return None

    def deliver_reply(self, rid, payload):
        with self.cond:
            entry = self.outstanding.pop(rid, None)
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

    def touch_in_flight(self, rid):
        """Refresh sent_at for an active rescore game between plies."""
        with self.cond:
            entry = self.outstanding.get(rid)
            if entry is not None and entry["in_flight"]:
                entry["sent_at"] = time.monotonic()

    def requeue_or_fail(self, rid, why="", expected_wid=None):
        """Retry an interrupted or timed-out request up to MAX_RETRIES, else
        deliver a failsafe reply so callers never hang.

        If `expected_wid` is set (worker error path), only retry when `rid` is
        still owned by that worker -- prevents double-retrying a job the
        watchdog already reclaimed and re-dispatched.
        """
        fail_payload = None
        fail_client = None
        fail_q = None
        with self.cond:
            entry = self.outstanding.get(rid)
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
                    self.queues[req["priority"]].append(rid)
                self.maybe_scale_workers_locked()
                self.cond.notify()
                print(f"[sf_server] retry {entry['retries']}/{MAX_RETRIES} rid={rid} "
                      f"kind={req['kind']} ({why})", flush=True)
                return

            # Exhausted retries: pop and send failsafe reply
            self.outstanding.pop(rid, None)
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

    def watchdog_loop(self):
        while not self.stop_ev.wait(timeout=5.0):
            now = time.monotonic()
            timed_out = []
            engines_to_kill = []
            with self.cond:
                # Replace any worker thread that died unexpectedly
                dead = [w for w in self.workers if not w["t"].is_alive()]
                if dead and not self.stop_ev.is_set():
                    self.workers = [w for w in self.workers if w["t"].is_alive()]
                    for _ in dead:
                        self.spawn_worker_locked()
                    print(f"[sf_server] replaced {len(dead)} dead worker(s), "
                          f"now {len(self.workers)} active", flush=True)
                    self.cond.notify_all()

                self.maybe_scale_workers_locked()
                for rid, e in list(self.outstanding.items()):
                    if not e["in_flight"] or e["sent_at"] is None:
                        continue
                    if now - e["sent_at"] > e["timeout_s"]:
                        timed_out.append((rid, f"timeout>{e['timeout_s']:.0f}s"))
                        wid = e.get("worker_wid")
                        eng = self.worker_engines.pop(wid, None) if wid is not None else None
                        if eng is not None:
                            engines_to_kill.append(eng)
            for eng in engines_to_kill:
                self.kill_engine(eng)
            for rid, why in timed_out:
                self.requeue_or_fail(rid, why=why)

    # Worker loop & Stockfish execution

    def open_engine(self):
        eng = chess.engine.SimpleEngine.popen_uci(SF_LOC, timeout=180)
        eng.configure(self.sf_config)
        return eng

    def close_engine(self, eng):
        if eng is not None:
            try:
                eng.quit()
            except Exception:
                pass

    def kill_engine(self, eng):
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
            return (val, chosen_move.uci(), sf_wdl_stm(chosen_info), 0)
        except Exception:
            return None

    def run_move(self, eng, req):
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

    def run_rescore_game(self, wid, eng, req, helper):
        """Run SFRescoreThread's exact sequential TT-local rescore_game()
        (keeping PV-skip, forced-move skip, and tier time budgets), while
        preempting between search() calls for any waiting PRIO_VAL move."""
        helper.eng = eng
        helper.active_rid = req["rid"]
        info = req["info"]
        movetime_ms = int(info.get("movetime_ms") or self.movetime_ms)
        helper.movetime_ms = movetime_ms
        helper.max_depth = self.max_depth
        helper.ctrl_depth = self.ctrl_depth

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
            results = helper.rescore_game(
                positions, info["moves"], tiers, info.get("sf_checks", ()))
        return (gid, results)

    def make_rescore_helper(self, wid):
        server = self

        class PreemptingHelper(SFRescoreThread):
            def serve_val(self_h):
                """Serve any waiting PRIO_VAL validation move before a ply."""
                active_rid = getattr(self_h, "active_rid", None)
                if active_rid is not None:
                    server.touch_in_flight(active_rid)
                val_job = server.pop_next(wid, val_only=True)
                while val_job is not None:
                    v_rid, v_req = val_job
                    try:
                        v_reply = server.run_move(self_h.eng, v_req)
                        server.deliver_reply(v_rid, v_reply)
                    except Exception as e:
                        server.requeue_or_fail(v_rid, why=f"val_preempt:{e}", expected_wid=wid)
                        raise
                    if active_rid is not None:
                        server.touch_in_flight(active_rid)
                    val_job = server.pop_next(wid, val_only=True)

            def touch(self_h):
                active_rid = getattr(self_h, "active_rid", None)
                if active_rid is not None:
                    server.touch_in_flight(active_rid)

            def search(self_h, ply_idx, board, xerces_uci, limits, side=None):
                self_h.serve_val()
                res = super().search(ply_idx, board, xerces_uci, limits, side=side)
                self_h.touch()
                return res

            def search_check(self_h, *args):
                self_h.serve_val()
                res = super().search_check(*args)
                self_h.touch()
                return res

            def search_ctrl(self_h, ply_idx, board, xerces_uci, side, ctrl_moves):
                self_h.serve_val()
                res = super().search_ctrl(ply_idx, board, xerces_uci, side, ctrl_moves)
                self_h.touch()
                return res

        return PreemptingHelper(self.sf_game_q, self.sf_res_q, self.cfg)

    def worker_loop(self, wid, retire_ev):
        eng = None
        seen_hash_gen = 0
        helper = self.make_rescore_helper(wid)
        try:
            eng = self.open_engine()
            with self.cond:
                self.worker_engines[wid] = eng
            while not self.stop_ev.is_set() and not retire_ev.is_set():
                job = self.pop_next(wid, retire_ev=retire_ev)
                if job is None:
                    continue
                rid, req = job

                if self.clear_hash_gen != seen_hash_gen:
                    seen_hash_gen = self.clear_hash_gen
                    try:
                        eng.configure({"Clear Hash": None})
                    except Exception:
                        pass

                try:
                    if req["kind"] == "move":
                        reply = self.run_move(eng, req)
                    else:
                        reply = self.run_rescore_game(wid, eng, req, helper)
                    if reply is not None:
                        self.deliver_reply(rid, reply)
                except Exception as e:
                    traceback.print_exc()
                    with self.cond:
                        self.worker_engines.pop(wid, None)
                    self.close_engine(eng)
                    eng = None
                    self.requeue_or_fail(rid, why=str(e), expected_wid=wid)
                    if not self.stop_ev.is_set() and not retire_ev.is_set():
                        try:
                            eng = self.open_engine()
                            with self.cond:
                                self.worker_engines[wid] = eng
                        except Exception:
                            traceback.print_exc()
                            time.sleep(1.0)
        finally:
            with self.cond:
                self.worker_engines.pop(wid, None)
            self.close_engine(eng)

    def stats(self):
        with self.cond:
            out_by_prio = {PRIO_VAL: 0, PRIO_VS: 0, PRIO_RESCORE: 0}
            for e in self.outstanding.values():
                p = e["req"]["priority"]
                out_by_prio[p] = out_by_prio.get(p, 0) + 1
            return {
                "workers": self.n_workers,
                "outstanding": out_by_prio,
                "done": dict(self.done_counts),
                "retries": self.retries_total,
                "failures": self.failures_total,
            }
