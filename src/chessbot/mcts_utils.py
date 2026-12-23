import json
import math
import os
import random
import uuid
from time import time as _now

import chess, chess.syzygy
import numpy as np

import pyfastchess
from pyfastchess import MCTSTree as fasttree
from pyfastchess import Board as fastboard
from pyfastchess import CTRL_CHECK_EVERY, LEAF_XC0BPA, terminal_value_white_pov

from pyfastchess import SearchParams

from chessbot import ENDGAME_LOC, EFFORT_SCALE_TABLE
from chessbot.config import XC0H_K
from chessbot.utils import rnd, proven_mate, blend_to_uniform

# C++ search param names; the trailing-underscore entries are derived flags
SEARCH_FIELDS = [k for k in SearchParams().to_dict() if not k.endswith("_")]
# set by MCTSTree.move_params each move rather than read from the config
MOVE_FIELDS = ("c_puct", "ctrl_min_stop", "sims_max")
# flattened from the scout_limits dict by scout_params
SCOUT_FIELDS = ("scout_time_us", "scout_nodes")
# set by ChessGame.sync_controller on xc0's own moves
GAME_FIELDS = ("ctrl_record",)
# probe moves (CTRL_SELFPLAY_DATA.md): eligible past this ply, under these
# parent |Q| and D (MCTSTree.advance), with more pieces than this
PROBE_MIN_PLY = 10
PROBE_MAX_Q = 0.6
PROBE_MAX_D = 0.6
PROBE_MAX_PIECES = 7
PARENT_MIN_VISITS = 10
# stops on a proven root; with a root proven as a mate they make a proven ply
PROVEN_STOPS = ("proven", "only_survivor")


def scout_params(cfg):
    limits = cfg.scout_limits
    return {
        "scout_time_us": int(limits["time"] or 0),
        "scout_nodes": int(limits["nodes"] or 0),
    }

POLICY_DIM = 1858
# max_length adjudication, given at least N plies: white-POV mean resign_q over
# the last N; at or past THRESH the side ahead wins, else a draw
MAX_LENGTH_ADJ_N = 6
MAX_LENGTH_ADJ_THRESH = 0.5
TABLEBASE = None
PV_MAX = 64

# (sel_method, stop_reason) recorded on a move an expert played
EXPERT_CODES = {"sf": ("stockfish", "sf"), "lc0": ("lc0", "lc0")}
EXPERT_METHODS = {m for m, _ in EXPERT_CODES.values()}
# lc0 record fields left off an lc0 ply: the controller stats are xc0's own
LC0_DROP_FIELDS = ("ctrl", "ctrl_sum", "ctrl_pick", "ctrl_min_stop",
                   "proven_pv", "proven_winner", "proven_by")


def build_proven_pv_policy(board, co_mates, pv_uci, prior_clip_max):
    """Build sparse [(policy_idx, prob), ...] for an attacker ply on a proven PV.

    Weights all proven winning moves in co_mates by 1 / (1 + 0.5 * (plies - p_min)),
    allocates 0.95 total mass to proven mates (1.0 if all legal moves mate) and
    0.05 uniformly over remaining legal moves, then clips via blend_to_uniform.
    """
    lms = board.legal_moves()
    if not lms:
        return []
    idx_map = dict(zip(lms, board.moves_to_indices(lms)))
    mate_map = {}
    for u, p in (co_mates or ()):
        if u in idx_map:
            mate_map[u] = min(int(p), mate_map.get(u, 10**9))
    if pv_uci in idx_map and pv_uci not in mate_map:
        mate_map[pv_uci] = 1

    probs = np.zeros(len(lms), dtype=np.float64)
    if not mate_map:
        probs[:] = 1.0 / len(lms)
    else:
        p_min = min(mate_map.values())
        raw = {u: 1.0 / (1.0 + 0.5 * max(0, p - p_min)) for u, p in mate_map.items()}
        w_sum = sum(raw.values())
        n_other = len(lms) - len(mate_map)
        mate_mass = 0.95 if n_other > 0 else 1.0
        other_prob = (1.0 - mate_mass) / n_other if n_other > 0 else 0.0
        for i, u in enumerate(lms):
            if u in raw:
                probs[i] = mate_mass * (raw[u] / w_sum)
            else:
                probs[i] = other_prob

    probs = blend_to_uniform(probs, 1e-6, float(prior_clip_max))
    return [(int(idx_map[u]), float(p)) for u, p in zip(lms, probs) if p > 0.0]


def build_uniform_legal_policy(board):
    lms = board.legal_moves()
    if not lms:
        return []
    idxs = board.moves_to_indices(lms)
    p = 1.0 / len(lms)
    return [(int(idx), float(p)) for idx in idxs]


def build_raw_visits_sparse(board, ucis, visits):
    """Every legal move as sparse (int16 idx, int16 count), index-sorted. Legal
    but unvisited moves are kept with count 0 so rescore sees the full move set
    and derives the policy target from this."""
    vmap = {u: v for u, v in zip(ucis, visits)}
    legal = board.legal_moves()
    idxs = np.asarray(board.moves_to_indices(legal), dtype=np.int16)
    counts = np.array([vmap.get(u, 0) for u in legal], dtype=np.int16)
    order = np.argsort(idxs, kind="stable")
    return (idxs[order], counts[order])


def get_tablebase():
    """Open the syzygy tablebase once per process and reuse the handle.

    It used to be opened and closed inside the per-ply terminal check, which
    reopened the tablebase files on every probe.
    """
    global TABLEBASE
    if TABLEBASE is None and ENDGAME_LOC and os.path.isdir(ENDGAME_LOC):
        TABLEBASE = chess.syzygy.open_tablebase(ENDGAME_LOC)
    return TABLEBASE

def scheduled(schedule, ply, default):
    """Value of the {start_ply: value} entry with the largest start ply at or
    below ply (the first entry before that); default with no schedule."""
    if not schedule:
        return default
    items = sorted(schedule.items())
    val = items[0][1]
    for start, v in items:
        if ply >= start:
            val = v
    return val


def micro_batch_for(tree, cfg):
    """Leaves to ask for in one collect: mbs_schedule at the tree's root
    visits when set, else micro_batch."""
    if cfg.mbs_schedule:
        return int(scheduled(cfg.mbs_schedule, int(tree.root().N), cfg.micro_batch))
    return cfg.micro_batch


class MCTSTree(fasttree):
    def __init__(self, board, cfg):
        self.config = cfg

        # c_puct can also be a dict {start_ply: c_puct} on absolute game ply
        self.c_puct_schedule = cfg.c_puct if isinstance(cfg.c_puct, dict) else None

        # bookkeeping
        self.board = board
        self.only_one_move = len(board.legal_moves()) < 2
        self.root_board_fen = board.fen()
        self.n_plies = board.history_size()

        self._move_started_at = _now()
        self.sims_completed_this_move = 0

        self.n_moves_played = 0

        # every C++ search param comes from the config field of the same name;
        # c_puct and sims_max are resolved per move
        params = {k: getattr(cfg, k) for k in SEARCH_FIELDS
                  if k not in MOVE_FIELDS and k not in SCOUT_FIELDS
                  and k not in GAME_FIELDS}
        params.update(scout_params(cfg))
        params.update(self.move_params())
        super().__init__(board, params)
        if cfg.encoding_type == "xc0-bpa":
            self.set_leaf_encoding(LEAF_XC0BPA)

        # sim_stop_reason stays Python-owned: apply_expert_result writes the
        # expert's stop code into it directly, which C++ has no way to produce.
        self.sim_stop_reason = ""

        self.effort_lut = {}
        self.effort_q_edges = None
        self.effort_d_edges = None
        self.effort_ply_edges = None
        if EFFORT_SCALE_TABLE and cfg.effort_alpha:
            from chessbot.effort_scale import Q_EDGES, D_EDGES, PLY_EDGES, bin_key
            lut_data = json.load(open(EFFORT_SCALE_TABLE))
            self.effort_lut = lut_data.get(str(cfg.effort_alpha), {})
            edges = lut_data.get("edges", {})
            self.effort_q_edges   = tuple(edges.get("Q",   Q_EDGES))
            self.effort_d_edges   = tuple(edges.get("D",   D_EDGES))
            self.effort_ply_edges = tuple(edges.get("PLY", PLY_EDGES))
            if self.effort_lut:
                test_key = bin_key(
                    20, 0.15, 0.45,
                    self.effort_q_edges, self.effort_d_edges, self.effort_ply_edges,
                )

                if test_key not in self.effort_lut:
                    sample = next(iter(self.effort_lut))
                    raise RuntimeError(
                        f"effort LUT key mismatch: {test_key!r} not in table "
                        f"(sample key: {sample!r})")
        self.saved_parent_q = 0.0
        self.saved_parent_pdraw = 0.0
        self.probe = False
        self.rb_prior_sims = 0
        self.rb_new_since = 0

    def best(self):
        """
        Returns a 3-tuple:
        (move_uci_to_play, selection_method, xerces_top_move)

        xerces_top_move is the move Xerces would have played deterministically,
        whether or not sampling picked a different one.
        """
        xerces_move, xerces_method = self.select_xerces_top_move()

        # a proven root plays its proof, never a sample
        r = self.root()
        if self.config.sticky_bounds and r.lo == r.hi != 0:
            return xerces_move, "proven", xerces_move

        # determine if we need to sample or not
        if self.board.piece_count() <= 20:
            sample = False

        # at/after the convergence ply, just use C++/base behavior;
        # move_sample_temp_plies = 0 never samples
        elif (self.n_plies >= self.config.move_sample_temp_plies):
            sample = False

        else:
            sample = True

        if not sample:
            return xerces_move, xerces_method, xerces_move

        # if here we are sampling
        details = self.root_child_details()
        self.cached_root_details = details
        if not details:
            return xerces_move, xerces_method, xerces_move

        sign = 1.0 if self.board.white_to_move() else -1.0
        lead = details[0]
        q_floor = sign * lead.Q - self.config.sample_max_q_delta
        cands = [lead] + [
            cd for cd in details[1:self.config.sample_top_k]
            if cd.N >= 1 and sign * cd.Q >= q_floor
        ]

        # trivial cases
        if len(cands) == 1 or lead.N <= 0:
            return lead.uci, "most_visited", xerces_move

        top_ucis = [cd.uci for cd in cands]
        top_visits = np.array([cd.N for cd in cands], dtype=np.float64)

        temp_min = self.config.move_sample_temp_range[0]
        temp_max = self.config.move_sample_temp_range[1]
        temp_plies = self.config.move_sample_temp_plies

        frac = max(0.0, min(1.0, (temp_plies - self.n_plies) / temp_plies))
        temp = temp_min + (temp_max - temp_min) * frac

        # build stable logits from visits: log(visits) keeps scale sane
        logits = np.log(top_visits + 1e-12) / max(1e-12, temp)
        logits = logits - np.max(logits)
        exps = np.exp(logits)
        probs = exps / exps.sum()

        idx = np.random.choice(len(top_ucis), p=probs)
        return top_ucis[idx], "sampled", xerces_move

    def select_xerces_top_move(self):
        """
        Deterministic Xerces choice (no sampling), returning:
        (uci, method) where method is "most_visited".
        """
        uci, _ = super().best()
        return uci, "most_visited"

    def advance(self, board, move_uci):
        """
        Safe root advance: mutate the C++ tree, then sync Python-side bookeeping.
        Drops any queued (stale) leaf pointers.
        """
        # Parent Q/pdraw for the next ply: the played move's, or the root's
        # when that move has under PARENT_MIN_VISITS finished visits.
        r = self.root()
        if r is not None and r.n_done > 0:
            q, d = r.Q, r.p_draw / r.n_done
            c = next((c for c in self.root_child_details() if c.uci == move_uci), None)
            if c is not None and c.n_done >= PARENT_MIN_VISITS:
                q, d = c.Q, c.draw
            self.saved_parent_q = q
            self.saved_parent_pdraw = d

        # Never try to assign self.root in Python; C++ owns the root.
        self.advance_root(move_uci)

        # Keep external board & counters in sync for your caller's logic
        board.push_uci(move_uci)
        self.board = board
        self.only_one_move = len(board.legal_moves()) < 2

        self.root_board_fen = board.fen()
        self.n_plies = board.history_size()

        self.set_params(self.move_params(self.effort_scale()))
        self.reset_early_stop()

    def move_params(self, scale=1.0):
        """c_puct, ctrl_min_stop and sims_max for the current ply. The effort
        scale multiplies both the floor and the ceiling; the floor rounds up
        to a check-in, the ceiling to the nearest one."""
        cfg = self.config
        step = CTRL_CHECK_EVERY
        ceiling = scheduled(cfg.sims_schedule, self.n_plies, cfg.sims_ceiling)
        min_stop = -(-int(math.ceil(cfg.ctrl_min_stop * scale)) // step) * step
        sims_max = int(math.floor(ceiling * scale / step + 0.5)) * step
        return {
            "c_puct": float(scheduled(self.c_puct_schedule, self.n_plies, cfg.c_puct)),
            "ctrl_min_stop": max(step, min_stop),
            "sims_max": max(step, min_stop, sims_max),
        }

    def effort_scale(self):
        if not self.effort_lut:
            return 1.0
        from chessbot.effort_scale import bin_key
        key = bin_key(
            self.n_plies, self.saved_parent_q, self.saved_parent_pdraw,
            self.effort_q_edges, self.effort_d_edges, self.effort_ply_edges,
        )
        return self.effort_lut.get(key, 1.0)

    def get_sim_decision_probs(self):
        # not implemented right now
        return None

    def set_probe(self, on):
        """A probe runs the plain ceiling: no controller stop before it and no
        extension or rebuild. Off puts back the config's extension and
        rebuild counts (move_params sets the floor each move)."""
        self.probe = on
        cfg = self.config
        if on:
            sims_max = int(self.get_params("sims_max")["sims_max"])
            self.set_params(ctrl_min_stop=sims_max, ctrl_ext_max=0, ctrl_ext_rebuilds=0)
        else:
            self.set_params(ctrl_ext_max=cfg.ctrl_ext_max,
                            ctrl_ext_rebuilds=cfg.ctrl_ext_rebuilds)

    def stop_simulating(self):
        # do at least 1 sims to stabilize the tree
        if self.sims_completed_this_move < 1:
            return False

        if self.only_one_move:
            self.sim_stop_reason = "Only 1 legal move"
            return True

        if self.es_tripped:
            # a rejected lock with a rebuild left: start the move over
            if self.es_stop_reason == "rebuild":
                self.rb_prior_sims = int(self.sims_completed_this_move)
                self.rb_new_since = 0
                self.rebuild_root()
                self.sims_completed_this_move = 0
                return False
            self.sim_stop_reason = self.es_stop_reason
            return True

        return False

    def reset_for_new_move(self):
        self.n_moves_played += 1
        self.sims_completed_this_move = 0
        self.rb_prior_sims = 0
        self.rb_new_since = 0
        self._move_started_at = _now()
        self.sim_stop_reason = ""


class ChessGame(object):
    def __init__(self, spec):
        self.game_id = str(uuid.uuid4())
        self.started_at = _now()

        self.config = spec.cfg
        self.init_fen = spec.fen
        self.preopen_moves_uci = spec.moves or []

        # build the board
        board = fastboard(spec.fen)
        for mv in spec.moves:
            board.push_uci(mv)

        self.start_fen = board.fen()
        self.board = board

        meta = spec.meta
        self.meta = meta
        
        self.vs_stockfish = meta['vs_stockfish']
        # the engine playing one side (sf or lc0), or None in selfplay
        if self.vs_stockfish:
            self.expert, self.expert_is_white = "sf", meta['stockfish_is_white']
        elif meta.get('vs_leela'):
            self.expert, self.expert_is_white = "lc0", meta['lc0_is_white']
        else:
            self.expert, self.expert_is_white = None, False

        # if vs stockfish, we need to maintain a python-chess board as well
        self.python_chess_board = None
        if self.vs_stockfish:
            self.python_chess_board = chess.Board(self.board.fen())
        
        self.stockfish_is_white = meta['stockfish_is_white']
        self.sf_search_depth = []

        # scenario overrides are already applied to the spec's cfg
        self.tree = MCTSTree(self.board, self.config)
        self.sync_controller()
        self._prev_scout = {"calls": 0, "nodes": 0, "wins": 0, "losses": 0, "ms": 0.0}
        self.tree_data = {}
        self.moves_played = []
        self.recents = []
        
        self.resign_counter_white = 0
        self.resign_counter_black = 0
        self.outcome = None
        self.end_reason = ""
        self.plies = 0
        # set by the end_validation command: adjudicate as at max_game_length
        self.wrap_up = False
        self.mcts_sims_total = 0
        self.mcts_plies = 0
        self.sf_eval = None
        self.sf_wdl = None
        self.sf_mate = None

        self.expert_pending = False
        self.expert_ready = False
        self.expert_result = None
        # the expert's own search time for its pending move (SF's, from the
        # SF thread)
        self.expert_s = None
        self.tf_last_resolved = 0

        # set when to start checking for draw by agreement
        if self.config.use_eval_draw:
            self.next_eval_draw_check = self.config.eval_draw_min_plies
        else:
            self.next_eval_draw_check = 999

    def emit_header(self, model_epoch):
        """Two dicts: mem_summary (light index/telemetry essentials) and rest
        (seed, config, and replay fields). Merged they are the on-disk header;
        mem_summary alone is the index row. Called at game end, so outcome,
        history, and timing are final. model_epoch and game_end come from looper."""
        cfg = self.config
        game_end = _now()
        
        mem_summary = {
            "ts": self.started_at,
            "game_start": self.started_at,
            "game_end": game_end,
            "duration": game_end - self.started_at,
            "model_epoch": model_epoch,
            "game_id": self.game_id,
            "scenario": self.meta.get("scenario", ""),
            "plies": self.plies,
            "result": int(self.outcome or 0),
            "end_reason": self.end_reason,
            "vs_stockfish": self.vs_stockfish,
            "stockfish_color": self.stockfish_is_white,
            "vs_leela": self.expert == "lc0",
            "lc0_color": self.expert_is_white if self.expert == "lc0" else None,
            "sf_depth": self.meta.get("sf_depth"),
            "start_type": self.meta.get("start_type"),
            "mcts_sims_total": self.mcts_sims_total,
            "mcts_plies": self.mcts_plies,
            "start_fen": self.start_fen,
        }
        rest = {
            "run_tag": cfg.run_tag,
            "init_fen": self.init_fen,
            "start_ply": len(self.preopen_moves_uci),
            "preopen_moves_uci": self.preopen_moves_uci,
            "history_uci": self.board.history_uci(),
            "encoding": cfg.encoding_type,
            "c_puct": cfg.c_puct,
            "sims_ceiling": cfg.sims_ceiling,
            "sims_schedule": cfg.sims_schedule,
            "dirichlet_alpha": cfg.dirichlet_alpha,
            "dirichlet_eps": cfg.dirichlet_eps,
            "prior_uniform_eps": cfg.prior_uniform_eps,
            "fpu_reduction": cfg.fpu_reduction,
            "move_sample_temp_range": cfg.move_sample_temp_range,
            "move_sample_temp_plies": cfg.move_sample_temp_plies,
        }
        return mem_summary, rest

    def turn(self, return_bool=True):
        if return_bool:
            return self.board.white_to_move()
        return self.board.side_to_move()
    
    def is_expert_turn(self):
        return self.expert is not None and (self.expert_is_white == self.turn())

    def is_stockfish_turn(self):
        return self.expert == "sf" and self.is_expert_turn()

    def sync_controller(self, next_mover=False):
        """The search controller runs on xc0's own moves only; an expert's
        turns search to expert_move_sims with it off, and record nothing.
        next_mover: set it for the side about to move, before the tree
        advances, so the move's sims budget follows that side's setting."""
        expert = self.is_expert_turn() != (next_mover and self.expert is not None)
        on = self.config.ctrl_enable and not expert
        if self.tree.get_params("ctrl_enable")["ctrl_enable"] != on:
            self.tree.set_params(ctrl_enable=on,
                                 ctrl_record=on and bool(self.config.ctrl_data_keep))

    def probe_eligible(self):
        """xc0's coming move can be a probe: past PROBE_MIN_PLY, the parent
        |Q| and D under PROBE_MAX_Q and PROBE_MAX_D, the root not
        proven and more than PROBE_MAX_PIECES pieces."""
        t = self.tree
        if not t.get_params("ctrl_enable")["ctrl_enable"]:
            return False
        r = t.root()
        if r is not None and r.lo == r.hi:
            return False
        pieces = sum(c.isalpha() for c in self.board.fen().split()[0])
        return (self.board.history_size() > PROBE_MIN_PLY
                and abs(t.saved_parent_q) < PROBE_MAX_Q
                and t.saved_parent_pdraw < PROBE_MAX_D
                and pieces > PROBE_MAX_PIECES)

    def ctrl_pick(self, cs, root):
        """Why this search's check-ins leave the tree, or None: a probe, an
        extension, else a ctrl_data_sample draw that is not a proven mate."""
        cfg = self.config
        if not cfg.ctrl_data_keep:
            return None
        if self.tree.probe:
            return "probe"
        if cs.get("ext"):
            return "ext"
        proven = (self.tree.es_stop_reason in PROVEN_STOPS
                  or self.tree.sim_stop_reason in PROVEN_STOPS
                  or (root.lo == root.hi and root.lo != 0))
        if not proven and random.random() < cfg.ctrl_data_sample:
            return "random"
        return None

    def check_proven_adjudication(self, method, mv):
        """Return (winner_white_pov, pv_steps, proven_by) if this move should
        adjudicate on proven mate. Selfplay adjudicates on any proven win or
        loss (including SF/lc0 mate proofs); validation only claims victory
        when the moving engine proves its own win (never resigns on self-proven
        loss)."""
        cfg = self.config
        turn = self.turn()
        r = self.tree.root()

        if method not in EXPERT_METHODS:
            if not (cfg.sticky_bounds and r.lo == r.hi != 0):
                return 0, None, None
            winner = int(r.lo)
            if cfg.is_validation_run and (winner > 0) != turn:
                return 0, None, None
            if cfg.is_validation_run:
                return winner, None, "xc0"
            pv = self.tree.proven_pv() if hasattr(self.tree, "proven_pv") else []
            return winner, pv, "xc0"

        # Expert turn (SF / lc0): adjudicate in selfplay only
        if cfg.is_validation_run:
            return 0, None, None
        winner = 0
        proven_by = None
        max_p = 32
        if self.sf_mate:
            winner = (1 if self.sf_mate > 0 else -1) * (1 if turn else -1)
            proven_by = "sf"
            max_p = min(32, abs(int(self.sf_mate)) * 2 + 1)
        elif cfg.sticky_bounds and r.lo == r.hi != 0:
            winner = int(r.lo)
            proven_by = "xc0"
        if winner == 0:
            return 0, None, None
        pv = []
        if proven_by == "xc0" and hasattr(self.tree, "proven_pv"):
            pv = self.tree.proven_pv()
        elif hasattr(pyfastchess, "extract_proven_pv"):
            pv = pyfastchess.extract_proven_pv(self.board, winner, max_p, mv)
        return winner, pv, proven_by

    def adjudicate_proven_mate(self, winner, pv, root_mv, proven_by="xc0"):
        """Verify PV ends in checkmate, append remaining PV plies (after
        root_mv) with exact WDL/md/policy targets (selfplay only), and
        adjudicate the game as proven_mate."""
        cfg = self.config
        if (not cfg.is_validation_run and pv and pv[0]["uci"] == root_mv
                and len(pv) > 1):
            # Verify the PV actually reaches checkmate before writing any PV records
            check_b = fastboard(self.board.fen())
            pv_ok = True
            for step in pv[1:]:
                if check_b.is_game_over()[0] != "none":
                    pv_ok = False
                    break
                try:
                    check_b.push_uci(step["uci"])
                except Exception:
                    pv_ok = False
                    break
            if pv_ok and check_b.is_game_over()[0] == "checkmate":
                total_len = len(pv)
                # Sync ply 0 mate distance to verified PV length
                ply0 = self.tree_data.get(self.plies - 1)
                if ply0 is not None:
                    atk0 = bool(pv[0]["attacker"])
                    ply0["xc0_mate_distance"] = (
                        ((total_len + 1) // 2) if atk0 else -(total_len // 2)
                    )
                for i in range(1, total_len):
                    step = pv[i]
                    mv = step["uci"]
                    attacker = bool(step["attacker"])
                    rem = total_len - i
                    Y = (1.0, 0.0, 0.0) if attacker else (0.0, 0.0, 1.0)
                    md = ((rem + 1) // 2) if attacker else -(rem // 2)
                    pwht = 1.0 if attacker else 0.0
                    sparse_pol = (
                        build_proven_pv_policy(
                            self.board, step.get("co_mates"), mv, cfg.prior_clip_max
                        )
                        if attacker
                        else build_uniform_legal_policy(self.board)
                    )
                    rec = {
                        "move_played": mv,
                        "xc0_move": mv,
                        "sel_method": "proven_pv",
                        "stop_reason": "proven_pv",
                        "proven_by": proven_by,
                        "best_wdl": Y,
                        "Q_stm": 1.0 if attacker else -1.0,
                        "xc0_mate_distance": md,
                        "proven_pv_md": md,
                        "proven_pv_pwht": pwht,
                        "policy": sparse_pol,
                        "candidate_moves": [],
                    }
                    if cfg.encoding_type == "xc0-bpa":
                        rec["xc0bpa"] = self.board.encode("xc0-bpa")
                    elif cfg.encoding_type == "xc0h":
                        rec["xc0h"] = self.board.history_tokens(XC0H_K)
                    self.tree_data[self.plies] = rec
                    self.board.push_uci(mv)
                    if self.python_chess_board is not None:
                        self.python_chess_board.push(chess.Move.from_uci(mv))
                    self.moves_played.append(mv)
                    self.plies += 1

        self.outcome = float(winner)
        self.end_reason = "proven_mate"
        return True

    def push_move(self, mv, method, xc0_move):
        # Capture proven-mate adjudication state BEFORE advance_move wipes the tree
        proven_winner, proven_pv, proven_by = self.check_proven_adjudication(method, mv)
        # collect search data then push and update
        self.collect_tree_search_data(mv, method, xc0_move)
        terminal = self.advance_move(mv, method)
        if not terminal and proven_winner != 0:
            return self.adjudicate_proven_mate(
                proven_winner, proven_pv, mv, proven_by=proven_by
            )
        return terminal

    def advance_move(self, mv, method):
        if method not in EXPERT_METHODS:
            self.mcts_sims_total += self.tree.sims_completed_this_move
            self.mcts_plies += 1

        # advance tree (pushes move) and reset
        self.sync_controller(next_mover=True)
        self.tree.advance(self.board, mv)
        rate = (self.config.ctrl_data_probe
                if (self.config.ctrl_data_keep and not self.config.is_validation_run)
                else 0.0)
        probe = rate > 0 and self.probe_eligible() and random.random() < rate
        if probe or self.tree.probe:
            self.tree.set_probe(probe)

        # keep python chess board sync'd too
        if self.python_chess_board is not None:
            self.python_chess_board.push(chess.Move.from_uci(mv))
                                             
        self.tree.reset_for_new_move()
        self.moves_played.append(mv)
        self.plies += 1
        return self.check_for_terminal()
    
    def collect_tree_search_data(self, mv, method, xc0_move):
        root = self.tree.root()
        if not root.is_expanded:
            return
        
        sp = self.tree.get_params(
            "c_puct", "sims_max", "ctrl_enable", "ctrl_min_stop")
        c_puct = sp["c_puct"]

        # timing
        start = self.tree._move_started_at
        if start is None:
            start = _now()
            self.tree._move_started_at = start
        elapsed = _now() - start
    
        # C++ summaries
        avg_depth, max_depth = self.tree.depth_stats()
        details = getattr(self.tree, "cached_root_details", None)
        self.tree.cached_root_details = None
        if details is None:
            details = self.tree.root_child_details()

        sims = int(self.tree.sims_completed_this_move)
        total_children = len(details)
        visited_children = sum([1 for cd in details if cd.N > 0])

        turn = self.turn()  # STM, True = white

        # IMPORTANT: read node stats and encode the board BEFORE the move is
        # pushed, otherwise the values change.
        rw = root.nn_wdl_stm
        root_wdl_nn = (rnd(rw[0], 4), rnd(rw[1], 4), rnd(rw[2], 4))
        best_d = details[0]
        if best_d.n_done > 0:
            if turn:
                best_wdl = (rnd(best_d.win, 4), rnd(best_d.draw, 4), rnd(best_d.loss, 4))
            else:
                best_wdl = (rnd(best_d.loss, 4), rnd(best_d.draw, 4), rnd(best_d.win, 4))
        else:
            best_wdl = root_wdl_nn

        best_q = rnd(best_d.Q, 4)
        Q_white = best_q
        Q_stm = Q_white if turn else -Q_white
        # resignation reads the search WDL
        resign_q = best_wdl[0] - best_wdl[2]
        if self.is_stockfish_turn():
            Q_stm = self.sf_eval
            Q_white = Q_stm if turn else -Q_stm
            resign_q = Q_stm

        # keep a small list of items for gameplay checking
        self.recents.append((mv, Q_stm, Q_white, best_q, turn, resign_q))

        # boost-decided visits are left out of the policy target
        ucis = [cd.uci for cd in details]
        visits = [max(0, cd.N - cd.boosted_N) for cd in details]

        data = {
            "abs_ply": self.board.history_size(),
            "stm": turn,
            "move_played": mv,
            "xc0_move": xc0_move,
            "sel_method": method,
            "stop_reason": self.tree.sim_stop_reason,
            "time": rnd(elapsed, 3),
            # the expert's own search time; time is the looper's, request to
            # move played. None on xc0 plies
            "expert_move_time": None,
            "sims": sims,
            "sims_max": int(sp["sims_max"]),
            "best_wdl": best_wdl,
            "root_wdl_nn": root_wdl_nn,
            "root_mch_nn": rnd(root.nn_mch_stm, 4),
            "root_mch": rnd(root.mch if turn else -root.mch, 4),
            "raw_visits": build_raw_visits_sparse(self.board, ucis, visits),
            "avg_depth": rnd(avg_depth, 2), "max_depth": max_depth,
            "sharp_by_depth": list(self.tree.sharp_by_depth()),
            "children_visited": visited_children,
            "total_children": total_children,
        }
        if self.config.encoding_type == "xc0-bpa":
            data["xc0bpa"] = np.asarray(self.board.encode("xc0-bpa"), dtype=np.uint8)
        else:
            data["xc0h"] = np.asarray(self.board.history_tokens(XC0H_K), dtype=np.int16)
        # xc0's proven mates, pov_mate convention
        played = next((cd for cd in details if cd.uci == mv), None)
        data["xc0_mate_distance"] = proven_mate(root.lo, root.hi, root.end_plies, turn)
        data["xc0_played_mate_distance"] = 0 if played is None else proven_mate(
            played.lo, played.hi, played.end_plies + 1, turn)
        if self.is_stockfish_turn():
            # SF's tanh(cp) value and WDL head at play time, STM-POV
            data["sf_value"] = rnd(self.sf_eval, 4)
            if self.expert_s is not None:
                data["expert_move_time"] = rnd(self.expert_s, 3)
            if self.sf_wdl is not None:
                data["sf_wdl"] = tuple(rnd(x, 4) for x in self.sf_wdl)
            # SF plays its own best move, so the move's mate is the position's
            data["mate_distance"] = data["played_mate_distance"] = self.sf_mate
            data["mate_distance_source"] = "sf"
        # rescore's controller stats; the lean log keeps the heads and rejections
        if sp["ctrl_enable"]:
            data["ctrl_sum"] = cs = self.tree.get_ctrl_summary()
            # a picked search's check-ins, for rescore's controller data
            pick = self.ctrl_pick(cs, root)
            if pick:
                data["ctrl"] = self.tree.get_ctrl_record()
                data["ctrl_pick"] = pick
                data["ctrl_min_stop"] = int(sp["ctrl_min_stop"])

        # per-ply mate scout delta (reviewable logs only)
        cur_sc = self.tree.get_scout_stats()
        prev_sc = self._prev_scout
        d_calls = int(cur_sc["calls"] - prev_sc["calls"])
        if d_calls > 0:
            data["scout"] = {
                "calls": d_calls,
                "wins": int(cur_sc["wins"] - prev_sc["wins"]),
                "losses": int(cur_sc["losses"] - prev_sc["losses"]),
                "nodes": int(cur_sc["nodes"] - prev_sc["nodes"]),
                "ms": rnd(cur_sc["ms"] - prev_sc["ms"], 3),
            }
        self._prev_scout = cur_sc

        # sumN for U term
        sumN = max(1, root.N)

        candidate_moves = []
        for cd in details:
            U = c_puct * cd.prior * (sumN ** 0.5) / (1 + cd.N)
            cm = {
                "uci": cd.uci, "visits": cd.N,
                "visit_share": cd.visit_share, "last_visit": cd.last_visit,
                "Q": rnd(cd.Q, 4), "P": rnd(cd.prior, 4),
                "P_raw": rnd(cd.raw_prior, 4), "U": rnd(U, 4),
                "Qema": rnd(cd.Qema, 4), "Qdelta_sign": rnd(cd.Qdelta_sign, 4),
                "boosted": cd.boosted_N,
                "mch": rnd(cd.mch, 4),
                "nn_mch": rnd(cd.nn_mch, 4),
                "Q_draw": rnd(cd.draw, 4) if cd.n_done > 0 else float("nan"),
                "is_terminal": cd.is_terminal,
            }
            
            candidate_moves.append(cm)
        data["candidate_moves"] = candidate_moves

        # pv traces Xerces's choice; pv_played traces the move actually played
        # when it differs (sampled or an expert's)
        pv_start = xerces_pick = xc0_move or mv
        pv = self.pv_dicts(pv_start)
        pv_played = self.pv_dicts(mv) if mv != xerces_pick else None
        data["pv"] = pv
        data["pv_played"] = pv_played
        data["pv_len"] = len(pv)
        data["pv_played_len"] = None if pv_played is None else len(pv_played)

        self.tree_data[self.plies] = data

    def pv_dicts(self, start):
        return [{"uci": x.uci, "visits": int(x.visits), "P": rnd(x.P, 4),
                 "Q": rnd(x.Q, 4), "mch": rnd(x.mch, 4)}
                for x in self.tree.principal_variation(PV_MAX, start)]

    def set_expert_result(self, result, expert_s=None):
        self.expert_result = result
        self.expert_s = expert_s
        self.expert_ready = True

    def apply_expert_result(self, result, expert="sf"):
        """Play the expert's move. xc0_move is xc0's most-visited pick. An lc0
        reply with no record is played by xc0 from its own search, as an xc0
        ply."""
        method, stop = EXPERT_CODES[expert]
        self.expert_result = None
        self.expert_ready = False
        self.expert_pending = False
        if expert == "lc0" and not result.get("record"):
            return self.make_move_from_tree()
        self.tree.sim_stop_reason = stop
        xc0_move, _ = self.tree.select_xerces_top_move()
        if expert == "lc0":
            return self.play_lc0_reply(result["record"], method, xc0_move)

        sf_v, best_move, self.sf_wdl, self.sf_mate = result
        self.sf_eval = sf_v
        return self.push_move(best_move, method, xc0_move)

    def play_lc0_reply(self, lc0, method, xc0_move):
        """lc0's search becomes the ply's record. The NN fields (P_raw, P,
        root_wdl_nn, xc0h) stay xc0's, read from its own search of the same
        position, so rescore scores lc0's target against xc0's net with the
        code it runs on every xc0 ply."""
        mv = lc0["move_played"]
        start = self.tree._move_started_at
        self.collect_tree_search_data(mv, method, xc0_move)
        own = self.tree_data.get(self.plies)

        rec = {k: v for k, v in lc0.items() if k not in LC0_DROP_FIELDS}
        # time is the looper's, the server's search time goes to
        # expert_move_time
        rec.update(move_played=mv, xc0_move=xc0_move, sel_method=method,
                   stop_reason=self.tree.sim_stop_reason,
                   time=(own["time"] if own is not None
                         else rnd(_now() - start, 3) if start is not None else None),
                   expert_move_time=lc0.get("time"))
        if own is not None:
            for k in ("root_wdl_nn", "root_mch_nn", "root_mch", "xc0h", "xc0bpa"):
                if k in own:
                    rec[k] = own[k]
            priors = {c["uci"]: (c["P_raw"], c["P"]) for c in own["candidate_moves"]}
            rec["candidate_moves"] = [
                {**c, "P_raw": priors.get(c["uci"], (0.0, 0.0))[0],
                 "P": priors.get(c["uci"], (0.0, 0.0))[1]}
                for c in lc0["candidate_moves"]]
        else:
            print(f"[game {self.game_id[:8]}] ply {self.plies}: xc0 never "
                  f"searched the lc0 turn, its NN fields are lc0's", flush=True)
        self.tree_data[self.plies] = rec

        # resign and draw checks read the expert's value, as on SF turns
        turn = self.turn()
        q = rec["best_wdl"][0] - rec["best_wdl"][2]
        q_white = q if turn else -q
        entry = (mv, q, q_white, q_white, turn, q)
        if own is not None:
            self.recents[-1] = entry
        else:
            self.recents.append(entry)
        # Capture lc0 or xc0 proven mate before advance_move wipes the tree
        proven_winner, proven_pv, proven_by = 0, None, None
        if not self.config.is_validation_run:
            if lc0.get("proven_winner"):
                proven_winner = int(lc0["proven_winner"])
                proven_pv = lc0.get("proven_pv") or []
                proven_by = lc0.get("proven_by", "lc0")
            elif self.config.sticky_bounds:
                r = self.tree.root()
                if r.lo == r.hi != 0:
                    proven_winner = int(r.lo)
                    proven_pv = (
                        self.tree.proven_pv() if hasattr(self.tree, "proven_pv") else []
                    )
                    proven_by = "xc0"

        terminal = self.advance_move(mv, method)
        if not terminal and proven_winner != 0:
            return self.adjudicate_proven_mate(
                proven_winner, proven_pv, mv, proven_by=proven_by
            )
        return terminal

    def make_move_from_tree(self):
        """ Play best-by-visits  """
        root = self.tree.root()
        if not root.is_expanded:
            return False

        mv, method, xc0_mv = self.tree.best()
        if mv is None:
            return False
        
        return self.push_move(mv, method, xc0_mv)

    def check_for_eval_draw(self, cfg):
        n_last = cfg.eval_draw_span
        thresh_d = cfg.eval_draw_thresh
            
        # if we don't yet have a full window, schedule when we will
        if len(self.recents) < n_last:
            needed = n_last - len(self.recents)
            self.next_eval_draw_check = self.plies + needed
            return False
        
        # check and see if we've passed the test, if not when to check again
        violated = False
        violating_index = None
        for i, r in enumerate(reversed(self.recents[-n_last:])):
            # r is a tuple: (mv, Q_stm, Q_white, best_q, turn, resign_q)
            if abs(r[1]) > thresh_d:
                violated = True
                violating_index = i
                break
        
        # dont test again until its possible to have an eval_draw
        if violated:            
            needed = n_last - violating_index
            self.next_eval_draw_check = self.plies + needed
            return False

        # no eval draws with queen(s) on the board.
        if self.board.any_queens():
            return False
        
        # if here, agree to draw
        else:
            return True
    
    def check_for_terminal(self):
        cfg = self.config
        # look for conventional terminal states
        reason, result = self.board.is_game_over()
        if reason != 'none':
            self.outcome = terminal_value_white_pov(self.board)
            self.end_reason = reason
            return True

        # resignation: hits count from the first ply, so a resignation can
        # land on resign_min_plies itself
        if cfg.allow_resignation and self.recents:
            _, _, _, _, turn, resign_q = self.recents[-1]
            if turn:
                if resign_q < -cfg.resign_threshold:
                    self.resign_counter_white += 1
                else:
                    self.resign_counter_white = 0
            else:
                if resign_q < -cfg.resign_threshold:
                    self.resign_counter_black += 1
                else:
                    self.resign_counter_black = 0

            if self.plies >= cfg.resign_min_plies:
                if self.resign_counter_white >= cfg.resign_consecutive:
                    self.outcome = -1.0
                    self.end_reason = "resign"
                    return True
                if self.resign_counter_black >= cfg.resign_consecutive:
                    self.outcome = 1.0
                    self.end_reason = "resign"
                    return True

        # Syzygy probe if few pieces
        # flip syzygy on if about to end due to length
        if cfg.use_syzygy or (self.plies >= cfg.max_game_length):
            if self.board.piece_count() <= 5:
                # may not work so just go as normal
                try:
                    outcomes = {-2: -1, -1:-1, 0:0, 1:1, 2:1}
                    # gotta flip back to python chess here
                    chess_board = chess.Board(self.board.fen())
                    table_res = get_tablebase().probe_wdl(chess_board)

                    # -1 and 1 are not guaranteed winners
                    if table_res in [-2, 0, 2]:
                        table_res = table_res if chess_board.turn else -1*table_res
                        self.outcome = outcomes[table_res]
                        self.end_reason = "syzygy"
                        return True
                except:
                    pass

        # check for draws based on eval or move limit
        if self.plies >= self.next_eval_draw_check:
            if self.check_for_eval_draw(cfg):
                self.outcome = 0.0
                self.end_reason = "eval_draw"
                return True

        # check for overall game_length limit
        if self.plies > cfg.max_game_length or self.wrap_up:
            self.outcome = 0.0
            self.end_reason = "max_length"
            if len(self.recents) >= MAX_LENGTH_ADJ_N:
                last = self.recents[-MAX_LENGTH_ADJ_N:]
                q = np.mean([r[5] if r[4] else -r[5] for r in last])
                if abs(q) >= MAX_LENGTH_ADJ_THRESH:
                    self.outcome = float(np.sign(q))
                    self.end_reason = "resign (max_length)"
                else:
                    self.end_reason = "eval_draw (max_length)"
            return True
        # if we made it here the game is active
        return False
