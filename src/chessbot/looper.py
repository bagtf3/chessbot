import os, pickle
import pathlib
import time, gc

import threading
from queue import Queue, Empty

import chess
import chess.engine

from chessbot.utils import score_to_value_stm_pov_tanh

now = time.time

import numpy as np
from pyfastchess import (
    raw_cache_bulk_insert_np, priors_cache_clear, priors_cache_stats, MCTSForest
)

from chessbot import SF_LOC, CTRL_MODEL

from chessbot.infer_ort_trt import make_ort_trt_infer

from chessbot.mcts_utils import ChessGame, micro_batch_for
from chessbot.utils import RateMeter, ema_step, sf_eval, next_model_epoch

# telemetry smoothing, counted in pushes rather than seconds. sims/move is
# deliberately faster: it should visibly react to validation and hard probes.
RATE_EMA_SPAN = 8
# lc0 runs in short demand-driven bursts, so its rates track a shorter window
LC0_RATE_EMA_SPAN = 3
SPM_EMA_SPAN = 3
# observed xc0 fleet totals; each worker seeds its rate EMAs with its share
RATE_SEED_MPS = 31.0
RATE_SEED_LPS = 37962.5

# priors-cache fields that accumulate in C++ rather than reading as a gauge
CACHE_COUNTERS = ("queries", "hits", "evictions", "trunc_hits", "invariant_fails")

# matches try_break in pyfastchess collect_many_leaves: one leaf per descent,
# so a call that returns this many leaves was cut off by the descent cap
COLLECT_DESCENT_CAP = 1000

# one paired_validation spec pulls up to this many in a burst, over
# games_at_once if need be, so a batch starts at once instead of trickling in
# as selfplay games finish
VAL_OVERFILL = 64
# post-rebuild cache hits are suppressed until the rebuilt tree either passes
# the pre-rebuild sim count or evaluates this many new NN leaves
REBUILD_NEW_NN_RESUME = 16


class CallTotals:
    """Running column sums of the per-call rows from process_results, plus the
    number of calls, so a telemetry push never has to convert every row."""

    N_COLS = 26

    def __init__(self):
        self.reset()

    def reset(self):
        self.cols = [0] * self.N_COLS
        self.n = 0
        self.scout_max_ply = 0

    def add(self, row, scout_max_ply=0):
        cols = self.cols
        for i, v in enumerate(row):
            cols[i] += v
        self.n += 1
        if scout_max_ply > self.scout_max_ply:
            self.scout_max_ply = scout_max_ply


def is_validation(meta):
    return meta.get("scenario") == "paired_validation"


class GameLooper(object):
    """
    Orchestrates N games concurrently, central batching, caches, and training.
    """
    def __init__(self, model, cfg, recent_q, telem_q, msg_q, game_queue=None, sf_queue=None,
                 remote=None, lc0_link=None, sf_link=None):
        self.id = cfg.id
        self.config = cfg
        self.recent_games_q = recent_q
        self.telemetry_q = telem_q
        self.msg_q = msg_q
        self.game_queue = game_queue
        self.sf_queue = sf_queue
        self.unpause_queued = False
        # model epoch carried by the last unpause; the runner owns the count
        self.unpause_epoch = None
        self.stop_at_empty = False
        self.games_finished = 0
        self.active_games = []
        # games waiting on an expert's move, by game_id
        self.expert_games = {}
        self.sf_thread = None  # lazy-initialized on first vs_stockfish game
        self.sf_teardown_pending = False
        # set while paused with GPU sessions dropped; the runner waits on it
        # before letting a retrain allocate
        self.release_ev = None
        # xc0 inference-server slot; set, the worker holds no GPU session
        self.remote = remote
        # (client id, router in_q, reply queue) to the lc0 server, or None
        self.lc0_link = lc0_link
        # (client id, sf_server in_q, reply queue) to unified SFServer, or None
        self.sf_link = sf_link
        self.forest = MCTSForest()

        # the search controller lives in C++ (one model per process); trees
        # with ctrl_enable refuse to build without it, so it loads before
        # the first game. load_reload_model reports both loads as one line.
        if CTRL_MODEL:
            import pyfastchess
            try:
                meta = pyfastchess.load_search_controller(CTRL_MODEL)
                # Qema / Qdelta features depend on the EMA spans they were
                # collected under
                for k in ("qema_span", "qdelta_span"):
                    if cfg.ctrl_enable and k in meta and meta[k] != getattr(cfg, k):
                        raise ValueError(f"{k} {getattr(cfg, k)} does not match "
                                         f"the controller's {meta[k]}")
            except Exception as e:
                print(f"{self.load_tag()} load FAILED: controller "
                      f"{CTRL_MODEL}: {e}", flush=True)
                raise

        self.pull_from_queue()

        self.model = model
        
        # pulls in model from config and XLA compilers inferencer
        self.load_reload_model()
        
        self.n_retrains = 0
        
        self.run_start = now()
        self.mps = RateMeter("moves")
        self.lps = RateMeter("leafs")
        self.mps_ema = self.lps_ema = None
        if self.config.telemetry_kind == "xc0":
            share = max(1, self.config.n_workers)
            self.mps_ema = RATE_SEED_MPS / share
            self.lps_ema = RATE_SEED_LPS / share
        self.spm_ema = None
        self.npm_ema = None
        self.nps_ema = None
        self.win_moves = 0
        self.win_final_sims = 0
        self.rate_pushes = 0
        self.cache_hit_ema = None
        self.cache_prev = {}
        self.last_stats_log = now()
        self.prediction_times = []
        # seconds from a vs_leela request going out to lc0's move being played
        self.lc0_move_times = []
        # the lc0 server's own search time for those moves
        self.lc0_srv_times = []
        self.infer_gaps = []
        self.last_infer_end = None


    def tear_down_sf(self):
        """Drop the Stockfish engine. Safe to call when there is none.

        The engine holds the depth it was built with, so dropping it between
        validation batches is what lets a bumped ladder take effect.
        """
        if self.sf_thread is not None:
            self.sf_thread.close()
            self.sf_thread = None

    def close(self):
        self.tear_down_sf()



    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def load_tag(self):
        kind = 'lc0' if self.id.startswith('lc0') else 'xc0'
        wid = self.id[3:] if kind == 'lc0' else self.id
        return f'[worker {kind} {wid:<4}]'

    def load_reload_model(self):
        """Load the policy/value model. Prints one line per worker: load OK
        once it and the controller (loaded in __init__) are both up, or what
        failed."""
        try:
            self.load_policy_value_model()
        except Exception as e:
            print(f'{self.load_tag()} load FAILED: model: {e}', flush=True)
            raise
        print(f'{self.load_tag()} load: OK', flush=True)

    def load_policy_value_model(self):
        cfg = self.config
        encoding = cfg.encoding_type
        if encoding not in ("xc0", "lc0", "xc0h", "xc0-bpa"):
            raise RuntimeError(f"unknown encoding_type {encoding!r}")

        # the encoder is chosen SOLELY by encoding_type -- never by the backend.
        if encoding == "lc0":
            self.batch_encoder = self.forest.get_all_lc0_features
        elif encoding == "xc0-bpa":
            self.batch_encoder = self.forest.get_all_leaf_rows
        elif encoding == "xc0h":
            self.batch_encoder = self.forest.get_all_history_tokens
        else:
            self.batch_encoder = self.forest.get_all_encoded

        if self.remote is not None:
            from chessbot.infer_server import make_remote_infer
            self.model, self.infer = None, make_remote_infer(self.remote)

        elif cfg.inference_backend == "ort_trt":
            self.model, self.infer = make_ort_trt_infer(
                cfg.onnx_path,
                cfg.trt_model_name,
                cfg.trt_cache,
                cfg.macro_batch,
                encoding_type=encoding,
            )

        elif cfg.inference_backend == "lc0_trt":
            if encoding != "lc0":
                raise RuntimeError(
                    "lc0_trt inference requires encoding_type='lc0' (real Leela "
                    "reads 112x8x8 planes); got encoding_type=%r" % encoding)
            
            from chessbot.lc0_utils import make_lc0_trt_session, make_lc0_infer
            lc0_model = cfg.lc0_distill_model_name or os.getenv('LC0_DISTILL_MODEL', '')
            lc0_cache = os.getenv('LC0_DISTILL_TRT_CACHE', '')
            if not lc0_model or not lc0_cache:
                raise RuntimeError(
                    "lc0_trt requires lc0_distill_model_name and LC0_DISTILL_TRT_CACHE"
                )

            lc0_onnx = os.path.join(lc0_cache, f'{lc0_model}.onnx')
            sess = make_lc0_trt_session(
                lc0_onnx, lc0_model, lc0_cache, cfg.macro_batch,
            )
            self.model = sess
            self.infer = make_lc0_infer(sess)


    def check_for_pause(self):
        """
        Drain msg_q (non-blocking). Return True if a pause was requested.

        Important: do NOT discard "unpause" if it arrives early. Buffer it so a later
        pause_wait_and_reload() will not deadlock waiting for an unpause that was
        already consumed.
        """
        while True:
            try:
                msg = self.msg_q.get_nowait()
            except Empty:
                return False

            cmd = msg.get("cmd") if isinstance(msg, dict) else msg

            if cmd == "pause":
                return True

            if cmd == "unpause":
                self.unpause_queued = True
                self.take_unpause_epoch(msg)
                continue

            self.handle_side_cmd(cmd)

    def take_unpause_epoch(self, msg):
        if isinstance(msg, dict) and msg.get("epoch") is not None:
            self.unpause_epoch = int(msg["epoch"])

    def handle_side_cmd(self, cmd):
        """Commands other than pause/unpause, honored paused or not."""
        if cmd == "drain_and_stop":
            self.stop_at_empty = True

        elif cmd == "clear_sf_hash":
            if self.sf_thread is not None:
                self.sf_thread.clear_hash()

        elif cmd == "end_validation":
            for g in self.active_games:
                if is_validation(g.meta):
                    g.wrap_up = True

        elif cmd == "tear_down_sf":
            # never mid-game: an active vs_stockfish game still needs the
            # engine, so defer and let the run loop retry
            if any(g.vs_stockfish for g in self.active_games):
                self.sf_teardown_pending = True
            else:
                self.tear_down_sf()

    def pause_wait_and_reload(self):
        """
        Pause hard: stop TF preds, tear down GPU objects, then wait until "unpause".
        After "unpause", reload model + infer and return.

        If "unpause" arrived early and was buffered, do not block.
        """
        del self.infer
        self.infer = None

        del self.model
        self.model = None

        # SF engines go too; a request still in flight is resubmitted to the
        # engine rebuilt on the next SF turn
        self.tear_down_sf()
        self.sf_teardown_pending = False
        for g in self.active_games:
            if g.expert == "sf" and g.expert_pending and not g.expert_ready:
                g.expert_pending = False

        # ort_trt and lc0_trt manage their own device memory, so there is
        # nothing to reclaim here beyond the python side
        gc.collect()

        self.drop_caches()

        if self.release_ev is not None:
            self.release_ev.set()

        if self.unpause_queued:
            self.unpause_queued = False
        else:
            while True:
                msg = self.msg_q.get()
                cmd = msg.get("cmd") if isinstance(msg, dict) else msg

                if cmd == "unpause":
                    self.take_unpause_epoch(msg)
                    break

                if cmd != "pause":
                    self.handle_side_cmd(cmd)

        if self.release_ev is not None:
            self.release_ev.clear()
        self.load_reload_model()

        if self.unpause_epoch is not None:
            self.n_retrains = self.unpause_epoch

    def drop_caches(self):
        """NN caches go on a pause: the next model is a new net."""
        priors_cache_clear()

    def pull_from_queue(self):
        games_at_once = self.config.games_at_once
        # keep draining until full or both queues empty
        while len(self.active_games) < games_at_once:
            spec = None
            if self.sf_queue is not None:
                try:
                    spec = self.sf_queue.get_nowait()
                except Exception:
                    pass
            if spec is None:
                try:
                    spec = self.game_queue.get_nowait()
                except Exception:
                    break

            if is_validation(spec.meta):
                self.validation_burst(spec)
            else:
                self.add_game(spec)

    def validation_burst(self, spec):
        """Pull validation specs until VAL_OVERFILL, an empty queue, or a
        non-validation spec, which ends the burst and goes to the back.
        Validation games are parked up front, behind the ones already in
        progress, so each pass serves them before selfplay."""
        n = 0
        while spec is not None and is_validation(spec.meta):
            n_val = sum(is_validation(g.meta) for g in self.active_games)
            self.add_game(spec, at=n_val)
            n += 1
            spec = None
            if n < VAL_OVERFILL:
                try:
                    spec = self.game_queue.get_nowait()
                except Exception:
                    pass
        if spec is not None:
            self.add_game(spec)

    def add_game(self, spec, at=None):
        if spec.meta.get("vs_stockfish") and self.sf_link is None:
            self.ensure_sf_thread(spec.cfg)

        cg = ChessGame(spec=spec)
        if at is None:
            self.active_games.append(cg)
        else:
            self.active_games.insert(at, cg)
        self.forest.add_tree(cg.tree)

    def submit_expert(self, game):
        """Ask the game's expert for its move; the reply lands through
        set_expert_result."""
        self.expert_games[game.game_id] = game
        game.expert_pending = True
        if game.expert == "lc0":
            game.expert_asked_at = now()
            cid, in_q, _ = self.lc0_link
            in_q.put({"client": cid, "req": {
                "fen": game.init_fen,
                "moves": list(game.preopen_moves_uci) + list(game.moves_played),
                "mode": "vs_leela", "priority": True,
                "meta": {"game_id": game.game_id}}})
            return
        # vs_stockfish openings sample SF's move; validation and later
        # plies never do
        explore = (game.meta.get("scenario") == "vs_stockfish"
                   and game.python_chess_board.ply() < SF_EXPLORE_PLIES)
        if self.sf_link is not None:
            cid, sf_in_q, _ = self.sf_link
            prio = 0 if is_validation(game.meta) else 1
            sf_in_q.put({"client": cid, "req": {
                "kind": "move",
                "fen": game.python_chess_board.fen(),
                "depth": game.meta.get("sf_depth") or game.config.sf_validation_depth,
                "explore": explore,
                "priority": prio,
                "meta": {"game_id": game.game_id},
            }})
            return
        self.ensure_sf_thread(game.config)
        self.sf_thread.submit(game.game_id, game.python_chess_board,
                              depth=game.meta.get("sf_depth"), explore=explore)

    def drain_sf_replies(self):
        """SF moves from unified SFServer for this worker's vs_stockfish and
        paired_validation games."""
        if self.sf_link is None:
            return
        reply_q = self.sf_link[2]
        while True:
            try:
                rep = reply_q.get_nowait()
            except Empty:
                return
            g = self.expert_games.get((rep.get("meta") or {}).get("game_id"))
            if g is None or g.expert != "sf":
                continue
            res_tup = rep.get("res_tup")
            if res_tup is None:
                print(f"[sf] failed after retries for game {g.game_id[:8]} ply {g.plies} "
                      f"({rep.get('error')}), xc0 plays the turn", flush=True)
            g.set_expert_result(res_tup, rep.get("elapsed", 0.0))

    def drain_lc0_replies(self):
        """lc0 moves for this worker's vs_leela games. A reply for a game this
        worker no longer has (a predecessor's, or one already finished) is
        dropped. A reply with no record is logged and xc0 plays that turn."""
        if self.lc0_link is None:
            return
        reply_q = self.lc0_link[2]
        while True:
            try:
                rep = reply_q.get_nowait()
            except Empty:
                return
            g = self.expert_games.get((rep.get("meta") or {}).get("game_id"))
            if g is None or g.expert != "lc0":
                continue
            if not rep.get("record"):
                print(f"[lc0] no record for game {g.game_id[:8]} ply {g.plies} "
                      f"(rid {rep.get('rid')}), xc0 plays the turn", flush=True)
            g.set_expert_result(rep)

    def ensure_sf_thread(self, cfg):
        if self.sf_thread is None:
            # default depth only; every request carries the spec's sf_depth
            self.sf_thread = StockfishThread(cfg.sf_config, cfg.sf_validation_depth)
            self.sf_thread.start()

    def run(self, stop_event=None, wait_time=600):
        """
        Main loop. Each round: for each game either let SF move (if applicable)
        or run MCTS step (collect/predict/apply).
        """

        cfg = self.config
        mps = self.mps

        # nn macro batch
        macro = cfg.macro_batch
        
        #(batch size, target), counts returned
        pred_fill, counts, mbs_used = [], CallTotals(), []
        finished_ids = set()
        #passes_since_trigger = 0
        while True:
            # check a few stopping conditions 
            if stop_event is not None:
                if stop_event.is_set():
                    return
            
            if finished_ids:
                self.active_games = [
                    g for g in self.active_games
                    if g.game_id not in finished_ids
                ]
            
            # add in more games if needed
            self.pull_from_queue()

            if not self.active_games:
                if self.stop_at_empty:
                    break
                # queue transiently empty -- wait for the parent to refill
                for _ in range(wait_time):
                    time.sleep(0.5)
                    # idle still holds the GPU session, so a pause must land
                    # here too or a retrain trains on top of it
                    if self.check_for_pause():
                        self.pause_wait_and_reload()
                    self.pull_from_queue()
                    if self.active_games:
                        break
                if not self.active_games:
                    break
            
            if self.check_for_pause():
                self.pause_wait_and_reload()

            # a teardown that arrived mid-game retries here until the last
            # vs_stockfish game has drained out
            if self.sf_teardown_pending:
                if not any(g.vs_stockfish for g in self.active_games):
                    self.tear_down_sf()
                    self.sf_teardown_pending = False

            # drain sf thread queue
            if self.sf_thread is not None:
                sf_results = self.sf_thread.drain()
                if sf_results:
                    for tup in sf_results:
                        if tup[0] == "__error__":
                            raise tup[1]

                        game_id, res_tup, sf_s = tup
                        self.expert_games[game_id].set_expert_result(res_tup, sf_s)

            self.drain_sf_replies()
            self.drain_lc0_replies()

            # every pass fills from the top of the list until the batch is full
            # or the list runs out, so the oldest games finish first
            filled = 0
            finished = []
            self.forest.resolve_all_inflight()
            for game in self.active_games:
                g_mbs = micro_batch_for(game.tree, game.config)
                expert_terminal, mcts_terminal = False, False

                # on an expert's turn, play its move once it is back and
                # xc0 has searched to expert_move_sims; never block
                if game.is_expert_turn():
                    if not game.expert_pending:
                        self.submit_expert(game)

                    if (game.tree.sims_completed_this_move
                            >= game.config.expert_move_sims
                            or bool(game.tree.es_stop_reason)):
                        if game.expert_pending and game.expert_ready:
                            if game.expert == "lc0":
                                self.lc0_move_times.append(
                                    now() - game.expert_asked_at)
                                srv = (game.expert_result.get("record")
                                       or {}).get("time")
                                if srv is not None:
                                    self.lc0_srv_times.append(srv)
                            move_sims = int(game.tree.sims_completed_this_move)
                            if game.expert == "sf" and game.expert_result is None:
                                game.expert_pending = False
                                game.expert_ready = False
                                expert_terminal = game.make_move_from_tree()
                            else:
                                expert_terminal = game.apply_expert_result(
                                    game.expert_result, game.expert)
                            self.win_moves += 1
                            self.win_final_sims += move_sims
                            mps.tick(1)
                        else:
                            continue

                # if this game has reached its local sim budget, make the move
                elif game.tree.stop_simulating():
                    # xerces plays from tree
                    move_sims = int(game.tree.sims_completed_this_move)
                    mcts_terminal = game.make_move_from_tree()
                    self.win_moves += 1
                    self.win_final_sims += move_sims
                    mps.tick(1)

                # terminal check. do not sim on a finished game
                if expert_terminal or mcts_terminal:
                    self.forest.pop_tree(game.tree)
                    self.finalize_game_data(game)
                    finished.append(game.game_id)
                    self.expert_games.pop(game.game_id, None)
                    continue

                # count_new never exceeds the ask, so the batch can't overfill
                this_mbs = min(g_mbs, macro - filled)
                res = game.tree.collect_many_leaves(this_mbs)
                nn, n_leafs = self.process_results(
                    res, counts, this_mbs, g_mbs, tree=game.tree)
                mbs_used.append(this_mbs)
                filled += nn

                # update sim count
                game.tree.sims_completed_this_move += n_leafs

                if filled >= macro:
                    break

            keys_np, enc_np = self.batch_encoder()
            if len(keys_np):
                for i in range(0, len(keys_np), macro):
                    pred_fill.append(
                        self.format_and_predict(keys_np[i:i+macro], enc_np[i:i+macro])
                    )

            if self.maybe_push_telemetry(counts, pred_fill, mbs_used, force=False):
                self.prediction_times.clear()
                self.lc0_move_times.clear()
                self.lc0_srv_times.clear()
                self.infer_gaps.clear()
                counts.reset(); pred_fill.clear(); mbs_used.clear()
            
            if finished:
                finished_ids.update(finished)
            
        self.maybe_push_telemetry(counts, pred_fill, mbs_used, force=True)
        return 0

    def process_results(self, res, counts, asked, sched, tree=None):
        nn = res.count_new
        nt = res.count_terminal
        nc = res.count_cached

        bl = res.total_blocked
        pu = res.total_puct

        mv = res.total_must_visit

        sk = res.total_skipped
        pr = res.total_pruned
        pen = res.total_penalty
        dp = res.total_depth
        sh = res.total_sharp
        sc = res.total_scout
        sf = res.total_scout_found
        su = res.total_scout_us
        sn = res.total_scout_nodes
        sd = res.total_scout_depth
        shp = res.total_scout_hit_ply
        smp = res.max_scout_hit_ply

        n_leafs = nn + nc + nt
        self.lps.tick(n_leafs)

        suppress_cache = False
        if tree is not None and tree.rb_prior_sims > 0:
            tree.rb_new_since += nn
            if (tree.sims_completed_this_move + n_leafs <= tree.rb_prior_sims
                    and tree.rb_new_since < REBUILD_NEW_NN_RESUME):
                suppress_cache = True
            else:
                tree.rb_prior_sims = 0
                tree.rb_new_since = 0
        nc_clean = 0 if suppress_cache else nc
        leafs_clean = nn + nt + nc_clean

        fastpaths = nt + nc
        f_stop = int(n_leafs >= COLLECT_DESCENT_CAP)
        # came back with fewer new leaves than asked: blocked or early stop
        short = int(not f_stop and nn < asked)

        # the call's step in mbs_schedule: 2 or less, 4, 8, 16 and up
        step = [sched <= 2, 2 < sched <= 4, 4 < sched <= 8, sched > 8]
        counts.add((
            nn, fastpaths, nt, nc, f_stop, short,
            bl, pu, mv, sk, pr, pen, dp, sh, sc, sf, su, sn, sd, shp, *map(int, step),
            nc_clean, leafs_clean,
        ), scout_max_ply=smp)

        return nn, n_leafs

    def format_and_predict(self, keys_np, boards_np):
        """
        keys_np: uint64[B] zobrist keys
        boards_np: encoded boards from batch_encoder -- xc0 tokens (B, 64) int16
        or lc0 planes (B, 112, 8, 8) uint8, per cfg.encoding_type. self.infer owns
        the dtype/rule50 conversion for the active encoding.

        Runs inference and writes into the raw policy cache as (zobrist, value, probs).
        Masking/softmax is applied in C++ build_priors.
        """
        B = len(keys_np)
        if B == 0:
            return
        start = now()
        if self.last_infer_end is not None:
            self.infer_gaps.append(start - self.last_infer_end)

        out = self.infer((boards_np,))
        if len(out) == 3:
            probs_np, vals_np, mch_np = out
        else:
            probs_np, vals_np = out
            mch_np = None
        raw_cache_bulk_insert_np(keys_np, vals_np, probs_np, mch_np)
        self.last_infer_end = now()
        self.prediction_times.append(self.last_infer_end - start)
        
        return B

    def finalize_game_data(self, game):
        """
        Attach the final scalar outcome to every per-move example and enqueue.
        Outcome is already white-POV (-1/0/+1) and does not need flipping.
        """

        # mem_summary = light index/telemetry essentials; rest = seed/config/
        # replay fields. merged they are the on-disk header.
        mem_summary, rest = game.emit_header(self.n_retrains)

        # game.config, not self.config: validation pins min_game_length to 1 so
        # an adjudicated game still reports and the batch can complete
        if game.plies <= game.config.min_game_length:
            game.examples = []
            return

        # aggregate stats
        self.games_finished += 1

        cfg = game.config

        # index/telemetry row: essentials + the params drawn for this game
        for param in cfg.sampled_params or ():
            val = getattr(cfg, param)
            if param == 'move_sample_temp_range' and isinstance(val, list):
                mem_summary['move_sample_temp_min'] = val[0]
                mem_summary['move_sample_temp_max'] = val[1]
            elif isinstance(val, list):
                mem_summary[param] = ','.join(str(v) for v in val)
            elif isinstance(val, dict):
                # ply schedules, e.g. c_puct -> "0:2.5,13:2.0,31:1.5"
                mem_summary[param] = ','.join(
                    f"{k}:{v}" for k, v in sorted(val.items()))
            else:
                mem_summary[param] = val

        # on-disk record: lean {header, plies} FATTY payload. Rescore reads it,
        # trims non-reviewable games to LEAN, adds cpl, and writes the final
        # .pkl.gz + official game_index.json.
        plies = []
        for i, mv in enumerate(game.moves_played):
            entry = game.tree_data.get(i)
            if entry is None:
                entry = {"abs_ply": None, "stm": None, "move_played": mv,
                         "xc0_move": None, "sel_method": None, "stop_reason": None}
            plies.append(entry)

        record = {"header": {**mem_summary, **rest}, "plies": plies}

        from chessbot.layout import LineageLayout
        out_file = LineageLayout.from_config(cfg).raw_game_path(game.game_id)
        out_path = pathlib.Path(out_file)
        mem_summary['pkl_file'] = str(out_path)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            pickle.dump(record, f, protocol=pickle.HIGHEST_PROTOCOL)

        # this is small, push it to parent process via Queue instead of appending
        self.recent_games_q.put({"looper_id": self.id, "meta": mem_summary})

        # this keeps games and plies in sync for logging
        self.update_partial_telemetry()
        
        # clear the game recents to prevent mem leaks
        game.recents.clear()
        return
    
    def maybe_push_telemetry(self, counts, pred_fill, mbs_used, every_sec=60.0, force=False):
        ts_now = now()
        if not force:
            if ts_now - self.last_stats_log < every_sec:
                return False

        # the counters below cover exactly this span; the parent needs it to
        # normalise, since push and print cadences do not divide evenly
        window_s = ts_now - self.last_stats_log
        self.last_stats_log = ts_now

        lpb = pred_fill
        target = self.config.macro_batch

        col = counts.cols

        (s_collected, s_fast, s_terminals, s_cached, s_fast_stops,
         s_short, s_blocked, s_puct, s_must_visit, s_skipped,
         s_pruned, s_penalty, s_depth, s_sharp, s_scout, s_scout_found, s_scout_us,
         s_scout_nodes, s_scout_depth, s_scout_hit_ply,
         s_mbs2, s_mbs4, s_mbs8, s_mbs16,
         s_cached_clean, s_leaves_clean) = (int(v) for v in col)

        win_moves = self.win_moves
        win_final_sims = self.win_final_sims
        self.win_moves = 0
        self.win_final_sims = 0

        # rate() is destructive, so each meter is read exactly once here
        raw_mps = self.mps.rate()
        raw_lps = self.lps.rate()
        span = (LC0_RATE_EMA_SPAN if self.config.telemetry_kind == "lc0"
                else RATE_EMA_SPAN)
        # the first window is startup (loading, empty trees): the rate EMAs
        # skip it and seed on the second
        self.rate_pushes += 1
        if self.rate_pushes > 1:
            self.mps_ema = ema_step(self.mps_ema, raw_mps, span)
            self.lps_ema = ema_step(self.lps_ema, raw_lps, span)
            if win_moves > 0:
                self.spm_ema = ema_step(
                    self.spm_ema, win_final_sims / win_moves, SPM_EMA_SPAN)
                self.npm_ema = ema_step(
                    self.npm_ema, s_collected / win_moves, SPM_EMA_SPAN)
            if win_final_sims > 0:
                self.nps_ema = ema_step(
                    self.nps_ema, s_collected / win_final_sims, SPM_EMA_SPAN)

        telemetry = {
            "ts": ts_now,
            "window_s": window_s,
            "mps": self.mps_ema or 0.0,
            "lps": self.lps_ema or 0.0,
            "spm": self.spm_ema or 0.0,
            "npm": self.npm_ema or 0.0,
            "nps": self.nps_ema or 0.0,
            "mbs": np.mean(mbs_used) if mbs_used else 0.0,
            "apl": np.mean(lpb) if lpb else 0.0,
            "n_preds": len(lpb),
            "infer_gap": np.mean(self.infer_gaps) if self.infer_gaps else 0.0,
            "lc0_move_s": (float(np.mean(self.lc0_move_times))
                           if self.lc0_move_times else 0.0),
            "lc0_move_n": len(self.lc0_move_times),
            "lc0_srv_s": (float(np.mean(self.lc0_srv_times))
                          if self.lc0_srv_times else 0.0),
            "lc0_srv_n": len(self.lc0_srv_times),
            "pred_wait": 0.0,
            "preds_per_second": 0.0,
            "batch_target": target,
            "n_active": len(self.active_games),
            "avg_ply": 0.0,
            "n_groups": counts.n,
            "calls_per_s": counts.n / window_s if window_s > 0 else 0.0,

            "s_collected": s_collected,
            "s_fast": s_fast,
            "s_terminals": s_terminals,
            "s_cached": s_cached,
            "s_cached_clean": s_cached_clean,
            "s_leaves_clean": s_leaves_clean,
            "s_fast_stops": s_fast_stops,
            "s_short": s_short,
            "s_mbs2": s_mbs2, "s_mbs4": s_mbs4, "s_mbs8": s_mbs8, "s_mbs16": s_mbs16,

            "s_blocked": s_blocked,
            "s_puct": s_puct,

            "s_must_visit": s_must_visit,

            "s_skipped": s_skipped,
            "s_pruned": s_pruned,
            "s_penalty": s_penalty,
            "s_depth": s_depth,
            "s_sharp": s_sharp,
            "s_scout": s_scout,
            "s_scout_found": s_scout_found,
            "s_scout_us": s_scout_us,
            "s_scout_nodes": s_scout_nodes,
            "s_scout_depth": s_scout_depth,
            "s_scout_hit_ply": s_scout_hit_ply,
            "s_scout_max_ply": int(counts.scout_max_ply),
        }
        tm = telemetry

        if self.active_games:
            tm["avg_ply"] = np.mean([g.plies for g in self.active_games])

        tm["pred_wait"] = np.mean(self.prediction_times) if self.prediction_times else 0.0

        tm["preds_per_second"] = 0.0
        if tm["pred_wait"]:
            tm["preds_per_second"] = tm["apl"] / tm["pred_wait"]

        # size and capacity are gauges; queries, hits and evictions are C++
        # counters that only reset at retrain, so they ship as per-window
        # deltas. A counter that went backwards means that reset happened.
        pcs = priors_cache_stats()
        for k, v in pcs.items():
            if k in CACHE_COUNTERS:
                prev = self.cache_prev.get(k, 0)
                tm[f"cache_{k}"] = v - prev if v >= prev else v
                self.cache_prev[k] = v
            else:
                tm[f"cache_{k}"] = v

        # smoothed on the ratio rather than the counts, so it stays meaningful
        # whatever the window length was; excludes post-rebuild re-walk hits
        if s_leaves_clean > 0:
            self.cache_hit_ema = ema_step(
                self.cache_hit_ema, s_cached_clean / s_leaves_clean,
                RATE_EMA_SPAN)
        if self.cache_hit_ema is not None:
            tm["cache_hit_ema"] = self.cache_hit_ema

        self.telemetry_q.put({
            "looper_id": self.id, "telemetry": tm,
            "kind": self.config.telemetry_kind,
        })

        return True
    
    def update_partial_telemetry(self):
        """Refresh the time-sensitive fields between full pushes.

        Deliberately carries no 'ts': the parent merges these into the last
        full push, so stamping ts here would make stale rates look fresh.
        """
        partial_telem = {
            "partial_ts": time.time(),
            "n_active": len(self.active_games),
            "avg_ply": 0.0
        }

        if self.active_games:
            partial_telem['avg_ply'] = np.mean([g.plies for g in self.active_games])

        self.telemetry_q.put({
            "looper_id": self.id, "telemetry": partial_telem,
            "kind": self.config.telemetry_kind,
        })


# worker queues by name; "sf" is optional and only the vs_stockfish worker
# gets it
LOOPER_QUEUES = ("recent", "telemetry", "msg", "game")


def init_selfplay(config, queues, remote=None, lc0_link=None, sf_link=None):
    """queues: dict with every LOOPER_QUEUES name, plus "sf" for the SF
    worker. remote: an xc0 inference-server slot, or None for a local
    session. lc0_link/sf_link: (client id, in_q, reply_q) or None."""
    missing = [k for k in LOOPER_QUEUES if queues.get(k) is None]
    if missing:
        raise ValueError(f"init_selfplay missing queues: {missing}")
    model = None  # loaded per-worker in load_reload_model

    looper = GameLooper(
        model=model, cfg=config.copy(),
        recent_q=queues["recent"], telem_q=queues["telemetry"],
        msg_q=queues["msg"], game_queue=queues["game"],
        sf_queue=queues.get("sf"), remote=remote,
        lc0_link=lc0_link, sf_link=sf_link,
    )

    # infer the current epoch from eval_overall.csv using the same max+1 rule
    # the runner uses and stay in agreement with it.
    from chessbot.layout import LineageLayout
    looper.n_retrains = next_model_epoch(LineageLayout.from_config(config).eval_overall_csv)

    return looper


def child_looper(cfg, stop_ev, recent_games_q, telemetry_q, msg_q, game_queue,
                 release_ev=None, sf_queue=None, remote=None, lc0_link=None, sf_link=None):
    """mp.Process target. Selfplay and validation share game_queue and are
    told apart by spec.meta. Only the SF worker also gets
    sf_queue, which carries the vs_stockfish games and is drained first.
    remote is an xc0 inference-server slot; without one the worker builds its
    own TRT session. lc0_link/sf_link is (client id, in_q, reply queue)."""
    queues = {"recent": recent_games_q, "telemetry": telemetry_q,
              "msg": msg_q, "game": game_queue, "sf": sf_queue}
    with init_selfplay(cfg, queues, remote=remote, lc0_link=lc0_link, sf_link=sf_link) as looper:
        looper.release_ev = release_ev
        looper.run(stop_ev, wait_time=600)


# SF opening explorer (vs_stockfish only): below game ply SF_EXPLORE_PLIES, SF
# samples its move from softmax(cp / SF_EXPLORE_TEMP_CP) over its top
# SF_EXPLORE_MULTIPV lines within SF_EXPLORE_MAX_DELTA_CP of the best. Positions with this many
# legal moves or fewer, and any mate score, play the best move straight.
SF_EXPLORE_PLIES = 16
SF_EXPLORE_MULTIPV = 5
SF_EXPLORE_MAX_DELTA_CP = 30
SF_EXPLORE_TEMP_CP = 20.0
SF_EXPLORE_MIN_LEGAL = 3


class StockfishThread(object):
    def __init__(self, sf_config, depth):
        self.sf_loc = SF_LOC
        self.sf_config = {**sf_config, "UCI_ShowWDL": True}
        self.depth = depth

        self.req_q = Queue()
        self.res_q = Queue()
        self.stop_ev = threading.Event()
        self.clear_ev = threading.Event()
        self.t = None

        self.eng = None
        self.err = None

    def start(self):
        if self.t is not None:
            return
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def close(self):
        self.stop_ev.set()
        if self.t is not None:
            self.t.join()
        if self.eng is not None:
            self.eng.quit()
        self.t = None
        self.eng = None

        if self.err is not None:
            raise self.err

    def submit(self, game_id, board, depth=None, explore=False):
        b = board.copy(stack=True)
        self.req_q.put((game_id, b, depth, explore))

    def clear_hash(self):
        """Clear the TT before the next request; nothing is rebuilt."""
        self.clear_ev.set()

    def drain(self, max_items=9999):
        out = []
        for _ in range(max_items):
            try:
                out.append(self.res_q.get_nowait())
            except Empty:
                break
        return out

    def run(self):
        self.eng = chess.engine.SimpleEngine.popen_uci(self.sf_loc, timeout=60)
        self.eng.configure(self.sf_config)

        while not self.stop_ev.is_set():
            if self.clear_ev.is_set():
                self.clear_ev.clear()
                self.eng.configure({"Clear Hash": None})
            try:
                game_id, board, depth, explore = self.req_q.get(timeout=0.01)
            except Empty:
                continue

            try:
                t0 = time.monotonic()
                res_tup = None
                if explore:
                    res_tup = self.explore_eval(board, depth or self.depth)
                if res_tup is None:
                    res_tup = sf_eval(
                        board, score_fn=score_to_value_stm_pov_tanh,
                        depth=depth or self.depth, engine=self.eng
                    )

                self.res_q.put((game_id, res_tup, time.monotonic() - t0))
            except Exception as e:
                self.err = e
                self.res_q.put(("__error__", e))
                self.stop_ev.set()
                return

    def explore_eval(self, board, depth):
        """Opening exploration: sample SF's move from its top MultiPV lines.
        Returns the same (value, move, wdl, mate) as sf_eval, with value and
        wdl taken from the best line and mate 0, or None to fall back to the
        plain search:
        few legal moves, any mate score, fewer than two usable lines, or any
        error here."""
        try:
            if board.legal_moves.count() <= SF_EXPLORE_MIN_LEGAL:
                return None
            infos = self.eng.analyse(
                board, chess.engine.Limit(depth=depth),
                multipv=SF_EXPLORE_MULTIPV, info=chess.engine.INFO_ALL)
            lines = []
            for info in infos:
                score, pv = info.get("score"), info.get("pv")
                if score is None or not pv:
                    continue
                cp = score.relative.score()
                if cp is None:
                    return None  # mate in sight: play it straight
                lines.append((cp, pv[0], info))
            if len(lines) < 2:
                return None

            lines.sort(key=lambda t: -t[0])
            best_cp, _, best_info = lines[0]
            keep = [t for t in lines if best_cp - t[0] <= SF_EXPLORE_MAX_DELTA_CP]
            w = np.exp((np.array([t[0] for t in keep], dtype=np.float64) - best_cp)
                       / SF_EXPLORE_TEMP_CP)
            move = keep[int(np.random.choice(len(keep), p=w / w.sum()))][1]

            val = score_to_value_stm_pov_tanh(best_info["score"])
            wdl_info = best_info.get("wdl")
            wdl = ((wdl_info.relative.wins / 1000.0,
                    wdl_info.relative.draws / 1000.0,
                    wdl_info.relative.losses / 1000.0)
                   if wdl_info is not None else None)
            return val, str(move), wdl, 0
        except Exception as e:
            print(f"[sf explore] falling back to plain search: {e!r}", flush=True)
            return None
