"""Rescorer: takes finished games through Stockfish scoring to training samples,
game records and reports."""
import gzip
import os
import pickle
import random
import threading
import time
from collections import deque
from queue import Empty
from types import SimpleNamespace

import chess
import numpy as np
import pandas as pd

from xerces import console
from xerces.analysis.admission import Admission, ctrl_shaky, update_ema_quantile
from xerces.analysis.game_records import (
    CtrlDataWriter, combine_analysis_staging, save_analysis_chunk_simple,
    write_lean_record,
)
from xerces.analysis.lc0_corrections import (
    LC0_SENT_XC0_WEIGHT, Lc0Corrections, is_esl_candidate, policy_value_miss,
)
from xerces.analysis.mates import consolidate_mates, ply_md, set_mate_distance
from xerces.analysis.move_scoring import make_scorer
from xerces.analysis.rescore_report import REPORT_EVERY, RescoreStats
from xerces.analysis.review import load_game_index
from xerces.analysis.targets import (
    blend_wdl_stm, blunder_cut_outcomes, deviation_outcomes, ply_x,
    policy_from_raw_visits, target_kl, training_data_from_lc0,
    training_data_from_proven_pv, training_data_from_sf, z_to_wdl,
)
from xerces.layout import LineageLayout, run_for_epoch
from xerces.selfplay.ctrl_data import select_kept
from xerces.selfplay.game_utils import reconcile_game_boards
from xerces.training.opening_counts import OpeningCounts
from xerces.training.replay_buffer import SF_SOURCE, LiveBuffer, sparsify_policy
from xerces.utils import (
    cp_to_value_tanh, cross_entropy, expected_score_loss, kl_divergence,
    load_json, rnd, scalar_to_wdl, stm_to_white_wdl,
)

RS = "[rescore]"
# the controller block prints every N analyzed games
CTRL_WINDOW_GAMES = 100
ANALYSIS_COMBINE_EVERY = 100
REVIEW_RATE = 0.005

# SF time tier of a position (budgets in sf_server): "decided" when the
# search's |Q| or D is above DECIDED_QD, else "busy" from BUSY_MIN_PLY on
# (game ply from startpos, by the FEN's move counters) with more than
# BUSY_LEGAL legal moves or BUSY_MATERIAL material.
DECIDED_QD = 0.9
BUSY_MIN_PLY = 10
BUSY_LEGAL = 30
BUSY_MATERIAL = 60
PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5,
                chess.QUEEN: 9}


def side_moves(tr):
    """The leaders the controller threw away on this move, as (extension's
    rejected, rebuild's rejected), or None when it threw neither away."""
    cs = tr.get('ctrl_sum') or {}
    side = (cs.get('rejected') or None, cs.get('rb_rejected') or None)
    return side if any(side) else None


def material(board):
    """Both sides' material in pawns."""
    return sum(v * len(board.pieces(pt, c))
               for pt, v in PIECE_VALUES.items() for c in chess.COLORS)


class Rescorer:
    def __init__(self, cfg, sf_game_q, sf_res_q):
        self.config = cfg
        self.game_q = sf_game_q
        self.res_q = sf_res_q

        self.layout = LineageLayout.from_config(cfg)
        self.layout.ensure_dirs()
        self.opening_counts = OpeningCounts(self.layout.opening_counts_file)
        loaded = self.opening_counts.load()
        n = self.opening_counts.occupancy()
        console.out(f"{RS} opening counts: {'loaded' if loaded else 'cold start'}, "
              f"{n} slots occupied")

        self.live_buffer = LiveBuffer(self.layout.primary_buffer_dir, counts=self.opening_counts)
        self.admission = Admission(self.live_buffer, self.opening_counts)
        self.lc0 = Lc0Corrections(cfg, sf_game_q, self.admission)
        self.stats = RescoreStats()
        self.ctrl_data = CtrlDataWriter(self.layout)
        self.scorer = make_scorer('rescore', cfg)

        self.analyzed_results = []
        self.analysis_chunks_since_combine = 0
        self.combine_thread = None
        self.closed = False
        self.games_seen = set()
        self.current_movetime_ms = 0
        self.intake = deque()
        self.pending = {}

        self.init_analyzer()

    def close(self):
        """Idempotent -- the runner closes on the normal path and again in
        cleanup, and the counts are unchanged between the two."""
        if self.closed:
            return
        self.closed = True
        path = self.opening_counts.save()
        console.out(f"{RS} opening counts saved to {os.path.basename(path)} "
              f"({self.opening_counts.occupancy()} slots)")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    @property
    def training_data_size(self):
        return len(self.live_buffer)

    def buffered_records(self):
        """The live buffer, the on-disk live_buffer.pkl form."""
        return self.live_buffer.records

    def load_buffered_records(self, records):
        """Load saved live_buffer records back and flush any full shards."""
        self.live_buffer.load_records(records)
        return self.flush_buffers()

    def flush_buffers(self):
        return self.live_buffer.flush_all_ready()

    def submit(self, pkl_file):
        self.intake.append(pkl_file)

    def tick(self):
        # drain completed game batches from SF threads
        while True:
            try:
                gid, results = self.res_q.get_nowait()
            except Empty:
                break
            if gid == '__error__':
                raise results
            self.handle_game_results(gid, results)

        flushed = self.flush_buffers()
        if flushed:
            n = len(flushed) * self.live_buffer.shard_size
            self.stats.written_this_round += n
            self.stats.written_total += n

        if len(self.intake) > len(self.pending):
            intake_list = list(self.intake)
            random.shuffle(intake_list)
            self.intake = deque(intake_list)

        while self.intake and len(self.pending) < 40:
            self.start_game(self.intake.popleft())

    def init_analyzer(self):
        run_dir = self.layout.root

        # first merge any existing analysis staging chunks into analysis/df_runN.parquet
        _ = combine_analysis_staging(run_dir)

        # seen games from existing per-run parquets (or legacy fallback)
        self.games_seen = set()
        from xerces.analysis.review import load_analysis_df
        df_ids = load_analysis_df(run_dir, columns=["game_id"])
        if df_ids is not None and not df_ids.empty and "game_id" in df_ids.columns:
            self.games_seen = set(df_ids["game_id"].astype(str).unique())

    def get_unprocessed(self):
        """Staged games not yet processed.

        write_lean_record writes runs/run{r}/<gid>.pkl.zst, appends the final
        game_indices/game_index_run{r}.json row, then deletes the looper .pkl
        from staging/raw_games/. On restart, scan only the surviving .pkl files
        in staging/raw_games/ and load ONLY the game_index_run{r}.json files
        for the runs those staged games belong to.
        """
        layout = self.layout
        raw_dir = layout.raw_games_dir
        if not os.path.isdir(raw_dir):
            return deque()

        surviving = {
            fn[:-4] for fn in os.listdir(raw_dir) if fn.endswith(".pkl")
        }
        if not surviving:
            return deque()

        staging_path = layout.game_index_staging_file
        staging = load_json(staging_path) if os.path.exists(staging_path) else []
        staging = [staging] if isinstance(staging, dict) else staging

        # Only consider staged records whose raw .pkl is still on disk
        candidates = []
        needed_runs = set()
        for rec in staging:
            gid = str(rec.get("game_id"))
            if gid not in surviving or gid in self.games_seen:
                continue
            r = run_for_epoch(rec.get("model_epoch", 0))
            needed_runs.add(r)
            candidates.append((rec, gid, r))

        # Load only the per-run index files that could contain these candidates
        done = set()
        for r in needed_runs:
            idx_path = layout.game_index_file(r)
            if os.path.exists(idx_path):
                for row in load_game_index(idx_path):
                    done.add(str(row.get("game_id")))

        unprocessed_games = deque()
        for rec, gid, r in candidates:
            if gid in done:
                continue
            raw_pkl = layout.raw_game_path(gid)
            if not os.path.exists(raw_pkl):
                continue
            # Clear any partial .pkl.zst (or legacy .pkl.gz) left by a pre-row crash
            for ext in (".pkl.zst", ".pkl.gz"):
                partial = os.path.join(layout.run_dir(r), gid + ext)
                if os.path.exists(partial):
                    os.remove(partial)
            rec["pkl_file"] = raw_pkl
            unprocessed_games.append(rec)

        if len(unprocessed_games):
            console.out(f"[rescore] {len(unprocessed_games)} unprocessed game(s) currently in queue")

        return unprocessed_games

    def reset_writer(self):
        self.stats.written_this_round = 0

    def ingest_lc0_replay(self, meta):
        return self.lc0.ingest(meta, self.config.prior_clip_max)

    def start_game(self, pkl_file):
        path = str(pkl_file)
        opener = gzip.open if path.lower().endswith('.gz') else open
        with opener(path, 'rb') as f:
            record = pickle.load(f)

        header = record['header']
        plies = record['plies']
        gid = str(header.get('game_id'))
        if gid in self.games_seen:
            return

        cfg = self.config
        moves_played = [p['move_played'] for p in plies]
        board_ch, b_fast = reconcile_game_boards(
            header['start_fen'], header.get('history_uci'), moves_played,
        )

        # working game object: the FATTY header carried forward plus the
        # derived move list the lc0-replay helpers consume
        game_data = {**header, 'moves_played': moves_played}
        tree_data = {i: p for i, p in enumerate(plies)}
        vs_stockfish = header.get('vs_stockfish', False)
        sf_color = header.get('stockfish_color')
        result = header['result']

        is_validation_game = 'validation' in header.get('scenario', '').lower()
        skip_all_training = is_validation_game

        # snapshot config fields so hot-reloads don't affect an in-flight game.
        # prior_clip_max is read live instead: a reload applies to every target
        # built from then on.
        game_cfg = SimpleNamespace(
            rescore_equiv_min=cfg.rescore_equiv_min,
            rescore_equiv_max=cfg.rescore_equiv_max,
            rescore_esl_inaccuracy=cfg.rescore_esl_inaccuracy,
            rescore_esl_blunder=cfg.rescore_esl_blunder,
            rescore_analyze_batch=cfg.rescore_analyze_batch,
        )

        game_state = {
            'gid': gid,
            'game_data': game_data,
            'header': header,
            'plies': plies,
            'result': result,
            'pkl_path': path,
            'cfg': game_cfg,
            'ply_states': [],
            # (ply_i, stm, outcome wdl, example parts) per trained SF ply
            'sf_examples': [],
            'lc0_examples': [],
            'waiting': False,  # True once a batch has been submitted to a SF thread
        }

        outcomes = deviation_outcomes(
            plies, board_ch.turn, result, cfg.value_bootstrap_at_sample)

        # controller data: the looper's picked plies with check-ins, and the
        # ones labelled here (every game, validation included)
        picks = {i: p['ctrl_pick'] for i, p in enumerate(plies)
                 if p.get('ctrl_pick') and p.get('ctrl') and len(p['ctrl']['root_n'])}
        n_ctrl = sum('ctrl_sum' in p for p in plies)
        kept = (select_kept(picks, n_ctrl, cfg.ctrl_data_keep)
                if picks and cfg.ctrl_data_keep else set())
        game_state['ctrl_picks'], game_state['ctrl_kept'] = picks, kept

        # (ply_idx, board_copy, xerces_uci, tier, side, controller moves)
        # queued for SF analysis
        to_sf_positions = []
        # walk each move: route SF moves, build ply state
        # legal moves per ply, for the mate consistency pass
        game_state['n_legal'] = n_legal = []
        for i, mv in enumerate(game_data.get('moves_played', [])):
            move_ch = chess.Move.from_uci(mv)
            n_legal.append(board_ch.legal_moves.count())
            is_sf_move = vs_stockfish and (board_ch.turn == sf_color)
            turn = board_ch.turn
            tr = plies[i]
            tr['stm'] = bool(turn)
            tr['z_wdl'] = z_to_wdl(result if turn else -result)

            # proven-mate adjudication PV ply: handle BEFORE candidate_moves check
            # (PV plies have candidate_moves=[] and prebuilt sparse policy)
            if tr.get('sel_method') == 'proven_pv':
                tr['kl'] = 0.0
                tr['kl_value'] = 0.0
                if not skip_all_training:
                    game_state.setdefault('proven_pv_examples', []).append(
                        (i, turn, training_data_from_proven_pv(b_fast, tr, self.opening_counts)))
                board_ch.push(move_ch)
                b_fast.push_uci(mv)
                continue

            outcome = outcomes[i] if turn else outcomes[i][::-1].copy()
            tr['wdl_target'] = blend_wdl_stm(outcome, tr.get('best_wdl'))
            cm = tr.get('candidate_moves', [])
            if cm:
                tr['policy'] = policy_from_raw_visits(
                    tr['raw_visits'], cfg.prior_clip_max)
                tr['kl'] = float(kl_divergence(
                    [c['visits'] for c in cm],
                    [c.get('P_raw', c['P']) for c in cm]))
            else:
                tr['policy'] = []
                tr['kl'] = 0.0
            wdl, nn_wdl = tr.get('best_wdl'), tr.get('root_wdl_nn')
            tr['kl_value'] = (float(kl_divergence(wdl, nn_wdl))
                              if wdl is not None and nn_wdl is not None else 0.0)

            if is_sf_move and skip_all_training:
                board_ch.push(move_ch)
                b_fast.push_uci(mv)
                continue

            if not cm:
                board_ch.push(move_ch)
                b_fast.push_uci(mv)
                continue

            # an lc0 ply (vs_leela) trains on lc0's search but is never scored:
            # it stays out of SF analysis, blunder routing and every stat
            if tr.get('sel_method') == 'lc0':
                if not skip_all_training:
                    game_state['lc0_examples'].append(
                        (i, turn, training_data_from_lc0(b_fast, tr, self.opening_counts)))
                board_ch.push(move_ch)
                b_fast.push_uci(mv)
                continue

            Z_stm = result if turn else -result
            if 'Q_stm' in tr:
                Q = tr['Q_stm']
            else:
                wdl = tr.get('best_wdl')
                this_q = (wdl[0] - wdl[2]) if wdl is not None else 0.0
                Q = this_q

            if is_sf_move:
                # value target waits for finalize_game, which knows the
                # blunder cuts
                sf_won = result != 0 and (result > 0) == bool(sf_color)
                ex = training_data_from_sf(
                    b_fast, mv, tr, sf_won, self.opening_counts, cfg.prior_clip_max)
                tr['policy'] = [(int(j), float(ex[1][j]))
                                for j in np.flatnonzero(ex[1])]
                game_state['sf_examples'].append((i, turn, outcome, ex))

                board_ch.push(move_ch)
                b_fast.push_uci(mv)
                continue

            visits = [(c['uci'], max(1, c['visits'])) for c in cm]
            visits = sorted(visits, key=lambda x: x[1], reverse=True)
            if not visits:
                board_ch.push(move_ch)
                b_fast.push_uci(mv)
                continue

            sel_method = tr.get('sel_method')
            xc0_move = tr.get('xc0_move')
            xerces_uci = mv
            if xc0_move and xc0_move != mv:
                xerces_uci = xc0_move
            elif not sel_method:
                xerces_uci = visits[0][0]

            lms = b_fast.legal_moves()
            x = ply_x(tr, b_fast)
            # short_fen still needed for the lc0 waypoint FEN check
            short_fen = b_fast.fen(include_counters=False)

            parentQ_white = np.nan
            parent_p_draw = np.nan
            if i > 0:
                ptr = tree_data.get(i - 1, tree_data.get(str(i - 1), {}))
                pmv = game_data['moves_played'][i - 1]
                for c in ptr.get('candidate_moves', []):
                    if c['uci'] == pmv:
                        parentQ_white = c['Q']
                        parent_p_draw = c['Q_draw']
                        break

            ply = {
                'ply_idx': i,
                'mv': mv,
                'turn': bool(turn),
                'tr': tr,
                'cm': cm,
                'Z_stm': Z_stm,
                'Q': Q,
                'visits': visits,
                'lms': lms,
                'x': x,
                'okey': self.opening_counts.key(b_fast, x),
                'skip_training': skip_all_training,
                'xerces_uci': xerces_uci,
                'sfen': short_fen,
                'parentQ_white': parentQ_white,
                'parent_p_draw': parent_p_draw,
                'best_uci': None,
                'best_cp': None,
                'best_abs': None,
                'pv_ucis': [],
                'played_cp': None,
                'played_abs': None,
                'resolved': False,
                'fen': b_fast.fen() if i in kept else None,
            }

            # SF time tier: decided by the search's own WDL (STM), else busy
            # by legal moves or material
            sw = tr.get('best_wdl') or (0.0, 0.0, 0.0)
            if abs(sw[0] - sw[2]) > DECIDED_QD or sw[1] > DECIDED_QD:
                tier = "decided"
            elif board_ch.ply() >= BUSY_MIN_PLY and (
                    board_ch.legal_moves.count() > BUSY_LEGAL
                    or material(board_ch) > BUSY_MATERIAL):
                tier = "busy"
            else:
                tier = None
            ctrl = ([m for m in tr['ctrl']['leader'] if m] + [xerces_uci]
                    if i in kept else None)
            to_sf_positions.append((i, board_ch.copy(), xerces_uci, tier,
                                    side_moves(tr), ctrl))

            game_state['ply_states'].append(ply)
            board_ch.push(move_ch)
            b_fast.push_uci(mv)

        # the last move mated: its mate distance is 1
        game_state['mated'] = board_ch.is_checkmate()
        self.pending[gid] = game_state
        # submit to SF thread, or finalize immediately if every move was SF's own
        if to_sf_positions:
            self.stats.n_sf_submitted += len(to_sf_positions)
            game_state['waiting'] = True
            # validation games are the cleanest quality signal there is --
            # high sims, no training use -- so they buy a deeper SF pass than
            # selfplay.
            # the moves let the SF thread follow PVs across plies
            info = {"moves": list(game_data.get('moves_played', []))}
            if is_validation_game and cfg.rescore_movetime_validation_ms:
                info["movetime_ms"] = cfg.rescore_movetime_validation_ms
            self.game_q.put((gid, to_sf_positions, info))
        else:
            self.finalize_game(self.pending.pop(gid))

    def handle_game_results(self, gid, results):
        # an lc0 audit never enters self.pending
        if gid in self.lc0.audits:
            self.lc0.record_audit(gid, results)
            return

        if gid not in self.pending:
            return

        game = self.pending[gid]
        ply_map = {p['ply_idx']: p for p in game['ply_states']}

        self.stats.add_sf(results)
        for r in results:
            ply_idx    = r['ply_idx']
            best_uci   = r['best_uci']
            best_cp    = r['best_cp']
            best_abs   = r['best_abs']
            played_cp  = r['played_cp']
            played_abs = r['played_abs']

            ply = ply_map.get(ply_idx)
            if ply is None:
                continue

            ply['best_uci']   = best_uci
            ply['best_cp']    = best_cp
            ply['best_abs']   = best_abs
            ply['pv_ucis']    = r.get('pv_ucis', [])
            ply['played_cp']  = played_cp
            ply['played_abs'] = played_abs
            ply['best_depth'] = r.get('best_depth')
            ply['depth']      = r.get('depth')
            ply['pair_cp']    = r.get('pair_cp')
            ply['rb_pair_cp'] = r.get('rb_pair_cp')
            ply['sf_best_wdl']   = r.get('best_wdl')
            ply['sf_played_wdl'] = r.get('played_wdl')
            if 'ctrl_evals' in r:
                ply['ctrl_sf'] = r
            ply['resolved']   = True
            # rescore scores xc0's pick; on a sampled ply that is not the
            # move played, so its mate is kept apart and the played move's
            # is left to consolidate_mates
            sampled = ply['xerces_uci'] != ply['mv']
            set_mate_distance(ply['tr'], r['mate'],
                              None if sampled else r['played_mate'],
                              'derived' if r.get('skipped') else 'sf')
            ply['tr']['xc0_move_mate_distance'] = r['played_mate'] if sampled else None

        game['waiting'] = False
        self.finalize_game(self.pending.pop(gid))

    def finalize_game(self, game_state):
        if self.stats.start_time is None:
            self.stats.start_time = time.time()
        # before any CPL, TSL, blunder or target is read off the SF evals
        consolidate_mates(game_state)
        cfg = game_state['cfg']
        game_data = game_state['game_data']
        gid = game_state['gid']
        result = game_data['result']
        is_draw = (result == 0) or (result == 0.0)

        cpl_s = 0.0
        n_plies = 0
        cpl_by_ply = {}
        rows = []
        eval_trace = []
        turn_at = {}
        # white-POV SF WDL of the position at each blunder ply
        cut_white = {}
        pending = []
        pending_aux = []

        # loop 1: per-ply stats, visit redistribution, policy build, accumulate pending
        for ply in sorted(game_state['ply_states'], key=lambda p: p['ply_idx']):
            i = ply['ply_idx']
            mv = ply['mv']
            turn = ply['turn']
            turn_at[i] = turn
            tr = ply['tr']
            cm = ply['cm']
            Z_stm = ply['Z_stm']
            Q = ply['Q']
            xerces_uci = ply['xerces_uci']
            best_uci_raw = ply['best_uci']
            best_cp = ply['best_cp']
            best_abs = ply['best_abs']
            played_cp = ply['played_cp']
            played_abs = ply.get('played_abs', best_abs)
            visits = list(ply['visits'])

            ms = self.scorer.score(
                best_uci_raw, best_cp, xerces_uci, played_cp, z_stm=Z_stm)

            best_uci, best_cp = ms.best_uci, ms.best_cp
            if ms.swapped:
                best_abs = played_abs
            missed_mate = ms.missed_mate
            loss_this = ms.loss
            cpl_s += loss_this
            n_plies += 1
            esl = expected_score_loss(best_cp, best_cp - loss_this)
            cpl_by_ply[i] = (int(round(loss_this)), ply.get('best_depth'), rnd(esl, 4))
            is_blunder = not missed_mate and is_esl_candidate(
                best_cp, played_cp, esl, Z_stm, cfg.rescore_esl_blunder)[0]

            if is_blunder:
                w = ply.get('sf_played_wdl' if ms.swapped else 'sf_best_wdl')
                if w is None:
                    w = scalar_to_wdl(cp_to_value_tanh(best_cp))
                cut_white[i] = stm_to_white_wdl(w, turn)

            eval_trace.append((i, best_abs))
            if 'ctrl_sum' in tr:
                # (xc0's move, thrown-away leader) ESL from the side-by-side
                # search, and on the ply the gain over the leader: TSL, CPL
                pair_esl = {}
                for key, gain in (('pair_cp', 'ext_gain'), ('rb_pair_cp', 'rb_gain')):
                    pair = ply.get(key)
                    if pair is None:
                        continue
                    ref = max(best_cp, *pair)
                    pair_esl[key] = tuple(expected_score_loss(ref, cp) for cp in pair)
                    tr[gain] = (rnd(1000 * (pair_esl[key][1] - pair_esl[key][0]), 2),
                                int(round(pair[0] - pair[1])))
                self.stats.ctrl_acc.add_ctrl(tr['ctrl_sum'], tr.get('stop_reason', ''),
                                       tr.get('sims', 0), loss_this, esl, xerces_uci,
                                       self.config.rescore_esl_blunder,
                                       pair_esl.get('pair_cp'), pair_esl.get('rb_pair_cp'))
            elif tr.get('sel_method') != 'stockfish':
                # xc0 moves searched without the controller
                self.stats.ctrl_acc.add_old(tr.get('sims', 0), loss_this, esl,
                                      tr.get('sims_max', 0),
                                      self.config.rescore_esl_blunder)
            rows.append([
                i, mv, xerces_uci, best_uci,
                best_cp, loss_this, played_cp,
                best_abs, played_abs,
                turn, loss_this,
                tr.get('stop_reason', ''), tr.get('sims', 0),
                ply.get('parentQ_white', np.nan), ply.get('parent_p_draw', np.nan),
                esl,
                np.nan, np.nan,  # kl, ce -- filled in below; ce only if this ply trains
            ])

            lms = ply['lms']
            # ensure all legal moves have at least 1 visit
            vmap = {u: max(1, int(v)) for u, v in visits}
            for m in lms:
                if m not in vmap:
                    vmap[m] = 1

            visits = sorted(vmap.items(), key=lambda x: x[1], reverse=True)
            mvs = [v[0] for v in visits]
            vis = [v[1] for v in visits]

            priors_map = {c['uci']: c.get('P_raw', c['P']) for c in cm}
            priors = [priors_map.get(u, 0.0) for u in mvs]

            # KLp is logged for every scored ply, validation included; only
            # training plies move the quantile trackers below
            kl = kl_divergence(vis, priors)
            rows[-1][-2] = kl

            if ply['skip_training']:
                continue

            stat_keys = self.stats.accumulate_blunder_stats(
                missed_mate, best_cp, played_cp, loss_this, Z_stm, esl, cfg)

            # a blunder is handed to the teacher instead of trained on
            # directly; everything else trains on its raw visit policy
            to_lc0 = is_blunder

            to_teacher = (not to_lc0 and not missed_mate
                          and esl >= cfg.rescore_esl_inaccuracy
                          and policy_value_miss(cm, best_uci))

            vwht = pwht = 1.0
            self.admission.kl_q50 = update_ema_quantile(self.admission.kl_q50, kl, 0.5, self.config.kl_quantile_lr)
            self.admission.kl_q80 = update_ema_quantile(self.admission.kl_q80, kl, 0.8, self.config.kl_quantile_lr)

            policy = np.zeros(1858, dtype=np.float32)
            for idx, prob in tr['policy']:
                policy[idx] = prob

            pending.append((ply['x'], policy, Q, turn, i, vwht, pwht, ply['okey']))

            pending_aux.append({
                'sfen':            ply['sfen'],
                'xerces_uci':      ply['xerces_uci'],
                'to_lc0':          to_lc0,
                'to_teacher':      to_teacher,
                'loss':            loss_this,
                'orig_cpl':        loss_this,
                'lms':             lms,
                'stat_keys':       stat_keys,
                'esl':             esl,
                'kl':              kl,
                'ply_i':           i,
                'best_wdl':        tr.get('best_wdl'),
            })

        sc = self.admission.sample_counts
        scw = self.admission.sample_counts_window

        row_by_ply = {r[0]: r for r in rows}
        cut_outcome = blunder_cut_outcomes(
            game_state['plies'], cut_white, self.config.value_bootstrap_at_sample)

        # SF plies: cliff-walker-corrected outcome, half SF's WDL head
        # (tanh(cp) for logs without it)
        for ply_i, stm, outcome, (x, policy, okey, pwht, kl, n_legal) in (
                game_state.get('sf_examples', ())):
            cut = cut_outcome.get(ply_i)
            if cut is not None:
                outcome = stm_to_white_wdl(cut, stm)
            node = game_state['plies'][ply_i]
            sf_w, sf_v = node.get('sf_wdl'), node.get('sf_value')
            if sf_w is None and sf_v is not None:
                sf_w = scalar_to_wdl(sf_v)
            Y = outcome if sf_w is None else (
                0.5 * outcome + 0.5 * np.asarray(sf_w, dtype=np.float32)
            ).astype(np.float32)
            node['wdl_target'] = Y
            klv = target_kl(Y, node)
            vwht = 1.0
            self.opening_counts.bump(okey)
            self.admission.count_offer('sf', self.admission.admit(
                (x, None, sparsify_policy(policy), Y, vwht, pwht, SF_SOURCE, ply_md(node)),
                okey, 0.0, klv, kl, ctrl_shaky(node), is_draw, n_legal))

        # lc0 plies: valued as an xc0 ply is, cliff-walker cut included, and
        # offered to admit with TSL taken as 0
        for ply_i, stm, (x, policy, okey, pwht, kl, n_legal) in (
                game_state.get('lc0_examples', ())):
            node = game_state['plies'][ply_i]
            Y = node['wdl_target']
            cut = cut_outcome.get(ply_i)
            if cut is not None:
                Y = blend_wdl_stm(stm_to_white_wdl(cut, stm), node.get('best_wdl'))
                node['wdl_target'] = Y
            klv = target_kl(Y, node)
            vwht = 1.0
            self.opening_counts.bump(okey)
            self.admission.count_offer('vsl', self.admission.admit(
                (x, None, sparsify_policy(policy), Y, vwht, pwht, 'lc0', ply_md(node)),
                okey, 0.0, klv, kl, ctrl_shaky(node), is_draw, n_legal))

        # proven-mate adjudication PV plies: pristine WDL & md, never dropped (md != 0).
        # Counted in xc0 stats only when xc0 proved the mate; SF/lc0 proofs stay out of stats.
        for ply_i, stm, (x, policy, Y, pwht, md, proven_by, okey, n_legal) in (
                game_state.get('proven_pv_examples', ())):
            node = game_state['plies'][ply_i]
            node['wdl_target'] = Y
            node['mate_distance'] = md
            src = 'xc0' if proven_by == 'xc0' else (SF_SOURCE if proven_by == 'sf' else 'lc0')
            entry = (x, None, sparsify_policy(policy), Y, 1.0, pwht, src, md)
            self.opening_counts.bump(okey)
            ok = self.admission.admit(entry, okey, 0.0, 0.0, 0.0, False, is_draw, n_legal)
            if proven_by == 'xc0':
                # (cpl, depth, esl) on the game record only; the acc and
                # trend stats read SF-scored plies
                cpl_by_ply[ply_i] = (0, None, 0.0)
                sc['offered'] += 1
                scw['offered'] += 1
                if ok:
                    sc['accepted'] += 1
                    scw['accepted'] += 1
            else:
                self.admission.count_offer('sf' if proven_by == 'sf' else 'vsl', ok)

        # loop 2: compute WDL targets and add to training
        for tup, aux in zip(pending, pending_aux):
            x, policy, Q, is_white, ply_i, vwht, pwht, okey = tup
            z = result if is_white else -result
            node = game_state['plies'][ply_i]
            Y = node['wdl_target']
            # a later blunder decided the result, so the outcome half of the
            # target is SF's value before that blunder instead
            cut = cut_outcome.get(ply_i)
            if cut is not None:
                outcome = stm_to_white_wdl(cut, is_white)
                Y = blend_wdl_stm(outcome, node.get('best_wdl'))
                node['wdl_target'] = Y

            klv = target_kl(Y, node)
            self.admission.kl_value_q50 = update_ema_quantile(
                self.admission.kl_value_q50, klv, 0.5, self.config.kl_quantile_lr)
            self.admission.kl_value_q80 = update_ema_quantile(
                self.admission.kl_value_q80, klv, 0.8, self.config.kl_quantile_lr)

            wdl_node = aux.get('best_wdl')
            if wdl_node is not None:
                model_wdl = np.array(wdl_node, dtype=np.float32)
                row = row_by_ply.get(ply_i)
                if row is not None:
                    # logged CE only -- scored against the raw game result, not
                    # Y. Y is half model_wdl, so CE(Y, model_wdl) is partly
                    # self-referential and barely moves. Y itself is unchanged.
                    row[-1] = cross_entropy(z_to_wdl(z), model_wdl)


            # the position was played either way, so the opening table is
            # bumped even when the sample itself goes to the teacher
            self.opening_counts.bump(okey)

            if aux['to_lc0']:
                spec = self.lc0.queue(
                    game_data, aux,
                    {'xc0_cpl': aux['loss'], 'xc0_tsl': 1000 * aux['esl']})
                if spec is not None:
                    sc['lc0_queued'] += 1
                    scw['lc0_queued'] += 1
                    self.stats.count_lc0_send(aux['stat_keys'])
                    continue
                console.out(f"{RS} lc0 queue refused blunder {gid} ply {ply_i}, "
                      f"left to the training path")

            sent = False
            if aux['to_teacher']:
                spec = self.lc0.queue(
                    game_data, aux, {'xc0_cpl': aux['loss'], 'xc0_tsl': 1000 * aux['esl'],
                                     'stream': 'teacher'})
                if spec is not None:
                    sc['lc0_queued'] += 1
                    scw['lc0_queued'] += 1
                    sent = True
            if sent:
                self.stats.count_lc0_send(aux['stat_keys'])
            # the teacher's samples for this position train at full weight
            if sent:
                vwht *= LC0_SENT_XC0_WEIGHT
                pwht *= LC0_SENT_XC0_WEIGHT

            entry = (x, None, sparsify_policy(policy), Y, vwht, pwht, 'xc0', ply_md(node))
            sc['offered'] += 1
            scw['offered'] += 1
            if self.admission.admit(entry, okey, 1000 * aux['esl'], klv, aux['kl'],
                          ctrl_shaky(node), is_draw, len(aux['lms'])):
                sc['accepted'] += 1
                scw['accepted'] += 1
                self.admission.track_accepted(aux['loss'], 1000 * aux['esl'], klv, aux['kl'])

        cols = [
            'move_num', 'played_move', 'most_visited_move', 'best_move',
            'best_cp', 'delta', 'played_cp',
            'best_absolute', 'played_absolute', 'stm', 'loss', 'stop_reason', 'sims',
            'parentQ_white', 'parent_p_draw',
            'esl',
            'kl', 'ce',
        ]

        out_df = pd.DataFrame(rows, columns=cols)
        out_df['played_best_move'] = out_df['delta'] <= 0

        overall_bmr = out_df['played_best_move'].mean() if len(out_df) else np.nan

        out = {
            'plies': n_plies,
            'overall_cpl': rnd(cpl_s / n_plies, 3) if n_plies else np.nan,
            'overall_best_move_rate': overall_bmr,
        }

        for key in ['game_id', 'scenario', 'stockfish_color', 'ts']:
            val = game_data.get(key)
            if key == 'ts':
                val = int(val)
            out[key] = val
            out_df[key] = val
        out_df['run'] = run_for_epoch(game_data.get('model_epoch', 0))

        out['df'] = out_df

        self.analyzed_results.append(out)
        self.stats.games_processed += 1
        self.stats.total_plies += n_plies
        self.stats.record_report_game(game_data, len(game_state['plies']), out_df,
                                game_state['ply_states'])
        reviewable = self.decide_reviewable(
            game_state['header'].get('scenario', ''))
        self.ctrl_data.write(game_state)
        write_lean_record(self.layout, game_state, cpl_by_ply, reviewable)
        self.games_seen.add(gid)
        # cfg here is the per-game snapshot; the controller flag is run-wide
        if self.config.ctrl_enable:
            self.stats.ctrl_games += 1
            if self.stats.ctrl_games % CTRL_WINDOW_GAMES == 0:
                console.report(self.stats.print_ctrl_stats)
        if len(self.analyzed_results) >= cfg.rescore_analyze_batch:
            self.push_analyzed()
        if self.stats.games_processed % REPORT_EVERY == 0:
            console.report(self.print_report)

    def decide_reviewable(self, scenario):
        """Keep the fat record for review. Later this may fold in KL/CPL/RMS(Q)
        signal; for now paired validation plus a flat sample rate."""
        return (scenario == 'paired_validation') or (random.random() < REVIEW_RATE)

    def push_analyzed(self):
        """Write analyzed games as one staging chunk; every 100 chunks,
        kick off an async background merge into analysis/df_runN.parquet."""
        if self.analyzed_results:
            save_analysis_chunk_simple(self.layout.root, self.analyzed_results)
            self.analysis_chunks_since_combine += 1
            if (self.analysis_chunks_since_combine >= ANALYSIS_COMBINE_EVERY
                    and (self.combine_thread is None
                         or not self.combine_thread.is_alive())):
                self.analysis_chunks_since_combine = 0
                root = self.layout.root

                def run_combine():
                    try:
                        combine_analysis_staging(root)
                    except Exception as e:
                        console.out(f"{RS} async combine failed: {e}")

                self.combine_thread = threading.Thread(
                    target=run_combine, name="analysis-combine", daemon=True
                )
                self.combine_thread.start()
        self.analyzed_results = []

    def print_report(self):
        self.stats.print_report(self.admission, len(self.intake) + len(self.pending))
