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
from xerces.analysis.admission import Admission, ctrl_shaky
from xerces.analysis.game_records import (
    MATE_COLS, CtrlDataWriter, combine_analysis_staging, save_analysis_chunk_simple,
    write_lean_record,
)
from xerces.analysis.lc0_corrections import (
    LC0_SENT_XC0_WEIGHT, Lc0Corrections, is_esl_candidate, policy_value_miss,
)
from xerces.analysis.mates import (
    clip_mate, consolidate_mates, mate_evals, ply_md, set_mate_distance)
from xerces.analysis.move_scoring import make_scorer
from xerces.analysis.rescore_report import REPORT_EVERY, RescoreStats
from xerces.analysis.review import load_game_index
from xerces.analysis.targets import (
    Sample, blend_wdl_stm, blunder_cut_outcomes, cut_target, deviation_outcomes,
    hard_wdl, legal_priors, ply_x, policy_from_raw_visits, sf_proof, sf_rival,
    sparse_policy, swap_toward, target_kl, training_data_from_lc0,
    training_data_from_proven_pv, training_data_from_sf, z_to_wdl,
)
from xerces.layout import LineageLayout, run_for_epoch
from xerces.selfplay.ctrl_data import select_kept
from xerces.selfplay.game_utils import reconcile_game_boards
from xerces.training.opening_counts import OpeningCounts
from xerces.training.replay_buffer import SF_SOURCE, LiveBuffer
from xerces.utils import (
    cp_to_value_tanh, cross_entropy, expected_score_loss, kl_divergence,
    load_json, rnd, scalar_to_wdl, stm_to_white_wdl,
)

RS = "[rescore]"
# the controller block prints every N analyzed games
CTRL_WINDOW_GAMES = 100
ANALYSIS_COMBINE_EVERY = 100
REVIEW_RATE = 0.005
ANALYSIS_COLS = (
    'move_num', 'played_move', 'most_visited_move', 'best_move', 'best_cp', 'delta',
    'played_cp', 'best_absolute', 'played_absolute', 'stm', 'loss', 'stop_reason',
    'sims', 'parentQ_white', 'parent_p_draw', 'esl', 'kl', 'ce', 'root_mch',
    *MATE_COLS)

# SF time tier of a position (budgets in sf_server): "decided" when the
# search's |Q| or D is above DECIDED_QD, else "busy" from BUSY_MIN_PLY on
# (game ply from startpos, by the FEN's move counters) with more than
# BUSY_LEGAL legal moves or BUSY_MATERIAL material.
DECIDED_QD = 0.9
BUSY_MIN_PLY = 10
BUSY_LEGAL = 30
BUSY_MATERIAL = 60
# where SF and xc0 pick different moves on an SF ply, rescore scores both this
# much deeper than SF played
SF_CHECK_EXTRA_DEPTH = 2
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


def sf_tier(tr, board):
    """The position's SF time tier, None for the plain budget."""
    w, d, l = tr.get('best_wdl') or (0.0, 0.0, 0.0)
    if abs(w - l) > DECIDED_QD or d > DECIDED_QD:
        return "decided"
    if board.ply() >= BUSY_MIN_PLY and (board.legal_moves.count() > BUSY_LEGAL
                                        or material(board) > BUSY_MATERIAL):
        return "busy"
    return None


def parent_eval(plies, i):
    """(white-POV Q, draw share) the search before ply i gave the move that
    led to it, nan when unknown."""
    if i > 0:
        parent = plies[i - 1]
        for c in parent.get('candidate_moves', []):
            if c['uci'] == parent['move_played']:
                return c['Q'], c['Q_draw']
    return np.nan, np.nan


def set_ply_targets(tr, outcome):
    """Value target, policy target and their KLs against the net, on the ply."""
    wdl, nn_wdl, cm = tr.get('best_wdl'), tr.get('root_wdl_nn'), tr.get('candidate_moves')
    tr['wdl_target'] = blend_wdl_stm(outcome, wdl)
    tr['policy'], tr['kl'] = [], 0.0
    if cm:
        tr['policy'] = policy_from_raw_visits(tr['raw_visits'])
        tr['kl'] = float(kl_divergence([c['visits'] for c in cm],
                                       [c.get('P_raw', c['P']) for c in cm]))
    tr['kl_value'] = (float(kl_divergence(wdl, nn_wdl))
                      if wdl is not None and nn_wdl is not None else 0.0)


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

    def set_config(self, cfg):
        """Adopt a reloaded config; the scorers hold values read from it."""
        self.config = cfg
        self.scorer = make_scorer('rescore', cfg)
        self.lc0.scorer = make_scorer('lc0', cfg)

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
        return self.lc0.ingest(meta)

    def start_game(self, pkl_file):
        """Read a finished game, build its targets and send its xc0 plies to SF."""
        path = str(pkl_file)
        opener = gzip.open if path.lower().endswith('.gz') else open
        with opener(path, 'rb') as f:
            record = pickle.load(f)

        header, plies = record['header'], record['plies']
        gid = str(header.get('game_id'))
        if gid in self.games_seen:
            return

        cfg = self.config
        moves = [p['move_played'] for p in plies]
        board_ch, b_fast = reconcile_game_boards(
            header['start_fen'], header.get('history_uci'), moves)
        game = self.new_game_state(gid, header, plies, moves, path)
        outcomes = deviation_outcomes(
            plies, board_ch.turn, header['result'], cfg.value_bootstrap_at_sample)

        to_sf = []
        for i, mv in enumerate(moves):
            game['n_legal'].append(board_ch.legal_moves.count())
            position = self.prepare_ply(game, i, outcomes[i], board_ch, b_fast)
            if position is not None:
                to_sf.append(position)
            board_ch.push(chess.Move.from_uci(mv))
            b_fast.push_uci(mv)
        # the last move mated: its mate distance is 1
        game['mated'] = board_ch.is_checkmate()

        if not to_sf and not game['sf_checks']:
            self.finalize_game(game)
            return
        self.pending[gid] = game
        self.stats.n_sf_submitted += len(to_sf)
        # the moves let the SF thread follow PVs across plies
        info = {"moves": moves}
        if game['sf_checks']:
            info["sf_checks"] = [c['args'] for c in game['sf_checks'].values()]
        # validation games are the cleanest quality signal there is -- high
        # sims, no training use -- so they buy a deeper SF pass
        if game['is_validation'] and cfg.rescore_movetime_validation_ms:
            info["movetime_ms"] = cfg.rescore_movetime_validation_ms
        self.game_q.put((gid, to_sf, info))

    def new_game_state(self, gid, header, plies, moves, path):
        cfg = self.config
        # controller data: the looper's picked plies with check-ins, and the
        # ones labelled here (every game, validation included)
        picks = {i: p['ctrl_pick'] for i, p in enumerate(plies)
                 if p.get('ctrl_pick') and p.get('ctrl') and len(p['ctrl']['root_n'])}
        n_ctrl = sum('ctrl_sum' in p for p in plies)
        kept = (select_kept(picks, n_ctrl, cfg.ctrl_data_keep)
                if picks and cfg.ctrl_data_keep else set())
        return {
            'gid': gid,
            'header': header,
            # the header plus the move list, as the lc0 replay helpers want it
            'game_data': {**header, 'moves_played': moves},
            'plies': plies,
            'pkl_path': path,
            'is_validation': 'validation' in header.get('scenario', '').lower(),
            # snapshot, so a hot reload doesn't change the rules of an in-flight
            # game
            'cfg': SimpleNamespace(
                rescore_esl_inaccuracy=cfg.rescore_esl_inaccuracy,
                rescore_esl_blunder=cfg.rescore_esl_blunder,
                rescore_analyze_batch=cfg.rescore_analyze_batch,
            ),
            'ctrl_picks': picks,
            'ctrl_kept': kept,
            # legal moves per ply, for the mate consistency pass
            'n_legal': [],
            # plies SF scores
            'ply_states': [],
            # (ply_i, stm, outcome, Sample) and (ply_i, stm, Sample)
            'sf_examples': [],
            # ply_i -> SFRescoreThread.search_check's arguments, the policy
            # indices of the two moves and, once searched, their evals
            'sf_checks': {},
            'lc0_examples': [],
            'proven_pv_examples': [],
        }

    def prepare_ply(self, game, i, outcome, board_ch, b_fast):
        """Set ply i's targets and file it by who played it: SF's, lc0's and
        proven-mate plies become samples here, xc0's wait for SF. Returns the
        position to send to SF: (ply_idx, board, xc0's move, tier, side,
        controller moves), or None."""
        header, tr = game['header'], game['plies'][i]
        mv, method = tr['move_played'], tr.get('sel_method')
        turn, result = board_ch.turn, header['result']
        z_stm = result if turn else -result
        training = not game['is_validation']
        tr['stm'] = bool(turn)
        tr['z_wdl'] = z_to_wdl(z_stm)

        # proven-mate plies have no candidate moves and a prebuilt policy
        if method == 'proven_pv':
            tr['kl'] = tr['kl_value'] = 0.0
            if training:
                game['proven_pv_examples'].append(
                    (i, turn, training_data_from_proven_pv(b_fast, tr, self.opening_counts)))
            return None

        outcome = outcome if turn else outcome[::-1].copy()
        set_ply_targets(tr, outcome)
        cm = tr.get('candidate_moves', [])
        is_sf = header.get('vs_stockfish', False) and turn == header.get('stockfish_color')
        if not cm or (is_sf and not training):
            return None

        # an lc0 ply (vs_leela) trains on lc0's search but is never scored: it
        # stays out of SF analysis, blunder routing and every stat
        if method == 'lc0':
            if training:
                game['lc0_examples'].append(
                    (i, turn, training_data_from_lc0(b_fast, tr, self.opening_counts)))
            return None

        if is_sf:
            # targets wait for finalize_game, which knows the blunder cuts and
            # which move SF scores higher
            sample = training_data_from_sf(b_fast, mv, tr, self.opening_counts)
            game['sf_examples'].append((i, turn, outcome, sample))
            rival, depth = sf_rival(tr, mv), header.get('sf_depth')
            if rival and depth:
                game['sf_checks'][i] = {
                    'args': (i, board_ch.copy(), mv, rival, int(depth) + SF_CHECK_EXTRA_DEPTH),
                    'idx': b_fast.moves_to_indices([mv, rival]),
                    'priors': legal_priors(tr, b_fast.legal_moves())}
            return None

        xerces_uci = tr.get('xc0_move') or mv
        if xerces_uci == mv and not method:
            xerces_uci = max(cm, key=lambda c: max(1, c['visits']))['uci']
        kept = i in game['ctrl_kept']
        x = ply_x(tr, b_fast)
        parent_q, parent_d = parent_eval(game['plies'], i)
        game['ply_states'].append({
            'ply_idx': i,
            'mv': mv,
            'turn': bool(turn),
            'tr': tr,
            'cm': cm,
            'Z_stm': z_stm,
            'lms': b_fast.legal_moves(),
            'x': x,
            'okey': self.opening_counts.key(b_fast, x),
            'xerces_uci': xerces_uci,
            # for the lc0 waypoint FEN check
            'sfen': b_fast.fen(include_counters=False),
            'parentQ_white': parent_q,
            'parent_p_draw': parent_d,
            'fen': b_fast.fen() if kept else None,
        })
        ctrl = [m for m in tr['ctrl']['leader'] if m] + [xerces_uci] if kept else None
        return (i, board_ch.copy(), xerces_uci, sf_tier(tr, board_ch), side_moves(tr), ctrl)

    def handle_game_results(self, gid, results):
        # an lc0 audit never enters self.pending
        if gid in self.lc0.audits:
            self.lc0.record_audit(gid, results)
            return
        if gid not in self.pending:
            return

        game = self.pending.pop(gid)
        for r in results:
            if 'sf_check' in r:
                game['sf_checks'][r['ply_idx']]['evals'] = r['sf_check']
        results = [r for r in results if 'sf_check' not in r]
        self.stats.add_sf(results)
        ply_map = {p['ply_idx']: p for p in game['ply_states']}
        for r in results:
            ply = ply_map.get(r['ply_idx'])
            if ply is None:
                continue
            for k in ('best_uci', 'best_cp', 'best_abs', 'played_cp', 'played_abs'):
                ply[k] = r[k]
            for k in ('best_depth', 'pair_cp', 'rb_pair_cp'):
                ply[k] = r.get(k)
            ply['sf_best_wdl'] = r.get('best_wdl')
            ply['sf_played_wdl'] = r.get('played_wdl')
            if 'ctrl_evals' in r:
                ply['ctrl_sf'] = r
            # rescore scores xc0's pick; on a sampled ply that is not the
            # move played, so its mate is kept apart and the played move's
            # is left to consolidate_mates
            sampled = ply['xerces_uci'] != ply['mv']
            set_mate_distance(ply['tr'], r['mate'],
                              None if sampled else r['played_mate'],
                              'derived' if r.get('skipped') else 'sf')
            ply['tr']['xc0_move_mate_distance'] = r['played_mate'] if sampled else None
        self.finalize_game(game)

    def finalize_game(self, game):
        """Score the game's plies, offer its samples and write its records."""
        if self.stats.start_time is None:
            self.stats.start_time = time.time()
        # before any CPL, TSL, blunder or target is read off the SF evals
        consolidate_mates(game)

        states = sorted(game['ply_states'], key=lambda p: p['ply_idx'])
        rows = {p['ply_idx']: self.score_ply(game, p) for p in states}
        # (CPL, SF depth, ESL) per ply for the game record
        scores = {p['ply_idx']: (int(round(p['score'].loss)), p.get('best_depth'),
                                 rnd(p['esl'], 4)) for p in states}
        # white-POV SF WDL of the position at each blunder ply
        cut_white = {p['ply_idx']: self.blunder_wdl(p) for p in states if p['blunder']}
        cut_white.update(self.settle_sf_plies(game))
        cuts = blunder_cut_outcomes(
            game['plies'], cut_white, self.config.value_bootstrap_at_sample)

        self.offer_sf_plies(game, cuts)
        self.offer_lc0_plies(game, cuts)
        self.offer_proven_plies(game, scores)
        if not game['is_validation']:
            self.offer_xc0_plies(game, states, cuts, rows)
        self.write_game(game, list(rows.values()), scores)

    def score_ply(self, game, ply):
        """CPL, ESL, KL and routing of one SF-scored ply, kept on the ply.
        Returns its analysis row; ce is filled in only if the ply trains."""
        cfg, tr, cm = game['cfg'], ply['tr'], ply['cm']
        kl = tr['kl']
        ms = self.scorer.score(ply['best_uci'], ply['best_cp'], ply['xerces_uci'],
                               ply['played_cp'], z_stm=ply['Z_stm'])
        esl = expected_score_loss(ms.best_cp, ms.best_cp - ms.loss)
        # KLp is logged for every scored ply, validation included; only
        # training plies move the quantile trackers
        ply.update(score=ms, esl=esl, kl=kl, blunder=not ms.missed_mate and is_esl_candidate(
            ms.best_cp, ply['played_cp'], esl, ply['Z_stm'], cfg.rescore_esl_blunder)[0])
        self.stats.add_ctrl_ply(ply, self.config.rescore_esl_blunder)

        if not game['is_validation']:
            ply['stat_keys'] = self.stats.accumulate_blunder_stats(
                ms.missed_mate, ms.best_cp, ply['played_cp'], ms.loss, ply['Z_stm'], esl, cfg)
            # a blunder is handed to the teacher instead of trained on
            # directly; a teacher ply goes there as well as training
            ply['teacher'] = (not ply['blunder'] and not ms.missed_mate
                              and esl >= cfg.rescore_esl_inaccuracy
                              and policy_value_miss(cm, ms.best_uci))
            self.admission.track_klp(kl, self.config.kl_quantile_lr)

        return {
            'move_num': ply['ply_idx'], 'played_move': ply['mv'],
            'most_visited_move': ply['xerces_uci'], 'best_move': ms.best_uci,
            'best_cp': ms.best_cp, 'delta': ms.loss, 'played_cp': ply['played_cp'],
            'best_absolute': ply['played_abs'] if ms.swapped else ply['best_abs'],
            'played_absolute': ply['played_abs'], 'stm': ply['turn'], 'loss': ms.loss,
            'stop_reason': tr.get('stop_reason', ''), 'sims': tr.get('sims', 0),
            'parentQ_white': ply['parentQ_white'], 'parent_p_draw': ply['parent_p_draw'],
            'esl': esl, 'kl': kl, 'ce': np.nan, 'root_mch': tr.get('root_mch'),
            **{k: clip_mate(tr.get(k)) for k in MATE_COLS},
        }

    def settle_sf_plies(self, game):
        """Finish the policy of SF's plies, and its KL: swapped toward SF's
        move by what it gains over xc0's pick, fully at rescore_esl_blunder,
        unless xc0's proofs settled it. Returns {ply_i: white-POV SF WDL} of the plies SF
        blundered, by the rule for xc0's own blunders."""
        cuts = {}
        full, result = game['cfg'].rescore_esl_blunder, game['header']['result']
        for n, (i, stm, outcome, sample) in enumerate(game['sf_examples']):
            tr, check = game['plies'][i], game['sf_checks'].get(i, {})
            if 'evals' in check:
                _, _, mv, rival, _ = check['args']
                # a proven move is worth its mate, whatever SF saw
                mates = tr.get('xc0_played_mate_distance'), tr.get('xc0_mate_distance')
                sf, xc0 = (mate_evals(m, stm) if m else e
                           for m, e in zip(mates, check['evals']))
                w = 0.0
                if sf_proof(tr, mv) is None:
                    w = min(1.0, expected_score_loss(sf[0], xc0[0]) / full)
                    indices, pi = sample.policy
                    at = [int(np.flatnonzero(indices == j)[0]) for j in check['idx']]
                    pi = swap_toward(pi, *at, w)
                    sample = sample._replace(
                        policy=(indices, pi), kl=float(kl_divergence(pi, check['priors'])))
                    game['sf_examples'][n] = (i, stm, outcome, sample)

                z_stm = result if stm else -result
                ms = self.scorer.score(rival, xc0[0], mv, sf[0], z_stm=z_stm)
                esl = expected_score_loss(ms.best_cp, ms.best_cp - ms.loss)
                blunder = not ms.missed_mate and is_esl_candidate(
                    ms.best_cp, sf[0], esl, z_stm, full)[0]
                if blunder:
                    cuts[i] = self.blunder_wdl({
                        'score': ms, 'turn': stm, 'sf_best_wdl': xc0[2], 'sf_played_wdl': sf[2]})
                tr['sf_check'] = (sf[0], xc0[0], rnd(w, 4), blunder)
            tr['policy'] = [(int(j), float(p)) for j, p in zip(*sample.policy)]
            tr['kl'] = sample.kl
        return cuts

    @staticmethod
    def blunder_wdl(ply):
        ms = ply['score']
        w = ply.get('sf_played_wdl' if ms.swapped else 'sf_best_wdl')
        if w is None:
            w = scalar_to_wdl(cp_to_value_tanh(ms.best_cp))
        return stm_to_white_wdl(w, ply['turn'])

    def offer(self, game, i, kind, source, sample, Y, tsl=0.0, weight=1.0):
        """Offer ply i to admission with value target Y. weight scales both
        heads. Returns whether it was taken."""
        node = game['plies'][i]
        entry = (sample.x, None, sample.policy, Y, weight,
                 sample.pwht * weight, source, ply_md(node))
        ok = self.admission.admit(
            entry, sample.okey, tsl, target_kl(Y, node), sample.kl, ctrl_shaky(node),
            game['header']['result'] == 0, sample.n_legal)
        self.admission.count_offer(kind, ok)
        return ok

    @staticmethod
    def set_value_target(node, Y):
        """Y as the ply's value target, or the mate's own result when its mate
        distance is known."""
        md = ply_md(node)
        node['wdl_target'] = hard_wdl(md) if md else Y
        return node['wdl_target']

    def offer_sf_plies(self, game, cuts):
        """SF plies: the outcome, cut at a later blunder, half blended with SF's
        WDL head (tanh(cp) for logs without it)."""
        for i, stm, outcome, sample in game['sf_examples']:
            node = game['plies'][i]
            if i in cuts:
                outcome = stm_to_white_wdl(cuts[i], stm)
            sf_w, sf_v = node.get('sf_wdl'), node.get('sf_value')
            if sf_w is None and sf_v is not None:
                sf_w = scalar_to_wdl(sf_v)
            Y = outcome if sf_w is None else (
                0.5 * outcome + 0.5 * np.asarray(sf_w, dtype=np.float32)).astype(np.float32)
            Y = self.set_value_target(node, Y)
            self.opening_counts.bump(sample.okey)
            self.offer(game, i, 'sf', SF_SOURCE, sample, Y)

    def offer_lc0_plies(self, game, cuts):
        """lc0 plies: valued as an xc0 ply is."""
        for i, stm, sample in game['lc0_examples']:
            node = game['plies'][i]
            Y = self.set_value_target(node, cut_target(node, cuts.get(i), stm))
            self.opening_counts.bump(sample.okey)
            self.offer(game, i, 'vsl', 'lc0', sample, Y)

    def offer_proven_plies(self, game, scores):
        """Proven-mate PV plies: the proof's WDL and mate distance, always taken.
        Counted as xc0's only when xc0 proved the mate."""
        for i, _, sample in game['proven_pv_examples']:
            node = game['plies'][i]
            node['wdl_target'] = Y = np.asarray(node['best_wdl'], dtype=np.float32)
            node['mate_distance'] = int(node.get('proven_pv_md', node.get('xc0_mate_distance', 0)))
            kind, source = {'xc0': ('xc0', 'xc0'), 'sf': ('sf', SF_SOURCE)}.get(
                node.get('proven_by', 'xc0'), ('vsl', 'lc0'))
            self.opening_counts.bump(sample.okey)
            self.offer(game, i, kind, source, sample, Y)
            if kind == 'xc0':
                # on the game record only; the acc and trend stats read
                # SF-scored plies
                scores[i] = (0, None, 0.0)

    def offer_xc0_plies(self, game, states, cuts, rows):
        """xc0's own plies: blunders go to the teacher instead of training,
        teacher plies go to both, at LC0_SENT_XC0_WEIGHT here."""
        for ply in states:
            i, node = ply['ply_idx'], ply['tr']
            Y = self.set_value_target(node, cut_target(node, cuts.get(i), ply['turn']))
            klv = target_kl(Y, node)
            self.admission.track_klv(klv, self.config.kl_quantile_lr)
            if node.get('best_wdl') is not None:
                # logged CE only, against the raw game result: Y is half the
                # search WDL, so CE(Y, search WDL) is partly self-referential
                rows[i]['ce'] = cross_entropy(
                    z_to_wdl(ply['Z_stm']), np.array(node['best_wdl'], dtype=np.float32))

            # the position was played either way, so the opening table is
            # bumped even when the sample itself goes to the teacher
            self.opening_counts.bump(ply['okey'])
            sent = ((ply['blunder'] or ply['teacher'])
                    and self.lc0.queue(game['game_data'], ply, 'teacher' if ply['teacher'] else None))
            if sent:
                self.stats.count_lc0_send(ply['stat_keys'])
            if ply['blunder']:
                if sent:
                    continue
                console.out(f"{RS} lc0 queue refused blunder {game['gid']} ply {i}, "
                            f"left to the training path")

            sample = Sample(ply['x'], sparse_policy(*zip(*node['policy'])), 1.0, ply['okey'],
                            ply['kl'], len(ply['lms']))
            tsl = 1000 * ply['esl']
            if self.offer(game, i, 'xc0', 'xc0', sample, Y, tsl,
                          LC0_SENT_XC0_WEIGHT if sent else 1.0):
                self.admission.track_accepted(ply['score'].loss, tsl, klv, ply['kl'])

    def write_game(self, game, rows, scores):
        """The finished game into the analysis table, stats, controller data and
        its on-disk record; prints the reports when they are due."""
        header = game['header']
        df = pd.DataFrame(rows, columns=ANALYSIS_COLS).astype(
            {'root_mch': 'float32', **dict.fromkeys(MATE_COLS, 'Int8')})
        df['played_best_move'] = df['delta'] <= 0
        for key in ('game_id', 'scenario', 'stockfish_color'):
            df[key] = header.get(key)
        df['ts'] = int(header.get('ts'))
        df['run'] = run_for_epoch(header.get('model_epoch', 0))
        self.analyzed_results.append({'df': df})

        self.stats.games_processed += 1
        self.stats.total_plies += len(rows)
        self.stats.record_report_game(header, len(game['plies']), df, game['ply_states'])
        reviewable = self.decide_reviewable(header.get('scenario', ''))
        self.ctrl_data.write(game)
        write_lean_record(self.layout, game, scores, reviewable)
        self.games_seen.add(game['gid'])

        # the controller flag is run-wide
        if self.config.ctrl_enable:
            self.stats.ctrl_games += 1
            if self.stats.ctrl_games % CTRL_WINDOW_GAMES == 0:
                console.report(self.stats.print_ctrl_stats)
        if len(self.analyzed_results) >= game['cfg'].rescore_analyze_batch:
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
