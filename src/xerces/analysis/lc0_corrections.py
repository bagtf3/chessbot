"""lc0 corrections: which plies go to the teacher, the probes sent, the samples
that come back and the Stockfish audit of them."""
import random

import chess
import numpy as np
from pyfastchess import Board

from xerces.analysis.admission import ACCEPT_ONE_LEGAL_P, ACCEPT_TSL_GOOD
from xerces.analysis.mates import ply_md
from xerces.analysis.move_scoring import make_scorer
from xerces.lc0.replay import lc0_replay_spec
from xerces.training.opening_counts import REWEIGHT_INELIGIBLE
from xerces.training.replay_buffer import sparsify_policy
from xerces.utils import blend_to_uniform, ema_step, expected_score_loss

# lc0 audit smoothing, counted in scored positions
AUDIT_EMA_SPAN = 2000
# blunder rule: a rescore_esl_blunder slip in a game the mover lost or drew,
# an ESL_ANY_MIN slip in any game, or F (a won position thrown away)
ESL_ANY_MIN = 0.20
F_MIN_V = 1200
F_MAX_P = 1000
# teacher stream: plies the blunder path did not take,
# sent to lc0 for one ply when ESL clears rescore_esl_inaccuracy and xc0's
# search disagrees with SF's move (see policy_value_miss). The xc0 sample
# still trains, at LC0_SENT_XC0_WEIGHT.
# weight multiplier on an xc0 sample whose position also went to lc0
LC0_SENT_XC0_WEIGHT = 0.5
LC0_TEACHER_TOP_K = 5
LC0_TEACHER_PV_K = 2


def is_esl_candidate(v, p, esl, z_stm, esl_blunder):
    """Scalar ESL rule: E for the ESL thresholds, F for a thrown-away won
    position, F first. Returns (is_candidate, label)."""
    if z_stm <= 0 and v >= F_MIN_V and p < F_MAX_P:
        return True, "F"
    if esl >= ESL_ANY_MIN or (z_stm <= 0 and esl >= esl_blunder):
        return True, "E"
    return False, None


def policy_value_miss(cm, sf_uci):
    """SF's move outside xc0's top K by visits or by prior, or top PV_K by
    prior yet outside the top PV_K by visits -- policy and value disagree."""
    by_visits = [c['uci'] for c in
                 sorted(cm, key=lambda c: c['visits'], reverse=True)]
    by_prior = [c['uci'] for c in sorted(cm, key=lambda c: c['P'], reverse=True)]
    k, pv_k = LC0_TEACHER_TOP_K, LC0_TEACHER_PV_K
    return (sf_uci not in by_visits[:k]
            or sf_uci not in by_prior[:k]
            or (sf_uci in by_prior[:pv_k] and sf_uci not in by_visits[:pv_k]))


class Lc0Corrections:
    def __init__(self, cfg, game_q, admission):
        self.game_q = game_q
        self.admission = admission
        self.scorer = make_scorer('lc0', cfg)
        # teacher probes staged here; the runner chains them through the lc0
        # server. cfg stays None when the run has no lc0 server, which turns
        # queue into a no-op.
        self.pending = []
        self.cfg = None
        # lc0 audit: teacher output sent through SF to score it
        self.audits = {}
        self.audit_n = 0
        # EMA rather than a lifetime mean: a mid-run change to the sims budget
        # or the scoring rules should show up rather than be diluted forever.
        # ply0 lc0 and xc0 only ever step together, so uplift always reconciles.
        # seeded at the observed teacher/xerces loss so one lucky first
        # probe does not own the number for thousands of samples
        self.audit_ema = {'lc0': 9.4, 'xc0': 97.6, 'lc0_tsl': 15.0, 'xc0_tsl': 120.0}
        # ply0 audits, and those lc0 answered within ACCEPT_TSL_GOOD
        self.confirm_n = 0
        self.confirm_ok = 0

    def queue(self, game_data, aux, meta_extra=None):
        """Hand one blunder position to the teacher fleet.

        Only stages the spec; the runner drains pending onto the queue.
        Nothing is held for the reply -- a probe that never returns just
        means this position contributes no sample.
        """
        if self.cfg is None:
            return None

        # xc0_move is xc0's answer at the position; lc0 matching it ends the
        # confirmation chain after one ply
        meta = {
            'src_game_id': game_data.get('game_id'),
            'orig_cpl': aux.get('orig_cpl'),
            'xc0_move': aux.get('xerces_uci'),
        }
        meta.update(meta_extra or {})
        spec = lc0_replay_spec(
            self.cfg, game_data, aux['ply_i'], aux['sfen'], meta)
        if spec is not None:
            self.pending.append(spec)
        return spec

    def take_specs(self):
        """Read-and-clear the staged teacher probes."""
        out = self.pending
        self.pending = []
        return out

    def ingest(self, meta, prior_clip_max):
        """Turn a returned teacher probe into live_buffer samples.

        One per ply actually played -- syzygy or a terminal can end the probe
        short of LC0_BRP_PLIES. Straight visits and WDL, weight 1.0, no
        opening-table bump: these are not xerces-played positions.
        """
        # rebuilt from the path, not start_fen: a bare FEN has no history and
        # lc0's input stacks it
        board = Board(meta['replay_fen'])
        for uci in meta['replay_moves']:
            board.push_uci(uci)

        tree_data = meta.get('tree_search_data') or {}
        n = 0
        audit = []
        for k, mv in enumerate(meta.get('moves_played') or []):
            # collect_tree_search_data runs before plies is bumped, so the
            # search at moves_played[k] is stored under k, not k + 1
            tr = tree_data.get(k, tree_data.get(str(k)))
            if tr:
                n += self.add_example(board, tr, prior_clip_max)
                # only ply 0 is audited; the continuations go in untested
                cm = tr.get('candidate_moves') or [] if k == 0 else []
                if cm:
                    top = max(cm, key=lambda c: int(c['visits']))['uci']
                    audit.append((k, chess.Board(board.fen()), top))
            board.push_uci(mv)

        self.submit_audit(
            meta.get('game_id'), audit, meta.get('xc0_cpl'),
            meta.get('xc0_tsl'), meta.get('stream') != 'teacher')

        self.admission.sample_counts['lc0_samples'] += n
        self.admission.sample_counts_window['lc0_samples'] += n
        return n

    def submit_audit(self, game_id, positions, xc0_cpl=None,
                     xc0_tsl=None, blunder=False):
        """Score the teacher's own moves with SF, same budget and
        throttle as normal rescoring. Prefixed gid so it cannot collide with
        a real game in self.pending."""
        if not positions:
            return
        gid = f"lc0aud_{game_id}"
        self.audits[gid] = {
            'xc0_cpl': xc0_cpl,
            'xc0_tsl': xc0_tsl,
            'ucis': {k: uci for k, _, uci in positions},
            'blunder': blunder,
        }
        self.game_q.put((gid, positions, {}))

    def record_audit(self, gid, results):
        """Only ply 0 is submitted: it is the escalated blunder and
        the only ply xc0 also answered. Scored under normal rescoring rules."""
        info = self.audits.pop(gid, None) or {}
        ucis = info.get('ucis') or {}
        xc0_cpl = info.get('xc0_cpl')
        xc0_tsl = info.get('xc0_tsl')

        for r in results:
            k = r['ply_idx']
            ms = self.scorer.score(
                r['best_uci'], r['best_cp'], ucis.get(k, ''), r['played_cp'])
            lc0_tsl = 1000 * expected_score_loss(ms.best_cp, ms.best_cp - ms.loss)

            # each pair steps together, so the printed subtraction is one population
            E = self.audit_ema
            if xc0_cpl is not None:
                self.audit_n += 1
                E['lc0'] = ema_step(E.get('lc0'), ms.loss, AUDIT_EMA_SPAN)
                E['xc0'] = ema_step(E.get('xc0'), xc0_cpl, AUDIT_EMA_SPAN)
            if xc0_tsl is not None:
                E['lc0_tsl'] = ema_step(E.get('lc0_tsl'), lc0_tsl, AUDIT_EMA_SPAN)
                E['xc0_tsl'] = ema_step(E.get('xc0_tsl'), xc0_tsl, AUDIT_EMA_SPAN)

            if k == 0:
                ok = lc0_tsl <= ACCEPT_TSL_GOOD
                if info.get('blunder'):
                    self.confirm_n += 1
                    self.confirm_ok += ok

    def add_example(self, board, tr, prior_clip_max):
        """Teacher visits to policy: 1-visit floor on every legal move, then the
        unified blend_to_uniform(prior_clip_max), same as every other target."""
        cm = tr.get('candidate_moves') or []
        wdl = tr.get('best_wdl')
        if not cm or wdl is None:
            return False

        legal = board.legal_moves()
        if len(legal) <= 1 and random.random() >= ACCEPT_ONE_LEGAL_P:
            return False

        vmap = {c['uci']: max(1, int(c['visits'])) for c in cm}
        for u in legal:
            vmap.setdefault(u, 1)

        ucis = list(vmap)
        counts = np.array([vmap[u] for u in ucis], dtype=np.float32)
        counts /= counts.sum()
        counts = blend_to_uniform(counts, 1e-6, prior_clip_max)
        policy = np.zeros(1858, dtype=np.float32)
        for idx, p in zip(board.moves_to_indices(ucis), counts):
            policy[idx] += p

        Y = np.array(wdl, dtype=np.float32)
        record = (board.encode("xc0-bpa"), None, sparsify_policy(policy),
                  Y, 1.0, 1.0, 'lc0', ply_md(tr))
        self.admission.live_buffer.append(record, REWEIGHT_INELIGIBLE)
        return True
