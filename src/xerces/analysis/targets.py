"""Training targets: value (outcome blended with search WDL) and policy."""
from collections import namedtuple

import numpy as np

from xerces.training.replay_buffer import POLICY_DIM
from xerces.utils import blend_to_uniform, kl_divergence, stm_to_white_wdl

# one ply's inputs to admission; policy is dense, kl is KL(visits || priors)
Sample = namedtuple("Sample", "x policy pwht okey kl n_legal")

# SF-ply policy: SF's share of the blend when SF's move is not the search's
# top move, by game outcome from SF's side
SF_POLICY_W_WON = 0.8
SF_POLICY_W_OTHER = 0.5
# SF's move as a policy target: this share on SF's move, the rest flat
SF_MOVE_SHARE = 0.8


def z_to_wdl(z_stm):
    if z_stm > 0:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)
    elif z_stm < 0:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return np.array([0.0, 1.0, 0.0], dtype=np.float32)


def blend_wdl_stm(outcome_wdl_stm, best_wdl_stm):
    """Blend an outcome WDL and the search WDL, both in STM perspective."""
    if best_wdl_stm is None:
        return outcome_wdl_stm
    return (0.5 * outcome_wdl_stm + 0.5 * np.asarray(best_wdl_stm, dtype=np.float32))


def sampled_off_pick(p):
    """A sampled move that differs from xc0's own pick. Older logs leave
    xc0_move None when the two match."""
    xc0 = p.get('xc0_move')
    return (p.get('sel_method') == 'sampled' and bool(xc0)
            and xc0 != p.get('move_played'))


def deviation_outcomes(plies, white_first, result, bootstrap):
    """White-POV outcome WDL per ply. With bootstrap, a sampled move that
    differed from Xerces's choice ends a segment: that ply and every ply
    before it, back to the previous such move, take the search WDL from just
    before the sampled move instead of the game result."""
    carry = z_to_wdl(result)
    out = [None] * len(plies)
    for i in range(len(plies) - 1, -1, -1):
        p = plies[i] or {}
        bw = p.get('best_wdl')
        if (bootstrap and bw is not None and sampled_off_pick(p)):
            bw = np.asarray(bw, dtype=np.float32)
            white = white_first if i % 2 == 0 else not white_first
            carry = bw if white else bw[::-1].copy()
        out[i] = carry
    return out


def blunder_cut_outcomes(plies, cut_white, bootstrap):
    """White-POV WDL per ply from the nearest SF-flagged blunder at or after
    it. A sampled deviation that deviation_outcomes already cuts at wins when
    it is nearer; plies with neither ahead of them are left out."""
    out = {}
    carry = None
    for i in range(len(plies) - 1, -1, -1):
        p = plies[i] or {}
        if i in cut_white:
            carry = cut_white[i]
        elif (bootstrap and p.get('best_wdl') is not None
                and sampled_off_pick(p)):
            carry = None
        if carry is not None:
            out[i] = carry
    return out


def blend_wdl(z_stm, best_wdl_white_pov, is_white):
    """50% game result (one-hot), 50% Xerces search WDL."""
    z_wdl = z_to_wdl(z_stm)

    if best_wdl_white_pov is not None:
        bw = np.array(best_wdl_white_pov, dtype=np.float32)
        if not is_white:
            bw = bw[[2, 1, 0]]
    else:
        bw = z_wdl

    return (0.5 * z_wdl + 0.5 * bw).astype(np.float32)


def cut_target(node, cut, stm):
    """The ply's value target. cut, when not None, is SF's white-POV WDL before
    a later blunder that decided the game: it takes the outcome's place."""
    if cut is None:
        return node['wdl_target']
    return blend_wdl_stm(stm_to_white_wdl(cut, stm), node.get('best_wdl'))


def target_kl(Y, node):
    nn = node.get('root_wdl_nn')
    return float(kl_divergence(Y, nn)) if nn is not None else 0.0


def floor_visits(cm, legal):
    """{uci: visits} over every legal move, 1 visit at least."""
    vmap = {c['uci']: max(1, int(c['visits'])) for c in cm}
    for u in legal:
        vmap.setdefault(u, 1)
    return vmap


def visit_kl(vmap, cm):
    """KL(visits || xc0's raw priors)."""
    priors = {c['uci']: c.get('P_raw', c['P']) for c in cm}
    return kl_divergence(list(vmap.values()), [priors.get(u, 0.0) for u in vmap])


def visit_policy(visits, prior_clip_max):
    """Visit counts as a policy: 1-visit floor, normalized, clipped."""
    p = np.maximum(np.asarray(visits, dtype=np.float32), 1)
    p /= p.sum()
    return blend_to_uniform(p, 1e-6, prior_clip_max)


def dense_policy(indices=(), probs=()):
    policy = np.zeros(POLICY_DIM, dtype=np.float32)
    for idx, p in zip(indices, probs):
        policy[int(idx)] += p
    return policy


def sf_move_target(ucis, mv):
    """SF_MOVE_SHARE on mv, the rest spread evenly over the other moves in
    ucis; 1.0 when mv is the only move. Aligned to ucis."""
    n = len(ucis)
    if n == 1:
        return np.ones(1)
    p = np.full(n, (1.0 - SF_MOVE_SHARE) / (n - 1))
    p[ucis.index(mv)] = SF_MOVE_SHARE
    return p


def policy_from_raw_visits(raw_visits, prior_clip_max):
    indices, visits = raw_visits
    probs = visit_policy(visits, prior_clip_max)
    return list(zip(np.asarray(indices).tolist(), probs.tolist()))


def ply_x(tr, board):
    """Encoded board for a ply record, preferring the cached encoding from
    play time."""
    if "xc0bpa" in tr:
        return tr["xc0bpa"]
    return board.encode("xc0-bpa")


def training_data_from_sf(board, mv, tr, sf_won, counts, prior_clip_max):
    """One SF ply. Policy: Xerces's search when SF played the search's top move;
    otherwise sf_move_target on SF's move blended with the search, SF weight
    SF_POLICY_W_WON if SF won the game else SF_POLICY_W_OTHER. The clip is
    applied after the blend."""
    lms = board.legal_moves()
    idx_uci = dict(zip(board.moves_to_indices(lms), lms))
    vmap = {u: 1.0 for u in lms}
    for idx, v in zip(*tr['raw_visits']):
        u = idx_uci.get(int(idx))
        if u is not None:
            vmap[u] = max(1.0, float(v))
    ucis = list(vmap)
    visits = np.array(list(vmap.values()), dtype=np.float64)

    pi = visits / visits.sum()
    if mv != max(vmap, key=vmap.get):
        w = SF_POLICY_W_WON if sf_won else SF_POLICY_W_OTHER
        pi = w * sf_move_target(ucis, mv) + (1 - w) * pi
    pi = (pi / sum(pi)).astype(np.float32)
    pi = blend_to_uniform(pi, 1e-6, prior_clip_max)

    x = board.encode("xc0-bpa")
    return Sample(x, dense_policy(board.moves_to_indices(ucis), pi), 1.0, counts.key(board, x),
                  visit_kl(vmap, tr['candidate_moves']), len(lms))


def training_data_from_lc0(board, tr, counts):
    """One lc0 ply of a vs_leela game, built as an xc0 ply is: lc0's visits are
    the policy target and the ply's NN fields are xc0's, so the KL is lc0's
    target against xc0's priors."""
    cm, lms = tr['candidate_moves'], board.legal_moves()
    x = ply_x(tr, board)
    return Sample(x, dense_policy(*zip(*tr['policy'])), 1.0, counts.key(board, x),
                  visit_kl(floor_visits(cm, lms), cm), len(lms))


def training_data_from_proven_pv(board, tr, counts):
    """One proven-mate PV ply, with the policy written at play time (pwht 1 on
    attacker plies, 0 on defender plies). Never scored by Stockfish."""
    x = ply_x(tr, board)
    policy = tr.get('policy') or [(0, 0.0)]
    return Sample(x, dense_policy(*zip(*policy)), float(tr.get('proven_pv_pwht', 0.0)),
                  counts.key(board, x), 0.0, len(board.legal_moves()))
