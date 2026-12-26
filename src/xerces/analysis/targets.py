"""Training targets: value (outcome blended with search WDL) and policy."""
from collections import namedtuple

import numpy as np

from xerces.utils import kl_divergence, stm_to_white_wdl

# one ply's inputs to admission; policy is sparse with every legal move in it,
# kl is KL(policy || priors)
Sample = namedtuple("Sample", "x policy pwht okey kl n_legal")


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


def hard_wdl(md):
    """A known mate as a WDL target: won when mating, lost when mated."""
    return np.array([1, 0, 0] if md > 0 else [0, 0, 1], dtype=np.float32)


def target_kl(Y, node):
    nn = node.get('root_wdl_nn')
    return float(kl_divergence(Y, nn)) if nn is not None else 0.0


def sparse_policy(indices, probs):
    """(int16 indices, float32 values). Every legal move is present; 0.0 is
    legal but unvisited."""
    return np.asarray(indices, dtype=np.int16), np.asarray(probs, dtype=np.float32)


def visit_policy(visits):
    """Visit counts as a policy; all zeros when nothing was visited."""
    p = np.asarray(visits, dtype=np.float64)
    return p / max(p.sum(), 1.0)


def policy_from_raw_visits(raw_visits):
    indices, visits = raw_visits
    return list(zip(np.asarray(indices).tolist(), visit_policy(visits).tolist()))


def sf_rival(tr, mv):
    """xc0's pick on an SF ply where SF played another move, else None; None
    too when xc0 has proven the position lost, where no move is better."""
    pick = tr.get('xc0_move')
    if not pick or pick == mv or (tr.get('xc0_mate_distance') or 0) < 0:
        return None
    return pick


def sf_proof(tr, mv):
    """What xc0's proofs say of an SF ply where it picked another move:
    'mate' when it has a mate that mv is not known to keep, 'loses' when mv
    is proven lost and the position is not, else None."""
    if sf_rival(tr, mv) is None:
        return None
    played = tr.get('xc0_played_mate_distance') or 0
    if (tr.get('xc0_mate_distance') or 0) > 0:
        return None if played > 0 else 'mate'
    return 'loses' if played < 0 else None


def legal_priors(tr, lms):
    """The net's raw priors in the order of lms."""
    p = {c['uci']: c.get('P_raw', c['P']) for c in tr['candidate_moves']}
    return [p.get(m, 0.0) for m in lms]


def swap_toward(pi, sf_i, xc0_i, w):
    """pi with SF's move and xc0's pick w of the way to trading shares; the
    other moves keep theirs. Unchanged when SF's move already has the larger
    share."""
    pi = pi.copy()
    d = w * max(pi[xc0_i] - pi[sf_i], 0.0)
    pi[sf_i] += d
    pi[xc0_i] -= d
    return pi


def ply_x(tr, board):
    """Encoded board for a ply record, preferring the cached encoding from
    play time."""
    if "xc0bpa" in tr:
        return tr["xc0bpa"]
    return board.encode("xc0-bpa")


def training_data_from_sf(board, mv, tr, counts):
    """One SF ply. Policy: xc0's visits; all on its mate when it has one SF's
    move is not known to keep, none on a move of SF's it has proven lost, and
    all on SF's move when nothing was visited."""
    lms = board.legal_moves()
    indices = board.moves_to_indices(lms)
    vmap = {int(idx): int(v) for idx, v in zip(*tr['raw_visits'])}
    pi = visit_policy([vmap.get(int(idx), 0) for idx in indices])
    proof = sf_proof(tr, mv)
    if proof == 'loses':
        pi[lms.index(mv)] = 0.0
    if proof == 'mate' or (proof and not pi.any()):
        pi = np.eye(len(lms))[lms.index(tr['xc0_move'])]
    elif not pi.any():
        pi = np.eye(len(lms))[lms.index(mv)]
    pi = pi / pi.sum()

    x = board.encode("xc0-bpa")
    return Sample(x, sparse_policy(indices, pi), 1.0, counts.key(board, x),
                  float(kl_divergence(pi, legal_priors(tr, lms))), len(lms))


def training_data_from_lc0(board, tr, counts):
    """One lc0 ply of a vs_leela game, built as an xc0 ply is: lc0's visits are
    the policy target and the ply's NN fields are xc0's, so the KL is lc0's
    target against xc0's priors."""
    x = ply_x(tr, board)
    return Sample(x, sparse_policy(*zip(*tr['policy'])), 1.0, counts.key(board, x),
                  tr['kl'], len(board.legal_moves()))


def training_data_from_proven_pv(board, tr, counts):
    """One proven-mate PV ply, with the policy written at play time (pwht 1 on
    attacker plies, 0 on defender plies). Never scored by Stockfish."""
    x = ply_x(tr, board)
    policy = tr.get('policy') or [(0, 0.0)]
    return Sample(x, sparse_policy(*zip(*policy)), float(tr.get('proven_pv_pwht', 0.0)),
                  counts.key(board, x), 0.0, len(board.legal_moves()))
