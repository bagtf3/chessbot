"""Mate distances on game-log plies: merging proofs along the game line."""
import chess
import chess.engine

from xerces.utils import mate_after, mate_before, score_cp_stm_pov, score_cp_white_pov


def set_mate_distance(node, mate, played_mate, source):
    """STM-POV mate distances on a game-log ply: the position's and the
    played move's, with their source; None when unknown."""
    node['mate_distance'] = mate
    node['played_mate_distance'] = played_mate
    node['mate_distance_source'] = None if mate is None else source


def merge_mate(own, proof):
    """own tightened by proof, both STM-POV mate distances (None or 0 for
    none). A proof beats no mate; of two the shorter holds, as each bounds
    the distance; opposite signs keep own."""
    if not proof:
        return own
    if not own or ((own > 0) == (proof > 0) and abs(proof) < abs(own)):
        return proof
    return own


def clip_mate(md):
    """A mate distance held to int8; None stays None."""
    return None if md is None else max(-127, min(127, int(md)))


def ply_md(node):
    """Best-known STM-POV mate distance (fullmoves, int8, 0 = none) for MCH."""
    m = merge_mate(node.get('mate_distance'), node.get('xc0_mate_distance'))
    return clip_mate(m) or 0


def consolidate_mates(game_state):
    """Tighten every ply's mate distances with the proofs its neighbors along
    the game line hold, then rewrite the SF evals of a ply whose position or
    played move turned from no mate to mate.

    Only what follows from the moves actually played is used: a played move
    of mate p puts its child at mate_after(p); a child mated in K makes the
    played move a mate in K + 1; a child mating in K makes the played move a
    mate against in K. A position is at least as good as its played move,
    every move of a mated position is mated as soon, and a forced move is the
    position. Repeats until nothing moves."""
    plies, n_legal = game_state['plies'], game_state['n_legal']
    n = len(plies)
    md = [p.get('mate_distance') for p in plies]
    pmd = [p.get('played_mate_distance') for p in plies]
    before = list(zip(md, pmd))
    if n and game_state.get('mated'):
        pmd[-1] = merge_mate(pmd[-1], 1)

    changed = True
    while changed:
        changed = False
        for i in range(n):
            m, p = md[i], pmd[i]
            if m and m < 0:
                p = merge_mate(p, m)
            if i + 1 < n and md[i + 1]:
                p = merge_mate(p, mate_before(md[i + 1]))
            if p and (p > 0 or n_legal[i] == 1):
                m = merge_mate(m, p)
            if i > 0 and pmd[i - 1]:
                m = merge_mate(m, mate_after(pmd[i - 1]))
            if (m, p) != (md[i], pmd[i]):
                md[i], pmd[i], changed = m, p, True

    states = {s['ply_idx']: s for s in game_state['ply_states']}
    for i, node in enumerate(plies):
        if (md[i], pmd[i]) == before[i]:
            continue
        set_mate_distance(node, md[i], pmd[i], 'derived')
        turn = node.get('stm')
        st = states.get(i)
        if st is not None:
            turn = st['turn']
            if md[i] and not before[i][0]:
                st['best_cp'], st['best_abs'], st['sf_best_wdl'] = mate_evals(md[i], turn)
            # the played evals score xc0's pick, so only when it was played
            if pmd[i] and not before[i][1] and st['xerces_uci'] == st['mv']:
                st['played_cp'], st['played_abs'], st['sf_played_wdl'] = mate_evals(
                    pmd[i], turn)
        elif md[i] and not before[i][0] and node.get('sel_method') == 'stockfish':
            # SF's own move: a mate is a won or lost value and WDL
            node['sf_value'] = 1.0 if md[i] > 0 else -1.0
            node['sf_wdl'] = mate_evals(md[i], turn)[2]


def mate_evals(m, turn):
    """(STM cp, white cp, STM WDL) of a mate in m for the side to move, on
    the same clip and mate-score conventions as a searched mate."""
    pov = chess.engine.PovScore(chess.engine.Mate(m), turn)
    wdl = (1.0, 0.0, 0.0) if m > 0 else (0.0, 0.0, 1.0)
    return score_cp_stm_pov(pov), score_cp_white_pov(pov), wdl
