"""Per-ply log fields from ChessGame.collect_tree_search_data: visit counts
are never negative and best_wdl is always a distribution, including a forced
move on a fresh root. Fake NN, no GPU."""
import numpy as np
import pytest
import pyfastchess
from pyfastchess import MCTSForest, raw_cache_bulk_insert_np

from chessbot.config import Config
from chessbot.game_utils import GameSpec
from chessbot.mcts_utils import ChessGame

MID = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 5"
# white's only legal move is Kxb2
ONE_LEGAL = "k7/8/8/8/8/8/1q6/K7 w - - 0 1"
META = {"vs_stockfish": False, "stockfish_is_white": False, "scenario": "test"}


def fake_nn(forest):
    keys, _ = forest.get_all_history_tokens()
    if not len(keys):
        return
    wdl = np.zeros((len(keys), 3), dtype=np.float32)
    pol = np.zeros((len(keys), 1858), dtype=np.float32)
    for i, k in enumerate(keys):
        r = np.random.default_rng(int(k))
        wdl[i] = r.dirichlet([2, 2, 2])
        pol[i] = r.standard_normal(1858) * 1.5
    raw_cache_bulk_insert_np(keys, wdl, pol)


@pytest.fixture
def cfg():
    pyfastchess.raw_cache_clear()
    pyfastchess.priors_cache_clear()
    c = Config()
    c.update({"dirichlet_eps": 0.0, "sims_floor": 600, "sims_ceiling": 1200,
              "sharp_boost": 0.5, "sharp_lo": 0, "sharp_hi": 100000,
              "qmm_force": True, "qmm_min_visits": 1})
    return c


def play(fen, cfg, n_moves, mbs=64, loops=100000):
    """Drive one game the way the looper does; returns its logged plies."""
    game = ChessGame(GameSpec(fen=fen, moves=[], meta=META, cfg=cfg))
    forest = MCTSForest()
    forest.add_tree(game.tree)
    for _ in range(loops):
        if len(game.tree_data) >= n_moves:
            break
        forest.resolve_all_inflight()
        if game.tree.stop_simulating():
            if game.make_move_from_tree():
                break
            continue
        res = game.tree.collect_many_leaves(mbs)
        game.tree.sims_completed_this_move += (
            res.count_new + res.count_cached + res.count_terminal)
        fake_nn(forest)
    return list(game.tree_data.values())


def check_ply(d):
    counts = np.asarray(d["raw_visits"][1])
    assert (counts >= 0).all(), d["abs_ply"]
    wdl = np.asarray(d["best_wdl"], dtype=float)
    assert (wdl >= 0).all() and wdl.sum() == pytest.approx(1.0, abs=2e-3), d["abs_ply"]


def test_forced_move_on_fresh_root(cfg):
    plies = play(ONE_LEGAL, cfg, 1)
    assert plies and plies[0]["stop_reason"] == "Only 1 legal move"
    check_ply(plies[0])


def test_boosted_and_forced_plies(cfg):
    plies = play(MID, cfg, 6)
    assert len(plies) == 6
    for d in plies:
        check_ply(d)
