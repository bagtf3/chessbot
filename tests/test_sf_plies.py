"""Stockfish's plies in vs_stockfish games: its WDL head."""
import random
from types import SimpleNamespace

import chess
import chess.engine
import numpy as np
import pytest

from xerces.analysis.sf_server import SFServer


def info(cp, uci, wdl):
    return {"score": chess.engine.PovScore(chess.engine.Cp(cp), chess.WHITE),
            "pv": [chess.Move.from_uci(uci)], "depth": 12,
            "wdl": chess.engine.PovWdl(chess.engine.Wdl(*wdl), chess.WHITE)}


class FakeEngine:
    """analyse() from fixed infos; a list when multipv is asked for."""
    def __init__(self, infos):
        self.infos, self.calls = infos, []

    def analyse(self, board, limit, multipv=None, root_moves=None, **kw):
        self.calls.append((board.fen(), limit, multipv, root_moves))
        if multipv is None:
            return self.infos[0]
        return self.infos[:multipv]


@pytest.mark.parametrize("explore", [True, False])
def test_play_wdl_is_a_probability(explore):
    random.seed(0)
    eng = FakeEngine([info(30, "e2e4", (200, 700, 100)), info(25, "d2d4", (200, 700, 100))])
    server = SimpleNamespace(cfg=SimpleNamespace(sf_validation_depth=12))
    server.explore_move = lambda *a: SFServer.explore_move(server, *a)
    reply = SFServer.run_move(server, eng, {
        "rid": 1, "fen": chess.STARTING_FEN, "depth": 12, "explore": explore})
    _, mv, wdl, mate = reply["res_tup"]
    assert mv in ("e2e4", "d2d4") and mate == 0
    np.testing.assert_allclose(wdl, (0.2, 0.7, 0.1))
