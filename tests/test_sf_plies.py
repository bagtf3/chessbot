"""Stockfish's plies in vs_stockfish games: its WDL head, the policy where it
and xc0 pick different moves, and its blunders."""
import copy
import os
import pickle
import queue
import random
from types import SimpleNamespace

import chess
import chess.engine
import numpy as np
import pytest
from pyfastchess import Board

from rescore_harness import GAMES, sf_reply
from xerces.analysis.rescore import SF_CHECK_EXTRA_DEPTH, Rescorer
from xerces.analysis.sf_server import MAX_MOVETIME_RESCORE, SFRescoreThread, SFServer
from xerces.analysis.targets import sf_proof, sf_rival, swap_toward
from xerces.config import Config
from xerces.layout import LineageLayout, read_pkl_zst
from xerces.utils import kl_divergence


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
    assert [c[1].time for c in eng.calls] == [None] and eng.calls[0][1].depth == 12
    _, mv, wdl, mate = reply["res_tup"]
    assert mv in ("e2e4", "d2d4") and mate == 0
    np.testing.assert_allclose(wdl, (0.2, 0.7, 0.1))


def test_fixed_depth_rescore_searches_are_capped():
    b = chess.Board()
    eng = FakeEngine([info(30, "e2e4", (200, 700, 100)), info(-5, "d2d4", (100, 700, 200))])
    t = SimpleNamespace(eng=eng, ctrl_depth=18)
    res = SFRescoreThread.search_check(t, 4, b, "d2d4", "e2e4", 19)
    assert res["ply_idx"] == 4 and [e[0] for e in res["sf_check"]] == [-5, 30]
    np.testing.assert_allclose(res["sf_check"][0][2], (0.1, 0.7, 0.2))
    assert [(c[1].depth, c[1].time) for c in eng.calls] == [(19, MAX_MOVETIME_RESCORE)]
    eng.calls.clear()
    SFRescoreThread.search_ctrl(t, 4, b, "e2e4", None, ["d2d4"])
    assert {(c[1].depth, c[1].time) for c in eng.calls} == {(18, MAX_MOVETIME_RESCORE)}


@pytest.mark.parametrize("w, want", [
    (0.0, [0.1, 0.7, 0.2]), (0.5, [0.4, 0.4, 0.2]), (1.0, [0.7, 0.1, 0.2])])
def test_swap(w, want):
    np.testing.assert_allclose(swap_toward(np.array([0.1, 0.7, 0.2]), 0, 1, w), want)


def test_swap_never_lowers_sf_move():
    pi = np.array([0.6, 0.3, 0.1])
    np.testing.assert_allclose(swap_toward(pi, 0, 1, 1.0), pi)


@pytest.mark.parametrize("root, played, rival, proof", [
    (0, 0, "a", None), (0, -5, "a", "loses"), (4, 0, "a", "mate"), (4, -3, "a", "mate"),
    (4, 6, "a", None), (-4, -3, None, None)])
def test_proofs(root, played, rival, proof):
    tr = {"xc0_move": "a", "xc0_mate_distance": root, "xc0_played_mate_distance": played}
    assert sf_rival(tr, "b") == rival and sf_proof(tr, "b") == proof
    assert sf_rival(tr, "a") is None and sf_proof(tr, "a") is None


def test_checks_run_in_ply_order():
    order = []
    t = SimpleNamespace(
        search_pos=lambda pos, tiers: order.append(pos[0]) or {
            "pv": [], "ply_idx": pos[0], "best_mate": 0, "mate": 0},
        search_check=lambda k, *a: order.append(k) or {"ply_idx": k, "sf_check": []})
    b = chess.Board()
    pos = [(k, b, "e2e4", None, None, None) for k in (1, 3, 5)]
    out = SFRescoreThread.rescore_game(t, pos, ["e2e4"] * 8, {}, [(k, b, "a", "b", 9) for k in (0, 4, 6)])
    assert order == [0, 1, 3, 4, 5, 6]
    assert [r["ply_idx"] for r in out] == [1, 3, 5, 0, 4, 6]


def vs_sf_game(scenario="vs_stockfish"):
    game = copy.deepcopy(next(g for g in read_pkl_zst(GAMES)
                              if g["header"]["scenario"] == "vs_stockfish"))
    game["header"]["scenario"] = scenario
    return game


def rescore(tmp_path, game, gap, reply=True):
    """The finished game when SF scores its own move gap cp above xc0's pick
    on every check, and the checks it was sent. Before that, xc0's plies are
    all scored as clean so only SF's can cut."""
    cfg = Config()
    cfg.selfplay_dir, cfg.run_tag = str(tmp_path), "t"
    layout = LineageLayout.from_config(cfg)
    layout.ensure_dirs()
    rs = Rescorer(cfg, queue.Queue(), queue.Queue())
    kept = {}
    rs.write_game = lambda g, rows, scores: kept.update(game=g, rows=rows, scores=scores)
    gid = game["header"]["game_id"]
    path = layout.raw_game_path(gid)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(game, f)
    rs.start_game(path)
    _, positions, info = rs.game_q.get_nowait()
    checks = info.get("sf_checks", [])
    results = []
    for p in positions:
        r = sf_reply(gid, p)
        r.update(best_uci=p[2], best_cp=0, best_abs=0, played_cp=0, played_abs=0,
                 best_mate=0, played_mate=0, mate=0)
        results.append(r)
    if reply:
        results += [{"ply_idx": c[0], "sf_check": [
            (gap, gap, (0.3, 0.5, 0.2)), (0, 0, (0.25, 0.5, 0.25))]} for c in checks]
    rs.handle_game_results(gid, results)
    rs.close()
    return kept, checks


def visits(tr):
    idx, n = tr["raw_visits"]
    return dict(zip(np.asarray(idx).tolist(), (np.asarray(n) / np.sum(n)).tolist()))


def test_only_disagreements_in_training_are_checked(tmp_path):
    game = vs_sf_game()
    want = [i for i, p in enumerate(game["plies"])
            if p.get("sel_method") == "stockfish" and p["xc0_move"] != p["move_played"]]
    _, checks = rescore(tmp_path, game, 0)
    assert want and [c[0] for c in checks] == want
    assert {c[4] for c in checks} == {game["header"]["sf_depth"] + SF_CHECK_EXTRA_DEPTH}
    for i, _, mv, rival, _ in checks:
        assert (mv, rival) == (game["plies"][i]["move_played"], game["plies"][i]["xc0_move"])


def test_validation_is_never_checked(tmp_path):
    kept, checks = rescore(tmp_path, vs_sf_game("paired_validation"), 0)
    assert checks == [] and not kept["game"]["sf_examples"]


@pytest.mark.parametrize("gap, reply", [(0, True), (-15, True), (900, True), (900, False)])
def test_policy(tmp_path, gap, reply):
    kept, checks = rescore(tmp_path, vs_sf_game(), gap, reply)
    checked = {c[0]: kept["game"]["sf_checks"][c[0]]["idx"] for c in checks}
    for i, _, _, sample in kept["game"]["sf_examples"]:
        tr = kept["game"]["plies"][i]
        want = visits(tr)
        if gap == 900 and reply and i in checked:
            a, b = map(int, checked[i])
            if want[b] > want[a]:
                want[a], want[b] = want[b], want[a]
        assert dict(tr["policy"]) == pytest.approx(want, abs=1e-6)
        assert dict(zip(sample.policy[0].tolist(), sample.policy[1].tolist())) == pytest.approx(want, abs=1e-6)


def test_admission_kl_is_of_the_trained_policy(tmp_path):
    kls = {}
    for gap in (0, 900):
        kept, checks = rescore(tmp_path / str(gap), vs_sf_game(), gap)
        samples = {i: s for i, _, _, s in kept["game"]["sf_examples"]}
        for i, board, *_ in checks:
            tr, s = kept["game"]["plies"][i], samples[i]
            cm = tr["candidate_moves"]
            at = Board(board.fen()).moves_to_indices([c["uci"] for c in cm])
            pi = dict(zip(s.policy[0].tolist(), s.policy[1].tolist()))
            want = kl_divergence([pi[int(j)] for j in at], [c["P_raw"] for c in cm])
            assert s.kl == tr["kl"] == pytest.approx(want, abs=1e-6)
            kls.setdefault(i, []).append(s.kl)
    assert max(b - a for a, b in kls.values()) > 0.5


def test_blunder_cuts_the_result(tmp_path):
    clean, _ = rescore(tmp_path / "a", vs_sf_game(), 0)
    cut, checks = rescore(tmp_path / "b", vs_sf_game(), -900)
    last = max(c[0] for c in checks)
    assert all(cut["game"]["plies"][c[0]]["sf_check"][3] for c in checks)
    assert not any(clean["game"]["plies"][c[0]]["sf_check"][3] for c in checks)
    changed = [i for i, (a, b) in enumerate(zip(clean["game"]["plies"], cut["game"]["plies"]))
               if not np.allclose(a["wdl_target"], b["wdl_target"])]
    assert changed and max(changed) <= last
    # half SF's eval of xc0's pick at the blunder, half SF's own at play time
    i, tr = last, cut["game"]["plies"][last]
    v = tr["sf_value"]
    own = np.array(tr.get("sf_wdl") or (max(v, 0), 1 - abs(v), max(-v, 0)))
    np.testing.assert_allclose(tr["wdl_target"], 0.5 * np.array([0.25, 0.5, 0.25]) + 0.5 * own, atol=1e-5)


def test_sf_plies_stay_out_of_the_stats(tmp_path):
    kept, checks = rescore(tmp_path, vs_sf_game(), -900)
    sf = {c[0] for c in checks}
    assert not sf & {r["move_num"] for r in kept["rows"]} and not sf & set(kept["scores"])


@pytest.mark.parametrize("root, played, share", [(0, -5, 0.0), (3, 0, 0.0)])
def test_proof_beats_sf(tmp_path, root, played, share):
    game = vs_sf_game()
    i = next(i for i, p in enumerate(game["plies"])
             if p.get("sel_method") == "stockfish" and p["xc0_move"] != p["move_played"]
             and p["raw_visits"][1].sum() > 0)
    game["plies"][i].update(xc0_mate_distance=root, xc0_played_mate_distance=played)
    kept, checks = rescore(tmp_path, game, 900)
    sf_j, xc0_j = map(int, kept["game"]["sf_checks"][i]["idx"])
    tr = kept["game"]["plies"][i]
    policy = dict(tr["policy"])
    assert policy[sf_j] == share and sum(policy.values()) == pytest.approx(1.0)
    if root:
        assert policy[xc0_j] == 1.0
    # throwing away a mate for a move that still wins easily is not a blunder,
    # as for xc0 (missed_mate)
    assert tr["sf_check"][3] == (played < 0)
