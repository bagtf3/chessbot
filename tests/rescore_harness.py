"""Drives Rescorer over saved raw games with repeatable stand-in Stockfish and
lc0 replies, and fingerprints everything it produces.

Rewrite the saved fingerprints, only when a change in output is intended:
    python tests/rescore_harness.py --write
"""
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import pickle
import queue
import random
import sys
import tempfile
import time
from unittest.mock import patch

import chess
import chess.engine
import numpy as np
import pandas as pd

from xerces.analysis.game_records import combine_analysis_staging
from xerces.analysis.rescore import Rescorer
from xerces.config import Config
from xerces.experimentation.runner import sf_eval_from_score
from xerces.layout import LineageLayout, read_pkl_zst
from xerces.utils import (
    cp_to_value_tanh, scalar_to_wdl, score_cp_stm_pov, score_cp_white_pov)

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
GAMES = os.path.join(DATA, "rescore_games.pkl.zst")
GOLDEN = os.path.join(DATA, "rescore_golden.json")
NOW = 1_800_000_000.0


def feed(h, x):
    """Hash x by type and exact value."""
    if isinstance(x, np.ndarray):
        h.update(f"a{x.dtype}{x.shape}".encode() + np.ascontiguousarray(x).tobytes())
    elif isinstance(x, dict):
        h.update(f"d{len(x)}".encode())
        for k, v in x.items():
            feed(h, k)
            feed(h, v)
    elif isinstance(x, (list, tuple)):
        h.update(f"{type(x).__name__}{len(x)}".encode())
        for v in x:
            feed(h, v)
    elif dataclasses.is_dataclass(x):
        feed(h, dataclasses.asdict(x))
    elif isinstance(x, (np.generic, float, int, str, bytes, type(None))):
        h.update(f"{type(x).__name__}{x!r};".encode())
    else:
        raise TypeError(f"no fingerprint for {type(x)}")


def digest(x):
    h = hashlib.sha256()
    feed(h, x)
    return h.hexdigest()[:16]


def sf_reply(gid, pos):
    """A stand-in for SFWorker.search / search_ctrl on one queued position."""
    i, board, uci, _, side, ctrl = (*pos, None, None, None)[:6]
    rng = random.Random(f"{gid}:{i}")
    legal = sorted(m.uci() for m in board.legal_moves)
    best = uci if rng.random() < 0.55 else rng.choice(legal)
    cp = int(rng.gauss(0, 500))
    if rng.random() < 0.08:
        best_score = chess.engine.Mate(rng.choice([-6, -3, -1, 1, 2, 5]))
    else:
        best_score = chess.engine.Cp(cp)
    # mostly small losses, some blunders, now and then a move SF likes better
    drop = rng.choice([-15, 0, 5, 20, 60, 150, 400, 900])
    played_score = best_score if best == uci else chess.engine.Cp(cp - drop)

    def pov(score):
        return chess.engine.PovScore(score, board.turn)

    def wdl(score):
        return tuple(float(v) for v in scalar_to_wdl(cp_to_value_tanh(score_cp_stm_pov(pov(score)))))

    def mate(score):
        return score.mate() or 0

    depth = rng.randint(12, 24)
    r = {
        "pair_cp": None, "rb_pair_cp": None, "ply_idx": i, "white": board.turn,
        "best_uci": best, "pv_ucis": [best], "pv": [best],
        "best_cp": score_cp_stm_pov(pov(best_score)),
        "best_abs": score_cp_white_pov(pov(best_score)),
        "played_cp": score_cp_stm_pov(pov(played_score)),
        "played_abs": score_cp_white_pov(pov(played_score)),
        "best_wdl": wdl(best_score), "played_wdl": wdl(played_score),
        "best_mate": mate(best_score), "played_mate": mate(played_score),
        "mate": mate(best_score), "elapsed": 0.05, "best_depth": depth,
        "depth": depth - 1, "depths": [depth - 1], "rerun": best != uci,
    }
    for key, m in zip(("pair_cp", "rb_pair_cp"), side or ()):
        if m and m != uci:
            r[key] = (r["played_cp"], r["played_cp"] - rng.randint(-40, 120))
    if ctrl:
        r["ctrl_baseline"] = (best, sf_eval_from_score(pov(best_score), depth))
        r["ctrl_evals"] = {
            m: sf_eval_from_score(pov(chess.engine.Cp(cp - 10 * k)), depth)
            for k, m in enumerate(dict.fromkeys([uci, *ctrl]))}
    elif rng.random() < 0.06:
        r.update(best_uci=uci, played_cp=r["best_cp"], played_abs=r["best_abs"],
                 played_wdl=r["best_wdl"], best_mate=None, played_mate=None, mate=None,
                 depths=[], rerun=False, skipped="pv")
    return r


def sf_check_reply(gid, check):
    """A stand-in for SFRescoreThread.search_check."""
    i, board = check[:2]
    rng = random.Random(f"{gid}:{i}:check")
    cp = int(rng.gauss(0, 150))
    evals = []
    for c in (cp, cp + rng.choice([-300, -40, 0, 40, 300])):
        pov = chess.engine.PovScore(chess.engine.Cp(c), board.turn)
        stm = score_cp_stm_pov(pov)
        evals.append((stm, score_cp_white_pov(pov),
                      tuple(float(v) for v in scalar_to_wdl(cp_to_value_tanh(stm)))))
    return {"ply_idx": i, "sf_check": evals}


def lc0_reply(spec, plies, n):
    """A probe's result, played out with the source game's own searches."""
    i = spec.meta["ply_i"]
    played = [p for p in plies[i:i + 2] if p.get("candidate_moves")]
    return dict(spec.meta, game_id=f"probe{n}", moves_played=[p["move_played"] for p in played],
                tree_search_data={k: {"candidate_moves": p["candidate_moves"],
                                      "best_wdl": p.get("best_wdl")} for k, p in enumerate(played)})


def run(root):
    """Rescore every saved game under root; returns {part: fingerprints}."""
    random.seed(7)
    np.random.seed(7)
    cfg = Config()
    cfg.selfplay_dir, cfg.run_tag = str(root), "golden"
    cfg.ctrl_enable, cfg.ctrl_data_keep, cfg.rescore_analyze_batch = True, 0.2, 3
    layout = LineageLayout.from_config(cfg)
    layout.ensure_dirs()
    sf_q = queue.Queue()
    rs = Rescorer(cfg, sf_q, queue.Queue())
    games = read_pkl_zst(GAMES)
    out = {"specs": [], "sent": []}
    probes = 0

    def drain():
        while not sf_q.empty():
            gid, positions, info = sf_q.get()
            checks = info.get("sf_checks", [])
            if checks:
                info = {**info, "sf_checks": [(c[0], c[1].fen(), *c[2:]) for c in checks]}
            out["sent"].append(digest([gid, info, [
                (p[0], p[1].fen(), *p[2:]) for p in positions]]))
            rs.handle_game_results(gid, [sf_reply(gid, p) for p in positions]
                                   + [sf_check_reply(gid, c) for c in checks])

    for n, game in enumerate(games):
        # one game with no teacher, so its blunders take the training path
        rs.lc0.cfg = None if n == 1 else cfg
        gid = game["header"]["game_id"]
        path = layout.raw_game_path(gid)
        with open(path, "wb") as f:
            pickle.dump(game, f)
        rs.start_game(path)
        drain()
        assert not os.path.exists(path)
        for spec in rs.lc0.take_specs():
            out["specs"].append(digest([spec.fen, spec.moves, spec.meta]))
            rs.ingest_lc0_replay(lc0_reply(spec, game["plies"], probes))
            probes += 1
            drain()
    assert not rs.pending and not rs.lc0.audits

    out["live_buffer"] = [digest(r) for r in rs.live_buffer.records]
    out["live_keys"] = digest([None if k is None else int(k) for k in rs.live_buffer.keys])
    counts = rs.opening_counts
    out["opening_counts"] = digest([counts.counts, counts.n_bumps, counts.n_decays])
    sums = {**vars(rs.admission), **vars(rs.stats), "lc0_audit_ema": rs.lc0.audit_ema,
            "lc0_audit_n": rs.lc0.audit_n, "lc0_confirm_n": rs.lc0.confirm_n,
            "lc0_confirm_ok": rs.lc0.confirm_ok}
    for name in ("sample_counts", "sample_counts_window", "acc_ema", "lc0_audit_ema",
                 "total_blunder"):
        out[name] = {k: repr(v) for k, v in sums[name].items()}
    out["counters"] = {k: repr(sums[k]) for k in (
        "kl_q50", "kl_q80", "kl_value_q50", "kl_value_q80", "lc0_audit_n", "lc0_confirm_n",
        "lc0_confirm_ok", "games_processed", "total_plies", "n_sf_submitted", "sf_compute_count",
        "sf_call_count", "sf_rerun_count", "sf_depth_sum", "sf_depth_count", "pv_skips",
        "sf_positions", "ctrl_games")}
    out["trends"] = {k: repr((t.n, t.vals)) for k, t in rs.stats.trends.items()}

    lean = {}
    for game in games:
        h = game["header"]
        rec = read_pkl_zst(layout.game_log_path(h["game_id"], h.get("model_epoch", 0)))
        lean[h["game_id"]] = [digest(rec["header"]), *(digest(p) for p in rec["plies"])]
    out["lean_records"] = lean

    rows = []
    for name in sorted(os.listdir(layout.game_indices_dir)):
        with open(os.path.join(layout.game_indices_dir, name), encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                row["pkl_file"] = os.path.basename(row["pkl_file"])
                rows.append(digest(row))
    out["index_rows"] = rows

    recs = []
    for name in sorted(os.listdir(layout.ctrl_buffer_dir)):
        if name.endswith(".pkl"):
            with open(os.path.join(layout.ctrl_buffer_dir, name), "rb") as f:
                while f.peek(1):
                    recs.append(digest(pickle.load(f)))
    out["ctrl_records"] = recs

    rs.stats.start_time = NOW - 3600
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        rs.stats.print_ctrl_stats()
        rs.print_report()
    out["reports"] = text.getvalue().splitlines()

    rs.push_analyzed()
    if rs.combine_thread is not None:
        rs.combine_thread.join()
    combine_analysis_staging(layout.root)
    df = pd.concat([pd.read_parquet(os.path.join(layout.analysis_dir, f))
                    for f in sorted(os.listdir(layout.analysis_dir)) if f.endswith(".parquet")])
    df = df.sort_values(["game_id", "move_num"], kind="stable")
    out["analysis"] = {c: digest([str(df[c].dtype), df[c].astype(object).where(df[c].notna(), None).tolist()
                                 if str(df[c].dtype) == "Int8" else df[c].tolist()])
                       for c in df.columns}
    rs.close()
    return out


def fingerprints():
    with tempfile.TemporaryDirectory() as root, patch.object(time, "time", lambda: NOW):
        with contextlib.redirect_stdout(io.StringIO()):
            return json.loads(json.dumps(run(root)))


if __name__ == "__main__":
    got = fingerprints()
    if "--write" in sys.argv:
        with open(GOLDEN, "w", encoding="utf-8", newline="\n") as f:
            json.dump(got, f, indent=1)
    for part, v in got.items():
        print(part, len(v) if isinstance(v, (list, dict)) else v)
    print("\n".join(got["reports"]))
