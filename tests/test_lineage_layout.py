"""Tests for LineageLayout, epoch -> runN routing (including non-monotonic
rescore order), targeted get_unprocessed, model rotation, .pkl.zst GameViewer
loading, single validation_history.jsonl, and pretrain progress migration.
CPU-only, no GPU."""
import json
import os
import pickle
import queue
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import chessbot.rescore as rescore_mod
from chessbot.config import Config
from chessbot.eval_metrics import PRETRAIN_CONTINUED_CSV, migrate_pretrain_progress
from chessbot.layout import LineageLayout, read_pkl_zst, run_for_epoch, write_pkl_zst
from chessbot.rescore import Rescorer
from chessbot.review import GameViewer, load_game_index
from chessbot.utils import next_model_epoch
from chessbot.validation import (
    append_validation_summary,
    find_last_history_entry_for_run,
)


def _make_cfg(tmp_path):
    cfg = Config()
    cfg.selfplay_dir = str(tmp_path)
    cfg.run_tag = "test_lineage"
    cfg.init_paths()
    return cfg


def test_run_for_epoch_boundaries():
    for e in range(0, 11):
        assert run_for_epoch(e) == 0, e
    for e in range(11, 21):
        assert run_for_epoch(e) == 1, e
    for e in range(21, 31):
        assert run_for_epoch(e) == 2, e
    assert run_for_epoch(61) == 6


def test_model_rotation_order(tmp_path):
    layout = LineageLayout(str(tmp_path / "lin"))
    layout.ensure_dirs()

    def write_bytes(path, tag):
        with open(path, "wb") as f:
            f.write(tag.encode())

    def read_tag(path):
        with open(path, "rb") as f:
            return f.read().decode()

    # Seed all 5 with pretrain
    for p in (layout.pretrain_model, layout.player_model, layout.backup_model,
              layout.end_of_last_run_model, layout.run_minus5_model):
        write_bytes(p, "pretrain")

    # Epoch 1: player -> backup, new -> player; end_of_last_run & run_minus5 unchanged
    tmp = layout.player_model + ".tmp"
    write_bytes(tmp, "e1")
    layout.rotate_models(1, tmp)
    assert read_tag(layout.player_model) == "e1"
    assert read_tag(layout.backup_model) == "pretrain"
    assert read_tag(layout.end_of_last_run_model) == "pretrain"
    assert read_tag(layout.run_minus5_model) == "pretrain"

    # Epoch 10: player ("e1") -> end_of_last_run & backup, new -> player
    write_bytes(tmp, "e10")
    layout.rotate_models(10, tmp)
    assert read_tag(layout.player_model) == "e10"
    assert read_tag(layout.backup_model) == "e1"
    assert read_tag(layout.end_of_last_run_model) == "e1"
    assert read_tag(layout.run_minus5_model) == "pretrain"

    # Epoch 50: old backup ("e1") -> run_minus5, old player ("e10") -> end_of_last_run & backup
    tmp_opt = layout.player_opt + ".tmp"
    write_bytes(tmp, "e50")
    write_bytes(tmp_opt, "opt50")
    layout.rotate_models(50, tmp, tmp_opt)
    assert read_tag(layout.player_model) == "e50"
    assert read_tag(layout.player_opt) == "opt50"
    assert read_tag(layout.backup_model) == "e10"
    assert read_tag(layout.end_of_last_run_model) == "e10"
    assert read_tag(layout.run_minus5_model) == "e1"
    assert read_tag(layout.pretrain_model) == "pretrain"


def _dummy_game_state(cfg, gid, epoch, reviewable=True):
    raw_pkl = cfg.layout.raw_game_path(gid)
    with open(raw_pkl, "wb") as f:
        pickle.dump({"stub": True}, f)
    header = {
        "game_id": gid,
        "epoch": epoch,
        "scenario": "selfplay",
        "start_fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "init_fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "result": 0.0,
        "vs_stockfish": False,
        "stockfish_color": None,
        "moves_played": ["e2e4"],
    }
    ply = {
        "stm": True,
        "move_played": "e2e4",
        "z_wdl": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "wdl_target": np.array([0.3, 0.4, 0.3], dtype=np.float32),
        "policy": [(0, 1.0)],
        "kl": 0.05,
        "kl_value": 0.02,
        "abs_ply": 0,
        "sel_method": "argmax",
        "xc0_move": "e2e4",
        "stop_reason": "full",
        "best_wdl": (0.3, 0.4, 0.3),
        "root_wdl_nn": (0.3, 0.4, 0.3),
        "root_mch_nn": 0.15,
        "sims": 100,
        "time": 0.2,
        "candidate_moves": [
            {"uci": "e2e4", "visits": 80, "visit_share": 0.8, "Q": 0.1,
             "P": 0.5, "P_raw": 0.5, "U": 0.1, "Qema": 0.1, "Qdelta_sign": 0.0,
             "mch": 0.25, "Q_draw": 0.4, "is_terminal": False},
        ],
        "pv": [{"uci": "e2e4", "visits": 80, "P": 0.5, "Q": 0.1, "mch": 0.25}],
    }
    return {"header": header, "plies": [ply], "pkl_path": raw_pkl}


def test_rescore_non_monotonic_epochs_and_game_viewer_zst(tmp_path):
    cfg = _make_cfg(tmp_path)
    rs = Rescorer(cfg, queue.Queue(), queue.Queue())
    rs.decide_reviewable = lambda _scen: True

    epochs = [7, 11, 61, 20, 9, 10, 11, 8]
    for i, ep in enumerate(epochs):
        gid = f"g{i}_e{ep}"
        gs = _dummy_game_state(cfg, gid, ep)
        rs.write_lean_record(gs, {})
        expected_run = run_for_epoch(ep)
        zst_path = cfg.layout.game_log_path(gid, ep)
        assert os.path.exists(zst_path)
        assert not os.path.exists(cfg.layout.raw_game_path(gid))
        rec = read_pkl_zst(zst_path)
        assert rec["header"]["run"] == expected_run
        assert rec["plies"][0]["root_mch_nn"] == pytest.approx(0.15)

    # Verify per-run index counts: run0 (7,9,10,8)=4, run1 (11,20,11)=3, run6 (61)=1
    assert len(load_game_index(cfg.run_dir, run_num=0)) == 4
    assert len(load_game_index(cfg.run_dir, run_num=1)) == 3
    assert len(load_game_index(cfg.run_dir, run_num=6)) == 1
    merged = load_game_index(cfg.run_dir)
    assert len(merged) == 8
    assert [r["run"] for r in merged] == [0, 0, 0, 0, 1, 1, 1, 6]

    # GameViewer opens .pkl.zst transparently with full reviewable fields
    gv = GameViewer(cfg.layout.game_log_path("g2_e61", 61))
    assert gv.log["game_id"] == "g2_e61"
    assert gv.log["tree_search_data"]["0"]["candidate_moves"][0]["mch"] == pytest.approx(0.25)


def test_get_unprocessed_only_reads_needed_runs(tmp_path):
    cfg = _make_cfg(tmp_path)
    rs = Rescorer(cfg, queue.Queue(), queue.Queue())
    rs.decide_reviewable = lambda _scen: False

    # Already-completed games in run0 and run6
    rs.write_lean_record(_dummy_game_state(cfg, "done_r0", 8), {})
    rs.write_lean_record(_dummy_game_state(cfg, "done_r6", 61), {})

    # Two surviving raw pkls: done_r0 (already in run0 index!) and todo_r1 (epoch 12 -> run1)
    for gid in ("done_r0", "todo_r1"):
        with open(cfg.layout.raw_game_path(gid), "wb") as f:
            pickle.dump({"stub": True}, f)
    # Plant a partial .pkl.zst for todo_r1 to verify crash cleanup
    partial_zst = cfg.layout.game_log_path("todo_r1", 12)
    write_pkl_zst({"partial": True}, partial_zst)

    with open(cfg.layout.game_index_staging_file, "w", encoding="utf-8") as f:
        for row in (
            {"game_id": "done_r0", "epoch": 8},
            {"game_id": "done_r6", "epoch": 61},
            {"game_id": "todo_r1", "epoch": 12},
        ):
            f.write(json.dumps(row) + "\n")

    opened = []
    real_load = rescore_mod.load_game_index

    def spy_load(path, *a, **kw):
        opened.append(os.path.basename(path))
        return real_load(path, *a, **kw)

    with patch.object(rescore_mod, "load_game_index", side_effect=spy_load):
        unp = rs.get_unprocessed()

    assert [r["game_id"] for r in unp] == ["todo_r1"]
    assert not os.path.exists(partial_zst)
    # run6 had no surviving raw pkl, so its index was never touched
    assert "game_index_run6.json" not in opened
    assert "game_index_run0.json" in opened


def test_validation_history_and_pretrain_migration(tmp_path):
    cfg = _make_cfg(tmp_path)
    append_validation_summary(cfg.run_dir, {"model_epoch": 0, "depth": 10, "score": 0.55})
    assert os.path.exists(cfg.layout.validation_history_jsonl)
    last = find_last_history_entry_for_run(cfg.run_dir)
    assert last["model_epoch"] == 0 and last["depth"] == 10

    # Pretrain eval_progress.csv uses 'samples' column; migration resets selfplay to epoch 0
    pd.DataFrame([
        {"samples": 102400, "val_loss": 3.5},
        {"samples": 204800, "val_loss": 3.1},
    ]).to_csv(cfg.layout.eval_progress_csv, index=False)

    migrate_pretrain_progress(cfg.run_dir)
    assert os.path.exists(os.path.join(cfg.layout.csv_dir, PRETRAIN_CONTINUED_CSV))
    assert next_model_epoch(cfg.layout.eval_progress_csv) == 0
