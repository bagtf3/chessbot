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
from chessbot.eval_metrics import last_total_samples, report_validation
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
    layout = LineageLayout.from_config(cfg)
    layout.ensure_dirs()
    return cfg, layout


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

    # Seed trainer + backups + live SWA player with pretrain
    for p in (layout.pretrain_model, layout.trainer_model, layout.player_model,
              layout.backup_model, layout.end_of_last_run_model, layout.run_minus5_model):
        write_bytes(p, "pretrain")

    # Epoch 1: trainer -> backup, new trainer -> trainer, new swa -> player
    tmp_tr = layout.trainer_model + ".tmp"
    tmp_pl = layout.player_model + ".tmp"
    write_bytes(tmp_tr, "tr1")
    write_bytes(tmp_pl, "pl1")
    layout.rotate_models(1, tmp_tr, tmp_player_path=tmp_pl)
    assert read_tag(layout.trainer_model) == "tr1"
    assert read_tag(layout.player_model) == "pl1"
    assert read_tag(layout.backup_model) == "pretrain"
    assert read_tag(layout.end_of_last_run_model) == "pretrain"
    assert read_tag(layout.run_minus5_model) == "pretrain"

    # Epoch 10: trainer ("tr1") -> end_of_last_run & backup, new -> trainer & player
    write_bytes(tmp_tr, "tr10")
    write_bytes(tmp_pl, "pl10")
    layout.rotate_models(10, tmp_tr, tmp_player_path=tmp_pl)
    assert read_tag(layout.trainer_model) == "tr10"
    assert read_tag(layout.player_model) == "pl10"
    assert read_tag(layout.backup_model) == "tr1"
    assert read_tag(layout.end_of_last_run_model) == "tr1"
    assert read_tag(layout.run_minus5_model) == "pretrain"

    # Epoch 50: old backup ("tr1") -> run_minus5, old trainer ("tr10") -> end_of_last_run & backup
    tmp_opt = layout.player_opt + ".tmp"
    tmp_mopt = layout.muon_opt + ".tmp"
    write_bytes(tmp_tr, "tr50")
    write_bytes(tmp_pl, "pl50")
    write_bytes(tmp_opt, "opt50")
    write_bytes(tmp_mopt, "mopt50")
    layout.rotate_models(
        50, tmp_tr, tmp_player_path=tmp_pl, tmp_opt_path=tmp_opt, tmp_muon_opt_path=tmp_mopt
    )
    assert read_tag(layout.trainer_model) == "tr50"
    assert read_tag(layout.player_model) == "pl50"
    assert read_tag(layout.player_opt) == "opt50"
    assert read_tag(layout.muon_opt) == "mopt50"
    assert read_tag(layout.backup_model) == "tr10"
    assert read_tag(layout.end_of_last_run_model) == "tr10"
    assert read_tag(layout.run_minus5_model) == "tr1"
    assert read_tag(layout.pretrain_model) == "pretrain"


def _dummy_game_state(layout, gid, epoch, reviewable=True):
    raw_pkl = layout.raw_game_path(gid)
    with open(raw_pkl, "wb") as f:
        pickle.dump({"stub": True}, f)
    header = {
        "game_id": gid,
        "model_epoch": epoch,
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
        "root_mch": 0.22,
        "scout": {"calls": 3, "wins": 1, "losses": 0, "nodes": 420, "ms": 0.11},
        "sims": 100,
        "time": 0.2,
        "candidate_moves": [
            {"uci": "e2e4", "visits": 80, "visit_share": 0.8, "Q": 0.1,
             "P": 0.5, "P_raw": 0.5, "U": 0.1, "Qema": 0.1, "Qdelta_sign": 0.0,
             "mch": 0.25, "nn_mch": 0.18, "Q_draw": 0.4, "is_terminal": False},
        ],
        "pv": [{"uci": "e2e4", "visits": 80, "P": 0.5, "Q": 0.1, "mch": 0.25}],
    }
    return {"header": header, "plies": [ply], "pkl_path": raw_pkl}


def test_config_is_pure_pod(tmp_path):
    """Creating/copying Config touches zero files or directories."""
    cfg = Config()
    cfg.selfplay_dir = str(tmp_path)
    cfg.run_tag = "untouched_dir"
    assert not os.path.exists(tmp_path / "untouched_dir")
    assert cfg["run_tag"] == "untouched_dir"
    assert "c_puct" in cfg and cfg.get("missing_key", 42) == 42
    assert not hasattr(cfg, "init_paths")


def test_rescore_non_monotonic_epochs_and_game_viewer_zst(tmp_path):
    cfg, layout = _make_cfg(tmp_path)
    rs = Rescorer(cfg, queue.Queue(), queue.Queue())
    rs.decide_reviewable = lambda _scen: True

    epochs = [7, 11, 61, 20, 9, 10, 11, 8]
    for i, ep in enumerate(epochs):
        gid = f"g{i}_e{ep}"
        gs = _dummy_game_state(layout, gid, ep)
        rs.write_lean_record(gs, {})
        expected_run = run_for_epoch(ep)
        zst_path = layout.game_log_path(gid, ep)
        assert os.path.exists(zst_path)
        assert not os.path.exists(layout.raw_game_path(gid))
        rec = read_pkl_zst(zst_path)
        assert rec["header"]["run"] == expected_run
        assert rec["plies"][0]["root_mch_nn"] == pytest.approx(0.15)
        assert rec["plies"][0]["root_mch"] == pytest.approx(0.22)
        assert rec["plies"][0]["scout"]["calls"] == 3

    # Verify per-run index counts: run0 (7,9,10,8)=4, run1 (11,20,11)=3, run6 (61)=1
    assert len(load_game_index(layout.root, run_num=0)) == 4
    assert len(load_game_index(layout.root, run_num=1)) == 3
    assert len(load_game_index(layout.root, run_num=6)) == 1
    merged = load_game_index(layout.root)
    assert len(merged) == 8
    assert [r["run"] for r in merged] == [0, 0, 0, 0, 1, 1, 1, 6]

    # GameViewer opens .pkl.zst transparently with full reviewable fields
    gv = GameViewer(layout.game_log_path("g2_e61", 61))
    assert gv.log["game_id"] == "g2_e61"
    assert gv.log["tree_search_data"]["0"]["candidate_moves"][0]["mch"] == pytest.approx(0.25)
    assert gv.log["tree_search_data"]["0"]["candidate_moves"][0]["nn_mch"] == pytest.approx(0.18)


def test_get_unprocessed_only_reads_needed_runs(tmp_path):
    cfg, layout = _make_cfg(tmp_path)
    rs = Rescorer(cfg, queue.Queue(), queue.Queue())
    rs.decide_reviewable = lambda _scen: False

    # Already-completed games in run0 and run6
    rs.write_lean_record(_dummy_game_state(layout, "done_r0", 8), {})
    rs.write_lean_record(_dummy_game_state(layout, "done_r6", 61), {})

    # Two surviving raw pkls: done_r0 (already in run0 index!) and todo_r1 (epoch 12 -> run1)
    for gid in ("done_r0", "todo_r1"):
        with open(layout.raw_game_path(gid), "wb") as f:
            pickle.dump({"stub": True}, f)
    # Plant a partial .pkl.zst for todo_r1 to verify crash cleanup
    partial_zst = layout.game_log_path("todo_r1", 12)
    write_pkl_zst({"partial": True}, partial_zst)

    with open(layout.game_index_staging_file, "w", encoding="utf-8") as f:
        for row in (
            {"game_id": "done_r0", "model_epoch": 8},
            {"game_id": "done_r6", "model_epoch": 61},
            {"game_id": "todo_r1", "model_epoch": 12},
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


def test_validation_history_and_five_eval_csvs(tmp_path):
    cfg, layout = _make_cfg(tmp_path)
    append_validation_summary(layout.root, {"model_epoch": 0, "depth": 10, "score": 0.55})
    assert os.path.exists(layout.validation_history_jsonl)
    last = find_last_history_entry_for_run(layout.root)
    assert last["model_epoch"] == 0 and last["depth"] == 10

    # Pretrain writes straight to eval_historic.csv with blank model_epoch and n_val=10240
    pd.DataFrame([
        {"samples": 102400, "model_epoch": "", "n_val": 10240, "val_loss": 3.5},
        {"samples": 204800, "model_epoch": "", "n_val": 10240, "val_loss": 3.1},
    ]).to_csv(layout.eval_historic_csv, index=False)

    assert next_model_epoch(layout.eval_overall_csv) == 0
    assert last_total_samples(layout.csv_dir) == 204800

    def _slice(n, src):
        if n == 0:
            return {
                "wdl_pred": np.zeros((0, 3), dtype=np.float32),
                "wdl_true": np.zeros((0, 3), dtype=np.float64),
                "source": [],
                "policy": {},
                "top_prob_target": np.zeros(0, dtype=np.float64),
                "md_true": np.zeros(0, dtype=np.int8),
                "mch_pred": np.zeros(0, dtype=np.float32),
            }
        return {
            "wdl_pred": np.tile(np.array([[0.5, 0.3, 0.2]], dtype=np.float32), (n, 1)),
            "wdl_true": np.tile(np.array([[0.6, 0.2, 0.2]], dtype=np.float64), (n, 1)),
            "source": [src] * n,
            "policy": {
                "policy_ce": np.full(n, 1.5),
                "uniform_ce": np.full(n, 3.0),
                "ce_gain": np.full(n, 1.5),
                "policy_target_ent": np.full(n, 0.5),
                "policy_kl": np.full(n, 1.0),
                "ce_gain_frac": np.full(n, 0.5),
                "top1_exact": np.ones(n),
                "top1_mass": np.full(n, 0.7),
                "top3_mass": np.full(n, 0.9),
                "top3_mass_target": np.full(n, 0.95),
                "mass_on_legal": np.ones(n),
                "avg_top_prob": np.full(n, 0.7),
            },
            "top_prob_target": np.full(n, 0.8),
            "md_true": np.array([3 if i == 0 else 0 for i in range(n)], dtype=np.int8),
            "mch_pred": np.array([0.8 if i == 0 else 0.05 for i in range(n)], dtype=np.float32),
        }

    # Epoch 0: xc0 + historic present, lc0 + sf empty -> only xc0, historic, overall written
    slices0 = {
        "xc0": _slice(4, "xc0"),
        "historic": _slice(2, "seed"),
        "lc0": _slice(0, "lc0"),
        "sf": _slice(0, "sf"),
    }
    checkin0 = {
        "checkin_loss": 2.45, "checkin_policy": 1.55, "checkin_value": 0.65,
        "checkin_mch": 0.50, "checkin_unw_loss": 2.44,
        "checkin_unw_policy": 1.54, "checkin_unw_value": 0.65, "checkin_unw_mch": 0.50,
    }
    report_validation(
        0, layout.csv_dir, slices0,
        train_stats={"train_loss": 2.40, "gn_mean": 1.25},
        samples=last_total_samples(layout.csv_dir) + 50_000,
        checkin_stats=checkin0,
    )
    assert next_model_epoch(layout.eval_overall_csv) == 1
    assert last_total_samples(layout.csv_dir) == 254800
    assert os.path.exists(layout.eval_xc0_csv)
    assert not os.path.exists(layout.eval_lc0_csv)
    assert not os.path.exists(layout.eval_sf_csv)

    ov = pd.read_csv(layout.eval_overall_csv)
    assert len(ov) == 1
    assert int(ov.loc[0, "samples"]) == 254800
    assert int(ov.loc[0, "model_epoch"]) == 0
    assert int(ov.loc[0, "n_val"]) == 6
    assert ov.loc[0, "checkin_loss"] == pytest.approx(2.45)
    assert ov.loc[0, "grad_norm_mean"] == pytest.approx(1.25)
    assert "mch_ce" in ov.columns and np.isfinite(ov.loc[0, "mch_ce"])

    hist = pd.read_csv(layout.eval_historic_csv)
    assert len(hist) == 3
    assert int(hist.loc[2, "samples"]) == 254800
    assert int(hist.loc[2, "model_epoch"]) == 0
    assert int(hist.loc[2, "n_val"]) == 2

    # Epoch 1: historic empty -> eval_historic.csv must NOT get a new row
    slices1 = {
        "xc0": _slice(3, "xc0"),
        "historic": _slice(0, "seed"),
        "lc0": _slice(2, "lc0_eval"),
        "sf": _slice(0, "sf"),
    }
    report_validation(
        1, layout.csv_dir, slices1,
        train_stats={"train_loss": 2.38, "gn_mean": 1.10},
        samples=last_total_samples(layout.csv_dir) + 50_000,
        checkin_stats=checkin0,
    )
    assert next_model_epoch(layout.eval_overall_csv) == 2
    assert len(pd.read_csv(layout.eval_historic_csv)) == 3
    assert len(pd.read_csv(layout.eval_lc0_csv)) == 1
    assert len(pd.read_csv(layout.eval_overall_csv)) == 2


def test_load_opt_state_pretrain_two_group_and_flat(tmp_path):
    """Both pretrain_v2's 2-group AdamW state_dict and retrain_pt's 1-group
    flat_opt_state load into a 2-group AdamW without clobbering hyperparams."""
    import torch
    from chessbot.train_pytorch import decay_groups, flat_opt_state, load_opt_state

    torch.manual_seed(0)
    src_model = torch.nn.Sequential(
        torch.nn.Linear(8, 16),
        torch.nn.LayerNorm(16),
        torch.nn.Linear(16, 4),
    )
    # 2-group AdamW matching pretrain_v2.py (ndim >= 2 vs ndim < 2)
    pretrain_opt = torch.optim.AdamW(decay_groups(src_model, 0.01), lr=1e-4)
    x = torch.randn(4, 8)
    src_model(x).pow(2).mean().backward()
    pretrain_opt.step()
    pretrain_sd = pretrain_opt.state_dict()
    assert len(pretrain_sd["param_groups"]) == 2

    # Load 2-group pretrain state into a fresh retrain optimizer
    dst_model = torch.nn.Sequential(
        torch.nn.Linear(8, 16),
        torch.nn.LayerNorm(16),
        torch.nn.Linear(16, 4),
    )
    retrain_opt = torch.optim.AdamW(decay_groups(dst_model, 0.05), lr=3e-5)
    load_opt_state(dst_model, retrain_opt, pretrain_sd, torch.device("cpu"))

    assert len(retrain_opt.state) == sum(1 for _ in dst_model.parameters())
    assert retrain_opt.param_groups[0]["lr"] == pytest.approx(3e-5)
    assert retrain_opt.param_groups[0]["weight_decay"] == pytest.approx(0.05)
    assert retrain_opt.param_groups[1]["weight_decay"] == pytest.approx(0.0)
    for p_src, p_dst in zip(src_model.parameters(), dst_model.parameters()):
        assert torch.allclose(
            retrain_opt.state[p_dst]["exp_avg"],
            pretrain_opt.state[p_src]["exp_avg"],
        )
        assert torch.allclose(
            retrain_opt.state[p_dst]["exp_avg_sq"],
            pretrain_opt.state[p_src]["exp_avg_sq"],
        )
        assert retrain_opt.state[p_dst]["step"].dtype == torch.float32

    # Round-trip through 1-group flat_opt_state (as saved by retrain_pt)
    flat_sd = flat_opt_state(dst_model, retrain_opt)
    assert len(flat_sd["param_groups"]) == 1
    retrain_opt2 = torch.optim.AdamW(decay_groups(dst_model, 0.05), lr=2e-5)
    load_opt_state(dst_model, retrain_opt2, flat_sd, torch.device("cpu"))
    assert len(retrain_opt2.state) == sum(1 for _ in dst_model.parameters())
    assert retrain_opt2.param_groups[0]["lr"] == pytest.approx(2e-5)
    for p in dst_model.parameters():
        assert torch.allclose(
            retrain_opt2.state[p]["exp_avg"],
            retrain_opt.state[p]["exp_avg"],
        )


def test_muon_and_adamw_opt_state_roundtrip_cpu():
    """Muon-paired 2-group AdamW [adam_2d, adam_1d] + Muon [trunk_2d] round-trips
    cleanly through load_opt_state and muon_opt.load_state_dict without clobbering
    lr, weight_decay, or ns_steps."""
    import torch
    from chessbot.muon import Muon, split_muon_params
    from chessbot.train_pytorch import load_opt_state

    class TinyTrunkModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Linear(8, 16)
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(16, 16)])
            self.ln = torch.nn.LayerNorm(16)
            self.head = torch.nn.Linear(16, 4)

        def forward(self, x):
            h = self.ln(self.blocks[0](torch.relu(self.emb(x))))
            return self.head(h)

    torch.manual_seed(0)
    src = TinyTrunkModel()
    t2, a2, a1 = split_muon_params(src)
    assert len(t2) == 1 and len(a2) >= 2 and len(a1) >= 3
    src_adam = torch.optim.AdamW(
        [{"params": a2, "weight_decay": 0.01}, {"params": a1, "weight_decay": 0.0}],
        lr=4e-4,
    )
    src_muon = Muon(t2, lr=4e-4, weight_decay=0.01, ns_steps=4)
    src(torch.randn(4, 8)).pow(2).mean().backward()
    src_adam.step()
    src_muon.step()
    adam_sd = src_adam.state_dict()
    muon_sd = src_muon.state_dict()

    dst = TinyTrunkModel()
    dt2, da2, da1 = split_muon_params(dst)
    dst_adam = torch.optim.AdamW(
        [{"params": da2, "weight_decay": 0.05}, {"params": da1, "weight_decay": 0.0}],
        lr=6e-5,
    )
    dst_muon = Muon(dt2, lr=6e-5, weight_decay=0.05, ns_steps=5)

    load_opt_state(dst, dst_adam, adam_sd, torch.device("cpu"))
    assert len(dst_adam.state) == len(da2) + len(da1)
    assert dst_adam.param_groups[0]["lr"] == pytest.approx(6e-5)
    assert dst_adam.param_groups[0]["weight_decay"] == pytest.approx(0.05)
    assert dst_adam.param_groups[1]["weight_decay"] == pytest.approx(0.0)
    for p_s, p_d in zip(a2 + a1, da2 + da1):
        assert torch.allclose(dst_adam.state[p_d]["exp_avg"], src_adam.state[p_s]["exp_avg"])

    dst_muon.load_state_dict(muon_sd)
    for pg in dst_muon.param_groups:
        pg["lr"] = 6e-5
        pg["weight_decay"] = 0.05
        pg["ns_steps"] = 5
    assert dst_muon.param_groups[0]["ns_steps"] == 5
    assert dst_muon.param_groups[0]["lr"] == pytest.approx(6e-5)
    assert torch.allclose(
        dst_muon.state[dt2[0]]["momentum_buffer"],
        src_muon.state[t2[0]]["momentum_buffer"],
    )


def test_xc0bpa_mcts_leaf_encoding_and_infer_shapes():
    import pyfastchess
    from chessbot.infer_ort_trt import ENC_DTYPE, ENC_SHAPE, enc_dummy
    from chessbot.mcts_utils import MCTSTree
    from chessbot.opening_counts import OpeningCounts

    assert ENC_SHAPE["xc0-bpa"] == "1349"
    assert ENC_DTYPE["xc0-bpa"] == "uint8"
    dum = enc_dummy(32, "xc0-bpa")
    assert dum.shape == (32, 1349) and dum.dtype == np.uint8

    cfg = Config()
    cfg.encoding_type = "xc0-bpa"
    b = pyfastchess.Board()
    tree = MCTSTree(b, cfg)
    assert tree.leaf_encoding == pyfastchess.LEAF_XC0BPA
    assert tree.leaf_row_width == 1349

    forest = pyfastchess.MCTSForest()
    forest.add_tree(tree)
    tree.collect_many_leaves(2)
    keys, rows = forest.get_all_leaf_rows()
    assert len(keys) >= 1
    assert rows.dtype == np.uint8 and rows.shape[1] == 1349

    oc = OpeningCounts()
    slot = oc.key(b, rows[0])
    assert isinstance(slot, int) and slot >= 0


def test_v2_columnar_shards_live_buffer_and_ply_md(tmp_path):
    from chessbot.pretrain_data import read_shard as read_raw_zst, write_shard as write_raw_zst
    from chessbot.replay_buffer import (
        LiveBuffer,
        SEED_SOURCE,
        list_shard_files,
        read_live_buffer,
        read_shard,
        sparsify_policy,
        sync_live_buffer,
    )
    from chessbot.rescore import ply_md

    # ply_md merges SF + xc0 mate distances (shorter proof wins, clamps to int8)
    assert ply_md({}) == 0
    assert ply_md({"mate_distance": 5, "xc0_mate_distance": 3}) == 3
    assert ply_md({"mate_distance": None, "xc0_mate_distance": -2}) == -2
    assert ply_md({"mate_distance": 200}) == 127

    # Pretrain-seeded columnar live_buffer.pkl (no vw/pw/source) unpacks to 8-tuples
    x0 = np.arange(1349, dtype=np.uint8) % 251
    pretrain_dict = {
        "x": np.stack([x0, x0]),
        "pol_off": np.array([0, 2, 3], dtype=np.int32),
        "pol_idx": np.array([10, 42, 7], dtype=np.int16),
        "pol_val": np.array([0.7, 0.3, 1.0], dtype=np.float16),
        "wdl": np.array([[0.8, 0.1, 0.1], [0.0, 0.0, 1.0]], dtype=np.float16),
        "md": np.array([4, -1], dtype=np.int8),
    }
    seed_zst = str(tmp_path / "seed.pkl.zst")
    write_raw_zst(pretrain_dict, seed_zst)
    recs = read_shard(seed_zst)
    assert len(recs) == 2 and len(recs[0]) == 8
    assert recs[0][6] == SEED_SOURCE and recs[0][7] == 4
    assert recs[1][6] == SEED_SOURCE and recs[1][7] == -1
    assert np.array_equal(recs[0][0], x0)

    # LiveBuffer flushes v2 columnar .pkl.zst shards preserving md + source + weights
    prim_dir = str(tmp_path / "buffers" / "primary")
    lb = LiveBuffer(prim_dir, capacity=2, shard_size=2)
    pol = np.zeros(1858, dtype=np.float32)
    pol[15] = 0.6
    pol[99] = 0.4
    lb.append((x0, None, sparsify_policy(pol), np.array([0.9, 0.05, 0.05], np.float32), 1.0, 0.8, "xc0", 3))
    lb.append((x0, None, sparsify_policy(pol), np.array([0.1, 0.8, 0.1], np.float32), 0.5, 1.0, "sf", -2))
    flushed = lb.flush_all_ready()
    assert len(flushed) == 1 and flushed[0].endswith(".pkl.zst")
    assert list_shard_files(prim_dir) == flushed

    raw = read_raw_zst(flushed[0])
    assert raw["x"].shape == (2, 1349) and raw["x"].dtype == np.uint8
    assert raw["md"].dtype == np.int8 and set(raw["md"].tolist()) == {3, -2}

    back = read_shard(flushed[0])
    assert len(back) == 2 and {r[7] for r in back} == {3, -2}
    assert {r[6] for r in back} == {"xc0", "sf"}

    # sync_live_buffer writes columnar v2 live_buffer.pkl + zst backup and reads back cleanly
    pkl_path = sync_live_buffer(str(tmp_path), back)
    reloaded = read_live_buffer(pkl_path)
    assert len(reloaded) == 2 and {r[7] for r in reloaded} == {3, -2}


def test_fit_checkin_auto_seed_mix_and_retrain_csv_dir(tmp_path):
    from chessbot.replay_buffer import (
        ensure_fit_checkin_shard,
        list_shard_files,
        mix_holdout_shards,
        new_shard_path,
        read_shard,
        sparsify_policy,
        write_v2_shard,
    )
    from chessbot.train_pytorch import write_csv_row

    cfg, layout = _make_cfg(tmp_path)
    x = np.zeros(1349, dtype=np.uint8)
    pol = np.zeros(1858, dtype=np.float32)
    pol[5] = 1.0
    sp = sparsify_policy(pol)
    y = np.array([0.5, 0.3, 0.2], dtype=np.float32)

    for s in range(4):
        recs = [(x, None, sp, y, 1.0, 1.0, f"s{s}", s) for _ in range(20)]
        write_v2_shard(recs, new_shard_path(layout.primary_buffer_dir))

    assert ensure_fit_checkin_shard(layout.primary_buffer_dir, layout.fit_checkin_shard) is True
    assert len(list_shard_files(layout.primary_buffer_dir)) == 2
    assert len(read_shard(layout.fit_checkin_shard)) == 40
    assert ensure_fit_checkin_shard(layout.primary_buffer_dir, layout.fit_checkin_shard) is False

    held = list_shard_files(layout.primary_buffer_dir)
    assert mix_holdout_shards(held, layout.fit_checkin_shard, frac=0.05) == 2

    write_csv_row(cfg, "patience_tracking.csv", {"epoch": 0, "loss": 2.5})
    assert os.path.isfile(os.path.join(layout.csv_dir, "patience_tracking.csv"))
    assert not os.path.exists(os.path.join(layout.root, "patience_tracking.csv"))


def test_three_head_start_pass_and_eval_set_losses_cpu():
    import torch
    from chessbot.replay_buffer import sparsify_policy
    from chessbot.retrain_worker import records_to_arrays
    from chessbot.train_pytorch import (
        eval_set_losses,
        prep_eval_set,
        start_pass,
    )

    class Tiny3Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(1349, 16)
            self.pol = torch.nn.Linear(16, 1858)
            self.wdl = torch.nn.Linear(16, 3)
            self.mch = torch.nn.Linear(16, 1)
            self.mch_logit = False

        def forward(self, x):
            h = torch.relu(self.fc(x.float()))
            z = self.mch(h)
            return self.pol(h), self.wdl(h), (z if self.mch_logit else torch.tanh(z))

    torch.manual_seed(0)
    m = Tiny3Head()
    x = np.arange(1349, dtype=np.uint8) % 17
    pol = np.zeros(1858, dtype=np.float32)
    pol[12] = 0.7
    pol[44] = 0.3
    sp_pol = sparsify_policy(pol)
    recs = [
        (x, None, sp_pol, np.array([0.9, 0.05, 0.05], np.float32), 1.0, 1.0, "xc0", 2),
        (x, None, sp_pol, np.array([0.1, 0.8, 0.1], np.float32), 1.0, 1.0, "xc0", 0),
        (x, None, sp_pol, np.array([0.05, 0.05, 0.9], np.float32), 1.0, 1.0, "sf", -3),
    ]
    X, P, Y, vw, pw, md = records_to_arrays(recs)
    assert X.dtype == np.uint8 and md.tolist() == [2, 0, -3]

    sp = start_pass(m, X, P, Y, batch_size=2, encoding_type="xc0-bpa",
                    keep=[0, 2], md=md, device="cpu")
    assert sp["lp"].shape == (3,) and sp["lv"].shape == (3,) and sp["lm"].shape == (3,)
    assert np.isfinite(sp["lm"]).all()
    assert sp["wdl"].shape == (2, 3) and sp["logits"].shape == (2, 1858)

    m.mch_logit = True
    prepped = prep_eval_set((X, P, Y, vw, pw, md))
    vec, lp_m, lv_m = eval_set_losses(m, prepped, batch_size=2, policy_lw=1.0,
                                      value_lw=1.0, encoding_type="xc0-bpa",
                                      mch_lw=0.5, device="cpu")
    assert vec.shape == (3,) and np.isfinite(vec).all()
    assert vec.mean() > lp_m + lv_m  # MCH contribution is strictly positive


def test_pretrain_val_files_and_unseen_fit_checkin_seed(tmp_path):
    from chessbot.replay_buffer import (
        ensure_fit_checkin_shard,
        list_shard_files,
        pretrain_val_files,
        read_shard,
        sparsify_policy,
        write_v2_shard,
    )

    _, layout = _make_cfg(tmp_path)
    val_dir = tmp_path / "pretrain_val"
    val_dir.mkdir()
    x = np.zeros(1349, dtype=np.uint8)
    pol = np.zeros(1858, dtype=np.float32)
    pol[5] = 1.0
    sp = sparsify_policy(pol)

    def _rec(tag):
        return (x, None, sp, np.array([0.5, 0.3, 0.2], np.float32), 1.0, 1.0, tag, 0)

    vf = []
    for i in range(2):
        p = str(val_dir / f"val_{i}.pkl.zst")
        write_v2_shard([_rec("historic_seeded")] * 4, p)
        vf.append(p)
    # Plant 2 primary shards so we can verify they are untouched when val_files exist
    for i in range(2):
        write_v2_shard([_rec("xc0")] * 4, os.path.join(layout.primary_buffer_dir, f"p_{i}.pkl.zst"))

    os.makedirs(layout.pretrain_dir, exist_ok=True)
    with open(os.path.join(layout.pretrain_dir, "run_state.json"), "w", encoding="utf-8") as f:
        json.dump({"val_files": vf + [str(val_dir / "missing.pkl.zst")]}, f)

    found = pretrain_val_files(layout.pretrain_dir)
    assert found == vf

    created = ensure_fit_checkin_shard(
        layout.primary_buffer_dir, layout.fit_checkin_shard, n_shards=2, val_files=found
    )
    assert created is True
    assert len(read_shard(layout.fit_checkin_shard)) == 8
    # primary/ was NOT popped, and val_files remain intact on disk
    assert len(list_shard_files(layout.primary_buffer_dir)) == 2
    assert all(os.path.exists(p) for p in vf)


def test_flat_swa_and_three_buffer_rotation(tmp_path):
    from chessbot.replay_buffer import (
        discard_files,
        list_shard_files,
        rotate_to_last_chance,
        rotate_to_replay,
    )
    from chessbot.train_pytorch import RETRAIN_SWA_EVERY, RETRAIN_SWA_SPAN

    assert RETRAIN_SWA_EVERY == 40_960
    assert RETRAIN_SWA_SPAN == 50
    assert RETRAIN_SWA_EVERY * RETRAIN_SWA_SPAN == 2_048_000

    # 3-buffer rotation: primary -> replay -> last_chance -> discard (strips lc0- and no-swap-)
    _, layout = _make_cfg(tmp_path)
    p_file = os.path.join(layout.primary_buffer_dir, "lc0-s1.pkl.zst")
    ns_file = os.path.join(layout.primary_buffer_dir, "no-swap-s4.pkl.zst")
    r_file = os.path.join(layout.replay_buffer_dir, "s2.pkl.zst")
    lc_file = os.path.join(layout.last_chance_buffer_dir, "s3.pkl.zst")
    for f in (p_file, ns_file, r_file, lc_file):
        open(f, "wb").close()
    rotate_to_replay([p_file, ns_file], layout.replay_buffer_dir)
    rotate_to_last_chance([r_file], layout.last_chance_buffer_dir)
    discard_files([lc_file])
    assert list_shard_files(layout.primary_buffer_dir) == []
    assert sorted(os.path.basename(p) for p in list_shard_files(layout.replay_buffer_dir)) == ["s1.pkl.zst", "s4.pkl.zst"]
    assert [os.path.basename(p) for p in list_shard_files(layout.last_chance_buffer_dir)] == ["s2.pkl.zst"]
    assert os.path.isdir(layout.historic_val_dir)


def test_retrain_wd_hysteresis_carryover_and_probe_cpu(tmp_path):
    import torch
    from chessbot.muon import Muon
    from chessbot.train_pytorch import (
        load_wd_state,
        measure_trunk_act_max,
        save_wd_state,
        update_retrain_wd,
    )

    _, layout = _make_cfg(tmp_path)
    os.makedirs(layout.pretrain_dir, exist_ok=True)
    with open(os.path.join(layout.pretrain_dir, "run_state.json"), "w", encoding="utf-8") as f:
        json.dump({
            "wd": 0.0152,
            "act_window": [68.0, 69.0, 70.0, 71.0, 70.5],
            "gn_window": [0.6, 0.6, 0.6, 0.6, 0.6],
        }, f)

    # First load falls back to pretrain/run_state.json
    st, src = load_wd_state(layout, 0.005)
    assert src == "pretrain" and st["wd"] == pytest.approx(0.0152)
    assert len(st["act_window"]) == 5

    # Deadband (65..90): no change
    p = torch.nn.Parameter(torch.randn(4, 4))
    opt = torch.optim.AdamW([{"params": [p], "weight_decay": st["wd"]}], lr=1e-4)
    mopt = Muon([p], lr=1e-4, weight_decay=st["wd"])
    assert update_retrain_wd(st, opt, 72.0, 0.6, samples_seen=1_000_000, muon_opt=mopt) is None
    assert st["wd"] == pytest.approx(0.0152)

    # High activation (>90): +8% nudge and 6M-sample cooldown
    st["act_window"] = [92.0, 93.0, 94.0, 95.0]
    banner = update_retrain_wd(st, opt, 96.0, 0.6, samples_seen=1_000_000, muon_opt=mopt)
    assert banner and "[WD]" in banner
    assert st["wd"] == pytest.approx(0.0152 * 1.08)
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(st["wd"])
    assert mopt.param_groups[0]["weight_decay"] == pytest.approx(st["wd"])
    assert st["wd_cooldown_samples"] == 6_000_000

    # Save and reload from models/wd_state.json (takes precedence over pretrain)
    save_wd_state(layout, st)
    st2, src2 = load_wd_state(layout, 0.005)
    assert src2 == "wd_state" and st2["wd"] == pytest.approx(st["wd"])

    # TrunkActProbe measures max |output| on blocks
    class TinyTrunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(1349, 8)])
        def forward(self, x):
            return self.blocks[0](x.float())

    m = TinyTrunk()
    with torch.no_grad():
        m.blocks[0].weight.fill_(0.0)
        m.blocks[0].bias.fill_(42.5)
    act_max = measure_trunk_act_max(
        m, np.zeros((4, 1349), dtype=np.uint8), "xc0-bpa", batch_size=2, device="cpu"
    )
    assert act_max == pytest.approx(42.5)


def test_per_run_analysis_parquet_staging_and_loader(tmp_path):
    from chessbot.rescore import combine_analysis_staging, save_analysis_chunk_simple
    from chessbot.review import load_analysis_df

    _, layout = _make_cfg(tmp_path)
    df0 = pd.DataFrame({
        "game_id": ["g1", "g1", "g2"],
        "move_num": [0, 1, 0],
        "delta": [0.0, 15.0, 5.0],
        "best_absolute": [20.0, 25.0, -10.0],
        "played_absolute": [20.0, 10.0, -15.0],
        "stm": [True, False, True],
        "run": [0, 0, 2],
        "loss": [0.0, 15.0, 5.0],  # redundant col should be dropped
    })
    save_analysis_chunk_simple(layout.root, [{"df": df0}])
    res = combine_analysis_staging(layout.root)
    assert res == {"runs": [0, 2]}
    assert os.path.exists(layout.analysis_run_file(0))
    assert os.path.exists(layout.analysis_run_file(2))
    assert not os.path.exists(layout.analysis_run_file(1))
    assert os.listdir(layout.analysis_staging_dir) == []

    # Per-run load & full load
    r0 = load_analysis_df(layout.root, run_num=0)
    assert len(r0) == 2 and "loss" not in r0.columns and "run" not in r0.columns
    full = load_analysis_df(layout.root)
    assert len(full) == 3 and set(full["game_id"]) == {"g1", "g2"}

    # Incremental update to run2 only (dedupes g2 move 0, adds move 1, leaves run0 untouched)
    df1 = pd.DataFrame({
        "game_id": ["g2", "g2"],
        "move_num": [0, 1],
        "delta": [5.0, 30.0],
        "best_absolute": [-10.0, 0.0],
        "played_absolute": [-15.0, -30.0],
        "stm": [True, False],
        "run": [2, 2],
    })
    save_analysis_chunk_simple(layout.root, [{"df": df1}])
    res2 = combine_analysis_staging(layout.root)
    assert res2 == {"runs": [2]}
    assert len(load_analysis_df(layout.root, run_num=2)) == 2
    assert len(load_analysis_df(layout.root, columns=["game_id"])) == 4
