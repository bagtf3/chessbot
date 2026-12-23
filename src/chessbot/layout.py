"""Lineage directory layout, epoch -> runN routing, model rotation, and .pkl.zst I/O.

One folder per model lineage under selfplay_dir/<lineage>/:
    config.yaml
    models/         pretrain.pt, player.pt, player_opt.pt, backup.pt,
                    end_of_last_run.pt, run_minus5.pt
    buffers/        primary/, replay/, live_buffer.pkl, correction_buffer.pkl,
                    fit_checkin.pkl.zst, ctrl/ (search-controller trajectories)
    ctrl_debug/     <game_id>.pkl.zst: each game's picked controller plies
    staging/        raw_games/, game_index_staging.json, analysis_staging/,
                    lc0_backlog.pkl
    csv/            eval_overall.csv, eval_historic.csv, eval_xc0.csv,
                    eval_lc0.csv, eval_sf.csv, pretrain_progress.csv,
                    patience_tracking.csv, tier_tracking.csv,
                    validation_history.jsonl, validation_latest.png
    runs/           run0/, run1/, ...   (lean & reviewable .pkl.zst game logs only)
    game_indices/   game_index_run0.json, game_index_run1.json, ...
    trt_cache/
    pretrain/
    opening_counts.npz
    worker_crash_log.txt
    analyze_results_combined.pkl
"""
import os
import pickle
import re
import shutil

import zstandard as zstd

EPOCHS_PER_RUN = 10
ZSTD_LEVEL = 3
_RUN_INDEX_RE = re.compile(r"^game_index_run(\d+)\.json$")
_RUN_ANALYSIS_RE = re.compile(r"^df_run(\d+)\.parquet$")


def run_for_epoch(epoch: int) -> int:
    """Map a selfplay epoch to its runN index.

    Selfplay starts at epoch 0:
      run0: epochs 0..10  (11 epochs, ending at the epoch-10 boundary)
      run1: epochs 11..20
      run2: epochs 21..30
      ...
    """
    e = int(epoch)
    return 0 if e <= 0 else (e - 1) // EPOCHS_PER_RUN


def write_pkl_zst(obj, path: str, level: int = ZSTD_LEVEL) -> str:
    """Atomically pickle and zstd-compress obj to path."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    cctx = zstd.ZstdCompressor(level=level)
    with open(tmp, "wb") as raw:
        with cctx.stream_writer(raw) as fh:
            pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return path


def read_pkl_zst(path: str):
    """Read a zstd-compressed pickle file."""
    dctx = zstd.ZstdDecompressor()
    with open(path, "rb") as raw:
        with dctx.stream_reader(raw) as fh:
            return pickle.load(fh)


def _atomic_copy(src: str, dst: str) -> None:
    tmp = dst + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


class LineageLayout:
    """Single source of truth for every path inside a model lineage folder."""

    def __init__(self, root_dir: str):
        self.root = os.path.abspath(root_dir)

    @classmethod
    def from_config(cls, cfg) -> "LineageLayout":
        return cls(os.path.join(cfg.selfplay_dir, cfg.run_tag))

    @property
    def historic_dir(self) -> str:
        return os.getenv("BOOTSTRAP_PKL_GZ", "")

    # --- Top-level files ---
    @property
    def config_yaml(self) -> str:
        return os.path.join(self.root, "config.yaml")

    @property
    def opening_counts_file(self) -> str:
        return os.path.join(self.root, "opening_counts.npz")

    @property
    def worker_crash_log(self) -> str:
        return os.path.join(self.root, "worker_crash_log.txt")

    @property
    def analyze_pkl(self) -> str:
        return os.path.join(self.root, "analyze_results_combined.pkl")

    # --- Models (fixed names, rotated in place) ---
    @property
    def models_dir(self) -> str:
        return os.path.join(self.root, "models")

    @property
    def pretrain_model(self) -> str:
        return os.path.join(self.models_dir, "pretrain.pt")

    @property
    def player_model(self) -> str:
        return os.path.join(self.models_dir, "player.pt")

    @property
    def trainer_model(self) -> str:
        """Live Adam-stepped trainer weights (player.pt is exported from SWA)."""
        return os.path.join(self.models_dir, "trainer.pt")

    @property
    def swa_state_file(self) -> str:
        """fp32 SWA shadow state_dict for player.pt."""
        return os.path.join(self.models_dir, "swa_state.pt")

    @property
    def player_opt(self) -> str:
        return os.path.join(self.models_dir, "player_opt.pt")

    @property
    def muon_opt(self) -> str:
        return os.path.join(self.models_dir, "muon_opt.pt")

    @property
    def wd_state(self) -> str:
        return os.path.join(self.models_dir, "wd_state.json")

    @property
    def backup_model(self) -> str:
        return os.path.join(self.models_dir, "backup.pt")

    @property
    def end_of_last_run_model(self) -> str:
        return os.path.join(self.models_dir, "end_of_last_run.pt")

    @property
    def run_minus5_model(self) -> str:
        return os.path.join(self.models_dir, "run_minus5.pt")

    # --- Buffers (one continuous set across all runs) ---
    @property
    def buffers_dir(self) -> str:
        return os.path.join(self.root, "buffers")

    @property
    def primary_buffer_dir(self) -> str:
        return os.path.join(self.buffers_dir, "primary")

    @property
    def replay_buffer_dir(self) -> str:
        return os.path.join(self.buffers_dir, "replay")

    @property
    def last_chance_buffer_dir(self) -> str:
        return os.path.join(self.buffers_dir, "last_chance")

    @property
    def historic_val_dir(self) -> str:
        """Self-contained unseen pretrain val shards for eval_historic.csv."""
        return os.path.join(self.buffers_dir, "historic_val")

    @property
    def live_buffer_file(self) -> str:
        return os.path.join(self.buffers_dir, "live_buffer.pkl")

    @property
    def correction_buffer_file(self) -> str:
        return os.path.join(self.buffers_dir, "correction_buffer.pkl")

    @property
    def fit_checkin_shard(self) -> str:
        """Long-run holdout: never trained, scored once per retrain on the
        picked weights, and mixed with each retrain's held-out shards."""
        return os.path.join(self.buffers_dir, "fit_checkin.pkl.zst")

    @property
    def ctrl_buffer_dir(self) -> str:
        """Search-controller trajectory shards labelled by rescore."""
        return os.path.join(self.buffers_dir, "ctrl")

    @property
    def ctrl_debug_dir(self) -> str:
        """Per game, every picked controller ply with its payload and labels,
        for retracing; nothing reads it."""
        return os.path.join(self.root, "ctrl_debug")

    # --- Staging (single inbox / scratch area for the whole lineage) ---
    @property
    def staging_dir(self) -> str:
        return os.path.join(self.root, "staging")

    @property
    def raw_games_dir(self) -> str:
        return os.path.join(self.staging_dir, "raw_games")

    @property
    def game_index_staging_file(self) -> str:
        return os.path.join(self.staging_dir, "game_index_staging.json")

    @property
    def analysis_staging_dir(self) -> str:
        return os.path.join(self.staging_dir, "analysis_staging")

    @property
    def lc0_backlog_file(self) -> str:
        return os.path.join(self.staging_dir, "lc0_backlog.pkl")

    # --- CSV & Validation ---
    @property
    def csv_dir(self) -> str:
        return os.path.join(self.root, "csv")

    @property
    def eval_overall_csv(self) -> str:
        return os.path.join(self.csv_dir, "eval_overall.csv")

    @property
    def eval_historic_csv(self) -> str:
        return os.path.join(self.csv_dir, "eval_historic.csv")

    @property
    def eval_xc0_csv(self) -> str:
        return os.path.join(self.csv_dir, "eval_xc0.csv")

    @property
    def eval_lc0_csv(self) -> str:
        return os.path.join(self.csv_dir, "eval_lc0.csv")

    @property
    def eval_sf_csv(self) -> str:
        return os.path.join(self.csv_dir, "eval_sf.csv")

    @property
    def pretrain_progress_csv(self) -> str:
        return os.path.join(self.csv_dir, "pretrain_progress.csv")

    @property
    def validation_history_jsonl(self) -> str:
        return os.path.join(self.csv_dir, "validation_history.jsonl")

    # --- Per-run game logs & indices ---
    @property
    def runs_dir(self) -> str:
        return os.path.join(self.root, "runs")

    @property
    def game_indices_dir(self) -> str:
        return os.path.join(self.root, "game_indices")

    @property
    def analysis_dir(self) -> str:
        return os.path.join(self.root, "analysis")

    @property
    def trt_cache_dir(self) -> str:
        return os.path.join(self.root, "trt_cache")

    @property
    def pretrain_dir(self) -> str:
        return os.path.join(self.root, "pretrain")

    def run_dir(self, run_num: int) -> str:
        return os.path.join(self.runs_dir, f"run{int(run_num)}")

    def run_dir_for_epoch(self, epoch: int) -> str:
        return self.run_dir(run_for_epoch(epoch))

    def game_index_file(self, run_num: int) -> str:
        return os.path.join(self.game_indices_dir, f"game_index_run{int(run_num)}.json")

    def game_index_for_epoch(self, epoch: int) -> str:
        return self.game_index_file(run_for_epoch(epoch))

    def analysis_run_file(self, run_num: int) -> str:
        return os.path.join(self.analysis_dir, f"df_run{int(run_num)}.parquet")

    def all_analysis_files(self) -> list[str]:
        """All existing analysis/df_runN.parquet files, sorted by run number."""
        if not os.path.isdir(self.analysis_dir):
            return []
        found = []
        for name in os.listdir(self.analysis_dir):
            m = _RUN_ANALYSIS_RE.match(name)
            if m:
                found.append((int(m.group(1)), os.path.join(self.analysis_dir, name)))
        found.sort(key=lambda t: t[0])
        return [p for _, p in found]

    def raw_game_path(self, game_id: str) -> str:
        return os.path.join(self.raw_games_dir, f"{game_id}.pkl")

    def game_log_path(self, game_id: str, epoch: int) -> str:
        return os.path.join(self.run_dir_for_epoch(epoch), f"{game_id}.pkl.zst")

    def all_game_index_files(self) -> list[str]:
        """All existing game_index_runN.json files, sorted by run number."""
        if not os.path.isdir(self.game_indices_dir):
            return []
        found = []
        for name in os.listdir(self.game_indices_dir):
            m = _RUN_INDEX_RE.match(name)
            if m:
                found.append((int(m.group(1)), os.path.join(self.game_indices_dir, name)))
        found.sort(key=lambda t: t[0])
        return [p for _, p in found]

    def ensure_dirs(self) -> None:
        """Create all shared lineage directories plus runs/run0."""
        for d in (
            self.root,
            self.models_dir,
            self.buffers_dir,
            self.primary_buffer_dir,
            self.replay_buffer_dir,
            self.last_chance_buffer_dir,
            self.historic_val_dir,
            self.staging_dir,
            self.raw_games_dir,
            self.analysis_staging_dir,
            self.csv_dir,
            self.runs_dir,
            self.run_dir(0),
            self.game_indices_dir,
            self.analysis_dir,
            self.trt_cache_dir,
        ):
            os.makedirs(d, exist_ok=True)

    def rotate_models(self, epoch: int, tmp_trainer_path: str,
                      tmp_player_path: str | None = None,
                      tmp_opt_path: str | None = None,
                      tmp_muon_opt_path: str | None = None) -> None:
        """Rotate trainer backups and update the live SWA player after a retrain.

        Backups track `trainer.pt` only; `player.pt` is the single live SWA
        dragger (if rolling back to a backup trainer, seed a fresh SWA player
        from it).

        Order:
          1. epoch > 0 and epoch % 50 == 0: old backup -> run_minus5
          2. epoch > 0 and epoch % 10 == 0: old trainer -> end_of_last_run
          3. old trainer -> backup
          4. tmp_trainer_path -> trainer.pt
          5. tmp_player_path -> player.pt (if given)
          6. tmp_opt_path -> player_opt.pt (if given)
          7. tmp_muon_opt_path -> muon_opt.pt (if given)
        """
        os.makedirs(self.models_dir, exist_ok=True)
        e = int(epoch)
        if e > 0 and e % 50 == 0 and os.path.exists(self.backup_model):
            _atomic_copy(self.backup_model, self.run_minus5_model)
        if e > 0 and e % 10 == 0 and os.path.exists(self.trainer_model):
            _atomic_copy(self.trainer_model, self.end_of_last_run_model)
        if os.path.exists(self.trainer_model):
            _atomic_copy(self.trainer_model, self.backup_model)
        os.replace(tmp_trainer_path, self.trainer_model)
        if tmp_player_path and os.path.exists(tmp_player_path):
            os.replace(tmp_player_path, self.player_model)
        if tmp_opt_path and os.path.exists(tmp_opt_path):
            os.replace(tmp_opt_path, self.player_opt)
        if tmp_muon_opt_path and os.path.exists(tmp_muon_opt_path):
            os.replace(tmp_muon_opt_path, self.muon_opt)
