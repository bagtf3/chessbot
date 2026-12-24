"""Evaluate pretraining SWA scaling ladder in descending order via elo_test.

Runs ``scripts/run_selfplay.py elo_test --quick-validation`` for each SWA
checkpoint from L3_437.7M down to 50M, recording results to
``elo_test/ladder_results.csv`` and ``elo_test/ladder_results.jsonl``,
archiving per-rung outputs under ``elo_test/ladder_archive/<label>/``, and
auto-adjusting Stockfish depth along ``SF_TABLE_DEFAULT`` between rungs.

Usage:
    python scripts/tools/eval_pretrain_ladder.py [--start-depth 16] [--rungs L3_437.7M,400M] [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure repo src/ is importable if invoked outside an editable install.
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from xerces.config import Config
from xerces.analysis.validation import SF_TABLE_DEFAULT, create_validation_config

RUN_TAG = "elo_test"
ELO_TEST_DIR = Path(r"D:\Data\chessbot_data\selfplay_runs\elo_test")
PRETRAIN_DIR = Path(r"D:\Data\chessbot_data\selfplay_runs\wsd_swa_exp1\pretrain")

RESULTS_CSV = ELO_TEST_DIR / "ladder_results.csv"
RESULTS_JSONL = ELO_TEST_DIR / "ladder_results.jsonl"
ARCHIVE_ROOT = ELO_TEST_DIR / "ladder_archive"

CONFIG_YAML = ELO_TEST_DIR / "config.yaml"
VALIDATION_YAML = ELO_TEST_DIR / "validation_config.yaml"
PLAYER_PT = ELO_TEST_DIR / "models" / "player.pt"
TRT_CACHE_DIR = ELO_TEST_DIR / "trt_cache"
HISTORY_JSONL = ELO_TEST_DIR / "csv" / "validation_history.jsonl"


@dataclass(frozen=True)
class LadderRung:
    label: str
    milestone_m: float
    ckpt_name: str
    swa_key: str | None  # None -> top-level ck["model"]; str -> ck["swa_models"][swa_key]

    @property
    def ckpt_path(self) -> Path:
        return PRETRAIN_DIR / self.ckpt_name


# Descending order: SWA companions ONLY.
LADDER_RUNGS: list[LadderRung] = [
    LadderRung("L3_437.7M", 437.7, "ckpt_swa_long_best.pt", None),
    LadderRung("400M", 400.0, "ckpt_lr2_end.pt", "swa_long"),
    LadderRung("350M", 350.0, "ckpt_stable_350M.pt", "swa_long"),
    LadderRung("300M", 300.0, "ckpt_stable_300M.pt", "swa_long"),
    LadderRung("250M", 250.0, "ckpt_stable_250M.pt", "swa_long"),
    LadderRung("200M", 200.0, "ckpt_stable_200M.pt", "swa_long"),
    LadderRung("150M", 150.0, "ckpt_stable_150M.pt", "swa_long"),
    LadderRung("100M", 100.0, "ckpt_stable_100M.pt", "swa_long"),
    LadderRung("50M", 50.0, "ckpt_stable_50M.pt", "swa_long"),
]

CORE_CSV_FIELDS = [
    "label",
    "milestone_m",
    "exact_samples",
    "ckpt_file",
    "timestamp",
    "sf_depth",
    "sf_elo",
    "score",
    "model_elo",
    "wins",
    "draws",
    "losses",
    "n_games",
    "wall_s",
]


def sf_index_for_depth(depth: int) -> int:
    for idx, row in enumerate(SF_TABLE_DEFAULT):
        if int(row["depth"]) == int(depth):
            return idx
    valid = [row["depth"] for row in SF_TABLE_DEFAULT]
    raise ValueError(f"Depth {depth} is not in SF_TABLE_DEFAULT. Valid depths: {valid}")


def next_sf_index(curr_idx: int, score: float) -> int:
    if score < 0.20:
        nxt = curr_idx - 2
    elif score < 0.35:
        nxt = curr_idx - 1
    elif score > 0.75:
        nxt = curr_idx + 1
    else:
        nxt = curr_idx
    return max(0, min(len(SF_TABLE_DEFAULT) - 1, nxt))


def load_completed_rows() -> list[dict[str, str]]:
    if not RESULTS_CSV.exists():
        return []
    with RESULTS_CSV.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_player_checkpoint_from_rung(rung: LadderRung) -> tuple[str, int | None]:
    """Load source checkpoint READ-ONLY on CPU, extract SWA weights, atomically write player.pt."""
    import torch

    ck = torch.load(str(rung.ckpt_path), map_location="cpu", weights_only=False)
    try:
        arch = ck["arch"]
        if rung.swa_key is None:
            swa_sd = ck["model"]
        else:
            swa_sd = ck["swa_models"][rung.swa_key]

        state = ck.get("state") or {}
        exact_samples = state.get("total_samples")
        if exact_samples is not None:
            exact_samples = int(exact_samples)

        PLAYER_PT.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = PLAYER_PT.with_suffix(".pt.tmp")
        torch.save({"model": swa_sd, "arch": arch}, str(tmp_path))
        os.replace(str(tmp_path), str(PLAYER_PT))
    finally:
        del ck
        gc.collect()

    return arch, exact_samples


def clean_trt_cache() -> list[str]:
    """Delete ONLY *.onnx and *.engine files in elo_test/trt_cache/. Never touch *.timing or *.profile."""
    removed: list[str] = []
    if not TRT_CACHE_DIR.exists():
        return removed
    for entry in sorted(TRT_CACHE_DIR.iterdir()):
        if entry.is_file() and entry.suffix.lower() in (".onnx", ".engine"):
            entry.unlink()
            removed.append(entry.name)
    return removed


def _set_yaml_scalar(text: str, key: str, value: Any) -> str:
    pattern = re.compile(rf"^({re.escape(key)}\s*:).*$", flags=re.MULTILINE)
    replacement = f"{key}: {value}"
    if pattern.search(text):
        return pattern.sub(replacement, text, count=1)
    if text and not text.endswith("\n"):
        text += "\n"
    return text + replacement + "\n"


def update_validation_depth(depth: int) -> tuple[int, int, int]:
    """Update sf_validation_depth, sf_elo, and sf_index in elo_test/validation_config.yaml."""
    sf_idx = sf_index_for_depth(depth)
    row = SF_TABLE_DEFAULT[sf_idx]
    sf_depth = int(row["depth"])
    sf_elo = int(row["elo"])

    text = VALIDATION_YAML.read_text(encoding="utf-8")
    text = _set_yaml_scalar(text, "sf_validation_depth", sf_depth)
    text = _set_yaml_scalar(text, "sf_elo", sf_elo)
    text = _set_yaml_scalar(text, "sf_index", sf_idx)

    tmp_path = VALIDATION_YAML.with_suffix(".yaml.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(str(tmp_path), str(VALIDATION_YAML))

    return sf_depth, sf_elo, sf_idx


def read_last_validation_history() -> dict[str, Any]:
    if not HISTORY_JSONL.exists():
        raise FileNotFoundError(f"Expected validation history not found: {HISTORY_JSONL}")
    last_obj: dict[str, Any] | None = None
    with HISTORY_JSONL.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            last_obj = json.loads(s)
    if last_obj is None:
        raise RuntimeError(f"Validation history file is empty: {HISTORY_JSONL}")
    return last_obj


def record_result(row: dict[str, Any]) -> None:
    """Append result to ladder_results.jsonl and update ladder_results.csv."""
    RESULTS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_JSONL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    existing_rows: list[dict[str, Any]] = []
    existing_fields: list[str] = []
    if RESULTS_CSV.exists():
        with RESULTS_CSV.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            existing_fields = list(reader.fieldnames or [])
            existing_rows = list(reader)

    fieldnames: list[str] = []
    for k in CORE_CSV_FIELDS + existing_fields + list(row.keys()):
        if k not in fieldnames:
            fieldnames.append(k)

    existing_rows.append(row)
    tmp_csv = RESULTS_CSV.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in existing_rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    os.replace(str(tmp_csv), str(RESULTS_CSV))


def _move_dir_contents(src_dir: Path, dst_dir: Path) -> int:
    moved = 0
    if not src_dir.exists():
        return moved
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in list(src_dir.iterdir()):
        target = dst_dir / item.name
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        shutil.move(str(item), str(target))
        moved += 1
    return moved


def archive_rung_outputs(label: str) -> dict[str, int]:
    """Move all generated games, indices, analysis, staging, and validation history to ladder_archive/<label>/."""
    dest_root = ARCHIVE_ROOT / label
    counts: dict[str, int] = {}

    subdirs = [
        Path("runs") / "run0",
        Path("analysis"),
        Path("game_indices"),
        Path("staging") / "analysis_staging",
        Path("staging") / "raw_games",
    ]
    for rel in subdirs:
        counts[rel.as_posix()] = _move_dir_contents(ELO_TEST_DIR / rel, dest_root / rel)

    # Also move staging/game_index_staging.json if present so the next rung starts clean.
    staging_idx = ELO_TEST_DIR / "staging" / "game_index_staging.json"
    if staging_idx.exists():
        dst_staging = dest_root / "staging"
        dst_staging.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging_idx), str(dst_staging / staging_idx.name))
        counts["staging/game_index_staging.json"] = 1

    # Move validation_history.jsonl (and any other files in csv/) to archive/csv/.
    counts["csv"] = _move_dir_contents(ELO_TEST_DIR / "csv", dest_root / "csv")
    return counts


def select_rungs(rungs_arg: str | None) -> list[LadderRung]:
    if not rungs_arg:
        return list(LADDER_RUNGS)
    requested = [s.strip() for s in rungs_arg.split(",") if s.strip()]
    by_label = {r.label: r for r in LADDER_RUNGS}
    unknown = [lab for lab in requested if lab not in by_label]
    if unknown:
        valid = ", ".join(r.label for r in LADDER_RUNGS)
        raise ValueError(f"Unknown rung label(s): {unknown}. Valid labels: {valid}")
    # Preserve canonical descending order while filtering to requested labels.
    req_set = set(requested)
    return [r for r in LADDER_RUNGS if r.label in req_set]


def verify_environment(rungs: list[LadderRung]) -> None:
    missing = [str(r.ckpt_path) for r in rungs if not r.ckpt_path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing pretrain checkpoint(s):\n  " + "\n  ".join(missing)
        )
    if not CONFIG_YAML.exists():
        raise FileNotFoundError(f"Missing config.yaml: {CONFIG_YAML}")
    if not VALIDATION_YAML.exists():
        raise FileNotFoundError(f"Missing validation_config.yaml: {VALIDATION_YAML}")

    cfg = Config.from_yaml(str(CONFIG_YAML))
    vcfg = create_validation_config(cfg, verbose=False)
    if cfg.run_tag != RUN_TAG:
        raise ValueError(f"Expected run_tag={RUN_TAG!r}, got {cfg.run_tag!r}")
    if getattr(vcfg, "n_games", None) <= 0:
        raise ValueError(f"Invalid validation n_games: {getattr(vcfg, 'n_games', None)}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evaluate pretraining SWA scaling ladder in descending order using elo_test."
    )
    ap.add_argument(
        "--start-depth",
        type=int,
        default=16,
        help="Initial Stockfish validation depth from SF_TABLE_DEFAULT (default: 16).",
    )
    ap.add_argument(
        "--rungs",
        type=str,
        default=None,
        help="Optional comma-separated rung labels to evaluate (e.g. L3_437.7M,400M,350M).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify paths/configs and print execution plan without running evaluations.",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    # Validate depth and rung selection up front.
    curr_idx = sf_index_for_depth(args.start_depth)
    rungs = select_rungs(args.rungs)
    verify_environment(rungs)

    completed_rows = load_completed_rows()
    completed_labels = {r["label"] for r in completed_rows if r.get("label")}

    print("=" * 72)
    print(f"[ladder] elo_test pretraining SWA scaling ladder ({len(rungs)} selected rungs)")
    print(f"[ladder] run_dir     : {ELO_TEST_DIR}")
    print(f"[ladder] pretrain_dir: {PRETRAIN_DIR}")
    print(
        f"[ladder] start_depth : d{SF_TABLE_DEFAULT[curr_idx]['depth']} "
        f"(SF Elo {SF_TABLE_DEFAULT[curr_idx]['elo']}, idx={curr_idx})"
    )
    if completed_labels:
        print(f"[ladder] already done: {sorted(completed_labels)}")
    print("=" * 72)

    if args.dry_run:
        print("[ladder] DRY RUN -- verifying plan only (no files modified, no GPU used):")
        for i, rung in enumerate(rungs, start=1):
            status = "SKIP (already in ladder_results.csv)" if rung.label in completed_labels else "RUN"
            src_key = 'ck["model"]' if rung.swa_key is None else f'ck["swa_models"]["{rung.swa_key}"]'
            size_mb = rung.ckpt_path.stat().st_size / (1024 * 1024)
            print(
                f"  {i}. {rung.label:<10} | {rung.milestone_m:>5.1f}M | {status:<36} | "
                f"{rung.ckpt_name} ({size_mb:.1f} MB) [{src_key}]"
            )
        trt_files = sorted(p.name for p in TRT_CACHE_DIR.iterdir()) if TRT_CACHE_DIR.exists() else []
        print(f"[ladder] trt_cache currently contains: {trt_files}")
        print("[ladder] Dry-run verification PASSED.")
        return 0

    for rung in rungs:
        if rung.label in completed_labels:
            print(f"\n[ladder] Skipping {rung.label} (already present in {RESULTS_CSV.name})")
            continue

        sf_depth = int(SF_TABLE_DEFAULT[curr_idx]["depth"])
        sf_elo = int(SF_TABLE_DEFAULT[curr_idx]["elo"])

        print("\n" + "=" * 72)
        print(
            f"[ladder] RUNG {rung.label} ({rung.milestone_m}M) | "
            f"ckpt={rung.ckpt_name} | target SF=d{sf_depth} (Elo {sf_elo})"
        )
        print("=" * 72)

        # (a) Extract SWA weights on CPU and atomically write elo_test/models/player.pt
        print(f"[ladder] Loading {rung.ckpt_path} (read-only, CPU)...")
        arch, exact_samples = write_player_checkpoint_from_rung(rung)
        print(
            f"[ladder] Wrote {PLAYER_PT} (arch={arch}, exact_samples={exact_samples})"
        )

        # (b) Clear ONLY *.onnx and *.engine from trt_cache (keep *.timing and *.profile)
        removed_trt = clean_trt_cache()
        print(f"[ladder] Cleaned trt_cache (.onnx/.engine): {removed_trt or 'none'}")

        # (c) Update validation_config.yaml depth/elo/index and clear validation_history.jsonl
        if HISTORY_JSONL.exists():
            HISTORY_JSONL.unlink()
            print(f"[ladder] Removed stale {HISTORY_JSONL}")
        set_d, set_elo, set_idx = update_validation_depth(sf_depth)
        vcfg_check = create_validation_config(Config.from_yaml(str(CONFIG_YAML)), verbose=False)
        assert int(vcfg_check.sf_validation_depth) == set_d
        assert int(vcfg_check.sf_elo) == set_elo
        assert int(vcfg_check.sf_index) == set_idx
        print(
            f"[ladder] Updated {VALIDATION_YAML.name}: "
            f"sf_validation_depth={set_d}, sf_elo={set_elo}, sf_index={set_idx}"
        )

        # (d) Launch fresh run_selfplay.py --quick-validation with live console output
        cmd = [sys.executable, "scripts/run_selfplay.py", RUN_TAG, "--quick-validation"]
        print(f"[ladder] Running: {' '.join(cmd)} (cwd={REPO_ROOT})")
        t0 = time.monotonic()
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
        wall_s = round(time.monotonic() - t0, 2)
        if proc.returncode != 0:
            print(
                f"[ladder] ERROR: rung {rung.label} exited with code {proc.returncode} "
                f"after {wall_s:.1f}s. Stopping ladder.",
                file=sys.stderr,
            )
            return proc.returncode

        # (e) Read validation_history.jsonl, record CSV + JSONL, archive outputs, adjust depth
        hist = read_last_validation_history()
        n_games = int(hist["n_games"])
        wins = int(hist["wins"])
        draws = int(hist["draws"])
        losses = int(hist.get("losses", n_games - wins - draws))
        score = float(hist["score"])
        model_elo = float(hist["model_elo"])
        hist_depth = int(hist.get("depth", set_d))
        hist_sf_elo = int(hist.get("sf_elo", set_elo))

        row: dict[str, Any] = {
            "label": rung.label,
            "milestone_m": rung.milestone_m,
            "exact_samples": exact_samples,
            "ckpt_file": rung.ckpt_name,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sf_depth": hist_depth,
            "sf_elo": hist_sf_elo,
            "score": score,
            "model_elo": model_elo,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "n_games": n_games,
            "wall_s": wall_s,
        }
        # Include all extra fields from the validation_history.jsonl record.
        for k, v in hist.items():
            if k not in row:
                row[k] = v

        record_result(row)
        completed_labels.add(rung.label)
        print(
            f"[ladder] RESULT {rung.label}: W/D/L={wins}/{draws}/{losses} ({n_games}g) "
            f"score={score:.4f} vs SFd{hist_depth}({hist_sf_elo}) -> "
            f"model_elo={model_elo:.2f} in {wall_s:.1f}s"
        )

        archived = archive_rung_outputs(rung.label)
        print(f"[ladder] Archived outputs to {ARCHIVE_ROOT / rung.label}: {archived}")

        # Auto-adjust depth for next rung
        prev_idx = curr_idx
        curr_idx = next_sf_index(curr_idx, score)
        if curr_idx != prev_idx:
            print(
                f"[ladder] Depth step: d{SF_TABLE_DEFAULT[prev_idx]['depth']} -> "
                f"d{SF_TABLE_DEFAULT[curr_idx]['depth']} "
                f"(SF Elo {SF_TABLE_DEFAULT[curr_idx]['elo']}) based on score={score:.4f}"
            )
        else:
            print(
                f"[ladder] Depth unchanged: d{SF_TABLE_DEFAULT[curr_idx]['depth']} "
                f"(score={score:.4f})"
            )

    print("\n" + "=" * 72)
    print(f"[ladder] All selected rungs complete. Results: {RESULTS_CSV}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
