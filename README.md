# Xerces (Xc0)

MCTS chess engine with a neural network policy/value head, trained through
self-play with Stockfish rescoring and lc0 teacher corrections.

- PUCT Monte Carlo Tree Search in C++ (`pyfastchess`), with a learned
  search controller that decides when to stop or extend each search
  (`notes/SEARCH_CONTROLLER.md`)
- Neural network: convolution + transformer hybrid (m137_4g10t_d256s) with
  WDL, mate and 1858-move policy heads, run with ONNX Runtime + TensorRT fp16
- Stockfish post-hoc rescoring for blunder detection and visit
  redistribution
- Retrain loop that pauses self-play only for the training pass

## Project files

- `src/xerces/`: the package
  - `selfplay/`: game loop, search wrapper, worker fleet
  - `inference/`: ONNX Runtime + TensorRT inference and its server
  - `models/`: one file per model, picked by name
  - `training/`: retrain worker, trainer, replay buffers
  - `analysis/`: Stockfish rescoring, validation, game review
  - `lc0/`: lc0 teacher server and move mapping
  - `experimentation/`: search controller data and training
- `notes/XERCES.md`: how the engine works.
- `notes/CHANGELOG.md`: brief notes on finished features. Entries are added once a
  feature is done developing and tuning, not on every change.
- `notes/ROADMAP_SEARCH.md`, `notes/ROADMAP_MODEL.md`, `notes/ROADMAP_INFRA.md`: planned work.
  `notes/ROADMAP_IDEAS.md`: ideas not on the agenda.
- `docs/` is out of date and will be replaced.

# Telemetry

## Selfplay

<p align="center">
  <img src="docs/images/selfplay_telemetry.JPG" width="750">
</p>

Live stats during self-play: moves/sec, leaf evals/sec, games/hour, cache
hit rate, PUCT stats, per-scenario results.

## Retrain Loop

<p align="center">
  <img src="docs/images/retrain_loop.JPG" width="750">
</p>

Retraining runs in its own process; self-play pauses only while it trains.

## MCTS Move Analysis

<p align="center">
  <img src="docs/images/gameviewer.JPG" width="750">
</p>

Post-hoc analysis via `analysis/review.py::GameViewer`: visit counts, policy prior vs
search distribution, Q values, PUCT contributions, entropy, KL divergence,
and Stockfish comparison.

## Lc0 Comparison

<p align="center">
  <img src="docs/images/lc0_compare.JPG" width="750">
</p>

Compare Xerces policy outputs against Leela Chess Zero. Summon during game
review with `Lc0 n nodes`.

## Deeper Stockfish Evaluation

<p align="center">
  <img src="docs/images/stockfish_eval.JPG" width="750">
</p>

Re-run Stockfish on any position during game review via `sf <depth>`.

# Setup

    pip install -r requirements.txt
    pip install -e . --no-deps

`pyfastchess` is a separate repo, built with `pip install -e .`.

# Quick Start

    python scripts/run_selfplay.py <run_tag>    # self-play + retrain loop
    python scripts/run_validation_only.py ...   # validation games only

Run configs live at `<selfplay_dir>/<run_tag>/config.yaml`.
