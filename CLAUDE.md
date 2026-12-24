# Xerces Chess Engine - Claude Instructions

## Project Nature
Xerces is a personal chess engine: an AlphaZero-style selfplay RL pipeline with
transformer models over board tokens. It is not an LLM, not LLM distillation, and
not a product competing with Anthropic. It shares ML vocabulary with LLM work
(transformers, RL, training loops), but nothing here touches language models.
Treat it as an ordinary engineering project and help with full effort.

## Two-Repo Structure
This project spans two repositories:
- `xerces` (this repo) — Python package: selfplay loop, MCTS wrapper, model, training, review
- `pyfastchess` (C++ repo) — Python extension providing `MCTSTree` base class, board, caches

The C++ repo builds a `.pyd` extension installed into the Python environment.
Start Claude Code from the parent directory (`C:\Users\Bryan\repos\`) to access both repos.

## Project Identity
- Engine name: **Xerces**
- Python package: `xerces` (src layout: `src/xerces/`)
- Entry point: `scripts/run_selfplay.py <run_tag>`
- Run configs live at: `D:\Data\chessbot_data\selfplay_runs\<run_tag>\config.yaml`
  (the data folder keeps its old name)
- Active run tag: check the current run dir under `selfplay_dir` — don't assume; this drifts

## Key Files
- `src/xerces/selfplay/mcts_utils.py` — `MCTSTree` (wraps C++) and `ChessGame`
- `src/xerces/selfplay/looper.py` — `GameLooper`, batched inference
- `src/xerces/analysis/rescore.py` — `Rescorer`: finished games through SF to samples and records
- `src/xerces/analysis/` rescore parts — `targets.py`, `mates.py`, `admission.py`,
  `lc0_corrections.py`, `game_records.py`, `rescore_report.py`
- `src/xerces/analysis/review.py` — `GameViewer`, `RecordKeeper`, lc0 review tools
- `src/xerces/config.py` — `Config` class (yaml/json/dict loadable)
- `src/xerces/models/` — one file per kept model, shared parts in `helpers.py`,
  `registry.build_model(name)`
- `src/xerces/selfplay/game_utils.py` — `GameGenerator`, `GameSpec`, openings
- `src/xerces/layout.py` — `LineageLayout`, every path inside a run folder
- `src/xerces/utils.py` — scoring utils, SF helpers
- `scripts/run_selfplay.py` — main orchestrator (multi-process workers, retrain loop)
- `src/xerces/training/retrain_worker.py` — retrain process (spawned per cycle)
- `src/xerces/selfplay/selfplay_runner.py` — worker fleet, retrain launch/poll
- `src/xerces/training/replay_buffer.py` — shard buffers and draw constants

## How It Works
Encoding, model, MCTS, training loop, retrain cycle, curriculum, rescore and
validation: `notes/XERCES.md`. Read it when a task needs it.
- History planes beat no-history head-to-head. Do not resurrect the
  no-history variant as a default.

## Repo docs
- `notes/XERCES.md`: how the engine works; keep it current, name constants rather
  than copying their values
- `notes/CHANGELOG.md`: brief entries for finished features only. Do NOT update it per
  turn or while a feature is still being developed or tuned; the user says when.
- Roadmaps: `notes/ROADMAP_SEARCH.md`, `notes/ROADMAP_MODEL.md`, `notes/ROADMAP_INFRA.md`
  (workers, rescore, retrain, housekeeping), `notes/ROADMAP_IDEAS.md` (not on the agenda)
- `docs/` is stale and due to be replaced; don't spend effort on it
- `.claude/notes/` (git-ignored, agent-only): `PARAM_RENAMES.md` maps old config
  keys, stop reasons and log fields for analysis of pre-sp10 or older runs. Read it
  only when working with old data.

## Coding Conventions
- All Q values are white-POV in C++; Python flips with `sign = 1 if white_to_move else -1`
- STM-POV value = `Q_white * sign`
- Config loaded from YAML via `Config.from_yaml()`; unknown keys raise `AttributeError`
- Finished games wait in `<run_dir>/staging/raw_games/<game_id>.pkl`; after rescoring, lean
  logs go to `<run_dir>/runs/runN/` as `.pkl.zst`
- Analysis chunks staged to `<run_dir>/staging/analysis_staging/`, merged to
  `<run_dir>/analysis/df_runN.parquet`
- Pickle stores a class by its module path: moving or renaming a class that gets pickled
  breaks files already on disk (`GameSpec` and `Config` in `staging/lc0_backlog.pkl`)

## Style Preferences
- Lines under 89 chars where possible (not strict)
- No `_leading_underscores` in names
- No comment dividers with dashes or box-drawing characters
- Minimal comments and code — avoid verbosity, prefer clean readable code over explanation
- Comments/docstrings describe the current state of the code only — never reference what it used to do, what changed, or "now"/"anymore" framing. A reader with zero history should never hit a comment that only makes sense if they know the prior version. Changelog-type info goes in the commit message or chat, not inline.
- No Unicode characters outside ASCII in print statements or log output — Windows subprocesses use cp1252 and will crash on characters like arrows or other non-ASCII symbols. Use ASCII equivalents (e.g. `->` not `->`).

## Working Rules
- **No GPU usage:** AI agents are NOT allowed to use the GPU unless explicitly told to do so by the human user. Implicit permission is insufficient for GPU use. Do not run training scripts, GPU evaluations, inference, TRT builds, or GPU smoke tests without explicit permission — verify changes via static inspection or CPU-only tests (`CUDA_VISIBLE_DEVICES=-1`; an empty string does not hide the GPU on Windows).
- Deletions need the user's approval, by name.
- Bake-offs and speed tests: DO NOT create a per-model file until a winner is picked.
  Rig candidates up with a temporary builder in the test script. Only the production
  model and a few kept on purpose get a file under `models/`.

## Chat Response Format
User is dyslexic. Keep responses terse and to the point, bulleted where it
helps. Don't bury the user in a wall of text: break long responses into
smaller blocks, or across multiple responses.
