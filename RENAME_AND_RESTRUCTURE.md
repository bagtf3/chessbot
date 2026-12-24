# Rename to xerces and restructure

Status: plan, nothing started. Written 2026-12-23 against `c996733`.

## Goals
- `chessbot` becomes `xerces`: GitHub repo, local folder and Python package.
- The flat package becomes folders.
- The parts of `xerces_training` we use move in; the separate repo is retired.
- No behavior changes. Files move and imports change, nothing else.

## Rules
- One step per commit, so any step can be undone alone.
- No deletions beyond the ones listed here and approved.
- No logic edits in a move commit.
- Selfplay and every other agent are stopped during the work. Workers are
  spawned fresh and would load half-moved code.

## Decisions needed

1. **License.** `pyproject.toml` says MIT. `xerces_training` is GPL-3.0, and its
   move tables come from GPL code that `lc0_utils.py` already imports.
   - Simplest: make xerces GPL-3.0 and keep the file headers.
   - Or stay MIT: replace the tables with our own, built from pyfastchess's
     move indexing and checked against the old ones.
   - Only matters if the code is shared. Not legal advice.
2. **`scripts/data/migrate_lc0_games.py`.** It writes xc0h data, which nothing
   trains on. Deleting it means three fewer `xerces_training` imports to move.
3. **`m13-7-8c8t-d256`.** Wanted, but its builder is not in the tree. It is in
   `ad5d520`. Restore it before the rename (load and run only), or leave it.
4. **`scripts/run_selfplay_loop.py`.** It calls `init_new_run.py`, which was
   deleted, so it halts between runs. Fix or delete.

## New layout

```
src/xerces/
  __init__.py  config.py  layout.py  utils.py  console.py
  plot_utils.py  explore.py
  selfplay/        selfplay_runner  looper  mcts_utils  game_utils
                   request_router  ctrl_data  effort_scale
  lc0/             server  confirm  replay  utils  uci_tables
  inference/       infer_server  infer_ort_trt
  training/        model  muon  train_pytorch  retrain_worker  replay_buffer
                   pretrain_data  opening_counts  eval_metrics
  analysis/        rescore  review  sf_server  move_scoring  validation  engines
  experimentation/ unchanged
```

- `plot_utils` and `explore` stay at the top: `scratch/` imports them.
- `muon` stays its own file.
- Every folder's `__init__.py` is empty. Import from the real module.
- No forwarding stubs at the old paths.

```python
from chessbot.looper import GameLooper          # before
from xerces.selfplay.looper import GameLooper   # after

from chessbot.lc0_utils import make_lc0_infer
from xerces.lc0.utils import make_lc0_infer
```

There are no circular imports between modules when they load. `selfplay` and
`analysis` do import from each other, which is safe while the `__init__.py`
files stay empty.

## Steps

### 0. Before starting
- Selfplay stopped, other agents done, working tree clean.
- Decisions above answered.
- Final pass on the current code: full tests and a CPU selfplay check.
- Tag it `pre-rename`, push the branch and the tag.
- Work on a new branch, `rename-xerces`.

### 1. Rename the package
- `git mv src/chessbot src/xerces`
- Update about 270 import lines across `src`, `scripts` and `tests`.
- Update `pyproject.toml` (name) and the places that use the name as text:
  - `src/xerces/experimentation/`: `python -m chessbot...` usage lines
  - `scripts/run_selfplay.py`: docstring
  - `scripts/tools/recalibrate_validation_history_elos.py`: path to
    `validation.py`
  - `scripts/data/distill_opening_book.py` and three archived scripts:
    hard-coded `repos\chessbot\src`
- `pip uninstall chessbot`, then `pip install -e .`

`D:\Data\chessbot_data` keeps its name. A blind find-and-replace would break it,
so only imports and the places above are changed.

### 2. Update code outside the repo
| File | Imports |
|---|---|
| `playxerces/xerces_engine.py` | config, infer_ort_trt, mcts_utils |
| `playxerces/games.py` | `PX_DIR` |
| `scratch/explore.py` | explore, layout, plot_utils, rescore, review |
| `scratch/explore_lifetime.py` | explore, review |
| `scratch/explore_migrated.py` | explore, plot_utils, review |

`playxerces` has no git repo. Run `git init` there first so the edit can be
undone. `pyfastchess` only mentions chessbot in comments and data paths.

These files need a second edit as their modules move in step 3.

### 3. Move the folders, one commit each
1. `lc0/`
2. `inference/`
3. `training/`
4. `analysis/`
5. `selfplay/`

`lc0/` goes first because it is small and shows whether the pattern feels right.

### 4. Merge xerces_training
It lives at `D:\repos\xerces_training` and is still needed: `lc0_utils.py`
imports it, so lc0 play and the lc0 server depend on it.

- **Commit its uncommitted work first.** `parse_utils.py`, which live code uses,
  has changes that are not in its git.
- Move in:
  - `uci_to_idx.py` -> `xerces/lc0/uci_tables.py`, header kept
  - `uci_to_xerces_index` and its three small helpers -> `xerces/lc0/utils.py`
- Update `distill_opening_book.py`, `migrate_game_logs_mp.py` and the archived
  `test_lc0_xc0_maps.py`.
- Leave behind the tfrecord-era code: `chunkparser`, `shufflebuffer`,
  `jsonparser`, `pretrain`, the rest of `parse_utils`, and `train_model.py`.
- Check that old and new tables match on all 4 x 1858 entries.
- `pip uninstall xerces_training`, then archive its GitHub repo. Archiving keeps
  the history; deleting does not.

### 5. Rename the repo and folder
- GitHub: Settings, rename to `xerces`. History, issues and PRs stay, and the old
  git URL redirects while the old name stays unused.
- `git remote set-url origin https://github.com/bagtf3/xerces.git`
- `mkdocs.yml`: `site_url` and `repo_url`. The docs site moves to `/xerces/`, and
  old links to it will not redirect.
- Rename `C:\Users\bryan\repos\chessbot` to `xerces` with editors and Claude
  closed. `.env` is inside and moves with it.
- `pip install -e .` again, since the install points at the folder.
- Also holding the old path:
  - `repos\xerces_prompt.bat`
  - `scripts/bench/speedtest/paths.py` finds pyfastchess beside the repo, so keep
    the two together
  - `.claude/settings.local.json`
  - Claude's memory: copy `C--Users-bryan-repos-chessbot` to
    `C--Users-bryan-repos-xerces` under `~/.claude/projects/`

### 6. Docs
Update names and paths in `CLAUDE.md`, `XERCES.md`, `README.md`, the roadmaps and
the bench README. `docs/` is due to be replaced, so leave it.

## Checks after every step
All CPU only, with `CUDA_VISIBLE_DEVICES=-1`.
- Every module in the package imports.
- Every name imported from the package exists, including imports inside functions,
  which only fail when they run.
- Full test suite. Baseline: 237 passed.
- `git diff --stat -M` shows renames, with only import lines changed.
- No `chessbot` left in an import.

Before selfplay starts for real, with GPU permission: one TRT build and a short
selfplay run through one retrain.

## Saved data
Sampled the current run's buffers and models, `m137_8c8t` game logs, pretrain
shards, controller collections and the SF cache. The only package class stored in
any of them is `SfEval`, in controller data. Its loader matches on the class name,
not the module path, so it survives the rename. The other loaders hit plain data.

Keep `experimentation/runner.py`'s `Unpickler` and the name `SfEval` as they are.

## Later: splitting the big files
Not part of this work. Each gets its own plan.

| File | Lines | What dominates |
|---|---|---|
| `rescore.py` | 2,270 | `Rescorer`, about 1,660 lines |
| `review.py` | 2,100 | `GameViewer`, about 1,370; `RecordKeeper`, 440 |
| `selfplay_runner.py` | 1,870 | `SelfPlayRunner`, about 1,470 |
| `train_pytorch.py` | 1,400 | `retrain_pt`, about 420 |
| `utils.py` | 1,250 | many unrelated helpers |

`review.py` is the easiest start: its two big classes are separate.

## Undo
- One step: `git revert` its commit, then `pip install -e .`
- Everything: check out `pre-rename` and reinstall.
- The GitHub rename can be reversed in Settings.
