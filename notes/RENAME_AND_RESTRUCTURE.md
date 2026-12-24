# Rename to xerces and restructure

Status: steps 1 to 5 and the pip swap done; see `RENAME_PROGRESS.md`. Written 2026-12-23.

Work happens on branch `pre-rename` in the worktree `repos\xerces`; selfplay stays on
`dev` in `repos\chessbot`. The pip swap waits until the end. Deletions need the
user's approval by name.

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

## Decisions made
- **License:** xerces becomes GPL-3.0, because the lc0 move tables come from GPL
  code. Their file headers stay.
- **`m13-7-8c8t-d256`** stays, with its no-gate variant `-ng`, which is what the
  `m137_8c8t` `player.pt` uses. Both load and run in PyTorch only, not selfplay.
- **Models** get one file per family and `PT_BUILDERS` goes away (step 3).

## New layout

```
src/xerces/
  __init__.py  config.py  layout.py  utils.py  console.py
  plot_utils.py  explore.py
  selfplay/        selfplay_runner  looper  mcts_utils  game_utils
                   request_router  ctrl_data  effort_scale
  lc0/             server  confirm  replay  utils  uci_tables
  inference/       infer_server  infer_ort_trt
  models/          registry  blocks  stems  franken  m13_7
  training/        muon  train_pytorch  retrain_worker  replay_buffer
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
- `pyproject.toml` finds packages under `src` by itself and has no script entry
  points, so only the name changes. Every new folder needs its `__init__.py`.
- `pip uninstall chessbot`, then `pip install -e .`
- Delete what is left of `src/chessbot` (only `__pycache__`) and any
  `src/chessbot.egg-info`. A leftover folder still imports as an empty package.
- Check: `import chessbot` fails, and `import xerces` points at `src/xerces`.

`D:\Data\chessbot_data` keeps its name. A blind find-and-replace would break it,
so only imports and the places above are changed.

### 2. Move the folders, one commit each
1. `lc0/`
2. `inference/`
3. `training/`
4. `analysis/`
5. `selfplay/`

`lc0/` goes first because it is small and shows whether the pattern feels right.
`model.py` stays put until step 3.

### 3. Split up model.py
`PT_BUILDERS` and `VARIANTS` list every model name twice, and all but the two
m13-7 names point at the same builder.

- `models/franken.py`: `build_pt_m137_franken` and its configs
- `models/m13_7.py`: `build_pt_expandy_swiglu`, its two configs, the xc0h stem
- `models/blocks.py`: the shared norms; `models/stems.py`: the xc0-bpa stem and
  the spatial planes both stems use
- `models/registry.py`: `build_model(name)`, which finds the family holding that
  name and builds it

```python
model = PT_BUILDERS[name](VARIANTS[name])   # before
model = build_model(name)                   # after
```

- A new variant is one config in its family's file. A new kind of model is one
  new file. Retiring a family is deleting its file.
- Model names do not change: checkpoints store them as `arch`.
- A duplicate name raises an error when the registry loads.
- Callers to update: `train_pytorch.py` (3 places), `pretrain_v2.py`,
  `pretrain_v2_wsd_swa_experiment.py` if it is kept, `adam_snr_check.py`,
  `model_variant_speed_test_pt.py` and `convert_ckpt_mha_to_sdpa.py`.
- Two commits: move the code first, then switch the callers.
- Check: old and new code give identical outputs on real checkpoints
  (`m137_4g10t_d256s` and both `m137_8c8t` files), and every config builds with
  the same parameter names and shapes. `trainer.pt` and `swa_state.pt` load too.
- The checkpoints in both lineages store only torch and standard types, so moving
  the model code cannot break them.

### 4. Merge xerces_training
It lives at `D:\repos\xerces_training` and is still needed: `lc0_utils.py`
imports it, so lc0 play and the lc0 server depend on it.

- Its work is committed locally (`4cc98e9`) but not pushed. Push it before
  archiving the GitHub repo.
- Move in:
  - `uci_to_idx.py` -> `xerces/lc0/uci_tables.py`, header kept
  - `uci_to_xerces_index` and its three small helpers -> `xerces/lc0/utils.py`
- Update `distill_opening_book.py`, `migrate_game_logs_mp.py` and the archived
  `test_lc0_xc0_maps.py`.
- Leave behind the tfrecord-era code: `chunkparser`, `shufflebuffer`,
  `jsonparser`, `pretrain`, the rest of `parse_utils`, and `train_model.py`.
- Set the license to GPL-3.0 in `pyproject.toml` and add the `LICENSE` file.
- Check that old and new tables match on all 4 x 1858 entries.
- `pip uninstall xerces_training`, then archive its GitHub repo. Archiving keeps
  the history; deleting does not.

### 5. Update code outside the repo
One edit, once every module is in its final place. Until then playxerces and
`scratch/explore.py` do not run.

| File | Imports |
|---|---|
| `playxerces/xerces_engine.py` | config, infer_ort_trt, mcts_utils |
| `playxerces/games.py` | `PX_DIR` |
| `scratch/explore.py` | explore, layout, plot_utils, rescore, review |

- `playxerces` has no git repo. Run `git init` there first so the edit can be
  undone.
- The other `scratch/` scripts and `pyfastchess` do not import chessbot.
- Check: `scratch/explore.py` imports, and playxerces plays a move on CPU.

### 6. Rename the repo and folder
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
  - Spyder: `save_dir` in `~/.spyder-py3/config/spyder.ini` points into the repo.
    Check its working directory and PYTHONPATH too
  - Any desktop or taskbar shortcuts. `playxerces` has no launcher files
  - Claude's memory: copy `C--Users-bryan-repos-chessbot` to
    `C--Users-bryan-repos-xerces` under `~/.claude/projects/`

### 7. Docs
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
- Plain text search for `chessbot.` and `-m chessbot` in `src`, `scripts` and
  `tests`, for names inside strings. After a folder move, search for the old
  `xerces.<module>` paths the same way. Today the only hits are three usage lines
  in `experimentation/`.

Before selfplay starts for real, with GPU permission: one TRT build and a short
selfplay run through one retrain.

## Saved data
Sampled the current run's buffers and models, `m137_8c8t` game logs, pretrain
shards, controller collections and the SF cache. The only package class stored in
any of them is `SfEval`, in controller data. Its loader matches on the class name,
not the module path, so it survives the rename. The other loaders hit plain data.

Correction, 2026-12-24: the sample missed `staging/lc0_backlog.pkl`, which stores
`GameSpec` and `Config` by module path. It crashed the first start on the new code.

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

---

## Review Feedback (Gemini, 2026-12-23)

All five points are folded into the plan above. Step numbers below are the old order.

Overall: very strong, disciplined plan. Bottom-up move order (`lc0` -> `inference` -> `training` -> `analysis` -> `selfplay`), empty `__init__.py`s, AST check for in-function imports, and the `SfEval` pickle audit are all spot-on.

A few catches to tighten before starting:

1. **Defer Step 2 (`playxerces` + `scratch/`) until after Step 3 (or 4).**
   - Updating external repos in Step 2 and then again in Step 3 is duplicate work. Doing them once after all folders have settled is cleaner.
   - Also update the Step 2 table: `scratch/explore_lifetime.py` and `scratch/explore_migrated.py` were deleted; check `scratch/wsd_experiment_watch.py` and `scratch/elo_ladder_watch.py` for any `chessbot` imports instead.
2. **Grep for string-based module paths (not just AST imports).**
   - `unittest.mock.patch("chessbot....")`, `monkeypatch.setattr("chessbot....")`, `importlib.import_module(...)`, and subprocess `-m chessbot...` calls will slip past an AST import checker. Add a plain grep for `chessbot.` across `src/`, `scripts/`, and `tests/` after Step 1 and Step 3.
3. **Check `pyproject.toml` package discovery + entry points.**
   - Verify `[tool.setuptools.packages.find]` / `include` and any `[project.scripts]` entries are updated from `chessbot` to `xerces` before running `pip install -e .` (otherwise `pip` can install an empty package).
4. **Step 4 (`model.py` split) callers & checkpoint load test.**
   - Remember to update `scripts/train/pretrain_v2.py` (and `pretrain_v2_wsd_swa_experiment.py` if still kept) when retiring `PT_BUILDERS` / `VARIANTS`.
   - Confirm in the Step 4 parity test that `player.pt` / `trainer.pt` / `swa_state.pt` (which store plain state dicts, not pickled `nn.Module`s) load cleanly with zero module-path coupling.
5. **Step 6 (folder rename) extra Windows paths to check.**
   - Check Spyder's PYTHONPATH / working directory and any `playxerces` `.bat` / shortcut launchers in addition to `xerces_prompt.bat` and `.claude/settings.local.json`.
   - Keep `D:\Data\chessbot_data` untouched as planned (good callout).
