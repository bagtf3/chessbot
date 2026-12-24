# Rename and restructure: progress

Last updated 2026-12-24, after the switch to the new code. The plan is
`RENAME_AND_RESTRUCTURE.md`, next to this file. This one says what is done and where
the work differs from the plan.

**Status:** steps 1 to 5 are done. Live selfplay runs from this folder on the `xerces`
package. The first full retrain on the new code has not been confirmed yet.

## Where to look
- Folder: `C:\Users\bryan\repos\xerces`, a git worktree on branch `pre-rename`.
  Local only, nothing pushed. **Live selfplay runs from here:** each retrain loads its
  code from disk, so do not edit `.py` files while it is up.
- `C:\Users\bryan\repos\chessbot` is on `dev` with the old code. Nothing runs from it,
  but its `.git` holds the history of both folders. Do not delete it.
- `C:\Users\bryan\repos\pyfastchess` is on its own `pre-rename` branch, one commit
  ahead of `dev`.
- Everything on the branch: `git log --oneline dev..pre-rename`
- One commit: `git show -M <hash>` (`-M` shows moves as renames)

## Done

| Step | Commits | Result |
|---|---|---|
| Before | `8c31d61` | `refactor/inventory_before.txt`: every file, class and function |
| 1. Rename package | `c0f3421` | `chessbot` -> `xerces`, 257 imports |
| 2. Folders | `8f534a5` `4a21a20` `c4d2603` `38fc3e1` `e944867` | `lc0/`, `inference/`, `training/`, `analysis/`, `selfplay/` |
| 3. Split `model.py` | `b9df289` | `models/`: helpers, one file per kept model, registry |
| 4. `xerces_training` | `2041c6e` | lc0 move tables copied in, GPL-3.0 license |
| 5. Outside code | not in git | `playxerces` (2 files) and `scratch/explore.py`, import lines only |
| Switch | not in git | `chessbot` uninstalled, `xerces` installed from this folder |

Not in the plan:

| Commits | Result |
|---|---|
| `efe028c` `605bf7b` `0f73e79` | `retrain_sim.py` and two one-off scripts deleted |
| `978d292` | From review: the `_ng` model loads its player with strict on, and its compositional piece embedding init is back |
| `1fdf71a`, pyfastchess `1434aad` | SEARCH log rearranged; `proven` counted apart from `terminal` |

Smaller commits: `8a70d83` (comments no longer point at temporary MD files),
`6257f6e` (`XERCES.md` brought up to date), and merges of `dev`.

## Where it differs from the plan
- **Worktree instead of stopping selfplay.** The plan had selfplay down the whole
  time. The worktree keeps it running, so the `pip` swap moves to the end.
- **`pre-rename` is the working branch,** not a tag. `dev` is the clean point to go
  back to.
- **MD files moved to `notes/`.** `CLAUDE.md` and `README.md` stay at the top.
- **Step 3 is a rewrite, not a move.** This is the part to review hardest.
  - Planned: one file per model family, all 18 configs kept.
  - Done: one tidy file per kept model, with shared parts in `helpers.py`.
  - Kept: `m137_4g10t_d256s` (live), `m13-7-8c8t-d256-ng` (the `m137_8c8t` player)
    and `m137s_2g4t_d64` (tiny, for trainer tests).
  - Why: the other variants came from speed tests and have no checkpoints, and the
    smart gate is dead.
  - Names in configs and checkpoints are unchanged. The registry maps name to model.
  - New rule: a bake-off candidate gets no file under `models/` until it wins.
- **No `git init` in `playxerces`.** The user ruled it out of scope.
- **Step 4 also copies the `LICENSE` file.** `xerces_training` itself was only read.

## Problem found at the switch
The first start crashed on `staging/lc0_backlog.pkl`: pickle stores a class by its module
path, and that file named `chessbot.config` and `chessbot.game_utils`. The plan's survey
of saved data had missed it, and the checks covered code imports only.
- Fix: the file was rewritten with the new names. All 22 probes match field by field.
- The live run's other pickles under 300 MB were searched. Only the controller shards name
  the old package, and their loader finds that class by name. Those shards and one file
  from each controller collection were test-read.
- Older data outside the live run was not fully searched.
- The backlog is saved as plain dicts, so it no longer depends on module paths. Code from
  before that change cannot read it.

## Deleted, all approved by the user
- `src/xerces/model.py`, and with it 14 speed test variants, the gated
  `m13-7-8c8t-d256`, the smart gate, the RMS / L1 / L1.5 norms, the hotspot monitors
  and the block types no kept model uses
- `experimentation/retrain_sim.py` and the 8 model files it wrote. Its result
  tables are kept.
- `scripts/tools/convert_ckpt_mha_to_sdpa.py`, a one-off for a model type that was
  removed before this work
- `scripts/tools/recalibrate_validation_history_elos.py`, a one-off hard-coded to 15 old
  runs that are no longer on disk
- Four old backups on `D:`, about 1.1 GB, that no code pointed at

Side effect: `m137_8c8t`'s `pretrain.pt` is a gated model, so the new code cannot
load it. Its `player.pt` loads, also with strict on: the model drops the 30 old
gate-monitor averages the file still carries.

## Checks
CPU only, up to the switch. Both `chessbot` and `xerces_training` were blocked from
importing, so a missed import fails instead of quietly loading the old code.
- Last full run: 237 tests here and 132 in pyfastchess, all passing.
- Every module imports, and every name imported from the package exists.
- Steps 1 and 2: same files, classes, functions and line counts before and after.
- Step 3, old code against new:
  - live and tiny models: same parameter names and order, fresh weights, outputs,
    gradients, and weights after a step
  - real checkpoints (live player and trainer, `m137_8c8t` player, `wsd_swa_exp1`
    player): identical outputs
  - live model's ONNX export: identical graph
- Step 4: all 7,432 table entries match, and the move mapping matches on 228,456 moves.
- `proven` counter: with sticky bounds on, its split adds up to the old build's terminal
  total in three test positions; with sticky bounds off it stays at 0.

On the live run: the TRT engine built, the inference server came up and workers started.

First full retrain (epoch 8, 2026-12-24): report printed, new engine built, workers resumed.

**Not confirmed yet:** `playxerces` has not been started, only its imports checked.

## Known leftovers
- `tests/test_ply_log.py`: one test failed once in step 2. It plays random moves and
  a game can end by checkmate before the ply it expects. That is the likely cause,
  not a proven one. The random seed is now fixed.
- `refactor/inventory_before.txt` lists the MD files at their old paths.
- `xerces_training` has one unpushed commit (`4cc98e9`). Code not copied:
  `chunkparser`, `shufflebuffer`, `jsonparser`, `pretrain`, `train_model`, the rest
  of `parse_utils`, and `test_lc0_remap.py`.

## Next
1. DONE: one full retrain on the renamed code.
2. DONE: `retrain-cleanup` (retrain cleanup, rescore split) merged into `pre-rename`. CPU
   tested only; its first live retrain is still to come.
3. Merge `pre-rename` into `dev` in both repos.
4. Step 6: rename the GitHub repo, then let the main repo take over the `repos\xerces`
   name with selfplay down. `.claude/` has to be carried over; git does not track it.
5. Step 7: docs. In progress.
