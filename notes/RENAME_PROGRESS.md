# Rename and restructure: progress

Written 2026-12-24 for reviewers. The plan is `RENAME_AND_RESTRUCTURE.md`, next to
this file. This one says what is done and where the work differs from the plan.

## Where to look
- Folder: `C:\Users\bryan\repos\xerces`, a git worktree on branch `pre-rename`.
  Local only, nothing pushed.
- `C:\Users\bryan\repos\chessbot` is on `dev` and runs live selfplay. Do not edit it
  or change the Python environment.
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
| Extra | `efe028c` | `retrain_sim.py` deleted |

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
- **Step 4 also copies the `LICENSE` file.** `xerces_training` itself was only read.

## Deleted, all approved by the user
- `src/xerces/model.py`, and with it 14 speed test variants, the gated
  `m13-7-8c8t-d256`, the smart gate, the RMS / L1 / L1.5 norms, the hotspot monitors
  and the block types no kept model uses
- `experimentation/retrain_sim.py` and the 8 model files it wrote. Its result
  tables are kept.
- `scripts/tools/convert_ckpt_mha_to_sdpa.py`, a one-off for a model type that was
  removed before this work

Side effect: `m137_8c8t`'s `pretrain.pt` is a gated model, so the new code cannot
load it. Its `player.pt` loads, also with strict on: the model drops the 30 old
gate-monitor averages the file still carries.

## Checks
CPU only. Both `chessbot` and `xerces_training` were blocked from importing, so a
missed import fails instead of quietly loading the old code.
- 237 tests pass, as they did before the work started.
- Every module imports, and every name imported from the package exists.
- Steps 1 and 2: same files, classes, functions and line counts before and after.
- Step 3, old code against new:
  - live and tiny models: same parameter names and order, fresh weights, outputs,
    gradients, and weights after a step
  - real checkpoints (live player and trainer, `m137_8c8t` player, `wsd_swa_exp1`
    player): identical outputs
  - live model's ONNX export: identical graph
- Step 4: all 7,432 table entries match, and the move mapping matches on 228,456 moves.

**Not checked yet:** anything on the GPU, a TRT build, real selfplay, or a real
retrain from this branch.

## Known leftovers
- `tests/test_ply_log.py`: one test failed once in step 2. It plays random moves and
  a game can end by checkmate before the ply it expects. That is the likely cause,
  not a proven one. The random seed is now fixed.
- The `GATE_*` constants in `training/train_pytorch.py` were kept for `retrain_sim`
  and have no user left.
- `refactor/inventory_before.txt` lists the MD files at their old paths.
- `xerces_training` has one unpushed commit (`4cc98e9`). Code not copied:
  `chunkparser`, `shufflebuffer`, `jsonparser`, `pretrain`, `train_model`, the rest
  of `parse_utils`, and `test_lc0_remap.py`.

## Next
1. Step 5: point `playxerces` and `scratch/explore.py` at the new paths.
2. Switch: stop selfplay, swap the `pip` install, then one TRT build and one retrain
   on the GPU, with the user's permission.
3. Step 6: rename the GitHub repo and the folder. This worktree already uses the name
   `repos\xerces`, so it has to move first. Copy `.env` and `.claude/` over: git does
   not track them.
4. Step 7: final docs pass.
