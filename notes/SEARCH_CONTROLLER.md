# Search Controller

A small causal temporal model that watches an MCTS search at fixed check-ins
and decides when to stop or extend. It runs inside pyfastchess's C++ search
(ONNX Runtime, CPU), so self-play never pauses for Python mid-search.
Python only reads `es_tripped` / `es_stop_reason`.

The rule params are documented at the `ctrl_*` params in
`pyfastchess/src/mcts.hpp`; config defaults live in `config.py`.

## Stop rules

Check-ins run every 100 root visits. No stop below `ctrl_min_stop`;
`sims_max` is rounded up to a check-in and held at `ctrl_min_stop` or more.

- **`ctrl`**: stability >= `ctrl_s_thresh` and quality >= `ctrl_q_thresh` on
  `ctrl_agree_consec` straight check-ins with the same leader.
- **`lock`**: exact visit dominance, leader N - runner-up N > sims_max -
  root N (at sims_max every non-tied lead counts; a tie goes to the
  tie-break).
- **Rejected lock**: a lock is rejected when D < `ctrl_ext_d_max` and
  quality < `ctrl_ext_q0` - max(0, |Q| - `ctrl_ext_absq0`) *
  `ctrl_ext_slope` (|Q|, D from the root's raw WDL). A rejected lock first
  tries a rebuild, then an extension, else it plays.
- **Rebuild**: on a rejected lock (or any lock with `ctrl_rebuild_lock`), if
  the tree has used no extension and the move has a rebuild left
  (`ctrl_ext_rebuilds`), the search stops with `rebuild`. Python calls
  `rebuild_root()`, which drops the tree and starts the move over at the same
  root with a fresh controller state and a fresh sims budget. The new tree
  starts on the priors cache as the first tree left it. A tree still running
  at `ctrl_rebuild_deadline` root visits (0 = no deadline), with no extension
  used and a rebuild left, rebuilds the same way.
- **Extension**: a rejected lock with no rebuild left and an extension left
  (`ctrl_ext_max` per move) raises sims_max by `ctrl_ext_sims`, restarts the
  `ctrl` streak, and drops the root's `pruning_factor` to `ctrl_ext_pruning`
  until the next move. With no extension left, the lock plays.
- Leader everywhere (`best()`, details, PV, check-in slots, lock): visits,
  then STM Q, then the visit-share EMA, then prior, then list order.
- Off on Stockfish's turns in vs-SF games. No tree reuse while it is on.
- `ctrl_enable` needs a loaded model. Every stop plays the leader. With it
  off, a search runs to `sims_max` ("full").

## Recovering the old stop rules

The controller is the only stop rule. The old tiered early stop (tier1
"runaway" / tier2 "two-horse race" on JSD check-ins), RSC robust selection
and the `qmm_gap_block` veto were removed after the controller took
validation to SF d16. Recover them only for an A/B backtest:

1. Check out pyfastchess `68562d3` and xerces `93b142a` (the last commits
   with the old rules), each on its own branch.
2. Rebuild pyfastchess: `pip install -e .` in the pyfastchess repo.
3. Run with `stop_rules: old` (or put `stop_rules: [ctrl, old]` in
   `sampleable` for a per-game A/B). That arm sets `ctrl_enable: false`,
   `es_check_every: 100`, `use_robust: true`, `qmm_gap_block: 0.05`.
4. Run configs need the `es_*` and `use_robust` keys back for that version
   to load them.

Switch back to the current commits and rebuild afterwards.

## Telemetry

- `tree.get_ctrl_summary()` per search: check-ins, ms inside check-ins,
  sims_max before extensions, `ext` (extensions used), first rejected
  leader, latest stab/qual, tied check-ins, and per rejected lock (leader,
  stab, qual, root STM Q, D). Rescore prints its controller table from this.
- `tree.rebuild_track()` per move: rebuilds used, the leader the first
  rebuild threw away, and the root visits of the dropped trees. Rescore
  splits stops into `rb ctrl` / `rb lock` for moves played after a rebuild.
- Lean game logs keep `ctrl_stab`, `ctrl_qual`, `ctrl_ext`, `ctrl_rej`.
- Selfplay trajectory collection is driven by `ctrl_data_probe`,
  `ctrl_data_sample`, `ctrl_data_keep`, and `ctrl_data_depth` (see
  `notes/CTRL_SELFPLAY_DATA.md`); recording follows the controller on xc0's
  moves rather than an all-or-nothing switch.

## Model: K5L6

- Width 128. Six causal dilated Conv1D blocks, kernel 5, dilations
  `[1, 1, 2, 2, 4, 4]`, receptive field 57 check-ins.
- Conv block: `x + silu(LayerNorm(conv(x)) * (1 + gamma) + beta)`, with
  FiLM gamma/beta from the root context (zero-init, starts as identity).
- Context encoder: `Linear(48 -> 128)` -> SiLU -> residual SwiGLU (h256).
- Step input: `Linear(64 -> 128)`.
- Pooling: latest token, running mean of all tokens, and the context.
- Head: `Linear(384 -> 128)` -> SiLU -> two sigmoid heads, stability and
  quality.
- Sizes differ only in per-check-in SwiGLU mixers: **M** (production) has
  h128 after blocks 2 and 4 (955k params); L has h256 after 2, 4 and 6.
- Inputs use fixed empirical scales (typical values about 0..1), then a
  learnable per-feature scale and bias folded into the first Linear at
  export. Board features clip at `[0, 2]`; check-in features at `[-2, 2]`,
  except check-in number and leader run, which clip at 8.

Production model: `controller_M_two_head_1024_noqmm.ctrl` (59-feature interim
model loaded by column name against the 64-feature `context48-v1/checkin64-v3`
layout), trained by `experimentation/train_controller.py`, exported by
`experimentation/export_controller.py` to a `.ctrl` dir (`init.onnx`,
`step.onnx`, `meta.json`, `parity.npz`).

## Inference

- **Init graph**, once per search at the first check-in: context -> p and
  each block's FiLM scale and beta.
- **Step graph**, once per check-in, per block: `window = cat(cache, h)`,
  `y = window[::d].reshape(1, -1) @ W`, new cache `window[1:]`, then the
  residual, then the mixer if present. About 28.5 KB of state per search.
- Keep tensors 2-D `(1, 128)` and use `v @ Wt` (a 1-D matvec is ~95 us per
  layer in ORT). ORT costs about 1.7 us per node.
- C++ runtime (`pyfastchess/src/controller.*`): one process-wide model,
  loaded by `pyfastchess.load_search_controller(dir)`, which validates
  `meta.json` (feature version, interval, feature names, heads). Per-tree
  `ControllerState` double-buffers the step state as zero-copy OrtValues.
- Cost: ~180 us per check-in on the worker thread, about 3-7 ms per move.

## Root context vector (48)

Built once per search from the expanded root. STM-POV.

| # | group | features |
|---|---|---|
| 1-4 | value | NN W, D, L; settled = 1 - WDL entropy / ln 3 |
| 5-12 | policy | effective move count, normalized entropy, top-5 raw priors, tactical prior mass (captures + checks) |
| 13-16 | game state | half-move clock, repetitions, full move number, last move a capture |
| 17-22 | mobility | legal moves, captures, checks, pawn pushes, king moves, in check |
| 23-32 | material | our and their P, N, B, R, Q |
| 33-41 | control | squares attacked by us / them / both, hanging pieces, attacked and defended material |
| 42-43 | king safety | share of each king ring attacked |
| 44-48 | pawns | average pawn depth, passed pawns, pawn tension |

Board features come from `Board.board_features()` (raw) and
`MCTSNode.search_context_features()` (scaled, reusing the root's move
counts and sharp tags). FEN-only starts give last capture and repetitions
0; HMC and full move come from the FEN counters.

## Check-in vector (64)

Built every check-in (`context48-v1/checkin64-v3`). STM-POV. Slots are the top 4 root children by visits.

- Progress: check-in number.
- Root value: backed-up W, D, L.
- Top-4 slots (slots 3-4 add an `exists` flag): visit share, recency share,
  visits since the last check-in, Q (W / n_done), Qema, child draw rate d
  (D / n_done), Qdelta_sign, raw prior, prior rank, is check, is capture.
- Leader stats: leader run, Q gap to slot 2, Q gap to best Q, Q - Qema,
  contender count (`lead_contenders`), Qema gap to best Qema, visit gap,
  leader changes, unique leaders.
- Visit distribution: entropy, effective visited moves, visited / legal,
  top-3 share, KL(visits || raw priors).

No budget features, so the controller generalizes beyond the sims schedule.
Linear gaps (Q1 - Q2, visit gap, Q - Qema) are kept on purpose.

## Selection value: Q + mch_lambda * MCH

PUCT's value term is `select_q = (W_sum + mch_lambda * M_sum - k * D) / n`:
the backed-up value plus the scaled backed-up mate closeness (MCH), with
contempt `k` on the draw mass. Both parts are white-POV in [-1, 1], flipped to
the side to move at selection. FPU uses the parent's `select_q` minus
`fpu_reduction`. Proven nodes back up exact values: +-1 WDL and +-1 MCH for
a mate, 0 MCH for a draw. Stored stats stay separate (Q = W / n,
mch = M / n); only selection adds them.

## Open questions

- **Synchronous check-ins.** Average cost is ~1% of the loop, but cache-hit
  bursts can push it toward 20% while they last. First step if it matters:
  a per-worker timer. Cheapest fix: trim the step graph (~200 nodes, about
  half of them constants).
- **Batching check-ins across trees** is not worth it: CPU batching gains
  little, and check-ins from one trajectory can never share a batch.
