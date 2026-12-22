# Roadmap: Search

Planned and candidate work on MCTS, the search controller, the C++ search
and its performance.

## Search controller

Current design: `SEARCH_CONTROLLER.md`.

- **Retrain the controller on live self-play (top priority).** Required, not
  optional: it learned on one network's searches, and its stability and
  quality reads drift as the network changes. Retrain on `ctrl_record` data
  regularly so it stays in sync.
  - The current controller was trained on m137_8c8t. On the new model, 40%
    of validation moves run every extension at quality ~0.
  - Live data capture: `ctrl_record` keeps every check-in or none. Sample
    ~20% of positions during play, and downsample to ~10% by usefulness in
    rescore.
  - Missing from `ctrl_record`: the per-child N/Q that `collector.py` logs.
  - Stability labels need the search continued past the controller's stop,
    so sampled plies need a forced longer search, which costs throughput.
  - Quality labels need SF evals of each check-in leader (SFServer).
  - The Qmm check-in slots (slot 5 = Q, `lead[4]` = 0) go with the retrain:
    bump `CTRL_FEATURE_VERSION`.

Incremental tuning:
- **Extension A/B.** Sample `ctrl_ext_max` 0 vs 2 on the same scenarios to
  measure what extensions are worth directly, not only through the
  changed-vs-rejected pair.
- **`ctrl_ext_q0` sweep.** Most uncaught blunders are plain locks. Try 0.7 /
  0.8 / 0.9 as a sampleable to see how many a higher bar catches, and at
  what sims cost.
- **Is the quality head blind to lock blunders?** Use `ctrl_qual` and
  `ctrl_rej` from the lean logs: if blunder locks sit just above the bar,
  raising it helps; if they read 0.95+, only retraining does.

## Cache as a transposition table: RESOLVED

- W/D/L: built and swept (`update_cache_wdl_every` 0 vs 100, ~17k games),
  a dead heat on TSL, CPL and sims; removed.
- Priors: live as the cache priors override (`cache_priors_start`), with
  check-ins at S, 2S, 4S and then on a widening schedule, and a top-1
  disagree gate.

## MateLock++: mate scout + MateLock + sticky bounds

| Part | Job |
|---|---|
| Scout | finds forcing mates past the tree's edge, from new leaves |
| MateLock (`must_visit` + `performance_penalty`, exists) | stress-tests a mate: can we force the game there from root, or can the opponent avoid it |
| Sticky bounds | lock in proven results as MateLock peppers the PV |

**Sticky bounds: DONE** (`sticky_bounds`)
- `lo` / `hi` white-POV bounds in {-1, 0, +1} plus `end_plies` and the
  proving move; proven when `lo == hi`.
- Backup: a proven win among the children proves the parent (shortest +
  1); every child lost proves a loss (longest + 1); otherwise tighten.
- A proven node below the root is an exact leaf: it backs up its result
  and never reaches the network. The root always gets its network eval.
- Proofs live in MateTT (pyfastchess `mate_tt`): a fixed 2-way table keyed
  by position and history (`proof_sig`). It survives priors-cache clears; a
  disproof never evicts a proof, and a weaker bound never overwrites one.
- Bounds are tracked with sticky off too; sticky only decides whether they
  are used.

**Scout: DONE, live** in selfplay and validation (`scout_plies` 32; the
C++ and `config.py` defaults of 0 leave it off)
- Fires once on a fresh leaf whose parent's backed-up |mch| is at least
  `scout_mch_gate` (selfplay 0.12, validation 0.10; 0 = every leaf). The
  root always qualifies. The leaf's own NN mch is not checked.
- Per-call time cap from `scout_limits.time`, in microseconds (selfplay 60,
  validation 70).
- Validation (256 games vs SF d15): of 307 plies where xc0 had a mate, 269
  proven at the root; every mate in 1-5 proven; no false proofs.
- No-NN proof search, `scout_plies` deep, full width (checks, then
  captures, then quiet moves; checks only on the last ply), both
  directions, iterative deepening. Caps per call: time (us) and nodes.
- Completed disproofs are stored in MateTT, so a position is not
  re-scouted to a depth already disproved.
- Respects repetitions and the fifty-move rule. Every proof in the tests
  is checked by brute force in python-chess; 0 unsound proofs on 1766
  no-mate plies.
- A proof makes the leaf a pseudo-terminal and triggers MateLock like a
  real terminal.
- Cost: each scout costs about 15 leaves of collection time (about 50 us).
  Scouting 2 / 5 / 10% of leaves slowed CPU leaf collection 1.25 / 1.7 /
  2.4x in the bench, so the gate is what keeps it affordable.
- Scout calls, mates found and us per call show in the loop stats.

**Move time**
- Proven win plays the shortest proof, proven loss the longest: DONE.
- Root proven: stop early. Not done.
- xc0 proven mate distance is logged per ply (`xc0_mate_distance`) and
  merged with SF's in rescore: DONE.
- `naive_loser`: when lost, play normal MCTS until the mate is under a
  threshold distance, to avoid sac-everything survival lines.

**Still to do**
- Mandatory adjudication: when either side proves a mate, stop the game and
  generate synthetic data that plays the mate out (follow `proof_move` node
  to node, or through MateTT). More throughput and more MCH data. The hook
  goes in `mcts_utils.py` after `best()` returns `"proven"`, next to the
  resign and max-length logic. Undecided: how adjudicated games count in
  stats, controller data and validation games against SF.
- Training targets for proven plies: value 1/0/0 and a point-mass policy,
  tagged so the pipeline accepts a missing visit distribution.
- Scout trigger beyond parent backed-up |mch|: `scout_leaf` currently checks
  only the parent's backed-up |mch|, missing quiet moves that walk into a mate
  the net doesn't smell. Consider gating on `max(parent |mch|, leaf NN |mch|)`
  or scouting top-K root children.
- Per-game scout counts in the game logs (loop stats only today).
- Scout depth finishing at high |mch|. Selfplay telemetry: ~27k scouts/min,
  5.3% hits, ~70 us average, right at the time cap, so many calls likely time
  out mid-depth and lose that depth's work. Idea: when the parent's |mch| is
  at or above `scout_finish_gate`, a scout that hits its time cap finishes the
  current depth instead of quitting.
  - Two deadlines: soft (`time_us`, checked only before starting a new depth)
    and hard (`scout_finish_us`, checked in `push`). Without finish mode they
    are the same, so behavior is unchanged.
  - The hard cap is required: full width grows exponentially per depth.
  - Decide per call in `scout_leaf`, from the same parent |mch| the gate uses.
  - Count `timeouts` and `finished` (and their us) in ScoutStats and the loop
    stats; `ScoutResult.timed_out` exists but is not counted today. This also
    gives the proof / disproof / timeout split.
  - Simpler fallback: a bigger time budget for high-|mch| calls.
- Reviewable log completeness: write `cd.nn_mch`, child NN WDL, proven bounds
  `lo`/`hi`, `end_plies`, and `select_q` in `mcts_utils.py`, keep `sims_max`
  in `write_lean_record`, and investigate per-child `visit_share > 1.0`.
- Perpetual-check draws. Possibly fold in Syzygy if tablebase reads are
  fast enough.
- Stale C++ comments: remove old `qmm_*` and `vscale*` doc comments in
  `pyfastchess` `mcts.hpp`.

## Async leaf prefetch

- A side thread plucks leaves into a side queue to warm the cache.
- Most useful when running one game at a time (TCEC) and batches would go
  out short.

## Slimmer priors cache and tree

- fp16 `prior` / `raw_prior` in `ChildEntry`: DONE.
- Arena tree: DONE. Child stats (`NodeStats`) live in the parent's
  `ChildEntry` array, nodes in per-tree arena pools, Q_eff and `select_q`
  computed at read time, no atomics on the node.
- Flat priors cache: DONE. `FlatCache` replaces the `unordered_map` + LRU
  list: preallocated 192 B entries in 8-way buckets with two candidate
  buckets per key, the top 41 raw priors plus the left-out mass, age-stamp
  eviction (ties keep the entry with more search behind its blend), O(1)
  clear. Each tree sets its search priors from the raw priors at expansion.
  About 2x faster cache operations at the LRU's hit rate.
- Left: the raw cache holds full 1858 f32 logits per entry; fp16 or
  legal-move logits only would cut most of it.
- Measure each change on fixed positions (`pyfastchess/bench`).

### 128 B node (`alignas(64)`, 2 cache lines)

**DONE (2026-12-15).** `MCTSNode` is 128 B (static_assert). `RootChildStats` on
the tree via `root_slot`; vs constants on the tree; NN WDL as 2x f16 with D
derived; NN MCH as f16 on the node. Differences from the plan: `forced_N`
is gone with Qmm; `pool` and the root's NN WDL stay on the node; MCH is not
copied into `RootChildStats` (details read the node).

### `expand_with_uniform_priors` becomes `expand`

- A miss leaf gets its children before the NN result only to hold the legal
  move list (for `build_priors`, the scout and proofs) and to mark the leaf
  pending (`is_expanded && !children_have_priors` blocks descents).
- Its uniform priors are never read. `expand` stores the moves and leaves
  the prior slots at 0 until the NN result fills them.

### 128 B `FlatEntry` (2 cache lines instead of 3)

**DONE (2026-12-15).** 128 B (static_assert): u8 legal-move slot indexes, f16
priors, u8 override indexes, derived `tail_mass`, NN W / L (D derived), NN
MCH and a u16 move-list signature checked on every hit. Differences:
`FLAT_K` is 35; `n_legal` / `n_stored` stay beside the signature; search
W / L is not stored.

## C++ performance

Open items carried over from the pyfastchess performance review. Measure
each on fixed positions (`scripts/bench/speedtest`).

- **CPU/GPU overlap (the main remaining win).** The looper runs leaf
  collection and inference in series, so the GPU idles while trees collect
  and the CPU idles during inference. Double-buffer: infer batch k on a
  worker thread while the main thread collects batch k+1. ORT releases the
  GIL inside `sess.run`. Upside is bounded by min(collect, infer) / total.
- **Release the GIL on long C++ calls** (`collect_many_leaves`,
  `resolve_all_inflight`, the batch encoders). No binding releases it today,
  which blocks the overlap above. Scope the release past any
  `py::object` cast (`MCTSForest` holds Python tree objects).
- **Stop shipping full policy rows through the raw cache.** Each NN result
  goes through `RawPolicyCache` as 1858 f32 logits, and C++ reads only the
  legal-move entries. A batch apply that gathers legal logits straight from
  the numpy buffer removes the per-row copies, the cache's memory and the
  fp32 upcast in `infer_ort_trt.py` (`outs[0].astype(np.float32)`).
- **Compiler flags.** `/arch:AVX2` is set; `/fp:fast` and `/GL` + `/LTCG`
  are not. `/fp:fast` changes float results, so recapture determinism
  baselines after it.
- **Hot-path chain check.** The backprop chain-integrity `fprintf`
  (`mcts.cpp`, end of `back_up_along_path`) runs on every backup; make it
  debug-only.
- **`n_fastpath` tuning.** `collect_many_leaves` burns up to `n_fastpath`
  cached descents to find `micro_batch` new leaves; check the cached /
  collected ratio in telemetry before tuning it.
