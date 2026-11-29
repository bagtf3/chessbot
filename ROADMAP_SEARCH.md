# Roadmap: Search

Planned and candidate work on MCTS, the search controller and the C++
search. `pyfastchess/perf_review.md` is a separate backlog of C++
performance items.

## Search controller

Current design: `SEARCH_CONTROLLER.md`.

- **Retrain the controller on live self-play (top priority).** Required, not
  optional: it learned on one network's searches, and its stability and
  quality reads drift as the network changes. Retrain on `ctrl_record` data
  regularly so it stays in sync.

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

## Cache as a transposition table: update cached W/D/L (and maybe priors)

- During backprop, every ~100 visits, fold the node's backed-up W/D/L into
  its cache entry with an EMA (span 4-5).
- Track how many visits inform each entry, so an n=100 update never
  overwrites an n=800 one.
- Priors: a slower schedule (every 200, 400, 800, ...) and EMA (span 8-10),
  possibly only when a KL divergence is detected.
- Updating priors was tried before and was worse, but that was before the
  rep-aware salted cache, and W/D/L was never tested.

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
- Proofs are cached in the priors cache entry, tied to the history
  (`proof_sig`); a cleared or evicted entry drops the proof and search
  re-finds it. A weaker bound never overwrites a cached proof.
- Bounds are tracked with sticky off too; sticky only decides whether they
  are used.

**Scout: DONE, in testing** (sampled in selfplay13)
- Fires once on a fresh leaf whose parent |Q| is at least `scout_gate`.
- No-NN proof search: `wide` full-width plies, then `sparse` plies of
  checks and captures, both directions (mate and get mated), iterative
  deepening. Caps per call: time (us) and nodes.
- Respects repetitions and the fifty-move rule. Every proof in the tests
  is checked by brute force in python-chess; 0 unsound proofs on 1766
  no-mate plies.
- A proof makes the leaf a pseudo-terminal and triggers MateLock like a
  real terminal.
- Sweep (Cost A, 100 us cap): (2,2) finds every mate in its reach at about
  56 us mean; the best settings, (2,4) and (3,3), found 26 at about 80 us.
- Cost: each scout costs about 15 leaves of collection time (about 50 us).
  Scouting 2 / 5 / 10% of leaves slowed CPU leaf collection 1.25 / 1.7 /
  2.4x in the bench, so the gate is what keeps it affordable.
- Known compromises: P counts plies of the scout tree, so a get-mated proof
  gets one fewer wide attacker ply than a mate proof. A position scouted
  with no proof is not scouted again under another history.

**Move time**
- Proven win plays the shortest proof, proven loss the longest: DONE.
- Root proven: stop early. Not done.
- `naive_loser`: when lost, play normal MCTS until the mate is under a
  threshold distance, to avoid sac-everything survival lines.

**Still to do**
- Training targets for proven plies: value 1/0/0 and a point-mass policy,
  tagged so the pipeline accepts a missing visit distribution.
- Scout trigger beyond |Q| (checks, a mate-closeness head).
- Per-game scout counts in the game logs.
- Perpetual-check draws. Possibly fold in Syzygy if tablebase reads are
  fast enough.

## Async leaf prefetch

- A side thread plucks leaves into a side queue to warm the cache.
- Most useful when running one game at a time (TCEC) and batches would go
  out short.

## Slimmer priors cache

- `PriorEntry` is 12 bytes per legal move. Store `prior` / `raw_prior` as
  fp16 and drop `move_idx` (only the miss path reads it): 6 bytes per move.
- Bigger win: container overhead. A flat open-addressing table with CLOCK
  eviction and inline priors instead of `unordered_map` + LRU list.
- Same idea for the tree: fp16 priors in `ChildEntry`; accumulators stay
  fp32.
- Needs the C++ speed harness (`scripts/bench/speedtest/`) first, so each
  change is measured on fixed positions.
