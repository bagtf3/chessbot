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

- W/D/L: built, in a sampled sweep (`update_cache_wdl_every`). Every N
  completed backups, at any depth, a node's search W/D/L is EMA'd into its
  cache entry; only a write from more visits replaces an older one. Cache
  hits back up the blend; nodes and `root_wdl_nn` keep the raw NN W/D/L.
  Firing is logged per ply (`cache_wdl_checks` / `cache_wdl_writes`).
- Priors: a slower schedule (every 200, 400, 800, ...) and EMA (span 8-10),
  possibly only when a KL divergence is detected.
- Updating priors was tried before and was worse, but that was before the
  rep-aware salted cache.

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

**Scout: DONE, in testing** (off by default: `scout_plies` 0)
- Fires once on a fresh leaf whose parent |Q| is at least `scout_gate`.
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
- Training targets for proven plies: value 1/0/0 and a point-mass policy,
  tagged so the pipeline accepts a missing visit distribution.
- Scout trigger beyond |Q| (checks, a mate-closeness head).
- Per-game scout counts in the game logs (loop stats only today).
- Perpetual-check draws. Possibly fold in Syzygy if tablebase reads are
  fast enough.

## Async leaf prefetch

- A side thread plucks leaves into a side queue to warm the cache.
- Most useful when running one game at a time (TCEC) and batches would go
  out short.

## Slimmer priors cache and tree

- fp16 `prior` / `raw_prior` in `ChildEntry`: DONE.
- Arena tree (pyfastchess `arena`, in progress): child stats live in a 32 B
  `ChildEntry`, arena pools, Q_eff computed at read time.
- Flat priors cache: DONE. `FlatCache` replaces the `unordered_map` + LRU
  list: preallocated 192 B entries in 8-way buckets with two candidate
  buckets per key, the top 41 raw priors plus the left-out mass, age-stamp
  eviction (ties keep the entry with more search behind its blend), O(1)
  clear. Each tree sets its search priors from the raw priors at expansion.
  About 2x faster cache operations at the LRU's hit rate.
- Left: the raw cache holds full 1858 f32 logits per entry; fp16 or
  legal-move logits only would cut most of it.
- Measure each change on fixed positions (`pyfastchess/bench`).
