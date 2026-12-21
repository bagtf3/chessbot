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

- W/D/L: built and swept (`update_cache_wdl_every` 0 vs 100, ~17k games),
  a dead heat on TSL, CPL and sims; removed.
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
- Scout trigger beyond parent backed-up |mch|: `scout_leaf` currently checks
  only the parent's backed-up |mch|, missing quiet moves that walk into a mate
  the net doesn't smell. Consider gating on `max(parent |mch|, leaf NN |mch|)`
  or scouting top-K root children.
- Per-game scout counts in the game logs (loop stats only today).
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

### 128 B node (`alignas(64)`, 2 cache lines)

**DONE (2026-12-15).** `MCTSNode` is 128 B (static_assert). `RootChildStats` on
the tree via `root_slot`; vs constants on the tree; NN WDL as 2x f16 with D
derived; NN MCH as f16 on the node. Differences from the plan: `forced_N`
is gone with Qmm; `pool` and the root's NN WDL stay on the node; MCH is not
copied into `RootChildStats` (details read the node).

`MCTSNode` is 160 B. Most of the excess is data only the root, its children
or the whole tree needs. Move it to the tree; nothing is lost.

| Moves to | Fields | Saves |
|---|---|---|
| `RootChildStats`, on the tree | `Qema`, `Qdelta_sign`, `last_visit`, `visit_share`, `forced_N`, `boosted_N` | 24 B |
| Tree constants | `visit_share_span`, `vs_alpha`, `vs_decay` | 12 B |
| Tree (one pool per tree) | `pool` | 8 B |

- That gives about 116 B after a reorder, with room left under 128.
- `RootChildStats` is indexed by a `uint8_t root_slot` on the node (0 = not a
  root child; 218 legal moves at most). It is set when a root child is
  created.
- `forced_N` / `boosted_N` are then counted for root children only. Check
  first that nothing deeper reads them.
- The tree also owns:
  - the pristine root board and the player board
  - root stats and root noise state
  - the root's NN WDL and each root child's NN WDL, kept so the root never
    needs a second NN call and the data ships cleanly with training data
- On tree reuse, a new root's children seed their `RootChildStats` from
  their nodes, with `Qema` taken from Q. That matches how they are seeded
  today.
- Stays on the node:
  - `proof_move`: `update_bounds` sets it on inner nodes and it goes to
    MateTT.
  - `value` (NN WDL), shrunk to 2x f16 W / L with D derived (saves 8 B).
    Tree reuse needs it to seed the new root children.
- Mate closeness (NN output), f16, 2 B: `sign(d) / (1 + (|d| / k)^p)`, in
  [-1, 1]. f16 keeps short mates distinct (M1 / M2 / M3 round apart). Also
  copied into `RootChildStats` for training data.
- Spare room if needed later:
  - the 7 bools packed into one flags byte (+6 B)
  - `stm_pov` as a flag bit (+4 B)
  - `cache_misses` as a `u8`, or moved to tree counters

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

Today: 28 B header + 40 slots x 4 B (packed move + f16 prior) = 188 B, padded
to 192.

- **Priors stay f16.**
- **To explore: slots hold a `u8` index into the legal move list**, not the
  packed move. `expand_from_cache` already has the list
  (`terminal_or_legal_moves` runs before the lookup), and movegen order is
  fixed per position. Slot = `u8` index + f16 prior, 3 B, kept as two
  arrays for alignment.
- **Override moves are `u8` indexes too** (saves 5 B).
- **`tail_mass` is derived** as 1 - sum of stored priors (saves 2 B).
- **A u16 move-list signature replaces `n_legal` / `n_stored`.**
  - It is a hash of the legal move list, mixed in movegen order.
  - `n_legal` comes from the list size and `n_stored` from min(n_legal, K).
  - A hit must match the 64-bit key and the signature. That checks the
    moves themselves, not just their count, so a colliding entry can no
    longer put illegal moves into the tree.
  - It costs about 40 multiply-XORs per lookup, on a list already in hand.
- **Search W/D/L for the cache**, as 2x f16 W / L with D derived. `prior_n`
  doubles as its write weight. uint8 is too coarse: its ~0.004 steps blur
  the near +-1 differences vscale relies on.

| Field | Bytes |
|---|---|
| NN W, L (f16) | 4 |
| Search W, L (f16) | 4 |
| NN mate closeness (f16) | 2 |
| move-list signature, `prior_n` | 4 |
| Override: 5 indexes + 5 shares | 10 |
| 34 slots x 3 B | 102 |
| Total | 126 |

- 34 slots is plenty: runs keeping only the top 16 worked fine. Left-out
  moves are kept and share the tail mass uniformly, and the search's policy
  update corrects them.
- Gain: 1.5x more entries in the same memory, and one less cache line read
  per hit.
