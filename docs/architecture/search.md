# Search

## MCTS Overview

Xerces uses Monte Carlo Tree Search with PUCT selection, implemented entirely in C++ inside `pyfastchess`. The Python side submits leaf nodes for NN evaluation and calls back with results; everything else — descent, virtual loss, backpropagation, caching — is handled in C++.

## Node Structure & Board-less Tree

`MCTSNode` is packed to **128 bytes** (`alignas(64)`, 2 cache lines). Nodes hold **no board copy**: each tree maintains a single walk board updated during descent, and each new NN leaf's `xc0-bpa` history row is written on the fly.

Each `MCTSNode` holds:

- **Visit count** (`N`) and **WDL / MCH accumulators** (`W_sum`, `M_sum`, `D_sum`, white-POV).
- **Proven bounds** (`lo`, `hi` in `{-1, 0, +1}`, `end_plies`, proving move) for sticky-bound mate proofs.
- **NN WDL** (2× fp16, draw derived) and **NN MCH** (fp16) stored directly on the node.
- **Children** (`ChildEntry`, 32 B) storing `uci`, fp16 `prior` / `raw_prior`, and lazily allocated child pointers. Root-only tracking (`Qema`, `Qdelta_sign`, `visit_share`, `boosted_N`) lives in tree-side `RootChildStats` so interior nodes stay compact.
- **State flags** — `is_expanded`, `is_pending`, `is_inflight`, `is_terminal`.

## PUCT Selection (`Q + mch`)

Selection uses PUCT with **MCH (Mate-Closeness Head)** added directly to value (replacing the retired `vscale` compression):

```
select_q = (W_sum + M_sum - contempt * D_sum) / N   (flipped to parent STM POV)
U        = c_puct * prior * sqrt(parent_N) / (1 + child_N)
score    = select_q + U
```

Unvisited children initialize with FPU reduction (`select_q_parent - fpu_reduction`), and proven-lost children are skipped automatically when `sticky_bounds` is enabled.

Selection is pruned based on the remaining simulation budget: the tree skips children whose prior falls below a threshold determined by `pruning_factor`, concentrating visits on the most promising moves.

### Sharp Move Boost

Captures and checks are where a policy net most often under-rates a move. The sharp boost guarantees them a look without touching the priors. While a node's visit count is inside `sharp_window` (`[100, 250]`), each **sharp** child (one that is a capture, a check, or both) gets an extra exploration term:

```
U += u_scale * sharp_boost * sharp * max(0, 1 - N/sharp_M) / (1 + N)
```

`sharp` is `capture + check` (0–2), so a capturing check gets double. The bonus decays linearly to zero by `sharp_M` visits (10), so it only lifts moves the search has barely explored and then gets out of the way. Live settings are `sharp_boost: 0.05` and `sharp_M: 10.0`.

- **Priors run unencumbered first.** Below 100 visits the node searches on plain PUCT. The boost only checks, once the node is established, that sharp moves got a few visits.
- **Additive, not multiplicative.** A multiplier on the prior can't be tuned across the prior range (3× of 0.001 is still nothing), so the bonus is added to the prior term.
- **Applies at any depth**, keyed on each node's own visit count. Sharp flags are tagged lazily, once per node, the first time it enters the window. They are not stored in the cache.
- **Boosted visits are kept out of training.** Each child counts the visits the boost decided (`boosted_N`), and these are subtracted before the visit distribution becomes a policy target. The net is never trained to imitate the boost itself.

Telemetry reports how often the boost changed a selection (`sharp=` on the PUCT stats line), a per-move `sharp_by_depth` histogram, and per-candidate `boosted` counts in game records. In a live sweep (~1,700 games per arm), `sharp_boost` 0.05 cut selfplay CPL from 7.07 to 6.54 versus no boost. A follow-up sweep over `sharp_M` (5, 10, 20) was flat.

### MateLock++ (Mate Scout + Sticky Bounds + MateLock)

Forced mates are handled end-to-end in C++ (`pyfastchess`):
- **Mate Scout**: when a fresh leaf's parent backed-up `|mch|` exceeds `scout_mch_gate` (and at the root), a fast no-NN proof search (`scout_plies` deep, microsecond-budgeted) checks for forced mates.
- **Sticky Bounds & MateTT**: proven wins/losses (`lo == hi`) back up shortest-win / longest-loss distances, short-circuit NN evaluation on proven subtrees, and persist in a 2-way `MateTT` table keyed by position + repetition history.
- **MateLock**: steers visits through forcing mating lines (`must_visit_uci`) and penalizes proven-lost replies. See [MateLock++](../experimental_features/matelock.md).

## Leaf Collection

`collect_many_leaves(n_new, n_fastpath)` is the main interface Python calls each inference batch. It runs PUCT descent up to `n_new + n_fastpath` times and categorizes the results:

- **New leaf** — node not yet expanded; board position and Zobrist key returned to Python for NN evaluation.
- **Cache hit** — node found in the priors cache; value applied immediately without Python involvement, counted toward `n_fastpath`.
- **Terminal** — checkmate, stalemate, 50-move rule, or repetition draw; resolved with a hard WDL without NN.

Python only sees new leaves. Cache hits and terminals are handled entirely in C++.

## Backpropagation

After `apply_result(node, priors, wdl)` is called, WDL values are backpropped along the path from the expanded leaf to the root. Each ancestor accumulates the WDL and recomputes Q. Virtual loss is removed at the same time.

## Caches

### Flat Priors Cache (`FlatCache`)

The priors cache is a preallocated **`FlatCache`** (192 B entries in 8-way buckets with two candidate buckets per Zobrist key, age-stamp eviction, O(1) clear) replacing the older `unordered_map` + LRU list (~2× faster at equal hit rate). Each entry stores the top raw priors, NN WDL, NN MCH, and visit count. On a cache hit during descent, the tree expands and backprops immediately in C++ with zero NN call.

### Raw Policy Cache

A secondary cache stores raw `(Zobrist, wdl, mch, policy_logits)` tuples inserted in bulk after each NN batch via `raw_cache_bulk_insert_np()`. When a node expands, C++ builds legal priors (`build_priors`: softmax over legal moves, `prior_uniform_eps`, `prior_clip_max`) and stores them in `FlatCache`.

## Tree Reuse

When a move is played, `advance_root(move_uci)` promotes the chosen child to be the new root. The subtree rooted at that child is preserved — all its accumulated visits, WDL, and cached priors carry over into the next search. Subtrees for other moves are discarded. Tree reuse is configurable and is on by default.

## Python-Side Extensions

`MCTSTree` in `mcts_utils.py` extends the C++ `fasttree` with Python-side logic:

- **Simulation scheduling** — sim budget is set per-ply from a dict schedule (e.g., ramp from 1000 at ply 0 to 2800 at ply 45).
- **Effort scaling** — on top of the ply schedule, each move's sims floor and ceiling are multiplied by a scale from an **effort table**. The table was built offline from ~200k training games by measuring how often an outcome-changing mistake happens in each bin of game phase × |parent Q| × parent draw probability. Bins where Xerces plays worse get more sims; quiet, low-stakes bins get fewer. Scales are clamped to `[0.5×, 2×]`, so the budget moves to where mistakes actually happen rather than growing overall. `effort_alpha` sets how strongly the measured mistake rates are turned into scales (0 = flat).
- **Early stopping**: the [search controller](../experimental_features/search_controller.md), a small temporal model, checks in every 100 root visits and decides when to stop or extend the search.
- **Move sampling** — after search completes, the move to play is sampled from the top-5 candidates using temperature that decays linearly from ply 0 to ply 30.
- **Dirichlet noise** — added to root priors once per move to encourage exploration.
