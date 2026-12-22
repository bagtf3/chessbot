# MateLock++ (Mate Scout + Sticky Bounds + MateLock)

Forced mates are handled by a three-part system inside `pyfastchess`:

1. **Mate Scout** (`scout_leaf`): finds forcing mates beyond the tree's frontier using a fast, no-NN alpha-beta proof search.
2. **Sticky Bounds & `MateTT`**: propagates exact proven outcomes (`lo == hi` in `{-1, 0, +1}`) with shortest-win / longest-loss `end_plies`, skipping NN evaluation on proven subtrees and caching proofs across moves.
3. **MateLock** (`must_visit_uci` + `performance_penalty`): forces visits down winning lines and penalizes losing branches during PUCT selection.

## Mate Scout

When a fresh leaf is reached whose parent has backed-up `|mch_mean| >= scout_mch_gate` (the root always qualifies), `scout_leaf` runs an iterative-deepening proof search (`scout_plies` deep, full width over checks/captures/quiets with checks-only on the last ply, respecting repetitions and the 50-move rule) under a microsecond time budget (`scout_limits.time`, e.g. `70 us`).

- Completed disproofs are cached in `MateTT` so positions are never re-scouted to a depth already disproved.
- Proven mates resolve as exact pseudo-terminals (`WDL = (1,0,0)` or `(0,0,1)`, `MCH = ±1.0`) and feed directly into Sticky Bounds and MateLock.

## Sticky Bounds & `MateTT`

Every `MCTSNode` carries white-POV bounds `lo` and `hi` in `{-1, 0, +1}` plus `end_plies` and the proving move:

- **Proven win**: any proven-winning child proves the parent (`shortest + 1` plies).
- **Proven loss**: if every child is proven lost, the parent is proven lost (`longest + 1` plies).
- **Exact leaf short-circuit**: a proven node below the root backs up its exact result without touching the neural network. Proven-lost children are skipped in PUCT when `sticky_bounds` is enabled.
- **`MateTT`**: a fixed 2-way transposition table keyed by position + repetition history (`proof_sig`) that survives priors-cache clears; disproofs never evict proofs.
- **Move selection & training**: at move time, a proven win plays the shortest proof and a proven loss plays the longest resistance. Only exact root proofs (`lo == hi`) are logged as `xc0_mate_distance` for MCH training labels.

## MateLock (`must_visit_uci` & `performance_penalty`)

When a terminal or proven win backs up, the parent records the winning move via an atomic three-state machine (`must_visit_uci`) so subsequent visits verify the forcing line directly, while losing replies accumulate a decaying `performance_penalty` on their PUCT score.
