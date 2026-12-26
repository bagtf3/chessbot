# Mate Scout Speedup Ideas

**Status (2026-12-26):** Core per-node and TT wins shipped in `pyfastchess`
(`519f1cd` -> `a420e63`): ~4x node-rate speedup (~1,260 nodes in 101 us live),
history-free `kAnyHistory` disproofs, single-pass `mate_in_one`, and stored-win
/ long-mate reporting. Still open / parked: checks-only deepening, defender
killers/TT refutation move, and L2 scratch TT. df-pn is cancelled.

Written 2026-12-24 (read-only analysis of `pyfastchess/src/{scout,fast_checks,mate_tt,backend,mcts}.*` and `bench/scout/results/`).
Baseline: **~3.4M nps (~285 ns/node)** on i7-9700K, ~231–361 nodes in 60–103 µs, reaching mean depth 3.4–3.9 plies and 394/703 mates on `run91_mate_positions.txt` at 60 µs.

Getting **5x–15x** faster comes from multiplying two independent levers:
1. **Per-node speed (3.5M → 15M+ nps):** cutting wasted work inside every node and eliminating DRAM stalls.
2. **Tree size (3x–10x fewer nodes for the same depth):** defender move ordering, TT refutation moves, killers, and a checks-only deepening pass.

---

## Direct Answers to Your 3 Questions

### 1. Do we need full terminal tracking, or just movegen + `in_check`?
We **do not** need `backend::Board::terminal_or_legal_moves()` inside `scout.cpp`. It does the checks in the wrong order for a mate search and duplicates work:
- **Redundant repetition scan:** Every internal node calls `b.cache_key()` (which runs `countRepetitions()`) AND then calls `b.terminal_or_legal_moves()` (which runs `countRepetitions()` a second time).
- **Wasted movegen on draws:** `terminal_or_legal_moves()` generates all ~35 legal moves *before* checking `isHalfMoveDraw()`, `isInsufficientMaterial()`, or `rep >= 2`.
  - In **`attack()`**, `hmc >= 100`, `isInsufficientMaterial()`, `rep >= 2`, or a bare attacker king can **never** be a win for the attacker — return `kNone` **before** movegen.
  - In **`defend()`** (for `left >= 2`), if `!rb.inCheck()`, the defender cannot be mated on this ply — so `hmc >= 100`, `isInsufficientMaterial()`, or `rep >= 2` immediately lets the defender escape (`return kNone`) **before** movegen.
- **Checkmate cannot be a repetition or insufficient material:** At a leaf (`is_checkmated` in `fast_checks.hpp:88`), `b.countRepetitions() < 2` is always true when `inCheck()` and 0 legal moves (a position with 0 legal moves can never have occurred twice earlier in the game). Same for `isInsufficientMaterial()` (K vs K, KN vs K, KB vs K, same-color KB vs KB cannot deliver checkmate). So a leaf checkmate test is literally **just `inCheck()` + "has no legal evasion"** — zero draw-rule checks needed at `left == 0`!
- **Exception to keep sound:** At `left >= 2` when `!inCheck()`, we still need the cheap `hmc >= 100` / `hmc >= 4 && rep >= 2` checks so the scout never claims a forced mate through a 50-move or 3-fold draw the defender can claim.

### 2. Is our move sorting even worth it?
- **In `attack()`:** Sorting checks first IS worth it (that's why `CheckInfo` gave +25% in your Dec 22 bench), **but the current implementation is expensive** (allocates 4 extra `Movelist`s = 2 KB/ply on the stack, builds `CheckInfo` even before checking if a TT/killer move mates immediately, and doesn't distinguish double checks from useless bishop checks or king-zone quiets from `a3`).
- **In `defend()`:** You currently have **ZERO move sorting** (`scout.cpp:165` iterates `tom.moves` in raw movegen order). That's actually backwards from where move ordering hurts most!
  - `defend()` is an **AND-node** that aborts on the **first escaping move**. In ~97% of calls (non-mates), trying a single good escape first refutes the branch in 1 node instead of searching 15 doomed moves first.
  - Adding **TT refutation move + killer + counter-checks + captures + king moves** in `defend()` is probably the single highest-ROI algorithmic change you can make.

### 3. Do we need a score like `-1 / 0 / 1` (alpha-beta) instead of `int plies`?
- **No — boolean/AND-OR proof search is actually better than `-1/0/1` AB for pure mate search**, with one subtle caveat:
  - Right now `defend()` computes **exact longest mate (`worst = max(al + 1)`)** at every internal ply (`scout.cpp:165-177`). That forces `defend()` to return an exact distance, which is already minimal because an AND-node must check *all* defender replies anyway to prove a mate.
  - Where a **distance-bounded cut (`beta`)** *does* help: in `attack()`, once ANY move mates within `left`, you already cut off immediately (`return dl + 1`) — you're already doing shortest-mate-first via iterative deepening (`d = 1, 3, 5...`).
  - **One place your current return value wastes work:** in `attack()` at `ply > 0` when `left >= 3`, you don't need the exact shortest mate among siblings (any `dl < left` proves the node — which you already short-circuit). Where you *do* waste work is **re-searching `d = 1`, then `d = 3`, then `d = 5`** when you only want to know if a mate exists within `d`, without carrying over **killer / refutation moves** from `d - 2` to `d`.
  - You do **not** want a heuristic static eval (`-1/0/1` + quiescence) if you want 100% sound proofs for `sticky_bounds` and synthetic `proven_pv` training data. Keep the search 100% exact on proofs, and use **ordering + checks-only deepening + PN/mobility heuristics** to guide where it looks first.

---

## Tier 1 — Algorithmic / Node-Count Cuts (Biggest Bang for Buck)

These cut the number of nodes needed to prove or disprove depth 5–11 by **3x–10x**.

### 1. Defender move ordering + TT refutation move (huge for disproofs)
- **What's happening now:** `defend()` (`scout.cpp:165`) tries legal moves in arbitrary movegen order and throws away the escaping move `m` when it stores `store_disproof` (`scout.cpp:171`). Next ID iteration (`left + 2`), it forgets which move escaped and starts over from `tom.moves[0]`.
- **What to try:**
  1. **Store the escaping move in `MateTTEntry::proof_move`** on disproofs! `proof_move` (16 bits) is completely unused on non-proven entries (`lo != hi`). On the next iteration, try that refutation move **first** in `defend()` — before even generating all legal moves (or right at the top of the loop).
  2. **2-slot killer table per ply** (`def_killers[MAX_PLY][2]`) for moves that refuted a sibling `defend()` node.
  3. **Fast heuristic order for the rest of `defend()`:**
     - Captures of the last-moved piece / highest-value piece (MVV-LVA, or simply `movegen::legalmoves<CAPTURE>` first!)
     - Counter-checks (almost always breaks a mating net or buys a tempo)
     - King moves (getting off the mating square / out of the box)
     - Quiet moves last

### 2. Checks-only deepening pass (forcing mate search: finds M4–M8 in <20 µs)
- **Why:** Right now `scout.cpp` is full-width at `d = 3` (~35 attacker moves × ~35 defender replies). It burns the entire 60 µs budget at `d = 3..4` and rarely reaches `d = 5, 7, 9`, even though **80–90% of forced mates in real games are pure-check sequences** where defender has only 1–4 evasions per ply (branching factor ~2–3 instead of ~35).
- **Soundness:** Any mate found by a checks-only attacker is **100% sound** (if attacker forces mate using only checks, it is a valid forced mate under full rules). Only *disproofs* are weaker — so **never store a checks-only disproof as a full-width `no_atk_plies` in `MateTT`**.
- **Variants to test:**
  - **2a. Full-width to `d = 3`, then checks-only for `d = 5, 7, 9, 11, 13`:** Guarantees every quiet M1/M2 is found, then spends remaining time racing deep down forcing check lines.
  - **2b. Checks-only pre-pass (`d = 1, 3, 5, 7, 9`) for first ~10–15 µs, then full-width (`d = 3, 5...`):** Immediately catches deep forcing mates before touching quiet moves at `d = 3`.
  - **2c. Quiet-move budget / late-quiet pruning:** At `left >= 5`, only search checks (or checks + king-ring quiets), keeping full-width only for `left <= 3`.

### 3. Better attacker move ordering (killers, double checks, king-zone quiets)
- **TT move & killers first:** Try the TT move / `atk_killers[ply][2]` **before** constructing `CheckInfo` or bucketing all 35 moves.
- **Double checks at the very top:** `CheckInfo` already computes both `direct` and `disc` — a move that satisfies **both** is a double check (defender can ONLY move king, usually 0–3 replies). Always try double checks first.
- **Within checks:** Safe checks / contact checks / checks near the king before hanging distant checks.
- **Within quiets (for `left == 3`):** Moves that attack the **enemy king's 8-square ring** (cutting off flight squares) or **pawn pushes near the king** before random quiet moves on the other side of the board.

### 4. History-independent "clean" disproofs in `MateTT`
- **Why TT hit rate stays low on cold/quiet lines:** `MateTT` keys on `(key, proof_sig)` where `proof_sig` hashes `window_sum` and `hmc` (`mate_tt.hpp:17`). Two move orders reaching the same board via different reversible moves miss the TT completely.
- **Sound relaxation:** Track a 1-bit `bool used_draw_rule` in the recursion (set whenever a subtree hits `hmc >= 100` or `rep >= 2`).
  - If `defend()` escapes **without** relying on repetition or 50-move rule (`!used_draw_rule`), that escape works from **any** history! You can store a clean disproof under a canonical `proof_sig = 0` (and probe `proof_sig = 0` as a fallback on `key` match).
  - Keeps 100% soundness (0 false proofs) while unlocking real transposition hits across reversible move orders.

### 5. Mobility / Evasion-count ordering (baby Proof-Number Search)
- In `attack(left >= 3)`, a check that leaves the defender with **1 legal reply** is way cheaper to search (and way more likely to mate) than a check with 12 replies.
- At `ply == 0` (or `left >= 5`), ordering checks by **fewest defender evasions** (or trying **double checks -> contact checks -> distant checks**) acts like a cheap approximation of **df-pn (Depth-First Proof-Number Search)**.
- Longer-term experiment if you want M8–M15: **df-pn** specifically dominates iterative-deepening AND-OR search on deep forced mates because it always expands the narrowest forcing line first.

---

## Tier 2 — Per-Node Speedups (Raw NPS: 3.5M → 15M+ nps)

These make the exact same tree run **4x–5x faster**. Every one of these is in the hot path right now.

### 6. Stop probing and storing the 64 MB `MateTT` at `left == 1` (massive!)
- **What's happening now (`scout.cpp:58-75, 114-116`):** `defend(left == 0)` already skips `MateTT`, **but `attack(left == 1)` still probes AND writes the 64 MB `MateTT` on every single mate-in-1 node!**
- **Why it's brutal:**
  - `MateTT` is **64 MB** (`1 << 20` buckets × 64 B), which is **5x larger than the 9700K's 12 MB L3 cache** (and each of your 4–5 selfplay workers has its own 64 MB table!).
  - Every `left == 1` node pays up to **2 DRAM cache misses (~120–160 ns)** just to lookup and store a trivial `no_atk_plies = 1` disproof, AND floods the table with depth-1 junk that evicts deeper `left = 3, 5, 7` entries.
- **What to try:**
  - Skip global `MateTT` probe and store when `left <= 1` (and benchmark `left <= 2` too).
  - Test a smaller global `MateTT` size (e.g. **4 MB or 8 MB** instead of 64 MB) so hot buckets actually stay in L3!

### 7. Two-tier TT: tiny L2-resident per-call table + global `MateTT`
- Add a tiny scratch TT inside `Scout` (or thread-local static, generation-cleared in O(1)): e.g. **4,096 × 16-byte entries = 64 KB** (fits completely in **L2 cache, ~4 ns hit** vs ~70 ns DRAM hit).
- Use the L2 scratch table for all within-call transpositions (`left >= 2`), and only touch the global `MateTT` for **proofs** and **deep disproofs (`left >= 3` or `ply <= 2`)**.

### 8. Operate on `chess::Board` directly instead of `backend::Board`
Look at what `Scout` currently pays on every call and every `push()`/`pop()` (`scout.cpp:24-44`, `backend.cpp:735-743, 106-114, 395-402`):
- **On every `mate_scout` call:** `Scout s(b, ...)` copies `backend::Board`, which **heap-allocates and copies two `std::vector`s** (`chess::Board::prev_states_` and `backend::Board::history_`) plus a 320-byte `ring_` array. Then `prev_states_` has `size == capacity`, so the **very first `push()` reallocates on the heap again**!
- **On every single `push()`/`pop()`:**
  - `ring_save()` copies **8 bitboards (64 bytes)** for the NN history ring — `mate_scout` never runs the NN!
  - `history_.push_back(m)` / `history_.pop_back()` — redundant because `m` is already a local variable on the recursion stack!
  - `b.hash()` + `mix64(parent_hash)` + `window_sum` updated even at `left == 1 -> 0` where TT is never touched!
- **Fix:** Pass a mutable `chess::Board&` directly (e.g. `walk_.raw_board_mut()`, pre-reserved `prev_states_` capacity +64, balanced `makeMove`/`unmakeMove`). Zero heap allocations per call, zero `ring_save()`, zero `history_` vector, zero `window_sum` at `left == 1`.

### 9. Eliminate the 4 extra `chess::Movelist` stack allocations in `attack()`
- **What's happening now (`scout.cpp:78, 85`):** `sizeof(chess::Movelist)` is **516 bytes** (`std::array<Move, 256>` + `int size_`). `attack()` puts **5 `Movelist`s on the stack** (`tom.moves`, `check_cap`, `checks`, `captures`, `quiet`) = **2.6 KB per ply**, and at `left == 1` it still allocates `captures` and `quiet` even though they're never touched.
- **Fix:**
  - Keep **one** `Movelist` per ply (or a reusable `Movelist stack_ml[MAX_PLY]` on `Scout`), and score/partition moves in place (or use a tiny `uint8_t bucket[256]` / swap checks to the front).
  - Better yet, at `left == 1`, don't copy into any bucket at all — loop `tom.moves` directly: `if (!ci.gives_check(rb, m)) continue;` and test checkmate on the spot!
  - At `ply == 0`, reuse the root `Movelist` across iterative deepening depths (and pass it in from `mcts.cpp` where `terminal_or_legal_moves()` literally just generated it!).

### 10. Dedicated ultra-fast `left == 1` (Mate-in-1) & fast `is_checkmated()`
Since 70–85% of all nodes are `left == 1 -> left == 0`, speeding up mate-in-1 alone moves total NPS dramatically:
- **Fast `is_checkmated(const chess::Board& b)` (`fast_checks.hpp:75-89`):**
  - Currently calls `movegen::legalmoves(ml, b, KING)` (which computes `checkMask`, `pin_hv`, `pin_d`, AND full-board `seenSquares<~c>()`) and then if empty calls `movegen::legalmoves(ml, b, PAWN|N|B|R|Q)` (which recomputes `checkMask`, `pin_hv`, `pin_d` **a second time**!), and then calls `countRepetitions()` (always 0 on mate!).
  - **Zero-`Movelist` fast mate test:**
    1. Already know we're in check (we only pushed a checking move!).
    2. Test king escapes directly: loop over `attacks::king(ksq) & ~occ_us` (usually 1–4 squares) and test `!is_attacked(sq, occ_without_king)` — **skips `seenSquares` and `pinMask` completely** when the king can step away (~90% of checks!).
    3. Compute `checkMask` **once**. If **double check (`checks == 2`)**: **return `true` immediately** (mate!).
    4. Single check: test if any unpinned piece can capture the checker square OR block any square in `checkmask` (stopping on the **first** legal evasion instead of filling a `Movelist`, plus checking en passant only if `ep_sq != NO_SQ`).
- **Dedicated checking-move generator for `left == 1`:**
  - Right now `attack(left == 1)` generates all ~35 legal moves just to discard ~31 non-checks.
  - Using `CheckInfo`'s `direct[pt]` and `disc` bitboards, you can intersect piece attacks with `direct[pt]` directly (only generating checking moves, ~2–4 per position instead of 35!).
- **Minor `CheckInfo` speedup (`fast_checks.hpp:33-45`):**
  - Replace the two magic-bitboard calls `attacks::bishop(ksq, s_bb) & attacks::bishop(s, kbb)` with the precomputed lookup table **`chess::movegen::between(ksq, s)`** already in `vendor/chess.hpp:3949`!

### 11. Staged move generation in `attack()` and `defend()`
`vendor/chess.hpp:1437` already provides `movegen::legalmoves<MoveGenType::CAPTURE>` and `movegen::legalmoves<MoveGenType::QUIET>`:
- In `defend()`: try TT refutation move -> generate `CAPTURE` moves -> try them (if any escapes, **never generate quiet moves!**) -> generate `QUIET` moves.
- In `attack()` at `left >= 3`: try TT move / killers -> checks -> captures -> quiets. On mate nodes that cut off on a check or capture, you skip generating/scoring all quiet moves.

---

## Tier 3 — MCTS Integration & Budgeting Ideas

- **Avoid scouting doomed-to-timeout positions without `side`:** At non-root leaves, `mcts.cpp:2500` already sets `leaf_lim.side` from `pmch`, which is great. At the root (`node->parent == nullptr`), `side` is `0` (two-sided); once root has its own NN `mch` (or after 1st visit), you could bias the root too if `|mch|` is strong.
- **Pass `tom.moves` into `scout_leaf`:** `mcts.cpp:738,764` already generated `tom.moves` right before calling `scout_leaf`; passing it avoids redundant root movegen.
- **High-`|mch|` budget scaling (from `ROADMAP.md`):** Once per-node speed is 4x–5x faster and checks-only deepening is in, 60 µs will already reach ~depth 5–7 full-width / depth 9–13 checks-only. Giving high-`|mch|` leaves (e.g. `|mch| >= 0.5`) 150–250 µs becomes much more attractive because the deeper search won't blow up like unbounded `finish_depth` did.
- **Quick check on `kClockEvery`:** Once NPS jumps from 3.5M to 15M+ nps, `kClockEvery = 32` reads `steady_clock::now()` every **~2 µs** (~30 syscalls/call instead of ~7). Re-test `kClockEvery = 64` or `128` *after* the per-node speedups land (it'll correspond to ~4–8 µs intervals then, not 18–36 µs).

---

## Suggested Test & Tune Order for Tomorrow

Use `bench/scout/run_bench.py` (`sp13_positions.txt` + `run91_mate_positions.txt`, both cold and game TT, plus `verify` for 0-mismatch soundness):

1. **Step 1 — Zero-behavior-change speedups (must stay byte-identical to base on node-capped runs!):**
   - Drop `backend::Board` copy + `ring_save()` + `history_` → run `Scout` on `chess::Board&` directly.
   - Remove duplicate `countRepetitions()` and hoist draw checks before movegen.
   - Replace the 4 extra `Movelist`s in `attack()` with 1 `Movelist` + in-place bucketing; use `movegen::between()` in `CheckInfo`.
   - Zero-`Movelist` fast `is_checkmated()` (king escapes first without `seenSquares`, instant double-check mate, stop on first evasion, drop `countRepetitions()`).
   - *Expected gain:* **2x–3x NPS** with identical trees (easy to verify byte-for-byte!).

2. **Step 2 — TT surgery (measure NPS + hit rate + proofs @ 60 µs):**
   - Skip global `MateTT` probe & store at `left == 1` (and test `left == 2`).
   - Test global `MateTT` size: 64 MB vs 8 MB vs 4 MB (especially with CPU cache flush!).
   - Test tiny 64 KB L2 scratch TT inside `Scout` + clean (`!used_draw_rule`) history-free disproofs.
   - *Expected gain:* another **1.5x–2x NPS** + higher hit rate on deep nodes.

3. **Step 3 — Defender move ordering + TT refutation move (measure node count & proofs @ 60 µs):**
   - Store escaping move in `MateTTEntry::proof_move` on disproofs; try it first in `defend()`.
   - Add defender killers + captures/counter-checks/king-moves ordering in `defend()`.
   - Add attacker killers + double-check priority in `attack()`.
   - *Expected gain:* **2x–4x fewer nodes** on disproofs → +1 to +2 plies of mean depth at 60 µs!

4. **Step 4 — Checks-only deepening pass (measure proofs on `run91_mate_positions.txt` @ 60 µs):**
   - A/B: full-width `d=1..3` then checks-only `d=5..13` vs checks-only pre-pass then full-width.
   - Verify 0 unsound proofs against brute force on `sp13_positions.txt`.
   - *Expected gain:* big jump in proofs on M3–M7 mates (the ones 60 µs currently times out on).

5. **Step 5 — Dedicated checking-move generator for `left == 1` & re-tune `kClockEvery`:**
   - Only if Step 1–4 profiling shows `attack(left == 1)` movegen is still the top hotspot.
   - Re-check `kClockEvery` (64 / 128) at the new higher NPS.

**Target to aim for tomorrow:** **>15M nps** (up from 3.4M), **>550/703 mates** on `run91_mate_positions.txt` at 60 µs (up from 394), and mean depth **5+ plies** (up from 3.5) with 0 unsound proofs.
