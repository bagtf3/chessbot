# How to Request a Code Review (For Agents)

When preparing a review prompt for another agent, give **context and entry points**, not conclusions. A reviewer that gets steered toward "this is fine" will miss real bugs, operational risks, and tradeoffs.

## Rules

1. **State facts, not verdicts.** Describe what changed, why, where it lives, and how to test it. Never argue that the change is safe, fast, or low-risk.
2. **List intentional quirks neutrally.** Use a `DECISIONS THAT MIGHT LOOK ODD` section so the reviewer doesn't mistake deliberate choices for accidents — without defending them. The reviewer should still push back if an intentional choice has a real downside.
3. **Include the live operating point.** Give 1–3 lines of real current numbers (e.g., `sf_depth`, `scout_time_us`, `sims_ceiling`, scenario mix, buffer sizes). Scaling and latency bugs only show up when the reviewer knows what runs live today and next week.
4. **Keep test commands self-contained and CPU-safe.** Give exact copy-paste commands with `CUDA_VISIBLE_DEVICES=-1` and any read-only / live-selfplay constraints.

## Do Not Include (Anti-Steering)

- **No `ALREADY CHECKED` or `OUR RESULTS` blocks** that anchor the reviewer into trusting your numbers or rubber-stamping the diff.
- **No `DO NOT REPORT` gag rules** that block the reviewer from questioning design choices, edge cases, or performance tradeoffs.
- **No defensive rationalizations** ("we expect this almost never fires", "low risk", "this is fine because..."). State *what* the code does and let the reviewer judge the risk.
- **No leading questions** ("confirm that X is safe", "agree or disagree that Y can stay"). Ask open questions or let the reviewer bring their own findings.

### Steered vs. Neutral (Examples)

- **Bad (steers):** *"Check time isn't in SF timing stats, which is fine since checks are fast and only run on disagreements."*
- **Good (neutral):** *"Check results are stripped before stats, so SF's turns stay out of CPL/TSL/parquet and check time isn't in the SF timing stats."*

- **Bad (steers):** *"The early skip isn't updated because we expect it almost never fires at depth 128."*
- **Good (neutral):** *"The early skip in `scout_leaf` only checks the exact-history slot, not `kAnyHistory`."*

---

## Prompt Template

```text
Review commits <hash1> [and <hash2>] in <repo path>, branch <branch>.
[Read-only / live selfplay running / no GPU — state any hard constraints.]

COMMANDS
  git show <hash1>
  git show <hash2>

BACKGROUND (2-4 lines max)
  One short paragraph on the subsystem these commits touch, assuming the
  reviewer has not seen this conversation.

LIVE OPERATING CONTEXT
  - <key live settings & scale, e.g. sf_depth=17 (soon 18), 15% vs_stockfish,
    movetime=130ms, scout_time_us=100, macro_batch=384, etc.>

WHAT CHANGED
  <hash1>: <short title>
  - <Before -> after, factual, 1-2 lines each>

  <hash2>: <short title>
  - <Before -> after, factual, 1-2 lines each>

WHY
  - <Short problem statement: what was wrong or suboptimal before>

DECISIONS THAT MIGHT LOOK ODD
  - <Intentional choice stated neutrally, without defending it>
  - <Regenerated golden files / moved dead code / intentionally skipped paths>

WHERE
  - <file>: <key functions / classes>

HOW TO TEST (CPU only)
  export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
  PY=/c/Users/bryan/miniforge3/envs/chess/python
  $PY -m pytest -q -p no:cacheprovider <targeted tests>
  $PY -m pytest -q -p no:cacheprovider tests
```
