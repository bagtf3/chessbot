# Controller training data from selfplay

Selfplay collects search-controller training trajectories as a side effect of
its normal games. The looper picks candidate moves when each search ends,
rescore labels a ~10% slice of every game with one fixed-depth SF search per
ply (replacing that ply's normal rescore search), and the labelled
trajectories land as shards under `buffers/ctrl/`. Retraining the controller
on them is out of scope here.

## 1. Which moves

Every game takes part, validation included: the controller trains on
validation games even though the main model does not. Only xc0's own normal
moves count: never an SF or lc0 turn, never an `expert_move_sims` search, never
a proven-mate PV ply.
C++ records the controller's check-ins (`ctrl_record`) on every such move; only
the picked moves carry them out of the tree.

The looper tags a move with one reason, first match wins:

| reason | rule | proven mate |
|---|---|---|
| `probe` | chosen before the search, see 2 | kept |
| `ext` | the search took at least one extension | kept |
| `random` | `ctrl_data_sample` share of every other move | dropped |

A proven mate is a stop of `proven` or `only_survivor`, or a root that ends
proven as a mate (lo == hi != 0). Proven draws are not mates.

## 2. Probe moves

Decided when the tree advances to xc0's move, before its search, at rate
`ctrl_data_probe` among eligible moves. Eligible when all hold:

- absolute ply (board history, from the game's start position or start FEN)
  over `PROBE_MIN_PLY` (10)
- |Q| under `PROBE_MAX_Q` (0.6) and D under `PROBE_MAX_D` (0.6), from the
  played move's Q and D, or the previous root's below `PARENT_MIN_VISITS`
  (the effort scale's inputs)
- the root is not proven
- more than `PROBE_MAX_PIECES` (7) pieces on the board

A probe runs the plain effort-scaled ceiling: `ctrl_min_stop = sims_max`,
`ctrl_ext_max = 0`, `ctrl_ext_rebuilds = 0`. The controller still runs and
records every check-in; its stop calls are ignored until the ceiling. The next
move restores the config's values. A root proven mid-probe still stops there,
and the probe is still kept.

## 3. The payload

A picked ply's tree data gains:

- `ctrl`: `get_ctrl_record()` (context, float16 check-in features, heads,
  root visits, root Q, rule, leader per check-in, stop reason)
- `ctrl_pick`: the reason
- `ctrl_min_stop`: the move's floor after effort scaling

Unpicked plies carry no check-ins. The lean and reviewable game logs never keep
`ctrl` or `ctrl_pick` (the existing `ctrl_sum` fields stay).

## 4. Rescore: which picked plies are labelled

Per game, rescore keeps every `probe` and every `ext` ply, then fills with
`random` plies (drawn uniformly) until the kept count reaches
`ctrl_data_keep` of the game's xc0 controller moves (plies with `ctrl_sum`).
When probes and extensions already pass that, all of them are kept and no
random ply is. Only kept plies are searched in the controller form. Nothing
that keeps a game out of main-model training (validation, `skip_all_training`)
keeps it out of controller data.

## 5. Rescore: one SF search form for a kept ply

A kept ply goes to the game's SF thread inside the game's normal job (same
engine, warm TT), with its move set attached:
`{xc0_move} | {every check-in leader} | {rejected extension / rebuild leaders}`.
For that ply the thread runs, at fixed depth `ctrl_data_depth` (18), no time
limit:

1. the unrestricted search: SF best, PV, WDL, mate, as today
2. one MultiPV search restricted to the move set; any move MultiPV does not
   report is searched alone

This replaces the ply's normal search (the time-tier pass 1, the xc0-move
pass 2 and the extension / rebuild pair search). The result dict keeps every
field the normal search fills (best, played = xc0's move, pairs, mates,
depths), so CPL, TSL, the extension / rebuild stats and training read it
unchanged; it adds `ctrl_baseline` (best uci, SfEval) and `ctrl_evals`
(uci -> SfEval). A kept ply is never PV-skipped; it can still start or end a
skip chain for its neighbours.

The baseline-then-restricted-MultiPV routine is one shared function, used by
both rescore and the collector's teacher.

## 6. Labels

Per kept ply, over its check-in rows:

- stability: the row's leader is in xc0's equivalence set of the final leader
  (`xc0_move`): within `xc0_equiv_visits` (5%) of its visits and `xc0_equiv_q`
  (0.02) of its Q, among the last `xc0_equiv_window` (3) check-in leaders,
  from the ply's final child stats
- quality: the row's leader is SF-equivalent to SF's best (`GOOD_CP` /
  `GOOD_ESL`), valid where the leader has an eval

Same rules and helpers as the collector (`xc0_equiv_set`, `expert_set`,
`build_targets`), moved to a shared module. Sampled plies label against
`xc0_move`, never the move played.

## 7. Records and storage

`buffers/ctrl/`:

- `meta.json`: schema and feature version, context and check-in feature names
  (what `train_controller.load_metadata` checks), the controller model path
- `trajectories_rs_<NNNNN>.pkl`: appended pickled records, `CTRL_SHARD_SIZE`
  (10240) per shard

One record per kept ply, in the collector's format so `train_controller` reads
it unchanged: `trajectory_id` (`<game_id>:<ply>`), `position` (fen, game_id,
abs_ply, parentQ_white, parent_p_draw, run_tag, `stratum` = reason, SF best),
`effort_bin`, `context`, `checkins` (float32), `root_visits`,
`checkpoint_move`, `targets`, `target_valid`, `stages[0].reference` (final
leader, xc0 set, stop reason), `search` (`initial_ceiling`, `min_decision`,
final `sims_max`), `end_reason`, `final_sims`, `teacher` (depth, baseline,
evals, expert set), plus `dirichlet_eps`, `sampled` (move played !=
`xc0_move`), `scenario` (the game's type) and `rebuilds` (how many times the
move's search was rebuilt; the check-ins are the last tree's only).

`scenario` and `rebuilds` are optional: the first 13,901 records of
`m137_4g10t_d256s` (`trajectories_rs_00000.pkl` and the start of
`trajectories_rs_00001.pkl`) do not have them. No reader uses them; one that
does must use `.get()`.

## 8. Config

| param | meaning | off |
|---|---|---|
| `ctrl_data_probe` | probe rate among eligible moves | 0 |
| `ctrl_data_sample` | looper's random share of the other moves | 0 |
| `ctrl_data_keep` | rescore's kept share of a game's xc0 moves | 0 |
| `ctrl_data_depth` | SF depth of the controller form | - |

The defaults are 0.02 / 0.10 / 0.10 / 18, so every run collects; a run's
`config.yaml` (and `validation_config.yaml` over it for validation games)
changes them. Any rate at 0 switches its part off; `ctrl_data_keep` 0 switches
off the whole thing. The old `ctrl_record`
config switch goes: recording follows the controller on xc0's moves.

## 9. Verification

CPU checks on the parts (probe gate, pick rules, label building, record
validation through `train_controller.validate_record`), then one end-to-end
pass: a few short selfplay games through the looper and rescore, checked for
picked plies in the raw logs, none in the lean logs, SF results on kept plies
with depth 18 and the controller fields, and valid shards in
`buffers/ctrl/`. The end-to-end pass needs the GPU and waits for permission.

Out of scope: retraining the controller on these shards, its reload, console
stats for the new data.
