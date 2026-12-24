# Pretraining data build

A full rebuild of the pretraining shards for the next-gen model from the raw
sources: lc0 V6 games and xc0 selfplay game logs. Every game is replayed
through pyfastchess, so the board encoding and history match selfplay
exactly. No legacy shard or intermediate format is reused.

Scripts: `scripts/data/build_pretrain_shards_v2.py` (builder),
`scripts/data/check_pretrain_shards.py` (checker), `src/xerces/training/pretrain_data.py`
(shard format, X -> FEN decode, MCH target).

## Sample
One position:

```
(X, sparse_policy, WDL, mate_distance)
```

- `X`: the xc0-bpa row, uint8[1349], from `pyfastchess.Board.encode("xc0-bpa")`.
- `sparse_policy`: legal moves only, xc0 1858 indices, fp16 shares. A move
  missing from the sparse is illegal; a legal unvisited move is present at
  0.0.
- `WDL`: fp16 triple, STM-POV. Any nonzero mate distance gets a hard WDL.
- `mate_distance`: int8, fullmoves, STM-POV, clamped to +-127. Above 0: the
  side to move mates in that many moves. Below 0: it gets mated. 0: no proven
  mate.
- MCH target, computed on the fly (`pretrain_data.mch_target`): a signed Hill
  function, `sign(md) / (1 + (|md| / 7) ^ 3)`. 0 = no mate, +-0.5 at M7,
  +-0.93 at M3, under 0.1 past M14. The tanh MCH head trains with binary CE
  of `(mch + 1) / 2` against `(target + 1) / 2`, in fp32 with p clamped; with
  the pre-tanh logit z, the equivalent is BCE-with-logits on `2z`.

## Process layout
- One main process, 6-8 worker processes and one teacher process (bt4).
  Each worker handles both lc0 and xc0 games.
- Main walks the sources lazily: lc0 batch dirs with `scandir`, lc0 tars
  header by header (workers read members by offset), and each xc0 run's
  `game_index.json` line by line. Bundles of 128 games are built round-robin
  across the sources until each runs dry; the work queue stays
  `n_workers * 2` bundles ahead.
- At start main loads each xc0 run's `df_all.parquet` (4 columns, ~0.6 s per
  run) and sends each game's SF rows inside its bundle item.
- Workers replay each game and send blocks of 1024 finished positions to main
  over a bounded in-memory `mp.Queue`, as arrays: X, policy, WDL, mate
  distance, KLv, KLp, outcome, opening key (or -1), source.
- Main runs acceptance on a whole block, keeps a 512,000-position shuffle
  buffer, and once it is full draws 5,120 at random without replacement into
  each shard for 2-4 async writers. The final drain also draws at random.
- Shards are columnar arrays (X, policy offsets / indices / fp16 values, WDL,
  mate distance), pickled and zstd-compressed (`.pkl.zst`; zstd releases the
  GIL). ~190 bytes per position.
- Output: `D:/Data/chessbot_data/training_data/pretrain_shards`
  (`BOOTSTRAP_PKL_GZ`). The pretraining loader keeps its own shuffle buffer
  on top.

## Acceptance sampling (main)
Borrowed from `Rescorer.admit` in `rescore.py`, per position:

```
klm  = clip(max(KLv / p80v, KLp / p80p), 0.4, 1)
p    = max(0.05, draw * klm)          draw = 0.8 for a drawn game, else 1
p    = 1 if TSL <= 50 and klm >= 1
p    = p * freq                       freq after the floor
lc0: p = min(1, p * scale[source])
p    = 0.2 if one legal move
p    = max(p, 0.8) if mate_distance != 0
```

- p80s are kept per source tag (one per lc0 batch, one for xc0), seeded from
  the first 2,000 values and then nudged each block (step scaled by the
  source's share of the block). Positions are taken untouched until seeded.
- lc0 plies carry TSL 0, so a high-KL lc0 ply always gets in.
- `scale` tunes each lc0 batch toward ~75% acceptance from a smoothed rate.
- Teacher samples (`xc0_lc0`) bypass acceptance: all are taken.

### Position frequency
- One table across all sources, built fresh at the start of the build: 2^26
  saturating uint16 counts, no decay, no npz.
- Keyed on the position's Zobrist (no history), for plies up to 15 counted
  from the startpos. Games that did not start at the startpos, plies past
  15 and teacher samples send -1, which skips the table (no bump, weight 1).
- Every sighting bumps the count, before the accept roll.
- Pretraining band table (selfplay keeps its own):

  | times seen | weight |
  |---|---|
  | 1-5 | 1.00 |
  | 6-9 | 0.90 |
  | 10-20 | 0.75 |
  | 21-50 | 0.55 |
  | 51-100 | 0.40 |
  | 101-250 | 0.25 |
  | 251-1000 | 0.12 |
  | 1000+ | 0.01 |

## lc0 parser
- Source: raw V6 chunks, one game per file, from batch dirs or tars. All
  batches are `input_format` 1 (classical planes, castling flags 0/1, no
  board transforms). V7 (cleanvisits) is read too, but that corpus is
  Chess960 / DFRC and is not used.
- The struct's last 8 bytes are `policy_kld` (float) and a reserved uint32.
- Replay from the startpos: each record's frame-0 / frame-1 planes must equal
  our encoding, and lc0's legal set (after the castling swap) must equal
  ours. A record-0 mismatch is a non-startpos (Chess960) start: the game is
  skipped and counted. A later mismatch drops the game.
- Castling remap: lc0 and xc0 1858 orders are identical except castling.
  When the side to move has any castling right, swap lc0 slots 97 <-> 99
  (e1a1 / e1c1) and 102 <-> 103 (e1g1 / e1h1). Applies to the policy and
  `played_idx`.
- Policy: `probs` of -1 are illegal and left out; every other entry is kept
  at its share, including 0.0. A ply whose legal shares sum to 0 is skipped.
- The startpos record is dropped.
- Adjudicated games (`invariance_info & 32`) are kept: lc0 adjudicates before
  its search proves anything, so their plies carry no proven mate.
- WDL: 50% game result (`result_q/d`) + 50% search (`best_q/d`).
- KLp: `policy_kld`. KLv: KL(root WDL || net WDL) from `root_q/d` vs
  `orig_q/d`. NaN -> 0.

### lc0 mate distance
- Only plies with the proven bit (`invariance_info & 8`) and |`best_q`| >
  0.999 get a label; every other ply is 0.
- `best_m` is plies to mate along the best line, converted to fullmoves:
  `(m + 1) // 2` when mating, `-(m // 2)` when mated.
- `plies_left` is not used: lc0 often plays off the mating line under
  temperature, which inflates it (mate-in-1 positions show up as 17+).
- Spot-checked against Stockfish: every proven mate checked is a forced mate
  for the same side.

## xc0 parser
- Game filter: a whole game is dropped when its index `mean_esl` x 1000
  (mean TSL) is above its scenario's p98; without `mean_esl`, `mean_cpl`
  against the scenario's CPL p98. Cutoffs, from 2,000 sampled games per run
  tag across m137_8c8t_selfplay0-17:

  | scenario | TSL p98 | CPL p98 |
  |---|---|---|
  | startpos | 16.1 | 20.9 |
  | UHO | 19.0 | 25.4 |
  | vs_stockfish | 12.7 | 23.1 |
  | pre_opened | 17.1 | 21.5 |
  | pre_opened_mini | 16.4 | 20.5 |
  | vs_leela | 16.7 | 33.1 |
  | random_init | 17.5 | 25.3 |
  | paired_validation | 9.8 | 22.4 |
  | piece_training | 27.8 | 29.5 |
  | piece_odds | - | 23.8 |

- Replay: `init_fen`, then `history_uci[:start_ply]`, then each ply's
  `move_played`. An illegal move drops the game.
- TSL per ply: the run's parquet (`best_absolute`, `played_absolute`) through
  `expected_score_loss`; else the ply's `esl`; else
  `expected_score_loss(0, -cpl)`.
- Policy: the ply's `raw_visits` as shares over the legal moves; legal
  unvisited moves at 0.0.
- WDL: 50% outcome + 50% xc0's search WDL (`best_wdl`), where the outcome
  comes from the cliff walker and the deviation (sampled-move) cuts, reusing
  rescore's `blunder_cut_outcomes` / `deviation_outcomes`. A blunder cut
  point carries SF's WDL before the blunder: the ply's `sf_wdl`, else
  `cp_to_value_tanh` of SF's best eval.
- KLv / KLp: the ply's `kl_value` / `kl`.

### Expert plies (vs_stockfish, paired_validation, vs_leela)
- Only xc0's moves are scored, so expert plies have TSL 0: never a blunder,
  never sent to the teacher, never a cliff cut point.
- SF plies (`sel_method` stockfish, or the vs_stockfish color): xc0 still
  searches on SF's turn. Policy is xc0's visits, blended toward SF's move when
  SF did not play xc0's top move (rescore's `training_data_from_sf`). WDL is
  half the outcome, half SF's own eval. paired_validation is handled as
  vs_stockfish.
- lc0 plies (vs_leela): lc0's visits are the policy; the value is built as
  for an xc0 ply.

### Blunders -> teacher
- Blunders are classified by TSL alone: TSL > 120 for either side. A blunder
  ply is a cliff cut point and is not trained on xc0's visits.
- Its lc0 input planes go to the teacher: bt4, one forward pass, no search,
  batched up to 256 on TRT (own cache, `lc0/trt_cache_pretrain`). Policy is
  bt4's softmax over the legal moves; WDL is bt4's WDL, or hard on a proven
  mate. Source `xc0_lc0`.
- Plies with TSL 50-120 train on xc0's visits but get no "right move,
  always accept" bypass.

### xc0 mate distance
- A nonzero logged `mate_distance` or `xc0_mate_distance` (rescore's merged
  SF / xc0 proof, xc0's own prover) is final: no SF call. `None` is not
  trusted as "no mate".
- The last ply of a game that ends in checkmate is mate in 1.
- Otherwise SF checks plies that look near a mate: parquet |`best_absolute`|
  at the 1200 clip; without a row, |`sf_value`| >= 0.97; without either,
  `best_wdl` W or L >= 0.97.
- SF gets a game's tail as one job (one engine per worker, 150 ms per check,
  async). When it finds a mate, the following plies that match SF's PV in the
  game take the distance decremented along the line, with no new check. A
  worker holds at most 8 games on SF before replay pauses.

## Test results (2026-12-12)
- Correctness (checker over 100k+ samples per run): 0 errors on frame-0
  planes, attacks, castling / STM, legal sets, policy and WDL sums, mate WDL.
  SF confirmed every sampled mate label (80/80, 60/60, 30/30).
- Final test: 300 games from each of selfplay0-17 + 1,000 from each of the 7
  lc0 tars, 8 workers: 3:05 wall, 1,388,620 positions in, 937,211 accepted
  (67.5%), 184 shards, 175 MB. SF limits replay on runs without logged mate
  distances (replay waits on SF ~70%); bt4 keeps up with every blunder.
- Training smoke test: `m137_4g10t_d256s` on those shards, 600 steps at
  batch 256, ~1,460 samples/s: val policy CE 3.37 -> 2.45, WDL CE 1.66 ->
  0.88, policy top-1 7% -> 30%, MCH sign right on 85-98% of mate positions.
  MCH BCE sits near ln 2 because ~97% of targets are 0.5; log the excess over
  the target's entropy instead.
