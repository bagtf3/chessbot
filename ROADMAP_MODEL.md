# Roadmap: Model and Training Data

Planned and candidate work on the network, its heads, and what it trains
on.

## Masked policy CE (live in sp14 from epoch 804)
Policy CE is masked to legal moves; the smartgate legality BCE is gone from
the loss and the logs. Retrains from epoch 804 on use it.
- Clean fallback: the epoch-803 model and its Adam / scaler / LW state, saved
  in the sp14 run dir as `m137_8c8t_selfplay14_model_safe803.pt` and
  `train_ckpts/*_safe803.pt`. Games and shards from 803 and before are
  pre-change.
- Back-out: revert the masked CE commit in `train_pytorch.py`, then copy the
  `_safe803` files over the live names (drop the suffix).
- Watch: held-out policy and value CE, grad norms and clips per retrain.

## Next-gen model

**Status (2026-12-15):** pretraining `m137_4g10t_d256s` with
`scripts/train/pretrain_v2.py` (see `XERCES_DECEMBER_UPGRADE.md` item 6).

- Pretrain and deploy the 25-30M model with smolgen, masked policy CE
  instead of SmartGate, and the other features planned for it.
- Encoding: **xc0-bpa** (locked). One uint8 row per position: 6 frames x 12
  piece bitboards, 12x64 attack counts, 5 meta bytes (hmc, ep square,
  rep/stm bits, castling, frames present). The model unpacks the bits on
  the GPU (multiply + floor, exact in fp16), so the host does no casts.
  pyfastchess writes it (`xc0bpa_inplace`, `xc0bpa_ring`, `LEAF_XC0BPA`).
- Architecture: **`m137_4g10t_d256s`** won the speed test. 4 split-gate
  convs, 10 SwiGLU tx blocks at 256 with smolgen (one shared generator), the
  last writing 512. Per-square WDL + tanh MCH value head with separate WDL
  and MCH gates; from/to policy at 512; no smartgate.

### Speed test (2026-12-12, ORT+TRT fp16, samples/s)

| model | bs16 | bs256 |
|---|---|---|
| m13-7 prod (xc0h) | 4,716 | 11,505 |
| m137f_2g_4d256_4d512s | 5,567 | 11,013 |
| **m137_4g10t_d256s** | 4,637 | 10,788 |
| m137f_4g8t_4d256_4d512 | 5,377 | 10,757 |
| m137f_4c8t_4d256_4d512 | 5,020 | 10,673 |
| m137s_8c8t_d256_smolgen | 4,316 | 10,561 |
| m137f_4g_8d256_2d512s | 4,837 | 10,291 |
| m137f_4g_4d256_4d512s | 4,981 | 10,198 |

All next-gen rows use xc0-bpa. Findings:
- Encoding cost is noise: on prod, xc0h, xc0ha and xc0-bpa land within 1%
  at bs256. TRT accepts uint8 input.
- Convs are the most expensive layers: each split-gate conv costs ~3.5-5%,
  more at small batch.
- Plain + prod-gated convs vs split-gate convs: same speed. Split-gate keeps
  every residual write gated linear.
- 512-wide tx blocks cost more than 256 ones. Smolgen on four 512 blocks
  costs ~5-7%; ten smolgen blocks at 256 beat 4 at 256 + 4 at 512.
- A smolgen block is ~1.07M params at either width.
- Attack maps are control maps, not legality: the ep square counts as
  pawn-attacked only as an empty diagonal, the ep-capturable pawn is not
  marked, castling comes only from the meta bits. Kept as is.

### Named model outputs
- The model output is still a tuple told apart by length (2 = old model,
  3 = MCH). Name the outputs once through `forward`, both losses,
  `make_pt_infer`, the ONNX export and `infer_ort_trt.py`, so the next head
  does not touch every reader.

## Mate distance head (MDH)

**Superseded (2026-12-15)** by the MCH head (tanh mate closeness,
`sign(d) / (1 + (|d| / k)^p)`) in the next-gen model; labels from the
pretrain rebuild. It also sits atop Q in PUCT, unlike the plan below.

- A radar plus distance: 0 when quiet, rising as a forced mate gets close.
  Preferred over MLH: our games end early (resign, eval draw, syzygy, max
  length), so game-length labels are cut short.
- t1-big's MLH (2026-11-11, ~9.4k endgame positions): ranks SF mate
  distance with Spearman 0.78, radar AUC 0.87, but adds only ~1 pt over the
  prior at picking SF's best move, all within ~10 plies of mate.
- Labels: SF mate distances from rescore and MateLock++ proofs.
- Shape: softmax buckets for "we mate in" / "we get mated in" plus "none",
  horizon ~20 plies. Radar = `1 - p_none`; closeness from bucket means.
- Uses: radar triggers the MateLock++ scout; closeness breaks ties only when
  Q is saturated; for + against as a sharpness signal. Q stays pure.
- Build after MateLock++ (`ROADMAP_SEARCH.md`), once labels accumulate.

## More unbalanced openings

- The UHO book is roughly +99 to +149; look for more unbalanced books.
- Curriculum can be the difference maker: compute should go where it
  matters most.

## Is the lc0 teacher working?

- Two signals: lc0-slice validation (`eval_progress_lc0.csv`) improves, and
  xc0's ESL inaccuracy and blunder rates fall.
- The lc0 slice moves with what the streams send, so read trends within a
  stream regime. Blunder rates are the steadier read.
- Track blunder rates per epoch next to the lc0 metrics, split by scenario,
  so curriculum shifts don't pass for improvement.
