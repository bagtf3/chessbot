"""Check pretraining shards: every sample's X is decoded back to a FEN, the
board is rebuilt independently and compared, and the labels are sanity-checked.

  - X: frame 0 piece planes, attack counts, ep, castling and STM match a
    fresh encode of the decoded FEN.
  - policy: indices are exactly the legal moves; shares >= 0 and sum to 1.
  - WDL: >= 0, sums to 1; a nonzero mate distance has a one-hot WDL of the
    same sign.
  - mate distance: --sf N samples with a nonzero label are checked with SF.

Usage:
    python scripts/data/check_pretrain_shards.py <shard_dir> [--shards 0] [--sf 40]
"""
import argparse
import glob
import os
import random
from collections import Counter

import numpy as np
import pyfastchess as pf

from xerces import SF_LOC
from xerces.training.pretrain_data import META, PLANES_WIDTH, read_shard, shard_policy, x_to_fen


def check_shard(sh, stats, mates):
    n = len(sh["md"])
    for i in range(n):
        x = sh["x"][i]
        fen = x_to_fen(x)
        b = pf.Board(fen)
        y = b.encode("xc0-bpa")
        if not np.array_equal(x[:96], y[:96]):
            stats["bad_frame0"] += 1
        if not np.array_equal(x[PLANES_WIDTH:META], y[PLANES_WIDTH:META]):
            stats["bad_attacks"] += 1
        if not (x[META + 3] == y[META + 3] and (x[META + 2] & 64) == (y[META + 2] & 64)):
            stats["bad_meta"] += 1
        elif x[META + 1] != y[META + 1]:
            # the encoder keeps a pseudo-legal ep square, a FEN keeps only a legal one
            stats["ep_pseudo"] += 1
        idx, val = shard_policy(sh, i)
        legal = set(b.moves_to_indices(b.legal_moves()))
        if set(idx.tolist()) != legal or len(idx) != len(legal):
            stats["bad_legal"] += 1
        v = val.astype(np.float32)
        if (v < 0).any() or abs(v.sum() - 1) > 0.02:
            stats["bad_policy_sum"] += 1
        stats["policy_entries"] += len(v)
        stats["policy_zero"] += int((v == 0).sum())
        w = sh["wdl"][i].astype(np.float32)
        if (w < -1e-3).any() or abs(w.sum() - 1) > 0.02:
            stats["bad_wdl"] += 1
        md = int(sh["md"][i])
        if md:
            stats["mates"] += 1
            if (md > 0 and w[0] < 0.99) or (md < 0 and w[2] < 0.99):
                stats["bad_mate_wdl"] += 1
            mates.append((fen, md))
        stats["draws"] += int(w[1] > 0.5)
        stats["samples"] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard_dir")
    ap.add_argument("--shards", type=int, default=0, help="random shards to check (0 = all)")
    ap.add_argument("--sf", type=int, default=40, help="mate labels to SF-check")
    ap.add_argument("--sf-time", type=float, default=0.5)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.shard_dir, "*.pkl.zst")))
    if args.shards:
        paths = random.sample(paths, min(args.shards, len(paths)))
    stats, mates = Counter(), []
    for p in paths:
        check_shard(read_shard(p), stats, mates)
    n = max(stats["samples"], 1)
    print(f"{len(paths)} shards, {stats['samples']:,} samples")
    for k in ("bad_frame0", "bad_attacks", "bad_meta", "ep_pseudo", "bad_legal",
              "bad_policy_sum", "bad_wdl", "bad_mate_wdl"):
        print(f"  {k:<16} {stats[k]:,}")
    print(f"  mates {stats['mates']:,} ({stats['mates'] / n:.2%})  draw-heavy WDL "
          f"{stats['draws'] / n:.1%}  policy entries/sample "
          f"{stats['policy_entries'] / n:.1f} (zero share {stats['policy_zero'] / max(stats['policy_entries'], 1):.1%})")

    if args.sf and mates:
        import chess
        import chess.engine
        eng = chess.engine.SimpleEngine.popen_uci(SF_LOC)
        ok = 0
        pick = random.sample(mates, min(args.sf, len(mates)))
        for fen, md in pick:
            sc = eng.analyse(chess.Board(fen), chess.engine.Limit(time=args.sf_time))["score"].relative
            good = sc.is_mate() and (sc.mate() > 0) == (md > 0)
            ok += good
            if not good:
                print(f"  SF disagrees: label {md:+d}  SF {sc}  {fen}")
        eng.quit()
        print(f"  SF-checked mate labels: {ok}/{len(pick)} forced mates for the labelled side")


if __name__ == "__main__":
    main()
