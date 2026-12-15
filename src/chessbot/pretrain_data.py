"""Pretraining shard format: columnar arrays, pickled and zstd-compressed.

One shard is a dict:
  x        uint8[N, XC0BPA_WIDTH]  xc0-bpa rows
  pol_off  int32[N + 1]            sample i's policy is pol_*[off[i]:off[i+1]]
  pol_idx  int16[M]                legal moves only, 1858 indices
  pol_val  float16[M]              shares; 0.0 = legal but unvisited
  wdl      float16[N, 3]           STM-POV
  md       int8[N]                 mate distance, fullmoves, STM-POV, 0 = none
"""
import os
import pickle
import time
import uuid

import numpy as np
import zstandard

XC0BPA_WIDTH = 1349
# MCH target: signed Hill function of the mate distance; MCH_K is the
# half-strength distance, MCH_P the Hill coefficient
MCH_K = 5.0
MCH_P = 3.0
PLANES_WIDTH = 6 * 12 * 8
META = PLANES_WIDTH + 12 * 64
SHARD_SUFFIX = ".pkl.zst"
ZSTD_LEVEL = 3
PIECES = "PNBRQK"


def mch_target(md):
    """Mate distance (fullmoves, STM-POV, 0 = none) -> MCH target in (-1, 1):
    sign(md) / (1 + (|md| / MCH_K) ^ MCH_P). The tanh head trains with binary
    CE of (mch + 1) / 2 against (target + 1) / 2."""
    md = np.asarray(md, dtype=np.float32)
    return np.sign(md) / (1.0 + (np.abs(md) / MCH_K) ** MCH_P)


def new_shard_path(out_dir):
    return os.path.join(out_dir, f"{int(time.time())}-{uuid.uuid4().hex}{SHARD_SUFFIX}")


def write_shard(shard, path):
    """Atomic write; zstd releases the GIL, so writer threads run in parallel."""
    raw = pickle.dumps(shard, protocol=5)
    data = zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(raw)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return len(data)


def read_shard(path):
    with open(path, "rb") as f:
        return pickle.loads(zstandard.ZstdDecompressor().decompress(f.read()))


def shard_policy(shard, i):
    a, b = shard["pol_off"][i], shard["pol_off"][i + 1]
    return shard["pol_idx"][a:b], shard["pol_val"][a:b]


def frame_bits(x, frame=0):
    """(12, 64) bits of one history frame: us P..K, them P..K, STM-as-white."""
    by = x[frame * 96:(frame + 1) * 96].reshape(12, 8)
    return np.unpackbits(by, axis=1, bitorder="little").reshape(12, 64)


def x_to_fen(x):
    """FEN of the current position in an xc0-bpa row (no history)."""
    bits = frame_bits(x)
    meta = x[META:META + 5]
    black = bool(meta[2] & 64)
    flip = 56 if black else 0
    board = [""] * 64
    for p in range(12):
        us = p < 6
        white_piece = us != black
        ch = PIECES[p % 6]
        for sq in np.nonzero(bits[p])[0]:
            board[int(sq) ^ flip] = ch if white_piece else ch.lower()
    rows = []
    for r in range(7, -1, -1):
        row, empty = "", 0
        for f in range(8):
            c = board[r * 8 + f]
            if c:
                row += (str(empty) if empty else "") + c
                empty = 0
            else:
                empty += 1
        rows.append(row + (str(empty) if empty else ""))
    cast = int(meta[3])
    wk, wq, bk, bq = ((1, 2, 4, 8) if not black else (4, 8, 1, 2))
    cs = (("K" if cast & wk else "") + ("Q" if cast & wq else "")
          + ("k" if cast & bk else "") + ("q" if cast & bq else "")) or "-"
    ep = int(meta[1])
    eps = "-" if ep == 64 else "abcdefgh"[(ep ^ flip) % 8] + str((ep ^ flip) // 8 + 1)
    return f"{'/'.join(rows)} {'b' if black else 'w'} {cs} {eps} {int(meta[0])} 1"
