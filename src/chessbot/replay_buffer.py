"""LiveBuffer + primary/replay/historic directory management for the retrain
data pipeline. See replay_buffer_redesign.md for the full design.

Record schema (used uniformly regardless of source file format):
    (x, mask, policy, Y, vwht, pwht, source)
- x: board encoding array (int, model-input token sequence)
- mask: always None. Records written before the sparse-policy change carry a
  1858-element list of 0/1 legal flags here; nothing reads it. The slot is
  kept so tuple arity stays 7 and no element is renumbered.
- policy: either a dense float32[1858] (old records) or a sparse (int16
  indices, float32 values) pair. At ~1.5% density the sparse form is what makes shards cheap to write and
  cheap to unpickle. Detect per record with is_sparse_policy; densify at the
  point of use with densify_policy / stack_policies. Both forms are
  supported indefinitely -- there is no migration pass, and a single shard
  can hold a mix, because run_selfplay reloads remaining_untrained straight
  into the live buffer without normalising. Never densify inside read_shard:
  records staying sparse through the read is the whole point. Primary shards
  self-convert as shuffle_rewrite_primary rewrites them each retrain;
  replay and historic simply age out.
- Y: float32[3] WDL target
- vwht, pwht: value/policy sample weights
- source: provenance tag string for real selfplay data; None for old
  untagged historic records; SEED_SOURCE for the bootstrap-seeded primary/
  remaining_untrained records (see seed_selfplay_buffers), which do carry
  one. For validation grouping (eval_metrics.plot_source) SEED_SOURCE and None
  both map to "historic" -- they are pretrain-distribution records, not
  selfplay output. Anything starting with "lc0" maps to "lc0"; the
  lc0_pv/lc0_blunder/lc0_enrich distinction survives only in the
  print_sample_stats counters. SF_SOURCE marks Stockfish-played plies from
  vs_stockfish games: they train with the xc0 records but stay out of the
  xc0 primary validation slice.
"""
import gzip
import os
import pickle
import random
import time
import uuid

import numpy as np


LIVE_BUFFER_SIZE = 204_800
SHARD_SIZE = 5_120
# correction shards (the fast track) are named apart so a retrain can draw
# one ahead of the rest. The prefix predates the name: shards already
# waiting in primary keep their fast track.
CORRECTION_SHARD_PREFIX = "lc0-"
# train-pool seed shards in primary: pretrain trained on their records, so
# mix_holdout_shards never swaps them into the long-run holdout
NO_SWAP_SHARD_PREFIX = "no-swap-"
PRIMARY_TRIGGER_SHARDS = 288
RETRAIN_PRIMARY_SHARDS = 24
RETRAIN_REPLAY_SHARDS = 24
RETRAIN_LAST_CHANCE_SHARDS = 24
# non-lc0 primary shards read for the held-out fit check only, never trained,
# left in primary for a later retrain
RETRAIN_HOLDOUT_SHARDS = 2
# after each retrain, this fraction of every held-out shard is swapped with
# random records of the lineage's long-run holdout shard (fit_checkin_shard)
HOLDOUT_MIX_FRAC = 0.05
# 0 turns the historic draw off; its validation slice is then empty and skipped
RETRAIN_HISTORIC_SHARDS = 0
REPLAY_SEED_SHARDS = 288
LAST_CHANCE_SEED_SHARDS = 288
HISTORIC_VAL_SEED_SHARDS = 40
HISTORIC_VAL_DRAW_SHARDS = 3
# initial primary fill, left short of the trigger so selfplay supplies the
# last few shards of the first cycle rather than retraining on pure seed
PRIMARY_SEED_SHARDS = 280
SEED_SOURCE = "historic_seeded"
SF_SOURCE = "sf"

# Per-source validation slices (written to eval_<source>.csv when n_val > 0)
VAL_PRIMARY_RECORDS = 5_120
VAL_HISTORIC_RECORDS = 5_120
VAL_LC0_RECORDS = 5_120
VAL_SF_RECORDS = 5_120

# gzip's default is 9, which costs ~4x the write time of 6 for ~4% less disk.
# Shard writes are on the rescorer's thread and run ~96 times per retrain
# cycle, so the trade is heavily in favour of the faster level.
GZIP_LEVEL = 6

POLICY_DIM = 1858


def new_shard_path(out_dir, suffix=".pkl.zst", prefix=""):
    name = f"{prefix}{int(time.time())}-{uuid.uuid4().hex}{suffix}"
    return os.path.join(out_dir, name)


def is_correction_shard(path):
    return os.path.basename(path).startswith(CORRECTION_SHARD_PREFIX)


def is_no_swap_shard(path):
    return os.path.basename(path).startswith(NO_SWAP_SHARD_PREFIX)


def is_lc0_record(record):
    return (record[6] or "").startswith("lc0")


def write_pkl_gz_shard(records, path):
    tmp_path = path + ".tmp"
    with gzip.open(tmp_path, "wb", compresslevel=GZIP_LEVEL) as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, path)


def records_to_v2_shard(records):
    """Pack a list of 7/8-tuple training records into the columnar v2 shard dict
    compatible with pretrain_data.py ({x, pol_off, pol_idx, pol_val, wdl, md}
    plus selfplay metadata vw, pw, source)."""
    n = len(records)
    if n == 0:
        return {
            "x": np.zeros((0, 0), dtype=np.uint8),
            "pol_off": np.zeros(1, dtype=np.int32),
            "pol_idx": np.zeros(0, dtype=np.int16),
            "pol_val": np.zeros(0, dtype=np.float16),
            "wdl": np.zeros((0, 3), dtype=np.float16),
            "md": np.zeros(0, dtype=np.int8),
            "vw": np.zeros(0, dtype=np.float16),
            "pw": np.zeros(0, dtype=np.float16),
            "source": [],
        }

    x = np.stack([np.asarray(r[0]) for r in records])
    pol_idx_parts, pol_val_parts = [], []
    pol_off = np.empty(n + 1, dtype=np.int32)
    pol_off[0] = 0
    wdl = np.empty((n, 3), dtype=np.float16)
    md = np.empty(n, dtype=np.int8)
    vw = np.empty(n, dtype=np.float16)
    pw = np.empty(n, dtype=np.float16)
    source = []

    off = 0
    for i, r in enumerate(records):
        p = r[2]
        if is_sparse_policy(p):
            idx, vals = p
            idx = np.asarray(idx, dtype=np.int16)
            vals = np.asarray(vals, dtype=np.float16)
        else:
            idx, vals = sparsify_policy(p)
            vals = vals.astype(np.float16)
        pol_idx_parts.append(idx)
        pol_val_parts.append(vals)
        off += len(idx)
        pol_off[i + 1] = off
        wdl[i] = np.asarray(r[3], dtype=np.float16)
        vw[i] = float(r[4])
        pw[i] = float(r[5])
        source.append(r[6])
        m = int(r[7]) if len(r) > 7 and r[7] is not None else 0
        md[i] = max(-127, min(127, m))

    pol_idx = np.concatenate(pol_idx_parts) if pol_idx_parts else np.zeros(0, dtype=np.int16)
    pol_val = np.concatenate(pol_val_parts) if pol_val_parts else np.zeros(0, dtype=np.float16)
    return {
        "x": x, "pol_off": pol_off, "pol_idx": pol_idx, "pol_val": pol_val,
        "wdl": wdl, "md": md, "vw": vw, "pw": pw, "source": source,
    }


def v2_shard_to_records(shard):
    """Unpack a columnar v2 shard dict (from pretrain_v2.py or LiveBuffer) into
    8-tuple in-memory records: (x, None, (pol_idx, pol_val), Y, vw, pw, source, md)."""
    x = shard["x"]
    n = len(x)
    pol_off = shard["pol_off"]
    pol_idx = shard["pol_idx"]
    pol_val = shard["pol_val"]
    wdl = shard["wdl"]
    md = shard.get("md")
    vw = shard.get("vw")
    pw = shard.get("pw")
    src = shard.get("source")

    out = []
    for i in range(n):
        a, b = int(pol_off[i]), int(pol_off[i + 1])
        p = (pol_idx[a:b], pol_val[a:b].astype(np.float32))
        y = wdl[i].astype(np.float32)
        v_w = float(vw[i]) if vw is not None else 1.0
        p_w = float(pw[i]) if pw is not None else 1.0
        s_i = src[i] if src is not None else SEED_SOURCE
        m_i = int(md[i]) if md is not None else 0
        out.append((x[i], None, p, y, v_w, p_w, s_i, m_i))
    return out


def write_v2_shard(records, path):
    """Write records as a zstd-compressed columnar v2 shard (.pkl.zst)."""
    from chessbot.pretrain_data import write_shard as _write_zst_shard
    return _write_zst_shard(records_to_v2_shard(records), path)


def sparsify_policy(policy, dim=POLICY_DIM):
    """Dense float32[dim] -> (int16 indices, float32 values) over nonzeros.

    flatnonzero rather than `> 0`: a negative value must round-trip, not be
    silently dropped. int16 holds 1858 with room to spare, but assert so a
    future POLICY_DIM bump fails loudly instead of wrapping negative.
    """
    assert dim <= 32767, f"POLICY_DIM {dim} does not fit int16 indices"
    p = np.asarray(policy, dtype=np.float32)
    idx = np.flatnonzero(p).astype(np.int16)
    return idx, p[idx]


def is_sparse_policy(p):
    """Sparse records carry a 2-tuple; dense ones carry an ndarray."""
    return isinstance(p, tuple)


def densify_policy(p, dim=POLICY_DIM):
    """Either form -> dense float32[dim]."""
    if not is_sparse_policy(p):
        return np.asarray(p, dtype=np.float32)
    idx, vals = p
    out = np.zeros(dim, dtype=np.float32)
    out[idx.astype(np.int32)] = vals
    return out


def stack_policies(records, index=2, dim=POLICY_DIM):
    """(N, dim) dense stack from a list of records in either format, or of
    bare policies when index is None.

    The single densify point. Scatters straight into one preallocated array
    rather than building N intermediates and stacking them.
    """
    out = np.zeros((len(records), dim), dtype=np.float32)
    for i, r in enumerate(records):
        p = r if index is None else r[index]
        if is_sparse_policy(p):
            idx, vals = p
            out[i, idx.astype(np.int32)] = vals
        else:
            out[i] = p
    return out


def normalize_record_arity(records):
    """Normalize records to the 8-tuple schema (x, None, policy, Y, vw, pw, source, md).
    Accepts columnar v2 dicts, 4-tuple historic records, 7-tuple records, or 8-tuples."""
    if isinstance(records, dict):
        return v2_shard_to_records(records)
    if not records:
        return records
    arity = len(records[0])
    if arity == 8:
        return records
    if arity == 7:
        return [(*r, 0) for r in records]
    return [(r[0], None, r[1], r[2], 1.0, 1.0, r[3], 0) for r in records]


def read_pkl_gz_shard(path):
    with gzip.open(path, "rb") as f:
        return normalize_record_arity(pickle.load(f))


def read_shard(path):
    if str(path).lower().endswith(".pkl.zst"):
        from chessbot.pretrain_data import read_shard as _read_zst_shard
        return v2_shard_to_records(_read_zst_shard(path))
    return read_pkl_gz_shard(path)


LIVE_BUFFER_PKL = "live_buffer.pkl"
LIVE_BUFFER_BACKUP_ZST = "live_buffer_backup.pkl.zst"
LIVE_BUFFER_BACKUP_GZ = "live_buffer_backup.pkl.gz"
# the correction buffer's untrained samples, saved beside the live buffer's
CORRECTION_BUFFER_PKL = "correction_buffer.pkl"
CORRECTION_BUFFER_BACKUP_ZST = "correction_buffer_backup.pkl.zst"
CORRECTION_BUFFER_BACKUP_GZ = "correction_buffer_backup.pkl.gz"


def find_live_buffer(run_dir):
    """Path to the untrained-sample carryover in buffers/, or None."""
    buf = os.path.join(run_dir, "buffers")
    for name in (LIVE_BUFFER_PKL, LIVE_BUFFER_BACKUP_ZST, LIVE_BUFFER_BACKUP_GZ):
        p = os.path.join(buf, name)
        if os.path.exists(p):
            return p
    return None


def read_live_buffer(path):
    low = str(path).lower()
    if low.endswith(".pkl.zst"):
        return read_shard(path)
    if low.endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return normalize_record_arity(pickle.load(f))
    with open(path, "rb") as f:
        return normalize_record_arity(pickle.load(f))


def write_pkl_shard_plain(records, path):
    """Atomic tmp-write + swap, uncompressed columnar v2 dict -- for live_buffer.pkl."""
    tmp_path = path + ".tmp"
    payload = records if isinstance(records, dict) else records_to_v2_shard(records)
    with open(tmp_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, path)


def sync_live_buffer(run_dir, records, correction=None):
    """Write live_buffer (plain columnar v2 + zst backup) and optional
    correction_buffer into <lineage>/buffers/."""
    buf = os.path.join(run_dir, "buffers")
    os.makedirs(buf, exist_ok=True)
    pkl_path = os.path.join(buf, LIVE_BUFFER_PKL)
    zst_path = os.path.join(buf, LIVE_BUFFER_BACKUP_ZST)
    write_pkl_shard_plain(records, pkl_path)
    write_v2_shard(records, zst_path)
    if correction is not None:
        write_pkl_shard_plain(correction, os.path.join(buf, CORRECTION_BUFFER_PKL))
        write_v2_shard(correction, os.path.join(buf, CORRECTION_BUFFER_BACKUP_ZST))
    return pkl_path


def read_correction_buffer(run_dir):
    """The saved correction buffer in buffers/, or None."""
    buf = os.path.join(run_dir, "buffers")
    for name in (CORRECTION_BUFFER_PKL, CORRECTION_BUFFER_BACKUP_ZST, CORRECTION_BUFFER_BACKUP_GZ):
        p = os.path.join(buf, name)
        if os.path.exists(p):
            return read_live_buffer(p)
    return None


def list_shard_files(dir_path):
    if not os.path.isdir(dir_path):
        return []
    return sorted(
        os.path.join(dir_path, fn) for fn in os.listdir(dir_path)
        if fn.lower().endswith((".pkl.zst", ".pkl.gz"))
    )


def sample_files(dir_path, n):
    files = list_shard_files(dir_path)
    if len(files) < n:
        raise RuntimeError(f"{dir_path}: need {n} shard files, found {len(files)}")
    return random.sample(files, n)


def sample_records(records, n):
    """Random subset without replacement, for validation draws. Returns the
    whole list (shuffled) if it holds fewer than n."""
    if len(records) <= n:
        return list(records)
    return random.sample(records, n)


def sample_retrain_primary(primary, n):
    """Two random correction shards when 3+ are waiting, one when 1-2 are,
    the rest from the other shards. Further correction shards wait for a
    later retrain."""
    corr = [p for p in primary if is_correction_shard(p)]
    rest = [p for p in primary if not is_correction_shard(p)]
    k = 2 if len(corr) >= 3 else min(1, len(corr))
    return random.sample(corr, k) + random.sample(rest, n - k)


def sample_holdout_primary(primary, taken, n):
    """n non-correction, non-no-swap primary shards outside taken."""
    taken = set(taken)
    rest = [p for p in primary
            if not is_correction_shard(p) and not is_no_swap_shard(p) and p not in taken]
    return random.sample(rest, min(n, len(rest)))


def rotate_to_replay(paths, replay_dir):
    """Move trained primary shards into replay. Both lc0- and no-swap- prefixes
    are dropped: the retrain already shuffled their records in with the others."""
    os.makedirs(replay_dir, exist_ok=True)
    for p in paths:
        name = os.path.basename(p)
        for prefix in (CORRECTION_SHARD_PREFIX, NO_SWAP_SHARD_PREFIX):
            if name.startswith(prefix):
                name = name[len(prefix):]
        os.replace(p, os.path.join(replay_dir, name))


def rotate_to_last_chance(paths, last_chance_dir):
    """Move spent replay shards into last_chance for their 3rd and final pop."""
    os.makedirs(last_chance_dir, exist_ok=True)
    for p in paths:
        os.replace(p, os.path.join(last_chance_dir, os.path.basename(p)))


def write_shard_as(records, path):
    """Write records in the format path's extension names."""
    if str(path).lower().endswith(".pkl.zst"):
        write_v2_shard(records, path)
    else:
        write_pkl_gz_shard(records, path)


def same_sample_format(a, b):
    x, y = np.asarray(a[0][0]), np.asarray(b[0][0])
    return len(a[0]) == len(b[0]) and x.shape == y.shape and x.dtype == y.dtype


def mix_holdout_shards(held_paths, long_path, frac=HOLDOUT_MIX_FRAC):
    """Swap a random frac of each held-out primary shard's records with as
    many random records of the long-run holdout shard, and rewrite every
    shard touched under its own name. The held-out records were never trained
    on, so the long-run shard stays unseen while it tracks the buffers.
    No-swap held-out shards are skipped. Returns the records swapped, 0 when
    no held-out shard is swappable or the shards differ in sample format."""
    held_paths = [p for p in held_paths if not is_no_swap_shard(p)]
    if not held_paths or not long_path or not os.path.exists(long_path):
        return 0
    long_recs = read_shard(long_path)
    loaded = []
    for p in held_paths:
        held = read_shard(p)
        if not held or not same_sample_format(held, long_recs):
            continue
        loaded.append((p, held))
    swapped = 0
    for p, held in loaded:
        k = min(round(frac * len(held)), len(long_recs))
        hi = random.sample(range(len(held)), k)
        li = random.sample(range(len(long_recs)), k)
        for h, l in zip(hi, li):
            held[h], long_recs[l] = long_recs[l], held[h]
        write_shard_as(held, p)
        swapped += k
    if swapped:
        write_shard_as(long_recs, long_path)
    return swapped


def pretrain_val_files(pretrain_dir):
    """Unseen pretrain validation shard paths recorded in pretrain/run_state.json."""
    import json
    state_path = os.path.join(pretrain_dir, "run_state.json")
    if not os.path.exists(state_path):
        return []
    try:
        with open(state_path, encoding="utf-8") as f:
            files = json.load(f).get("val_files", [])
    except Exception:
        return []
    return [p for p in files if os.path.exists(p)]


def ensure_fit_checkin_shard(primary_dir, long_path, n_shards=RETRAIN_HOLDOUT_SHARDS,
                             val_files=None):
    """Auto-seed buffers/fit_checkin.pkl.zst (10,240 records = 2 * SHARD_SIZE)
    on first retrain if missing. Prefers unseen pretrain val_files (read-only);
    falls back to popping n_shards non-correction shards from primary_dir."""
    if not long_path or os.path.exists(long_path):
        return False
    existing_val = [p for p in (val_files or []) if os.path.exists(p)]
    if len(existing_val) >= n_shards:
        chosen = random.sample(existing_val, n_shards)
        merged = []
        for p in chosen:
            merged.extend(read_shard(p))
        os.makedirs(os.path.dirname(long_path), exist_ok=True)
        write_v2_shard(merged, long_path)
        return True
    primary = [p for p in list_shard_files(primary_dir)
               if not is_correction_shard(p) and not is_no_swap_shard(p)]
    if len(primary) < n_shards:
        return False
    chosen = random.sample(primary, n_shards)
    merged = []
    for p in chosen:
        merged.extend(read_shard(p))
    os.makedirs(os.path.dirname(long_path), exist_ok=True)
    write_v2_shard(merged, long_path)
    discard_files(chosen)
    return True


def move_files(paths, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    moved = []
    for p in paths:
        dest = os.path.join(dest_dir, os.path.basename(p))
        os.replace(p, dest)
        moved.append(dest)
    return moved


def discard_files(paths):
    for p in paths:
        os.remove(p)


def seed_replay_buffer(historic_dir, replay_dir, n_files=REPLAY_SEED_SHARDS):
    """Copy n_files chosen at random from historic_dir into replay_dir.
    historic_dir is never written to or modified. No-op if replay_dir
    already has n_files or more (idempotent across restarts)."""
    os.makedirs(replay_dir, exist_ok=True)
    existing = list_shard_files(replay_dir)
    if len(existing) >= n_files:
        return existing

    historic_files = list_shard_files(historic_dir)
    if len(historic_files) < n_files:
        raise RuntimeError(
            f"historic dir {historic_dir}: need {n_files} files, "
            f"found {len(historic_files)}")

    needed = n_files - len(existing)
    chosen = random.sample(historic_files, needed)
    seeded = []
    for src in chosen:
        dest = os.path.join(replay_dir, os.path.basename(src))
        with open(src, "rb") as fin, open(dest + ".tmp", "wb") as fout:
            fout.write(fin.read())
        os.replace(dest + ".tmp", dest)
        seeded.append(dest)
    return existing + seeded


class LiveBuffer:
    """In-RAM record pool, replaces the flat rescorer.training_data list.
    Flushes shard_size records at random (without replacement) to
    primary_dir as pkl.gz whenever it fills to capacity."""

    def __init__(self, primary_dir, capacity=LIVE_BUFFER_SIZE,
                 shard_size=SHARD_SIZE, counts=None):
        self.primary_dir = primary_dir
        self.capacity = capacity
        self.shard_size = shard_size
        self.records = []
        # opening-repetition slot per record, parallel to self.records.
        # REWEIGHT_INELIGIBLE means the record is never reweighted (past the
        # ply window, or lc0); None means no key was recorded, and maybe_flush
        # re-derives it from the record's own x. Kept alongside rather than
        # inside the record so the on-disk schema stays a 7-tuple.
        self.keys = []
        self.counts = counts

    def __len__(self):
        return len(self.records)

    def append(self, record, key=None):
        self.records.append(record)
        self.keys.append(key)

    def extend(self, records, keys=None):
        self.records.extend(records)
        self.keys.extend(keys if keys is not None else [None] * len(records))

    def load_records(self, records, key=None):
        """Replace the pool wholesale. Used by the state-reload and
        remaining_untrained paths, whose records outlive the key list; None
        keys make maybe_flush re-derive each slot from the record's own x, so a
        restart weights its carryover identically to records that never left
        memory."""
        self.records = list(records)
        self.keys = [key] * len(self.records)

    def take(self, n):
        """Remove n records at random, returned with their keys."""
        idx = set(random.sample(range(len(self.records)), n))
        chunk = [r for i, r in enumerate(self.records) if i in idx]
        chunk_keys = [k for i, k in enumerate(self.keys) if i in idx]
        self.records = [r for i, r in enumerate(self.records) if i not in idx]
        self.keys = [k for i, k in enumerate(self.keys) if i not in idx]
        return chunk, chunk_keys

    def write_shard(self, chunk, chunk_keys, prefix=""):
        """Opening counts decay once per shard written; repeated openings are
        thinned by rescore's admit sampling, not reweighted here."""
        if self.counts is not None:
            self.counts.decay()

        os.makedirs(self.primary_dir, exist_ok=True)
        path = new_shard_path(self.primary_dir, prefix=prefix)
        write_v2_shard(chunk, path)
        return path

    def maybe_flush(self):
        """Write one shard if at capacity. Returns the written path, or
        None if not yet full. Call in a loop if bulk-loading (e.g. from
        remaining_untrained.pkl) could fill more than one shard at once."""
        if len(self.records) < self.capacity:
            return None
        return self.write_shard(*self.take(self.shard_size))

    def flush_all_ready(self):
        """Drain every full shard currently available. Returns list of
        written paths."""
        written = []
        while True:
            path = self.maybe_flush()
            if path is None:
                break
            written.append(path)
        return written


def flush_correction_shards(buffer, n=SHARD_SIZE):
    """Every n correction records go out as one pure correction shard.
    Returns written paths."""
    written = []
    while len(buffer) >= n:
        written.append(buffer.write_shard(
            *buffer.take(n), prefix=CORRECTION_SHARD_PREFIX))
    return written
