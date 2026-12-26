"""What a rescored game leaves on disk: its log, index row, controller plies and
analysis rows."""
import json
import os
import pickle
import time
import uuid
from pathlib import Path

import pandas as pd

from xerces import CTRL_MODEL, console
from xerces.analysis.review import load_game_index
from xerces.layout import LineageLayout, run_for_epoch, write_pkl_zst
from xerces.selfplay.ctrl_data import (
    CTRL_SHARD_SIZE, Output, ensure_buffer, selfplay_record)

# STM-POV mate distances (fullmoves, 0 = no mate) in the analysis table: the
# best known from SF and the game line, and xc0's own proof. Int8, null when
# not recorded.
MATE_COLS = ('mate_distance', 'xc0_mate_distance')

# Stored as float16. A float16 sum overflows in pandas, so load_analysis_df
# widens them to float32. root_mch is STM-POV, after search.
HALF_COLS = ('parentQ_white', 'parent_p_draw', 'kl', 'ce', 'root_mch')


def write_lean_record(layout, game_state, cpl_by_ply, reviewable):
    """Transform the fat {header, plies} into the on-disk retrain-ready
    record: STM-POV lean plies (+ fat extras when reviewable), write
    <game_id>.pkl.zst, append the final game_index row, drop the looper .pkl."""
    header = dict(game_state['header'])
    plies_in = game_state['plies']

    out_plies = []
    for i, node in enumerate(plies_in):
        entry = {k: node[k] for k in (
            'stm', 'move_played', 'z_wdl', 'wdl_target', 'policy',
            'kl', 'kl_value')}
        for k in ('abs_ply', 'sel_method', 'xc0_move', 'stop_reason',
                  'best_wdl', 'root_wdl_nn', 'root_mch_nn', 'root_mch', 'xc0bpa', 'raw_visits',
                  'pv_len', 'pv_played_len', 'sf_value', 'sf_wdl', 'mate_distance',
                  'played_mate_distance', 'mate_distance_source',
                  'xc0_move_mate_distance', 'xc0_mate_distance',
                  'xc0_played_mate_distance'):
            entry[k] = node.get(k)
        # the controller's heads at the stop, and per rejected lock
        # (leader uci, stab, qual, root STM Q, D)
        cs = node.get('ctrl_sum')
        if cs:
            entry['ctrl_stab'] = round(cs['stab'], 4)
            entry['ctrl_qual'] = round(cs['qual'], 4)
            entry['ctrl_ext'] = cs['ext']
            entry['ctrl_rej'] = [(m, *(round(x, 4) for x in v))
                                 for m, *v in cs.get('rejections', [])]
            entry['ctrl_rb'] = cs.get('rb', 0)
            entry['ctrl_rb_rej'] = cs.get('rb_rejected', '')
            entry['ctrl_rb_sims'] = cs.get('rb_sims', 0)
            entry['policy_writes'] = cs.get('policy_writes', 0)
        # (TSL, CPL) the move played gained over a thrown-away leader, and an
        # SF ply's (SF move's cp, xc0 pick's cp, swap weight, SF blundered)
        for k in ('ext_gain', 'rb_gain', 'sf_check'):
            if k in node:
                entry[k] = node[k]

        hit = cpl_by_ply.get(i)
        if hit is not None:
            entry['cpl'], entry['cpl_depth'], entry['esl'] = hit

        if reviewable:
            for k in ('sims', 'time', 'expert_move_time', 'avg_depth', 'max_depth',
                      'children_visited', 'total_children', 'pv',
                      'pv_played', 'sharp_by_depth', 'scout'):
                if k in node:
                    entry[k] = node[k]
            entry['candidate_moves'] = node.get('candidate_moves', [])

        out_plies.append(entry)

    cpl_vals = [p['cpl'] for p in out_plies if 'cpl' in p]
    n = len(cpl_vals)
    header['reviewable'] = reviewable
    header['mean_cpl'] = round(sum(cpl_vals) / n, 4) if n else None
    header['mean_bmr'] = round(sum([1 for c in cpl_vals if c == 0]) / n, 4) if n else None
    esl_vals = [p['esl'] for p in out_plies if 'esl' in p]
    header['mean_esl'] = round(sum(esl_vals) / len(esl_vals), 4) if esl_vals else None

    epoch = int(header.get('model_epoch', 0))
    run_num = run_for_epoch(epoch)
    header['run'] = run_num

    record = {'header': header, 'plies': out_plies}
    out_path = layout.game_log_path(header['game_id'], epoch)
    write_pkl_zst(record, out_path)

    append_final_index(layout, header, out_path, run_num)

    old_pkl = game_state.get('pkl_path')
    if old_pkl and old_pkl.lower().endswith('.pkl') and os.path.exists(old_pkl):
        os.remove(old_pkl)
    return record


def append_final_index(layout, header, pkl_zst_path, run_num=None):
    """Append the closed-out game_index_run{N}.json row: the header plus
    the final pkl.zst path, beat_sf, and analysis stats. This row is the
    done marker."""
    if run_num is None:
        run_num = run_for_epoch(header.get('model_epoch', 0))
    beat_sf = False
    if header.get('vs_stockfish'):
        result = header.get('result', 0)
        sf_white = header.get('stockfish_color')
        beat_sf = bool((result > 0 and not sf_white) or (result < 0 and sf_white))

    row = {**header, 'run': run_num, 'pkl_file': pkl_zst_path, 'beat_sf': beat_sf}
    idx_path = layout.game_index_file(run_num)
    os.makedirs(os.path.dirname(idx_path), exist_ok=True)
    with open(idx_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, default=str) + '\n')
        f.flush()


class CtrlDataWriter:
    """Controller trajectory shards, opened on the first game that has one."""

    def __init__(self, layout):
        self.layout = layout
        self.out = None

    def write(self, game_state):
        """The game's labelled controller plies as trajectory records in
        buffers/ctrl/."""
        picks = game_state.get('ctrl_picks')
        if not picks:
            return
        if self.out is None:
            ensure_buffer(self.layout.ctrl_buffer_dir, CTRL_MODEL)
            self.out = Output(self.layout.ctrl_buffer_dir, CTRL_SHARD_SIZE, "rs")
        header, plies = game_state['header'], game_state['plies']
        kept = game_state['ctrl_kept']
        states = {p['ply_idx']: p for p in game_state['ply_states']}
        for i in sorted(kept):
            tr, st = plies[i], states.get(i, {})
            sf = st.get('ctrl_sf')
            if sf is not None:
                rec = selfplay_record(header, i, tr, st['fen'], sf,
                                      st['parentQ_white'], st['parent_p_draw'])
                if rec is not None:
                    self.out.write(rec)


def save_analysis_chunk_simple(run_dir, batch):
    """
    Build a combined-style object for `batch` (list of analysis_out dicts)
    and write it as one pickle into staging/analysis_staging/ with a unique
    filename. No tmp file, no exceptions swallowed.
    """
    staging = LineageLayout(run_dir).analysis_staging_dir
    os.makedirs(staging, exist_ok=True)

    all_dfs = [analysis_out.get("df") for analysis_out in batch]
    all_dfs = [df for df in all_dfs if df is not None]

    # df_all is concat of per-game dfs (or None)
    df_all = pd.concat(all_dfs, ignore_index=True) if all_dfs else None

    chunk_obj = {"df_all": df_all}

    fname = f"{int(time.time())}_{uuid.uuid4().hex}.pkl"
    outp = os.path.join(staging, fname)

    with open(outp, "wb") as f:
        pickle.dump(chunk_obj, f, protocol=pickle.HIGHEST_PROTOCOL)

    return outp


def combine_analysis_staging(run_dir):
    """
    Combine all chunked pickles in staging/analysis_staging into per-run
    Parquet files under analysis/df_runN.parquet (mirroring runs/runN/ and
    game_indices/game_index_runN.json). Only the affected runs are touched.
    Chunk files are removed only after all affected parquets are written.
    """
    layout = LineageLayout(run_dir)
    staging = layout.analysis_staging_dir

    if not os.path.isdir(staging):
        console.out("[combine] no /analysis_staging dir")
        return None

    fns = sorted([fn for fn in os.listdir(staging) if fn.endswith(".pkl")])
    if not fns:
        console.out("[combine] no chunk files in /analysis_staging dir")
        return None

    chunk_dfs = []
    for fn in fns:
        path = os.path.join(staging, fn)
        with open(path, "rb") as f:
            chunk = pickle.load(f)
        cdf = chunk.get("df_all", None)
        if cdf is not None and len(cdf):
            chunk_dfs.append(cdf)

    if not chunk_dfs:
        for fn in fns:
            os.remove(os.path.join(staging, fn))
        return None

    new_df = pd.concat(chunk_dfs, ignore_index=True)

    # columns dropped from the written file are recoverable: ts/scenario/
    # stockfish_color from game_index on game_id; best_cp/played_cp as
    # clip(<absolute> * stm_sign); loss is an exact duplicate of delta
    drop_cols = ['ts', 'scenario', 'stockfish_color',
                 'best_cp', 'played_cp', 'loss']
    new_df = new_df.drop(columns=[c for c in drop_cols if c in new_df.columns])

    # Route rows to runN via explicit 'run' column or game_index fallback
    if 'run' not in new_df.columns or new_df['run'].isna().any():
        gi_rows = load_game_index(run_dir)
        gid_to_run = {
            str(r['game_id']): int(r.get('run', run_for_epoch(r.get('model_epoch', 0))))
            for r in gi_rows if 'game_id' in r
        }
        mapped = new_df['game_id'].astype(str).map(gid_to_run).fillna(0).astype(int)
        if 'run' in new_df.columns:
            new_df['run'] = new_df['run'].fillna(mapped).astype(int)
        else:
            new_df['run'] = mapped
    else:
        new_df['run'] = new_df['run'].astype(int)

    os.makedirs(layout.analysis_dir, exist_ok=True)
    touched_runs = []
    total_games = 0
    for rnum, grp in new_df.groupby('run', sort=True):
        rnum = int(rnum)
        out_pq = layout.analysis_run_file(rnum)
        grp_clean = grp.drop(columns=['run'])
        if os.path.exists(out_pq):
            prev = pd.read_parquet(out_pq)
            merged = pd.concat([prev, grp_clean], ignore_index=True)
        else:
            merged = grp_clean
        merged = (merged.drop_duplicates(['game_id', 'move_num'])
                  .sort_values(['game_id', 'move_num'])
                  .reset_index(drop=True))
        for col in merged.select_dtypes("float64").columns:
            merged[col] = merged[col].astype("float32")
        for col in merged.select_dtypes("int64").columns:
            merged[col] = merged[col].astype("int32")
        for col in MATE_COLS:
            if col in merged:
                merged[col] = merged[col].astype("Int8")
        for col in HALF_COLS:
            if col in merged:
                merged[col] = merged[col].astype("float16")
        tmp_pq = out_pq + ".tmp"
        merged.to_parquet(tmp_pq, index=False, compression="zstd")
        os.replace(tmp_pq, out_pq)
        touched_runs.append(rnum)
        total_games += int(merged['game_id'].nunique())

    console.out(
        f"[combine] updated {len(touched_runs)} analysis parquet(s) "
        f"(run{touched_runs[0]}..run{touched_runs[-1]}, {total_games} games in touched runs)"
    )

    for fn in fns:
        os.remove(os.path.join(staging, fn))
    console.out(f"[combine] removed {len(fns)} chunk files from {Path(staging).name}")

    return {"runs": touched_runs}
