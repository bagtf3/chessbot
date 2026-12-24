"""Search-controller training data: label rules, the SF restricted search and
trajectory shard I/O shared by the collector and rescore, and the record
rescore builds from a selfplay ply (CTRL_SELFPLAY_DATA.md)."""
import json
import os
import pickle
import random

import chess
import chess.engine
import numpy as np
from pyfastchess import (
    BOARD_FEATURE_NAMES, CHECK_IN_FEATURE_NAMES, CTRL_FEATURE_VERSION,
    NN_FEATURE_NAMES)

from chessbot.effort_scale import bin_key
from chessbot.experimentation.runner import (
    Unpickler, is_equiv, sf_eval_from_score)

SCHEMA_VERSION = 1
XC0_EQUIV_RULE = "v1"
EXPERT_RULE = "v1"
XC0_EQUIV_VISITS = 0.05     # share of the winner's visits
XC0_EQUIV_Q = 0.02
XC0_EQUIV_WINDOW = 3        # check-ins whose leaders are candidates
CTRL_SHARD_SIZE = 10240
# the looper's pick reasons; rescore keeps every probe and extension
PICK_ORDER = ("probe", "ext", "random")


def xc0_equiv_set(winner, recent_leaders, stats, visits_frac, q_tol):
    """The winner plus any recent leader within visits_frac of the winner's
    visits and q_tol STM-POV Q of it. stats: uci -> (N, n_done, q_stm)."""
    out = [winner]
    wn, wd, wq = stats[winner]
    for m in dict.fromkeys(recent_leaders):
        if m == winner or m not in stats:
            continue
        n, d, q = stats[m]
        if (d > 0 and wd > 0 and abs(n - wn) <= visits_frac * wn
                and abs(q - wq) <= q_tol):
            out.append(m)
    return out


def expert_set(baseline, evals):
    """Moves SF-equivalent to the teacher's best. baseline: (uci, SfEval)
    from an unrestricted search; evals: uci -> SfEval, each searched
    restricted to that move. The baseline move itself always counts."""
    best_uci, best_ev = baseline
    return {m for m, ev in evals.items() if m == best_uci or is_equiv(best_ev, ev)}


def build_targets(moves, stage_ids, stage_sets, expert, judged):
    """targets[T, 2] and target_valid[T, 2]: column 0 stability (the move
    is in its stage's xc0 set), column 1 quality (the move is in the expert
    set). Quality is valid only for moves the teacher judged."""
    t = len(moves)
    targets = np.zeros((t, 2), np.float32)
    valid = np.zeros((t, 2), bool)
    for i, (m, s) in enumerate(zip(moves, stage_ids)):
        if stage_sets[s] is not None:
            targets[i, 0] = m in stage_sets[s]
            valid[i, 0] = True
        if m in judged:
            targets[i, 1] = m in expert
            valid[i, 1] = True
    return targets, valid


def restricted_infos(eng, board, ucis, limit, info=chess.engine.INFO_SCORE):
    """uci -> SF info of the search restricted to ucis: one MultiPV search
    over all of them, which at a fixed depth scores every line exactly; a
    move it does not report is searched alone."""
    ucis = list(dict.fromkeys(u for u in ucis if u))
    out = {}
    if len(ucis) > 1:
        for i in eng.analyse(board, limit, multipv=len(ucis), info=info,
                             root_moves=[chess.Move.from_uci(u) for u in ucis]):
            u = i["pv"][0].uci() if i.get("pv") else None
            if u in ucis and u not in out and "score" in i:
                out[u] = i
    for u in ucis:
        if u not in out:
            out[u] = eng.analyse(board, limit, info=info,
                                 root_moves=[chess.Move.from_uci(u)])
    return out


def shard_paths(out_dir, prefix=""):
    if not os.path.isdir(out_dir):
        return []
    head = f"trajectories_{prefix}"
    return sorted(os.path.join(out_dir, f) for f in os.listdir(out_dir)
                  if f.startswith(head) and f.endswith(".pkl"))


def read_shard_ids(path):
    """Trajectory IDs in one shard. A partial record left by a crash is cut
    off the end so later appends stay readable."""
    ids, good = [], 0
    with open(path, "rb") as f:
        while True:
            try:
                rec = Unpickler(f).load()
            except (EOFError, pickle.UnpicklingError):
                break
            ids.append(rec["trajectory_id"])
            good = f.tell()
    if good < os.path.getsize(path):
        with open(path, "r+b") as f:
            f.truncate(good)
    return ids


def iter_shard(path):
    """One shard's trajectory records, one at a time."""
    with open(path, "rb") as f:
        while True:
            try:
                yield Unpickler(f).load()
            except EOFError:
                return


class Output:
    """Records appended to sharded pickle streams
    (trajectories_<prefix>_<shard>.pkl) under out_dir."""

    def __init__(self, out_dir, shard_size, prefix):
        self.out_dir = out_dir
        self.shard_size = shard_size
        self.prefix = prefix
        self.shard, self.in_shard = 0, 0
        paths = shard_paths(out_dir, prefix + "_")
        if paths:
            self.shard = int(paths[-1][-9:-4])
            self.in_shard = len(read_shard_ids(paths[-1]))

    def write(self, rec):
        if self.in_shard >= self.shard_size:
            self.shard, self.in_shard = self.shard + 1, 0
        path = os.path.join(self.out_dir,
                            f"trajectories_{self.prefix}_{self.shard:05d}.pkl")
        with open(path, "ab") as f:
            pickle.dump(rec, f, protocol=pickle.HIGHEST_PROTOCOL)
        self.in_shard += 1


def feature_meta():
    """The meta.json fields train_controller checks before loading shards."""
    return {"schema_version": SCHEMA_VERSION, "feature_version": CTRL_FEATURE_VERSION,
            "context_feature_names": list(NN_FEATURE_NAMES) + list(BOARD_FEATURE_NAMES),
            "checkin_feature_names": list(CHECK_IN_FEATURE_NAMES)}


def ensure_buffer(out_dir, ctrl_model):
    """The selfplay controller buffer dir with its meta.json."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "meta.json")
    meta = {**feature_meta(), "source": "selfplay", "ctrl_model": ctrl_model,
            "rules": {"xc0_equiv": XC0_EQUIV_RULE, "expert": EXPERT_RULE}}
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old.get("feature_version") != meta["feature_version"]:
            raise ValueError(f"[ctrl data] {out_dir} holds feature_version "
                             f"{old.get('feature_version')!r}, not "
                             f"{meta['feature_version']!r}")
        return
    with open(path, "w") as f:
        json.dump(meta, f, indent=1)


def select_kept(picks, n_moves, keep_frac, rng=random):
    """Plies rescore labels from one game. picks: ply -> pick reason;
    n_moves: the game's xc0 controller moves. Every probe and extension is
    kept, then random picks until keep_frac of n_moves."""
    kept = {k for k, why in picks.items() if why in ("probe", "ext")}
    pool = sorted(k for k, why in picks.items() if why == "random")
    room = int(round(keep_frac * n_moves)) - len(kept)
    if room > 0:
        kept |= set(rng.sample(pool, min(room, len(pool))))
    return kept


def selfplay_record(header, ply_i, tr, fen, sf, parent_q, parent_d):
    """One kept selfplay ply as a collector-format trajectory record, or None
    when it has no check-ins. tr: the ply's tree data (payload in tr["ctrl"]);
    sf: the rescore SF result with ctrl_baseline and ctrl_evals."""
    rec = tr["ctrl"]
    root_n = np.asarray(rec["root_n"], np.int32)
    if len(root_n) == 0:
        return None
    stm = bool(tr["stm"])
    flip = 1.0 if stm else -1.0
    leaders = [m or "" for m in rec["leader"]]
    winner = tr.get("xc0_move") or tr["move_played"]
    stats = {c["uci"]: (int(c["visits"]), int(c["visits"]), flip * float(c["Q"]))
             for c in tr.get("candidate_moves", [])}
    if winner not in stats:
        return None
    recent = leaders[-XC0_EQUIV_WINDOW:]
    xc0_set = xc0_equiv_set(winner, recent, stats, XC0_EQUIV_VISITS, XC0_EQUIV_Q)

    best_uci, base = sf["ctrl_baseline"]
    evals = sf["ctrl_evals"]
    expert = expert_set((best_uci, base), evals)
    stage_ids = np.zeros(len(leaders), np.int32)
    targets, valid = build_targets(leaders, stage_ids, [xc0_set], expert, set(evals))

    cs = tr.get("ctrl_sum") or {}
    abs_ply = int(tr.get("abs_ply") or 0)
    game_id = str(header.get("game_id"))
    position = {
        "init_fen": header.get("init_fen"), "uci_path": None, "fen": fen,
        "short_fen": " ".join(fen.split()[:4]), "best_move": best_uci,
        "best_cp": base.cp_stm, "played_move": tr["move_played"],
        "played_cp": evals[winner].cp_stm if winner in evals else None,
        "cpl_depth": base.depth, "game_id": game_id, "abs_ply": abs_ply,
        "parentQ_white": parent_q, "parent_p_draw": parent_d,
        "run_tag": str(header.get("run_tag", "")), "stratum": tr["ctrl_pick"],
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "trajectory_id": f"{game_id}:{ply_i}",
        "position_group_id": f"{game_id}:{abs_ply}",
        "effort_bin": bin_key(abs_ply, float(np.nan_to_num(parent_q)),
                              float(np.nan_to_num(parent_d))),
        "position_selection_id": tr["ctrl_pick"],
        "position": position,
        "context": np.asarray(rec["context"], np.float32),
        "checkins": np.asarray(rec["features"], np.float32),
        "root_visits": root_n,
        "checkpoint_move": leaders,
        "stage_id": stage_ids,
        "targets": targets,
        "target_valid": valid,
        "probs": np.asarray(rec["probs"], np.float32),
        "stages": [{"stage_id": 0, "start_sims": int(root_n[0]),
                    "ceiling": int(cs.get("sims_max_start") or tr.get("sims_max") or 0),
                    "final_ceiling": int(tr.get("sims_max") or 0),
                    "reference": {"checkin": len(leaders) - 1, "sims": int(root_n[-1]),
                                  "how": tr.get("stop_reason"), "winner": winner,
                                  "recent_leaders": recent,
                                  "children": {m: stats[m] for m in stats},
                                  "xc0_set": xc0_set},
                    "approved": None, "expert": None}],
        "continuation": None,
        "end_reason": tr.get("stop_reason"),
        "final_sims": int(tr.get("sims") or root_n[-1]),
        "teacher": {"depth": base.depth, "rule": EXPERT_RULE,
                    "baseline_move": best_uci, "baseline": base, "evals": evals,
                    "expert_set": sorted(expert)},
        "xc0_equiv_rule": XC0_EQUIV_RULE,
        "search": {"min_decision": int(tr.get("ctrl_min_stop") or 0),
                   "initial_ceiling": int(cs.get("sims_max_start")
                                          or tr.get("sims_max") or 0)},
        "dirichlet_eps": header.get("dirichlet_eps"),
        "sampled": winner != tr["move_played"],
        "scenario": header.get("scenario"),
        "rebuilds": int(cs.get("rb", 0)),
    }


def sf_ctrl_evals(infos, depth):
    """uci -> SfEval from restricted_infos output."""
    return {u: sf_eval_from_score(i["score"], depth) for u, i in infos.items()
            if "score" in i}

