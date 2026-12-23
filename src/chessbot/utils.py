import os
import csv
import json
import numpy as np

import math, random, time, pickle
from pathlib import Path
from time import time as _now

import chess
import chess.engine

from pyfastchess import Board as fastboard

from chessbot import SF_LOC

from collections import deque, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed


MATE_CP = 2500
CLIP_MAX = 1200
# cp at which cp_to_value_tanh gives 0.5
TANH_MID_CP = 150.0
EPS = 1e-12

def cp_to_value(cp):
    #check for mates
    if cp.score() is None:
        return np.clip(cp.score(mate_score=16), -10, 10) / 10
        
    else:
        return np.clip(cp.score() / 1000, -0.95, 0.95)


def cp_to_value_tanh(cp, mid_cp=TANH_MID_CP):
    # scale so tanh(k * mid_cp) == 0.5  ->  k = atanh(0.5) / mid_cp
    k = math.atanh(0.5) / mid_cp

    # clip so checkmates still look much better
    return np.clip(math.tanh(k * cp), -0.97, 0.97)


def expected_score_loss(best_cp, played_cp):
    """STM-POV cp pair -> expected game points given up, 0..1. Expected score
    is (1 + Q) / 2 under any W/D/L split, so this is half the drop in Q."""
    return 0.5 * max(0.0, float(cp_to_value_tanh(best_cp)
                                - cp_to_value_tanh(played_cp)))


def scalar_to_wdl(z):
    """Continuous -1..1 -> WDL, unlike a one-hot game-outcome mapping."""
    z = float(z)
    return np.array([max(z, 0.0), 1.0 - abs(z), max(-z, 0.0)], dtype=np.float32)


def score_to_value_white(board_score):
    # always look from whites perspective
    from_white = board_score.white()
    return cp_to_value(from_white)


def score_to_value_stm_pov(board_score):
    rel_score = board_score.relative
    return cp_to_value(rel_score)


def score_to_value_stm_pov_tanh(board_score, mid_cp=TANH_MID_CP):
    # tanh scale: +mid_cp -> 0.5 win probability
    rel_score = board_score.relative
    raw = rel_score.score()
    if raw is None:
        raw = rel_score.score(mate_score=MATE_CP)
    return cp_to_value_tanh(raw, mid_cp=mid_cp)

def pov_mate(pov_score):
    """Mate distance in moves, STM-POV: +N the side to move mates in N, -N it
    is mated in N, 0 no mate in the search."""
    return pov_score.relative.mate() or 0


def proven_mate(lo, hi, plies, white):
    """pov_mate distance of a proven result: bounds lo == hi (white-POV),
    plies to the end, white the side to move; 0 when not a proven mate."""
    v = lo if white else -lo
    if lo != hi or v == 0:
        return 0
    return (plies + 1) // 2 if v > 0 else -(plies // 2)


def mate_key(m):
    """Sort key for STM-POV mate distances, best for the side to move last:
    being mated (sooner is worse), then no mate, then mating (sooner is
    better)."""
    return (0, -m) if m < 0 else (1, 0) if m == 0 else (2, -m)


def mate_before(m):
    """Mate distance one ply earlier along the line that reached a position
    of mate distance m: a mated side's -N came from the mating side's N+1, a
    mating side's +N from the mated side's -N, and no mate from no mate."""
    return 1 - m if m < 0 else -m


# another method of converting scores
def score_clipped(x, clip_max=CLIP_MAX):
    return np.clip(x.score(mate_score=MATE_CP), -clip_max, clip_max)


def score_cp_white_pov(pov_score):
    return score_clipped(pov_score.white())


def score_cp_stm_pov(pov_score):
    return score_clipped(pov_score.relative)


def sf_eval(b, score_fn=score_to_value_stm_pov, depth=12, engine=None):
    """SF at depth: (value, best move, STM WDL or None, mate distance)."""
    if not isinstance(b, chess.Board):
        b = chess.Board(b.fen())

    new_eng = engine is None
    if new_eng:
        engine = chess.engine.SimpleEngine.popen_uci(SF_LOC)
        engine.configure({"Threads": 1, "Hash": 128})
    try:
        info = engine.analyse(b, limit=chess.engine.Limit(depth=depth),
                              info=chess.engine.INFO_ALL)
    finally:
        if new_eng:
            engine.quit()

    wdl_info = info.get('wdl')
    wdl = ((wdl_info.relative.wins / 1000.0,
            wdl_info.relative.draws / 1000.0,
            wdl_info.relative.losses / 1000.0)
           if wdl_info is not None else None)
    best_move = info.get("pv", [""])[0]
    return score_fn(info['score']), str(best_move), wdl, pov_mate(info['score'])



def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()

    # First, try regular JSON
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fallback: parse line-by-line (JSONL / concatenated objects)
        items = []
        for line in text.splitlines():
            line = line.strip().strip("\x00")
            if line:
                items.append(json.loads(line))
        return items


def save_pickle_atomic(obj, path, tries=0):
    try:
        tmp = str(path) + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, str(path))
    except Exception as e:
        if tries <= 5:
            time.sleep(0.5)
            save_pickle_atomic(obj, path, tries=tries+1)
        else:
            raise e


def rnd(x, n):
    return round(x, n)


def maybe_random_from_list(item):
    if isinstance(item, (list, set)):
        return np.random.choice(item)
    return item


def show_board(board, flipped=False, sleep=0.1):
    import chess.svg
    from IPython.display import SVG, display, clear_output
    clear_output(wait=True)
    display(SVG(chess.svg.board(board=board, flipped=flipped)))
    time.sleep(sleep)
    
    
def mirror_board(board):
    return board.mirror()


def mirror_move(mv: chess.Move) -> chess.Move:
    """Mirror a move through the board center (promotion piece is unchanged)."""
    return chess.Move(
        chess.square_mirror(mv.from_square),
        chess.square_mirror(mv.to_square),
        promotion=mv.promotion
    )


def make_random_move(board):
    if isinstance(board, chess.Board):
        moves = list(board.legal_moves)
        board.push(random.choice(moves))
        return board
    
    if isinstance(board, fastboard):
        moves = list(board.legal_moves())
        board.push_uci(random.choice(moves))
        return board    



def softmax(x):
    x = np.asarray(x, dtype=np.float32)
    x = x - np.max(x)
    y = np.exp(x)
    s = np.sum(y)
    return y / s if s > 0 else np.full_like(y, 1.0 / len(y))


def calc_entropy(visits, normed_only=False):
    # visits: sequence or ndarray of nonneg weights/probs
    if isinstance(visits, list):
        a = np.array(visits, dtype=float, copy=False)
    else:
        a = visits

    if a.size == 0:
        return 0.0 if normed_only else (0.0, 0.0)

    # force negatives to zero (defensive)
    a = np.where(a > 0.0, a, 0.0)

    total = a.sum()
    if total <= 0.0:
        return 0.0 if normed_only else (0.0, 0.0)

    p = a / total
    mask = p > 0.0
    p_mask = p[mask]

    # compute entropy only on positive probs to avoid log2(0)
    ent = - (p_mask * np.log2(p_mask)).sum()

    n = p.size
    norm = ent / np.log2(n) if n > 1 else 0.0

    return norm if normed_only else (ent, norm)


def kl_divergence(p_list, q_list):
    # p and q must be same length lists or arrays
    eps = 1e-12
    p = np.asarray(p_list, dtype=float) + eps
    q = np.asarray(q_list, dtype=float) + eps
    p = p / p.sum()
    q = q / q.sum()
    return np.sum(p * np.log(p / q))


def blend_to_uniform(p, uniform_eps, prior_clip_max):
    """Single-pass blend of a distribution toward uniform.

    eps is the larger of uniform_eps and the amount needed to pull the max mass
    down to prior_clip_max (only when len(p) >= 5). Sum is preserved.
    """
    n = len(p)
    if n == 0:
        return p
    u = 1.0 / n
    eps = uniform_eps
    if prior_clip_max is not None and prior_clip_max < 1.0 and n >= 5:
        top = float(p.max())
        if top > prior_clip_max and top > u:
            eps = max(eps, (top - prior_clip_max) / (top - u))
    if eps <= 0.0:
        return p
    return (1.0 - eps) * p + eps * u


def cross_entropy(p_list, q_list):
    # same p/q convention as kl_divergence: CE(p, q) = -sum(p * log(q))
    eps = 1e-12
    p = np.asarray(p_list, dtype=float) + eps
    q = np.asarray(q_list, dtype=float) + eps
    p = p / p.sum()
    q = q / q.sum()
    return -np.sum(p * np.log(q))


def kl_divergence_bits(p, q, eps=1e-12):
    """KL(p || q) in bits."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.sum() <= 0.0:
        p = np.ones_like(p, dtype=np.float64) / p.size
    else:
        p = p / p.sum()
    if q.sum() <= 0.0:
        q = np.ones_like(q, dtype=np.float64) / q.size
    else:
        q = q / q.sum()
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return np.sum(p * np.log2(p / q))


def ensure_df(df_or_dicts):
    import pandas as pd
    if isinstance(df_or_dicts, pd.DataFrame):
        return df_or_dicts.copy()
    return pd.DataFrame(df_or_dicts).copy()


def plot_sf_simple(df):
    """
    Line plot over epochs showing:
      - wins (total)
      - draws (total)
      - draws as White
      - draws as Black
      - average game length (plies) on a secondary axis
    """
    df = ensure_df(df).sort_values("epoch").reset_index(drop=True)

    ep = df["epoch"].astype(int).values
    wins_total   = df.get("wins",         0).fillna(0).astype(int).values
    draws_total  = df.get("draws",        0).fillna(0).astype(int).values
    white_draws  = df.get("white_draws",  0).fillna(0).astype(int).values
    black_draws  = df.get("black_draws",  0).fillna(0).astype(int).values
    avg_ply      = df.get("avg_ply",    np.nan).values / 5

    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots(figsize=(10,4))

    # counts (left axis)
    ax1.plot(ep, wins_total,  lw=1.5, label="Wins (total)")
    ax1.plot(ep, draws_total, lw=1.5, label="Draws (total)")
    ax1.plot(ep, white_draws, lw=1.2, alpha=0.9, label="Draws as White")
    ax1.plot(ep, black_draws, lw=1.2, alpha=0.9, label="Draws as Black")
    ax1.plot(ep, avg_ply,     lw=1.5, color='gray', label="Avg plies / 5")
    
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Counts")
    ax1.grid(True, alpha=0.3)

    # combined legend
    l1, lab1 = ax1.get_legend_handles_labels()
    ax1.legend(l1, lab1, loc="upper left")

    plt.title("SF600 exhibitions: wins/draws and avg game length")
    plt.tight_layout()
    plt.show()


def stable_softmax(logits):
    # logits: (B,4096) float32
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    s = e.sum(axis=1, keepdims=True)
    return e / (s + 1e-9)


def batch_policy_metrics_from_priors(samples, uniform_eps=0.05, clip_max=0.8):
    """
    Compute policy metrics from per-position prior dicts and visit lists.
    samples: list of (nn_priors_dict, visit_list) where
      nn_priors_dict: {uci: prob}  — raw NN distribution over legal moves
      visit_list:     [(uci, count)] — post-redistribution MCTS visits
    Returns same keys as batch_policy_metrics (excluding mass_on_legal).
    """
    eps_ll = 1e-12
    keys = [
        'policy_ce', 'uniform_ce', 'ce_gain',
        'exp_prob_model', 'exp_prob_uniform',
        'top1_exact', 'avg_top_prob',
        'top1_mass', 'top3_mass', 'top5_mass', 'prob_on_others',
    ]
    acc = {k: 0.0 for k in keys}
    n_valid = 0

    for nn_priors, visits in samples:
        if not nn_priors or not visits:
            continue
        all_ucis = sorted(set(nn_priors.keys()) | {u for u, _ in visits})
        n = len(all_ucis)
        if n == 0:
            continue

        p = np.array([nn_priors.get(u, 0.0) for u in all_ucis], dtype=np.float64)
        p_sum = p.sum()
        if p_sum <= 0:
            continue
        p /= p_sum

        visit_map = {u: float(c) for u, c in visits}
        v = np.array([visit_map.get(u, 0.0) for u in all_ucis], dtype=np.float64)
        v_sum = v.sum()
        if v_sum <= 0:
            continue
        v /= v_sum

        uniform = np.ones(n, dtype=np.float64) / n
        labels = uniform_eps * uniform + (1.0 - uniform_eps) * v
        labels = np.clip(labels, 0.0, clip_max)
        labels /= labels.sum()

        policy_ce  = -np.sum(labels * np.log(p + eps_ll))
        uniform_ce = -np.sum(labels * np.log(uniform + eps_ll))

        label_top1 = int(np.argmax(labels))
        model_top1 = int(np.argmax(p))

        k3 = min(3, n)
        k5 = min(5, n)
        top3_idx = np.argpartition(-labels, k3 - 1)[:k3]
        top5_idx = np.argpartition(-labels, k5 - 1)[:k5]

        support = labels > 0
        support[label_top1] = False

        acc['policy_ce']        += policy_ce
        acc['uniform_ce']       += uniform_ce
        acc['ce_gain']          += uniform_ce - policy_ce
        acc['exp_prob_model']   += float(np.sum(labels * p))
        acc['exp_prob_uniform'] += float(np.sum(labels * uniform))
        acc['top1_exact']       += float(label_top1 == model_top1)
        acc['avg_top_prob']     += float(p[model_top1])
        acc['top1_mass']        += float(p[label_top1])
        acc['top3_mass']        += float(p[top3_idx].sum())
        acc['top5_mass']        += float(p[top5_idx].sum())
        acc['prob_on_others']   += float((p * support).sum())
        n_valid += 1

    if n_valid == 0:
        return {k: float('nan') for k in keys}
    return {k: v / n_valid for k, v in acc.items()}


def next_model_epoch(progress_csv_path):
    """Next model_epoch to write. Row count is wrong when the csv has gaps or
    duplicate epochs (cloned runs, pretrain rows every Nth epoch, partial rows),
    so continue past the max."""
    if not os.path.exists(progress_csv_path):
        return 0

    with open(progress_csv_path, newline="") as f:
        epochs = [float(r["model_epoch"]) for r in csv.DictReader(f)
                  if r.get("model_epoch") not in (None, "")]
    return int(max(epochs)) + 1 if epochs else 0


def policy_metric_rows(logits, labels, mask):
    """Per-row policy metrics, each a (B,) array; batch_policy_metrics is
    their means. mask marks the legal (target-support) moves."""
    eps = 1e-12
    mask = mask > 0.5
    rows = np.arange(labels.shape[0])

    probs = stable_softmax(np.where(mask, logits, -1e6))
    uniform = mask / (mask.sum(axis=1, keepdims=True).astype(np.float32) + eps)

    true_best = labels.argmax(axis=1)
    model_best = probs.argmax(axis=1)

    # top-3 indices by label (unsorted within the 3)
    top3_idx = np.argpartition(-labels, 3 - 1, axis=1)[:, :3]

    return {
        "policy_ce": -np.sum(labels * np.log(probs + eps), axis=1),
        "uniform_ce": -np.sum(labels * np.log(uniform + eps), axis=1),
        # entropy of the target: the floor policy_ce can't go below
        "policy_target_ent": -np.sum(labels * np.log(labels + eps), axis=1),
        "top1_exact": (model_best == true_best).astype(np.float32),
        "avg_top_prob": probs[rows, model_best],
        # mass on label-defined top-1 / top-3
        "top1_mass": probs[rows, true_best],
        "top3_mass": np.take_along_axis(probs, top3_idx, axis=1).sum(axis=1),
        # mass the target puts on its own top-3 -- the ceiling top3_mass can't
        # meaningfully exceed, since labels are blended with uniform_eps/clipped
        "top3_mass_target":
            np.take_along_axis(labels, top3_idx, axis=1).sum(axis=1),
        # raw (unmasked) softmax mass on legal moves
        "mass_on_legal": (stable_softmax(logits) * mask).sum(axis=1),
    }


def policy_metric_means(rows):
    """Means of policy_metric_rows plus the derived columns. policy_kl is
    policy_ce less the target-entropy floor; ce_gain_frac is ce_gain as a
    share of the most it can be for these targets (0 = uniform, 1 = exact)."""
    m = {k: float(np.mean(v)) for k, v in rows.items()}
    ent = m["policy_target_ent"]
    m["ce_gain"] = m["uniform_ce"] - m["policy_ce"]
    m["policy_kl"] = m["policy_ce"] - ent
    m["ce_gain_frac"] = m["ce_gain"] / max(m["uniform_ce"] - ent, 1e-9)
    return m


def batch_policy_metrics(logits, labels, mask):
    return policy_metric_means(policy_metric_rows(logits, labels, mask))


def print_validation(epoch, stats, mass_on_legal=None, mol_coverage=None):
    # name_w derived from actual display labels so columns align
    keys = [
        "value_ce", "policy_ce", "chess_loss",
        "value_mse", "value_corr", "ce_gain",
        "top1_exact", "avg_top",
        "top1_mass", "top3_mass", "top3_mass (target)",
    ]
    name_w = max(len(k) for k in keys)
    num_w = 7
    fmt_num = f"{{value:{num_w}.3f}}"
    def pair(k, v):
        return f"{k:<{name_w}}: {fmt_num.format(value=v)}"
    pfx = f"[epoch {epoch:4d}] [validation]"

    value_ce = stats.get("value_ce", float("nan"))
    chess_loss = stats["policy_ce"] + 4.0 * value_ce
    print(f"{pfx} {pair('value_ce', value_ce)}  "
          f"{pair('policy_ce', stats['policy_ce'])}  "
          f"{pair('chess_loss', chess_loss)}")
    print(f"{pfx} {pair('value_mse', stats['value_mse'])}  "
          f"{pair('value_corr', stats['value_corr'])}  {pair('ce_gain', stats['ce_gain'])}")
    print(f"{pfx} {pair('top1_exact', stats['top1_exact'])}  "
          f"{pair('avg_top', stats['avg_top_prob'])}")
    print(f"{pfx} {pair('top1_mass', stats['top1_mass'])}  "
          f"{pair('top3_mass', stats['top3_mass'])}  "
          f"{pair('top3_mass (target)', stats['top3_mass_target'])}")
    if mass_on_legal is not None:
        cov_str = f" ({mol_coverage:.0%} coverage)" if mol_coverage is not None else ""
        print(f"{pfx} mass_on_legal (est): {mass_on_legal:.4f}{cov_str}")


def score_game_data(model, X, M, Y, epoch, save_path=None, preds=None):
    """ Run model.predict -> plot -> metrics -> return a single-row """
    import pandas as pd
    if preds is None:
        preds = model.predict(X, verbose=0, batch_size=128)
    value_preds = preds[1].ravel()  # (B,) numpy from model.predict

    y_value = Y['value_out']
    targets = y_value.ravel()

    value_mse  = np.mean((value_preds - targets) ** 2)
    value_corr = np.corrcoef(value_preds, targets)[0, 1]

    if save_path is not None:
        pd.DataFrame({"target": targets, "pred": value_preds}).to_csv(
            save_path, index=False)

    policy_logits = preds[0]  # (B,4096)
    policy_true   = Y['policy_logits']
    policy_stats = batch_policy_metrics(policy_logits, policy_true, M)

    # build print dict and call the printer
    print_metrics = {"value_mse": value_mse, "value_corr": value_corr}
    print_metrics.update(policy_stats)
    print_validation(epoch, print_metrics)

    # create DF and return
    eval_df = pd.DataFrame([print_metrics])
    eval_df['model_epoch'] = epoch
    eval_df['n_samples'] = int(np.asarray(targets).shape[0])

    return eval_df


def moving_average_pd(arr, window=15):
    import pandas as pd
    s = pd.Series(arr)
    return s.rolling(window, center=True, min_periods=1).mean().values




def format_time(seconds):
    if seconds < 60:
        return f"{seconds:.3f}s"
    elif seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{int(m)}m {s:.2f}s"
    else:
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        return f"{int(h)}h {int(m)}m {s:.2f}s"


def compact_count(n):
    """Render a big count as 256M / 1.2B so log columns stay narrow."""
    n = float(n)
    for scale, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= scale:
            v = n / scale
            return f"{v:.1f}{suffix}" if abs(v) < 10 else f"{v:.0f}{suffix}"
    return f"{n:.0f}"


def compact_span(seconds):
    """Render a span as its two largest units: 1d13h, 13h04m or 16m24s."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    d, h = divmod(h, 24)
    if d:
        return f"{d}d{h:02d}h"
    if h:
        return f"{h}h{m:02d}m"
    return f"{m}m{s:02d}s"


def make_jsonable(obj):
    """Recursively convert numpy types to built-in Python types so json.dump works.
    - ndarray -> list (obj.tolist())
    - numpy scalar -> int/float/bool via .item()
    - dict/list/tuple -> recurse
    Leaves normal Python objects untouched.
    """
    # numpy array
    if isinstance(obj, np.ndarray):
        return obj.tolist()

    # numpy scalar (int32, float64, bool_, ...)
    if isinstance(obj, (np.generic,)):
        try:
            return obj.item()
        except Exception:
            # fallback: cast with Python builtins
            if np.issubdtype(obj.dtype, np.integer):
                return int(obj)
            if np.issubdtype(obj.dtype, np.floating):
                return float(obj)
            if np.issubdtype(obj.dtype, np.bool_):
                return bool(obj)
            return str(obj)

    # dict: recurse
    if isinstance(obj, dict):
        return {k: make_jsonable(v) for k, v in obj.items()}

    # list/tuple: recurse and keep type as list
    if isinstance(obj, (list, tuple)):
        return [make_jsonable(v) for v in obj]

    # other objects: leave as-is (json.dump will fail if it's unsupported)
    return obj


def find_script(filename, start_file=None):
    """
    Locate filename in the same folder as start_file (or this file),
    then fallback to the current working directory.
    Returns the absolute path as a string.
    Raises FileNotFoundError if not found.
    """
    if start_file:
        base = Path(start_file).resolve().parent
    else:
        base = Path(__file__).resolve().parent

    candidate = base / filename
    if candidate.exists():
        return str(candidate)

    candidate = Path.cwd() / filename
    if candidate.exists():
        return str(candidate)

    raise FileNotFoundError(
        f"{filename} not found in {base} or cwd {Path.cwd()}"
    )


def random_init(plies=5, python_chess=False):
    b = fastboard()
    p = 0
    counter = 0
    limit = int(3*plies)
    while p < plies:
        # safety in case it gets caught in some weird corner
        counter += 1
        if counter > limit:
            # really bad luck, just try again
            return random_init(plies=plies)
        
        moves = b.legal_moves()
        while not len(moves):
            b.unmake()
            moves = b.legal_moves()
            p -= 1
            if p == 0:
                # more bad luck, startover
                return random_init(plies=plies)
        
        b.push_uci(random.choice(moves))
        p += 1
    
    if python_chess:
        b = chess.Board(b.fen())
    
    return b


def greedy_sf_tree_paths(n_pos=5000, multipv=4, thresh=90, margin=120):
    """
    Return a list of UCI move lists (paths) from STARTPOS via greedy BFS.
    Includes STARTPOS as [] and all intermediate paths until n_positions reached.

    Args:
        n_pos : target number of positions (approx; includes STARTPOS)
        multipv     : how many top moves to expand per node
        thresh : only expand moves within (best_cp - cp) <= eval_thresh
        margin : only add paths with abs(cb) within this margin

    Returns:
        paths : list[list[str]] such as:
            [
              ['e2e4'], ['d2d4'], ['c2c4'], ['g1f3'],
              ['e2e4','d7d5'], ... ]
    """
    
    def short_fen(fen):
        return " ".join(fen.split(" ")[:4])
    
    start = chess.Board()
    seed_sans = ["e4", "d4", "c4", "Nf3", "g3", "c3", "f4"]
    replies_sans = ["e5", "c5", "c6", "e6", "Nf6", "d5", "d6", "g6"]

    paths = []
    seen = set()
    q = deque()

    for san in seed_sans:
        mv = start.parse_san(san)
        b2 = start.copy(); b2.push(mv)
        q.append((b2, [mv.uci()]))
        for rep in replies_sans:
            mv_rep = b2.parse_san(rep)
            b3 = b2.copy(); b3.push(mv_rep)
            q.append((b3, [mv.uci(), mv_rep.uci()]))

    eng = chess.engine.SimpleEngine.popen_uci(SF_LOC)
    eng.configure({"Threads": 2, "Hash": 256})
    limit = chess.engine.Limit(depth=20, time=0.075)
    start_time = time.time()
    last_check_in = start_time
    try:
        while q and len(paths) < n_pos:
            now = time.time()
            if now - last_check_in > 20:
                rt = format_time(now - start_time)
                nstr = f"{len(paths)}/{n_pos} completed paths"
                pps = len(paths) / (now - start_time)
                print("[check in]", nstr, f"{pps:.3f} paths/sec. tot run time:", rt)
                last_check_in = now

            board, path = q.popleft()
            key = short_fen(board.fen())
            if key in seen:
                continue

            # For terminal boards, accept and don't expand
            if board.is_game_over():
                seen.add(key)
                paths.append(path)
                continue

            # analyse once, use result both for eval_margin check and expansion
            info = eng.analyse(board, limit=limit, multipv=multipv)
            if not info:
                continue

            # evaluation from White's POV (absolute position eval)
            score = info[0].get("score")
            eval_white = None
            if score is not None:
                eval_white = score_clipped(score.pov(chess.WHITE))

            # skip positions with mate or undefined score when using margin
            if margin is not None:
                if eval_white is None:
                    continue
                if abs(eval_white) > margin:
                    continue

            # passed margin (or margin disabled) -> accept path
            seen.add(key)
            paths.append(path)

            # now expand selected multipv moves (filtered by thresh)
            best_cp = score_clipped(info[0]["score"].pov(board.turn))
            if best_cp is None:
                best_cp = 0

            for d in info:
                sc = score_clipped(d["score"].pov(board.turn))
                if sc is None:
                    continue
                if best_cp - sc > thresh:
                    continue
                if "pv" not in d or not d["pv"]:
                    continue
                mv = d["pv"][0]
                b2 = board.copy()
                b2.push(mv)
                q.append((b2, path + [mv.uci()]))
    finally:
        eng.quit()

    return paths

    
def evaluate_game_sf(moves_uci, start_fen=None, depth=8, mate_cp=MATE_CP):
    def _score_pov_cp(pov_score, white_to_move, mate_cp):
        s = pov_score.white() if white_to_move else pov_score.black()
        return float(np.clip(s.score(mate_score=mate_cp), -CLIP_MAX, CLIP_MAX))

    board = chess.Board() if start_fen is None else chess.Board(start_fen)
    white_cpl, black_cpl = [], []
    best_moves = [0, 0]

    # diag counters
    drops = {
        "no_best_score": 0,
        "mv_illegal": 0,
        "no_played_score": 0,
        "engine_err": 0,
    }

    limit = chess.engine.Limit(depth=int(depth))
    with chess.engine.SimpleEngine.popen_uci(SF_LOC) as eng:
        for idx, u in enumerate(moves_uci):
            if board.is_game_over():
                break

            mv = None
            try:
                mv = chess.Move.from_uci(u)
            except Exception:
                mv = None

            try:
                root_for_best = board.copy(stack=False)
                root_for_play = board.copy(stack=False)
                white_to_move = root_for_best.turn

                bm = eng.play(root_for_best, limit=limit)
                best_uci = bm.move.uci() if (bm and bm.move) else None

                best_info = eng.analyse(
                    root_for_best, limit=limit,
                    info=chess.engine.INFO_SCORE
                )
                best_sc = best_info.get("score")
                best_cp = _score_pov_cp(best_sc, white_to_move, mate_cp)

                played_cp = None
                if mv is not None and mv in root_for_play.legal_moves:
                    played_info = eng.analyse(
                        root_for_play, limit=limit,
                        root_moves=[mv], info=chess.engine.INFO_SCORE
                    )
                    played_sc = played_info.get("score")
                    played_cp = _score_pov_cp(played_sc, white_to_move, mate_cp)
                else:
                    drops["mv_illegal"] += 1

                if best_uci is not None and best_uci == u:
                    best_moves[1 if white_to_move else 0] += 1

                if best_cp is None:
                    drops["no_best_score"] += 1
                if played_cp is None:
                    drops["no_played_score"] += 1

                if (best_cp is not None) and (played_cp is not None):
                    cpl = max(0.0, float(best_cp) - float(played_cp))
                    (white_cpl if white_to_move else black_cpl).append(cpl)

            except (chess.engine.EngineError, ValueError):
                drops["engine_err"] += 1

            # only push legal parsed moves
            if mv is not None and mv in board.legal_moves:
                board.push(mv)
            else:
                # stop if input game is desynced
                break

    # summaries (unchanged)
    def summary(arr):
        if not arr:
            return {"mean_cpl": 0.0, "max_cpl": 0.0, "n": 0}
        n = len(arr)
        return {
            "mean_cpl": round(sum(arr) / n, 3),
            "max_cpl": round(max(arr), 3),
            "n": n,
        }

    white = summary(white_cpl)
    black = summary(black_cpl)
    all_cpl = white_cpl + black_cpl
    overall = round(sum(all_cpl) / len(all_cpl), 3) if all_cpl else 0.0

    total_white_plies = max(1, white["n"])
    total_black_plies = max(1, black["n"])
    bm_rate_white = round(best_moves[1] / total_white_plies, 3)
    bm_rate_black = round(best_moves[0] / total_black_plies, 3)
    bm_overall = round(
        (best_moves[1] + best_moves[0]) /
        (total_white_plies + total_black_plies), 3
    )

    out = {
        "plies": white["n"] + black["n"],
        "white": white,
        "black": black,
        "overall_mean_cpl": overall,
        "best_move_rate_white": bm_rate_white,
        "best_move_rate_black": bm_rate_black,
        "overall_best_move_rate": bm_overall,
        "drops": drops,  # <-- diagnostics
    }
    return out


def evaluate_many_games(games, depth=12, workers=4, mate_cp=MATE_CP):
    def worker(moves, fen):
        return evaluate_game_sf(
            moves_uci=list(moves), start_fen=fen, depth=depth, mate_cp=mate_cp)

    N = len(games)
    results = [None] * N

    with ThreadPoolExecutor(max_workers=int(workers)) as ex:
        futs = {}
        for i, g in enumerate(games):
            futs[ex.submit(worker, g["moves"], g["start_fen"])] = i
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                results[i] = fut.result()
            except Exception:
                results[i] = None

    # keep successful in-order
    results = [r for r in results if r is not None]

    # results is a list of per-game dicts from evaluate_game_sf
    if not results:
        return {"summary": {
            "games": 0,
            "avg_white_mean_cpl": 0.0,
            "avg_black_mean_cpl": 0.0,
            "avg_overall_mean_cpl": 0.0,
            "avg_best_move_rate_white": 0.0,
            "avg_best_move_rate_black": 0.0,
            "avg_overall_best_move_rate": 0.0,
        }, "games": []}
    
    w_means = [r["white"]["mean_cpl"] for r in results]
    b_means = [r["black"]["mean_cpl"] for r in results]
    o_means = [r["overall_mean_cpl"] for r in results]
    
    w_best = [r["best_move_rate_white"] for r in results]
    b_best = [r["best_move_rate_black"] for r in results]
    o_best = [r["overall_best_move_rate"] for r in results]
    
    def avg(xs): 
        return round(sum(xs) / len(xs), 3) if xs else 0.0
    
    summary = {
        "games": len(results),
        "avg_white_mean_cpl": avg(w_means),
        "avg_black_mean_cpl": avg(b_means),
        "avg_overall_mean_cpl": avg(o_means),
        "avg_best_move_rate_white": avg(w_best),
        "avg_best_move_rate_black": avg(b_best),
        "avg_overall_best_move_rate": avg(o_best),
    }
    
    return {"summary": summary, "games": results}


class RateMeter(object):
    def __init__(self, name, interval_s=120.0):
        self.name = name
        self.interval_s = interval_s
        self.t0 = _now()
        self.t_last = self.t0
        self.total = 0
        self.last_total = 0

    def tick(self, n=1):
        self.total += int(n)

    def rate(self):
        # instantaneous rate since last maybe_report (or since start if never called)
        t = _now()
        dtime = t - self.t_last
        dtotal = self.total - self.last_total

        # update for next time
        self.t_last = t
        self.last_total = self.total

        if dtime <= 0:
            return 0.0
        return dtotal / dtime

    def maybe_report(self, extra=""):
        t = _now()
        dt = t - self.t_last
        if dt < self.interval_s:
            return None
        
        rate = self.rate()
        msg = f"{self.name}: {rate:.1f}/s  (total {self.total})"
        if extra:
            msg += f"  {extra}"
        print(msg)
        return rate


# games in the per-SF-scenario score EMA; vs_stockfish's also drives the
# adaptive SF depth in the runner. It starts just inside the runner's lowest
# depth band, so a fresh run opens at validation depth - 2 and earns its way
# up; every other SF scenario starts at 0.5.
SCORE_EMA_SPAN = 200
SCORE_EMA_START = {"vs_stockfish": 0.34}


def score_ema_start(scenario):
    return SCORE_EMA_START.get(scenario, 0.5)


def sf_bucket(vs_sf, sf_flag):
    if not vs_sf:
        return "none"
    return "white" if sf_flag else "black"


def accumulate_game_stats(g, stats, sf_overall, result_is_bot_pov=True):
    """Fold one game's meta into running counters.

    Every field the summary reports is a counter, so the whole-run view is
    accumulated once per game rather than recomputed by rescanning a retained
    list -- which is what makes "all games" O(1) memory.
    """
    scenario = g.get("scenario", "unknown")
    bucket = sf_bucket(g.get("vs_stockfish", False), g.get("stockfish_color"))
    r = g.get("result", 0.0)
    plies = int(g.get("plies", 0))

    r_for_table = r
    if not result_is_bot_pov:
        bot_is_white = not bool(g.get("stockfish_color"))
        r_for_table = r if bot_is_white else -r

    s = stats[(scenario, bucket)]
    s["N"] += 1
    s["plies_sum"] += plies
    if r_for_table > 0:
        s["W"] += 1
    elif r_for_table < 0:
        s["L"] += 1
    else:
        s["D"] += 1

    # one W/D/L line per match scenario (vs SF or lc0): validation,
    # vs_stockfish and vs_leela never pool
    if g.get("vs_stockfish", False):
        opp_is_white = bool(g.get("stockfish_color"))
    elif g.get("vs_leela", False):
        opp_is_white = bool(g.get("lc0_color"))
    else:
        return
    o = sf_overall[scenario]
    o["N"] += 1
    o["plies_sum"] += plies
    # result is WHITE-POV: the bot won iff the opponent lost
    bot_won = r != 0 and ((r < 0) if opp_is_white else (r > 0))
    s = 0.5 if r == 0 else float(bot_won)
    ema = o.get("ema", score_ema_start(scenario))
    o["ema"] = ema + (s - ema) * 2.0 / (SCORE_EMA_SPAN + 1)
    if r == 0:
        o["D"] += 1
    elif bot_won:
        o["W"] += 1
    else:
        o["L"] += 1


LOG_WIDTH = 79


QUALITY = ("cpl", "tsl", "klv", "klp")


class ReportRow:
    """One scenario row: results (W/D/L white-POV) and per-game quality means,
    each game weighted once."""

    def __init__(self):
        self.N = self.W = self.D = self.L = 0
        self.plies = 0
        self.q = {m: [0.0, 0] for m in QUALITY}

    def add_game(self, result, plies, quality):
        self.N += 1
        self.W += result > 0
        self.D += result == 0
        self.L += result < 0
        self.plies += plies
        self.add_quality(quality)

    def add_quality(self, quality):
        for m, v in quality.items():
            if v is not None and np.isfinite(v):
                self.q[m][0] += v
                self.q[m][1] += 1

    def merge(self, other):
        self.N += other.N
        self.W += other.W
        self.D += other.D
        self.L += other.L
        self.plies += other.plies
        for m in QUALITY:
            self.q[m][0] += other.q[m][0]
            self.q[m][1] += other.q[m][1]

    def mean(self, m):
        s, n = self.q[m]
        return s / n if n else None


def report_row_name(scenario, stockfish_color):
    """Paired validation splits by xc0's colour; every other scenario is one
    row, whichever side Stockfish played."""
    if scenario == 'paired_validation':
        return 'val(xc0=blk)' if stockfish_color else 'val(xc0=wht)'
    return scenario


def cell(v, w, spec):
    """A right-aligned table cell, or '-' where there is no value."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return f"{'-':>{w}}"
    return f"{v:>{w}{spec}}"




def print_summary_from_stats(stats, sf_overall, quality=None):
    """
    Pretty-print the scenario table and one bot-vs-Stockfish W/D/L line per
    SF scenario.

    Takes counters rather than a games list, so a caller accumulating them
    incrementally can report on every game ever played without retaining any.
    W/D/L are white won / draw / white lost. quality maps a row name to
    rescore's ReportRow (per-game CPL/TSL/KLv/KLp means); it lags finished
    games by the rescore backlog.
    """
    quality = quality or {}
    counts = defaultdict(lambda: {"N": 0, "W": 0, "D": 0, "L": 0, "plies_sum": 0})
    for (scenario, bucket), s in stats.items():
        c = counts[report_row_name(scenario, bucket == "white")]
        for k in c:
            c[k] += s[k]

    def line(name, c, q):
        n = c["N"]
        wdl = [c[k] for k in "WDL"]
        d_pct = 100 * c["D"] / n if n else None
        plies = c["plies_sum"] / n if n else None
        mean = q.mean if q else (lambda m: None)
        print(f"{name:<17}{n:>6}" + "".join(cell(v, 6, "d") for v in wdl)
              + cell(d_pct, 6, ".1f") + cell(mean('cpl'), 7, ".2f")
              + cell(mean('tsl'), 7, ".2f") + cell(mean('klv'), 6, ".3f")
              + cell(mean('klp'), 6, ".2f") + cell(plies, 6, ".1f"))

    def section(names):
        total_c = {"N": 0, "W": 0, "D": 0, "L": 0, "plies_sum": 0}
        total_q = ReportRow()
        for name in names:
            line(name, counts[name], quality.get(name))
            for k in total_c:
                total_c[k] += counts[name][k]
            if name in quality:
                total_q.merge(quality[name])
        return total_c, total_q

    print(f"{'scenario':<17}{'N':>6}{'W':>6}{'D':>6}{'L':>6}{'D%':>6}"
          f"{'CPL':>7}{'TSL':>7}{'KLv':>6}{'KLp':>6}{'plies':>6}")
    print("-" * LOG_WIDTH)
    names = sorted(counts)
    total_c, total_q = section([n for n in names if not n.startswith("val(")])
    print("-" * LOG_WIDTH)
    line("selfplay total", total_c, total_q)
    vals = sorted((n for n in names if n.startswith("val(")), reverse=True)
    if vals:
        print("-" * LOG_WIDTH)
        total_c, total_q = section(vals)
        line("validation total", total_c, total_q)
    print("-" * LOG_WIDTH)

    # bot vs Stockfish summary per SF scenario (score: W=1, D=0.5, L=0)
    if sf_overall:
        print("=== Match Scoring ===")
    sf_rows = sorted(sf_overall.items())
    wdl_w = max((len(f"{o['W']}/{o['D']}/{o['L']}") for _, o in sf_rows),
                default=0)
    for scenario, o in sf_rows:
        total = o["N"]
        w, d, l = o["W"], o["D"], o["L"]
        avg = (o["plies_sum"] / total) if total else 0.0
        score = ((w + 0.5 * d) / total) if total else 0.0
        label = "validation" if scenario == "paired_validation" else scenario
        wdl = f"{w}/{d}/{l}"
        print(
            f"{label:<12}: {total:>6}  W/D/L={wdl:<{wdl_w}}  "
            f"score={score:.3f} "
            f"(ema{SCORE_EMA_SPAN}={o.get('ema', score_ema_start(scenario)):.3f})  "
            f"avg_plies={avg:.1f}"
        )
    print("~" * LOG_WIDTH)


def ema_step(prev, x, span):
    """Seeded on the first sample so the series does not crawl up from zero."""
    if prev is None:
        return x
    a = 2.0 / (span + 1.0)
    return a * x + (1.0 - a) * prev


def mate_after(p):
    """Mate distance of the position a move of mate distance p leads to."""
    return -(p - 1) if p > 0 else -p


def stm_to_white_wdl(w, white):
    """Flip a WDL between STM and white POV (the flip is its own inverse)."""
    w = np.asarray(w, dtype=np.float32)
    return w if white else w[::-1].copy()
