"""Post-retrain validation reporting: 5 unified eval_*.csv files (overall,
historic, xc0, lc0, sf) and validation_latest.png."""
import csv
import os

import numpy as np
import pandas as pd

from xerces.training.replay_buffer import SEED_SOURCE, SF_SOURCE
from xerces.utils import policy_metric_means

EVAL_CSVS = {
    "overall": "eval_overall.csv",
    "historic": "eval_historic.csv",
    "xc0": "eval_xc0.csv",
    "lc0": "eval_lc0.csv",
    "sf": "eval_sf.csv",
}

POLICY_W, VALUE_W, MCH_W = 1.0, 1.0, 0.5
HN_Q = 0.9
HN_MCH = 0.3
QUIET_Q = 0.5

# Validation provenance buckets. seaborn "deep" blue/orange/green, keyed by
# name so a source that is absent this round leaves the others' colors alone.
SOURCE_COLORS = {'xc0': '#4C72B0', 'lc0': '#DD8452', 'historic': '#55A868',
                 'sf': '#C44E52'}
SOURCE_ORDER = ('xc0', 'lc0', 'sf', 'historic')


def plot_source(source):
    """Collapse a record's provenance tag to a plot bucket. SEED_SOURCE and
    untagged old records are both pretrain-distribution data, so both
    read as historic. Every teacher record is tagged plain 'lc0'."""
    if source is None or source == SEED_SOURCE:
        return 'historic'
    if source.startswith('lc0'):
        return 'lc0'
    if source == SF_SOURCE:
        return 'sf'
    return 'xc0'


def last_total_samples(csv_dir):
    """Latest cumulative optimizer sample count across eval_overall.csv and
    eval_historic.csv (0 if neither exists or has a samples column)."""
    best = 0
    for name in (EVAL_CSVS["overall"], EVAL_CSVS["historic"]):
        path = os.path.join(csv_dir, name)
        if not os.path.exists(path):
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                v = r.get("samples")
                if v not in (None, ""):
                    try:
                        best = max(best, int(float(v)))
                    except ValueError:
                        pass
    return best


def mch_metrics_block(mch_pred, wdl_true, md_true):
    """MCH validation metrics matching scripts/train/pretrain_v2.py exactly."""
    from xerces.training.train_pytorch import mch_targets_and_weights

    mch = np.asarray(mch_pred, dtype=np.float64).reshape(-1)
    md = np.asarray(md_true, dtype=np.int8).reshape(-1)
    mch_t, mch_w = mch_targets_and_weights(wdl_true, md)
    mch_t = mch_t.astype(np.float64)
    mch_w = mch_w.astype(np.float64)

    prob_pred = np.clip(0.5 * (mch + 1.0), 1e-6, 1.0 - 1e-6)
    prob_tgt = np.clip(0.5 * (mch_t + 1.0), 1e-6, 1.0 - 1e-6)
    bce = -(prob_tgt * np.log(prob_pred) + (1.0 - prob_tgt) * np.log(1.0 - prob_pred))
    ent = -(prob_tgt * np.log(prob_tgt) + (1.0 - prob_tgt) * np.log(1.0 - prob_tgt))

    mch_ce = float((bce * mch_w).mean())
    mch_kl = float(((bce - ent) * mch_w).mean())

    mate = md != 0
    tq = wdl_true[:, 0] - wdl_true[:, 2]
    hn = (np.abs(tq) >= HN_Q) & ~mate
    quiet = (np.abs(tq) < QUIET_Q) & ~mate

    def mean_or_nan(x):
        return float(x.mean()) if len(x) else float("nan")

    return {
        "mch_ce": mch_ce,
        "mch_kl": mch_kl,
        "mch_mate_mae": mean_or_nan(np.abs(mch[mate] - mch_t[mate])),
        "mch_mate_sign": mean_or_nan(np.sign(mch[mate]) == np.sign(md[mate])),
        "mch_hn_fp": mean_or_nan(np.abs(mch[hn]) > HN_MCH),
        "mch_quiet_abs": mean_or_nan(np.abs(mch[quiet])),
    }


def metrics_block(g):
    if not g or not len(g['wdl_pred']):
        return None
    eps = 1e-7
    pp = np.array(g['wdl_pred'], dtype=np.float64)
    pt = np.array(g['wdl_true'], dtype=np.float64)
    pp = np.clip(pp, eps, 1 - eps)
    pp /= pp.sum(axis=1, keepdims=True)

    # scalar value for correlation: expected score from WDL
    pred_v = pp[:, 0] - pp[:, 2]
    true_v = pt[:, 0] - pt[:, 2]
    ce = float(-np.mean(np.sum(pt * np.log(pp), axis=1)))
    ent = float(-np.mean(np.sum(pt * np.log(np.clip(pt, eps, 1.0)), axis=1)))
    mse = float(np.mean((pred_v - true_v) ** 2))
    corr = float(np.corrcoef(pred_v, true_v)[0, 1]) if len(pred_v) > 1 else 0.0

    # Same metrics pretraining validates with, on the same target-support
    # mask it uses (legal moves), so every column lines up across the
    # pretrain/selfplay seam. Exclude zero-policy-weight rows (proven-mate
    # defender plies) from policy metrics while keeping them in value/MCH.
    pm = g.get('policy_valid')
    if pm is not None:
        pm = np.asarray(pm, dtype=bool)
        if pm.any():
            out = policy_metric_means({k: v[pm] for k, v in g['policy'].items()})
            avg_top_prob_t = float(np.mean(g['top_prob_target'][pm]))
        else:
            out = {k: float('nan') for k in (
                *g['policy'].keys(), 'ce_gain', 'policy_kl', 'ce_gain_frac')}
            avg_top_prob_t = float('nan')
    else:
        out = policy_metric_means(g['policy'])
        avg_top_prob_t = float(np.mean(g['top_prob_target']))
    out.update({
        'value_ce': ce,
        'value_q_mse': mse,
        'value_q_corr': corr,
        'value_target_ent': ent,
        'value_wdl_kl': ce - ent,
        'draw_bias': float(np.mean(pp[:, 1] - pt[:, 1])),
        'value_bias': float(np.mean(pred_v - true_v)),
        'n_val': int(len(g['wdl_pred'])),
        'avg_top_prob_target': avg_top_prob_t,
    })

    mch_pred = g.get('mch_pred')
    md_true = g.get('md_true')
    if mch_pred is not None and md_true is not None and len(mch_pred) == len(pp):
        out.update(mch_metrics_block(mch_pred, pt, md_true))
        out['val_loss'] = POLICY_W * out['policy_ce'] + VALUE_W * ce + MCH_W * out['mch_ce']
    else:
        out['val_loss'] = POLICY_W * out['policy_ce'] + VALUE_W * ce
    return out


def combine_slices(parts):
    if not parts:
        return None
    combined = {
        'wdl_pred': np.concatenate([g['wdl_pred'] for g in parts]),
        'wdl_true': np.concatenate([g['wdl_true'] for g in parts]),
        'source': [s for g in parts for s in g['source']],
        'policy': {
            k: np.concatenate([g['policy'][k] for g in parts])
            for k in parts[0]['policy']
        },
        'top_prob_target': np.concatenate([g['top_prob_target'] for g in parts]),
    }
    if any('policy_valid' in g for g in parts):
        combined['policy_valid'] = np.concatenate([
            np.asarray(g['policy_valid'], dtype=bool)
            if 'policy_valid' in g else np.ones(len(g['wdl_pred']), dtype=bool)
            for g in parts
        ])
    if all(g.get('mch_pred') is not None and g.get('md_true') is not None for g in parts):
        combined['mch_pred'] = np.concatenate([g['mch_pred'] for g in parts])
        combined['md_true'] = np.concatenate([g['md_true'] for g in parts])
    return combined


def report_validation(epoch, csv_dir, slices, train_stats=None, samples=None,
                      overall_slice=None, n_predicted=None, min_counts=None):
    """Write the 5 unified eval_*.csv files and validation_latest.png.

    Slice keys: 'xc0' (or legacy 'primary'), 'historic', 'lc0', 'sf'.
    Per-source CSVs are only written when n_val >= min_counts[src] (default 1).
    eval_overall.csv always receives 1 row per retrain, scored on overall_slice
    (all of A.1) when provided, carrying cumulative optimizer `samples`,
    `model_epoch`, `n_val`, `n_predicted`, and all `train_stats` (train vitals
    + before/after C and D.1/D.2/D.3 summaries).
    """
    if csv_dir.endswith(".csv"):
        csv_dir = os.path.dirname(csv_dir)
    os.makedirs(csv_dir, exist_ok=True)
    min_counts = min_counts or {}

    # Normalize 'primary' -> 'xc0' so both caller conventions work
    by_source = {
        "xc0": slices.get("xc0") if "xc0" in slices else slices.get("primary"),
        "historic": slices.get("historic"),
        "lc0": slices.get("lc0"),
        "sf": slices.get("sf"),
    }

    # internal key -> csv column. Names match pretrain_v2.py EVAL_COLS so
    # eval_historic.csv stacks seamlessly across the pretrain/selfplay seam.
    col_map = {
        'val_loss': 'val_loss',
        'value_ce': 'value_ce',
        'policy_ce': 'policy_ce',
        'mch_ce': 'mch_ce',
        'mch_kl': 'mch_kl',
        'value_wdl_kl': 'value_wdl_kl',
        'value_q_mse': 'value_q_mse',
        'value_q_corr': 'value_q_corr',
        'policy_kl': 'policy_kl',
        'top1_exact': 'top1_exact',
        'avg_top_prob': 'avg_max_prob',
        'top1_mass': 'top1_mass',
        'top3_mass': 'top3_mass',
        'mch_mate_mae': 'mch_mate_mae',
        'mch_mate_sign': 'mch_mate_sign',
        'mch_hn_fp': 'mch_hn_fp',
        'mch_quiet_abs': 'mch_quiet_abs',
        'draw_bias': 'draw_bias',
        'value_bias': 'value_bias',
        'value_target_ent': 'value_target_ent',
        'policy_target_ent': 'policy_target_ent',
        'uniform_ce': 'uniform_ce',
        'ce_gain': 'ce_gain',
        'ce_gain_frac': 'ce_gain_frac',
        'top3_mass_target': 'top3_mass_target',
        'mass_on_legal': 'mass_on_legal',
        'avg_top_prob_target': 'avg_top_prob_target',
    }

    def round_val(v):
        if isinstance(v, (float, np.floating)):
            return round(float(v), 6) if np.isfinite(v) else np.nan
        return v

    def append_row(path, row):
        if not os.path.exists(path):
            pd.DataFrame([row]).to_csv(path, index=False)
            return
        # positional append rather than concat avoids pandas all-NA dtype
        # deprecation warnings when new columns appear
        all_df = pd.read_csv(path)
        cols = list(dict.fromkeys(list(all_df.columns) + list(row)))
        all_df = all_df.reindex(columns=cols)
        all_df.loc[len(all_df)] = [row.get(c, np.nan) for c in cols]
        all_df.to_csv(path, index=False)

    def build_row(block, include_extras=False):
        row = {
            'samples': int(samples) if samples is not None else np.nan,
            'model_epoch': int(epoch),
            'n_val': int(block['n_val']) if block else 0,
        }
        if include_extras and n_predicted is not None:
            row['n_predicted'] = int(n_predicted)
        if include_extras and train_stats:
            for k, v in train_stats.items():
                col = 'grad_norm_mean' if k == 'gn_mean' else k
                row[col] = round_val(v)
        if block:
            for k, col in col_map.items():
                if k in block:
                    row[col] = round_val(block[k])
        return row

    # 1. Per-source CSVs: write only when n_val meets that source's floor
    for src_key in ("historic", "xc0", "lc0", "sf"):
        block = metrics_block(by_source[src_key])
        floor = int(min_counts.get(src_key, 1))
        if block and block['n_val'] >= floor:
            append_row(os.path.join(csv_dir, EVAL_CSVS[src_key]),
                       build_row(block, include_extras=False))

    # 2. Overall eval_overall.csv: 1 guaranteed row per selfplay retrain
    if overall_slice is not None and len(overall_slice['wdl_pred']):
        overall_block = metrics_block(overall_slice)
        plot_parts = [overall_slice]
        if by_source["historic"] is not None and len(by_source["historic"]['wdl_pred']):
            plot_parts.append(by_source["historic"])
        plot_src = combine_slices(plot_parts)
    else:
        parts = [g for g in by_source.values() if g is not None and len(g['wdl_pred'])]
        plot_src = combine_slices(parts)
        overall_block = metrics_block(plot_src) if plot_src is not None else None
    append_row(os.path.join(csv_dir, EVAL_CSVS["overall"]),
               build_row(overall_block, include_extras=True))

    if plot_src is not None:
        plot_g = {
            'wdl_pred': plot_src['wdl_pred'],
            'wdl_true': plot_src['wdl_true'],
            'source': plot_src['source'],
            'top1_mass': plot_src['policy']['top1_mass'],
            'top3_mass': plot_src['policy']['top3_mass'],
            'policy_valid': plot_src.get('policy_valid'),
        }
        save_validation_plots(
            epoch, os.path.join(csv_dir, 'validation_latest.png'), plot_g)


def save_validation_plots(epoch, out_path, g):
    """Single 5-panel figure over the combined validation slices, split by
    provenance wherever a split is meaningful."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if not len(g['wdl_pred']):
        return

    sqrt3_2 = np.sqrt(3) / 2
    max_scatter = 5000
    eps = 1e-9

    pp = np.clip(np.array(g['wdl_pred'], dtype=np.float64), eps, 1.0)
    pp /= pp.sum(axis=1, keepdims=True)
    pt = np.array(g['wdl_true'], dtype=np.float64)
    src = np.array([plot_source(s) for s in g['source']])

    pred_v = pp[:, 0] - pp[:, 2]
    true_v = pt[:, 0] - pt[:, 2]
    per_ce = -np.sum(pt * np.log(pp), axis=1)
    mean_ce = np.mean(per_ce)
    mse = np.mean((pred_v - true_v) ** 2)
    corr = np.corrcoef(pred_v, true_v)[0, 1] if len(pred_v) > 1 else 0.0

    present = [s for s in SOURCE_ORDER if (src == s).any()]
    n = len(pred_v)
    width = 0.8 / max(len(present), 1)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Epoch {epoch}: validation  n={n}", fontsize=12)

    # one shared source legend -- per-axes legends collide with the
    # rotated bar value labels on the grouped panels
    fig.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=SOURCE_COLORS[s], label=s)
                 for s in present],
        loc='upper right', ncol=len(present), fontsize=9, framealpha=0.9,
    )

    def grouped(ax, labels, per_source, fmt, title, ylabel, ylim=None):
        xpos = np.arange(len(labels))
        span = max(abs(v) for vals in per_source.values() for v in vals) or 1.0
        pad = span * 0.03
        for i, s in enumerate(present):
            off = (i - (len(present) - 1) / 2) * width
            ax.bar(xpos + off, per_source[s], width=width * 0.9,
                   color=SOURCE_COLORS[s], label=s)
            for x, v in zip(xpos + off, per_source[s]):
                ax.text(x, v + (pad if v >= 0 else -pad), fmt.format(v),
                        ha='center', va='bottom' if v >= 0 else 'top',
                        fontsize=7, rotation=90)
        ax.set_xticks(xpos)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if ylim is None:
            ax.margins(y=0.30)
        else:
            ax.set_ylim(*ylim)

    # largest source first so it does not paint over the smaller ones
    per_plot = max_scatter // max(len(present), 1)
    counts = {s: int((src == s).sum()) for s in present}
    for s in sorted(present, key=lambda s: -counts[s]):
        m = np.flatnonzero(src == s)
        take = np.random.choice(m, min(per_plot, len(m)), replace=False)
        axes[0, 0].scatter(true_v[take], pred_v[take], s=4, alpha=0.18,
                           c=SOURCE_COLORS[s])
    axes[0, 0].set_xlabel("target value (W-L)")
    axes[0, 0].set_ylabel("pred value (W-L)")
    axes[0, 0].set_title(f"value scatter  MSE={mse:.3f}  r={corr:.3f}")
    # drawn largest-first so big sources do not bury small ones, but
    # legended in canonical order with opaque proxy markers -- the live
    # handles inherit the scatter alpha and are unreadable at this size
    axes[0, 0].legend(
        handles=[plt.Line2D([], [], marker='o', linestyle='', markersize=6,
                            color=SOURCE_COLORS[s], label=f"{s} (n={counts[s]})")
                 for s in present],
        loc='upper left', fontsize=8, framealpha=0.9)

    pm = g.get('policy_valid')
    pm = np.ones(n, dtype=bool) if pm is None else np.asarray(pm, dtype=bool)
    masses = {
        s: [float(np.mean(g[f'top{k}_mass'][(src == s) & pm]))
            if np.any((src == s) & pm) else 0.0
            for k in (1, 3)]
        for s in present
    }
    grouped(axes[0, 1], ['top1', 'top3'], masses, '{:.3f}',
            'policy top-k mass by source', 'mass', ylim=(0, 1.0))

    idx = np.random.choice(n, min(max_scatter, n), replace=False)
    tx = 0.5 * pp[idx, 0] + pp[idx, 1]
    ty = sqrt3_2 * pp[idx, 0]
    axes[0, 2].plot([0.5, 1.0, 0.0, 0.5], [sqrt3_2, 0.0, 0.0, sqrt3_2], 'k-', lw=0.8)
    sc = axes[0, 2].scatter(
        tx, ty, s=4, alpha=0.4,
        c=per_ce[idx], cmap='RdYlGn_r', vmin=0, vmax=2.0,
    )
    cbar = fig.colorbar(sc, ax=axes[0, 2], shrink=0.8)
    thresholds = np.arange(0, 2.01, 0.25)
    cdf_vals = [np.mean(per_ce <= t) for t in thresholds]
    cbar.set_ticks(thresholds)
    cbar.set_ticklabels([f'{t:.2f}  ({v:.2f})' for t, v in zip(thresholds, cdf_vals)])
    axes[0, 2].text(0.5, sqrt3_2 + 0.03, 'W', ha='center', va='bottom', fontsize=9)
    axes[0, 2].text(1.03, -0.03, 'D', ha='left', va='top', fontsize=9)
    axes[0, 2].text(-0.03, -0.03, 'L', ha='right', va='top', fontsize=9)
    axes[0, 2].set_aspect('equal')
    axes[0, 2].axis('off')
    axes[0, 2].set_title(f'WDL ternary  mean CE={mean_ce:.3f}', pad=18)

    wdl_labels = ['W', 'D', 'L']
    bias = {s: np.mean(pp[src == s] - pt[src == s], axis=0) for s in present}
    ce_comp = {
        s: -np.mean(pt[src == s] * np.log(pp[src == s]), axis=0)
        for s in present
    }

    grouped(axes[1, 0], wdl_labels, bias, '{:+.4f}',
            'WDL bias by source', 'mean(pred - target)')
    axes[1, 0].axhline(0, color='black', lw=0.8)

    grouped(axes[1, 1], wdl_labels, ce_comp, '{:.4f}',
            f'CE by component  total={mean_ce:.3f}',
            'mean CE contribution (nats)')

    axes[1, 2].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
