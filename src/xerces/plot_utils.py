import os
import numpy as np
import pandas as pd


def moving_average_pd(arr, window=15):
    s = pd.Series(arr)
    return s.rolling(window, center=True, min_periods=1).mean().values


def plot_training_progress(metrics_history, epoch=None, ma_max=50, hide_first=10,
                           min_rows=2, title=None):
    """
    metrics_history: pd.DataFrame or dict-like with columns used below.
    Each panel shows raw data as a pale line and MA as a bold line.
    hide_first: leading rows to drop from the panels. The MA is still
    computed over the full series, so trimming here only changes what is
    drawn -- pre-slicing the frame instead would drop these rows AND then
    drop hide_first more on top.
    min_rows: bail out below this many *plotted* rows. Gating on the epoch
    number instead breaks the moment a run rebases its counter to 0.
    title: suptitle on both figures, to tell one progress file from another.
    """
    import matplotlib.pyplot as plt

    df = metrics_history.copy()

    def col_vals(name):
        if name in df.columns:
            return df[name].tolist()
        return []

    if epoch is None:
        if "model_epoch" in df.columns and len(df):
            epoch = int(max(df["model_epoch"]))
        else:
            epoch = len(df)

    N = len(df)
    n_plot = N - hide_first
    if n_plot < min_rows:
        return

    ma_window = min(ma_max, max(3, int(n_plot * 0.2)))
    if ma_window % 2 == 0:
        ma_window += 1

    # x is model_epoch where available -- row index is meaningless once the
    # file mixes pretrain (every 20) with selfplay (every retrain)
    if "model_epoch" in df.columns and N:
        x_full = np.asarray(df["model_epoch"], dtype=float)
        x_label = "model epoch"
    else:
        x_full = np.arange(N)
        x_label = "row"
    start = hide_first
    xs = x_full[start:]

    def plot_panel(ax, raw, label, color=None, title=None):
        """Scatter raw points + MA line. raw is a full-length np array."""
        ma = moving_average_pd(raw, window=ma_window)[start:]
        raw_seg = raw[start:]
        kw = dict(color=color) if color else {}
        if raw_seg.size:
            ax.plot(xs, raw_seg, alpha=0.25, lw=0.8, label=label, **kw)
        if ma.size:
            ax.plot(xs, ma, lw=2, label=f"MA{ma_window}", **kw)
        if title:
            ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.legend(fontsize=8)
        return ma

    # figure 1: 2x2
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    if title:
        fig.suptitle(title, fontsize=12)

    # policy CE
    raw = np.array(col_vals("policy_ce") or [])
    if raw.size:
        plot_panel(axes[0, 0], raw, "policy_ce", title="policy CE (nats)")

    # CE gain vs uniform
    raw = np.array(col_vals("ce_gain") or [])
    if raw.size:
        plot_panel(axes[0, 1], raw, "ce_gain", title="CE gain vs uniform")

    # value MSE (+optional value CE on twin axis)
    ax = axes[1, 0]
    raw_mse = np.array(col_vals("value_q_mse") or [])
    raw_ce  = np.array(col_vals("value_ce")  or [])
    have_ce = raw_ce.size > 0 and not np.all(np.isnan(raw_ce))

    if have_ce:
        ma_mse = moving_average_pd(raw_mse, window=ma_window)[start:] if raw_mse.size else np.array([])
        raw_mse_seg = raw_mse[start:] if raw_mse.size else np.array([])
        l_handles = []
        if raw_mse_seg.size:
            ax.plot(xs, raw_mse_seg, alpha=0.25, lw=0.8, color="tab:blue")
        if ma_mse.size:
            l1, = ax.plot(xs, ma_mse, color="tab:blue", lw=2, label=f"MSE MA{ma_window}")
            l_handles.append(l1)
        ax.set_ylabel("value MSE", color="tab:blue")
        ax.tick_params(axis="y", labelcolor="tab:blue")

        ax_ce = ax.twinx()
        ma_ce = moving_average_pd(raw_ce, window=ma_window)[start:]
        raw_ce_seg = raw_ce[start:]
        if raw_ce_seg.size:
            ax_ce.plot(xs, raw_ce_seg, alpha=0.25, lw=0.8, color="tab:orange")
        if ma_ce.size:
            l2, = ax_ce.plot(xs, ma_ce, color="tab:orange", lw=2, label=f"CE MA{ma_window}")
            l_handles.append(l2)
        ax_ce.set_ylabel("value CE", color="tab:orange")
        ax_ce.tick_params(axis="y", labelcolor="tab:orange")
        ax.set_title("value MSE / CE")
        if l_handles:
            ax.legend(handles=l_handles, fontsize=8)
    else:
        if raw_mse.size:
            plot_panel(ax, raw_mse, "mse", title="value MSE")

    # value corr
    raw = np.array(col_vals("value_q_corr") or [])
    if raw.size:
        plot_panel(axes[1, 1], raw, "corr", title="value corr")

    plt.tight_layout()

    # figure 2: 2x3
    fig2, axs2d = plt.subplots(2, 3, figsize=(15, 8))
    if title:
        fig2.suptitle(title, fontsize=12)
    axs = axs2d[0]

    # top1 / top3
    ax = axs[0]
    t1 = np.array(col_vals("top1_mass"))
    t3 = np.array(col_vals("top3_mass"))
    any_top = any(a.size for a in (t1, t3))
    if not any_top:
        ax.text(0.5, 0.5, "no top-k data", ha="center", va="center")
        ax.set_axis_off()
    else:
        colors = ["tab:blue", "tab:orange"]
        for arr, label, c in zip((t1, t3), ("top1", "top3"), colors):
            if arr.size:
                ax.plot(xs, arr[start:], alpha=0.25, lw=0.8, color=c)
                ma = moving_average_pd(arr, window=ma_window)[start:]
                ax.plot(xs, ma, lw=2, color=c, label=f"{label} MA{ma_window}")
        ax.set_title("mean top-k mass")
        ax.set_xlabel(x_label)
        ax.legend(fontsize=8)

    # train loss vs val loss (replaces old mass_on_legal)
    ax = axs[1]
    vl = np.array(col_vals("val_loss"), dtype=float)
    tl = np.array(col_vals("train_loss"), dtype=float)
    if not vl.size and not tl.size:
        ax.text(0.5, 0.5, "missing: val_loss / train_loss", ha="center", va="center")
        ax.set_axis_off()
    else:
        for arr, label, c in ((vl, "val_loss", "tab:blue"), (tl, "train_loss", "tab:orange")):
            if arr.size and not np.all(np.isnan(arr)):
                ax.plot(xs, arr[start:], alpha=0.25, lw=0.8, color=c)
                ma = moving_average_pd(arr, window=ma_window)[start:]
                ax.plot(xs, ma, lw=2, color=c, label=f"{label} MA{ma_window}")
        ax.set_title("val vs train loss")
        ax.set_xlabel(x_label)
        ax.legend(fontsize=8)

    # avg_max_prob & top1_exact
    ax = axs[2]
    avg_tp  = np.array(col_vals("avg_max_prob"))
    t1_exact = np.array(col_vals("top1_exact"))
    if not avg_tp.size and not t1_exact.size:
        ax.text(0.5, 0.5, "missing: avg_max_prob / top1_exact", ha="center", va="center")
        ax.set_axis_off()
    else:
        plotted = False
        for arr, label, c in (
            (avg_tp,   "avg_max_prob", "tab:blue"),
            (t1_exact, "top1_exact",   "tab:orange"),
        ):
            if arr.size:
                ax.plot(xs, arr[start:], alpha=0.25, lw=0.8, color=c)
                ma = moving_average_pd(arr, window=ma_window)[start:]
                ax.plot(xs, ma, lw=2, color=c, label=f"{label} MA{ma_window}")
                plotted = True
        if plotted:
            ax.set_title("avg_max_prob & top1_exact")
            ax.set_xlabel(x_label)
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "no data", ha="center", va="center")
            ax.set_axis_off()

    # bottom row: MCH KL / mate MAE, KL ratio, grad norm mean / max
    axs_b = axs2d[1]
    ax = axs_b[0]
    mkl = np.array(col_vals("mch_kl"), dtype=float)
    mmae = np.array(col_vals("mch_mate_mae"), dtype=float)
    if mkl.size and not np.all(np.isnan(mkl)):
        l_h = []
        ax.plot(xs, mkl[start:], alpha=0.25, lw=0.8, color="tab:blue")
        l1, = ax.plot(xs, moving_average_pd(mkl, window=ma_window)[start:],
                      lw=2, color="tab:blue", label=f"mch_kl MA{ma_window}")
        l_h.append(l1)
        ax.set_ylabel("mch_kl", color="tab:blue")
        ax.tick_params(axis="y", labelcolor="tab:blue")
        if mmae.size and not np.all(np.isnan(mmae)):
            ax2 = ax.twinx()
            ax2.plot(xs, mmae[start:], alpha=0.25, lw=0.8, color="tab:orange")
            l2, = ax2.plot(xs, moving_average_pd(mmae, window=ma_window)[start:],
                           lw=2, color="tab:orange", label=f"mate_mae MA{ma_window}")
            l_h.append(l2)
            ax2.set_ylabel("mate_mae", color="tab:orange")
            ax2.tick_params(axis="y", labelcolor="tab:orange")
        ax.set_title("MCH KL / mate MAE")
        ax.set_xlabel(x_label)
        ax.legend(handles=l_h, fontsize=8)
    else:
        val_loss = np.array(col_vals("val_loss"))
        if val_loss.size:
            plot_panel(ax, val_loss, "val_loss", title="val loss")
        else:
            ax.text(0.5, 0.5, "missing: mch_kl / val_loss", ha="center", va="center")
            ax.set_axis_off()

    # KL = CE less the target-entropy floor, so the ratio is error vs error
    ax = axs_b[1]
    v_kl = np.array(col_vals("value_wdl_kl"), dtype=float)
    p_kl = np.array(col_vals("policy_kl"), dtype=float)
    if v_kl.size and p_kl.size and not np.all(np.isnan(v_kl)):
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(p_kl != 0, v_kl / p_kl, np.nan)
        plot_panel(ax, ratio, "value_wdl_kl/policy_kl", title="value KL / policy KL")
    else:
        ax.text(0.5, 0.5, "missing: value_wdl_kl / policy_kl",
                ha="center", va="center")
        ax.set_axis_off()

    ax = axs_b[2]
    gn = np.array(col_vals("grad_norm_mean"), dtype=float)
    gn_max = np.array(col_vals("grad_norm_max"), dtype=float)
    if gn.size and not np.all(np.isnan(gn)):
        plot_panel(ax, gn, "gn_mean", color="tab:blue", title="grad norm mean / max")
        if gn_max.size and not np.all(np.isnan(gn_max)):
            ax.plot(xs, gn_max[start:], alpha=0.25, lw=0.8, color="tab:red")
            ax.plot(xs, moving_average_pd(gn_max, window=ma_window)[start:],
                    lw=1.5, color="tab:red", label=f"gn_max MA{ma_window}")
            ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "missing: grad_norm_mean", ha="center", va="center")
        ax.set_axis_off()

    plt.tight_layout()

    # figure 3 (optional): MCH health, before->after C & D, vitals
    has_fig3 = any(
        c in df.columns and not df[c].isna().all()
        for c in ("mch_hn_fp", "holdout_after_loss", "d_primary_after_loss",
                  "act_trunk_max", "wd", "fit_samp_s")
    )
    if has_fig3:
        fig3, ax3 = plt.subplots(2, 3, figsize=(15, 8))
        if title:
            fig3.suptitle(f"{title}  --  MCH / before->after / health", fontsize=12)

        # (0,0) MCH calibration: mate_sign (right) + hn_fp & quiet_abs (left)
        ax = ax3[0, 0]
        hn = np.array(col_vals("mch_hn_fp"), dtype=float)
        qa = np.array(col_vals("mch_quiet_abs"), dtype=float)
        ms = np.array(col_vals("mch_mate_sign"), dtype=float)
        if hn.size or qa.size or ms.size:
            lh = []
            for arr, lab, col in ((hn, "hn_fp", "tab:red"), (qa, "quiet_abs", "tab:purple")):
                if arr.size and not np.all(np.isnan(arr)):
                    ax.plot(xs, arr[start:], alpha=0.25, lw=0.8, color=col)
                    l, = ax.plot(xs, moving_average_pd(arr, window=ma_window)[start:],
                                 lw=2, color=col, label=lab)
                    lh.append(l)
            if ms.size and not np.all(np.isnan(ms)):
                ax_r = ax.twinx()
                l, = ax_r.plot(xs, ms[start:], lw=1.5, color="tab:green", label="mate_sign")
                ax_r.set_ylabel("mate_sign", color="tab:green")
                ax_r.set_ylim(0.5, 1.02)
                lh.append(l)
            ax.set_title("MCH calibration")
            ax.set_xlabel(x_label)
            ax.legend(handles=lh, fontsize=8)
        else:
            ax.set_axis_off()

        # (0,1) Holdout C: before vs after
        ax = ax3[0, 1]
        hb = np.array(col_vals("holdout_before_loss"), dtype=float)
        ha = np.array(col_vals("holdout_after_loss"), dtype=float)
        if ha.size and not np.all(np.isnan(ha)):
            for arr, lab, col in ((hb, "C before", "tab:orange"), (ha, "C after", "tab:blue")):
                if arr.size and not np.all(np.isnan(arr)):
                    ax.plot(xs, arr[start:], alpha=0.25, lw=0.8, color=col)
                    ax.plot(xs, moving_average_pd(arr, window=ma_window)[start:],
                            lw=2, color=col, label=lab)
            ax.set_title("unseen holdout C (before -> after)")
            ax.set_xlabel(x_label)
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "no holdout C data yet", ha="center", va="center")
            ax.set_axis_off()

        # (0,2) Before -> after delta (after - before, negative = improved)
        ax = ax3[0, 2]
        plotted_d = False
        for bname, col in (("holdout", "black"), ("d_primary", "tab:blue"),
                           ("d_replay", "tab:orange"), ("d_last_chance", "tab:green")):
            b = np.array(col_vals(f"{bname}_before_loss"), dtype=float)
            a = np.array(col_vals(f"{bname}_after_loss"), dtype=float)
            if b.size and a.size and not np.all(np.isnan(a - b)):
                delta = a - b
                ax.plot(xs, delta[start:], alpha=0.35, lw=1.0, color=col)
                ax.plot(xs, moving_average_pd(delta, window=ma_window)[start:],
                        lw=2, color=col, label=bname)
                plotted_d = True
        if plotted_d:
            ax.axhline(0.0, color="gray", lw=0.8, ls="--")
            ax.set_title("loss delta (after - before)")
            ax.set_xlabel(x_label)
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "no D before->after yet", ha="center", va="center")
            ax.set_axis_off()

        # (1,0) Train head losses
        ax = ax3[1, 0]
        plotted_th = False
        for col_name, lab, c in (("train_policy_ce", "pol", "tab:blue"),
                                 ("train_value_ce", "val", "tab:orange"),
                                 ("train_mch_ce", "mch", "tab:green")):
            arr = np.array(col_vals(col_name), dtype=float)
            if arr.size and not np.all(np.isnan(arr)):
                ax.plot(xs, arr[start:], alpha=0.25, lw=0.8, color=c)
                ax.plot(xs, moving_average_pd(arr, window=ma_window)[start:],
                        lw=2, color=c, label=lab)
                plotted_th = True
        if plotted_th:
            ax.set_title("train CE by head")
            ax.set_xlabel(x_label)
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "no per-head train CE yet", ha="center", va="center")
            ax.set_axis_off()

        # (1,1) Trunk act_max & WD
        ax = ax3[1, 1]
        am = np.array(col_vals("act_trunk_max"), dtype=float)
        wd = np.array(col_vals("wd"), dtype=float)
        if (am.size and not np.all(np.isnan(am))) or (wd.size and not np.all(np.isnan(wd))):
            lh = []
            if am.size and not np.all(np.isnan(am)):
                l1, = ax.plot(xs, am[start:], lw=2, color="tab:red", label="act_trunk_max")
                ax.set_ylabel("act_trunk_max", color="tab:red")
                lh.append(l1)
            if wd.size and not np.all(np.isnan(wd)):
                ax_w = ax.twinx()
                l2, = ax_w.plot(xs, wd[start:], lw=2, color="tab:blue", label="wd")
                ax_w.set_ylabel("wd", color="tab:blue")
                lh.append(l2)
            ax.set_title("trunk act_max & WD")
            ax.set_xlabel(x_label)
            ax.legend(handles=lh, fontsize=8)
        else:
            ax.text(0.5, 0.5, "no act_max / wd yet", ha="center", va="center")
            ax.set_axis_off()

        # (1,2) Fit throughput (samp/s)
        ax = ax3[1, 2]
        sps = np.array(col_vals("fit_samp_s"), dtype=float)
        if sps.size and not np.all(np.isnan(sps)):
            plot_panel(ax, sps, "fit_samp_s", color="tab:green", title="fit speed (samp/s)")
        else:
            ax.text(0.5, 0.5, "no fit_samp_s yet", ha="center", va="center")
            ax.set_axis_off()

        plt.tight_layout()

    plt.show()


COMPARE_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

# (panel title, column or (numerator, denominator)), one list per figure
COMPARE_FIGS = [
    ((2, 2), [
        ("value KL", "value_wdl_kl"),
        ("policy KL", "policy_kl"),
        ("value MSE", "value_q_mse"),
        ("value corr", "value_q_corr"),
    ]),
    ((2, 3), [
        ("top1 mass", "top1_mass"),
        ("avg max prob", "avg_max_prob"),
        ("top1 exact", "top1_exact"),
        ("val loss", "val_loss"),
        ("value KL / policy KL", ("value_wdl_kl", "policy_kl")),
        ("CE gain fraction", "ce_gain_frac"),
    ]),
    ((1, 3), [
        ("MCH KL", "mch_kl"),
        ("MCH mate MAE", "mch_mate_mae"),
        ("MCH HN FP", "mch_hn_fp"),
    ]),
]


def compare_series(d, col):
    if isinstance(col, tuple):
        num, den = col
        if num not in d or den not in d:
            return None
        return (d[num] / d[den].replace(0, np.nan)).to_numpy(dtype=float)
    return d[col].to_numpy(dtype=float) if col in d else None


def plot_source_comparison(sources, title=None):
    """sources: {label: eval frame}, drawn in order on every panel. Raw as a
    pale line, MA bold; the MA window scales with the longest source."""
    import matplotlib.pyplot as plt

    n = max(len(d) for d in sources.values())
    win = max(3, n // 5) | 1

    for shape, panels in COMPARE_FIGS:
        # Skip optional figures (e.g. MCH row) if no source has any of its cols
        if not any(compare_series(d, col) is not None
                   for d in sources.values() for _, col in panels):
            continue
        fig, axes = plt.subplots(*shape, figsize=(5 * shape[1], 4 * shape[0]),
                                 sharex=True, squeeze=False)
        if title:
            fig.suptitle(title, fontsize=12)
        for ax, (name, col) in zip(axes.flat, panels):
            for (label, d), color in zip(sources.items(), COMPARE_COLORS):
                y = compare_series(d, col)
                if y is None:
                    continue
                x = d["model_epoch"].to_numpy()
                ax.plot(x, y, alpha=0.25, lw=0.8, color=color)
                ax.plot(x, moving_average_pd(y, win), lw=2, color=color,
                        label=label)
            ax.set_title(name)
            ax.legend(fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel(f"model epoch  (MA{win})")
        plt.tight_layout()

    plt.show()


SOURCE_LINE_COLORS = {"xc0": "tab:blue", "lc0": "tab:orange", "sf": "tab:green",
                      "historic": "tab:red"}
BUFFER_LINE_COLORS = {"historic": "tab:red", "holdout": "black",
                      "primary": "tab:blue", "replay": "tab:orange",
                      "last_chance": "tab:green"}
# (column, weight): val_loss with the target entropy taken out of each head
TOTAL_KL_PARTS = (("policy_kl", 1.0), ("value_wdl_kl", 1.0), ("mch_kl", 0.5))
# (panel title, eval_historic column or None for total KL, eval_overall suffix)
BUFFER_PANELS = (
    ("total KL", None, "kl"), ("policy KL", "policy_kl", "policy_kl"),
    ("value KL", "value_wdl_kl", "value_kl"), ("mch KL", "mch_kl", "mch_kl"),
)
# tier_tracking names, by how well the model predicted the position beforehand
TIER_LABELS = {"bot10": "best 10%", "mid": "middle", "15-25": "worst 15-25%",
               "10-15": "worst 10-15%", "5-10": "worst 5-10%", "top5": "worst 5%"}


def report_span(overall):
    """Moving average span shared by a retrain figure; grows with the epochs."""
    return max(3, len(overall) // 5)


def draw_trend(ax, x, y, color, span, label=None):
    """Pale data under a solid backward-looking MA. Fewer rows than span: the
    data alone, solid; a single row is a short dash. Returns the solid line."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    if not len(y):
        return None
    if len(y) < span:
        line, = ax.plot(x, y, color=color, lw=1.8, label=label, ms=16, mew=1.8,
                        marker="_" if len(y) == 1 else None)
        return line
    ax.plot(x, y, color=color, lw=1.2, alpha=0.35)
    line, = ax.plot(x, pd.Series(y).rolling(span).mean(), color=color, lw=2.2,
                    label=label)
    return line


def plot_head_grid(panels, colors, span, title):
    """2x2 with one legend above it. panels: [(name, {label: (x, y)})]."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    handles = {}
    for ax, (name, lines) in zip(axes.flat, panels):
        for label, color in colors.items():
            if label in lines:
                line = draw_trend(ax, *lines[label], color, span)
                if line is not None:
                    handles[label] = line
        ax.set_title(name)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes[-1]:
        ax.set_xlabel("model epoch")
    fig.suptitle(f"{title}  (MA{span})", fontsize=12, y=0.99)
    fig.legend(handles.values(), handles.keys(), loc="upper center",
               ncol=len(colors), bbox_to_anchor=(0.5, 0.965), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    plt.show()


def plot_source_kl(overall, sources, title="KL by source"):
    """2x2 of KL going into each retrain, total and by head, one line per
    source, historic left out. overall: eval_overall frame, for the MA span.
    sources: {name: eval frame}."""
    colors = {k: c for k, c in SOURCE_LINE_COLORS.items() if k != "historic"}
    frames = {k: d.sort_values("model_epoch") for k, d in sources.items()
              if k in colors}
    panels = [("total KL", {
        k: (d["model_epoch"], sum(w * d[c] for c, w in TOTAL_KL_PARTS))
        for k, d in frames.items() if all(c in d for c, _ in TOTAL_KL_PARTS)})]
    for name, col in (("policy KL", "policy_kl"), ("value KL", "value_wdl_kl"),
                      ("mch KL", "mch_kl")):
        panels.append((name, {k: (d["model_epoch"], d[col])
                              for k, d in frames.items() if col in d}))
    plot_head_grid(panels, colors, report_span(overall), title)


def plot_buffer_kl(overall, historic=None, title="KL by buffer"):
    """2x2 of KL going into each retrain, total and by head, one line per
    buffer. overall: eval_overall frame. historic: eval_historic frame."""
    panels = []
    hist = historic.sort_values("model_epoch") if historic is not None else None
    ov = overall.sort_values("model_epoch")
    for name, hist_col, suffix in BUFFER_PANELS:
        lines = {}
        for label in BUFFER_LINE_COLORS:
            if label == "historic":
                if hist is None:
                    continue
                if hist_col is None:
                    if all(c in hist for c, _ in TOTAL_KL_PARTS):
                        y = sum(w * hist[c] for c, w in TOTAL_KL_PARTS)
                        lines[label] = (hist["model_epoch"], y)
                elif hist_col in hist:
                    lines[label] = (hist["model_epoch"], hist[hist_col])
            else:
                prefix = label if label == "holdout" else f"d_{label}"
                col = f"{prefix}_before_{suffix}"
                if col in ov:
                    lines[label] = (ov["model_epoch"], ov[col])
        panels.append((name, lines))
    plot_head_grid(panels, BUFFER_LINE_COLORS, report_span(overall), title)


def plot_retrain_report(overall, sources, tiers=None, title=None):
    """3x3: did the retrain help, win/draw/loss bias by source, and policy and
    training health. overall: eval_overall frame. sources: {name: eval frame}.
    tiers: tier_tracking frame."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    overall = overall.sort_values("model_epoch")
    sources = {k: d.sort_values("model_epoch") for k, d in sources.items()}
    epochs = overall["model_epoch"]
    span = report_span(overall)
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), sharex=True)
    fig.suptitle(f"{title or 'retrain report'}  (MA{span})", fontsize=12)

    def change(ax, prefix, key, label, color):
        before, after = f"{prefix}_before_{key}", f"{prefix}_after_{key}"
        if before in overall and after in overall:
            draw_trend(ax, epochs, overall[after] - overall[before], color, span,
                       label)

    def column(ax, col, label, color):
        if col in overall:
            draw_trend(ax, epochs, overall[col], color, span, label)

    ax = axes[0, 0]
    for prefix, label, color in (
            ("holdout", "holdout (unseen)", "black"),
            ("d_primary", "primary", "tab:blue"),
            ("d_replay", "replay", "tab:orange"),
            ("d_last_chance", "last_chance", "tab:green")):
        change(ax, prefix, "loss", label, color)
    ax.set_title("loss change per retrain (below 0 = better)")

    ax = axes[0, 1]
    for key, color in (("policy", "tab:blue"), ("value", "tab:orange"),
                       ("mch", "tab:green")):
        change(ax, "holdout", key, key, color)
    ax.set_title("holdout: change by head (below 0 = better)")

    ax = axes[0, 2]
    if tiers is not None and len(tiers):
        pol = tiers[tiers["head"] == "policy"].sort_values("epoch", kind="stable")
        names = list(dict.fromkeys(pol["tier"]))
        shades = plt.cm.viridis(np.linspace(0, 0.9, len(names)))
        for name, color in zip(names, shades):
            d = pol[pol["tier"] == name]
            draw_trend(ax, d["epoch"], d["kl_after"] - d["kl_before"], color, span,
                       TIER_LABELS.get(name, name))
    ax.set_title("trained: policy KL change (below 0 = better)")
    for ax in axes[0]:
        ax.axhline(0, color="gray", lw=0.8, ls="--")

    # the three biases sum to 0 and win - loss is value_bias, so win and loss
    # follow from the two saved columns
    top = 0.0
    for name, d in sources.items():
        if "draw_bias" not in d or "value_bias" not in d:
            continue
        draw, value = d["draw_bias"], d["value_bias"]
        for ax, y in zip(axes[1], (50 * (value - draw), 100 * draw,
                                   -50 * (value + draw))):
            draw_trend(ax, d["model_epoch"], y, SOURCE_LINE_COLORS[name], span, name)
            top = max(top, y.abs().max())
    # one scale for all three, 0 in the middle: the half a line sits in is its meaning
    top = 1.35 * top or 1.0
    for ax, one, many in zip(axes[1], ("win", "draw", "loss"),
                             ("WINS", "DRAWS", "LOSSES")):
        ax.set_title(f"{one} %: model minus data (side to move)")
        ax.set_ylim(-top, top)
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        for y, va, amount in ((0.97, "top", "MANY"), (0.03, "bottom", "FEW")):
            ax.text(0.02, y, f"model predicts TOO {amount} {many}", ha="left", va=va,
                    transform=ax.transAxes, fontsize=9, fontweight="bold",
                    color="dimgray")

    ax = axes[2, 0]
    for name, d in sources.items():
        if "top1_exact" in d:
            draw_trend(ax, d["model_epoch"], 100 * d["top1_exact"],
                       SOURCE_LINE_COLORS[name], span, name)
    ax.set_title("% model's top move = data's top move")

    ax = axes[2, 1]
    column(ax, "avg_max_prob", "model", "tab:blue")
    column(ax, "avg_top_prob_target", "data", "black")
    ax.set_title("top-move confidence")

    ax = axes[2, 2]
    column(ax, "grad_norm_max", "grad norm max", "tab:blue")
    right = ax.twinx()
    column(right, "act_trunk_max", "trunk max", "tab:red")
    right.set_ylabel("trunk max", color="tab:red")
    right.tick_params(axis="y", labelcolor="tab:red")
    ax.set_title("grad norm / trunk max")

    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        if ax is axes[2, 2]:
            more = right.get_legend_handles_labels()
            handles, labels = handles + more[0], labels + more[1]
        if handles:
            ax.legend(handles, labels, fontsize=8,
                      loc="upper right" if ax in axes[1] else "best")
        else:
            ax.text(0.5, 0.5, "no data yet", ha="center", va="center",
                    transform=ax.transAxes)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes[-1]:
        ax.set_xlabel("model epoch")
    plt.tight_layout()
    plt.show()


def plot_validation(
    epoch,
    plot_path,
    nn_vals_stm,
    target_ys,
    sf_cps,
    result_zs,
    val_mse,
    val_corr,
    val_ce,
    nn_wdl_arr,
    tgt_wdl_arr,
    wdl_bias,
    ce_components,
    max_scatter=5000,
):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    n_pts = len(nn_vals_stm)
    idx = (np.random.choice(n_pts, max_scatter, replace=False)
           if n_pts > max_scatter else np.arange(n_pts))

    xv   = nn_vals_stm[idx]
    ytgt = target_ys[idx]
    ycp  = sf_cps[idx]
    zc   = result_zs[idx]

    z_palette = {1.0: "#3cb371", 0.0: "#ffd700", -1.0: "#ff8c00"}
    c_all = [z_palette.get(round(float(z)), "#999999") for z in zc]
    legend = [
        mpatches.Patch(color="#3cb371", label="win"),
        mpatches.Patch(color="#ffd700", label="draw"),
        mpatches.Patch(color="#ff8c00", label="loss"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    axes[0, 0].scatter(ytgt, xv, s=4, alpha=0.3, c='steelblue')
    axes[0, 0].set_xlabel("target Y")
    axes[0, 0].set_ylabel("NN value (STM-POV)")
    axes[0, 0].set_title(
        f"Epoch {epoch}: NN value vs target  MSE={val_mse:.2f} r={val_corr:.2f}")

    valid2 = ~np.isnan(ycp)
    xv2, ycp2 = xv[valid2], ycp[valid2]
    ycp2_tanh = np.tanh(ycp2 * (np.arctanh(0.8) / 500.0))
    mse2  = np.mean((xv2 - ycp2_tanh) ** 2) if len(xv2) > 1 else float('nan')
    corr2 = np.corrcoef(xv2, ycp2)[0, 1]    if len(xv2) > 1 else float('nan')
    c2 = [c_all[i] for i in range(len(xv)) if valid2[i]]
    axes[0, 1].scatter(ycp2, xv2, s=4, alpha=0.3, c=c2)
    axes[0, 1].set_xlabel("SF CP (STM-POV)")
    axes[0, 1].set_ylabel("NN value (STM-POV)")
    axes[0, 1].set_title(f"NN value vs SF centipawns  MSE={mse2:.2f} r={corr2:.2f}")
    axes[0, 1].legend(handles=legend, fontsize=8)

    sqrt3_2 = np.sqrt(3) / 2
    has_wdl = nn_wdl_arr is not None and len(nn_wdl_arr) > 0

    if has_wdl:
        per_ce_full = -np.sum(tgt_wdl_arr * np.log(np.clip(nn_wdl_arr, 1e-7, 1.0)), axis=1)
        n_tern = len(nn_wdl_arr)
        idx_t = (np.random.choice(n_tern, max_scatter, replace=False)
                 if n_tern > max_scatter else np.arange(n_tern))
        nn_s = nn_wdl_arr[idx_t]
        tx = 0.5 * nn_s[:, 0] + nn_s[:, 1]
        ty = sqrt3_2 * nn_s[:, 0]
        axes[0, 2].plot([0.5, 1.0, 0.0, 0.5], [sqrt3_2, 0.0, 0.0, sqrt3_2], 'k-', lw=0.8)
        sc3 = axes[0, 2].scatter(tx, ty, s=4, alpha=0.4, c=per_ce_full[idx_t],
                                 cmap='RdYlGn_r', vmin=0, vmax=2.0)
        cbar = fig.colorbar(sc3, ax=axes[0, 2], shrink=0.8)
        thresholds = np.arange(0, 2.01, 0.25)
        cdf_vals = [np.mean(per_ce_full <= t) for t in thresholds]
        cbar.set_ticks(thresholds)
        cbar.set_ticklabels([f'{t:.2f}  ({v:.2f})' for t, v in zip(thresholds, cdf_vals)])
        axes[0, 2].text(0.5, sqrt3_2 + 0.03, 'W', ha='center', va='bottom', fontsize=9)
        axes[0, 2].text(1.03, -0.03, 'D', ha='left', va='top', fontsize=9)
        axes[0, 2].text(-0.03, -0.03, 'L', ha='right', va='top', fontsize=9)
        axes[0, 2].set_aspect('equal')
        axes[0, 2].axis('off')
        axes[0, 2].set_title(f'nn WDL ternary (STM)  mean CE={val_ce:.3f}')

        labels = ['W', 'D', 'L']
        colors = ['#3cb371', '#ffd700', '#ff8c00']
        bias_vals = [float(wdl_bias[i]) for i in range(3)]
        bar_colors = ['#d73027' if v > 0 else '#4575b4' for v in bias_vals]
        bars = axes[1, 0].bar(labels, bias_vals, color=bar_colors, width=0.5)
        axes[1, 0].axhline(0, color='black', lw=0.8)
        axes[1, 0].set_ylabel('mean(nn - target)')
        axes[1, 0].set_title('WDL bias (red=over, blue=under)')
        for bar, v in zip(bars, bias_vals):
            axes[1, 0].text(
                bar.get_x() + bar.get_width() / 2,
                v + (0.001 if v >= 0 else -0.003),
                f'{v:+.4f}', ha='center',
                va='bottom' if v >= 0 else 'top', fontsize=9)

        ce_vals = [float(ce_components[i]) for i in range(3)]
        axes[1, 1].bar(labels, ce_vals, color=colors, width=0.5)
        axes[1, 1].set_ylabel('mean CE contribution (nats)')
        axes[1, 1].set_title(f'CE by component  total={val_ce:.3f}')
        for i, v in enumerate(ce_vals):
            axes[1, 1].text(i, v + 0.002, f'{v:.4f}', ha='center', va='bottom', fontsize=9)
    else:
        for ax in (axes[0, 2], axes[1, 0], axes[1, 1]):
            ax.set_visible(False)

    axes[1, 2].set_visible(False)

    fig.tight_layout()
    tmp_path = plot_path + '.tmp'
    fig.savefig(tmp_path, dpi=120, format='png')
    plt.close(fig)
    os.replace(tmp_path, plot_path)


def plot_lc0_validation(
    epoch,
    plot_path,
    lc0_arr,
    nn_arr,
    tgt_arr,
    lc0_vals_stm,
    nn_vals_stm,
    tgt_ys,
    sf_cps,
    result_zs,
    ce_lc0_true,
    ce_xc0_lc0,
    bias_lc0_true,
    bias_xc0_lc0,
    ce_comp_lc0_true,
    ce_comp_xc0_lc0,
    lc0_value_mse,
    lc0_value_corr,
    max_scatter=5000,
):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    labels = ['W', 'D', 'L']
    colors = ['#3cb371', '#ffd700', '#ff8c00']
    z_palette = {1.0: '#3cb371', 0.0: '#ffd700', -1.0: '#ff8c00'}
    legend_patches = [
        mpatches.Patch(color='#3cb371', label='win'),
        mpatches.Patch(color='#ffd700', label='draw'),
        mpatches.Patch(color='#ff8c00', label='loss'),
    ]

    n_pts = len(lc0_arr)
    idx = np.random.choice(n_pts, min(n_pts, max_scatter), replace=False)

    def scatter_val_vs_target(ax, pred_v, tgt_y, pred_label, tgt_label, mse, corr):
        pv = pred_v[idx]; ty = tgt_y[idx]
        valid = ~np.isnan(pv) & ~np.isnan(ty)
        ax.scatter(ty[valid], pv[valid], s=4, alpha=0.3, c='steelblue')
        ax.set_xlabel(tgt_label)
        ax.set_ylabel(f'{pred_label} value (STM-POV)')
        ax.set_title(f'Epoch {epoch}: {pred_label} vs {tgt_label}  MSE={mse:.3f} r={corr:.3f}')

    def scatter_val_vs_sfcp(ax, pred_v, sfcp, rz, pred_label):
        pv = pred_v[idx]; sfcp2 = sfcp[idx]; rz2 = rz[idx]
        valid = ~np.isnan(sfcp2)
        pv2, sfcp2v, rz2v = pv[valid], sfcp2[valid], rz2[valid]
        sfcp_tanh = np.tanh(sfcp2v * (np.arctanh(0.8) / 500.0))
        mse2  = np.mean((pv2 - sfcp_tanh) ** 2) if len(pv2) > 1 else float('nan')
        corr2 = np.corrcoef(pv2, sfcp2v)[0, 1]   if len(pv2) > 1 else float('nan')
        c2 = [z_palette.get(round(float(z)), '#999999') for z in rz2v]
        ax.scatter(sfcp2v, pv2, s=4, alpha=0.3, c=c2)
        ax.set_xlabel('SF CP (STM-POV)')
        ax.set_ylabel(f'{pred_label} value (STM-POV)')
        ax.set_title(f'{pred_label} value vs SF CP  MSE={mse2:.3f} r={corr2:.3f}')
        ax.legend(handles=legend_patches, fontsize=8)

    def hist_per_ce(ax, pred_arr, tgt_wdl, val_ce, pred_label, tgt_label):
        per_ce = -np.sum(tgt_wdl * np.log(np.clip(pred_arr, 1e-7, 1.0)), axis=1)
        ax.hist(per_ce, bins=60, range=(0, 3), color='steelblue', alpha=0.7, edgecolor='none')
        ax.axvline(val_ce, color='red', lw=1.5, label=f'mean={val_ce:.3f}')
        p50 = float(np.percentile(per_ce, 50))
        p90 = float(np.percentile(per_ce, 90))
        ax.axvline(p50, color='orange', lw=1, linestyle='--', label=f'p50={p50:.3f}')
        ax.axvline(p90, color='darkred', lw=1, linestyle=':', label=f'p90={p90:.3f}')
        ax.set_xlabel('per-position CE (nats)')
        ax.set_ylabel('count')
        ax.set_title(f'{pred_label} vs {tgt_label}: CE distribution')
        ax.legend(fontsize=8)

    def bias_bars(ax, bias, pred_label, tgt_label):
        bvals = [float(bias[i]) for i in range(3)]
        bar_colors = ['#d73027' if v > 0 else '#4575b4' for v in bvals]
        bars = ax.bar(labels, bvals, color=bar_colors, width=0.5)
        ax.axhline(0, color='black', lw=0.8)
        ax.set_ylabel('mean(pred - target)')
        ax.set_title(f'WDL bias: {pred_label} vs {tgt_label}  (red=over, blue=under)')
        for bar, v in zip(bars, bvals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    v + (0.001 if v >= 0 else -0.003),
                    f'{v:+.4f}', ha='center',
                    va='bottom' if v >= 0 else 'top', fontsize=9)

    def ce_components(ax, ce_comp, val_ce, pred_label, tgt_label):
        cvals = [float(ce_comp[i]) for i in range(3)]
        ax.bar(labels, cvals, color=colors, width=0.5)
        ax.set_ylabel('mean CE contribution (nats)')
        ax.set_title(f'CE by component: {pred_label} vs {tgt_label}  total={val_ce:.3f}')
        for i, v in enumerate(cvals):
            ax.text(i, v + 0.002, f'{v:.4f}', ha='center', va='bottom', fontsize=9)

    # Figure 1: lc0 vs true
    fig1, ax1 = plt.subplots(2, 3, figsize=(18, 10))
    fig1.suptitle(f'Epoch {epoch} — lc0 vs true  (n={n_pts:,})', fontsize=13)
    scatter_val_vs_target(ax1[0, 0], lc0_vals_stm, tgt_ys, 'lc0', 'target Y',
                          lc0_value_mse, lc0_value_corr)
    scatter_val_vs_sfcp(ax1[0, 1], lc0_vals_stm, sf_cps, result_zs, 'lc0')
    hist_per_ce(ax1[0, 2], lc0_arr, tgt_arr, ce_lc0_true, 'lc0', 'true')
    bias_bars(ax1[1, 0], bias_lc0_true, 'lc0', 'true')
    ce_components(ax1[1, 1], ce_comp_lc0_true, ce_lc0_true, 'lc0', 'true')
    ax1[1, 2].set_visible(False)
    fig1.tight_layout()
    p1 = plot_path.replace('lc0_validation_latest', 'lc0_vs_true_latest')
    fig1.savefig(p1 + '.tmp', dpi=120, format='png')
    plt.close(fig1)
    os.replace(p1 + '.tmp', p1)

    # Figure 2: xc0 vs lc0 (lc0 as ground truth)
    xc0_vals = nn_vals_stm.astype(np.float32)
    lc0_as_tgt = lc0_vals_stm.astype(np.float32)
    valid_x = ~np.isnan(xc0_vals) & ~np.isnan(lc0_as_tgt)
    xc0_mse  = float(np.mean((xc0_vals[valid_x] - lc0_as_tgt[valid_x]) ** 2)) if valid_x.any() else float('nan')
    xc0_corr = float(np.corrcoef(xc0_vals[valid_x], lc0_as_tgt[valid_x])[0, 1]) if valid_x.sum() > 1 else float('nan')

    fig2, ax2 = plt.subplots(2, 3, figsize=(18, 10))
    fig2.suptitle(f'Epoch {epoch} — xc0 vs lc0  (n={n_pts:,})', fontsize=13)
    scatter_val_vs_target(ax2[0, 0], xc0_vals, lc0_as_tgt, 'xc0', 'lc0 value',
                          xc0_mse, xc0_corr)
    scatter_val_vs_sfcp(ax2[0, 1], xc0_vals, sf_cps, result_zs, 'xc0')
    hist_per_ce(ax2[0, 2], nn_arr, lc0_arr, ce_xc0_lc0, 'xc0', 'lc0')
    bias_bars(ax2[1, 0], bias_xc0_lc0, 'xc0', 'lc0')
    ce_components(ax2[1, 1], ce_comp_xc0_lc0, ce_xc0_lc0, 'xc0', 'lc0')
    ax2[1, 2].set_visible(False)
    fig2.tight_layout()
    p2 = plot_path.replace('lc0_validation_latest', 'xc0_vs_lc0_latest')
    fig2.savefig(p2 + '.tmp', dpi=120, format='png')
    plt.close(fig2)
    os.replace(p2 + '.tmp', p2)
