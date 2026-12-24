"""Running totals of the rescore stage and the console reports built from them."""
import time
from collections import defaultdict

import numpy as np

from xerces import console
from xerces.analysis.admission import TSL_BLUNDER, TSL_MISTAKE, zero_sample_counts
from xerces.analysis.lc0_corrections import ESL_ANY_MIN, is_esl_candidate
from xerces.utils import (
    LOG_WIDTH, QUALITY, ReportRow, expected_score_loss, kl_divergence,
    report_row_name, rnd)

# the rescore report (scenario table, trends, throughput, targets) prints
# every REPORT_EVERY analyzed games
REPORT_EVERY = 100
# game-weighted EMA spans for the trend lines. The shortest is a running
# mean for its first span of games; each longer one starts at the previous
# span's game count, seeded with that EMA, and shows once its own span is in.
TREND_SPANS = (100, 500, 2000)
BLUNDER_STAT_KEYS = (
    "total", "missed_mate", "inaccuracy", "blunder", "blunder_lost",
    "blunder_any", "F",
)


class CtrlStats:
    """Running sums of the search controller's per-move outcomes. Each group
    is [moves, sims, TSL, CPL, blunders]."""
    GROUPS = ("ctrl", "lock", "ext ctrl", "ext lock", "rb ctrl", "rb lock", "other")

    def __init__(self):
        self.groups = {g: [0, 0.0, 0.0, 0.0, 0] for g in self.GROUPS}
        self.all = [0, 0.0, 0.0, 0.0, 0]
        self.old = [0, 0.0, 0.0, 0.0, 0]
        self.n = 0
        self.sims = self.sched = 0          # moves the controller ran
        self.old_sims = self.old_sched = 0
        self.n_ext = 0
        self.n_multi = 0                    # moves extended more than once
        self.ext_extra = self.ext_changed = 0.0
        # extended moves: [moves, TSL] for a kept leader; [moves, TSL,
        # rejected TSL] where the leader changed, both from the side-by-side
        # pair search
        self.ext_same = [0, 0.0]
        self.ext_chg = [0, 0.0, 0.0]
        # rebuilt moves, the same way against the leader the rebuild threw
        # away; rb_extra is the root visits thrown away
        self.n_rb = 0
        self.rb_extra = self.rb_changed = 0.0
        self.rb_same = [0, 0.0]
        self.rb_chg = [0, 0.0, 0.0]
        self.ms = self.checkins = self.stab = self.qual = self.ties = 0.0

    @staticmethod
    def bump(g, sims, cpl, esl, blunder):
        g[0] += 1
        g[1] += sims
        g[2] += 1000 * esl
        g[3] += cpl
        g[4] += esl >= blunder

    def add_ctrl(self, c, reason, sims, cpl, esl, played, blunder, pair_esl=None,
                 rb_pair_esl=None):
        group = ("rb " if c.get('rb') else "ext " if c['ext'] else "") + reason
        if group not in self.GROUPS:
            group = "other"
        if c['ext']:
            self.n_ext += 1
            self.ext_extra += sims - c['sims_max_start']
            self.ext_changed += played != c['rejected']
            self.n_multi += c['ext'] >= 2
            if played == c['rejected']:
                self.ext_same[0] += 1
                self.ext_same[1] += 1000 * esl
            elif pair_esl is not None:
                self.ext_chg[0] += 1
                self.ext_chg[1] += 1000 * pair_esl[0]
                self.ext_chg[2] += 1000 * pair_esl[1]
        if c.get('rb'):
            self.n_rb += 1
            self.rb_extra += c['rb_sims']
            self.rb_changed += played != c['rb_rejected']
            if played == c['rb_rejected']:
                self.rb_same[0] += 1
                self.rb_same[1] += 1000 * esl
            elif rb_pair_esl is not None:
                self.rb_chg[0] += 1
                self.rb_chg[1] += 1000 * rb_pair_esl[0]
                self.rb_chg[2] += 1000 * rb_pair_esl[1]
        self.bump(self.groups[group], sims, cpl, esl, blunder)
        self.bump(self.all, sims, cpl, esl, blunder)
        self.n += 1
        if c['checkins']:
            self.sims += sims
            self.sched += c['sims_max_start']
        self.ms += c['ms']
        self.checkins += c['checkins']
        self.stab += c['stab']
        self.qual += c['qual']
        self.ties += c['ties']

    def add_old(self, sims, cpl, esl, sims_max, blunder):
        self.bump(self.old, sims, cpl, esl, blunder)
        self.old_sims += sims
        self.old_sched += sims_max or 0


class Trend:
    """Game-weighted EMAs of one metric at TREND_SPANS (see there)."""

    def __init__(self):
        self.n = 0
        self.vals = [None] * len(TREND_SPANS)

    def add(self, x):
        self.n += 1
        for i, span in enumerate(TREND_SPANS):
            v = self.vals[i]
            if v is None:
                if i == 0:
                    self.vals[0] = x
                continue
            a = 1.0 / self.n if i == 0 and self.n <= span else 2.0 / (span + 1)
            self.vals[i] = v + a * (x - v)
        for i in range(1, len(TREND_SPANS)):
            if self.vals[i] is None and self.n == TREND_SPANS[i - 1]:
                self.vals[i] = self.vals[i - 1]

    def value(self, i):
        """The i-th span's value once it has seen that many games, else None."""
        return self.vals[i] if self.n >= TREND_SPANS[i] else None


class RescoreStats:
    def __init__(self):
        self.start_time = None  # set on first game to exclude idle startup time
        self.games_processed = 0
        self.written_total = 0
        self.written_this_round = 0
        self.total_plies = 0
        # since start: rows by scenario and selfplay quality trends
        # (validation games stay out of the trends)
        self.report_rows = defaultdict(ReportRow)
        self.trends = {m: Trend() for m in (*QUALITY, "tsl_mistake", "tsl_blunder")}

        self.n_sf_submitted = 0
        self.sf_compute_time = 0.0
        self.sf_compute_count = 0
        self.sf_call_count = 0
        self.sf_rerun_count = 0
        # positions skipped along a PV, of all positions rescored: run total
        # and the REPORT_EVERY window
        self.pv_skips = self.pv_skips_window = 0
        self.sf_positions = self.sf_positions_window = 0
        self.sf_depth_sum = 0
        self.sf_depth_count = 0

        # search controller, xc0's own moves only: running sums since this
        # process started, printed every CTRL_WINDOW_GAMES games
        self.ctrl_acc = CtrlStats()
        self.ctrl_games = 0

        zero_blunder = lambda: {'n': 0, 'cpl': 0.0, 'lc0': 0}
        self.total_blunder = {st: zero_blunder() for st in BLUNDER_STAT_KEYS}

    def add_sf(self, results):
        """One game's SF results into the throughput and PV-skip counts."""
        n_pv = sum(r.get('skipped') == 'pv' for r in results)
        self.pv_skips += n_pv
        self.pv_skips_window += n_pv
        self.sf_positions += len(results)
        self.sf_positions_window += len(results)
        for r in results:
            self.sf_compute_time += r['elapsed']
            self.sf_compute_count += 1
            ds = r.get('depths') or []
            self.sf_depth_sum += sum(ds)
            self.sf_depth_count += len(ds)
            rerun = bool(r.get('rerun'))
            self.sf_call_count += 1 + rerun
            self.sf_rerun_count += rerun

    def add_ctrl_ply(self, ply, esl_blunder):
        """One scored ply into the controller block, and its gain over a
        thrown-away leader onto the ply."""
        tr, ms, esl = ply['tr'], ply['score'], ply['esl']
        sims = tr.get('sims', 0)
        if 'ctrl_sum' not in tr:
            # xc0 moves searched without the controller
            if tr.get('sel_method') != 'stockfish':
                self.ctrl_acc.add_old(sims, ms.loss, esl, tr.get('sims_max', 0), esl_blunder)
            return
        # (xc0's move, thrown-away leader) ESL from the side-by-side search,
        # and on the ply the gain over the leader: TSL, CPL
        pair_esl = {}
        for key, gain in (('pair_cp', 'ext_gain'), ('rb_pair_cp', 'rb_gain')):
            pair = ply.get(key)
            if pair is None:
                continue
            ref = max(ms.best_cp, *pair)
            own, other = pair_esl[key] = tuple(expected_score_loss(ref, cp) for cp in pair)
            tr[gain] = (rnd(1000 * (other - own), 2), int(round(pair[0] - pair[1])))
        self.ctrl_acc.add_ctrl(tr['ctrl_sum'], tr.get('stop_reason', ''), sims, ms.loss, esl,
                               ply['xerces_uci'], esl_blunder,
                               pair_esl.get('pair_cp'), pair_esl.get('rb_pair_cp'))

    def record_report_game(self, game_data, game_plies, out_df, ply_states):
        """One finished game into its scenario row and, for selfplay, the
        quality trends. Quality is the game's mean over its scored xc0
        plies. KLp and KLv are the ones admit samples on: KL(visits with a
        1-visit floor on every legal move || priors) and KL(value target || NN
        WDL); the value target is final here (cliff-walker cut applied)."""
        n = len(out_df)
        tsl = 1000 * out_df['esl'] if n else None
        trs = [p['tr'] for p in ply_states if p.get('tr')]
        klps = out_df['kl'].dropna().tolist() if n else []
        klvs = [kl_divergence(t['wdl_target'], t['root_wdl_nn']) for t in trs
                if t.get('wdl_target') is not None
                and t.get('root_wdl_nn') is not None]
        quality = {
            'cpl': out_df['delta'].mean() if n else None,
            'tsl': tsl.mean() if n else None,
            'klv': float(np.mean(klvs)) if klvs else None,
            'klp': float(np.mean(klps)) if klps else None,
        }
        scenario = game_data.get('scenario', 'unknown')
        name = report_row_name(scenario, game_data.get('stockfish_color'))
        self.report_rows[name].add_game(game_data['result'], game_plies, quality)
        if scenario == 'paired_validation' or not n:
            return
        quality['tsl_mistake'] = float((tsl > TSL_MISTAKE).mean())
        quality['tsl_blunder'] = float((tsl > TSL_BLUNDER).mean())
        for m, v in quality.items():
            if v is not None and np.isfinite(v):
                self.trends[m].add(v)

    def accumulate_blunder_stats(self, missed_mate, best_cp, played_cp, cpl,
                                 z_stm, esl, cfg):
        """Bump the blunder-type rows this ply falls in; returns their keys."""
        keys = []

        def bump(key, value):
            keys.append(key)
            self.total_blunder[key]['n'] += 1
            self.total_blunder[key]['cpl'] += value

        bump('total', cpl)
        if missed_mate:
            bump('missed_mate', cpl)
            return keys

        if esl >= cfg.rescore_esl_blunder:
            bump('blunder', cpl)
            if z_stm <= 0:
                bump('blunder_lost', cpl)
        elif esl >= cfg.rescore_esl_inaccuracy:
            bump('inaccuracy', cpl)
        if esl >= ESL_ANY_MIN:
            bump('blunder_any', cpl)

        _, label = is_esl_candidate(
            best_cp, played_cp, esl, z_stm, cfg.rescore_esl_blunder)
        if label == "F":
            bump('F', cpl)
        return keys

    def count_lc0_send(self, keys):
        for key in keys:
            self.total_blunder[key]['lc0'] += 1

    def print_ctrl_stats(self):
        """Search controller since this process started: how each search
        ended and the quality of the move it played."""
        a = self.ctrl_acc
        n = a.n
        if not n:
            return

        def line(label, g, share):
            k, sims, tsl, cpl, bl = g
            if k:
                console.out(f"  {label:<12}{share:>10.1%}{sims / k:>9.0f}"
                            f"{tsl / k:>9.2f}{cpl / k:>9.2f}{bl / k:>11.2%}")

        def tsl_line(label, same, chg):
            sk, st = same
            ck, ct, cr = chg
            same = st / sk if sk else 0.0
            chg = ct / ck if ck else 0.0
            rej = cr / ck if ck else 0.0
            console.out(f"  {label:<12}{same:>11.2f}{chg:>10.2f}{rej:>10.2f}"
                        f"{f'{rej - chg:+.2f} ({ck})':>17}")

        def count_line(label, k, extra, changed):
            console.out(f"{label:<14}{f'{k} ({k / n:.1%})':<16}"
                        f"{f'{extra:+.0f} sims':<13}changed {changed:.0%}")

        old_n = f" / {a.old[0]} old xc0" if a.old[0] else ""
        console.header("CONTROLLER", LOG_WIDTH)
        console.out(f"all {self.ctrl_games} games since start "
                    f"({n} ctrl{old_n} moves)")
        console.out(f"{'stop':<14}{'share':>10}{'sims':>9}{'TSL':>9}{'CPL':>9}"
                    f"{'blund':>11}")
        for g in CtrlStats.GROUPS[:-1]:
            line(g, a.groups[g], a.groups[g][0] / n)
        line("all", a.all, 1.0)
        if a.old[0]:
            # old rules: share is of all xc0 moves
            line("old", a.old, a.old[0] / (n + a.old[0]))

        saved = 1 - a.sims / a.sched if a.sched else float("nan")
        n_ext = a.n_ext
        extra = a.ext_extra / n_ext if n_ext else 0.0
        changed = a.ext_changed / n_ext if n_ext else 0.0
        n_rb = a.n_rb
        rb_extra = a.rb_extra / n_rb if n_rb else 0.0
        rb_changed = a.rb_changed / n_rb if n_rb else 0.0
        console.out(f"{'sims':<14}{a.sims / 1e6:.2f}M/{a.sched / 1e6:.2f}M   "
                    f"saved {saved:.1%}")
        if a.old_sched:
            console.out(f"{'  old':<14}{a.old_sims / 1e6:.2f}M/"
                        f"{a.old_sched / 1e6:.2f}M   "
                        f"saved {1 - a.old_sims / a.old_sched:.1%}")
        count_line("extend", n_ext, extra, changed)
        console.out(f"{'  2+':<14}{a.n_multi} ({a.n_multi / n:.1%})")
        count_line("rebuild", n_rb, rb_extra, rb_changed)
        console.out(f"{'':<14}{'same':>11}{'changed':>10}{'rejected':>10}{'gain':>17}")
        tsl_line("ext TSL", a.ext_same, a.ext_chg)
        tsl_line("rb TSL", a.rb_same, a.rb_chg)
        console.out(f"{'ctrl':<14}{a.ms / n:.1f} ms/mv    {a.checkins / n:.1f} ci/mv")
        console.out(f"{'':<14}stab {a.stab / n:.3f}   qual {a.qual / n:.3f}   "
                    f"ties {a.ties / max(1, a.checkins):.2%}")
        # the 100-game report's own header closes this block when it follows
        if self.games_processed % REPORT_EVERY:
            console.out("=" * LOG_WIDTH)

    def trend_lines(self, admission):
        """The quality trend table: a row per TREND_SPANS EMA that has seen
        enough games, the KL quantiles, and acc."""
        def cell(v, width, spec, unit=""):
            text = "" if v is None else format(v, spec) + unit
            return f"{text:>{width}}"

        def row(label, cpl=None, tsl=None, klv=None, klp=None, mistake=None,
                blunder=None):
            return (f"{label:<16}" + cell(cpl, 7, ".2f") + cell(tsl, 7, ".2f")
                    + cell(klv, 7, ".3f") + cell(klp, 6, ".2f")
                    + cell(None if mistake is None else 100 * mistake, 9, ".1f", "%")
                    + cell(None if blunder is None else 100 * blunder, 10, ".1f", "%")
                    ).rstrip()

        lines = [f"{'trend (game EMA)':<16}{'CPL':>7}{'TSL':>7}{'KLv':>7}{'KLp':>6}"
                 f"{f'TSL>{TSL_MISTAKE}':>9}{f'TSL>{TSL_BLUNDER}':>10}"]
        for i, span in enumerate(TREND_SPANS):
            vals = {m: t.value(i) for m, t in self.trends.items()}
            if vals['cpl'] is not None:
                lines.append(row(f"ema {span}", vals['cpl'], vals['tsl'], vals['klv'],
                                 vals['klp'], vals['tsl_mistake'], vals['tsl_blunder']))
        lines.append(row("p50", klv=admission.kl_value_q50, klp=admission.kl_q50))
        lines.append(row("p80", klv=admission.kl_value_q80, klp=admission.kl_q80))
        a = admission.acc_ema
        if a:
            lines.append(row("acc", a['cpl'], a['tsl'], a['klv'], a['klp'],
                             a['tsl_mistake'], a['tsl_blunder']))
        return lines

    def print_report(self, admission, backlog):
        """Every REPORT_EVERY games: quality trends, throughput, SF and
        training targets. The SF and recent-target windows reset here. The
        per-scenario table is the epoch log's (it reads report_rows)."""
        def cols(label, cells, widths):
            line = f"{label:<14}" + "".join(
                f"{c:>{w}}" for c, w in zip(cells, widths))
            console.out(line.rstrip())

        console.out(" RESCORE ".center(LOG_WIDTH, "="))
        for line in self.trend_lines(admission):
            console.out(line)
        console.out(" THROUGHPUT ".center(LOG_WIDTH, "="))

        if self.start_time is not None:
            elapsed = time.time() - self.start_time
            avg_depth = (self.sf_depth_sum / self.sf_depth_count
                         if self.sf_depth_count else 0.0)
            cols("throughput", ["games", "games/hr", "moves/s", "depth"], [12] * 4)
            cols("", [self.games_processed,
                      f"{self.games_processed / elapsed * 3600:.1f}",
                      f"{self.total_plies / elapsed:.2f}",
                      f"{avg_depth:.1f}"], [12] * 4)

        ms_pos = (1000 * self.sf_compute_time / self.sf_call_count
                  if self.sf_call_count else 0.0)
        ms_ply = (1000 * self.sf_compute_time / self.sf_compute_count
                  if self.sf_compute_count else 0.0)
        # share of plies where xerces already played SF's best move, so the
        # second pass was skipped
        first_run = (100 * (self.sf_compute_count - self.sf_rerun_count)
                     / self.sf_compute_count if self.sf_compute_count else 0.0)
        sf_widths = (11, 10, 10, 9, 8)
        cols("SF", ["positions", "ms/pos", "ms/ply", "1st run", "backlog"], sf_widths)
        cols("", [self.n_sf_submitted, f"{ms_pos:.0f}ms", f"{ms_ply:.0f}ms",
                  f"{first_run:.1f}%", backlog],
             sf_widths)

        def share(n, d):
            return f"{n} ({n / d:.1%})" if d else f"{n}"
        # positions skipped along a PV, of all positions rescored
        window = (f"last {REPORT_EVERY} "
                  f"{share(self.pv_skips_window, self.sf_positions_window)}")
        console.out(f"{'PV skips':<14}{window:<27}"
                    f"total {share(self.pv_skips, self.sf_positions)}")
        self.pv_skips_window = self.sf_positions_window = 0
        console.out("")

        def kept(sc, kind):
            off = sc[f'{kind}offered']
            return f"{sc[f'{kind}accepted'] / off * 100:.1f}%" if off else "-"

        def admitted_cells(sc):
            return [sc['accepted'], kept(sc, ''), sc['sf_accepted'], kept(sc, 'sf_'),
                    sc['vsl_accepted'], kept(sc, 'vsl_')]

        def correction_cells(sc):
            # sent and back do not balance within a window: a chain is
            # answered a few seconds after it is sent, often after this print
            total = (sc['accepted'] + sc['sf_accepted'] + sc['vsl_accepted']
                     + sc['lc0_samples'])
            pct = f"{sc['lc0_samples'] / total * 100:.1f}%" if total else "-"
            return [sc['lc0_queued'], sc['lc0_samples'], pct]

        six, three = [8] * 6, [8] * 3
        cols("admitted", ["xc0", "xc0-%", "sf", "sf-%", "lc0", "lc0-%"], six)
        cols(f"  last {REPORT_EVERY}", admitted_cells(admission.sample_counts_window), six)
        cols("  total", admitted_cells(admission.sample_counts), six)
        cols("corrections", ["sent", "back", "share"], three)
        cols(f"  last {REPORT_EVERY}", correction_cells(admission.sample_counts_window),
             three)
        cols("  total", correction_cells(admission.sample_counts), three)
        console.out(f"training samples this round: {self.written_this_round} | "
                    f"total: {self.written_total}")
        console.out("=" * LOG_WIDTH)

        self.sf_compute_time = 0.0
        self.sf_compute_count = 0
        self.sf_call_count = 0
        self.sf_rerun_count = 0
        self.sf_depth_sum = 0
        self.sf_depth_count = 0
        admission.sample_counts_window = zero_sample_counts()
