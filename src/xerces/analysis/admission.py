"""Which samples enter live_buffer, and the running statistics that decide it."""
import random

from xerces.training.opening_counts import REWEIGHT_INELIGIBLE, band_weights

# admit: every live_buffer sample is accepted on these rules. A move SF played
# counts as TSL 0. KLm = max(KLv / KLv_p80, KLp / KLp_p80), clipped to
# [ACCEPT_KL_FLOOR, 1]; a right move (TSL <= ACCEPT_TSL_GOOD) that was extended,
# had a lock rejected or has KLm 1 is always taken, the rest are drawn at
# max(ACCEPT_FLOOR, draw * opening band weight * KLm)
ACCEPT_TSL_GOOD = 50
ACCEPT_KL_FLOOR = 0.4
ACCEPT_FLOOR = 0.05
ACCEPT_DRAW_P = 0.8
# a forced move teaches nothing; a few stay so the model keeps seeing them
ACCEPT_ONE_LEGAL_P = 0.2
# per-ply TSL thresholds for the mistake / blunder rates in the trend lines
TSL_MISTAKE = 50
TSL_BLUNDER = 120
# per-ply EMA span for the trend table's acc row (admitted xc0 plies)
ACC_EMA_SPAN = 20000


def zero_sample_counts():
    """xc0 offered / accepted (no prefix), the same for SF's and lc0's plies
    in their match games, and the correction chains sent and samples back."""
    return {'offered': 0, 'accepted': 0, 'sf_offered': 0, 'sf_accepted': 0,
            'vsl_offered': 0, 'vsl_accepted': 0,
            'lc0_queued': 0, 'lc0_samples': 0}


def update_ema_quantile(estimate, x, target_q, lr):
    """Online stochastic-approximation quantile tracker (Robbins-Monro).
    Self-corrects toward the point where P(X < estimate) == target_q."""
    if x < estimate:
        return estimate + lr * (target_q - 1.0)
    return estimate + lr * target_q


def ctrl_shaky(tr):
    """The controller extended or rebuilt this move or rejected one of its
    locks."""
    cs = tr.get('ctrl_sum') or {}
    return bool(cs.get('ext') or cs.get('rejections') or cs.get('rb'))


class Admission:
    """Acceptance sampling into live_buffer, with its KL quantiles and the
    offered / accepted counts."""

    def __init__(self, live_buffer, opening_counts):
        self.live_buffer = live_buffer
        self.opening_counts = opening_counts
        self.sample_counts = zero_sample_counts()
        self.sample_counts_window = zero_sample_counts()
        # seeded at observed admitted-ply levels
        self.acc_ema = {'cpl': 4.81, 'tsl': 6.03, 'klv': 0.115, 'klp': 0.47,
                        'tsl_mistake': 0.045, 'tsl_blunder': 0.002}
        self.kl_q50 = 0.21  # online-tracked EMA median of eligible-ply KL
        self.kl_q80 = 0.55  # online-tracked EMA 80th percentile of eligible-ply KL
        self.kl_value_q50 = 0.024  # EMA median of eligible-ply KL(target, root_wdl_nn)
        self.kl_value_q80 = 0.124  # EMA 80th percentile of the same

    def admit(self, entry, okey, tsl, klv, klp, shaky, is_draw, n_legal):
        """Acceptance sampling into live_buffer; a proven mate always gets in.
        lc0 teacher samples skip this. Returns True if the sample was taken."""
        if entry[7] != 0:
            self.live_buffer.append(entry, okey)
            return True
        if n_legal <= 1:
            ok = random.random() < ACCEPT_ONE_LEGAL_P
        else:
            klm = max(klv / max(self.kl_value_q80, 1e-6),
                      klp / max(self.kl_q80, 1e-6))
            klm = min(max(klm, ACCEPT_KL_FLOOR), 1.0)
            if tsl <= ACCEPT_TSL_GOOD and (shaky or klm >= 1.0):
                ok = True
            else:
                freq = (1.0 if okey in (None, REWEIGHT_INELIGIBLE)
                        else float(band_weights(self.opening_counts.counts[okey])))
                p = (ACCEPT_DRAW_P if is_draw else 1.0) * freq * klm
                ok = random.random() < max(ACCEPT_FLOOR, p)
        if ok:
            self.live_buffer.append(entry, okey)
        return ok

    def count_offer(self, kind, ok):
        """Offered / accepted counts: kind is xc0, sf or vsl (lc0's plies)."""
        prefix = '' if kind == 'xc0' else f'{kind}_'
        for c in (self.sample_counts, self.sample_counts_window):
            c[f'{prefix}offered'] += 1
            c[f'{prefix}accepted'] += int(ok)

    def count(self, key, n=1):
        self.sample_counts[key] += n
        self.sample_counts_window[key] += n

    def track_klp(self, kl, lr):
        self.kl_q50 = update_ema_quantile(self.kl_q50, kl, 0.5, lr)
        self.kl_q80 = update_ema_quantile(self.kl_q80, kl, 0.8, lr)

    def track_klv(self, kl, lr):
        self.kl_value_q50 = update_ema_quantile(self.kl_value_q50, kl, 0.5, lr)
        self.kl_value_q80 = update_ema_quantile(self.kl_value_q80, kl, 0.8, lr)

    def track_accepted(self, cpl, tsl, klv, klp):
        a = 2.0 / (ACC_EMA_SPAN + 1.0)
        for k, v in (('cpl', cpl), ('tsl', tsl), ('klv', klv), ('klp', klp),
                     ('tsl_mistake', tsl > TSL_MISTAKE),
                     ('tsl_blunder', tsl > TSL_BLUNDER)):
            self.acc_ema[k] += a * (float(v) - self.acc_ema[k])
