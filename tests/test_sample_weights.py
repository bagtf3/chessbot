import numpy as np
import pytest
import torch
import torch.nn as nn

from xerces.training.eval_metrics import combine_slices, metrics_block, report_validation
from xerces.training.retrain_worker import (
    miss_tiers, miss_weights, slice_eval_dict, tier_names, validate_slice,
)
from xerces.training.train_pytorch import (
    POLICY_DIM, loss_summary_from_preds, normalize_bounded_mean, score_post_eval,
)
from xerces.training.replay_buffer import stack_policies


def test_zero_weights_stay_zero_and_mean_is_one():
    rng = np.random.default_rng(0)
    stored = rng.choice([0.0, 0.5, 1.0], size=20_000, p=[0.01, 0.04, 0.95]).astype(np.float32)
    w = miss_weights(rng.integers(0, 6, len(stored)), stored)
    out = normalize_bounded_mean(w).astype(np.float32)
    assert (out[stored == 0] == 0).all()
    assert out[stored > 0].min() >= np.float32(0.05) and out.max() <= 3.0
    assert out.mean(dtype=np.float64) == pytest.approx(1.0, abs=1e-6)


def test_weights_all_zero():
    assert (normalize_bounded_mean(np.zeros(8)) == 0).all()


def test_miss_tiers_excludes_inactive_from_quantiles():
    rng = np.random.default_rng(1)
    base_miss = rng.uniform(0.0, 2.0, size=1000)
    base_tier = miss_tiers(base_miss)

    # Append 200 inactive (pwht == 0) rows with huge policy miss
    big_miss = np.concatenate([base_miss, np.full(200, 1e6)])
    active = np.concatenate([np.ones(1000, dtype=bool), np.zeros(200, dtype=bool)])
    tier = miss_tiers(big_miss, active=active)

    assert np.array_equal(tier[:1000], base_tier)
    assert (tier[1000:] == -1).all()

    # Inactive rows always get 0.0 weight even if stored > 0
    stored = np.concatenate([np.ones(1000, dtype=np.float32), np.zeros(200, dtype=np.float32)])
    w = miss_weights(tier, stored)
    assert np.allclose(w[:1000], miss_weights(base_tier, np.ones(1000, dtype=np.float32)))
    assert (w[1000:] == 0.0).all()
    assert (miss_weights(np.full(5, -1, dtype=np.int8), np.ones(5, dtype=np.float32)) == 0.0).all()

    # All-inactive edge case
    t_empty = miss_tiers(base_miss, active=np.zeros(1000, dtype=bool))
    assert (t_empty == -1).all()


def _make_record(rng, pwht, source="xc0", md=0):
    x = np.zeros(16, dtype=np.uint8)
    n_legal = 6
    idxs = rng.choice(POLICY_DIM, size=n_legal, replace=False).astype(np.int16)
    if pwht == 0.0:
        vals = np.full(n_legal, 1.0 / n_legal, dtype=np.float32)
    else:
        raw = rng.exponential(1.0, size=n_legal)
        vals = (raw / raw.sum()).astype(np.float32)
    Y = np.array([1.0, 0.0, 0.0] if pwht > 0 else [0.0, 0.0, 1.0], dtype=np.float32)
    return (x, None, (idxs, vals), Y, 1.0, float(pwht), source, md)


def test_eval_metrics_and_loss_summary_exclude_zero_pwht(tmp_path):
    rng = np.random.default_rng(2)
    n_pos, n_zero = 40, 15
    pos_recs = [_make_record(rng, 1.0, source="xc0") for _ in range(n_pos)]
    zero_recs = [_make_record(rng, 0.0, source="xc0", md=-3) for _ in range(n_zero)]
    all_recs = pos_recs + zero_recs

    wdl_pos = rng.dirichlet([2.0, 2.0, 2.0], size=n_pos).astype(np.float32)
    wdl_zero = rng.dirichlet([1.0, 1.0, 5.0], size=n_zero).astype(np.float32)
    wdl_all = np.concatenate([wdl_pos, wdl_zero])

    lg_pos = rng.normal(0.0, 2.0, size=(n_pos, POLICY_DIM)).astype(np.float32)
    # Extreme bad logits on pwht==0 rows so any leak is unmistakable
    lg_zero = rng.normal(0.0, 15.0, size=(n_zero, POLICY_DIM)).astype(np.float32)
    lg_all = np.concatenate([lg_pos, lg_zero])

    mch_pos = rng.uniform(-0.5, 0.5, size=n_pos).astype(np.float32)
    mch_zero = np.full(n_zero, -0.9, dtype=np.float32)
    mch_all = np.concatenate([mch_pos, mch_zero])

    s_pos = validate_slice(pos_recs, wdl_pos, lg_pos, mch_pos)
    s_all = validate_slice(all_recs, wdl_all, lg_all, mch_all)
    # Also verify combine_slices and slice_eval_dict preserve policy_valid
    s_comb = combine_slices([
        validate_slice(pos_recs, wdl_pos, lg_pos, mch_pos),
        validate_slice(zero_recs, wdl_zero, lg_zero, mch_zero),
    ])
    s_sub = slice_eval_dict(s_comb, np.ones(len(all_recs), dtype=bool))

    b_pos = metrics_block(s_pos)
    b_all = metrics_block(s_all)
    b_sub = metrics_block(s_sub)

    policy_keys = (
        "policy_ce", "policy_kl", "uniform_ce", "policy_target_ent",
        "top1_exact", "avg_top_prob", "top1_mass", "top3_mass",
        "top3_mass_target", "mass_on_legal", "ce_gain", "ce_gain_frac",
        "avg_top_prob_target",
    )
    for k in policy_keys:
        assert b_all[k] == pytest.approx(b_pos[k], rel=1e-6, abs=1e-6), k
        assert b_sub[k] == pytest.approx(b_pos[k], rel=1e-6, abs=1e-6), k
    # Value and n_val still include all rows
    assert b_all["n_val"] == n_pos + n_zero
    assert b_all["value_ce"] != pytest.approx(b_pos["value_ce"], abs=1e-3)

    # loss_summary_from_preds excludes policy_valid == False from policy / policy_kl only
    P_pos = stack_policies([r[2] for r in pos_recs], index=None).astype(np.float64)
    P_all = stack_policies([r[2] for r in all_recs], index=None).astype(np.float64)
    Y_pos = np.array([r[3] for r in pos_recs], dtype=np.float32)
    Y_all = np.array([r[3] for r in all_recs], dtype=np.float32)
    md_pos = np.array([r[7] for r in pos_recs], dtype=np.int8)
    md_all = np.array([r[7] for r in all_recs], dtype=np.int8)
    pv = np.array([r[5] > 0 for r in all_recs], dtype=bool)

    ls_pos = loss_summary_from_preds(wdl_pos, lg_pos, mch_pos, Y_pos, P_pos, md_pos)
    ls_all = loss_summary_from_preds(
        wdl_all, lg_all, mch_all, Y_all, P_all, md_all, policy_valid=pv)
    assert ls_all["policy"] == pytest.approx(ls_pos["policy"], rel=1e-6, abs=1e-6)
    assert ls_all["policy_kl"] == pytest.approx(ls_pos["policy_kl"], rel=1e-6, abs=1e-6)
    assert ls_all["value"] != pytest.approx(ls_pos["value"], abs=1e-3)

    # report_validation + plot generation succeeds with policy_valid present
    report_validation(1, str(tmp_path), {"xc0": s_all}, overall_slice=s_all)
    assert (tmp_path / "validation_latest.png").exists()


def test_score_post_eval_excludes_zero_pwht_from_holdout_d_and_tiers():
    rng = np.random.default_rng(3)
    n_pos, n_zero = 32, 12
    pos_recs = [_make_record(rng, 1.0) for _ in range(n_pos)]
    zero_recs = [_make_record(rng, 0.0, md=-4) for _ in range(n_zero)]
    all_recs = pos_recs + zero_recs

    # Deterministic stub model keyed by first byte of X
    for idx, r in enumerate(all_recs):
        r[0][0] = idx % 256

    logits_table = torch.from_numpy(rng.normal(0.0, 2.0, size=(len(all_recs), POLICY_DIM)).astype(np.float32))
    logits_table[n_pos:] *= 8.0  # huge policy error on pwht==0 rows
    val_table = torch.from_numpy(rng.normal(0.0, 1.0, size=(len(all_recs), 3)).astype(np.float32))
    mch_table = torch.from_numpy(rng.uniform(-0.8, 0.8, size=(len(all_recs), 1)).astype(np.float32))

    class StubNet(nn.Module):
        mch_logit = False

        def forward(self, x):
            ids = x[:, 0].long()
            return logits_table[ids], val_table[ids], mch_table[ids]

    def build_post_eval(recs):
        X = np.stack([r[0] for r in recs])
        P = [r[2] for r in recs]
        Y = np.array([r[3] for r in recs], dtype=np.float32)
        pw = np.array([r[5] for r in recs], dtype=np.float32)
        pv = pw > 0
        md = np.array([r[7] for r in recs], dtype=np.int8)
        ids = X[:, 0].astype(np.int64)
        lgs = logits_table[ids].numpy()
        wdl = torch.softmax(val_table[ids], dim=-1).numpy()
        mch = mch_table[ids].squeeze(-1).numpy()
        P_dense = stack_policies(P, index=None).astype(np.float64)
        bef = loss_summary_from_preds(wdl, lgs, mch, Y, P_dense, md, policy_valid=pv)
        # Dummy per-row miss with huge values on pw==0
        pol_miss = np.where(pv, np.linspace(0.1, 1.0, len(recs)), 1e5)
        val_miss = np.linspace(0.1, 1.0, len(recs))
        return {
            "holdout": {"X": X, "P": P, "Y": Y, "policy_valid": pv, "md": md, "before": bef},
            "d_set": {
                "X": X, "P": P, "Y": Y, "policy_valid": pv, "md": md,
                "wdl0": wdl, "logits0": lgs.astype(np.float16),
                "tier_p": miss_tiers(pol_miss, active=pv),
                "tier_v": miss_tiers(val_miss),
                "names": tier_names(),
                "slices": {"primary": (0, len(recs))},
                "before": {"primary": bef},
            },
        }

    net = StubNet()
    stats_pos, tiers_pos = score_post_eval(
        None, 1, net, build_post_eval(pos_recs), batch_size=16, device="cpu", write_tiers=False)
    stats_all, tiers_all = score_post_eval(
        None, 1, net, build_post_eval(all_recs), batch_size=16, device="cpu", write_tiers=False)

    # Holdout and D policy metrics are identical with or without pwht == 0 rows
    assert stats_all["holdout_after_policy"] == pytest.approx(stats_pos["holdout_after_policy"], rel=1e-6, abs=1e-6)
    assert stats_all["holdout_before_policy"] == pytest.approx(stats_pos["holdout_before_policy"], rel=1e-6, abs=1e-6)
    assert stats_all["d_primary_after_policy"] == pytest.approx(stats_pos["d_primary_after_policy"], rel=1e-6, abs=1e-6)
    assert stats_all["d_primary_before_policy"] == pytest.approx(stats_pos["d_primary_before_policy"], rel=1e-6, abs=1e-6)

    # Policy tier counts and values exclude pwht == 0 rows completely
    pol_tiers_pos = {r["tier"]: r for r in tiers_pos if r["head"] == "policy"}
    pol_tiers_all = {r["tier"]: r for r in tiers_all if r["head"] == "policy"}
    assert sum(r["n"] for r in pol_tiers_all.values()) == n_pos
    assert pol_tiers_all == pol_tiers_pos

    # Value tiers still count all rows
    val_tiers_all = [r for r in tiers_all if r["head"] == "value"]
    assert sum(r["n"] for r in val_tiers_all) == n_pos + n_zero

