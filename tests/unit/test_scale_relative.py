"""Unit tests for `src/scale_relative.py` (Scale-Relative Universal Model, Issue #209)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from src.scale_relative import (
    DEFAULT_FOCAL_INDICES,
    DEFAULT_SCALE_LADDER,
    EXTENDED_CASCADE_LADDER,
    EXTENDED_FOCAL_INDICES,
    FEATURE_FAMILIES,
    FIVE_STATE_NAMES,
    RELATIVE_OFFSETS,
    TARGET_SPECIALIZED_FAMILIES,
    build_scale_covariant_targets,
    build_scale_relative_stencil,
    classify_scale_k_situation,
    compute_causal_afs_price_divergence,
    compute_scale_covariant_zigzag,
    compute_scale_ladder_pyramid,
    compute_scale_ladder_state,
    compute_situation_pyramid,
    fit_even_logreg,
    fit_even_ridge,
    fit_odd_ridge,
    invert_ohlc_log_dual,
    predict_even_logreg,
    predict_even_ridge,
    predict_odd_ridge,
    run_universal_cross_scale_audit,
)


def _make_synthetic_ohlcv(n_bars: int = 2600, seed: int = 209) -> pd.DataFrame:
    """Generate realistic multi-frequency OHLCV series (~1H-scale vol, n=2600 bars).

    Volatility is calibrated around ~0.45% per bar so `sigma_k = sqrt(S_k) * atr20`
    crosses the 8x friction viability boundary (`8 * 0.0040 = 0.032`) cleanly across
    `DEFAULT_FOCAL_INDICES` (`S_k = 13 .. 233`).
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01 00:00:00+00:00", periods=n_bars, freq="1h")
    t = np.arange(n_bars, dtype=float)
    # Multi-scale sinusoidal drift + volatility regime modulation + noise (~0.45% log-ATR)
    vol_mod = 1.0 + 0.35 * np.sin(2.0 * np.pi * t / 310.0)
    drift = 0.0008 * np.sin(2.0 * np.pi * t / 180.0) + 0.0005 * np.cos(2.0 * np.pi * t / 520.0)
    rets = drift + vol_mod * rng.normal(0.0, 0.0024, size=n_bars)
    close = 30000.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[30000.0], close[:-1]])
    spread = np.abs(rng.normal(0.0014, 0.0005, size=n_bars)) * vol_mod + 0.0002
    high = np.maximum(open_, close) * np.exp(spread)
    low = np.minimum(open_, close) * np.exp(-spread)
    volume = rng.uniform(50.0, 500.0, size=n_bars)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


@pytest.fixture(scope="module")
def synth_bundle():
    df = _make_synthetic_ohlcv(n_bars=2600, seed=209)
    ladder_state = compute_scale_ladder_state(df)
    stencils = {k: build_scale_relative_stencil(ladder_state, k) for k in DEFAULT_FOCAL_INDICES}
    targets = {k: build_scale_covariant_targets(df, ladder_state, k) for k in DEFAULT_FOCAL_INDICES}
    return df, ladder_state, stencils, targets


@pytest.fixture(scope="module")
def synth_inv_bundle(synth_bundle):
    df, _, _, _ = synth_bundle
    df_inv = invert_ohlc_log_dual(df)
    ladder_inv = compute_scale_ladder_state(df_inv)
    stencils_inv = {k: build_scale_relative_stencil(ladder_inv, k) for k in DEFAULT_FOCAL_INDICES}
    targets_inv = {k: build_scale_covariant_targets(df_inv, ladder_inv, k) for k in DEFAULT_FOCAL_INDICES}
    return df_inv, ladder_inv, stencils_inv, targets_inv


def test_causality_shock_all_focal_scales(synth_bundle) -> None:
    """Perturbing OHLCV >= t_shock by *1.45 must cause exact 0.0 diff before t_shock everywhere."""
    df, ladder_base, stencils_base, targets_base = synth_bundle
    t_shock = 2280

    df_shock = df.copy()
    df_shock.iloc[t_shock:, df_shock.columns.get_indexer(["open", "high", "low", "close"])] *= 1.45

    ladder_shk = compute_scale_ladder_state(df_shock)
    stencils_shk = {k: build_scale_relative_stencil(ladder_shk, k) for k in DEFAULT_FOCAL_INDICES}
    targets_shk = {k: build_scale_covariant_targets(df_shock, ladder_shk, k) for k in DEFAULT_FOCAL_INDICES}

    # 1) All focal-scale even & odd features must have max_abs_diff == 0.0 for t < t_shock
    for k in DEFAULT_FOCAL_INDICES:
        eb = stencils_base[k]["even_mat"][:t_shock]
        es = stencils_shk[k]["even_mat"][:t_shock]
        ob = stencils_base[k]["odd_mat"][:t_shock]
        os_ = stencils_shk[k]["odd_mat"][:t_shock]

        assert np.array_equal(np.isfinite(eb), np.isfinite(es)), f"Even NaN mask shifted at k={k}"
        assert np.array_equal(np.isfinite(ob), np.isfinite(os_)), f"Odd NaN mask shifted at k={k}"

        fin_e = np.isfinite(eb)
        fin_o = np.isfinite(ob)
        assert int(np.sum(fin_e)) > 0 and int(np.sum(fin_o)) > 0, f"No finite features before shock at k={k}"
        assert float(np.max(np.abs(eb[fin_e] - es[fin_e]))) == 0.0, f"Even causality leak at k={k}"
        assert float(np.max(np.abs(ob[fin_o] - os_[fin_o]))) == 0.0, f"Odd causality leak at k={k}"

    # 2) Purged OOS predictions (including ZigZag-confirmed I4 and fixed-horizon I2/I1) must have diff == 0.0 < t_shock
    # Use explicit fold bounds where t_shock falls inside the final fold to verify intra-fold zero leakage too!
    folds = [(1040, 1430), (1430, 1820), (1820, 2210), (2210, 2600)]
    for tgt_name in ("Y_I2_log_rv", "Y_I4_rev_near", "Y_I1_ret"):
        aud_base = run_universal_cross_scale_audit(
            stencils_base, targets_base, tgt_name, mode="loso", fold_bounds=folds, min_train_rows=40
        )
        aud_shk = run_universal_cross_scale_audit(
            stencils_shk, targets_shk, tgt_name, mode="loso", fold_bounds=folds, min_train_rows=40
        )
        n_checked = 0
        for k in DEFAULT_FOCAL_INDICES:
            pb = aud_base["per_scale"][k]["oos_preds"][:t_shock]
            ps = aud_shk["per_scale"][k]["oos_preds"][:t_shock]
            assert np.array_equal(np.isfinite(pb), np.isfinite(ps)), (
                f"OOS pred mask shifted before shock for {tgt_name}, k={k}"
            )
            fin_p = np.isfinite(pb)
            if np.any(fin_p):
                n_checked += int(np.sum(fin_p))
                diff = float(np.max(np.abs(pb[fin_p] - ps[fin_p])))
                assert diff == 0.0, f"OOS causality leak for {tgt_name}, k={k}: {diff}"
        assert n_checked > 0, f"No OOS predictions evaluated before shock for {tgt_name}"


def test_exact_dual_log_symmetry_all_focal_scales(synth_bundle, synth_inv_bundle) -> None:
    """Under invert_ohlc_log_dual(df), verify <1e-10 parity on stencils, ZigZag, targets, and models."""
    _, _, stencils_a, targets_a = synth_bundle
    _, _, stencils_b, targets_b = synth_inv_bundle

    even_targets = (
        "Y_I2_log_rv",
        "Y_I2_sym_mae",
        "Y_I3_lvl_hold",
        "Y_I4_rev_near",
        "Y_I4_exhaust",
        "Y_I5_eff_ratio",
        "Y_I5_macro_trend",
    )
    binary_targets = ("Y_I3_lvl_hold", "Y_I4_rev_near", "Y_I4_exhaust", "Y_I5_macro_trend")

    for k in DEFAULT_FOCAL_INDICES:
        # 1) Stencil even & odd features
        ea, eb = stencils_a[k]["even_mat"], stencils_b[k]["even_mat"]
        oa, ob = stencils_a[k]["odd_mat"], stencils_b[k]["odd_mat"]
        assert np.array_equal(np.isfinite(ea), np.isfinite(eb)), f"Even NaN mismatch at k={k}"
        assert np.array_equal(np.isfinite(oa), np.isfinite(ob)), f"Odd NaN mismatch at k={k}"

        fin_e = np.isfinite(ea)
        fin_o = np.isfinite(oa)
        assert int(np.sum(fin_e)) > 0 and int(np.sum(fin_o)) > 0
        even_err = float(np.max(np.abs(ea[fin_e] - eb[fin_e])))
        odd_err = float(np.max(np.abs(oa[fin_o] + ob[fin_o])))
        assert even_err < 1e-10, f"Even dual-symmetry failed at k={k}: {even_err}"
        assert odd_err < 1e-10, f"Odd dual-symmetry failed at k={k}: {odd_err}"

        # 2) Scale-covariant ZigZag: 0 pivot mismatches & exact direction negation
        zza = targets_a[k]["zigzag"]
        zzb = targets_b[k]["zigzag"]
        assert len(zza["pivots"]) > 2, f"Too few ZigZag pivots at k={k}"
        assert len(zza["pivots"]) == len(zzb["pivots"]), f"Pivot count mismatch at k={k}"
        for pa, pb in zip(zza["pivots"], zzb["pivots"]):
            assert pa["idx"] == pb["idx"]
            assert pa["dir"] == -pb["dir"]
            assert pa["confirm_idx"] == pb["confirm_idx"]
        assert np.array_equal(zza["next_confirm_idx"], zzb["next_confirm_idx"])
        fin_tr = np.isfinite(zza["time_to_rev"])
        assert np.array_equal(fin_tr, np.isfinite(zzb["time_to_rev"]))
        assert float(np.max(np.abs(zza["time_to_rev"][fin_tr] - zzb["time_to_rev"][fin_tr]))) == 0.0
        fin_ra = np.isfinite(zza["rem_amp_frac"])
        assert float(np.max(np.abs(zza["rem_amp_frac"][fin_ra] - zzb["rem_amp_frac"][fin_ra]))) < 1e-10

        # 3) All targets: even match < 1e-10, odd negate < 1e-10, 0 binary label mismatches
        for tk in even_targets:
            ya, yb = targets_a[k][tk], targets_b[k][tk]
            assert np.array_equal(np.isfinite(ya), np.isfinite(yb)), f"Target NaN mismatch {tk} k={k}"
            fin_y = np.isfinite(ya)
            assert int(np.sum(fin_y)) > 0, f"No valid targets for {tk} k={k}"
            err = float(np.max(np.abs(ya[fin_y] - yb[fin_y])))
            assert err < 1e-10, f"Target {tk} dual-symmetry failed at k={k}: {err}"
            if tk in binary_targets:
                mismatches = int(np.sum(ya[fin_y] != yb[fin_y]))
                assert mismatches == 0, f"Binary label mismatch on {tk} k={k}: {mismatches}"
            assert np.array_equal(targets_a[k]["confirm_idx"][tk], targets_b[k]["confirm_idx"][tk])

        y1a, y1b = targets_a[k]["Y_I1_ret"], targets_b[k]["Y_I1_ret"]
        fin_y1 = np.isfinite(y1a)
        assert np.array_equal(fin_y1, np.isfinite(y1b))
        assert float(np.max(np.abs(y1a[fin_y1] + y1b[fin_y1]))) < 1e-10

    # 4) Universal model predictions exact dual symmetry (even reg, even clf, odd reg)
    for tgt_name, is_odd in (("Y_I2_log_rv", False), ("Y_I4_exhaust", False), ("Y_I1_ret", True)):
        aud_a = run_universal_cross_scale_audit(stencils_a, targets_a, tgt_name, mode="loso", min_train_rows=40)
        aud_b = run_universal_cross_scale_audit(stencils_b, targets_b, tgt_name, mode="loso", min_train_rows=40)
        for k in DEFAULT_FOCAL_INDICES:
            pa = aud_a["per_scale"][k]["oos_preds"]
            pb = aud_b["per_scale"][k]["oos_preds"]
            fin_p = np.isfinite(pa)
            assert np.array_equal(fin_p, np.isfinite(pb))
            if np.any(fin_p):
                err = float(np.max(np.abs(pa[fin_p] + pb[fin_p]))) if is_odd else float(np.max(np.abs(pa[fin_p] - pb[fin_p])))
                assert err < 1e-10, f"Universal pred dual-symmetry failed on {tgt_name} k={k}: {err}"

    # 5) Direct standalone check on fit/predict primitives
    rng = np.random.default_rng(11)
    x_e = rng.normal(size=(120, 5))
    y_e = 0.5 + x_e @ np.array([0.4, -0.3, 0.2, 0.0, 0.1])
    y_bin = (y_e > np.median(y_e)).astype(float)
    x_o = rng.normal(size=(120, 5))
    y_o = x_o @ np.array([0.5, -0.2, 0.3, 0.1, -0.4])

    m_er_a, m_er_b = fit_even_ridge(x_e, y_e), fit_even_ridge(x_e, y_e)
    assert float(np.max(np.abs(predict_even_ridge(m_er_a, x_e) - predict_even_ridge(m_er_b, x_e)))) < 1e-12
    m_el_a, m_el_b = fit_even_logreg(x_e, y_bin), fit_even_logreg(x_e, y_bin)
    assert float(np.max(np.abs(predict_even_logreg(m_el_a, x_e) - predict_even_logreg(m_el_b, x_e)))) < 1e-12
    m_or_a, m_or_b = fit_odd_ridge(x_o, y_o), fit_odd_ridge(-x_o, -y_o)
    assert float(np.max(np.abs(predict_odd_ridge(m_or_a, x_o) + predict_odd_ridge(m_or_b, -x_o)))) < 1e-12


def test_zero_absolute_period_names_and_family_coverage(synth_bundle) -> None:
    """Verify zero absolute timeframe/period tokens in feature names & valid family coverage."""
    _, ladder_state, stencils, _ = synth_bundle

    assert DEFAULT_SCALE_LADDER == (5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597)
    assert DEFAULT_FOCAL_INDICES == (2, 3, 4, 5, 6, 7, 8)
    assert RELATIVE_OFFSETS == (-2, -1, 0, 1, 2, 3, 4)

    forbidden_tokens = ("1d", "4h", "1h", "1m", "55", "233", "987", "1597", "377", "610", "144", "89", "34", "21", "13")
    ref_even_names = stencils[DEFAULT_FOCAL_INDICES[0]]["even_names"]
    ref_odd_names = stencils[DEFAULT_FOCAL_INDICES[0]]["odd_names"]

    for k in DEFAULT_FOCAL_INDICES:
        st = stencils[k]
        # Identical schema across all focal scales (scale translation invariance of feature space)
        assert st["even_names"] == ref_even_names
        assert st["odd_names"] == ref_odd_names

        for nm in st["even_names"] + st["odd_names"]:
            low_nm = nm.lower()
            for tok in forbidden_tokens:
                assert tok not in low_nm, f"Forbidden absolute token '{tok}' found in feature name '{nm}'"
            assert not re.search(r"(^|_)(5|8|13|21|34|55|89|144|233|377|610|987|1597)(_|$)", low_nm), (
                f"Absolute period number found in feature name '{nm}'"
            )

        # Exact partition of even_names across the 5 families
        fams = st["families"]
        assert tuple(fams.keys()) == FEATURE_FAMILIES
        flattened = [nm for fam in FEATURE_FAMILIES for nm in fams[fam]]
        assert len(flattened) == len(set(flattened)), "Duplicate feature name across families"
        assert set(flattened) == set(st["even_names"]), "Every even_name must belong to families"
        for fam in FEATURE_FAMILIES:
            assert len(fams[fam]) > 0, f"Family {fam} is empty"

        # Verify required 3+ scale relational primitives exist
        for req_feat in (
            "triad_coh_sub_self_par",
            "triad_coh_self_par_macro",
            "triad_curv_diff",
            "sub_self_pos_shear",
            "sub_self_slope_shear",
            "abs_pos_self_x_par2",
            "abs_pos_par2_x_par4",
            "band_cliff_density",
            "band_cliff_max",
            "band_opp_wall_sym",
            "band_macro_box_chop",
            "band_ix_urgency",
            "self_leg_log_age",
            "self_abs_leg_exc",
        ):
            assert req_feat in st["even_names"], f"Missing required relative feature '{req_feat}'"

    # Verify TARGET_SPECIALIZED_FAMILIES are valid non-empty subsets for I2..I5
    assert set(TARGET_SPECIALIZED_FAMILIES.keys()) == {"I2", "I3", "I4", "I5"}
    for grp, fam_subset in TARGET_SPECIALIZED_FAMILIES.items():
        assert len(fam_subset) > 0
        assert set(fam_subset).issubset(set(FEATURE_FAMILIES)), f"Invalid family subset for {grp}: {fam_subset}"

    # Boundary validation on k_idx
    with pytest.raises(ValueError):
        build_scale_relative_stencil(ladder_state, 1)
    with pytest.raises(ValueError):
        build_scale_relative_stencil(ladder_state, 9)


def test_loso_extrapolation_and_five_state_spectrum_e2e(synth_bundle, synth_inv_bundle) -> None:
    """E2E test for LOSO, short->long extrapolation, per-scale baseline, and 5-state spectrum."""
    _, ladder_a, stencils_a, targets_a = synth_bundle
    _, ladder_b, stencils_b, targets_b = synth_inv_bundle

    # 1) LOSO across all focal scales on continuous (I2) and binary (I4) targets
    loso_i2 = run_universal_cross_scale_audit(
        stencils_a, targets_a, "Y_I2_log_rv", mode="loso", min_train_rows=40
    )
    loso_i4 = run_universal_cross_scale_audit(
        stencils_a, targets_a, "Y_I4_exhaust", mode="loso", min_train_rows=40
    )
    assert loso_i2["summary"]["n_scales_evaluated"] == len(DEFAULT_FOCAL_INDICES)
    assert np.isfinite(loso_i2["summary"]["mean_ic"])
    assert np.isfinite(loso_i2["summary"]["mean_r2"])
    assert loso_i4["summary"]["n_scales_evaluated"] >= 5
    assert np.isfinite(loso_i4["summary"]["mean_auroc"])
    for k in DEFAULT_FOCAL_INDICES:
        assert k not in loso_i2["per_scale"][k]["train_ks"]
        assert loso_i2["per_scale"][k]["n_oos"] > 0

    # 2) Short -> Long Extrapolation (train on k=2..5, predict on disjoint k=6..8)
    extrap_i2 = run_universal_cross_scale_audit(
        stencils_a,
        targets_a,
        "Y_I2_log_rv",
        mode="extrapolate",
        train_ks=(2, 3, 4, 5),
        test_ks=(6, 7, 8),
        min_train_rows=40,
    )
    assert set(extrap_i2["per_scale"].keys()) == {6, 7, 8}
    for k in (6, 7, 8):
        assert extrap_i2["per_scale"][k]["train_ks"] == [2, 3, 4, 5]
        assert extrap_i2["per_scale"][k]["n_oos"] > 0
        assert np.isfinite(extrap_i2["per_scale"][k]["ic"])

    # Overlapping train_ks/test_ks in extrapolate mode must fail fast
    with pytest.raises(ValueError):
        run_universal_cross_scale_audit(
            stencils_a, targets_a, "Y_I2_log_rv", mode="extrapolate", train_ks=(2, 3, 4), test_ks=(4, 5)
        )

    # 3) Per-scale baseline comparison
    per_i2 = run_universal_cross_scale_audit(
        stencils_a, targets_a, "Y_I2_log_rv", mode="per_scale", test_ks=(2, 3, 4, 5, 6), min_train_rows=40
    )
    for k in (2, 3, 4, 5, 6):
        assert per_i2["per_scale"][k]["train_ks"] == [k]
        assert per_i2["per_scale"][k]["n_oos"] > 0
        assert np.isfinite(per_i2["per_scale"][k]["ic"])

    # 4) 5-State Situational Spectrum + Non-Fractal Friction Viability + Exact Dual Symmetry
    loso_i2_b = run_universal_cross_scale_audit(
        stencils_b, targets_b, "Y_I2_log_rv", mode="loso", min_train_rows=40
    )
    loso_i4_b = run_universal_cross_scale_audit(
        stencils_b, targets_b, "Y_I4_exhaust", mode="loso", min_train_rows=40
    )

    exec_rates: dict[int, float] = {}
    for k in DEFAULT_FOCAL_INDICES:
        S_k = DEFAULT_SCALE_LADDER[k]
        sig_a = ladder_a["scales"][S_k]["sigma"]
        sig_b = ladder_b["scales"][S_k]["sigma"]

        preds_a = {
            "Y_I2_log_rv": loso_i2["per_scale"][k]["oos_preds"],
            "Y_I4_exhaust": loso_i4["per_scale"][k]["oos_preds"],
        }
        preds_b = {
            "Y_I2_log_rv": loso_i2_b["per_scale"][k]["oos_preds"],
            "Y_I4_exhaust": loso_i4_b["per_scale"][k]["oos_preds"],
        }

        sit_a = classify_scale_k_situation(stencils_a[k], preds_a, sig_a, friction_cost=0.0040)
        sit_b = classify_scale_k_situation(stencils_b[k], preds_b, sig_b, friction_cost=0.0040)

        for st_name in FIVE_STATE_NAMES:
            va, vb = sit_a[st_name], sit_b[st_name]
            fin = np.isfinite(va)
            assert np.array_equal(fin, np.isfinite(vb))
            assert int(np.sum(fin)) > 0
            assert float(np.min(va[fin])) > 0.0 and float(np.max(va[fin])) < 1.0
            assert float(np.max(np.abs(va[fin] - vb[fin]))) < 1e-10, (
                f"5-state dual symmetry failed on {st_name}, k={k}"
            )

        assert np.array_equal(sit_a["dominant_state"], sit_b["dominant_state"])
        assert np.array_equal(sit_a["is_executable"], sit_b["is_executable"])
        fin_fm = np.isfinite(sit_a["friction_margin"])
        assert float(np.max(np.abs(sit_a["friction_margin"][fin_fm] - sit_b["friction_margin"][fin_fm]))) < 1e-10

        exec_rates[k] = float(np.mean(sit_a["is_executable"][fin_fm]))

    # Non-fractal friction separation: small scale k=2 mostly sub-friction vs large scale k=8 executable
    assert exec_rates[DEFAULT_FOCAL_INDICES[0]] < 0.25, f"Small scale unexpectedly executable: {exec_rates}"
    assert exec_rates[DEFAULT_FOCAL_INDICES[-1]] > 0.90, f"Large scale unexpectedly non-executable: {exec_rates}"
    assert exec_rates[DEFAULT_FOCAL_INDICES[-1]] > exec_rates[DEFAULT_FOCAL_INDICES[0]]

    # Also verify standalone ZigZag handles all-NaN / short edge cases cleanly
    zz_empty = compute_scale_covariant_zigzag(
        np.array([1.0, 2.0, 3.0]), np.array([0.5, 1.5, 2.5]), np.array([0.8, 1.8, 2.8]), np.full(3, np.nan)
    )
    assert zz_empty["pivots"] == []


def test_caveat_remedies_covariant_sigma_reg_scaling_and_situation_inputs(synth_bundle) -> None:
    """Verify Phase 1 caveat fixes: covariant sigma_s, proportional windows, reg scaling & centering."""
    df, ladder_cov, stencils_cov, targets_cov = synth_bundle
    assert ladder_cov["sigma_mode"] == "covariant"

    # 1) Scale-proportional win_sq & sm_st across all focal scales S in {13..233}
    for k in DEFAULT_FOCAL_INDICES:
        S_k = DEFAULT_SCALE_LADDER[k]
        sc = ladder_cov["scales"][S_k]
        assert sc["win_sq"] == int(round(2.5 * S_k))
        assert sc["sm_st"] == max(1, int(round(0.10 * S_k)))
        assert "atr_s" in sc

    # Compare fixed_atr causality & dual-symmetry too
    ladder_fix = compute_scale_ladder_state(df, sigma_mode="fixed_atr")
    df_inv = invert_ohlc_log_dual(df)
    ladder_fix_inv = compute_scale_ladder_state(df_inv, sigma_mode="fixed_atr")
    for k in DEFAULT_FOCAL_INDICES:
        st_f = build_scale_relative_stencil(ladder_fix, k)
        st_fi = build_scale_relative_stencil(ladder_fix_inv, k)
        fin_e = np.isfinite(st_f["even_mat"])
        assert float(np.max(np.abs(st_f["even_mat"][fin_e] - st_fi["even_mat"][fin_e]))) < 1e-10

    # 2) scale_reg_by_pool=True vs False: identical on single-scale per_scale, different on multi-scale loso
    per_t = run_universal_cross_scale_audit(
        stencils_cov, targets_cov, "Y_I2_log_rv", mode="per_scale", test_ks=(4,), min_train_rows=40, scale_reg_by_pool=True
    )
    per_f = run_universal_cross_scale_audit(
        stencils_cov, targets_cov, "Y_I2_log_rv", mode="per_scale", test_ks=(4,), min_train_rows=40, scale_reg_by_pool=False
    )
    pt, pf = per_t["per_scale"][4]["oos_preds"], per_f["per_scale"][4]["oos_preds"]
    fin_p = np.isfinite(pt)
    assert np.array_equal(fin_p, np.isfinite(pf))
    assert float(np.max(np.abs(pt[fin_p] - pf[fin_p]))) == 0.0

    loso_scaled = run_universal_cross_scale_audit(
        stencils_cov, targets_cov, "Y_I2_log_rv", mode="loso", test_ks=(5,), min_train_rows=40, scale_reg_by_pool=True
    )
    assert loso_scaled["scale_reg_by_pool"] is True
    assert loso_scaled["per_scale"][5]["n_oos"] > 0

    # 3) classify_scale_k_situation: i2_center matches neutral missing I2; exhaust-only is not halved by 0.5
    st5 = stencils_cov[5]
    sig5 = ladder_cov["scales"][DEFAULT_SCALE_LADDER[5]]["sigma"]
    n = len(sig5)
    sit_missing_i2 = classify_scale_k_situation(st5, None, sig5, i2_center=0.50)
    sit_center_i2 = classify_scale_k_situation(st5, {"Y_I2_log_rv": np.full(n, 0.50)}, sig5, i2_center=0.50)
    fin_s4 = np.isfinite(sit_missing_i2["S4_Turbulence"])
    assert float(np.max(np.abs(sit_missing_i2["S4_Turbulence"][fin_s4] - sit_center_i2["S4_Turbulence"][fin_s4]))) == 0.0

    exh_arr = np.linspace(0.10, 0.90, n)
    sit_exh_only = classify_scale_k_situation(st5, {"Y_I4_exhaust": exh_arr}, sig5)
    sit_exh_half = classify_scale_k_situation(
        st5, {"Y_I4_rev_near": np.full(n, 0.50), "Y_I4_exhaust": exh_arr}, sig5
    )
    fin_s3 = np.isfinite(sit_exh_only["S3_Exhaust"])
    assert float(np.std(sit_exh_only["S3_Exhaust"][fin_s3])) > float(np.std(sit_exh_half["S3_Exhaust"][fin_s3]))


def test_pooled_mode_causality_and_dual_symmetry(synth_bundle) -> None:
    """Verify mode='pooled' trains once per fold on all train_ks with 0.0 shock diff and exact dual symmetry."""
    df, ladder, stencils, targets = synth_bundle

    # Run pooled mode on subset test_ks=(4, 5, 6) trained on all DEFAULT_FOCAL_INDICES
    aud_clf = run_universal_cross_scale_audit(
        stencils,
        targets,
        "Y_I5_macro_trend",
        mode="pooled",
        train_ks=DEFAULT_FOCAL_INDICES,
        test_ks=(4, 5, 6),
        min_train_rows=40,
    )
    assert aud_clf["mode"] == "pooled"
    assert sorted(aud_clf["per_scale"].keys()) == [4, 5, 6]
    expected_tr = sorted(int(k) for k in DEFAULT_FOCAL_INDICES)
    for k in (4, 5, 6):
        assert aud_clf["per_scale"][k]["train_ks"] == expected_tr
        assert aud_clf["per_scale"][k]["n_oos"] > 0

    # Causality shock at bar t_shock = 2000
    t_shock = 2000
    df_shk = df.copy()
    df_shk.iloc[t_shock:, df_shk.columns.get_indexer(["open", "high", "low", "close"])] *= 1.45
    lad_shk = compute_scale_ladder_state(df_shk, sigma_mode="covariant")
    st_shk = {k: build_scale_relative_stencil(lad_shk, k) for k in DEFAULT_FOCAL_INDICES}
    tg_shk = {k: build_scale_covariant_targets(df_shk, lad_shk, k) for k in DEFAULT_FOCAL_INDICES}
    aud_shk = run_universal_cross_scale_audit(
        st_shk,
        tg_shk,
        "Y_I5_macro_trend",
        mode="pooled",
        train_ks=DEFAULT_FOCAL_INDICES,
        test_ks=(4, 5, 6),
        min_train_rows=40,
    )
    for k in (4, 5, 6):
        pa = aud_clf["per_scale"][k]["oos_preds"][:t_shock]
        ps = aud_shk["per_scale"][k]["oos_preds"][:t_shock]
        assert np.array_equal(np.isfinite(pa), np.isfinite(ps))
        fin = np.isfinite(pa)
        if np.any(fin):
            assert float(np.max(np.abs(pa[fin] - ps[fin]))) == 0.0

    # Dual log-inversion symmetry (< 1e-10)
    df_inv = invert_ohlc_log_dual(df)
    lad_inv = compute_scale_ladder_state(df_inv, sigma_mode="covariant")
    st_inv = {k: build_scale_relative_stencil(lad_inv, k) for k in DEFAULT_FOCAL_INDICES}
    tg_inv = {k: build_scale_covariant_targets(df_inv, lad_inv, k) for k in DEFAULT_FOCAL_INDICES}
    aud_inv = run_universal_cross_scale_audit(
        st_inv,
        tg_inv,
        "Y_I5_macro_trend",
        mode="pooled",
        train_ks=DEFAULT_FOCAL_INDICES,
        test_ks=(4, 5, 6),
        min_train_rows=40,
    )
    for k in (4, 5, 6):
        pa = aud_clf["per_scale"][k]["oos_preds"]
        pb = aud_inv["per_scale"][k]["oos_preds"]
        assert np.array_equal(np.isfinite(pa), np.isfinite(pb))
        fin = np.isfinite(pa)
        assert float(np.max(np.abs(pa[fin] - pb[fin]))) < 1e-10


def test_i4v2_swing_rev_and_whipsaw_causality_and_dual_symmetry(synth_bundle) -> None:
    """Verify Y_I4_swing_rev and Y_I4_whipsaw pass causality shock (0.0) and dual log-inversion symmetry."""
    df, ladder, stencils, targets = synth_bundle

    t_shock = 2000
    df_shk = df.copy()
    df_shk.iloc[t_shock:, df_shk.columns.get_indexer(["open", "high", "low", "close"])] *= 1.45
    lad_shk = compute_scale_ladder_state(df_shk, sigma_mode="covariant")
    st_shk = {k: build_scale_relative_stencil(lad_shk, k) for k in DEFAULT_FOCAL_INDICES}
    tg_shk = {k: build_scale_covariant_targets(df_shk, lad_shk, k) for k in DEFAULT_FOCAL_INDICES}

    df_inv = invert_ohlc_log_dual(df)
    lad_inv = compute_scale_ladder_state(df_inv, sigma_mode="covariant")
    st_inv = {k: build_scale_relative_stencil(lad_inv, k) for k in DEFAULT_FOCAL_INDICES}
    tg_inv = {k: build_scale_covariant_targets(df_inv, lad_inv, k) for k in DEFAULT_FOCAL_INDICES}

    for tgt in ("Y_I4_swing_rev", "Y_I4_whipsaw"):
        # Binary label symmetry across scales with completed ZigZag pivots in synthetic sample (n=2600)
        check_ks = (2, 3, 4, 5, 6) if tgt == "Y_I4_swing_rev" else DEFAULT_FOCAL_INDICES
        for k in check_ks:
            ya, yb = targets[k][tgt], tg_inv[k][tgt]
            assert np.array_equal(np.isfinite(ya), np.isfinite(yb))
            fin = np.isfinite(ya)
            assert int(np.sum(fin)) > 0
            assert int(np.sum(ya[fin] != yb[fin])) == 0, f"Dual label mismatch on {tgt} k={k}"

        aud_base = run_universal_cross_scale_audit(
            stencils, targets, tgt, mode="loso", test_ks=(4, 5), min_train_rows=40
        )
        aud_shk = run_universal_cross_scale_audit(
            st_shk, tg_shk, tgt, mode="loso", test_ks=(4, 5), min_train_rows=40
        )
        aud_inv = run_universal_cross_scale_audit(
            st_inv, tg_inv, tgt, mode="loso", test_ks=(4, 5), min_train_rows=40
        )
        for k in (4, 5):
            pa = aud_base["per_scale"][k]["oos_preds"]
            ps = aud_shk["per_scale"][k]["oos_preds"]
            pi = aud_inv["per_scale"][k]["oos_preds"]
            fin_s = np.isfinite(pa[:t_shock])
            assert np.array_equal(fin_s, np.isfinite(ps[:t_shock]))
            if np.any(fin_s):
                assert float(np.max(np.abs(pa[:t_shock][fin_s] - ps[:t_shock][fin_s]))) == 0.0
            fin_i = np.isfinite(pa)
            assert np.array_equal(fin_i, np.isfinite(pi))
            if np.any(fin_i):
                assert float(np.max(np.abs(pa[fin_i] - pi[fin_i]))) < 1e-10


def test_f6_cascade_pyramid_and_backward_compatibility(synth_bundle) -> None:
    """Verify include_f6=False preserves 53+20, and include_f6=True adds 44 strict EVEN scale-free features."""
    df, ladder, stencils_base, _ = synth_bundle
    assert len(EXTENDED_CASCADE_LADDER) == 15
    assert EXTENDED_FOCAL_INDICES == (2, 3, 4, 5, 6, 7, 8, 9, 10)
    for k in DEFAULT_FOCAL_INDICES:
        assert stencils_base[k]["even_mat"].shape[1] == 53
        assert stencils_base[k]["odd_mat"].shape[1] == 20
        assert "F6_Cascade_Pyramid" not in stencils_base[k]["families"]

    t_shock = 2100
    df_shk = df.copy()
    df_shk.iloc[t_shock:, df_shk.columns.get_indexer(["open", "high", "low", "close"])] *= 1.45
    lad_shk = compute_scale_ladder_state(df_shk)
    df_inv = invert_ohlc_log_dual(df)
    lad_inv = compute_scale_ladder_state(df_inv)

    st_f6 = {k: build_scale_relative_stencil(ladder, k, include_f6=True) for k in DEFAULT_FOCAL_INDICES}
    st_f6_shk = {k: build_scale_relative_stencil(lad_shk, k, include_f6=True) for k in DEFAULT_FOCAL_INDICES}
    st_f6_inv = {k: build_scale_relative_stencil(lad_inv, k, include_f6=True) for k in DEFAULT_FOCAL_INDICES}

    abs_pat = re.compile(r"(?:^|_)(?:1m|1h|4h|1d|5|8|13|21|34|55|89|144|233|377|610|987|1597)(?:_|$)")
    for k in DEFAULT_FOCAL_INDICES:
        f6_names = st_f6[k]["families"]["F6_Cascade_Pyramid"]
        assert len(f6_names) == 44
        assert st_f6[k]["even_mat"].shape[1] == 97
        for nm in f6_names:
            assert not abs_pat.search(nm), f"Forbidden absolute scale token in F6 feature name: {nm}"
        eb, es, ei = st_f6[k]["even_mat"], st_f6_shk[k]["even_mat"], st_f6_inv[k]["even_mat"]
        assert np.array_equal(np.isfinite(eb[:t_shock]), np.isfinite(es[:t_shock]))
        fin_s = np.isfinite(eb[:t_shock])
        assert float(np.max(np.abs(eb[:t_shock][fin_s] - es[:t_shock][fin_s]))) == 0.0
        assert np.array_equal(np.isfinite(eb), np.isfinite(ei))
        fin_i = np.isfinite(eb)
        assert float(np.max(np.abs(eb[fin_i] - ei[fin_i]))) < 1e-10

    # Pyramid convolution test (odd 7 focal scales -> L0[7]->L1[5]->L2[3]->L3[1])
    ch_map = {
        "slope_mid": {k: ladder["scales"][DEFAULT_SCALE_LADDER[k]]["slope_mid"] for k in DEFAULT_FOCAL_INDICES},
        "width_norm": {k: ladder["scales"][DEFAULT_SCALE_LADDER[k]]["width_norm"] for k in DEFAULT_FOCAL_INDICES},
    }
    ch_map_inv = {
        "slope_mid": {k: lad_inv["scales"][DEFAULT_SCALE_LADDER[k]]["slope_mid"] for k in DEFAULT_FOCAL_INDICES},
        "width_norm": {k: lad_inv["scales"][DEFAULT_SCALE_LADDER[k]]["width_norm"] for k in DEFAULT_FOCAL_INDICES},
    }
    pyr = compute_scale_ladder_pyramid(ladder, ch_map, focal_ks=DEFAULT_FOCAL_INDICES)
    pyr_inv = compute_scale_ladder_pyramid(lad_inv, ch_map_inv, focal_ks=DEFAULT_FOCAL_INDICES)
    assert [ly.shape[1] for ly in pyr["slope_mid"]["layers"]] == [7, 5, 3, 1]
    for key in ("root", "macro", "meso", "fast", "continuum", "shear", "lap_01", "lap_12", "lap_23"):
        a, b = pyr["slope_mid"][key], pyr_inv["slope_mid"][key]
        assert np.array_equal(np.isfinite(a), np.isfinite(b))
        fin = np.isfinite(a)
        assert float(np.max(np.abs(a[fin] + b[fin]))) < 1e-10
        ae, be = pyr["width_norm"][key], pyr_inv["width_norm"][key]
        fin_e = np.isfinite(ae)
        assert float(np.max(np.abs(ae[fin_e] - be[fin_e]))) < 1e-10


def test_afs_and_causal_price_divergence_invariants() -> None:
    """Verify scale-relative AFS (odd) and causal Price-vs-AFS divergence state machine invariants."""
    df = _make_synthetic_ohlcv(n_bars=2600, seed=228)
    t_shock = 2050
    df_shk = df.copy()
    df_shk.iloc[t_shock:, df_shk.columns.get_indexer(["open", "high", "low", "close"])] *= 1.45
    p0 = float(df["close"].iloc[0])
    df_inv = invert_ohlc_log_dual(df, p0=p0)

    lad = compute_scale_ladder_state(df)
    lad_shk = compute_scale_ladder_state(df_shk)
    lad_inv = compute_scale_ladder_state(df_inv)

    odd_keys = ("swing_state", "div_reg_realtime_signed", "div_reg_turn_signed", "div_hidden_signed", "afs_turn_sync_signed")
    even_keys = (
        "div_reg_intensity",
        "div_reg_turn_intensity",
        "div_hidden_intensity",
        "afs_lead_bars_norm",
        "price_afs_slope_agree",
        "price_afs_curv_agree",
        "is_new_price_ext",
        "is_afs_confirm_ext",
    )

    for k in (2, 3, 4, 5, 6):
        S_k = DEFAULT_SCALE_LADDER[k]
        s, ss, si = lad["scales"][S_k], lad_shk["scales"][S_k], lad_inv["scales"][S_k]
        for ak in ("afs", "afs_slope", "afs_curv"):
            assert np.array_equal(np.isfinite(s[ak][:t_shock]), np.isfinite(ss[ak][:t_shock]))
            fin_s = np.isfinite(s[ak][:t_shock])
            assert float(np.max(np.abs(s[ak][:t_shock][fin_s] - ss[ak][:t_shock][fin_s]))) == 0.0
            fin_i = np.isfinite(s[ak])
            assert float(np.max(np.abs(s[ak][fin_i] + si[ak][fin_i]))) < 1e-10

        dv = compute_causal_afs_price_divergence(
            lad["lh"], lad["ll"], lad["lc"], s["afs"], s["afs_slope"], s["afs_curv"],
            s["pos"], s["slope_mid"], s["curv_mid"], s["sigma"], S_k,
        )
        dv_shk = compute_causal_afs_price_divergence(
            lad_shk["lh"], lad_shk["ll"], lad_shk["lc"], ss["afs"], ss["afs_slope"], ss["afs_curv"],
            ss["pos"], ss["slope_mid"], ss["curv_mid"], ss["sigma"], S_k,
        )
        dv_inv = compute_causal_afs_price_divergence(
            lad_inv["lh"], lad_inv["ll"], lad_inv["lc"], si["afs"], si["afs_slope"], si["afs_curv"],
            si["pos"], si["slope_mid"], si["curv_mid"], si["sigma"], S_k,
        )
        for nm in odd_keys + even_keys:
            a, b = dv[nm][:t_shock], dv_shk[nm][:t_shock]
            assert np.array_equal(np.isfinite(a), np.isfinite(b)), f"Shock NaN mismatch {nm} k={k}"
            fin_s = np.isfinite(a)
            if np.any(fin_s):
                assert float(np.max(np.abs(a[fin_s] - b[fin_s]))) == 0.0, f"Causality fail {nm} k={k}"
        for nm in odd_keys:
            a, b = dv[nm], dv_inv[nm]
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            fin = np.isfinite(a)
            if np.any(fin):
                assert float(np.max(np.abs(a[fin] + b[fin]))) < 1e-10, f"Odd dual fail {nm} k={k}"
        for nm in even_keys:
            a, b = dv[nm], dv_inv[nm]
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            fin = np.isfinite(a)
            if np.any(fin):
                assert float(np.max(np.abs(a[fin] - b[fin]))) < 1e-10, f"Even dual fail {nm} k={k}"
        # Confirm swing_state actually oscillates and detects both reg div & confirm ext
        if k in (2, 3, 4):
            assert int(np.sum(dv["swing_state"] == 1.0)) > 100
            assert int(np.sum(dv["swing_state"] == -1.0)) > 100


def test_classify_scale_k_situation_causal_calibration_invariants(synth_bundle) -> None:
    """Verify calibrate_causal=True preserves 0.0 shock causality, <1e-10 dual symmetry, and de-collapses S2 dominance."""
    df, ladder, stencils, _ = synth_bundle
    t_shock = 2000
    df_shk = df.copy()
    df_shk.iloc[t_shock:, df_shk.columns.get_indexer(["open", "high", "low", "close"])] *= 1.45
    lad_shk = compute_scale_ladder_state(df_shk, sigma_mode="covariant")
    st_shk = {k: build_scale_relative_stencil(lad_shk, k) for k in DEFAULT_FOCAL_INDICES}

    df_inv = invert_ohlc_log_dual(df)
    lad_inv = compute_scale_ladder_state(df_inv, sigma_mode="covariant")
    st_inv = {k: build_scale_relative_stencil(lad_inv, k) for k in DEFAULT_FOCAL_INDICES}

    for k in (4, 5, 6):
        S_k = DEFAULT_SCALE_LADDER[k]
        sig = ladder["scales"][S_k]["sigma"]
        sig_s = lad_shk["scales"][S_k]["sigma"]
        sig_i = lad_inv["scales"][S_k]["sigma"]

        raw_def = classify_scale_k_situation(stencils[k], None, sig)
        raw_exp = classify_scale_k_situation(stencils[k], None, sig, calibrate_causal=False)
        for nm in ("S1_Trend", "S2_MacroBox", "S3_Exhaust", "S4_Turbulence", "S5_CounterTide"):
            fin = np.isfinite(raw_def[nm])
            assert np.array_equal(fin, np.isfinite(raw_exp[nm]))
            assert float(np.max(np.abs(raw_def[nm][fin] - raw_exp[nm][fin]))) == 0.0

        cal = classify_scale_k_situation(stencils[k], None, sig, calibrate_causal=True, min_calib_samples=120)
        cal_s = classify_scale_k_situation(st_shk[k], None, sig_s, calibrate_causal=True, min_calib_samples=120)
        cal_i = classify_scale_k_situation(st_inv[k], None, sig_i, calibrate_causal=True, min_calib_samples=120)

        for nm in ("S1_Trend", "S2_MacroBox", "S3_Exhaust", "S4_Turbulence", "S5_CounterTide"):
            a, b = cal[nm][:t_shock], cal_s[nm][:t_shock]
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            fin_s = np.isfinite(a)
            assert float(np.max(np.abs(a[fin_s] - b[fin_s]))) == 0.0
            c, d = cal[nm], cal_i[nm]
            assert np.array_equal(np.isfinite(c), np.isfinite(d))
            fin_i = np.isfinite(c)
            assert float(np.max(np.abs(c[fin_i] - d[fin_i]))) < 1e-10

        fin_p = np.isfinite(cal["state_probs"][:, 0])
        assert float(np.max(np.abs(cal["state_probs"][fin_p] - cal_i["state_probs"][fin_p]))) < 1e-10

        dom_raw = raw_def["dominant_state"]
        dom_cal = cal["dominant_state"]
        valid_cal = dom_cal >= 0
        assert int(np.sum(valid_cal)) > 200
        # Causal calibration yields multiple active states and mitigates S2 dominance
        active_states = set(int(x) for x in np.unique(dom_cal[valid_cal]))
        assert len(active_states) >= 4
        s2_share_raw = float(np.mean(dom_raw[dom_raw >= 0] == 1))
        s2_share_cal = float(np.mean(dom_cal[valid_cal] == 1))
        assert s2_share_cal < s2_share_raw


def test_compute_situation_pyramid_invariants(synth_bundle) -> None:
    """Verify Situation Pyramid causal shock (0.0), dual EVEN (<1e-10), and discrete dominant symmetry."""
    df, ladder, stencils, _ = synth_bundle
    t_shock = 2000
    df_shk = df.copy()
    df_shk.iloc[t_shock:, df_shk.columns.get_indexer(["open", "high", "low", "close"])] *= 1.45
    lad_shk = compute_scale_ladder_state(df_shk, sigma_mode="covariant")
    st_shk = {k: build_scale_relative_stencil(lad_shk, k) for k in DEFAULT_FOCAL_INDICES}

    df_inv = invert_ohlc_log_dual(df)
    lad_inv = compute_scale_ladder_state(df_inv, sigma_mode="covariant")
    st_inv = {k: build_scale_relative_stencil(lad_inv, k) for k in DEFAULT_FOCAL_INDICES}

    sit = {
        k: classify_scale_k_situation(stencils[k], None, ladder["scales"][DEFAULT_SCALE_LADDER[k]]["sigma"], calibrate_causal=True, min_calib_samples=120)
        for k in DEFAULT_FOCAL_INDICES
    }
    sit_s = {
        k: classify_scale_k_situation(st_shk[k], None, lad_shk["scales"][DEFAULT_SCALE_LADDER[k]]["sigma"], calibrate_causal=True, min_calib_samples=120)
        for k in DEFAULT_FOCAL_INDICES
    }
    sit_i = {
        k: classify_scale_k_situation(st_inv[k], None, lad_inv["scales"][DEFAULT_SCALE_LADDER[k]]["sigma"], calibrate_causal=True, min_calib_samples=120)
        for k in DEFAULT_FOCAL_INDICES
    }

    sp = compute_situation_pyramid(ladder, sit, focal_ks=DEFAULT_FOCAL_INDICES)
    sp_s = compute_situation_pyramid(lad_shk, sit_s, focal_ks=DEFAULT_FOCAL_INDICES)
    sp_i = compute_situation_pyramid(lad_inv, sit_i, focal_ks=DEFAULT_FOCAL_INDICES)

    # Check layer shape (7 focal scales -> L0[7]->L1[5]->L2[3]->L3[1])
    assert [ly.shape[1] for ly in sp["channels"]["S1_Trend"]["layers"]] == [7, 5, 3, 1]

    for sn in FIVE_STATE_NAMES:
        for key in ("root", "macro", "meso", "fast", "shear", "lap_01", "lap_12", "lap_23"):
            a, b, c = sp["channels"][sn][key], sp_s["channels"][sn][key], sp_i["channels"][sn][key]
            fin_s = np.isfinite(a[:t_shock])
            assert np.array_equal(fin_s, np.isfinite(b[:t_shock]))
            assert float(np.max(np.abs(a[:t_shock][fin_s] - b[:t_shock][fin_s]))) == 0.0
            fin_i = np.isfinite(a)
            assert np.array_equal(fin_i, np.isfinite(c))
            assert float(np.max(np.abs(a[fin_i] - c[fin_i]))) < 1e-10

    for mk in ("cross_scale_coherence", "cross_scale_entropy", "shear_l2_norm", "fast_macro_match"):
        a, b, c = sp[mk], sp_s[mk], sp_i[mk]
        fin_s = np.isfinite(a[:t_shock])
        assert np.array_equal(fin_s, np.isfinite(b[:t_shock]))
        assert float(np.max(np.abs(a[:t_shock][fin_s] - b[:t_shock][fin_s]))) == 0.0
        fin_i = np.isfinite(a)
        assert np.array_equal(fin_i, np.isfinite(c))
        assert float(np.max(np.abs(a[fin_i] - c[fin_i]))) < 1e-10

    for dk in ("dominant_fast", "dominant_meso", "dominant_macro", "dominant_root"):
        assert np.array_equal(sp[dk][:t_shock], sp_s[dk][:t_shock])
        assert int(np.sum(sp[dk] != sp_i[dk])) == 0
        assert int(np.sum(sp[dk] >= 0)) > 200





