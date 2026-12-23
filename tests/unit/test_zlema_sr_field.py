"""Unit tests for independent Pure-ZLEMA S/R & k->k+1 handoff module (`src/zlema_sr_field.py`)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.mtf_bb_field import invert_ohlc_log_dual
from src.zlema_sr_field import (
    PAIR_STATES,
    PRICE_POSITIONS,
    ZLEMA_ULTRA_LADDER,
    analyze_zlema_handoffs,
    compute_causal_active_sr_scale,
    compute_conditional_transfer_entropy,
    compute_rw_price_deterministic_ladder,
    compute_rw_price_filter_zlema,
    compute_zlema_cascade_state,
    compute_zlema_log,
    compute_zlema_pair_ladder,
    compute_zlema_projected_reach_field,
    compute_zlema_sr_ladder,
    detect_zlema_sr_touches,
    fit_zlema_2branch_kernels_causal,
    reconcile_zlema_mint_latent_price,
    solve_zlema_2branch_tridiagonal,
    zlema_innovation_response,
)


def _make_synth_ohlc(n: int = 2400, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    # Mix of smooth waves + drift + random noise so touches and handoffs occur naturally
    wave = 0.0020 * np.sin(2.0 * np.pi * t / 180.0) + 0.0012 * np.cos(2.0 * np.pi * t / 47.0)
    rets = wave + rng.normal(0.0, 0.009, size=n)
    lc = np.log(30000.0) + np.cumsum(rets)
    c = np.exp(lc)
    o = np.exp(np.r_[lc[0], lc[:-1]])
    wick_hi = np.abs(rng.normal(0.0, 0.005, size=n))
    wick_lo = np.abs(rng.normal(0.0, 0.005, size=n))
    h = np.maximum(o, c) * np.exp(wick_hi)
    lo = np.minimum(o, c) * np.exp(-wick_lo)
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}, index=idx)


def _max_abs_diff_strict(a: np.ndarray, b: np.ndarray, sl: slice) -> float:
    x, y = a[sl], b[sl]
    fx, fy = np.isfinite(x), np.isfinite(y)
    assert not np.any(fx ^ fy), "NaN pattern mismatch"
    both = fx & fy
    return float(np.max(np.abs(x[both] - y[both]))) if np.any(both) else 0.0


def test_zlema_sr_field_strict_causality_and_dual_symmetry() -> None:
    df = _make_synth_ohlc(n=2400, seed=7)
    ladder_sub = (5, 8, 13, 21, 34, 55, 89, 144, 233, 377)
    focal_sub = (2, 3, 4, 5, 6, 7)

    lad_ref = compute_zlema_sr_ladder(df, ladder=ladder_sub)
    tch_ref = detect_zlema_sr_touches(df, lad_ref, focal_ks=focal_sub)
    act_ref = compute_causal_active_sr_scale(df, lad_ref, tch_ref, focal_ks=focal_sub)
    hnd_ref = analyze_zlema_handoffs(df, lad_ref, focal_ks=focal_sub)

    # Ensure synthetic data actually produces rich touch & handoff events
    total_touches = sum(len(v) for v in tch_ref.values())
    total_handoffs = sum(len(v) for v in hnd_ref.values())
    assert total_touches >= 100
    assert total_handoffs >= 30

    # 1) Causality shock at t_shock = 1800 (* 1.45)
    t_shock = 1800
    df_s = df.copy()
    df_s.iloc[t_shock:, :] *= 1.45
    lad_s = compute_zlema_sr_ladder(df_s, ladder=ladder_sub)
    tch_s = detect_zlema_sr_touches(df_s, lad_s, focal_ks=focal_sub)
    act_s = compute_causal_active_sr_scale(df_s, lad_s, tch_s, focal_ks=focal_sub)
    hnd_s = analyze_zlema_handoffs(df_s, lad_s, focal_ks=focal_sub)

    sl_pre = slice(0, t_shock)
    for S in ladder_sub:
        for key in ("z", "atr_s", "sigma", "z_rms", "dist", "vel", "acc", "self_overshoot", "gap_next", "gap_prev"):
            assert _max_abs_diff_strict(lad_ref["scales"][S][key], lad_s["scales"][S][key], sl_pre) == 0.0
    assert _max_abs_diff_strict(act_ref["respect_ema"], act_s["respect_ema"], sl_pre) == 0.0
    assert _max_abs_diff_strict(act_ref["sr_health"], act_s["sr_health"], sl_pre) == 0.0
    assert np.array_equal(act_ref["active_k_causal"][sl_pre], act_s["active_k_causal"][sl_pre])
    assert np.array_equal(act_ref["nearest_defended_k"][sl_pre], act_s["nearest_defended_k"][sl_pre])

    for k in focal_sub:
        ta = [e for e in tch_ref[k] if e["t"] < t_shock]
        tb = [e for e in tch_s[k] if e["t"] < t_shock]
        assert len(ta) == len(tb)
        for a, b in zip(ta, tb):
            assert a["t"] == b["t"] and a["side"] == b["side"] and a["subtype"] == b["subtype"]
            if a["confirm_idx"] < t_shock:
                assert a["outcome_hold"] == b["outcome_hold"]

        ha = [e for e in hnd_ref[k] if e["t_brk"] < t_shock]
        hb = [e for e in hnd_s[k] if e["t_brk"] < t_shock]
        assert len(ha) == len(hb)
        for a, b in zip(ha, hb):
            assert a["t_brk"] == b["t_brk"] and a["side"] == b["side"]
            if a["confirm_idx"] < t_shock:
                assert a["archetype"] == b["archetype"]

    # 2) Exact log-dual symmetry (shared p0)
    p0 = float(df["close"].iloc[0])
    df_d = invert_ohlc_log_dual(df, p0=p0)
    lad_d = compute_zlema_sr_ladder(df_d, ladder=ladder_sub)
    tch_d = detect_zlema_sr_touches(df_d, lad_d, focal_ks=focal_sub)
    act_d = compute_causal_active_sr_scale(df_d, lad_d, tch_d, focal_ks=focal_sub)
    hnd_d = analyze_zlema_handoffs(df_d, lad_d, focal_ks=focal_sub)

    sl_all = slice(None)
    for S in ladder_sub:
        for ek in ("atr_s", "sigma", "z_rms"):
            assert _max_abs_diff_strict(lad_ref["scales"][S][ek], lad_d["scales"][S][ek], sl_all) < 1e-10
        for ok in ("dist", "vel", "acc", "self_overshoot", "gap_next", "gap_prev"):
            assert _max_abs_diff_strict(lad_ref["scales"][S][ok], -lad_d["scales"][S][ok], sl_all) < 1e-10

    assert _max_abs_diff_strict(act_ref["respect_ema"], act_d["respect_ema"], sl_all) < 1e-10
    assert _max_abs_diff_strict(act_ref["sr_health"], act_d["sr_health"], sl_all) < 1e-10
    assert np.array_equal(act_ref["active_k_causal"], act_d["active_k_causal"])
    assert np.array_equal(act_ref["nearest_defended_k"], act_d["nearest_defended_k"])

    for k in focal_sub:
        assert len(tch_ref[k]) == len(tch_d[k]), f"Touch count mismatch k={k}"
        for a, b in zip(tch_ref[k], tch_d[k]):
            assert a["t"] == b["t"]
            assert a["side"] == -b["side"]
            assert a["subtype"] == b["subtype"]
            assert a["touch_num"] == b["touch_num"]
            assert a["outcome_hold"] == b["outcome_hold"]
            assert a["polarity_flip_hold"] == b["polarity_flip_hold"]
            assert abs(a["mfe_sr"] - b["mfe_sr"]) < 1e-10
            assert abs(a["mae_sr"] - b["mae_sr"]) < 1e-10

        assert len(hnd_ref[k]) == len(hnd_d[k]), f"Handoff count mismatch k={k}"
        for a, b in zip(hnd_ref[k], hnd_d[k]):
            assert a["t_brk"] == b["t_brk"]
            assert a["side"] == -b["side"]
            assert a["archetype"] == b["archetype"]
            assert a["tau_kp1"] == b["tau_kp1"]
            assert abs(a["gap_k_kp1"] - b["gap_k_kp1"]) < 1e-10
            assert abs(a["break_impulse"] - b["break_impulse"]) < 1e-10


def test_zlema_pair_kinematics_and_cascade_causality_and_dual_symmetry() -> None:
    """Verify strict causality (0.0) and exact log-dual symmetry (<1e-10, 0 mismatches)
    for adjacent-pair 6-state geometry and multi-scale cascade state APIs."""
    assert len(PAIR_STATES) == 6
    assert len(PRICE_POSITIONS) == 3
    assert ZLEMA_ULTRA_LADDER[-1] == 17711

    df = _make_synth_ohlc(n=2400, seed=42)
    ladder_sub = (5, 8, 13, 21, 34, 55, 89, 144, 233, 377)
    pair_ks = (2, 3, 4, 5, 6, 7, 8)
    coupled_ks = (2, 3, 4, 5, 6, 7)

    lad_ref = compute_zlema_sr_ladder(df, ladder=ladder_sub)
    pair_ref = compute_zlema_pair_ladder(lad_ref, pair_ks=pair_ks)
    casc_ref = {k: compute_zlema_cascade_state(pair_ref, k) for k in coupled_ks}

    # Ensure all 6 pair states actually populate on synthetic series
    all_states = np.concatenate([pair_ref[k]["state_id"] for k in pair_ks])
    for sid in range(6):
        assert int(np.sum(all_states == sid)) > 0, f"Missing pair state {PAIR_STATES[sid]}"

    # 1) Strict causality under future shock at t_shock = 1800
    t_shock = 1800
    df_s = df.copy()
    df_s.iloc[t_shock:, :] *= 1.45
    lad_s = compute_zlema_sr_ladder(df_s, ladder=ladder_sub)
    pair_s = compute_zlema_pair_ladder(lad_s, pair_ks=pair_ks)
    casc_s = {k: compute_zlema_cascade_state(pair_s, k) for k in coupled_ks}
    sl_pre = slice(0, t_shock)

    for k in pair_ks:
        for fk in ("gap_signed", "abs_gap", "d_abs_gap", "cross_cnt", "vel_flip_cnt"):
            assert _max_abs_diff_strict(pair_ref[k][fk], pair_s[k][fk], sl_pre) == 0.0
        for ik in ("order_sign", "state_id", "price_pos_id"):
            assert np.array_equal(pair_ref[k][ik][sl_pre], pair_s[k][ik][sl_pre])

    for k in coupled_ks:
        for ck in (
            "co_aligned",
            "coupled_id",
            "upward_breakdown_level",
            "upward_ignition_flag",
            "cascade_collapse_trap",
            "two_hop_breakdown_front",
        ):
            assert np.array_equal(casc_ref[k][ck][sl_pre], casc_s[k][ck][sl_pre])

    # 2) Exact log-dual symmetry
    p0 = float(df["close"].iloc[0])
    df_d = invert_ohlc_log_dual(df, p0=p0)
    lad_d = compute_zlema_sr_ladder(df_d, ladder=ladder_sub)
    pair_d = compute_zlema_pair_ladder(lad_d, pair_ks=pair_ks)
    casc_d = {k: compute_zlema_cascade_state(pair_d, k) for k in coupled_ks}
    sl_all = slice(None)

    for k in pair_ks:
        # Strictly ODD
        assert _max_abs_diff_strict(pair_ref[k]["gap_signed"], -pair_d[k]["gap_signed"], sl_all) < 1e-10
        assert np.array_equal(pair_ref[k]["order_sign"], -pair_d[k]["order_sign"])
        # Strictly EVEN
        for ek in ("abs_gap", "d_abs_gap", "cross_cnt", "vel_flip_cnt"):
            assert _max_abs_diff_strict(pair_ref[k][ek], pair_d[k][ek], sl_all) < 1e-10
        assert np.array_equal(pair_ref[k]["state_id"], pair_d[k]["state_id"])
        assert np.array_equal(pair_ref[k]["price_pos_id"], pair_d[k]["price_pos_id"])

    for k in coupled_ks:
        for ck in (
            "co_aligned",
            "coupled_id",
            "upward_breakdown_level",
            "upward_ignition_flag",
            "cascade_collapse_trap",
            "two_hop_breakdown_front",
        ):
            assert np.array_equal(casc_ref[k][ck], casc_d[k][ck])

    # 3) Conditional transfer entropy invariants (non-negative & exact dual invariant)
    h = 7
    te_ref = compute_conditional_transfer_entropy(
        pair_ref[3]["state_id"][:-h], pair_ref[4]["state_id"][:-h], pair_ref[4]["state_id"][h:]
    )
    te_dual = compute_conditional_transfer_entropy(
        pair_d[3]["state_id"][:-h], pair_d[4]["state_id"][:-h], pair_d[4]["state_id"][h:]
    )
    assert np.isfinite(te_ref) and te_ref > 0.0
    assert abs(te_ref - te_dual) < 1e-12


def test_zlema_projected_reach_field_causality_and_dual_symmetry() -> None:
    """Verify strict causality (0.0) and exact log-dual mirror/parity symmetry (<1e-10)
    for `compute_zlema_projected_reach_field`."""
    df = _make_synth_ohlc(n=2400, seed=99)
    ladder_sub = (5, 8, 13, 21, 34, 55, 89, 144, 233, 377)
    lad_ref = compute_zlema_sr_ladder(df, ladder=ladder_sub)
    reach_ref = {k: compute_zlema_projected_reach_field(lad_ref, k) for k in (2, 3, 4, 5)}

    # 1) Strict causality under future shock
    t_shock = 1800
    df_s = df.copy()
    df_s.iloc[t_shock:, :] *= 1.45
    lad_s = compute_zlema_sr_ladder(df_s, ladder=ladder_sub)
    reach_s = {k: compute_zlema_projected_reach_field(lad_s, k) for k in (2, 3, 4, 5)}
    sl_pre = slice(0, t_shock)
    for k in (2, 3, 4, 5):
        for fk in (
            "proj_linear_delta", "proj_curv_delta", "proj_rail_gap",
            "runway_any_long", "runway_any_short",
            "runway_opp_long", "runway_opp_short",
            "ix_room_long", "ix_room_short",
            "wall_cap_asymmetry", "min_opp_wall_dist",
        ):
            assert _max_abs_diff_strict(reach_ref[k][fk], reach_s[k][fk], sl_pre) == 0.0
        for ik in ("is_open_sky_long", "is_open_sky_short"):
            assert np.array_equal(reach_ref[k][ik][sl_pre], reach_s[k][ik][sl_pre])

    # 2) Exact log-dual symmetry
    p0 = float(df["close"].iloc[0])
    df_d = invert_ohlc_log_dual(df, p0=p0)
    lad_d = compute_zlema_sr_ladder(df_d, ladder=ladder_sub)
    reach_d = {k: compute_zlema_projected_reach_field(lad_d, k) for k in (2, 3, 4, 5)}
    sl_all = slice(None)
    for k in (2, 3, 4, 5):
        # Strictly ODD
        for ok in ("proj_linear_delta", "proj_curv_delta", "proj_rail_gap", "wall_cap_asymmetry"):
            assert _max_abs_diff_strict(reach_ref[k][ok], -reach_d[k][ok], sl_all) < 1e-10
        # Strictly EVEN
        assert _max_abs_diff_strict(reach_ref[k]["min_opp_wall_dist"], reach_d[k]["min_opp_wall_dist"], sl_all) < 1e-10
        # Exact mirror pairs (long(D) == short(orig))
        for kl, ks in (
            ("runway_any_long", "runway_any_short"),
            ("runway_opp_long", "runway_opp_short"),
            ("ix_room_long", "ix_room_short"),
        ):
            assert _max_abs_diff_strict(reach_ref[k][kl], reach_d[k][ks], sl_all) < 1e-10
            assert _max_abs_diff_strict(reach_ref[k][ks], reach_d[k][kl], sl_all) < 1e-10
        assert np.array_equal(reach_ref[k]["is_open_sky_long"], reach_d[k]["is_open_sky_short"])
        assert np.array_equal(reach_ref[k]["is_open_sky_short"], reach_d[k]["is_open_sky_long"])


def test_zlema_2branch_tridiagonal_solver_causality_and_dual_symmetry() -> None:
    """Verify strict causality (0.0) and exact log-dual symmetry (<1e-10) for
    `fit_zlema_2branch_kernels_causal` and `solve_zlema_2branch_tridiagonal`."""
    df = _make_synth_ohlc(n=2400, seed=17)
    ladder_sub = (5, 8, 13, 21, 34, 55, 89, 144, 233, 377)
    solve_ks = (3, 4, 5, 6, 7)
    pair_ks = (2, 3, 4, 5, 6, 7, 8)
    train_end = 1500
    t_eval = 1750
    t_shock = 1800
    H = 72

    lad_ref = compute_zlema_sr_ladder(df, ladder=ladder_sub)
    pair_ref = compute_zlema_pair_ladder(lad_ref, pair_ks=pair_ks)
    kern_ref = fit_zlema_2branch_kernels_causal(lad_ref, pair_ref, solve_ks, train_end_idx=train_end, horizon_max=H)
    p_map = {3: 0.35, 4: 0.62, 5: 0.48, 6: 0.71}
    sol_ref = solve_zlema_2branch_tridiagonal(lad_ref, pair_ref, solve_ks, t_eval, kern_ref, p_trans_by_k=p_map, horizon_max=H, n_iters=5)

    # 1) Strict causality under future shock at t_shock > t_eval > train_end
    df_s = df.copy()
    df_s.iloc[t_shock:, :] *= 1.45
    lad_s = compute_zlema_sr_ladder(df_s, ladder=ladder_sub)
    pair_s = compute_zlema_pair_ladder(lad_s, pair_ks=pair_ks)
    kern_s = fit_zlema_2branch_kernels_causal(lad_s, pair_s, solve_ks, train_end_idx=train_end, horizon_max=H)
    sol_s = solve_zlema_2branch_tridiagonal(lad_s, pair_s, solve_ks, t_eval, kern_s, p_trans_by_k=p_map, horizon_max=H, n_iters=5)

    for key in ("Z_exp", "Z_hold", "Z_trans", "bimodal_spread", "dyn_reach_exp", "dyn_parent_room"):
        assert float(np.max(np.abs(sol_ref[key] - sol_s[key]))) == 0.0
    assert np.array_equal(sol_ref["dyn_wall_cross_tau"], sol_s["dyn_wall_cross_tau"])
    assert np.array_equal(sol_ref["dyn_turn_tau"], sol_s["dyn_turn_tau"])

    # 2) Exact log-dual symmetry
    p0 = float(df["close"].iloc[0])
    lp0 = float(np.log(p0))
    df_d = invert_ohlc_log_dual(df, p0=p0)
    lad_d = compute_zlema_sr_ladder(df_d, ladder=ladder_sub)
    pair_d = compute_zlema_pair_ladder(lad_d, pair_ks=pair_ks)
    kern_d = fit_zlema_2branch_kernels_causal(lad_d, pair_d, solve_ks, train_end_idx=train_end, horizon_max=H)
    sol_d = solve_zlema_2branch_tridiagonal(lad_d, pair_d, solve_ks, t_eval, kern_d, p_trans_by_k=p_map, horizon_max=H, n_iters=5)

    for zkey in ("Z_exp", "Z_hold", "Z_trans", "Z_lin"):
        assert float(np.max(np.abs((2.0 * lp0 - sol_d[zkey]) - sol_ref[zkey]))) < 1e-10
    for ekey in ("bimodal_spread", "dyn_reach_exp", "dyn_parent_room"):
        assert float(np.max(np.abs(sol_ref[ekey] - sol_d[ekey]))) < 1e-10
    assert np.array_equal(sol_ref["dyn_wall_cross_tau"], sol_d["dyn_wall_cross_tau"])
    assert np.array_equal(sol_ref["dyn_turn_tau"], sol_d["dyn_turn_tau"])


def test_rw_price_filter_and_mint_latent_price_invariants() -> None:
    """Verify exact mathematical decomposition (`<1e-13`), strict causality (`0.0`),
    and exact log-dual symmetry (`<1e-10`) for `RW_Price_Filter` and MinT reconciliation."""
    df = _make_synth_ohlc(n=2400, seed=31)
    ladder_sub = (5, 8, 13, 21, 34, 55, 89, 144, 233, 377)
    solve_ks = (3, 4, 5, 6, 7)
    pair_ks = (2, 3, 4, 5, 6, 7, 8)
    t_eval = 1750
    t_shock = 1800
    H = 72

    lad_ref = compute_zlema_sr_ladder(df, ladder=ladder_sub)
    pair_ref = compute_zlema_pair_ladder(lad_ref, pair_ks=pair_ks)
    lc = lad_ref["lc"]

    # 1) Exact decomposition: Z_k(P + dp) == RW_Price_Filter(P) + L_k[dp] to machine precision (<1e-12)
    taus = np.arange(0, H + 1, dtype=float)
    dp_syn = 0.018 * (1.0 - np.exp(-taus / 15.0)) - 0.008 * (taus / float(H))
    lc_syn = lc[: t_eval + H + 1].copy()
    lc_syn[t_eval + 1 :] = lc[t_eval] + dp_syn[1:]
    for k in solve_ks:
        S_k = ladder_sub[k]
        z_exact = compute_zlema_log(lc_syn, S_k)[t_eval : t_eval + H + 1]
        z_decomp = compute_rw_price_filter_zlema(lc, lad_ref["scales"][S_k]["z"], t_eval, S_k, H) + zlema_innovation_response(dp_syn, S_k)
        assert float(np.max(np.abs(z_exact - z_decomp))) < 1e-12

    # 2) Strict causality & exact log-dual symmetry on deterministic ladder + MinT reconciliation
    det_ref = compute_rw_price_deterministic_ladder(lad_ref, pair_ref, solve_ks, t_eval, horizon_max=H)
    base_odd_ref = {(k, min(H, max(4, ladder_sub[k] // 2))): float(lad_ref["scales"][ladder_sub[k]]["dist"][t_eval] * 0.05) for k in solve_ks}
    mint_ref = reconcile_zlema_mint_latent_price(lad_ref, solve_ks, t_eval, base_odd_ref, horizon_max=H)

    # Verify MinT reconstructed trajectories match exact ZLEMA of common latent price path (<1e-12)!
    lc_mint = lc[: t_eval + H + 1].copy()
    lc_mint[t_eval + 1 :] = lc[t_eval] + mint_ref["latent_dp_path"][1:]
    for j, k in enumerate(solve_ks):
        z_chk = compute_zlema_log(lc_mint, ladder_sub[k])[t_eval : t_eval + H + 1]
        assert float(np.max(np.abs(z_chk - mint_ref["Z_reconciled"][j, :]))) < 1e-12

    # Causality shock at t_shock > t_eval
    df_s = df.copy()
    df_s.iloc[t_shock:, :] *= 1.45
    lad_s = compute_zlema_sr_ladder(df_s, ladder=ladder_sub)
    pair_s = compute_zlema_pair_ladder(lad_s, pair_ks=pair_ks)
    det_s = compute_rw_price_deterministic_ladder(lad_s, pair_s, solve_ks, t_eval, horizon_max=H)
    base_odd_s = {(k, min(H, max(4, ladder_sub[k] // 2))): float(lad_s["scales"][ladder_sub[k]]["dist"][t_eval] * 0.05) for k in solve_ks}
    mint_s = reconcile_zlema_mint_latent_price(lad_s, solve_ks, t_eval, base_odd_s, horizon_max=H)

    assert float(np.max(np.abs(det_ref["Z_rwp"] - det_s["Z_rwp"]))) == 0.0
    assert float(np.max(np.abs(det_ref["rw_parent_room"] - det_s["rw_parent_room"]))) == 0.0
    assert np.array_equal(det_ref["rw_wall_cross_tau"], det_s["rw_wall_cross_tau"])
    assert float(np.max(np.abs(mint_ref["Z_reconciled"] - mint_s["Z_reconciled"]))) == 0.0

    # Exact log-dual symmetry
    p0 = float(df["close"].iloc[0])
    lp0 = float(np.log(p0))
    df_d = invert_ohlc_log_dual(df, p0=p0)
    lad_d = compute_zlema_sr_ladder(df_d, ladder=ladder_sub)
    pair_d = compute_zlema_pair_ladder(lad_d, pair_ks=pair_ks)
    det_d = compute_rw_price_deterministic_ladder(lad_d, pair_d, solve_ks, t_eval, horizon_max=H)
    base_odd_d = {(k, min(H, max(4, ladder_sub[k] // 2))): float(lad_d["scales"][ladder_sub[k]]["dist"][t_eval] * 0.05) for k in solve_ks}
    mint_d = reconcile_zlema_mint_latent_price(lad_d, solve_ks, t_eval, base_odd_d, horizon_max=H)

    assert float(np.max(np.abs((2.0 * lp0 - det_d["Z_rwp"]) - det_ref["Z_rwp"]))) < 1e-10
    assert float(np.max(np.abs(det_d["rw_parent_room"] - det_ref["rw_parent_room"]))) < 1e-10
    assert np.array_equal(det_d["rw_wall_cross_tau"], det_ref["rw_wall_cross_tau"])
    assert float(np.max(np.abs((2.0 * lp0 - mint_d["Z_reconciled"]) - mint_ref["Z_reconciled"]))) < 1e-10
    assert float(np.max(np.abs(mint_d["latent_dp_path"] + mint_ref["latent_dp_path"]))) < 1e-10
