"""Unit tests for independent Pure-ZLEMA S/R & k->k+1 handoff module (`src/zlema_sr_field.py`)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.mtf_bb_field import invert_ohlc_log_dual
from src.zlema_sr_field import (
    analyze_zlema_handoffs,
    compute_causal_active_sr_scale,
    compute_zlema_sr_ladder,
    detect_zlema_sr_touches,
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
