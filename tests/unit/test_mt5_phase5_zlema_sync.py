"""Phase 5 (Issue #252) static contract & exact numerical parity tests for Pure-ZLEMA MQL5 sync."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.mtf_bb_field import invert_ohlc_log_dual
from src.zlema_sr_field import (
    ZLEMA_ULTRA_LADDER,
    compute_rw_price_deterministic_ladder,
    compute_rw_price_filter_zlema,
    compute_zlema_log,
    compute_zlema_pair_ladder,
    compute_zlema_sr_ladder,
    zlema_params,
)

MQL5_ROOT = REPO_ROOT / "mql5" / "MQL5"
ZLEMA_MQH = MQL5_ROOT / "Include" / "MTF_AI_Trade" / "Features" / "ZlemaSrField.mqh"
ZLEMA_MQ5 = MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_ZlemaField_Overlay.mq5"


def _mql5_calc_zlema_log(lc: np.ndarray, period: int, enforce_full_warmup: bool = True) -> np.ndarray:
    """Line-by-line scalar twin of `ZlemaSrField.mqh:CalcZlemaLogSeries`."""
    n = len(lc)
    out = np.full(n, np.nan, dtype=float)
    lag, alpha, warmup_end = zlema_params(period)
    start = lag + 1
    if start >= n:
        return out
    while start < n and not (math.isfinite(lc[start]) and math.isfinite(lc[start - lag])):
        start += 1
    if start >= n:
        return out
    prev = float(lc[start - 1]) if math.isfinite(lc[start - 1]) else float(lc[start])
    om = 1.0 - alpha
    cutoff = warmup_end if enforce_full_warmup else start
    for t in range(start, n):
        if math.isfinite(lc[t]) and math.isfinite(lc[t - lag]):
            z_in = 2.0 * float(lc[t]) - float(lc[t - lag])
            prev = alpha * z_in + om * prev
            if t >= cutoff:
                out[t] = prev
    return out


def _mql5_calc_rw_price_filter(lc: np.ndarray, z_arr: np.ndarray, t_idx: int, period: int, h_max: int) -> np.ndarray:
    """Line-by-line scalar twin of `ZlemaSrField.mqh:CalcRwPriceFilterZlema`."""
    lag, alpha, _ = zlema_params(period)
    om = 1.0 - alpha
    p_now = float(lc[t_idx])
    z_cur = float(z_arr[t_idx])
    out = np.empty(h_max + 1, dtype=float)
    out[0] = z_cur
    for tau in range(1, h_max + 1):
        idx_lag = t_idx + tau - lag
        p_lag = float(lc[idx_lag]) if idx_lag <= t_idx else p_now
        z_cur = alpha * (2.0 * p_now - p_lag) + om * z_cur
        out[tau] = z_cur
    return out


def _mql5_calc_f6(d: int, z_in_bb: float, d_stoch: float, z_thr: float = 0.50, damp: float = 0.65) -> float:
    if d == 0 or not (math.isfinite(z_in_bb) and math.isfinite(d_stoch)):
        return 1.0
    return damp if (d * z_in_bb > z_thr and d * d_stoch < 0.0) else 1.0


def _mql5_calc_v4(d: int, sq144: float, v8: float, os144: float) -> float:
    if d == 0 or not math.isfinite(sq144):
        return 1.0
    if sq144 <= 0.30 and math.isfinite(v8) and v8 != 0.0:
        return 1.15 if (d * v8 > 0.0) else 0.80
    if sq144 > 0.70 and math.isfinite(os144) and os144 != 0.0:
        return 1.15 if (d * os144 > 0.0) else 0.80
    return 1.0


def _mql5_should_v1(sq144: float, unr_sigma: float, rw_room_dir: float) -> bool:
    if not (math.isfinite(sq144) and math.isfinite(unr_sigma) and math.isfinite(rw_room_dir)):
        return False
    return (sq144 <= 0.50 and unr_sigma >= 1.50 and rw_room_dir < 0.0)


def _make_synthetic_ohlc(n: int = 900, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0, 0.008, size=n)
    lc = math.log(50000.0) + np.cumsum(rets)
    c = np.exp(lc)
    o = np.exp(np.r_[lc[0], lc[:-1]])
    span = np.abs(rng.normal(0.004, 0.002, size=n))
    h = np.maximum(o, c) * np.exp(span)
    l = np.minimum(o, c) * np.exp(-span)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)


def test_phase5_static_mql5_contracts() -> None:
    assert ZLEMA_MQH.exists() and ZLEMA_MQ5.exists()
    h_txt = ZLEMA_MQH.read_text(encoding="utf-8")
    i_txt = ZLEMA_MQ5.read_text(encoding="utf-8")

    m_lad = re.search(r"MTF_ZLEMA_LADDER_18\[MTF_ZLEMA_LADDER_COUNT\]\s*=\s*\{\s*([0-9,\s]+)\s*\};", h_txt)
    assert m_lad is not None
    parsed = tuple(int(tok.strip()) for tok in m_lad.group(1).split(",") if tok.strip())
    assert parsed == ZLEMA_ULTRA_LADDER

    for fn in (
        "ZlemaGetParams(",
        "CalcCausalEwmSeries(",
        "CalcZlemaLogSeries(",
        "CalcZlemaLogTrueRangeSeries(",
        "CalcZlemaScaleSeries(",
        "CalcRwPriceFilterZlema(",
        "CalcRwPriceParentRoom(",
        "CalcZlemaPairStateAtBar(",
        "CalcLogBbAndSqPctSeries(",
        "CalcStochDCausalSeries(",
        "CalcZInBbRaw(",
        "CalcCs32F6ExhaustDamp(",
        "CalcCs35V4RoleMult(",
        "ShouldCs35V1LowVolRwLock(",
        "CalcTailConeRatioVs80(",
        "CalcReachConeHalfWidth(",
        "CalcRollingLogReturnSkewness(",
        "CalcVolRegimeSkewTag(",
        "CompactZlemaPairTag(",
        "CalcZlemaTriadForecast(",
    ):
        assert fn in h_txt, f"Missing {fn}"

    assert '#property version   "1.30"' in i_txt
    assert "int t0 = rates_total - 2;" in i_txt
    assert "ObjectsDeleteAll(0, MTFSA_ZL_PREFIX);" in i_txt
    assert "BufZFast[rates_total - 1]   = EMPTY_VALUE;" in i_txt
    assert "CalcRwPriceParentRoom(" in i_txt
    assert "CalcCs32F6ExhaustDamp(" in i_txt
    assert "CalcCs35V4RoleMult(" in i_txt
    assert "ShouldCs35V1LowVolRwLock(" in i_txt
    assert "CalcReachConeHalfWidth(" in i_txt
    assert "CalcRollingLogReturnSkewness(" in i_txt
    assert "CalcVolRegimeSkewTag(" in i_txt

    # Ensure Phase 4C files remain intact at their exact versions
    ovl_4c = (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_ReversalTrail_Overlay.mq5").read_text(encoding="utf-8")
    ea_4c = (MQL5_ROOT / "Experts" / "MTF_AI_Trade" / "MTF_SA_VisualValidator_EA.mq5").read_text(encoding="utf-8")
    sub_4c = (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_RegimeSubwindow.mq5").read_text(encoding="utf-8")
    assert '#property version   "3.00"' in ovl_4c
    assert '#property version   "3.10"' in ea_4c
    assert '#property version   "3.10"' in sub_4c


def test_phase5_exact_python_numerical_parity() -> None:
    df = _make_synthetic_ohlc(900, seed=123)
    lc = np.log(df["close"].to_numpy(float))

    for p in (8, 55, 89, 144, 233):
        z_py = compute_zlema_log(lc, p, enforce_full_warmup=True)
        z_mq = _mql5_calc_zlema_log(lc, p, enforce_full_warmup=True)
        np.testing.assert_equal(np.isnan(z_py), np.isnan(z_mq))
        ok = np.isfinite(z_py)
        assert float(np.max(np.abs(z_py[ok] - z_mq[ok]))) < 1e-13

        t_idx = 700
        h_max = 72
        rwp_py = compute_rw_price_filter_zlema(lc, z_py, t_idx, p, h_max)
        rwp_mq = _mql5_calc_rw_price_filter(lc, z_mq, t_idx, p, h_max)
        assert float(np.max(np.abs(rwp_py - rwp_mq))) < 1e-13


def test_phase5_causality_and_log_dual_symmetry() -> None:
    df = _make_synthetic_ohlc(900, seed=7)
    df_sh = df.copy()
    t_cut = 650
    df_sh.iloc[t_cut + 1 :, :] = df_sh.iloc[t_cut + 1 :, :] * 1.45

    # Strict causality (0.0 diff before future shock)
    lc = np.log(df["close"].to_numpy(float))
    lc_sh = np.log(df_sh["close"].to_numpy(float))
    for p in (8, 55, 89, 144, 233):
        z_a = _mql5_calc_zlema_log(lc, p)
        z_b = _mql5_calc_zlema_log(lc_sh, p)
        ok = np.isfinite(z_a[: t_cut + 1])
        assert float(np.max(np.abs(z_a[: t_cut + 1][ok] - z_b[: t_cut + 1][ok]))) == 0.0

    # Exact log-dual symmetry across ladder, RW_Price_Room, and CS32_F6 / CS35_V4 / CS35_V1
    df_d = invert_ohlc_log_dual(df)
    lp0 = float(np.log(df["close"].iloc[0]))
    z_lad_a = compute_zlema_sr_ladder(df, ladder=ZLEMA_ULTRA_LADDER)
    z_lad_b = compute_zlema_sr_ladder(df_d, ladder=ZLEMA_ULTRA_LADDER)
    pair_a = compute_zlema_pair_ladder(z_lad_a, pair_ks=(6, 7))
    pair_b = compute_zlema_pair_ladder(z_lad_b, pair_ks=(6, 7))

    det_a = compute_rw_price_deterministic_ladder(z_lad_a, pair_a, (7, 8), 750, horizon_max=72, room_horizon_frac=0.5)
    det_b = compute_rw_price_deterministic_ladder(z_lad_b, pair_b, (7, 8), 750, horizon_max=72, room_horizon_frac=0.5)

    assert float(np.max(np.abs((det_a["Z_rwp"] + det_b["Z_rwp"]) - 2.0 * lp0))) < 1e-12
    assert float(np.max(np.abs(det_a["rw_parent_room"] - det_b["rw_parent_room"]))) < 1e-12
    assert int(det_a["rw_wall_cross_tau"][0]) == int(det_b["rw_wall_cross_tau"][0])
    assert int(pair_a[7]["state_id"][750]) == int(pair_b[7]["state_id"][750])
    assert int(pair_a[7]["order_sign"][750]) == -int(pair_b[7]["order_sign"][750])

    # Rule-level exact EVEN symmetry under (x, d) -> (-x, -d)
    for z_bb, d_st in ((0.8, -0.05), (0.8, 0.05), (-0.8, 0.05), (0.2, -0.1)):
        assert _mql5_calc_f6(1, z_bb, d_st) == _mql5_calc_f6(-1, -z_bb, -d_st)
    for sq, v8, os144 in ((0.2, 0.001, 1.0), (0.2, -0.001, 1.0), (0.5, 0.001, -1.0), (0.85, 0.001, -1.0)):
        assert _mql5_calc_v4(1, sq, v8, os144) == _mql5_calc_v4(-1, sq, -v8, -os144)
    assert _mql5_should_v1(0.30, 1.6, -0.1) is True
    assert _mql5_should_v1(0.75, 1.6, -0.1) is False
    assert _mql5_should_v1(0.30, 1.2, -0.1) is False
    assert _mql5_should_v1(0.30, 1.6, 0.1) is False


def test_phase51_student_t_ratios_and_skew_odd_symmetry() -> None:
    """Verify MQL5 Student-t (df=3.5) tail cone ratios match scipy & skewness is strictly ODD."""
    from scipy import stats

    h_txt = ZLEMA_MQH.read_text(encoding="utf-8")
    expected_defs = {
        "MTF_STUDT35_RATIO_90_VS_80": float(stats.t.ppf(0.95, 3.5) / stats.t.ppf(0.90, 3.5)),
        "MTF_STUDT35_RATIO_95_VS_80": float(stats.t.ppf(0.975, 3.5) / stats.t.ppf(0.90, 3.5)),
        "MTF_STUDT35_RATIO_99_VS_80": float(stats.t.ppf(0.995, 3.5) / stats.t.ppf(0.90, 3.5)),
        "MTF_GAUSS_RATIO_90_VS_80": float(stats.norm.ppf(0.95) / stats.norm.ppf(0.90)),
        "MTF_GAUSS_RATIO_95_VS_80": float(stats.norm.ppf(0.975) / stats.norm.ppf(0.90)),
        "MTF_GAUSS_RATIO_99_VS_80": float(stats.norm.ppf(0.995) / stats.norm.ppf(0.90)),
    }
    for name, ref_val in expected_defs.items():
        m = re.search(rf"#define\s+{name}\s+([0-9.]+)", h_txt)
        assert m is not None, f"Missing #define {name}"
        assert abs(float(m.group(1)) - ref_val) < 1e-5, f"{name}: {m.group(1)} vs {ref_val:.6f}"

    # Verify MQL5-twin causal log-return skewness is strictly ODD under D(lc) = 2*lp0 - lc
    df = _make_synthetic_ohlc(300, seed=99)
    lc = np.log(df["close"].to_numpy(float))
    lp0 = float(lc[0])
    lc_dual = 2.0 * lp0 - lc

    def _mql5_skew(arr: np.ndarray, t_idx: int, win: int) -> float:
        r = arr[t_idx - win + 1 : t_idx + 1] - arr[t_idx - win : t_idx]
        d = r - float(np.mean(r))
        m2 = float(np.mean(d * d))
        m3 = float(np.mean(d * d * d))
        return 0.0 if m2 <= 1e-18 else m3 / (m2 ** 1.5)

    s_a = _mql5_skew(lc, 250, 144)
    s_b = _mql5_skew(lc_dual, 250, 144)
    assert abs(s_a + s_b) < 1e-12
    assert abs(s_a - float(stats.skew(np.diff(lc[106:251])))) < 1e-12

