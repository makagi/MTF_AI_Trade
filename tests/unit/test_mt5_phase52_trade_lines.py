"""Phase 5.2 (Issue #256) static contracts, exact symmetry/causality & pre-Holdout ladder sanity tests."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import HOLDOUT_START
from src.mtf_bb_field import invert_ohlc_log_dual
from src.zlema_sr_field import (
    compute_rw_price_filter_zlema,
    compute_zlema_log,
    zlema_params,
)

MQL5_ROOT = REPO_ROOT / "mql5" / "MQL5"
TL_MQH = MQL5_ROOT / "Include" / "MTF_AI_Trade" / "Features" / "MtfTradeLevels.mqh"
TL_MQ5 = MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_TradeLines_Overlay.mq5"

# Enum mirrors matching MtfTradeLevels.mqh
PERSP_D1 = 0
PERSP_H4 = 1
PERSP_H1_MACRO = 2
PERSP_H1_TACT = 3
PERSP_H1_CONE = 4

ROLE_BUY = 0
ROLE_SELL = 1
ROLE_SUP = 2
ROLE_RES = 3
ROLE_STOP = 4
ROLE_WARN_UP = 5
ROLE_WARN_DN = 6

STUDT35_R95_VS_80 = 1.86486


def _is_friction_viable(sig_k: float, rt_fee: float = 0.0040, min_mult: float = 8.0) -> bool:
    return math.isfinite(sig_k) and rt_fee >= 0.0 and min_mult >= 0.0 and sig_k >= min_mult * rt_fee


def _calc_priority(persp: int, sq144: float, lo_thr: float = 0.30, hi_thr: float = 0.70) -> int:
    if not math.isfinite(sq144):
        return 1
    if sq144 <= lo_thr:
        if persp in (PERSP_H1_TACT, PERSP_H4):
            return 2
        if persp == PERSP_D1:
            return 0
        return 1
    if sq144 > hi_thr:
        if persp in (PERSP_D1, PERSP_H1_MACRO, PERSP_H4):
            return 2
        if persp == PERSP_H1_TACT:
            return 0
        return 1
    return 2 if persp in (PERSP_H4, PERSP_H1_MACRO) else 1


def _compute_confluence(levels: list[dict[str, Any]], tol_log: float) -> None:
    tol = tol_log if (math.isfinite(tol_log) and tol_log >= 0.0) else 0.0
    for lv in levels:
        lv["confluence_count"] = 1
        if not lv["valid"] or lv["role"] > ROLE_STOP:
            continue
        seen = {lv["perspective"]}
        for other in levels:
            if not other["valid"] or other["role"] > ROLE_STOP:
                continue
            if abs(other["log_price"] - lv["log_price"]) <= tol + 1e-12:
                seen.add(other["perspective"])
        lv["confluence_count"] = max(1, len(seen))


def _build_ladder_twin(
    ref_lc: float,
    d1_hi55: float,
    d1_lo55: float,
    h4_up: float,
    h4_dn: float,
    h4_sma55: float,
    z_map: dict[int, float],
    sig_map: dict[int, float],
    rwp144_end: float,
    cone_w80: float,
    cone_w95: float,
    sq144: float,
    tol_log: float,
) -> list[dict[str, Any]]:
    levels: list[dict[str, Any]] = []

    def _add(persp: int, role: int, side: int, lpx: float, tag: str, fric_ok: bool) -> None:
        if not math.isfinite(lpx):
            return
        levels.append({
            "perspective": persp,
            "role": role,
            "side": side,
            "priority": _calc_priority(persp, sq144),
            "confluence_count": 1,
            "log_price": float(lpx),
            "tag": tag,
            "friction_viable": bool(fric_ok),
            "valid": True,
        })

    _add(PERSP_D1, ROLE_BUY, 1, d1_hi55, "1D BUY", True)
    _add(PERSP_D1, ROLE_SELL, -1, d1_lo55, "1D SELL", True)
    _add(PERSP_H4, ROLE_BUY, 1, h4_up, "4H BUY", True)
    _add(PERSP_H4, ROLE_SELL, -1, h4_dn, "4H SELL", True)
    sup4 = ref_lc >= h4_sma55
    _add(PERSP_H4, ROLE_SUP if sup4 else ROLE_RES, 1 if sup4 else -1, h4_sma55, "4H SMA55", True)

    for p, persp, role_force in (
        (55, PERSP_H1_TACT, None),
        (89, PERSP_H1_TACT, None),
        (144, PERSP_H1_MACRO, None),
        (233, PERSP_H1_MACRO, ROLE_STOP),
    ):
        zv = z_map[p]
        sup = ref_lc >= zv
        role = role_force if role_force is not None else (ROLE_SUP if sup else ROLE_RES)
        _add(persp, role, 1 if sup else -1, zv, f"1H Z{p}", _is_friction_viable(sig_map[p]))

    ok_c = _is_friction_viable(sig_map[144])
    _add(PERSP_H1_CONE, ROLE_WARN_UP, 1, rwp144_end + cone_w80, "1H TP80+", ok_c)
    _add(PERSP_H1_CONE, ROLE_WARN_DN, -1, rwp144_end - cone_w80, "1H TP80-", ok_c)
    _add(PERSP_H1_CONE, ROLE_WARN_UP, 1, rwp144_end + cone_w95, "1H TAIL95+", ok_c)
    _add(PERSP_H1_CONE, ROLE_WARN_DN, -1, rwp144_end - cone_w95, "1H TAIL95-", ok_c)

    _compute_confluence(levels, tol_log)
    return levels


def _compute_log_sigma_ewm(lh: np.ndarray, ll: np.ndarray, lc: np.ndarray, period: int) -> float:
    n = len(lc)
    tr = np.full(n, np.nan)
    tr[1:] = np.maximum(lh[1:] - ll[1:], np.maximum(np.abs(lh[1:] - lc[:-1]), np.abs(ll[1:] - lc[:-1])))
    _, alpha, we = zlema_params(period)
    om = 1.0 - alpha
    i0 = 1
    prev = float(tr[i0])
    out = np.full(n, np.nan)
    for t in range(i0, n):
        prev = alpha * float(tr[t]) + om * prev
        if t >= we:
            out[t] = prev
    return float(math.sqrt(period) * max(out[-2], 1e-8))


def _make_synthetic_ohlc(n: int = 1600, seed: int = 31) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0, 0.006, size=n)
    lc = math.log(50000.0) + np.cumsum(rets)
    c = np.exp(lc)
    o = np.exp(np.r_[lc[0], lc[:-1]])
    sp = np.abs(rng.normal(0.003, 0.0015, size=n))
    h = np.maximum(o, c) * np.exp(sp)
    l = np.minimum(o, c) * np.exp(-sp)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)


def test_phase52_static_mql5_contracts() -> None:
    assert TL_MQH.exists() and TL_MQ5.exists()
    h_txt = TL_MQH.read_text(encoding="utf-8")
    i_txt = TL_MQ5.read_text(encoding="utf-8")

    for fn in (
        "ResetMtfTradeLevel(",
        "MtfPerspectiveToString(",
        "MtfLevelRoleToString(",
        "IsScaleFrictionViable(",
        "CalcMtfLevelPriority(",
        "AppendMtfLevel(",
        "ComputeMtfLevelConfluence(",
        "FindNearestDirectionalLevel(",
        "BuildMtfTradeLevelLadder(",
    ):
        assert fn in h_txt, f"Missing {fn} in MtfTradeLevels.mqh"

    assert '#property version   "1.00"' in i_txt
    assert "int t0 = rates_total - 2;" in i_txt
    assert "ObjectsDeleteAll(0, MTFSA_TL_PREFIX);" in i_txt
    assert "CORNER_LEFT_LOWER" in i_txt
    for fn in (
        "FindLastClosedBarIndex(",
        "ComputeDailyCoreSeries(",
        "Compute4HLevelsSeries(",
        "BuildMtfTradeLevelLadder(",
    ):
        assert fn in i_txt, f"Missing {fn} in MTF_SA_TradeLines_Overlay.mq5"

    # Confirm existing Phase 4C and Phase 5.1 files remain intact
    assert '#property version   "3.00"' in (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_ReversalTrail_Overlay.mq5").read_text(encoding="utf-8")
    assert '#property version   "3.10"' in (MQL5_ROOT / "Experts" / "MTF_AI_Trade" / "MTF_SA_VisualValidator_EA.mq5").read_text(encoding="utf-8")
    assert '#property version   "3.10"' in (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_RegimeSubwindow.mq5").read_text(encoding="utf-8")
    assert '#property version   "1.10"' in (MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_ZlemaField_Overlay.mq5").read_text(encoding="utf-8")


def test_phase52_priority_friction_and_confluence_even_symmetry() -> None:
    # Vol-regime emphasis rules (CS35_V4 aligned)
    assert _calc_priority(PERSP_H1_TACT, 0.20) == 2
    assert _calc_priority(PERSP_D1, 0.20) == 0
    assert _calc_priority(PERSP_D1, 0.85) == 2
    assert _calc_priority(PERSP_H1_MACRO, 0.85) == 2
    assert _calc_priority(PERSP_H1_TACT, 0.85) == 0
    assert _calc_priority(PERSP_H4, 0.50) == 2

    # 8x RT friction gate (8 * 0.0040 = 0.032)
    assert _is_friction_viable(0.035) is True
    assert _is_friction_viable(0.025) is False

    # Log-dual reflection check on BUY<->SELL, SUP<->RES & exact EVEN confluence counts
    lp0 = math.log(50000.0)
    ref_lc = lp0 + 0.01
    z_a = {55: lp0 + 0.005, 89: lp0 + 0.002, 144: lp0 + 0.004, 233: lp0 - 0.030}
    sig_a = {55: 0.04, 89: 0.05, 144: 0.06, 233: 0.08}
    lv_a = _build_ladder_twin(ref_lc, lp0 + 0.06, lp0 - 0.05, lp0 + 0.003, lp0 - 0.04, lp0 - 0.02, z_a, sig_a, lp0 + 0.01, 0.03, 0.03 * STUDT35_R95_VS_80, 0.82, 0.005)

    # Apply exact log-dual inversion D(x) = 2*lp0 - x
    z_b = {k: 2.0 * lp0 - v for k, v in z_a.items()}
    lv_b = _build_ladder_twin(2.0 * lp0 - ref_lc, 2.0 * lp0 - (lp0 - 0.05), 2.0 * lp0 - (lp0 + 0.06), 2.0 * lp0 - (lp0 - 0.04), 2.0 * lp0 - (lp0 + 0.003), 2.0 * lp0 - (lp0 - 0.02), z_b, sig_a, 2.0 * lp0 - (lp0 + 0.01), 0.03, 0.03 * STUDT35_R95_VS_80, 0.82, 0.005)

    map_a = {x["tag"]: x for x in lv_a}
    map_b = {x["tag"]: x for x in lv_b}
    assert map_a["4H BUY"]["confluence_count"] == map_b["4H SELL"]["confluence_count"]
    assert map_a["1H Z144"]["confluence_count"] == map_b["1H Z144"]["confluence_count"]
    assert map_a["1H Z144"]["confluence_count"] >= 3  # H4 + H1_TACT + H1_MACRO cluster!
    assert map_a["1H Z144"]["side"] == -map_b["1H Z144"]["side"]
    assert map_a["1H TP80+"]["confluence_count"] == 1  # warning rails never pollute structural confluence


def test_phase52_real_or_synthetic_ladder_causality_and_dual_parity() -> None:
    # Load sealed pre-Holdout BTCUSD 1H slice if present; otherwise fall back to synthetic OHLC
    df_1h = None
    data_path = REPO_ROOT / "data"
    if data_path.exists():
        parquets = sorted(data_path.rglob("*BTCUSD*1h*.parquet"))
        if parquets:
            raw = pd.read_parquet(parquets[0])
            ts_idx = pd.to_datetime(raw.index, utc=True)
            raw = raw.loc[ts_idx < pd.Timestamp(HOLDOUT_START, tz="UTC")].copy()
            if len(raw) >= 1600:
                df_1h = raw.iloc[-1600:].copy()
                assert str(df_1h.index.max()) < HOLDOUT_START

    if df_1h is None:
        df_1h = _make_synthetic_ohlc(1600, seed=52)

    df_d = invert_ohlc_log_dual(df_1h)
    lp0 = float(np.log(df_1h["close"].iloc[0]))

    def _run_slice(df: pd.DataFrame) -> tuple[list[dict[str, Any]], float, dict[int, float]]:
        lc = np.log(df["close"].to_numpy(float))
        lh = np.log(df["high"].to_numpy(float))
        ll = np.log(df["low"].to_numpy(float))
        t0 = len(lc) - 2
        z_map = {p: float(compute_zlema_log(lc, p, enforce_full_warmup=True)[t0]) for p in (55, 89, 144, 233)}
        sig_map = {p: _compute_log_sigma_ewm(lh, ll, lc, p) for p in (55, 89, 144, 233)}
        rwp = float(compute_rw_price_filter_zlema(lc, compute_zlema_log(lc, 144, True), t0, 144, 72)[-1])
        w80 = 0.48 * sig_map[144]
        w95 = w80 * STUDT35_R95_VS_80
        d1_hi = float(np.max(lh[t0 - 1320 : t0]))
        d1_lo = float(np.min(ll[t0 - 1320 : t0]))
        h4_up = float(np.max(lh[t0 - 52 : t0]))
        h4_dn = float(np.min(ll[t0 - 52 : t0]))
        h4_sm = float(np.mean(lc[t0 - 220 : t0]))
        lv = _build_ladder_twin(float(lc[t0]), d1_hi, d1_lo, h4_up, h4_dn, h4_sm, z_map, sig_map, rwp, w80, w95, 0.55, 0.006)
        return lv, _compute_log_sigma_ewm(lh, ll, lc, 8), sig_map

    lv_a, sig8, sig_map = _run_slice(df_1h)
    lv_b, _, _ = _run_slice(df_d)

    # Exact dual-parity check on Z_144 reflection & confluence invariance
    by_a = {x["tag"]: x for x in lv_a}
    by_b = {x["tag"]: x for x in lv_b}
    for p in (55, 89, 144, 233):
        tag = f"1H Z{p}"
        assert abs((by_a[tag]["log_price"] + by_b[tag]["log_price"]) - 2.0 * lp0) < 1e-12
        assert by_a[tag]["confluence_count"] == by_b[tag]["confluence_count"]

    # Causality check: shock ONLY final forming bar (index -1) -> closed bar t0 = -2 must change by EXACTLY 0.0
    df_sh = df_1h.copy()
    df_sh.iloc[-1, :] = df_sh.iloc[-1, :] * 1.35
    lv_sh, _, _ = _run_slice(df_sh)
    for xa, xs in zip(lv_a, lv_sh):
        assert abs(xa["log_price"] - xs["log_price"]) == 0.0
        assert xa["confluence_count"] == xs["confluence_count"]

    # Verify macro 1H ZLEMA scales have strictly larger volatility headroom than Z_8 sensor
    assert sig_map[144] > sig8 and sig_map[233] > sig_map[55]
