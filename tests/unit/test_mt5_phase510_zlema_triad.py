"""Phase 5.10 (Issue #281) exact parity, causality & log-dual symmetry tests for ZLEMA (k, k+1, k+2) Triad Forecast."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.mtf_bb_field import invert_ohlc_log_dual
from src.zlema_sr_field import (
    compute_rw_price_filter_zlema,
    compute_zlema_cascade_state,
    compute_zlema_pair_ladder,
    compute_zlema_sr_ladder,
)

MQL5_ROOT = REPO_ROOT / "mql5" / "MQL5"
ZLEMA_MQH = MQL5_ROOT / "Include" / "MTF_AI_Trade" / "Features" / "ZlemaSrField.mqh"
ZLEMA_MQ5 = MQL5_ROOT / "Indicators" / "MTF_AI_Trade" / "MTF_SA_ZlemaField_Overlay.mq5"


def _make_synthetic_ohlc(n: int = 1200, seed: int = 281) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    drift = 0.0022 * np.sin(2.0 * math.pi * t / 180.0) + 0.0014 * np.cos(2.0 * math.pi * t / 420.0)
    rets = drift + rng.normal(0.0, 0.007, size=n)
    lc = math.log(60000.0) + np.cumsum(rets)
    c = np.exp(lc)
    o = np.exp(np.r_[lc[0], lc[:-1]])
    span = np.abs(rng.normal(0.004, 0.002, size=n))
    h = np.maximum(o, c) * np.exp(span)
    l = np.minimum(o, c) * np.exp(-span)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)


def _mql5_triad_forecast_at_bar(
    lc: np.ndarray,
    lad: dict,
    plad: dict,
    k0: int,
    k1: int,
    k2: int,
    t_idx: int,
    h_proj: int = 72,
    room_frac: float = 0.50,
) -> dict:
    """Scalar twin of `ZlemaSrField.mqh:CalcZlemaTriadForecast`."""
    p0 = int(lad["ladder"][k0])
    p1 = int(lad["ladder"][k1])
    p2 = int(lad["ladder"][k2])

    sk = int(plad[k0]["state_id"][t_idx])
    sp = int(plad[k1]["state_id"][t_idx])
    ok_s = int(plad[k0]["order_sign"][t_idx])
    op_s = int(plad[k1]["order_sign"][t_idx])
    if sk < 0 or sp < 0:
        return {"valid": False}

    prod = ok_s * op_s
    co_aligned = 1 if prod > 0 else (-1 if prod < 0 else 0)

    if co_aligned == 1:
        up_brk = 0 if sk in (0, 1) else (1 if sk in (2, 5) else 2)
    elif co_aligned == -1:
        up_brk = 2 if sk in (0, 1, 5) else 3
    else:
        up_brk = 1

    up_ign = (sk == 1) and (co_aligned == 1) and (sp in (2, 3, 5))
    trap = (
        (sk == 3 and sp == 2)
        or (sk == 4 and sp in (3, 4))
        or (sk == 5 and sp == 4)
        or (sk == 3 and sp == 3)
    )

    two_hop = -1
    if sk in (0, 1) and sp in (0, 1):
        two_hop = 0
    elif sk in (3, 4) and sp in (0, 1):
        two_hop = 1
    elif sk in (2, 3, 4) and sp == 2:
        two_hop = 2
    elif sk in (3, 4) and sp in (3, 4):
        two_hop = 3

    z0 = lad["scales"][p0]["z"]
    z1 = lad["scales"][p1]["z"]
    z2 = lad["scales"][p2]["z"]
    sig0 = float(lad["scales"][p0]["sigma"][t_idx])
    sig1 = float(lad["scales"][p1]["sigma"][t_idx])

    rwp0 = compute_rw_price_filter_zlema(lc, z0, t_idx, p0, h_proj)
    rwp1 = compute_rw_price_filter_zlema(lc, z1, t_idx, p1, h_proj)
    rwp2 = compute_rw_price_filter_zlema(lc, z2, t_idx, p2, h_proj)

    def _cross(ra: np.ndarray, rb: np.ndarray, sig: float, os_v: int, per: int) -> tuple[int, float]:
        if os_v == 0 or not math.isfinite(sig) or sig <= 1e-12:
            return -1, math.nan
        hr = min(h_proj, max(4, int(round(room_frac * per))))
        for tau in range(1, hr + 1):
            gap = os_v * (ra[tau] - rb[tau]) / sig
            if gap <= -1e-11:
                return tau, math.exp(0.5 * (ra[tau] + rb[tau]))
        return -1, math.nan

    ct1, px1 = _cross(rwp0, rwp1, sig0, ok_s, p0)
    ct2, px2 = _cross(rwp1, rwp2, sig1, op_s, p1)

    z1_c = float(z1[t_idx])
    z2_c = float(z2[t_idx])
    sym_tgt = math.exp(2.0 * z1_c - z2_c)
    span12 = abs(z1_c - z2_c)
    sym_pos = max(-3.0, min(3.0, (float(lc[t_idx]) - z1_c) / span12)) if span12 > 1e-12 else math.nan

    if two_hop == 3:
        tag, fdir = "DOMINO_BRK", -op_s
    elif trap:
        tag, fdir = "SNAP_TRAP!", -op_s
    elif up_ign:
        tag, fdir = ("IGNITE_UP" if op_s > 0 else "IGNITE_DN"), op_s
    elif ct1 >= 1 and ct2 >= 1:
        tag, fdir = "X_COUNTDN", -op_s
    elif up_brk >= 2:
        tag, fdir = "EROSION_1H", -op_s
    elif co_aligned == 1 and sk == 2 and sp in (0, 1):
        tag, fdir = ("SPRING_UP" if op_s > 0 else "SPRING_DN"), op_s
    elif co_aligned == 1 and two_hop == 0:
        tag, fdir = ("THRUST_UP" if op_s > 0 else "THRUST_DN"), op_s
    else:
        tag, fdir = "CHOP_WAIT", 0

    return {
        "valid": True,
        "co_aligned": co_aligned,
        "up_brk_level": up_brk,
        "up_ignition": int(up_ign),
        "collapse_trap": int(trap),
        "two_hop_stage": two_hop,
        "cross_tau_01": ct1,
        "cross_tau_12": ct2,
        "cross_px_01": px1,
        "cross_px_12": px2,
        "sym_target_px": sym_tgt,
        "sym_pos": sym_pos,
        "forecast_dir": fdir,
        "outlook_tag": tag,
    }


def test_phase510_mql5_triad_static_contract() -> None:
    h_txt = ZLEMA_MQH.read_text(encoding="utf-8")
    i_txt = ZLEMA_MQ5.read_text(encoding="utf-8")
    for sym in ("struct SZlemaTriadForecast", "ResetZlemaTriadForecast(", "CompactZlemaPairTag(", "CalcZlemaTriadForecast("):
        assert sym in h_txt, f"Missing {sym} in ZlemaSrField.mqh"
    assert '#property version   "1.30"' in i_txt
    for sym in ("InpShowTriadForecast", "InpShowTriadLadderHud", "DrawTriadForwardOverlay(", "FormatTriadHudRow(", "CalcZlemaTriadForecast("):
        assert sym in i_txt, f"Missing {sym} in MTF_SA_ZlemaField_Overlay.mq5"


def test_phase510_triad_exact_parity_with_cs30_cascade_state() -> None:
    df = _make_synthetic_ohlc(1200, seed=281)
    scales = (55, 89, 144, 233, 377)
    lad = compute_zlema_sr_ladder(df, ladder=scales)
    plad = compute_zlema_pair_ladder(lad)
    casc_py = compute_zlema_cascade_state(plad, k_idx=1)  # (89, 144, 233) + k+2=(233, 377)
    lc = np.log(df["close"].to_numpy(float))

    checked = 0
    for t in range(600, 1180, 5):
        out = _mql5_triad_forecast_at_bar(lc, lad, plad, 1, 2, 3, t)
        if not out["valid"] or int(casc_py["upward_breakdown_level"][t]) < 0:
            continue
        assert out["co_aligned"] == int(casc_py["co_aligned"][t])
        assert out["up_brk_level"] == int(casc_py["upward_breakdown_level"][t])
        assert out["up_ignition"] == int(casc_py["upward_ignition_flag"][t])
        assert out["collapse_trap"] == int(casc_py["cascade_collapse_trap"][t])
        if int(casc_py["two_hop_breakdown_front"][t]) >= 0:
            assert out["two_hop_stage"] == int(casc_py["two_hop_breakdown_front"][t])
        checked += 1
    assert checked >= 80


def test_phase510_triad_causality_and_log_dual_symmetry() -> None:
    df = _make_synthetic_ohlc(1000, seed=99)
    scales = (55, 89, 144, 233)
    lad_a = compute_zlema_sr_ladder(df, ladder=scales)
    plad_a = compute_zlema_pair_ladder(lad_a)
    lc_a = np.log(df["close"].to_numpy(float))

    # 1. Strict causality under future shock at t_shock=820
    df_sh = df.copy()
    df_sh.iloc[820:, :] = df_sh.iloc[820:, :] * 1.45
    lad_s = compute_zlema_sr_ladder(df_sh, ladder=scales)
    plad_s = compute_zlema_pair_ladder(lad_s)
    lc_s = np.log(df_sh["close"].to_numpy(float))
    for t in (650, 720, 819):
        fa = _mql5_triad_forecast_at_bar(lc_a, lad_a, plad_a, 1, 2, 3, t)
        fs = _mql5_triad_forecast_at_bar(lc_s, lad_s, plad_s, 1, 2, 3, t)
        assert fa == fs

    # 2. Exact log-dual symmetry (invert_ohlc_log_dual: D(lp) = 2*lp0 - lp)
    df_d = invert_ohlc_log_dual(df)
    lad_d = compute_zlema_sr_ladder(df_d, ladder=scales)
    plad_d = compute_zlema_pair_ladder(lad_d)
    lc_d = np.log(df_d["close"].to_numpy(float))
    lp0 = float(lc_a[0])

    swap_map = {
        "IGNITE_UP": "IGNITE_DN",
        "IGNITE_DN": "IGNITE_UP",
        "SPRING_UP": "SPRING_DN",
        "SPRING_DN": "SPRING_UP",
        "THRUST_UP": "THRUST_DN",
        "THRUST_DN": "THRUST_UP",
    }
    checked = 0
    for t in range(550, 980, 7):
        fa = _mql5_triad_forecast_at_bar(lc_a, lad_a, plad_a, 1, 2, 3, t)
        fd = _mql5_triad_forecast_at_bar(lc_d, lad_d, plad_d, 1, 2, 3, t)
        assert fa["valid"] == fd["valid"]
        if not fa["valid"]:
            continue
        assert fa["co_aligned"] == fd["co_aligned"]
        assert fa["up_brk_level"] == fd["up_brk_level"]
        assert fa["up_ignition"] == fd["up_ignition"]
        assert fa["collapse_trap"] == fd["collapse_trap"]
        assert fa["two_hop_stage"] == fd["two_hop_stage"]
        assert fa["cross_tau_01"] == fd["cross_tau_01"]
        assert fa["cross_tau_12"] == fd["cross_tau_12"]
        assert fa["forecast_dir"] == -fd["forecast_dir"]
        assert fd["outlook_tag"] == swap_map.get(fa["outlook_tag"], fa["outlook_tag"])
        assert abs(fa["sym_pos"] + fd["sym_pos"]) < 1e-10
        assert abs((math.log(fa["sym_target_px"]) + math.log(fd["sym_target_px"])) - 2.0 * lp0) < 1e-10
        checked += 1
    assert checked >= 50
