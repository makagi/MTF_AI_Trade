#!/usr/bin/env python3
"""CS-08 (#186): Scale-Free Pyramid Generalization of MOR-181-H1..H3 & Shallow Wave-2 Continuum Integration.

Eliminates single fixed-period dependencies (`SMA233`, `SMA987`, `720h`, `55`, `13`) via:
  1. Extended 13-scale 1H Fibonacci BB Pyramid `(5, 8, ..., 1597)` + 9-scale 4H/1D Pyramids
  2. Multi-scale trailing-edge drop-out cliff density across `cliff_scales = (55..1597)`
  3. Scale-free 4H reversal anchor (`4H continuum slope` + median `{8, 13, 21}` swing)
  4. Scale-free Shallow Wave-2 pullback (`S2_Shallow` vs `S2_Deep_SF`) follow-up to CS-07
  5. Direct comparison of Scale-Free sleeves vs naive Fixed-Period controls (`Fix233`, `Fix987`)
     and unified end-to-end integration into `CS6_P3 / CS3_M2`.

Strict SPEC-EVAL-001 v1.0.0 & GOV-WFL-001 compliance:
  - Purged WF Development Universe: 2020-01-01 .. 2026-03-31 (B1..B6)
  - Final Holdout (>= 2026-04-01 00:00Z): 100% SEALED via `assert_holdout_sealed`
  - Hard pre-result audits: causality shock (`max_diff == 0.0`), dual log-symmetry (`0` mismatches),
    1m MTM terminal alignment (`< 1e-4%`), 16-cell 2D sensitivity plateau.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
PLOTS_DIR = EXP_DIR / "plots"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    HOLDOUT_START,
    STANDARD_FRICTION_COST,
    STRESS_FRICTION_COST,
    WF_DEFAULT_PURGE_HOURS,
    WF_DEV_BLOCKS,
    WF_DEV_END,
    WF_DEV_START,
)
from src.mtf_bb_field import (
    compute_mtf_bb_pyramid,
    invert_ohlc_log_dual,
)


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_mod", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp173 = _load_mod("exp173_mod", "03_KNOWLEDGE/experiments/173-cs03-pyramid-convolution-and-core-evolution/run.py")
exp177 = _load_mod("exp177_mod", "03_KNOWLEDGE/experiments/177-cs05d-dynamic-trail-retrace-and-compact-4layer/run.py")
exp181 = _load_mod("exp181_mod", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)
assert_holdout_sealed = exp171.assert_holdout_sealed
load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
to_unix_sec = exp171.to_unix_sec
_make_trade = exp171._make_trade
_scan_1m_chandelier_bar = exp171._scan_1m_chandelier_bar
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
sim_bm1_donchian = exp171.sim_bm1_donchian
sim_cs2_donch_log = exp171.sim_cs2_donch_log
sim_cs2_consensus_hysteresis = exp171.sim_cs2_consensus_hysteresis

_sim_tsmom_with_overlay = exp173._sim_tsmom_with_overlay
_build_blend_trades = exp173._build_blend_trades
simulate_trail_retrace_1m = exp177.simulate_trail_retrace_1m

EXT_1H_SCALES: tuple[int, ...] = (5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597)
CLIFF_1H_SCALES: tuple[int, ...] = (55, 89, 144, 233, 377, 610, 987, 1597)
ANCHOR_SWING_SCALES_4H: tuple[int, ...] = (8, 13, 21)


# ==============================================================================
# SECTION 1: SCALE-FREE MULTI-TF PYRAMID, CLIFF DENSITY & 4H ANCHOR
# ==============================================================================

def _rolling_mean_exact(arr: np.ndarray, win: int) -> np.ndarray:
    """Two-step sliding-window mean immune to cumulative rolling drift."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    if n >= win:
        v = np.lib.stride_tricks.sliding_window_view(arr, win)
        out[win - 1 :] = np.mean(v, axis=1)
    return out


def compute_multiscale_cliff_density(
    lc_1h: np.ndarray,
    atr20_1h: np.ndarray,
    cliff_scales: tuple[int, ...] = CLIFF_1H_SCALES,
    cliff_thresh_atr: float = 1.0,
) -> dict[str, np.ndarray]:
    """Compute strictly causal, even log-symmetric trailing-edge SMA cliff density.

    At bar `t` and scale `N`, the trailing edge is `t_drop = t - N + 1` with proportional
    half-width `w = max(4, int(round(0.05 * N)))`. Notice `t_drop + w <= t` for all
    `N >= 55`, guaranteeing 100% causality (`t_drop - w >= 0` for valid warmup).
    """
    n = len(lc_1h)
    m = len(cliff_scales)
    mags = np.full((n, m), np.nan, dtype=float)
    atr_safe = np.maximum(atr20_1h, 1e-8)

    for j, N in enumerate(cliff_scales):
        w = max(4, int(round(0.05 * N)))
        t_min = (N - 1) + w
        if t_min >= n:
            continue
        idx = np.arange(t_min, n)
        t_drop = idx - (N - 1)
        pre = np.abs(lc_1h[t_drop] - lc_1h[t_drop - w])
        post = np.abs(lc_1h[t_drop + w] - lc_1h[t_drop])
        denom = np.sqrt(float(w)) * atr_safe[idx]
        val = np.where(np.isfinite(atr20_1h[idx]), np.maximum(pre, post) / denom, np.nan)
        mags[idx, j] = val

    fin = np.isfinite(mags)
    cnt = np.sum(fin, axis=1)
    hits = np.sum(fin & (mags >= float(cliff_thresh_atr)), axis=1)
    density = np.where(cnt > 0, hits / np.maximum(cnt, 1), np.nan)
    max_mag = np.where(cnt > 0, np.nanmax(np.where(fin, mags, -1.0), axis=1), np.nan)
    return {
        "sf_cliff_density": density,
        "sf_cliff_max_mag": max_mag,
    }


def build_scalefree_4h_anchor(df_4h: pd.DataFrame, pyr_4h: dict[str, Any]) -> dict[str, np.ndarray]:
    """Replace single-period 4H SMA55 & swing-13 with continuum slope + multi-scale median swing."""
    lc_4h = pyr_4h["lc"]
    lh_4h = np.log(df_4h["high"].to_numpy(dtype=float))
    ll_4h = np.log(df_4h["low"].to_numpy(dtype=float))
    atr_4h = pyr_4h["atr20"]
    slp_cont_4h = pyr_4h["channels"]["slope_mid"]["continuum"]

    up_mats = [pd.Series(lh_4h).rolling(w, min_periods=w).max().to_numpy(dtype=float) for w in ANCHOR_SWING_SCALES_4H]
    dn_mats = [pd.Series(ll_4h).rolling(w, min_periods=w).min().to_numpy(dtype=float) for w in ANCHOR_SWING_SCALES_4H]
    l_swing_up_sf = np.nanmedian(np.column_stack(up_mats), axis=1)
    l_swing_dn_sf = np.nanmedian(np.column_stack(dn_mats), axis=1)

    n4 = len(df_4h)
    cand_dir_sf = np.zeros(n4, dtype=int)
    l_rev_sf = np.full(n4, np.nan, dtype=float)
    ok = np.isfinite(slp_cont_4h) & np.isfinite(l_swing_up_sf) & np.isfinite(l_swing_dn_sf) & np.isfinite(atr_4h)
    long_m = ok & (slp_cont_4h < 0.0) & (lc_4h < l_swing_up_sf)
    short_m = ok & (slp_cont_4h > 0.0) & (lc_4h > l_swing_dn_sf)
    cand_dir_sf[long_m] = 1
    cand_dir_sf[short_m] = -1
    l_rev_sf[long_m] = l_swing_up_sf[long_m]
    l_rev_sf[short_m] = l_swing_dn_sf[short_m]
    return {
        "slp_cont_4h": slp_cont_4h,
        "l_swing_up_sf": l_swing_up_sf,
        "l_swing_dn_sf": l_swing_dn_sf,
        "cand_dir_sf": cand_dir_sf,
        "l_rev_sf": l_rev_sf,
    }


def compute_scalefree_extended_context(
    df_1h: pd.DataFrame,
    df_1d: pd.DataFrame,
    base_ctx: dict[str, Any],
) -> dict[str, Any]:
    """Build extended 13-scale 1H pyramid + cliff density + 4H/1D continuum + fixed controls."""
    pyr_1h_ext = compute_mtf_bb_pyramid(df_1h, scales=EXT_1H_SCALES)
    chs = pyr_1h_ext["channels"]
    lc_1h = pyr_1h_ext["lc"]
    lh_1h = np.log(df_1h["high"].to_numpy(dtype=float))
    ll_1h = np.log(df_1h["low"].to_numpy(dtype=float))
    atr_1h = pyr_1h_ext["atr20"]

    pos_mat = np.column_stack([pyr_1h_ext["base_scales"][k]["pos"] for k in EXT_1H_SCALES])
    fin_p = np.isfinite(pos_mat)
    cnt_p = np.sum(fin_p, axis=1)
    tanh_pos = np.where(fin_p, np.tanh(np.where(fin_p, pos_mat, 0.0)), 0.0)
    sf_agree_cont_1h = np.where(cnt_p > 0, np.sum(tanh_pos, axis=1) / np.maximum(cnt_p, 1), np.nan)

    cliff_info = compute_multiscale_cliff_density(lc_1h, atr_1h, cliff_scales=CLIFF_1H_SCALES, cliff_thresh_atr=1.0)
    anchor_4h = build_scalefree_4h_anchor(base_ctx["df_4h"], base_ctx["pyr_4h"])

    # Diagnostic fixed-period controls ONLY (explicitly excluded from portfolio promotion)
    sma233_1h = _rolling_mean_exact(lc_1h, 233)
    sma233_slp21 = sma233_1h - pd.Series(sma233_1h).shift(21).to_numpy(dtype=float)
    sma987_1h = _rolling_mean_exact(lc_1h, 987)
    d987_atr_1h = np.where(
        np.isfinite(sma987_1h) & np.isfinite(atr_1h),
        (lc_1h - sma987_1h) / np.maximum(atr_1h, 1e-8),
        np.nan,
    )
    hi720_1h = pd.Series(lh_1h).rolling(720, min_periods=720).max().to_numpy(dtype=float)
    lo720_1h = pd.Series(ll_1h).rolling(720, min_periods=720).min().to_numpy(dtype=float)

    return {
        "pyr_1h_ext": pyr_1h_ext,
        "lc_1h": lc_1h,
        "lh_1h": lh_1h,
        "ll_1h": ll_1h,
        "atr_1h": atr_1h,
        "ts_1h_open": to_unix_sec(pd.DatetimeIndex(df_1h.index)),
        "ts_1h_close": base_ctx["ts_1h_close"],
        "pos_fast_1h": chs["pos"]["fast"],
        "pos_cont_1h": chs["pos"]["continuum"],
        "pos_macro_1h": chs["pos"]["macro"],
        "slp_cont_1h": chs["slope_mid"]["continuum"],
        "slp_macro_1h": chs["slope_mid"]["macro"],
        "sq_pct_cont_1h": chs["sq_pct"]["continuum"],
        "sq_pct_fast_1h": chs["sq_pct"]["fast"],
        "exp_fast_1h": chs["exp_rate"]["fast"],
        "sf_agree_cont_1h": sf_agree_cont_1h,
        "sf_cliff_density": cliff_info["sf_cliff_density"],
        "sf_cliff_max_mag": cliff_info["sf_cliff_max_mag"],
        "pos_cont_1d": base_ctx["pyr_1d"]["channels"]["pos"]["continuum"],
        "ts_1d_open": to_unix_sec(pd.DatetimeIndex(df_1d.index)),
        **anchor_4h,
        # Fixed controls (diagnostic only)
        "fix_sma233_dev": lc_1h - sma233_1h,
        "fix_sma233_slp21": sma233_slp21,
        "fix_d987_atr": d987_atr_1h,
        "fix_hi720_1h": hi720_1h,
        "fix_lo720_1h": lo720_1h,
    }


# ==============================================================================
# SECTION 2: PART 1 - SCALE-FREE SHALLOW WAVE-2 PULLBACK DIAGNOSTIC (CS-07 FOLLOW-UP)
# ==============================================================================

def _forward_bar_eval(
    lc: np.ndarray,
    lh: np.ndarray,
    ll: np.ndarray,
    atr: np.ndarray,
    t: int,
    d: int,
) -> dict[str, float]:
    """Strictly causal 7d (168h) & 14d (336h) ATR forward path metrics from close t."""
    n = len(lc)
    a = max(float(atr[t]), 1e-8)
    out: dict[str, float] = {
        "ret_7d": np.nan,
        "ret_14d": np.nan,
        "mfe_14d": np.nan,
        "mae_14d": np.nan,
        "fp4_win": np.nan,
    }
    if t + 168 < n:
        out["ret_7d"] = float(d) * (float(lc[t + 168]) - float(lc[t])) / a
    if t + 336 < n:
        out["ret_14d"] = float(d) * (float(lc[t + 336]) - float(lc[t])) / a
        ref = float(lc[t])
        if d == 1:
            fav = (lh[t + 1 : t + 337] - ref) / a
            adv = (ref - ll[t + 1 : t + 337]) / a
        else:
            fav = (ref - ll[t + 1 : t + 337]) / a
            adv = (lh[t + 1 : t + 337] - ref) / a
        out["mfe_14d"] = float(np.max(fav))
        out["mae_14d"] = float(np.max(adv))
        fp = np.nan
        for k in range(336):
            # Worst-case conservative tie-breaker identically symmetric in log space
            if adv[k] >= 4.0:
                fp = 0.0
                break
            if fav[k] >= 4.0:
                fp = 1.0
                break
        if not np.isfinite(fp):
            fp = 1.0 if out["ret_14d"] > 0.0 else 0.0
        out["fp4_win"] = fp
    return out


def _summarize_episodes(eps: list[dict[str, Any]]) -> dict[str, Any]:
    comp = [e for e in eps if np.isfinite(e["ret_14d"])]
    if not eps:
        return {"n": 0, "n_14d": 0}
    r7 = [e["ret_7d"] for e in eps if np.isfinite(e["ret_7d"])]
    r14 = [e["ret_14d"] for e in comp]
    mfe = [e["mfe_14d"] for e in comp]
    mae = [e["mae_14d"] for e in comp]
    fp4 = [e["fp4_win"] for e in comp]
    med_mfe = float(np.median(mfe)) if mfe else 0.0
    med_mae = float(np.median(mae)) if mae else 1.0
    return {
        "n": len(eps),
        "n_14d": len(comp),
        "ret_7d_mean_atr": round(float(np.mean(r7)), 3) if r7 else None,
        "ret_14d_mean_atr": round(float(np.mean(r14)), 3) if r14 else None,
        "ret_14d_med_atr": round(float(np.median(r14)), 3) if r14 else None,
        "mfe_14d_med": round(med_mfe, 3),
        "mae_14d_med": round(med_mae, 3),
        "mfe_mae_14d": round(med_mfe / max(med_mae, 1e-8), 3),
        "fp4_win_pct": round(float(np.mean(fp4)) * 100.0, 2) if fp4 else None,
    }


def detect_scalefree_wave2_episodes(sf_ctx: dict[str, Any]) -> dict[str, Any]:
    """Detect scale-free S0->S1->(S2_Shallow vs S2_Deep_SF) episodes with zero fixed k."""
    lc = sf_ctx["lc_1h"]
    lh = sf_ctx["lh_1h"]
    ll = sf_ctx["ll_1h"]
    atr = sf_ctx["atr_1h"]
    ts_open = sf_ctx["ts_1h_open"]
    pf_arr = sf_ctx["pos_fast_1h"]
    pc_arr = sf_ctx["pos_cont_1h"]
    sq_c = sf_ctx["sq_pct_cont_1h"]
    sq_f = sf_ctx["sq_pct_fast_1h"]
    exp_f = sf_ctx["exp_fast_1h"]
    cliff_d = sf_ctx["sf_cliff_density"]
    n = len(lc)

    s1_events: list[dict[str, Any]] = []
    last_s1 = {1: -9999, -1: -9999}

    for t in range(1600, n - 337):
        if not (
            np.isfinite(atr[t]) and np.isfinite(pf_arr[t]) and np.isfinite(pc_arr[t])
            and np.isfinite(exp_f[t]) and np.isfinite(cliff_d[t])
        ):
            continue
        in_sq = (np.isfinite(sq_c[t]) and sq_c[t] < 0.30) or (np.isfinite(sq_f[t]) and sq_f[t] < 0.25)
        if not (in_sq and exp_f[t] > 0.0):
            continue
        for d in (1, -1):
            if t - last_s1[d] < 48:
                continue
            if float(d) * pf_arr[t] > 0.85:
                ev = {
                    "t": t, "ts": int(ts_open[t]), "d": d,
                    "sq_c": float(sq_c[t]) if np.isfinite(sq_c[t]) else 1.0,
                    "cliff_d": float(cliff_d[t]),
                    **_forward_bar_eval(lc, lh, ll, atr, t, d),
                }
                s1_events.append(ev)
                last_s1[d] = t

    s2_shallow: list[dict[str, Any]] = []
    s2_deep: list[dict[str, Any]] = []
    for ev in s1_events:
        t1 = ev["t"]
        d = ev["d"]
        breached_deep = False
        got_sh = False
        got_dp = False
        for t in range(t1 + 1, min(n - 337, t1 + 49)):
            if not (np.isfinite(pf_arr[t]) and np.isfinite(pc_arr[t]) and np.isfinite(atr[t]) and np.isfinite(cliff_d[t])):
                continue
            pf = float(d) * float(pf_arr[t])
            pc = float(d) * float(pc_arr[t])
            if pf <= -1.0:
                breached_deep = True
            if (not got_sh) and (not breached_deep) and (-0.35 <= pf <= 0.35) and (pc >= -0.25):
                got_sh = True
                s2_shallow.append({
                    "t": t, "t_s1": t1, "ts": int(ts_open[t]), "d": d,
                    "sq_c": float(sq_c[t]) if np.isfinite(sq_c[t]) else 1.0,
                    "cliff_d": float(cliff_d[t]),
                    "pos_cont": pc, "pos_fast": pf,
                    **_forward_bar_eval(lc, lh, ll, atr, t, d),
                })
            if (not got_dp) and (pf <= -1.25):
                got_dp = True
                s2_deep.append({
                    "t": t, "t_s1": t1, "ts": int(ts_open[t]), "d": d,
                    "sq_c": float(sq_c[t]) if np.isfinite(sq_c[t]) else 1.0,
                    "cliff_d": float(cliff_d[t]),
                    "pos_cont": pc, "pos_fast": pf,
                    **_forward_bar_eval(lc, lh, ll, atr, t, d),
                })
            if got_sh and got_dp:
                break

    # Block assignment for S2_Shallow
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    blk_Bounds = []
    for bid, s_str, e_str in WF_DEV_BLOCKS:
        s_sec = int((pd.Timestamp(f"{s_str} 00:00:00+00:00") - epoch).total_seconds())
        e_sec = int((pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1) - epoch).total_seconds())
        blk_Bounds.append((bid, s_sec, e_sec))

    sh_blocks = {}
    for bid, s_sec, e_sec in blk_Bounds:
        sub = [e for e in s2_shallow if s_sec <= e["ts"] < e_sec]
        sh_blocks[bid] = _summarize_episodes(sub)

    calm_sh = [e for e in s2_shallow if e["cliff_d"] <= 0.125]
    turb_sh = [e for e in s2_shallow if e["cliff_d"] > 0.125]
    usq_sh = [e for e in s2_shallow if e["sq_c"] < 0.25]
    calm_dp = [e for e in s2_deep if e["cliff_d"] <= 0.125]
    turb_dp = [e for e in s2_deep if e["cliff_d"] > 0.125]

    return {
        "raw": {
            "s1": s1_events,
            "s2_shallow": s2_shallow,
            "s2_deep": s2_deep,
        },
        "summary": {
            "S1_ScaleFree_All": _summarize_episodes(s1_events),
            "S1_ScaleFree_Long": _summarize_episodes([e for e in s1_events if e["d"] == 1]),
            "S1_ScaleFree_Short": _summarize_episodes([e for e in s1_events if e["d"] == -1]),
            "S2_Shallow_All": _summarize_episodes(s2_shallow),
            "S2_Shallow_Long": _summarize_episodes([e for e in s2_shallow if e["d"] == 1]),
            "S2_Shallow_Short": _summarize_episodes([e for e in s2_shallow if e["d"] == -1]),
            "S2_Deep_SF_All": _summarize_episodes(s2_deep),
            "S2_Deep_SF_Long": _summarize_episodes([e for e in s2_deep if e["d"] == 1]),
            "S2_Deep_SF_Short": _summarize_episodes([e for e in s2_deep if e["d"] == -1]),
            "S2_Shallow_Calm_cd_le_0125": _summarize_episodes(calm_sh),
            "S2_Shallow_Turb_cd_gt_0125": _summarize_episodes(turb_sh),
            "S2_Shallow_UltraSqueeze": _summarize_episodes(usq_sh),
            "S2_Deep_Calm_cd_le_0125": _summarize_episodes(calm_dp),
            "S2_Deep_Turb_cd_gt_0125": _summarize_episodes(turb_dp),
            "S2_Shallow_Blocks": sh_blocks,
        },
    }


# ==============================================================================
# SECTION 3: GENERALIZED 4H SLEEVE & 1D OVEREXTENSION GUARD SIMULATORS
# ==============================================================================

def sim_4h_swing_trail_sleeve_sf(
    ctx: dict[str, Any],
    cand_dir_override: np.ndarray | None = None,
    l_rev_override: np.ndarray | None = None,
    entry_veto_fn: Callable[[int, int], bool] | None = None,
    delta_conf: float = 0.75,
    d_trail: float = 0.50,
    k_chand: float = 6.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Stateful 4H reversal sleeve matching exp181 CS6_R3 exactly when overrides are None."""
    ts_4h_close = ctx["ts_4h_close"]
    cand_dir_4h = cand_dir_override if cand_dir_override is not None else ctx["cand_dir_4h"]
    l_rev_4h = l_rev_override if l_rev_override is not None else ctx["l_rev_4h"]
    atr_4h = ctx["atr_4h"]
    h4_sa = ctx["h4_sa_score"]
    ts_1h_close = ctx["ts_1h_close"]
    h1_vol_z = ctx["h1_vol_z"]

    ts_1m_sec = ctx["ts_1m_sec"]
    o_1m = ctx["o_1m"]
    lo_1m = ctx["lo_1m"]
    lh_1m = ctx["lh_1m"]
    ll_1m = ctx["ll_1m"]
    n4 = len(ts_4h_close)
    n1 = len(ts_1m_sec)

    trades: list[dict[str, Any]] = []
    stats = {"candidates": 0, "broken": 0, "filled": 0, "volz_braked": 0, "custom_vetoed": 0}
    next_free_sec = 0

    for t in range(70, n4 - 2):
        t_close_sec = int(ts_4h_close[t])
        if t_close_sec < next_free_sec:
            continue
        d_val = int(cand_dir_4h[t])
        if d_val == 0:
            continue
        sa_v = float(h4_sa[t])
        if not np.isfinite(sa_v) or (float(d_val) * sa_v <= 0.0):
            continue

        stats["candidates"] += 1
        i0 = int(np.searchsorted(ts_1m_sec, t_close_sec, side="left"))
        i_brk_lim = int(np.searchsorted(ts_1m_sec, t_close_sec + 86400, side="left"))
        if i0 >= n1 or i_brk_lim <= i0:
            continue

        res_tr = simulate_trail_retrace_1m(
            lh_1m, ll_1m, lo_1m,
            float(l_rev_4h[t]), float(atr_4h[t]), d_val,
            delta_conf, d_trail, i0, i_brk_lim, max_ret_bars=1440,
        )
        if not res_tr["broken"]:
            continue
        stats["broken"] += 1
        if not res_tr["filled"]:
            continue
        stats["filled"] += 1

        u_fill = int(res_tr["u_fill"])
        ent_sec = int(ts_1m_sec[u_fill]) + 60
        h1_fill = int(np.searchsorted(ts_1h_close, ent_sec, side="right")) - 1
        if h1_fill < 0:
            continue

        vz_fill = float(h1_vol_z[h1_fill])
        if np.isfinite(vz_fill) and vz_fill > 0.50:
            stats["volz_braked"] += 1
            next_free_sec = ent_sec + 14400
            continue

        if entry_veto_fn is not None and entry_veto_fn(h1_fill, d_val):
            stats["custom_vetoed"] += 1
            next_free_sec = ent_sec + 14400
            continue

        p_ent = float(np.exp(res_tr["px_fill"]))
        ext_log = float(res_tr["px_fill"])
        entry_atr = float(atr_4h[t])
        t0_sec = int(ctx["ts_4h_open"][t])

        ex_sec = 0
        p_ex = 0.0
        reason = "eod_flat"
        t_start_4h = max(t + 1, int(np.searchsorted(ts_4h_close, ent_sec, side="right")) - 1)
        for k4 in range(t_start_4h, n4 - 1):
            b_start = max(ent_sec, int(ctx["ts_4h_open"][k4]))
            b_end = int(ts_4h_close[k4])
            if b_end > b_start:
                stopped, s_sec, fill_px, ext_log = _scan_1m_chandelier_bar(
                    ts_1m_sec, o_1m, lh_1m, ll_1m, b_start, b_end, d_val, ext_log, k_chand, entry_atr
                )
                if stopped:
                    ex_sec = s_sec
                    p_ex = fill_px
                    reason = "1m_chand"
                    break
            if b_end >= ent_sec:
                sa_cur = float(h4_sa[k4])
                if np.isfinite(sa_cur) and (float(d_val) * sa_cur < 0.0):
                    i_ex = int(np.searchsorted(ts_1m_sec, b_end, side="left"))
                    if i_ex < n1:
                        ex_sec = b_end
                        p_ex = float(o_1m[i_ex])
                        reason = "4h_sa_flip"
                        break

        if ex_sec == 0:
            ex_sec = int(ts_1m_sec[-1]) + 60
            p_ex = float(np.exp(ctx["lc_1m"][-1]))
            reason = "eod_flat"

        trades.append(_make_trade(t0_sec, ent_sec, ex_sec, d_val, p_ent, p_ex, weight=1.0, reason=reason))
        next_free_sec = ex_sec

    return trades, stats


def _sim_donch_har_rv_with_veto(
    df_1d: pd.DataFrame,
    ctx: dict[str, Any],
    w_arr: np.ndarray,
    veto_fn: Callable[[int, int, int], bool] | None = None,
) -> list[dict[str, Any]]:
    """D55/D20 + 1m Chandelier 4.5 + HAR-RV weight with optional entry veto."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    lh = np.log(df_1d["high"].to_numpy(dtype=float))
    ll = np.log(df_1d["low"].to_numpy(dtype=float))
    lc = np.log(c)
    atr20 = exp181.calc_log_atr(lh, ll, lc, 20)
    hi_in = pd.Series(lh).rolling(55).max().shift(1).to_numpy(dtype=float)
    lo_in = pd.Series(ll).rolling(55).min().shift(1).to_numpy(dtype=float)
    hi_out = pd.Series(lh).rolling(20).max().shift(1).to_numpy(dtype=float)
    lo_out = pd.Series(ll).rolling(20).min().shift(1).to_numpy(dtype=float)
    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))

    ts_1m_sec = ctx["ts_1m_sec"]
    o_1m = ctx["o_1m"]
    lh_1m = ctx["lh_1m"]
    ll_1m = ctx["ll_1m"]

    trades: list[dict[str, Any]] = []
    pos = 0
    p_ent = 0.0
    ent_sec = 0
    t0_sec = 0
    ent_w = 1.0
    entry_atr = 0.0
    ext_log = 0.0

    for t in range(56, len(df_1d) - 1):
        cur_day_start = int(ts_sec[t])
        cur_day_end = cur_day_start + 86400
        if pos != 0:
            stopped, ex_s, fill_px, ext_log = _scan_1m_chandelier_bar(
                ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, cur_day_start), cur_day_end, pos, ext_log, 4.5, entry_atr
            )
            if stopped:
                trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_chand"))
                pos = 0

        px = float(o[t + 1])
        next_open = int(ts_sec[t + 1])
        if pos == 1:
            ex = np.isfinite(lo_out[t]) and lc[t] < lo_out[t]
            fl = np.isfinite(lo_in[t]) and lc[t] < lo_in[t]
            if ex or fl:
                trades.append(_make_trade(t0_sec, ent_sec, next_open, 1, p_ent, px, weight=ent_w, reason="donch_flip" if fl else "donch_out"))
                pos = 0
                if fl and np.isfinite(atr20[t]) and (veto_fn is None or not veto_fn(t, next_open, -1)):
                    pos = -1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                    ent_w = float(w_arr[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))
                continue
        elif pos == -1:
            ex = np.isfinite(hi_out[t]) and lc[t] > hi_out[t]
            fl = np.isfinite(hi_in[t]) and lc[t] > hi_in[t]
            if ex or fl:
                trades.append(_make_trade(t0_sec, ent_sec, next_open, -1, p_ent, px, weight=ent_w, reason="donch_flip" if fl else "donch_out"))
                pos = 0
                if fl and np.isfinite(atr20[t]) and (veto_fn is None or not veto_fn(t, next_open, 1)):
                    pos = 1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                    ent_w = float(w_arr[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))
                continue

        if pos == 0 and np.isfinite(atr20[t]):
            if np.isfinite(hi_in[t]) and lc[t] > hi_in[t]:
                if veto_fn is None or not veto_fn(t, next_open, 1):
                    pos = 1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                    ent_w = float(w_arr[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))
            elif np.isfinite(lo_in[t]) and lc[t] < lo_in[t]:
                if veto_fn is None or not veto_fn(t, next_open, -1):
                    pos = -1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                    ent_w = float(w_arr[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))

    if pos != 0:
        last_start = int(ts_sec[-1])
        last_end = last_start + 86400
        stopped, ex_s, fill_px, _ = _scan_1m_chandelier_bar(
            ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, last_start), last_end, pos, ext_log, 4.5, entry_atr
        )
        if stopped:
            trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_chand"))
        else:
            trades.append(_make_trade(t0_sec, ent_sec, last_end, pos, p_ent, float(c[-1]), weight=ent_w, reason="eod_flat"))
    return trades


def _sim_tsmom_har_rv_with_veto(
    df_1d: pd.DataFrame,
    ctx: dict[str, Any],
    w_arr: np.ndarray,
    veto_fn: Callable[[int, int, int], bool] | None = None,
) -> list[dict[str, Any]]:
    """TSMOM [21,55,89] Deadzone + HAR-RV weight with optional entry veto."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    pyr = ctx["pyr_1d"]
    lc = pyr["lc"]
    s_lc = pd.Series(lc)
    atr20 = pyr["atr20"]
    mat = np.column_stack([np.sign(lc - s_lc.shift(h).to_numpy(dtype=float)) for h in (21, 55, 89)])
    score = np.where(np.all(np.isfinite(mat), axis=1), np.mean(mat, axis=1), np.nan)
    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))

    ts_1m_sec = ctx["ts_1m_sec"]
    o_1m = ctx["o_1m"]
    lh_1m = ctx["lh_1m"]
    ll_1m = ctx["ll_1m"]

    trades: list[dict[str, Any]] = []
    pos = 0
    p_ent = 0.0
    ent_sec = 0
    t0_sec = 0
    ent_w = 1.0

    for t in range(90, len(df_1d) - 1):
        cur_day_start = int(ts_sec[t])
        sc_t = score[t]
        if not np.isfinite(sc_t) or not np.isfinite(w_arr[t]):
            continue
        px = float(o[t + 1])
        next_open = int(ts_sec[t + 1])
        if pos == 1 and sc_t <= 0.0:
            trades.append(_make_trade(t0_sec, ent_sec, next_open, 1, p_ent, px, weight=ent_w, reason="cons_lost"))
            pos = 0
        elif pos == -1 and sc_t >= 0.0:
            trades.append(_make_trade(t0_sec, ent_sec, next_open, -1, p_ent, px, weight=ent_w, reason="cons_lost"))
            pos = 0

        if pos == 0 and np.isfinite(atr20[t]):
            want = 1 if sc_t >= 0.999 else (-1 if sc_t <= -0.999 else 0)
            if want != 0 and (veto_fn is None or not veto_fn(t, next_open, want)):
                pos = want; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                ent_w = float(w_arr[t])

    if pos != 0:
        last_end = int(ts_sec[-1]) + 86400
        trades.append(_make_trade(t0_sec, ent_sec, last_end, pos, p_ent, float(c[-1]), weight=ent_w, reason="eod_flat"))
    return trades


def _apply_delev_to_c1_trades(
    trades_c1: list[dict[str, Any]],
    cond_fn: Callable[[int, int, int], bool],
    mult: float = 0.50,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Multiply trade weights by `mult` at entry when `cond_fn(t0_sec, entry_sec, side)` holds."""
    out: list[dict[str, Any]] = []
    n_hit = 0
    for tr in trades_c1:
        side = 1 if tr["side"] == "long" else -1
        if cond_fn(int(tr["t0_sec"]), int(tr["entry_sec"]), side):
            n_hit += 1
            w_new = float(tr["weight"]) * float(mult)
            raw_r = float(tr["gross_ret"])
            out.append({
                **tr,
                "weight": w_new,
                "net_ret_40": float(raw_r - FEE_40) * w_new,
                "net_ret_60": float(raw_r - FEE_60) * w_new,
                "reason": f"{tr['reason']}_delev",
            })
        else:
            out.append(dict(tr))
    return out, {"n_total": len(trades_c1), "n_delev": n_hit}


# ==============================================================================
# SECTION 4: FULL CS-08 SUITE + 2D SENSITIVITY PLATEAU
# ==============================================================================

def run_cs08_suite(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_plateau: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any], dict[str, Any], pd.DataFrame]:
    """Run baselines + fixed controls + scale-free CS-08 sleeves/portfolios + S2 diagnostic."""
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = compute_scalefree_extended_context(df_1h, df_1d, base_ctx)

    ts_1m_sec = base_ctx["ts_1m_sec"]
    o_1m = base_ctx["o_1m"]
    lh_1m = base_ctx["lh_1m"]
    ll_1m = base_ctx["ll_1m"]

    # Baselines (identical to exp181)
    tr_bm1 = sim_bm1_donchian(df_1d, 55, 20)
    tr_e3 = sim_cs2_consensus_hysteresis(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, "tsmom", vol_norm=False, k_trail=None)
    tr_a3 = sim_cs2_donch_log(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, n_in=55, n_out=20, k_trail=4.5, vol_norm=False)
    tr_s1 = _sim_tsmom_with_overlay(df_1d, base_ctx["pyr_1d"], ts_1m_sec, o_1m, lh_1m, ll_1m, overlay="shield_ch45", vol_cap125=False)
    tr_m2 = _build_blend_trades(tr_e3, tr_a3)

    tr_r3, st_r3 = sim_4h_swing_trail_sleeve_sf(base_ctx)
    tr_e3_har = exp181._sim_tsmom_har_rv(df_1d, base_ctx, base_ctx["w_har_1d"], use_shield=False)
    tr_a3_har = exp181._sim_donch_har_rv(df_1d, base_ctx, base_ctx["w_har_1d"])
    tr_c1 = _build_blend_trades(tr_e3_har, tr_a3_har)
    tr_p2 = exp181._combine_weighted_sleeves([("M2", tr_m2, 0.75), ("R3", tr_r3, 0.25)])
    tr_p3 = exp181._combine_weighted_sleeves([("C1", tr_c1, 0.40), ("S1", tr_s1, 0.35), ("R3", tr_r3, 0.25)])

    # Veto callbacks for Part 2 (4H R3 sleeves evaluated at h1_fill)
    pos_c1h = sf_ctx["pos_cont_1h"]
    slp_c1h = sf_ctx["slp_cont_1h"]
    pos_m1h = sf_ctx["pos_macro_1h"]
    slp_m1h = sf_ctx["slp_macro_1h"]
    pos_f1h = sf_ctx["pos_fast_1h"]
    sq_c1h = sf_ctx["sq_pct_cont_1h"]
    cliff_d = sf_ctx["sf_cliff_density"]
    f233_dev = sf_ctx["fix_sma233_dev"]
    f233_slp = sf_ctx["fix_sma233_slp21"]

    def veto_fix233(h1_idx: int, d_val: int) -> bool:
        dv = f233_dev[h1_idx]
        sl = f233_slp[h1_idx]
        return bool(np.isfinite(dv) and np.isfinite(sl) and (float(d_val) * dv < 0.0) and (float(d_val) * sl < 0.0))

    def veto_sf_cont(h1_idx: int, d_val: int, theta_pos: float = -0.25) -> bool:
        pc = pos_c1h[h1_idx]
        sc = slp_c1h[h1_idx]
        return bool(np.isfinite(pc) and np.isfinite(sc) and (float(d_val) * pc < theta_pos) and (float(d_val) * sc < 0.0))

    def veto_sf_macro(h1_idx: int, d_val: int) -> bool:
        pm = pos_m1h[h1_idx]
        sm = slp_m1h[h1_idx]
        pf = pos_f1h[h1_idx]
        return bool(
            np.isfinite(pm) and np.isfinite(sm) and np.isfinite(pf)
            and (float(d_val) * pm < 0.0) and (float(d_val) * sm < 0.0) and (float(d_val) * pf < 0.0)
        )

    def veto_sf_nocliff(h1_idx: int, d_val: int, cap: float = 0.25) -> bool:
        cd = cliff_d[h1_idx]
        return bool(np.isfinite(cd) and cd > cap)

    def veto_sf_cont_sq_exc(h1_idx: int, d_val: int) -> bool:
        sq = sq_c1h[h1_idx]
        if np.isfinite(sq) and sq < 0.25:
            return False
        return veto_sf_cont(h1_idx, d_val, theta_pos=-0.25)

    tr_r3_fix233, st_fix233 = sim_4h_swing_trail_sleeve_sf(base_ctx, entry_veto_fn=veto_fix233)
    tr_r3_cont, st_cont = sim_4h_swing_trail_sleeve_sf(base_ctx, entry_veto_fn=lambda i, d: veto_sf_cont(i, d, -0.25))
    tr_r3_macro, st_macro = sim_4h_swing_trail_sleeve_sf(base_ctx, entry_veto_fn=veto_sf_macro)
    tr_r3_nocliff, st_nocliff = sim_4h_swing_trail_sleeve_sf(base_ctx, entry_veto_fn=lambda i, d: veto_sf_nocliff(i, d, 0.25))
    tr_r3_sfanch, st_sfanch = sim_4h_swing_trail_sleeve_sf(
        base_ctx, cand_dir_override=sf_ctx["cand_dir_sf"], l_rev_override=sf_ctx["l_rev_sf"]
    )
    tr_r3_sfanch_cv, st_sfanch_cv = sim_4h_swing_trail_sleeve_sf(
        base_ctx, cand_dir_override=sf_ctx["cand_dir_sf"], l_rev_override=sf_ctx["l_rev_sf"],
        entry_veto_fn=veto_sf_cont_sq_exc,
    )

    # Part 3 (1D C1 Overextension Guards)
    ts_1d_open = sf_ctx["ts_1d_open"]
    ts_1h_close = sf_ctx["ts_1h_close"]
    pos_c1d = sf_ctx["pos_cont_1d"]
    f987_atr = sf_ctx["fix_d987_atr"]
    hi720 = sf_ctx["fix_hi720_1h"]
    lo720 = sf_ctx["fix_lo720_1h"]
    lc_1h = sf_ctx["lc_1h"]

    def _cond_fix987(t0_or_d_idx: int, ent_sec: int, side: int, is_d_idx: bool = False) -> bool:
        h1_idx = int(np.searchsorted(ts_1h_close, ent_sec, side="right")) - 1
        if h1_idx < 0:
            return False
        dv = f987_atr[h1_idx]
        hi = hi720[h1_idx]
        lo = lo720[h1_idx]
        if not (np.isfinite(dv) and np.isfinite(hi) and np.isfinite(lo) and hi > lo):
            return False
        pos720 = (lc_1h[h1_idx] - lo) / (hi - lo) if side == 1 else (hi - lc_1h[h1_idx]) / (hi - lo)
        return bool((float(side) * dv > 25.0) and (pos720 > 0.90))

    def _cond_sf_overext(t0_or_d_idx: int, ent_sec: int, side: int, is_d_idx: bool = False) -> bool:
        d_idx = t0_or_d_idx if is_d_idx else int(np.searchsorted(ts_1d_open, t0_or_d_idx, side="left"))
        h1_idx = int(np.searchsorted(ts_1h_close, ent_sec, side="right")) - 1
        if d_idx < 0 or d_idx >= len(pos_c1d) or h1_idx < 0:
            return False
        p1d = pos_c1d[d_idx]
        pm1 = pos_m1h[h1_idx]
        return bool(np.isfinite(p1d) and np.isfinite(pm1) and (float(side) * p1d > 1.15) and (float(side) * pm1 > 1.25))

    tr_c1_fix987, st_c1_fix987 = _apply_delev_to_c1_trades(
        tr_c1, lambda t0, es, sd: _cond_fix987(t0, es, sd, is_d_idx=False), mult=0.50
    )
    tr_c1_sf_delev, st_c1_sf_delev = _apply_delev_to_c1_trades(
        tr_c1, lambda t0, es, sd: _cond_sf_overext(t0, es, sd, is_d_idx=False), mult=0.50
    )

    veto_sf_1d = lambda d_idx, next_open, sd: _cond_sf_overext(d_idx, next_open, sd, is_d_idx=True)
    tr_e3_sf_veto = _sim_tsmom_har_rv_with_veto(df_1d, base_ctx, base_ctx["w_har_1d"], veto_fn=veto_sf_1d)
    tr_a3_sf_veto = _sim_donch_har_rv_with_veto(df_1d, base_ctx, base_ctx["w_har_1d"], veto_fn=veto_sf_1d)
    tr_c1_sf_veto = _build_blend_trades(tr_e3_sf_veto, tr_a3_sf_veto)

    # Part 4 (End-to-End Scale-Free Portfolios ONLY; zero Fix controls)
    tr_cs8_p1 = exp181._combine_weighted_sleeves([("C1", tr_c1, 0.40), ("S1", tr_s1, 0.35), ("R3_SFCont", tr_r3_cont, 0.25)])
    tr_cs8_p2 = exp181._combine_weighted_sleeves([("C1", tr_c1, 0.40), ("S1", tr_s1, 0.35), ("R3_SFAnch", tr_r3_sfanch_cv, 0.25)])
    tr_cs8_p3 = exp181._combine_weighted_sleeves([("C1_SFDelev", tr_c1_sf_delev, 0.40), ("S1", tr_s1, 0.35), ("R3_SFCont", tr_r3_cont, 0.25)])
    tr_cs8_p4 = exp181._combine_weighted_sleeves([("M2", tr_m2, 0.75), ("R3_SFCont", tr_r3_cont, 0.25)])

    res: dict[str, list[dict[str, Any]]] = {
        "BM1_1d_Donch_55_20": tr_bm1,
        "CS2_E3_TSMOM_Deadzone": tr_e3,
        "CS2_A3_D55_Hybrid_D20_Ch45": tr_a3,
        "CS3_S1_E3_PyrShield_Ch45": tr_s1,
        "CS3_M2_Blend_50E3_50A3": tr_m2,
        "CS6_R3_4HSwing_dc75_dt50_VolZBrake": tr_r3,
        "CS6_C1_M2_HarRv_VolSize": tr_c1,
        "CS6_P2_Blend_M2_75_R3_25": tr_p2,
        "CS6_P3_4Layer_Unified_C1_S1_R3": tr_p3,
        # CS-08 candidates & controls
        "CS8_R3_Fix233_Ctrl": tr_r3_fix233,
        "CS8_R3_SF_ContVeto": tr_r3_cont,
        "CS8_R3_SF_MacroVeto": tr_r3_macro,
        "CS8_R3_SF_NoCliff": tr_r3_nocliff,
        "CS8_R3_SF_Anchor": tr_r3_sfanch,
        "CS8_R3_SF_Anchor_ContVeto": tr_r3_sfanch_cv,
        "CS8_C1_Fix987_Ctrl": tr_c1_fix987,
        "CS8_C1_SF_OverextDelev": tr_c1_sf_delev,
        "CS8_C1_SF_OverextVeto": tr_c1_sf_veto,
        "CS8_P1_Unified_C1_S1_SFR3Cont": tr_cs8_p1,
        "CS8_P2_Unified_C1_S1_SFAnchor": tr_cs8_p2,
        "CS8_P3_Unified_SFDelev_S1_SFR3": tr_cs8_p3,
        "CS8_P4_Blend_M2_75_SFR3_25": tr_cs8_p4,
    }

    plateau_grid: list[dict[str, Any]] = []
    if include_plateau:
        for th in (-0.50, -0.25, 0.00, 0.25):
            for cc in (0.125, 0.25, 0.50, 1.00):
                def _grid_veto(h1_idx: int, d_val: int, _th=th, _cc=cc) -> bool:
                    if veto_sf_cont(h1_idx, d_val, theta_pos=_th):
                        return True
                    if _cc < 0.99 and veto_sf_nocliff(h1_idx, d_val, cap=_cc):
                        return True
                    return False
                tr_g, st_g = sim_4h_swing_trail_sleeve_sf(base_ctx, entry_veto_fn=_grid_veto)
                s40_g = _summarize_subset(tr_g, use_60bps=False)
                plateau_grid.append({
                    "theta_pos": th, "cliff_cap": cc,
                    "n": s40_g["n"], "wr": s40_g["wr"], "pf": s40_g["pf"], "tot40": s40_g["tot"],
                    "vetoed": st_g["custom_vetoed"],
                })

    ep_diag = detect_scalefree_wave2_episodes(sf_ctx)
    ablation = {
        "r3_stats": {
            "CS6_R3": st_r3, "Fix233": st_fix233, "SF_ContVeto": st_cont,
            "SF_MacroVeto": st_macro, "SF_NoCliff": st_nocliff,
            "SF_Anchor": st_sfanch, "SF_Anchor_ContVeto": st_sfanch_cv,
        },
        "c1_stats": {
            "Fix987_Delev": st_c1_fix987, "SF_OverextDelev": st_c1_sf_delev,
            "SF_OverextVeto_n": len(tr_c1_sf_veto),
        },
        "plateau_grid_4x4": plateau_grid,
    }
    return res, base_ctx, sf_ctx, {"ablation": ablation, "wave2": ep_diag}, df_1d


# ==============================================================================
# SECTION 5: MANDATORY PRE-RESULT CAUSALITY & DUAL LOG-SYMMETRY AUDITS
# ==============================================================================

def run_cs08_invariant_audits(df_1h: pd.DataFrame, df_1m: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    print("\n" + "=" * 116)
    print("PRE-RESULT INVARIANT AUDITS: 1) STRICT CAUSALITY  2) DUAL LOG-SYMMETRY (ALL 22 STRATEGIES + S2 EPISODES)")
    print("=" * 116)

    base_res, base_ctx, base_sf, diag_bundle, df_1d = run_cs08_suite(df_1h, df_1m, include_plateau=True)

    # 1. Causality shock >= 2024-06-01
    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())
    idx_pre_1h = np.asarray(base_sf["ts_1h_open"] < t_cut_sec)
    idx_pre_4h = np.asarray(base_ctx["ts_4h_open"] < t_cut_sec)

    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    pert_res, pert_ctx, pert_sf, _, _ = run_cs08_suite(df_1h_p, df_1m_p, include_plateau=False)

    max_caus_trade = 0.0
    for name in base_res:
        pre_a = [t for t in base_res[name] if t["exit_sec"] < t_cut_sec]
        pre_b = [t for t in pert_res[name] if t["exit_sec"] < t_cut_sec]
        assert len(pre_a) == len(pre_b), f"Causality count mismatch on {name}: {len(pre_a)} vs {len(pre_b)}"
        for ta, tb in zip(pre_a, pre_b):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] == tb["side"]
            diff = max(abs(ta["net_ret_40"] - tb["net_ret_40"]), abs(ta["weight"] - tb["weight"]), abs(ta["p_ent"] - tb["p_ent"]))
            max_caus_trade = max(max_caus_trade, diff)
            assert diff == 0.0, f"Causality leak on {name}: {diff}"

    feat_caus_diffs = {}
    for k in ("pos_cont_1h", "slp_cont_1h", "pos_macro_1h", "sq_pct_cont_1h", "sf_cliff_density"):
        d = float(np.nanmax(np.abs(base_sf[k][idx_pre_1h] - pert_sf[k][idx_pre_1h])))
        assert d == 0.0, f"Feature causality fail on {k}: {d}"
        feat_caus_diffs[k] = d
    for k in ("l_swing_up_sf", "l_swing_dn_sf", "slp_cont_4h"):
        d = float(np.nanmax(np.abs(base_sf[k][idx_pre_4h] - pert_sf[k][idx_pre_4h])))
        assert d == 0.0, f"4H anchor causality fail on {k}: {d}"
        feat_caus_diffs[k] = d

    # 2. Exact Dual Log-Symmetry
    p0 = float(df_1h["close"].iloc[0])
    log_c0_sq = 2.0 * float(np.log(p0))
    df_1h_inv = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_inv = invert_ohlc_log_dual(df_1m, p0=p0)
    inv_res, _, inv_sf, inv_diag, _ = run_cs08_suite(df_1h_inv, df_1m_inv, include_plateau=False)

    strat_sym: dict[str, Any] = {}
    cs8_names = [k for k in base_res if k.startswith("CS8_") or k == "CS6_P3_4Layer_Unified_C1_S1_R3"]
    for name in cs8_names:
        ta_list = base_res[name]
        tb_list = inv_res[name]
        assert len(ta_list) == len(tb_list), f"DualSym trade count mismatch on {name}: {len(ta_list)} vs {len(tb_list)}"
        max_w_diff = 0.0
        for ta, tb in zip(ta_list, tb_list):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"], (
                f"DualSym time mismatch on {name}: {ta} vs {tb}"
            )
            assert ta["side"] != tb["side"], f"DualSym side failed to invert on {name}"
            dw = abs(ta["weight"] - tb["weight"])
            max_w_diff = max(max_w_diff, dw)
            assert dw < 1e-10, f"DualSym weight mismatch on {name}: {dw}"
        strat_sym[name] = {"n": len(ta_list), "max_weight_diff": float(round(max_w_diff, 14)), "exact_flip": True}

    # Episode dual symmetry
    ep_sym_mismatch = 0
    for ep_k in ("s1", "s2_shallow", "s2_deep"):
        ea = diag_bundle["wave2"]["raw"][ep_k]
        eb = inv_diag["wave2"]["raw"][ep_k]
        if len(ea) != len(eb):
            ep_sym_mismatch += abs(len(ea) - len(eb)) + 1
        else:
            for a, b in zip(ea, eb):
                if a["t"] != b["t"] or a["d"] != -b["d"]:
                    ep_sym_mismatch += 1
    assert ep_sym_mismatch == 0, f"Wave2 episode dual-symmetry mismatch: {ep_sym_mismatch}"

    odd_errs = {
        k: float(np.nanmax(np.abs(base_sf[k] + inv_sf[k])))
        for k in ("pos_fast_1h", "pos_cont_1h", "pos_macro_1h", "slp_cont_1h", "sf_agree_cont_1h", "slp_cont_4h")
    }
    even_errs = {
        k: float(np.nanmax(np.abs(base_sf[k] - inv_sf[k])))
        for k in ("sq_pct_cont_1h", "exp_fast_1h", "sf_cliff_density", "sf_cliff_max_mag")
    }
    swing_err = float(np.nanmax(np.abs(base_sf["l_swing_up_sf"] + inv_sf["l_swing_dn_sf"] - log_c0_sq)))
    assert all(v < 1e-10 for v in odd_errs.values()), f"Odd err fail: {odd_errs}"
    assert all(v < 1e-10 for v in even_errs.values()), f"Even err fail: {even_errs}"
    assert swing_err < 1e-10, f"Swing mirror fail: {swing_err}"

    max_feat_sym = max([swing_err, *odd_errs.values(), *even_errs.values()])
    print(f"  [PASS] Strategy Causality (22/22 strategies < 2024-06-01): max_diff = {max_caus_trade:.2e}")
    print(f"  [PASS] Dual Log-Symmetry ({len(cs8_names)}/{len(cs8_names)} strategies exact flip, 0 mismatches)")
    print(f"  [PASS] Wave-2 Episodes & Scale-Free Tensors: ep_mismatch={ep_sym_mismatch}, max_feat_err={max_feat_sym:.2e} ({time.time()-t0:.1f}s)")

    audit = {
        "strategy_causality_max_diff": float(max_caus_trade),
        "feature_causality_max_diff": float(max(feat_caus_diffs.values())),
        "episode_mirror_mismatch": int(ep_sym_mismatch),
        "feature_dual_sym_max_err": float(max_feat_sym),
        "odd_feature_errs": odd_errs,
        "even_feature_errs": even_errs,
        "swing_mirror_err": swing_err,
        "strategy_dual_symmetry": strat_sym,
    }
    return audit, {"res": base_res, "ctx": base_ctx, "sf_ctx": base_sf, "diag": diag_bundle, "df_1d": df_1d}


# ==============================================================================
# SECTION 6: PLOTTING (3 AUDITABLE FIGURES)
# ==============================================================================

def _plot_cs08_figures(
    df_1h: pd.DataFrame,
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    diag_bundle: dict[str, Any],
    sf_ctx: dict[str, Any],
    block_bounds: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({"font.size": 9.0, "axes.edgecolor": "#444444"})
    w2 = diag_bundle["wave2"]["summary"]
    abl = diag_bundle["ablation"]

    # --- Fig 1: Wave-2 Shallow vs Deep + 4H Reversal SF vs Fix233 + 1D Guard SF vs Fix987 ---
    fig1 = plt.figure(figsize=(20, 6.8), dpi=150)
    gs1 = gridspec.GridSpec(1, 3, figure=fig1, wspace=0.25)

    ax1 = fig1.add_subplot(gs1[0, 0])
    w2_keys = [
        ("S1\nScaleFree", "S1_ScaleFree_All"),
        ("S2 Deep\n(pf<=-1.25)", "S2_Deep_SF_All"),
        ("S2 Shallow\nAll", "S2_Shallow_All"),
        ("S2 Shallow\nCalm(<=0.125)", "S2_Shallow_Calm_cd_le_0125"),
        ("S2 Shallow\nTurb(>0.125)", "S2_Shallow_Turb_cd_gt_0125"),
        ("S2 Shallow\nUltraSq", "S2_Shallow_UltraSqueeze"),
    ]
    x1 = np.arange(len(w2_keys))
    r7 = [w2[k]["ret_7d_mean_atr"] or 0.0 for _, k in w2_keys]
    r14 = [w2[k]["ret_14d_mean_atr"] or 0.0 for _, k in w2_keys]
    ns1 = [w2[k]["n"] for _, k in w2_keys]
    ax1.bar(x1 - 0.18, r7, width=0.35, color="#4c72b0", label="7d Mean ATR")
    ax1.bar(x1 + 0.18, r14, width=0.35, color="#dd8452", label="14d Mean ATR")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xticks(x1)
    sh_lbls = [
        "S1\nScaleFree",
        "S2 Deep\n(pf<=-1.25)",
        "S2 Shallow\nAll",
        "S2 Shallow\nCalm<=0.125",
        "S2 Shallow\nTurb>0.125",
        "S2 Shallow\nUltraSq",
    ]
    ax1.set_xticklabels([f"{lbl}\n(n={n_v})" for lbl, n_v in zip(sh_lbls, ns1)], fontsize=7.4)
    ax1.set_ylabel("Mean Forward Return (ATR)")
    ax1.set_title("A. Scale-Free S1 vs S2_Shallow vs S2_Deep (CS-07 Follow-up)", fontweight="bold")
    ymax1 = max(max(r7 + r14) + 1.0, 2.0)
    ymin1 = min(min(r7 + r14) - 0.8, -1.5)
    ax1.set_ylim(ymin1, ymax1)
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.25)

    ax2 = fig1.add_subplot(gs1[0, 1])
    r3_keys = [
        ("CS6_R3\nBase", "CS6_R3_4HSwing_dc75_dt50_VolZBrake"),
        ("Fix233\nCtrl", "CS8_R3_Fix233_Ctrl"),
        ("SF\nContVeto", "CS8_R3_SF_ContVeto"),
        ("SF\nMacroVeto", "CS8_R3_SF_MacroVeto"),
        ("SF\nNoCliff", "CS8_R3_SF_NoCliff"),
        ("SF\nAnchor", "CS8_R3_SF_Anchor"),
        ("SF Anch\n+Cont", "CS8_R3_SF_Anchor_ContVeto"),
    ]
    x2 = np.arange(len(r3_keys))
    t40_2 = [raw_metrics[k]["full_40bps"]["tot"] for _, k in r3_keys]
    mdd_2 = [raw_metrics[k]["mtm_mdd"] for _, k in r3_keys]
    pfs_2 = [raw_metrics[k]["full_40bps"]["pf"] for _, k in r3_keys]
    cols2 = ["#17becf", "#999999", "#2ca02c", "#1f77b4", "#8c564b", "#ff7f0e", "#d62728"]
    ax2.bar(x2 - 0.18, t40_2, width=0.35, color=cols2, label="Tot40% (Net)")
    ax2.bar(x2 + 0.18, mdd_2, width=0.35, color="#c44e52", alpha=0.65, label="1m MaxDD%")
    for i, pf_v in enumerate(pfs_2):
        ax2.text(x2[i] - 0.18, max(t40_2[i], 0) + 2.5, f"PF\n{pf_v:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{lbl}\n(N={raw_metrics[k]['full_40bps']['n']})" for lbl, k in r3_keys], fontsize=7.6)
    ax2.set_ylim(min(mdd_2) - 12.0, max(t40_2) + 22.0)
    ax2.set_ylabel("Percent (%)")
    ax2.set_title("B. 4H Reversal Sleeve: Scale-Free Evolution vs Fix233 Control", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(alpha=0.25)

    ax3 = fig1.add_subplot(gs1[0, 2])
    c1_keys = [
        ("CS6_C1\nBase", "CS6_C1_M2_HarRv_VolSize"),
        ("Fix987\nCtrl", "CS8_C1_Fix987_Ctrl"),
        ("SF Overext\n0.5x Delev", "CS8_C1_SF_OverextDelev"),
        ("SF Overext\nHard Veto", "CS8_C1_SF_OverextVeto"),
    ]
    x3 = np.arange(len(c1_keys))
    t40_3 = [raw_metrics[k]["full_40bps"]["tot"] for _, k in c1_keys]
    cal_3 = [raw_metrics[k]["mtm_calmar"] for _, k in c1_keys]
    bars3 = ax3.bar(x3, t40_3, width=0.48, color=["#1f77b4", "#999999", "#2ca02c", "#d62728"])
    for i, (b, cal_v) in enumerate(zip(bars3, cal_3)):
        mdd_v = raw_metrics[c1_keys[i][1]]["mtm_mdd"]
        ax3.text(b.get_x() + b.get_width() / 2, t40_3[i] + 7.0, f"Cal {cal_v:.2f}\nDD {mdd_v:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([f"{lbl}\n(N={raw_metrics[k]['full_40bps']['n']})" for lbl, k in c1_keys], fontsize=8.2)
    ax3.set_ylim(0.0, max(t40_3) + 60.0)
    ax3.set_ylabel("Total Net Return 40bps (%)")
    ax3.set_title("C. 1D Core SF-H1 Overextension Guard vs Fix987", fontweight="bold")
    ax3.grid(alpha=0.25)

    fig1.savefig(PLOTS_DIR / "obs_cs08_scalefree_vs_fixed_and_shallow_wave2.png", bbox_inches="tight")
    plt.close(fig1)

    # --- Fig 2: Unified Portfolio Equity + 2D Sensitivity Plateau + Block Consistency ---
    dt_1m = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = np.arange(0, len(dt_1m), 60)
    if sl[-1] != len(dt_1m) - 1:
        sl = np.append(sl, len(dt_1m) - 1)
    dt_ds = dt_1m[sl]

    fig2 = plt.figure(figsize=(21, 12.5), dpi=150)
    gs2 = gridspec.GridSpec(2, 2, figure=fig2, hspace=0.33, wspace=0.40)
    ax_eq = fig2.add_subplot(gs2[0, :])
    palette = {
        "BM1_1d_Donch_55_20": ("#222222", "--", 1.7),
        "CS3_M2_Blend_50E3_50A3": ("#e377c2", "-", 2.0),
        "CS6_P2_Blend_M2_75_R3_25": ("#9467bd", "-.", 1.9),
        "CS6_P3_4Layer_Unified_C1_S1_R3": ("#1f77b4", "-", 2.3),
        "CS8_P1_Unified_C1_S1_SFR3Cont": ("#2ca02c", "-", 2.4),
        "CS8_P2_Unified_C1_S1_SFAnchor": ("#ff7f0e", "-", 2.0),
        "CS8_P3_Unified_SFDelev_S1_SFR3": ("#d62728", "--", 2.2),
        "CS8_P4_Blend_M2_75_SFR3_25": ("#17becf", ":", 2.0),
    }
    for nm, (col, ls, lw) in palette.items():
        rm = raw_metrics[nm]
        ax_eq.plot(
            dt_ds, all_eq_1m[nm][sl], color=col, ls=ls, lw=lw,
            label=f"{nm} (Tot {rm['full_40bps']['tot']:+.1f}%, DD {rm['mtm_mdd']:+.1f}%, Cal {rm['mtm_calmar']:.2f})",
        )
    ax_eq.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax_eq.set_ylim(-40.0, 560.0)
    ax_eq.set_title("A. CS-08 (#186) Full 75M Additive 1m MTM Equity: CS6 Anchors vs Scale-Free CS8 Portfolios (40bps)", fontweight="bold")
    ax_eq.set_ylabel("Cumulative Net PnL (%)")
    ax_eq.legend(loc="upper left", fontsize=8.0, ncol=2)
    ax_eq.grid(alpha=0.25)

    ax_pl = fig2.add_subplot(gs2[1, 0])
    grid_rows = abl["plateau_grid_4x4"]
    thetas = sorted({g["theta_pos"] for g in grid_rows})
    caps = sorted({g["cliff_cap"] for g in grid_rows})
    gmat = np.zeros((len(thetas), len(caps)), dtype=float)
    pfmat = np.zeros((len(thetas), len(caps)), dtype=float)
    nmat = np.zeros((len(thetas), len(caps)), dtype=int)
    for g in grid_rows:
        r_i = thetas.index(g["theta_pos"])
        c_i = caps.index(g["cliff_cap"])
        gmat[r_i, c_i] = g["tot40"]
        pfmat[r_i, c_i] = g["pf"]
        nmat[r_i, c_i] = g["n"]
    im_pl = ax_pl.imshow(gmat, cmap="RdYlGn", vmin=-30.0, vmax=65.0, aspect="auto")
    ax_pl.grid(False)
    ax_pl.set_xticks(range(len(caps)))
    ax_pl.set_xticklabels([("Off (1.00)" if c >= 0.99 else f"<= {c:.3g}") for c in caps], fontsize=8.5)
    ax_pl.set_yticks(range(len(thetas)))
    ax_pl.set_yticklabels([f"theta_pos < {th:+.2f}" for th in thetas], fontsize=8.5)
    for r_i in range(len(thetas)):
        for c_i in range(len(caps)):
            txt_col = "white" if gmat[r_i, c_i] < -15.0 else "black"
            ax_pl.text(c_i, r_i, f"{gmat[r_i, c_i]:+.1f}%\nPF {pfmat[r_i, c_i]:.2f}\n(N={nmat[r_i, c_i]})",
                       ha="center", va="center", fontsize=7.6, color=txt_col, fontweight="bold")
    fig2.colorbar(im_pl, ax=ax_pl, label="CS8_R3 Tot40% (Base CS6_R3 = +40.1%)")
    ax_pl.set_xlabel("Scale-Free Cliff Density Threshold (cliff_scales 55..1597)")
    ax_pl.set_title("B. 4H Sleeve 2D Sensitivity Plateau (theta_pos x cliff_cap)", fontweight="bold")

    ax_hm = fig2.add_subplot(gs2[1, 1])
    hm_items = [
        ("CS3_M2", "CS3_M2_Blend_50E3_50A3"),
        ("CS6_R3 (Base)", "CS6_R3_4HSwing_dc75_dt50_VolZBrake"),
        ("R3_Fix233_Ctrl", "CS8_R3_Fix233_Ctrl"),
        ("R3_SF_ContVeto", "CS8_R3_SF_ContVeto"),
        ("R3_SF_Anchor+C", "CS8_R3_SF_Anchor_ContVeto"),
        ("CS6_P3 (Ref)", "CS6_P3_4Layer_Unified_C1_S1_R3"),
        ("CS8_P1 (SFCont)", "CS8_P1_Unified_C1_S1_SFR3Cont"),
        ("CS8_P3 (SFDelev)", "CS8_P3_Unified_SFDelev_S1_SFR3"),
    ]
    blk_ids = [b["id"] for b in block_bounds]
    hmat = np.array([[raw_metrics[nm]["blocks"][bid]["mtm_tot_40"] for bid in blk_ids] for _, nm in hm_items], dtype=float)
    im_hm = ax_hm.imshow(hmat, cmap="RdYlGn", vmin=-25.0, vmax=80.0, aspect="auto")
    ax_hm.grid(False)
    ax_hm.set_xticks(range(len(blk_ids)))
    ax_hm.set_xticklabels([b[:2] for b in blk_ids], fontsize=8.5)
    ax_hm.set_yticks(range(len(hm_items)))
    ax_hm.set_yticklabels([lbl for lbl, _ in hm_items], fontsize=8.2)
    for r_i in range(hmat.shape[0]):
        for c_i in range(hmat.shape[1]):
            t_col = "white" if (hmat[r_i, c_i] < -15.0 or hmat[r_i, c_i] > 68.0) else "black"
            ax_hm.text(c_i, r_i, f"{hmat[r_i, c_i]:+.1f}", ha="center", va="center", fontsize=7.6, color=t_col)
    fig2.colorbar(im_hm, ax=ax_hm, label="Block Net PnL 40bps (%)")
    ax_hm.set_title("C. Purged WF Block Consistency (B1..B6)", fontweight="bold")
    fig2.savefig(PLOTS_DIR / "obs_cs08_portfolio_scorecard_and_plateau.png", bbox_inches="tight")
    plt.close(fig2)

    # --- Fig 3: 4 Real Market BTCUSD Cases (Wave-2 Shallow Calm vs Deep/Turb & SF Overext vs R3 Knife Veto) ---
    fig3, axes3 = plt.subplots(2, 2, figsize=(19, 10.5), dpi=150)
    w2_raw = diag_bundle["wave2"]["raw"]
    sh_calm = [e for e in w2_raw["s2_shallow"] if np.isfinite(e["ret_14d"]) and e["cliff_d"] <= 0.125]
    dp_turb = [e for e in w2_raw["s2_deep"] if np.isfinite(e["ret_14d"]) and e["cliff_d"] > 0.125]

    sh_calm_best = max(sh_calm, key=lambda x: x["ret_14d"]) if sh_calm else w2_raw["s2_shallow"][0]
    sh_long_best = max([e for e in sh_calm if e["d"] == 1], key=lambda x: x["ret_14d"], default=sh_calm_best)
    sh_short_best = max([e for e in sh_calm if e["d"] == -1], key=lambda x: x["ret_14d"], default=sh_calm_best)
    dp_turb_worst = min(dp_turb, key=lambda x: x["ret_14d"]) if dp_turb else w2_raw["s2_deep"][0]

    # Pick concrete examples for SF_ContVeto saving a knife loss vs Fix233
    ts_1h = df_1h.index
    case_specs = [
        (axes3[0, 0], sh_long_best, "Case 1 (Long S2_Shallow + Calm): Low Cliff & Positive 14d Launch", "#2ca02c"),
        (axes3[0, 1], sh_short_best, "Case 2 (Short S2_Shallow + Calm): Mirror Dual-Symmetric Expansion", "#1f77b4"),
        (axes3[1, 0], dp_turb_worst, "Case 3 (S2_Deep_SF + Cliff Turbulence): Deep Floor Break & Hangover", "#d62728"),
    ]
    for ax_c, ep, ttl, col in case_specs:
        tc = int(ep["t"])
        i_a = max(0, tc - 96)
        i_b = min(len(df_1h), tc + 337)
        sl_idx = ts_1h[i_a:i_b]
        cl_p = df_1h["close"].iloc[i_a:i_b].to_numpy(dtype=float)
        hi_p = df_1h["high"].iloc[i_a:i_b].to_numpy(dtype=float)
        lo_p = df_1h["low"].iloc[i_a:i_b].to_numpy(dtype=float)
        px_mid_21 = np.exp(sf_ctx["pyr_1h_ext"]["base_scales"][21]["mid_log"][i_a:i_b])
        px_mid_144 = np.exp(sf_ctx["pyr_1h_ext"]["base_scales"][144]["mid_log"][i_a:i_b])
        ax_c.fill_between(sl_idx, lo_p, hi_p, color="#cccccc", alpha=0.35)
        ax_c.plot(sl_idx, cl_p, color="#222222", lw=1.2, label="1H Close")
        ax_c.plot(sl_idx, px_mid_21, color="#ff7f0e", lw=1.1, ls="--", label="1H Mid(21)")
        ax_c.plot(sl_idx, px_mid_144, color="#9467bd", lw=1.2, ls="-.", label="1H Mid(144)")
        ax_c.axvline(ts_1h[ep["t_s1"]], color="#888888", ls=":", lw=1.2, label="S1 Ignition")
        ax_c.axvline(ts_1h[tc], color=col, ls="-", lw=1.8, label=f"S2 ({ts_1h[tc].strftime('%Y-%m-%d %H:%M')})")
        ax_c.set_title(
            f"{ttl}\nCliffDen={ep['cliff_d']:.2f} | pos_cont={ep['pos_cont']:+.2f} | 7d={ep['ret_7d']:+.1f} ATR | 14d={ep['ret_14d']:+.1f} ATR",
            fontweight="bold", fontsize=9.0,
        )
        ax_c.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m-%d"))
        ax_c.legend(loc="best", fontsize=7.5)
        ax_c.grid(alpha=0.25)

    # Panel 4: Multi-scale continuum evolution around the worst cliff-hangover crash (1H pos_cont vs cliff_density)
    ax_p4 = axes3[1, 1]
    tc4 = int(dp_turb_worst["t"])
    i_a4 = max(0, tc4 - 168)
    i_b4 = min(len(df_1h), tc4 + 168)
    t_sub4 = ts_1h[i_a4:i_b4]
    l1 = ax_p4.plot(t_sub4, sf_ctx["pos_cont_1h"][i_a4:i_b4], color="#1f77b4", lw=1.5, label="1H pos_cont (13-scale)")
    l2 = ax_p4.plot(t_sub4, sf_ctx["pos_macro_1h"][i_a4:i_b4], color="#9467bd", lw=1.4, ls="--", label="1H pos_macro")
    ax_p4.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax_p4.axvline(ts_1h[tc4], color="#d62728", lw=1.6)
    ax_p4.set_ylabel("Dimensionless BB Position (sigma)")
    ax_p4_r = ax_p4.twinx()
    l3 = ax_p4_r.plot(t_sub4, sf_ctx["sf_cliff_density"][i_a4:i_b4], color="#d62728", lw=1.4, alpha=0.8, label="sf_cliff_density (55..1597)")
    ax_p4_r.set_ylabel("Multi-Scale Cliff Density [0,1]", color="#d62728")
    ax_p4_r.set_ylim(-0.05, 1.05)
    lns = l1 + l2 + l3
    ax_p4.legend(lns, [l.get_label() for l in lns], loc="upper right", fontsize=7.8)
    ax_p4.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax_p4.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m-%d"))
    ax_p4.set_title("Case 4 Anatomy: Multi-Scale Continuum Breakdown & Cliff Density Hangover", fontweight="bold", fontsize=9.0)
    ax_p4.grid(alpha=0.25)

    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs08_real_market_cases_scalefree.png", bbox_inches="tight")
    plt.close(fig3)


# ==============================================================================
# SECTION 7: MAIN ENTRYPOINT & VERIFICATION
# ==============================================================================

def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()

    audit, bundle = run_cs08_invariant_audits(df_1h, df_1m)
    res = bundle["res"]
    ctx = bundle["ctx"]
    sf_ctx = bundle["sf_ctx"]
    diag_bundle = bundle["diag"]
    df_1d = bundle["df_1d"]

    ts_1m_sec = ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)

    block_bounds = []
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    for b_id, s_str, e_str in WF_DEV_BLOCKS:
        s_ts = pd.Timestamp(f"{s_str} 00:00:00+00:00")
        e_ts = pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1)
        sub_1d = df_1d.loc[s_str:e_str]
        bh_pct = (float(sub_1d["close"].iloc[-1]) - float(sub_1d["open"].iloc[0])) / float(sub_1d["open"].iloc[0]) * 100.0
        block_bounds.append({
            "id": b_id, "start": s_str, "end": e_str,
            "s_sec": int((s_ts - epoch).total_seconds()),
            "e_sec": int((e_ts - epoch).total_seconds()),
            "btc_bh_pct": round(bh_pct, 2),
        })

    btc_full_bh = round((float(df_1d["close"].iloc[-1]) - float(df_1d["open"].iloc[0])) / float(df_1d["open"].iloc[0]) * 100.0, 2)
    purge_sec = int(WF_DEFAULT_PURGE_HOURS) * 3600

    all_eq_1m: dict[str, np.ndarray] = {}
    all_daily_rets: dict[str, pd.Series] = {}
    raw_metrics: dict[str, Any] = {}

    for name, tr_list in res.items():
        s40 = _summarize_subset(tr_list, use_60bps=False)
        s60 = _summarize_subset(tr_list, use_60bps=True)
        slg = _summarize_subset([t for t in tr_list if t["side"] == "long"], use_60bps=False)
        ssh = _summarize_subset([t for t in tr_list if t["side"] == "short"], use_60bps=False)

        eq_1m, mtm_mdd, peak_lev, term_mtm_adj, daily_r = _build_1m_mtm_and_daily(tr_list, ts_1m_sec, c_1m, df_1d.index)
        align_err = abs(term_mtm_adj - float(sum(float(t["net_ret_40"]) * 100.0 for t in tr_list)))
        assert align_err < 1e-4, f"1m MTM alignment error on {name}: {align_err}"
        mtm_calmar = round(s40["tot"] / abs(mtm_mdd), 2) if mtm_mdd < 0.0 else 0.0

        win_gross = [abs(t["gross_ret"]) for t in tr_list if t["net_ret_40"] > 0.0]
        med_win_mult = round((float(np.median(win_gross)) / FEE_40), 2) if win_gross else 0.0

        blocks_out = {}
        pos_blocks_cont = 0
        pos_blocks_purged = 0
        for blk in block_bounds:
            bid = blk["id"]
            sb_purged = [t for t in tr_list if t["entry_sec"] >= blk["s_sec"] + purge_sec and t["exit_sec"] <= blk["e_sec"]]
            d_sub = daily_r.loc[blk["start"]:blk["end"]]
            mtm_blk_tot = round(float(d_sub.sum()), 2)
            i0 = int(np.searchsorted(ts_1m_sec, blk["s_sec"], side="left"))
            i1 = int(np.searchsorted(ts_1m_sec, blk["e_sec"], side="left"))
            sub_eq = eq_1m[i0:i1] - (eq_1m[i0 - 1] if i0 > 0 else 0.0)
            pk_b = np.maximum.accumulate(np.concatenate([[0.0], sub_eq]))[1:]
            blk_mtm_mdd = round(float(np.min(np.concatenate([[0.0], sub_eq - pk_b]))), 2) if len(sub_eq) else 0.0
            sub_purg_40 = _summarize_subset(sb_purged, use_60bps=False)
            if mtm_blk_tot > 0.0:
                pos_blocks_cont += 1
            if sub_purg_40["tot"] > 0.0:
                pos_blocks_purged += 1
            blocks_out[bid] = {
                "mtm_tot_40": mtm_blk_tot, "mtm_mdd": blk_mtm_mdd,
                "purged_n": sub_purg_40["n"], "purged_pf": sub_purg_40["pf"], "purged_tot_40": sub_purg_40["tot"],
            }

        pval = _stationary_bootstrap_pvalue(daily_r.to_numpy(dtype=float))
        all_eq_1m[name] = eq_1m
        all_daily_rets[name] = daily_r
        raw_metrics[name] = {
            "full_40bps": s40, "full_60bps": s60,
            "mtm_mdd": round(mtm_mdd, 2), "mtm_calmar": mtm_calmar, "peak_lev": round(peak_lev, 2),
            "long_40bps": slg, "short_40bps": ssh, "med_win_friction_mult": med_win_mult,
            "pos_blocks_mtm": pos_blocks_cont, "pos_blocks_purged": pos_blocks_purged,
            "bootstrap_p": pval, "align_err": float(align_err), "blocks": blocks_out,
        }

    bm1_d = all_daily_rets["BM1_1d_Donch_55_20"]
    bm1_cal = raw_metrics["BM1_1d_Donch_55_20"]["mtm_calmar"]
    bm1_tot = raw_metrics["BM1_1d_Donch_55_20"]["full_40bps"]["tot"]
    m2_d = all_daily_rets["CS3_M2_Blend_50E3_50A3"]
    max_align_err = max(rm["align_err"] for rm in raw_metrics.values())

    print("\n" + "=" * 150)
    print(f"CS-08 (#186) PORTFOLIO SCORECARD (2020-01-01..2026-03-31 | BTC B&H: {btc_full_bh:+.2f}% | SPEC-EVAL-001 v1.0.0)")
    print("=" * 150)
    hdr = f"{'Strategy':35s} | {'N':>4} {'WR%':>6} {'PF':>5} {'Tot40%':>8} {'Tot60%':>8} {'1mDD%':>8} {'Calmar':>6} | {'Long%':>8} {'Shrt%':>8} | {'Blks':>4} {'Purg':>4} {'B5%':>7} {'B6%':>7} | {'pVal':>6} {'rBM1':>5} {'rM2':>5}"
    print(hdr)
    print("-" * len(hdr))
    for name, rm in raw_metrics.items():
        rm["corr_bm1"] = round(float(all_daily_rets[name].corr(bm1_d)), 2)
        rm["corr_m2"] = round(float(all_daily_rets[name].corr(m2_d)), 2)
        s40 = rm["full_40bps"]
        s60 = rm["full_60bps"]
        b5 = rm["blocks"]["B5_LowVol_Bull"]["mtm_tot_40"]
        b6 = rm["blocks"]["B6_Sharp_Bear"]["mtm_tot_40"]
        rm["gates"] = {
            "G1_positive_ev_60bps": bool(s40["ev"] > 0.0 and s60["ev"] > 0.0),
            "G3_wf_5plus_blocks_b5_b6": bool(rm["pos_blocks_mtm"] >= 5 and b5 > 0.0 and b6 > 0.0),
            "G4_beats_bm1_calmar": bool(rm["mtm_calmar"] > bm1_cal),
            "G4_beats_bm1_tot": bool(s40["tot"] > bm1_tot),
            "G5_med_win_ge_8x": bool(rm["med_win_friction_mult"] >= 8.0),
            "G5_bootstrap_p_lt_05": bool(rm["bootstrap_p"] < 0.05),
        }
        print(
            f"{name:35s} | {s40['n']:4d} {s40['wr']:5.1f}% {s40['pf']:5.2f} {s40['tot']:+7.2f}% {s60['tot']:+7.2f}% "
            f"{rm['mtm_mdd']:+7.2f}% {rm['mtm_calmar']:6.2f} | {rm['long_40bps']['tot']:+7.2f}% {rm['short_40bps']['tot']:+7.2f}% | "
            f" {rm['pos_blocks_mtm']}/6  {rm['pos_blocks_purged']}/6 {b5:+6.2f}% {b6:+6.2f}% | "
            f"{rm['bootstrap_p']:6.4f} {rm['corr_bm1']:+5.2f} {rm['corr_m2']:+5.2f}"
        )

    _plot_cs08_figures(df_1h, ts_1m_sec, all_eq_1m, raw_metrics, diag_bundle, sf_ctx, block_bounds)

    best_cs8 = max([k for k in raw_metrics if k.startswith("CS8_P")], key=lambda k: raw_metrics[k]["mtm_calmar"])
    best_tr = res[best_cs8]
    best_rm = raw_metrics[best_cs8]

    summary_payload = {
        "issue": 186,
        "experiment_id": "CS-08",
        "spec": "SPEC-EVAL-001 v1.0.0",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "best_cs8_portfolio": best_cs8,
        "cs6_p3_calmar": raw_metrics["CS6_P3_4Layer_Unified_C1_S1_R3"]["mtm_calmar"],
        "cs6_p3_tot40": raw_metrics["CS6_P3_4Layer_Unified_C1_S1_R3"]["full_40bps"]["tot"],
        "total_trades": int(best_rm["full_40bps"]["n"]),
        "friction_cost_applied": float(FEE_40),
        "gross_mean_return": round(float(np.mean([t["gross_ret"] for t in best_tr])), 6),
        "net_mean_return": round(float(np.mean([t["net_ret_40"] for t in best_tr])), 6),
        "win_rate": round(float(best_rm["full_40bps"]["wr"]) / 100.0, 4),
        "profit_factor": float(best_rm["full_40bps"]["pf"]),
        "max_drawdown": round(abs(float(best_rm["mtm_mdd"])) / 100.0, 4),
        "max_1m_mtm_align_err": float(max_align_err),
        "invariants": audit,
        "wave2_scalefree": diag_bundle["wave2"]["summary"],
        "ablation": diag_bundle["ablation"],
        "block_bounds": block_bounds,
        "strategies": raw_metrics,
        "runtime_sec": round(time.time() - t_all, 2),
    }
    metrics_path = EXP_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] EXP-186 (CS-08) completed in {time.time() - t_all:.1f}s -> {metrics_path}")
    print(json.dumps({
        "status": "OK",
        "issue": 186,
        "holdout_sealed_after": HOLDOUT_START,
        "best_cs8_portfolio": best_cs8,
        "cs8_best_calmar": best_rm["mtm_calmar"],
        "cs6_p3_calmar": raw_metrics["CS6_P3_4Layer_Unified_C1_S1_R3"]["mtm_calmar"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
