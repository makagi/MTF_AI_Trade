#!/usr/bin/env python3
"""CS-03 (#173): 5-Layer Recursive Pyramid Convolution & Gate 1-5 Core / Blend Archive.

Self-contained experiment script compliant with SPEC-EVAL-001 v1.0.0:
  - Purged Walk-Forward Development Universe: 2020-01-01 .. 2026-03-31 (6 blocks)
  - Final Holdout (>= 2026-04-01 00:00Z): 100% SEALED via `assert_holdout_sealed`
  - Uses `src.mtf_bb_field.compute_mtf_bb_pyramid` (`L0[9]->L4[1]`, timeframe-agnostic)
  - Pre-registered trials: N_trials = 9 new candidates + 3 verified anchors = 12 rows
  - Hard pre-result invariants: causality (`0.00e+00`), exact dual log-symmetry, 1m MTM align
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
PLOTS_DIR = EXP_DIR / "plots"
EXP171_RUN = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "171-cs02-mtf-bb-field-and-gate1to5-cores" / "run.py"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    HOLDOUT_START,
    WF_DEFAULT_PURGE_HOURS,
    WF_DEV_BLOCKS,
    WF_DEV_END,
    WF_DEV_START,
)
from src.mtf_bb_field import (
    DEFAULT_PYRAMID_SCALES,
    PYRAMID_CHANNELS,
    compute_entry_vol_weight,
    compute_mtf_bb_pyramid,
    invert_ohlc_log_dual,
)

_spec = importlib.util.spec_from_file_location("exp171_mod", str(EXP171_RUN))
assert _spec is not None and _spec.loader is not None
exp171 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp171)

FEE_40 = exp171.FEE_40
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

PYR_SCALES: tuple[int, ...] = DEFAULT_PYRAMID_SCALES
PYR_CHANNELS: tuple[str, ...] = PYRAMID_CHANNELS


# ==============================================================================
# SECTION 1: PRE-REGISTERED CS-03 STRATEGY SIMULATORS
# ==============================================================================

def _sim_pyramid_core(
    df_1d: pd.DataFrame,
    pyr: dict[str, Any],
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    variant: str,
    k_trail: float | None = 4.5,
) -> list[dict[str, Any]]:
    """Group 1: Pure Pyramid-Convolved MTF BB Field Cores (<= 3 conditions, exact mirror)."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    atr20 = pyr["atr20"]
    chs = pyr["channels"]

    c_pos = chs["pos"]["continuum"]
    c_slp = chs["slope_mid"]["continuum"]
    c_crv = chs["curv_mid"]["continuum"]
    r_pos = chs["pos"]["root"]
    r_slp = chs["slope_mid"]["root"]
    m_slp = chs["slope_mid"]["macro"]
    m_exp = chs["exp_rate"]["macro"]
    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))

    trades: list[dict[str, Any]] = []
    pos = 0
    p_ent = 0.0
    ent_sec = 0
    t0_sec = 0
    entry_atr = 0.0
    ext_log = 0.0

    for t in range(1, len(df_1d) - 1):
        cur_day_start = int(ts_sec[t])
        cur_day_end = cur_day_start + 86400

        if pos != 0 and k_trail is not None:
            stopped, ex_s, fill_px, ext_log = _scan_1m_chandelier_bar(
                ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, cur_day_start), cur_day_end, pos, ext_log, k_trail, entry_atr
            )
            if stopped:
                trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, reason="1m_chand"))
                pos = 0

        if not np.isfinite(atr20[t]):
            continue

        px = float(o[t + 1])
        next_open = int(ts_sec[t + 1])

        if variant == "P1":
            if not (np.isfinite(c_pos[t]) and np.isfinite(c_slp[t]) and np.isfinite(m_slp[t])):
                continue
            exit_metric = float(c_pos[t])
            long_sig = (c_pos[t] > 0.40) and (c_slp[t] > 0.0) and (m_slp[t] > 0.0)
            short_sig = (c_pos[t] < -0.40) and (c_slp[t] < 0.0) and (m_slp[t] < 0.0)
        elif variant in ("P2", "P3"):
            if not (np.isfinite(r_pos[t]) and np.isfinite(r_slp[t]) and np.isfinite(c_crv[t])):
                continue
            exit_metric = float(r_pos[t])
            long_sig = (r_pos[t] > 0.35) and (r_slp[t] > 0.0) and (c_crv[t] >= -0.02)
            short_sig = (r_pos[t] < -0.35) and (r_slp[t] < 0.0) and (c_crv[t] <= 0.02)
        elif variant == "P4":
            if not (np.isfinite(c_pos[t]) and np.isfinite(c_slp[t]) and np.isfinite(m_exp[t])):
                continue
            exit_metric = float(c_pos[t])
            long_sig = (c_pos[t] > 0.45) and (c_slp[t] > 0.0) and (m_exp[t] > 0.0)
            short_sig = (c_pos[t] < -0.45) and (c_slp[t] < 0.0) and (m_exp[t] > 0.0)
        else:
            raise ValueError(variant)

        if pos == 1 and exit_metric <= 0.0:
            trades.append(_make_trade(t0_sec, ent_sec, next_open, 1, p_ent, px, reason="pyr_pos_cross"))
            pos = 0
        elif pos == -1 and exit_metric >= 0.0:
            trades.append(_make_trade(t0_sec, ent_sec, next_open, -1, p_ent, px, reason="pyr_pos_cross"))
            pos = 0

        if pos == 0:
            if long_sig:
                pos = 1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                entry_atr = float(atr20[t]); ext_log = float(np.log(px))
            elif short_sig:
                pos = -1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                entry_atr = float(atr20[t]); ext_log = float(np.log(px))

    if pos != 0:
        last_start = int(ts_sec[-1])
        last_end = last_start + 86400
        stopped = False
        if k_trail is not None:
            stopped, ex_s, fill_px, _ = _scan_1m_chandelier_bar(
                ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, last_start), last_end, pos, ext_log, k_trail, entry_atr
            )
            if stopped:
                trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, reason="1m_chand"))
        if not stopped:
            trades.append(_make_trade(t0_sec, ent_sec, last_end, pos, p_ent, float(c[-1]), reason="eod_flat"))
    return trades


def _sim_tsmom_with_overlay(
    df_1d: pd.DataFrame,
    pyr: dict[str, Any],
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    overlay: str = "none",
    vol_cap125: bool = False,
) -> list[dict[str, Any]]:
    """TSMOM [21,55,89] Deadzone with causal Pyramid Shield / Shear Exit / VolNorm Cap 1.25."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    lc = pyr["lc"]
    s_lc = pd.Series(lc)
    atr20 = pyr["atr20"]

    w_vol = (
        compute_entry_vol_weight(lc, target_ann_vol=0.45, lookback=20, min_w=0.50, max_w=1.25)
        if vol_cap125
        else np.ones(len(lc), dtype=float)
    )

    mats = [np.sign(lc - s_lc.shift(h).to_numpy(dtype=float)) for h in (21, 55, 89)]
    mat = np.column_stack(mats)
    score = np.where(np.all(np.isfinite(mat), axis=1), np.mean(mat, axis=1), np.nan)
    c_crv = pyr["channels"]["curv_mid"]["continuum"]
    fast_pos = pyr["channels"]["pos"]["fast"]
    shear_crv = pyr["channels"]["curv_mid"]["shear"]
    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))

    trades: list[dict[str, Any]] = []
    pos = 0
    p_ent = 0.0
    ent_sec = 0
    t0_sec = 0
    ent_w = 1.0
    entry_atr = 0.0
    ext_log = 0.0

    def _update_extreme_only(start_s: int, end_s: int, side: int, cur_ext: float) -> float:
        i0 = int(np.searchsorted(ts_1m_sec, start_s, side="left"))
        i1 = int(np.searchsorted(ts_1m_sec, end_s, side="left"))
        if i0 >= i1:
            return cur_ext
        if side == 1:
            return max(cur_ext, float(np.max(lh_1m[i0:i1])))
        return min(cur_ext, float(np.min(ll_1m[i0:i1])))

    for t in range(90, len(df_1d) - 1):
        cur_day_start = int(ts_sec[t])
        cur_day_end = cur_day_start + 86400

        if pos != 0 and overlay == "shield_ch45":
            prev_crv = c_crv[t - 1]
            shield_active = np.isfinite(prev_crv) and (float(pos) * float(prev_crv) > 0.0)
            if shield_active:
                ext_log = _update_extreme_only(max(ent_sec, cur_day_start), cur_day_end, pos, ext_log)
            else:
                stopped, ex_s, fill_px, ext_log = _scan_1m_chandelier_bar(
                    ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, cur_day_start), cur_day_end, pos, ext_log, 4.5, entry_atr
                )
                if stopped:
                    trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_unshielded_chand"))
                    pos = 0

        sc_t = score[t]
        if not np.isfinite(sc_t) or not np.isfinite(w_vol[t]):
            continue

        px = float(o[t + 1])
        next_open = int(ts_sec[t + 1])
        if pos == 1 and sc_t <= 0.0:
            trades.append(_make_trade(t0_sec, ent_sec, next_open, 1, p_ent, px, weight=ent_w, reason="cons_lost"))
            pos = 0
        elif pos == -1 and sc_t >= 0.0:
            trades.append(_make_trade(t0_sec, ent_sec, next_open, -1, p_ent, px, weight=ent_w, reason="cons_lost"))
            pos = 0

        if pos != 0 and overlay == "shear_exhaust":
            if np.isfinite(fast_pos[t]) and np.isfinite(shear_crv[t]):
                if (float(pos) * float(fast_pos[t]) > 0.85) and (float(pos) * float(shear_crv[t]) < -0.10):
                    trades.append(_make_trade(t0_sec, ent_sec, next_open, pos, p_ent, px, weight=ent_w, reason="shear_exhaust"))
                    pos = 0

        if pos == 0 and np.isfinite(atr20[t]):
            if sc_t >= 0.999:
                pos = 1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                ent_w = float(w_vol[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))
            elif sc_t <= -0.999:
                pos = -1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                ent_w = float(w_vol[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))

    if pos != 0:
        last_start = int(ts_sec[-1])
        last_end = last_start + 86400
        stopped = False
        if overlay == "shield_ch45":
            prev_crv = c_crv[-2]
            if not (np.isfinite(prev_crv) and (float(pos) * float(prev_crv) > 0.0)):
                stopped, ex_s, fill_px, _ = _scan_1m_chandelier_bar(
                    ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, last_start), last_end, pos, ext_log, 4.5, entry_atr
                )
                if stopped:
                    trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_unshielded_chand"))
        if not stopped:
            trades.append(_make_trade(t0_sec, ent_sec, last_end, pos, p_ent, float(c[-1]), weight=ent_w, reason="eod_flat"))
    return trades


def _sim_a3_with_macro_confirm(
    df_1d: pd.DataFrame,
    pyr: dict[str, Any],
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
) -> list[dict[str, Any]]:
    """Group 2 (CS3_S3): D55/D20+Ch45 requiring `sig * Root_slope[t] > 0.0` at entry."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    lh = np.log(df_1d["high"].to_numpy(dtype=float))
    ll = np.log(df_1d["low"].to_numpy(dtype=float))
    lc = pyr["lc"]
    atr20 = pyr["atr20"]
    r_slp = pyr["channels"]["slope_mid"]["root"]

    hi_in = pd.Series(lh).rolling(55).max().shift(1).to_numpy(dtype=float)
    lo_in = pd.Series(ll).rolling(55).min().shift(1).to_numpy(dtype=float)
    hi_out = pd.Series(lh).rolling(20).max().shift(1).to_numpy(dtype=float)
    lo_out = pd.Series(ll).rolling(20).min().shift(1).to_numpy(dtype=float)
    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))

    trades: list[dict[str, Any]] = []
    pos = 0
    p_ent = 0.0
    ent_sec = 0
    t0_sec = 0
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
                trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, reason="1m_chand"))
                pos = 0

        if pos != 0:
            px_next = float(o[t + 1])
            next_open = int(ts_sec[t + 1])
            if pos == 1:
                ex = np.isfinite(lo_out[t]) and lc[t] < lo_out[t]
                fl = np.isfinite(lo_in[t]) and lc[t] < lo_in[t]
                if ex or fl:
                    trades.append(_make_trade(t0_sec, ent_sec, next_open, 1, p_ent, px_next, reason="donch_flip" if fl else "donch_out"))
                    pos = 0
                    if fl and np.isfinite(atr20[t]) and np.isfinite(r_slp[t]) and (-1.0 * float(r_slp[t]) > 0.0):
                        pos = -1; p_ent = px_next; ent_sec = next_open; t0_sec = cur_day_start
                        entry_atr = float(atr20[t]); ext_log = float(np.log(p_ent))
                    continue
            elif pos == -1:
                ex = np.isfinite(hi_out[t]) and lc[t] > hi_out[t]
                fl = np.isfinite(hi_in[t]) and lc[t] > hi_in[t]
                if ex or fl:
                    trades.append(_make_trade(t0_sec, ent_sec, next_open, -1, p_ent, px_next, reason="donch_flip" if fl else "donch_out"))
                    pos = 0
                    if fl and np.isfinite(atr20[t]) and np.isfinite(r_slp[t]) and (1.0 * float(r_slp[t]) > 0.0):
                        pos = 1; p_ent = px_next; ent_sec = next_open; t0_sec = cur_day_start
                        entry_atr = float(atr20[t]); ext_log = float(np.log(p_ent))
                    continue

        if pos == 0 and np.isfinite(atr20[t]) and np.isfinite(r_slp[t]):
            sig = 0
            if np.isfinite(hi_in[t]) and lc[t] > hi_in[t]:
                sig = 1
            elif np.isfinite(lo_in[t]) and lc[t] < lo_in[t]:
                sig = -1
            if sig != 0 and (float(sig) * float(r_slp[t]) > 0.0):
                pos = sig; ent_sec = int(ts_sec[t + 1]); t0_sec = cur_day_start
                p_ent = float(o[t + 1]); entry_atr = float(atr20[t]); ext_log = float(np.log(p_ent))

    if pos != 0:
        last_start = int(ts_sec[-1])
        last_end = last_start + 86400
        stopped, ex_s, fill_px, _ = _scan_1m_chandelier_bar(
            ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, last_start), last_end, pos, ext_log, 4.5, entry_atr
        )
        if stopped:
            trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, reason="1m_chand"))
        else:
            trades.append(_make_trade(t0_sec, ent_sec, last_end, pos, p_ent, float(c[-1]), reason="eod_flat"))
    return trades


def _build_blend_trades(tr_e3: list[dict[str, Any]], tr_a3: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Combine E3 and A3 at exact 0.50 weight each for clean joint 1m MTM accounting."""
    out: list[dict[str, Any]] = []
    for src_tag, lst in (("E3", tr_e3), ("A3", tr_a3)):
        for tr in lst:
            out.append({
                **tr,
                "weight": float(tr["weight"]) * 0.50,
                "net_ret_40": float(tr["net_ret_40"]) * 0.50,
                "net_ret_60": float(tr["net_ret_60"]) * 0.50,
                "reason": f"{src_tag}:{tr['reason']}",
            })
    out.sort(key=lambda x: (int(x["t0_sec"]), int(x["entry_sec"]), int(x["exit_sec"]), x["reason"]))
    return out


def run_cs03_suite(
    df_1d: pd.DataFrame, df_1m: pd.DataFrame
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], np.ndarray]:
    """Run 3 verified anchors + 9 pre-registered CS-03 pyramid & blend strategies."""
    ts_1m_sec = to_unix_sec(pd.DatetimeIndex(df_1m.index))
    o_1m = df_1m["open"].to_numpy(dtype=float)
    lh_1m = np.log(df_1m["high"].to_numpy(dtype=float))
    ll_1m = np.log(df_1m["low"].to_numpy(dtype=float))

    pyr = compute_mtf_bb_pyramid(df_1d, scales=PYR_SCALES)
    tr_bm1 = sim_bm1_donchian(df_1d, 55, 20)
    tr_e3 = sim_cs2_consensus_hysteresis(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, "tsmom", vol_norm=False, k_trail=None)
    tr_a3 = sim_cs2_donch_log(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, n_in=55, n_out=20, k_trail=4.5, vol_norm=False)

    res = {
        "BM1_1d_Donch_55_20": tr_bm1,
        "CS2_E3_TSMOM_Deadzone": tr_e3,
        "CS2_A3_D55_Hybrid_D20_Ch45": tr_a3,
        "CS3_P1_PyrCont_PosSlope_Core": _sim_pyramid_core(df_1d, pyr, ts_1m_sec, o_1m, lh_1m, ll_1m, "P1", k_trail=4.5),
        "CS3_P2_PyrRoot_Walk_Core": _sim_pyramid_core(df_1d, pyr, ts_1m_sec, o_1m, lh_1m, ll_1m, "P2", k_trail=None),
        "CS3_P3_PyrRoot_Walk_Ch45": _sim_pyramid_core(df_1d, pyr, ts_1m_sec, o_1m, lh_1m, ll_1m, "P3", k_trail=4.5),
        "CS3_P4_PyrCont_MacroExp_Core": _sim_pyramid_core(df_1d, pyr, ts_1m_sec, o_1m, lh_1m, ll_1m, "P4", k_trail=4.5),
        "CS3_S1_E3_PyrShield_Ch45": _sim_tsmom_with_overlay(df_1d, pyr, ts_1m_sec, o_1m, lh_1m, ll_1m, overlay="shield_ch45", vol_cap125=False),
        "CS3_S2_E3_ShearExhaust_Exit": _sim_tsmom_with_overlay(df_1d, pyr, ts_1m_sec, o_1m, lh_1m, ll_1m, overlay="shear_exhaust", vol_cap125=False),
        "CS3_S3_A3_PyrMacro_Confirm": _sim_a3_with_macro_confirm(df_1d, pyr, ts_1m_sec, o_1m, lh_1m, ll_1m),
        "CS3_M1_E3_VolNorm_Cap125": _sim_tsmom_with_overlay(df_1d, pyr, ts_1m_sec, o_1m, lh_1m, ll_1m, overlay="none", vol_cap125=True),
        "CS3_M2_Blend_50E3_50A3": _build_blend_trades(tr_e3, tr_a3),
    }
    return res, pyr, ts_1m_sec


# ==============================================================================
# SECTION 2: MANDATORY PRE-RESULT CAUSALITY & DUAL LOG-SYMMETRY AUDITS
# ==============================================================================

def run_cs03_invariant_audits(df_1h: pd.DataFrame, df_1m: pd.DataFrame) -> dict[str, Any]:
    """Assert strict causality and exact dual log-symmetry on all strategies & pyramid layers."""
    t0 = time.time()
    print("\n" + "=" * 116)
    print("PRE-RESULT INVARIANT AUDITS: 1) STRICT CAUSALITY  2) DUAL LOG-SYMMETRY (9 CS3 CORES + 5-LAYER PYRAMID)")
    print("=" * 116)

    df_1d = resample_1d(df_1h)
    base_res, base_pyr, _ = run_cs03_suite(df_1d, df_1m)

    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())
    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1d_p = resample_1d(df_1h_p)
    pert_res, pert_pyr, _ = run_cs03_suite(df_1d_p, df_1m_p)

    max_strat_caus = 0.0
    for name in base_res:
        pre_a = [t for t in base_res[name] if t["exit_sec"] < t_cut_sec]
        pre_b = [t for t in pert_res[name] if t["exit_sec"] < t_cut_sec]
        assert len(pre_a) == len(pre_b), f"Causality count mismatch on {name}: {len(pre_a)} vs {len(pre_b)}"
        for ta, tb in zip(pre_a, pre_b):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] == tb["side"]
            diff = max(abs(ta["net_ret_40"] - tb["net_ret_40"]), abs(ta["weight"] - tb["weight"]), abs(ta["p_ent"] - tb["p_ent"]))
            max_strat_caus = max(max_strat_caus, diff)
            assert diff == 0.0, f"Strategy causality leak on {name}: {diff}"

    pre_mask = np.asarray(df_1d.index < t_cut_ts)
    max_pyr_caus = 0.0
    for ch in PYR_CHANNELS:
        pa = base_pyr["channels"][ch]
        pb = pert_pyr["channels"][ch]
        for l_idx in range(5):
            a = pa["layers"][l_idx][pre_mask]
            b = pb["layers"][l_idx][pre_mask]
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            fin = np.isfinite(a)
            if np.any(fin):
                d = float(np.max(np.abs(a[fin] - b[fin])))
                max_pyr_caus = max(max_pyr_caus, d)
                assert d == 0.0, f"Pyramid layer L{l_idx} causality leak on {ch}: {d}"
        for vec_k in ("continuum", "root", "fast", "meso", "macro", "shear"):
            a = pa[vec_k][pre_mask]
            b = pb[vec_k][pre_mask]
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            fin = np.isfinite(a)
            if np.any(fin):
                d = float(np.max(np.abs(a[fin] - b[fin])))
                max_pyr_caus = max(max_pyr_caus, d)
                assert d == 0.0, f"Pyramid {vec_k} causality leak on {ch}: {d}"

    p0_anchor = float(df_1h["close"].iloc[0])
    df_1h_inv = invert_ohlc_log_dual(df_1h, p0=p0_anchor)
    df_1m_inv = invert_ohlc_log_dual(df_1m, p0=p0_anchor)
    df_1d_inv = resample_1d(df_1h_inv)
    inv_res, inv_pyr, _ = run_cs03_suite(df_1d_inv, df_1m_inv)

    cs3_names = [k for k in base_res if k.startswith("CS3_")]
    strat_sym: dict[str, Any] = {}
    for name in cs3_names:
        ta_list = base_res[name]
        tb_list = inv_res[name]
        assert len(ta_list) == len(tb_list), f"DualSym trade count mismatch on {name}: {len(ta_list)} vs {len(tb_list)}"
        max_w_diff = 0.0
        for ta, tb in zip(ta_list, tb_list):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] != tb["side"], f"DualSym side failed to invert on {name}"
            dw = abs(ta["weight"] - tb["weight"])
            max_w_diff = max(max_w_diff, dw)
            assert dw < 1e-10, f"DualSym weight mismatch on {name}: {dw}"
        strat_sym[name] = {"n": len(ta_list), "max_weight_diff": float(round(max_w_diff, 14)), "exact_flip": True}

    even_chs = ("width_norm", "sq_pct", "exp_rate")
    max_even_err = 0.0
    max_odd_err = 0.0
    for ch in PYR_CHANNELS:
        sgn = -1.0 if ch in even_chs else 1.0
        tol = 1e-10 if ch == "exp_rate" else 1e-11
        pa = base_pyr["channels"][ch]
        pb = inv_pyr["channels"][ch]
        for l_idx in range(5):
            a = pa["layers"][l_idx]
            b = pb["layers"][l_idx]
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            fin = np.isfinite(a)
            err = float(np.max(np.abs(b[fin] + sgn * a[fin])))
            if ch in even_chs:
                max_even_err = max(max_even_err, err)
            else:
                max_odd_err = max(max_odd_err, err)
            assert err < tol, f"Pyramid L{l_idx} sym violation {ch}: {err}"
        for vec_k in ("continuum", "root", "fast", "meso", "macro", "shear"):
            a = pa[vec_k]
            b = pb[vec_k]
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            fin = np.isfinite(a)
            err = float(np.max(np.abs(b[fin] + sgn * a[fin])))
            if ch in even_chs:
                max_even_err = max(max_even_err, err)
            else:
                max_odd_err = max(max_odd_err, err)
            assert err < tol, f"Pyramid {vec_k} sym violation {ch}: {err}"

    print(f"  [PASS] Strategy Causality (12/12 strategies < 2024-06-01): max_diff = {max_strat_caus:.2e}")
    print(f"  [PASS] Pyramid Causality (6 channels x L0..L4 + continuum/shear): max_diff = {max_pyr_caus:.2e}")
    print("  [PASS] Strategy Dual Log-Symmetry (9/9 CS3_* exact Long<->Short flip, 0 mismatches)")
    print(
        f"  [PASS] Pyramid Dual Log-Symmetry (L0..L4, Root, Cont, Fast, Meso, Macro, Shear): "
        f"even_err={max_even_err:.2e}, odd_err={max_odd_err:.2e} in {time.time() - t0:.1f}s"
    )
    return {
        "strategy_causality_max_diff": float(max_strat_caus),
        "pyramid_causality_max_diff": float(max_pyr_caus),
        "strategy_dual_symmetry": strat_sym,
        "pyramid_even_max_err": float(max_even_err),
        "pyramid_odd_max_err": float(max_odd_err),
    }


# ==============================================================================
# SECTION 3: PART B PYRAMID TABLES & 3 FIGURES
# ==============================================================================

def compute_part_b_pyramid_tables(pyr: dict[str, Any]) -> dict[str, Any]:
    """Compute Layer flatness plateau (L0..L4) and 5-state pyramid forward returns."""
    idx = pyr["index"]
    lc = pyr["lc"]
    atr20 = pyr["atr20"]
    chs = pyr["channels"]
    n = len(lc)

    fwd10 = np.full(n, np.nan, dtype=float)
    fwd20 = np.full(n, np.nan, dtype=float)
    vol_exp20 = np.full(n, np.nan, dtype=float)
    d1_ret = np.diff(lc, prepend=np.nan)
    for t in range(n - 20):
        fwd10[t] = (lc[t + 10] - lc[t]) * 100.0
        fwd20[t] = (lc[t + 20] - lc[t]) * 100.0
        rv20 = float(np.std(d1_ret[t + 1 : t + 21], ddof=1))
        if np.isfinite(atr20[t]) and atr20[t] > 1e-8:
            vol_exp20[t] = rv20 / float(atr20[t])

    b5_start = pd.Timestamp("2025-01-01 00:00:00+00:00")
    era_masks = {
        "Full_2020_2026": np.ones(n, dtype=bool),
        "B1_B4_2020_2024": np.asarray(idx < b5_start),
        "B5_B6_2025_2026": np.asarray(idx >= b5_start),
    }

    layer_keys = [
        ("L0_mean", 0, "mean"),
        ("L1_mean", 1, "mean"),
        ("L2_mean", 2, "mean"),
        ("L3_mean", 3, "mean"),
        ("L4_Root", 4, "root"),
        ("Continuum", None, "cont"),
    ]
    plateau_table: dict[str, dict[str, Any]] = {}
    for era_k, emask in era_masks.items():
        plateau_table[era_k] = {}
        for lbl, l_i, kind in layer_keys:
            if kind == "cont":
                p_arr = chs["pos"]["continuum"]
                s_arr = chs["slope_mid"]["continuum"]
            elif kind == "root":
                p_arr = chs["pos"]["root"]
                s_arr = chs["slope_mid"]["root"]
            else:
                assert l_i is not None
                p_arr = chs["pos"]["layer_means"][l_i]
                s_arr = chs["slope_mid"]["layer_means"][l_i]

            bull = emask & np.isfinite(fwd20) & np.isfinite(p_arr) & np.isfinite(s_arr) & (p_arr > 0.50) & (s_arr > 0.0)
            bear = emask & np.isfinite(fwd20) & np.isfinite(p_arr) & np.isfinite(s_arr) & (p_arr < -0.50) & (s_arr < 0.0)
            comb = bull | bear
            sgn = np.where(bull, 1.0, np.where(bear, -1.0, 0.0))
            if not np.any(comb):
                plateau_table[era_k][lbl] = {"n": 0}
                continue
            d10 = fwd10[comb] * sgn[comb]
            d20 = fwd20[comb] * sgn[comb]
            d20_b = fwd20[bull]
            d20_s = -fwd20[bear]
            plateau_table[era_k][lbl] = {
                "n": int(np.sum(comb)),
                "n_bull": int(np.sum(bull)),
                "n_bear": int(np.sum(bear)),
                "dir_10d_mean": round(float(np.mean(d10)), 2),
                "dir_20d_mean": round(float(np.mean(d20)), 2),
                "dir_20d_hit_pct": round(float(np.mean(d20 > 0.0) * 100.0), 1),
                "bull_20d_mean": round(float(np.mean(d20_b)), 2) if len(d20_b) else 0.0,
                "bear_20d_mean": round(float(np.mean(d20_s)), 2) if len(d20_s) else 0.0,
            }

    fast_pos = chs["pos"]["fast"]
    shear_crv = chs["curv_mid"]["shear"]
    fast_exp = chs["exp_rate"]["fast"]
    macro_exp = chs["exp_rate"]["macro"]
    root_slp = chs["slope_mid"]["root"]
    c_crv = chs["curv_mid"]["continuum"]
    root_pos = chs["pos"]["root"]

    valid_p = (
        np.isfinite(fast_pos) & np.isfinite(shear_crv) & np.isfinite(fast_exp)
        & np.isfinite(macro_exp) & np.isfinite(root_slp) & np.isfinite(c_crv)
        & np.isfinite(root_pos) & np.isfinite(fwd20)
    )
    state = np.full(n, "Other", dtype=object)
    pol = np.zeros(n, dtype=float)
    for t in range(n - 20):
        if not valid_p[t]:
            state[t] = "Warmup"
            continue
        fp = float(fast_pos[t]); sc = float(shear_crv[t])
        fe = float(fast_exp[t]); me = float(macro_exp[t])
        rs = float(root_slp[t]); cc = float(c_crv[t]); rp = float(root_pos[t])
        if abs(fp) > 0.85 and np.sign(fp) * sc < -0.10:
            state[t] = "P4_FastShear_Exhaustion"
            pol[t] = float(np.sign(fp))
        elif abs(fp) > 0.80 and fe > 0.0 and me <= 0.0:
            state[t] = "P5_LocalSpike_NoMacroExp"
            pol[t] = float(np.sign(fp))
        elif rs > 0.0 and fp < 0.0 and cc > 0.0:
            state[t] = "P1_MacroRespiration_Pullback"
            pol[t] = 1.0
        elif rs < 0.0 and fp > 0.0 and cc < 0.0:
            state[t] = "P2_MacroBear_Bounce"
            pol[t] = -1.0
        elif abs(rp) > 0.50 and np.sign(rp) * rs > 0.0 and me > 0.0:
            state[t] = "P3_Aligned_Pyramid_Walk"
            pol[t] = float(np.sign(rp))

    p_names = [
        "P1_MacroRespiration_Pullback",
        "P2_MacroBear_Bounce",
        "P3_Aligned_Pyramid_Walk",
        "P4_FastShear_Exhaustion",
        "P5_LocalSpike_NoMacroExp",
        "Other",
    ]
    p_stats: dict[str, dict[str, Any]] = {}
    for era_k, emask in era_masks.items():
        p_stats[era_k] = {}
        for pname in p_names:
            m = emask & (state == pname) & np.isfinite(fwd20)
            cnt = int(np.sum(m))
            if cnt == 0:
                p_stats[era_k][pname] = {"n": 0}
                continue
            r10 = fwd10[m]; r20 = fwd20[m]; p_arr = pol[m]
            s10 = np.where(p_arr != 0.0, r10 * p_arr, r10)
            s20 = np.where(p_arr != 0.0, r20 * p_arr, r20)
            p_stats[era_k][pname] = {
                "n": cnt,
                "raw_10d_mean": round(float(np.mean(r10)), 2),
                "raw_20d_mean": round(float(np.mean(r20)), 2),
                "dir_10d_mean": round(float(np.mean(s10)), 2),
                "dir_20d_mean": round(float(np.mean(s20)), 2),
                "dir_20d_hit_pct": round(float(np.mean(s20 > 0.0) * 100.0), 1),
                "vol_exp20_med": round(float(np.median(vol_exp20[m])), 2),
            }

    return {"layer_flatness_plateau": plateau_table, "pyramid_states_forward": p_stats}


def _plot_fig1_scorecard(
    out_path: Path,
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    block_bounds: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({"font.size": 9.3, "axes.edgecolor": "#444444"})
    fig = plt.figure(figsize=(21, 13), dpi=150)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.1], width_ratios=[1.15, 1.0], hspace=0.30, wspace=0.22)

    dt_1m = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = np.arange(0, len(dt_1m), 60)
    if sl[-1] != len(dt_1m) - 1:
        sl = np.append(sl, len(dt_1m) - 1)
    dt_ds = dt_1m[sl]

    anchors = ["BM1_1d_Donch_55_20", "CS2_E3_TSMOM_Deadzone", "CS2_A3_D55_Hybrid_D20_Ch45"]
    cs3_sorted = sorted([k for k in raw_metrics if k.startswith("CS3_")], key=lambda k: raw_metrics[k]["mtm_calmar"], reverse=True)
    show_curves = anchors + [k for k in cs3_sorted[:4]]
    if "CS3_M2_Blend_50E3_50A3" not in show_curves:
        show_curves.append("CS3_M2_Blend_50E3_50A3")

    palette = {
        "BM1_1d_Donch_55_20": ("#222222", "-", 2.0),
        "CS2_E3_TSMOM_Deadzone": ("#8c564b", "-", 2.2),
        "CS2_A3_D55_Hybrid_D20_Ch45": ("#2ca02c", "--", 1.8),
        "CS3_P1_PyrCont_PosSlope_Core": ("#1f77b4", "-.", 1.7),
        "CS3_P2_PyrRoot_Walk_Core": ("#17becf", ":", 1.8),
        "CS3_P3_PyrRoot_Walk_Ch45": ("#393b79", "-", 1.8),
        "CS3_P4_PyrCont_MacroExp_Core": ("#6baed6", "--", 1.7),
        "CS3_S1_E3_PyrShield_Ch45": ("#ff7f0e", "-", 2.0),
        "CS3_S2_E3_ShearExhaust_Exit": ("#9467bd", "-.", 2.0),
        "CS3_S3_A3_PyrMacro_Confirm": ("#637939", ":", 1.8),
        "CS3_M1_E3_VolNorm_Cap125": ("#d62728", "-", 2.2),
        "CS3_M2_Blend_50E3_50A3": ("#e377c2", "-", 2.3),
    }

    def _shade_blocks(ax: Any, x0_clip: pd.Timestamp | None = None) -> None:
        fills = ["#eef5ff", "#fff1f0", "#f0fff4", "#fff9e6", "#f4efff", "#ffe6e6"]
        for i, blk in enumerate(block_bounds):
            s = pd.Timestamp(f"{blk['start']} 00:00:00+00:00")
            e = pd.Timestamp(f"{blk['end']} 23:59:59+00:00")
            if x0_clip is not None and e < x0_clip:
                continue
            s_draw = max(s, x0_clip) if x0_clip is not None else s
            ax.axvspan(s_draw, e, color=fills[i % len(fills)], alpha=0.55, zorder=0)
            ax.text(
                s_draw + (e - s_draw) / 2, 0.03, blk["id"][:2], transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#333333",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#bbbbbb", alpha=0.82),
            )

    ax1 = fig.add_subplot(gs[0, 0])
    _shade_blocks(ax1)
    for name in show_curves:
        col, ls, lw = palette.get(name, ("#333333", "-", 1.6))
        rm = raw_metrics[name]
        ax1.plot(dt_ds, all_eq_1m[name][sl], color=col, ls=ls, lw=lw, label=f"{name} (Tot {rm['full_40bps']['tot']:+.0f}%, Cal {rm['mtm_calmar']:.2f})", zorder=3)
    ax1.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax1.set_title("A. Full 75M Additive 1m MTM Equity (2020-01..2026-03 | 40bps)", fontweight="bold", pad=10)
    ax1.set_ylabel("Cumulative Net PnL (%)")
    ax1.grid(alpha=0.25)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.legend(loc="upper left", fontsize=7.4, framealpha=0.90)

    ax2 = fig.add_subplot(gs[0, 1])
    bm1_cal = raw_metrics["BM1_1d_Donch_55_20"]["mtm_calmar"]
    e3_cal = raw_metrics["CS2_E3_TSMOM_Deadzone"]["mtm_calmar"]
    max_x = max(abs(raw_metrics[k]["mtm_mdd"]) for k in raw_metrics) * 1.12
    xs_ray = np.linspace(0, max_x, 100)
    for cal_v, ls_r, clr_r, lbl_r in [
        (bm1_cal, "--", "#d62728", f"BM1 Calmar {bm1_cal:.2f}"),
        (e3_cal, "-.", "#8c564b", f"E3 Calmar {e3_cal:.2f}"),
        (3.5, ":", "#2ca02c", "Calmar 3.50"),
    ]:
        ax2.plot(xs_ray, cal_v * xs_ray, ls=ls_r, lw=1.2, color=clr_r, alpha=0.85, label=lbl_r)

    manual_offsets = {
        "CS2_A3_D55_Hybrid_D20_Ch45": (-14, 16),
        "CS3_S3_A3_PyrMacro_Confirm": (-14, -18),
        "CS3_P2_PyrRoot_Walk_Core": (-12, 26),
        "CS3_S1_E3_PyrShield_Ch45": (-12, 36),
        "CS3_P3_PyrRoot_Walk_Ch45": (14, -10),
        "CS3_P1_PyrCont_PosSlope_Core": (14, -24),
        "CS3_P4_PyrCont_MacroExp_Core": (14, 0),
        "CS3_M2_Blend_50E3_50A3": (14, 12),
        "BM1_1d_Donch_55_20": (-14, 14),
        "CS2_E3_TSMOM_Deadzone": (12, -10),
        "CS3_S2_E3_ShearExhaust_Exit": (-14, 16),
        "CS3_M1_E3_VolNorm_Cap125": (-14, 10),
    }
    for nm, rm in raw_metrics.items():
        xv = abs(rm["mtm_mdd"])
        yv = rm["full_40bps"]["tot"]
        mk, sz = ("s", 95) if nm.startswith("BM") else (("^", 95) if nm.startswith("CS2_") else (("D", 90) if "_P" in nm else ("o", 90)))
        g_ok = (rm["mtm_calmar"] >= bm1_cal) and (rm["bootstrap_p"] < 0.05) and (rm["pos_blocks_mtm"] >= 5)
        fc = "#1b9e77" if g_ok else ("#377eb8" if rm["bootstrap_p"] < 0.05 else "#999999")
        ax2.scatter(xv, yv, s=sz, marker=mk, facecolor=fc, edgecolor="#111111", lw=1.0, zorder=5)
        short_nm = nm.replace("_1d_", "_").replace("CS3_", "").replace("CS2_", "").replace("_Core", "").replace("VolNorm", "VN")
        dx, dy = manual_offsets.get(nm, (10, 10))
        ax2.annotate(
            f"{short_nm} ({rm['mtm_calmar']:.2f})",
            (xv, yv), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, ha="left" if dx >= 0 else "right", va="center", color="#111111",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.7),
        )

    ax2.set_xlim(-22, max_x + 18)
    ax2.set_ylim(min(raw_metrics[k]["full_40bps"]["tot"] for k in raw_metrics) - 45, max(raw_metrics[k]["full_40bps"]["tot"] for k in raw_metrics) + 60)
    ax2.set_title("B. Gate 4 Frontier: 1m MTM MaxDD% vs Total Return (Green = Beats BM1 Calmar + p<0.05 + >=5/6 Blks)", fontweight="bold", pad=10)
    ax2.set_xlabel("|1m MTM Max Drawdown| (%)")
    ax2.set_ylabel("Full Net 40bps Total Return (%)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.9)

    ax3 = fig.add_subplot(gs[1, 0])
    ordered_names = list(raw_metrics.keys())
    blk_ids = [b["id"] for b in block_bounds]
    hm_vals = np.array([[raw_metrics[nm]["blocks"][bid]["mtm_tot_40"] for bid in blk_ids] for nm in ordered_names], dtype=float)
    im = ax3.imshow(hm_vals, aspect="auto", cmap="RdYlGn", vmin=-40.0, vmax=120.0)
    ax3.set_yticks(np.arange(len(ordered_names)))
    ax3.set_yticklabels([f"{n} [{raw_metrics[n]['pos_blocks_mtm']}/6, P:{raw_metrics[n]['pos_blocks_purged']}/6]" for n in ordered_names], fontsize=7.8)
    ax3.set_xticks(np.arange(len(blk_ids)))
    ax3.set_xticklabels([f"{b['id'][:2]}\n({b['btc_bh_pct']:+.0f}%)" for b in block_bounds], fontsize=8.2)
    for r in range(len(ordered_names)):
        for c_i in range(len(blk_ids)):
            v = hm_vals[r, c_i]
            txt_c = "#ffffff" if (v < -25.0 or v > 95.0) else "#111111"
            ax3.text(c_i, r, f"{v:+.1f}%", ha="center", va="center", fontsize=7.6, color=txt_c, fontweight="bold" if v > 0 else "normal")
    cbar3 = fig.colorbar(im, ax=ax3, fraction=0.032, pad=0.02)
    cbar3.set_label("Block Net 40bps MTM %", fontsize=8.2)
    ax3.set_title("C. 6-Block WF Net 40bps MTM Return (%) vs BTC B&H [MTM Blocks / Purged Blocks]", fontweight="bold", pad=10)

    ax4 = fig.add_subplot(gs[1, 1])
    z_start = pd.Timestamp("2024-03-01 00:00:00+00:00")
    z_mask = dt_ds >= z_start
    z_idx0 = int(np.searchsorted(ts_1m_sec, int(z_start.timestamp()), side="left"))
    _shade_blocks(ax4, x0_clip=z_start)
    for name in show_curves:
        col, ls, lw = palette.get(name, ("#333333", "-", 1.6))
        base0 = float(all_eq_1m[name][z_idx0 - 1]) if z_idx0 > 0 else 0.0
        rebased = all_eq_1m[name][sl][z_mask] - base0
        short_nm = name.replace("_1d_", "_").replace("CS3_", "").replace("CS2_", "")
        ax4.plot(dt_ds[z_mask], rebased, color=col, ls=ls, lw=lw, label=f"{short_nm} ({rebased[-1]:+.1f}%)", zorder=3)
    ax4.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax4.set_title("D. Recent 2-Year Battleground Zoom (B4–B6: 2024-03..2026-03, Rebased = 0%)", fontweight="bold", pad=10)
    ax4.set_ylabel("Rebased Cumulative Net PnL (%)")
    ax4.grid(alpha=0.25)
    ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax4.legend(loc="upper left", fontsize=7.4, framealpha=0.90)

    fig.suptitle("CS-03 Part A: Pyramid-Convolved MTF BB Cores, Respiration Shield & 50/50 Blend (SPEC-EVAL-001 v1.0.0)", fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_pyramid_anatomy(out_path: Path, pyr: dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 9.2})
    idx = pyr["index"]
    chs = pyr["channels"]
    w_start = pd.Timestamp("2024-04-01 00:00:00+00:00")
    mask = np.asarray(idx >= w_start)
    dt_w = idx[mask]
    close_w = pyr["close"][mask]

    fig = plt.figure(figsize=(21, 15.5), dpi=150)
    gs = gridspec.GridSpec(5, 1, figure=fig, height_ratios=[2.1, 1.3, 1.3, 1.3, 1.3], hspace=0.28)

    ax0 = fig.add_subplot(gs[0])
    for blbl, bs, be, bcol in [
        ("B4: Chop Bull", "2024-04-01", "2024-12-31", "#fff9e6"),
        ("B5: LowVol Bull", "2025-01-01", "2025-12-31", "#f4efff"),
        ("B6: Sharp Bear", "2026-01-01", "2026-03-31", "#ffe6e6"),
    ]:
        s_t = pd.Timestamp(f"{bs} 00:00:00+00:00")
        e_t = pd.Timestamp(f"{be} 23:59:59+00:00")
        ax0.axvspan(s_t, e_t, color=bcol, alpha=0.55, zorder=0)
        ax0.text(s_t + (e_t - s_t) / 2, 0.04, blbl, transform=ax0.get_xaxis_transform(), ha="center", va="bottom", fontsize=9.2, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#bbbbbb", alpha=0.88))

    ax0.plot(dt_w, close_w, color="#111111", lw=1.7, label="BTCUSD Daily Close (Log Scale)", zorder=4)
    ax0.plot(dt_w, pyr["base_scales"][21]["px_mid"][mask], color="#1f78b4", lw=1.1, ls="--", label="BB(21d) Mid")
    ax0.plot(dt_w, pyr["base_scales"][89]["px_mid"][mask], color="#6a51a3", lw=1.2, ls="-.", label="BB(89d) Mid")
    for c_date, c_lbl, c_off in [
        ("2024-07-29", "Case1 Chop\n24-07-29", (0, 24)),
        ("2024-11-06", "Case2 SqOpen\n24-11-06", (-24, 28)),
        ("2025-07-10", "Case3 Grind\n25-07-10", (0, 20)),
        ("2026-01-29", "Case4 Crash\n26-01-29", (-32, -26)),
    ]:
        c_i = int(np.searchsorted(dt_w, pd.Timestamp(f"{c_date} 00:00:00+00:00")))
        if 0 <= c_i < len(dt_w):
            px_v = float(close_w[c_i])
            ax0.scatter([dt_w[c_i]], [px_v], color="#d62728", s=55, zorder=6, edgecolor="white", lw=0.8)
            ax0.annotate(c_lbl, (dt_w[c_i], px_v), xytext=c_off, textcoords="offset points", fontsize=8.0, fontweight="bold", ha="center",
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#d62728", alpha=0.88), arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0))

    ax0.set_yscale("log")
    ax0.set_ylim(45000, 148000)
    ax0.set_yticks([50000, 70000, 90000, 110000, 130000])
    ax0.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"${int(x/1000)}k"))
    ax0.set_ylabel("USD (Log)")
    ax0.set_xlim(dt_w[0], dt_w[-1])
    ax0.grid(alpha=0.25)
    ax0.legend(loc="upper left", fontsize=8.2, ncol=3, framealpha=0.9)
    ax0.set_title("1. BTCUSD Daily Price & Macro Mid Anchors (2024-04..2026-03)", fontweight="bold", loc="left")
    ax0.tick_params(labelbottom=False)

    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    for k_v, col, lw, lbl in [
        ("fast", "#ff7f0e", 1.1, "Fast_pos (3-8d)"),
        ("meso", "#1f77b4", 1.5, "Meso_pos (8-55d)"),
        ("continuum", "#2ca02c", 1.8, "Continuum C_pos (L1-L4)"),
        ("root", "#111111", 2.0, "Root_pos (L4 Global)"),
    ]:
        ax1.plot(dt_w, chs["pos"][k_v][mask], color=col, lw=lw, label=lbl, alpha=0.9)
    ax1.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax1.axhline(0.40, color="#2ca02c", lw=0.7, ls="--", alpha=0.5)
    ax1.axhline(-0.40, color="#d62728", lw=0.7, ls="--", alpha=0.5)
    ax1.set_ylabel("Pos (σ)")
    ax1.set_title("2. Hierarchical Band Position Tensor: Fast (3-8d) -> Meso -> Continuum -> Global Root", fontweight="bold", loc="left")
    ax1.legend(loc="upper left", fontsize=7.8, ncol=4, framealpha=0.9)
    ax1.grid(alpha=0.25)
    ax1.tick_params(labelbottom=False)

    ax2 = fig.add_subplot(gs[2], sharex=ax0)
    for k_v, col, lw, lbl in [
        ("fast", "#ff7f0e", 1.0, "Fast_slope"),
        ("continuum", "#1f77b4", 1.7, "Continuum C_slope"),
        ("macro", "#9467bd", 1.8, "Macro_slope (55-144d)"),
        ("root", "#111111", 2.0, "Root_slope (L4)"),
    ]:
        ax2.plot(dt_w, chs["slope_mid"][k_v][mask], color=col, lw=lw, label=lbl, alpha=0.9)
    ax2.axhline(0.0, color="#444444", lw=0.9, ls="--")
    ax2.set_ylabel("Slope")
    ax2.set_title("3. Hierarchical Mid-Slope Tensor: Separating Short Pullbacks from Macro Trend Direction", fontweight="bold", loc="left")
    ax2.legend(loc="upper left", fontsize=7.8, ncol=4, framealpha=0.9)
    ax2.grid(alpha=0.25)
    ax2.tick_params(labelbottom=False)

    ax3 = fig.add_subplot(gs[3], sharex=ax0)
    c_crv_w = chs["curv_mid"]["continuum"][mask]
    s_crv_w = chs["curv_mid"]["shear"][mask]
    ax3.fill_between(dt_w, 0.0, c_crv_w, where=c_crv_w >= 0.0, color="#2ca02c", alpha=0.35, label="Continuum C_curv > 0")
    ax3.fill_between(dt_w, 0.0, c_crv_w, where=c_crv_w < 0.0, color="#d62728", alpha=0.35, label="Continuum C_curv < 0")
    ax3.plot(dt_w, c_crv_w, color="#111111", lw=1.4, label="C_curv (L1-L4 Integral)")
    ax3.plot(dt_w, s_crv_w, color="#6a51a3", lw=1.2, alpha=0.85, label="Shear_curv (Fast - Macro)")
    ax3.axhline(0.0, color="#444444", lw=0.8, ls=":")
    ax3.set_ylabel("Curv / Shear")
    ax3.set_title("4. Macro Respiration Curvature Integral (C_curv) & Fast-minus-Macro Curvature Shear", fontweight="bold", loc="left")
    ax3.legend(loc="upper left", fontsize=7.8, ncol=4, framealpha=0.9)
    ax3.grid(alpha=0.25)
    ax3.tick_params(labelbottom=False)

    ax4 = fig.add_subplot(gs[4], sharex=ax0)
    f_exp_w = chs["exp_rate"]["fast"][mask]
    m_exp_w = chs["exp_rate"]["macro"][mask]
    ax4.plot(dt_w, f_exp_w, color="#ff7f0e", lw=1.2, alpha=0.85, label="Fast_exp (3-8d Band Expansion)")
    ax4.plot(dt_w, m_exp_w, color="#08519c", lw=2.0, label="Macro_exp (55-144d Band Expansion)")
    ax4.fill_between(dt_w, 0.0, m_exp_w, where=m_exp_w > 0.0, color="#3182bd", alpha=0.28, label="Macro_exp > 0 (Structural Expansion)")
    ax4.axhline(0.0, color="#444444", lw=0.9, ls="--")
    ax4.set_ylabel("Exp Rate")
    ax4.set_title("5. Band Expansion Hierarchy: True Macro Expansion (Macro_exp > 0) vs Local-Only Spikes", fontweight="bold", loc="left")
    ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax4.legend(loc="upper left", fontsize=7.8, ncol=3, framealpha=0.9)
    ax4.grid(alpha=0.25)

    fig.suptitle("CS-03 Part B: 5-Layer Recursive Pyramid Space-Time Field Anatomy (B4–B6: 2024-04..2026-03)", fontsize=13.5, fontweight="bold", y=0.992)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _draw_pyramid_triangle(ax: Any, layers: list[np.ndarray], t_pos: int, cmap_name: str, vmin: float, vmax: float, title: str) -> None:
    cmap = plt.get_cmap(cmap_name)
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    for l_idx, mat in enumerate(layers):
        vals = mat[t_pos]
        for j in range(len(vals)):
            v = float(vals[j])
            fc = "#dddddd" if not np.isfinite(v) else cmap(norm(v))
            rect = mpatches.Rectangle((l_idx + j, l_idx), 0.94, 0.86, facecolor=fc, edgecolor="#333333", lw=0.7)
            ax.add_patch(rect)
            txt = "NaN" if not np.isfinite(v) else f"{v:+.2f}"
            norm_v = 0.0 if not np.isfinite(v) else abs(norm(v) - 0.5) * 2.0
            tc = "#ffffff" if norm_v > 0.60 else "#111111"
            ax.text(l_idx + j + 0.47, l_idx + 0.43, txt, ha="center", va="center", fontsize=6.6, color=tc, fontweight="bold")
    ax.set_xlim(-0.1, 9.05)
    ax.set_ylim(-0.1, 5.05)
    ax.set_yticks([0.43, 1.43, 2.43, 3.43, 4.43])
    ax.set_yticklabels(["L0 (9)", "L1 (7)", "L2 (5)", "L3 (3)", "L4 Root"], fontsize=7.6)
    ax.set_xticks([j + 0.47 for j in range(9)])
    ax.set_xticklabels([f"{k}d" for k in PYR_SCALES], fontsize=7.3)
    ax.set_title(title, fontsize=9.2, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_fig3_pyramid_cases(out_path: Path, pyr: dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 8.6})
    idx = pyr["index"]
    chs = pyr["channels"]
    cases = [
        ("2024-07-29", "Case 1 [B4 Chop Fakeout | 2024-07-29]"),
        ("2024-11-06", "Case 2 [B4 Squeeze-Open Ignition | 2024-11-06]"),
        ("2025-07-10", "Case 3 [B5 LowVol Grind | 2025-07-10]"),
        ("2026-01-29", "Case 4 [B6 Bear Crash Ignition | 2026-01-29]"),
    ]
    fig = plt.figure(figsize=(21, 13.5), dpi=150)
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.18)

    for c_idx, (c_date, c_title) in enumerate(cases):
        t_pos = int(np.searchsorted(idx, pd.Timestamp(f"{c_date} 00:00:00+00:00")))
        inner = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[c_idx // 2, c_idx % 2], wspace=0.16)
        ax_l = fig.add_subplot(inner[0, 0])
        ax_r = fig.add_subplot(inner[0, 1])

        _draw_pyramid_triangle(ax_l, chs["pos"]["layers"], t_pos, "RdBu", -1.8, 1.8, f"{c_title}\nPos Pyramid (L0 -> L4 Root)")
        _draw_pyramid_triangle(ax_r, chs["curv_mid"]["layers"], t_pos, "PuOr", -0.35, 0.35, f"C_curv={chs['curv_mid']['continuum'][t_pos]:+.3f} | Shear={chs['curv_mid']['shear'][t_pos]:+.3f}\nCurv Pyramid (L0 -> L4 Root)")

    fig.suptitle("CS-03 Part B: 5-Layer Recursive Pyramid Triangle Decomposition on 4 Archetypal Regime Inflections", fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# SECTION 4: MAIN ENTRYPOINT
# ==============================================================================

def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()
    audit = run_cs03_invariant_audits(df_1h, df_1m)

    df_1d = resample_1d(df_1h)
    res, pyr, ts_1m_sec = run_cs03_suite(df_1d, df_1m)
    c_1m = df_1m["close"].to_numpy(dtype=float)

    block_bounds = []
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    for b_id, s_str, e_str in WF_DEV_BLOCKS:
        s_ts = pd.Timestamp(f"{s_str} 00:00:00+00:00")
        e_ts = pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1)
        sub_1d = df_1d.loc[s_str:e_str]
        bh_pct = (float(sub_1d["close"].iloc[-1]) - float(sub_1d["open"].iloc[0])) / float(sub_1d["open"].iloc[0]) * 100.0
        block_bounds.append({"id": b_id, "start": s_str, "end": e_str, "s_sec": int((s_ts - epoch).total_seconds()), "e_sec": int((e_ts - epoch).total_seconds()), "btc_bh_pct": round(bh_pct, 2)})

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
            blocks_out[bid] = {"mtm_tot_40": mtm_blk_tot, "mtm_mdd": blk_mtm_mdd, "purged_n": sub_purg_40["n"], "purged_pf": sub_purg_40["pf"], "purged_tot_40": sub_purg_40["tot"]}

        pval = _stationary_bootstrap_pvalue(daily_r.to_numpy(dtype=float))
        all_eq_1m[name] = eq_1m
        all_daily_rets[name] = daily_r
        raw_metrics[name] = {
            "full_40bps": s40,
            "full_60bps": s60,
            "mtm_mdd": round(mtm_mdd, 2),
            "mtm_calmar": mtm_calmar,
            "peak_lev": round(peak_lev, 2),
            "long_40bps": slg,
            "short_40bps": ssh,
            "med_win_friction_mult": med_win_mult,
            "pos_blocks_mtm": pos_blocks_cont,
            "pos_blocks_purged": pos_blocks_purged,
            "bootstrap_p": pval,
            "align_err": float(align_err),
            "blocks": blocks_out,
        }

    bm1_d = all_daily_rets["BM1_1d_Donch_55_20"]
    bm1_cal = raw_metrics["BM1_1d_Donch_55_20"]["mtm_calmar"]
    bm1_tot = raw_metrics["BM1_1d_Donch_55_20"]["full_40bps"]["tot"]
    e3_d = all_daily_rets["CS2_E3_TSMOM_Deadzone"]

    print("\n" + "=" * 146)
    print(f"CS-03 (#173) PART A SCORECARD (2020-01-01..2026-03-31 | BTC B&H: {btc_full_bh:+.2f}% | N_trials = 9 + 3 Anchors | SPEC-EVAL-001 v1.0.0)")
    print("=" * 146)
    hdr = f"{'Strategy':30s} | {'N':>4} {'WR%':>6} {'PF':>5} {'Tot40%':>8} {'Tot60%':>8} {'1mDD%':>8} {'Calmar':>6} | {'Long%':>8} {'Shrt%':>8} | {'Blks':>4} {'Purg':>4} {'B4%':>7} {'B5%':>7} {'B6%':>7} | {'WinX':>5} {'pVal':>6} {'rBM1':>5} {'rE3':>5}"
    print(hdr)
    print("-" * len(hdr))

    for name, rm in raw_metrics.items():
        corr_bm1 = round(float(all_daily_rets[name].corr(bm1_d)), 2)
        corr_e3 = round(float(all_daily_rets[name].corr(e3_d)), 2)
        rm["corr_bm1"] = corr_bm1
        rm["corr_e3"] = corr_e3
        s40 = rm["full_40bps"]; s60 = rm["full_60bps"]
        b4 = rm["blocks"]["B4_PostHalving_ChopBull"]["mtm_tot_40"]
        b5 = rm["blocks"]["B5_LowVol_Bull"]["mtm_tot_40"]
        b6 = rm["blocks"]["B6_Sharp_Bear"]["mtm_tot_40"]
        rm["gates"] = {
            "G1_positive_ev_60bps": bool(s40["ev"] > 0.0 and s60["ev"] > 0.0),
            "G3_wf_5plus_blocks_b5_b6": bool(rm["pos_blocks_mtm"] >= 5 and b5 > 0.0 and b6 > 0.0),
            "G4_beats_bm1_calmar": bool(rm["mtm_calmar"] > bm1_cal),
            "G4_beats_bm1_tot": bool(s40["tot"] > bm1_tot),
            "G5_med_win_ge_8x": bool(rm["med_win_friction_mult"] >= 8.0),
            "G5_bootstrap_p_lt_05": bool(rm["bootstrap_p"] < 0.05),
            "G5_dual_sym_exact": bool(name.startswith("CS3_") or name.startswith("CS2_")),
        }
        print(
            f"{name:30s} | {s40['n']:4d} {s40['wr']:5.1f}% {s40['pf']:5.2f} {s40['tot']:+7.2f}% {s60['tot']:+7.2f}% "
            f"{rm['mtm_mdd']:+7.2f}% {rm['mtm_calmar']:6.2f} | {rm['long_40bps']['tot']:+7.2f}% {rm['short_40bps']['tot']:+7.2f}% | "
            f" {rm['pos_blocks_mtm']}/6  {rm['pos_blocks_purged']}/6 {b4:+6.2f}% {b5:+6.2f}% {b6:+6.2f}% | "
            f"{rm['med_win_friction_mult']:5.1f}x {rm['bootstrap_p']:6.4f} {corr_bm1:+5.2f} {corr_e3:+5.2f}"
        )

    part_b = compute_part_b_pyramid_tables(pyr)

    metrics_path = EXP_DIR / "metrics.json"
    summary_payload = {
        "issue": 173,
        "spec": "SPEC-EVAL-001 v1.0.0",
        "experiment": "CS-03",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "block_bounds": block_bounds,
        "invariants": audit,
        "strategies": raw_metrics,
        "part_b_pyramid_analysis": part_b,
        "runtime_sec": round(time.time() - t_all, 2),
    }
    metrics_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    _plot_fig1_scorecard(PLOTS_DIR / "obs_cs03_pyramid_cores_scorecard.png", ts_1m_sec, all_eq_1m, raw_metrics, block_bounds)
    _plot_fig2_pyramid_anatomy(PLOTS_DIR / "obs_cs03_pyramid_field_anatomy_2024_2026.png", pyr)
    _plot_fig3_pyramid_cases(PLOTS_DIR / "obs_cs03_pyramid_case_decomposition.png", pyr)

    print(f"\n[DONE] EXP-173 (CS-03) completed in {time.time() - t_all:.1f}s -> {metrics_path}")


if __name__ == "__main__":
    main()
