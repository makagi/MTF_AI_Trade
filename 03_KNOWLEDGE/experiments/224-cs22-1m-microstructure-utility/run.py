#!/usr/bin/env python3
"""CS-22 (#224): 1-Minute Microstructure Utility Audit & CS-21 Synergy Spine.

Audits four pre-registered hypotheses on the strictly sealed BTCUSD Dev Universe (< 2026-04-01):
  - H0: Combine CS-21 supported winners (S1HarRV + R3DynExit_I2I5 + TriadCurvDamper) on CS20_B1
        (`CS22_Base_Combo`), plus Zero-32f `CS22_Base_Pure0`.
  - H1: Standalone separation & portfolio impact of 5 causal, dual-even 1m pre-entry controls
        (`m1_chase_30`, `m1_fade_30`, `m1_burst_vol`, `m1_wick_rej`, `m1_eff_60`) + 60m 1D delay (`E6`).
  - H2: Causal bar-close-lagged (`<= m-1` governs bar `m`) intra-trade 1m liquidation cascade
        and MFE>=2.5 ATR blow-off rejection Chandelier tightening (`X1..X4`).
  - H3: 4x4 grid (`m1_burst_damp` x `m1_cascade_k_scale`) + Zero-32f transfer.

ZERO SA_1DShield, ZERO 4h_sa_flip, Final Holdout >= 2026-04-01 00:00Z 100% SEALED.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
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
from src.mtf_bb_field import invert_ohlc_log_dual


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs22", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp173 = _load_mod("exp173_cs22", "03_KNOWLEDGE/experiments/173-cs03-pyramid-convolution-and-core-evolution/run.py")
exp177 = _load_mod("exp177_cs22", "03_KNOWLEDGE/experiments/177-cs05d-dynamic-trail-retrace-and-compact-4layer/run.py")
exp181 = _load_mod("exp181_cs22", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs22", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs22", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs22", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs22", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp200 = _load_mod("exp200_cs22", "03_KNOWLEDGE/experiments/200-cs14-parent-tide-structural-exit/run.py")
exp214 = _load_mod("exp214_cs22", "03_KNOWLEDGE/experiments/214-cs17-sleeve-matched-scale-and-mor212-structure/run.py")
exp216 = _load_mod("exp216_cs22", "03_KNOWLEDGE/experiments/216-cs18-hocap-coil-frontier-and-universal-i4v2/run.py")
exp220 = _load_mod("exp220_cs22", "03_KNOWLEDGE/experiments/220-cs20-mor212h2-ix-s2box-i2rv/run.py")
exp222 = _load_mod("exp222_cs22", "03_KNOWLEDGE/experiments/222-cs21-r3-ixcap-s2box-and-s1vol/run.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)

load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
to_unix_sec = exp171.to_unix_sec
_make_trade = exp171._make_trade
_scan_1m_chandelier_bar = exp171._scan_1m_chandelier_bar
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
_sim_tsmom_with_overlay = exp173._sim_tsmom_with_overlay
_build_blend_trades = exp173._build_blend_trades
simulate_trail_retrace_1m = exp177.simulate_trail_retrace_1m
_lookup_causal = exp216._lookup_causal
_clean_json = exp216._clean_json


def precompute_1m_arrays(df_1m: pd.DataFrame, base_ctx: dict[str, Any]) -> dict[str, np.ndarray]:
    """Precompute O(N) vectorized, strictly causal & dual-symmetric 1m microstructure arrays."""
    lh_1m = base_ctx["lh_1m"]
    ll_1m = base_ctx["ll_1m"]
    lc_1m = np.log(df_1m["close"].to_numpy(dtype=float))
    n1 = len(lc_1m)

    r1m = lh_1m - ll_1m
    csum_r = np.concatenate([[0.0], np.cumsum(r1m)])
    r1m_ma60 = np.full(n1, np.nan, dtype=float)
    r1m_ma60[59:] = (csum_r[60:] - csum_r[:-60]) / 60.0

    # Absolute log close diff cumsum for fast O(1) m1_eff_60 query
    abs_dc = np.zeros(n1, dtype=float)
    abs_dc[1:] = np.abs(lc_1m[1:] - lc_1m[:-1])
    csum_abs_dc = np.concatenate([[0.0], np.cumsum(abs_dc)])

    ret15 = np.full(n1, np.nan, dtype=float)
    ret15[15:] = lc_1m[15:] - lc_1m[:-15]

    wick_lg = np.where(r1m > 1e-12, (lh_1m - lc_1m) / np.maximum(r1m, 1e-12), 0.0)
    wick_sh = np.where(r1m > 1e-12, (lc_1m - ll_1m) / np.maximum(r1m, 1e-12), 0.0)
    is_spike25 = np.isfinite(r1m_ma60) & (r1m >= 2.5 * np.maximum(r1m_ma60, 1e-12))
    is_spike30 = np.isfinite(r1m_ma60) & (r1m >= 3.0 * np.maximum(r1m_ma60, 1e-12))

    return {
        "lc_1m": lc_1m,
        "r1m": r1m,
        "csum_r": csum_r,
        "csum_abs_dc": csum_abs_dc,
        "r1m_ma60": r1m_ma60,
        "ret15": ret15,
        "wick_lg": wick_lg,
        "wick_sh": wick_sh,
        "is_spike25": is_spike25,
        "is_spike30": is_spike30,
    }


def extract_1m_entry_features(
    es: int,
    d_val: int,
    ts_1m_close: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    m1_arrs: dict[str, np.ndarray],
    ts_1h_close: np.ndarray,
    atr20_1h: np.ndarray,
) -> dict[str, float]:
    """Strictly causal (`closed 1m bar <= es`) & dual-even 1m entry feature extractor."""
    m_end = int(np.searchsorted(ts_1m_close, es, side="right")) - 1
    h1_i = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
    if m_end < 240 or h1_i < 0:
        return {"m1_chase_30": 0.0, "m1_fade_30": 0.0, "m1_burst_vol": 1.0, "m1_wick_rej": 0.0, "m1_eff_60": 0.5}

    atr_v = max(float(atr20_1h[h1_i]), 1e-8)
    lc_1m = m1_arrs["lc_1m"]
    csum_r = m1_arrs["csum_r"]
    csum_dc = m1_arrs["csum_abs_dc"]

    dir_ret30 = float(d_val) * float(lc_1m[m_end] - lc_1m[m_end - 30]) / atr_v
    m1_chase_30 = max(0.0, dir_ret30)
    m1_fade_30 = max(0.0, -dir_ret30)

    mean15 = float(csum_r[m_end + 1] - csum_r[m_end - 14]) / 15.0
    mean240 = float(csum_r[m_end + 1] - csum_r[m_end - 239]) / 240.0
    m1_burst_vol = mean15 / max(mean240, 1e-8)

    hi15 = float(np.max(lh_1m[m_end - 14 : m_end + 1]))
    lo15 = float(np.min(ll_1m[m_end - 14 : m_end + 1]))
    rng15 = max(hi15 - lo15, 1e-12)
    m1_wick_rej = ((hi15 - float(lc_1m[m_end])) / rng15) if d_val == 1 else ((float(lc_1m[m_end]) - lo15) / rng15)

    net60 = abs(float(lc_1m[m_end] - lc_1m[m_end - 60]))
    path60 = float(csum_dc[m_end + 1] - csum_dc[m_end - 59])
    m1_eff_60 = net60 / max(path60, 1e-12)

    return {
        "m1_chase_30": float(m1_chase_30),
        "m1_fade_30": float(m1_fade_30),
        "m1_burst_vol": float(m1_burst_vol),
        "m1_wick_rej": float(m1_wick_rej),
        "m1_eff_60": float(m1_eff_60),
    }


def _scan_1m_chand_with_cascade(
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    m1_arrs: dict[str, np.ndarray],
    start_sec: int,
    end_sec: int,
    pos: int,
    ext_log: float,
    k_base: float,
    entry_atr: float,
    lp_ent: float,
    casc_active: bool,
    m1_mode: str = "none",
    c_thr: float = 1.5,
    k_scale: float = 1.0,
) -> tuple[bool, int, float, float, bool]:
    """Causal 1m intra-bar Chandelier scan where bar `m` close state only governs `m + 1` onward."""
    if m1_mode == "none" or k_scale >= 0.999:
        stopped, ex_s, fill_px, ext_log = _scan_1m_chandelier_bar(
            ts_1m_sec, o_1m, lh_1m, ll_1m, start_sec, end_sec, pos, ext_log, k_base, entry_atr
        )
        return stopped, ex_s, fill_px, ext_log, casc_active

    i0 = int(np.searchsorted(ts_1m_sec, start_sec, side="left"))
    i1 = int(np.searchsorted(ts_1m_sec, end_sec, side="left"))
    if i0 >= i1:
        return False, -1, 0.0, ext_log, casc_active

    is_sp25 = m1_arrs["is_spike25"]
    is_sp30 = m1_arrs["is_spike30"]
    ret15 = m1_arrs["ret15"]
    wick_arr = m1_arrs["wick_lg"] if pos == 1 else m1_arrs["wick_sh"]

    # Fast-path: if cascade not yet active, check vectorized trigger & conservative Chandelier bound
    if not casc_active:
        if m1_mode == "cascade":
            has_trig = bool(np.any(is_sp25[i0:i1] & np.isfinite(ret15[i0:i1]) & ((float(pos) * ret15[i0:i1]) <= -c_thr * entry_atr)))
        else:  # blowoff
            max_e = float(np.max(lh_1m[i0:i1])) if pos == 1 else float(np.min(ll_1m[i0:i1]))
            has_trig = bool(float(pos) * (max_e - lp_ent) >= 2.5 * entry_atr and np.any(is_sp30[i0:i1] & (wick_arr[i0:i1] >= 0.60)))
        if not has_trig:
            if pos == 1:
                max_e = float(np.max(lh_1m[i0:i1]))
                best_hi = max(ext_log, max_e)
                if float(np.min(ll_1m[i0:i1])) > best_hi - float(k_base) * entry_atr:
                    return False, -1, 0.0, best_hi, False
            else:
                min_e = float(np.min(ll_1m[i0:i1]))
                best_lo = min(ext_log, min_e)
                if float(np.max(lh_1m[i0:i1])) < best_lo + float(k_base) * entry_atr:
                    return False, -1, 0.0, best_lo, False

    # Exact bar-by-bar scan
    for m in range(i0, i1):
        k_eff = float(k_base) * (float(k_scale) if casc_active else 1.0)
        if pos == 1:
            stp_log = ext_log - k_eff * entry_atr
            if ll_1m[m] <= stp_log:
                fill_px = min(float(o_1m[m]), float(np.exp(stp_log)))
                return True, int(ts_1m_sec[m]) + 60, fill_px, ext_log, casc_active
            if lh_1m[m] > ext_log:
                ext_log = float(lh_1m[m])
        else:
            stp_log = ext_log + k_eff * entry_atr
            if lh_1m[m] >= stp_log:
                fill_px = max(float(o_1m[m]), float(np.exp(stp_log)))
                return True, int(ts_1m_sec[m]) + 60, fill_px, ext_log, casc_active
            if ll_1m[m] < ext_log:
                ext_log = float(ll_1m[m])

        if not casc_active:
            if m1_mode == "cascade":
                if is_sp25[m] and np.isfinite(ret15[m]) and (float(pos) * float(ret15[m]) <= -c_thr * entry_atr):
                    casc_active = True
            elif m1_mode == "blowoff":
                if float(pos) * (ext_log - lp_ent) >= 2.5 * entry_atr and is_sp30[m] and float(wick_arr[m]) >= 0.60:
                    casc_active = True

    return False, -1, 0.0, ext_log, casc_active


def _sim_1d_sleeves_m1_exit(
    df_1d: pd.DataFrame,
    base_ctx: dict[str, Any],
    m1_arrs: dict[str, np.ndarray],
    w_har_1d: np.ndarray,
    m1_mode: str = "none",
    c_thr_1d: float = 1.2,
    k_scale: float = 1.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Simulate 1D C1 (Donch + TSMOM_HAR) and S1 (shield_ch45) with optional causal 1m exit tightening."""
    if m1_mode == "none" or k_scale >= 0.999:
        tr_s1 = _sim_tsmom_with_overlay(df_1d, base_ctx["pyr_1d"], base_ctx["ts_1m_sec"], base_ctx["o_1m"], base_ctx["lh_1m"], base_ctx["ll_1m"], overlay="shield_ch45", vol_cap125=False)
        tr_e3 = exp181._sim_tsmom_har_rv(df_1d, base_ctx, w_har_1d, use_shield=False)
        tr_a3 = exp181._sim_donch_har_rv(df_1d, base_ctx, w_har_1d)
        return _build_blend_trades(tr_e3, tr_a3), tr_s1, {"trig_1d": 0}

    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    lh = np.log(df_1d["high"].to_numpy(dtype=float))
    ll = np.log(df_1d["low"].to_numpy(dtype=float))
    pyr = base_ctx["pyr_1d"]
    lc = pyr["lc"]
    atr20 = pyr["atr20"]
    c_crv = pyr["channels"]["curv_mid"]["continuum"]
    s_lc = pd.Series(lc)
    score = np.where(
        np.all(np.isfinite(np.column_stack([np.sign(lc - s_lc.shift(h).to_numpy(dtype=float)) for h in (21, 55, 89)])), axis=1),
        np.mean(np.column_stack([np.sign(lc - s_lc.shift(h).to_numpy(dtype=float)) for h in (21, 55, 89)]), axis=1),
        np.nan,
    )
    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))
    ts_1m_sec, o_1m, lh_1m, ll_1m = base_ctx["ts_1m_sec"], base_ctx["o_1m"], base_ctx["lh_1m"], base_ctx["ll_1m"]

    trig_cnt = 0

    # --- 1. Donchian (55/20) + 1m Chandelier 4.5 ---
    hi_in = pd.Series(lh).rolling(55).max().shift(1).to_numpy(dtype=float)
    lo_in = pd.Series(ll).rolling(55).min().shift(1).to_numpy(dtype=float)
    hi_out = pd.Series(lh).rolling(20).max().shift(1).to_numpy(dtype=float)
    lo_out = pd.Series(ll).rolling(20).min().shift(1).to_numpy(dtype=float)
    tr_a3: list[dict[str, Any]] = []
    pos, p_ent, ent_sec, t0_sec, ent_w, entry_atr, ext_log, lp_ent, casc = 0, 0.0, 0, 0, 1.0, 0.0, 0.0, 0.0, False
    for t in range(56, len(df_1d) - 1):
        ds, de = int(ts_sec[t]), int(ts_sec[t]) + 86400
        if pos != 0:
            stopped, ex_s, fill_px, ext_log, casc = _scan_1m_chand_with_cascade(
                ts_1m_sec, o_1m, lh_1m, ll_1m, m1_arrs, max(ent_sec, ds), de, pos, ext_log, 4.5, entry_atr, lp_ent, casc, m1_mode, c_thr_1d, k_scale
            )
            if stopped:
                tr_a3.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_chand"))
                if casc:
                    trig_cnt += 1
                pos = 0; casc = False
        px, next_open = float(o[t + 1]), int(ts_sec[t + 1])
        if pos == 1:
            ex = np.isfinite(lo_out[t]) and lc[t] < lo_out[t]
            fl = np.isfinite(lo_in[t]) and lc[t] < lo_in[t]
            if ex or fl:
                tr_a3.append(_make_trade(t0_sec, ent_sec, next_open, 1, p_ent, px, weight=ent_w, reason="donch_flip" if fl else "donch_out"))
                if casc:
                    trig_cnt += 1
                pos = 0; casc = False
                if fl and np.isfinite(atr20[t]):
                    pos = -1; p_ent = px; lp_ent = float(np.log(px)); ent_sec = next_open; t0_sec = ds
                    ent_w = float(w_har_1d[t]); entry_atr = float(atr20[t]); ext_log = lp_ent; casc = False
                continue
        elif pos == -1:
            ex = np.isfinite(hi_out[t]) and lc[t] > hi_out[t]
            fl = np.isfinite(hi_in[t]) and lc[t] > hi_in[t]
            if ex or fl:
                tr_a3.append(_make_trade(t0_sec, ent_sec, next_open, -1, p_ent, px, weight=ent_w, reason="donch_flip" if fl else "donch_out"))
                if casc:
                    trig_cnt += 1
                pos = 0; casc = False
                if fl and np.isfinite(atr20[t]):
                    pos = 1; p_ent = px; lp_ent = float(np.log(px)); ent_sec = next_open; t0_sec = ds
                    ent_w = float(w_har_1d[t]); entry_atr = float(atr20[t]); ext_log = lp_ent; casc = False
                continue
        if pos == 0 and np.isfinite(atr20[t]):
            if np.isfinite(hi_in[t]) and lc[t] > hi_in[t]:
                pos = 1; p_ent = px; lp_ent = float(np.log(px)); ent_sec = next_open; t0_sec = ds
                ent_w = float(w_har_1d[t]); entry_atr = float(atr20[t]); ext_log = lp_ent; casc = False
            elif np.isfinite(lo_in[t]) and lc[t] < lo_in[t]:
                pos = -1; p_ent = px; lp_ent = float(np.log(px)); ent_sec = next_open; t0_sec = ds
                ent_w = float(w_har_1d[t]); entry_atr = float(atr20[t]); ext_log = lp_ent; casc = False
    if pos != 0:
        ls, le = int(ts_sec[-1]), int(ts_sec[-1]) + 86400
        stopped, ex_s, fill_px, _, casc = _scan_1m_chand_with_cascade(
            ts_1m_sec, o_1m, lh_1m, ll_1m, m1_arrs, max(ent_sec, ls), le, pos, ext_log, 4.5, entry_atr, lp_ent, casc, m1_mode, c_thr_1d, k_scale
        )
        if stopped:
            tr_a3.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_chand"))
        else:
            tr_a3.append(_make_trade(t0_sec, ent_sec, le, pos, p_ent, float(c[-1]), weight=ent_w, reason="eod_flat"))

    # --- 2. TSMOM HAR (E3) ---
    tr_e3 = exp181._sim_tsmom_har_rv(df_1d, base_ctx, w_har_1d, use_shield=False)

    # --- 3. S1 TSMOM shield_ch45 ---
    tr_s1: list[dict[str, Any]] = []
    pos, p_ent, ent_sec, t0_sec, ent_w, entry_atr, ext_log, lp_ent, casc = 0, 0.0, 0, 0, 1.0, 0.0, 0.0, 0.0, False
    for t in range(90, len(df_1d) - 1):
        ds, de = int(ts_sec[t]), int(ts_sec[t]) + 86400
        if pos != 0:
            prev_crv = c_crv[t - 1]
            shield_active = np.isfinite(prev_crv) and (float(pos) * float(prev_crv) > 0.0)
            if shield_active:
                i0_s = int(np.searchsorted(ts_1m_sec, max(ent_sec, ds), side="left"))
                i1_s = int(np.searchsorted(ts_1m_sec, de, side="left"))
                if i0_s < i1_s:
                    ext_log = max(ext_log, float(np.max(lh_1m[i0_s:i1_s]))) if pos == 1 else min(ext_log, float(np.min(ll_1m[i0_s:i1_s])))
            else:
                stopped, ex_s, fill_px, ext_log, casc = _scan_1m_chand_with_cascade(
                    ts_1m_sec, o_1m, lh_1m, ll_1m, m1_arrs, max(ent_sec, ds), de, pos, ext_log, 4.5, entry_atr, lp_ent, casc, m1_mode, c_thr_1d, k_scale
                )
                if stopped:
                    tr_s1.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_unshielded_chand"))
                    if casc:
                        trig_cnt += 1
                    pos = 0; casc = False
        sc_t = score[t]
        if not np.isfinite(sc_t):
            continue
        px, next_open = float(o[t + 1]), int(ts_sec[t + 1])
        if (pos == 1 and sc_t <= 0.0) or (pos == -1 and sc_t >= 0.0):
            tr_s1.append(_make_trade(t0_sec, ent_sec, next_open, pos, p_ent, px, weight=ent_w, reason="cons_lost"))
            if casc:
                trig_cnt += 1
            pos = 0; casc = False
        if pos == 0 and np.isfinite(atr20[t]):
            want = 1 if sc_t >= 0.999 else (-1 if sc_t <= -0.999 else 0)
            if want != 0:
                pos = want; p_ent = px; lp_ent = float(np.log(px)); ent_sec = next_open; t0_sec = ds
                ent_w = 1.0; entry_atr = float(atr20[t]); ext_log = lp_ent; casc = False
    if pos != 0:
        ls, le = int(ts_sec[-1]), int(ts_sec[-1]) + 86400
        prev_crv = c_crv[-2]
        stopped = False
        if not (np.isfinite(prev_crv) and (float(pos) * float(prev_crv) > 0.0)):
            stopped, ex_s, fill_px, _, casc = _scan_1m_chand_with_cascade(
                ts_1m_sec, o_1m, lh_1m, ll_1m, m1_arrs, max(ent_sec, ls), le, pos, ext_log, 4.5, entry_atr, lp_ent, casc, m1_mode, c_thr_1d, k_scale
            )
            if stopped:
                tr_s1.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_unshielded_chand"))
        if not stopped:
            tr_s1.append(_make_trade(t0_sec, ent_sec, le, pos, p_ent, float(c[-1]), weight=ent_w, reason="eod_flat"))

    return _build_blend_trades(tr_e3, tr_a3), tr_s1, {"trig_1d": trig_cnt}


def _sim_4h_r3_m1_exit(
    base_ctx: dict[str, Any],
    m1_arrs: dict[str, np.ndarray],
    slp_cont_1d: np.ndarray,
    pos_cont_1d: np.ndarray,
    ts_1d_close: np.ndarray,
    entry_veto_fn: Callable[[int, int, int], bool],
    weight_fn: Callable[[int, int, int], float],
    k_chand_fn: Callable[[int, float], float],
    m1_mode: str = "none",
    c_thr_4h: float = 1.5,
    k_scale: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Simulate 4H R3 (CS14 parent-tide structural exit) with optional causal 1m exit tightening."""
    if m1_mode == "none" or k_scale >= 0.999:
        tr, st = exp200.sim_4h_sleeve_cs14(
            base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
            entry_veto_fn=entry_veto_fn, weight_fn=weight_fn, k_chand_fn=k_chand_fn,
            use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
        )
        return tr, {**st, "trig_4h": 0}

    ts_4h_close, ts_4h_open = base_ctx["ts_4h_close"], base_ctx["ts_4h_open"]
    cand_dir_4h, l_rev_4h, atr_4h = base_ctx["cand_dir_4h"], base_ctx["l_rev_4h"], base_ctx["atr_4h"]
    h4_sa, ts_1h_close, h1_vol_z = base_ctx["h4_sa_score"], base_ctx["ts_1h_close"], base_ctx["h1_vol_z"]
    pos_cont_4h = base_ctx["pyr_4h"]["channels"]["pos"]["continuum"]
    slp_cont_4h = base_ctx["pyr_4h"]["channels"]["slope_mid"]["continuum"]
    curv_cont_4h = base_ctx["pyr_4h"]["channels"]["curv_mid"]["continuum"]
    ts_1m_sec, o_1m, lh_1m, ll_1m = base_ctx["ts_1m_sec"], base_ctx["o_1m"], base_ctx["lh_1m"], base_ctx["ll_1m"]
    n4, n1 = len(ts_4h_close), len(ts_1m_sec)

    trades: list[dict[str, Any]] = []
    stats = {"candidates": 0, "filled": 0, "trig_4h": 0}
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
            lh_1m, ll_1m, base_ctx["lo_1m"], float(l_rev_4h[t]), float(atr_4h[t]), d_val,
            0.75, 0.50, i0, i_brk_lim, max_ret_bars=1440,
        )
        if not res_tr["broken"] or not res_tr["filled"]:
            continue
        stats["filled"] += 1
        ent_sec = int(ts_1m_sec[int(res_tr["u_fill"])]) + 60
        h1_fill = int(np.searchsorted(ts_1h_close, ent_sec, side="right")) - 1
        h4_ent = int(np.searchsorted(ts_4h_close, ent_sec, side="right")) - 1
        if h1_fill < 0 or h4_ent < 0:
            continue
        vz_fill = float(h1_vol_z[h1_fill])
        if (np.isfinite(vz_fill) and vz_fill > 0.50) or entry_veto_fn(h1_fill, h4_ent, d_val):
            next_free_sec = ent_sec + 14400
            continue

        w_trade = float(weight_fn(h1_fill, h4_ent, d_val))
        lp_ent = float(res_tr["px_fill"])
        p_ent = float(np.exp(lp_ent))
        ext_log = lp_ent
        entry_atr = float(atr_4h[t])
        t0_sec = int(ts_4h_open[t])
        casc_active = False

        ex_sec, p_ex, reason = 0, 0.0, "eod_flat"
        t_start_4h = max(t + 1, int(np.searchsorted(ts_4h_close, ent_sec, side="right")) - 1)
        for k4 in range(t_start_4h, n4 - 1):
            b_start = max(ent_sec, int(ts_4h_open[k4]))
            b_end = int(ts_4h_close[k4])
            running_mfe_atr = float(d_val) * (ext_log - lp_ent) / max(entry_atr, 1e-8)
            k_cur = float(k_chand_fn(k4 - 1, running_mfe_atr))
            if running_mfe_atr >= 2.5 and k4 - 1 >= 0:
                if exp200._is_with_parent_tide(ts_1d_close, slp_cont_1d, pos_cont_1d, b_start, d_val, "slp"):
                    cv = float(curv_cont_4h[k4 - 1])
                    if np.isfinite(cv) and (float(d_val) * cv < 0.0):
                        k_cur = min(k_cur, 3.5)

            if b_end > b_start:
                stopped, s_sec, fill_px, ext_log, casc_active = _scan_1m_chand_with_cascade(
                    ts_1m_sec, o_1m, lh_1m, ll_1m, m1_arrs, b_start, b_end, d_val, ext_log, k_cur, entry_atr, lp_ent, casc_active, m1_mode, c_thr_4h, k_scale
                )
                if stopped:
                    ex_sec, p_ex, reason = s_sec, fill_px, "1m_chand"
                    break

            if b_end >= ent_sec:
                if not exp200._is_with_parent_tide(ts_1d_close, slp_cont_1d, pos_cont_1d, b_end, d_val, "slp"):
                    pc4, sc4 = float(pos_cont_4h[k4]), float(slp_cont_4h[k4])
                    if np.isfinite(pc4) and np.isfinite(sc4) and (float(d_val) * pc4 < 0.0) and (float(d_val) * sc4 < 0.0):
                        i_ex = int(np.searchsorted(ts_1m_sec, b_end, side="left"))
                        if i_ex < n1:
                            ex_sec, p_ex, reason = b_end, float(o_1m[i_ex]), "4h_pyr_flip"
                            break

        if ex_sec == 0:
            ex_sec = int(ts_1m_sec[-1]) + 60
            p_ex = float(np.exp(base_ctx["lc_1m"][-1]))
        if casc_active:
            stats["trig_4h"] += 1
        trades.append(exp171._make_trade(t0_sec, ent_sec, ex_sec, d_val, p_ent, p_ex, weight=w_trade, reason=reason))
        next_free_sec = ex_sec
    return trades, stats


def _apply_1d_spike_delay_60m(
    tr_list: list[dict[str, Any]],
    ts_1m_sec: np.ndarray,
    ts_1m_close: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    m1_arrs: dict[str, np.ndarray],
    ts_1h_close: np.ndarray,
    atr20_1h: np.ndarray,
) -> list[dict[str, Any]]:
    """Causal 60m entry delay on 1D trades when pre-entry 1m burst>=1.80 or chase>=0.75."""
    out: list[dict[str, Any]] = []
    n1 = len(ts_1m_sec)
    for t in tr_list:
        es = int(t["entry_sec"])
        xs = int(t["exit_sec"])
        d_val = 1 if t["side"] == "long" else -1
        f = extract_1m_entry_features(es, d_val, ts_1m_close, lh_1m, ll_1m, m1_arrs, ts_1h_close, atr20_1h)
        if (f["m1_burst_vol"] >= 1.80 or f["m1_chase_30"] >= 0.75) and (es + 3600 < xs):
            es_new = es + 3600
            idx_m = int(np.searchsorted(ts_1m_sec, es_new, side="left"))
            if idx_m < n1 and int(ts_1m_sec[idx_m]) < xs:
                p_ent_new = float(o_1m[idx_m])
                p_ex = float(t["p_ex"])
                raw_ret = ((p_ex - p_ent_new) / p_ent_new) if d_val == 1 else ((p_ent_new - p_ex) / p_ent_new)
                w = float(t["weight"])
                tr_n = dict(t)
                tr_n["entry_sec"] = int(ts_1m_sec[idx_m])
                tr_n["p_ent"] = p_ent_new
                tr_n["gross_ret"] = float(raw_ret)
                tr_n["net_ret_40"] = float(raw_ret - FEE_40) * w
                tr_n["net_ret_60"] = float(raw_ret - FEE_60) * w
                out.append(tr_n)
                continue
        out.append(dict(t))
    return out


def _evaluate_1m_entry_sep(
    tr_dict: dict[str, list[dict[str, Any]]],
    ts_1m_close: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    m1_arrs: dict[str, np.ndarray],
    ts_1h_close: np.ndarray,
    atr20_1h: np.ndarray,
) -> dict[str, Any]:
    """Standalone Full & OOS B26 PF separation for 5 causal 1m pre-entry microstructure features."""
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())

    specs = [
        ("m1_burst_vol", "ge", 1.50, "burst_ge_150", "calm_lt_150"),
        ("m1_chase_30", "ge", 0.50, "chase_ge_050", "calm_lt_050"),
        ("m1_fade_30", "ge", 0.35, "fade_ge_035", "calm_lt_035"),
        ("m1_wick_rej", "ge", 0.65, "wick_ge_065", "clean_lt_065"),
        ("m1_eff_60", "lt", 0.15, "chop_lt_015", "clean_ge_015"),
    ]

    def _agg(lst: list[dict[str, Any]]) -> dict[str, Any]:
        if not lst:
            return {"n": 0, "wr": 0.0, "pf": 0.0, "tot40": 0.0}
        s = _summarize_subset(lst, use_60bps=False)
        return {"n": s["n"], "wr": s["wr"], "pf": s["pf"], "tot40": s["tot"]}

    out: dict[str, Any] = {}
    for book_name, tr_list in tr_dict.items():
        feats = [
            extract_1m_entry_features(int(t["entry_sec"]), 1 if t["side"] == "long" else -1, ts_1m_close, lh_1m, ll_1m, m1_arrs, ts_1h_close, atr20_1h)
            for t in tr_list
        ]
        book_res: dict[str, Any] = {}
        for sp_name, cond_fn in (("full", lambda t: True), ("b26", lambda t: int(t["entry_sec"]) >= b2_sec)):
            sp_res: dict[str, Any] = {}
            for fn, op, thr, risk_lbl, calm_lbl in specs:
                r_l, c_l = [], []
                for t, fv in zip(tr_list, feats):
                    if not cond_fn(t):
                        continue
                    v = fv[fn]
                    is_risk = (v >= thr) if op == "ge" else (v < thr)
                    (r_l if is_risk else c_l).append(t)
                ar, ac = _agg(r_l), _agg(c_l)
                sp_res[fn] = {risk_lbl: ar, calm_lbl: ac, "pf_gap": round(ac["pf"] - ar["pf"], 3)}
            book_res[sp_name] = sp_res
        out[book_name] = book_res
    return out


def _evaluate_cascade_diff(tr_base: list[dict[str, Any]], tr_mod: list[dict[str, Any]], trig_cnt: int) -> dict[str, Any]:
    """Compare trades whose exit_sec actually changed due to intra-trade 1m cascade/blowoff."""
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
    base_map = {(int(t["t0_sec"]), int(t["entry_sec"]), t["side"]): t for t in tr_base}
    ch_base, ch_mod = [], []
    for t in tr_mod:
        kb = (int(t["t0_sec"]), int(t["entry_sec"]), t["side"])
        tb = base_map.get(kb)
        if tb is not None and int(tb["exit_sec"]) != int(t["exit_sec"]):
            ch_base.append(tb)
            ch_mod.append(t)
    s_b = _summarize_subset(ch_base, use_60bps=False) if ch_base else {"n": 0, "pf": 0.0, "tot": 0.0}
    s_m = _summarize_subset(ch_mod, use_60bps=False) if ch_mod else {"n": 0, "pf": 0.0, "tot": 0.0}
    ch_b26_b = [t for t in ch_base if int(t["entry_sec"]) >= b2_sec]
    ch_b26_m = [t for t in ch_mod if int(t["entry_sec"]) >= b2_sec]
    sb26 = _summarize_subset(ch_b26_b, use_60bps=False) if ch_b26_b else {"n": 0, "pf": 0.0, "tot": 0.0}
    sm26 = _summarize_subset(ch_b26_m, use_60bps=False) if ch_b26_m else {"n": 0, "pf": 0.0, "tot": 0.0}
    return {
        "cascade_triggered_count": int(trig_cnt),
        "exit_changed_n": len(ch_base),
        "changed_full_base_tot40": s_b["tot"], "changed_full_mod_tot40": s_m["tot"],
        "changed_b26_n": len(ch_b26_b),
        "changed_b26_base_tot40": sb26["tot"], "changed_b26_mod_tot40": sm26["tot"],
    }


def run_cs22_suite(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_diag_and_plateau: bool = False,
) -> dict[str, Any]:
    """Run all 16 CS-22 strategies cleanly with ZERO SA_1DShield and ZERO 4h_sa_flip."""
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wall_sig = exp194.compute_scalefree_opposing_wall(sf_ctx["lc_1h"], sf_ctx["atr_1h"])
    univ_res = exp220.build_universal_cs20_1h(df_1h)
    ops = exp214.compute_mor212_structural_operators(univ_res["ladder"])
    rem_ops = exp222.compute_cs21_remaining_ops(univ_res)
    m1_arrs = precompute_1m_arrays(df_1m, base_ctx)

    slp_cont_1d = base_ctx["pyr_1d"]["channels"]["slope_mid"]["continuum"]
    pos_cont_1d = base_ctx["pyr_1d"]["channels"]["pos"]["continuum"]
    macro_chop = exp196.compute_scalefree_macro_chop_1d(df_1d, slp_cont_1d)
    w_har_1d = np.asarray(base_ctx["w_har_1d"], dtype=float)

    ts_1m_sec = base_ctx["ts_1m_sec"]
    ts_1m_close = ts_1m_sec + 60
    o_1m, lh_1m, ll_1m = base_ctx["o_1m"], base_ctx["lh_1m"], base_ctx["ll_1m"]
    ts_1h_close, ts_4h_close = base_ctx["ts_1h_close"], base_ctx["ts_4h_close"]
    ts_1d_close = sf_ctx["ts_1d_open"] + 86400
    atr20_1h = np.asarray(univ_res["ladder"]["atr20"], dtype=float)

    pos_c1h, slp_c1h = sf_ctx["pos_cont_1h"], sf_ctx["slp_cont_1h"]
    cliff_d = sf_ctx["sf_cliff_density"]
    opp_lg, opp_sh = wall_sig["opp_wall_long"], wall_sig["opp_wall_short"]
    mc_z = macro_chop["sf_macro_chop_z"]

    fz_i3, fz_i4_rev, fz_i4_exh = ideal_sig["z_i3_hold"], ideal_sig["z_i4_rev"], ideal_sig["z_i4_exhaust"]
    fz_i4_haz, fz_i5_eff = ideal_sig["z_i4_haz"], ideal_sig["z_i5_eff"]
    b45, b78 = univ_res["bands"]["k45"], univ_res["bands"]["k78"]

    def _veto_r3(h1_idx: int, _h4: int, d_val: int) -> bool:
        pc, sc = pos_c1h[h1_idx], slp_c1h[h1_idx]
        if np.isfinite(pc) and np.isfinite(sc) and (float(d_val) * pc < -0.25) and (float(d_val) * sc < 0.0):
            return True
        cd = cliff_d[h1_idx]
        if np.isfinite(cd) and cd > 0.50:
            return True
        ow = float(opp_lg[h1_idx] if d_val == 1 else opp_sh[h1_idx])
        return bool(np.isfinite(ow) and ow >= 0.375)

    def _r3_weight_fixed(_h1: int, h4_ent: int, _d: int) -> float:
        w0 = float(np.clip(1.0 + 0.25 * float(fz_i3[h4_ent]) - 0.30 * float(fz_i4_rev[h4_ent]), 0.40, 1.40))
        mc = float(np.clip(1.0 + 0.30 * min(0.0, float(fz_i5_eff[h4_ent])), 0.40, 1.00))
        return float(np.clip(w0 * mc, 0.30, 1.40))

    def _r3_trail_fixed(h4p: int, _mfe: float) -> float:
        if h4p >= 0 and (float(fz_i4_rev[h4p]) > 0.75 or float(fz_i4_exh[h4p]) > 1.0):
            return 3.5
        return 6.0

    def _r3_trail_dyn_i2i5(h4p: int, _mfe: float) -> float:
        if h4p >= 0 and (float(fz_i4_rev[h4p]) > 0.75 or float(fz_i4_exh[h4p]) > 1.0):
            return 3.5
        if h4p >= 0:
            ts = int(ts_4h_close[h4p])
            if _lookup_causal(ts_1h_close, b45["z_i2_rv"], ts) > 1.0 or _lookup_causal(ts_1h_close, b45["z_i5_eff"], ts) < -0.75:
                return 4.0
        return 6.0

    def _r3_v2s_w(h1_idx: int, _h4: int, _d: int) -> float:
        w0 = float(np.clip(1.0 + 0.25 * float(b45["z_i3_hold"][h1_idx]) - 0.30 * float(b45["z_i4_haz_swing"][h1_idx]), 0.40, 1.40))
        mc = float(np.clip(1.0 + 0.30 * min(0.0, float(b45["z_i5_trnd"][h1_idx])), 0.40, 1.00))
        return float(np.clip(w0 * mc, 0.30, 1.40))

    def _r3_v2s_k(h4p: int, _mfe: float) -> float:
        if h4p < 0:
            return 6.0
        ts = int(ts_4h_close[h4p])
        if _lookup_causal(ts_1h_close, b45["z_i4_haz_swing"], ts) > 0.75 or _lookup_causal(ts_1h_close, b45["z_i4_exh"], ts) > 1.0:
            return 3.5
        return 6.0

    def _scale_1d_fixed_mc(tr_base: list[dict[str, Any]], extra_vol: str = "none") -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            h4i = int(np.searchsorted(ts_4h_close, es, side="right")) - 1
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, float(fz_i4_haz[h4i]))) * (1.0 + 0.20 * float(fz_i5_eff[h4i])), 0.45, 1.25)) if h4i >= 0 else 1.0
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            m_tot = m_info * float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
            if extra_vol == "har_rv":
                m_tot *= float(w_har_1d[k1d]) if k1d >= 0 and np.isfinite(w_har_1d[k1d]) else 1.0
            elif extra_vol == "i2_log_rv":
                z2 = _lookup_causal(ts_1h_close, b78["z_i2_rv"], es)
                m_tot *= float(np.clip(math.exp(-0.5 * z2), 0.50, 1.25))
            return float(m_tot)
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _scale_1d_v2_whip(tr_base: list[dict[str, Any]], extra_vol: str = "i2_log_rv") -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            uh = _lookup_causal(ts_1h_close, b78["z_i4_haz_whip"], es)
            ut = _lookup_causal(ts_1h_close, b78["z_i5_trnd"], es)
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, uh)) * (1.0 + 0.20 * ut), 0.45, 1.25))
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            m_tot = m_info * float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
            if extra_vol == "i2_log_rv":
                z2 = _lookup_causal(ts_1h_close, b78["z_i2_rv"], es)
                m_tot *= float(np.clip(math.exp(-0.5 * z2), 0.50, 1.25))
            return float(m_tot)
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _apply_cs22_sleeve(
        tr_list: list[dict[str, Any]],
        is_r3: bool = False,
        eta_triad_curv: float = 0.20,
        d_burst: float = 0.0,
        d_chase: float = 0.0,
        d_wick: float = 0.0,
        d_chop: float = 0.0,
    ) -> list[dict[str, Any]]:
        def _fn(es: int, d_val: int) -> float:
            cap_arr = ops["ho_cap_risk_long"] if d_val == 1 else ops["ho_cap_risk_short"]
            coil_arr = ops["coil_long"] if d_val == 1 else ops["coil_short"]
            mult = max(0.35, 1.0 - 0.70 * _lookup_causal(ts_1h_close, cap_arr, es))
            mult *= (1.0 + 0.25 * _lookup_causal(ts_1h_close, coil_arr, es))
            if not is_r3:
                wz = _lookup_causal(ts_1h_close, b78["z_i4_whipsaw"], es)
                s2v = _lookup_causal(ts_1h_close, b78["z_s2_box"], es)
                eff_w = max(0.0, wz) if s2v > 0.0 else 0.0
                mult *= max(0.65, 1.0 - 0.20 * eff_w)
            if eta_triad_curv != 0.0:
                tcv = _lookup_causal(ts_1h_close, rem_ops["z_triad_curv_k45" if is_r3 else "z_triad_curv_k78"], es)
                if tcv > 0.50:
                    mult *= max(0.65, 1.0 - float(eta_triad_curv) * tcv)
            if d_burst != 0.0 or d_chase != 0.0 or d_wick != 0.0 or d_chop != 0.0:
                f = extract_1m_entry_features(es, d_val, ts_1m_close, lh_1m, ll_1m, m1_arrs, ts_1h_close, atr20_1h)
                if d_burst != 0.0 and f["m1_burst_vol"] > 1.50:
                    mult *= max(0.50, 1.0 - float(d_burst) * min(2.0, f["m1_burst_vol"] - 1.50))
                if d_chase != 0.0 and f["m1_chase_30"] > 0.50:
                    mult *= max(0.50, 1.0 - float(d_chase) * min(2.0, f["m1_chase_30"] - 0.50))
                if d_wick != 0.0 and f["m1_wick_rej"] > 0.60:
                    mult *= max(0.55, 1.0 - float(d_wick) * (f["m1_wick_rej"] - 0.60) / 0.40)
                if d_chop != 0.0 and f["m1_eff_60"] < 0.15:
                    mult *= max(0.60, 1.0 - float(d_chop) * (0.15 - f["m1_eff_60"]) / 0.15)
            return float(np.clip(mult, 0.30, 1.40))
        return exp196.scale_trades_by_entry_sec(tr_list, _fn)

    def _combine_combo(
        c1_raw, s1_raw, r3_raw,
        s1_extra_vol: str = "har_rv",
        eta_triad_curv: float = 0.20,
        d_burst: float = 0.0, d_chase: float = 0.0, d_wick: float = 0.0, d_chop: float = 0.0,
        use_1d_delay: bool = False,
        pure0: bool = False,
    ) -> list[dict[str, Any]]:
        if pure0:
            c1_v = _scale_1d_v2_whip(c1_raw, extra_vol="none")
            s1_v = _scale_1d_v2_whip(s1_raw, extra_vol="i2_log_rv")
        else:
            c1_v = _scale_1d_fixed_mc(c1_raw, extra_vol="none")
            s1_v = _scale_1d_fixed_mc(s1_raw, extra_vol=s1_extra_vol)
        if use_1d_delay:
            c1_v = _apply_1d_spike_delay_60m(c1_v, ts_1m_sec, ts_1m_close, o_1m, lh_1m, ll_1m, m1_arrs, ts_1h_close, atr20_1h)
            s1_v = _apply_1d_spike_delay_60m(s1_v, ts_1m_sec, ts_1m_close, o_1m, lh_1m, ll_1m, m1_arrs, ts_1h_close, atr20_1h)
        return exp181._combine_weighted_sleeves([
            ("C1", _apply_cs22_sleeve(c1_v, False, eta_triad_curv, d_burst, d_chase, d_wick, d_chop), 0.40),
            ("S1", _apply_cs22_sleeve(s1_v, False, eta_triad_curv, d_burst, d_chase, d_wick, d_chop), 0.35),
            ("R3", _apply_cs22_sleeve(r3_raw, True, eta_triad_curv, d_burst, d_chase, d_wick, d_chop), 0.25),
        ])

    # Prebuild 1D & 4H sleeve variants
    tr_c1_base, tr_s1_base, _ = _sim_1d_sleeves_m1_exit(df_1d, base_ctx, m1_arrs, w_har_1d, "none")
    tr_c1_casc, tr_s1_casc, st_1d_casc = _sim_1d_sleeves_m1_exit(df_1d, base_ctx, m1_arrs, w_har_1d, "cascade", 1.2, 0.60)
    tr_c1_blow, tr_s1_blow, st_1d_blow = _sim_1d_sleeves_m1_exit(df_1d, base_ctx, m1_arrs, w_har_1d, "blowoff", 1.2, 0.60)

    tr_r3_p2_fixed, _ = _sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_weight_fixed, _r3_trail_fixed, "none")
    tr_r3_p2_dyn, _ = _sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_weight_fixed, _r3_trail_dyn_i2i5, "none")
    tr_r3_p2_casc, st_r3_casc = _sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_weight_fixed, _r3_trail_dyn_i2i5, "cascade", 1.5, 0.60)
    tr_r3_p2_blow, st_r3_blow = _sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_weight_fixed, _r3_trail_dyn_i2i5, "blowoff", 1.5, 0.60)

    tr_r3_v2s_base, _ = _sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_v2s_w, _r3_v2s_k, "none")
    tr_r3_v2s_casc, _ = _sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_v2s_w, _r3_v2s_k, "cascade", 1.5, 0.60)

    res: dict[str, list[dict[str, Any]]] = {
        # H0: Benchmarks & CS-21 Winner Synergy Spine
        "CS20_B1_S2BoxGate": _combine_combo(tr_c1_base, tr_s1_base, tr_r3_p2_fixed, s1_extra_vol="none", eta_triad_curv=0.0),
        "CS21_V1_S1HarRV": _combine_combo(tr_c1_base, tr_s1_base, tr_r3_p2_fixed, s1_extra_vol="har_rv", eta_triad_curv=0.0),
        "CS22_Base_Combo": _combine_combo(tr_c1_base, tr_s1_base, tr_r3_p2_dyn, s1_extra_vol="har_rv", eta_triad_curv=0.20),
        "CS22_Base_Pure0": _combine_combo(tr_c1_base, tr_s1_base, tr_r3_v2s_base, s1_extra_vol="i2_log_rv", eta_triad_curv=0.20, pure0=True),
        # H1: Pre-entry 1m Microstructure Controls
        "CS22_E1_Combo_M1BurstDamper": _combine_combo(tr_c1_base, tr_s1_base, tr_r3_p2_dyn, d_burst=0.35),
        "CS22_E2_Combo_M1ChaseDamper": _combine_combo(tr_c1_base, tr_s1_base, tr_r3_p2_dyn, d_chase=0.35),
        "CS22_E3_Combo_M1WickDamper": _combine_combo(tr_c1_base, tr_s1_base, tr_r3_p2_dyn, d_wick=0.35),
        "CS22_E4_Combo_M1ChopDamper": _combine_combo(tr_c1_base, tr_s1_base, tr_r3_p2_dyn, d_chop=0.35),
        "CS22_E5_Combo_M1Composite": _combine_combo(tr_c1_base, tr_s1_base, tr_r3_p2_dyn, d_burst=0.25, d_chase=0.25, d_wick=0.25, d_chop=0.25),
        "CS22_E6_Combo_1DDelay60m": _combine_combo(tr_c1_base, tr_s1_base, tr_r3_p2_dyn, use_1d_delay=True),
        # H2: Intra-trade 1m Cascade / Blow-off Exit Tightening
        "CS22_X1_Combo_R3M1Cascade": _combine_combo(tr_c1_base, tr_s1_base, tr_r3_p2_casc),
        "CS22_X2_Combo_1DM1Cascade": _combine_combo(tr_c1_casc, tr_s1_casc, tr_r3_p2_dyn),
        "CS22_X3_Combo_AllM1Cascade": _combine_combo(tr_c1_casc, tr_s1_casc, tr_r3_p2_casc),
        "CS22_X4_Combo_M1BlowoffRatchet": _combine_combo(tr_c1_blow, tr_s1_blow, tr_r3_p2_blow),
        # H3: Combined / Zero-32f Transfer
        "CS22_H3_Combo_M1Best": _combine_combo(tr_c1_casc, tr_s1_casc, tr_r3_p2_casc, d_burst=0.35),
        "CS22_H3_Pure0_M1Best": _combine_combo(tr_c1_casc, tr_s1_casc, tr_r3_v2s_casc, d_burst=0.35, pure0=True),
    }

    m1_entry_sep_diag: dict[str, Any] = {}
    cascade_trigger_diag: dict[str, Any] = {}
    plateau_h3_4x4: list[dict[str, Any]] = []
    if include_diag_and_plateau:
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2 = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))
        c_1m = df_1m["close"].to_numpy(dtype=float)

        tr_1d_only = exp181._combine_weighted_sleeves([
            ("C1", _scale_1d_fixed_mc(tr_c1_base, "none"), 0.40),
            ("S1", _scale_1d_fixed_mc(tr_s1_base, "har_rv"), 0.35),
        ])
        m1_entry_sep_diag = _evaluate_1m_entry_sep(
            {"CS22_Base_Combo": res["CS22_Base_Combo"], "1D_C1S1": tr_1d_only, "4H_R3_Dyn": tr_r3_p2_dyn},
            ts_1m_close, lh_1m, ll_1m, m1_arrs, ts_1h_close, atr20_1h,
        )
        cascade_trigger_diag = {
            "r3_cascade_060": _evaluate_cascade_diff(tr_r3_p2_dyn, tr_r3_p2_casc, st_r3_casc["trig_4h"]),
            "1d_c1s1_cascade_060": _evaluate_cascade_diff(tr_c1_base + tr_s1_base, tr_c1_casc + tr_s1_casc, st_1d_casc["trig_1d"]),
            "r3_blowoff_060": _evaluate_cascade_diff(tr_r3_p2_dyn, tr_r3_p2_blow, st_r3_blow["trig_4h"]),
            "1d_blowoff_060": _evaluate_cascade_diff(tr_c1_base + tr_s1_base, tr_c1_blow + tr_s1_blow, st_1d_blow["trig_1d"]),
        }

        c_b1 = res["CS22_Base_Combo"]
        s40_cb = _summarize_subset(c_b1, use_60bps=False)
        gs_cb = exp220._grid_stats(c_b1, ts_1m_sec, c_1m, df_1d.index, i_b2)
        base_cal, base_b26 = gs_cb["calmar"], gs_cb["calmar_b26"]

        k_cache: dict[float, tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]] = {
            1.00: (tr_c1_base, tr_s1_base, tr_r3_p2_dyn),
            0.60: (tr_c1_casc, tr_s1_casc, tr_r3_p2_casc),
        }
        for ks in (0.75, 0.50):
            c1_k, s1_k, _ = _sim_1d_sleeves_m1_exit(df_1d, base_ctx, m1_arrs, w_har_1d, "cascade", 1.2, ks)
            r3_k, _ = _sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_weight_fixed, _r3_trail_dyn_i2i5, "cascade", 1.5, ks)
            k_cache[ks] = (c1_k, s1_k, r3_k)

        for db in (0.0, 0.20, 0.35, 0.50):
            for ks in (1.00, 0.75, 0.60, 0.50):
                c1_u, s1_u, r3_u = k_cache[ks]
                tr_g = _combine_combo(c1_u, s1_u, r3_u, d_burst=db)
                gs = exp220._grid_stats(tr_g, ts_1m_sec, c_1m, df_1d.index, i_b2)
                plateau_h3_4x4.append({
                    "m1_burst_damp": db,
                    "m1_cascade_k_scale": ks,
                    **gs,
                    "beats_combo_both": bool(gs["calmar"] > base_cal and gs["calmar_b26"] > base_b26),
                    "beats_combo_calmar": bool(gs["calmar"] > base_cal),
                    "beats_combo_b26cal": bool(gs["calmar_b26"] > base_b26),
                })

    return {
        "res": res,
        "base_ctx": base_ctx,
        "m1_arrs": m1_arrs,
        "m1_entry_sep_diag": m1_entry_sep_diag,
        "cascade_trigger_diag": cascade_trigger_diag,
        "plateau_h3_4x4": plateau_h3_4x4,
        "df_1d": df_1d,
    }


def run_cs22_invariants(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    base_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact 0.0 causality shock & <1e-10 dual log-symmetry across all CS-22 1m mechanics."""
    t0 = time.time()
    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - epoch).total_seconds())
    t_cut_1m = int(np.searchsorted(df_1m.index, t_cut_ts, side="left"))

    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    pert_bundle = run_cs22_suite(df_1h_p, df_1m_p, include_diag_and_plateau=False)

    m1_caus_max = 0.0
    for ak in ("r1m", "r1m_ma60", "ret15", "wick_lg", "wick_sh"):
        va = base_bundle["m1_arrs"][ak][:t_cut_1m]
        vb = pert_bundle["m1_arrs"][ak][:t_cut_1m]
        assert np.array_equal(np.isfinite(va), np.isfinite(vb)), f"Warmup mask leak in m1_arrs.{ak}"
        d = float(np.nanmax(np.abs(va - vb)))
        m1_caus_max = max(m1_caus_max, d)
        assert d == 0.0, f"Causality leak in m1_arrs.{ak}: {d}"

    strat_caus_max = 0.0
    for name in base_bundle["res"]:
        pre_a = [t for t in base_bundle["res"][name] if t["exit_sec"] < t_cut_sec]
        pre_b = [t for t in pert_bundle["res"][name] if t["exit_sec"] < t_cut_sec]
        assert len(pre_a) == len(pre_b), f"Causality count diff on {name}: {len(pre_a)} vs {len(pre_b)}"
        for ta, tb in zip(pre_a, pre_b):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] == tb["side"]
            d = max(abs(ta["net_ret_40"] - tb["net_ret_40"]), abs(ta["weight"] - tb["weight"]), abs(ta["p_ent"] - tb["p_ent"]))
            strat_caus_max = max(strat_caus_max, d)
            assert d == 0.0, f"Strategy causality leak on {name}: {d}"

    p0 = float(df_1h["close"].iloc[0])
    df_1h_inv = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_inv = invert_ohlc_log_dual(df_1m, p0=p0)
    inv_bundle = run_cs22_suite(df_1h_inv, df_1m_inv, include_diag_and_plateau=False)

    check_names = (
        "CS22_Base_Combo",
        "CS22_E5_Combo_M1Composite",
        "CS22_E6_Combo_1DDelay60m",
        "CS22_X3_Combo_AllM1Cascade",
        "CS22_X4_Combo_M1BlowoffRatchet",
        "CS22_H3_Pure0_M1Best",
    )
    strat_sym: dict[str, Any] = {}
    for name in check_names:
        ta_l, tb_l = base_bundle["res"][name], inv_bundle["res"][name]
        assert len(ta_l) == len(tb_l), f"Dual trade count mismatch on {name}: {len(ta_l)} vs {len(tb_l)}"
        mw, ml = 0.0, 0.0
        for ta, tb in zip(ta_l, tb_l):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] != tb["side"]
            mw = max(mw, abs(ta["weight"] - tb["weight"]))
            da = 1.0 if ta["side"] == "long" else -1.0
            db = 1.0 if tb["side"] == "long" else -1.0
            ml = max(ml, abs(da * math.log(ta["p_ex"] / ta["p_ent"]) - db * math.log(tb["p_ex"] / tb["p_ent"])))
        assert mw < 1e-10 and ml < 1e-10, f"Dual parity fail on {name}: mw={mw}, ml={ml}"
        strat_sym[name] = {"n": len(ta_l), "max_weight_diff": round(mw, 14), "max_log_ret_diff": round(ml, 14), "exact_flip": True}

    print(f"  [PASS] CS-22 Causality (< 2024-06-01): 1m_sig={m1_caus_max:.1e}, strat={strat_caus_max:.1e}")
    print(f"  [PASS] CS-22 Dual Symmetry: exact_flip 6/6 in {time.time() - t0:.1f}s")
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "m1_signal_causality_max_diff": m1_caus_max,
        "strategy_causality_max_diff": strat_caus_max,
        "strategy_dual_symmetry": strat_sym,
        "all_invariants_passed": bool(m1_caus_max == 0.0 and strat_caus_max == 0.0),
    }


def _plot_cs22_figures(
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    sep_diag: dict[str, Any],
    casc_diag: dict[str, Any],
    plateau_h3: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({"figure.dpi": 140, "font.size": 9})
    bids = [b[0] for b in WF_DEV_BLOCKS]
    x_blk = np.arange(len(bids))

    # Fig 1: H1 Pre-entry 1m OOS B26 PF separation + H2 Cascade Exit Diff
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    cb_b26 = sep_diag["CS22_Base_Combo"]["b26"]
    fkeys = ["m1_burst_vol", "m1_chase_30", "m1_fade_30", "m1_wick_rej", "m1_eff_60"]
    flbls = ["BurstVol>=1.5", "Chase30>=0.5", "Fade30>=0.35", "WickRej>=0.65", "Eff60<0.15"]
    calm_pfs, risk_pfs = [], []
    for fk in fkeys:
        ks = [k for k in cb_b26[fk].keys() if k != "pf_gap"]
        risk_pfs.append(cb_b26[fk][ks[0]]["pf"])
        calm_pfs.append(cb_b26[fk][ks[1]]["pf"])
    xo = np.arange(len(fkeys))
    ax1.bar(xo - 0.19, calm_pfs, width=0.36, color="#1f77b4", label="Calm / Clean")
    ax1.bar(xo + 0.19, risk_pfs, width=0.36, color="#d62728", label="1m Risk Trigger")
    ax1.axhline(1.0, color="black", ls="--", lw=0.9)
    ax1.set_xticks(xo)
    ax1.set_xticklabels(flbls, rotation=16, fontsize=8.0)
    ax1.set_ylabel("B26 OOS Trade Profit Factor (40bps)")
    ax1.set_title("A. Pre-Entry 1m Features: B26 PF Separation (CS22_Base_Combo)", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")
    ax1.grid(axis="y", alpha=0.25)

    ckeys = ["r3_cascade_060", "1d_c1s1_cascade_060", "r3_blowoff_060", "1d_blowoff_060"]
    clbls = ["R3 Cascade", "1D Cascade", "R3 Blowoff", "1D Blowoff"]
    xc = np.arange(len(ckeys))
    b_tots = [casc_diag[k]["changed_full_base_tot40"] for k in ckeys]
    m_tots = [casc_diag[k]["changed_full_mod_tot40"] for k in ckeys]
    ax2.bar(xc - 0.19, b_tots, width=0.36, color="#7f7f7f", label="Baseline Exit (Changed Trades)")
    ax2.bar(xc + 0.19, m_tots, width=0.36, color="#2ca02c", label="1m Tightened Exit")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clbls, fontsize=8.5)
    ax2.set_ylabel("Changed Trades Tot40 (%)")
    ax2.set_title("B. Intra-Trade 1m Exit Impact on Exit-Changed Trades", fontweight="bold")
    ax2.legend(loc="best", fontsize=8.0, frameon=True, facecolor="white")
    ax2.grid(axis="y", alpha=0.25)
    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs22_1m_entry_sep_and_cascade_diag.png", bbox_inches="tight")
    plt.close(fig1)

    # Fig 2: 4x4 Plateau Heatmap + Full vs B26 Calmar Frontier
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14.8, 5.4), gridspec_kw={"width_ratios": [1.0, 1.15]})
    dbs = sorted({r["m1_burst_damp"] for r in plateau_h3})
    kss = sorted({r["m1_cascade_k_scale"] for r in plateau_h3})
    mat = np.zeros((len(dbs), len(kss)))
    txt = [["" for _ in kss] for _ in dbs]
    for r in plateau_h3:
        i = dbs.index(r["m1_burst_damp"])
        j = kss.index(r["m1_cascade_k_scale"])
        mat[i, j] = r["calmar"]
        txt[i][j] = f"Cal {r['calmar']:.2f}\nB26 {r['calmar_b26']:.2f}\nB1 {r['mtm_b1']:+.0f}%\nDD {r['mdd']:+.1f}%"
    im = ax2a.imshow(mat, cmap="YlGnBu", aspect="auto")
    ax2a.set_xticks(np.arange(len(kss)))
    ax2a.set_xticklabels(["Off (1.0)" if k >= 0.999 else f"k*{k:.2f}" for k in kss])
    ax2a.set_yticks(np.arange(len(dbs)))
    ax2a.set_yticklabels([f"BurstDamp={d:.2f}" for d in dbs])
    ax2a.set_title("A. H3 4x4 Grid: 1m BurstDamp x Cascade k_scale (Full Calmar)", fontweight="bold")
    for i in range(len(dbs)):
        for j in range(len(kss)):
            ax2a.text(j, i, txt[i][j], ha="center", va="center", fontsize=7.2, color="#111111")
    fig2.colorbar(im, ax=ax2a, fraction=0.046, pad=0.04, label="Full 75M Calmar")

    for sk, rm in raw_metrics.items():
        if sk.startswith("CS22_E"):
            col, mk = "#17becf", "^"
        elif sk.startswith("CS22_X"):
            col, mk = "#2ca02c", "o"
        elif sk.startswith("CS22_H3"):
            col, mk = "#e377c2", "D"
        else:
            col, mk = "#1f77b4", "X"
        ax2b.scatter(rm["mtm_calmar"], rm["b26_oos"]["calmar"], color=col, marker=mk, s=66, alpha=0.92)
        short = sk.replace("CS22_", "").replace("CS21_", "").replace("CS20_", "").replace("Combo_", "")[:19]
        ax2b.annotate(short, (rm["mtm_calmar"], rm["b26_oos"]["calmar"]), fontsize=6.9, xytext=(4, 3), textcoords="offset points")
    ax2b.axvline(raw_metrics["CS22_Base_Combo"]["mtm_calmar"], color="gray", ls="--", lw=0.9)
    ax2b.axhline(raw_metrics["CS22_Base_Combo"]["b26_oos"]["calmar"], color="gray", ls="--", lw=0.9)
    ax2b.set_xlabel("Full 75M Calmar")
    ax2b.set_ylabel("B2..B6 OOS Calmar")
    ax2b.set_title("B. Full vs OOS B26 Calmar Frontier (All 16 CS-22 Variants)", fontweight="bold")
    ax2b.grid(alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs22_4x4_plateau_and_frontier.png", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: Key 1m MTM Equity Curves & B1..B6 Comparison
    fig3, (ax3a, ax3b) = plt.subplots(2, 1, figsize=(14.0, 8.6), gridspec_kw={"height_ratios": [1.35, 1.0]})
    dt_idx = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = slice(None, None, 240)
    dt_ds = dt_idx[sl]
    eq_cfg = [
        ("CS20_B1_S2BoxGate", "CS20_B1 (S2Box)", "#7f7f7f", "--", 1.8),
        ("CS21_V1_S1HarRV", "CS21_V1 (S1HarRV)", "#ff7f0e", ":", 2.0),
        ("CS22_Base_Combo", "CS22_Base_Combo", "#1f77b4", "-", 2.2),
        ("CS22_E1_Combo_M1BurstDamper", "E1 +M1BurstDamper", "#17becf", "-.", 1.9),
        ("CS22_X3_Combo_AllM1Cascade", "X3 +AllM1Cascade", "#2ca02c", "-", 2.0),
        ("CS22_Base_Pure0", "CS22_Base_Pure0", "#9467bd", "-.", 1.9),
    ]
    for k, lb, col, ls, lw in eq_cfg:
        rm = raw_metrics[k]
        ax3a.plot(dt_ds, all_eq_1m[k][sl], color=col, ls=ls, lw=lw, label=f"{lb} (Cal {rm['mtm_calmar']:.2f}, B26 {rm['b26_oos']['calmar']:.2f}, DD {rm['mtm_mdd']:.1f}%)")
    ax3a.axvline(pd.Timestamp("2022-01-01 00:00:00+00:00"), color="black", ls=":", lw=1.0)
    ax3a.set_ylabel("Cumulative 1m MTM Net (%)")
    ax3a.set_title("A. CS-22 Equity Curves (1m MTM)", fontweight="bold")
    ax3a.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    ax3a.grid(alpha=0.25)

    w_b = 0.13
    for idx_k, (k, lb, col, _, _) in enumerate(eq_cfg):
        vals = [raw_metrics[k]["blocks"][b]["mtm_tot_40"] for b in bids]
        off = (idx_k - (len(eq_cfg) - 1) / 2.0) * w_b
        ax3b.bar(x_blk + off, vals, width=w_b, label=lb.split(" ")[0], color=col)
    ax3b.axhline(0.0, color="black", lw=0.8)
    ax3b.set_xticks(x_blk)
    ax3b.set_xticklabels([b.split("_")[0] for b in bids])
    ax3b.set_ylabel("Block 40bps MTM (%)")
    ax3b.set_title("B. Per-Block B1..B6 Comparison", fontweight="bold")
    ax3b.legend(loc="upper right", ncol=6, fontsize=8.0, frameon=True, facecolor="white")
    ax3b.grid(axis="y", alpha=0.25)
    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs22_equity_and_blocks.png", bbox_inches="tight")
    plt.close(fig3)


def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()
    exp171.assert_holdout_sealed(df_1h.index)
    exp171.assert_holdout_sealed(df_1m.index)
    assert str(df_1h.index.max()) < HOLDOUT_START

    print(f"[CS-22] Loaded sealed Dev universe 1H={len(df_1h):,} 1M={len(df_1m):,} (< {HOLDOUT_START})")
    bundle = run_cs22_suite(df_1h, df_1m, include_diag_and_plateau=True)
    invariants = run_cs22_invariants(df_1h, df_1m, bundle)

    res = bundle["res"]
    base_ctx = bundle["base_ctx"]
    sep_diag = bundle["m1_entry_sep_diag"]
    casc_diag = bundle["cascade_trigger_diag"]
    plateau_h3 = bundle["plateau_h3_4x4"]
    df_1d = bundle["df_1d"]
    ts_1m_sec = base_ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)

    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    block_bounds = []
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

    i_b2_1m = int(np.searchsorted(ts_1m_sec, block_bounds[1]["s_sec"], side="left"))
    btc_full_bh = round((float(df_1d["close"].iloc[-1]) - float(df_1d["open"].iloc[0])) / float(df_1d["open"].iloc[0]) * 100.0, 2)
    purge_sec = int(WF_DEFAULT_PURGE_HOURS) * 3600

    all_eq_1m: dict[str, np.ndarray] = {}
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

        sub_b26 = eq_1m[i_b2_1m:] - (eq_1m[i_b2_1m - 1] if i_b2_1m > 0 else 0.0)
        tot_b26 = round(float(daily_r.loc["2022-01-01":].sum()), 2)
        pk_b26 = np.maximum.accumulate(np.concatenate([[0.0], sub_b26]))[1:]
        mdd_b26 = round(float(np.min(np.concatenate([[0.0], sub_b26 - pk_b26]))), 2) if len(sub_b26) else 0.0
        cal_b26 = round(tot_b26 / abs(mdd_b26), 2) if mdd_b26 < 0.0 else 0.0

        blocks_out = {}
        pos_blocks_purged = 0
        for blk in block_bounds:
            bid = blk["id"]
            sb_purged = [t for t in tr_list if t["entry_sec"] >= blk["s_sec"] + purge_sec and t["exit_sec"] <= blk["e_sec"]]
            mtm_blk_tot = round(float(daily_r.loc[blk["start"]:blk["end"]].sum()), 2)
            i0 = int(np.searchsorted(ts_1m_sec, blk["s_sec"], side="left"))
            i1 = int(np.searchsorted(ts_1m_sec, blk["e_sec"], side="left"))
            sub_eq = eq_1m[i0:i1] - (eq_1m[i0 - 1] if i0 > 0 else 0.0)
            pk_b = np.maximum.accumulate(np.concatenate([[0.0], sub_eq]))[1:]
            blk_mtm_mdd = round(float(np.min(np.concatenate([[0.0], sub_eq - pk_b]))), 2) if len(sub_eq) else 0.0
            sub_purg_40 = _summarize_subset(sb_purged, use_60bps=False)
            if sub_purg_40["tot"] > 0.0:
                pos_blocks_purged += 1
            blocks_out[bid] = {
                "mtm_tot_40": mtm_blk_tot, "mtm_mdd": blk_mtm_mdd,
                "purged_n": sub_purg_40["n"], "purged_pf": sub_purg_40["pf"], "purged_tot_40": sub_purg_40["tot"],
            }

        pos_b26_blks = sum(1 for blk in block_bounds[1:] if blocks_out[blk["id"]]["mtm_tot_40"] > 0.0)
        pval = _stationary_bootstrap_pvalue(daily_r.to_numpy(dtype=float))
        all_eq_1m[name] = eq_1m
        raw_metrics[name] = {
            "full_40bps": s40, "full_60bps": s60,
            "mtm_mdd": round(float(mtm_mdd), 2), "mtm_calmar": mtm_calmar,
            "peak_lev": round(float(peak_lev), 2),
            "b26_oos": {"tot40": tot_b26, "mdd": mdd_b26, "calmar": cal_b26, "pos_blocks": pos_b26_blks},
            "long_40bps": slg, "short_40bps": ssh,
            "pos_blocks_purged": pos_blocks_purged, "bootstrap_p": round(float(pval), 6),
            "align_err": float(align_err), "blocks": blocks_out,
        }

    _plot_cs22_figures(ts_1m_sec, all_eq_1m, raw_metrics, sep_diag, casc_diag, plateau_h3)

    port_keys = [k for k in raw_metrics if k.startswith("CS22_")]
    best_cs22 = max(port_keys, key=lambda k: (raw_metrics[k]["mtm_calmar"], raw_metrics[k]["b26_oos"]["calmar"]))
    best_rm = raw_metrics[best_cs22]

    print(f"\n=== CS-22 (#224) SCORECARD (Full 75M B1..B6 + OOS B2..B6 | BTC B&H: {btc_full_bh:+.2f}%) ===")
    for nm, m in raw_metrics.items():
        s40, s60, b26 = m["full_40bps"], m["full_60bps"], m["b26_oos"]
        sl, ss = m["long_40bps"]["tot"], m["short_40bps"]["tot"]
        b1t, b4t = m["blocks"]["B1_HighVol_Bull"]["mtm_tot_40"], m["blocks"]["B4_PostHalving_ChopBull"]["mtm_tot_40"]
        print(
            f"  {nm:32s}: N={s40['n']:3d} WR={s40['wr']:4.1f}% PF={s40['pf']:4.2f} "
            f"Tot40={s40['tot']:+7.2f}% Tot60={s60['tot']:+7.2f}% 1mDD={m['mtm_mdd']:+7.2f}% Cal={m['mtm_calmar']:4.2f} "
            f"[L={sl:+6.1f} S={ss:+6.1f}] B1={b1t:+6.2f}% B4={b4t:+6.2f}% | "
            f"B26={b26['tot40']:+6.2f}% B26DD={b26['mdd']:+6.2f}% B26Cal={b26['calmar']:5.2f} ({m['pos_blocks_purged']}/6) p={m['bootstrap_p']:.4f}"
        )

    h3_both = sum(1 for r in plateau_h3 if r["beats_combo_both"])
    h3_cal = sum(1 for r in plateau_h3 if r["beats_combo_calmar"])
    h3_b26 = sum(1 for r in plateau_h3 if r["beats_combo_b26cal"])
    print(f"\n  H3 4x4 Grid vs CS22_Base_Combo: beats_both={h3_both}/16, beats_cal={h3_cal}/16, beats_b26cal={h3_b26}/16")

    payload = {
        "issue": 224,
        "experiment_id": "CS-22",
        "concept_doc": "01_CONCEPTS/scale-relative-universal-model.md (CONC-SCL-001)",
        "spec": "SPEC-EVAL-001 v1.0.0",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "best_cs22_portfolio": best_cs22,
        "best_cs22_calmar": best_rm["mtm_calmar"],
        "best_cs22_b26_calmar": best_rm["b26_oos"]["calmar"],
        "total_trades": int(best_rm["full_40bps"]["n"]),
        "friction_cost_applied": float(FEE_40),
        "gross_mean_return": round(float(best_rm["full_40bps"]["gross_tot"] / max(best_rm["full_40bps"]["n"], 1) / 100.0), 6),
        "net_mean_return": round(float(best_rm["full_40bps"]["tot"] / max(best_rm["full_40bps"]["n"], 1) / 100.0), 6),
        "win_rate": round(float(best_rm["full_40bps"]["wr"]) / 100.0, 4),
        "profit_factor": float(best_rm["full_40bps"]["pf"]),
        "max_drawdown": round(abs(float(best_rm["mtm_mdd"])) / 100.0, 4),
        "max_1m_mtm_align_err": max(m["align_err"] for m in raw_metrics.values()),
        "h3_grid_beats_combo_both_count": h3_both,
        "h3_grid_beats_combo_calmar_count": h3_cal,
        "h3_grid_beats_combo_b26cal_count": h3_b26,
        "invariants": invariants,
        "m1_entry_sep_diag": sep_diag,
        "cascade_trigger_diag": casc_diag,
        "block_bounds": block_bounds,
        "plateau_h3_4x4": plateau_h3,
        "strategies": raw_metrics,
        "runtime_sec": round(time.time() - t_all, 1),
    }
    clean_payload = _clean_json(payload)
    (EXP_DIR / "metrics.json").write_text(json.dumps(clean_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] CS-22 complete in {time.time() - t_all:.1f}s -> {EXP_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
