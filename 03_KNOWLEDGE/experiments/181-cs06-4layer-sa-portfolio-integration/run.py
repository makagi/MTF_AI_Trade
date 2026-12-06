#!/usr/bin/env python3
"""CS-06 (#181): End-to-End 4-Layer SA & Dynamic Trail-Retrace Portfolio Integration + MOR.

Self-contained experiment script compliant with SPEC-EVAL-001 v1.0.0:
  - Purged Walk-Forward Development Universe: 2020-01-01 .. 2026-03-31 (6 blocks)
  - Final Holdout (>= 2026-04-01 00:00Z): 100% SEALED via `assert_holdout_sealed`
  - Blind MOR extraction strictly confined to Discovery (< 2025-05-01)
  - Hard pre-result invariants: causality (`0.00e+00`), dual log-symmetry, 1m MTM alignment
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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
PLOTS_DIR = EXP_DIR / "plots"
REVIEW_DIR = EXP_DIR / "review"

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
    DEFAULT_PYRAMID_SCALES,
    calc_log_atr,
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
exp175 = _load_mod("exp175_mod", "03_KNOWLEDGE/experiments/175-cs05-4layer-situational-awareness-program/run.py")
exp177 = _load_mod("exp177_mod", "03_KNOWLEDGE/experiments/177-cs05d-dynamic-trail-retrace-and-compact-4layer/run.py")
mor_tool = _load_mod("mor_tool", "tools/missed_opportunity_review.py")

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

build_har_rv_matrix = exp175.build_har_rv_matrix
compute_dropout_level = exp175.compute_dropout_level
fit_predict_odd_ridge = exp175.fit_predict_odd_ridge
fit_predict_vol_inter_odd_ridge = exp175.fit_predict_vol_inter_odd_ridge

simulate_trail_retrace_1m = exp177.simulate_trail_retrace_1m
fit_predict_logreg_even_with_w = exp177.fit_predict_logreg_even_with_w


# ==============================================================================
# SECTION 1: STRICTLY CAUSAL & LOG-DUAL SYMMETRIC 4-LAYER FEATURE BUILDER
# ==============================================================================

def resample_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Resample 1H OHLC into strictly causal 4H bars (`label='left'`, `closed='left'`)."""
    df_4h = (
        df_1h.resample("4h", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    assert_holdout_sealed(df_4h.index)
    return df_4h


def _expanding_vol_z(atr20: np.ndarray, min_samples: int = 720, clip_abs: float = 3.0) -> np.ndarray:
    """Causal expanding-window log-ATR z-score matching MQL5 ComputeH1VolZSeries."""
    n = len(atr20)
    out = np.full(n, np.nan, dtype=float)
    cnt = 0
    mean = 0.0
    m2 = 0.0
    for i in range(n):
        a = atr20[i]
        if not np.isfinite(a):
            continue
        lv = float(np.log(max(a, 1e-6)))
        cnt += 1
        delta = lv - mean
        mean += delta / float(cnt)
        delta2 = lv - mean
        m2 += delta * delta2
        if cnt >= min_samples:
            sd = float(np.sqrt(m2 / float(cnt))) if m2 > 1e-24 else 1.0
            out[i] = float(np.clip((lv - mean) / max(sd, 1e-12), -clip_abs, clip_abs))
    return out


def _causal_expanding_odd_ridge_scores(
    x_odd: np.ndarray,
    lc: np.ndarray,
    horizon: int,
    purge: int,
    min_train: int,
    refit_step: int,
    fallback_col: np.ndarray,
    lam: float = 10.0,
) -> np.ndarray:
    """Strictly causal quarterly-refit odd-symmetric Ridge predictor."""
    n = len(lc)
    preds = fallback_col.copy()
    y = np.full(n, np.nan, dtype=float)
    y[: n - horizon] = lc[horizon:] - lc[: n - horizon]
    row_ok = np.all(np.isfinite(x_odd), axis=1)

    for b0 in range(min_train, n, refit_step):
        b1 = min(n, b0 + refit_step)
        tr_end = b0 - horizon - purge
        if tr_end < 120:
            continue
        tr_mask = row_ok[:tr_end] & np.isfinite(y[:tr_end])
        if int(np.sum(tr_mask)) < 100:
            continue
        te_mask = row_ok[b0:b1]
        if not np.any(te_mask):
            continue
        preds_blk = fit_predict_odd_ridge(x_odd[:tr_end][tr_mask], y[:tr_end][tr_mask], x_odd[b0:b1][te_mask], lam=lam)
        idx_te = np.arange(b0, b1)[te_mask]
        preds[idx_te] = preds_blk
    return preds


def _causal_expanding_vol_inter_scores(
    x_odd: np.ndarray,
    vol_z: np.ndarray,
    lc: np.ndarray,
    horizon: int,
    purge: int,
    min_train: int,
    refit_step: int,
    fallback_col: np.ndarray,
    lam: float = 10.0,
) -> np.ndarray:
    """Strictly causal quarterly-refit VolInter odd-symmetric Ridge predictor."""
    n = len(lc)
    preds = fallback_col.copy()
    y = np.full(n, np.nan, dtype=float)
    y[: n - horizon] = lc[horizon:] - lc[: n - horizon]
    row_ok = np.all(np.isfinite(x_odd), axis=1) & np.isfinite(vol_z)

    for b0 in range(min_train, n, refit_step):
        b1 = min(n, b0 + refit_step)
        tr_end = b0 - horizon - purge
        if tr_end < 240:
            continue
        tr_mask = row_ok[:tr_end] & np.isfinite(y[:tr_end])
        if int(np.sum(tr_mask)) < 200:
            continue
        te_mask = row_ok[b0:b1]
        if not np.any(te_mask):
            continue
        preds_blk = fit_predict_vol_inter_odd_ridge(
            x_odd[:tr_end][tr_mask],
            vol_z[:tr_end][tr_mask],
            y[:tr_end][tr_mask],
            x_odd[b0:b1][te_mask],
            vol_z[b0:b1][te_mask],
            lam=lam,
        )
        idx_te = np.arange(b0, b1)[te_mask]
        preds[idx_te] = preds_blk
    return preds


def build_4layer_context(
    df_1d: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
) -> dict[str, Any]:
    """Compute strictly causal 1D/4H/1H/1M situational awareness tensors."""
    # --- 1D Layer ---
    pyr_1d = compute_mtf_bb_pyramid(df_1d, scales=DEFAULT_PYRAMID_SCALES)
    har_1d = build_har_rv_matrix(df_1d)
    rv5_1d = har_1d["rv_5"].to_numpy(dtype=float)
    rv21_1d = har_1d["rv_21"].to_numpy(dtype=float)
    pk5_1d = har_1d["parkinson_5"].to_numpy(dtype=float)
    har_vol_1d = (0.25 * rv5_1d + 0.50 * rv21_1d + 0.25 * pk5_1d) * np.sqrt(365.0)
    w_har_1d = np.where(
        np.isfinite(har_vol_1d),
        np.clip(0.45 / np.maximum(har_vol_1d, 1e-6), 0.50, 1.25),
        1.0,
    )
    k_har_1d = np.where(
        np.isfinite(rv5_1d) & np.isfinite(rv21_1d) & (rv21_1d > 1e-8),
        4.5 * np.clip(rv5_1d / np.maximum(rv21_1d, 1e-8), 0.80, 1.30),
        4.5,
    )

    # --- 4H Layer ---
    pyr_4h = compute_mtf_bb_pyramid(df_4h, scales=DEFAULT_PYRAMID_SCALES)
    lc_4h = pyr_4h["lc"]
    lh_4h = np.log(df_4h["high"].to_numpy(dtype=float))
    ll_4h = np.log(df_4h["low"].to_numpy(dtype=float))
    atr_4h = pyr_4h["atr20"]
    sma55_4h = pd.Series(lc_4h).rolling(55, min_periods=55).mean().to_numpy(dtype=float)
    pers_sma_chg = (sma55_4h - pd.Series(sma55_4h).shift(13).to_numpy(dtype=float)) / (13.0 * atr_4h + 1e-8)
    l_swing_up = pd.Series(lh_4h).rolling(13, min_periods=13).max().to_numpy(dtype=float)
    l_swing_dn = pd.Series(ll_4h).rolling(13, min_periods=13).min().to_numpy(dtype=float)
    _, d_drop55_4h = compute_dropout_level(lc_4h, 55)

    cand_dir_4h = np.zeros(len(df_4h), dtype=int)
    l_rev_4h = np.full(len(df_4h), np.nan, dtype=float)
    ok_lv = np.isfinite(pers_sma_chg) & np.isfinite(l_swing_up) & np.isfinite(l_swing_dn) & np.isfinite(atr_4h)
    long_m = ok_lv & (pers_sma_chg < 0.0) & (lc_4h < l_swing_up)
    short_m = ok_lv & (pers_sma_chg > 0.0) & (lc_4h > l_swing_dn)
    cand_dir_4h[long_m] = 1
    cand_dir_4h[short_m] = -1
    l_rev_4h[long_m] = l_swing_up[long_m]
    l_rev_4h[short_m] = l_swing_dn[short_m]

    chs4 = pyr_4h["channels"]
    x_odd_4h = np.column_stack([
        chs4["pos"]["continuum"],
        chs4["slope_mid"]["continuum"],
        chs4["slope_mid"]["root"],
        chs4["curv_mid"]["continuum"],
        d_drop55_4h / (np.sqrt(55.0) * atr_4h + 1e-8),
    ])
    h4_sa_score = _causal_expanding_odd_ridge_scores(
        x_odd_4h, lc_4h, horizon=21, purge=42, min_train=720, refit_step=540,
        fallback_col=chs4["slope_mid"]["continuum"], lam=10.0,
    )
    ts_4h_open = to_unix_sec(pd.DatetimeIndex(df_4h.index))
    ts_4h_close = ts_4h_open + 14400

    # --- 1H Layer ---
    pyr_1h = compute_mtf_bb_pyramid(df_1h, scales=DEFAULT_PYRAMID_SCALES)
    lc_1h = pyr_1h["lc"]
    atr_1h = pyr_1h["atr20"]
    h1_vol_z = _expanding_vol_z(atr_1h, min_samples=720, clip_abs=3.0)
    _, d_drop55_1h = compute_dropout_level(lc_1h, 55)
    chs1 = pyr_1h["channels"]
    x_odd_1h = np.column_stack([
        chs1["pos"]["continuum"],
        chs1["slope_mid"]["continuum"],
        chs1["slope_mid"]["root"],
        chs1["curv_mid"]["continuum"],
        d_drop55_1h / (np.sqrt(55.0) * atr_1h + 1e-8),
    ])
    h1_volinter_score = _causal_expanding_vol_inter_scores(
        x_odd_1h, h1_vol_z, lc_1h, horizon=55, purge=168, min_train=2880, refit_step=2160,
        fallback_col=chs1["slope_mid"]["continuum"], lam=10.0,
    )
    ts_1h_open = to_unix_sec(pd.DatetimeIndex(df_1h.index))
    ts_1h_close = ts_1h_open + 3600

    # Causal 4H -> 1H projection (completed 4H bar strictly <= 1H close)
    idx_4h_for_1h = np.searchsorted(ts_4h_close, ts_1h_close, side="right") - 1
    h4_proj_on_1h = np.where(idx_4h_for_1h >= 0, h4_sa_score[np.maximum(idx_4h_for_1h, 0)], np.nan)
    h1_blend_score = np.where(
        np.isfinite(h1_volinter_score) & np.isfinite(h4_proj_on_1h),
        0.5 * (h1_volinter_score / 0.03) + 0.5 * (h4_proj_on_1h / 0.03),
        h1_volinter_score,
    )

    # --- 1M Tape ---
    ts_1m_sec = to_unix_sec(pd.DatetimeIndex(df_1m.index))
    o_1m = df_1m["open"].to_numpy(dtype=float)
    lo_1m = np.log(o_1m)
    lh_1m = np.log(df_1m["high"].to_numpy(dtype=float))
    ll_1m = np.log(df_1m["low"].to_numpy(dtype=float))
    lc_1m = np.log(df_1m["close"].to_numpy(dtype=float))
    atr20_1m = calc_log_atr(lh_1m, ll_1m, lc_1m, period=20)

    return {
        "pyr_1d": pyr_1d,
        "w_har_1d": w_har_1d,
        "k_har_1d": k_har_1d,
        "df_4h": df_4h,
        "pyr_4h": pyr_4h,
        "ts_4h_open": ts_4h_open,
        "ts_4h_close": ts_4h_close,
        "lc_4h": lc_4h,
        "atr_4h": atr_4h,
        "cand_dir_4h": cand_dir_4h,
        "l_rev_4h": l_rev_4h,
        "h4_sa_score": h4_sa_score,
        "d_drop55_4h": d_drop55_4h,
        "ts_1h_open": ts_1h_open,
        "ts_1h_close": ts_1h_close,
        "h1_vol_z": h1_vol_z,
        "h1_blend_score": h1_blend_score,
        "ts_1m_sec": ts_1m_sec,
        "o_1m": o_1m,
        "lo_1m": lo_1m,
        "lh_1m": lh_1m,
        "ll_1m": ll_1m,
        "lc_1m": lc_1m,
        "atr20_1m": atr20_1m,
    }


# ==============================================================================
# SECTION 2: 1M MICRO-TIMING FEATURES & 4H REVERSAL SLEEVE SIMULATOR
# ==============================================================================

def _extract_19f_at_touch(
    ctx: dict[str, Any],
    u_fill: int,
    h4_idx: int,
    h1_idx: int,
    d_val: int,
    res_tr: dict[str, Any],
) -> np.ndarray | None:
    """Compute strictly causal, log-dual even 19f feature vector at 1M touch index u_fill."""
    if u_fill < 96:
        return None
    atr1m = float(ctx["atr20_1m"][u_fill])
    if not np.isfinite(atr1m):
        return None
    atr_safe = max(atr1m, 1e-8)

    lo_1m = ctx["lo_1m"]
    lh_1m = ctx["lh_1m"]
    ll_1m = ctx["ll_1m"]
    lc_1m = ctx["lc_1m"]
    d = float(d_val)

    lc_u = float(lc_1m[u_fill])
    vel5 = d * (lc_u - float(lc_1m[u_fill - 5])) / (np.sqrt(5.0) * atr_safe)
    vel13 = d * (lc_u - float(lc_1m[u_fill - 13])) / (np.sqrt(13.0) * atr_safe)
    decel = vel5 - vel13

    rng1 = max(float(lh_1m[u_fill] - ll_1m[u_fill]), 1e-8)
    wick1 = (
        (min(float(lo_1m[u_fill]), lc_u) - float(ll_1m[u_fill])) / rng1
        if d_val == 1
        else (float(lh_1m[u_fill]) - max(float(lo_1m[u_fill]), lc_u)) / rng1
    )

    h3 = float(np.max(lh_1m[u_fill - 2 : u_fill + 1]))
    l3 = float(np.min(ll_1m[u_fill - 2 : u_fill + 1]))
    rng3 = max(h3 - l3, 1e-8)
    wick3 = (
        (min(float(lo_1m[u_fill - 2]), lc_u) - l3) / rng3
        if d_val == 1
        else (h3 - max(float(lo_1m[u_fill - 2]), lc_u)) / rng3
    )

    def _stoch(idx: int, win: int) -> float:
        hh = float(np.max(lh_1m[idx - win + 1 : idx + 1]))
        ll = float(np.min(ll_1m[idx - win + 1 : idx + 1]))
        sp = hh - ll
        raw = 0.5 if sp <= 1e-12 else float(np.clip((float(lc_1m[idx]) - ll) / sp, 0.0, 1.0))
        return raw if d_val == 1 else (1.0 - raw)

    s13 = _stoch(u_fill, 13)
    s13_prev = _stoch(u_fill - 5, 13)
    s34 = _stoch(u_fill, 34)
    stoch13 = s13 - 0.5
    stoch34 = s34 - 0.5
    stoch_v13 = s13 - s13_prev

    do34 = d * (lc_u - float(lc_1m[u_fill - 33])) / (np.sqrt(34.0) * atr_safe)
    do89 = d * (lc_u - float(lc_1m[u_fill - 88])) / (np.sqrt(89.0) * atr_safe)

    w_now = lc_1m[u_fill - 33 : u_fill + 1]
    sd_now = max(float(np.std(w_now, ddof=0)), 1e-8)
    w_prev = lc_1m[u_fill - 40 : u_fill - 6]
    sd_prev = max(float(np.std(w_prev, ddof=0)), 1e-8)
    bb_w34 = (4.0 * sd_now) / (np.sqrt(34.0) * atr_safe)
    bb_exp34 = (4.0 * sd_now - 4.0 * sd_prev) / (4.0 * sd_prev + 1e-8)

    pb_mins = max(1, int(res_tr["u_fill"]) - int(res_tr["j_brk"]))
    pb_log = float(np.log(1.0 + float(pb_mins)))
    pre_imp = float(res_tr["trail_lift_atr"] + res_tr.get("d_trail_used", 0.50))

    # 4H even context (4 features)
    chs4 = ctx["pyr_4h"]["channels"]
    atr4 = max(float(ctx["atr_4h"][h4_idx]), 1e-8)
    h4_slp = d * float(ctx["h4_sa_score"][h4_idx])
    h4_pos = d * float(chs4["pos"]["continuum"][h4_idx])
    h4_rng = float(chs4["width_norm"]["root"][h4_idx])
    h4_dom = d * float(ctx["d_drop55_4h"][h4_idx]) / (np.sqrt(55.0) * atr4 + 1e-8)

    vz = float(ctx["h1_vol_z"][h1_idx]) if h1_idx >= 0 and np.isfinite(ctx["h1_vol_z"][h1_idx]) else 0.0
    vec = np.array([
        vel5, vel13, decel, wick1, wick3, stoch13, stoch34, stoch_v13,
        do34, do89, bb_w34, bb_exp34, pb_log, pre_imp,
        h4_slp, h4_pos, h4_rng, h4_dom, vz,
    ], dtype=float)
    if not np.all(np.isfinite(vec)):
        return None
    return vec


def sim_4h_swing_trail_sleeve(
    ctx: dict[str, Any],
    delta_conf: float = 0.75,
    d_trail: float = 0.50,
    require_1h_blend: bool = False,
    require_volz_brake: bool = False,
    use_19f_gate: bool = False,
    p_gate_thresh: float = 0.45,
    k_chand: float = 6.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Simulate causal 4H N55 L_swing + 1M dynamic trail-retrace reversal sleeve."""
    ts_4h_close = ctx["ts_4h_close"]
    cand_dir_4h = ctx["cand_dir_4h"]
    l_rev_4h = ctx["l_rev_4h"]
    atr_4h = ctx["atr_4h"]
    h4_sa = ctx["h4_sa_score"]
    ts_1h_close = ctx["ts_1h_close"]
    h1_vol_z = ctx["h1_vol_z"]
    h1_blend = ctx["h1_blend_score"]

    ts_1m_sec = ctx["ts_1m_sec"]
    o_1m = ctx["o_1m"]
    lo_1m = ctx["lo_1m"]
    lh_1m = ctx["lh_1m"]
    ll_1m = ctx["ll_1m"]
    n4 = len(ts_4h_close)
    n1 = len(ts_1m_sec)

    trades: list[dict[str, Any]] = []
    event_pool: list[tuple[int, np.ndarray, float]] = []
    stats = {"candidates": 0, "broken": 0, "filled": 0, "unpinned": 0, "gated_out": 0, "volz_braked": 0}

    next_free_sec = 0
    purge_sec = int(WF_DEFAULT_PURGE_HOURS) * 3600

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

        h1_idx = int(np.searchsorted(ts_1h_close, t_close_sec, side="right")) - 1
        if h1_idx < 0:
            continue
        if require_1h_blend:
            b_v = float(h1_blend[h1_idx])
            if not np.isfinite(b_v) or (float(d_val) * b_v <= 0.0):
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
        if res_tr["unpinned"]:
            stats["unpinned"] += 1

        res_tr["d_trail_used"] = d_trail
        u_fill = int(res_tr["u_fill"])
        ent_sec = int(ts_1m_sec[u_fill]) + 60
        h1_fill = int(np.searchsorted(ts_1h_close, ent_sec, side="right")) - 1
        if h1_fill < 0:
            continue

        if require_volz_brake:
            vz_fill = float(h1_vol_z[h1_fill])
            if np.isfinite(vz_fill) and vz_fill > 0.50:
                stats["volz_braked"] += 1
                next_free_sec = ent_sec + 14400
                continue

        if use_19f_gate:
            x19 = _extract_19f_at_touch(ctx, u_fill, t, h1_fill, d_val, res_tr)
            if x19 is not None:
                # Strictly causal hold label for completed prior events only
                u_24h = int(np.searchsorted(ts_1m_sec, ent_sec + 86400, side="left"))
                if u_24h > u_fill + 1 and u_24h <= n1:
                    l_rev_v = float(l_rev_4h[t])
                    held = (
                        float(np.min(ll_1m[u_fill + 1 : u_24h])) > l_rev_v
                        if d_val == 1
                        else float(np.max(lh_1m[u_fill + 1 : u_24h])) < l_rev_v
                    )
                    hold_y = 1.0 if held else 0.0
                else:
                    hold_y = np.nan

                tr_rows = [
                    (xv, yv) for (esec, xv, yv) in event_pool
                    if esec + 86400 <= ent_sec - purge_sec and np.isfinite(yv)
                ]
                if len(tr_rows) >= 50:
                    x_tr = np.vstack([r[0] for r in tr_rows])
                    y_tr = np.asarray([r[1] for r in tr_rows], dtype=float)
                    if len(np.unique(y_tr)) == 2:
                        probs, _ = fit_predict_logreg_even_with_w(x_tr, y_tr, x19.reshape(1, -1), l2=15.0)
                        p_hold = float(probs[0])
                        if p_hold < p_gate_thresh:
                            stats["gated_out"] += 1
                            if np.isfinite(hold_y):
                                event_pool.append((ent_sec, x19, hold_y))
                            next_free_sec = ent_sec + 14400
                            continue
                if np.isfinite(hold_y):
                    event_pool.append((ent_sec, x19, hold_y))

        p_ent = float(np.exp(res_tr["px_fill"]))
        ext_log = float(res_tr["px_fill"])
        entry_atr = float(atr_4h[t])
        t0_sec = int(ctx["ts_4h_open"][t])

        # Exit management: 1M Chandelier (k_chand * atr_4h) OR 4H SA flip after entry bar
        ex_sec = 0
        p_ex = 0.0
        reason = "eod_flat"
        t_start_4h = int(np.searchsorted(ts_4h_close, ent_sec, side="right")) - 1
        t_start_4h = max(t + 1, t_start_4h)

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


# ==============================================================================
# SECTION 3: GROUP B CORE ENHANCEMENTS (HAR-RV SIZING / SHIELD / 1M RETRACE)
# ==============================================================================

def _sim_donch_har_rv(
    df_1d: pd.DataFrame,
    ctx: dict[str, Any],
    w_arr: np.ndarray,
) -> list[dict[str, Any]]:
    """D55/D20 + 1m Chandelier 4.5 with custom causal weight array (e.g. HAR-RV)."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    lh = np.log(df_1d["high"].to_numpy(dtype=float))
    ll = np.log(df_1d["low"].to_numpy(dtype=float))
    lc = np.log(c)
    atr20 = calc_log_atr(lh, ll, lc, 20)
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
                if fl and np.isfinite(atr20[t]):
                    pos = -1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                    ent_w = float(w_arr[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))
                continue
        elif pos == -1:
            ex = np.isfinite(hi_out[t]) and lc[t] > hi_out[t]
            fl = np.isfinite(hi_in[t]) and lc[t] > hi_in[t]
            if ex or fl:
                trades.append(_make_trade(t0_sec, ent_sec, next_open, -1, p_ent, px, weight=ent_w, reason="donch_flip" if fl else "donch_out"))
                pos = 0
                if fl and np.isfinite(atr20[t]):
                    pos = 1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                    ent_w = float(w_arr[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))
                continue

        if pos == 0 and np.isfinite(atr20[t]):
            if np.isfinite(hi_in[t]) and lc[t] > hi_in[t]:
                pos = 1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                ent_w = float(w_arr[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))
            elif np.isfinite(lo_in[t]) and lc[t] < lo_in[t]:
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


def _sim_tsmom_har_rv(
    df_1d: pd.DataFrame,
    ctx: dict[str, Any],
    w_arr: np.ndarray,
    use_shield: bool = False,
    use_har_k: bool = False,
    use_volz_brake: bool = False,
) -> list[dict[str, Any]]:
    """TSMOM [21,55,89] Deadzone with causal HAR-RV sizing / adaptive shield / 1H vol_z brake."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    pyr = ctx["pyr_1d"]
    lc = pyr["lc"]
    s_lc = pd.Series(lc)
    atr20 = pyr["atr20"]
    c_crv = pyr["channels"]["curv_mid"]["continuum"]
    mats = [np.sign(lc - s_lc.shift(h).to_numpy(dtype=float)) for h in (21, 55, 89)]
    mat = np.column_stack(mats)
    score = np.where(np.all(np.isfinite(mat), axis=1), np.mean(mat, axis=1), np.nan)
    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))

    ts_1m_sec = ctx["ts_1m_sec"]
    o_1m = ctx["o_1m"]
    lh_1m = ctx["lh_1m"]
    ll_1m = ctx["ll_1m"]
    ts_1h_close = ctx["ts_1h_close"]
    h1_vol_z = ctx["h1_vol_z"]

    trades: list[dict[str, Any]] = []
    pos = 0
    p_ent = 0.0
    ent_sec = 0
    t0_sec = 0
    ent_w = 1.0
    entry_atr = 0.0
    ext_log = 0.0
    entry_k = 4.5

    def _update_ext(start_s: int, end_s: int, side: int, cur_ext: float) -> float:
        i0 = int(np.searchsorted(ts_1m_sec, start_s, side="left"))
        i1 = int(np.searchsorted(ts_1m_sec, end_s, side="left"))
        if i0 >= i1:
            return cur_ext
        return max(cur_ext, float(np.max(lh_1m[i0:i1]))) if side == 1 else min(cur_ext, float(np.min(ll_1m[i0:i1])))

    for t in range(90, len(df_1d) - 1):
        cur_day_start = int(ts_sec[t])
        cur_day_end = cur_day_start + 86400

        if pos != 0 and use_shield:
            prev_crv = c_crv[t - 1]
            shield_active = np.isfinite(prev_crv) and (float(pos) * float(prev_crv) > 0.0)
            if shield_active:
                ext_log = _update_ext(max(ent_sec, cur_day_start), cur_day_end, pos, ext_log)
            else:
                k_now = float(ctx["k_har_1d"][t]) if use_har_k else entry_k
                stopped, ex_s, fill_px, ext_log = _scan_1m_chandelier_bar(
                    ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, cur_day_start), cur_day_end, pos, ext_log, k_now, entry_atr
                )
                if stopped:
                    trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_unshielded_chand"))
                    pos = 0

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
            if want != 0 and use_volz_brake:
                h1_idx = int(np.searchsorted(ts_1h_close, next_open, side="right")) - 1
                if h1_idx >= 0 and np.isfinite(h1_vol_z[h1_idx]) and float(h1_vol_z[h1_idx]) > 0.50:
                    want = 0
            if want != 0:
                pos = want; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                ent_w = float(w_arr[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))
                entry_k = float(ctx["k_har_1d"][t]) if use_har_k else 4.5

    if pos != 0:
        last_start = int(ts_sec[-1])
        last_end = last_start + 86400
        stopped = False
        if use_shield:
            prev_crv = c_crv[-2]
            if not (np.isfinite(prev_crv) and (float(pos) * float(prev_crv) > 0.0)):
                k_now = float(ctx["k_har_1d"][-1]) if use_har_k else entry_k
                stopped, ex_s, fill_px, _ = _scan_1m_chandelier_bar(
                    ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, last_start), last_end, pos, ext_log, k_now, entry_atr
                )
                if stopped:
                    trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_unshielded_chand"))
        if not stopped:
            trades.append(_make_trade(t0_sec, ent_sec, last_end, pos, p_ent, float(c[-1]), weight=ent_w, reason="eod_flat"))
    return trades


def _apply_trail_retrace_to_trades(
    trades_src: list[dict[str, Any]],
    ctx: dict[str, Any],
    delta_conf: float = 0.50,
    d_trail: float = 0.35,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Re-execute daily core entry prices via 1M dynamic trail-retrace within [ent_sec, ent_sec+24h)."""
    ts_1m_sec = ctx["ts_1m_sec"]
    o_1m = ctx["o_1m"]
    lo_1m = ctx["lo_1m"]
    lh_1m = ctx["lh_1m"]
    ll_1m = ctx["ll_1m"]
    ts_4h_close = ctx["ts_4h_close"]
    atr_4h = ctx["atr_4h"]
    n1 = len(ts_1m_sec)

    out: list[dict[str, Any]] = []
    n_retraced = 0
    improv_bps: list[float] = []

    for tr in trades_src:
        ent_s = int(tr["entry_sec"])
        ex_s = int(tr["exit_sec"])
        side = 1 if tr["side"] == "long" else -1
        new_ent_s = ent_s
        new_p_ent = float(tr["p_ent"])

        if ex_s - ent_s > 86400:
            h4_idx = int(np.searchsorted(ts_4h_close, ent_s, side="right")) - 1
            i0 = int(np.searchsorted(ts_1m_sec, ent_s, side="left"))
            i_brk = int(np.searchsorted(ts_1m_sec, ent_s + 86400, side="left"))
            if h4_idx >= 0 and np.isfinite(atr_4h[h4_idx]) and i0 < n1 and i_brk > i0:
                res_tr = simulate_trail_retrace_1m(
                    lh_1m, ll_1m, lo_1m,
                    float(np.log(new_p_ent)), float(atr_4h[h4_idx]), side,
                    delta_conf, d_trail, i0, i_brk, max_ret_bars=1440,
                )
                if res_tr["filled"]:
                    u_f = int(res_tr["u_fill"])
                    cand_ent_s = int(ts_1m_sec[u_f]) + 60
                    if cand_ent_s < ex_s - 3600:
                        new_ent_s = cand_ent_s
                        new_p_ent = float(np.exp(res_tr["px_fill"]))
                        n_retraced += 1
                        improv = ((float(tr["p_ent"]) - new_p_ent) / float(tr["p_ent"])) * float(side) * 10000.0
                        improv_bps.append(improv)
                else:
                    # Unfilled after 24h confirm+retrace -> fallback at next day open if well before exit
                    i_fb = int(np.searchsorted(ts_1m_sec, ent_s + 86400, side="left"))
                    if i_fb < n1 and int(ts_1m_sec[i_fb]) + 3600 < ex_s:
                        new_ent_s = int(ts_1m_sec[i_fb])
                        new_p_ent = float(o_1m[i_fb])

        raw_r = ((float(tr["p_ex"]) - new_p_ent) / new_p_ent) if side == 1 else ((new_p_ent - float(tr["p_ex"])) / new_p_ent)
        w = float(tr["weight"])
        out.append({
            **tr,
            "entry_sec": new_ent_s,
            "p_ent": new_p_ent,
            "gross_ret": float(raw_r),
            "net_ret_40": float(raw_r - FEE_40) * w,
            "net_ret_60": float(raw_r - FEE_60) * w,
        })

    info = {
        "n_total": len(trades_src),
        "n_trail_filled": n_retraced,
        "median_improv_bps": round(float(np.median(improv_bps)), 1) if improv_bps else 0.0,
    }
    return out, info


def _combine_weighted_sleeves(sleeves: list[tuple[str, list[dict[str, Any]], float]]) -> list[dict[str, Any]]:
    """Combine arbitrary sleeve trade lists at fixed allocation weights (additive MTM)."""
    out: list[dict[str, Any]] = []
    for tag, tr_list, alloc_w in sleeves:
        for tr in tr_list:
            out.append({
                **tr,
                "weight": float(tr["weight"]) * float(alloc_w),
                "net_ret_40": float(tr["net_ret_40"]) * float(alloc_w),
                "net_ret_60": float(tr["net_ret_60"]) * float(alloc_w),
                "reason": f"{tag}:{tr['reason']}",
            })
    out.sort(key=lambda x: (int(x["t0_sec"]), int(x["entry_sec"]), int(x["exit_sec"]), x["reason"]))
    return out


def run_cs06_suite(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any], pd.DataFrame]:
    """Run 5 verified anchors + 10 pre-registered CS-06 candidates."""
    df_1d = resample_1d(df_1h)
    df_4h = resample_4h(df_1h)
    ctx = build_4layer_context(df_1d, df_4h, df_1h, df_1m)

    ts_1m_sec = ctx["ts_1m_sec"]
    o_1m = ctx["o_1m"]
    lh_1m = ctx["lh_1m"]
    ll_1m = ctx["ll_1m"]

    # Anchors
    tr_bm1 = sim_bm1_donchian(df_1d, 55, 20)
    tr_e3 = sim_cs2_consensus_hysteresis(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, "tsmom", vol_norm=False, k_trail=None)
    tr_a3 = sim_cs2_donch_log(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, n_in=55, n_out=20, k_trail=4.5, vol_norm=False)
    tr_s1 = _sim_tsmom_with_overlay(df_1d, ctx["pyr_1d"], ts_1m_sec, o_1m, lh_1m, ll_1m, overlay="shield_ch45", vol_cap125=False)
    tr_m2 = _build_blend_trades(tr_e3, tr_a3)

    # Group A: 4H N55 L_swing dynamic trail-retrace sleeves
    tr_r1, st_r1 = sim_4h_swing_trail_sleeve(ctx, delta_conf=0.75, d_trail=0.50, require_1h_blend=False, require_volz_brake=False, use_19f_gate=False)
    tr_r2, st_r2 = sim_4h_swing_trail_sleeve(ctx, delta_conf=1.00, d_trail=0.75, require_1h_blend=True, require_volz_brake=False, use_19f_gate=False)
    tr_r3, st_r3 = sim_4h_swing_trail_sleeve(ctx, delta_conf=0.75, d_trail=0.50, require_1h_blend=False, require_volz_brake=True, use_19f_gate=False)
    tr_r4, st_r4 = sim_4h_swing_trail_sleeve(ctx, delta_conf=0.75, d_trail=0.50, require_1h_blend=True, require_volz_brake=True, use_19f_gate=True)

    # Group B: Core enhancements
    tr_e3_har = _sim_tsmom_har_rv(df_1d, ctx, ctx["w_har_1d"], use_shield=False)
    tr_a3_har = _sim_donch_har_rv(df_1d, ctx, ctx["w_har_1d"])
    tr_c1 = _build_blend_trades(tr_e3_har, tr_a3_har)
    tr_c2 = _sim_tsmom_har_rv(df_1d, ctx, np.ones(len(df_1d)), use_shield=True, use_har_k=True, use_volz_brake=True)
    tr_c3_e3, info_c3_e3 = _apply_trail_retrace_to_trades(tr_e3, ctx, delta_conf=0.50, d_trail=0.35)
    tr_c3_a3, info_c3_a3 = _apply_trail_retrace_to_trades(tr_a3, ctx, delta_conf=0.50, d_trail=0.35)
    tr_c3 = _build_blend_trades(tr_c3_e3, tr_c3_a3)

    # Group C: Unified 4-layer portfolios
    tr_p1 = _combine_weighted_sleeves([("M2", tr_m2, 0.75), ("R2", tr_r2, 0.25)])
    tr_p2 = _combine_weighted_sleeves([("M2", tr_m2, 0.75), ("R3", tr_r3, 0.25)])
    tr_p3 = _combine_weighted_sleeves([("C1", tr_c1, 0.40), ("S1", tr_s1, 0.35), ("R3", tr_r3, 0.25)])

    res = {
        "BM1_1d_Donch_55_20": tr_bm1,
        "CS2_E3_TSMOM_Deadzone": tr_e3,
        "CS2_A3_D55_Hybrid_D20_Ch45": tr_a3,
        "CS3_S1_E3_PyrShield_Ch45": tr_s1,
        "CS3_M2_Blend_50E3_50A3": tr_m2,
        "CS6_R1_4HSwing_dc75_dt50_Raw": tr_r1,
        "CS6_R2_4HSwing_dc100_dt75_4H1H": tr_r2,
        "CS6_R3_4HSwing_dc75_dt50_VolZBrake": tr_r3,
        "CS6_R4_4HSwing_dc75_dt50_4LayerGate": tr_r4,
        "CS6_C1_M2_HarRv_VolSize": tr_c1,
        "CS6_C2_S1_HarRv_AdaptShield": tr_c2,
        "CS6_C3_M2_TrailRetrace_Entry": tr_c3,
        "CS6_P1_Blend_M2_75_R2_25": tr_p1,
        "CS6_P2_Blend_M2_75_R3_25": tr_p2,
        "CS6_P3_4Layer_Unified_C1_S1_R3": tr_p3,
    }
    ablation = {
        "R1": st_r1, "R2": st_r2, "R3": st_r3, "R4": st_r4,
        "C3_E3_retrace": info_c3_e3, "C3_A3_retrace": info_c3_a3,
    }
    return res, ctx, ablation, df_1d


# ==============================================================================
# SECTION 4: MANDATORY PRE-RESULT CAUSALITY & DUAL LOG-SYMMETRY AUDITS
# ==============================================================================

def run_cs06_invariant_audits(df_1h: pd.DataFrame, df_1m: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify strict causality and exact dual log-symmetry across all 15 strategies."""
    t0 = time.time()
    print("\n" + "=" * 116)
    print("PRE-RESULT INVARIANT AUDITS: 1) STRICT CAUSALITY  2) DUAL LOG-SYMMETRY (10 CS6_* + 5 ANCHORS)")
    print("=" * 116)

    base_res, base_ctx, ablation, df_1d = run_cs06_suite(df_1h, df_1m)

    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())
    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    pert_res, _, _, _ = run_cs06_suite(df_1h_p, df_1m_p)

    max_caus_diff = 0.0
    for name in base_res:
        pre_a = [t for t in base_res[name] if t["exit_sec"] < t_cut_sec]
        pre_b = [t for t in pert_res[name] if t["exit_sec"] < t_cut_sec]
        assert len(pre_a) == len(pre_b), f"Causality count mismatch on {name}: {len(pre_a)} vs {len(pre_b)}"
        for ta, tb in zip(pre_a, pre_b):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] == tb["side"]
            diff = max(abs(ta["net_ret_40"] - tb["net_ret_40"]), abs(ta["weight"] - tb["weight"]), abs(ta["p_ent"] - tb["p_ent"]))
            max_caus_diff = max(max_caus_diff, diff)
            assert diff == 0.0, f"Causality leak on {name}: {diff}"

    p0 = float(df_1h["close"].iloc[0])
    df_1h_inv = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_inv = invert_ohlc_log_dual(df_1m, p0=p0)
    inv_res, inv_ctx, _, _ = run_cs06_suite(df_1h_inv, df_1m_inv)

    cs6_names = [k for k in base_res if k.startswith("CS6_")]
    strat_sym: dict[str, Any] = {}
    for name in cs6_names:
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

    h4_sa_err = float(np.nanmax(np.abs(base_ctx["h4_sa_score"] + inv_ctx["h4_sa_score"])))
    h1_vz_err = float(np.nanmax(np.abs(base_ctx["h1_vol_z"] - inv_ctx["h1_vol_z"])))
    h1_bl_err = float(np.nanmax(np.abs(base_ctx["h1_blend_score"] + inv_ctx["h1_blend_score"])))
    assert h4_sa_err < 1e-10 and h1_vz_err < 1e-10 and h1_bl_err < 1e-10

    print(f"  [PASS] Strategy Causality (15/15 strategies < 2024-06-01): max_diff = {max_caus_diff:.2e}")
    print(f"  [PASS] Strategy Dual Log-Symmetry (10/10 CS6_* exact Long<->Short flip, 0 mismatches)")
    print(f"  [PASS] 4-Layer Signal Symmetry: h4_sa_odd={h4_sa_err:.2e}, h1_volz_even={h1_vz_err:.2e}, h1_blend_odd={h1_bl_err:.2e} in {time.time()-t0:.1f}s")

    audit = {
        "strategy_causality_max_diff": float(max_caus_diff),
        "strategy_dual_symmetry": strat_sym,
        "signal_4h_sa_odd_max_err": h4_sa_err,
        "signal_1h_vol_z_even_max_err": h1_vz_err,
        "signal_1h_blend_odd_max_err": h1_bl_err,
    }
    return audit, {"res": base_res, "ctx": base_ctx, "ablation": ablation, "df_1d": df_1d}


# ==============================================================================
# SECTION 5: PLOTS & DISCOVERY BLIND MOR SUITE GENERATION
# ==============================================================================

def _plot_cs06_figures(
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    all_daily_rets: dict[str, pd.Series],
    raw_metrics: dict[str, Any],
    block_bounds: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.edgecolor": "#444444"})
    dt_1m = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = np.arange(0, len(dt_1m), 60)
    if sl[-1] != len(dt_1m) - 1:
        sl = np.append(sl, len(dt_1m) - 1)
    dt_ds = dt_1m[sl]

    # Fig 1: Equity & Calmar-MDD Frontier
    fig = plt.figure(figsize=(20, 12), dpi=150)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.22)
    ax1 = fig.add_subplot(gs[0, :])
    palette = {
        "BM1_1d_Donch_55_20": ("#222222", "--", 1.8),
        "CS3_M2_Blend_50E3_50A3": ("#e377c2", "-", 2.3),
        "CS3_S1_E3_PyrShield_Ch45": ("#ff7f0e", "-.", 1.9),
        "CS6_R3_4HSwing_dc75_dt50_VolZBrake": ("#17becf", ":", 1.9),
        "CS6_C1_M2_HarRv_VolSize": ("#1f77b4", "-", 2.0),
        "CS6_C2_S1_HarRv_AdaptShield": ("#9467bd", "--", 1.8),
        "CS6_P2_Blend_M2_75_R3_25": ("#2ca02c", "-", 2.4),
        "CS6_P3_4Layer_Unified_C1_S1_R3": ("#d62728", "-", 2.4),
    }
    for nm, (col, ls, lw) in palette.items():
        rm = raw_metrics[nm]
        ax1.plot(dt_ds, all_eq_1m[nm][sl], color=col, ls=ls, lw=lw,
                 label=f"{nm} (Tot {rm['full_40bps']['tot']:+.1f}%, DD {rm['mtm_mdd']:+.1f}%, Cal {rm['mtm_calmar']:.2f})")
    ax1.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax1.set_title("A. CS-06 (#181) Full 75M Additive 1m MTM Equity Curves (2020-01..2026-03 | 40bps)", fontweight="bold")
    ax1.set_ylabel("Cumulative Net PnL (%)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.0, ncol=2)

    ax2 = fig.add_subplot(gs[1, 0])
    for nm, rm in raw_metrics.items():
        xv = abs(rm["mtm_mdd"])
        yv = rm["full_40bps"]["tot"]
        col = "#d62728" if nm.startswith("CS6_P") else ("#1f77b4" if nm.startswith("CS6_C") else ("#17becf" if nm.startswith("CS6_R") else "#555555"))
        ax2.scatter(xv, yv, s=85, color=col, alpha=0.9, edgecolors="black", linewidths=0.6)
        ax2.annotate(nm.replace("CS6_", "").replace("CS3_", ""), (xv, yv), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
    ax2.set_title("B. Return vs 1m MTM Max Drawdown Frontier", fontweight="bold")
    ax2.set_xlabel("|1m MTM Max DD| (%)")
    ax2.set_ylabel("Total Net Return 40bps (%)")
    ax2.grid(alpha=0.25)

    ax3 = fig.add_subplot(gs[1, 1])
    focus_names = [
        "BM1_1d_Donch_55_20", "CS3_M2_Blend_50E3_50A3", "CS3_S1_E3_PyrShield_Ch45",
        "CS6_R1_4HSwing_dc75_dt50_Raw", "CS6_R3_4HSwing_dc75_dt50_VolZBrake",
        "CS6_C1_M2_HarRv_VolSize", "CS6_P2_Blend_M2_75_R3_25", "CS6_P3_4Layer_Unified_C1_S1_R3",
    ]
    blk_ids = [b["id"] for b in block_bounds]
    mat = np.array([[raw_metrics[nm]["blocks"][bid]["mtm_tot_40"] for bid in blk_ids] for nm in focus_names], dtype=float)
    im = ax3.imshow(mat, cmap="RdYlGn", vmin=-30.0, vmax=90.0, aspect="auto")
    ax3.set_xticks(range(len(blk_ids)))
    ax3.set_xticklabels([b[:2] for b in blk_ids])
    ax3.set_yticks(range(len(focus_names)))
    ax3.set_yticklabels([n.replace("CS6_", "").replace("CS3_", "") for n in focus_names], fontsize=8)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            ax3.text(c, r, f"{mat[r, c]:+.1f}", ha="center", va="center", fontsize=7.5, color="black")
    fig.colorbar(im, ax=ax3, label="Block Net PnL 40bps (%)")
    ax3.set_title("C. Purged WF Block Consistency Heatmap", fontweight="bold")
    fig.savefig(PLOTS_DIR / "obs_cs06_portfolio_scorecard_and_frontier.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: 4-Layer Ablation
    fig2, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(18, 6.5), dpi=150)
    grp_a = [
        "CS6_R1_4HSwing_dc75_dt50_Raw",
        "CS6_R2_4HSwing_dc100_dt75_4H1H",
        "CS6_R3_4HSwing_dc75_dt50_VolZBrake",
        "CS6_R4_4HSwing_dc75_dt50_4LayerGate",
    ]
    x_a = np.arange(len(grp_a))
    ax_a.bar(x_a - 0.18, [raw_metrics[k]["full_40bps"]["tot"] for k in grp_a], width=0.35, color="#17becf", label="Tot40%")
    ax_a.bar(x_a + 0.18, [raw_metrics[k]["mtm_mdd"] for k in grp_a], width=0.35, color="#d62728", label="1mDD%")
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(["R1 Raw", "R2 dc100\n4H+1H", "R3 VolZ\nBrake", "R4 4Layer\n19f Gate"], fontsize=8.5)
    ax_a.axhline(0.0, color="black", lw=0.8)
    ax_a.set_title("Group A: 4H N55 L_swing Trail-Retrace & VolZ / 19f Ablation", fontweight="bold")
    ax_a.set_ylabel("Percent (%)")
    ax_a.legend()
    ax_a.grid(alpha=0.25)

    grp_bc = [
        "CS3_M2_Blend_50E3_50A3",
        "CS6_C1_M2_HarRv_VolSize",
        "CS6_C3_M2_TrailRetrace_Entry",
        "CS3_S1_E3_PyrShield_Ch45",
        "CS6_C2_S1_HarRv_AdaptShield",
        "CS6_P1_Blend_M2_75_R2_25",
        "CS6_P2_Blend_M2_75_R3_25",
        "CS6_P3_4Layer_Unified_C1_S1_R3",
    ]
    x_bc = np.arange(len(grp_bc))
    ax_b.bar(x_bc, [raw_metrics[k]["mtm_calmar"] for k in grp_bc], color=["#888888", "#1f77b4", "#1f77b4", "#888888", "#9467bd", "#2ca02c", "#2ca02c", "#d62728"])
    ax_b.set_xticks(x_bc)
    ax_b.set_xticklabels(["M2", "C1\nHarRV", "C3\n1mRet", "S1", "C2\nAdaptS1", "P1", "P2", "P3\nUnified"], fontsize=8.5)
    ax_b.set_title("Group B & C: Calmar Ratio Across Core Enhancements & Portfolios", fontweight="bold")
    ax_b.set_ylabel("Calmar Ratio (1m MTM)")
    ax_b.grid(alpha=0.25)
    fig2.savefig(PLOTS_DIR / "obs_cs06_4layer_ablation_and_volz_brake.png", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: Correlation Matrix & B5/B6 Validation Zoom
    fig3, (ax_c, ax_z) = plt.subplots(1, 2, figsize=(18, 6.5), dpi=150)
    corr_keys = [
        "BM1_1d_Donch_55_20", "CS3_M2_Blend_50E3_50A3", "CS3_S1_E3_PyrShield_Ch45",
        "CS6_R3_4HSwing_dc75_dt50_VolZBrake", "CS6_C1_M2_HarRv_VolSize",
        "CS6_P2_Blend_M2_75_R3_25", "CS6_P3_4Layer_Unified_C1_S1_R3",
    ]
    df_corr = pd.DataFrame({k.replace("CS6_", "").replace("CS3_", ""): all_daily_rets[k] for k in corr_keys}).corr()
    im_c = ax_c.imshow(df_corr.to_numpy(), cmap="coolwarm", vmin=-0.2, vmax=1.0)
    ax_c.set_xticks(range(len(corr_keys)))
    ax_c.set_xticklabels(df_corr.columns, rotation=30, ha="right", fontsize=8)
    ax_c.set_yticks(range(len(corr_keys)))
    ax_c.set_yticklabels(df_corr.columns, fontsize=8)
    for r in range(len(corr_keys)):
        for c in range(len(corr_keys)):
            ax_c.text(c, r, f"{df_corr.iloc[r, c]:.2f}", ha="center", va="center", fontsize=7.5)
    fig3.colorbar(im_c, ax=ax_c)
    ax_c.set_title("Daily Return Correlation Across Sleeves & Portfolios", fontweight="bold")

    b5_mask = dt_1m >= pd.Timestamp("2025-05-01 00:00:00+00:00")
    dt_val = dt_1m[b5_mask]
    sl_v = np.arange(0, len(dt_val), 60)
    for nm, (col, ls, lw) in palette.items():
        eq_v = all_eq_1m[nm][b5_mask]
        eq_v = eq_v - eq_v[0]
        ax_z.plot(dt_val[sl_v], eq_v[sl_v], color=col, ls=ls, lw=lw, label=nm.replace("CS6_", "").replace("CS3_", ""))
    ax_z.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax_z.set_title("2025-05 .. 2026-03 Validation Era (B5 + B6) Relative Equity", fontweight="bold")
    ax_z.set_ylabel("Cumulative Net PnL since 2025-05 (%)")
    ax_z.legend(fontsize=7.5, loc="upper left")
    ax_z.grid(alpha=0.25)
    fig3.savefig(PLOTS_DIR / "obs_cs06_sleeve_correlation_and_cases.png", bbox_inches="tight")
    plt.close(fig3)


def generate_mor_suite_for_cs06(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    target_trades: list[dict[str, Any]],
    signal_label: str,
) -> dict[str, Any]:
    """Generate 10-case blind Stage A / Stage B MOR suite restricted to Discovery (< 2025-05-01)."""
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    disc_end = pd.Timestamp("2025-04-30 23:59:59+00:00")
    df_1h_disc = df_1h.loc[:disc_end].copy()
    df_1m_disc = df_1m.loc[:disc_end].copy()

    df_1h_feat = mor_tool.calculate_features_1h(df_1h_disc.copy())
    # Mark active entry bars on Discovery 1H timeline (entry_sec - 3600 or nearest prior 1H open)
    ts_1h_sec = to_unix_sec(pd.DatetimeIndex(df_1h_feat.index))
    sig_mask = pd.Series(False, index=df_1h_feat.index)
    disc_cut_sec = int((pd.Timestamp("2025-05-01 00:00:00+00:00") - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())
    for tr in target_trades:
        ent_s = int(tr["entry_sec"])
        if ent_s < disc_cut_sec:
            idx = int(np.searchsorted(ts_1h_sec, ent_s, side="right")) - 1
            if 0 <= idx < len(sig_mask):
                sig_mask.iloc[idx] = True

    cases = mor_tool.extract_mor_candidates(df_1h_feat, sig_mask, seed=42, mfe_th=4.0)
    cases_meta = []
    for c in cases:
        meta = mor_tool.render_case_charts(df_1h_feat, df_1m_disc, c, REVIEW_DIR, mvc_mask=sig_mask, signal_label=signal_label)
        cases_meta.append(meta)
    mor_tool.generate_review_documents(cases_meta, REVIEW_DIR, experiment_id="181", signal_label=signal_label)
    return {
        "n_discovery_1h_bars": int(len(df_1h_feat)),
        "n_signal_1h_bars": int(sig_mask.sum()),
        "n_mor_cases": int(len(cases_meta)),
        "review_dir": str(REVIEW_DIR.relative_to(REPO_ROOT)),
    }


# ==============================================================================
# SECTION 6: MAIN ENTRYPOINT
# ==============================================================================

def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()

    audit, base_bundle = run_cs06_invariant_audits(df_1h, df_1m)
    res = base_bundle["res"]
    ctx = base_bundle["ctx"]
    ablation = base_bundle["ablation"]
    df_1d = base_bundle["df_1d"]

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
    m2_d = all_daily_rets["CS3_M2_Blend_50E3_50A3"]

    print("\n" + "=" * 148)
    print(f"CS-06 (#181) PORTFOLIO SCORECARD (2020-01-01..2026-03-31 | BTC B&H: {btc_full_bh:+.2f}% | SPEC-EVAL-001 v1.0.0)")
    print("=" * 148)
    hdr = f"{'Strategy':35s} | {'N':>4} {'WR%':>6} {'PF':>5} {'Tot40%':>8} {'Tot60%':>8} {'1mDD%':>8} {'Calmar':>6} | {'Long%':>8} {'Shrt%':>8} | {'Blks':>4} {'Purg':>4} {'B5%':>7} {'B6%':>7} | {'pVal':>6} {'rBM1':>5} {'rM2':>5}"
    print(hdr)
    print("-" * len(hdr))

    for name, rm in raw_metrics.items():
        corr_bm1 = round(float(all_daily_rets[name].corr(bm1_d)), 2)
        corr_m2 = round(float(all_daily_rets[name].corr(m2_d)), 2)
        rm["corr_bm1"] = corr_bm1
        rm["corr_m2"] = corr_m2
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
            f"{rm['bootstrap_p']:6.4f} {corr_bm1:+5.2f} {corr_m2:+5.2f}"
        )

    best_cs6 = max(
        [k for k in raw_metrics if k.startswith("CS6_P")],
        key=lambda k: raw_metrics[k]["mtm_calmar"],
    )
    best_tr = res[best_cs6]
    best_rm = raw_metrics[best_cs6]
    best_gross = float(np.mean([t["gross_ret"] for t in best_tr]))
    best_net40 = float(np.mean([t["net_ret_40"] for t in best_tr]))

    _plot_cs06_figures(ts_1m_sec, all_eq_1m, all_daily_rets, raw_metrics, block_bounds)
    mor_info = generate_mor_suite_for_cs06(df_1h, df_1m, best_tr, signal_label=best_cs6)

    metrics_path = EXP_DIR / "metrics.json"
    summary_payload = {
        "issue": 181,
        "spec": "SPEC-EVAL-001 v1.0.0",
        "experiment_id": "CS-06",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "champion_candidate": best_cs6,
        # Top-level deterministic gate keys (agent_eval.py)
        "total_trades": int(best_rm["full_40bps"]["n"]),
        "friction_cost_applied": float(FEE_40),
        "gross_mean_return": round(best_gross, 6),
        "net_mean_return": round(best_net40, 6),
        "win_rate": round(float(best_rm["full_40bps"]["wr"]) / 100.0, 4),
        "profit_factor": float(best_rm["full_40bps"]["pf"]),
        "max_drawdown": round(abs(float(best_rm["mtm_mdd"])) / 100.0, 4),
        "block_bounds": block_bounds,
        "invariants": audit,
        "ablation": ablation,
        "mor_suite": mor_info,
        "strategies": raw_metrics,
        "runtime_sec": round(time.time() - t_all, 2),
    }
    metrics_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] EXP-181 (CS-06) completed in {time.time() - t_all:.1f}s -> {metrics_path}")
    print(f"       Best Portfolio: {best_cs6} | MOR Suite: {mor_info}")


if __name__ == "__main__":
    main()
