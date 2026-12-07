#!/usr/bin/env python3
"""CS-09 (#190): Oracle Ideal-Information Targets (I1*..I5*) & Scale-Free Purged WF Predictability Map.

Implements `CONC-INF-001` (`01_CONCEPTS/ideal-information-hierarchy.md`, #188) empirical audit:
  - Grid: BTCUSD 4H (N ~= 13,692, 2020-01-01 .. 2026-03-31; Final Holdout >= 2026-04-01 100% SEALED)
  - Tier 0 Oracle Targets (I1*..I5*): exact dual-symmetric log-ZigZag, barrier first-passage,
    log-range & safe-floor MAE, boundary Hold/Penetrate, reversal hazard, Kaufman efficiency
  - Tier 2 Scale-Free Feature Families (F1..F5): zero fixed single periods (`233/987/720`)
  - Purged Expanding Walk-Forward (`B2..B6`, strict confirm/horizon purge >= 168h)
  - Economic Lift Audit on real `CS8_P1` / `CS6_P3` OOS trades (`B2..B6`)
  - Mandatory Pre-Result Invariants: causality shock (`max_diff == 0.0`), dual log-symmetry
    (`< 1e-10`, `0` ZigZag pivot mismatches).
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
from scipy.stats import rankdata, spearmanr

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
PLOTS_DIR = EXP_DIR / "plots"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    HOLDOUT_START,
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
exp181 = _load_mod("exp181_mod", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_mod", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")

assert_holdout_sealed = exp171.assert_holdout_sealed
load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
to_unix_sec = exp171.to_unix_sec

fit_predict_even_ridge = exp175.fit_predict_even_ridge
fit_predict_odd_ridge = exp175.fit_predict_odd_ridge
fit_predict_logreg_even_with_w = exp175.fit_predict_logreg_even_with_w

EXT_1H_SCALES = exp186.EXT_1H_SCALES
CLIFF_1H_SCALES = exp186.CLIFF_1H_SCALES
CLIFF_4H_SCALES: tuple[int, ...] = (21, 34, 55, 89, 144)
PHASE_4H_SCALES: tuple[int, ...] = (8, 13, 21, 34, 55, 89)
INTERSECT_4H_PAIRS: tuple[tuple[int, int], ...] = ((8, 13), (13, 21), (21, 34), (34, 55), (55, 89), (89, 144))


# ==============================================================================
# SECTION 1: EXACT DUAL-SYMMETRIC LOG ZIGZAG & TIER 0 ORACLE TARGETS (I1*..I5*)
# ==============================================================================

def compute_symmetric_log_zigzag(
    lh: np.ndarray,
    ll: np.ndarray,
    lc: np.ndarray,
    delta_log: float = 0.08,
) -> dict[str, Any]:
    """Extract exact dual log-symmetric ZigZag pivots with lock confirmation bars."""
    n = len(lc)
    if n < 3:
        return {"pivots": [], "leg_dir": np.zeros(n), "next_piv_idx": np.full(n, -1), "next_confirm_idx": np.full(n, -1), "time_to_rev": np.full(n, np.nan), "rem_amp_frac": np.full(n, np.nan)}

    hi0 = float(lh[0])
    hi_idx = 0
    lo0 = float(ll[0])
    lo_idx = 0
    direction = 0
    pivots: list[dict[str, Any]] = []  # (idx, px, dir=+1 high / -1 low, confirm_idx)

    cur_ext = 0.0
    cur_idx = 0
    for t in range(1, n):
        ht = float(lh[t])
        lt = float(ll[t])
        if direction == 0:
            if ht > hi0:
                hi0 = ht
                hi_idx = t
            if lt < lo0:
                lo0 = lt
                lo_idx = t
            up_mv = hi0 - lo0
            dn_mv = hi0 - lt
            up_from_lo = ht - lo0
            # Detect initial move >= delta_log identically in dual mirror
            up_trig = up_from_lo >= delta_log
            dn_trig = dn_mv >= delta_log
            if up_trig and dn_trig:
                if up_from_lo >= dn_mv:
                    direction = 1
                    pivots.append({"idx": lo_idx, "px": lo0, "dir": -1, "confirm_idx": t})
                    cur_ext = ht
                    cur_idx = t
                else:
                    direction = -1
                    pivots.append({"idx": hi_idx, "px": hi0, "dir": 1, "confirm_idx": t})
                    cur_ext = lt
                    cur_idx = t
            elif up_trig:
                direction = 1
                pivots.append({"idx": lo_idx, "px": lo0, "dir": -1, "confirm_idx": t})
                cur_ext = ht
                cur_idx = t
            elif dn_trig:
                direction = -1
                pivots.append({"idx": hi_idx, "px": hi0, "dir": 1, "confirm_idx": t})
                cur_ext = lt
                cur_idx = t
        elif direction == 1:
            if ht > cur_ext:
                cur_ext = ht
                cur_idx = t
            if cur_ext - lt >= delta_log:
                pivots.append({"idx": cur_idx, "px": cur_ext, "dir": 1, "confirm_idx": t})
                direction = -1
                cur_ext = lt
                cur_idx = t
        else:
            if lt < cur_ext:
                cur_ext = lt
                cur_idx = t
            if ht - cur_ext >= delta_log:
                pivots.append({"idx": cur_idx, "px": cur_ext, "dir": -1, "confirm_idx": t})
                direction = 1
                cur_ext = ht
                cur_idx = t

    leg_dir = np.zeros(n, dtype=float)
    next_piv_idx = np.full(n, -1, dtype=int)
    next_confirm_idx = np.full(n, -1, dtype=int)
    time_to_rev = np.full(n, np.nan, dtype=float)
    rem_amp_frac = np.full(n, np.nan, dtype=float)

    for k in range(len(pivots) - 1):
        p0 = pivots[k]
        p1 = pivots[k + 1]
        i0 = int(p0["idx"])
        i1 = int(p1["idx"])
        ld = float(-p0["dir"])  # after low (-1) comes up-leg (+1)
        leg_amp = max(abs(float(p1["px"]) - float(p0["px"])), delta_log, 1e-8)
        for t in range(i0, i1):
            leg_dir[t] = ld
            next_piv_idx[t] = i1
            next_confirm_idx[t] = int(p1["confirm_idx"])
            time_to_rev[t] = float(i1 - t)
            rem_amp_frac[t] = float(np.clip(((float(p1["px"]) - float(lc[t])) * ld) / leg_amp, 0.0, 1.5))

    return {
        "pivots": pivots,
        "leg_dir": leg_dir,
        "next_piv_idx": next_piv_idx,
        "next_confirm_idx": next_confirm_idx,
        "time_to_rev": time_to_rev,
        "rem_amp_frac": rem_amp_frac,
    }


def build_oracle_targets_4h(
    df_4h: pd.DataFrame,
    pyr_4h: dict[str, Any],
    anchor_4h: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute strictly causal-horizon, log-dual symmetric Tier 0 Oracle targets I1*..I5* on 4H."""
    lc = pyr_4h["lc"]
    lh = np.log(df_4h["high"].to_numpy(dtype=float))
    ll = np.log(df_4h["low"].to_numpy(dtype=float))
    atr = pyr_4h["atr20"]
    n = len(lc)
    H = 42  # 42 * 4H = 7 days
    H_lvl = 24  # 24 * 4H = 4 days for level hold vs break

    # Allocate all targets
    y_i1_ret7d = np.full(n, np.nan, dtype=float)
    y_i1_fp3_pm = np.full(n, np.nan, dtype=float)
    y_i2_log_rv7d = np.full(n, np.nan, dtype=float)
    y_i2_sym_mae7d = np.full(n, np.nan, dtype=float)
    y_i5_eff_ratio = np.full(n, np.nan, dtype=float)
    y_i5_macro_trend = np.full(n, np.nan, dtype=float)

    abs_diffs = np.abs(np.diff(lc, prepend=lc[0]))
    for t in range(30, n - H):
        a = atr[t]
        if not np.isfinite(a) or a <= 1e-8:
            continue
        ref = float(lc[t])
        ret_log = float(lc[t + H]) - ref
        y_i1_ret7d[t] = ret_log / a

        up_ex = (lh[t + 1 : t + H + 1] - ref) / a
        dn_ex = (ref - ll[t + 1 : t + H + 1]) / a
        fp_pm = np.nan
        for k in range(H):
            if up_ex[k] >= 3.0 and dn_ex[k] >= 3.0:
                fp_pm = 1.0 if ret_log >= 0.0 else -1.0
                break
            if up_ex[k] >= 3.0:
                fp_pm = 1.0
                break
            if dn_ex[k] >= 3.0:
                fp_pm = -1.0
                break
        if not np.isfinite(fp_pm):
            fp_pm = 1.0 if ret_log >= 0.0 else -1.0
        y_i1_fp3_pm[t] = fp_pm

        max_hi = float(np.max(lh[t + 1 : t + H + 1]))
        min_lo = float(np.min(ll[t + 1 : t + H + 1]))
        rng_atr = max((max_hi - min_lo) / a, 1e-4)
        y_i2_log_rv7d[t] = float(np.log(rng_atr))

        up_amp = max(0.0, (max_hi - ref) / a)
        dn_amp = max(0.0, (ref - min_lo) / a)
        y_i2_sym_mae7d[t] = float(min(up_amp, dn_amp))

        path_len = float(np.sum(abs_diffs[t + 1 : t + H + 1]))
        y_i5_eff_ratio[t] = float(min(1.0, abs(ret_log) / max(path_len, 1e-8)))
        y_i5_macro_trend[t] = 1.0 if (abs(ret_log) / a) >= 4.0 else 0.0

    # I3*: Boundary Hold vs Break at causal scale-free multi-scale swing boundary tests
    l_up_prev = pd.Series(anchor_4h["l_swing_up_sf"]).shift(1).to_numpy(dtype=float)
    l_dn_prev = pd.Series(anchor_4h["l_swing_dn_sf"]).shift(1).to_numpy(dtype=float)
    y_i3_lvl_hold = np.full(n, np.nan, dtype=float)
    lvl_test_dir = np.zeros(n, dtype=int)  # +1 support bounce up test, -1 resistance bounce down test

    for t in range(30, n - H_lvl):
        a = atr[t]
        lu = l_up_prev[t]
        ld = l_dn_prev[t]
        if not (np.isfinite(a) and a > 1e-8 and np.isfinite(lu) and np.isfinite(ld)):
            continue
        test_res = (lh[t] >= lu - 0.10 * a) and (lc[t - 1] < lu)
        test_sup = (ll[t] <= ld + 0.10 * a) and (lc[t - 1] > ld)
        if test_sup and not test_res:
            d_b = 1
            lvl = ld
        elif test_res and not test_sup:
            d_b = -1
            lvl = lu
        else:
            continue
        lvl_test_dir[t] = d_b
        # Hold/bounce (+2 ATR from close or +2 ATR above lvl before breaking 2 ATR past lvl)
        hold_val = np.nan
        ref_t = float(lc[t])
        for k in range(1, H_lvl + 1):
            if d_b == 1:
                fav = (lh[t + k] - ref_t) / a
                adv = (lvl - ll[t + k]) / a
            else:
                fav = (ref_t - ll[t + k]) / a
                adv = (lh[t + k] - lvl) / a
            if adv >= 2.0 and fav >= 2.0:
                hold_val = 0.0
                break
            if adv >= 2.0:
                hold_val = 0.0
                break
            if fav >= 2.0:
                hold_val = 1.0
                break
        if not np.isfinite(hold_val):
            end_ex = ((lc[t + H_lvl] - lvl) * float(d_b)) / a
            hold_val = 1.0 if end_ex > 0.0 else 0.0
        y_i3_lvl_hold[t] = hold_val

    # I4*: ZigZag (delta_log = 0.08 meso, 0.16 macro reference) Reversal Hazard
    zz_meso = compute_symmetric_log_zigzag(lh, ll, lc, delta_log=0.08)
    zz_macro = compute_symmetric_log_zigzag(lh, ll, lc, delta_log=0.16)
    t_rev = zz_meso["time_to_rev"]
    rem_f = zz_meso["rem_amp_frac"]
    y_i4_rev_near = np.where(np.isfinite(t_rev), np.where(t_rev <= 18.0, 1.0, 0.0), np.nan)
    y_i4_exhaust = np.where(np.isfinite(rem_f), np.where(rem_f < 0.25, 1.0, 0.0), np.nan)

    return {
        "Y_I1_ret7d": y_i1_ret7d,
        "Y_I1_fp3_pm": y_i1_fp3_pm,
        "Y_I2_log_rv7d": y_i2_log_rv7d,
        "Y_I2_sym_mae7d": y_i2_sym_mae7d,
        "Y_I3_lvl_hold": y_i3_lvl_hold,
        "lvl_test_dir": lvl_test_dir,
        "Y_I4_rev_near": y_i4_rev_near,
        "Y_I4_exhaust": y_i4_exhaust,
        "Y_I4_confirm_idx": zz_meso["next_confirm_idx"],
        "zz_meso": zz_meso,
        "zz_macro": zz_macro,
        "Y_I5_eff_ratio": y_i5_eff_ratio,
        "Y_I5_macro_trend": y_i5_macro_trend,
    }


# ==============================================================================
# SECTION 2: SCALE-FREE TIER 2 FEATURE FAMILIES (F1..F5, ODD / EVEN SEPARATION)
# ==============================================================================

def _project_causal_series(src_vals: np.ndarray, src_close_sec: np.ndarray, target_close_sec: np.ndarray) -> np.ndarray:
    """Strictly causal right-closed projection from src timeline onto target timeline."""
    idx = np.searchsorted(src_close_sec, target_close_sec, side="right") - 1
    out = np.full(len(target_close_sec), np.nan, dtype=float)
    valid = idx >= 0
    out[valid] = src_vals[idx[valid]]
    return out


def build_scalefree_feature_families_4h(
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
    base_ctx: dict[str, Any],
    sf_ctx: dict[str, Any],
) -> dict[str, Any]:
    """Construct strictly causal, scale-free, exact Odd/Even Tier 2 feature families on 4H."""
    pyr_4h = base_ctx["pyr_4h"]
    chs4 = pyr_4h["channels"]
    lc4 = pyr_4h["lc"]
    lh4 = np.log(df_4h["high"].to_numpy(dtype=float))
    ll4 = np.log(df_4h["low"].to_numpy(dtype=float))
    atr4 = pyr_4h["atr20"]
    n4 = len(df_4h)

    ts_4h_close = base_ctx["ts_4h_close"]
    ts_1h_close = base_ctx["ts_1h_close"]
    ts_1d_open = to_unix_sec(pd.DatetimeIndex(df_1d.index))
    ts_1d_close = ts_1d_open + 86400

    # --- F1_Pyramid_Geom ---
    pyr_1d = base_ctx["pyr_1d"]
    chs1d = pyr_1d["channels"]
    f1_odd_1d = {
        "d1_pos_cont": _project_causal_series(chs1d["pos"]["continuum"], ts_1d_close, ts_4h_close),
        "d1_slp_cont": _project_causal_series(chs1d["slope_mid"]["continuum"], ts_1d_close, ts_4h_close),
        "d1_curv_cont": _project_causal_series(chs1d["curv_mid"]["continuum"], ts_1d_close, ts_4h_close),
    }
    f1_even_1d = {
        "d1_sq_cont": _project_causal_series(chs1d["sq_pct"]["continuum"], ts_1d_close, ts_4h_close),
        "d1_w_cont": _project_causal_series(chs1d["width_norm"]["continuum"], ts_1d_close, ts_4h_close),
    }
    f1_odd_1h = {
        "h1_pos_cont": _project_causal_series(sf_ctx["pos_cont_1h"], ts_1h_close, ts_4h_close),
        "h1_slp_cont": _project_causal_series(sf_ctx["slp_cont_1h"], ts_1h_close, ts_4h_close),
    }
    f1_even_1h = {
        "h1_sq_cont": _project_causal_series(sf_ctx["sq_pct_cont_1h"], ts_1h_close, ts_4h_close),
        "h1_abs_pos_cont": np.abs(f1_odd_1h["h1_pos_cont"]),
        "h1_abs_slp_cont": np.abs(f1_odd_1h["h1_slp_cont"]),
    }

    pos_f4 = chs4["pos"]["fast"]
    pos_c4 = chs4["pos"]["continuum"]
    slp_c4 = chs4["slope_mid"]["continuum"]
    crv_c4 = chs4["curv_mid"]["continuum"]
    shr_p4 = chs4["pos"]["shear"]
    w_f4 = chs4["width_norm"]["fast"]
    w_c4 = chs4["width_norm"]["continuum"]

    f1_odd = {
        **f1_odd_1d,
        "h4_pos_fast": pos_f4,
        "h4_pos_cont": pos_c4,
        "h4_slp_cont": slp_c4,
        "h4_curv_cont": crv_c4,
        "h4_pos_shear": shr_p4,
        **f1_odd_1h,
    }
    f1_even = {
        **f1_even_1d,
        "h4_sq_fast": chs4["sq_pct"]["fast"],
        "h4_sq_cont": chs4["sq_pct"]["continuum"],
        "h4_w_cont": w_c4,
        "h4_exp_fast": chs4["exp_rate"]["fast"],
        "h4_abs_pos_cont": np.abs(pos_c4),
        "h4_abs_slp_cont": np.abs(slp_c4),
        "h4_abs_pos_shear": np.abs(shr_p4),
        **f1_even_1h,
    }

    # --- F2_Vol_Energy (Strictly Even) ---
    har_1d = exp181.build_har_rv_matrix(df_1d)
    har_vol_1d = (
        0.25 * har_1d["rv_5"].to_numpy(dtype=float)
        + 0.50 * har_1d["rv_21"].to_numpy(dtype=float)
        + 0.25 * har_1d["parkinson_5"].to_numpy(dtype=float)
    )
    atr5_4 = calc_log_atr(lh4, ll4, lc4, period=5)
    vol_z_4h = exp181._expanding_vol_z(atr4, min_samples=180, clip_abs=3.0)
    w_c4_s3 = pd.Series(w_c4).shift(3).to_numpy(dtype=float)
    f2_even = {
        "d1_har_vol": np.log(np.maximum(_project_causal_series(har_vol_1d, ts_1d_close, ts_4h_close), 1e-6)),
        "h1_vol_z": _project_causal_series(base_ctx["h1_vol_z"], ts_1h_close, ts_4h_close),
        "h4_vol_z": vol_z_4h,
        "h4_log_atr20": np.log(np.maximum(atr4, 1e-6)),
        "h4_atr5_20_ratio": np.log(np.maximum(atr5_4, 1e-6) / np.maximum(atr4, 1e-6)),
        "h4_w_cont_chg3": w_c4 - w_c4_s3,
    }

    # --- F3_Boundary_Memory (Multi-Scale Cliff Density + Vacuum Spread + Opposite-Slope Future Intersection) ---
    cliff_4h = exp186.compute_multiscale_cliff_density(lc4, atr4, cliff_scales=CLIFF_4H_SCALES, cliff_thresh_atr=1.0)
    bs4 = pyr_4h["base_scales"]
    mid_mat = np.column_stack([bs4[k]["mid_log"] for k in (21, 34, 55, 89, 144)])
    fin_m = np.isfinite(mid_mat)
    cnt_m = np.sum(fin_m, axis=1)
    ribbon_mean = np.where(cnt_m > 0, np.nanmean(mid_mat, axis=1), np.nan)
    ribbon_std = np.where(cnt_m >= 3, np.nanstd(mid_mat, axis=1), np.nan)
    rib_asym = (lc4 - ribbon_mean) / np.maximum(atr4, 1e-8)
    rib_spread = ribbon_std / np.maximum(atr4, 1e-8)

    lu = sf_ctx["l_swing_up_sf"]
    ld = sf_ctx["l_swing_dn_sf"]
    rng_sw = np.maximum(lu - ld, 1e-8)
    bnd_bias = ((lu - lc4) - (lc4 - ld)) / rng_sw  # strictly ODD

    # Opposite-slope future intersection proxy across adjacent scale pairs
    urg_list = []
    room_list = []
    for ks, kl in INTERSECT_4H_PAIRS:
        ds = int(bs4[ks]["d_k"][0])
        dl = int(bs4[kl]["d_k"][0])
        ms = bs4[ks]["mid_log"]
        ml = bs4[kl]["mid_log"]
        vs = (ms - pd.Series(ms).shift(ds).to_numpy(dtype=float)) / float(ds)
        vl = (ml - pd.Series(ml).shift(dl).to_numpy(dtype=float)) / float(dl)
        dv = vs - vl
        opp = np.isfinite(vs) & np.isfinite(vl) & (vs * vl < 0.0) & (np.abs(dv) > 1e-10)
        tau = np.where(opp, -(ms - ml) / np.where(opp, dv, 1.0), np.nan)
        valid_ix = opp & (tau > 0.0) & (tau <= 4.0 * float(kl))
        urg_k = np.where(valid_ix, 1.0 / (1.0 + tau / float(kl)), 0.0)
        p_star = ms + vs * np.where(valid_ix, tau, 0.0)
        room_k = np.where(valid_ix, np.tanh(((p_star - lc4) / np.maximum(atr4, 1e-8)) / 3.0), 0.0)
        # Keep NaN during warmup
        warm = np.isfinite(vs) & np.isfinite(vl) & np.isfinite(atr4)
        urg_list.append(np.where(warm, urg_k, np.nan))
        room_list.append(np.where(warm, room_k, np.nan))

    ix_urgency = np.nanmean(np.column_stack(urg_list), axis=1)
    ix_room_signed = np.nanmean(np.column_stack(room_list), axis=1)

    f3_odd = {
        "h4_ribbon_asym": rib_asym,
        "h4_bnd_bias": bnd_bias,
        "h4_ix_room_signed": ix_room_signed,
    }
    f3_even = {
        "h1_cliff_den": _project_causal_series(sf_ctx["sf_cliff_density"], ts_1h_close, ts_4h_close),
        "h1_cliff_max": _project_causal_series(sf_ctx["sf_cliff_max_mag"], ts_1h_close, ts_4h_close),
        "h4_cliff_den": cliff_4h["sf_cliff_density"],
        "h4_cliff_max": cliff_4h["sf_cliff_max_mag"],
        "h4_ribbon_spread": rib_spread,
        "h4_ix_urgency": ix_urgency,
    }

    # --- F4_Phase_Osc (Multi-Scale Stoch_d Continuum & Velocity) ---
    stoch_d_list = []
    for k in PHASE_4H_SCALES:
        hh_k = pd.Series(lh4).rolling(k, min_periods=k).max().to_numpy(dtype=float)
        ll_k = pd.Series(ll4).rolling(k, min_periods=k).min().to_numpy(dtype=float)
        sp_k = hh_k - ll_k
        raw_k = np.where(np.isfinite(sp_k), np.where(sp_k > 1e-12, np.clip((lc4 - ll_k) / sp_k, 0.0, 1.0), 0.5) - 0.5, np.nan)
        sm_k = pd.Series(raw_k).rolling(3, min_periods=3).mean().to_numpy(dtype=float)
        stoch_d_list.append(sm_k)
    st_mat = np.column_stack(stoch_d_list)
    st_cont = np.nanmean(st_mat, axis=1)
    st_fast = np.nanmean(st_mat[:, :2], axis=1)
    st_macro = np.nanmean(st_mat[:, -2:], axis=1)
    st_shear = st_fast - st_macro
    st_vel = st_cont - pd.Series(st_cont).shift(3).to_numpy(dtype=float)

    f4_odd = {
        "h4_stoch_d_cont": st_cont,
        "h4_stoch_d_vel3": st_vel,
        "h4_stoch_shear": st_shear,
    }
    f4_even = {
        "h4_abs_stoch_cont": np.abs(st_cont),
        "h4_mean_abs_stoch": np.nanmean(np.abs(st_mat), axis=1),
        "h4_abs_stoch_vel3": np.abs(st_vel),
        "h4_abs_stoch_shear": np.abs(st_shear),
    }

    # --- F5_Age_Hazard (Leg Maturity & Overextension Product) ---
    age = np.full(n4, np.nan, dtype=float)
    leg_exc = np.full(n4, np.nan, dtype=float)
    last_flip = -1
    prev_sign = 0
    for t in range(n4):
        p = pos_c4[t]
        if not np.isfinite(p) or not np.isfinite(atr4[t]):
            continue
        sgn = 1 if p >= 0.0 else -1
        if prev_sign == 0 or sgn != prev_sign:
            last_flip = t
            prev_sign = sgn
        dt_age = t - last_flip
        age[t] = float(np.log1p(dt_age))
        leg_exc[t] = (float(lc4[t]) - float(lc4[last_flip])) / max(float(atr4[t]), 1e-8)

    h1_pos_m_4h = _project_causal_series(sf_ctx["pos_macro_1h"], ts_1h_close, ts_4h_close)
    overext_prod = np.abs(f1_odd_1d["d1_pos_cont"]) * np.abs(h1_pos_m_4h)
    comp_exp_ratio = w_f4 / np.maximum(w_c4, 1e-6)

    f5_odd = {
        "h4_leg_excursion_atr": leg_exc,
    }
    f5_even = {
        "h4_leg_log_age": age,
        "h4_abs_leg_excursion": np.abs(leg_exc),
        "sf_overext_prod": overext_prod,
        "h4_comp_exp_ratio": comp_exp_ratio,
    }

    families = {
        "F1_Pyramid_Geom": {"odd": f1_odd, "even": f1_even},
        "F2_Vol_Energy": {"odd": {}, "even": f2_even},
        "F3_Boundary_Memory": {"odd": f3_odd, "even": f3_even},
        "F4_Phase_Osc": {"odd": f4_odd, "even": f4_even},
        "F5_Age_Hazard": {"odd": f5_odd, "even": f5_even},
    }
    all_odd = {}
    all_even = {}
    for fk, fd in families.items():
        all_odd.update(fd["odd"])
        all_even.update(fd["even"])
    families["F_All_ScaleFree"] = {"odd": all_odd, "even": all_even}

    def _to_mat(d_cols: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
        names = list(d_cols.keys())
        if not names:
            return [], np.zeros((n4, 0), dtype=float)
        return names, np.column_stack([d_cols[nm] for nm in names])

    out_mats = {}
    for fk, fd in families.items():
        onm, omat = _to_mat(fd["odd"])
        enm, emat = _to_mat(fd["even"])
        out_mats[fk] = {"odd_names": onm, "odd_mat": omat, "even_names": enm, "even_mat": emat}
    return out_mats


# ==============================================================================
# SECTION 3: ZERO-INTERCEPT ODD LOGISTIC + PURGED EXPANDING WF AUDIT
# ==============================================================================

def fit_predict_even_logreg(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    l2: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Newton-IRLS L2 logistic regression on standardized even features."""
    x_tr_a = np.asarray(x_tr, dtype=float)
    y_tr_a = np.asarray(y_tr, dtype=float)
    x_te_a = np.asarray(x_te, dtype=float)
    n_tr = float(len(y_tr_a))

    mu = np.mean(x_tr_a, axis=0)
    sd = np.where(np.std(x_tr_a, axis=0) > 1e-12, np.std(x_tr_a, axis=0), 1.0)
    x_tr_s = (x_tr_a - mu) / sd
    x_te_s = (x_te_a - mu) / sd
    p = x_tr_s.shape[1]

    x_aug = np.column_stack([x_tr_s, np.ones(len(y_tr_a), dtype=float)])
    reg = np.diag(np.concatenate([np.full(p, l2 / n_tr), [0.0]]))
    theta = np.zeros(p + 1, dtype=float)
    eye = 1e-12 * np.eye(p + 1, dtype=float)

    for _ in range(30):
        logits = np.clip(x_aug @ theta, -35.0, 35.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = (x_aug.T @ (probs - y_tr_a)) / n_tr + reg @ theta
        if float(np.max(np.abs(grad))) < 1e-13:
            break
        w_ir = np.maximum(probs * (1.0 - probs), 1e-12) / n_tr
        hess = (x_aug.T * w_ir) @ x_aug + reg + eye
        theta -= np.linalg.solve(hess, grad)

    w_opt = theta[:-1]
    b_opt = float(theta[-1])
    te_logits = np.clip(x_te_s @ w_opt + b_opt, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-te_logits)), w_opt


def fit_predict_odd_logreg(
    x_tr: np.ndarray,
    y_pm1_tr: np.ndarray,
    x_te: np.ndarray,
    l2: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-intercept Newton-IRLS L2 logistic regression on odd features (exact p(-x)=1-p(x))."""
    x_tr_a = np.asarray(x_tr, dtype=float)
    y_a = np.asarray(y_pm1_tr, dtype=float)
    x_te_a = np.asarray(x_te, dtype=float)
    n_tr = float(len(y_a))

    rms = np.sqrt(np.mean(x_tr_a * x_tr_a, axis=0))
    rms = np.where(rms > 1e-12, rms, 1.0)
    x_tr_s = x_tr_a / rms
    x_te_s = x_te_a / rms

    d = x_tr_s.shape[1]
    yx = y_a[:, None] * x_tr_s  # strictly invariant under (x,y)->(-x,-y)
    reg = (l2 / n_tr) * np.eye(d, dtype=float)
    w = np.zeros(d, dtype=float)
    eye = 1e-12 * np.eye(d, dtype=float)

    for _ in range(30):
        z = np.clip(yx @ w, -35.0, 35.0)
        sig_pos = 1.0 / (1.0 + np.exp(-z))
        sig_neg = 1.0 - sig_pos
        grad = -(yx.T @ sig_neg) / n_tr + (l2 / n_tr) * w
        if float(np.max(np.abs(grad))) < 1e-13:
            break
        w_ir = np.maximum(sig_pos * sig_neg, 1e-12) / n_tr
        hess = (yx.T * w_ir) @ yx + reg + eye
        w -= np.linalg.solve(hess, grad)

    raw_te = x_te_s @ w
    prob_up = 1.0 / (1.0 + np.exp(np.clip(-raw_te, -35.0, 35.0)))
    return prob_up, raw_te


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float) > 0.5
    n_pos = int(np.sum(y))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(np.asarray(y_score, dtype=float), method="average")
    return float((np.sum(ranks[y]) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def _pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float) > 0.5
    n_pos = int(np.sum(y))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-np.asarray(y_score, dtype=float), kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord)
    prec = tp / np.arange(1, len(y_ord) + 1)
    return float(np.sum(prec[y_ord]) / float(n_pos))


def _brier_skill(y_bin: np.ndarray, p_hat: np.ndarray) -> float:
    base = float(np.mean(y_bin))
    bs_ref = float(np.mean((y_bin - base) ** 2))
    if bs_ref <= 1e-12:
        return 0.0
    bs_mod = float(np.mean((y_bin - p_hat) ** 2))
    return (1.0 - bs_mod / bs_ref) * 100.0


def run_purged_wf_predictability_map(
    df_4h: pd.DataFrame,
    feat_mats: dict[str, Any],
    targets: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate 9 Oracle Targets x 6 Feature Families via strict Purged Expanding WF (B2..B6)."""
    ts_4h_open = to_unix_sec(pd.DatetimeIndex(df_4h.index))
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    purge_bars = 42  # 42 * 4H = 168h

    blk_slices: list[tuple[str, int, int]] = []
    for bid, s_str, e_str in WF_DEV_BLOCKS:
        s_sec = int((pd.Timestamp(f"{s_str} 00:00:00+00:00") - epoch).total_seconds())
        e_sec = int((pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1) - epoch).total_seconds())
        i0 = int(np.searchsorted(ts_4h_open, s_sec, side="left"))
        i1 = int(np.searchsorted(ts_4h_open, e_sec, side="left"))
        blk_slices.append((bid, i0, i1))

    target_specs = [
        {"id": "Y_I1_ret7d", "group": "I1_DirAsym", "kind": "reg", "sym": "odd", "horizon": 42, "confirm_arr": None},
        {"id": "Y_I1_fp3_pm", "group": "I1_DirAsym", "kind": "clf_odd", "sym": "odd", "horizon": 42, "confirm_arr": None},
        {"id": "Y_I2_log_rv7d", "group": "I2_RangeVol", "kind": "reg", "sym": "even", "horizon": 42, "confirm_arr": None},
        {"id": "Y_I2_sym_mae7d", "group": "I2_RangeVol", "kind": "reg", "sym": "even", "horizon": 42, "confirm_arr": None},
        {"id": "Y_I3_lvl_hold", "group": "I3_LevelHold", "kind": "clf_even", "sym": "even", "horizon": 24, "confirm_arr": None},
        {"id": "Y_I4_rev_near", "group": "I4_RevHazard", "kind": "clf_even", "sym": "even", "horizon": 42, "confirm_arr": targets["Y_I4_confirm_idx"]},
        {"id": "Y_I4_exhaust", "group": "I4_RevHazard", "kind": "clf_even", "sym": "even", "horizon": 42, "confirm_arr": targets["Y_I4_confirm_idx"]},
        {"id": "Y_I5_eff_ratio", "group": "I5_ScaleEff", "kind": "reg", "sym": "even", "horizon": 42, "confirm_arr": None},
        {"id": "Y_I5_macro_trend", "group": "I5_ScaleEff", "kind": "clf_even", "sym": "even", "horizon": 42, "confirm_arr": None},
    ]

    fam_order = [
        "F1_Pyramid_Geom",
        "F2_Vol_Energy",
        "F3_Boundary_Memory",
        "F4_Phase_Osc",
        "F5_Age_Hazard",
        "F_All_ScaleFree",
    ]

    n4 = len(df_4h)
    oos_preds_full: dict[str, np.ndarray] = {}
    map_rows: list[dict[str, Any]] = []

    for ts in target_specs:
        tid = ts["id"]
        y_arr = targets[tid]
        sym = ts["sym"]
        kind = ts["kind"]
        hor = int(ts["horizon"])
        conf_arr = ts["confirm_arr"]

        for fam in fam_order:
            mat = feat_mats[fam]["odd_mat"] if sym == "odd" else feat_mats[fam]["even_mat"]
            key_pred = f"{tid}__{fam}"
            if mat.shape[1] == 0:
                map_rows.append({
                    "target": tid, "group": ts["group"], "family": fam, "sym": sym, "kind": kind,
                    "n_feat": 0, "n_oos": 0, "skipped_sym": True,
                })
                continue

            row_ok = np.all(np.isfinite(mat), axis=1) & np.isfinite(y_arr)
            pred_arr = np.full(n4, np.nan, dtype=float)
            blk_metrics: dict[str, dict[str, float]] = {}

            for b_idx in range(1, len(blk_slices)):
                bid, te0, te1 = blk_slices[b_idx]
                cut_tr = te0 - purge_bars
                if conf_arr is not None:
                    tr_mask = (np.arange(n4) < te0) & row_ok & (conf_arr >= 0) & (conf_arr <= cut_tr)
                else:
                    tr_mask = (np.arange(n4) + hor <= cut_tr) & row_ok
                te_mask = (np.arange(n4) >= te0) & (np.arange(n4) < te1) & row_ok

                n_tr = int(np.sum(tr_mask))
                n_te = int(np.sum(te_mask))
                if n_tr < 120 or n_te < 20:
                    continue

                x_tr = mat[tr_mask]
                y_tr = y_arr[tr_mask]
                x_te = mat[te_mask]
                y_te = y_arr[te_mask]

                if kind == "reg":
                    if sym == "odd":
                        yhat = fit_predict_odd_ridge(x_tr, y_tr, x_te, lam=25.0)
                    else:
                        yhat = fit_predict_even_ridge(x_tr, y_tr, x_te, lam=25.0)
                    pred_arr[te_mask] = yhat
                    ic_b = float(spearmanr(yhat, y_te).statistic) if np.std(yhat) > 1e-12 else 0.0
                    var_y = float(np.var(y_te))
                    r2_b = float(1.0 - np.mean((y_te - yhat) ** 2) / max(var_y, 1e-12)) if var_y > 1e-12 else 0.0
                    blk_metrics[bid] = {"n": n_te, "ic": round(ic_b, 4), "r2": round(r2_b, 4)}
                elif kind == "clf_odd":
                    yhat_p, _ = fit_predict_odd_logreg(x_tr, y_tr, x_te, l2=25.0)
                    pred_arr[te_mask] = yhat_p
                    yb = (y_te > 0.0).astype(float)
                    auc_b = _roc_auc(yb, yhat_p)
                    bs_b = _brier_skill(yb, yhat_p)
                    ic_b = float(spearmanr(yhat_p, y_te).statistic) if np.std(yhat_p) > 1e-12 else 0.0
                    blk_metrics[bid] = {"n": n_te, "auroc": round(auc_b, 4), "brier_skill_pct": round(bs_b, 2), "ic": round(ic_b, 4)}
                else:
                    if len(np.unique(y_tr)) < 2:
                        continue
                    yhat_p, _ = fit_predict_even_logreg(x_tr, y_tr, x_te, l2=25.0)
                    pred_arr[te_mask] = yhat_p
                    auc_b = _roc_auc(y_te, yhat_p)
                    bs_b = _brier_skill(y_te, yhat_p)
                    ic_b = float(spearmanr(yhat_p, y_te).statistic) if np.std(yhat_p) > 1e-12 else 0.0
                    blk_metrics[bid] = {"n": n_te, "auroc": round(auc_b, 4), "brier_skill_pct": round(bs_b, 2), "ic": round(ic_b, 4)}

            oos_preds_full[key_pred] = pred_arr
            oos_ok = np.isfinite(pred_arr) & row_ok
            y_oos = y_arr[oos_ok]
            p_oos = pred_arr[oos_ok]
            n_oos = int(np.sum(oos_ok))

            row_rec: dict[str, Any] = {
                "target": tid, "group": ts["group"], "family": fam, "sym": sym, "kind": kind,
                "n_feat": int(mat.shape[1]), "n_oos": n_oos, "skipped_sym": False,
                "blocks": blk_metrics,
            }
            if n_oos >= 50:
                ic_all = float(spearmanr(p_oos, y_oos).statistic) if np.std(p_oos) > 1e-12 else 0.0
                row_rec["oos_spearman_ic"] = round(ic_all, 4)
                pos_ic_blks = sum(1 for bm in blk_metrics.values() if bm.get("ic", 0.0) > 0.0)
                row_rec["pos_ic_blocks"] = pos_ic_blks
                row_rec["n_eval_blocks"] = len(blk_metrics)
                if kind == "reg":
                    r2_all = float(1.0 - np.mean((y_oos - p_oos) ** 2) / max(float(np.var(y_oos)), 1e-12))
                    row_rec["oos_r2"] = round(r2_all, 4)
                    row_rec["pos_skill_blocks"] = sum(1 for bm in blk_metrics.values() if bm.get("r2", -1.0) > 0.0)
                else:
                    yb_all = (y_oos > 0.0).astype(float) if kind == "clf_odd" else y_oos
                    auc_all = _roc_auc(yb_all, p_oos)
                    ap_all = _pr_auc(yb_all, p_oos)
                    bs_all = _brier_skill(yb_all, p_oos)
                    row_rec["oos_auroc"] = round(auc_all, 4)
                    row_rec["oos_pr_auc"] = round(ap_all, 4)
                    row_rec["oos_brier_skill_pct"] = round(bs_all, 2)
                    row_rec["base_rate_pct"] = round(float(np.mean(yb_all)) * 100.0, 2)
                    row_rec["pos_skill_blocks"] = sum(1 for bm in blk_metrics.values() if bm.get("auroc", 0.5) > 0.5)

            map_rows.append(row_rec)

    return {"rows": map_rows, "block_slices": blk_slices}, oos_preds_full


# ==============================================================================
# SECTION 4: ECONOMIC LIFT AUDIT ON CS8_P1 / CS6_P3 OOS TRADES
# ==============================================================================

def compute_economic_lift_on_trades(
    trades: list[dict[str, Any]],
    df_4h: pd.DataFrame,
    ts_4h_close: np.ndarray,
    ts_1m_sec: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    oos_preds: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Measure OOS tercile lift of F_All_ScaleFree Ideal Target proxies on B2..B6 trades."""
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    b2_start = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())

    probe_keys = [
        ("I1_ret7d_hat", "Y_I1_ret7d__F_All_ScaleFree", "dir_align"),
        ("I1_fp3_hat", "Y_I1_fp3_pm__F_All_ScaleFree", "dir_prob"),
        ("I2_log_rv7d_hat", "Y_I2_log_rv7d__F_All_ScaleFree", "even"),
        ("I2_sym_mae7d_hat", "Y_I2_sym_mae7d__F_All_ScaleFree", "even"),
        ("I3_lvl_hold_hat", "Y_I3_lvl_hold__F_All_ScaleFree", "even"),
        ("I4_rev_near_hat", "Y_I4_rev_near__F_All_ScaleFree", "even"),
        ("I4_exhaust_hat", "Y_I4_exhaust__F_All_ScaleFree", "even"),
        ("I5_eff_ratio_hat", "Y_I5_eff_ratio__F_All_ScaleFree", "even"),
        ("I5_macro_trend_hat", "Y_I5_macro_trend__F_All_ScaleFree", "even"),
    ]

    rows_tr = []
    for tr in trades:
        es = int(tr["entry_sec"])
        xs = int(tr["exit_sec"])
        if es < b2_start:
            continue
        h4_idx = int(np.searchsorted(ts_4h_close, es, side="right")) - 1
        if h4_idx < 0:
            continue
        # Compute realized 1m trade MAE
        i0 = int(np.searchsorted(ts_1m_sec, es, side="left"))
        i1 = int(np.searchsorted(ts_1m_sec, xs, side="left"))
        p_ent = float(tr["p_ent"])
        sd = 1 if tr["side"] == "long" else -1
        if i1 > i0:
            if sd == 1:
                mae_pct = min(0.0, (float(np.exp(np.min(ll_1m[i0:i1]))) - p_ent) / p_ent) * 100.0
            else:
                mae_pct = min(0.0, (p_ent - float(np.exp(np.max(lh_1m[i0:i1])))) / p_ent) * 100.0
        else:
            mae_pct = 0.0

        rec: dict[str, Any] = {
            "net_ret_40_pct": float(tr["net_ret_40"]) * 100.0,
            "gross_ret_pct": float(tr["gross_ret"]) * 100.0,
            "mae_pct": mae_pct,
        }
        for alias, pk, mode in probe_keys:
            arr = oos_preds.get(pk)
            if arr is None or not np.isfinite(arr[h4_idx]):
                rec[alias] = np.nan
            elif mode == "dir_align":
                rec[alias] = float(sd) * float(arr[h4_idx])
            elif mode == "dir_prob":
                p_up = float(arr[h4_idx])
                rec[alias] = p_up if sd == 1 else (1.0 - p_up)
            else:
                rec[alias] = float(arr[h4_idx])
        rows_tr.append(rec)

    df_t = pd.DataFrame(rows_tr)
    lift_out: list[dict[str, Any]] = []
    for alias, pk, _ in probe_keys:
        sub = df_t[[alias, "net_ret_40_pct", "mae_pct"]].dropna()
        if len(sub) < 30:
            continue
        q33 = float(sub[alias].quantile(1.0 / 3.0))
        q67 = float(sub[alias].quantile(2.0 / 3.0))
        lo = sub[sub[alias] <= q33]
        hi = sub[sub[alias] >= q67]
        ic_ret = float(spearmanr(sub[alias], sub["net_ret_40_pct"]).statistic)
        ic_mae = float(spearmanr(sub[alias], sub["mae_pct"]).statistic)
        lift_out.append({
            "proxy": alias,
            "source_key": pk,
            "n_trades": int(len(sub)),
            "n_lo": int(len(lo)),
            "n_hi": int(len(hi)),
            "lo_mean_net40_pct": round(float(lo["net_ret_40_pct"].mean()), 3),
            "hi_mean_net40_pct": round(float(hi["net_ret_40_pct"].mean()), 3),
            "hi_minus_lo_net40_pct": round(float(hi["net_ret_40_pct"].mean() - lo["net_ret_40_pct"].mean()), 3),
            "lo_mean_mae_pct": round(float(lo["mae_pct"].mean()), 3),
            "hi_mean_mae_pct": round(float(hi["mae_pct"].mean()), 3),
            "ic_trade_net40": round(ic_ret, 4),
            "ic_trade_mae": round(ic_mae, 4),
        })
    return lift_out


# ==============================================================================
# SECTION 5: PIPELINE WRAPPER & HARD INVARIANT AUDITS
# ==============================================================================

def _build_all_for_universe(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    eval_preds: bool = True,
) -> dict[str, Any]:
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    targets = build_oracle_targets_4h(df_4h, base_ctx["pyr_4h"], sf_ctx)
    feat_mats = build_scalefree_feature_families_4h(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wf_res, oos_preds = run_purged_wf_predictability_map(df_4h, feat_mats, targets) if eval_preds else ({}, {})
    return {
        "df_1d": df_1d,
        "df_4h": df_4h,
        "base_ctx": base_ctx,
        "sf_ctx": sf_ctx,
        "targets": targets,
        "feat_mats": feat_mats,
        "wf_res": wf_res,
        "oos_preds": oos_preds,
    }


def run_cs09_invariant_audits(df_1h: pd.DataFrame, df_1m: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    print("\n" + "=" * 116)
    print("CS-09 PRE-RESULT INVARIANT AUDITS: 1) STRICT CAUSALITY  2) DUAL LOG-SYMMETRY (FEATURES + ORACLE + OOS WF)")
    print("=" * 116)

    base = _build_all_for_universe(df_1h, df_1m, eval_preds=True)
    ts_4h_open = to_unix_sec(pd.DatetimeIndex(base["df_4h"].index))

    # 1. Causality shock >= 2024-06-01
    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())
    pre_4h = ts_4h_open < t_cut_sec

    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    pert = _build_all_for_universe(df_1h_p, df_1m_p, eval_preds=True)

    max_feat_caus = 0.0
    for fk in ("F1_Pyramid_Geom", "F2_Vol_Energy", "F3_Boundary_Memory", "F4_Phase_Osc", "F5_Age_Hazard"):
        for mk in ("odd_mat", "even_mat"):
            ma = base["feat_mats"][fk][mk][pre_4h]
            mb = pert["feat_mats"][fk][mk][pre_4h]
            if ma.shape[1] == 0:
                continue
            d = float(np.nanmax(np.abs(ma - mb)))
            max_feat_caus = max(max_feat_caus, d)
            assert d == 0.0, f"Feature causality leak in {fk}.{mk}: {d}"

    max_pred_caus = 0.0
    for pk, pa in base["oos_preds"].items():
        pb = pert["oos_preds"][pk]
        a_pre = pa[pre_4h]
        b_pre = pb[pre_4h]
        fin = np.isfinite(a_pre) | np.isfinite(b_pre)
        if np.any(fin):
            assert np.array_equal(np.isfinite(a_pre), np.isfinite(b_pre)), f"Pred NaN causality mismatch on {pk}"
            d = float(np.max(np.abs(a_pre[fin] - b_pre[fin])))
            max_pred_caus = max(max_pred_caus, d)
            assert d == 0.0, f"OOS Prediction causality leak on {pk}: {d}"

    # 2. Exact Dual Log-Symmetry
    p0 = float(df_1h["close"].iloc[0])
    df_1h_inv = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_inv = invert_ohlc_log_dual(df_1m, p0=p0)
    inv = _build_all_for_universe(df_1h_inv, df_1m_inv, eval_preds=True)

    # ZigZag pivots match 100% with flipped signs
    zz_mismatch = 0
    for zk in ("zz_meso", "zz_macro"):
        pa = base["targets"][zk]["pivots"]
        pb = inv["targets"][zk]["pivots"]
        if len(pa) != len(pb):
            zz_mismatch += abs(len(pa) - len(pb)) + 1
        else:
            for a, b in zip(pa, pb):
                if a["idx"] != b["idx"] or a["dir"] != -b["dir"] or a["confirm_idx"] != b["confirm_idx"]:
                    zz_mismatch += 1
    assert zz_mismatch == 0, f"ZigZag dual-symmetry mismatch: {zz_mismatch}"

    # Feature & Oracle Target symmetry
    max_feat_sym = 0.0
    for fk in ("F1_Pyramid_Geom", "F2_Vol_Energy", "F3_Boundary_Memory", "F4_Phase_Osc", "F5_Age_Hazard"):
        oa, ob = base["feat_mats"][fk]["odd_mat"], inv["feat_mats"][fk]["odd_mat"]
        if oa.shape[1] > 0:
            err = float(np.nanmax(np.abs(oa + ob)))
            max_feat_sym = max(max_feat_sym, err)
            assert err < 1e-10, f"Feature odd symmetry fail {fk}: {err}"
        ea, eb = base["feat_mats"][fk]["even_mat"], inv["feat_mats"][fk]["even_mat"]
        if ea.shape[1] > 0:
            err = float(np.nanmax(np.abs(ea - eb)))
            max_feat_sym = max(max_feat_sym, err)
            assert err < 1e-10, f"Feature even symmetry fail {fk}: {err}"

    target_sym_errs: dict[str, float] = {}
    for tk, sgn in (
        ("Y_I1_ret7d", 1.0), ("Y_I1_fp3_pm", 1.0),
        ("Y_I2_log_rv7d", -1.0), ("Y_I2_sym_mae7d", -1.0),
        ("Y_I3_lvl_hold", -1.0),
        ("Y_I4_rev_near", -1.0), ("Y_I4_exhaust", -1.0),
        ("Y_I5_eff_ratio", -1.0), ("Y_I5_macro_trend", -1.0),
    ):
        err = float(np.nanmax(np.abs(base["targets"][tk] + sgn * inv["targets"][tk])))
        target_sym_errs[tk] = err
        assert err < 1e-10, f"Oracle target symmetry fail {tk}: {err}"

    # OOS Prediction symmetry
    max_pred_sym = 0.0
    for pk, pa in base["oos_preds"].items():
        pb = inv["oos_preds"][pk]
        if pk.startswith("Y_I1_ret7d"):
            err = float(np.nanmax(np.abs(pa + pb)))
        elif pk.startswith("Y_I1_fp3_pm"):
            err = float(np.nanmax(np.abs(pa + pb - 1.0)))
        else:
            err = float(np.nanmax(np.abs(pa - pb)))
        max_pred_sym = max(max_pred_sym, err)
        assert err < 1e-10, f"OOS Prediction symmetry fail {pk}: {err}"

    print(f"  [PASS] Causality Shock (>= 2024-06-01 *1.45): feature_diff={max_feat_caus:.2e}, oos_pred_diff={max_pred_caus:.2e}")
    print(f"  [PASS] Dual Log-Symmetry: zz_pivots_mismatch={zz_mismatch}, feat_err={max_feat_sym:.2e}, target_err={max(target_sym_errs.values()):.2e}, pred_err={max_pred_sym:.2e} ({time.time()-t0:.1f}s)")

    audit = {
        "feature_causality_max_diff": max_feat_caus,
        "oos_pred_causality_max_diff": max_pred_caus,
        "zigzag_pivot_mismatch": zz_mismatch,
        "feature_dual_sym_max_err": max_feat_sym,
        "target_dual_sym_errs": target_sym_errs,
        "oos_pred_dual_sym_max_err": max_pred_sym,
    }
    return audit, base


# ==============================================================================
# SECTION 6: PLOTTING (3 PUBLICATION FIGURES)
# ==============================================================================

def _plot_cs09_figures(
    base: dict[str, Any],
    econ_lift: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({"font.size": 9.0, "axes.edgecolor": "#444444"})
    rows = base["wf_res"]["rows"]
    t_ids = ["Y_I1_ret7d", "Y_I1_fp3_pm", "Y_I2_log_rv7d", "Y_I2_sym_mae7d", "Y_I3_lvl_hold", "Y_I4_rev_near", "Y_I4_exhaust", "Y_I5_eff_ratio", "Y_I5_macro_trend"]
    t_lbls = [
        "I1: 7d ATR Ret (Odd)", "I1: ±3ATR FP (Odd)",
        "I2: 7d log-Range", "I2: Safe-Floor MAE",
        "I3: Level Hold ±2ATR",
        "I4: Pivot Near (<=72h)", "I4: Leg Exhaust (<25%)",
        "I5: Eff Ratio (7d)", "I5: Macro Trend (>=4ATR)",
    ]
    fams = ["F1_Pyramid_Geom", "F2_Vol_Energy", "F3_Boundary_Memory", "F4_Phase_Osc", "F5_Age_Hazard", "F_All_ScaleFree"]
    f_lbls = ["F1\nPyramid", "F2\nVolEnergy", "F3\nBoundaryMem", "F4\nPhaseOsc", "F5\nAgeHazard", "F_All\nScaleFree"]

    row_map = {(r["target"], r["family"]): r for r in rows}

    # --- Fig 1: Predictability Map (IC Heatmap + Classification AUROC/Brier Bar) ---
    fig1 = plt.figure(figsize=(20, 7.6), dpi=150)
    gs1 = gridspec.GridSpec(1, 2, figure=fig1, width_ratios=[1.25, 1.0], wspace=0.28)

    ax_ic = fig1.add_subplot(gs1[0, 0])
    ic_mat = np.full((len(t_ids), len(fams)), np.nan, dtype=float)
    note_mat = [["" for _ in fams] for _ in t_ids]
    for i, tid in enumerate(t_ids):
        for j, fam in enumerate(fams):
            r = row_map[(tid, fam)]
            if r.get("skipped_sym"):
                note_mat[i][j] = "N/A\n(Even only)"
                continue
            ic_v = r.get("oos_spearman_ic", np.nan)
            ic_mat[i, j] = ic_v
            if r["kind"] == "reg":
                r2_v = r.get("oos_r2", 0.0)
                note_mat[i][j] = f"IC {ic_v:+.3f}\nR2 {r2_v:+.2f}"
            else:
                auc_v = r.get("oos_auroc", 0.5)
                note_mat[i][j] = f"IC {ic_v:+.3f}\nAUC {auc_v:.3f}"

    im1 = ax_ic.imshow(np.nan_to_num(ic_mat, nan=0.0), cmap="RdYlGn", vmin=-0.10, vmax=0.45, aspect="auto")
    ax_ic.grid(False)
    ax_ic.set_xticks(range(len(fams)))
    ax_ic.set_xticklabels(f_lbls, fontsize=8.5)
    ax_ic.set_yticks(range(len(t_ids)))
    ax_ic.set_yticklabels(t_lbls, fontsize=8.5)
    for i in range(len(t_ids)):
        for j in range(len(fams)):
            v = ic_mat[i, j]
            tc = "#666666" if not np.isfinite(v) else ("white" if (v > 0.34 or v < -0.05) else "black")
            ax_ic.text(j, i, note_mat[i][j], ha="center", va="center", fontsize=7.6, color=tc, fontweight="bold")
    fig1.colorbar(im1, ax=ax_ic, label="Purged WF OOS Spearman IC (B2..B6)")
    ax_ic.set_title("A. Tier 0 Oracle Predictability Map: 9 Ideal Targets x 6 Scale-Free Families", fontweight="bold")

    ax_b = fig1.add_subplot(gs1[0, 1])
    # Ranked best F_All OOS Spearman IC & Positive Block Consistency across the 9 targets
    all_rows = [row_map[(tid, "F_All_ScaleFree")] for tid in t_ids]
    y_pos = np.arange(len(t_ids))
    ics = [r.get("oos_spearman_ic", 0.0) for r in all_rows]
    blks = [f"{r.get('pos_ic_blocks', 0)}/{r.get('n_eval_blocks', 5)}" for r in all_rows]
    cols_b = ["#2ca02c" if v >= 0.15 else ("#1f77b4" if v >= 0.05 else "#c44e52") for v in ics]
    ax_b.barh(y_pos, ics, color=cols_b, alpha=0.88)
    ax_b.axvline(0.0, color="black", lw=0.9)
    for i, (v, bk) in enumerate(zip(ics, blks)):
        offset = 0.012 if v >= 0 else -0.012
        ha = "left" if v >= 0 else "right"
        ax_b.text(v + offset, i, f"{v:+.3f} ({bk} blk)", va="center", ha=ha, fontsize=8.2, fontweight="bold")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(t_lbls, fontsize=8.5)
    ax_b.invert_yaxis()
    ax_b.set_xlim(min(min(ics) - 0.12, -0.08), max(ics) + 0.15)
    ax_b.set_xlabel("Pooled OOS Spearman IC (F_All_ScaleFree, B2..B6)")
    ax_b.set_title("B. F_All_ScaleFree OOS Ranking & Block Stability (I2 > I5/I4 > I3 > I1)", fontweight="bold")
    ax_b.grid(axis="x", alpha=0.25)

    fig1.savefig(PLOTS_DIR / "obs_cs09_oracle_predictability_map.png", bbox_inches="tight")
    plt.close(fig1)

    # --- Fig 2: Block Stability (B2..B6) Heatmap + Economic Lift on CS8_P1 Trades ---
    fig2 = plt.figure(figsize=(20, 7.6), dpi=150)
    gs2 = gridspec.GridSpec(1, 2, figure=fig2, width_ratios=[1.15, 1.0], wspace=0.34)

    ax_blk = fig2.add_subplot(gs2[0, 0])
    blk_names = [b[0] for b in WF_DEV_BLOCKS[1:]]
    blk_short = [b[:2] for b in blk_names]
    bmat = np.zeros((len(t_ids), len(blk_names)), dtype=float)
    for i, tid in enumerate(t_ids):
        r = row_map[(tid, "F_All_ScaleFree")]
        for j, bn in enumerate(blk_names):
            bmat[i, j] = r.get("blocks", {}).get(bn, {}).get("ic", 0.0)
    im2 = ax_blk.imshow(bmat, cmap="RdYlGn", vmin=-0.15, vmax=0.45, aspect="auto")
    ax_blk.grid(False)
    ax_blk.set_xticks(range(len(blk_names)))
    ax_blk.set_xticklabels(blk_short, fontsize=8.8)
    ax_blk.set_yticks(range(len(t_ids)))
    ax_blk.set_yticklabels(t_lbls, fontsize=8.5)
    for i in range(len(t_ids)):
        for j in range(len(blk_names)):
            v = bmat[i, j]
            tc = "white" if (v > 0.34 or v < -0.08) else "black"
            ax_blk.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=8.0, color=tc)
    fig2.colorbar(im2, ax=ax_blk, label="Block OOS Spearman IC")
    ax_blk.set_title("A. Per-Block OOS Stability (B2..B6, F_All_ScaleFree)", fontweight="bold")

    ax_ec = fig2.add_subplot(gs2[0, 1])
    if econ_lift:
        y_e = np.arange(len(econ_lift))
        diffs = [el["hi_minus_lo_net40_pct"] for el in econ_lift]
        lbls_e = [el["proxy"].replace("_hat", "") for el in econ_lift]
        cols_e = ["#2ca02c" if d > 0 else "#c44e52" for d in diffs]
        ax_ec.barh(y_e, diffs, color=cols_e, alpha=0.88)
        ax_ec.axvline(0.0, color="black", lw=0.9)
        for i, el in enumerate(econ_lift):
            v = el["hi_minus_lo_net40_pct"]
            off = 0.08 if v >= 0 else -0.08
            ha = "left" if v >= 0 else "right"
            ax_ec.text(v + off, i, f"{v:+.2f}% (IC {el['ic_trade_net40']:+.3f})", va="center", ha=ha, fontsize=8.0, fontweight="bold")
        ax_ec.set_yticks(y_e)
        ax_ec.set_yticklabels(lbls_e, fontsize=8.5)
        ax_ec.invert_yaxis()
        ax_ec.set_xlim(min(min(diffs) - 1.5, -1.5), max(max(diffs) + 1.5, 1.5))
    ax_ec.set_xlabel("Top-Tercile minus Bottom-Tercile Realized Net40% on CS8_P1 (B2..B6)")
    ax_ec.set_title("B. Economic Tercile Lift on CS8_P1 Real OOS Trades (N<=382)", fontweight="bold")
    ax_ec.grid(axis="x", alpha=0.25)

    fig2.savefig(PLOTS_DIR / "obs_cs09_block_stability_and_econ_lift.png", bbox_inches="tight")
    plt.close(fig2)

    # --- Fig 3: Real Market Timeline Anatomy (B3..B6): Oracle 8% ZigZag vs OOS I2, I4, I5 ---
    fig3, axes3 = plt.subplots(3, 1, figsize=(19, 11), dpi=150, sharex=True)
    dt4 = base["df_4h"].index
    mask_t = dt4 >= pd.Timestamp("2022-01-01 00:00:00+00:00")
    dt_sub = dt4[mask_t]
    c_sub = base["df_4h"]["close"].to_numpy(dtype=float)[mask_t]

    # Panel 1: Price + 8% Oracle ZigZag pivots
    axes3[0].plot(dt_sub, c_sub, color="#222222", lw=1.1, label="BTCUSD 4H Close")
    pivs = base["targets"]["zz_meso"]["pivots"]
    p_hi_x, p_hi_y, p_lo_x, p_lo_y = [], [], [], []
    for pv in pivs:
        if dt4[pv["idx"]] < pd.Timestamp("2022-01-01 00:00:00+00:00"):
            continue
        if pv["dir"] == 1:
            p_hi_x.append(dt4[pv["idx"]])
            p_hi_y.append(np.exp(pv["px"]))
        else:
            p_lo_x.append(dt4[pv["idx"]])
            p_lo_y.append(np.exp(pv["px"]))
    axes3[0].scatter(p_hi_x, p_hi_y, color="#d62728", s=22, zorder=5, label="Oracle 8% ZigZag High")
    axes3[0].scatter(p_lo_x, p_lo_y, color="#2ca02c", s=22, zorder=5, label="Oracle 8% ZigZag Low")
    axes3[0].set_yscale("log")
    axes3[0].set_ylabel("BTCUSD Price (log)")
    axes3[0].set_title("A. OOS Timeline (2022..2026-03): Realized Price & Symmetric 8% Oracle ZigZag Pivots", fontweight="bold")
    axes3[0].legend(loc="upper left", fontsize=8.5, ncol=3)
    axes3[0].grid(alpha=0.25)

    # Panel 2: I2* log-Range OOS prediction vs Realized Target (smoothed weekly for visual clarity)
    y_i2 = base["targets"]["Y_I2_log_rv7d"][mask_t]
    p_i2 = base["oos_preds"]["Y_I2_log_rv7d__F_All_ScaleFree"][mask_t]
    axes3[1].plot(dt_sub, y_i2, color="#999999", lw=1.0, alpha=0.8, label="Oracle I2: Realized 7d log-Range/ATR")
    axes3[1].plot(dt_sub, p_i2, color="#1f77b4", lw=1.4, label="Causal OOS Proxy I2_hat (F_All)")
    axes3[1].set_ylabel("log(7d Range / ATR20)")
    axes3[1].set_title("B. Tier 0 I2* Range / Safe-Floor Scale: Realized Oracle vs Purged OOS Proxy", fontweight="bold")
    axes3[1].legend(loc="upper right", fontsize=8.5)
    axes3[1].grid(alpha=0.25)

    # Panel 3: I5* Eff Ratio & I4* Rev Near OOS probability
    p_i5 = base["oos_preds"]["Y_I5_macro_trend__F_All_ScaleFree"][mask_t]
    p_i4 = base["oos_preds"]["Y_I4_rev_near__F_All_ScaleFree"][mask_t]
    axes3[2].plot(dt_sub, p_i5, color="#2ca02c", lw=1.2, label="Causal OOS P(I5 Macro Trend >= 4 ATR)")
    axes3[2].plot(dt_sub, p_i4, color="#ff7f0e", lw=1.2, alpha=0.85, label="Causal OOS P(I4 Reversal Near <= 72h)")
    axes3[2].axhline(0.5, color="#666666", lw=0.8, ls=":")
    axes3[2].set_ylabel("OOS Probability")
    axes3[2].set_title("C. Causal OOS Probabilities: Macro Efficiency Hazard (I5*) vs Short-Horizon Pivot Hazard (I4*)", fontweight="bold")
    axes3[2].legend(loc="upper right", fontsize=8.5)
    axes3[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes3[2].grid(alpha=0.25)

    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs09_oracle_vs_proxy_timeline_cases.png", bbox_inches="tight")
    plt.close(fig3)


# ==============================================================================
# SECTION 7: MAIN ENTRYPOINT
# ==============================================================================

def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()

    audit, base = run_cs09_invariant_audits(df_1h, df_1m)

    # Economic lift on CS8_P1 & CS6_P3 trades
    res_cs8, _, _, _, _ = exp186.run_cs08_suite(df_1h, df_1m, include_plateau=False)
    tr_p1 = res_cs8["CS8_P1_Unified_C1_S1_SFR3Cont"]
    tr_p3 = res_cs8["CS6_P3_4Layer_Unified_C1_S1_R3"]
    econ_lift_p1 = compute_economic_lift_on_trades(
        tr_p1, base["df_4h"], base["base_ctx"]["ts_4h_close"],
        base["base_ctx"]["ts_1m_sec"], base["base_ctx"]["lh_1m"], base["base_ctx"]["ll_1m"],
        base["oos_preds"],
    )
    econ_lift_p3 = compute_economic_lift_on_trades(
        tr_p3, base["df_4h"], base["base_ctx"]["ts_4h_close"],
        base["base_ctx"]["ts_1m_sec"], base["base_ctx"]["lh_1m"], base["base_ctx"]["ll_1m"],
        base["oos_preds"],
    )

    _plot_cs09_figures(base, econ_lift_p1)

    # Print clean summary scorecard
    rows = base["wf_res"]["rows"]
    print("\n" + "=" * 124)
    print("CS-09 (#190) ORACLE IDEAL-INFORMATION PREDICTABILITY MAP (Purged Expanding WF B2..B6 | F_All_ScaleFree)")
    print("=" * 124)
    hdr = f"{'Target':20s} {'Group':13s} {'Kind':9s} {'N_OOS':>6} | {'OOS_IC':>7} {'R2/AUROC':>8} {'Brier%':>7} {'PosICBlks':>9} | {'Best Single Family (IC)':26s}"
    print(hdr)
    print("-" * len(hdr))
    t_ids = ["Y_I1_ret7d", "Y_I1_fp3_pm", "Y_I2_log_rv7d", "Y_I2_sym_mae7d", "Y_I3_lvl_hold", "Y_I4_rev_near", "Y_I4_exhaust", "Y_I5_eff_ratio", "Y_I5_macro_trend"]
    row_map = {(r["target"], r["family"]): r for r in rows}
    f_singles = ["F1_Pyramid_Geom", "F2_Vol_Energy", "F3_Boundary_Memory", "F4_Phase_Osc", "F5_Age_Hazard"]
    for tid in t_ids:
        ra = row_map[(tid, "F_All_ScaleFree")]
        best_f = max(
            [row_map[(tid, f)] for f in f_singles if not row_map[(tid, f)].get("skipped_sym")],
            key=lambda x: x.get("oos_spearman_ic", -9.0),
        )
        met2 = f"R2 {ra.get('oos_r2', 0.0):+.3f}" if ra["kind"] == "reg" else f"AUC {ra.get('oos_auroc', 0.5):.3f}"
        bs_s = f"{ra.get('oos_brier_skill_pct', 0.0):+6.2f}%" if "oos_brier_skill_pct" in ra else "    —  "
        print(
            f"{tid:20s} {ra['group']:13s} {ra['kind']:9s} {ra['n_oos']:6d} | "
            f"{ra.get('oos_spearman_ic', 0.0):+7.4f} {met2:>8} {bs_s:>7} "
            f"{ra.get('pos_ic_blocks', 0)}/{ra.get('n_eval_blocks', 5):>6}   | "
            f"{best_f['family']} ({best_f.get('oos_spearman_ic', 0.0):+.4f})"
        )

    print("\n--- Economic Lift on CS8_P1 Real OOS Trades (B2..B6) ---")
    for el in econ_lift_p1:
        print(f"  {el['proxy']:20s}: N={el['n_trades']:3d} | Lo={el['lo_mean_net40_pct']:+.3f}% -> Hi={el['hi_mean_net40_pct']:+.3f}% (Lift={el['hi_minus_lo_net40_pct']:+.3f}%, IC={el['ic_trade_net40']:+.4f}, IC_MAE={el['ic_trade_mae']:+.4f})")

    summary_payload = {
        "issue": 190,
        "experiment_id": "CS-09",
        "concept_doc": "01_CONCEPTS/ideal-information-hierarchy.md (CONC-INF-001)",
        "spec": "SPEC-EVAL-001 v1.0.0",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "n_4h_bars": int(len(base["df_4h"])),
        "n_zigzag_meso_pivots": int(len(base["targets"]["zz_meso"]["pivots"])),
        "n_zigzag_macro_pivots": int(len(base["targets"]["zz_macro"]["pivots"])),
        "n_level_tests": int(np.sum(base["targets"]["lvl_test_dir"] != 0)),
        "invariants": audit,
        "predictability_map": rows,
        "economic_lift_cs8_p1": econ_lift_p1,
        "economic_lift_cs6_p3": econ_lift_p3,
        "runtime_sec": round(time.time() - t_all, 2),
    }
    metrics_path = EXP_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] EXP-190 (CS-09) completed in {time.time() - t_all:.1f}s -> {metrics_path}")
    print(json.dumps({"status": "OK", "issue": 190, "holdout_sealed_after": HOLDOUT_START}, ensure_ascii=False))


if __name__ == "__main__":
    main()
