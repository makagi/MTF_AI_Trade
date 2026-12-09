#!/usr/bin/env python3
"""CS-12 (#196): Existing-Info Usage Optimization vs Missing Macro-Box/Whipsaw Audit.

Strictly evaluates on sealed Dev Universe (`2020-01-01..2026-03-31`, with
`Final Holdout >= 2026-04-01 00:00Z` 100% SEALED) under `SPEC-EVAL-001 v1.0.0`:
  Track A (Existing-Info Optimization):
    - Resolves `4H R3` `F_I2_NoiseShakeout` (where `47/47` exited via 1-bar `4h_sa_flip`
      while `78.7%` were still aligned with `1D pos_cont_1d`) via `SA_Confirm2`,
      `SA_Deadzone05`, and `SA_1DShield` (`1D`-aligned confirmation vs instant cut).
    - Applies CS-11 `I4 x I5` causal entry sizing to `1D S1` (`CS12_S1_I4Delev_I5Eff`)
      without clipping unshielded chandelier runner tails (`K-137`).
  Track B (Missing-Info Audit):
    - Tests `compute_scalefree_macro_chop_1d` (multi-scale 34/55/89/144d `ker_macro`,
      `box_in_macro`, `flip_rate_macro` -> causal online `sf_macro_chop_z`) for `B4`
      macro whipsaw defense, plus `4H` curvature-rolloff trailing (`CS12_R3_CurvRollTrail`).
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
from src.mtf_bb_field import invert_ohlc_log_dual


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs12", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp173 = _load_mod("exp173_cs12", "03_KNOWLEDGE/experiments/173-cs03-pyramid-convolution-and-core-evolution/run.py")
exp177 = _load_mod("exp177_cs12", "03_KNOWLEDGE/experiments/177-cs05d-dynamic-trail-retrace-and-compact-4layer/run.py")
exp181 = _load_mod("exp181_cs12", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs12", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs12", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs12", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)
MACRO_CHOP_SCALES: tuple[int, ...] = (34, 55, 89, 144)

load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
to_unix_sec = exp171.to_unix_sec
_make_trade = exp171._make_trade
_scan_1m_chandelier_bar = exp171._scan_1m_chandelier_bar
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
sim_cs2_donch_log = exp171.sim_cs2_donch_log
sim_cs2_consensus_hysteresis = exp171.sim_cs2_consensus_hysteresis

_sim_tsmom_with_overlay = exp173._sim_tsmom_with_overlay
_build_blend_trades = exp173._build_blend_trades
simulate_trail_retrace_1m = exp177.simulate_trail_retrace_1m


# ==============================================================================
# SECTION 1: SCALE-FREE ULTRA-MACRO CHOP / BOX OPERATOR & 4H CS-12 SIMULATOR
# ==============================================================================

def compute_scalefree_macro_chop_1d(
    df_1d: pd.DataFrame,
    slp_cont_1d: np.ndarray,
    scales: tuple[int, ...] = MACRO_CHOP_SCALES,
    min_z_samples: int = 60,
) -> dict[str, np.ndarray]:
    """Compute strictly causal, exact EVEN dual-symmetric ultra-macro chop indicators on 1D.

    Averages three scale-free observables across `(34, 55, 89, 144)` days (no single period):
      - `ker_macro`: Kaufman efficiency ratio `|lc[t] - lc[t-L]| / sum(|diff(lc)|)`
      - `box_in_macro`: normalized containment inside the L-day range (`1` mid-box, `0` extreme)
      - `flip_rate_macro`: rolling fraction of sign flips in `slp_cont_1d`
    """
    lc = np.log(df_1d["close"].to_numpy(dtype=float))
    lh = np.log(df_1d["high"].to_numpy(dtype=float))
    ll = np.log(df_1d["low"].to_numpy(dtype=float))
    n = len(lc)

    s_lc = pd.Series(lc)
    s_lh = pd.Series(lh)
    s_ll = pd.Series(ll)
    abs_dlc = s_lc.diff().abs()

    slp = np.asarray(slp_cont_1d, dtype=float)
    slp_prev = np.concatenate([[np.nan], slp[:-1]])
    valid_slp = np.isfinite(slp) & np.isfinite(slp_prev)
    flipped = np.where(valid_slp, np.where(slp * slp_prev < 0.0, 1.0, 0.0), np.nan)
    s_flip = pd.Series(flipped)

    ker_cols, box_cols, flp_cols = [], [], []
    for L in scales:
        num_k = s_lc.diff(L).abs()
        den_k = abs_dlc.rolling(L, min_periods=L).sum().clip(lower=1e-12)
        ker_cols.append((num_k / den_k).to_numpy(dtype=float))

        hi_L = s_lh.rolling(L, min_periods=L).max()
        lo_L = s_ll.rolling(L, min_periods=L).min()
        span_L = (hi_L - lo_L).clip(lower=1e-12)
        u_pos = ((s_lc - lo_L) / span_L).clip(0.0, 1.0)
        box_cols.append((1.0 - (2.0 * u_pos - 1.0).abs()).to_numpy(dtype=float))

        flp_cols.append(s_flip.rolling(L, min_periods=max(10, L // 2)).mean().to_numpy(dtype=float))

    def _nanmean_stack(cols: list[np.ndarray]) -> np.ndarray:
        mat = np.column_stack(cols)
        fin = np.isfinite(mat)
        cnt = np.sum(fin, axis=1)
        s = np.sum(np.where(fin, mat, 0.0), axis=1)
        return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)

    ker_macro = _nanmean_stack(ker_cols)
    box_macro = _nanmean_stack(box_cols)
    flp_macro = _nanmean_stack(flp_cols)

    z_ker = exp192._expanding_causal_z(ker_macro, min_samples=min_z_samples, clip_abs=3.0)
    z_box = exp192._expanding_causal_z(box_macro, min_samples=min_z_samples, clip_abs=3.0)
    z_flp = exp192._expanding_causal_z(flp_macro, min_samples=min_z_samples, clip_abs=3.0)

    sf_macro_chop_z = np.clip((z_flp + z_box - z_ker) / np.sqrt(3.0), -3.0, 3.0)
    # Force exact 0.0 before all sub-series have enough samples for stability
    raw_ok = np.isfinite(ker_macro) & np.isfinite(box_macro) & np.isfinite(flp_macro)
    sf_macro_chop_z = np.where(raw_ok, sf_macro_chop_z, 0.0)

    return {
        "ker_macro": ker_macro,
        "box_in_macro": box_macro,
        "flip_rate_macro": flp_macro,
        "sf_macro_chop_z": sf_macro_chop_z,
    }


def scale_trades_by_entry_sec(
    tr_list: list[dict[str, Any]],
    weight_fn_by_sec: Callable[[int, int], float],
) -> list[dict[str, Any]]:
    """Scale trade weights strictly causally by `(entry_sec, side_dir)`."""
    out: list[dict[str, Any]] = []
    for tr in tr_list:
        d_val = 1 if tr["side"] == "long" else -1
        mult = float(weight_fn_by_sec(int(tr["entry_sec"]), d_val))
        w_new = float(tr["weight"]) * mult
        raw_r = float(tr["gross_ret"])
        out.append({
            **tr,
            "weight": w_new,
            "net_ret_40": float(raw_r - FEE_40) * w_new,
            "net_ret_60": float(raw_r - FEE_60) * w_new,
        })
    return out


def sim_4h_sleeve_cs12(
    base_ctx: dict[str, Any],
    sf_ctx: dict[str, Any],
    h4_sa_roll_sd: np.ndarray,
    curv_cont_4h: np.ndarray,
    entry_veto_fn: Callable[[int, int, int], bool] | None = None,
    weight_fn: Callable[[int, int, int], float] | None = None,
    k_chand_fn: Callable[[int, float], float] | None = None,
    sa_confirm_bars: int = 1,
    sa_deadzone_sd: float = 0.0,
    use_1d_shield_on_sa: bool = False,
    curv_roll_k: float | None = None,
    delta_conf: float = 0.75,
    d_trail: float = 0.50,
    k_chand_base: float = 6.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Causal 4H N55 L_swing simulator with SA hysteresis/deadzone/1D shield and curv-roll trail."""
    ts_4h_close = base_ctx["ts_4h_close"]
    cand_dir_4h = base_ctx["cand_dir_4h"]
    l_rev_4h = base_ctx["l_rev_4h"]
    atr_4h = base_ctx["atr_4h"]
    h4_sa = base_ctx["h4_sa_score"]
    ts_1h_close = base_ctx["ts_1h_close"]
    h1_vol_z = base_ctx["h1_vol_z"]
    ts_1d_close = sf_ctx["ts_1d_open"] + 86400
    pos_cont_1d = sf_ctx["pos_cont_1d"]

    ts_1m_sec = base_ctx["ts_1m_sec"]
    o_1m = base_ctx["o_1m"]
    lh_1m = base_ctx["lh_1m"]
    ll_1m = base_ctx["ll_1m"]
    n4 = len(ts_4h_close)
    n1 = len(ts_1m_sec)

    trades: list[dict[str, Any]] = []
    stats = {"candidates": 0, "filled": 0, "volz_braked": 0, "custom_vetoed": 0}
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
            lh_1m, ll_1m, base_ctx["lo_1m"],
            float(l_rev_4h[t]), float(atr_4h[t]), d_val,
            delta_conf, d_trail, i0, i_brk_lim, max_ret_bars=1440,
        )
        if not res_tr["broken"] or not res_tr["filled"]:
            continue
        stats["filled"] += 1

        u_fill = int(res_tr["u_fill"])
        ent_sec = int(ts_1m_sec[u_fill]) + 60
        h1_fill = int(np.searchsorted(ts_1h_close, ent_sec, side="right")) - 1
        h4_ent = int(np.searchsorted(ts_4h_close, ent_sec, side="right")) - 1
        if h1_fill < 0 or h4_ent < 0:
            continue

        vz_fill = float(h1_vol_z[h1_fill])
        if np.isfinite(vz_fill) and vz_fill > 0.50:
            stats["volz_braked"] += 1
            next_free_sec = ent_sec + 14400
            continue

        if entry_veto_fn is not None and entry_veto_fn(h1_fill, h4_ent, d_val):
            stats["custom_vetoed"] += 1
            next_free_sec = ent_sec + 14400
            continue

        w_trade = float(weight_fn(h1_fill, h4_ent, d_val)) if weight_fn is not None else 1.0
        lp_ent = float(res_tr["px_fill"])
        p_ent = float(np.exp(lp_ent))
        ext_log = lp_ent
        entry_atr = float(atr_4h[t])
        t0_sec = int(base_ctx["ts_4h_open"][t])

        ex_sec = 0
        p_ex = 0.0
        reason = "eod_flat"
        adv_sa_streak = 0
        t_start_4h = max(t + 1, int(np.searchsorted(ts_4h_close, ent_sec, side="right")) - 1)
        for k4 in range(t_start_4h, n4 - 1):
            b_start = max(ent_sec, int(base_ctx["ts_4h_open"][k4]))
            b_end = int(ts_4h_close[k4])
            running_mfe_atr = float(d_val) * (ext_log - lp_ent) / max(entry_atr, 1e-8)
            k_cur = float(k_chand_fn(k4 - 1, running_mfe_atr)) if k_chand_fn is not None else k_chand_base
            if curv_roll_k is not None and running_mfe_atr >= 2.5 and k4 - 1 >= 0:
                cv = float(curv_cont_4h[k4 - 1])
                if np.isfinite(cv) and (float(d_val) * cv < 0.0):
                    k_cur = min(k_cur, float(curv_roll_k))

            if b_end > b_start:
                stopped, s_sec, fill_px, ext_log = _scan_1m_chandelier_bar(
                    ts_1m_sec, o_1m, lh_1m, ll_1m, b_start, b_end, d_val, ext_log, k_cur, entry_atr
                )
                if stopped:
                    ex_sec = s_sec
                    p_ex = fill_px
                    reason = "1m_chand"
                    break

            if b_end >= ent_sec:
                sa_cur = float(h4_sa[k4])
                sd_cur = float(h4_sa_roll_sd[k4]) if np.isfinite(h4_sa_roll_sd[k4]) else 0.0
                thresh = -float(sa_deadzone_sd) * sd_cur
                if np.isfinite(sa_cur) and (float(d_val) * sa_cur < thresh):
                    adv_sa_streak += 1
                else:
                    adv_sa_streak = 0

                if use_1d_shield_on_sa:
                    k1d = int(np.searchsorted(ts_1d_close, b_end, side="right")) - 1
                    p1d = float(pos_cont_1d[k1d]) if k1d >= 0 else np.nan
                    d1_aligned = bool(np.isfinite(p1d) and (float(d_val) * p1d > 0.0))
                    req_bars = max(2, int(sa_confirm_bars)) if d1_aligned else 1
                else:
                    req_bars = int(sa_confirm_bars)

                if adv_sa_streak >= req_bars:
                    i_ex = int(np.searchsorted(ts_1m_sec, b_end, side="left"))
                    if i_ex < n1:
                        ex_sec = b_end
                        p_ex = float(o_1m[i_ex])
                        reason = "4h_sa_flip"
                        break

        if ex_sec == 0:
            ex_sec = int(ts_1m_sec[-1]) + 60
            p_ex = float(np.exp(base_ctx["lc_1m"][-1]))
            reason = "eod_flat"

        trades.append(_make_trade(t0_sec, ent_sec, ex_sec, d_val, p_ent, p_ex, weight=w_trade, reason=reason))
        next_free_sec = ex_sec

    return trades, stats


# ==============================================================================
# SECTION 2: FULL CS-12 SUITE (15 STRATEGIES + DIAGNOSTICS + 4x4 PLATEAU)
# ==============================================================================

def run_cs12_suite(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_diagnostics_and_plateau: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wall_sig = exp194.compute_scalefree_opposing_wall(sf_ctx["lc_1h"], sf_ctx["atr_1h"])

    slp_cont_1d = base_ctx["pyr_1d"]["channels"]["slope_mid"]["continuum"]
    macro_chop = compute_scalefree_macro_chop_1d(df_1d, slp_cont_1d)
    h4_sa_roll_sd = pd.Series(base_ctx["h4_sa_score"]).rolling(90, min_periods=30).std(ddof=0).to_numpy(dtype=float)
    curv_cont_4h = base_ctx["pyr_4h"]["channels"]["curv_mid"]["continuum"]

    ts_1m_sec = base_ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    o_1m = base_ctx["o_1m"]
    lh_1m = base_ctx["lh_1m"]
    ll_1m = base_ctx["ll_1m"]
    ts_4h_close = base_ctx["ts_4h_close"]
    ts_1d_close = sf_ctx["ts_1d_open"] + 86400

    # Base 1D components
    tr_s1 = _sim_tsmom_with_overlay(df_1d, base_ctx["pyr_1d"], ts_1m_sec, o_1m, lh_1m, ll_1m, overlay="shield_ch45", vol_cap125=False)
    tr_e3_har = exp181._sim_tsmom_har_rv(df_1d, base_ctx, base_ctx["w_har_1d"], use_shield=False)
    tr_a3_har = exp181._sim_donch_har_rv(df_1d, base_ctx, base_ctx["w_har_1d"])
    tr_c1 = _build_blend_trades(tr_e3_har, tr_a3_har)

    pos_c1h = sf_ctx["pos_cont_1h"]
    slp_c1h = sf_ctx["slp_cont_1h"]
    cliff_d = sf_ctx["sf_cliff_density"]
    z_i3 = ideal_sig["z_i3_hold"]
    z_i4_rev = ideal_sig["z_i4_rev"]
    z_i4_exh = ideal_sig["z_i4_exhaust"]
    z_i4_haz = ideal_sig["z_i4_haz"]
    z_i5_eff = ideal_sig["z_i5_eff"]
    opp_lg = wall_sig["opp_wall_long"]
    opp_sh = wall_sig["opp_wall_short"]
    mc_z = macro_chop["sf_macro_chop_z"]

    def veto_cliff50(h1_idx: int, h4_ent: int, d_val: int) -> bool:
        pc = pos_c1h[h1_idx]
        sc = slp_c1h[h1_idx]
        if np.isfinite(pc) and np.isfinite(sc) and (float(d_val) * pc < -0.25) and (float(d_val) * sc < 0.0):
            return True
        cd = cliff_d[h1_idx]
        return bool(np.isfinite(cd) and cd > 0.50)

    def veto_cliff50_oppwall(h1_idx: int, h4_ent: int, d_val: int) -> bool:
        if veto_cliff50(h1_idx, h4_ent, d_val):
            return True
        ow = float(opp_lg[h1_idx] if d_val == 1 else opp_sh[h1_idx])
        return bool(np.isfinite(ow) and ow >= 0.375)

    def w_i3i4(h1_idx: int, h4_ent: int, d_val: int) -> float:
        return float(np.clip(1.0 + 0.25 * float(z_i3[h4_ent]) - 0.30 * float(z_i4_rev[h4_ent]), 0.40, 1.40))

    def w_i3i4_chop(h1_idx: int, h4_ent: int, d_val: int) -> float:
        m_chop = float(np.clip(1.0 + 0.30 * min(0.0, float(z_i5_eff[h4_ent])), 0.40, 1.00))
        return float(np.clip(w_i3i4(h1_idx, h4_ent, d_val) * m_chop, 0.30, 1.40))

    def k_trail_i4(h4p: int, running_mfe_atr: float) -> float:
        if h4p >= 0 and (float(z_i4_rev[h4p]) > 0.75 or float(z_i4_exh[h4p]) > 1.0):
            return 3.5
        return 6.0

    # --- Baselines ---
    tr_c1_i4_delev = exp192.sim_c1_with_sizing(
        tr_c1, ts_4h_close, lambda h4i: float(np.clip(1.0 - 0.25 * max(0.0, float(z_i4_haz[h4i])), 0.50, 1.00))
    )
    tr_r3_cl50, _ = sim_4h_sleeve_cs12(base_ctx, sf_ctx, h4_sa_roll_sd, curv_cont_4h, entry_veto_fn=veto_cliff50, weight_fn=w_i3i4)
    tr_cs10_p3 = exp181._combine_weighted_sleeves([("C1_I4", tr_c1_i4_delev, 0.40), ("S1", tr_s1, 0.35), ("R3_Cl50", tr_r3_cl50, 0.25)])

    tr_c1_i4i5 = exp192.sim_c1_with_sizing(
        tr_c1, ts_4h_close,
        lambda h4i: float(np.clip((1.0 - 0.25 * max(0.0, float(z_i4_haz[h4i]))) * (1.0 + 0.20 * float(z_i5_eff[h4i])), 0.45, 1.25)),
    )
    tr_r3_cl50_tr, _ = sim_4h_sleeve_cs12(
        base_ctx, sf_ctx, h4_sa_roll_sd, curv_cont_4h, entry_veto_fn=veto_cliff50, weight_fn=w_i3i4, k_chand_fn=k_trail_i4
    )
    tr_cs11_p2 = exp181._combine_weighted_sleeves([("C1_I4I5", tr_c1_i4i5, 0.40), ("S1", tr_s1, 0.35), ("R3_TrCl50", tr_r3_cl50_tr, 0.25)])

    # --- Track A: Existing-Info Usage Optimization ---
    tr_r3_sa2, _ = sim_4h_sleeve_cs12(
        base_ctx, sf_ctx, h4_sa_roll_sd, curv_cont_4h,
        entry_veto_fn=veto_cliff50, weight_fn=w_i3i4, k_chand_fn=k_trail_i4, sa_confirm_bars=2,
    )
    tr_r3_dz05, _ = sim_4h_sleeve_cs12(
        base_ctx, sf_ctx, h4_sa_roll_sd, curv_cont_4h,
        entry_veto_fn=veto_cliff50, weight_fn=w_i3i4, k_chand_fn=k_trail_i4, sa_deadzone_sd=0.50,
    )
    tr_r3_1dsh, _ = sim_4h_sleeve_cs12(
        base_ctx, sf_ctx, h4_sa_roll_sd, curv_cont_4h,
        entry_veto_fn=veto_cliff50, weight_fn=w_i3i4, k_chand_fn=k_trail_i4, use_1d_shield_on_sa=True,
    )
    tr_r3_best, _ = sim_4h_sleeve_cs12(
        base_ctx, sf_ctx, h4_sa_roll_sd, curv_cont_4h,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_i3i4_chop, k_chand_fn=k_trail_i4, use_1d_shield_on_sa=True,
    )

    tr_s1_i4i5 = scale_trades_by_entry_sec(
        tr_s1,
        lambda es, _d: (
            lambda h4i: float(np.clip((1.0 - 0.25 * max(0.0, float(z_i4_haz[h4i]))) * (1.0 + 0.20 * float(z_i5_eff[h4i])), 0.45, 1.25))
            if h4i >= 0 else 1.0
        )(int(np.searchsorted(ts_4h_close, es, side="right")) - 1),
    )

    tr_cs12_p1 = exp181._combine_weighted_sleeves([("C1_I4I5", tr_c1_i4i5, 0.40), ("S1_I4I5", tr_s1_i4i5, 0.35), ("R3_TrCl50", tr_r3_cl50_tr, 0.25)])
    tr_cs12_p2 = exp181._combine_weighted_sleeves([("C1_I4I5", tr_c1_i4i5, 0.40), ("S1_I4I5", tr_s1_i4i5, 0.35), ("R3_Best", tr_r3_best, 0.25)])

    # --- Track B: Missing Macro-Box / Whipsaw Info & Curvature Rolloff ---
    def _macro_delev_fn(alpha_mc: float):
        def _fn(es: int, _d: int) -> float:
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            return float(np.clip(1.0 - float(alpha_mc) * max(0.0, mv), 0.45, 1.00))
        return _fn

    tr_c1_mc = scale_trades_by_entry_sec(tr_c1_i4i5, _macro_delev_fn(0.25))
    tr_s1_mc = scale_trades_by_entry_sec(tr_s1_i4i5, _macro_delev_fn(0.25))
    tr_r3_curv, _ = sim_4h_sleeve_cs12(
        base_ctx, sf_ctx, h4_sa_roll_sd, curv_cont_4h,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_i3i4_chop, k_chand_fn=k_trail_i4,
        use_1d_shield_on_sa=True, curv_roll_k=3.5,
    )
    tr_cs12_p3 = exp181._combine_weighted_sleeves([("C1_MC", tr_c1_mc, 0.40), ("S1_MC", tr_s1_mc, 0.35), ("R3_Best", tr_r3_best, 0.25)])

    res: dict[str, list[dict[str, Any]]] = {
        "CS10_P3_Unified_C1I4_S1_R3Cliff50": tr_cs10_p3,
        "CS11_P2_Synergy_C1I4I5_S1_R3TrCl50": tr_cs11_p2,
        "CS11_R3_Cliff50_TrailTight": tr_r3_cl50_tr,
        "CS11_C1_I4Delev_I5Eff": tr_c1_i4i5,
        # Track A
        "CS12_R3_SA_Confirm2": tr_r3_sa2,
        "CS12_R3_SA_Deadzone05": tr_r3_dz05,
        "CS12_R3_SA_1DShield": tr_r3_1dsh,
        "CS12_R3_BestUsage": tr_r3_best,
        "CS12_S1_I4Delev_I5Eff": tr_s1_i4i5,
        "CS12_P1_Usage_S1Sized": tr_cs12_p1,
        "CS12_P2_Usage_Full": tr_cs12_p2,
        # Track B
        "CS12_C1_MacroChopDelev": tr_c1_mc,
        "CS12_S1_MacroChopDelev": tr_s1_mc,
        "CS12_R3_CurvRollTrail": tr_r3_curv,
        "CS12_P3_Usage_Plus_MacroBox": tr_cs12_p3,
    }

    diag_bundle: dict[str, Any] = {}
    plateau_rows: list[dict[str, Any]] = []
    if include_diagnostics_and_plateau:
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        block_bounds = []
        for b_id, s_str, e_str in WF_DEV_BLOCKS:
            s_ts = pd.Timestamp(f"{s_str} 00:00:00+00:00")
            e_ts = pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1)
            block_bounds.append({
                "id": b_id, "start": s_str, "end": e_str,
                "s_sec": int((s_ts - epoch).total_seconds()),
                "e_sec": int((e_ts - epoch).total_seconds()),
            })

        # 1) Shakeout Conversion Audit across 4H exit variants
        shakeout_audit: dict[str, Any] = {}
        for s_nm in ("CS11_R3_Cliff50_TrailTight", "CS12_R3_SA_Confirm2", "CS12_R3_SA_Deadzone05", "CS12_R3_SA_1DShield", "CS12_R3_BestUsage"):
            enr = exp194.enrich_trades_forensics(res[s_nm], "4h", df_1d, base_ctx, sf_ctx, ideal_sig, wall_sig, block_bounds)
            sm = exp194.summarize_failure_taxonomy(enr)
            s40_v = _summarize_subset(res[s_nm], use_60bps=False)
            eq_tmp, mdd_tmp, _, _, daily_tmp = _build_1m_mtm_and_daily(res[s_nm], ts_1m_sec, c_1m, df_1d.index)
            b26_tmp = round(float(daily_tmp.loc["2022-01-01":].sum()), 2)
            shakeout_audit[s_nm] = {
                "n_trades": sm["n_trades"],
                "n_winners": sm["n_winners"],
                "n_losers": sm["n_losers"],
                "tot40": s40_v["tot"],
                "b26_tot40": b26_tmp,
                "shakeout_count": sm["archetypes"]["F_I2_NoiseShakeout"]["count"],
                "shakeout_loss_pct": sm["archetypes"]["F_I2_NoiseShakeout"]["loss_sum_pct"],
                "giveback_count": sm["archetypes"]["F_I4_ProfitGiveback"]["count"],
                "giveback_loss_pct": sm["archetypes"]["F_I4_ProfitGiveback"]["loss_sum_pct"],
                "fakeout_count": sm["archetypes"]["F_I1_PureFakeout"]["count"],
                "fakeout_loss_pct": sm["archetypes"]["F_I1_PureFakeout"]["loss_sum_pct"],
                "chop_loss_pct": sm["archetypes"]["F_I5_ChopFriction"]["loss_sum_pct"],
            }

        # 2) Missing-Info Macro Chop Diagnostics (per block & trade-level separation on 1D C1 & S1)
        idx_1d = pd.DatetimeIndex(df_1d.index)
        blk_macro_means: dict[str, Any] = {}
        for blk in block_bounds:
            m_blk = (idx_1d >= pd.Timestamp(f"{blk['start']} 00:00:00+00:00")) & (idx_1d <= pd.Timestamp(f"{blk['end']} 23:59:59+00:00"))
            blk_macro_means[blk["id"]] = {
                "n_days": int(np.sum(m_blk)),
                "mean_ker_macro": round(float(np.nanmean(macro_chop["ker_macro"][m_blk])), 3),
                "mean_box_in_macro": round(float(np.nanmean(macro_chop["box_in_macro"][m_blk])), 3),
                "mean_flip_rate_macro": round(float(np.nanmean(macro_chop["flip_rate_macro"][m_blk])), 3),
                "mean_sf_macro_chop_z": round(float(np.nanmean(mc_z[m_blk])), 3),
            }

        def _attach_mc(enr_list: list[dict[str, Any]]) -> dict[str, Any]:
            for t in enr_list:
                k1d = max(0, int(np.searchsorted(ts_1d_close, int(t["entry_sec"]), side="right")) - 1)
                t["sf_macro_chop_z"] = round(float(mc_z[k1d]), 3)
                t["ker_macro"] = round(float(macro_chop["ker_macro"][k1d]) if np.isfinite(macro_chop["ker_macro"][k1d]) else 0.0, 3)
                t["box_in_macro"] = round(float(macro_chop["box_in_macro"][k1d]) if np.isfinite(macro_chop["box_in_macro"][k1d]) else 0.0, 3)
                t["flip_rate_macro"] = round(float(macro_chop["flip_rate_macro"][k1d]) if np.isfinite(macro_chop["flip_rate_macro"][k1d]) else 0.0, 3)
            out_g: dict[str, Any] = {}
            groups = {
                "Winner": [t for t in enr_list if t["net_ret_40"] > 0],
                "All_Losers": [t for t in enr_list if t["net_ret_40"] < 0],
                "F_I5_ChopFriction": [t for t in enr_list if t["archetype"] == "F_I5_ChopFriction"],
                "F_I4_LateExhaust": [t for t in enr_list if t["archetype"] == "F_I4_LateExhaust"],
                "B4_Trades": [t for t in enr_list if t["block"] == "B4_PostHalving_ChopBull"],
            }
            for gk, sub in groups.items():
                out_g[gk] = {
                    "n": len(sub),
                    "mean_sf_macro_chop_z": round(float(np.mean([x["sf_macro_chop_z"] for x in sub])), 3) if sub else 0.0,
                    "mean_z_i5_eff": round(float(np.mean([x["z_i5_eff"] for x in sub])), 3) if sub else 0.0,
                    "mean_ker_macro": round(float(np.mean([x["ker_macro"] for x in sub])), 3) if sub else 0.0,
                    "mean_box_in_macro": round(float(np.mean([x["box_in_macro"] for x in sub])), 3) if sub else 0.0,
                    "mean_flip_rate_macro": round(float(np.mean([x["flip_rate_macro"] for x in sub])), 3) if sub else 0.0,
                }
            return out_g

        enr_c1_i4i5 = exp194.enrich_trades_forensics(tr_c1_i4i5, "1d", df_1d, base_ctx, sf_ctx, ideal_sig, wall_sig, block_bounds)
        enr_s1_i4i5 = exp194.enrich_trades_forensics(tr_s1_i4i5, "1d", df_1d, base_ctx, sf_ctx, ideal_sig, wall_sig, block_bounds)

        diag_bundle = {
            "shakeout_conversion": shakeout_audit,
            "missing_info_block_profiles": blk_macro_means,
            "missing_info_1d_separation": {
                "CS11_C1_I4Delev_I5Eff": _attach_mc(enr_c1_i4i5),
                "CS12_S1_I4Delev_I5Eff": _attach_mc(enr_s1_i4i5),
            },
        }

        # 3) 4x4 Plateau: sa_deadzone_sd x alpha_macro_chop on CS12_P3
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2 = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))

        def _grid_stats(tr_l: list[dict[str, Any]]) -> dict[str, Any]:
            eq_g, mdd_full, _, _, daily_g = _build_1m_mtm_and_daily(tr_l, ts_1m_sec, c_1m, df_1d.index)
            s40_g = _summarize_subset(tr_l, use_60bps=False)
            cal_full = round(s40_g["tot"] / abs(mdd_full), 2) if mdd_full < 0.0 else 0.0
            sub = eq_g[i_b2:] - (eq_g[i_b2 - 1] if i_b2 > 0 else 0.0)
            tot_b26 = round(float(daily_g.loc["2022-01-01":].sum()), 2)
            pk = np.maximum.accumulate(np.concatenate([[0.0], sub]))[1:]
            mdd_b26 = round(float(np.min(np.concatenate([[0.0], sub - pk]))), 2) if len(sub) else 0.0
            cal_b26 = round(tot_b26 / abs(mdd_b26), 2) if mdd_b26 < 0.0 else 0.0
            b4_tot = round(float(daily_g.loc["2024-04-01":"2025-03-31"].sum()), 2)
            return {
                "tot40": s40_g["tot"], "mdd": round(mdd_full, 2), "calmar": cal_full,
                "tot40_b26": tot_b26, "mdd_b26": mdd_b26, "calmar_b26": cal_b26, "b4_tot40": b4_tot,
            }

        dz_grid = (0.0, 0.25, 0.50, 0.75)
        mc_grid = (0.0, 0.15, 0.25, 0.35)
        r3_dz_cache = {
            dz: sim_4h_sleeve_cs12(
                base_ctx, sf_ctx, h4_sa_roll_sd, curv_cont_4h,
                entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_i3i4_chop, k_chand_fn=k_trail_i4,
                sa_deadzone_sd=dz, use_1d_shield_on_sa=True,
            )[0]
            for dz in dz_grid
        }
        c1_mc_cache = {amc: scale_trades_by_entry_sec(tr_c1_i4i5, _macro_delev_fn(amc)) for amc in mc_grid}
        s1_mc_cache = {amc: scale_trades_by_entry_sec(tr_s1_i4i5, _macro_delev_fn(amc)) for amc in mc_grid}

        for dz in dz_grid:
            for amc in mc_grid:
                tr_g = exp181._combine_weighted_sleeves([
                    ("C1", c1_mc_cache[amc], 0.40),
                    ("S1", s1_mc_cache[amc], 0.35),
                    ("R3", r3_dz_cache[dz], 0.25),
                ])
                st = _grid_stats(tr_g)
                plateau_rows.append({
                    "sa_deadzone_sd": dz, "alpha_macro_chop": amc,
                    "p3_calmar": st["calmar"], "p3_b26_calmar": st["calmar_b26"],
                    "p3_mdd": st["mdd"], "p3_tot40": st["tot40"], "p3_b4_tot40": st["b4_tot40"],
                })

    return res, base_ctx, sf_ctx, ideal_sig, macro_chop, h4_sa_roll_sd, diag_bundle, plateau_rows, df_1d


# ==============================================================================
# SECTION 3: INVARIANT AUDITS (CAUSALITY + DUAL LOG-SYMMETRY)
# ==============================================================================

def run_cs12_invariant_audits(df_1h: pd.DataFrame, df_1m: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    base_res, base_ctx, base_sf, base_sig, base_mc, base_sd, diag_bundle, plateau_rows, df_1d = run_cs12_suite(
        df_1h, df_1m, include_diagnostics_and_plateau=True
    )

    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())
    pre_1d = np.asarray(base_sf["ts_1d_open"] < t_cut_sec)
    pre_4h = np.asarray(base_ctx["ts_4h_open"] < t_cut_sec)

    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    pert_res, _, _, _, pert_mc, pert_sd, _, _, _ = run_cs12_suite(df_1h_p, df_1m_p, include_diagnostics_and_plateau=False)

    mc_caus = float(np.max(np.abs(base_mc["sf_macro_chop_z"][pre_1d] - pert_mc["sf_macro_chop_z"][pre_1d])))
    sd_caus = float(np.nanmax(np.abs(base_sd[pre_4h] - pert_sd[pre_4h])))
    assert mc_caus == 0.0 and sd_caus == 0.0, f"Feature causality leak: mc={mc_caus}, sd={sd_caus}"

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

    p0 = float(df_1h["close"].iloc[0])
    df_1h_inv = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_inv = invert_ohlc_log_dual(df_1m, p0=p0)
    inv_res, _, _, _, inv_mc, inv_sd, _, _, _ = run_cs12_suite(df_1h_inv, df_1m_inv, include_diagnostics_and_plateau=False)

    mc_sym = float(np.max(np.abs(base_mc["sf_macro_chop_z"] - inv_mc["sf_macro_chop_z"])))
    sd_sym = float(np.nanmax(np.abs(base_sd - inv_sd)))
    assert mc_sym < 1e-10 and sd_sym < 1e-10, f"Dual-symmetry fail: mc={mc_sym}, sd={sd_sym}"

    audit_strats = [k for k in base_res if k.startswith("CS12_") or k == "CS11_P2_Synergy_C1I4I5_S1_R3TrCl50"]
    strat_sym: dict[str, Any] = {}
    for name in audit_strats:
        ta_list = base_res[name]
        tb_list = inv_res[name]
        assert len(ta_list) == len(tb_list), f"DualSym trade count mismatch on {name}: {len(ta_list)} vs {len(tb_list)}"
        max_w_diff = 0.0
        for ta, tb in zip(ta_list, tb_list):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] != tb["side"]
            dw = abs(ta["weight"] - tb["weight"])
            max_w_diff = max(max_w_diff, dw)
            assert dw < 1e-10, f"DualSym weight mismatch on {name}: {dw}"
        strat_sym[name] = {"n": len(ta_list), "max_weight_diff": float(round(max_w_diff, 14)), "exact_flip": True}

    print(f"  [PASS] CS-12 Causality (15/15 strategies + macro_chop_z + sa_sd < 2024-06-01): max_diff = {max(mc_caus, sd_caus, max_strat_caus):.2e}")
    print(f"  [PASS] CS-12 Dual Log-Symmetry ({len(audit_strats)}/{len(audit_strats)} exact flip, mc_sym={mc_sym:.2e}, sd_sym={sd_sym:.2e}) in {time.time()-t0:.1f}s")

    audit = {
        "macro_chop_causality_max_diff": float(mc_caus),
        "sa_sd_causality_max_diff": float(sd_caus),
        "strategy_causality_max_diff": float(max_strat_caus),
        "macro_chop_dual_sym_err": float(mc_sym),
        "sa_sd_dual_sym_err": float(sd_sym),
        "strategy_dual_symmetry": strat_sym,
    }
    return audit, {
        "res": base_res, "ctx": base_ctx, "sf_ctx": base_sf,
        "ideal_sig": base_sig, "macro_chop": base_mc,
        "diagnostics": diag_bundle, "plateau": plateau_rows, "df_1d": df_1d,
    }


# ==============================================================================
# SECTION 4: PLOTTING (3 VISUAL FIGURES)
# ==============================================================================

def _plot_cs12_figures(
    df_1d: pd.DataFrame,
    macro_chop: dict[str, np.ndarray],
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    diag: dict[str, Any],
    plateau_rows: list[dict[str, Any]],
) -> None:
    # --- Fig 1: 4H Shakeout Conversion + 1D S1 Sizing Ablation ---
    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(20, 6.8), dpi=150)

    sh_keys = [
        ("CS11_R3\nCl50+Trail", "CS11_R3_Cliff50_TrailTight"),
        ("CS12_R3\nSA_Conf2", "CS12_R3_SA_Confirm2"),
        ("CS12_R3\nSA_DZ05", "CS12_R3_SA_Deadzone05"),
        ("CS12_R3\nSA_1DShd", "CS12_R3_SA_1DShield"),
        ("CS12_R3\nBestUse", "CS12_R3_BestUsage"),
    ]
    sh_data = diag["shakeout_conversion"]
    x1a = np.arange(len(sh_keys))
    ax1a_r = ax1a.twinx()
    ax1a.bar(x1a - 0.18, [abs(sh_data[k]["shakeout_loss_pct"]) for _, k in sh_keys], width=0.35, color="#9467bd", label="F_I2 Shakeout |Loss%|")
    ax1a.bar(x1a + 0.18, [raw_metrics[k]["full_40bps"]["tot"] for _, k in sh_keys], width=0.35, color="#1f77b4", label="Full 75M Tot40%")
    ax1a_r.plot(x1a, [raw_metrics[k]["b26_oos"]["tot40"] for _, k in sh_keys], color="#ff7f0e", marker="o", lw=2.2, label="B2..B6 OOS Tot40%")
    for i, (_, k) in enumerate(sh_keys):
        t40_v = raw_metrics[k]["full_40bps"]["tot"]
        ax1a.text(x1a[i] - 0.18, abs(sh_data[k]["shakeout_loss_pct"]) + 2.0, f"N={sh_data[k]['shakeout_count']}", ha="center", va="bottom", fontsize=7.6)
        if t40_v >= 0:
            ax1a.text(x1a[i] + 0.18, t40_v + 2.0, f"60b:{raw_metrics[k]['full_60bps']['tot']:+.1f}%", ha="center", va="bottom", fontsize=7.4)
        else:
            ax1a.text(x1a[i] + 0.18, t40_v - 3.0, f"60b:{raw_metrics[k]['full_60bps']['tot']:+.1f}%", ha="center", va="top", fontsize=7.4, color="#d62728")
    ax1a.axhline(0.0, color="black", lw=0.8)
    ax1a.set_xticks(x1a)
    ax1a.set_xticklabels([lb for lb, _ in sh_keys], fontsize=8.5)
    ax1a.set_ylim(-50, max(raw_metrics[k]["full_40bps"]["tot"] for _, k in sh_keys) + 22)
    ax1a_r.set_ylim(-52, 34)
    ax1a.set_ylabel("Percent (%) [Bars]")
    ax1a_r.set_ylabel("B2..B6 OOS Tot40% [Line]", color="#ff7f0e")
    ax1a.set_title("A. 4H NoiseShakeout Resolution via SA Hysteresis / Deadzone / 1D Shield", fontweight="bold")
    l1, lb1 = ax1a.get_legend_handles_labels()
    l2, lb2 = ax1a_r.get_legend_handles_labels()
    ax1a.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.0)
    ax1a.grid(axis="y", alpha=0.25)

    p_keys = [
        ("CS10_P3", "CS10_P3_Unified_C1I4_S1_R3Cliff50"),
        ("CS11_P2\n(+C1_I5)", "CS11_P2_Synergy_C1I4I5_S1_R3TrCl50"),
        ("CS12_P1\n(+S1_I4I5)", "CS12_P1_Usage_S1Sized"),
        ("CS12_P2\n(+R3_Best)", "CS12_P2_Usage_Full"),
        ("CS12_P3\n(+MacroBox)", "CS12_P3_Usage_Plus_MacroBox"),
    ]
    x1b = np.arange(len(p_keys))
    cf = [raw_metrics[k]["mtm_calmar"] for _, k in p_keys]
    cb = [raw_metrics[k]["b26_oos"]["calmar"] for _, k in p_keys]
    ax1b.bar(x1b - 0.18, cf, width=0.35, color="#1f77b4", label="Full 75M MTM Calmar")
    ax1b.bar(x1b + 0.18, cb, width=0.35, color="#2ca02c", label="B2..B6 OOS Calmar")
    for i in range(len(p_keys)):
        k = p_keys[i][1]
        ax1b.text(x1b[i] - 0.18, cf[i] + 0.08, f"{cf[i]:.2f}\n({raw_metrics[k]['mtm_mdd']:+.1f}%)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax1b.text(x1b[i] + 0.18, cb[i] + 0.08, f"{cb[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1b.set_xticks(x1b)
    ax1b.set_xticklabels([lb for lb, _ in p_keys], fontsize=8.2)
    ax1b.set_ylim(0, max(cf) + 1.05)
    ax1b.set_ylabel("Calmar Ratio (1m MTM)")
    ax1b.set_title("B. Portfolio Progression: Existing-Info Usage vs Macro-Box Chop Layer", fontweight="bold")
    ax1b.legend(loc="upper left", fontsize=8.0)
    ax1b.grid(axis="y", alpha=0.25)

    fig1.savefig(PLOTS_DIR / "obs_cs12_4h_shakeout_fix_and_1d_sizing.png", bbox_inches="tight")
    plt.close(fig1)

    # --- Fig 2: Missing Information Audit (Macro-Box & Whipsaw Anatomy) ---
    fig2 = plt.figure(figsize=(21, 11.5), dpi=150)
    gs2 = gridspec.GridSpec(2, 2, figure=fig2, hspace=0.36, wspace=0.26)

    ax2a = fig2.add_subplot(gs2[0, :])
    idx_d = pd.DatetimeIndex(df_1d.index)
    ax2a_r = ax2a.twinx()
    ax2a.plot(idx_d, np.log10(df_1d["close"]), color="#111111", lw=1.1, alpha=0.65, label="log10(BTC Close)")
    ax2a_r.plot(idx_d, macro_chop["sf_macro_chop_z"], color="#d62728", lw=1.3, label="sf_macro_chop_z (Causal 34..144d)")
    ax2a_r.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax2a_r.axhline(0.5, color="#ff7f0e", ls=":", lw=0.9, label="Chop Alert z >= +0.5")
    for b_id, s_str, e_str in WF_DEV_BLOCKS:
        ts_s = pd.Timestamp(f"{s_str} 00:00:00+00:00")
        ax2a.axvline(ts_s, color="black", ls=":", lw=0.9)
        ax2a.text(ts_s + pd.Timedelta(days=15), float(np.log10(df_1d["close"]).max()) * 0.995, b_id.split("_")[0], fontsize=8.5, fontweight="bold", va="top")
    ax2a.set_ylabel("log10(BTCUSD)")
    ax2a_r.set_ylabel("Causal sf_macro_chop_z", color="#d62728")
    ax2a.set_title("A. Missing Info Timeline: Causal Scale-Free Macro Box/Whipsaw Z-Score vs B1..B6 Regimes", fontweight="bold")
    l1, lb1 = ax2a.get_legend_handles_labels()
    l2, lb2 = ax2a_r.get_legend_handles_labels()
    ax2a.legend(l1 + l2, lb1 + lb2, loc="upper left", ncol=3, fontsize=8.0)
    ax2a.grid(alpha=0.25)

    ax2b = fig2.add_subplot(gs2[1, 0])
    blk_ids = [b[0] for b in WF_DEV_BLOCKS]
    bprof = diag["missing_info_block_profiles"]
    xb = np.arange(len(blk_ids))
    ax2b.bar(xb - 0.18, [bprof[b]["mean_box_in_macro"] for b in blk_ids], width=0.34, color="#8c564b", label="Box-In Containment (34..144d)")
    ax2b.bar(xb + 0.18, [bprof[b]["mean_ker_macro"] for b in blk_ids], width=0.34, color="#1f77b4", label="KER Macro Efficiency (34..144d)")
    for i, b in enumerate(blk_ids):
        ax2b.text(xb[i], max(bprof[b]["mean_box_in_macro"], bprof[b]["mean_ker_macro"]) + 0.02, f"z={bprof[b]['mean_sf_macro_chop_z']:+.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2b.set_xticks(xb)
    ax2b.set_xticklabels([b.split("_")[0] for b in blk_ids], fontsize=8.5)
    ax2b.set_ylim(0, 0.92)
    ax2b.set_ylabel("Mean Value (0..1)")
    ax2b.set_title("B. Block Profile: Ultra-Macro Box Containment vs KER Efficiency", fontweight="bold")
    ax2b.legend(loc="upper right", fontsize=8.0)
    ax2b.grid(axis="y", alpha=0.25)

    ax2c = fig2.add_subplot(gs2[1, 1])
    sep_s1 = diag["missing_info_1d_separation"]["CS12_S1_I4Delev_I5Eff"]
    grps = ["Winner", "F_I5_ChopFriction", "F_I4_LateExhaust", "B4_Trades"]
    xg = np.arange(len(grps))
    ax2c.bar(xg - 0.18, [sep_s1[g]["mean_z_i5_eff"] for g in grps], width=0.34, color="#ff7f0e", label="4H Proxy z_i5_eff (7d)")
    ax2c.bar(xg + 0.18, [sep_s1[g]["mean_sf_macro_chop_z"] for g in grps], width=0.34, color="#d62728", label="New 1D sf_macro_chop_z (34..144d)")
    ax2c.axhline(0.0, color="black", lw=0.8)
    for i, g in enumerate(grps):
        ax2c.text(xg[i] - 0.18, sep_s1[g]["mean_z_i5_eff"] + (0.03 if sep_s1[g]["mean_z_i5_eff"] >= 0 else -0.07), f"{sep_s1[g]['mean_z_i5_eff']:+.2f}", ha="center", va="center", fontsize=7.6)
        ax2c.text(xg[i] + 0.18, sep_s1[g]["mean_sf_macro_chop_z"] + (0.03 if sep_s1[g]["mean_sf_macro_chop_z"] >= 0 else -0.07), f"{sep_s1[g]['mean_sf_macro_chop_z']:+.2f}", ha="center", va="center", fontsize=7.6)
    ax2c.set_xticks(xg)
    ax2c.set_xticklabels([f"{g.replace('F_', '')}\n(N={sep_s1[g]['n']})" for g in grps], fontsize=8.0)
    ax2c.set_ylim(-0.6, 0.85)
    ax2c.set_ylabel("Mean Z-Score at Entry")
    ax2c.set_title("C. 1D S1 Entry Separation: 7d Proxy vs 34..144d Macro-Box Z", fontweight="bold")
    ax2c.legend(loc="upper left", fontsize=7.8)
    ax2c.grid(axis="y", alpha=0.25)

    fig2.savefig(PLOTS_DIR / "obs_cs12_missing_info_macro_box_anatomy.png", bbox_inches="tight")
    plt.close(fig2)

    # --- Fig 3: Portfolio Equity Frontier + 4x4 Plateau ---
    dt_1m = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = np.arange(0, len(dt_1m), 60)
    if sl[-1] != len(dt_1m) - 1:
        sl = np.append(sl, len(dt_1m) - 1)
    dt_ds = dt_1m[sl]

    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(21, 6.8), dpi=150)

    eq_cfg = [
        ("CS10_P3", "CS10_P3_Unified_C1I4_S1_R3Cliff50", "#7f7f7f", "--", 1.4),
        ("CS11_P2", "CS11_P2_Synergy_C1I4I5_S1_R3TrCl50", "#1f77b4", "-", 1.7),
        ("CS12_P1 (+S1_I4I5)", "CS12_P1_Usage_S1Sized", "#2ca02c", "-", 1.8),
        ("CS12_P2 (+R3_Best)", "CS12_P2_Usage_Full", "#d62728", "-", 2.0),
        ("CS12_P3 (+MacroBox)", "CS12_P3_Usage_Plus_MacroBox", "#9467bd", "-.", 1.7),
    ]
    for lb, k, col, ls, lw in eq_cfg:
        rm = raw_metrics[k]
        ax3a.plot(dt_ds, all_eq_1m[k][sl], color=col, ls=ls, lw=lw, label=f"{lb} (Cal {rm['mtm_calmar']:.2f}, B26 {rm['b26_oos']['calmar']:.2f}, DD {rm['mtm_mdd']:.1f}%)")
    ax3a.axvline(pd.Timestamp("2022-01-01 00:00:00+00:00"), color="black", ls=":", lw=1.0)
    ax3a.set_ylim(-42, 265)
    ax3a.set_ylabel("Cumulative 1m MTM Net (%)")
    ax3a.set_title("A. Equity Frontier: CS10_P3 -> CS11_P2 -> CS12 Track A/B", fontweight="bold")
    ax3a.legend(loc="upper left", fontsize=7.6)
    ax3a.grid(alpha=0.25)

    dz_vals = sorted(set(r["sa_deadzone_sd"] for r in plateau_rows))
    amc_vals = sorted(set(r["alpha_macro_chop"] for r in plateau_rows))
    mat_p = np.zeros((len(dz_vals), len(amc_vals)))
    mat_b = np.zeros((len(dz_vals), len(amc_vals)))
    for r in plateau_rows:
        mat_p[dz_vals.index(r["sa_deadzone_sd"]), amc_vals.index(r["alpha_macro_chop"])] = r["p3_calmar"]
        mat_b[dz_vals.index(r["sa_deadzone_sd"]), amc_vals.index(r["alpha_macro_chop"])] = r["p3_b26_calmar"]
    im_p = ax3b.imshow(mat_p, cmap="YlGn", aspect="auto")
    ax3b.grid(False)
    ax3b.set_xticks(range(len(amc_vals)))
    ax3b.set_xticklabels([f"a_mc={v:.2f}" for v in amc_vals], fontsize=8.5)
    ax3b.set_yticks(range(len(dz_vals)))
    ax3b.set_yticklabels([f"dz_sd={v:.2f}" for v in dz_vals], fontsize=8.5)
    mid_v = float(np.min(mat_p) + 0.62 * (np.max(mat_p) - np.min(mat_p)))
    for i in range(len(dz_vals)):
        for j in range(len(amc_vals)):
            t_col = "white" if mat_p[i, j] >= mid_v else "black"
            ax3b.text(j, i, f"Cal {mat_p[i,j]:.2f}\nB26 {mat_b[i,j]:.2f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=t_col)
    fig3.colorbar(im_p, ax=ax3b, shrink=0.84, pad=0.02, label="Full 75M Calmar")
    ax3b.set_title("B. 4x4 Plateau (sa_deadzone_sd x alpha_macro_chop on CS12_P3)", fontweight="bold")

    fig3.savefig(PLOTS_DIR / "obs_cs12_portfolio_frontier_and_plateau.png", bbox_inches="tight")
    plt.close(fig3)


# ==============================================================================
# SECTION 5: MAIN ENTRYPOINT
# ==============================================================================

def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()

    audit, bundle = run_cs12_invariant_audits(df_1h, df_1m)
    res = bundle["res"]
    ctx = bundle["ctx"]
    macro_chop = bundle["macro_chop"]
    diag = bundle["diagnostics"]
    plateau_rows = bundle["plateau"]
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

        eq_1m, mtm_mdd, _, term_mtm_adj, daily_r = _build_1m_mtm_and_daily(tr_list, ts_1m_sec, c_1m, df_1d.index)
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
            "mtm_mdd": round(float(mtm_mdd), 2), "mtm_calmar": mtm_calmar,
            "b26_oos": {"tot40": tot_b26, "mdd": mdd_b26, "calmar": cal_b26, "pos_blocks": pos_b26_blks},
            "full_40bps": s40, "full_60bps": s60, "long_40bps": slg, "short_40bps": ssh,
            "pos_blocks_purged": pos_blocks_purged, "bootstrap_p": pval,
            "align_err": float(align_err), "blocks": blocks_out,
        }

    _plot_cs12_figures(df_1d, macro_chop, ts_1m_sec, all_eq_1m, raw_metrics, diag, plateau_rows)

    print(f"\n=== CS-12 SCORECARD (Full 75M B1..B6 + Post-Bubble OOS B2..B6 | BTC B&H: {btc_full_bh:+.2f}%) ===")
    for nm, m in raw_metrics.items():
        s40, s60, b26, blks = m["full_40bps"], m["full_60bps"], m["b26_oos"], m["blocks"]
        print(
            f"  {nm:38s}: N={s40['n']:3d} WR={s40['wr']:4.1f}% PF={s40['pf']:4.2f} "
            f"Tot40={s40['tot']:+7.2f}% Tot60={s60['tot']:+7.2f}% 1mDD={m['mtm_mdd']:+7.2f}% Cal={m['mtm_calmar']:4.2f} | "
            f"B26={b26['tot40']:+7.2f}% B26DD={b26['mdd']:+7.2f}% B26Cal={b26['calmar']:5.2f} ({b26['pos_blocks']}/5) | "
            f"B4={blks['B4_PostHalving_ChopBull']['mtm_tot_40']:+6.2f}% B6={blks['B6_Sharp_Bear']['mtm_tot_40']:+6.2f}% p={m['bootstrap_p']:.4f}"
        )

    best_p = max((nm for nm in raw_metrics if "_P" in nm), key=lambda nm: raw_metrics[nm]["mtm_calmar"])
    bm = raw_metrics[best_p]
    metrics_out = {
        "issue": 196,
        "experiment_id": "CS-12",
        "concept_doc": "01_CONCEPTS/ideal-information-hierarchy.md (CONC-INF-001)",
        "spec": "SPEC-EVAL-001 v1.0.0",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "best_cs12_portfolio": best_p,
        "best_cs12_calmar": bm["mtm_calmar"],
        "best_cs12_b26_calmar": bm["b26_oos"]["calmar"],
        "total_trades": bm["full_40bps"]["n"],
        "friction_cost_applied": FEE_40,
        "gross_mean_return": round(float(bm["full_40bps"]["gross_tot"] / max(bm["full_40bps"]["n"], 1) / 100.0), 6),
        "net_mean_return": round(float(bm["full_40bps"]["tot"] / max(bm["full_40bps"]["n"], 1) / 100.0), 6),
        "win_rate": round(float(bm["full_40bps"]["wr"] / 100.0), 4),
        "profit_factor": bm["full_40bps"]["pf"],
        "max_drawdown": round(abs(bm["mtm_mdd"]) / 100.0, 4),
        "max_1m_mtm_align_err": max(m["align_err"] for m in raw_metrics.values()),
        "invariants": audit,
        "diagnostics": diag,
        "plateau_4x4": plateau_rows,
        "strategies": raw_metrics,
        "runtime_sec": round(time.time() - t_all, 1),
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print(f"\nCS-12 complete in {time.time() - t_all:.1f}s -> {EXP_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
