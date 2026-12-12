#!/usr/bin/env python3
"""CS-14 (#200): Dynamic 1D Parent-Tide Structural Exit & 4H Symmetry Resolution (K-143).

Resolves K-143 from CS-13 (#198):
  - Pure L_swing + CurvRoll boosts 4H Long & B2..B6 OOS (CS13_P2 B26Cal 3.16),
    but 4H Short turns negative (-26.29%) without an upper-TF reversal exit.
  - Unconditional 4h_pyr_flip keeps Long/Short both positive (+37.19% / +19.07%),
    but prematurely exits 4H Long trend legs.

CS-14 separates structural exit roles dynamically by strictly causal closed-1D
continuum tide (`slp_cont_1d` / `pos_cont_1d`):
  - Counter-parent-tide (`not with_tide`): activate `4h_pyr_flip`
    (`d * pos_cont_4h < 0 & d * slp_cont_4h < 0`) so counter-tide / flipped trades
    exit structurally.
  - With-parent-tide (`with_tide`): suppress `4h_pyr_flip` and ride impulse waves
    with `1m L_swing_inv`, `I4` trail, and optional `4H CurvRoll` (`curv_roll_k=3.5`).

100% causal (`max_diff = 0.0`), 100% dual-log symmetric, ZERO `SA_1DShield`,
ZERO `4h_sa_flip` on CS-14 candidates, `Final Holdout >= 2026-04-01 00:00Z` SEALED.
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


exp171 = _load_mod("exp171_cs14", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp173 = _load_mod("exp173_cs14", "03_KNOWLEDGE/experiments/173-cs03-pyramid-convolution-and-core-evolution/run.py")
exp177 = _load_mod("exp177_cs14", "03_KNOWLEDGE/experiments/177-cs05d-dynamic-trail-retrace-and-compact-4layer/run.py")
exp181 = _load_mod("exp181_cs14", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs14", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs14", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs14", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs14", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp198 = _load_mod("exp198_cs14", "03_KNOWLEDGE/experiments/198-cs13-structural-exit-replacement/run.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)

load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
_make_trade = exp171._make_trade
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
_sim_tsmom_with_overlay = exp173._sim_tsmom_with_overlay
_build_blend_trades = exp173._build_blend_trades
simulate_trail_retrace_1m = exp177.simulate_trail_retrace_1m
_scan_1m_chand_and_lswing = exp198._scan_1m_chand_and_lswing


# ==============================================================================
# SECTION 1: STRICTLY CAUSAL 4H DYNAMIC 1D PARENT-TIDE STRUCTURAL EXIT SIMULATOR
# ==============================================================================

def _is_with_parent_tide(
    ts_1d_close: np.ndarray,
    slp_cont_1d: np.ndarray,
    pos_cont_1d: np.ndarray,
    ref_sec: int,
    d_val: int,
    tide_cond: str,
) -> bool:
    """Strictly causal closed-1D tide check (`side='right'` <= ref_sec)."""
    if tide_cond == "none":
        return True
    d1_idx = int(np.searchsorted(ts_1d_close, ref_sec, side="right")) - 1
    if d1_idx < 0:
        return False
    s1 = float(slp_cont_1d[d1_idx])
    p1 = float(pos_cont_1d[d1_idx])
    if tide_cond == "slp":
        return bool(np.isfinite(s1) and (float(d_val) * s1 > 0.0))
    if tide_cond == "both":
        return bool(np.isfinite(s1) and np.isfinite(p1) and (float(d_val) * s1 > 0.0) and (float(d_val) * p1 > 0.0))
    raise ValueError(f"Unsupported tide_cond={tide_cond}")


def sim_4h_sleeve_cs14(
    base_ctx: dict[str, Any],
    slp_cont_1d: np.ndarray,
    pos_cont_1d: np.ndarray,
    ts_1d_close: np.ndarray,
    entry_veto_fn: Callable[[int, int, int], bool] | None = None,
    weight_fn: Callable[[int, int, int], float] | None = None,
    k_chand_fn: Callable[[int, float], float] | None = None,
    use_sa_flip: bool = False,
    l_swing_buf_atr: float | None = None,
    use_pyr_struct_flip: bool = False,
    tide_cond: str = "none",
    curv_mode: str = "none",
    curv_roll_k: float | None = None,
    delta_conf: float = 0.75,
    d_trail: float = 0.50,
    k_chand_base: float = 6.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Causal 4H N55 L_swing simulator with Dynamic 1D Parent-Tide Role Separation."""
    ts_4h_close = base_ctx["ts_4h_close"]
    ts_4h_open = base_ctx["ts_4h_open"]
    cand_dir_4h = base_ctx["cand_dir_4h"]
    l_rev_4h = base_ctx["l_rev_4h"]
    atr_4h = base_ctx["atr_4h"]
    h4_sa = base_ctx["h4_sa_score"]
    ts_1h_close = base_ctx["ts_1h_close"]
    h1_vol_z = base_ctx["h1_vol_z"]

    pos_cont_4h = base_ctx["pyr_4h"]["channels"]["pos"]["continuum"]
    slp_cont_4h = base_ctx["pyr_4h"]["channels"]["slope_mid"]["continuum"]
    curv_cont_4h = base_ctx["pyr_4h"]["channels"]["curv_mid"]["continuum"]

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
        t0_sec = int(ts_4h_open[t])

        l_stop_log: float | None = None
        if l_swing_buf_atr is not None:
            l_stop_log = float(l_rev_4h[t]) - float(d_val) * float(l_swing_buf_atr) * entry_atr

        ex_sec = 0
        p_ex = 0.0
        reason = "eod_flat"
        t_start_4h = max(t + 1, int(np.searchsorted(ts_4h_close, ent_sec, side="right")) - 1)
        for k4 in range(t_start_4h, n4 - 1):
            b_start = max(ent_sec, int(ts_4h_open[k4]))
            b_end = int(ts_4h_close[k4])
            running_mfe_atr = float(d_val) * (ext_log - lp_ent) / max(entry_atr, 1e-8)
            k_cur = float(k_chand_fn(k4 - 1, running_mfe_atr)) if k_chand_fn is not None else k_chand_base

            if curv_roll_k is not None and curv_mode != "none" and running_mfe_atr >= 2.5 and k4 - 1 >= 0:
                apply_curv = curv_mode == "all"
                if curv_mode == "with_tide":
                    apply_curv = _is_with_parent_tide(ts_1d_close, slp_cont_1d, pos_cont_1d, b_start, d_val, tide_cond)
                elif curv_mode == "counter_tide":
                    apply_curv = not _is_with_parent_tide(ts_1d_close, slp_cont_1d, pos_cont_1d, b_start, d_val, tide_cond)
                if apply_curv:
                    cv = float(curv_cont_4h[k4 - 1])
                    if np.isfinite(cv) and (float(d_val) * cv < 0.0):
                        k_cur = min(k_cur, float(curv_roll_k))

            if b_end > b_start:
                stopped, s_sec, fill_px, ext_log, st_reason = _scan_1m_chand_and_lswing(
                    ts_1m_sec, o_1m, lh_1m, ll_1m, b_start, b_end, d_val, ext_log, k_cur, entry_atr, l_stop_log
                )
                if stopped:
                    ex_sec = s_sec
                    p_ex = fill_px
                    reason = st_reason
                    break

            if b_end >= ent_sec:
                if use_sa_flip:
                    sa_cur = float(h4_sa[k4])
                    if np.isfinite(sa_cur) and (float(d_val) * sa_cur < 0.0):
                        i_ex = int(np.searchsorted(ts_1m_sec, b_end, side="left"))
                        if i_ex < n1:
                            ex_sec = b_end
                            p_ex = float(o_1m[i_ex])
                            reason = "4h_sa_flip"
                            break

                enable_pyr = use_pyr_struct_flip
                if tide_cond != "none":
                    with_tide = _is_with_parent_tide(ts_1d_close, slp_cont_1d, pos_cont_1d, b_end, d_val, tide_cond)
                    enable_pyr = not with_tide
                if enable_pyr:
                    pc4 = float(pos_cont_4h[k4])
                    sc4 = float(slp_cont_4h[k4])
                    if np.isfinite(pc4) and np.isfinite(sc4) and (float(d_val) * pc4 < 0.0) and (float(d_val) * sc4 < 0.0):
                        i_ex = int(np.searchsorted(ts_1m_sec, b_end, side="left"))
                        if i_ex < n1:
                            ex_sec = b_end
                            p_ex = float(o_1m[i_ex])
                            reason = "4h_pyr_flip"
                            break

        if ex_sec == 0:
            ex_sec = int(ts_1m_sec[-1]) + 60
            p_ex = float(np.exp(base_ctx["lc_1m"][-1]))
            reason = "eod_flat"

        trades.append(_make_trade(t0_sec, ent_sec, ex_sec, d_val, p_ent, p_ex, weight=w_trade, reason=reason))
        next_free_sec = ex_sec

    return trades, stats


# ==============================================================================
# SECTION 2: FULL CS-14 SUITE (15 STRATEGIES + UNIVERSALITY + 4x4 PLATEAU)
# ==============================================================================

def run_cs14_suite(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_audits_and_plateau: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wall_sig = exp194.compute_scalefree_opposing_wall(sf_ctx["lc_1h"], sf_ctx["atr_1h"])

    slp_cont_1d = base_ctx["pyr_1d"]["channels"]["slope_mid"]["continuum"]
    pos_cont_1d = base_ctx["pyr_1d"]["channels"]["pos"]["continuum"]
    macro_chop = exp196.compute_scalefree_macro_chop_1d(df_1d, slp_cont_1d)

    ts_1m_sec = base_ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    o_1m = base_ctx["o_1m"]
    lh_1m = base_ctx["lh_1m"]
    ll_1m = base_ctx["ll_1m"]
    ts_4h_close = base_ctx["ts_4h_close"]
    ts_1d_close = sf_ctx["ts_1d_open"] + 86400

    # Clean 1D sleepers (ZERO SA_1DShield)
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

    def veto_cliff50_oppwall(h1_idx: int, h4_ent: int, d_val: int) -> bool:
        pc = pos_c1h[h1_idx]
        sc = slp_c1h[h1_idx]
        if np.isfinite(pc) and np.isfinite(sc) and (float(d_val) * pc < -0.25) and (float(d_val) * sc < 0.0):
            return True
        cd = cliff_d[h1_idx]
        if np.isfinite(cd) and cd > 0.50:
            return True
        ow = float(opp_lg[h1_idx] if d_val == 1 else opp_sh[h1_idx])
        return bool(np.isfinite(ow) and ow >= 0.375)

    def w_i3i4_chop(h1_idx: int, h4_ent: int, d_val: int) -> float:
        w0 = float(np.clip(1.0 + 0.25 * float(z_i3[h4_ent]) - 0.30 * float(z_i4_rev[h4_ent]), 0.40, 1.40))
        m_chop = float(np.clip(1.0 + 0.30 * min(0.0, float(z_i5_eff[h4_ent])), 0.40, 1.00))
        return float(np.clip(w0 * m_chop, 0.30, 1.40))

    def w_anti1d_delev_035(h1_idx: int, h4_ent: int, d_val: int) -> float:
        w = w_i3i4_chop(h1_idx, h4_ent, d_val)
        d1_idx = int(np.searchsorted(ts_1d_close, int(ts_4h_close[h4_ent]), side="right")) - 1
        if d1_idx >= 0:
            s1 = float(slp_cont_1d[d1_idx])
            p1 = float(pos_cont_1d[d1_idx])
            if np.isfinite(s1) and np.isfinite(p1) and (float(d_val) * s1 < 0.0) and (float(d_val) * p1 < 0.0):
                w *= 0.35
        return w

    def k_trail_i4(h4p: int, running_mfe_atr: float) -> float:
        if h4p >= 0 and (float(z_i4_rev[h4p]) > 0.75 or float(z_i4_exh[h4p]) > 1.0):
            return 3.5
        return 6.0

    tr_c1_i4i5 = exp192.sim_c1_with_sizing(
        tr_c1, ts_4h_close,
        lambda h4i: float(np.clip((1.0 - 0.25 * max(0.0, float(z_i4_haz[h4i]))) * (1.0 + 0.20 * float(z_i5_eff[h4i])), 0.45, 1.25)),
    )
    tr_s1_i4i5 = exp196.scale_trades_by_entry_sec(
        tr_s1,
        lambda es, _d: (
            lambda h4i: float(np.clip((1.0 - 0.25 * max(0.0, float(z_i4_haz[h4i]))) * (1.0 + 0.20 * float(z_i5_eff[h4i])), 0.45, 1.25))
            if h4i >= 0 else 1.0
        )(int(np.searchsorted(ts_4h_close, es, side="right")) - 1),
    )

    def _macro_delev_fn(es: int, _d: int) -> float:
        k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
        mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
        return float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))

    tr_c1_mc = exp196.scale_trades_by_entry_sec(tr_c1_i4i5, _macro_delev_fn)
    tr_s1_mc = exp196.scale_trades_by_entry_sec(tr_s1_i4i5, _macro_delev_fn)

    # 1) CS-13 Reference Baselines
    tr_cs13_sa_ref, _ = sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_i3i4_chop, k_chand_fn=k_trail_i4,
        use_sa_flip=True, l_swing_buf_atr=None, use_pyr_struct_flip=False, tide_cond="none", curv_mode="none",
    )
    tr_cs13_pyr, _ = sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_i3i4_chop, k_chand_fn=k_trail_i4,
        use_sa_flip=False, l_swing_buf_atr=None, use_pyr_struct_flip=True, tide_cond="none", curv_mode="none",
    )
    tr_cs13_lscurv, _ = sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_i3i4_chop, k_chand_fn=k_trail_i4,
        use_sa_flip=False, l_swing_buf_atr=1.0, use_pyr_struct_flip=False, tide_cond="none", curv_mode="all", curv_roll_k=3.5,
    )
    tr_cs13_p0 = exp181._combine_weighted_sleeves([("C1_MC", tr_c1_mc, 0.40), ("S1_MC", tr_s1_mc, 0.35), ("R3_SaRef", tr_cs13_sa_ref, 0.25)])
    tr_cs13_p2 = exp181._combine_weighted_sleeves([("C1_MC", tr_c1_mc, 0.40), ("S1_MC", tr_s1_mc, 0.35), ("R3_LSCurv", tr_cs13_lscurv, 0.25)])

    # 2) CS-14 Dynamic 1D Parent-Tide Structural Exits (ZERO 4h_sa_flip, ZERO SA_1DShield)
    tr_dt_ls10_nocurv, _ = sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_i3i4_chop, k_chand_fn=k_trail_i4,
        use_sa_flip=False, l_swing_buf_atr=1.0, tide_cond="slp", curv_mode="none", curv_roll_k=None,
    )
    tr_dt_ls10_curvall, _ = sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_i3i4_chop, k_chand_fn=k_trail_i4,
        use_sa_flip=False, l_swing_buf_atr=1.0, tide_cond="slp", curv_mode="all", curv_roll_k=3.5,
    )
    tr_dt_nols_curvwith, _ = sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_i3i4_chop, k_chand_fn=k_trail_i4,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_dt_ls15_curvwith, _ = sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_i3i4_chop, k_chand_fn=k_trail_i4,
        use_sa_flip=False, l_swing_buf_atr=1.5, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_dt_both_curvall, _ = sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_i3i4_chop, k_chand_fn=k_trail_i4,
        use_sa_flip=False, l_swing_buf_atr=1.0, tide_cond="both", curv_mode="all", curv_roll_k=3.5,
    )
    tr_anti1d_delev, _ = sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_anti1d_delev_035, k_chand_fn=k_trail_i4,
        use_sa_flip=False, l_swing_buf_atr=1.0, tide_cond="none", curv_mode="all", curv_roll_k=3.5,
    )

    # 3) Clean MacroBox Unified Portfolios (0.40 C1_MC + 0.35 S1_MC + 0.25 R3_CS14, matching CS13_P0/P2)
    tr_cs14_p1 = exp181._combine_weighted_sleeves([("C1_MC", tr_c1_mc, 0.40), ("S1_MC", tr_s1_mc, 0.35), ("R3_DT_LS10Curv", tr_dt_ls10_curvall, 0.25)])
    tr_cs14_p2 = exp181._combine_weighted_sleeves([("C1_MC", tr_c1_mc, 0.40), ("S1_MC", tr_s1_mc, 0.35), ("R3_DT_NoLSCurvW", tr_dt_nols_curvwith, 0.25)])
    tr_cs14_p3 = exp181._combine_weighted_sleeves([("C1_MC", tr_c1_mc, 0.40), ("S1_MC", tr_s1_mc, 0.35), ("R3_DT_LS15CurvW", tr_dt_ls15_curvwith, 0.25)])
    tr_cs14_p4 = exp181._combine_weighted_sleeves([("C1_MC", tr_c1_mc, 0.40), ("S1_MC", tr_s1_mc, 0.35), ("R3_DT_NoCurv", tr_dt_ls10_nocurv, 0.25)])

    res: dict[str, list[dict[str, Any]]] = {
        "CS13_R3_Ref_OppChop_SaFlip": tr_cs13_sa_ref,
        "CS13_R3_PyrStructFlip": tr_cs13_pyr,
        "CS13_R3_LSwing10_CurvRoll": tr_cs13_lscurv,
        "CS13_P0_CleanMacroBox_SaFlip": tr_cs13_p0,
        "CS13_P2_Clean_LSwingCurv": tr_cs13_p2,
        "CS14_R3_DynTide_LS10_NoCurv": tr_dt_ls10_nocurv,
        "CS14_R3_DynTide_LS10_CurvAll": tr_dt_ls10_curvall,
        "CS14_R3_DynTide_NoLS_CurvWith": tr_dt_nols_curvwith,
        "CS14_R3_DynTide_LS15_CurvWith": tr_dt_ls15_curvwith,
        "CS14_R3_DynTide_Both_CurvAll": tr_dt_both_curvall,
        "CS14_R3_Anti1D_Delev_LSwingCurv": tr_anti1d_delev,
        "CS14_P1_Clean_DynTide_LS10_Curv": tr_cs14_p1,
        "CS14_P2_Clean_DynTide_NoLS_CurvWith": tr_cs14_p2,
        "CS14_P3_Clean_DynTide_LS15_CurvWith": tr_cs14_p3,
        "CS14_P4_Clean_DynTide_NoCurv": tr_cs14_p4,
    }

    audits_bundle: dict[str, Any] = {}
    plateau_rows: list[dict[str, Any]] = []
    if include_audits_and_plateau:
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

        r3_keys = [
            "CS13_R3_Ref_OppChop_SaFlip",
            "CS13_R3_PyrStructFlip",
            "CS13_R3_LSwing10_CurvRoll",
            "CS14_R3_DynTide_LS10_NoCurv",
            "CS14_R3_DynTide_LS10_CurvAll",
            "CS14_R3_DynTide_NoLS_CurvWith",
            "CS14_R3_DynTide_LS15_CurvWith",
            "CS14_R3_DynTide_Both_CurvAll",
            "CS14_R3_Anti1D_Delev_LSwingCurv",
        ]
        _, _, _, _, daily_ref = _build_1m_mtm_and_daily(tr_cs13_sa_ref, ts_1m_sec, c_1m, df_1d.index)
        ref_blk_tot = {b["id"]: float(daily_ref.loc[b["start"]:b["end"]].sum()) for b in block_bounds}

        univ_out: dict[str, Any] = {}
        fail_out: dict[str, Any] = {}
        for rk in r3_keys:
            trl = res[rk]
            slg = _summarize_subset([t for t in trl if t["side"] == "long"], use_60bps=False)
            ssh = _summarize_subset([t for t in trl if t["side"] == "short"], use_60bps=False)
            _, _, _, _, dr_k = _build_1m_mtm_and_daily(trl, ts_1m_sec, c_1m, df_1d.index)
            blk_t = {b["id"]: round(float(dr_k.loc[b["start"]:b["end"]].sum()), 2) for b in block_bounds}
            n_beat = sum(1 for b in block_bounds if blk_t[b["id"]] > ref_blk_tot[b["id"]] + 1e-6)
            rcnt: dict[str, int] = {}
            for t in trl:
                r = str(t["reason"])
                rcnt[r] = rcnt.get(r, 0) + 1
            univ_out[rk] = {
                "long_tot40": slg["tot"], "short_tot40": ssh["tot"],
                "min_side_tot40": round(min(slg["tot"], ssh["tot"]), 2),
                "long_pf": slg["pf"], "short_pf": ssh["pf"],
                "blocks_tot40": blk_t, "blocks_beat_saflip": n_beat, "exit_reasons": rcnt,
            }
            enr = exp194.enrich_trades_forensics(trl, "4h", df_1d, base_ctx, sf_ctx, ideal_sig, wall_sig, block_bounds)
            sm = exp194.summarize_failure_taxonomy(enr)
            fail_out[rk] = {
                "n_trades": sm["n_trades"], "n_winners": sm["n_winners"], "n_losers": sm["n_losers"],
                "total_loss_pct": sm["total_loss_pct"],
                "archetypes": {
                    a: {"count": sm["archetypes"][a]["count"], "loss_pct": sm["archetypes"][a]["loss_sum_pct"]}
                    for a in exp194.FAILURE_ARCHETYPES
                },
            }

        audits_bundle = {"universality": univ_out, "failure_conversion": fail_out}

        # 4x4 Geometric Sensitivity Plateau on DynTide_Slp (l_swing_buf_atr x curv_roll_k)
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2 = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))

        def _grid_stats(tr_l: list[dict[str, Any]]) -> dict[str, Any]:
            eq_g, mdd_full, _, _, daily_g = _build_1m_mtm_and_daily(tr_l, ts_1m_sec, c_1m, df_1d.index)
            s40_g = _summarize_subset(tr_l, use_60bps=False)
            s60_g = _summarize_subset(tr_l, use_60bps=True)
            cal_full = round(s40_g["tot"] / abs(mdd_full), 2) if mdd_full < 0.0 else 0.0
            sub = eq_g[i_b2:] - (eq_g[i_b2 - 1] if i_b2 > 0 else 0.0)
            tot_b26 = round(float(daily_g.loc["2022-01-01":].sum()), 2)
            pk = np.maximum.accumulate(np.concatenate([[0.0], sub]))[1:]
            mdd_b26 = round(float(np.min(np.concatenate([[0.0], sub - pk]))), 2) if len(sub) else 0.0
            cal_b26 = round(tot_b26 / abs(mdd_b26), 2) if mdd_b26 < 0.0 else 0.0
            lg_v = _summarize_subset([x for x in tr_l if x["side"] == "long"], use_60bps=False)["tot"]
            sh_v = _summarize_subset([x for x in tr_l if x["side"] == "short"], use_60bps=False)["tot"]
            return {
                "tot40": s40_g["tot"], "tot60": s60_g["tot"], "mdd": round(mdd_full, 2), "calmar": cal_full,
                "tot40_b26": tot_b26, "calmar_b26": cal_b26, "long40": lg_v, "short40": sh_v,
            }

        for bv in (0.5, 1.0, 1.5, 2.0):
            for ck in (3.0, 3.5, 4.0, 4.5):
                tr_r3_g, _ = sim_4h_sleeve_cs14(
                    base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
                    entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_i3i4_chop, k_chand_fn=k_trail_i4,
                    use_sa_flip=False, l_swing_buf_atr=bv, tide_cond="slp", curv_mode="all", curv_roll_k=ck,
                )
                r3_st = _grid_stats(tr_r3_g)
                tr_p_g = exp181._combine_weighted_sleeves([("C1_MC", tr_c1_mc, 0.40), ("S1_MC", tr_s1_mc, 0.35), ("R3_DT", tr_r3_g, 0.25)])
                p_st = _grid_stats(tr_p_g)
                plateau_rows.append({
                    "l_swing_buf_atr": bv, "curv_roll_k": ck,
                    "r3_tot40": r3_st["tot40"], "r3_tot60": r3_st["tot60"],
                    "r3_b26_40": r3_st["tot40_b26"], "r3_calmar": r3_st["calmar"],
                    "r3_long40": r3_st["long40"], "r3_short40": r3_st["short40"],
                    "p_calmar": p_st["calmar"], "p_b26_calmar": p_st["calmar_b26"],
                    "p_mdd": p_st["mdd"], "p_tot40": p_st["tot40"],
                })

    return res, base_ctx, sf_ctx, audits_bundle, plateau_rows, df_1d


# ==============================================================================
# SECTION 3: INVARIANT AUDITS (CAUSALITY + DUAL LOG-SYMMETRY)
# ==============================================================================

def run_cs14_invariant_audits(df_1h: pd.DataFrame, df_1m: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    base_res, base_ctx, base_sf, audits_bundle, plateau_rows, df_1d = run_cs14_suite(
        df_1h, df_1m, include_audits_and_plateau=True
    )

    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())

    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    pert_res, _, _, _, _, _ = run_cs14_suite(df_1h_p, df_1m_p, include_audits_and_plateau=False)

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
    inv_res, _, _, _, _, _ = run_cs14_suite(df_1h_inv, df_1m_inv, include_audits_and_plateau=False)

    audit_strats = [k for k in base_res if k.startswith("CS14_")]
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

    print(f"  [PASS] CS-14 Causality ({len(base_res)}/{len(base_res)} strategies < 2024-06-01): max_diff = {max_strat_caus:.2e}")
    print(f"  [PASS] CS-14 Dual Log-Symmetry ({len(audit_strats)}/{len(audit_strats)} exact flip, 0 mismatches) in {time.time()-t0:.1f}s")

    audit = {
        "strategy_causality_max_diff": float(max_strat_caus),
        "strategy_dual_symmetry": strat_sym,
    }
    return audit, {
        "res": base_res, "ctx": base_ctx, "sf_ctx": base_sf,
        "audits": audits_bundle, "plateau": plateau_rows, "df_1d": df_1d,
    }


# ==============================================================================
# SECTION 4: PLOTTING (3 VISUAL FIGURES)
# ==============================================================================

def _plot_cs14_figures(
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    audits: dict[str, Any],
    plateau_rows: list[dict[str, Any]],
) -> None:
    # --- Fig 1: Parent-Tide Structural Ablation & Long/Short Symmetry ---
    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(22, 7.0), dpi=150)
    r3_items = [
        ("CS13 Ref\nSaFlip", "CS13_R3_Ref_OppChop_SaFlip"),
        ("CS13 Pyr\nFlip", "CS13_R3_PyrStructFlip"),
        ("CS13 LS10\n+Curv", "CS13_R3_LSwing10_CurvRoll"),
        ("DT LS10\nNoCurv", "CS14_R3_DynTide_LS10_NoCurv"),
        ("DT LS10\nCurvAll", "CS14_R3_DynTide_LS10_CurvAll"),
        ("DT NoLS\nCurvWith", "CS14_R3_DynTide_NoLS_CurvWith"),
        ("DT LS15\nCurvWith", "CS14_R3_DynTide_LS15_CurvWith"),
        ("DT Both\nCurvAll", "CS14_R3_DynTide_Both_CurvAll"),
        ("Anti1D\nDelev035", "CS14_R3_Anti1D_Delev_LSwingCurv"),
    ]
    x1 = np.arange(len(r3_items))
    t40 = [raw_metrics[k]["full_40bps"]["tot"] for _, k in r3_items]
    t60 = [raw_metrics[k]["full_60bps"]["tot"] for _, k in r3_items]
    b26 = [raw_metrics[k]["b26_oos"]["tot40"] for _, k in r3_items]
    ax1a.bar(x1 - 0.25, t40, width=0.25, color="#1f77b4", label="Full Tot40%")
    ax1a.bar(x1, t60, width=0.25, color="#2ca02c", label="Full Tot60%")
    ax1a.bar(x1 + 0.25, b26, width=0.25, color="#ff7f0e", label="B2..B6 OOS Tot40%")
    for i, (_, k) in enumerate(r3_items):
        cal_v = raw_metrics[k]["mtm_calmar"]
        top_v = max(t40[i], t60[i], b26[i], 0.0)
        ax1a.text(x1[i], top_v + 2.0, f"Cal {cal_v:.2f}\n({raw_metrics[k]['b26_oos']['pos_blocks']}/5)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax1a.axhline(0.0, color="black", lw=0.8)
    ax1a.axvline(2.5, color="gray", ls="--", lw=1.0)
    ax1a.set_xticks(x1)
    ax1a.set_xticklabels([f"{lb}\n(N={raw_metrics[k]['full_40bps']['n']})" for lb, k in r3_items], fontsize=7.3)
    ax1a.set_ylim(min(min(t60), min(b26), -5) - 10, max(t40) + 32)
    ax1a.set_ylabel("Net Return (%)")
    ax1a.set_title("A. 4H Sleeve: CS-13 Baselines vs Dynamic 1D Parent-Tide Exits", fontweight="bold")
    ax1a.legend(loc="upper left", ncol=3, fontsize=7.8, framealpha=0.94, facecolor="white")
    ax1a.grid(axis="y", alpha=0.25)

    univ = audits["universality"]
    lg_vals = [univ[k]["long_tot40"] for _, k in r3_items]
    sh_vals = [univ[k]["short_tot40"] for _, k in r3_items]
    xb = np.arange(len(r3_items))
    ax1b.bar(xb - 0.18, lg_vals, width=0.35, color="#1f77b4", label="Long Tot40%")
    ax1b.bar(xb + 0.18, sh_vals, width=0.35, color="#d62728", label="Short Tot40%")
    for i in range(len(r3_items)):
        ax1b.text(xb[i] - 0.18, max(lg_vals[i], 0) + 1.5, f"{lg_vals[i]:+.0f}%", ha="center", va="bottom", fontsize=7.0)
        sh_y = sh_vals[i] - 2.0 if sh_vals[i] < 0 else sh_vals[i] + 1.5
        sh_va = "top" if sh_vals[i] < 0 else "bottom"
        ax1b.text(xb[i] + 0.18, sh_y, f"{sh_vals[i]:+.0f}%", ha="center", va=sh_va, fontsize=7.0)
    ax1b.axhline(0.0, color="black", lw=0.8)
    ax1b.axvline(2.5, color="gray", ls="--", lw=1.0)
    ax1b.set_xticks(xb)
    ax1b.set_xticklabels([lb for lb, _ in r3_items], fontsize=7.3)
    ax1b.set_ylim(min(min(lg_vals), min(sh_vals), -5) - 12, max(max(lg_vals), max(sh_vals)) + 16)
    ax1b.set_ylabel("40 bps Net Return (%) by Side")
    ax1b.set_title("B. Dual-Side Symmetry Check (NoCurv Restores Short +13.4%, CurvRetains Short Trade-Off)", fontweight="bold")
    ax1b.legend(loc="upper left", fontsize=8.0, framealpha=0.94, facecolor="white")
    ax1b.grid(axis="y", alpha=0.25)

    fig1.savefig(PLOTS_DIR / "obs_cs14_parent_tide_ablation_and_symmetry.png", bbox_inches="tight")
    plt.close(fig1)

    # --- Fig 2: 5-Axis Failure Decomposition + B1..B6 Block Return Heatmap ---
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(22, 7.0), dpi=150)
    fc = audits["failure_conversion"]
    arch_colors = {
        "F_I4_ProfitGiveback": "#ff7f0e",
        "F_I2_NoiseShakeout": "#9467bd",
        "F_I3_MacroWall": "#d62728",
        "F_I4_LateExhaust": "#e377c2",
        "F_I5_ChopFriction": "#8c564b",
        "F_I1_PureFakeout": "#7f7f7f",
    }
    x2 = np.arange(len(r3_items))
    bot_l = np.zeros(len(r3_items))
    for arch in exp194.FAILURE_ARCHETYPES:
        lv = np.array([abs(fc[k]["archetypes"][arch]["loss_pct"]) for _, k in r3_items])
        ax2a.bar(x2, lv, bottom=bot_l, width=0.55, color=arch_colors[arch], label=arch.replace("F_", ""))
        for i in range(len(r3_items)):
            if lv[i] >= 18.0:
                ax2a.text(x2[i], bot_l[i] + lv[i] * 0.5, f"{lv[i]:.0f}%", ha="center", va="center", fontsize=6.8, color="white", fontweight="bold")
        bot_l += lv
    for i, (_, k) in enumerate(r3_items):
        sh_n = fc[k]["archetypes"]["F_I2_NoiseShakeout"]["count"]
        ax2a.text(x2[i], bot_l[i] + 3.0, f"-{bot_l[i]:.0f}%\n(I2:{sh_n})", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax2a.axvline(2.5, color="gray", ls="--", lw=1.0)
    ax2a.set_xticks(x2)
    ax2a.set_xticklabels([lb for lb, _ in r3_items], fontsize=7.3)
    ax2a.set_ylim(0, max(bot_l) + 52)
    ax2a.set_ylabel("Total Gross Loss Magnitude (%)")
    ax2a.set_title("A. 5-Axis Gross Loss & I2 Shakeout Count (L=Losers, I2=Shakeout)", fontweight="bold")
    leg2a = ax2a.legend(loc="upper right", ncol=2, fontsize=7.4, frameon=True, framealpha=0.95, facecolor="white")
    leg2a.set_zorder(10)
    ax2a.grid(axis="y", alpha=0.25)

    # Panel B: B1..B6 MTM Return Matrix (Key 4H & Portfolio Models)
    blk_ids = [b[0] for b in WF_DEV_BLOCKS]
    blk_short = ["B1\nBull1", "B2\nBear1", "B3\nETF", "B4\nChop", "B5\nBull2", "B6\nBear2"]
    row_cfg = [
        ("CS13_R3 SaFlip", "CS13_R3_Ref_OppChop_SaFlip"),
        ("CS13_R3 PyrFlip", "CS13_R3_PyrStructFlip"),
        ("CS13_R3 LSCurv", "CS13_R3_LSwing10_CurvRoll"),
        ("CS14_R3 DT NoCurv", "CS14_R3_DynTide_LS10_NoCurv"),
        ("CS14_R3 DT CurvAll", "CS14_R3_DynTide_LS10_CurvAll"),
        ("CS14_R3 DT NoLS", "CS14_R3_DynTide_NoLS_CurvWith"),
        ("CS13_P2 LSCurv", "CS13_P2_Clean_LSwingCurv"),
        ("CS14_P1 DT+LSCurv", "CS14_P1_Clean_DynTide_LS10_Curv"),
        ("CS14_P2 DT+NoLS", "CS14_P2_Clean_DynTide_NoLS_CurvWith"),
        ("CS14_P4 DT+NoCurv", "CS14_P4_Clean_DynTide_NoCurv"),
    ]
    mat_b = np.zeros((len(row_cfg), len(blk_ids)))
    for ri, (_, k) in enumerate(row_cfg):
        for ci, bid in enumerate(blk_ids):
            mat_b[ri, ci] = raw_metrics[k]["blocks"][bid]["mtm_tot_40"]
    vmax = max(abs(np.min(mat_b)), abs(np.max(mat_b)), 1.0)
    im_b = ax2b.imshow(mat_b, cmap="RdYlGn", vmin=-40.0, vmax=min(vmax, 100.0), aspect="auto")
    ax2b.grid(False)
    ax2b.set_xticks(range(len(blk_short)))
    ax2b.set_xticklabels(blk_short, fontsize=8.0)
    ax2b.set_yticks(range(len(row_cfg)))
    ax2b.set_yticklabels([lb for lb, _ in row_cfg], fontsize=8.0)
    ax2b.axhline(5.5, color="black", lw=1.6)
    for ri in range(len(row_cfg)):
        for ci in range(len(blk_ids)):
            v = mat_b[ri, ci]
            tc = "white" if (v < -25.0 or v > 78.0) else "black"
            ax2b.text(ci, ri, f"{v:+.1f}%", ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc)
    fig2.colorbar(im_b, ax=ax2b, shrink=0.84, pad=0.02, label="Block 40bps MTM Net (%)")
    ax2b.set_title("B. B1..B6 Block Universality (Above Line: 4H Sleeves | Below: Portfolios)", fontweight="bold")

    fig2.savefig(PLOTS_DIR / "obs_cs14_failure_taxonomy_and_blocks.png", bbox_inches="tight")
    plt.close(fig2)

    # --- Fig 3: Portfolio Equity Frontier & 4x4 DynTide Plateau ---
    dt_1m = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = np.arange(0, len(dt_1m), 60)
    if sl[-1] != len(dt_1m) - 1:
        sl = np.append(sl, len(dt_1m) - 1)
    dt_ds = dt_1m[sl]

    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(21, 6.8), dpi=150)
    eq_cfg = [
        ("CS13_P0 (SaFlip)", "CS13_P0_CleanMacroBox_SaFlip", "#7f7f7f", "--", 1.5),
        ("CS13_P2 (LSwing+Curv)", "CS13_P2_Clean_LSwingCurv", "#1f77b4", "-", 1.9),
        ("CS14_P1 (DT LS10+Curv)", "CS14_P1_Clean_DynTide_LS10_Curv", "#d62728", "-", 1.9),
        ("CS14_P2 (DT NoLS+CurvW)", "CS14_P2_Clean_DynTide_NoLS_CurvWith", "#2ca02c", "-.", 1.8),
        ("CS14_P3 (DT LS15+CurvW)", "CS14_P3_Clean_DynTide_LS15_CurvWith", "#9467bd", "-.", 1.7),
        ("CS14_P4 (DT LS10 NoCurv)", "CS14_P4_Clean_DynTide_NoCurv", "#ff7f0e", ":", 1.9),
    ]
    for lb, k, col, ls, lw in eq_cfg:
        rm = raw_metrics[k]
        ax3a.plot(dt_ds, all_eq_1m[k][sl], color=col, ls=ls, lw=lw, label=f"{lb} (Cal {rm['mtm_calmar']:.2f}, B26 {rm['b26_oos']['calmar']:.2f}, DD {rm['mtm_mdd']:.1f}%)")
    ax3a.axvline(pd.Timestamp("2022-01-01 00:00:00+00:00"), color="black", ls=":", lw=1.0, zorder=1)
    ax3a.set_ylim(-42, 260)
    ax3a.set_ylabel("Cumulative 1m MTM Net (%)")
    ax3a.set_title("A. Clean Portfolios (ZERO SA_1DShield): CS-13 vs CS-14 DynTide Frontier", fontweight="bold")
    leg3 = ax3a.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.95, facecolor="white")
    leg3.set_zorder(10)
    ax3a.grid(alpha=0.25)

    b_vals = sorted(set(r["l_swing_buf_atr"] for r in plateau_rows))
    c_vals = sorted(set(r["curv_roll_k"] for r in plateau_rows))
    mat_r3 = np.zeros((len(b_vals), len(c_vals)))
    mat_p = np.zeros((len(b_vals), len(c_vals)))
    mat_mdd = np.zeros((len(b_vals), len(c_vals)))
    for r in plateau_rows:
        i = b_vals.index(r["l_swing_buf_atr"])
        j = c_vals.index(r["curv_roll_k"])
        mat_r3[i, j] = r["r3_tot40"]
        mat_p[i, j] = r["p_calmar"]
        mat_mdd[i, j] = r["p_mdd"]
    im_p = ax3b.imshow(mat_p, cmap="YlGn", aspect="auto")
    ax3b.grid(False)
    ax3b.set_xticks(range(len(c_vals)))
    ax3b.set_xticklabels([f"curv_k={v:.1f}" for v in c_vals], fontsize=8.5)
    ax3b.set_yticks(range(len(b_vals)))
    ax3b.set_yticklabels([f"l_buf={v:.1f} ATR" for v in b_vals], fontsize=8.5)
    mid_v = float(np.min(mat_p) + 0.62 * (np.max(mat_p) - np.min(mat_p)))
    for i in range(len(b_vals)):
        for j in range(len(c_vals)):
            t_col = "white" if mat_p[i, j] >= mid_v else "black"
            ax3b.text(j, i, f"P Cal {mat_p[i,j]:.2f}\nR3 {mat_r3[i,j]:+.1f}%\nDD {mat_mdd[i,j]:.1f}%", ha="center", va="center", fontsize=7.6, fontweight="bold", color=t_col)
    fig3.colorbar(im_p, ax=ax3b, shrink=0.84, pad=0.02, label="Portfolio Calmar")
    ax3b.set_title("B. 4x4 Geometric Plateau: DynTide_Slp (l_swing_buf x curv_roll_k)", fontweight="bold")

    fig3.savefig(PLOTS_DIR / "obs_cs14_portfolio_frontier_and_plateau.png", bbox_inches="tight")
    plt.close(fig3)


# ==============================================================================
# SECTION 5: MAIN ENTRYPOINT
# ==============================================================================

def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()

    audit, bundle = run_cs14_invariant_audits(df_1h, df_1m)
    res = bundle["res"]
    ctx = bundle["ctx"]
    audits = bundle["audits"]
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

    _plot_cs14_figures(ts_1m_sec, all_eq_1m, raw_metrics, audits, plateau_rows)

    print(f"\n=== CS-14 SCORECARD (Full 75M B1..B6 + Post-Bubble OOS B2..B6 | BTC B&H: {btc_full_bh:+.2f}%) ===")
    for nm, m in raw_metrics.items():
        s40, s60, b26 = m["full_40bps"], m["full_60bps"], m["b26_oos"]
        sl, ss = m["long_40bps"]["tot"], m["short_40bps"]["tot"]
        print(
            f"  {nm:35s}: N={s40['n']:3d} WR={s40['wr']:4.1f}% PF={s40['pf']:4.2f} "
            f"Tot40={s40['tot']:+7.2f}% Tot60={s60['tot']:+7.2f}% 1mDD={m['mtm_mdd']:+7.2f}% Cal={m['mtm_calmar']:4.2f} "
            f"[L={sl:+6.1f} S={ss:+6.1f}] | B26={b26['tot40']:+6.2f}% B26Cal={b26['calmar']:5.2f} ({b26['pos_blocks']}/5) p={m['bootstrap_p']:.4f}"
        )

    best_p = max((nm for nm in raw_metrics if "_P" in nm), key=lambda nm: raw_metrics[nm]["mtm_calmar"])
    bm = raw_metrics[best_p]
    metrics_out = {
        "issue": 200,
        "experiment_id": "CS-14",
        "concept_doc": "01_CONCEPTS/ideal-information-hierarchy.md (CONC-INF-001)",
        "spec": "SPEC-EVAL-001 v1.0.0",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "best_cs14_portfolio": best_p,
        "best_cs14_calmar": bm["mtm_calmar"],
        "best_cs14_b26_calmar": bm["b26_oos"]["calmar"],
        "total_trades": bm["full_40bps"]["n"],
        "friction_cost_applied": FEE_40,
        "gross_mean_return": round(float(bm["full_40bps"]["gross_tot"] / max(bm["full_40bps"]["n"], 1) / 100.0), 6),
        "net_mean_return": round(float(bm["full_40bps"]["tot"] / max(bm["full_40bps"]["n"], 1) / 100.0), 6),
        "win_rate": round(float(bm["full_40bps"]["wr"] / 100.0), 4),
        "profit_factor": bm["full_40bps"]["pf"],
        "max_drawdown": round(abs(bm["mtm_mdd"]) / 100.0, 4),
        "max_1m_mtm_align_err": max(m["align_err"] for m in raw_metrics.values()),
        "invariants": audit,
        "universality": audits["universality"],
        "failure_conversion": audits["failure_conversion"],
        "plateau_4x4": plateau_rows,
        "strategies": raw_metrics,
        "runtime_sec": round(time.time() - t_all, 1),
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print(f"\nCS-14 complete in {time.time() - t_all:.1f}s -> {EXP_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
