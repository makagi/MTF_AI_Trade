#!/usr/bin/env python3
"""CS-19 (#218): Trend-Gated 1D Whipsaw Defense (K-155 Resolution) & Zero-32f Role-Matched Universal V2 Frontier.

Evaluates three pre-registered hypotheses on the strictly sealed BTCUSD Dev Universe (< 2026-04-01):
  - H1 (K-155 Resolution): Apply whipsaw damping ONLY to 1D trend sleeves (`C1`, `S1` -- never `R3`),
    gated by macro non-trending state (`trnd_gate`, `excess`, `mc_gate`), plus a 4x4 grid over
    `beta_whip_1d x gamma_trnd`.
  - H2 (K-154 Hybrid Integration): Combine zero-32f `R3_UnivV2_SwingHaz` (`CS18_B2`) with 1D `C1_MC/S1_MC`,
    `HOCap x Coil`, and 1D trend-gated whipsaw defense.
  - H3 (100% Zero-Fixed-32f Pure Scale-Relative Frontier): Compare pure `SwingRep` vs Role-Matched
    (`C1_V2W/S1_V2W` + `R3_V2S` + `HOCap x Coil`), plus a 4x4 `alpha_cap x beta_coil` plateau vs `CS18_B5`.

ZERO `SA_1DShield`, ZERO `4h_sa_flip`, `Final Holdout >= 2026-04-01 00:00Z` 100% SEALED.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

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


exp171 = _load_mod("exp171_cs19", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp173 = _load_mod("exp173_cs19", "03_KNOWLEDGE/experiments/173-cs03-pyramid-convolution-and-core-evolution/run.py")
exp181 = _load_mod("exp181_cs19", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs19", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs19", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs19", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs19", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp200 = _load_mod("exp200_cs19", "03_KNOWLEDGE/experiments/200-cs14-parent-tide-structural-exit/run.py")
exp214 = _load_mod("exp214_cs19", "03_KNOWLEDGE/experiments/214-cs17-sleeve-matched-scale-and-mor212-structure/run.py")
exp216 = _load_mod("exp216_cs19", "03_KNOWLEDGE/experiments/216-cs18-hocap-coil-frontier-and-universal-i4v2/run.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)

load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
_sim_tsmom_with_overlay = exp173._sim_tsmom_with_overlay
_build_blend_trades = exp173._build_blend_trades
_lookup_causal = exp216._lookup_causal
_clean_json = exp216._clean_json


def _compute_eff_whip(
    wz: float,
    tz: float,
    mv: float,
    whip_mode: str,
    gamma_trnd: float,
) -> float:
    """Strictly even-symmetric effective whipsaw severity under causal regime gating."""
    raw_w = max(0.0, float(wz))
    if whip_mode == "ungated":
        return raw_w
    if whip_mode == "trnd_gate":
        return raw_w * float(np.clip(1.0 - float(gamma_trnd) * max(0.0, float(tz)), 0.0, 1.0))
    if whip_mode == "excess":
        return max(0.0, float(wz) - max(0.0, float(tz)))
    if whip_mode == "mc_gate":
        return raw_w if float(mv) > 0.0 else 0.0
    raise ValueError(f"Unknown whip_mode: {whip_mode}")


def _grid_stats(
    tr_l: list[dict[str, Any]],
    ts_1m_sec: np.ndarray,
    c_1m: np.ndarray,
    idx_1d: pd.DatetimeIndex,
    i_b2: int,
    b4_s: str,
    b4_e: str,
) -> dict[str, float]:
    eq_g, mdd_full, _, _, daily_g = _build_1m_mtm_and_daily(tr_l, ts_1m_sec, c_1m, idx_1d)
    s40_g = _summarize_subset(tr_l, use_60bps=False)
    s60_g = _summarize_subset(tr_l, use_60bps=True)
    cal_full = round(s40_g["tot"] / abs(mdd_full), 2) if mdd_full < 0.0 else 0.0
    sub = eq_g[i_b2:] - (eq_g[i_b2 - 1] if i_b2 > 0 else 0.0)
    tot_b26 = round(float(daily_g.loc["2022-01-01":].sum()), 2)
    pk = np.maximum.accumulate(np.concatenate([[0.0], sub]))[1:]
    mdd_b26 = round(float(np.min(np.concatenate([[0.0], sub - pk]))), 2) if len(sub) else 0.0
    cal_b26 = round(tot_b26 / abs(mdd_b26), 2) if mdd_b26 < 0.0 else 0.0
    b1_tot = round(float(daily_g.loc["2020-01-01":"2021-12-31"].sum()), 2)
    b4_tot = round(float(daily_g.loc[b4_s:b4_e].sum()), 2)
    return {
        "tot40": float(s40_g["tot"]),
        "tot60": float(s60_g["tot"]),
        "mdd": round(float(mdd_full), 2),
        "calmar": float(cal_full),
        "tot40_b26": float(tot_b26),
        "mdd_b26": round(float(mdd_b26), 2),
        "calmar_b26": float(cal_b26),
        "mtm_b1": float(b1_tot),
        "mtm_b4": float(b4_tot),
    }


def _compute_regime_diag(
    df_1h: pd.DataFrame,
    ts_1h_close: np.ndarray,
    ts_1d_close: np.ndarray,
    b78: dict[str, np.ndarray],
    mc_z: np.ndarray,
) -> dict[str, Any]:
    """Measure B1..B6 causal firing frequencies and means of raw vs trend-gated whipsaw."""
    wz_arr = b78["z_i4_whipsaw"]
    tz_arr = b78["z_i5_trnd"]
    idx_mc = np.searchsorted(ts_1d_close, ts_1h_close, side="right") - 1
    mc_1h = np.where(idx_mc >= 0, mc_z[np.maximum(idx_mc, 0)], 0.0)
    mc_1h = np.where(np.isfinite(mc_1h), mc_1h, 0.0)

    raw_w = np.maximum(0.0, np.where(np.isfinite(wz_arr), wz_arr, 0.0))
    tz_fin = np.where(np.isfinite(tz_arr), tz_arr, 0.0)
    trnd_gate = raw_w * np.clip(1.0 - 1.0 * np.maximum(0.0, tz_fin), 0.0, 1.0)
    excess = np.maximum(0.0, np.where(np.isfinite(wz_arr), wz_arr, 0.0) - np.maximum(0.0, tz_fin))
    mc_gate = np.where(mc_1h > 0.0, raw_w, 0.0)

    diag: dict[str, Any] = {}
    idx_1h = pd.DatetimeIndex(df_1h.index)
    for b_id, s_str, e_str in WF_DEV_BLOCKS:
        s_ts = pd.Timestamp(f"{s_str} 00:00:00+00:00")
        e_ts = pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1)
        m = (idx_1h >= s_ts) & (idx_1h < e_ts)
        diag[b_id] = {
            "n_1h": int(np.sum(m)),
            "z_i4_whipsaw_mean": round(float(np.mean(wz_arr[m])), 4),
            "z_i5_trnd_mean": round(float(np.mean(tz_fin[m])), 4),
            "mc_z_mean": round(float(np.mean(mc_1h[m])), 4),
            "raw_whip_pos_pct": round(float(np.mean(raw_w[m] > 0.0) * 100.0), 2),
            "trnd_gate_pos_pct": round(float(np.mean(trnd_gate[m] > 0.0) * 100.0), 2),
            "excess_pos_pct": round(float(np.mean(excess[m] > 0.0) * 100.0), 2),
            "mc_gate_pos_pct": round(float(np.mean(mc_gate[m] > 0.0) * 100.0), 2),
            "raw_whip_mean": round(float(np.mean(raw_w[m])), 4),
            "trnd_gate_mean": round(float(np.mean(trnd_gate[m])), 4),
            "excess_mean": round(float(np.mean(excess[m])), 4),
            "mc_gate_mean": round(float(np.mean(mc_gate[m])), 4),
        }
    return diag


def run_cs19_suite(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_plateaus_and_diag: bool = False,
) -> dict[str, Any]:
    """Run all 16 CS-19 strategies cleanly with ZERO SA_1DShield and ZERO 4h_sa_flip."""
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wall_sig = exp194.compute_scalefree_opposing_wall(sf_ctx["lc_1h"], sf_ctx["atr_1h"])
    univ_res = exp216.build_universal_v2_1h(df_1h)
    ops = exp214.compute_mor212_structural_operators(univ_res["ladder"])

    slp_cont_1d = base_ctx["pyr_1d"]["channels"]["slope_mid"]["continuum"]
    pos_cont_1d = base_ctx["pyr_1d"]["channels"]["pos"]["continuum"]
    macro_chop = exp196.compute_scalefree_macro_chop_1d(df_1d, slp_cont_1d)

    ts_1m_sec = base_ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    o_1m, lh_1m, ll_1m = base_ctx["o_1m"], base_ctx["lh_1m"], base_ctx["ll_1m"]
    ts_1h_close, ts_4h_close = base_ctx["ts_1h_close"], base_ctx["ts_4h_close"]
    ts_1d_close = sf_ctx["ts_1d_open"] + 86400

    # Clean 1D sleepers (ZERO SA_1DShield)
    tr_s1 = _sim_tsmom_with_overlay(df_1d, base_ctx["pyr_1d"], ts_1m_sec, o_1m, lh_1m, ll_1m, overlay="shield_ch45", vol_cap125=False)
    tr_e3_har = exp181._sim_tsmom_har_rv(df_1d, base_ctx, base_ctx["w_har_1d"], use_shield=False)
    tr_a3_har = exp181._sim_donch_har_rv(df_1d, base_ctx, base_ctx["w_har_1d"])
    tr_c1 = _build_blend_trades(tr_e3_har, tr_a3_har)

    pos_c1h, slp_c1h = sf_ctx["pos_cont_1h"], sf_ctx["slp_cont_1h"]
    cliff_d = sf_ctx["sf_cliff_density"]
    opp_lg, opp_sh = wall_sig["opp_wall_long"], wall_sig["opp_wall_short"]
    mc_z = macro_chop["sf_macro_chop_z"]

    fz_i3, fz_i4_rev, fz_i4_exh = ideal_sig["z_i3_hold"], ideal_sig["z_i4_rev"], ideal_sig["z_i4_exhaust"]
    fz_i4_haz, fz_i5_eff = ideal_sig["z_i4_haz"], ideal_sig["z_i5_eff"]
    b45, b78 = univ_res["bands"]["k45"], univ_res["bands"]["k78"]

    def veto_cliff50_oppwall(h1_idx: int, _h4: int, d_val: int) -> bool:
        pc, sc = pos_c1h[h1_idx], slp_c1h[h1_idx]
        if np.isfinite(pc) and np.isfinite(sc) and (float(d_val) * pc < -0.25) and (float(d_val) * sc < 0.0):
            return True
        cd = cliff_d[h1_idx]
        if np.isfinite(cd) and cd > 0.50:
            return True
        ow = float(opp_lg[h1_idx] if d_val == 1 else opp_sh[h1_idx])
        return bool(np.isfinite(ow) and ow >= 0.375)

    def veto_cliff50_oppwall_hocap(h1_idx: int, h4_ent: int, d_val: int) -> bool:
        if veto_cliff50_oppwall(h1_idx, h4_ent, d_val):
            return True
        rv = float(ops["ho_cap_risk_long"][h1_idx] if d_val == 1 else ops["ho_cap_risk_short"][h1_idx])
        return bool(rv >= 0.25)

    def _r3_weight_fixed(_h1: int, h4_ent: int, _d: int) -> float:
        w0 = float(np.clip(1.0 + 0.25 * float(fz_i3[h4_ent]) - 0.30 * float(fz_i4_rev[h4_ent]), 0.40, 1.40))
        mc = float(np.clip(1.0 + 0.30 * min(0.0, float(fz_i5_eff[h4_ent])), 0.40, 1.00))
        return float(np.clip(w0 * mc, 0.30, 1.40))

    def _r3_trail_fixed(h4p: int, _mfe: float) -> float:
        if h4p >= 0 and (float(fz_i4_rev[h4p]) > 0.75 or float(fz_i4_exh[h4p]) > 1.0):
            return 3.5
        return 6.0

    def _make_r3_v2_swinghaz():
        z3, z4r, z4e, z5 = b45["z_i3_hold"], b45["z_i4_haz_swing"], b45["z_i4_exh"], b45["z_i5_trnd"]

        def _w(h1_idx: int, _h4: int, _d: int) -> float:
            w0 = float(np.clip(1.0 + 0.25 * float(z3[h1_idx]) - 0.30 * float(z4r[h1_idx]), 0.40, 1.40))
            mc = float(np.clip(1.0 + 0.30 * min(0.0, float(z5[h1_idx])), 0.40, 1.00))
            return float(np.clip(w0 * mc, 0.30, 1.40))

        def _k(h4p: int, _mfe: float) -> float:
            if h4p < 0:
                return 6.0
            ts = int(ts_4h_close[h4p])
            if _lookup_causal(ts_1h_close, z4r, ts) > 0.75 or _lookup_causal(ts_1h_close, z4e, ts) > 1.0:
                return 3.5
            return 6.0

        return _w, _k

    def _scale_1d_fixed_mc(tr_base: list[dict[str, Any]]) -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            h4i = int(np.searchsorted(ts_4h_close, es, side="right")) - 1
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, float(fz_i4_haz[h4i]))) * (1.0 + 0.20 * float(fz_i5_eff[h4i])), 0.45, 1.25)) if h4i >= 0 else 1.0
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            return m_info * float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _scale_1d_v2_mc(tr_base: list[dict[str, Any]], haz_key: str) -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            uh = _lookup_causal(ts_1h_close, b78[haz_key], es)
            ut = _lookup_causal(ts_1h_close, b78["z_i5_trnd"], es)
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, uh)) * (1.0 + 0.20 * ut), 0.45, 1.25))
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            return m_info * float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _apply_cs19_overlay(
        tr_list: list[dict[str, Any]],
        alpha_cap: float = 0.0,
        beta_coil: float = 0.0,
        beta_whip: float = 0.0,
        whip_mode: str = "trnd_gate",
        gamma_trnd: float = 1.0,
    ) -> list[dict[str, Any]]:
        def _fn(es: int, d_val: int) -> float:
            mult = 1.0
            if alpha_cap != 0.0:
                cap_arr = ops["ho_cap_risk_long"] if d_val == 1 else ops["ho_cap_risk_short"]
                mult *= max(0.35, 1.0 - float(alpha_cap) * _lookup_causal(ts_1h_close, cap_arr, es))
            if beta_coil != 0.0:
                coil_arr = ops["coil_long"] if d_val == 1 else ops["coil_short"]
                mult *= (1.0 + float(beta_coil) * _lookup_causal(ts_1h_close, coil_arr, es))
            if beta_whip != 0.0:
                wz = _lookup_causal(ts_1h_close, b78["z_i4_whipsaw"], es)
                tz = _lookup_causal(ts_1h_close, b78["z_i5_trnd"], es)
                k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
                mv = float(mc_z[k1d]) if k1d >= 0 and np.isfinite(mc_z[k1d]) else 0.0
                eff_w = _compute_eff_whip(wz, tz, mv, whip_mode, gamma_trnd)
                mult *= max(0.65, 1.0 - float(beta_whip) * eff_w)
            return float(np.clip(mult, 0.35, 1.40))
        return exp196.scale_trades_by_entry_sec(tr_list, _fn)

    def _combine(
        c1_tr, s1_tr, r3_tr,
        ac_1d: float = 0.0, ac_r3: float = 0.0, bc: float = 0.0,
        beta_whip_1d: float = 0.0, whip_mode: str = "trnd_gate", gamma_trnd: float = 1.0,
    ) -> list[dict[str, Any]]:
        return exp181._combine_weighted_sleeves([
            ("C1", _apply_cs19_overlay(c1_tr, ac_1d, bc, beta_whip_1d, whip_mode, gamma_trnd), 0.40),
            ("S1", _apply_cs19_overlay(s1_tr, ac_1d, bc, beta_whip_1d, whip_mode, gamma_trnd), 0.35),
            ("R3", _apply_cs19_overlay(r3_tr, ac_r3, bc, 0.0, whip_mode, gamma_trnd), 0.25),
        ])

    # 1D Sleeves
    tr_c1_mc, tr_s1_mc = _scale_1d_fixed_mc(tr_c1), _scale_1d_fixed_mc(tr_s1)
    tr_c1_v2w, tr_s1_v2w = _scale_1d_v2_mc(tr_c1, "z_i4_haz_whip"), _scale_1d_v2_mc(tr_s1, "z_i4_haz_whip")
    tr_c1_v2s, tr_s1_v2s = _scale_1d_v2_mc(tr_c1, "z_i4_haz_swing"), _scale_1d_v2_mc(tr_s1, "z_i4_haz_swing")

    # 4H R3 Sleeves (fixed-32f + zero-32f SwingHaz)
    tr_r3_p2, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=_r3_weight_fixed, k_chand_fn=_r3_trail_fixed,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_r3_p2_hv, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall_hocap, weight_fn=_r3_weight_fixed, k_chand_fn=_r3_trail_fixed,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    w_sw, k_sw = _make_r3_v2_swinghaz()
    tr_r3_v2s, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_sw, k_chand_fn=k_sw,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_r3_v2s_hv, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall_hocap, weight_fn=w_sw, k_chand_fn=k_sw,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )

    res: dict[str, list[dict[str, Any]]] = {
        # Baselines from CS-14 / CS-18
        "CS14_P2_Base": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2),
        "CS18_A1_P2_HOCapSoft_Coil": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, ac_1d=0.70, ac_r3=0.70, bc=0.25),
        "CS18_A2_P2_HOCapHardVeto_Coil": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2_hv, ac_1d=0.0, ac_r3=0.0, bc=0.25),
        # H1: 1D-only whipsaw defense (ungated vs trend-gated vs excess vs macro-chop-gated)
        "CS19_T1a_Base_Whip1D_Only": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.15, whip_mode="ungated"),
        "CS19_T1b_A1_Whip1D_TrndGate": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, ac_1d=0.70, ac_r3=0.70, bc=0.25, beta_whip_1d=0.20, whip_mode="trnd_gate", gamma_trnd=1.00),
        "CS19_T1c_A1_Whip1D_Excess": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, ac_1d=0.70, ac_r3=0.70, bc=0.25, beta_whip_1d=0.20, whip_mode="excess"),
        "CS19_T1d_A1_Whip1D_MCGate": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, ac_1d=0.70, ac_r3=0.70, bc=0.25, beta_whip_1d=0.20, whip_mode="mc_gate"),
        "CS19_T1e_A2_Whip1D_TrndGate": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2_hv, ac_1d=0.0, ac_r3=0.0, bc=0.25, beta_whip_1d=0.20, whip_mode="trnd_gate", gamma_trnd=1.00),
        "CS19_T1f_Base_Whip1D_TrndGate": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.20, whip_mode="trnd_gate", gamma_trnd=1.00),
        # H2: Hybrid (1D C1_MC/S1_MC + Zero-32f 4H R3_V2S + HOCap*Coil + 1D TrndWhip)
        "CS19_H1_Hybrid_R3SwingHaz_A1": _combine(tr_c1_mc, tr_s1_mc, tr_r3_v2s, ac_1d=0.70, ac_r3=0.70, bc=0.25),
        "CS19_H2_Hybrid_R3SwingHaz_A1_TrndWhip": _combine(tr_c1_mc, tr_s1_mc, tr_r3_v2s, ac_1d=0.70, ac_r3=0.70, bc=0.25, beta_whip_1d=0.20, whip_mode="trnd_gate", gamma_trnd=1.00),
        "CS19_H3_Hybrid_R3SwingHaz_HardVeto_TrndWhip": _combine(tr_c1_mc, tr_s1_mc, tr_r3_v2s_hv, ac_1d=0.0, ac_r3=0.0, bc=0.25, beta_whip_1d=0.20, whip_mode="trnd_gate", gamma_trnd=1.00),
        # H3: 100% Zero-Fixed-32f Pure Scale-Relative Frontiers
        "CS19_P1_Pure_SwingRep_CapCoil": _combine(tr_c1_v2s, tr_s1_v2s, tr_r3_v2s, ac_1d=0.70, ac_r3=0.70, bc=0.25),
        "CS19_P2_Pure_SwingRep_CapCoil_TrndWhip": _combine(tr_c1_v2s, tr_s1_v2s, tr_r3_v2s, ac_1d=0.70, ac_r3=0.70, bc=0.25, beta_whip_1d=0.20, whip_mode="trnd_gate", gamma_trnd=1.00),
        "CS19_P3_Pure_RoleMatch_CapCoil": _combine(tr_c1_v2w, tr_s1_v2w, tr_r3_v2s, ac_1d=0.70, ac_r3=0.70, bc=0.25),
        "CS19_P4_Pure_RoleMatch_HardVeto_Coil": _combine(tr_c1_v2w, tr_s1_v2w, tr_r3_v2s_hv, ac_1d=0.0, ac_r3=0.0, bc=0.25),
    }

    plateau_h1_4x4: list[dict[str, Any]] = []
    plateau_h3_4x4: list[dict[str, Any]] = []
    regime_diag: dict[str, Any] = {}
    if include_plateaus_and_diag:
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2 = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))
        b4_s, b4_e = WF_DEV_BLOCKS[3][1], WF_DEV_BLOCKS[3][2]

        regime_diag = _compute_regime_diag(df_1h, ts_1h_close, ts_1d_close, b78, mc_z)

        base_p2 = _grid_stats(res["CS14_P2_Base"], ts_1m_sec, c_1m, df_1d.index, i_b2, b4_s, b4_e)
        base_a1 = _grid_stats(res["CS18_A1_P2_HOCapSoft_Coil"], ts_1m_sec, c_1m, df_1d.index, i_b2, b4_s, b4_e)
        # H1 Plateau: beta_whip_1d x gamma_trnd on CS18_A1 (1D-only)
        for bw in (0.10, 0.15, 0.20, 0.25):
            for gm in (0.50, 0.75, 1.00, 1.25):
                tr_g = _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, ac_1d=0.70, ac_r3=0.70, bc=0.25, beta_whip_1d=bw, whip_mode="trnd_gate", gamma_trnd=gm)
                gs = _grid_stats(tr_g, ts_1m_sec, c_1m, df_1d.index, i_b2, b4_s, b4_e)
                beats_p2 = bool(gs["calmar"] > base_p2["calmar"] and gs["calmar_b26"] > base_p2["calmar_b26"])
                beats_a1 = bool(gs["calmar"] > base_a1["calmar"] and gs["calmar_b26"] > base_a1["calmar_b26"])
                recovers_b1_b4 = bool(gs["mtm_b1"] >= 90.0 and gs["mtm_b4"] > base_a1["mtm_b4"])
                plateau_h1_4x4.append({
                    "beta_whip_1d": bw,
                    "gamma_trnd": gm,
                    **gs,
                    "beats_p2_both": beats_p2,
                    "beats_a1_both": beats_a1,
                    "recovers_b1_90_and_improves_b4": recovers_b1_b4,
                })

        # H3 Plateau: alpha_cap x beta_coil on Pure Role-Matched Zero-32f (C1_V2W/S1_V2W + R3_V2S)
        cs18_b5_full_cal, cs18_b5_b26_cal = 4.17, 3.23
        for ac in (0.30, 0.50, 0.70, 0.90):
            for bc in (0.10, 0.20, 0.30, 0.40):
                tr_g = _combine(tr_c1_v2w, tr_s1_v2w, tr_r3_v2s, ac_1d=ac, ac_r3=ac, bc=bc)
                gs = _grid_stats(tr_g, ts_1m_sec, c_1m, df_1d.index, i_b2, b4_s, b4_e)
                bf = bool(gs["calmar"] > cs18_b5_full_cal)
                bb = bool(gs["calmar_b26"] > cs18_b5_b26_cal)
                plateau_h3_4x4.append({
                    "alpha_cap": ac,
                    "beta_coil": bc,
                    **gs,
                    "beats_cs18_b5_full": bf,
                    "beats_cs18_b5_b26": bb,
                    "beats_cs18_b5_both": bool(bf and bb),
                })

    return {
        "res": res,
        "base_ctx": base_ctx,
        "univ_res": univ_res,
        "plateau_h1_4x4": plateau_h1_4x4,
        "plateau_h3_4x4": plateau_h3_4x4,
        "regime_diag": regime_diag,
        "df_1d": df_1d,
    }


def run_cs19_invariants(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    base_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact 0.0 causality shock & <1e-10 dual log-symmetry across all CS-19 operators."""
    t0 = time.time()
    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - epoch).total_seconds())
    t_cut_1h = int(np.searchsorted(df_1h.index, t_cut_ts, side="left"))

    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    pert_bundle = run_cs19_suite(df_1h_p, df_1m_p, include_plateaus_and_diag=False)

    sig_caus_max = 0.0
    for b_nm in ("k45", "k78"):
        for fk in base_bundle["univ_res"]["bands"][b_nm]:
            va = base_bundle["univ_res"]["bands"][b_nm][fk][:t_cut_1h]
            vb = pert_bundle["univ_res"]["bands"][b_nm][fk][:t_cut_1h]
            d = float(np.max(np.abs(va - vb)))
            sig_caus_max = max(sig_caus_max, d)
            assert d == 0.0, f"Causality leak in band {b_nm}.{fk}: {d}"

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
    inv_bundle = run_cs19_suite(df_1h_inv, df_1m_inv, include_plateaus_and_diag=False)

    check_names = (
        "CS14_P2_Base",
        "CS19_T1b_A1_Whip1D_TrndGate",
        "CS19_T1d_A1_Whip1D_MCGate",
        "CS19_H2_Hybrid_R3SwingHaz_A1_TrndWhip",
        "CS19_P2_Pure_SwingRep_CapCoil_TrndWhip",
        "CS19_P3_Pure_RoleMatch_CapCoil",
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

    print(f"  [PASS] CS-19 Causality (< 2024-06-01): sig={sig_caus_max:.1e}, strat={strat_caus_max:.1e}")
    print(f"  [PASS] CS-19 Dual Symmetry: exact_flip 6/6 in {time.time() - t0:.1f}s")
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "signal_causality_max_diff": sig_caus_max,
        "strategy_causality_max_diff": strat_caus_max,
        "strategy_dual_symmetry": strat_sym,
        "all_invariants_passed": bool(sig_caus_max == 0.0 and strat_caus_max == 0.0),
    }


def _plot_cs19_figures(
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    regime_diag: dict[str, Any],
    plateau_h1: list[dict[str, Any]],
    plateau_h3: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({"figure.dpi": 140, "font.size": 9})

    # Fig 1: Regime gating B1..B6 firing rates & H1 4x4 plateau
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15]})
    bids = [b[0] for b in WF_DEV_BLOCKS]
    x = np.arange(len(bids))
    r_pos = [regime_diag[b]["raw_whip_pos_pct"] for b in bids]
    t_pos = [regime_diag[b]["trnd_gate_pos_pct"] for b in bids]
    e_pos = [regime_diag[b]["excess_pos_pct"] for b in bids]
    m_pos = [regime_diag[b]["mc_gate_pos_pct"] for b in bids]
    ax1.bar(x - 0.30, r_pos, width=0.20, label="Raw Whipsaw (>0)", color="#d62728")
    ax1.bar(x - 0.10, t_pos, width=0.20, label="TrndGate (>0)", color="#1f77b4")
    ax1.bar(x + 0.10, e_pos, width=0.20, label="Excess (>0)", color="#2ca02c")
    ax1.bar(x + 0.30, m_pos, width=0.20, label="MCGate (>0)", color="#9467bd")
    ax1.set_xticks(x)
    ax1.set_xticklabels([b.split("_")[0] for b in bids])
    ax1.set_ylabel("1H Bar Active Rate (%)")
    ax1.set_title("A. B1..B6 Active Rate: Raw Whipsaw vs Gated", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")
    ax1.grid(axis="y", alpha=0.25)

    bws = sorted({r["beta_whip_1d"] for r in plateau_h1})
    gms = sorted({r["gamma_trnd"] for r in plateau_h1})
    mat_h1 = np.zeros((len(bws), len(gms)))
    txt_h1 = [["" for _ in gms] for _ in bws]
    for r in plateau_h1:
        i = bws.index(r["beta_whip_1d"])
        j = gms.index(r["gamma_trnd"])
        mat_h1[i, j] = r["calmar_b26"]
        txt_h1[i][j] = f"Cal {r['calmar']:.2f}\nB26 {r['calmar_b26']:.2f}\nB1 {r['mtm_b1']:+.0f}%\nB4 {r['mtm_b4']:+.1f}%"
    im1 = ax2.imshow(mat_h1, cmap="YlGn", aspect="auto")
    ax2.set_xticks(np.arange(len(gms)))
    ax2.set_xticklabels([f"γ={g:.2f}" for g in gms])
    ax2.set_yticks(np.arange(len(bws)))
    ax2.set_yticklabels([f"β={b:.2f}" for b in bws])
    ax2.set_title("B. H1 4x4 Plateau (1D TrndWhip on CS18_A1)", fontweight="bold")
    for i in range(len(bws)):
        for j in range(len(gms)):
            ax2.text(j, i, txt_h1[i][j], ha="center", va="center", fontsize=7.2, color="#111111")
    fig1.colorbar(im1, ax=ax2, fraction=0.046, pad=0.04, label="B26 Calmar")
    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs19_regime_gating_and_h1_plateau.png", bbox_inches="tight")
    plt.close(fig1)

    # Fig 2: 1m MTM Equity Curves + B1..B6 Comparison
    fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(13.8, 8.8), gridspec_kw={"height_ratios": [1.35, 1.0]})
    dt_idx = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = slice(None, None, 240)
    dt_ds = dt_idx[sl]
    eq_cfg = [
        ("CS14_P2_Base", "CS14_P2 Base", "#7f7f7f", "--", 1.8),
        ("CS18_A1_P2_HOCapSoft_Coil", "CS18_A1 (Cap+Coil)", "#1f77b4", "-", 2.2),
        ("CS19_T1b_A1_Whip1D_TrndGate", "T1b A1+Whip1D_TrndGate", "#2ca02c", "-", 2.0),
        ("CS19_H2_Hybrid_R3SwingHaz_A1_TrndWhip", "H2 Hybrid SwingHaz+TrndWhip", "#ff7f0e", "-.", 2.0),
        ("CS19_P3_Pure_RoleMatch_CapCoil", "P3 Pure Zero32f RoleMatch", "#9467bd", "-", 2.1),
        ("CS19_P2_Pure_SwingRep_CapCoil_TrndWhip", "P2 Pure Zero32f SwingRep+TrndWhip", "#8c564b", ":", 2.0),
    ]
    for k, lb, col, ls, lw in eq_cfg:
        rm = raw_metrics[k]
        ax2a.plot(dt_ds, all_eq_1m[k][sl], color=col, ls=ls, lw=lw, label=f"{lb} (Cal {rm['mtm_calmar']:.2f}, B26 {rm['b26_oos']['calmar']:.2f}, DD {rm['mtm_mdd']:.1f}%)")
    ax2a.axvline(pd.Timestamp("2022-01-01 00:00:00+00:00"), color="black", ls=":", lw=1.0)
    ax2a.set_ylabel("Cumulative 1m MTM Net (%)")
    ax2a.set_title("A. CS-19 Equity Curves: K-155 Trend-Gated Resolution, Hybrid & Zero-32f Frontiers", fontweight="bold")
    ax2a.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    ax2a.grid(alpha=0.25)

    bar_keys = [
        ("Base", "CS14_P2_Base", "#7f7f7f"),
        ("A1", "CS18_A1_P2_HOCapSoft_Coil", "#1f77b4"),
        ("T1b", "CS19_T1b_A1_Whip1D_TrndGate", "#2ca02c"),
        ("T1d", "CS19_T1d_A1_Whip1D_MCGate", "#17becf"),
        ("H2", "CS19_H2_Hybrid_R3SwingHaz_A1_TrndWhip", "#ff7f0e"),
        ("P3", "CS19_P3_Pure_RoleMatch_CapCoil", "#9467bd"),
    ]
    w_b = 0.13
    for idx_k, (lbl, sk, col) in enumerate(bar_keys):
        vals = [raw_metrics[sk]["blocks"][b]["mtm_tot_40"] for b in bids]
        off = (idx_k - (len(bar_keys) - 1) / 2.0) * w_b
        ax2b.bar(x + off, vals, width=w_b, label=lbl, color=col)
    ax2b.axhline(0.0, color="black", lw=0.8)
    ax2b.set_xticks(x)
    ax2b.set_xticklabels([b.split("_")[0] for b in bids])
    ax2b.set_ylabel("Block 40bps MTM (%)")
    ax2b.set_title("B. Per-Block B1..B6 Performance Across Key CS-19 Candidates", fontweight="bold")
    ax2b.legend(loc="upper right", ncol=6, fontsize=8.0, frameon=True, facecolor="white")
    ax2b.grid(axis="y", alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs19_hybrid_and_pure_role_match_equity.png", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: Frontier scatter + H3 Pure Role-Matched 4x4 plateau heatmap
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.1, 1.0]})
    for sk, rm in raw_metrics.items():
        if sk.startswith("CS19_P"):
            col, mk = "#9467bd", "D"
        elif sk.startswith("CS19_H"):
            col, mk = "#ff7f0e", "^"
        elif sk.startswith("CS19_T"):
            col, mk = "#2ca02c", "o"
        else:
            col, mk = "#1f77b4", "s"
        ax3a.scatter(rm["mtm_calmar"], rm["b26_oos"]["calmar"], color=col, marker=mk, s=55, alpha=0.9)
        short_lbl = sk.replace("CS19_", "").replace("CS18_", "").replace("CS14_", "")[:16]
        ax3a.annotate(short_lbl, (rm["mtm_calmar"], rm["b26_oos"]["calmar"]), fontsize=6.6, xytext=(4, 3), textcoords="offset points")
    ax3a.axvline(raw_metrics["CS14_P2_Base"]["mtm_calmar"], color="gray", ls="--", lw=0.9)
    ax3a.axhline(raw_metrics["CS14_P2_Base"]["b26_oos"]["calmar"], color="gray", ls="--", lw=0.9)
    ax3a.set_xlabel("Full 75M Calmar")
    ax3a.set_ylabel("B2..B6 OOS Calmar")
    ax3a.set_title("A. Full vs OOS Calmar Frontier (All 16 CS-19 Variants)", fontweight="bold")
    ax3a.grid(alpha=0.25)

    acs = sorted({r["alpha_cap"] for r in plateau_h3})
    bcs = sorted({r["beta_coil"] for r in plateau_h3})
    mat_h3 = np.zeros((len(acs), len(bcs)))
    txt_h3 = [["" for _ in bcs] for _ in acs]
    for r in plateau_h3:
        i = acs.index(r["alpha_cap"])
        j = bcs.index(r["beta_coil"])
        mat_h3[i, j] = r["calmar_b26"]
        txt_h3[i][j] = f"Cal {r['calmar']:.2f}\nB26 {r['calmar_b26']:.2f}\nDD {r['mdd']:.1f}%"
    im3 = ax3b.imshow(mat_h3, cmap="PuBu", aspect="auto")
    ax3b.set_xticks(np.arange(len(bcs)))
    ax3b.set_xticklabels([f"β_coil={b:.2f}" for b in bcs])
    ax3b.set_yticks(np.arange(len(acs)))
    ax3b.set_yticklabels([f"α_cap={a:.2f}" for a in acs])
    ax3b.set_title("B. H3 4x4 Plateau (Pure Zero-32f RoleMatch vs CS18_B5)", fontweight="bold")
    for i in range(len(acs)):
        for j in range(len(bcs)):
            ax3b.text(j, i, txt_h3[i][j], ha="center", va="center", fontsize=7.5, color="#111111")
    fig3.colorbar(im3, ax=ax3b, fraction=0.046, pad=0.04, label="B26 Calmar")
    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs19_frontier_and_h3_plateau.png", bbox_inches="tight")
    plt.close(fig3)


def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()
    exp171.assert_holdout_sealed(df_1h.index)
    exp171.assert_holdout_sealed(df_1m.index)
    assert str(df_1h.index.max()) < HOLDOUT_START

    print(f"[CS-19] Loaded sealed Dev universe 1H={len(df_1h):,} 1M={len(df_1m):,} (< {HOLDOUT_START})")
    bundle = run_cs19_suite(df_1h, df_1m, include_plateaus_and_diag=True)
    invariants = run_cs19_invariants(df_1h, df_1m, bundle)

    res = bundle["res"]
    base_ctx = bundle["base_ctx"]
    plateau_h1 = bundle["plateau_h1_4x4"]
    plateau_h3 = bundle["plateau_h3_4x4"]
    regime_diag = bundle["regime_diag"]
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

    _plot_cs19_figures(ts_1m_sec, all_eq_1m, raw_metrics, regime_diag, plateau_h1, plateau_h3)

    port_keys = [k for k in raw_metrics if k.startswith("CS19_")]
    best_cs19 = max(port_keys, key=lambda k: (raw_metrics[k]["b26_oos"]["calmar"], raw_metrics[k]["mtm_calmar"]))
    best_rm = raw_metrics[best_cs19]
    h1_beats_p2 = sum(1 for r in plateau_h1 if r["beats_p2_both"])
    h1_beats_a1 = sum(1 for r in plateau_h1 if r["beats_a1_both"])
    h1_recovers = sum(1 for r in plateau_h1 if r["recovers_b1_90_and_improves_b4"])
    h3_beats_full = sum(1 for r in plateau_h3 if r["beats_cs18_b5_full"])
    h3_beats_b26 = sum(1 for r in plateau_h3 if r["beats_cs18_b5_b26"])
    h3_beats_both = sum(1 for r in plateau_h3 if r["beats_cs18_b5_both"])

    print(f"\n=== CS-19 (#218) SCORECARD (Full 75M B1..B6 + OOS B2..B6 | BTC B&H: {btc_full_bh:+.2f}%) ===")
    for nm, m in raw_metrics.items():
        s40, s60, b26 = m["full_40bps"], m["full_60bps"], m["b26_oos"]
        sl, ss = m["long_40bps"]["tot"], m["short_40bps"]["tot"]
        b1t, b4t = m["blocks"]["B1_HighVol_Bull"]["mtm_tot_40"], m["blocks"]["B4_PostHalving_ChopBull"]["mtm_tot_40"]
        print(
            f"  {nm:43s}: N={s40['n']:3d} WR={s40['wr']:4.1f}% PF={s40['pf']:4.2f} "
            f"Tot40={s40['tot']:+7.2f}% Tot60={s60['tot']:+7.2f}% 1mDD={m['mtm_mdd']:+7.2f}% Cal={m['mtm_calmar']:4.2f} "
            f"[L={sl:+6.1f} S={ss:+6.1f}] B1={b1t:+6.2f}% B4={b4t:+6.2f}% | "
            f"B26={b26['tot40']:+6.2f}% B26DD={b26['mdd']:+6.2f}% B26Cal={b26['calmar']:5.2f} ({m['pos_blocks_purged']}/6) p={m['bootstrap_p']:.4f}"
        )

    print(f"\n  H1 4x4 Plateau: beats_p2_both={h1_beats_p2}/16, beats_a1_both={h1_beats_a1}/16, recovers_b1_90_b4={h1_recovers}/16")
    print(f"  H3 4x4 Plateau (vs CS18_B5 4.17/3.23): beats_both={h3_beats_both}/16 (full={h3_beats_full}/16, b26={h3_beats_b26}/16)")

    payload = {
        "issue": 218,
        "experiment_id": "CS-19",
        "concept_doc": "01_CONCEPTS/scale-relative-universal-model.md (CONC-SCL-001)",
        "spec": "SPEC-EVAL-001 v1.0.0",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "best_cs19_portfolio": best_cs19,
        "best_cs19_calmar": best_rm["mtm_calmar"],
        "best_cs19_b26_calmar": best_rm["b26_oos"]["calmar"],
        "cs14_p2_calmar": raw_metrics["CS14_P2_Base"]["mtm_calmar"],
        "cs14_p2_b26_calmar": raw_metrics["CS14_P2_Base"]["b26_oos"]["calmar"],
        "cs18_a1_calmar": raw_metrics["CS18_A1_P2_HOCapSoft_Coil"]["mtm_calmar"],
        "cs18_a1_b26_calmar": raw_metrics["CS18_A1_P2_HOCapSoft_Coil"]["b26_oos"]["calmar"],
        "total_trades": int(best_rm["full_40bps"]["n"]),
        "friction_cost_applied": float(FEE_40),
        "gross_mean_return": round(float(best_rm["full_40bps"]["gross_tot"] / max(best_rm["full_40bps"]["n"], 1) / 100.0), 6),
        "net_mean_return": round(float(best_rm["full_40bps"]["tot"] / max(best_rm["full_40bps"]["n"], 1) / 100.0), 6),
        "win_rate": round(float(best_rm["full_40bps"]["wr"]) / 100.0, 4),
        "profit_factor": float(best_rm["full_40bps"]["pf"]),
        "max_drawdown": round(abs(float(best_rm["mtm_mdd"])) / 100.0, 4),
        "max_1m_mtm_align_err": max(m["align_err"] for m in raw_metrics.values()),
        "h1_plateau_beats_p2_both_count": h1_beats_p2,
        "h1_plateau_beats_a1_both_count": h1_beats_a1,
        "h1_plateau_recovers_b1_b4_count": h1_recovers,
        "h3_plateau_beats_cs18_b5_full_count": h3_beats_full,
        "h3_plateau_beats_cs18_b5_b26_count": h3_beats_b26,
        "h3_plateau_beats_cs18_b5_both_count": h3_beats_both,
        "invariants": invariants,
        "regime_diag": regime_diag,
        "block_bounds": block_bounds,
        "plateau_h1_4x4": plateau_h1,
        "plateau_h3_4x4": plateau_h3,
        "strategies": raw_metrics,
        "runtime_sec": round(time.time() - t_all, 1),
    }
    clean_payload = _clean_json(payload)
    (EXP_DIR / "metrics.json").write_text(json.dumps(clean_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] CS-19 complete in {time.time() - t_all:.1f}s -> {EXP_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
