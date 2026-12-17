#!/usr/bin/env python3
"""CS-21 (#222): 4H-Surgical IxCap + S2_MacroBox Synergy, 1D S1 Vol/Exit Controls & Remaining Operators.

Executes three pre-registered hypotheses on the strictly sealed BTCUSD Dev Universe (< 2026-04-01):
  - H1: Apply F5 IxCap (veto >= 0.25 & soft 0.50 + optional MOR-212-H2) EXCLUSIVELY to 4H R3
        (leaving 1D C1/S1 untouched) on top of CS18_A1, CS20_B1 (S2BoxGate), CS19_T1d (MCGate),
        and zero-32f CS20_B2, plus a 4x4 plateau (eta_ix_r3 x beta_whip_s2).
  - H2: Test 1D S1_MC inverse-vol sizing (w_har_1d vs scale-relative Y_I2_log_rv) and
        exit-side dynamic Chandelier tightening on 4H R3 using Y_I2_log_rv & Y_I5_eff_ratio.
  - H3: Standalone trade PF separation + targeted ablation for remaining untested src/scale_relative.py
        operators: d*sub_self_slope_shear_signed, d*self_stoch, triad_curv_diff, z_s3_exh, self_leg_log_age.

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


exp171 = _load_mod("exp171_cs21", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp173 = _load_mod("exp173_cs21", "03_KNOWLEDGE/experiments/173-cs03-pyramid-convolution-and-core-evolution/run.py")
exp181 = _load_mod("exp181_cs21", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs21", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs21", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs21", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs21", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp200 = _load_mod("exp200_cs21", "03_KNOWLEDGE/experiments/200-cs14-parent-tide-structural-exit/run.py")
exp214 = _load_mod("exp214_cs21", "03_KNOWLEDGE/experiments/214-cs17-sleeve-matched-scale-and-mor212-structure/run.py")
exp216 = _load_mod("exp216_cs21", "03_KNOWLEDGE/experiments/216-cs18-hocap-coil-frontier-and-universal-i4v2/run.py")
exp220 = _load_mod("exp220_cs21", "03_KNOWLEDGE/experiments/220-cs20-mor212h2-ix-s2box-i2rv/run.py")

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
_mean_cols_nan = exp216._mean_cols_nan
_clean_json = exp216._clean_json
_stencil_col = exp220._stencil_col


def _causal_expanding_z(arr: np.ndarray, min_periods: int = 240, clip_abs: float = 3.0) -> np.ndarray:
    """Strictly causal expanding Z-score (even-safe for strictly even inputs)."""
    s = pd.Series(np.asarray(arr, dtype=float))
    mu = s.expanding(min_periods=min_periods).mean().to_numpy(dtype=float)
    sd = s.expanding(min_periods=min_periods).std(ddof=0).to_numpy(dtype=float)
    out = np.zeros_like(arr, dtype=float)
    ok = np.isfinite(arr) & np.isfinite(mu) & np.isfinite(sd) & (sd > 1e-12)
    out[ok] = np.clip((arr[ok] - mu[ok]) / sd[ok], -clip_abs, clip_abs)
    return out


def compute_cs21_remaining_ops(univ_res: dict[str, Any]) -> dict[str, np.ndarray]:
    """Extract remaining untested F1/F3/F4/S3 operators from src/scale_relative stencils/bands."""
    stencils = univ_res["stencils"]
    bands = univ_res["bands"]

    def _band_avg(ks: tuple[int, ...], col: str, is_odd: bool) -> np.ndarray:
        return _mean_cols_nan([_stencil_col(stencils[k], col, is_odd=is_odd) for k in ks])

    curv_k45 = _band_avg((4, 5), "triad_curv_diff", is_odd=False)
    curv_k78 = _band_avg((7, 8), "triad_curv_diff", is_odd=False)
    age_k45 = _band_avg((4, 5), "self_leg_log_age", is_odd=False)
    age_k78 = _band_avg((7, 8), "self_leg_log_age", is_odd=False)

    return {
        "slope_shear_signed_k45": _band_avg((4, 5), "sub_self_slope_shear_signed", is_odd=True),
        "slope_shear_signed_k78": _band_avg((7, 8), "sub_self_slope_shear_signed", is_odd=True),
        "self_stoch_k45": _band_avg((4, 5), "self_stoch", is_odd=True),
        "self_stoch_k78": _band_avg((7, 8), "self_stoch", is_odd=True),
        "z_triad_curv_k45": _causal_expanding_z(curv_k45),
        "z_triad_curv_k78": _causal_expanding_z(curv_k78),
        "z_s3_exh_k45": np.asarray(bands["k45"]["z_s3_exh"], dtype=float),
        "z_s3_exh_k78": np.asarray(bands["k78"]["z_s3_exh"], dtype=float),
        "z_leg_age_k45": _causal_expanding_z(age_k45),
        "z_leg_age_k78": _causal_expanding_z(age_k78),
    }


def _evaluate_remaining_sep(
    tr_list: list[dict[str, Any]],
    ts_1h_close: np.ndarray,
    rem_ops: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Audit standalone PF separation (Full & OOS B26) on untested F1/F3/F4/S3 operators."""
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())

    specs: list[tuple[str, str, str, float, str, str]] = [
        ("slope_shear_k45", "slope_shear_signed_k45", "signed", 0.0, "aligned_ge_0", "counter_lt_0"),
        ("slope_shear_k78", "slope_shear_signed_k78", "signed", 0.0, "aligned_ge_0", "counter_lt_0"),
        ("stoch_dir_k45", "self_stoch_k45", "signed", 0.15, "stretched_ge_015", "calm_lt_015"),
        ("stoch_dir_k78", "self_stoch_k78", "signed", 0.15, "stretched_ge_015", "calm_lt_015"),
        ("z_triad_curv_k45", "z_triad_curv_k45", "even", 0.50, "high_ge_050", "low_lt_050"),
        ("z_triad_curv_k78", "z_triad_curv_k78", "even", 0.50, "high_ge_050", "low_lt_050"),
        ("z_s3_exh_k45", "z_s3_exh_k45", "even", 0.50, "high_ge_050", "low_lt_050"),
        ("z_s3_exh_k78", "z_s3_exh_k78", "even", 0.50, "high_ge_050", "low_lt_050"),
        ("z_leg_age_k45", "z_leg_age_k45", "even", 0.50, "mature_ge_050", "young_lt_050"),
        ("z_leg_age_k78", "z_leg_age_k78", "even", 0.50, "mature_ge_050", "young_lt_050"),
    ]

    def _agg(lst: list[dict[str, Any]]) -> dict[str, Any]:
        if not lst:
            return {"n": 0, "wr": 0.0, "pf": 0.0, "tot40": 0.0}
        s = _summarize_subset(lst, use_60bps=False)
        return {"n": s["n"], "wr": s["wr"], "pf": s["pf"], "tot40": s["tot"]}

    out: dict[str, Any] = {}
    for split_name, sub in (("full", tr_list), ("b26", [t for t in tr_list if int(t["entry_sec"]) >= b2_sec])):
        split_res: dict[str, Any] = {}
        for label, key, kind, thr, hi_lbl, lo_lbl in specs:
            arr = rem_ops[key]
            hi, lo = [], []
            for t in sub:
                d_val = 1.0 if t["side"] == "long" else -1.0
                v = _lookup_causal(ts_1h_close, arr, int(t["entry_sec"]))
                val = (d_val * v) if kind == "signed" else v
                (hi if val >= thr else lo).append(t)
            a_hi, a_lo = _agg(hi), _agg(lo)
            split_res[label] = {
                hi_lbl: a_hi,
                lo_lbl: a_lo,
                "pf_gap": round(a_lo["pf"] - a_hi["pf"], 3),
            }
        out[split_name] = split_res
    return out


def run_cs21_suite(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_diag_and_plateau: bool = False,
) -> dict[str, Any]:
    """Run all 18 CS-21 strategies cleanly with ZERO SA_1DShield and ZERO 4h_sa_flip."""
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wall_sig = exp194.compute_scalefree_opposing_wall(sf_ctx["lc_1h"], sf_ctx["atr_1h"])
    univ_res = exp220.build_universal_cs20_1h(df_1h)
    ops = exp214.compute_mor212_structural_operators(univ_res["ladder"])
    ca_ops = exp220.compute_candidate_a_1h_ops(univ_res["stencils"])
    rem_ops = compute_cs21_remaining_ops(univ_res)

    slp_cont_1d = base_ctx["pyr_1d"]["channels"]["slope_mid"]["continuum"]
    pos_cont_1d = base_ctx["pyr_1d"]["channels"]["pos"]["continuum"]
    macro_chop = exp196.compute_scalefree_macro_chop_1d(df_1d, slp_cont_1d)
    w_har_1d = np.asarray(base_ctx["w_har_1d"], dtype=float)

    ts_1m_sec = base_ctx["ts_1m_sec"]
    ts_1m_close = ts_1m_sec + 60
    c_1m = df_1m["close"].to_numpy(dtype=float)
    lc_1m = np.log(c_1m)
    o_1m, lh_1m, ll_1m = base_ctx["o_1m"], base_ctx["lh_1m"], base_ctx["ll_1m"]
    ts_1h_close, ts_4h_close = base_ctx["ts_1h_close"], base_ctx["ts_4h_close"]
    ts_1d_close = sf_ctx["ts_1d_open"] + 86400
    atr20_1h = np.asarray(univ_res["ladder"]["atr20"], dtype=float)

    # 1D sleepers
    tr_s1 = _sim_tsmom_with_overlay(df_1d, base_ctx["pyr_1d"], ts_1m_sec, o_1m, lh_1m, ll_1m, overlay="shield_ch45", vol_cap125=False)
    tr_e3_har = exp181._sim_tsmom_har_rv(df_1d, base_ctx, w_har_1d, use_shield=False)
    tr_a3_har = exp181._sim_donch_har_rv(df_1d, base_ctx, w_har_1d)
    tr_c1 = _build_blend_trades(tr_e3_har, tr_a3_har)

    pos_c1h, slp_c1h = sf_ctx["pos_cont_1h"], sf_ctx["slp_cont_1h"]
    cliff_d = sf_ctx["sf_cliff_density"]
    opp_lg, opp_sh = wall_sig["opp_wall_long"], wall_sig["opp_wall_short"]
    mc_z = macro_chop["sf_macro_chop_z"]
    ix_lg, ix_sh = ca_ops["ix_cap_risk_long"], ca_ops["ix_cap_risk_short"]

    fz_i3, fz_i4_rev, fz_i4_exh = ideal_sig["z_i3_hold"], ideal_sig["z_i4_rev"], ideal_sig["z_i4_exhaust"]
    fz_i4_haz, fz_i5_eff = ideal_sig["z_i4_haz"], ideal_sig["z_i5_eff"]
    b45, b78 = univ_res["bands"]["k45"], univ_res["bands"]["k78"]

    def _make_r3_veto(use_ix_veto: bool = False):
        def _veto(h1_idx: int, _h4: int, d_val: int) -> bool:
            pc, sc = pos_c1h[h1_idx], slp_c1h[h1_idx]
            if np.isfinite(pc) and np.isfinite(sc) and (float(d_val) * pc < -0.25) and (float(d_val) * sc < 0.0):
                return True
            cd = cliff_d[h1_idx]
            if np.isfinite(cd) and cd > 0.50:
                return True
            ow = float(opp_lg[h1_idx] if d_val == 1 else opp_sh[h1_idx])
            if np.isfinite(ow) and ow >= 0.375:
                return True
            if use_ix_veto:
                ix_v = float(ix_lg[h1_idx] if d_val == 1 else ix_sh[h1_idx])
                if np.isfinite(ix_v) and ix_v >= 0.25:
                    return True
            return False
        return _veto

    def _r3_weight_fixed(_h1: int, h4_ent: int, _d: int) -> float:
        w0 = float(np.clip(1.0 + 0.25 * float(fz_i3[h4_ent]) - 0.30 * float(fz_i4_rev[h4_ent]), 0.40, 1.40))
        mc = float(np.clip(1.0 + 0.30 * min(0.0, float(fz_i5_eff[h4_ent])), 0.40, 1.00))
        return float(np.clip(w0 * mc, 0.30, 1.40))

    def _r3_trail_fixed(h4p: int, _mfe: float) -> float:
        if h4p >= 0 and (float(fz_i4_rev[h4p]) > 0.75 or float(fz_i4_exh[h4p]) > 1.0):
            return 3.5
        return 6.0

    def _r3_trail_dyn_i2rv_i5(h4p: int, _mfe: float) -> float:
        if h4p >= 0 and (float(fz_i4_rev[h4p]) > 0.75 or float(fz_i4_exh[h4p]) > 1.0):
            return 3.5
        if h4p >= 0:
            ts = int(ts_4h_close[h4p])
            i2v = _lookup_causal(ts_1h_close, b45["z_i2_rv"], ts)
            i5v = _lookup_causal(ts_1h_close, b45["z_i5_eff"], ts)
            if i2v > 1.0 or i5v < -0.75:
                return 4.0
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

    def _scale_1d_fixed_mc(tr_base: list[dict[str, Any]], extra_vol: str = "none") -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            h4i = int(np.searchsorted(ts_4h_close, es, side="right")) - 1
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, float(fz_i4_haz[h4i]))) * (1.0 + 0.20 * float(fz_i5_eff[h4i])), 0.45, 1.25)) if h4i >= 0 else 1.0
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            m_tot = m_info * float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
            if extra_vol == "har_rv":
                hv = float(w_har_1d[k1d]) if k1d >= 0 and np.isfinite(w_har_1d[k1d]) else 1.0
                m_tot *= hv
            elif extra_vol == "i2_log_rv":
                z2 = _lookup_causal(ts_1h_close, b78["z_i2_rv"], es)
                m_tot *= float(np.clip(math.exp(-0.5 * z2), 0.50, 1.25))
            return float(m_tot)
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _scale_1d_v2_whip(tr_base: list[dict[str, Any]]) -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            uh = _lookup_causal(ts_1h_close, b78["z_i4_haz_whip"], es)
            ut = _lookup_causal(ts_1h_close, b78["z_i5_trnd"], es)
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, uh)) * (1.0 + 0.20 * ut), 0.45, 1.25))
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            return m_info * float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _apply_cs21_sleeve(
        tr_list: list[dict[str, Any]],
        is_r3: bool = False,
        alpha_cap: float = 0.70,
        beta_coil: float = 0.25,
        beta_whip_1d: float = 0.0,
        whip_gate: str = "s2_gate",
        eta_ix_r3: float = 0.0,
        eta_h2_r3: float = 0.0,
        eta_shear_r3: float = 0.0,
        eta_stoch: float = 0.0,
        eta_s3_exh: float = 0.0,
        eta_triad_curv: float = 0.0,
    ) -> list[dict[str, Any]]:
        def _fn(es: int, d_val: int) -> float:
            mult = 1.0
            if alpha_cap != 0.0:
                cap_arr = ops["ho_cap_risk_long"] if d_val == 1 else ops["ho_cap_risk_short"]
                mult *= max(0.35, 1.0 - float(alpha_cap) * _lookup_causal(ts_1h_close, cap_arr, es))
            if beta_coil != 0.0:
                coil_arr = ops["coil_long"] if d_val == 1 else ops["coil_short"]
                mult *= (1.0 + float(beta_coil) * _lookup_causal(ts_1h_close, coil_arr, es))
            if (not is_r3) and beta_whip_1d != 0.0:
                wz = _lookup_causal(ts_1h_close, b78["z_i4_whipsaw"], es)
                raw_w = max(0.0, wz)
                if whip_gate == "mc_gate":
                    k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
                    mv = float(mc_z[k1d]) if k1d >= 0 and np.isfinite(mc_z[k1d]) else 0.0
                    eff_w = raw_w if mv > 0.0 else 0.0
                elif whip_gate == "s2_gate":
                    s2v = _lookup_causal(ts_1h_close, b78["z_s2_box"], es)
                    eff_w = raw_w if s2v > 0.0 else 0.0
                else:
                    eff_w = raw_w
                mult *= max(0.65, 1.0 - float(beta_whip_1d) * eff_w)
            if is_r3 and eta_ix_r3 != 0.0:
                ix_v = _lookup_causal(ts_1h_close, ix_lg if d_val == 1 else ix_sh, es)
                mult *= max(0.35, 1.0 - float(eta_ix_r3) * ix_v)
            if is_r3 and eta_h2_r3 != 0.0:
                h2_v = exp220._causal_1m_fade_and_mor_h2(ts_1m_close, lc_1m, ts_1h_close, atr20_1h, ca_ops, es, d_val)
                mult *= max(0.45, 1.0 - float(eta_h2_r3) * h2_v)
            if is_r3 and eta_shear_r3 != 0.0:
                sh_v = float(d_val) * _lookup_causal(ts_1h_close, rem_ops["slope_shear_signed_k45"], es)
                if sh_v < 0.0:
                    mult *= float(1.0 - float(eta_shear_r3))
            if eta_stoch != 0.0:
                st_v = float(d_val) * _lookup_causal(ts_1h_close, rem_ops["self_stoch_k45" if is_r3 else "self_stoch_k78"], es)
                if st_v >= 0.15:
                    mult *= float(1.0 - float(eta_stoch))
            if eta_s3_exh != 0.0:
                s3v = _lookup_causal(ts_1h_close, rem_ops["z_s3_exh_k45" if is_r3 else "z_s3_exh_k78"], es)
                if s3v > 0.50:
                    mult *= max(0.65, 1.0 - float(eta_s3_exh) * s3v)
            if eta_triad_curv != 0.0:
                tcv = _lookup_causal(ts_1h_close, rem_ops["z_triad_curv_k45" if is_r3 else "z_triad_curv_k78"], es)
                if tcv > 0.50:
                    mult *= max(0.65, 1.0 - float(eta_triad_curv) * tcv)
            return float(np.clip(mult, 0.30, 1.40))
        return exp196.scale_trades_by_entry_sec(tr_list, _fn)

    def _combine(
        c1_tr, s1_tr, r3_tr,
        beta_whip_1d: float = 0.0, whip_gate: str = "s2_gate",
        eta_ix_r3: float = 0.0, eta_h2_r3: float = 0.0,
        eta_shear_r3: float = 0.0, eta_stoch: float = 0.0,
        eta_s3_exh: float = 0.0, eta_triad_curv: float = 0.0,
    ) -> list[dict[str, Any]]:
        return exp181._combine_weighted_sleeves([
            ("C1", _apply_cs21_sleeve(c1_tr, False, 0.70, 0.25, beta_whip_1d, whip_gate, 0.0, 0.0, 0.0, eta_stoch, eta_s3_exh, eta_triad_curv), 0.40),
            ("S1", _apply_cs21_sleeve(s1_tr, False, 0.70, 0.25, beta_whip_1d, whip_gate, 0.0, 0.0, 0.0, eta_stoch, eta_s3_exh, eta_triad_curv), 0.35),
            ("R3", _apply_cs21_sleeve(r3_tr, True, 0.70, 0.25, 0.0, whip_gate, eta_ix_r3, eta_h2_r3, eta_shear_r3, eta_stoch, eta_s3_exh, eta_triad_curv), 0.25),
        ])

    # Prebuild sleeve variants
    tr_c1_mc = _scale_1d_fixed_mc(tr_c1, "none")
    tr_s1_mc = _scale_1d_fixed_mc(tr_s1, "none")
    tr_s1_har = _scale_1d_fixed_mc(tr_s1, "har_rv")
    tr_s1_i2 = _scale_1d_fixed_mc(tr_s1, "i2_log_rv")

    tr_c1_v2w, tr_s1_v2w = _scale_1d_v2_whip(tr_c1), _scale_1d_v2_whip(tr_s1)

    tr_r3_p2, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=_make_r3_veto(False), weight_fn=_r3_weight_fixed, k_chand_fn=_r3_trail_fixed,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_r3_p2_ixveto, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=_make_r3_veto(True), weight_fn=_r3_weight_fixed, k_chand_fn=_r3_trail_fixed,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_r3_p2_dynex, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=_make_r3_veto(False), weight_fn=_r3_weight_fixed, k_chand_fn=_r3_trail_dyn_i2rv_i5,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_r3_p2_ixveto_dynex, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=_make_r3_veto(True), weight_fn=_r3_weight_fixed, k_chand_fn=_r3_trail_dyn_i2rv_i5,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )

    w_sw, k_sw = _make_r3_v2_swinghaz()
    tr_r3_v2s, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=_make_r3_veto(False), weight_fn=w_sw, k_chand_fn=k_sw,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_r3_v2s_ixveto, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=_make_r3_veto(True), weight_fn=w_sw, k_chand_fn=k_sw,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )

    res: dict[str, list[dict[str, Any]]] = {
        # Benchmarks
        "CS18_A1_Baseline": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.0),
        "CS20_B1_S2BoxGate": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.20, whip_gate="s2_gate"),
        "CS19_T1d_MCGate": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.20, whip_gate="mc_gate"),
        "CS20_B2_PureZero32f_S2Box": _combine(tr_c1_v2w, tr_s1_v2w, tr_r3_v2s, beta_whip_1d=0.20, whip_gate="s2_gate"),
        # H1: 4H-Surgical IxCap (R3 Only)
        "CS21_S1_A1_R3IxVeto": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2_ixveto, beta_whip_1d=0.0),
        "CS21_S2_B1_R3IxSoft": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.20, whip_gate="s2_gate", eta_ix_r3=0.50),
        "CS21_S3_B1_R3IxVeto": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2_ixveto, beta_whip_1d=0.20, whip_gate="s2_gate"),
        "CS21_S4_B1_R3IxVeto_MorH2": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2_ixveto, beta_whip_1d=0.20, whip_gate="s2_gate", eta_h2_r3=0.40),
        "CS21_S5_T1d_R3IxVeto": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2_ixveto, beta_whip_1d=0.20, whip_gate="mc_gate"),
        "CS21_S6_PureB2_R3IxVeto": _combine(tr_c1_v2w, tr_s1_v2w, tr_r3_v2s_ixveto, beta_whip_1d=0.20, whip_gate="s2_gate"),
        # H2: 1D S1 Vol Sizing + 4H R3 Exit-Side Dynamic Chandelier
        "CS21_V1_B1_S1HarRV": _combine(tr_c1_mc, tr_s1_har, tr_r3_p2, beta_whip_1d=0.20, whip_gate="s2_gate"),
        "CS21_V2_B1_S1I2LogRV": _combine(tr_c1_mc, tr_s1_i2, tr_r3_p2, beta_whip_1d=0.20, whip_gate="s2_gate"),
        "CS21_V3_B1_R3DynExit_I2I5": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2_dynex, beta_whip_1d=0.20, whip_gate="s2_gate"),
        "CS21_V4_B1_R3Ix_S1Har_DynEx": _combine(tr_c1_mc, tr_s1_har, tr_r3_p2_ixveto_dynex, beta_whip_1d=0.20, whip_gate="s2_gate"),
        # H3: Remaining src/scale_relative operators
        "CS21_O1_B1_NegShearR3": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.20, whip_gate="s2_gate", eta_shear_r3=0.40),
        "CS21_O2_B1_OverStochSoft": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.20, whip_gate="s2_gate", eta_stoch=0.30),
        "CS21_O3_B1_S3ExhDamper": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.20, whip_gate="s2_gate", eta_s3_exh=0.20),
        "CS21_O4_B1_TriadCurvDamper": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.20, whip_gate="s2_gate", eta_triad_curv=0.20),
    }

    r3_diag: dict[str, Any] = {}
    rem_sep_diag: dict[str, Any] = {}
    plateau_h1_4x4: list[dict[str, Any]] = []
    if include_diag_and_plateau:
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2 = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))

        def _r3_split_stats(lst: list[dict[str, Any]]) -> dict[str, Any]:
            full_s = _summarize_subset(lst, use_60bps=False)
            b26_l = [t for t in lst if int(t["entry_sec"]) >= b2_sec]
            b26_s = _summarize_subset(b26_l, use_60bps=False)
            return {
                "full_n": full_s["n"], "full_pf": full_s["pf"], "full_tot40": full_s["tot"],
                "b26_n": b26_s["n"], "b26_pf": b26_s["pf"], "b26_tot40": b26_s["tot"],
            }

        r3_diag = {
            "r3_p2_base": _r3_split_stats(tr_r3_p2),
            "r3_p2_ixveto": _r3_split_stats(tr_r3_p2_ixveto),
            "r3_p2_dynex": _r3_split_stats(tr_r3_p2_dynex),
            "r3_v2s_base": _r3_split_stats(tr_r3_v2s),
            "r3_v2s_ixveto": _r3_split_stats(tr_r3_v2s_ixveto),
        }

        tr_p2_base_comb = exp181._combine_weighted_sleeves([
            ("C1", _apply_cs21_sleeve(tr_c1_mc, False, 0.0, 0.0, 0.0), 0.40),
            ("S1", _apply_cs21_sleeve(tr_s1_mc, False, 0.0, 0.0, 0.0), 0.35),
            ("R3", _apply_cs21_sleeve(tr_r3_p2, True, 0.0, 0.0, 0.0), 0.25),
        ])
        rem_sep_diag = {
            "cs14_r3_p2_base": _evaluate_remaining_sep(tr_r3_p2, ts_1h_close, rem_ops),
            "cs14_p2_base": _evaluate_remaining_sep(tr_p2_base_comb, ts_1h_close, rem_ops),
        }

        for eta_ix in (0.0, 0.35, 0.65, 1.00):
            for bw_s2 in (0.0, 0.15, 0.20, 0.25):
                use_veto = eta_ix >= 0.999
                r3_use = tr_r3_p2_ixveto if use_veto else tr_r3_p2
                eta_soft = 0.0 if use_veto else eta_ix
                tr_g = _combine(tr_c1_mc, tr_s1_mc, r3_use, beta_whip_1d=bw_s2, whip_gate="s2_gate", eta_ix_r3=eta_soft)
                gs = exp220._grid_stats(tr_g, ts_1m_sec, c_1m, df_1d.index, i_b2)
                beats_a1_both = bool(gs["calmar"] > 5.14 and gs["calmar_b26"] > 3.70)
                beats_b1_both = bool(gs["calmar"] > 5.03 and gs["calmar_b26"] > 3.88)
                keeps_b1_95 = bool(gs["mtm_b1"] >= 95.0)
                plateau_h1_4x4.append({
                    "eta_ix_r3": "VETO>=0.25" if use_veto else f"{eta_ix:.2f}",
                    "eta_ix_num": eta_ix,
                    "beta_whip_s2": bw_s2,
                    **gs,
                    "beats_a1_both": beats_a1_both,
                    "beats_b1_both": beats_b1_both,
                    "keeps_b1_95": keeps_b1_95,
                })

    return {
        "res": res,
        "base_ctx": base_ctx,
        "univ_res": univ_res,
        "rem_ops": rem_ops,
        "r3_diag": r3_diag,
        "rem_sep_diag": rem_sep_diag,
        "plateau_h1_4x4": plateau_h1_4x4,
        "df_1d": df_1d,
    }


def run_cs21_invariants(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    base_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact 0.0 causality shock & <1e-10 dual log-symmetry across all CS-21 operators."""
    t0 = time.time()
    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - epoch).total_seconds())
    t_cut_1h = int(np.searchsorted(df_1h.index, t_cut_ts, side="left"))

    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    pert_bundle = run_cs21_suite(df_1h_p, df_1m_p, include_diag_and_plateau=False)

    sig_caus_max = 0.0
    for rk in base_bundle["rem_ops"]:
        va = base_bundle["rem_ops"][rk][:t_cut_1h]
        vb = pert_bundle["rem_ops"][rk][:t_cut_1h]
        assert np.array_equal(np.isfinite(va), np.isfinite(vb)), f"Warmup mask leak in rem_ops.{rk}"
        d = float(np.nanmax(np.abs(va - vb)))
        sig_caus_max = max(sig_caus_max, d)
        assert d == 0.0, f"Causality leak in rem_ops.{rk}: {d}"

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
    inv_bundle = run_cs21_suite(df_1h_inv, df_1m_inv, include_diag_and_plateau=False)

    check_names = (
        "CS21_S3_B1_R3IxVeto",
        "CS21_S4_B1_R3IxVeto_MorH2",
        "CS21_S6_PureB2_R3IxVeto",
        "CS21_V2_B1_S1I2LogRV",
        "CS21_V4_B1_R3Ix_S1Har_DynEx",
        "CS21_O2_B1_OverStochSoft",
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

    print(f"  [PASS] CS-21 Causality (< 2024-06-01): sig={sig_caus_max:.1e}, strat={strat_caus_max:.1e}")
    print(f"  [PASS] CS-21 Dual Symmetry: exact_flip 6/6 in {time.time() - t0:.1f}s")
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "signal_causality_max_diff": sig_caus_max,
        "strategy_causality_max_diff": strat_caus_max,
        "strategy_dual_symmetry": strat_sym,
        "all_invariants_passed": bool(sig_caus_max == 0.0 and strat_caus_max == 0.0),
    }


def _plot_cs21_figures(
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    rem_sep: dict[str, Any],
    plateau_h1: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({"figure.dpi": 140, "font.size": 9})
    bids = [b[0] for b in WF_DEV_BLOCKS]
    x_blk = np.arange(len(bids))

    # Fig 1: H3 Standalone Remaining Operator B26 PF Separation + H1 4x4 Plateau Heatmap
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    p2_b26 = rem_sep["cs14_p2_base"]["b26"]
    op_keys = ["slope_shear_k45", "stoch_dir_k45", "stoch_dir_k78", "z_triad_curv_k45", "z_s3_exh_k78", "z_leg_age_k78"]
    labels = ["Shear(k45)", "Stoch(k45)", "Stoch(k78)", "TriadCurv(k45)", "S3_Exh(k78)", "LegAge(k78)"]
    lo_pfs, hi_pfs = [], []
    for ok in op_keys:
        entry = p2_b26[ok]
        sub_ks = [k for k in entry.keys() if k != "pf_gap"]
        # sub_ks[0] = hi condition, sub_ks[1] = lo condition
        hi_pfs.append(entry[sub_ks[0]]["pf"])
        lo_pfs.append(entry[sub_ks[1]]["pf"])
    xo = np.arange(len(op_keys))
    ax1.bar(xo - 0.19, lo_pfs, width=0.36, color="#1f77b4", label="Calm / Low Risk (< Thr)")
    ax1.bar(xo + 0.19, hi_pfs, width=0.36, color="#d62728", label="Trigger / High Risk (>= Thr)")
    ax1.axhline(1.0, color="black", ls="--", lw=0.9)
    ax1.set_xticks(xo)
    ax1.set_xticklabels(labels, rotation=16, fontsize=8.0)
    ax1.set_ylabel("B26 OOS Trade Profit Factor (40bps)")
    ax1.set_title("A. Untested scale_relative.py Operators: B26 PF Separation", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")
    ax1.grid(axis="y", alpha=0.25)

    etas = sorted({r["eta_ix_num"] for r in plateau_h1})
    bws = sorted({r["beta_whip_s2"] for r in plateau_h1})
    mat = np.zeros((len(etas), len(bws)))
    txt = [["" for _ in bws] for _ in etas]
    for r in plateau_h1:
        i = etas.index(r["eta_ix_num"])
        j = bws.index(r["beta_whip_s2"])
        mat[i, j] = r["calmar_b26"]
        txt[i][j] = f"Cal {r['calmar']:.2f}\nB26 {r['calmar_b26']:.2f}\nB1 {r['mtm_b1']:+.0f}%\nDD {r['mdd']:+.1f}%"
    im = ax2.imshow(mat, cmap="YlGnBu", aspect="auto")
    ax2.set_xticks(np.arange(len(bws)))
    ax2.set_xticklabels([f"S2β={b:.2f}" for b in bws])
    ax2.set_yticks(np.arange(len(etas)))
    ax2.set_yticklabels(["VETO>=0.25" if e >= 0.999 else f"η_IxR3={e:.2f}" for e in etas])
    ax2.set_title("B. H1 4x4 Plateau: 4H-Surgical IxCap x S2BoxGate (B26Cal)", fontweight="bold")
    for i in range(len(etas)):
        for j in range(len(bws)):
            ax2.text(j, i, txt[i][j], ha="center", va="center", fontsize=7.2, color="#111111")
    fig1.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="OOS B26 Calmar")
    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs21_remaining_ops_and_h1_plateau.png", bbox_inches="tight")
    plt.close(fig1)

    # Fig 2: Full vs OOS B26 Calmar Frontier (All 18 Strategies)
    fig2, ax2b = plt.subplots(figsize=(10.5, 6.0))
    for sk, rm in raw_metrics.items():
        if sk.startswith("CS21_S"):
            col, mk = "#e377c2", "^"
        elif sk.startswith("CS21_V"):
            col, mk = "#ff7f0e", "D"
        elif sk.startswith("CS21_O"):
            col, mk = "#2ca02c", "o"
        else:
            col, mk = "#1f77b4", "X"
        ax2b.scatter(rm["mtm_calmar"], rm["b26_oos"]["calmar"], color=col, marker=mk, s=72, alpha=0.92)
        short = sk.replace("CS21_", "").replace("CS20_", "").replace("CS19_", "").replace("CS18_", "")[:20]
        ax2b.annotate(short, (rm["mtm_calmar"], rm["b26_oos"]["calmar"]), fontsize=7.1, xytext=(4, 3), textcoords="offset points")
    ax2b.axvline(raw_metrics["CS20_B1_S2BoxGate"]["mtm_calmar"], color="gray", ls="--", lw=0.9, label="CS20_B1 Ref")
    ax2b.axhline(raw_metrics["CS20_B1_S2BoxGate"]["b26_oos"]["calmar"], color="gray", ls="--", lw=0.9)
    ax2b.set_xlabel("Full 75M Calmar")
    ax2b.set_ylabel("B2..B6 OOS Calmar")
    ax2b.set_title("CS-21 (#222): Full vs OOS B26 Calmar Frontier (All 18 Variants)", fontweight="bold")
    ax2b.grid(alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs21_frontier_all_variants.png", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: Key 1m MTM Equity Curves & B1..B6 Comparison
    fig3, (ax3a, ax3b) = plt.subplots(2, 1, figsize=(14.0, 8.6), gridspec_kw={"height_ratios": [1.35, 1.0]})
    dt_idx = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = slice(None, None, 240)
    dt_ds = dt_idx[sl]
    eq_cfg = [
        ("CS18_A1_Baseline", "CS18_A1 (Base)", "#1f77b4", "--", 1.9),
        ("CS20_B1_S2BoxGate", "CS20_B1 (S2Box)", "#7f7f7f", ":", 2.0),
        ("CS21_S3_B1_R3IxVeto", "S3 B1+R3IxVeto", "#e377c2", "-", 2.1),
        ("CS21_V1_B1_S1HarRV", "V1 B1+S1HarRV", "#ff7f0e", "-", 2.0),
        ("CS21_V4_B1_R3Ix_S1Har_DynEx", "V4 B1+R3Ix+S1Har+DynEx", "#2ca02c", "-", 2.1),
        ("CS21_S6_PureB2_R3IxVeto", "S6 PureZero32f+R3IxVeto", "#9467bd", "-.", 2.0),
    ]
    for k, lb, col, ls, lw in eq_cfg:
        rm = raw_metrics[k]
        ax3a.plot(dt_ds, all_eq_1m[k][sl], color=col, ls=ls, lw=lw, label=f"{lb} (Cal {rm['mtm_calmar']:.2f}, B26 {rm['b26_oos']['calmar']:.2f}, DD {rm['mtm_mdd']:.1f}%)")
    ax3a.axvline(pd.Timestamp("2022-01-01 00:00:00+00:00"), color="black", ls=":", lw=1.0)
    ax3a.set_ylabel("Cumulative 1m MTM Net (%)")
    ax3a.set_title("A. CS-21 Equity Curves (1m MTM)", fontweight="bold")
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
    fig3.savefig(PLOTS_DIR / "obs_cs21_equity_and_blocks.png", bbox_inches="tight")
    plt.close(fig3)


def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()
    exp171.assert_holdout_sealed(df_1h.index)
    exp171.assert_holdout_sealed(df_1m.index)
    assert str(df_1h.index.max()) < HOLDOUT_START

    print(f"[CS-21] Loaded sealed Dev universe 1H={len(df_1h):,} 1M={len(df_1m):,} (< {HOLDOUT_START})")
    bundle = run_cs21_suite(df_1h, df_1m, include_diag_and_plateau=True)
    invariants = run_cs21_invariants(df_1h, df_1m, bundle)

    res = bundle["res"]
    base_ctx = bundle["base_ctx"]
    r3_diag = bundle["r3_diag"]
    rem_sep = bundle["rem_sep_diag"]
    plateau_h1 = bundle["plateau_h1_4x4"]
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

    _plot_cs21_figures(ts_1m_sec, all_eq_1m, raw_metrics, rem_sep, plateau_h1)

    port_keys = [k for k in raw_metrics if k.startswith("CS21_")]
    best_cs21 = max(port_keys, key=lambda k: (raw_metrics[k]["mtm_calmar"], raw_metrics[k]["b26_oos"]["calmar"]))
    best_rm = raw_metrics[best_cs21]

    print(f"\n=== CS-21 (#222) SCORECARD (Full 75M B1..B6 + OOS B2..B6 | BTC B&H: {btc_full_bh:+.2f}%) ===")
    for nm, m in raw_metrics.items():
        s40, s60, b26 = m["full_40bps"], m["full_60bps"], m["b26_oos"]
        sl, ss = m["long_40bps"]["tot"], m["short_40bps"]["tot"]
        b1t, b4t = m["blocks"]["B1_HighVol_Bull"]["mtm_tot_40"], m["blocks"]["B4_PostHalving_ChopBull"]["mtm_tot_40"]
        print(
            f"  {nm:30s}: N={s40['n']:3d} WR={s40['wr']:4.1f}% PF={s40['pf']:4.2f} "
            f"Tot40={s40['tot']:+7.2f}% Tot60={s60['tot']:+7.2f}% 1mDD={m['mtm_mdd']:+7.2f}% Cal={m['mtm_calmar']:4.2f} "
            f"[L={sl:+6.1f} S={ss:+6.1f}] B1={b1t:+6.2f}% B4={b4t:+6.2f}% | "
            f"B26={b26['tot40']:+6.2f}% B26DD={b26['mdd']:+6.2f}% B26Cal={b26['calmar']:5.2f} ({m['pos_blocks_purged']}/6) p={m['bootstrap_p']:.4f}"
        )

    h1_a1 = sum(1 for r in plateau_h1 if r["beats_a1_both"])
    h1_b1 = sum(1 for r in plateau_h1 if r["beats_b1_both"])
    h1_k95 = sum(1 for r in plateau_h1 if r["keeps_b1_95"])
    print(f"\n  H1 4x4 Grid: beats_a1_both={h1_a1}/16, beats_b1_both={h1_b1}/16, keeps_b1_95={h1_k95}/16")

    payload = {
        "issue": 222,
        "experiment_id": "CS-21",
        "concept_doc": "01_CONCEPTS/scale-relative-universal-model.md (CONC-SCL-001)",
        "spec": "SPEC-EVAL-001 v1.0.0",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "best_cs21_portfolio": best_cs21,
        "best_cs21_calmar": best_rm["mtm_calmar"],
        "best_cs21_b26_calmar": best_rm["b26_oos"]["calmar"],
        "total_trades": int(best_rm["full_40bps"]["n"]),
        "friction_cost_applied": float(FEE_40),
        "gross_mean_return": round(float(best_rm["full_40bps"]["gross_tot"] / max(best_rm["full_40bps"]["n"], 1) / 100.0), 6),
        "net_mean_return": round(float(best_rm["full_40bps"]["tot"] / max(best_rm["full_40bps"]["n"], 1) / 100.0), 6),
        "win_rate": round(float(best_rm["full_40bps"]["wr"]) / 100.0, 4),
        "profit_factor": float(best_rm["full_40bps"]["pf"]),
        "max_drawdown": round(abs(float(best_rm["mtm_mdd"])) / 100.0, 4),
        "max_1m_mtm_align_err": max(m["align_err"] for m in raw_metrics.values()),
        "h1_grid_beats_a1_both_count": h1_a1,
        "h1_grid_beats_b1_both_count": h1_b1,
        "h1_grid_keeps_b1_95_count": h1_k95,
        "invariants": invariants,
        "r3_diag": r3_diag,
        "rem_sep_diag": rem_sep,
        "block_bounds": block_bounds,
        "plateau_h1_4x4": plateau_h1,
        "strategies": raw_metrics,
        "runtime_sec": round(time.time() - t_all, 1),
    }
    clean_payload = _clean_json(payload)
    (EXP_DIR / "metrics.json").write_text(json.dumps(clean_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] CS-21 complete in {time.time() - t_all:.1f}s -> {EXP_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
