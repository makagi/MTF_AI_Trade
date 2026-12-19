#!/usr/bin/env python3
"""CS-26 (#232): Failure-Cause Taxonomy, Longer-Scale (k+1..k+4) x Unused-Feature
Conditional State Separation & Cause-Specific Surgical Controls.

Shifts evaluation from aggregate k+1..k+4 averages and single linear IC rankings
to archetype-level failure separation (Discovery B2..B4 -> Confirmation B5..B6)
and strictly causal expanding-Z plateau validation (zero static median).

Final Holdout >= 2026-04-01 00:00Z STRICTLY SEALED.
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
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import roc_auc_score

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
)
from src.mtf_bb_field import invert_ohlc_log_dual
from src.scale_relative import (
    EXTENDED_CASCADE_LADDER,
    EXTENDED_FOCAL_INDICES,
    TARGET_SPECIALIZED_FAMILIES,
    _expanding_causal_z,
    build_scale_covariant_targets,
    build_scale_relative_stencil,
    classify_scale_k_situation,
    compute_causal_afs_price_divergence,
    compute_scale_ladder_pyramid,
    compute_scale_ladder_state,
    run_universal_cross_scale_audit,
)

plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 140,
    "font.size": 8.4,
})


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs26", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp181 = _load_mod("exp181_cs26", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs26", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs26", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs26", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs26", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp214 = _load_mod("exp214_cs26", "03_KNOWLEDGE/experiments/214-cs17-sleeve-matched-scale-and-mor212-structure/run.py")
exp216 = _load_mod("exp216_cs26", "03_KNOWLEDGE/experiments/216-cs18-hocap-coil-frontier-and-universal-i4v2/run.py")
exp220 = _load_mod("exp220_cs26", "03_KNOWLEDGE/experiments/220-cs20-mor212h2-ix-s2box-i2rv/run.py")
exp222 = _load_mod("exp222_cs26", "03_KNOWLEDGE/experiments/222-cs21-r3-ixcap-s2box-and-s1vol/run.py")
exp224 = _load_mod("exp224_cs26", "03_KNOWLEDGE/experiments/224-cs22-1m-microstructure-utility/run.py")
exp230 = _load_mod("exp230_cs26", "03_KNOWLEDGE/experiments/230-cs25-s4-plateau-r3-afs-longer-scale-loss-and-unused-features/run.py")

SPEC_KS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
STATE_NAMES: tuple[str, ...] = ("S1_Trend", "S2_MacroBox", "S3_Exhaust", "S4_Turbulence", "S5_CounterTide")

load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
to_unix_sec = exp171.to_unix_sec
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
_lookup_causal = exp216._lookup_causal
_clean_json = exp216._clean_json
extract_extra_1m_features = exp230.extract_extra_1m_features


def _safe_nanmean_rows(mat: np.ndarray) -> np.ndarray:
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    s = np.sum(np.where(fin, mat, 0.0), axis=1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def _signed_auc_delta(x: np.ndarray, y_bin: np.ndarray) -> float | None:
    """Return AUROC - 0.50 (signed separation power in [-0.5, +0.5]); None if sample too small."""
    m = np.isfinite(x) & np.isfinite(y_bin)
    if int(np.sum(m)) < 10:
        return None
    yb = y_bin[m]
    n1 = int(np.sum(yb == 1))
    n0 = int(np.sum(yb == 0))
    if n1 < 3 or n0 < 3:
        return None
    if float(np.std(x[m])) <= 1e-12:
        return 0.0
    return float(roc_auc_score(yb, x[m]) - 0.5)


def _agg_subset_trades(lst: list[dict[str, Any]]) -> dict[str, Any]:
    if not lst:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "tot40": 0.0}
    s = _summarize_subset(lst, use_60bps=False)
    return {
        "n": int(s["n"]),
        "wr": round(float(s["wr"]), 2),
        "pf": round(float(s["pf"]), 2),
        "tot40": round(float(s["tot"]), 2),
    }


def _block_of_sec(es: int) -> str:
    ts_e = pd.Timestamp(int(es), unit="s", tz="UTC")
    for bname, bs, be in WF_DEV_BLOCKS:
        if bname.startswith("B1"):
            continue
        if pd.Timestamp(bs, tz="UTC") <= ts_e <= pd.Timestamp(be, tz="UTC") + pd.Timedelta(hours=23):
            return bname[:2]
    return "B6"


def _compute_trade_mfe_atr(
    tr: dict[str, Any],
    ts_1m_sec: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    atr_arr: np.ndarray,
    ts_1h_close: np.ndarray,
) -> float:
    """Compute strictly post-entry realized MFE normalized by focal ATR at entry."""
    es, ex = int(tr["entry_sec"]), int(tr["exit_sec"])
    i0 = int(np.searchsorted(ts_1m_sec, es, side="left"))
    i1 = int(np.searchsorted(ts_1m_sec, ex, side="left"))
    atr_v = max(_lookup_causal(ts_1h_close, atr_arr, es), 1e-8)
    if not np.isfinite(atr_v) or i0 >= i1:
        return 0.0
    lp_ent = math.log(float(tr["p_ent"]))
    if tr["side"] == "long":
        mfe_log = max(0.0, float(np.max(lh_1m[i0:i1])) - lp_ent)
    else:
        mfe_log = max(0.0, lp_ent - float(np.min(ll_1m[i0:i1])))
    return float(mfe_log / atr_v)


# ==============================================================================
# 1. CORE CS-26 SUITE
# ==============================================================================

def run_cs26_core(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_full_analysis: bool = True,
) -> dict[str, Any]:
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    n_1h = len(df_1h)
    ts_1h_open = to_unix_sec(pd.DatetimeIndex(df_1h.index))
    ts_1h_close = ts_1h_open + 3600

    # Scale-relative ladder, stencils, targets, universal OOS predictions
    ladder = compute_scale_ladder_state(df_1h, ladder=EXTENDED_CASCADE_LADDER, sigma_mode="covariant")
    stencils_base = {k: build_scale_relative_stencil(ladder, k, include_f6=False) for k in EXTENDED_FOCAL_INDICES}
    stencils_f6 = {k: build_scale_relative_stencil(ladder, k, include_f6=True) for k in EXTENDED_FOCAL_INDICES}
    targets = {k: build_scale_covariant_targets(df_1h, ladder, k) for k in EXTENDED_FOCAL_INDICES}
    q_bounds = [(b0, min(n_1h, b0 + 2160)) for b0 in range(2880, n_1h, 2160)]

    i2_fam_f6 = tuple(TARGET_SPECIALIZED_FAMILIES["I2"]) + ("F6_Cascade_Pyramid",)
    i2_v2_audit = run_universal_cross_scale_audit(
        stencils_f6, targets, "Y_I2_log_rv", mode="pooled",
        train_ks=EXTENDED_FOCAL_INDICES, test_ks=EXTENDED_FOCAL_INDICES, families=i2_fam_f6,
        fold_bounds=q_bounds, scale_reg_by_pool=True,
    )
    i5_audit = run_universal_cross_scale_audit(
        stencils_base, targets, "Y_I5_eff_ratio", mode="pooled",
        train_ks=EXTENDED_FOCAL_INDICES, test_ks=EXTENDED_FOCAL_INDICES,
        fold_bounds=q_bounds, scale_reg_by_pool=True,
    )
    i4_exh_audit = run_universal_cross_scale_audit(
        stencils_base, targets, "Y_I4_exhaust", mode="pooled",
        train_ks=SPEC_KS, test_ks=SPEC_KS, families=TARGET_SPECIALIZED_FAMILIES["I4"],
        fold_bounds=q_bounds, scale_reg_by_pool=True,
    )
    pred_rv_v2 = {k: i2_v2_audit["per_scale"][k]["oos_preds"] for k in EXTENDED_FOCAL_INDICES}
    z_rv_v2 = {k: _expanding_causal_z(pred_rv_v2[k], min_samples=720, clip_abs=3.0) for k in EXTENDED_FOCAL_INDICES}
    z_eff = {k: _expanding_causal_z(i5_audit["per_scale"][k]["oos_preds"], min_samples=720, clip_abs=3.0) for k in EXTENDED_FOCAL_INDICES}

    # 9-scale 5-layer pyramid
    pyr_ch = {
        "z_rv": z_rv_v2,
        "z_eff": z_eff,
        "slope_mid": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["slope_mid"] for k in EXTENDED_FOCAL_INDICES},
        "pos": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["pos"] for k in EXTENDED_FOCAL_INDICES},
        "afs": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["afs"] for k in EXTENDED_FOCAL_INDICES},
        "box_chop": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["box_chop"] for k in EXTENDED_FOCAL_INDICES},
    }
    pyr_9 = compute_scale_ladder_pyramid(ladder, pyr_ch, focal_ks=EXTENDED_FOCAL_INDICES)

    # Strictly causal expanding-Z for pyr_logrv_lap12 (zero static median!)
    j_lap12 = stencils_f6[5]["even_names"].index("pyr_logrv_lap12")
    lap12_k5 = stencils_f6[5]["even_mat"][:, j_lap12]
    lap12_k7 = stencils_f6[7]["even_mat"][:, j_lap12]
    z_lap12_k5 = _expanding_causal_z(lap12_k5, min_samples=720, clip_abs=3.0)
    z_lap12_k7 = _expanding_causal_z(lap12_k7, min_samples=720, clip_abs=3.0)

    # Causal Price-vs-AFS divergence
    afs_div_by_k: dict[int, dict[str, np.ndarray]] = {}
    for k in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        S_k = EXTENDED_CASCADE_LADDER[k]
        sd = ladder["scales"][S_k]
        afs_div_by_k[k] = compute_causal_afs_price_divergence(
            ladder["lh"], ladder["ll"], ladder["lc"],
            sd["afs"], sd["afs_slope"], sd["afs_curv"],
            sd["pos"], sd["slope_mid"], sd["curv_mid"], sd["sigma"], S_k,
        )

    # Calibrated S1..S5 spectrum (for H2 diagnostic context)
    sit_cal: dict[int, dict[str, np.ndarray]] = {}
    if include_full_analysis:
        for k in EXTENDED_FOCAL_INDICES:
            S_k = EXTENDED_CASCADE_LADDER[k]
            ps = {"I2": pred_rv_v2[k], "I5": i5_audit["per_scale"][k]["oos_preds"]}
            if k in i4_exh_audit["per_scale"]:
                ps["I4_exhaust"] = i4_exh_audit["per_scale"][k]["oos_preds"]
            sit_cal[k] = classify_scale_k_situation(stencils_base[k], ps, ladder["scales"][S_k]["sigma"], calibrate_causal=True, min_calib_samples=720)

    # CS-22 / Pure0 base context (exact parity)
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wall_sig = exp194.compute_scalefree_opposing_wall(sf_ctx["lc_1h"], sf_ctx["atr_1h"])

    univ_std = exp220.build_universal_cs20_1h(df_1h)
    ops = exp214.compute_mor212_structural_operators(univ_std["ladder"])
    rem_ops = exp222.compute_cs21_remaining_ops(univ_std)
    m1_arrs = exp224.precompute_1m_arrays(df_1m, base_ctx)

    slp_cont_1d = base_ctx["pyr_1d"]["channels"]["slope_mid"]["continuum"]
    pos_cont_1d = base_ctx["pyr_1d"]["channels"]["pos"]["continuum"]
    macro_chop = exp196.compute_scalefree_macro_chop_1d(df_1d, slp_cont_1d)
    w_har_1d = np.asarray(base_ctx["w_har_1d"], dtype=float)

    ts_1m_sec = base_ctx["ts_1m_sec"]
    ts_1m_close = ts_1m_sec + 60
    lh_1m, ll_1m = base_ctx["lh_1m"], base_ctx["ll_1m"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    ts_4h_close = base_ctx["ts_4h_close"]
    ts_1d_close = sf_ctx["ts_1d_open"] + 86400
    atr20_1h = np.asarray(univ_std["ladder"]["atr20"], dtype=float)

    pos_c1h, slp_c1h = sf_ctx["pos_cont_1h"], sf_ctx["slp_cont_1h"]
    cliff_d = sf_ctx["sf_cliff_density"]
    opp_lg, opp_sh = wall_sig["opp_wall_long"], wall_sig["opp_wall_short"]
    mc_z = macro_chop["sf_macro_chop_z"]

    fz_i3, fz_i4_rev, fz_i4_exh = ideal_sig["z_i3_hold"], ideal_sig["z_i4_rev"], ideal_sig["z_i4_exhaust"]
    fz_i4_haz, fz_i5_eff = ideal_sig["z_i4_haz"], ideal_sig["z_i5_eff"]
    b45, b78 = univ_std["bands"]["k45"], univ_std["bands"]["k78"]

    # Signals for surgical cause-specific controls
    pyr_slp_macro = pyr_9["slope_mid"]["macro"]
    pyr_slp_fast = pyr_9["slope_mid"]["fast"]
    pyr_slp_shear = pyr_9["slope_mid"]["shear"]
    pyr_pos_lap12 = pyr_9["pos"]["lap_12"]
    afs_div_turn_r3 = _safe_nanmean_rows(np.column_stack([afs_div_by_k[4]["div_reg_turn_signed"], afs_div_by_k[5]["div_reg_turn_signed"]]))

    slp_r3_kp1 = ladder["scales"][EXTENDED_CASCADE_LADDER[6]]["slope_mid"]  # 89h
    slp_1d_kp1 = ladder["scales"][EXTENDED_CASCADE_LADDER[8]]["slope_mid"]  # 233h
    slp_1d_kp2 = ladder["scales"][EXTENDED_CASCADE_LADDER[9]]["slope_mid"]  # 377h
    pos_1d_kp2 = ladder["scales"][EXTENDED_CASCADE_LADDER[9]]["pos"]        # 377h

    # Exact CS-22 & Pure0 base sleeve functions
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
            return float(m_tot)
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _scale_1d_v2_whip(tr_base: list[dict[str, Any]], vol_src: np.ndarray | None = None) -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            uh = _lookup_causal(ts_1h_close, b78["z_i4_haz_whip"], es)
            ut = _lookup_causal(ts_1h_close, b78["z_i5_trnd"], es)
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, uh)) * (1.0 + 0.20 * ut), 0.45, 1.25))
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            m_tot = m_info * float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
            if vol_src is not None:
                z2 = _lookup_causal(ts_1h_close, vol_src, es)
                m_tot *= float(np.clip(math.exp(-0.5 * z2), 0.50, 1.25))
            return float(m_tot)
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _apply_cs26_sleeve(
        tr_list: list[dict[str, Any]],
        is_r3: bool = False,
        d_chop: float = 0.35,
        lap12_z_thr: float | None = None,
        lap12_damp: float = 0.65,
        d1_state_sep: bool = False,
        d1_overext_damp: float = 0.75,
        r3_afs_veto: bool = False,
        r3_state_sep_damp: bool = False,
        pyr_mode: str = "none",  # none | veto_shear_rescue | asym_shear
    ) -> list[dict[str, Any]]:
        kept = tr_list
        if r3_afs_veto and is_r3:
            kept = [
                t for t in kept
                if float(1 if t["side"] == "long" else -1) * _lookup_causal(ts_1h_close, afs_div_turn_r3, int(t["entry_sec"])) >= 0.0
            ]
        if pyr_mode == "veto_shear_rescue":
            nk = []
            for t in kept:
                es = int(t["entry_sec"])
                dv = float(1 if t["side"] == "long" else -1)
                pm = dv * _lookup_causal(ts_1h_close, pyr_slp_macro, es)
                psh = dv * _lookup_causal(ts_1h_close, pyr_slp_shear, es)
                pfa = dv * _lookup_causal(ts_1h_close, pyr_slp_fast, es)
                if (np.isfinite(pm) and pm > 0.0) or (np.isfinite(psh) and np.isfinite(pfa) and psh > 0.15 and pfa > 0.0):
                    nk.append(t)
            kept = nk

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
            tcv = _lookup_causal(ts_1h_close, rem_ops["z_triad_curv_k45" if is_r3 else "z_triad_curv_k78"], es)
            if tcv > 0.50:
                mult *= max(0.65, 1.0 - 0.20 * tcv)
            if d_chop != 0.0:
                f = exp224.extract_1m_entry_features(es, d_val, ts_1m_close, lh_1m, ll_1m, m1_arrs, ts_1h_close, atr20_1h)
                if f["m1_eff_60"] < 0.15:
                    mult *= max(0.60, 1.0 - float(d_chop) * (0.15 - f["m1_eff_60"]) / 0.15)
            # S1: Strictly causal expanding-Z pyr_logrv_lap12 damp
            if lap12_z_thr is not None and lap12_damp < 1.0:
                zl = _lookup_causal(ts_1h_close, z_lap12_k5 if is_r3 else z_lap12_k7, es)
                if np.isfinite(zl) and zl < float(lap12_z_thr):
                    mult *= float(lap12_damp)
            # S2: 1D cause-specific 2D state separation damps
            if d1_state_sep and not is_r3:
                s1 = float(d_val) * _lookup_causal(ts_1h_close, slp_1d_kp1, es)
                s2 = float(d_val) * _lookup_causal(ts_1h_close, slp_1d_kp2, es)
                p2 = float(d_val) * _lookup_causal(ts_1h_close, pos_1d_kp2, es)
                zl7 = _lookup_causal(ts_1h_close, z_lap12_k7, es)
                if np.isfinite(s1) and np.isfinite(zl7) and s1 < 0.0 and zl7 < 0.0:
                    mult *= 0.60
                if np.isfinite(s2) and np.isfinite(p2) and np.isfinite(zl7) and s2 >= 0.0 and p2 >= 0.85 and zl7 < 0.0:
                    mult *= float(d1_overext_damp)
            # S3: 4H R3 cause-specific 2D state separation damp
            if r3_state_sep_damp and is_r3:
                s1 = float(d_val) * _lookup_causal(ts_1h_close, slp_r3_kp1, es)
                pl = float(d_val) * _lookup_causal(ts_1h_close, pyr_pos_lap12, es)
                if np.isfinite(s1) and np.isfinite(pl) and s1 < 0.0 and pl > 0.0:
                    mult *= 0.65
            # Optional PyrMacro + Shear continuous
            if pyr_mode == "asym_shear":
                pm = float(d_val) * _lookup_causal(ts_1h_close, pyr_slp_macro, es)
                psh = float(d_val) * _lookup_causal(ts_1h_close, pyr_slp_shear, es)
                if pm > 0.0 and psh >= 0.0:
                    mult *= 1.0 + 0.12 * math.tanh(pm)
                elif pm <= 0.0 and psh < 0.0:
                    mult *= 0.70
            return float(np.clip(mult, 0.25, 1.45))

        return exp196.scale_trades_by_entry_sec(kept, _fn)

    # Pre-simulate base sleeves once
    tr_c1_base, tr_s1_base, _ = exp224._sim_1d_sleeves_m1_exit(df_1d, base_ctx, m1_arrs, w_har_1d, "none")
    tr_r3_p2_dyn, _ = exp224._sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_weight_fixed, _r3_trail_dyn_i2i5, "none")
    tr_r3_v2s_base, _ = exp224._sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_v2s_w, _r3_v2s_k, "none")

    def _combine(
        pure0: bool = False,
        d_chop: float = 0.35,
        lap12_z_thr: float | None = None,
        lap12_damp: float = 0.65,
        d1_state_sep: bool = False,
        d1_overext_damp: float = 0.75,
        r3_afs_veto: bool = False,
        r3_state_sep_damp: bool = False,
        pyr_mode: str = "none",
    ) -> list[dict[str, Any]]:
        if pure0:
            c1_v = _scale_1d_v2_whip(tr_c1_base, vol_src=None)
            s1_v = _scale_1d_v2_whip(tr_s1_base, vol_src=b78["z_i2_rv"])
            r3_src = tr_r3_v2s_base
        else:
            c1_v = _scale_1d_fixed_mc(tr_c1_base, extra_vol="none")
            s1_v = _scale_1d_fixed_mc(tr_s1_base, extra_vol="har_rv")
            r3_src = tr_r3_p2_dyn
        return exp181._combine_weighted_sleeves([
            ("C1", _apply_cs26_sleeve(c1_v, False, d_chop, lap12_z_thr, lap12_damp, d1_state_sep, d1_overext_damp, False, False, pyr_mode), 0.40),
            ("S1", _apply_cs26_sleeve(s1_v, False, d_chop, lap12_z_thr, lap12_damp, d1_state_sep, d1_overext_damp, False, False, pyr_mode), 0.35),
            ("R3", _apply_cs26_sleeve(r3_src, True, d_chop, lap12_z_thr, lap12_damp, False, 1.0, r3_afs_veto, r3_state_sep_damp, pyr_mode), 0.25),
        ])

    trades: dict[str, list[dict[str, Any]]] = {
        "CS22_Base_Combo": _combine(d_chop=0.0),
        "CS22_E4_Combo_M1ChopDamper": _combine(d_chop=0.35),
        "CS23_Pure0_E4_M1Chop": _combine(pure0=True, d_chop=0.35),
        # Singles
        "CS26_S1_CausalLap12Damp": _combine(lap12_z_thr=0.0, lap12_damp=0.65),
        "CS26_S2_1D_StateSepDamp": _combine(d1_state_sep=True, d1_overext_damp=0.75),
        "CS26_S3_R3_StateSepDamp": _combine(r3_afs_veto=True, r3_state_sep_damp=True),
        # Integrated ablations
        "CS26_C1_Lap12_Plus_R3AFS": _combine(lap12_z_thr=0.0, lap12_damp=0.65, r3_afs_veto=True),
        "CS26_C2_Surgical_Full": _combine(lap12_z_thr=0.0, lap12_damp=0.65, d1_state_sep=True, d1_overext_damp=0.75, r3_afs_veto=True, r3_state_sep_damp=True),
        "CS26_C3_Lap12_R3AFS_ShearRescue": _combine(lap12_z_thr=0.0, lap12_damp=0.65, r3_afs_veto=True, pyr_mode="veto_shear_rescue"),
        "CS26_C4_Lap12_R3AFS_AsymShear": _combine(lap12_z_thr=0.0, lap12_damp=0.65, r3_afs_veto=True, pyr_mode="asym_shear"),
        "CS26_C5_StateSep_Only_S2S3": _combine(d1_state_sep=True, d1_overext_damp=0.75, r3_afs_veto=True, r3_state_sep_damp=True),
        # Pure0 Zero-32f transfer
        "CS26_P1_Pure0_CausalLap12": _combine(pure0=True, lap12_z_thr=0.0, lap12_damp=0.65),
        "CS26_P2_Pure0_Surgical_Full": _combine(pure0=True, lap12_z_thr=0.0, lap12_damp=0.65, d1_state_sep=True, d1_overext_damp=0.75, r3_afs_veto=True, r3_state_sep_damp=True),
    }

    h1_out: dict[str, Any] = {}
    h2_out: dict[str, Any] = {}
    h3a_grid: list[dict[str, Any]] = []
    h3c_grid: list[dict[str, Any]] = []

    if include_full_analysis:
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2_1m = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))
        e4_tr = trades["CS22_E4_Combo_M1ChopDamper"]
        e4_b26 = [t for t in e4_tr if int(t["entry_sec"]) >= b2_sec]
        n_tr = len(e4_b26)

        # Build trade table with archetypes & longer-scale observables
        tr_meta = []
        for t in e4_b26:
            es, ex = int(t["entry_sec"]), int(t["exit_sec"])
            d_val = 1.0 if t["side"] == "long" else -1.0
            is_r3 = str(t["reason"]).startswith("R3:")
            kb = 5 if is_r3 else 7
            dur_h = (ex - es) / 3600.0
            atr_f = ladder["scales"][EXTENDED_CASCADE_LADDER[kb]]["atr_s"]
            mfe_atr = _compute_trade_mfe_atr(t, ts_1m_sec, lh_1m, ll_1m, atr_f, ts_1h_close)
            is_loss = float(t["net_ret_40"]) < 0.0
            blk = _block_of_sec(es)
            if not is_loss:
                dur_arch = "Winner"
                mfe_arch = "Winner"
            else:
                if is_r3:
                    dur_arch = "Fast" if dur_h < 24.0 else ("Mid" if dur_h < 72.0 else "Slow")
                else:
                    dur_arch = "Fast" if dur_h < 72.0 else ("Mid" if dur_h < 240.0 else "Slow")
                mfe_arch = "NeverWorked" if mfe_atr < 0.75 else "WorkedThenFailed"
            tr_meta.append({
                "t": t, "es": es, "d": d_val, "is_r3": is_r3, "kb": kb,
                "dur_h": dur_h, "mfe_atr": mfe_atr, "is_loss": is_loss,
                "blk": blk, "is_disc": blk in ("B2", "B3", "B4"), "is_conf": blk in ("B5", "B6"),
                "dur_arch": dur_arch, "mfe_arch": mfe_arch,
                "gross_ret": float(t["gross_ret"]), "net_ret_40": float(t["net_ret_40"]),
            })

        # --- H1: Failure-Cause Taxonomy x Longer-Scale (k+0..k+4) Visibility ---
        print("  [H1] Computing failure-cause taxonomy x k+0..k+4 visibility matrix...")
        obs_defs = (
            ("d*slope_mid", "slope_mid", True, "lad"),
            ("d*pos", "pos", True, "lad"),
            ("box_chop", "box_chop", False, "lad"),
            ("sq_pct", "sq_pct", False, "lad"),
            ("d*afs_slope", "afs_slope", True, "lad"),
            ("afs_lead_norm", "afs_lead_bars_norm", False, "div"),
            ("z_rv_v2", "z_rv", False, "zrv"),
        )
        for s_lbl, is_r3_grp, kb in (("4H_R3", True, 5), ("1D_C1S1", False, 7)):
            sub_m = [m for m in tr_meta if m["is_r3"] == is_r3_grp]
            arch_counts = {
                "Winner": sum(1 for m in sub_m if not m["is_loss"]),
                "Dur_Fast": sum(1 for m in sub_m if m["dur_arch"] == "Fast"),
                "Dur_Mid": sum(1 for m in sub_m if m["dur_arch"] == "Mid"),
                "Dur_Slow": sum(1 for m in sub_m if m["dur_arch"] == "Slow"),
                "MFE_NeverWorked": sum(1 for m in sub_m if m["mfe_arch"] == "NeverWorked"),
                "MFE_WorkedFailed": sum(1 for m in sub_m if m["mfe_arch"] == "WorkedThenFailed"),
            }
            arch_mat: dict[str, dict[str, list[float | None]]] = {}
            blind_spot_reveals: list[dict[str, Any]] = []
            for a_lbl, a_fn in (
                ("Dur_Fast", lambda m: 1 if m["dur_arch"] == "Fast" else (0 if not m["is_loss"] else np.nan)),
                ("Dur_Mid", lambda m: 1 if m["dur_arch"] == "Mid" else (0 if not m["is_loss"] else np.nan)),
                ("Dur_Slow", lambda m: 1 if m["dur_arch"] == "Slow" else (0 if not m["is_loss"] else np.nan)),
                ("MFE_NeverWorked", lambda m: 1 if m["mfe_arch"] == "NeverWorked" else (0 if not m["is_loss"] else np.nan)),
                ("MFE_WorkedFailed", lambda m: 1 if m["mfe_arch"] == "WorkedThenFailed" else (0 if not m["is_loss"] else np.nan)),
            ):
                yb = np.array([a_fn(m) for m in sub_m], dtype=float)
                obs_map: dict[str, list[float | None]] = {}
                for onm, key_o, is_odd_o, src_kind in obs_defs:
                    vals_dl: list[float | None] = []
                    for dl in (0, 1, 2, 3, 4):
                        kk = kb + dl
                        Sk = EXTENDED_CASCADE_LADDER[kk]
                        if src_kind == "lad":
                            arr = ladder["scales"][Sk][key_o]
                        elif src_kind == "div":
                            arr = afs_div_by_k[kk][key_o] if kk in afs_div_by_k else None
                        else:
                            arr = z_rv_v2[kk] if kk in z_rv_v2 else None
                        if arr is None:
                            vals_dl.append(None)
                            continue
                        xv = np.array([(m["d"] * _lookup_causal(ts_1h_close, arr, m["es"]) if is_odd_o else _lookup_causal(ts_1h_close, arr, m["es"])) for m in sub_m], dtype=float)
                        da = _signed_auc_delta(xv, yb)
                        vals_dl.append(None if da is None else round(da, 4))
                    obs_map[onm] = vals_dl
                    # Detect k+0 blind spots (|Δ|<0.05) that become strongly visible (|Δ|>=0.10) at k+1..k+4
                    d0 = vals_dl[0]
                    later = [(dl, vals_dl[dl]) for dl in (1, 2, 3, 4) if vals_dl[dl] is not None]
                    if d0 is not None and abs(d0) < 0.05 and later:
                        best_dl, best_v = max(later, key=lambda pair: abs(pair[1]))
                        if abs(best_v) >= 0.10:
                            blind_spot_reveals.append({
                                "archetype": a_lbl, "observable": onm,
                                "k0_delta_auc": d0, "best_delta": best_dl,
                                "best_scale_k": EXTENDED_CASCADE_LADDER[kb + best_dl],
                                "best_delta_auc": best_v,
                                "jump": round(abs(best_v) - abs(d0), 4),
                            })
                arch_mat[a_lbl] = obs_map
            blind_spot_reveals.sort(key=lambda r: r["jump"], reverse=True)
            h1_out[s_lbl] = {
                "base_k": kb, "base_scale_k": EXTENDED_CASCADE_LADDER[kb],
                "counts": arch_counts, "delta_auc_by_archetype": arch_mat,
                "k0_blind_spots_revealed": blind_spot_reveals[:12],
            }

        # --- H2: Unused Features Conditional & Nonlinear State Separation ---
        print("  [H2] Auditing archetype-level AUROC, 2D Disc vs Conf tables & nonlinear MI...")
        used_names = {
            "band_cliff_density", "band_opp_wall_sym", "band_macro_box_chop",
            "band_ix_urgency", "self_abs_pos", "self_abs_slope",
            "m1_eff_60", "triad_curv_diff_signed",
        }
        ent_secs = np.array([m["es"] for m in tr_meta], dtype=np.int64)
        d_vals = np.array([m["d"] for m in tr_meta], dtype=float)
        is_r3_arr = np.array([m["is_r3"] for m in tr_meta], dtype=bool)
        m_disc = np.array([m["is_disc"] for m in tr_meta], dtype=bool)
        m_conf = np.array([m["is_conf"] for m in tr_meta], dtype=bool)
        gross_y = np.array([m["gross_ret"] for m in tr_meta], dtype=float)

        # Build same ~211 unused feature matrix
        cand_list: list[tuple[str, str, np.ndarray]] = []
        st5, st7 = stencils_f6[5], stencils_f6[7]
        fam_even = {c: fn for fn, cols in st5["families"].items() for c in cols}
        def _vec_from_pair(a_r3: np.ndarray, a_1d: np.ndarray, is_odd: bool) -> np.ndarray:
            v = np.full(n_tr, np.nan, dtype=float)
            for ii in range(n_tr):
                rv = _lookup_causal(ts_1h_close, a_r3 if is_r3_arr[ii] else a_1d, int(ent_secs[ii]))
                v[ii] = (d_vals[ii] * rv) if is_odd else rv
            return v

        for j, nm in enumerate(st5["even_names"]):
            if nm not in used_names:
                cand_list.append((nm, fam_even.get(nm, "F1..F6"), _vec_from_pair(st5["even_mat"][:, j], st7["even_mat"][:, j], False)))
        for j, nm in enumerate(st5["odd_names"]):
            if nm not in used_names:
                cand_list.append((f"d*{nm}", "ODD_Signed", _vec_from_pair(st5["odd_mat"][:, j], st7["odd_mat"][:, j], True)))
        for nm_a in ("afs", "afs_slope", "afs_curv"):
            cand_list.append((f"d*{nm_a}", "AFS_Geom", _vec_from_pair(ladder["scales"][EXTENDED_CASCADE_LADDER[5]][nm_a], ladder["scales"][EXTENDED_CASCADE_LADDER[7]][nm_a], True)))
        for dv_nm, is_odd_f in (
            ("div_reg_realtime_signed", True), ("div_reg_turn_signed", True),
            ("div_hidden_signed", True), ("afs_turn_sync_signed", True),
            ("div_reg_intensity", False), ("div_reg_turn_intensity", False),
            ("div_hidden_intensity", False), ("afs_lead_bars_norm", False),
            ("price_afs_slope_agree", False), ("price_afs_curv_agree", False),
        ):
            cand_list.append(((f"d*{dv_nm}" if is_odd_f else dv_nm), "F7_AFS_Div", _vec_from_pair(afs_div_by_k[5][dv_nm], afs_div_by_k[7][dv_nm], is_odd_f)))
        for ch_nm, ch_d in pyr_9.items():
            is_odd_ch = ch_nm in ("slope_mid", "pos", "afs")
            for kp in ("root", "macro", "meso", "fast", "shear", "lap_01", "lap_12", "lap_23", "lap_34"):
                if kp in ch_d:
                    cand_list.append(((f"d*pyr_{ch_nm}_{kp}" if is_odd_ch else f"pyr_{ch_nm}_{kp}"), "Pyr_6ch", _vec_from_pair(ch_d[kp], ch_d[kp], is_odd_ch)))
        for nm_l, is_odd_l in (("slope_mid", True), ("pos", True), ("curv_mid", True), ("afs", True), ("afs_slope", True), ("box_chop", False), ("ker", False), ("sq_pct", False), ("width_norm", False)):
            cand_list.append(((f"d*kp2_{nm_l}" if is_odd_l else f"kp2_{nm_l}"), "Longer_kp2", _vec_from_pair(ladder["scales"][EXTENDED_CASCADE_LADDER[7]][nm_l], ladder["scales"][EXTENDED_CASCADE_LADDER[9]][nm_l], is_odd_l)))
        cand_list.append(("kp2_z_rv_v2", "Longer_kp2", _vec_from_pair(z_rv_v2[7], z_rv_v2[9], False)))
        cand_list.append(("kp2_z_eff", "Longer_kp2", _vec_from_pair(z_eff[7], z_eff[9], False)))
        cand_list.append(("kp2_afs_lead_norm", "Longer_kp2", _vec_from_pair(afs_div_by_k[7]["afs_lead_bars_norm"], afs_div_by_k[9]["afs_lead_bars_norm"], False)))
        for sn in STATE_NAMES:
            cand_list.append((f"cal_{sn}", "Calib_S1S5", _vec_from_pair(sit_cal[5][sn], sit_cal[7][sn], False)))
            cand_list.append((f"kp2_cal_{sn}", "Calib_S1S5", _vec_from_pair(sit_cal[7][sn], sit_cal[9][sn], False)))
        m1_feats = [extract_extra_1m_features(int(es), int(dv), ts_1m_close, lh_1m, ll_1m, m1_arrs, ts_1h_close, atr20_1h) for es, dv in zip(ent_secs, d_vals)]
        for mn in ("m1_chase_30", "m1_fade_30", "m1_burst_vol", "m1_wick_rej", "m1_range_accel", "m1_clv_dir", "m1_spike_cnt_60", "m1_eff_15", "m1_eff_240"):
            cand_list.append((mn, "1m_Micro", np.array([float(fd[mn]) for fd in m1_feats], dtype=float)))

        # 2a) Per-archetype Discovery Top-5 & Confirmation replication
        arch_top5: dict[str, Any] = {}
        arch_defs = (
            ("All_NeverWorked", lambda m: 1 if m["mfe_arch"] == "NeverWorked" else (0 if not m["is_loss"] else np.nan)),
            ("All_WorkedFailed", lambda m: 1 if m["mfe_arch"] == "WorkedThenFailed" else (0 if not m["is_loss"] else np.nan)),
            ("1D_Fast", lambda m: 1 if (not m["is_r3"] and m["dur_arch"] == "Fast") else (0 if (not m["is_r3"] and not m["is_loss"]) else np.nan)),
            ("1D_Mid", lambda m: 1 if (not m["is_r3"] and m["dur_arch"] == "Mid") else (0 if (not m["is_r3"] and not m["is_loss"]) else np.nan)),
            ("1D_Slow", lambda m: 1 if (not m["is_r3"] and m["dur_arch"] == "Slow") else (0 if (not m["is_r3"] and not m["is_loss"]) else np.nan)),
            ("R3_Fast", lambda m: 1 if (m["is_r3"] and m["dur_arch"] == "Fast") else (0 if (m["is_r3"] and not m["is_loss"]) else np.nan)),
            ("R3_Mid", lambda m: 1 if (m["is_r3"] and m["dur_arch"] == "Mid") else (0 if (m["is_r3"] and not m["is_loss"]) else np.nan)),
            ("R3_Slow", lambda m: 1 if (m["is_r3"] and m["dur_arch"] == "Slow") else (0 if (m["is_r3"] and not m["is_loss"]) else np.nan)),
        )
        for albl, afn in arch_defs:
            yb = np.array([afn(m) for m in tr_meta], dtype=float)
            crows = []
            for nm, fam, fv in cand_list:
                da_d = _signed_auc_delta(fv[m_disc], yb[m_disc])
                if da_d is None:
                    continue
                da_c = _signed_auc_delta(fv[m_conf], yb[m_conf])
                da_a = _signed_auc_delta(fv, yb)
                crows.append({
                    "name": nm, "family": fam,
                    "disc_dauc": round(da_d, 4),
                    "conf_dauc": None if da_c is None else round(da_c, 4),
                    "all_dauc": None if da_a is None else round(da_a, 4),
                    "same_sign_conf": (None if da_c is None else bool(da_d * da_c > 0.0)),
                })
            crows.sort(key=lambda r: abs(r["disc_dauc"]), reverse=True)
            top5 = crows[:5]
            rep_n = sum(1 for r in top5 if r["same_sign_conf"] is True)
            eval_n = sum(1 for r in top5 if r["same_sign_conf"] is not None)
            arch_top5[albl] = {"top5": top5, "rep_count": rep_n, "eval_count": eval_n}

        # 2b) Pre-registered 2D conditional state tables (Discovery vs Confirmation!)
        def _split_2d_table(sub_m: list[dict[str, Any]], cell_fn) -> dict[str, Any]:
            buckets: dict[str, dict[str, list[dict[str, Any]]]] = {}
            for m in sub_m:
                clbl = cell_fn(m)
                if clbl is None:
                    continue
                buckets.setdefault(clbl, {"all": [], "disc": [], "conf": []})
                buckets[clbl]["all"].append(m["t"])
                buckets[clbl]["disc" if m["is_disc"] else "conf"].append(m["t"])
            return {
                ck: {sk: _agg_subset_trades(sv) for sk, sv in sd.items()}
                for ck, sd in sorted(buckets.items())
            }

        m_1d = [m for m in tr_meta if not m["is_r3"]]
        m_r3 = [m for m in tr_meta if m["is_r3"]]
        tables_2d = {
            "1D_slpKp1_x_zLap12": _split_2d_table(m_1d, lambda m: (
                f"{'kp1_Alg' if m['d']*_lookup_causal(ts_1h_close, slp_1d_kp1, m['es'])>=0 else 'kp1_Opp'}"
                f"_x_{'zLap>=0' if _lookup_causal(ts_1h_close, z_lap12_k7, m['es'])>=0 else 'zLap<0'}"
            )),
            "1D_slpKp2_x_zLap12": _split_2d_table(m_1d, lambda m: (
                f"{'kp2_Alg' if m['d']*_lookup_causal(ts_1h_close, slp_1d_kp2, m['es'])>=0 else 'kp2_Opp'}"
                f"_x_{'zLap>=0' if _lookup_causal(ts_1h_close, z_lap12_k7, m['es'])>=0 else 'zLap<0'}"
            )),
            "1D_kp2Alg_posKp2_x_zLap12": _split_2d_table(m_1d, lambda m: (
                None if m["d"] * _lookup_causal(ts_1h_close, slp_1d_kp2, m["es"]) < 0 else (
                    f"{'pos>=0.85' if m['d']*_lookup_causal(ts_1h_close, pos_1d_kp2, m['es'])>=0.85 else 'pos<0.85'}"
                    f"_x_{'zLap>=0' if _lookup_causal(ts_1h_close, z_lap12_k7, m['es'])>=0 else 'zLap<0'}"
                )
            )),
            "4H_R3_slpKp1_x_posLap12": _split_2d_table(m_r3, lambda m: (
                f"{'kp1_Alg' if m['d']*_lookup_causal(ts_1h_close, slp_r3_kp1, m['es'])>=0 else 'kp1_Opp'}"
                f"_x_{'posLap<=0' if m['d']*_lookup_causal(ts_1h_close, pyr_pos_lap12, m['es'])<=0 else 'posLap>0'}"
            )),
            "4H_R3_slpKp1_x_AFSDiv": _split_2d_table(m_r3, lambda m: (
                f"{'kp1_Alg' if m['d']*_lookup_causal(ts_1h_close, slp_r3_kp1, m['es'])>=0 else 'kp1_Opp'}"
                f"_x_{'AFS_Opp' if m['d']*_lookup_causal(ts_1h_close, afs_div_turn_r3, m['es'])<0 else 'AFS_OK'}"
            )),
        }

        # 2c) Nonlinear Mutual Information & Quartile PF Spread (catch non-monotonic U-shape features!)
        nl_rows = []
        for nm, fam, fv in cand_list:
            fin = np.isfinite(fv) & np.isfinite(gross_y)
            if int(np.sum(fin)) < 80 or float(np.nanstd(fv[fin])) <= 1e-12:
                continue
            ic_lin = abs(float(spearmanr(fv[fin], gross_y[fin]).statistic))
            mi_v = float(mutual_info_regression(fv[fin].reshape(-1, 1), gross_y[fin], random_state=42)[0])
            # Quartile PF spread
            qs = np.nanpercentile(fv[fin], [25, 50, 75])
            q_pfs = []
            for qb in range(4):
                lo = -np.inf if qb == 0 else qs[qb - 1]
                hi = np.inf if qb == 3 else qs[qb]
                qt = [tr_meta[i]["t"] for i in range(n_tr) if np.isfinite(fv[i]) and (lo <= fv[i] < hi if qb < 3 else lo <= fv[i] <= hi)]
                q_pfs.append(_agg_subset_trades(qt)["pf"])
            q_spread = max(q_pfs) - min(q_pfs)
            nl_rows.append({
                "name": nm, "family": fam,
                "mi_gross": round(mi_v, 4),
                "abs_spearman_ic": round(ic_lin, 4),
                "q_pfs": [round(x, 2) for x in q_pfs],
                "q_pf_spread": round(float(q_spread), 2),
                "is_nonlinear_candidate": bool(mi_v >= 0.08 and ic_lin < 0.08),
            })
        nl_rows.sort(key=lambda r: r["mi_gross"], reverse=True)
        h2_out = {
            "archetype_top5": arch_top5,
            "tables_2d_disc_vs_conf": tables_2d,
            "nonlinear_top15_mi": nl_rows[:15],
            "nonlinear_hidden_count": int(sum(1 for r in nl_rows if r["is_nonlinear_candidate"])),
        }

        # --- H3a: Strictly Causal pyr_logrv_lap12 4x4 Plateau ---
        print("  [H3a] Running strictly causal z_lap12 4x4 plateau...")
        for zt in (-0.50, -0.25, 0.00, 0.25):
            for dm in (0.55, 0.65, 0.75, 0.85):
                trg = _combine(lap12_z_thr=zt, lap12_damp=dm)
                mg = exp220._grid_stats(trg, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
                sg = _summarize_subset(trg, use_60bps=False)
                h3a_grid.append({
                    "z_thresh": zt, "damp_mult": dm,
                    "pf": round(float(sg["pf"]), 2), "tot40": round(float(mg["tot40"]), 2),
                    "mdd": round(float(mg["mdd"]), 2), "calmar": round(float(mg["calmar"]), 2),
                    "b26_cal": round(float(mg["calmar_b26"]), 2),
                })

        # --- H3c: Joint 4x4 Plateau (lap12_damp x macro_overext_damp under R3 AFSHardVeto) ---
        print("  [H3c] Running joint lap12 x macro_overext 4x4 plateau...")
        for ld in (0.60, 0.70, 0.80, 1.00):
            for od in (0.65, 0.75, 0.85, 1.00):
                trg = _combine(lap12_z_thr=0.0, lap12_damp=ld, d1_state_sep=True, d1_overext_damp=od, r3_afs_veto=True)
                mg = exp220._grid_stats(trg, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
                sg = _summarize_subset(trg, use_60bps=False)
                h3c_grid.append({
                    "lap12_damp": ld, "macro_overext_damp": od,
                    "pf": round(float(sg["pf"]), 2), "tot40": round(float(mg["tot40"]), 2),
                    "mdd": round(float(mg["mdd"]), 2), "calmar": round(float(mg["calmar"]), 2),
                    "b26_cal": round(float(mg["calmar_b26"]), 2),
                })

    return {
        "df_1d": df_1d,
        "base_ctx": base_ctx,
        "z_lap12_k5": z_lap12_k5,
        "z_lap12_k7": z_lap12_k7,
        "trades": trades,
        "h1_taxonomy": h1_out,
        "h2_state_sep": h2_out,
        "h3a_grid": h3a_grid,
        "h3c_grid": h3c_grid,
    }


# ==============================================================================
# 2. MANDATORY INVARIANTS
# ==============================================================================

def _max_abs_diff_strict(a: np.ndarray, b: np.ndarray, sl: slice) -> float:
    x, y = a[sl], b[sl]
    fx, fy = np.isfinite(x), np.isfinite(y)
    if np.any(fx ^ fy):
        return float("inf")
    both = fx & fy
    return float(np.max(np.abs(x[both] - y[both]))) if np.any(both) else 0.0


def run_invariants_audit(df_1h: pd.DataFrame, df_1m: pd.DataFrame, core_ref: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    shock_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    shock_sec = int(shock_ts.timestamp())
    i_cut = int(np.searchsorted(pd.DatetimeIndex(df_1h.index), shock_ts, side="left"))
    sl_pre = slice(0, i_cut)

    df_1h_s = df_1h.copy()
    df_1h_s.loc[pd.DatetimeIndex(df_1h_s.index) >= shock_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_s = df_1m.copy()
    df_1m_s.loc[pd.DatetimeIndex(df_1m_s.index) >= shock_ts, ["open", "high", "low", "close"]] *= 1.45
    core_sh = run_cs26_core(df_1h_s, df_1m_s, include_full_analysis=False)

    zlap_caus = max(
        _max_abs_diff_strict(core_ref["z_lap12_k5"], core_sh["z_lap12_k5"], sl_pre),
        _max_abs_diff_strict(core_ref["z_lap12_k7"], core_sh["z_lap12_k7"], sl_pre),
    )
    strat_caus = 0.0
    for sn in core_ref["trades"]:
        ta = [t for t in core_ref["trades"][sn] if int(t["exit_sec"]) < shock_sec]
        tb = [t for t in core_sh["trades"][sn] if int(t["exit_sec"]) < shock_sec]
        assert len(ta) == len(tb), f"Causality count mismatch {sn}: {len(ta)} vs {len(tb)}"
        for a, b in zip(ta, tb):
            strat_caus = max(strat_caus, abs(a["weight"] - b["weight"]), abs(a["net_ret_40"] - b["net_ret_40"]))
    assert max(zlap_caus, strat_caus) == 0.0, f"Causality failed: zlap={zlap_caus}, strat={strat_caus}"

    p0 = float(df_1h["close"].iloc[0])
    df_1h_d = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_d = invert_ohlc_log_dual(df_1m, p0=p0)
    core_du = run_cs26_core(df_1h_d, df_1m_d, include_full_analysis=False)

    zlap_even_err = max(
        _max_abs_diff_strict(core_ref["z_lap12_k5"], core_du["z_lap12_k5"], slice(None)),
        _max_abs_diff_strict(core_ref["z_lap12_k7"], core_du["z_lap12_k7"], slice(None)),
    )
    assert zlap_even_err < 1e-10, f"z_lap12 dual err: {zlap_even_err}"

    strat_sym: dict[str, Any] = {}
    for sn in core_ref["trades"]:
        ta, tb = core_ref["trades"][sn], core_du["trades"][sn]
        assert len(ta) == len(tb), f"Dual count mismatch {sn}: {len(ta)} vs {len(tb)}"
        w_err, lp_err = 0.0, 0.0
        for a, b in zip(ta, tb):
            assert a["side"] != b["side"], f"Side did not flip in {sn}"
            w_err = max(w_err, abs(a["weight"] - b["weight"]))
            la = a["weight"] * math.log(a["p_ex"] / a["p_ent"]) * (1.0 if a["side"] == "long" else -1.0)
            lb = b["weight"] * math.log(b["p_ex"] / b["p_ent"]) * (1.0 if b["side"] == "long" else -1.0)
            lp_err = max(lp_err, abs(la - lb))
        assert w_err < 1e-10 and lp_err < 1e-10, f"Dual err in {sn}: w={w_err}, lp={lp_err}"
        strat_sym[sn] = {"n": len(ta), "exact_flip": True, "max_w_err": w_err, "max_log_pnl_err": lp_err}

    print(
        f"  [PASS] CS-26 Causality == 0.0 (zLap12={zlap_caus:.1e}, Strat={strat_caus:.1e}) | "
        f"Dual < 1e-10 (zLap12={zlap_even_err:.2e}, Strat {len(strat_sym)}/{len(strat_sym)}) in {time.time() - t0:.1f}s"
    )
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "z_lap12_causality_max_diff": zlap_caus,
        "strategy_causality_max_diff": strat_caus,
        "z_lap12_dual_even_max_err": zlap_even_err,
        "strategy_dual_symmetry": strat_sym,
        "all_invariants_passed": True,
    }


# ==============================================================================
# 3. PLOTTING (4 FIGURES, AUTO TEXT CONTRAST)
# ==============================================================================

def _plot_cs26_figures(core: dict[str, Any], raw_metrics: dict[str, Any], eq_map: dict[str, np.ndarray]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Fig 1: H1 Failure-Cause Taxonomy x k+0..k+4 Visibility (AUROC - 0.50)
    fig1, axes1 = plt.subplots(1, 2, figsize=(16.0, 5.8))
    obs_order = ["d*slope_mid", "d*pos", "box_chop", "sq_pct", "d*afs_slope", "afs_lead_norm", "z_rv_v2"]
    for ax, s_lbl in zip(axes1, ("4H_R3", "1D_C1S1")):
        h1 = core["h1_taxonomy"][s_lbl]
        kb = h1["base_k"]
        archs = ["Dur_Fast", "Dur_Mid", "Dur_Slow", "MFE_NeverWorked", "MFE_WorkedFailed"]
        row_lbls = []
        mat = []
        for al in archs:
            if al not in h1["delta_auc_by_archetype"]:
                continue
            for onm in obs_order:
                vrow = h1["delta_auc_by_archetype"][al][onm]
                if all(x is None for x in vrow):
                    continue
                # Keep representative informative rows (compact display: show best 2 observables per archetype? No, show NeverWorked & Dur_Fast/Mid/Slow for all 7 = clean matrix? Actually show 1D/R3 MFE + Dur via 2*7 or all key!)
                pass
        # Show clean compact 5 archetypes x 5 offsets for top-visibility observable matrix using abs max? Better: plot mean |ΔAUROC| across 7 obs vs exact signed matrix for 2 key splits (MFE_NeverWorked & MFE_WorkedFailed & Dur_Fast & Dur_Mid & Dur_Slow on 4 key obs: d*slope_mid, d*pos, box_chop, sq_pct)
        show_obs = ["d*slope_mid", "d*pos", "box_chop", "sq_pct"]
        for al in archs:
            for onm in show_obs:
                row_lbls.append(f"{al.replace('MFE_','').replace('Dur_','')} | {onm}")
                mat.append([np.nan if v is None else float(v) for v in h1["delta_auc_by_archetype"][al][onm]])
        mat_a = np.array(mat, dtype=float)
        im = ax.imshow(mat_a, cmap="RdBu_r", vmin=-0.30, vmax=0.30, aspect="auto")
        ax.set_xticks(np.arange(5))
        ax.set_xticklabels([f"k+{d}\n({EXTENDED_CASCADE_LADDER[kb+d]}h)" for d in range(5)])
        ax.set_yticks(np.arange(len(row_lbls)))
        ax.set_yticklabels(row_lbls, fontsize=6.9)
        for i in range(mat_a.shape[0]):
            for j in range(mat_a.shape[1]):
                val = mat_a[i, j]
                if np.isfinite(val):
                    tc = "white" if abs(val) > 0.16 else "#111111"
                    ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=6.4, color=tc)
        ax.set_title(f"{s_lbl}: 負け類型 × 上位スケール可視性 (AUROC−0.50)", fontweight="bold")
        fig1.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs26_h1_failure_taxonomy_scale_visibility.png", bbox_inches="tight")
    plt.close(fig1)

    # Fig 2: H2 2D State Separation Discovery (B2..B4) vs Confirmation (B5..B6)
    fig2, axes2 = plt.subplots(2, 2, figsize=(15.4, 8.6))
    t_specs = [
        ("1D_slpKp1_x_zLap12", "A. 1D: slp_k+1 (233h) × z_lap12_k7"),
        ("1D_slpKp2_x_zLap12", "B. 1D: slp_k+2 (377h) × z_lap12_k7"),
        ("1D_kp2Alg_posKp2_x_zLap12", "C. 1D (k+2順潮内): pos_k+2 × z_lap12_k7"),
        ("4H_R3_slpKp1_x_posLap12", "D. 4H R3: slp_k+1 (89h) × d*pyr_pos_lap12"),
    ]
    for ax, (tk, tttl) in zip(axes2.flat, t_specs):
        tbl = core["h2_state_sep"]["tables_2d_disc_vs_conf"][tk]
        cks = list(tbl.keys())
        xd = np.arange(len(cks))
        dpf = [min(tbl[c]["disc"]["pf"], 10.0) for c in cks]
        cpf = [min(tbl[c]["conf"]["pf"], 10.0) for c in cks]
        ax.bar(xd - 0.18, dpf, width=0.35, color="#2563eb", label="Discovery (B2..B4)")
        ax.bar(xd + 0.18, cpf, width=0.35, color="#dc2626", label="Confirmation (B5..B6)")
        for i, c in enumerate(cks):
            ax.text(i - 0.18, dpf[i] + 0.15, f"{tbl[c]['disc']['pf']:.1f}\n(n={tbl[c]['disc']['n']})", ha="center", va="bottom", fontsize=6.4, color="#1d4ed8")
            ax.text(i + 0.18, cpf[i] + 0.15, f"{tbl[c]['conf']['pf']:.1f}\n(n={tbl[c]['conf']['n']})", ha="center", va="bottom", fontsize=6.4, color="#991b1b")
        ax.axhline(1.0, color="black", ls="--", lw=0.8)
        ax.set_xticks(xd); ax.set_xticklabels(cks, rotation=10, fontsize=7.6)
        ax.set_ylabel("Profit Factor (表示上限 10.0)")
        ax.set_title(tttl, fontweight="bold")
        ax.set_ylim(0.0, max(max(dpf + cpf, default=3.0) + 1.8, 4.0))
        ax.legend(loc="upper right", fontsize=7.2); ax.grid(axis="y", alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs26_h2_2d_state_separation_disc_vs_conf.png", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: H3a & H3c 4x4 Plateaus + Ablation Frontier (auto text contrast!)
    fig3, (ax3a, ax3b, ax3c) = plt.subplots(1, 3, figsize=(17.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.1]})
    for ax, grid, rk, ck, ttl in (
        (ax3a, core["h3a_grid"], "z_thresh", "damp_mult", "A. H3a CausalLap12 4x4 (Cal / B26)"),
        (ax3b, core["h3c_grid"], "lap12_damp", "macro_overext_damp", "B. H3c Joint Lap12×Overext 4x4"),
    ):
        rs = sorted({r[rk] for r in grid})
        cs = sorted({r[ck] for r in grid})
        mat = np.zeros((len(rs), len(cs)))
        txt = [["" for _ in cs] for _ in rs]
        for r in grid:
            i, j = rs.index(r[rk]), cs.index(r[ck])
            mat[i, j] = r["b26_cal"]
            txt[i][j] = f"Cal {r['calmar']:.2f}\nB26 {r['b26_cal']:.2f}\nPF {r['pf']:.2f}"
        vmin, vmax = float(np.min(mat)), float(np.max(mat))
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(np.arange(len(cs))); ax.set_xticklabels([f"{ck[:5]}={v:.2f}" for v in cs])
        ax.set_yticks(np.arange(len(rs))); ax.set_yticklabels([f"{rk[:5]}={v:.2f}" for v in rs])
        for i in range(len(rs)):
            for j in range(len(cs)):
                nv = (mat[i, j] - vmin) / max(vmax - vmin, 1e-9)
                ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=6.7, color=("white" if nv > 0.58 else "#111111"))
        ax.set_title(ttl, fontweight="bold")
        fig3.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    for sk in ("CS22_E4_Combo_M1ChopDamper", "CS26_S1_CausalLap12Damp", "CS26_S2_1D_StateSepDamp", "CS26_S3_R3_StateSepDamp", "CS26_C1_Lap12_Plus_R3AFS", "CS26_C2_Surgical_Full", "CS26_C3_Lap12_R3AFS_ShearRescue", "CS26_C4_Lap12_R3AFS_AsymShear", "CS26_C5_StateSep_Only_S2S3"):
        rm = raw_metrics[sk]
        col = "#7f7f7f" if sk.startswith("CS22") else ("#2563eb" if "_S" in sk else "#d62728")
        ax3c.scatter(rm["mtm_calmar"], rm["b26_oos"]["calmar"], color=col, s=72)
        ax3c.annotate(sk.replace("CS26_", "").replace("CS22_", "")[:16], (rm["mtm_calmar"], rm["b26_oos"]["calmar"]), fontsize=6.3, xytext=(4, 3), textcoords="offset points")
    e4 = raw_metrics["CS22_E4_Combo_M1ChopDamper"]
    ax3c.axvline(e4["mtm_calmar"], color="red", ls="--", lw=0.8)
    ax3c.axhline(e4["b26_oos"]["calmar"], color="red", ls="--", lw=0.8)
    ax3c.set_xlabel("Full 75M Calmar"); ax3c.set_ylabel("B26 OOS Calmar")
    ax3c.set_title("C. H3b アブレーションフロンティア", fontweight="bold"); ax3c.grid(alpha=0.25)
    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs26_h3_causal_lap12_and_joint_plateaus.png", bbox_inches="tight")
    plt.close(fig3)

    # Fig 4: 1m MTM Equity Curves & B1..B6 Block Comparison
    fig4, (ax4a, ax4b) = plt.subplots(2, 1, figsize=(14.4, 8.2), gridspec_kw={"height_ratios": [1.35, 1.0]})
    dt_idx = pd.to_datetime(core["base_ctx"]["ts_1m_sec"], unit="s", utc=True)
    sl = slice(None, None, 240)
    for sk, lb, col, ls in (
        ("CS22_E4_Combo_M1ChopDamper", "CS22_E4 (基準)", "#6b7280", "--"),
        ("CS26_S1_CausalLap12Damp", "S1 CausalLap12", "#2563eb", "-"),
        ("CS26_C1_Lap12_Plus_R3AFS", "C1 Lap12+R3AFS", "#16a34a", "-"),
        ("CS26_C2_Surgical_Full", "C2 Surgical Full", "#d62728", "-"),
        ("CS26_C3_Lap12_R3AFS_ShearRescue", "C3 +ShearRescue", "#9467bd", "-."),
        ("CS23_Pure0_E4_M1Chop", "Pure0 基準", "#f59e0b", ":"),
        ("CS26_P2_Pure0_Surgical_Full", "Pure0 +Surgical", "#0f766e", "-"),
    ):
        rm = raw_metrics[sk]
        ax4a.plot(dt_idx[sl], eq_map[sk][sl], color=col, ls=ls, lw=1.65, label=f"{lb} (Tot {rm['full_40bps']['tot']:+.1f}%, Cal {rm['mtm_calmar']:.2f}, B26 {rm['b26_oos']['calmar']:.2f})")
    ax4a.axvline(pd.Timestamp("2022-01-01 00:00:00+00:00"), color="black", ls=":", lw=1.0)
    ax4a.set_ylabel("1m MTM Net (%)")
    ax4a.set_title("A. 1m MTM 累積エクイティ比較（CS22_E4 / CS-26 外科的統合 / Pure0 転移）", fontweight="bold")
    ax4a.legend(loc="upper left", ncol=2, fontsize=7.2, frameon=True, facecolor="white"); ax4a.grid(alpha=0.25)

    blks = ["B1", "B2", "B3", "B4", "B5", "B6"]
    xb = np.arange(len(blks))
    cmp_keys = [
        ("CS22_E4_Combo_M1ChopDamper", "E4", "#6b7280"),
        ("CS26_S1_CausalLap12Damp", "S1", "#2563eb"),
        ("CS26_C2_Surgical_Full", "C2", "#d62728"),
        ("CS26_C3_Lap12_R3AFS_ShearRescue", "C3", "#9467bd"),
        ("CS26_P2_Pure0_Surgical_Full", "P2", "#0f766e"),
    ]
    w_bar = 0.16
    for idx_k, (sk, lb, col) in enumerate(cmp_keys):
        vals = [raw_metrics[sk]["block_mtm_pct"][b] for b in blks]
        ax4b.bar(xb + (idx_k - 2) * w_bar, vals, width=w_bar, color=col, label=lb)
    ax4b.axhline(0.0, color="black", lw=0.8)
    ax4b.set_xticks(xb); ax4b.set_xticklabels(blks)
    ax4b.set_ylabel("ブロック別 1m MTM (%)")
    ax4b.set_title("B. B1..B6 ウォークフォワードブロック別損益比較（B4 改善・全ブロック安定性）", fontweight="bold")
    ax4b.legend(loc="upper right", ncol=5, fontsize=7.6); ax4b.grid(axis="y", alpha=0.25)
    fig4.tight_layout()
    fig4.savefig(PLOTS_DIR / "obs_cs26_h3_equity_and_block_comparison.png", bbox_inches="tight")
    plt.close(fig4)


# ==============================================================================
# 4. MAIN
# ==============================================================================

def main() -> None:
    t0 = time.time()
    print("[CS-26] Loading strictly sealed BTCUSD Dev Universe...")
    df_1h, df_1m = load_sealed_wf_universe()
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    print("[CS-26] Running core suite (H1..H3)...")
    core = run_cs26_core(df_1h, df_1m, include_full_analysis=True)

    print("[CS-26] Running mandatory causality & dual log-symmetry invariants...")
    inv = run_invariants_audit(df_1h, df_1m, core)

    print("[CS-26] Scoring all strategies on exact 1m MTM...")
    ts_1m_sec = core["base_ctx"]["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    d_idx = core["df_1d"].index
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
    i_b2_1m = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))
    purge_sec = int(WF_DEFAULT_PURGE_HOURS) * 3600
    block_bounds = [
        {
            "id": b_id, "start": s_str, "end": e_str,
            "s_sec": int((pd.Timestamp(f"{s_str} 00:00:00+00:00") - epoch).total_seconds()),
            "e_sec": int((pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1) - epoch).total_seconds()),
        }
        for b_id, s_str, e_str in WF_DEV_BLOCKS
    ]

    raw_metrics: dict[str, Any] = {}
    eq_map: dict[str, np.ndarray] = {}
    max_align_err = 0.0
    for sn, tr_l in core["trades"].items():
        eq, mdd, _pk, term_mtm_adj, d_ret_ser = _build_1m_mtm_and_daily(tr_l, ts_1m_sec, c_1m, d_idx)
        eq_map[sn] = eq
        s40 = _summarize_subset(tr_l, use_60bps=False)
        s60 = _summarize_subset(tr_l, use_60bps=True)
        exact_sum_pct = float(sum(float(t["net_ret_40"]) * 100.0 for t in tr_l))
        max_align_err = max(max_align_err, abs(float(term_mtm_adj) - exact_sum_pct))
        cal = float(s40["tot"]) / max(abs(float(mdd)), 1e-6) if mdd < 0.0 else 0.0
        pv = _stationary_bootstrap_pvalue(d_ret_ser.to_numpy(dtype=float))

        b_eq: dict[str, float] = {}
        b_pos = 0
        for bb in block_bounds:
            bid = bb["id"][:2]
            b_eq[bid] = round(float(d_ret_ser.loc[bb["start"] : bb["end"]].sum()), 4)
            p_tr = [t for t in tr_l if (bb["s_sec"] + purge_sec) <= int(t["entry_sec"]) < bb["e_sec"] and int(t["exit_sec"]) <= bb["e_sec"]]
            if p_tr and float(sum(float(t["net_ret_40"]) for t in p_tr)) > 0.0:
                b_pos += 1

        mb = exp220._grid_stats(tr_l, ts_1m_sec, c_1m, d_idx, i_b2_1m)
        s_b26 = _summarize_subset([t for t in tr_l if int(t["entry_sec"]) >= b2_sec], use_60bps=False)
        raw_metrics[sn] = {
            "full_40bps": s40, "full_60bps": s60,
            "mtm_mdd": round(float(mdd), 4), "mtm_calmar": round(float(cal), 4),
            "block_mtm_pct": b_eq, "purg_pos_blocks": b_pos, "p_value": round(float(pv), 4),
            "b26_oos": {
                "n": s_b26["n"], "wr": round(float(s_b26["wr"]), 2), "pf": round(float(s_b26["pf"]), 2),
                "tot40": round(float(s_b26["tot"]), 2), "mdd": round(float(mb["mdd_b26"]), 2),
                "calmar": round(float(mb["calmar_b26"]), 4),
            },
        }
        print(
            f"  {sn:32s} N={s40['n']:3d} WR={s40['wr']:4.1f}% PF={s40['pf']:4.2f} "
            f"Tot40={s40['tot']:+7.2f}% DD={mdd:+6.2f}% Cal={cal:4.2f} "
            f"B4={b_eq['B4']:+6.2f}% B26Cal={mb['calmar_b26']:4.2f} Purg={b_pos}/6 p={pv:.4f}"
        )

    assert max_align_err < 1e-4, f"1m MTM alignment failed: {max_align_err}"
    inv["max_1m_mtm_align_err"] = float(max_align_err)

    print("[CS-26] Generating 4 plots...")
    _plot_cs26_figures(core, raw_metrics, eq_map)

    e4_cal = raw_metrics["CS22_E4_Combo_M1ChopDamper"]["mtm_calmar"]
    e4_b26 = raw_metrics["CS22_E4_Combo_M1ChopDamper"]["b26_oos"]["calmar"]
    h3a_beats_cal = sum(1 for r in core["h3a_grid"] if r["calmar"] > e4_cal)
    h3a_beats_b26 = sum(1 for r in core["h3a_grid"] if r["b26_cal"] > e4_b26)
    h3a_beats_both = sum(1 for r in core["h3a_grid"] if r["calmar"] > e4_cal and r["b26_cal"] > e4_b26)
    h3c_beats_both = sum(1 for r in core["h3c_grid"] if r["calmar"] > e4_cal and r["b26_cal"] > e4_b26)

    payload = _clean_json({
        "issue": 232,
        "experiment_id": "CS-26",
        "holdout_sealed_after": str(HOLDOUT_START),
        "dataset": {
            "n_1h": len(df_1h), "n_1m": len(df_1m),
            "start_1h": str(df_1h.index.min()), "end_1h": str(df_1h.index.max()),
        },
        "invariants": inv,
        "strategies": raw_metrics,
        "h1_failure_taxonomy": core["h1_taxonomy"],
        "h2_conditional_state_separation": core["h2_state_sep"],
        "h3a_causal_lap12_plateau": {
            "grid": core["h3a_grid"],
            "beats_cal": h3a_beats_cal,
            "beats_b26": h3a_beats_b26,
            "beats_both": h3a_beats_both,
        },
        "h3c_joint_plateau": {
            "grid": core["h3c_grid"],
            "beats_both": h3c_beats_both,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    })
    out_json = EXP_DIR / "metrics.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[CS-26] DONE in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
