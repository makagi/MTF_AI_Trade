#!/usr/bin/env python3
"""CS-28 (#236): Situation Pyramid Fast=S3_Exhaust Surgical Audit.

Audits CS-27's striking finding (`Fast = S3_Exhaust`: all 4 cells PF < 1.0,
96/220 = 43.6% of CS22_E4 B26 trades) for period consistency (Disc -> Conf),
sleeve decomposition, orthogonality to `z_lap12` and `band_macro_box_in` Q2,
real BTCUSD 1H chart anatomy, 15-strategy 1m MTM integration, two 4x4 plateaus
(`E4+FastS3`, `C1+FastS3`), and Zero-32f (`Pure0`) transfer.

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
import matplotlib.dates as mdates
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
    WF_DEFAULT_PURGE_HOURS,
    WF_DEV_BLOCKS,
)
from src.mtf_bb_field import invert_ohlc_log_dual
from src.scale_relative import (
    EXTENDED_CASCADE_LADDER,
    EXTENDED_FOCAL_INDICES,
    FIVE_STATE_NAMES,
    TARGET_SPECIALIZED_FAMILIES,
    _expanding_causal_z,
    build_scale_covariant_targets,
    build_scale_relative_stencil,
    classify_scale_k_situation,
    compute_causal_afs_price_divergence,
    compute_scale_ladder_pyramid,
    compute_scale_ladder_state,
    compute_situation_pyramid,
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


exp171 = _load_mod("exp171_cs28", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp181 = _load_mod("exp181_cs28", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs28", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs28", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs28", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs28", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp214 = _load_mod("exp214_cs28", "03_KNOWLEDGE/experiments/214-cs17-sleeve-matched-scale-and-mor212-structure/run.py")
exp216 = _load_mod("exp216_cs28", "03_KNOWLEDGE/experiments/216-cs18-hocap-coil-frontier-and-universal-i4v2/run.py")
exp220 = _load_mod("exp220_cs28", "03_KNOWLEDGE/experiments/220-cs20-mor212h2-ix-s2box-i2rv/run.py")
exp222 = _load_mod("exp222_cs28", "03_KNOWLEDGE/experiments/222-cs21-r3-ixcap-s2box-and-s1vol/run.py")
exp224 = _load_mod("exp224_cs28", "03_KNOWLEDGE/experiments/224-cs22-1m-microstructure-utility/run.py")

STATE_NAMES: tuple[str, ...] = tuple(FIVE_STATE_NAMES)
SHORT_STATES: tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5")
S3_NAME = "S3_Exhaust"

load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
to_unix_sec = exp171.to_unix_sec
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
_lookup_causal = exp216._lookup_causal
_clean_json = exp216._clean_json


def _safe_nanmean_rows(mat: np.ndarray) -> np.ndarray:
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    s = np.sum(np.where(fin, mat, 0.0), axis=1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def _compute_fast_s3_margin(sit_pyr: dict[str, Any]) -> np.ndarray:
    """Strictly causal, strictly EVEN margin: fast_S3(t) - max_{c != S3} fast_c(t)."""
    f_s3 = np.asarray(sit_pyr["channels"][S3_NAME]["fast"], dtype=float)
    other_cols = [
        np.asarray(sit_pyr["channels"][sn]["fast"], dtype=float)
        for sn in STATE_NAMES
        if sn != S3_NAME
    ]
    mat_other = np.column_stack(other_cols)
    all_fin = np.isfinite(f_s3) & np.all(np.isfinite(mat_other), axis=1)
    safe_other = np.where(all_fin[:, None], mat_other, -1e9)
    max_other = np.max(safe_other, axis=1)
    return np.where(all_fin, f_s3 - max_other, np.nan)


def _agg_subset(lst: list[dict[str, Any]]) -> dict[str, Any]:
    if not lst:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "tot40": 0.0, "avg_bps": 0.0}
    s = _summarize_subset(lst, use_60bps=False)
    n = int(s["n"])
    tot = float(s["tot"])
    avg_bps = (tot / n) * 100.0 if n > 0 else 0.0
    return {
        "n": n,
        "wr": round(float(s["wr"]), 2),
        "pf": round(float(s["pf"]), 2),
        "tot40": round(tot, 2),
        "avg_bps": round(avg_bps, 1),
    }


def _block_of_sec(es: int) -> str:
    ts_e = pd.Timestamp(int(es), unit="s", tz="UTC")
    for bname, bs, be in WF_DEV_BLOCKS:
        if pd.Timestamp(bs, tz="UTC") <= ts_e <= pd.Timestamp(be, tz="UTC") + pd.Timedelta(hours=23):
            return bname[:2]
    return "B6"


def _sleeve_of_trade(t: dict[str, Any]) -> str:
    r = str(t.get("reason", ""))
    if r.startswith("R3:"):
        return "4H_R3"
    if r.startswith("C1:") or "C1" in r:
        return "1D_C1"
    if r.startswith("S1:") or "S1" in r:
        return "1D_S1"
    return "OTHER"


# ==============================================================================
# 1. CORE CS-28 SUITE
# ==============================================================================

def run_cs28_core(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_full_analysis: bool = True,
) -> dict[str, Any]:
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    n_1h = len(df_1h)
    ts_1h_open = to_unix_sec(pd.DatetimeIndex(df_1h.index))
    ts_1h_close = ts_1h_open + 3600

    # Extended ladder, stencils, targets, universal OOS audits on ALL 9 focal scales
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
        train_ks=EXTENDED_FOCAL_INDICES, test_ks=EXTENDED_FOCAL_INDICES, families=TARGET_SPECIALIZED_FAMILIES["I4"],
        fold_bounds=q_bounds, scale_reg_by_pool=True,
    )
    pred_rv_v2 = {k: i2_v2_audit["per_scale"][k]["oos_preds"] for k in EXTENDED_FOCAL_INDICES}
    z_rv_v2 = {k: _expanding_causal_z(pred_rv_v2[k], min_samples=720, clip_abs=3.0) for k in EXTENDED_FOCAL_INDICES}
    z_eff = {k: _expanding_causal_z(i5_audit["per_scale"][k]["oos_preds"], min_samples=720, clip_abs=3.0) for k in EXTENDED_FOCAL_INDICES}

    # Causally-calibrated 5-state spectrum across all 9 focal scales & Situation Pyramid
    sit_cal: dict[int, dict[str, np.ndarray]] = {}
    for k in EXTENDED_FOCAL_INDICES:
        S_k = EXTENDED_CASCADE_LADDER[k]
        ps = {
            "I2": pred_rv_v2[k],
            "I4_exhaust": i4_exh_audit["per_scale"][k]["oos_preds"],
            "I5": i5_audit["per_scale"][k]["oos_preds"],
        }
        sit_cal[k] = classify_scale_k_situation(
            stencils_base[k], ps, ladder["scales"][S_k]["sigma"],
            calibrate_causal=True, min_calib_samples=720,
        )
    sit_pyr = compute_situation_pyramid(ladder, sit_cal, focal_ks=EXTENDED_FOCAL_INDICES)
    fast_s3_margin = _compute_fast_s3_margin(sit_pyr)

    # Situation Pyramid M3 box signals (for CS28_F3_E4_FastS3Damp_Plus_M3)
    z_sit_macro_s2 = _expanding_causal_z(sit_pyr["channels"]["S2_MacroBox"]["macro"], min_samples=720, clip_abs=3.0)
    z_sit_root_s2 = _expanding_causal_z(sit_pyr["channels"]["S2_MacroBox"]["root"], min_samples=720, clip_abs=3.0)
    sit_shear_s2 = sit_pyr["channels"]["S2_MacroBox"]["shear"]

    # Price pyramid (for CS26_C3 / C4 shear signals)
    pyr_ch = {
        "z_rv": z_rv_v2,
        "z_eff": z_eff,
        "slope_mid": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["slope_mid"] for k in EXTENDED_FOCAL_INDICES},
        "pos": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["pos"] for k in EXTENDED_FOCAL_INDICES},
        "afs": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["afs"] for k in EXTENDED_FOCAL_INDICES},
        "box_chop": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["box_chop"] for k in EXTENDED_FOCAL_INDICES},
    }
    pyr_9 = compute_scale_ladder_pyramid(ladder, pyr_ch, focal_ks=EXTENDED_FOCAL_INDICES)
    pyr_slp_macro = pyr_9["slope_mid"]["macro"]
    pyr_slp_fast = pyr_9["slope_mid"]["fast"]
    pyr_slp_shear = pyr_9["slope_mid"]["shear"]

    # Strictly causal expanding-Z pyr_logrv_lap12 (from CS-26)
    j_lap12 = stencils_f6[5]["even_names"].index("pyr_logrv_lap12")
    z_lap12_k5 = _expanding_causal_z(stencils_f6[5]["even_mat"][:, j_lap12], min_samples=720, clip_abs=3.0)
    z_lap12_k7 = _expanding_causal_z(stencils_f6[7]["even_mat"][:, j_lap12], min_samples=720, clip_abs=3.0)

    # band_macro_box_in (H1 diagnostic only)
    j_box_in = stencils_base[5]["even_names"].index("band_macro_box_in")
    box_in_k5 = stencils_base[5]["even_mat"][:, j_box_in]
    box_in_k7 = stencils_base[7]["even_mat"][:, j_box_in]

    # R3 AFS divergence (k in {4, 5})
    afs_div_r3_parts = []
    for k in (4, 5):
        Sk = EXTENDED_CASCADE_LADDER[k]
        sd = ladder["scales"][Sk]
        dv = compute_causal_afs_price_divergence(
            ladder["lh"], ladder["ll"], ladder["lc"],
            sd["afs"], sd["afs_slope"], sd["afs_curv"],
            sd["pos"], sd["slope_mid"], sd["curv_mid"], sd["sigma"], Sk,
        )
        afs_div_r3_parts.append(dv["div_reg_turn_signed"])
    afs_div_turn_r3 = _safe_nanmean_rows(np.column_stack(afs_div_r3_parts))

    # CS-22 / Pure0 base context & sleeves (exact parity)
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

    # Exact Pure0 helpers (from CS-26 exp232)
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

    # Pre-simulate base sleeves ONCE (reused across all 15 strategies + 32 plateau cells)
    tr_c1_base, tr_s1_base, _ = exp224._sim_1d_sleeves_m1_exit(df_1d, base_ctx, m1_arrs, w_har_1d, "none")
    tr_r3_p2_dyn, _ = exp224._sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_weight_fixed, _r3_trail_dyn_i2i5, "none")
    tr_r3_v2s_base, _ = exp224._sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_v2s_w, _r3_v2s_k, "none")

    c1_std = _scale_1d_fixed_mc(tr_c1_base, extra_vol="none")
    s1_std = _scale_1d_fixed_mc(tr_s1_base, extra_vol="har_rv")
    c1_p0 = _scale_1d_v2_whip(tr_c1_base, vol_src=None)
    s1_p0 = _scale_1d_v2_whip(tr_s1_base, vol_src=b78["z_i2_rv"])

    def _apply_cs28_sleeve(
        tr_list: list[dict[str, Any]],
        is_r3: bool = False,
        d_chop: float = 0.35,
        lap12_damp: float | None = None,
        r3_afs_veto: bool = False,
        pyr_mode: str = "none",  # none | veto_shear_rescue | asym_shear
        sit_m3_box: tuple[float, float] | None = None,
        fast_s3_mode: str = "none",  # none | damp | veto
        fast_s3_thr: float = 0.0,
        fast_s3_damp: float = 0.55,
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
        if fast_s3_mode == "veto":
            nk = []
            for t in kept:
                fm = _lookup_causal(ts_1h_close, fast_s3_margin, int(t["entry_sec"]))
                if not (np.isfinite(fm) and fm > float(fast_s3_thr)):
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
            if lap12_damp is not None:
                zl = _lookup_causal(ts_1h_close, z_lap12_k5 if is_r3 else z_lap12_k7, es)
                if np.isfinite(zl) and zl < 0.0:
                    mult *= float(lap12_damp)
            if pyr_mode == "asym_shear":
                pm = float(d_val) * _lookup_causal(ts_1h_close, pyr_slp_macro, es)
                psh = float(d_val) * _lookup_causal(ts_1h_close, pyr_slp_shear, es)
                if pm > 0.0 and psh >= 0.0:
                    mult *= 1.0 + 0.12 * math.tanh(pm)
                elif pm <= 0.0 and psh < 0.0:
                    mult *= 0.70
            if sit_m3_box is not None:
                db_z, dm = sit_m3_box
                zm2 = _lookup_causal(ts_1h_close, z_sit_macro_s2, es)
                zr2 = _lookup_causal(ts_1h_close, z_sit_root_s2, es)
                sh2 = _lookup_causal(ts_1h_close, sit_shear_s2, es)
                if np.isfinite(zm2) and np.isfinite(sh2) and zm2 > 0.0 and sh2 < 0.0:
                    mult *= 1.15
                elif np.isfinite(zr2) and np.isfinite(sh2) and zr2 > float(db_z) and sh2 >= 0.0:
                    mult *= float(dm)
            if fast_s3_mode == "damp":
                fm = _lookup_causal(ts_1h_close, fast_s3_margin, es)
                if np.isfinite(fm) and fm > float(fast_s3_thr):
                    mult *= float(fast_s3_damp)
            return float(np.clip(mult, 0.25, 1.45))

        return exp196.scale_trades_by_entry_sec(kept, _fn)

    def _combine(
        pure0: bool = False,
        d_chop: float = 0.35,
        lap12_damp: float | None = None,
        r3_afs_veto: bool = False,
        pyr_mode: str = "none",
        sit_m3_box: tuple[float, float] | None = None,
        fast_s3_mode: str = "none",
        fast_s3_thr: float = 0.0,
        fast_s3_damp: float = 0.55,
    ) -> list[dict[str, Any]]:
        c1_v = c1_p0 if pure0 else c1_std
        s1_v = s1_p0 if pure0 else s1_std
        r3_v = tr_r3_v2s_base if pure0 else tr_r3_p2_dyn
        return exp181._combine_weighted_sleeves([
            ("C1", _apply_cs28_sleeve(c1_v, False, d_chop, lap12_damp, False, pyr_mode, sit_m3_box, fast_s3_mode, fast_s3_thr, fast_s3_damp), 0.40),
            ("S1", _apply_cs28_sleeve(s1_v, False, d_chop, lap12_damp, False, pyr_mode, sit_m3_box, fast_s3_mode, fast_s3_thr, fast_s3_damp), 0.35),
            ("R3", _apply_cs28_sleeve(r3_v, True, d_chop, lap12_damp, r3_afs_veto, pyr_mode, sit_m3_box, fast_s3_mode, fast_s3_thr, fast_s3_damp), 0.25),
        ])

    # All 15 strategies (6 benchmarks + 9 CS-28 controls)
    trades: dict[str, list[dict[str, Any]]] = {
        # 6 Benchmarks
        "CS22_E4_Combo_M1ChopDamper": _combine(),
        "CS26_C1_Lap12_Plus_R3AFS": _combine(lap12_damp=0.65, r3_afs_veto=True),
        "CS26_C4_Lap12_R3AFS_AsymShear": _combine(lap12_damp=0.65, r3_afs_veto=True, pyr_mode="asym_shear"),
        "CS26_C3_Lap12_R3AFS_ShearRescue": _combine(lap12_damp=0.65, r3_afs_veto=True, pyr_mode="veto_shear_rescue"),
        "CS23_Pure0_E4_M1Chop": _combine(pure0=True),
        "CS26_P1_Pure0_CausalLap12": _combine(pure0=True, lap12_damp=0.65),
        # E4 + Fast=S3 controls
        "CS28_F1_E4_FastS3SoftDamp": _combine(fast_s3_mode="damp", fast_s3_thr=0.0, fast_s3_damp=0.55),
        "CS28_F2_E4_FastS3HardVeto": _combine(fast_s3_mode="veto", fast_s3_thr=0.0),
        "CS28_F3_E4_FastS3Damp_Plus_M3": _combine(sit_m3_box=(0.5, 0.65), fast_s3_mode="damp", fast_s3_thr=0.0, fast_s3_damp=0.55),
        # CS-26 frontier + Fast=S3 controls
        "CS28_C1_Plus_FastS3Damp": _combine(lap12_damp=0.65, r3_afs_veto=True, fast_s3_mode="damp", fast_s3_thr=0.0, fast_s3_damp=0.55),
        "CS28_C1_Plus_FastS3Veto": _combine(lap12_damp=0.65, r3_afs_veto=True, fast_s3_mode="veto", fast_s3_thr=0.0),
        "CS28_C4_Plus_FastS3Damp": _combine(lap12_damp=0.65, r3_afs_veto=True, pyr_mode="asym_shear", fast_s3_mode="damp", fast_s3_thr=0.0, fast_s3_damp=0.55),
        "CS28_C3_Plus_FastS3Damp": _combine(lap12_damp=0.65, r3_afs_veto=True, pyr_mode="veto_shear_rescue", fast_s3_mode="damp", fast_s3_thr=0.0, fast_s3_damp=0.55),
        # Zero-32f Pure0 transfer
        "CS28_P1_Pure0_FastS3Damp": _combine(pure0=True, fast_s3_mode="damp", fast_s3_thr=0.0, fast_s3_damp=0.55),
        "CS28_P2_Pure0_Lap12_Plus_FastS3Damp": _combine(pure0=True, lap12_damp=0.65, fast_s3_mode="damp", fast_s3_thr=0.0, fast_s3_damp=0.55),
    }

    h1_out: dict[str, Any] = {}
    h2_cases: dict[str, Any] = {}
    h3a_grid: list[dict[str, Any]] = []
    h3b_grid: list[dict[str, Any]] = []

    if include_full_analysis:
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2_1m = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))
        dom_f = sit_pyr["dominant_fast"]
        dom_m = sit_pyr["dominant_macro"]

        def _annotate(tr_book: list[dict[str, Any]]) -> list[dict[str, Any]]:
            rows = []
            for t in tr_book:
                es = int(t["entry_sec"])
                ii = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
                is_r3 = str(t.get("reason", "")).startswith("R3:")
                dfi = int(dom_f[ii]) if ii >= 0 else -1
                dmi = int(dom_m[ii]) if ii >= 0 else -1
                fm = float(fast_s3_margin[ii]) if ii >= 0 else float("nan")
                zl = float((z_lap12_k5 if is_r3 else z_lap12_k7)[ii]) if ii >= 0 else float("nan")
                bi = float((box_in_k5 if is_r3 else box_in_k7)[ii]) if ii >= 0 else float("nan")
                rows.append({
                    "t": t,
                    "blk": _block_of_sec(es),
                    "slv": _sleeve_of_trade(t),
                    "dom_f": dfi,
                    "dom_m": dmi,
                    "is_fast_s3": (dfi == 2),
                    "is_f_s1_m_s3": (dfi == 0 and dmi == 2),
                    "fast_s3_margin": fm,
                    "z_lap12": zl,
                    "box_in": bi,
                    "entry_idx": ii,
                })
            return rows

        ann_e4 = _annotate(trades["CS22_E4_Combo_M1ChopDamper"])
        ann_c1 = _annotate(trades["CS26_C1_Lap12_Plus_R3AFS"])

        # --- H1: Period, Sleeve & Orthogonality Dissection ---
        print("  [H1] Dissecting Fast=S3 across periods, sleeves, z_lap12 & band_macro_box_in...")
        period_defs = [
            ("B1", lambda r: r["blk"] == "B1"),
            ("Disc_B2_B4", lambda r: r["blk"] in ("B2", "B3", "B4")),
            ("Conf_B5_B6", lambda r: r["blk"] in ("B5", "B6")),
            ("B26", lambda r: r["blk"] in ("B2", "B3", "B4", "B5", "B6")),
            ("Full_B1_B6", lambda r: True),
            ("B2", lambda r: r["blk"] == "B2"),
            ("B3", lambda r: r["blk"] == "B3"),
            ("B4", lambda r: r["blk"] == "B4"),
            ("B5", lambda r: r["blk"] == "B5"),
            ("B6", lambda r: r["blk"] == "B6"),
        ]
        by_period: dict[str, list[dict[str, Any]]] = {}
        for bname, ann in (("CS22_E4", ann_e4), ("CS26_C1", ann_c1)):
            pr_rows = []
            for p_lbl, p_fn in period_defs:
                sub = [r for r in ann if p_fn(r)]
                valid = [r for r in sub if r["dom_f"] >= 0]
                s3_tr = [r["t"] for r in valid if r["is_fast_s3"]]
                ns3_tr = [r["t"] for r in valid if not r["is_fast_s3"]]
                na_tr = [r["t"] for r in sub if r["dom_f"] < 0]
                a_s3 = _agg_subset(s3_tr)
                a_ns3 = _agg_subset(ns3_tr)
                pr_rows.append({
                    "period": p_lbl,
                    "n_valid": len(valid),
                    "n_warmup": len(na_tr),
                    "s3_share_pct": round(100.0 * len(s3_tr) / max(len(valid), 1), 1),
                    "fast_s3": a_s3,
                    "fast_not_s3": a_ns3,
                    "pf_gap_ns3_minus_s3": round(a_ns3["pf"] - a_s3["pf"], 2),
                })
            by_period[bname] = pr_rows

        by_sleeve: dict[str, list[dict[str, Any]]] = {}
        for bname, ann in (("CS22_E4_B26", [r for r in ann_e4 if r["blk"] != "B1"]),
                           ("CS22_E4_Full", ann_e4),
                           ("CS26_C1_B26", [r for r in ann_c1 if r["blk"] != "B1"])):
            sl_rows = []
            for slv in ("4H_R3", "1D_C1", "1D_S1"):
                sub = [r for r in ann if r["slv"] == slv and r["dom_f"] >= 0]
                s3_tr = [r["t"] for r in sub if r["is_fast_s3"]]
                ns3_tr = [r["t"] for r in sub if not r["is_fast_s3"]]
                sl_rows.append({
                    "sleeve": slv,
                    "n_valid": len(sub),
                    "s3_share_pct": round(100.0 * len(s3_tr) / max(len(sub), 1), 1),
                    "fast_s3": _agg_subset(s3_tr),
                    "fast_not_s3": _agg_subset(ns3_tr),
                })
            by_sleeve[bname] = sl_rows

        # 2x2 Orthogonality on CS22_E4 B26 (and Full) vs z_lap12 and vs band_macro_box_in (Q2 vs non-Q2)
        e4_b26_v = [r for r in ann_e4 if r["blk"] != "B1" and r["dom_f"] >= 0]
        bi_vals = np.array([r["box_in"] for r in e4_b26_v if np.isfinite(r["box_in"])], dtype=float)
        bi_q25, bi_q50 = (float(np.percentile(bi_vals, 25)), float(np.percentile(bi_vals, 50))) if len(bi_vals) >= 10 else (0.0, 0.0)

        ortho_lap12 = []
        for s3_flag, s3_lbl in ((False, "Fast!=S3"), (True, "Fast==S3")):
            for lap_neg, lap_lbl in ((False, "z_lap12>=0"), (True, "z_lap12<0")):
                sub = [
                    r["t"] for r in e4_b26_v
                    if r["is_fast_s3"] == s3_flag and np.isfinite(r["z_lap12"]) and ((r["z_lap12"] < 0.0) == lap_neg)
                ]
                ortho_lap12.append({"fast_s3": s3_lbl, "z_lap12": lap_lbl, **_agg_subset(sub)})

        ortho_boxin = []
        for s3_flag, s3_lbl in ((False, "Fast!=S3"), (True, "Fast==S3")):
            for is_q2, q_lbl in ((False, "box_in!=Q2"), (True, "box_in==Q2")):
                sub = [
                    r["t"] for r in e4_b26_v
                    if r["is_fast_s3"] == s3_flag and np.isfinite(r["box_in"]) and ((bi_q25 <= r["box_in"] < bi_q50) == is_q2)
                ]
                ortho_boxin.append({"fast_s3": s3_lbl, "box_in_bin": q_lbl, **_agg_subset(sub)})

        # Diagnostic count summary for orthogonality / overlap
        n_e4_b26_s3 = sum(1 for r in e4_b26_v if r["is_fast_s3"])
        n_e4_b26_lapneg = sum(1 for r in e4_b26_v if np.isfinite(r["z_lap12"]) and r["z_lap12"] < 0.0)
        n_e4_b26_both_lap = sum(1 for r in e4_b26_v if r["is_fast_s3"] and np.isfinite(r["z_lap12"]) and r["z_lap12"] < 0.0)
        n_e4_b26_q2 = sum(1 for r in e4_b26_v if np.isfinite(r["box_in"]) and (bi_q25 <= r["box_in"] < bi_q50))
        n_e4_b26_both_q2 = sum(1 for r in e4_b26_v if r["is_fast_s3"] and np.isfinite(r["box_in"]) and (bi_q25 <= r["box_in"] < bi_q50))
        # Also verify margin > 0 == (dom_f == 2) alignment on valid bars
        valid_bars = dom_f >= 0
        margin_dom_agree = int(np.sum((fast_s3_margin[valid_bars] > 0.0) == (dom_f[valid_bars] == 2)))
        margin_dom_total = int(np.sum(valid_bars))

        h1_out = {
            "by_period": by_period,
            "by_sleeve": by_sleeve,
            "ortho_z_lap12_e4_b26": ortho_lap12,
            "ortho_box_in_q2_e4_b26": ortho_boxin,
            "box_in_q2_bounds_e4_b26": [round(bi_q25, 4), round(bi_q50, 4)],
            "overlap_stats_e4_b26": {
                "n_valid": len(e4_b26_v),
                "n_fast_s3": n_e4_b26_s3,
                "n_z_lap12_neg": n_e4_b26_lapneg,
                "n_fast_s3_and_lap12_neg": n_e4_b26_both_lap,
                "jaccard_fast_s3_lap12_neg": round(n_e4_b26_both_lap / max(n_e4_b26_s3 + n_e4_b26_lapneg - n_e4_b26_both_lap, 1), 3),
                "n_box_in_q2": n_e4_b26_q2,
                "n_fast_s3_and_box_in_q2": n_e4_b26_both_q2,
                "jaccard_fast_s3_box_in_q2": round(n_e4_b26_both_q2 / max(n_e4_b26_s3 + n_e4_b26_q2 - n_e4_b26_both_q2, 1), 3),
                "margin_gt0_dom_s3_agreement_bars": f"{margin_dom_agree}/{margin_dom_total}",
            },
        }

        # --- H2: Auto-extract 1 representative Fast=S3 loser & 1 F:S1xM:S3 winner from CS22_E4 B26 ---
        print("  [H2] Extracting representative Fast=S3 loser & F:S1xM:S3 winner for real-chart plot...")

        def _pick_case(cands: list[dict[str, Any]], want_loss: bool) -> dict[str, Any]:
            clean = []
            for r in cands:
                ii = r["entry_idx"]
                ex = int(r["t"]["exit_sec"])
                xi = int(np.searchsorted(ts_1h_close, ex, side="right")) - 1
                dur_h = (ex - int(r["t"]["entry_sec"])) / 3600.0
                if ii >= 150 and 0 <= xi <= n_1h - 60 and 12.0 <= dur_h <= 260.0:
                    clean.append((r, xi, dur_h))
            if not clean:
                for r in cands:
                    ii = r["entry_idx"]
                    xi = int(np.searchsorted(ts_1h_close, int(r["t"]["exit_sec"]), side="right")) - 1
                    dur_h = (int(r["t"]["exit_sec"]) - int(r["t"]["entry_sec"])) / 3600.0
                    if ii >= 100 and 0 <= xi <= n_1h - 30:
                        clean.append((r, xi, dur_h))
            assert clean, f"No valid chart case found (want_loss={want_loss})"
            clean.sort(key=(lambda x: float(x[0]["t"]["net_ret_40"])) if want_loss else (lambda x: -float(x[0]["t"]["net_ret_40"])))
            r_sel, xi_sel, dur_sel = clean[0]
            t_sel = r_sel["t"]
            ii_sel = r_sel["entry_idx"]
            return {
                "sleeve": r_sel["slv"],
                "side": str(t_sel["side"]),
                "block": r_sel["blk"],
                "entry_idx": int(ii_sel),
                "exit_idx": int(xi_sel),
                "entry_time": str(df_1h.index[ii_sel]),
                "exit_time": str(df_1h.index[xi_sel]),
                "duration_h": round(float(dur_sel), 1),
                "p_ent": round(float(t_sel["p_ent"]), 2),
                "p_ex": round(float(t_sel["p_ex"]), 2),
                "weight": round(float(t_sel["weight"]), 3),
                "net_ret_40_pct": round(float(t_sel["net_ret_40"]) * 100.0, 2),
                "fast_dom": SHORT_STATES[r_sel["dom_f"]] if r_sel["dom_f"] >= 0 else "NA",
                "macro_dom": SHORT_STATES[r_sel["dom_m"]] if r_sel["dom_m"] >= 0 else "NA",
                "fast_s3_margin": round(float(r_sel["fast_s3_margin"]), 4),
                "z_lap12": None if not np.isfinite(r_sel["z_lap12"]) else round(float(r_sel["z_lap12"]), 3),
                "reason": str(t_sel.get("reason", "")),
            }

        cands_loss = [r for r in e4_b26_v if r["is_fast_s3"] and float(r["t"]["net_ret_40"]) < 0.0]
        cands_win = [r for r in e4_b26_v if r["is_f_s1_m_s3"] and float(r["t"]["net_ret_40"]) > 0.0]
        h2_cases = {
            "fast_s3_loser": _pick_case(cands_loss, want_loss=True),
            "f_s1_m_s3_winner": _pick_case(cands_win, want_loss=False),
        }

        # --- H3: Two 4x4 Plateaus (E4+FastS3 and C1+FastS3) ---
        print("  [H3] Running H3a (E4+FastS3) & H3b (C1+FastS3) 4x4 plateau grids...")
        for mthr in (-0.05, 0.00, 0.05, 0.10):
            for dm in (0.35, 0.50, 0.65, 0.80):
                trg = _combine(fast_s3_mode="damp", fast_s3_thr=mthr, fast_s3_damp=dm)
                mg = exp220._grid_stats(trg, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
                sg = _summarize_subset(trg, use_60bps=False)
                h3a_grid.append({
                    "margin_thr": mthr, "damp_mult": dm,
                    "pf": round(float(sg["pf"]), 2), "tot40": round(float(mg["tot40"]), 2),
                    "mdd": round(float(mg["mdd"]), 2), "calmar": round(float(mg["calmar"]), 2),
                    "b26_cal": round(float(mg["calmar_b26"]), 2),
                })

        for mthr in (-0.05, 0.00, 0.05, 0.10):
            for dm in (0.45, 0.60, 0.75, 0.85):
                trg = _combine(lap12_damp=0.65, r3_afs_veto=True, fast_s3_mode="damp", fast_s3_thr=mthr, fast_s3_damp=dm)
                mg = exp220._grid_stats(trg, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
                sg = _summarize_subset(trg, use_60bps=False)
                h3b_grid.append({
                    "margin_thr": mthr, "damp_mult": dm,
                    "pf": round(float(sg["pf"]), 2), "tot40": round(float(mg["tot40"]), 2),
                    "mdd": round(float(mg["mdd"]), 2), "calmar": round(float(mg["calmar"]), 2),
                    "b26_cal": round(float(mg["calmar_b26"]), 2),
                })

    return {
        "df_1d": df_1d,
        "base_ctx": base_ctx,
        "ladder": ladder,
        "sit_cal": sit_cal,
        "sit_pyr": sit_pyr,
        "fast_s3_margin": fast_s3_margin,
        "trades": trades,
        "h1_dissection": h1_out,
        "h2_cases": h2_cases,
        "h3a_e4_fasts3_grid": h3a_grid,
        "h3b_c1_fasts3_grid": h3b_grid,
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
    core_sh = run_cs28_core(df_1h_s, df_1m_s, include_full_analysis=False)

    m_caus = _max_abs_diff_strict(core_ref["fast_s3_margin"], core_sh["fast_s3_margin"], sl_pre)
    sp_caus = 0.0
    for sn in STATE_NAMES:
        for pk in ("root", "macro", "fast", "shear"):
            sp_caus = max(sp_caus, _max_abs_diff_strict(core_ref["sit_pyr"]["channels"][sn][pk], core_sh["sit_pyr"]["channels"][sn][pk], sl_pre))

    strat_caus = 0.0
    for sn in core_ref["trades"]:
        ta = [t for t in core_ref["trades"][sn] if int(t["exit_sec"]) < shock_sec]
        tb = [t for t in core_sh["trades"][sn] if int(t["exit_sec"]) < shock_sec]
        assert len(ta) == len(tb), f"Causality count mismatch {sn}"
        for a, b in zip(ta, tb):
            strat_caus = max(strat_caus, abs(a["weight"] - b["weight"]), abs(a["net_ret_40"] - b["net_ret_40"]))
    assert max(m_caus, sp_caus, strat_caus) == 0.0, f"Causality failed: margin={m_caus}, sp={sp_caus}, strat={strat_caus}"

    p0 = float(df_1h["close"].iloc[0])
    df_1h_d = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_d = invert_ohlc_log_dual(df_1m, p0=p0)
    core_du = run_cs28_core(df_1h_d, df_1m_d, include_full_analysis=False)

    m_even_err = _max_abs_diff_strict(core_ref["fast_s3_margin"], core_du["fast_s3_margin"], slice(None))
    sp_even_err = 0.0
    for sn in STATE_NAMES:
        for pk in ("root", "macro", "fast", "shear"):
            sp_even_err = max(sp_even_err, _max_abs_diff_strict(core_ref["sit_pyr"]["channels"][sn][pk], core_du["sit_pyr"]["channels"][sn][pk], slice(None)))
    dom_mismatch = sum(
        int(np.sum(core_ref["sit_pyr"][dk] != core_du["sit_pyr"][dk]))
        for dk in ("dominant_fast", "dominant_meso", "dominant_macro", "dominant_root")
    )
    assert m_even_err < 1e-10 and sp_even_err < 1e-10 and dom_mismatch == 0, (
        f"Dual symmetry err: margin={m_even_err}, sp={sp_even_err}, dom_mm={dom_mismatch}"
    )

    strat_sym: dict[str, Any] = {}
    for sn in core_ref["trades"]:
        ta, tb = core_ref["trades"][sn], core_du["trades"][sn]
        assert len(ta) == len(tb), f"Dual count mismatch {sn}"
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
        f"  [PASS] CS-28 Causality == 0.0 (margin={m_caus:.1e}, SitPyr={sp_caus:.1e}, Strat={strat_caus:.1e}) | "
        f"Dual < 1e-10 (margin={m_even_err:.2e}, SitPyr={sp_even_err:.2e}, dom_mm={dom_mismatch}, Strat {len(strat_sym)}/{len(strat_sym)}) "
        f"in {time.time() - t0:.1f}s"
    )
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "fast_s3_margin_causality_max_diff": m_caus,
        "sitpyr_causality_max_diff": sp_caus,
        "strategy_causality_max_diff": strat_caus,
        "fast_s3_margin_dual_even_max_err": m_even_err,
        "sitpyr_dual_even_max_err": sp_even_err,
        "sitpyr_dom_mismatches": dom_mismatch,
        "strategy_dual_symmetry": strat_sym,
        "exact_flip_count": len(strat_sym),
        "all_invariants_passed": True,
    }


# ==============================================================================
# 3. PLOTTING (4 FIGURES)
# ==============================================================================

def _plot_cs28_figures(
    df_1h: pd.DataFrame,
    core: dict[str, Any],
    raw_metrics: dict[str, Any],
    daily_eq: dict[str, pd.Series],
) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    h1 = core["h1_dissection"]

    # Fig 1: H1 Period, Sleeve & 2x2 Orthogonality Dissection
    fig1, axes1 = plt.subplots(2, 2, figsize=(16.0, 9.6))

    # A. Period PF comparison on CS22_E4
    pr_e4 = [r for r in h1["by_period"]["CS22_E4"] if r["period"] in ("B1", "B2", "B3", "B4", "B5", "B6", "Disc_B2_B4", "Conf_B5_B6", "B26")]
    xp = np.arange(len(pr_e4))
    pf_s3 = [min(r["fast_s3"]["pf"], 6.5) for r in pr_e4]
    pf_ns3 = [min(r["fast_not_s3"]["pf"], 6.5) for r in pr_e4]
    axes1[0, 0].bar(xp - 0.19, pf_s3, width=0.36, color="#dc2626", label="Fast == S3_Exhaust")
    axes1[0, 0].bar(xp + 0.19, pf_ns3, width=0.36, color="#2563eb", label="Fast != S3_Exhaust")
    axes1[0, 0].axhline(1.0, color="black", ls="--", lw=0.9)
    for i, r in enumerate(pr_e4):
        axes1[0, 0].text(i - 0.19, pf_s3[i] + 0.10, f"{r['fast_s3']['pf']:.2f}\n({r['fast_s3']['n']})", ha="center", va="bottom", fontsize=5.9, color="#991b1b")
        axes1[0, 0].text(i + 0.19, pf_ns3[i] + 0.10, f"{r['fast_not_s3']['pf']:.2f}\n({r['fast_not_s3']['n']})", ha="center", va="bottom", fontsize=5.9, color="#1e3a8a")
    axes1[0, 0].set_xticks(xp); axes1[0, 0].set_xticklabels([r["period"].replace("_", "\n") for r in pr_e4], fontsize=7.2)
    axes1[0, 0].set_ylim(0, 7.6); axes1[0, 0].set_ylabel("PF (cap=6.5)")
    axes1[0, 0].set_title("A. CS22_E4 期間別 Fast==S3 vs Fast!=S3 (PF / 件数)", fontweight="bold")
    axes1[0, 0].legend(loc="upper left", fontsize=7.5); axes1[0, 0].grid(axis="y", alpha=0.25)

    # B. Sleeve decomposition on CS22_E4 B26 & CS26_C1 B26
    sl_e4 = h1["by_sleeve"]["CS22_E4_B26"]
    sl_c1 = h1["by_sleeve"]["CS26_C1_B26"]
    xs = np.arange(3)
    w = 0.19
    e4_s3 = [min(r["fast_s3"]["pf"], 6.5) for r in sl_e4]
    e4_ns3 = [min(r["fast_not_s3"]["pf"], 6.5) for r in sl_e4]
    c1_s3 = [min(r["fast_s3"]["pf"], 6.5) for r in sl_c1]
    c1_ns3 = [min(r["fast_not_s3"]["pf"], 6.5) for r in sl_c1]
    axes1[0, 1].bar(xs - 1.5 * w, e4_s3, width=w, color="#dc2626", label="E4 Fast==S3")
    axes1[0, 1].bar(xs - 0.5 * w, e4_ns3, width=w, color="#2563eb", label="E4 Fast!=S3")
    axes1[0, 1].bar(xs + 0.5 * w, c1_s3, width=w, color="#f97316", label="C1 Fast==S3")
    axes1[0, 1].bar(xs + 1.5 * w, c1_ns3, width=w, color="#16a34a", label="C1 Fast!=S3")
    axes1[0, 1].axhline(1.0, color="black", ls="--", lw=0.9)
    for i in range(3):
        axes1[0, 1].text(xs[i] - 1.5 * w, e4_s3[i] + 0.08, f"{sl_e4[i]['fast_s3']['pf']:.2f}", ha="center", va="bottom", fontsize=6.1)
        axes1[0, 1].text(xs[i] - 0.5 * w, e4_ns3[i] + 0.08, f"{sl_e4[i]['fast_not_s3']['pf']:.2f}", ha="center", va="bottom", fontsize=6.1)
        axes1[0, 1].text(xs[i] + 0.5 * w, c1_s3[i] + 0.08, f"{sl_c1[i]['fast_s3']['pf']:.2f}", ha="center", va="bottom", fontsize=6.1)
        axes1[0, 1].text(xs[i] + 1.5 * w, c1_ns3[i] + 0.08, f"{sl_c1[i]['fast_not_s3']['pf']:.2f}", ha="center", va="bottom", fontsize=6.1)
    axes1[0, 1].set_xticks(xs)
    axes1[0, 1].set_xticklabels([f"{sl_e4[i]['sleeve']}\n(S3 {sl_e4[i]['s3_share_pct']:.0f}%)" for i in range(3)])
    axes1[0, 1].set_ylim(0, 7.2); axes1[0, 1].set_ylabel("PF (B26, cap=6.5)")
    axes1[0, 1].set_title("B. スリーブ別分解 (B26: CS22_E4 vs CS26_C1)", fontweight="bold")
    axes1[0, 1].legend(loc="upper left", fontsize=7.0, ncol=2); axes1[0, 1].grid(axis="y", alpha=0.25)

    # C & D. 2x2 Orthogonality Heatmaps (z_lap12 & band_macro_box_in Q2)
    def _draw_2x2(ax, rows, row_key, col_key, r_labels, c_labels, ttl):
        mat = np.zeros((2, 2))
        txt = [["", ""], ["", ""]]
        for r in rows:
            ri = 0 if r[row_key] == r_labels[0] else 1
            ci = 0 if r[col_key] == c_labels[0] else 1
            mat[ri, ci] = min(float(r["pf"]), 5.5)
            txt[ri][ci] = f"n={r['n']}\nPF {r['pf']:.2f}\nWR {r['wr']:.1f}%\n{r['tot40']:+.1f}%"
        im = ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=4.5, aspect="auto")
        ax.set_xticks([0, 1]); ax.set_xticklabels(c_labels, fontsize=8.5)
        ax.set_yticks([0, 1]); ax.set_yticklabels(r_labels, fontsize=8.5)
        for ri in range(2):
            for ci in range(2):
                nv = np.clip(mat[ri, ci] / 4.5, 0.0, 1.0)
                col_txt = "#111111" if 0.25 <= nv <= 0.80 else "white"
                ax.text(ci, ri, txt[ri][ci], ha="center", va="center", fontsize=8.2, fontweight="bold", color=col_txt)
        ax.set_title(ttl, fontweight="bold")
        fig1.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    _draw_2x2(
        axes1[1, 0], h1["ortho_z_lap12_e4_b26"], "fast_s3", "z_lap12",
        ["Fast!=S3", "Fast==S3"], ["z_lap12>=0", "z_lap12<0"],
        f"C. 2x2 直交性: Fast==S3 × z_lap12 (Jaccard={h1['overlap_stats_e4_b26']['jaccard_fast_s3_lap12_neg']:.2f})",
    )
    _draw_2x2(
        axes1[1, 1], h1["ortho_box_in_q2_e4_b26"], "fast_s3", "box_in_bin",
        ["Fast!=S3", "Fast==S3"], ["box_in!=Q2", "box_in==Q2"],
        f"D. 2x2 直交性: Fast==S3 × box_in Q2 (Jaccard={h1['overlap_stats_e4_b26']['jaccard_fast_s3_box_in_q2']:.2f})",
    )
    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs28_h1_fast_s3_dissection_periods_and_sleeves.png", bbox_inches="tight")
    plt.close(fig1)

    # Fig 2: H2 Real-Chart Anatomy (Fast=S3 loser vs F:S1xM:S3 winner)
    fig2, axes2 = plt.subplots(3, 2, figsize=(16.8, 10.6), sharex=False)
    state_colors = ["#16a34a", "#f59e0b", "#dc2626", "#7c3aed", "#2563eb"]
    sit_pyr = core["sit_pyr"]
    sit_cal = core["sit_cal"]
    ladder = core["ladder"]
    bb_mid = ladder["scales"][55]["mid"]
    bb_sig = ladder["scales"][55]["sigma"]

    for col_i, (ck, ttl_tag, accent) in enumerate((
        ("fast_s3_loser", "代表負け: Fast=S3_Exhaust", "#dc2626"),
        ("f_s1_m_s3_winner", "代表勝ち: F:S1 × M:S3", "#16a34a"),
    )):
        info = core["h2_cases"][ck]
        ei, xi = info["entry_idx"], info["exit_idx"]
        w0 = max(0, ei - 110)
        w1 = min(len(df_1h), max(xi + 48, ei + 96))
        dt_w = pd.DatetimeIndex(df_1h.index[w0:w1])
        cl_w = df_1h["close"].to_numpy(dtype=float)[w0:w1]
        mid_w = np.exp(bb_mid[w0:w1])
        up_w = np.exp(bb_mid[w0:w1] + 2.0 * bb_sig[w0:w1])
        dn_w = np.exp(bb_mid[w0:w1] - 2.0 * bb_sig[w0:w1])

        ax_p = axes2[0, col_i]
        ax_p.plot(dt_w, cl_w, color="#111827", lw=1.15, label="BTCUSD 1H Close (USD)")
        ax_p.plot(dt_w, mid_w, color="#6b7280", lw=0.85, ls="--", label="55h BB Mid")
        ax_p.fill_between(dt_w, dn_w, up_w, color="#93c5fd", alpha=0.18, label="55h ±2σ BB")
        ax_p.axvline(df_1h.index[ei], color=accent, lw=1.4, ls="-", label=f"Entry ({info['side'].upper()})")
        ax_p.axvline(df_1h.index[xi], color="#374151", lw=1.2, ls=":", label="Exit")
        ax_p.scatter([df_1h.index[ei]], [info["p_ent"]], color=accent, s=55, zorder=6)
        ax_p.scatter([df_1h.index[xi]], [info["p_ex"]], color="#111827", marker="x", s=55, zorder=6)
        ax_p.set_title(
            f"{ttl_tag} [{info['block']} / {info['sleeve']} {info['side'].upper()}]\n"
            f"{info['p_ent']:,.0f} -> {info['p_ex']:,.0f} USD | Net40={info['net_ret_40_pct']:+.2f}% | "
            f"F:{info['fast_dom']} M:{info['macro_dom']} margin={info['fast_s3_margin']:+.3f}",
            fontweight="bold", fontsize=8.3,
        )
        ax_p.set_ylabel("Price (USD)")
        ax_p.legend(loc="best", fontsize=6.6, ncol=2); ax_p.grid(alpha=0.22)
        ax_p.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m-%d"))

        ax_s = axes2[1, col_i]
        fs1 = sit_pyr["channels"]["S1_Trend"]["fast"][w0:w1]
        fs3 = sit_pyr["channels"]["S3_Exhaust"]["fast"][w0:w1]
        ms3 = sit_pyr["channels"]["S3_Exhaust"]["macro"][w0:w1]
        ms1 = sit_pyr["channels"]["S1_Trend"]["macro"][w0:w1]
        ax_s.plot(dt_w, fs3, color="#dc2626", lw=1.4, label="fast S3_Exhaust")
        ax_s.plot(dt_w, ms3, color="#dc2626", lw=1.0, ls="--", alpha=0.8, label="macro S3_Exhaust")
        ax_s.plot(dt_w, fs1, color="#16a34a", lw=1.4, label="fast S1_Trend")
        ax_s.plot(dt_w, ms1, color="#16a34a", lw=1.0, ls="--", alpha=0.8, label="macro S1_Trend")
        ax_s.axvline(df_1h.index[ei], color=accent, lw=1.2, ls="-")
        ax_s.axvline(df_1h.index[xi], color="#374151", lw=1.0, ls=":")
        ax_s.set_ylabel("State Membership")
        ax_s.set_title("Situation Pyramid: fast vs macro (S1_Trend & S3_Exhaust)", fontsize=8.0)
        ax_s.legend(loc="best", fontsize=6.6, ncol=2); ax_s.grid(alpha=0.22)
        ax_s.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m-%d"))

        ax_l0 = axes2[2, col_i]
        l0_mat = np.vstack([sit_cal[k]["dominant_state"][w0:w1] for k in EXTENDED_FOCAL_INDICES])
        cmap_s = matplotlib.colors.ListedColormap(state_colors)
        ax_l0.imshow(l0_mat, aspect="auto", origin="lower", cmap=cmap_s, vmin=0, vmax=4,
                     extent=[mdates.date2num(dt_w[0]), mdates.date2num(dt_w[-1]), -0.5, len(EXTENDED_FOCAL_INDICES) - 0.5])
        ax_l0.axvline(mdates.date2num(df_1h.index[ei]), color="white", lw=1.6, ls="-")
        ax_l0.axvline(mdates.date2num(df_1h.index[xi]), color="black", lw=1.3, ls=":")
        ax_l0.set_yticks(np.arange(len(EXTENDED_FOCAL_INDICES)))
        ax_l0.set_yticklabels([f"k={k} ({EXTENDED_CASCADE_LADDER[k]}h)" for k in EXTENDED_FOCAL_INDICES], fontsize=6.5)
        ax_l0.xaxis_date()
        ax_l0.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m-%d"))
        ax_l0.set_title("9-Scale L0 Dominant State (緑=S1, 橙=S2, 赤=S3, 紫=S4, 青=S5)", fontsize=8.0)

    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs28_h2_fast_s3_real_chart_cases.png", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: H3 Two 4x4 Plateaus & Portfolio Frontier
    fig3, (ax3a, ax3b, ax3c) = plt.subplots(1, 3, figsize=(17.6, 5.4), gridspec_kw={"width_ratios": [1.0, 1.0, 1.15]})
    for ax, grid, ttl in (
        (ax3a, core["h3a_e4_fasts3_grid"], "A. H3a: E4 + FastS3 Damp (4×4)"),
        (ax3b, core["h3b_c1_fasts3_grid"], "B. H3b: C1 + FastS3 Damp (4×4)"),
    ):
        rs = sorted({r["margin_thr"] for r in grid})
        cs = sorted({r["damp_mult"] for r in grid})
        mat = np.zeros((len(rs), len(cs)))
        txt = [["" for _ in cs] for _ in rs]
        for r in grid:
            i, j = rs.index(r["margin_thr"]), cs.index(r["damp_mult"])
            mat[i, j] = r["b26_cal"]
            txt[i][j] = f"Cal {r['calmar']:.2f}\nB26 {r['b26_cal']:.2f}\nPF {r['pf']:.2f}"
        vmin, vmax = float(np.min(mat)), float(np.max(mat))
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(np.arange(len(cs))); ax.set_xticklabels([f"d={v:.2f}" for v in cs])
        ax.set_yticks(np.arange(len(rs))); ax.set_yticklabels([f"thr={v:+.2f}" for v in rs])
        for i in range(len(rs)):
            for j in range(len(cs)):
                nv = (mat[i, j] - vmin) / max(vmax - vmin, 1e-9)
                ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=6.6, color=("white" if nv > 0.58 else "#111111"))
        ax.set_title(ttl, fontweight="bold")
        fig3.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    for sk, rm in raw_metrics.items():
        if sk.startswith("CS22") or sk.startswith("CS23"):
            col = "#6b7280"
        elif sk.startswith("CS26"):
            col = "#16a34a"
        elif sk.startswith("CS28_F"):
            col = "#2563eb"
        elif sk.startswith("CS28_P"):
            col = "#9333ea"
        else:
            col = "#dc2626"
        ax3c.scatter(rm["mtm_calmar"], rm["b26_oos"]["calmar"], color=col, s=66)
        short = sk.replace("CS28_", "").replace("CS26_", "26_").replace("CS23_", "23_").replace("CS22_", "22_")[:14]
        ax3c.annotate(short, (rm["mtm_calmar"], rm["b26_oos"]["calmar"]), fontsize=5.8, xytext=(4, 2), textcoords="offset points")
    e4m = raw_metrics["CS22_E4_Combo_M1ChopDamper"]
    c1m = raw_metrics["CS26_C1_Lap12_Plus_R3AFS"]
    ax3c.axvline(e4m["mtm_calmar"], color="#6b7280", ls=":", lw=0.8)
    ax3c.axhline(e4m["b26_oos"]["calmar"], color="#6b7280", ls=":", lw=0.8)
    ax3c.axvline(c1m["mtm_calmar"], color="#16a34a", ls="--", lw=0.8)
    ax3c.axhline(c1m["b26_oos"]["calmar"], color="#16a34a", ls="--", lw=0.8)
    ax3c.set_xlabel("Full 75M Calmar"); ax3c.set_ylabel("B26 OOS Calmar")
    ax3c.set_title("C. 全15戦略フロンティア (Calmar vs B26 Calmar)", fontweight="bold")
    ax3c.grid(alpha=0.25)
    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs28_h3_fast_s3_4x4_plateaus_and_frontier.png", bbox_inches="tight")
    plt.close(fig3)

    # Fig 4: Equity Curves & Block Return Comparison
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(16.6, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    plot_keys = [
        ("CS22_E4_Combo_M1ChopDamper", "#6b7280", "--", "CS22_E4"),
        ("CS28_F1_E4_FastS3SoftDamp", "#2563eb", "-", "E4+FastS3Damp"),
        ("CS26_C1_Lap12_Plus_R3AFS", "#16a34a", "--", "CS26_C1"),
        ("CS28_C1_Plus_FastS3Damp", "#dc2626", "-", "C1+FastS3Damp"),
        ("CS26_C3_Lap12_R3AFS_ShearRescue", "#f59e0b", "--", "CS26_C3"),
        ("CS28_C3_Plus_FastS3Damp", "#9333ea", "-", "C3+FastS3Damp"),
    ]
    for sk, col, ls, lbl in plot_keys:
        ser = daily_eq[sk]
        rm = raw_metrics[sk]
        ax4a.plot(ser.index, ser.to_numpy(dtype=float), color=col, ls=ls, lw=1.35,
                  label=f"{lbl} (Tot {rm['full_40bps']['tot']:+.1f}% / DD {rm['mtm_mdd']:+.1f}% / Cal {rm['mtm_calmar']:.2f})")
    ax4a.axhline(0.0, color="black", lw=0.6)
    ax4a.set_ylabel("Cumulative Net 40bps Equity (%)")
    ax4a.set_title("A. 累積 1m MTM 資産曲線 (代表戦略比較)", fontweight="bold")
    ax4a.legend(loc="upper left", fontsize=6.6); ax4a.grid(alpha=0.25)

    blocks = ["B1", "B2", "B3", "B4", "B5", "B6"]
    xb = np.arange(len(blocks))
    bw = 0.13
    for idx, (sk, col, _ls, lbl) in enumerate(plot_keys):
        vals = [raw_metrics[sk]["block_mtm_pct"][b] for b in blocks]
        ax4b.bar(xb + (idx - 2.5) * bw, vals, width=bw, color=col, label=lbl)
    ax4b.axhline(0.0, color="black", lw=0.8)
    ax4b.set_xticks(xb); ax4b.set_xticklabels(blocks)
    ax4b.set_ylabel("Block MTM Return (%)")
    ax4b.set_title("B. ブロック別リターン比較 (B1..B6)", fontweight="bold")
    ax4b.legend(loc="best", fontsize=6.5, ncol=2); ax4b.grid(axis="y", alpha=0.25)
    fig4.tight_layout()
    fig4.savefig(PLOTS_DIR / "obs_cs28_h3_equity_and_block_comparison.png", bbox_inches="tight")
    plt.close(fig4)


# ==============================================================================
# 4. MAIN
# ==============================================================================

def main() -> None:
    t0 = time.time()
    print("[CS-28] Loading strictly sealed BTCUSD Dev Universe...")
    df_1h, df_1m = load_sealed_wf_universe()
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    print("[CS-28] Running core suite (H1..H3)...")
    core = run_cs28_core(df_1h, df_1m, include_full_analysis=True)

    print("[CS-28] Running mandatory causality & dual log-symmetry invariants (15/15)...")
    inv = run_invariants_audit(df_1h, df_1m, core)

    print("[CS-28] Scoring all 15 strategies on exact 1m MTM...")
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
    daily_eq: dict[str, pd.Series] = {}
    max_align_err = 0.0
    for sn, tr_l in core["trades"].items():
        _eq, mdd, _pk, term_mtm_adj, d_ret_ser = _build_1m_mtm_and_daily(tr_l, ts_1m_sec, c_1m, d_idx)
        daily_eq[sn] = d_ret_ser.cumsum()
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
            f"  {sn:36s} N={s40['n']:3d} WR={s40['wr']:4.1f}% PF={s40['pf']:4.2f} "
            f"Tot40={s40['tot']:+7.2f}% DD={mdd:+6.2f}% Cal={cal:4.2f} "
            f"B4={b_eq['B4']:+6.2f}% B26Cal={mb['calmar_b26']:4.2f} Purg={b_pos}/6 p={pv:.4f}"
        )

    assert max_align_err < 1e-4, f"1m MTM alignment failed: {max_align_err}"
    inv["max_1m_mtm_align_err"] = float(max_align_err)

    print("[CS-28] Generating 4 plots...")
    _plot_cs28_figures(df_1h, core, raw_metrics, daily_eq)

    e4_cal = raw_metrics["CS22_E4_Combo_M1ChopDamper"]["mtm_calmar"]
    e4_b26 = raw_metrics["CS22_E4_Combo_M1ChopDamper"]["b26_oos"]["calmar"]
    c1_cal = raw_metrics["CS26_C1_Lap12_Plus_R3AFS"]["mtm_calmar"]
    c1_b26 = raw_metrics["CS26_C1_Lap12_Plus_R3AFS"]["b26_oos"]["calmar"]
    p_e4_both = sum(1 for r in core["h3a_e4_fasts3_grid"] if r["calmar"] > e4_cal and r["b26_cal"] > e4_b26)
    p_c1_both = sum(1 for r in core["h3b_c1_fasts3_grid"] if r["calmar"] > c1_cal and r["b26_cal"] > c1_b26)

    payload = _clean_json({
        "issue": 236,
        "experiment_id": "CS-28",
        "holdout_sealed_after": str(HOLDOUT_START),
        "dataset": {
            "n_1h": len(df_1h), "n_1m": len(df_1m),
            "start_1h": str(df_1h.index.min()), "end_1h": str(df_1h.index.max()),
        },
        "invariants": inv,
        "strategies": raw_metrics,
        "h1_dissection": core["h1_dissection"],
        "h2_real_chart_cases": core["h2_cases"],
        "h3_plateaus": {
            "h3a_e4_fasts3_grid": core["h3a_e4_fasts3_grid"],
            "h3a_beats_both": p_e4_both,
            "h3b_c1_fasts3_grid": core["h3b_c1_fasts3_grid"],
            "h3b_beats_both": p_c1_both,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    })
    out_json = EXP_DIR / "metrics.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[CS-28] Plateau beats_both: H3a(E4+FastS3)={p_e4_both}/16, H3b(C1+FastS3)={p_c1_both}/16")
    print(f"[CS-28] DONE in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
