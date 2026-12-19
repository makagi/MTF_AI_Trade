#!/usr/bin/env python3
"""CS-27 (#234): Hierarchical Convolution of Multi-Scale Situation Comprehension.

Applies recursive triad pyramid convolution (`compute_situation_pyramid`) directly
to the causally calibrated 5-state situation spectrum (`S1_Trend..S5_CounterTide`)
across 9 focal scales `k=2..10` (`13h..610h`), auditing:
  - H1: 5x5 Fast x Macro composite situation physics, shear(S_c) phase-transition lead
    over future macro(S_c), and meta-situation IC vs single-scale S(k).
  - H2: F8_SitPyr (23 strictly EVEN features) incremental lift on I2*/I4*/I5*
    under both Pooled OOS and Strict LOSO.
  - H3: Situation Pyramid (49 features) vs Single-Scale S(k)+S(k+2) (10 features)
    trade-quality & residual-loser separation (Discovery B2..B4 -> Confirm B5..B6)
    on both CS22_E4 and CS26_C1.
  - H4: 1m MTM portfolio integration on CS22_E4, CS26_C1, CS26_C4, CS26_C3 & 4x4 plateaus.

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


exp171 = _load_mod("exp171_cs27", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp181 = _load_mod("exp181_cs27", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs27", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs27", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs27", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs27", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp214 = _load_mod("exp214_cs27", "03_KNOWLEDGE/experiments/214-cs17-sleeve-matched-scale-and-mor212-structure/run.py")
exp216 = _load_mod("exp216_cs27", "03_KNOWLEDGE/experiments/216-cs18-hocap-coil-frontier-and-universal-i4v2/run.py")
exp220 = _load_mod("exp220_cs27", "03_KNOWLEDGE/experiments/220-cs20-mor212h2-ix-s2box-i2rv/run.py")
exp222 = _load_mod("exp222_cs27", "03_KNOWLEDGE/experiments/222-cs21-r3-ixcap-s2box-and-s1vol/run.py")
exp224 = _load_mod("exp224_cs27", "03_KNOWLEDGE/experiments/224-cs22-1m-microstructure-utility/run.py")

STATE_NAMES: tuple[str, ...] = tuple(FIVE_STATE_NAMES)
SHORT_STATES: tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5")
EVAL_KS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)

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


def _safe_ic(x: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> float:
    m = np.isfinite(x) & np.isfinite(y) if mask is None else (mask & np.isfinite(x) & np.isfinite(y))
    if int(np.sum(m)) < 30:
        return float("nan")
    xv, yv = x[m], y[m]
    if float(np.std(xv)) <= 1e-12 or float(np.std(yv)) <= 1e-12:
        return float("nan")
    v = float(spearmanr(xv, yv).statistic)
    return v if np.isfinite(v) else float("nan")


def _safe_auc(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    m = mask & np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 100 or len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], x[m]))


def _agg_subset(lst: list[dict[str, Any]]) -> dict[str, Any]:
    if not lst:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "tot40": 0.0}
    s = _summarize_subset(lst, use_60bps=False)
    return {"n": int(s["n"]), "wr": round(float(s["wr"]), 2), "pf": round(float(s["pf"]), 2), "tot40": round(float(s["tot"]), 2)}


def _residualize(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    out = np.full_like(y, np.nan, dtype=float)
    m = np.isfinite(y) & np.isfinite(w)
    if int(np.sum(m)) < 10:
        return out
    yv, wv = y[m], w[m]
    sw = float(np.std(wv))
    if sw <= 1e-12:
        out[m] = yv - float(np.mean(yv))
        return out
    b = float(np.cov(yv, wv, ddof=0)[0, 1]) / (sw * sw)
    a = float(np.mean(yv)) - b * float(np.mean(wv))
    out[m] = yv - (a + b * wv)
    return out


def _block_of_sec(es: int) -> str:
    ts_e = pd.Timestamp(int(es), unit="s", tz="UTC")
    for bname, bs, be in WF_DEV_BLOCKS:
        if bname.startswith("B1"):
            continue
        if pd.Timestamp(bs, tz="UTC") <= ts_e <= pd.Timestamp(be, tz="UTC") + pd.Timedelta(hours=23):
            return bname[:2]
    return "B6"


def _build_f8_sitpyr_stencils(
    stencils_base: dict[int, dict[str, Any]],
    sit_pyr: dict[str, Any],
    ks: tuple[int, ...] = EVAL_KS,
) -> dict[int, dict[str, Any]]:
    """Append 23 strictly EVEN F8_SitPyr features to stencils_base."""
    f8_dict: dict[str, np.ndarray] = {}
    for sn in STATE_NAMES:
        ch = sit_pyr["channels"][sn]
        tag = sn.split("_")[0].lower()
        f8_dict[f"sitpyr_{tag}_root"] = ch["root"]
        f8_dict[f"sitpyr_{tag}_macro"] = ch["macro"]
        f8_dict[f"sitpyr_{tag}_shear"] = ch["shear"]
        f8_dict[f"sitpyr_{tag}_lap12"] = ch["lap_12"]
    f8_dict["sitpyr_coherence"] = sit_pyr["cross_scale_coherence"]
    f8_dict["sitpyr_entropy"] = sit_pyr["cross_scale_entropy"]
    f8_dict["sitpyr_shear_l2"] = sit_pyr["shear_l2_norm"]

    f8_names = list(f8_dict.keys())
    f8_mat = np.column_stack([f8_dict[nm] for nm in f8_names])
    out: dict[int, dict[str, Any]] = {}
    for k in ks:
        st = stencils_base[k]
        fams = dict(st["families"])
        fams["F8_SitPyr"] = f8_names
        out[k] = {
            **st,
            "even_names": list(st["even_names"]) + f8_names,
            "even_mat": np.hstack([st["even_mat"], f8_mat]),
            "families": fams,
        }
    return out


# ==============================================================================
# 1. CORE CS-27 SUITE
# ==============================================================================

def run_cs27_core(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_full_analysis: bool = True,
) -> dict[str, Any]:
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    n_1h = len(df_1h)
    ts_1h_open = to_unix_sec(pd.DatetimeIndex(df_1h.index))
    ts_1h_close = ts_1h_open + 3600
    ts_idx = pd.DatetimeIndex(df_1h.index)

    block_masks: dict[str, np.ndarray] = {}
    all_b26 = np.zeros(n_1h, dtype=bool)
    for bname, bstart, bend in WF_DEV_BLOCKS:
        if bname.startswith("B1"):
            continue
        m = (ts_idx >= pd.Timestamp(bstart, tz="UTC")) & (
            ts_idx <= pd.Timestamp(bend, tz="UTC") + pd.Timedelta(hours=23)
        )
        block_masks[bname[:2]] = m
        all_b26 |= m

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

    # Build causally-calibrated 5-state spectrum across all 9 focal scales & Situation Pyramid!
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

    # Causal expanding-Z signals from Situation Pyramid (zero static thresholds)
    z_sit_ent = _expanding_causal_z(sit_pyr["cross_scale_entropy"], min_samples=720, clip_abs=3.0)
    z_sit_shl2 = _expanding_causal_z(sit_pyr["shear_l2_norm"], min_samples=720, clip_abs=3.0)
    z_sit_macro_s3 = _expanding_causal_z(sit_pyr["channels"]["S3_Exhaust"]["macro"], min_samples=720, clip_abs=3.0)
    sit_shear_s3 = sit_pyr["channels"]["S3_Exhaust"]["shear"]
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

    # CS-22 base context & sleeves (exact parity)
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

    def _apply_cs27_sleeve(
        tr_list: list[dict[str, Any]],
        is_r3: bool = False,
        d_chop: float = 0.35,
        lap12_damp: float | None = None,
        r3_afs_veto: bool = False,
        pyr_mode: str = "none",  # none | veto_shear_rescue | asym_shear
        sit_m1_chaos: bool = False,
        sit_m2_macro_exh: tuple[float, float] | None = None,  # (z_thr, damp_mult)
        sit_m3_box: tuple[float, float] | None = None,        # (dead_box_z, damp_mult)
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
            # Situation Pyramid causal EVEN controls (strictly zero-leak, exact dual symmetry!)
            if sit_m1_chaos:
                ze = _lookup_causal(ts_1h_close, z_sit_ent, es)
                zs = _lookup_causal(ts_1h_close, z_sit_shl2, es)
                if np.isfinite(ze) and np.isfinite(zs) and ze > 0.5 and zs > 0.5:
                    mult *= 0.70
            if sit_m2_macro_exh is not None:
                z_thr, dm = sit_m2_macro_exh
                zm3 = _lookup_causal(ts_1h_close, z_sit_macro_s3, es)
                sh3 = _lookup_causal(ts_1h_close, sit_shear_s3, es)
                if np.isfinite(zm3) and np.isfinite(sh3) and zm3 > float(z_thr) and sh3 <= 0.0:
                    mult *= float(dm)
            if sit_m3_box is not None:
                db_z, dm = sit_m3_box
                zm2 = _lookup_causal(ts_1h_close, z_sit_macro_s2, es)
                zr2 = _lookup_causal(ts_1h_close, z_sit_root_s2, es)
                sh2 = _lookup_causal(ts_1h_close, sit_shear_s2, es)
                if np.isfinite(zm2) and np.isfinite(sh2) and zm2 > 0.0 and sh2 < 0.0:
                    mult *= 1.15
                elif np.isfinite(zr2) and np.isfinite(sh2) and zr2 > float(db_z) and sh2 >= 0.0:
                    mult *= float(dm)
            return float(np.clip(mult, 0.25, 1.45))

        return exp196.scale_trades_by_entry_sec(kept, _fn)

    tr_c1_base, tr_s1_base, _ = exp224._sim_1d_sleeves_m1_exit(df_1d, base_ctx, m1_arrs, w_har_1d, "none")
    tr_r3_p2_dyn, _ = exp224._sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_weight_fixed, _r3_trail_dyn_i2i5, "none")
    c1_v = _scale_1d_fixed_mc(tr_c1_base, extra_vol="none")
    s1_v = _scale_1d_fixed_mc(tr_s1_base, extra_vol="har_rv")

    def _combine(
        d_chop: float = 0.35,
        lap12_damp: float | None = None,
        r3_afs_veto: bool = False,
        pyr_mode: str = "none",
        sit_m1_chaos: bool = False,
        sit_m2_macro_exh: tuple[float, float] | None = None,
        sit_m3_box: tuple[float, float] | None = None,
    ) -> list[dict[str, Any]]:
        return exp181._combine_weighted_sleeves([
            ("C1", _apply_cs27_sleeve(c1_v, False, d_chop, lap12_damp, False, pyr_mode, sit_m1_chaos, sit_m2_macro_exh, sit_m3_box), 0.40),
            ("S1", _apply_cs27_sleeve(s1_v, False, d_chop, lap12_damp, False, pyr_mode, sit_m1_chaos, sit_m2_macro_exh, sit_m3_box), 0.35),
            ("R3", _apply_cs27_sleeve(tr_r3_p2_dyn, True, d_chop, lap12_damp, r3_afs_veto, pyr_mode, sit_m1_chaos, sit_m2_macro_exh, sit_m3_box), 0.25),
        ])

    trades: dict[str, list[dict[str, Any]]] = {
        "CS22_E4_Combo_M1ChopDamper": _combine(),
        "CS26_C1_Lap12_Plus_R3AFS": _combine(lap12_damp=0.65, r3_afs_veto=True),
        "CS26_C4_Lap12_R3AFS_AsymShear": _combine(lap12_damp=0.65, r3_afs_veto=True, pyr_mode="asym_shear"),
        "CS26_C3_Lap12_R3AFS_ShearRescue": _combine(lap12_damp=0.65, r3_afs_veto=True, pyr_mode="veto_shear_rescue"),
        # H4: Situation Pyramid controls on CS22_E4
        "CS27_M1_E4_SitPyr_EntChaosDamp": _combine(sit_m1_chaos=True),
        "CS27_M2_E4_SitPyr_MacroExhDamp": _combine(sit_m2_macro_exh=(0.5, 0.65)),
        "CS27_M3_E4_SitPyr_BoxBreakVsDead": _combine(sit_m3_box=(0.5, 0.65)),
        "CS27_M4_E4_SitPyr_Combo": _combine(sit_m2_macro_exh=(0.5, 0.65), sit_m3_box=(0.5, 0.65)),
        # Incremental on CS-26 frontier
        "CS27_C1_Plus_SitPyrM2": _combine(lap12_damp=0.65, r3_afs_veto=True, sit_m2_macro_exh=(0.5, 0.65)),
        "CS27_C1_Plus_SitPyrM3": _combine(lap12_damp=0.65, r3_afs_veto=True, sit_m3_box=(0.5, 0.65)),
        "CS27_C4_Plus_SitPyrM3": _combine(lap12_damp=0.65, r3_afs_veto=True, pyr_mode="asym_shear", sit_m3_box=(0.5, 0.65)),
        "CS27_C3_Plus_SitPyrM3": _combine(lap12_damp=0.65, r3_afs_veto=True, pyr_mode="veto_shear_rescue", sit_m3_box=(0.5, 0.65)),
    }

    h1_out: dict[str, Any] = {}
    h2_out: dict[str, Any] = {}
    h3_out: dict[str, Any] = {}
    h4_e4m3_grid: list[dict[str, Any]] = []
    h4_c1m2_grid: list[dict[str, Any]] = []

    if include_full_analysis:
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2_1m = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))
        e4_b26 = [t for t in trades["CS22_E4_Combo_M1ChopDamper"] if int(t["entry_sec"]) >= b2_sec]
        c1_b26 = [t for t in trades["CS26_C1_Lap12_Plus_R3AFS"] if int(t["entry_sec"]) >= b2_sec]

        # --- H1: 5x5 Fast x Macro Situation Matrix + Phase-Transition Lead + Meta ICs ---
        print("  [H1] Auditing 5x5 Fast x Macro matrix, shear phase-lead & meta ICs...")
        df_idx_dom_f = sit_pyr["dominant_fast"]
        df_idx_dom_m = sit_pyr["dominant_macro"]
        m_valid_b26 = all_b26 & (df_idx_dom_f >= 0) & (df_idx_dom_m >= 0)
        tot_bars = max(int(np.sum(m_valid_b26)), 1)

        # Assign CS22_E4 B26 trades to (dominant_fast, dominant_macro) cell
        cell_trades: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for t in e4_b26:
            ii = int(np.searchsorted(ts_1h_close, int(t["entry_sec"]), side="right")) - 1
            if ii >= 0:
                key_c = (int(df_idx_dom_f[ii]), int(df_idx_dom_m[ii]))
                if key_c[0] >= 0 and key_c[1] >= 0:
                    cell_trades.setdefault(key_c, []).append(t)

        matrix_5x5 = []
        for fi in range(5):
            for mi in range(5):
                mc = m_valid_b26 & (df_idx_dom_f == fi) & (df_idx_dom_m == mi)
                cnt = int(np.sum(mc))
                sh_pct = 100.0 * cnt / tot_bars
                y2_m = float(np.nanmean(targets[6]["Y_I2_log_rv"][mc])) if cnt >= 20 else float("nan")
                y4e_m = float(np.nanmean(targets[6]["Y_I4_exhaust"][mc])) if cnt >= 20 else float("nan")
                y4r_m = float(np.nanmean(targets[6]["Y_I4_swing_rev"][mc])) if cnt >= 20 else float("nan")
                y5_m = float(np.nanmean(targets[6]["Y_I5_eff_ratio"][mc])) if cnt >= 20 else float("nan")
                ts_agg = _agg_subset(cell_trades.get((fi, mi), []))
                matrix_5x5.append({
                    "fast_idx": fi, "macro_idx": mi,
                    "fast_state": SHORT_STATES[fi], "macro_state": SHORT_STATES[mi],
                    "bar_share_pct": round(sh_pct, 2), "n_bars": cnt,
                    "mean_i2_rv_89h": None if not np.isfinite(y2_m) else round(y2_m, 4),
                    "mean_i4_exh_89h": None if not np.isfinite(y4e_m) else round(y4e_m, 4),
                    "mean_i4_swrev_89h": None if not np.isfinite(y4r_m) else round(y4r_m, 4),
                    "mean_i5_eff_89h": None if not np.isfinite(y5_m) else round(y5_m, 4),
                    "e4_b26": ts_agg,
                })

        # Phase-transition lead test: shear(S_c)[t] -> macro(S_c)[t+H] - macro(S_c)[t]
        phase_lead = []
        for sn in STATE_NAMES:
            sh = sit_pyr["channels"][sn]["shear"]
            mac = sit_pyr["channels"][sn]["macro"]
            row_p: dict[str, Any] = {"state": sn}
            for H in (24, 72, 144):
                dm = np.full(n_1h, np.nan, dtype=float)
                dm[:-H] = mac[H:] - mac[:-H]
                ic_h = _safe_ic(sh, dm, all_b26)
                b_pos = sum(1 for bn in ("B2", "B3", "B4", "B5", "B6") if np.isfinite(_safe_ic(sh, dm, block_masks[bn])) and _safe_ic(sh, dm, block_masks[bn]) > 0.0)
                row_p[f"ic_{H}h"] = None if not np.isfinite(ic_h) else round(ic_h, 4)
                row_p[f"bpos_{H}h"] = int(b_pos)
            phase_lead.append(row_p)

        # Meta-situation observables vs single-scale S(k=6) IC on I2*/I4*/I5*
        meta_ics = []
        meta_srcs = [
            ("sitpyr_coherence", sit_pyr["cross_scale_coherence"]),
            ("sitpyr_entropy", sit_pyr["cross_scale_entropy"]),
            ("sitpyr_shear_l2", sit_pyr["shear_l2_norm"]),
            ("sitpyr_s2_root", sit_pyr["channels"]["S2_MacroBox"]["root"]),
            ("sitpyr_s2_shear", sit_pyr["channels"]["S2_MacroBox"]["shear"]),
            ("sitpyr_s3_macro", sit_pyr["channels"]["S3_Exhaust"]["macro"]),
            ("sitpyr_s3_shear", sit_pyr["channels"]["S3_Exhaust"]["shear"]),
            ("single_k6_S2", sit_cal[6]["S2_MacroBox"]),
            ("single_k6_S3", sit_cal[6]["S3_Exhaust"]),
            ("single_k6_S4", sit_cal[6]["S4_Turbulence"]),
        ]
        for nm, arr in meta_srcs:
            meta_ics.append({
                "name": nm,
                "ic_i2_89h": round(_safe_ic(arr, targets[6]["Y_I2_log_rv"], all_b26), 4),
                "ic_i4_exh_89h": round(_safe_ic(arr, targets[6]["Y_I4_exhaust"], all_b26), 4),
                "ic_i4_swrev_89h": round(_safe_ic(arr, targets[6]["Y_I4_swing_rev"], all_b26), 4),
                "ic_i5_eff_89h": round(_safe_ic(arr, targets[6]["Y_I5_eff_ratio"], all_b26), 4),
            })
        h1_out = {"matrix_5x5": matrix_5x5, "phase_transition_lead": phase_lead, "meta_vs_single_ics": meta_ics}

        # --- H2: F8_SitPyr -> I2*/I4*/I5* (Pooled & Strict LOSO Lift) ---
        print("  [H2] Running F8_SitPyr (23 EVEN) Pooled & Strict LOSO lift audit...")
        stencils_f8 = _build_f8_sitpyr_stencils(stencils_base, sit_pyr, ks=EVAL_KS)
        fam_map_base = {
            "Y_I2_log_rv": tuple(TARGET_SPECIALIZED_FAMILIES["I2"]),
            "Y_I4_exhaust": tuple(TARGET_SPECIALIZED_FAMILIES["I4"]),
            "Y_I4_swing_rev": tuple(TARGET_SPECIALIZED_FAMILIES["I4"]),
            "Y_I5_eff_ratio": tuple(TARGET_SPECIALIZED_FAMILIES["I5"]),
        }
        h2_out = {}
        for tgt, is_clf in (
            ("Y_I2_log_rv", False),
            ("Y_I4_exhaust", True),
            ("Y_I4_swing_rev", True),
            ("Y_I5_eff_ratio", False),
        ):
            fb = fam_map_base[tgt]
            f8 = fb + ("F8_SitPyr",)
            score_fn = _safe_auc if is_clf else _safe_ic
            t_res: dict[str, Any] = {"metric": "AUROC" if is_clf else "IC", "modes": {}}
            for mode in ("pooled", "loso"):
                ab = run_universal_cross_scale_audit(stencils_base, targets, tgt, mode=mode, train_ks=EVAL_KS, test_ks=EVAL_KS, families=fb, fold_bounds=q_bounds, scale_reg_by_pool=True)
                af = run_universal_cross_scale_audit(stencils_f8, targets, tgt, mode=mode, train_ks=EVAL_KS, test_ks=EVAL_KS, families=f8, fold_bounds=q_bounds, scale_reg_by_pool=True)
                per_k = []
                for k in EVAL_KS:
                    vb = float(score_fn(ab["per_scale"][k]["oos_preds"], targets[k][tgt], all_b26))
                    vf = float(score_fn(af["per_scale"][k]["oos_preds"], targets[k][tgt], all_b26))
                    per_k.append({"k": k, "scale_k": EXTENDED_CASCADE_LADDER[k], "base": round(vb, 4), "f8": round(vf, 4), "lift": round(vf - vb, 4)})
                mean_b = float(np.mean([r["base"] for r in per_k]))
                mean_f = float(np.mean([r["f8"] for r in per_k]))
                n_imp = int(sum(1 for r in per_k if r["lift"] > 0.0))
                t_res["modes"][mode] = {
                    "mean_base": round(mean_b, 4), "mean_f8": round(mean_f, 4),
                    "mean_lift": round(mean_f - mean_b, 4), "improved_scales": n_imp, "per_scale": per_k,
                }
            h2_out[tgt] = t_res

        # --- H3: Situation Pyramid vs Single-Scale S(k) Trade Separation (CS22_E4 & CS26_C1) ---
        print("  [H3] Comparing Situation Pyramid (49) vs Single-Scale S(k)+S(k+2) (10) on E4 & C1...")
        feat_catalog: list[tuple[str, str, np.ndarray, np.ndarray]] = []
        # Single-scale (10): S1..S5 at focal k (5 R3, 7 1D) and k+2 (7 R3, 9 1D)
        for sn in STATE_NAMES:
            tag = sn.split("_")[0]
            feat_catalog.append((f"single_{tag}", "Single_Sk", sit_cal[5][sn], sit_cal[7][sn]))
            feat_catalog.append((f"single_kp2_{tag}", "Single_Sk", sit_cal[7][sn], sit_cal[9][sn]))
        # Situation Pyramid (49): 5 states x 9 pyr keys + 4 meta
        for sn in STATE_NAMES:
            tag = sn.split("_")[0]
            ch = sit_pyr["channels"][sn]
            for pk in ("root", "macro", "meso", "fast", "shear", "lap_01", "lap_12", "lap_23", "lap_34"):
                if pk in ch:
                    feat_catalog.append((f"sitpyr_{tag}_{pk}", "SitPyr", ch[pk], ch[pk]))
        for mk in ("cross_scale_coherence", "cross_scale_entropy", "shear_l2_norm", "fast_macro_match"):
            feat_catalog.append((f"sitpyr_{mk}", "SitPyr", sit_pyr[mk], sit_pyr[mk]))

        for bname, tr_book in (("CS22_E4", e4_b26), ("CS26_C1", c1_b26)):
            nb = len(tr_book)
            es_b = np.array([int(t["entry_sec"]) for t in tr_book], dtype=np.int64)
            is_r3_b = np.array([str(t["reason"]).startswith("R3:") for t in tr_book], dtype=bool)
            gy_b = np.array([float(t["gross_ret"]) for t in tr_book], dtype=float)
            wb_b = np.array([float(t["weight"]) for t in tr_book], dtype=float)
            blks_b = np.array([_block_of_sec(int(s)) for s in es_b])
            md_b = np.isin(blks_b, ["B2", "B3", "B4"])
            mc_b = np.isin(blks_b, ["B5", "B6"])
            gr_d = _residualize(gy_b[md_b], wb_b[md_b])
            gr_c = _residualize(gy_b[mc_b], wb_b[mc_b])
            gr_a = _residualize(gy_b, wb_b)

            rows_b = []
            for nm, grp, ar3, a1d in feat_catalog:
                fv = np.array([_lookup_causal(ts_1h_close, ar3 if is_r3_b[i] else a1d, int(es_b[i])) for i in range(nb)], dtype=float)
                fin = np.isfinite(fv) & np.isfinite(gy_b)
                if int(np.sum(fin)) < 60 or float(np.nanstd(fv[fin])) <= 1e-12:
                    continue
                d_ic = _safe_ic(fv[md_b], gr_d)
                c_ic = _safe_ic(fv[mc_b], gr_c)
                a_ic = _safe_ic(fv, gr_a)
                mi_v = float(mutual_info_regression(fv[fin].reshape(-1, 1), gy_b[fin], random_state=42)[0])
                qs = np.nanpercentile(fv[fin], [25, 50, 75])
                qpfs = []
                for qb in range(4):
                    lo = -np.inf if qb == 0 else qs[qb - 1]
                    hi = np.inf if qb == 3 else qs[qb]
                    qt = [tr_book[i] for i in range(nb) if np.isfinite(fv[i]) and (lo <= fv[i] < hi if qb < 3 else lo <= fv[i] <= hi)]
                    qpfs.append(_agg_subset(qt)["pf"])
                rows_b.append({
                    "name": nm, "group": grp,
                    "disc_res_ic": None if not np.isfinite(d_ic) else round(d_ic, 4),
                    "conf_res_ic": None if not np.isfinite(c_ic) else round(c_ic, 4),
                    "all_res_ic": None if not np.isfinite(a_ic) else round(a_ic, 4),
                    "same_sign_conf": bool(np.isfinite(d_ic) and np.isfinite(c_ic) and d_ic * c_ic > 0.0),
                    "mi_gross": round(mi_v, 4),
                    "q_pfs": [round(x, 2) for x in qpfs],
                    "q_pf_spread": round(float(max(qpfs) - min(qpfs)), 2),
                })

            sg_rows = [r for r in rows_b if r["group"] == "Single_Sk"]
            sp_rows = [r for r in rows_b if r["group"] == "SitPyr"]
            top_sp = sorted(sp_rows, key=lambda r: abs(r["disc_res_ic"] or 0.0), reverse=True)[:10]
            top_sg = sorted(sg_rows, key=lambda r: abs(r["disc_res_ic"] or 0.0), reverse=True)[:5]
            h3_out[bname] = {
                "n_trades": nb,
                "single_mean_abs_res_ic": round(float(np.mean([abs(r["all_res_ic"] or 0.0) for r in sg_rows])), 4),
                "sitpyr_mean_abs_res_ic": round(float(np.mean([abs(r["all_res_ic"] or 0.0) for r in sp_rows])), 4),
                "single_max_mi": round(float(max(r["mi_gross"] for r in sg_rows)), 4),
                "sitpyr_max_mi": round(float(max(r["mi_gross"] for r in sp_rows)), 4),
                "sitpyr_top10_rep": int(sum(1 for r in top_sp if r["same_sign_conf"])),
                "single_top5_rep": int(sum(1 for r in top_sg if r["same_sign_conf"])),
                "top10_sitpyr_disc": top_sp,
                "top5_single_disc": top_sg,
                "all_rows_compact": rows_b,
            }

        # --- H4: 4x4 Plateaus (E4+M3 and C1+M2) ---
        print("  [H4] Running E4+M3 & C1+M2 4x4 plateau grids...")
        for dbz in (0.0, 0.35, 0.70, 1.05):
            for dm in (0.55, 0.65, 0.75, 0.85):
                trg = _combine(sit_m3_box=(dbz, dm))
                mg = exp220._grid_stats(trg, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
                sg = _summarize_subset(trg, use_60bps=False)
                h4_e4m3_grid.append({
                    "dead_box_z": dbz, "damp_mult": dm,
                    "pf": round(float(sg["pf"]), 2), "tot40": round(float(mg["tot40"]), 2),
                    "mdd": round(float(mg["mdd"]), 2), "calmar": round(float(mg["calmar"]), 2),
                    "b26_cal": round(float(mg["calmar_b26"]), 2),
                })

        for z3 in (0.0, 0.35, 0.70, 1.05):
            for dm in (0.55, 0.65, 0.75, 0.85):
                trg = _combine(lap12_damp=0.65, r3_afs_veto=True, sit_m2_macro_exh=(z3, dm))
                mg = exp220._grid_stats(trg, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
                sg = _summarize_subset(trg, use_60bps=False)
                h4_c1m2_grid.append({
                    "macro_s3_z": z3, "damp_mult": dm,
                    "pf": round(float(sg["pf"]), 2), "tot40": round(float(mg["tot40"]), 2),
                    "mdd": round(float(mg["mdd"]), 2), "calmar": round(float(mg["calmar"]), 2),
                    "b26_cal": round(float(mg["calmar_b26"]), 2),
                })

    return {
        "df_1d": df_1d,
        "base_ctx": base_ctx,
        "sit_pyr": sit_pyr,
        "trades": trades,
        "h1_physics": h1_out,
        "h2_f8_lift": h2_out,
        "h3_trade_sep": h3_out,
        "h4_e4m3_grid": h4_e4m3_grid,
        "h4_c1m2_grid": h4_c1m2_grid,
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
    core_sh = run_cs27_core(df_1h_s, df_1m_s, include_full_analysis=False)

    sp_ref, sp_sh = core_ref["sit_pyr"], core_sh["sit_pyr"]
    sp_caus = 0.0
    for sn in STATE_NAMES:
        for pk in ("root", "macro", "fast", "shear", "lap_12"):
            sp_caus = max(sp_caus, _max_abs_diff_strict(sp_ref["channels"][sn][pk], sp_sh["channels"][sn][pk], sl_pre))
    for mk in ("cross_scale_coherence", "cross_scale_entropy", "shear_l2_norm"):
        sp_caus = max(sp_caus, _max_abs_diff_strict(sp_ref[mk], sp_sh[mk], sl_pre))

    strat_caus = 0.0
    for sn in core_ref["trades"]:
        ta = [t for t in core_ref["trades"][sn] if int(t["exit_sec"]) < shock_sec]
        tb = [t for t in core_sh["trades"][sn] if int(t["exit_sec"]) < shock_sec]
        assert len(ta) == len(tb), f"Causality count mismatch {sn}"
        for a, b in zip(ta, tb):
            strat_caus = max(strat_caus, abs(a["weight"] - b["weight"]), abs(a["net_ret_40"] - b["net_ret_40"]))
    assert max(sp_caus, strat_caus) == 0.0, f"Causality failed: sp={sp_caus}, strat={strat_caus}"

    p0 = float(df_1h["close"].iloc[0])
    df_1h_d = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_d = invert_ohlc_log_dual(df_1m, p0=p0)
    core_du = run_cs27_core(df_1h_d, df_1m_d, include_full_analysis=False)

    sp_du = core_du["sit_pyr"]
    sp_even_err = 0.0
    for sn in STATE_NAMES:
        for pk in ("root", "macro", "fast", "shear", "lap_12"):
            sp_even_err = max(sp_even_err, _max_abs_diff_strict(sp_ref["channels"][sn][pk], sp_du["channels"][sn][pk], slice(None)))
    for mk in ("cross_scale_coherence", "cross_scale_entropy", "shear_l2_norm"):
        sp_even_err = max(sp_even_err, _max_abs_diff_strict(sp_ref[mk], sp_du[mk], slice(None)))
    dom_mismatch = sum(int(np.sum(sp_ref[dk] != sp_du[dk])) for dk in ("dominant_fast", "dominant_meso", "dominant_macro", "dominant_root"))
    assert sp_even_err < 1e-10 and dom_mismatch == 0, f"SitPyr dual err={sp_even_err}, dom_mismatch={dom_mismatch}"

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
        f"  [PASS] CS-27 Causality == 0.0 (SitPyr={sp_caus:.1e}, Strat={strat_caus:.1e}) | "
        f"Dual < 1e-10 (SitPyr={sp_even_err:.2e}, dom_mm={dom_mismatch}, Strat {len(strat_sym)}/{len(strat_sym)}) in {time.time() - t0:.1f}s"
    )
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "sitpyr_causality_max_diff": sp_caus,
        "strategy_causality_max_diff": strat_caus,
        "sitpyr_dual_even_max_err": sp_even_err,
        "sitpyr_dom_mismatches": dom_mismatch,
        "strategy_dual_symmetry": strat_sym,
        "all_invariants_passed": True,
    }


# ==============================================================================
# 3. PLOTTING (4 FIGURES)
# ==============================================================================

def _plot_cs27_figures(core: dict[str, Any], raw_metrics: dict[str, Any]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Fig 1: H1 5x5 Fast x Macro Matrix (Share / Exhaustion / E4 PF) + Phase-Transition Lead IC
    fig1, axes1 = plt.subplots(1, 3, figsize=(17.6, 5.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.05]})
    m5 = core["h1_physics"]["matrix_5x5"]
    mat_ex = np.full((5, 5), np.nan)
    mat_pf = np.full((5, 5), np.nan)
    txt_ex = [["" for _ in range(5)] for _ in range(5)]
    txt_pf = [["" for _ in range(5)] for _ in range(5)]
    for r in m5:
        fi, mi = r["fast_idx"], r["macro_idx"]
        mat_ex[fi, mi] = np.nan if r["mean_i4_exh_89h"] is None else r["mean_i4_exh_89h"] * 100.0
        txt_ex[fi][mi] = f"{r['bar_share_pct']:.1f}%\nExh {mat_ex[fi, mi]:.0f}%" if np.isfinite(mat_ex[fi, mi]) else f"{r['bar_share_pct']:.1f}%"
        pf_v = r["e4_b26"]["pf"]
        n_v = r["e4_b26"]["n"]
        mat_pf[fi, mi] = min(pf_v, 6.0) if n_v >= 2 else np.nan
        txt_pf[fi][mi] = f"n={n_v}\nPF {pf_v:.1f}" if n_v >= 1 else "n=0"

    for ax, mat, tx, ttl, cmap in (
        (axes1[0], mat_ex, txt_ex, "A. 5x5 Fast×Macro (占有率 / 89h枯渇率%)", "YlOrRd"),
        (axes1[1], mat_pf, txt_pf, "B. 5x5 Fast×Macro (CS22_E4 B26 PF)", "YlGnBu"),
    ):
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks(np.arange(5)); ax.set_xticklabels([f"M:{s}" for s in SHORT_STATES])
        ax.set_yticks(np.arange(5)); ax.set_yticklabels([f"F:{s}" for s in SHORT_STATES])
        vmin = float(np.nanmin(mat)) if np.any(np.isfinite(mat)) else 0.0
        vmax = float(np.nanmax(mat)) if np.any(np.isfinite(mat)) else 1.0
        for i in range(5):
            for j in range(5):
                nv = (mat[i, j] - vmin) / max(vmax - vmin, 1e-9) if np.isfinite(mat[i, j]) else 0.0
                ax.text(j, i, tx[i][j], ha="center", va="center", fontsize=6.9, color=("white" if nv > 0.60 else "#111111"))
        ax.set_title(ttl, fontweight="bold")
        fig1.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    pl = core["h1_physics"]["phase_transition_lead"]
    xp = np.arange(len(pl))
    for off, hk, col, lb in ((-0.25, "ic_24h", "#38bdf8", "H=24h"), (0.0, "ic_72h", "#2563eb", "H=72h"), (0.25, "ic_144h", "#1e3a8a", "H=144h")):
        axes1[2].bar(xp + off, [r[hk] or 0.0 for r in pl], width=0.24, color=col, label=lb)
    axes1[2].axhline(0.0, color="black", lw=0.8)
    axes1[2].set_xticks(xp); axes1[2].set_xticklabels(SHORT_STATES)
    axes1[2].set_ylabel("Spearman IC (shear → Δmacro)")
    axes1[2].set_title("C. shear(S_c) の位相転換先行予測力", fontweight="bold")
    axes1[2].legend(loc="best"); axes1[2].grid(axis="y", alpha=0.25)
    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs27_h1_5x5_fast_macro_situation_matrix.png", bbox_inches="tight")
    plt.close(fig1)

    # Fig 2: H2 F8_SitPyr Pooled & Strict LOSO Lift on I2*/I4*/I5*
    fig2, axes2 = plt.subplots(2, 2, figsize=(14.4, 8.2))
    tgts = [("Y_I2_log_rv", "I2* (log RV, IC)"), ("Y_I4_exhaust", "I4* Exhaust (AUROC)"), ("Y_I4_swing_rev", "I4* SwingRev (AUROC)"), ("Y_I5_eff_ratio", "I5* EffRatio (IC)")]
    for ax, (tk, ttl) in zip(axes2.flat, tgts):
        pk_p = core["h2_f8_lift"][tk]["modes"]["pooled"]["per_scale"]
        pk_l = core["h2_f8_lift"][tk]["modes"]["loso"]["per_scale"]
        xk = np.arange(len(pk_p))
        ax.bar(xk - 0.18, [r["lift"] for r in pk_p], width=0.34, color="#2563eb", label=f"Pooled Δ (mean {core['h2_f8_lift'][tk]['modes']['pooled']['mean_lift']:+.4f})")
        ax.bar(xk + 0.18, [r["lift"] for r in pk_l], width=0.34, color="#dc2626", label=f"Strict LOSO Δ (mean {core['h2_f8_lift'][tk]['modes']['loso']['mean_lift']:+.4f})")
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_xticks(xk); ax.set_xticklabels([f"{r['scale_k']}h" for r in pk_p])
        ax.set_ylabel("F8_SitPyr − Base")
        ax.set_title(ttl, fontweight="bold")
        ax.legend(loc="best", fontsize=7.4); ax.grid(axis="y", alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs27_h2_f8_sitpyr_universal_lift.png", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: H3 Situation Pyramid vs Single-Scale S(k) Discovery vs Confirmation
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(15.8, 5.2), gridspec_kw={"width_ratios": [1.0, 1.15]})
    rows_e4 = core["h3_trade_sep"]["CS22_E4"]["all_rows_compact"]
    sg_e4 = [r for r in rows_e4 if r["group"] == "Single_Sk"]
    sp_e4 = [r for r in rows_e4 if r["group"] == "SitPyr"]
    ax3a.scatter([r["disc_res_ic"] for r in sg_e4], [r["conf_res_ic"] for r in sg_e4], s=58, marker="D", color="#6b7280", label=f"Single S(k) (n={len(sg_e4)})")
    ax3a.scatter([r["disc_res_ic"] for r in sp_e4], [r["conf_res_ic"] for r in sp_e4], s=32, alpha=0.72, color="#2563eb", label=f"Situation Pyramid (n={len(sp_e4)})")
    ax3a.axhline(0.0, color="black", ls="--", lw=0.8); ax3a.axvline(0.0, color="black", ls="--", lw=0.8)
    ax3a.set_xlabel("Discovery (B2..B4) Residual IC")
    ax3a.set_ylabel("Confirmation (B5..B6) Residual IC")
    ax3a.set_title("A. CS22_E4: Situation Pyramid vs 単一スケール S(k)", fontweight="bold")
    ax3a.legend(loc="best"); ax3a.grid(alpha=0.25)

    t10_c1 = core["h3_trade_sep"]["CS26_C1"]["top10_sitpyr_disc"][::-1]
    yc = np.arange(len(t10_c1))
    ax3b.barh(yc + 0.18, [r["disc_res_ic"] or 0.0 for r in t10_c1], height=0.35, color="#2563eb", label="Discovery (B2..B4)")
    ax3b.barh(yc - 0.18, [r["conf_res_ic"] or 0.0 for r in t10_c1], height=0.35, color="#dc2626", label="Confirmation (B5..B6)")
    ax3b.axvline(0.0, color="black", lw=0.8)
    ax3b.set_yticks(yc); ax3b.set_yticklabels([f"{r['name'][:26]} (MI {r['mi_gross']:.2f})" for r in t10_c1], fontsize=6.9)
    ax3b.set_xlabel("Residual IC (vs gross_ret | w_c1)")
    ax3b.set_title("B. CS26_C1 残存取引に対する SitPyr Top-10", fontweight="bold")
    ax3b.legend(loc="best"); ax3b.grid(axis="x", alpha=0.25)
    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs27_h3_sitpyr_vs_single_scale_disc_conf.png", bbox_inches="tight")
    plt.close(fig3)

    # Fig 4: H4 4x4 Plateaus & Frontier
    fig4, (ax4a, ax4b, ax4c) = plt.subplots(1, 3, figsize=(17.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.1]})
    for ax, grid, rk, ck, ttl in (
        (ax4a, core["h4_e4m3_grid"], "dead_box_z", "damp_mult", "A. E4+M3 BoxBreakVsDead 4x4"),
        (ax4b, core["h4_c1m2_grid"], "macro_s3_z", "damp_mult", "B. C1+M2 MacroExhDamp 4x4"),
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
        ax.set_xticks(np.arange(len(cs))); ax.set_xticklabels([f"d={v:.2f}" for v in cs])
        ax.set_yticks(np.arange(len(rs))); ax.set_yticklabels([f"z={v:.2f}" for v in rs])
        for i in range(len(rs)):
            for j in range(len(cs)):
                nv = (mat[i, j] - vmin) / max(vmax - vmin, 1e-9)
                ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=6.7, color=("white" if nv > 0.58 else "#111111"))
        ax.set_title(ttl, fontweight="bold")
        fig4.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    for sk, rm in raw_metrics.items():
        col = "#7f7f7f" if sk.startswith("CS22") else ("#16a34a" if sk.startswith("CS26") else ("#2563eb" if sk.startswith("CS27_M") else "#d62728"))
        ax4c.scatter(rm["mtm_calmar"], rm["b26_oos"]["calmar"], color=col, s=68)
        ax4c.annotate(sk.replace("CS27_", "").replace("CS26_", "").replace("CS22_", "")[:14], (rm["mtm_calmar"], rm["b26_oos"]["calmar"]), fontsize=6.2, xytext=(4, 3), textcoords="offset points")
    c1 = raw_metrics["CS26_C1_Lap12_Plus_R3AFS"]
    ax4c.axvline(c1["mtm_calmar"], color="green", ls="--", lw=0.8)
    ax4c.axhline(c1["b26_oos"]["calmar"], color="green", ls="--", lw=0.8)
    ax4c.set_xlabel("Full 75M Calmar"); ax4c.set_ylabel("B26 OOS Calmar")
    ax4c.set_title("C. H4 フロンティア比較", fontweight="bold"); ax4c.grid(alpha=0.25)
    fig4.tight_layout()
    fig4.savefig(PLOTS_DIR / "obs_cs27_h4_portfolio_frontier_and_plateau.png", bbox_inches="tight")
    plt.close(fig4)


# ==============================================================================
# 4. MAIN
# ==============================================================================

def main() -> None:
    t0 = time.time()
    print("[CS-27] Loading strictly sealed BTCUSD Dev Universe...")
    df_1h, df_1m = load_sealed_wf_universe()
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    print("[CS-27] Running core suite (H1..H4)...")
    core = run_cs27_core(df_1h, df_1m, include_full_analysis=True)

    print("[CS-27] Running mandatory causality & dual log-symmetry invariants...")
    inv = run_invariants_audit(df_1h, df_1m, core)

    print("[CS-27] Scoring all strategies on exact 1m MTM...")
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
    max_align_err = 0.0
    for sn, tr_l in core["trades"].items():
        _eq, mdd, _pk, term_mtm_adj, d_ret_ser = _build_1m_mtm_and_daily(tr_l, ts_1m_sec, c_1m, d_idx)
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
            f"  {sn:34s} N={s40['n']:3d} WR={s40['wr']:4.1f}% PF={s40['pf']:4.2f} "
            f"Tot40={s40['tot']:+7.2f}% DD={mdd:+6.2f}% Cal={cal:4.2f} "
            f"B4={b_eq['B4']:+6.2f}% B26Cal={mb['calmar_b26']:4.2f} Purg={b_pos}/6 p={pv:.4f}"
        )

    assert max_align_err < 1e-4, f"1m MTM alignment failed: {max_align_err}"
    inv["max_1m_mtm_align_err"] = float(max_align_err)

    print("[CS-27] Generating 4 plots...")
    _plot_cs27_figures(core, raw_metrics)

    e4_cal = raw_metrics["CS22_E4_Combo_M1ChopDamper"]["mtm_calmar"]
    e4_b26 = raw_metrics["CS22_E4_Combo_M1ChopDamper"]["b26_oos"]["calmar"]
    c1_cal = raw_metrics["CS26_C1_Lap12_Plus_R3AFS"]["mtm_calmar"]
    c1_b26 = raw_metrics["CS26_C1_Lap12_Plus_R3AFS"]["b26_oos"]["calmar"]
    p_e4m3_both = sum(1 for r in core["h4_e4m3_grid"] if r["calmar"] > e4_cal and r["b26_cal"] > e4_b26)
    p_c1m2_both = sum(1 for r in core["h4_c1m2_grid"] if r["calmar"] > c1_cal and r["b26_cal"] > c1_b26)

    payload = _clean_json({
        "issue": 234,
        "experiment_id": "CS-27",
        "holdout_sealed_after": str(HOLDOUT_START),
        "dataset": {
            "n_1h": len(df_1h), "n_1m": len(df_1m),
            "start_1h": str(df_1h.index.min()), "end_1h": str(df_1h.index.max()),
        },
        "invariants": inv,
        "strategies": raw_metrics,
        "h1_situation_pyramid_physics": core["h1_physics"],
        "h2_f8_sitpyr_lift": core["h2_f8_lift"],
        "h3_sitpyr_vs_single_scale": core["h3_trade_sep"],
        "h4_plateaus": {
            "e4_m3_grid": core["h4_e4m3_grid"],
            "e4_m3_beats_both": p_e4m3_both,
            "c1_m2_grid": core["h4_c1m2_grid"],
            "c1_m2_beats_both": p_c1m2_both,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    })
    out_json = EXP_DIR / "metrics.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[CS-27] DONE in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
