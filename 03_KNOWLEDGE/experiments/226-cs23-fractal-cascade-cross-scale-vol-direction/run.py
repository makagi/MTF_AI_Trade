#!/usr/bin/env python3
"""CS-23 (#226): Fractal Cascade Cross-Scale Vol x Direction, Pyramid Hierarchical Convolution & Upgraded I2 / I1_cond* Audit.

Executes 4 pre-registered stages on the strictly sealed BTCUSD Dev Universe (< 2026-04-01):
  - H1: Scale-relative offset profile Delta = u - k in [-2..+6] across target scales k in (2..6)
        (Causal vs Oracle Hi/Lo ceiling) + Adjacent k+1 vs Skipped k+2..k+5 vs Triad vs
        5-Layer Recursive Pyramid Hierarchical Convolution (L0[9]->L4[1], Laplacian bands)
        + 9x9 pred_I2_log_rv(u) -> Y_I4_swing_rev / Y_I4_exhaust matrix.
  - H2: Upgraded Scale-Relative Cascade-Pyramid Volatility Predictor Y_I2_log_rv_v2
        (F6_Cascade_Pyramid: HAR cascade log-RV/log-ATR ratios, local 7-scale Gaussian+Laplacian
        pyramid, squeeze-to-expansion cascade diffs + optional causal 1m micro-vol ablation).
  - H3: Universal Weight-Shared Conditional Direction Model I1_cond*(t|k) with strict ODD
        dual-symmetry (RMS-only purged Ridge, zero intercept) across k in (2..6) in Pooled & LOSO.
  - H4: Portfolio integration on CS22_E4_Combo_M1ChopDamper (Cal 6.21 / B26Cal 4.72) and
        Zero-32f CS22_Base_Pure0, including standalone B26 PF separation & 4x4 plateau grid.

ZERO SA_1DShield, ZERO 4h_sa_flip, ZERO hardcoded 144h/233h anchors, Final Holdout >= 2026-04-01 SEALED.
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
from src.mtf_bb_field import TRIAD_KERNEL, convolve_triad_layer, invert_ohlc_log_dual
from src.scale_relative import (
    FEATURE_FAMILIES,
    TARGET_SPECIALIZED_FAMILIES,
    _expanding_causal_z,
    build_scale_covariant_targets,
    build_scale_relative_stencil,
    classify_scale_k_situation,
    compute_scale_ladder_state,
    run_universal_cross_scale_audit,
)


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs23", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp173 = _load_mod("exp173_cs23", "03_KNOWLEDGE/experiments/173-cs03-pyramid-convolution-and-core-evolution/run.py")
exp181 = _load_mod("exp181_cs23", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs23", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs23", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs23", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs23", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp200 = _load_mod("exp200_cs23", "03_KNOWLEDGE/experiments/200-cs14-parent-tide-structural-exit/run.py")
exp214 = _load_mod("exp214_cs23", "03_KNOWLEDGE/experiments/214-cs17-sleeve-matched-scale-and-mor212-structure/run.py")
exp216 = _load_mod("exp216_cs23", "03_KNOWLEDGE/experiments/216-cs18-hocap-coil-frontier-and-universal-i4v2/run.py")
exp220 = _load_mod("exp220_cs23", "03_KNOWLEDGE/experiments/220-cs20-mor212h2-ix-s2box-i2rv/run.py")
exp222 = _load_mod("exp222_cs23", "03_KNOWLEDGE/experiments/222-cs21-r3-ixcap-s2box-and-s1vol/run.py")
exp224 = _load_mod("exp224_cs23", "03_KNOWLEDGE/experiments/224-cs22-1m-microstructure-utility/run.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)

CASCADE_LADDER: tuple[int, ...] = (5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181)
FOCAL_KS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10)  # 9 focal scales (odd length for 5-layer pyramid)
COND_TARGET_KS: tuple[int, ...] = (2, 3, 4, 5, 6)

load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
to_unix_sec = exp171.to_unix_sec
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
_lookup_causal = exp216._lookup_causal
_clean_json = exp216._clean_json


# ==============================================================================
# 1. PURE STATISTICAL HELPERS (B2..B6 SAFE)
# ==============================================================================

def safe_ic(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    m = mask & np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 100:
        return float("nan")
    xv, yv = x[m], y[m]
    if float(np.std(xv)) <= 1e-12 or float(np.std(yv)) <= 1e-12:
        return float("nan")
    val = float(spearmanr(xv, yv).statistic)
    return val if np.isfinite(val) else float("nan")


def safe_auc(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    m = mask & np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 100 or len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], x[m]))


def eval_signal_b26(
    sig: np.ndarray,
    y_ret: np.ndarray,
    all_b26: np.ndarray,
    block_masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    ics = [safe_ic(sig, y_ret, block_masks[b]) for b in ("B2", "B3", "B4", "B5", "B6")]
    n_pos = int(sum(1 for v in ics if np.isfinite(v) and v > 0.0))
    ov = safe_ic(sig, y_ret, all_b26)
    m = all_b26 & np.isfinite(sig) & np.isfinite(y_ret) & (np.abs(sig) > 1e-12)
    nn = int(np.sum(m))
    if nn >= 50:
        pnl = np.sign(sig[m]) * y_ret[m]
        bps = float(np.mean(pnl) * 10000.0)
        wr = float(np.mean(pnl > 0.0) * 100.0)
    else:
        bps, wr = float("nan"), float("nan")
    return {
        "ic": None if not np.isfinite(ov) else round(ov, 5),
        "b_pos": n_pos,
        "b_ics": [None if not np.isfinite(v) else round(v, 4) for v in ics],
        "mean_bps": None if not np.isfinite(bps) else round(bps, 2),
        "wr_pct": None if not np.isfinite(wr) else round(wr, 2),
        "n": nn,
    }


def _safe_nanmean_rows(mat: np.ndarray) -> np.ndarray:
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    s = np.sum(np.where(fin, mat, 0.0), axis=1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


# ==============================================================================
# 2. RECURSIVE 5-LAYER PYRAMID & CAUSAL 1M ALIGNMENT
# ==============================================================================

def compute_9scale_pyramid(
    ladder: dict[str, Any],
    z_rv: dict[int, np.ndarray],
    z_eff: dict[int, np.ndarray],
    focal_ks: tuple[int, ...] = FOCAL_KS,
) -> dict[str, dict[str, Any]]:
    """Apply NaN-tolerant 5-layer triad pyramid convolution L0[9]->L1[7]->L2[5]->L3[3]->L4[1]."""
    assert len(focal_ks) == 9
    scales_dict = ladder["scales"]
    scale_nums = [int(ladder["ladder"][k]) for k in focal_ks]

    chan_mats: dict[str, np.ndarray] = {
        "z_rv": np.column_stack([z_rv[k] for k in focal_ks]),
        "z_eff": np.column_stack([z_eff[k] for k in focal_ks]),
        "slope_mid": np.column_stack([scales_dict[S]["slope_mid"] for S in scale_nums]),
        "pos": np.column_stack([scales_dict[S]["pos"] for S in scale_nums]),
        "box_chop": np.column_stack([scales_dict[S]["box_chop"] for S in scale_nums]),
    }

    out: dict[str, dict[str, Any]] = {}
    for ch_name, l0 in chan_mats.items():
        layers = [l0]
        cur = l0
        while cur.shape[1] >= 3:
            cur = convolve_triad_layer(cur, kernel=TRIAD_KERNEL)
            layers.append(cur)
        # layers: [0]=9, [1]=7, [2]=5, [3]=3, [4]=1
        root = layers[4][:, 0].copy()
        macro = layers[3][:, 2].copy()   # Upper macro triad
        meso = layers[3][:, 1].copy()    # Center triad
        fast = layers[3][:, 0].copy()    # Lower fast triad
        continuum = _safe_nanmean_rows(np.hstack(layers[1:]))
        shear = fast - macro
        # Laplacian center bands across adjacent pyramid levels
        lap_01 = layers[0][:, 4] - layers[1][:, 3]
        lap_12 = layers[1][:, 3] - layers[2][:, 2]
        lap_23 = layers[2][:, 2] - layers[3][:, 1]
        lap_34 = layers[3][:, 1] - root
        out[ch_name] = {
            "layers": layers,
            "root": root,
            "macro": macro,
            "meso": meso,
            "fast": fast,
            "continuum": continuum,
            "shear": shear,
            "lap_01": lap_01,
            "lap_12": lap_12,
            "lap_23": lap_23,
            "lap_34": lap_34,
        }
    return out


def compute_1m_vol_eff_aligned(
    df_1m: pd.DataFrame,
    ts_1h_close: np.ndarray,
) -> dict[str, np.ndarray]:
    """Strictly causal & strictly EVEN dual-symmetric 1m vol/eff features aligned to 1H close."""
    ts_1m_open = to_unix_sec(pd.DatetimeIndex(df_1m.index))
    ts_1m_close = ts_1m_open + 60
    lc = np.log(df_1m["close"].to_numpy(dtype=float))
    lh = np.log(df_1m["high"].to_numpy(dtype=float))
    ll = np.log(df_1m["low"].to_numpy(dtype=float))
    n1 = len(lc)

    r1 = np.full(n1, np.nan, dtype=float)
    if n1 > 1:
        r1[1:] = lc[1:] - lc[:-1]
    r1_sq = r1 * r1
    abs_r1 = np.abs(r1)
    hl_sq = (lh - ll) ** 2

    rv60_mean = pd.Series(r1_sq).rolling(60, min_periods=60).mean().to_numpy(dtype=float)
    rv60_hourly = np.sqrt(np.maximum(rv60_mean * 60.0, 1e-16))

    park60_mean = pd.Series(hl_sq).rolling(60, min_periods=60).mean().to_numpy(dtype=float)
    park60_hourly = np.sqrt(np.maximum(park60_mean * 60.0 / (4.0 * math.log(2.0)), 1e-16))

    s_lc = pd.Series(lc)
    path60 = pd.Series(abs_r1).rolling(60, min_periods=60).sum().to_numpy(dtype=float)
    ret60 = (s_lc - s_lc.shift(60)).to_numpy(dtype=float)
    eff60 = np.clip(np.abs(ret60) / np.maximum(path60, 1e-8), 0.0, 1.0)

    path240 = pd.Series(abs_r1).rolling(240, min_periods=240).sum().to_numpy(dtype=float)
    ret240 = (s_lc - s_lc.shift(240)).to_numpy(dtype=float)
    eff240 = np.clip(np.abs(ret240) / np.maximum(path240, 1e-8), 0.0, 1.0)

    # Strict causal lookup: last completed 1m bar <= ts_1h_close[t]
    idx = np.searchsorted(ts_1m_close, ts_1h_close, side="right") - 1
    ok = idx >= 0
    safe_idx = np.where(ok, idx, 0)
    return {
        "rv60_hourly": np.where(ok, rv60_hourly[safe_idx], np.nan),
        "park60_hourly": np.where(ok, park60_hourly[safe_idx], np.nan),
        "eff60": np.where(ok, eff60[safe_idx], np.nan),
        "eff240": np.where(ok, eff240[safe_idx], np.nan),
    }


# ==============================================================================
# 3. AUGMENTED STENCILS: F6_Cascade_Pyramid (EVEN) & CONDITIONAL ODD BASIS
# ==============================================================================

def build_f6_cascade_stencils(
    ladder: dict[str, Any],
    base_stencils: dict[int, dict[str, Any]],
    m1_aligned: dict[str, np.ndarray] | None = None,
    focal_ks: tuple[int, ...] = FOCAL_KS,
) -> dict[int, dict[str, Any]]:
    """Append F6_Cascade_Pyramid EVEN features (zero absolute scales, strict dual-even)."""
    scales_dict = ladder["scales"]
    lad = ladder["ladder"]
    out: dict[int, dict[str, Any]] = {}

    for k in focal_ks:
        st = base_stencils[k]
        S_k = int(lad[k])
        s_k = scales_dict[S_k]
        atr_k = np.maximum(s_k["atr_s"], 1e-8)
        rv_k = np.maximum(s_k["rv"], 1e-8)
        offsets = (-2, -1, 0, 1, 2, 3, 4)

        f6: dict[str, np.ndarray] = {}
        # 1) HAR-style cascade log-RV & log-ATR ratios
        for d in (-2, -1, 1, 2, 3, 4):
            s_d = scales_dict[int(lad[k + d])]
            rv_d = np.maximum(s_d["rv"], 1e-8)
            atr_d = np.maximum(s_d["atr_s"], 1e-8)
            f6[f"casc_log_rv_ratio_{d:+d}"] = np.where(
                np.isfinite(s_d["rv"]) & np.isfinite(s_k["rv"]),
                np.log(rv_d / rv_k),
                np.nan,
            )
            f6[f"casc_log_atr_ratio_{d:+d}"] = np.where(
                np.isfinite(s_d["atr_s"]) & np.isfinite(s_k["atr_s"]),
                np.log(atr_d / atr_k),
                np.nan,
            )

        # 2) Local 7-scale Gaussian & Laplacian Pyramid over [k-2..k+4] -> L1[5] -> L2[3] -> L3[1]
        def _local_7scale_mat(extractor) -> np.ndarray:
            return np.column_stack([extractor(scales_dict[int(lad[k + d])]) for d in offsets])

        ch_mats = {
            "logrv": _local_7scale_mat(
                lambda sd: np.where(np.isfinite(sd["rv"]) & np.isfinite(s_k["atr_s"]), np.log(np.maximum(sd["rv"], 1e-8) / atr_k), np.nan)
            ),
            "wnorm": _local_7scale_mat(lambda sd: sd["width_norm"]),
            "sq": _local_7scale_mat(lambda sd: sd["sq_pct"]),
            "chop": _local_7scale_mat(lambda sd: sd["box_chop"]),
        }
        for cname, l0 in ch_mats.items():
            l1 = convolve_triad_layer(l0, kernel=TRIAD_KERNEL)  # (T, 5), center=2
            l2 = convolve_triad_layer(l1, kernel=TRIAD_KERNEL)  # (T, 3), center=1
            l3 = convolve_triad_layer(l2, kernel=TRIAD_KERNEL)  # (T, 1), root=0
            f6[f"pyr_{cname}_l1c"] = l1[:, 2]
            f6[f"pyr_{cname}_l2c"] = l2[:, 1]
            f6[f"pyr_{cname}_l3r"] = l3[:, 0]
            f6[f"pyr_{cname}_lap01"] = l0[:, 2] - l1[:, 2]
            f6[f"pyr_{cname}_lap12"] = l1[:, 2] - l2[:, 1]
            f6[f"pyr_{cname}_lap23"] = l2[:, 1] - l3[:, 0]
            f6[f"pyr_{cname}_par_sub"] = _safe_nanmean_rows(l0[:, 3:7]) - _safe_nanmean_rows(l0[:, 0:2])

        # 3) Squeeze-to-expansion cascade differentials
        s_p2 = scales_dict[int(lad[k + 2])]
        s_p4 = scales_dict[int(lad[k + 4])]
        f6["casc_sq_diff_p2"] = s_k["sq_pct"] - s_p2["sq_pct"]
        f6["casc_sq_diff_p4"] = s_k["sq_pct"] - s_p4["sq_pct"]
        f6["casc_exp_diff_p2"] = s_k["exp_rate"] - s_p2["exp_rate"]
        f6["casc_exp_diff_p4"] = s_k["exp_rate"] - s_p4["exp_rate"]

        # 4) Optional strictly causal 1m micro-vol / efficiency
        if m1_aligned is not None:
            fin_ak = np.isfinite(s_k["atr_s"]) & (s_k["atr_s"] > 1e-8)
            f6["m1_rv60_vs_atrk"] = np.where(
                fin_ak & np.isfinite(m1_aligned["rv60_hourly"]),
                np.log(np.maximum(m1_aligned["rv60_hourly"], 1e-8) / atr_k),
                np.nan,
            )
            f6["m1_park60_vs_atrk"] = np.where(
                fin_ak & np.isfinite(m1_aligned["park60_hourly"]),
                np.log(np.maximum(m1_aligned["park60_hourly"], 1e-8) / atr_k),
                np.nan,
            )
            f6["m1_eff60_bar"] = m1_aligned["eff60"]
            f6["m1_eff240_bar"] = m1_aligned["eff240"]

        f6_names = list(f6.keys())
        f6_mat = np.column_stack([f6[nm] for nm in f6_names])
        new_even_names = list(st["even_names"]) + f6_names
        new_even_mat = np.hstack([st["even_mat"], f6_mat])
        new_families = dict(st["families"])
        new_families["F6_Cascade_Pyramid"] = f6_names

        out[k] = {
            **st,
            "even_names": new_even_names,
            "even_mat": new_even_mat,
            "families": new_families,
        }
    return out


def build_cond_odd_stencils(
    ladder: dict[str, Any],
    base_stencils: dict[int, dict[str, Any]],
    pred_rv: dict[int, np.ndarray],
    z_rv: dict[int, np.ndarray],
    z_eff: dict[int, np.ndarray],
    cond_ks: tuple[int, ...] = COND_TARGET_KS,
) -> dict[int, dict[str, Any]]:
    """Build strictly ODD, scale-relative cross-scale conditional directional stencils for Y_I1_ret."""
    scales_dict = ladder["scales"]
    lad = ladder["ladder"]
    lc = ladder["lc"]
    out: dict[int, dict[str, Any]] = {}

    for k in cond_ks:
        st = base_stencils[k]
        s_k = scales_dict[int(lad[k])]
        slp_k = s_k["slope_mid"]
        pos_k = s_k["pos"]
        s_p4 = scales_dict[int(lad[k + 4])]

        # Local 7-scale ODD pyramid on slope_mid across [k-2..k+4]
        l0_slp = np.column_stack([scales_dict[int(lad[k + d])]["slope_mid"] for d in (-2, -1, 0, 1, 2, 3, 4)])
        l1_slp = convolve_triad_layer(l0_slp, kernel=TRIAD_KERNEL)
        l2_slp = convolve_triad_layer(l1_slp, kernel=TRIAD_KERNEL)
        l3_slp = convolve_triad_layer(l2_slp, kernel=TRIAD_KERNEL)

        # Parent skip-triad zRV(k+2, k+3, k+4) & zEff(k+2, k+3, k+4)
        zrv_t234 = 0.30 * z_rv[k + 2] + 0.40 * z_rv[k + 3] + 0.30 * z_rv[k + 4]
        zeff_t234 = 0.30 * z_eff[k + 2] + 0.40 * z_eff[k + 3] + 0.30 * z_eff[k + 4]

        # Stretch saturation vs parent k+4 predicted vol envelope (strictly EVEN)
        hat_vol_p4 = np.maximum(s_p4["sigma"] * np.exp(np.clip(pred_rv[k + 4], -2.0, 2.0)), 1e-8)
        stretch_p4 = np.abs(lc - s_p4["mid"]) / hat_vol_p4
        gate_stretch_p4 = 1.0 / (1.0 + np.exp(-np.clip(stretch_p4 - 1.0, -20.0, 20.0)))

        odd_cols_map: dict[str, np.ndarray] = {
            # Local & cascade odd directional basis (strictly ODD)
            "slp_k": slp_k,
            "pos_k": pos_k,
            "slp_m1": scales_dict[int(lad[k - 1])]["slope_mid"],
            "slp_p1": scales_dict[int(lad[k + 1])]["slope_mid"],
            "slp_p2": scales_dict[int(lad[k + 2])]["slope_mid"],
            "slp_p3": scales_dict[int(lad[k + 3])]["slope_mid"],
            "slp_p4": s_p4["slope_mid"],
            "pos_p2": scales_dict[int(lad[k + 2])]["pos"],
            "pos_p4": s_p4["pos"],
            "slp_pyr_l1c": l1_slp[:, 2],
            "slp_pyr_l2c": l2_slp[:, 1],
            "slp_pyr_l3r": l3_slp[:, 0],
            "slp_lap01": l0_slp[:, 2] - l1_slp[:, 2],
            "slp_lap12": l1_slp[:, 2] - l2_slp[:, 1],
            # Cross-scale Vol-switched ODD basis (ODD * EVEN = ODD)
            "slp_k_x_zrv_0": slp_k * np.tanh(z_rv[k]),
            "slp_k_x_zrv_p1": slp_k * np.tanh(z_rv[k + 1]),
            "slp_k_x_zrv_p2": slp_k * np.tanh(z_rv[k + 2]),
            "slp_k_x_zrv_p3": slp_k * np.tanh(z_rv[k + 3]),
            "slp_k_x_zrv_p4": slp_k * np.tanh(z_rv[k + 4]),
            "slp_k_x_zrv_triad234": slp_k * np.tanh(zrv_t234),
            "slp_k_x_zrv_grad_p4": slp_k * np.tanh(z_rv[k + 4] - z_rv[k]),
            "pos_k_x_zrv_p4": pos_k * np.tanh(z_rv[k + 4]),
            "slp_p4_x_neg_zrv_p4": s_p4["slope_mid"] * np.tanh(-z_rv[k + 4]),
            # Cross-scale Efficiency-switched & Stretch-fade ODD basis
            "slp_k_x_zeff_0": slp_k * np.tanh(z_eff[k]),
            "slp_k_x_zeff_p2": slp_k * np.tanh(z_eff[k + 2]),
            "slp_k_x_zeff_p4": slp_k * np.tanh(z_eff[k + 4]),
            "slp_k_x_zeff_triad234": slp_k * np.tanh(zeff_t234),
            "neg_pos_k_x_stretch_p4": -pos_k * gate_stretch_p4,
        }
        onames = list(odd_cols_map.keys())
        omat = np.column_stack([odd_cols_map[nm] for nm in onames])
        out[k] = {
            **st,
            "odd_names": onames,
            "odd_mat": omat,
            "odd_families": {"F_Cond_CrossScale": onames},
        }
    return out


# ==============================================================================
# 4. CORE CS-23 SUITE (REUSABLE FOR MAIN RUN, CAUSALITY SHOCK, DUAL SYMMETRY)
# ==============================================================================

def run_cs23_core(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_full_analysis: bool = True,
) -> dict[str, Any]:
    """Run all CS-23 H1..H4 signal & portfolio evaluations on Dev Universe."""
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    n_1h = len(df_1h)
    ts_1h_open = to_unix_sec(pd.DatetimeIndex(df_1h.index))
    ts_1h_close = ts_1h_open + 3600

    # Block masks for B2..B6 (Post-2022)
    ts_idx = pd.DatetimeIndex(df_1h.index)
    block_masks: dict[str, np.ndarray] = {}
    all_b26 = np.zeros(n_1h, dtype=bool)
    for bname, bstart, bend in WF_DEV_BLOCKS:
        if bname.startswith("B1"):
            continue
        short_b = bname[:2]
        m = (ts_idx >= pd.Timestamp(bstart, tz="UTC")) & (
            ts_idx <= pd.Timestamp(bend, tz="UTC") + pd.Timedelta(hours=23)
        )
        block_masks[short_b] = m
        all_b26 |= m

    # Extended pure Fibonacci cascade ladder (zero hardcoded 144/233 anchors)
    ladder = compute_scale_ladder_state(df_1h, ladder=CASCADE_LADDER, sigma_mode="covariant")
    stencils = {k: build_scale_relative_stencil(ladder, k) for k in FOCAL_KS}
    targets = {k: build_scale_covariant_targets(df_1h, ladder, k) for k in FOCAL_KS}
    q_bounds = [(b0, min(n_1h, b0 + 2160)) for b0 in range(2880, n_1h, 2160)]
    q_bounds_h3 = [(b0, min(n_1h, b0 + 2160)) for b0 in range(5760, n_1h, 2160)]

    # Stage H1 baseline universal models across all 9 focal scales
    base_targets = (
        (
            "Y_I2_log_rv",
            "Y_I2_sym_mae",
            "Y_I3_lvl_hold",
            "Y_I4_swing_rev",
            "Y_I4_exhaust",
            "Y_I5_eff_ratio",
            "Y_I5_macro_trend",
            "Y_I1_ret",
        )
        if include_full_analysis
        else ("Y_I2_log_rv", "Y_I5_eff_ratio")
    )
    base_audits = {
        tname: run_universal_cross_scale_audit(
            stencils,
            targets,
            tname,
            mode="pooled",
            train_ks=FOCAL_KS,
            test_ks=FOCAL_KS,
            fold_bounds=q_bounds,
            scale_reg_by_pool=True,
        )
        for tname in base_targets
    }

    preds_base: dict[int, dict[str, np.ndarray]] = {}
    z_rv_base: dict[int, np.ndarray] = {}
    z_eff_base: dict[int, np.ndarray] = {}
    for k in FOCAL_KS:
        preds_base[k] = {t: base_audits[t]["per_scale"][k]["oos_preds"] for t in base_targets}
        z_rv_base[k] = _expanding_causal_z(preds_base[k]["Y_I2_log_rv"], min_samples=720, clip_abs=3.0)
        z_eff_base[k] = _expanding_causal_z(preds_base[k]["Y_I5_eff_ratio"], min_samples=720, clip_abs=3.0)

    # 9-Scale Recursive 5-Layer Pyramid Convolution
    pyr_9 = compute_9scale_pyramid(ladder, z_rv_base, z_eff_base, focal_ks=FOCAL_KS)

    # Stage H2: Upgraded Scale-Relative Cascade-Pyramid Vol Model Y_I2_log_rv_v2
    m1_aligned = compute_1m_vol_eff_aligned(df_1m, ts_1h_close)
    stencils_m1 = build_f6_cascade_stencils(ladder, stencils, m1_aligned=None, focal_ks=FOCAL_KS)
    stencils_m2 = build_f6_cascade_stencils(ladder, stencils, m1_aligned=m1_aligned, focal_ks=FOCAL_KS)
    i2_fam_f6 = tuple(TARGET_SPECIALIZED_FAMILIES["I2"]) + ("F6_Cascade_Pyramid",)

    i2_m1_pooled = run_universal_cross_scale_audit(
        stencils_m1, targets, "Y_I2_log_rv", mode="pooled",
        train_ks=FOCAL_KS, test_ks=FOCAL_KS, families=i2_fam_f6,
        fold_bounds=q_bounds, scale_reg_by_pool=True,
    )
    i2_m2_pooled = run_universal_cross_scale_audit(
        stencils_m2, targets, "Y_I2_log_rv", mode="pooled",
        train_ks=FOCAL_KS, test_ks=FOCAL_KS, families=i2_fam_f6,
        fold_bounds=q_bounds, scale_reg_by_pool=True,
    )
    pred_rv_v2 = {k: i2_m1_pooled["per_scale"][k]["oos_preds"] for k in FOCAL_KS}
    z_rv_v2 = {k: _expanding_causal_z(pred_rv_v2[k], min_samples=720, clip_abs=3.0) for k in FOCAL_KS}
    pred_rv_m2 = {k: i2_m2_pooled["per_scale"][k]["oos_preds"] for k in FOCAL_KS}
    z_rv_m2 = {k: _expanding_causal_z(pred_rv_m2[k], min_samples=720, clip_abs=3.0) for k in FOCAL_KS}
    pyr_9_v2 = compute_9scale_pyramid(ladder, z_rv_v2, z_eff_base, focal_ks=FOCAL_KS)

    # Stage H3: Universal Weight-Shared Conditional Direction Model I1_cond*(t|k)
    cond_stencils = build_cond_odd_stencils(
        ladder, stencils, pred_rv_v2, z_rv_v2, z_eff_base, cond_ks=COND_TARGET_KS
    )
    i1_cond_pooled = run_universal_cross_scale_audit(
        cond_stencils, targets, "Y_I1_ret", mode="pooled",
        train_ks=COND_TARGET_KS, test_ks=COND_TARGET_KS, families="all",
        fold_bounds=q_bounds_h3, scale_reg_by_pool=True,
    )
    pred_i1_cond = {k: i1_cond_pooled["per_scale"][k]["oos_preds"] for k in COND_TARGET_KS}
    z_i1_cond = {k: _expanding_causal_z(pred_i1_cond[k], min_samples=720, clip_abs=3.0) for k in COND_TARGET_KS}

    # Detailed H1..H3 tables & LOSO runs (only needed on main / full pass)
    h1_data: dict[str, Any] = {}
    h2_data: dict[str, Any] = {}
    h3_data: dict[str, Any] = {}
    if include_full_analysis:
        # --- H1: Offset curve Delta = u - k in [-2..+6], Causal vs Oracle + Pyramid comparison ---
        offset_rows: list[dict[str, Any]] = []
        for k in COND_TARGET_KS:
            S_k = CASCADE_LADDER[k]
            slp_k = ladder["scales"][S_k]["slope_mid"]
            y_ret = targets[k]["Y_I1_ret"]
            for delta in range(-2, 7):
                u = k + delta
                if u not in FOCAL_KS:
                    continue
                S_u = CASCADE_LADDER[u]
                sig_rv = slp_k * np.tanh(z_rv_base[u])
                sig_rv2 = slp_k * np.tanh(z_rv_v2[u])
                sig_eff = slp_k * np.tanh(z_eff_base[u])
                sig_grad = slp_k * np.tanh(z_rv_v2[u] - z_rv_v2[k])
                # Causal vs Oracle Hi/Lo split diagnostic on B2..B6
                o_rv = targets[u]["Y_I2_log_rv"]
                m_val = all_b26 & np.isfinite(y_ret) & np.isfinite(slp_k) & np.isfinite(z_rv_v2[u]) & np.isfinite(o_rv)
                q70_c = np.nanquantile(z_rv_v2[u][m_val], 0.70)
                q30_c = np.nanquantile(z_rv_v2[u][m_val], 0.30)
                q70_o = np.nanquantile(o_rv[m_val], 0.70)
                q30_o = np.nanquantile(o_rv[m_val], 0.30)
                c_hi = safe_ic(slp_k, y_ret, m_val & (z_rv_v2[u] >= q70_c))
                c_lo = safe_ic(slp_k, y_ret, m_val & (z_rv_v2[u] <= q30_c))
                o_hi = safe_ic(slp_k, y_ret, m_val & (o_rv >= q70_o))
                o_lo = safe_ic(slp_k, y_ret, m_val & (o_rv <= q30_o))
                offset_rows.append({
                    "k": k, "scale_k": S_k, "delta": delta, "u": u, "scale_u": S_u,
                    "slp_k_x_zrv_base": eval_signal_b26(sig_rv, y_ret, all_b26, block_masks),
                    "slp_k_x_zrv_v2": eval_signal_b26(sig_rv2, y_ret, all_b26, block_masks),
                    "slp_k_x_zeff": eval_signal_b26(sig_eff, y_ret, all_b26, block_masks),
                    "slp_k_x_zrv_grad": eval_signal_b26(sig_grad, y_ret, all_b26, block_masks),
                    "causal_hi_ic": None if not np.isfinite(c_hi) else round(c_hi, 4),
                    "causal_lo_ic": None if not np.isfinite(c_lo) else round(c_lo, 4),
                    "oracle_hi_ic": None if not np.isfinite(o_hi) else round(o_hi, 4),
                    "oracle_lo_ic": None if not np.isfinite(o_lo) else round(o_lo, 4),
                    "oracle_spread": None if not (np.isfinite(o_hi) and np.isfinite(o_lo)) else round(o_hi - o_lo, 4),
                })

        # Pyramid vs Adjacent vs Skip comparison across k in (2..6)
        pyr_comp_rows: list[dict[str, Any]] = []
        for k in COND_TARGET_KS:
            S_k = CASCADE_LADDER[k]
            slp_k = ladder["scales"][S_k]["slope_mid"]
            y_ret = targets[k]["Y_I1_ret"]
            triad_234 = 0.30 * z_rv_v2[k + 2] + 0.40 * z_rv_v2[k + 3] + 0.30 * z_rv_v2[k + 4]
            candidates = {
                "adj_k1": slp_k * np.tanh(z_rv_v2[k + 1]),
                "skip_k2": slp_k * np.tanh(z_rv_v2[k + 2]),
                "skip_k4": slp_k * np.tanh(z_rv_v2[k + 4]),
                "triad_skip_234": slp_k * np.tanh(triad_234),
                "pyr_macro_rv": slp_k * np.tanh(pyr_9_v2["z_rv"]["macro"]),
                "pyr_root_rv": slp_k * np.tanh(pyr_9_v2["z_rv"]["root"]),
                "pyr_continuum_rv": slp_k * np.tanh(pyr_9_v2["z_rv"]["continuum"]),
                "pyr_slp_macro": pyr_9_v2["slope_mid"]["macro"],
                "pyr_slp_x_macro_rv": pyr_9_v2["slope_mid"]["fast"] * np.tanh(pyr_9_v2["z_rv"]["macro"]),
            }
            if k + 5 in FOCAL_KS:
                triad_345 = 0.30 * z_rv_v2[k + 3] + 0.40 * z_rv_v2[k + 4] + 0.30 * z_rv_v2[k + 5]
                candidates["triad_skip_345"] = slp_k * np.tanh(triad_345)
            row = {"k": k, "scale_k": S_k}
            for cname, csig in candidates.items():
                row[cname] = eval_signal_b26(csig, y_ret, all_b26, block_masks)
            pyr_comp_rows.append(row)

        # 9x9 cross-scale matrices (B2..B6)
        mat_rv_rv = {}
        mat_rv_sw = {}
        mat_rv_exh = {}
        for u in FOCAL_KS:
            Su = str(CASCADE_LADDER[u])
            mat_rv_rv[Su] = {str(CASCADE_LADDER[v]): round(safe_ic(pred_rv_v2[u], targets[v]["Y_I2_log_rv"], all_b26), 4) for v in FOCAL_KS}
            mat_rv_sw[Su] = {str(CASCADE_LADDER[v]): round(safe_auc(pred_rv_v2[u], targets[v]["Y_I4_swing_rev"], all_b26), 4) for v in FOCAL_KS}
            mat_rv_exh[Su] = {str(CASCADE_LADDER[v]): round(safe_auc(pred_rv_v2[u], targets[v]["Y_I4_exhaust"], all_b26), 4) for v in FOCAL_KS}

        h1_data = {
            "offset_profile": offset_rows,
            "pyramid_comparison": pyr_comp_rows,
            "matrix_9x9_i2v2_to_i2": mat_rv_rv,
            "matrix_9x9_i2v2_to_swrev": mat_rv_sw,
            "matrix_9x9_i2v2_to_exhaust": mat_rv_exh,
        }

        # --- H2: LOSO & B2..B6 comparison M0 vs M1_Cascade_Pyr vs M2_Plus1m ---
        i2_m0_loso = run_universal_cross_scale_audit(
            stencils, targets, "Y_I2_log_rv", mode="loso",
            train_ks=FOCAL_KS, test_ks=FOCAL_KS, fold_bounds=q_bounds, scale_reg_by_pool=True,
        )
        i2_m1_loso = run_universal_cross_scale_audit(
            stencils_m1, targets, "Y_I2_log_rv", mode="loso",
            train_ks=FOCAL_KS, test_ks=FOCAL_KS, families=i2_fam_f6,
            fold_bounds=q_bounds, scale_reg_by_pool=True,
        )
        i2_m2_loso = run_universal_cross_scale_audit(
            stencils_m2, targets, "Y_I2_log_rv", mode="loso",
            train_ks=FOCAL_KS, test_ks=FOCAL_KS, families=i2_fam_f6,
            fold_bounds=q_bounds, scale_reg_by_pool=True,
        )
        h2_rows = []
        for k in FOCAL_KS:
            y2 = targets[k]["Y_I2_log_rv"]
            h2_rows.append({
                "k": k, "scale_k": CASCADE_LADDER[k],
                "m0_pooled_b26_ic": round(safe_ic(preds_base[k]["Y_I2_log_rv"], y2, all_b26), 4),
                "m1_pooled_b26_ic": round(safe_ic(pred_rv_v2[k], y2, all_b26), 4),
                "m2_pooled_b26_ic": round(safe_ic(pred_rv_m2[k], y2, all_b26), 4),
                "m0_loso_b26_ic": round(safe_ic(i2_m0_loso["per_scale"][k]["oos_preds"], y2, all_b26), 4),
                "m1_loso_b26_ic": round(safe_ic(i2_m1_loso["per_scale"][k]["oos_preds"], y2, all_b26), 4),
                "m2_loso_b26_ic": round(safe_ic(i2_m2_loso["per_scale"][k]["oos_preds"], y2, all_b26), 4),
                "m0_loso_all_ic": round(float(i2_m0_loso["per_scale"][k]["ic"]), 4),
                "m1_loso_all_ic": round(float(i2_m1_loso["per_scale"][k]["ic"]), 4),
                "m2_loso_all_ic": round(float(i2_m2_loso["per_scale"][k]["ic"]), 4),
            })
        h2_data = {"per_scale": h2_rows}

        # --- H3: Universal I1_cond* Pooled vs LOSO vs Per-Scale vs Base Linear I1 ---
        i1_base_loso = run_universal_cross_scale_audit(
            stencils, targets, "Y_I1_ret", mode="loso",
            train_ks=COND_TARGET_KS, test_ks=COND_TARGET_KS, fold_bounds=q_bounds_h3, scale_reg_by_pool=True,
        )
        i1_cond_loso = run_universal_cross_scale_audit(
            cond_stencils, targets, "Y_I1_ret", mode="loso",
            train_ks=COND_TARGET_KS, test_ks=COND_TARGET_KS, families="all",
            fold_bounds=q_bounds_h3, scale_reg_by_pool=True,
        )
        i1_cond_perscale = run_universal_cross_scale_audit(
            cond_stencils, targets, "Y_I1_ret", mode="per_scale",
            train_ks=COND_TARGET_KS, test_ks=COND_TARGET_KS, families="all",
            fold_bounds=q_bounds_h3, scale_reg_by_pool=False,
        )
        h3_rows = []
        for k in COND_TARGET_KS:
            y1 = targets[k]["Y_I1_ret"]
            h3_rows.append({
                "k": k, "scale_k": CASCADE_LADDER[k],
                "base_linear_pooled": eval_signal_b26(preds_base[k]["Y_I1_ret"], y1, all_b26, block_masks),
                "base_linear_loso": eval_signal_b26(i1_base_loso["per_scale"][k]["oos_preds"], y1, all_b26, block_masks),
                "cond_pooled": eval_signal_b26(pred_i1_cond[k], y1, all_b26, block_masks),
                "cond_loso": eval_signal_b26(i1_cond_loso["per_scale"][k]["oos_preds"], y1, all_b26, block_masks),
                "cond_perscale": eval_signal_b26(i1_cond_perscale["per_scale"][k]["oos_preds"], y1, all_b26, block_masks),
            })
        h3_data = {"per_scale": h3_rows}

    # ==========================================================================
    # STAGE H4: PORTFOLIO INTEGRATION ON CS22_E4 & PURE0
    # ==========================================================================
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wall_sig = exp194.compute_scalefree_opposing_wall(sf_ctx["lc_1h"], sf_ctx["atr_1h"])

    # Reuse CS-20 base signals on standard ladder for exact CS22_Base_Combo / CS22_E4 benchmark parity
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

    # Scale-relative CS-23 Cascade Signals (sleeve-matched focal bands: R3 -> k in {3,4}, 1D -> k in {5,6}, ZERO 144/233 anchors)
    def _band_mean(arrs: list[np.ndarray]) -> np.ndarray:
        return _safe_nanmean_rows(np.column_stack(arrs))

    def _casc_vol_switch_k(k: int) -> np.ndarray:
        slp_k = ladder["scales"][CASCADE_LADDER[k]]["slope_mid"]
        triad_zrv = 0.30 * z_rv_v2[k + 2] + 0.40 * z_rv_v2[k + 3] + 0.30 * z_rv_v2[k + 4]
        return slp_k * np.tanh(triad_zrv)

    casc_sig = {
        "r3_vol_sw": _band_mean([_casc_vol_switch_k(3), _casc_vol_switch_k(4)]),
        "d1_vol_sw": _band_mean([_casc_vol_switch_k(5), _casc_vol_switch_k(6)]),
        "r3_i1_cond_z": _band_mean([z_i1_cond[3], z_i1_cond[4]]),
        "d1_i1_cond_z": _band_mean([z_i1_cond[5], z_i1_cond[6]]),
        "r3_grad_rv": _band_mean([z_rv_v2[3 + 4] - z_rv_v2[3], z_rv_v2[4 + 4] - z_rv_v2[4]]),
        "d1_grad_rv": _band_mean([z_rv_v2[5 + 4] - z_rv_v2[5], z_rv_v2[6 + 4] - z_rv_v2[6]]),
        "r3_zrv_v2_par": _band_mean([z_rv_v2[3 + 4], z_rv_v2[4 + 4]]),
        "d1_zrv_v2_par": _band_mean([z_rv_v2[5 + 4], z_rv_v2[6 + 4]]),
        "pyr_slp_macro": pyr_9_v2["slope_mid"]["macro"],
        "pyr_slp_cont": pyr_9_v2["slope_mid"]["continuum"],
        "zrv_v2_b78": _expanding_causal_z(_band_mean([pred_rv_v2[7], pred_rv_v2[8]]), min_samples=720, clip_abs=3.0),
        "zrv_v2_b45": _expanding_causal_z(_band_mean([pred_rv_v2[4], pred_rv_v2[5]]), min_samples=720, clip_abs=3.0),
    }

    # Exact CS-22 closures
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

    def _r3_trail_dyn_i2v2(h4p: int, _mfe: float) -> float:
        if h4p >= 0 and (float(fz_i4_rev[h4p]) > 0.75 or float(fz_i4_exh[h4p]) > 1.0):
            return 3.5
        if h4p >= 0:
            ts = int(ts_4h_close[h4p])
            if _lookup_causal(ts_1h_close, casc_sig["zrv_v2_b45"], ts) > 1.0 or _lookup_causal(ts_1h_close, b45["z_i5_eff"], ts) < -0.75:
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
            elif extra_vol == "i2_v2":
                z2 = _lookup_causal(ts_1h_close, casc_sig["zrv_v2_b78"], es)
                m_tot *= float(np.clip(math.exp(-0.5 * z2), 0.50, 1.25))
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

    def _apply_cs23_sleeve(
        tr_list: list[dict[str, Any]],
        is_r3: bool = False,
        d_chop: float = 0.35,
        eta_volsw_boost: float = 0.0,
        eta_volsw_damp: float = 0.0,
        eta_i1cond_sym: float = 0.0,
        eta_grad: float = 0.0,
        eta_pyr: float = 0.0,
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
            tcv = _lookup_causal(ts_1h_close, rem_ops["z_triad_curv_k45" if is_r3 else "z_triad_curv_k78"], es)
            if tcv > 0.50:
                mult *= max(0.65, 1.0 - 0.20 * tcv)
            if d_chop != 0.0:
                f = exp224.extract_1m_entry_features(es, d_val, ts_1m_close, lh_1m, ll_1m, m1_arrs, ts_1h_close, atr20_1h)
                if f["m1_eff_60"] < 0.15:
                    mult *= max(0.60, 1.0 - float(d_chop) * (0.15 - f["m1_eff_60"]) / 0.15)
            # CS-23 Cascade Modulators (strictly EVEN via d_val * ODD!)
            if eta_volsw_boost != 0.0 or eta_volsw_damp != 0.0:
                vs = float(d_val) * _lookup_causal(ts_1h_close, casc_sig["r3_vol_sw" if is_r3 else "d1_vol_sw"], es)
                tvs = math.tanh(vs)
                if tvs >= 0.0:
                    mult *= 1.0 + float(eta_volsw_boost) * tvs
                else:
                    mult *= max(0.55, 1.0 + float(eta_volsw_damp) * tvs)
            if eta_i1cond_sym != 0.0:
                icv = float(d_val) * _lookup_causal(ts_1h_close, casc_sig["r3_i1_cond_z" if is_r3 else "d1_i1_cond_z"], es)
                mult *= float(np.clip(1.0 + float(eta_i1cond_sym) * math.tanh(icv), 0.60, 1.30))
            if eta_grad != 0.0:
                gr = _lookup_causal(ts_1h_close, casc_sig["r3_grad_rv" if is_r3 else "d1_grad_rv"], es)
                mult *= float(np.clip(1.0 + float(eta_grad) * math.tanh(0.5 * gr), 0.65, 1.25))
            if eta_pyr != 0.0:
                pm = float(d_val) * _lookup_causal(ts_1h_close, casc_sig["pyr_slp_macro"], es)
                mult *= float(np.clip(1.0 + float(eta_pyr) * math.tanh(pm), 0.65, 1.25))
            return float(np.clip(mult, 0.30, 1.45))
        return exp196.scale_trades_by_entry_sec(tr_list, _fn)

    # Precompute raw sleeves
    tr_c1_base, tr_s1_base, _ = exp224._sim_1d_sleeves_m1_exit(df_1d, base_ctx, m1_arrs, w_har_1d, "none")
    tr_r3_p2_dyn, _ = exp224._sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_weight_fixed, _r3_trail_dyn_i2i5, "none")
    tr_r3_p2_i2v2, _ = exp224._sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_weight_fixed, _r3_trail_dyn_i2v2, "none")
    tr_r3_v2s_base, _ = exp224._sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_v2s_w, _r3_v2s_k, "none")

    def _combine(
        s1_vol: str = "har_rv",
        use_r3_v2: bool = False,
        pure0: bool = False,
        pure0_vol_v2: bool = False,
        d_chop: float = 0.35,
        eta_volsw_boost: float = 0.0,
        eta_volsw_damp: float = 0.0,
        eta_i1cond_sym: float = 0.0,
        eta_grad: float = 0.0,
        eta_pyr: float = 0.0,
    ) -> list[dict[str, Any]]:
        if pure0:
            vol_src = casc_sig["zrv_v2_b78"] if pure0_vol_v2 else b78["z_i2_rv"]
            c1_v = _scale_1d_v2_whip(tr_c1_base, vol_src=None)
            s1_v = _scale_1d_v2_whip(tr_s1_base, vol_src=vol_src)
            r3_src = tr_r3_v2s_base
        else:
            c1_v = _scale_1d_fixed_mc(tr_c1_base, extra_vol="none")
            s1_v = _scale_1d_fixed_mc(tr_s1_base, extra_vol=s1_vol)
            r3_src = tr_r3_p2_i2v2 if use_r3_v2 else tr_r3_p2_dyn
        return exp181._combine_weighted_sleeves([
            ("C1", _apply_cs23_sleeve(c1_v, False, d_chop, eta_volsw_boost, eta_volsw_damp, eta_i1cond_sym, eta_grad, eta_pyr), 0.40),
            ("S1", _apply_cs23_sleeve(s1_v, False, d_chop, eta_volsw_boost, eta_volsw_damp, eta_i1cond_sym, eta_grad, eta_pyr), 0.35),
            ("R3", _apply_cs23_sleeve(r3_src, True, d_chop, eta_volsw_boost, eta_volsw_damp, eta_i1cond_sym, eta_grad, eta_pyr), 0.25),
        ])

    res: dict[str, list[dict[str, Any]]] = {
        "CS22_Base_Combo": _combine(d_chop=0.0),
        "CS22_E4_Combo_M1ChopDamper": _combine(d_chop=0.35),
        "CS22_Base_Pure0": _combine(pure0=True, d_chop=0.0),
        "CS23_Pure0_E4_M1Chop": _combine(pure0=True, d_chop=0.35),
        "CS23_P1_E4_VolSwDamper": _combine(d_chop=0.35, eta_volsw_boost=0.0, eta_volsw_damp=0.25),
        "CS23_P2_E4_VolSwSymMod": _combine(d_chop=0.35, eta_volsw_boost=0.20, eta_volsw_damp=0.25),
        "CS23_P3_E4_I1CondSym": _combine(d_chop=0.35, eta_i1cond_sym=0.20),
        "CS23_P4_E4_CascGradMod": _combine(d_chop=0.35, eta_grad=0.20),
        "CS23_P5_E4_I2V2VolNorm": _combine(s1_vol="i2_v2", use_r3_v2=True, d_chop=0.35),
        "CS23_P6_E4_PyrMacroAlign": _combine(d_chop=0.35, eta_pyr=0.20),
        "CS23_P7_E4_FullCascSynergy": _combine(s1_vol="har_rv", use_r3_v2=True, d_chop=0.35, eta_volsw_boost=0.20, eta_volsw_damp=0.25, eta_grad=0.15),
        "CS23_P8_Pure0_CascSynergy": _combine(pure0=True, pure0_vol_v2=True, d_chop=0.35, eta_volsw_boost=0.20, eta_volsw_damp=0.25, eta_grad=0.15),
    }

    # Standalone trade-aligned B26 PF separation + 4x4 Plateau Grid on CS22_E4
    sep_diag: dict[str, Any] = {}
    plateau_4x4: list[dict[str, Any]] = []
    if include_full_analysis:
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())

        def _agg(lst: list[dict[str, Any]]) -> dict[str, Any]:
            if not lst:
                return {"n": 0, "wr": 0.0, "pf": 0.0, "tot40": 0.0}
            s = _summarize_subset(lst, use_60bps=False)
            return {"n": s["n"], "wr": s["wr"], "pf": s["pf"], "tot40": s["tot"]}

        for bname, tr_book in (("CS22_E4_Combo_M1ChopDamper", res["CS22_E4_Combo_M1ChopDamper"]), ("CS22_E4_1D_Only", res["CS22_E4_Combo_M1ChopDamper"]), ("CS22_E4_4H_R3", res["CS22_E4_Combo_M1ChopDamper"])):
            sub_tr = tr_book
            if bname.endswith("1D_Only"):
                sub_tr = [t for t in tr_book if t.get("sleeve") in ("C1", "S1")]
            elif bname.endswith("4H_R3"):
                sub_tr = [t for t in tr_book if t.get("sleeve") == "R3"]
            op_specs = [
                ("vol_sw", "gt", 0.0, "pos_vol_sw", "neg_vol_sw"),
                ("i1_cond_z", "gt", 0.0, "pos_i1_cond", "neg_i1_cond"),
                ("grad_rv", "gt", 0.0, "pos_grad_rv", "neg_grad_rv"),
                ("pyr_slp_macro", "gt", 0.0, "pos_pyr_macro", "neg_pyr_macro"),
            ]
            bres = {}
            for sp_lbl, cond_fn in (("full", lambda t: True), ("b26", lambda t: int(t["entry_sec"]) >= b2_sec)):
                sp_d = {}
                for fn, _op, thr, pos_lbl, neg_lbl in op_specs:
                    p_l, n_l = [], []
                    for t in sub_tr:
                        if not cond_fn(t):
                            continue
                        es = int(t["entry_sec"])
                        dv = 1 if t["side"] == "long" else -1
                        is_r3 = (t.get("sleeve") == "R3")
                        if fn == "vol_sw":
                            val = float(dv) * _lookup_causal(ts_1h_close, casc_sig["r3_vol_sw" if is_r3 else "d1_vol_sw"], es)
                        elif fn == "i1_cond_z":
                            val = float(dv) * _lookup_causal(ts_1h_close, casc_sig["r3_i1_cond_z" if is_r3 else "d1_i1_cond_z"], es)
                        elif fn == "grad_rv":
                            val = _lookup_causal(ts_1h_close, casc_sig["r3_grad_rv" if is_r3 else "d1_grad_rv"], es)
                        else:
                            val = float(dv) * _lookup_causal(ts_1h_close, casc_sig["pyr_slp_macro"], es)
                        (p_l if val > thr else n_l).append(t)
                    ap, an = _agg(p_l), _agg(n_l)
                    sp_d[fn] = {pos_lbl: ap, neg_lbl: an, "pf_gap": round(ap["pf"] - an["pf"], 3)}
                bres[sp_lbl] = sp_d
            sep_diag[bname] = bres

        # 4x4 Plateau Grid: eta_volsw_boost x eta_volsw_damp
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        b2_ts_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2_1m = int(np.searchsorted(ts_1m_sec, b2_ts_sec, side="left"))
        c_1m = df_1m["close"].to_numpy(dtype=float)
        boost_grid = (0.0, 0.10, 0.20, 0.30)
        damp_grid = (0.0, 0.15, 0.25, 0.35)
        for eb in boost_grid:
            for ed in damp_grid:
                trg = _combine(d_chop=0.35, eta_volsw_boost=eb, eta_volsw_damp=ed)
                mg = exp220._grid_stats(trg, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
                plateau_4x4.append({
                    "eta_volsw_boost": float(eb),
                    "eta_volsw_damp": float(ed),
                    "calmar": float(mg["calmar"]),
                    "calmar_b26": float(mg["calmar_b26"]),
                    "mtm_tot40": float(mg["tot40"]),
                    "mtm_b1": float(mg["mtm_b1"]),
                    "mdd": float(mg["mdd"]),
                    "b26_dd": float(mg["mdd_b26"]),
                })

    return {
        "base_ctx": base_ctx,
        "df_1d": df_1d,
        "ladder": ladder,
        "stencils": stencils,
        "stencils_m1": stencils_m1,
        "stencils_m2": stencils_m2,
        "cond_stencils": cond_stencils,
        "targets": targets,
        "preds_base": preds_base,
        "pred_rv_v2": pred_rv_v2,
        "pred_rv_m2": pred_rv_m2,
        "pred_i1_cond": pred_i1_cond,
        "pyr_9_v2": pyr_9_v2,
        "m1_aligned": m1_aligned,
        "casc_sig": casc_sig,
        "h1_data": h1_data,
        "h2_data": h2_data,
        "h3_data": h3_data,
        "trades": res,
        "sep_diag": sep_diag,
        "plateau_4x4": plateau_4x4,
    }


# ==============================================================================
# 5. MANDATORY INVARIANTS (CAUSALITY SHOCK == 0.0 & DUAL SYMMETRY < 1e-10)
# ==============================================================================

def _max_abs_diff_finite(a: np.ndarray, b: np.ndarray, sl: slice) -> float:
    x = a[sl]
    y = b[sl]
    fin_x = np.isfinite(x)
    fin_y = np.isfinite(y)
    if np.any(fin_x ^ fin_y):
        return float("inf")
    both = fin_x & fin_y
    if not np.any(both):
        return 0.0
    return float(np.max(np.abs(x[both] - y[both])))


def run_invariants_audit(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    core_ref: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.time()
    shock_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    shock_sec = int(shock_ts.timestamp())

    # 1) Causality shock >= 2024-06-01 by x1.45
    df_1h_s = df_1h.copy()
    m1h = pd.DatetimeIndex(df_1h_s.index) >= shock_ts
    for col in ("open", "high", "low", "close"):
        df_1h_s.loc[m1h, col] = df_1h_s.loc[m1h, col] * 1.45
    df_1m_s = df_1m.copy()
    m1m = pd.DatetimeIndex(df_1m_s.index) >= shock_ts
    for col in ("open", "high", "low", "close"):
        df_1m_s.loc[m1m, col] = df_1m_s.loc[m1m, col] * 1.45

    core_sh = run_cs23_core(df_1h_s, df_1m_s, include_full_analysis=False)
    i_cut = int(np.searchsorted(pd.DatetimeIndex(df_1h.index), shock_ts, side="left"))
    sl_pre = slice(0, i_cut)

    feat_f6_caus = 0.0
    i2v2_caus = 0.0
    i1cond_caus = 0.0
    for k in FOCAL_KS:
        feat_f6_caus = max(feat_f6_caus, _max_abs_diff_finite(core_ref["stencils_m2"][k]["even_mat"], core_sh["stencils_m2"][k]["even_mat"], sl_pre))
        i2v2_caus = max(i2v2_caus, _max_abs_diff_finite(core_ref["pred_rv_v2"][k], core_sh["pred_rv_v2"][k], sl_pre))
    for k in COND_TARGET_KS:
        feat_f6_caus = max(feat_f6_caus, _max_abs_diff_finite(core_ref["cond_stencils"][k]["odd_mat"], core_sh["cond_stencils"][k]["odd_mat"], sl_pre))
        i1cond_caus = max(i1cond_caus, _max_abs_diff_finite(core_ref["pred_i1_cond"][k], core_sh["pred_i1_cond"][k], sl_pre))
    pyr_caus = _max_abs_diff_finite(core_ref["pyr_9_v2"]["slope_mid"]["macro"], core_sh["pyr_9_v2"]["slope_mid"]["macro"], sl_pre)

    strat_caus_max = 0.0
    for sname in core_ref["trades"]:
        tb = [t for t in core_ref["trades"][sname] if int(t["exit_sec"]) < shock_sec]
        ts_arr = [t for t in core_sh["trades"][sname] if int(t["exit_sec"]) < shock_sec]
        assert len(tb) == len(ts_arr), f"Causality count mismatch in {sname}"
        for a, b in zip(tb, ts_arr):
            strat_caus_max = max(strat_caus_max, abs(a["weight"] - b["weight"]), abs(a["net_ret_40"] - b["net_ret_40"]))

    assert feat_f6_caus == 0.0 and i2v2_caus == 0.0 and i1cond_caus == 0.0 and pyr_caus == 0.0 and strat_caus_max == 0.0

    # 2) Dual log-symmetry (invert_ohlc_log_dual)
    p0 = float(df_1h["close"].iloc[0])
    df_1h_d = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_d = invert_ohlc_log_dual(df_1m, p0=p0)
    core_du = run_cs23_core(df_1h_d, df_1m_d, include_full_analysis=False)

    f6_even_sym = 0.0
    i2v2_even_sym = 0.0
    cond_odd_sym = 0.0
    i1cond_odd_sym = 0.0
    for k in FOCAL_KS:
        f6_even_sym = max(f6_even_sym, _max_abs_diff_finite(core_ref["stencils_m2"][k]["even_mat"], core_du["stencils_m2"][k]["even_mat"], slice(None)))
        i2v2_even_sym = max(i2v2_even_sym, _max_abs_diff_finite(core_ref["pred_rv_v2"][k], core_du["pred_rv_v2"][k], slice(None)))
    for k in COND_TARGET_KS:
        cond_odd_sym = max(cond_odd_sym, _max_abs_diff_finite(core_ref["cond_stencils"][k]["odd_mat"], -core_du["cond_stencils"][k]["odd_mat"], slice(None)))
        i1cond_odd_sym = max(i1cond_odd_sym, _max_abs_diff_finite(core_ref["pred_i1_cond"][k], -core_du["pred_i1_cond"][k], slice(None)))
    pyr_odd_sym = _max_abs_diff_finite(core_ref["pyr_9_v2"]["slope_mid"]["macro"], -core_du["pyr_9_v2"]["slope_mid"]["macro"], slice(None))

    strat_sym: dict[str, Any] = {}
    for sname in ("CS22_E4_Combo_M1ChopDamper", "CS23_P1_E4_VolSwDamper", "CS23_P2_E4_VolSwSymMod", "CS23_P3_E4_I1CondSym", "CS23_P5_E4_I2V2VolNorm", "CS23_P7_E4_FullCascSynergy", "CS23_P8_Pure0_CascSynergy"):
        t_orig = core_ref["trades"][sname]
        t_dual = core_du["trades"][sname]
        assert len(t_orig) == len(t_dual), f"Dual trade count mismatch in {sname}: {len(t_orig)} vs {len(t_dual)}"
        w_err = 0.0
        log_err = 0.0
        for a, b in zip(t_orig, t_dual):
            assert a["side"] != b["side"], f"Side did not flip in {sname}"
            w_err = max(w_err, abs(a["weight"] - b["weight"]))
            la = a["weight"] * math.log(a["p_ex"] / a["p_ent"]) * (1.0 if a["side"] == "long" else -1.0)
            lb = b["weight"] * math.log(b["p_ex"] / b["p_ent"]) * (1.0 if b["side"] == "long" else -1.0)
            log_err = max(log_err, abs(la - lb))
        assert w_err < 1e-10 and log_err < 1e-10, f"Dual error in {sname}: w={w_err}, log={log_err}"
        strat_sym[sname] = {"n": len(t_orig), "exact_flip": True, "max_w_err": w_err, "max_log_pnl_err": log_err}

    assert max(f6_even_sym, i2v2_even_sym, cond_odd_sym, i1cond_odd_sym, pyr_odd_sym) < 1e-10

    print(
        f"  [PASS] CS-23 Causality == 0.0 (F6={feat_f6_caus:.1e}, I2v2={i2v2_caus:.1e}, "
        f"I1cond={i1cond_caus:.1e}, Pyr={pyr_caus:.1e}, Strat={strat_caus_max:.1e}) | "
        f"Dual Sym < 1e-10 (Even={i2v2_even_sym:.2e}, Odd={i1cond_odd_sym:.2e}, Strat 7/7) in {time.time() - t0:.1f}s"
    )
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "f6_causality_max_diff": feat_f6_caus,
        "i2v2_causality_max_diff": i2v2_caus,
        "i1cond_causality_max_diff": i1cond_caus,
        "pyr_causality_max_diff": pyr_caus,
        "strategy_causality_max_diff": strat_caus_max,
        "f6_dual_even_max_err": f6_even_sym,
        "i2v2_dual_even_max_err": i2v2_even_sym,
        "cond_odd_dual_max_err": cond_odd_sym,
        "i1cond_dual_odd_max_err": i1cond_odd_sym,
        "pyr_dual_odd_max_err": pyr_odd_sym,
        "strategy_dual_symmetry": strat_sym,
        "all_invariants_passed": True,
    }


# ==============================================================================
# 6. PLOTTING
# ==============================================================================

def _plot_cs23_figures(
    core: dict[str, Any],
    raw_metrics: dict[str, Any],
    all_eq_1m: dict[str, np.ndarray],
) -> None:
    plt.rcParams.update({"figure.dpi": 140, "font.size": 8.8})
    h1 = core["h1_data"]
    h2 = core["h2_data"]
    h3 = core["h3_data"]
    bids = [b[0] for b in WF_DEV_BLOCKS]

    # --- Fig 1: Offset Delta Profile (Causal vs Oracle), 9x9 Matrix, Pyramid Comparison ---
    fig1, axes1 = plt.subplots(1, 3, figsize=(16.5, 5.0), gridspec_kw={"width_ratios": [1.1, 1.0, 1.15]})
    ax1a, ax1b, ax1c = axes1

    off_df = pd.DataFrame(h1["offset_profile"])
    for k_t in COND_TARGET_KS:
        sub = off_df[off_df["k"] == k_t]
        ds = sub["delta"].to_numpy()
        ics = [r["ic"] if r["ic"] is not None else np.nan for r in sub["slp_k_x_zrv_v2"]]
        ax1a.plot(ds, ics, marker="o", lw=1.7, label=f"k={k_t} ({CASCADE_LADDER[k_t]}h) Causal")
    # Mean Oracle spread / 2 as dashed ceiling curve across k=2..6
    d_vals = sorted(off_df["delta"].unique())
    mean_c = [np.nanmean([r["slp_k_x_zrv_v2"]["ic"] for _, r in off_df[off_df["delta"] == d].iterrows() if r["slp_k_x_zrv_v2"]["ic"] is not None]) for d in d_vals]
    mean_o = [np.nanmean([r["oracle_spread"] / 2.0 for _, r in off_df[off_df["delta"] == d].iterrows() if r["oracle_spread"] is not None]) for d in d_vals]
    ax1a.plot(d_vals, mean_o, "k--", lw=2.0, marker="s", ms=4, label="Oracle Hi/Lo Spread/2 (Mean)")
    ax1a.plot(d_vals, mean_c, "k-", lw=2.1, label="Causal Mean across k=2..6")
    ax1a.axvline(0, color="gray", ls=":", lw=0.9)
    ax1a.set_xlabel("Relative Scale Offset Delta = u - k")
    ax1a.set_ylabel("B2..B6 OOS Spearman IC")
    ax1a.set_title("A. Fractal Offset Curve: slp_k * tanh(zRV_v2(k+Delta))", fontweight="bold")
    ax1a.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white")
    ax1a.grid(alpha=0.25)

    # B. 9x9 Cross-Scale Matrix: pred_I2_rv_v2(u) -> Y_I4_swing_rev(v)
    mat_sw = h1["matrix_9x9_i2v2_to_swrev"]
    s_keys = [str(CASCADE_LADDER[k]) for k in FOCAL_KS]
    s_lbls = [f"{CASCADE_LADDER[k]}h" for k in FOCAL_KS]
    arr_sw = np.array([[mat_sw[su][sv] for sv in s_keys] for su in s_keys])
    im1 = ax1b.imshow(arr_sw, cmap="YlOrRd", aspect="auto", vmin=0.49, vmax=0.63)
    ax1b.set_xticks(np.arange(len(s_lbls)))
    ax1b.set_xticklabels(s_lbls, rotation=35, fontsize=7.2)
    ax1b.set_yticks(np.arange(len(s_lbls)))
    ax1b.set_yticklabels(s_lbls, fontsize=7.2)
    ax1b.set_xlabel("Target Reversal Scale v")
    ax1b.set_ylabel("Source Vol Scale u")
    ax1b.set_title("B. 9x9 Cross Matrix: I2_v2(u) -> Y_I4_swing_rev(v) [AUC]", fontweight="bold")
    for i in range(len(s_lbls)):
        for j in range(len(s_lbls)):
            ax1b.text(j, i, f"{arr_sw[i, j]:.3f}", ha="center", va="center", fontsize=6.2, color="#111111")
    fig1.colorbar(im1, ax=ax1b, fraction=0.046, pad=0.04)

    # C. Adjacent vs Skipped vs Pyramid Comparison across k=2..6
    p_rows = h1["pyramid_comparison"]
    methods = ["adj_k1", "skip_k2", "skip_k4", "triad_skip_234", "pyr_macro_rv", "pyr_continuum_rv", "pyr_slp_x_macro_rv"]
    m_lbls = ["Adj k+1", "Skip k+2", "Skip k+4", "Triad 2..4", "PyrMacroRV", "PyrContRV", "PyrFast*MacRV"]
    xm = np.arange(len(methods))
    mean_ics = [np.nanmean([r[m]["ic"] for r in p_rows if m in r and r[m]["ic"] is not None]) for m in methods]
    mean_bp = [np.nanmean([r[m]["b_pos"] for r in p_rows if m in r]) for m in methods]
    cols = ["#7f7f7f", "#1f77b4", "#2ca02c", "#17becf", "#ff7f0e", "#9467bd", "#d62728"]
    bars = ax1c.bar(xm, mean_ics, color=cols, alpha=0.90)
    for bar, bp in zip(bars, mean_bp):
        h = bar.get_height()
        ax1c.text(bar.get_x() + bar.get_width() / 2.0, h + 0.001, f"{h:+.3f}\n({bp:.1f}/5)", ha="center", va="bottom", fontsize=7.0)
    ax1c.axhline(0.0, color="black", lw=0.8)
    ax1c.set_xticks(xm)
    ax1c.set_xticklabels(m_lbls, rotation=22, fontsize=7.4)
    ax1c.set_ylabel("Mean B2..B6 IC across k=2..6")
    ax1c.set_ylim(min(0.0, min(mean_ics) - 0.005), max(mean_ics) + 0.015)
    ax1c.set_title("C. Adjacent vs Skipped vs 5-Layer Pyramid Cascade (B+/5)", fontweight="bold")
    ax1c.grid(axis="y", alpha=0.25)

    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs23_fractal_offset_and_pyramid_map.png", bbox_inches="tight")
    plt.close(fig1)

    # --- Fig 2: H2 I2_v2 & H3 I1_cond* Pooled/LOSO across Scales ---
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14.6, 5.2))
    h2_df = pd.DataFrame(h2["per_scale"])
    xk = np.arange(len(h2_df))
    ax2a.plot(xk, h2_df["m0_pooled_b26_ic"], "o--", color="#7f7f7f", label="M0 Base Pooled (B26)")
    ax2a.plot(xk, h2_df["m1_pooled_b26_ic"], "s-", color="#1f77b4", lw=2.0, label="M1 +F6_CascPyr Pooled (B26)")
    ax2a.plot(xk, h2_df["m2_pooled_b26_ic"], "^-", color="#2ca02c", lw=1.8, label="M2 +F6+1mMicro Pooled (B26)")
    ax2a.plot(xk, h2_df["m0_loso_b26_ic"], "o:", color="#ff7f0e", label="M0 Base LOSO (B26)")
    ax2a.plot(xk, h2_df["m1_loso_b26_ic"], "D-", color="#d62728", lw=1.8, label="M1 +F6_CascPyr LOSO (B26)")
    ax2a.set_xticks(xk)
    ax2a.set_xticklabels([f"{int(s)}h" for s in h2_df["scale_k"]], fontsize=8.0)
    ax2a.set_ylabel("B2..B6 OOS Spearman IC (Y_I2_log_rv)")
    ax2a.set_title("A. H2: Upgraded Scale-Relative Y_I2_log_rv_v2 (Pooled & LOSO)", fontweight="bold")
    ax2a.legend(loc="best", fontsize=7.4, frameon=True, facecolor="white")
    ax2a.grid(alpha=0.25)

    h3_df = pd.DataFrame(h3["per_scale"])
    x3 = np.arange(len(h3_df))
    w3 = 0.19
    b_lin = [r["base_linear_pooled"]["ic"] for r in h3["per_scale"]]
    b_loso = [r["base_linear_loso"]["ic"] for r in h3["per_scale"]]
    c_pool = [r["cond_pooled"]["ic"] for r in h3["per_scale"]]
    c_loso = [r["cond_loso"]["ic"] for r in h3["per_scale"]]
    ax2b.bar(x3 - 1.5 * w3, b_lin, width=w3, color="#7f7f7f", label="Base Linear Pooled")
    ax2b.bar(x3 - 0.5 * w3, b_loso, width=w3, color="#bcbd22", label="Base Linear LOSO")
    ax2b.bar(x3 + 0.5 * w3, c_pool, width=w3, color="#1f77b4", label="I1_cond* Pooled")
    ax2b.bar(x3 + 1.5 * w3, c_loso, width=w3, color="#d62728", label="I1_cond* Strict LOSO")
    ax2b.axhline(0.0, color="black", lw=0.8)
    ax2b.set_xticks(x3)
    ax2b.set_xticklabels([f"k={r['k']} ({r['scale_k']}h)" for r in h3["per_scale"]], fontsize=8.0)
    ax2b.set_ylabel("B2..B6 OOS Spearman IC (Y_I1_ret)")
    ax2b.set_title("B. H3: Universal I1_cond* vs Base Linear (Pooled & LOSO)", fontweight="bold")
    ax2b.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white")
    ax2b.grid(axis="y", alpha=0.25)

    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs23_i2v2_and_i1cond_loso.png", bbox_inches="tight")
    plt.close(fig2)

    # --- Fig 3: Standalone B26 Sep, 4x4 Plateau Heatmap, Portfolio Frontier ---
    fig3, axes3 = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.15]})
    ax3a, ax3b, ax3c = axes3

    sep_e4 = core["sep_diag"]["CS22_E4_Combo_M1ChopDamper"]["b26"]
    okeys = ["vol_sw", "i1_cond_z", "grad_rv", "pyr_slp_macro"]
    olbls = ["VolSw (slp*zRV)", "I1_cond*", "CascGrad (zRV_p4-k)", "PyrMacroSlp"]
    pos_pfs, neg_pfs = [], []
    for ok in okeys:
        ks_sub = [k for k in sep_e4[ok].keys() if k != "pf_gap"]
        pos_pfs.append(sep_e4[ok][ks_sub[0]]["pf"])
        neg_pfs.append(sep_e4[ok][ks_sub[1]]["pf"])
    xo = np.arange(len(okeys))
    ax3a.bar(xo - 0.18, pos_pfs, width=0.35, color="#1f77b4", label="Aligned / Expanding (>0)")
    ax3a.bar(xo + 0.18, neg_pfs, width=0.35, color="#d62728", label="Opposed / Contracting (<=0)")
    ax3a.axhline(1.0, color="black", ls="--", lw=0.8)
    ax3a.set_xticks(xo)
    ax3a.set_xticklabels(olbls, rotation=18, fontsize=7.6)
    ax3a.set_ylabel("B26 OOS Trade PF (40bps)")
    ax3a.set_title("A. Cascade Operators B26 PF Sep (CS22_E4)", fontweight="bold")
    ax3a.legend(loc="best", fontsize=7.2, frameon=True, facecolor="white")
    ax3a.grid(axis="y", alpha=0.25)

    p4 = core["plateau_4x4"]
    ebs = sorted({r["eta_volsw_boost"] for r in p4})
    eds = sorted({r["eta_volsw_damp"] for r in p4})
    mat_p = np.zeros((len(ebs), len(eds)))
    txt_p = [["" for _ in eds] for _ in ebs]
    for r in p4:
        i = ebs.index(r["eta_volsw_boost"])
        j = eds.index(r["eta_volsw_damp"])
        mat_p[i, j] = r["calmar"]
        txt_p[i][j] = f"Cal {r['calmar']:.2f}\nB26 {r['calmar_b26']:.2f}\nDD {r['mdd']:.1f}%"
    im3 = ax3b.imshow(mat_p, cmap="YlGnBu", aspect="auto")
    ax3b.set_xticks(np.arange(len(eds)))
    ax3b.set_xticklabels([f"Damp={d:.2f}" for d in eds], fontsize=7.6)
    ax3b.set_yticks(np.arange(len(ebs)))
    ax3b.set_yticklabels([f"Boost={b:.2f}" for b in ebs], fontsize=7.6)
    ax3b.set_title("B. H4 4x4 Grid: VolSw Boost x Damp", fontweight="bold")
    for i in range(len(ebs)):
        for j in range(len(eds)):
            ax3b.text(j, i, txt_p[i][j], ha="center", va="center", fontsize=6.9, color="#111111")
    fig3.colorbar(im3, ax=ax3b, fraction=0.046, pad=0.04)

    for sk, rm in raw_metrics.items():
        if "Pure0" in sk:
            col, mk = "#9467bd", "D"
        elif sk.startswith("CS22"):
            col, mk = "#7f7f7f", "s"
        else:
            col, mk = "#1f77b4", "o"
        ax3c.scatter(rm["mtm_calmar"], rm["b26_oos"]["calmar"], color=col, marker=mk, s=66, alpha=0.92)
        short = sk.replace("CS23_", "").replace("CS22_", "").replace("Combo_", "")[:17]
        ax3c.annotate(short, (rm["mtm_calmar"], rm["b26_oos"]["calmar"]), fontsize=6.8, xytext=(4, 3), textcoords="offset points")
    e4_ref = raw_metrics["CS22_E4_Combo_M1ChopDamper"]
    ax3c.axvline(e4_ref["mtm_calmar"], color="red", ls="--", lw=0.9, label="CS22_E4 Ref")
    ax3c.axhline(e4_ref["b26_oos"]["calmar"], color="red", ls="--", lw=0.9)
    ax3c.set_xlabel("Full 75M Calmar")
    ax3c.set_ylabel("B2..B6 OOS Calmar")
    ax3c.set_title("C. CS-23 Full vs B26 Calmar Frontier", fontweight="bold")
    ax3c.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white")
    ax3c.grid(alpha=0.25)

    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs23_portfolio_frontier_and_4x4.png", bbox_inches="tight")
    plt.close(fig3)

    # --- Fig 4: 1m MTM Equity Curves & B1..B6 Comparison ---
    fig4, (ax4a, ax4b) = plt.subplots(2, 1, figsize=(14.0, 8.4), gridspec_kw={"height_ratios": [1.35, 1.0]})
    dt_idx = pd.to_datetime(core["base_ctx"]["ts_1m_sec"], unit="s", utc=True)
    sl = slice(None, None, 240)
    dt_ds = dt_idx[sl]
    eq_cfg = [
        ("CS22_Base_Combo", "CS22_Base_Combo", "#7f7f7f", "--", 1.8),
        ("CS22_E4_Combo_M1ChopDamper", "CS22_E4 (M1Chop Ref)", "#1f77b4", "-", 2.2),
        ("CS23_P2_E4_VolSwSymMod", "P2 VolSwSymMod", "#2ca02c", "-", 2.0),
        ("CS23_P3_E4_I1CondSym", "P3 I1CondSym", "#ff7f0e", "-.", 1.9),
        ("CS23_P7_E4_FullCascSynergy", "P7 FullCascSynergy", "#d62728", "-", 2.1),
        ("CS23_P8_Pure0_CascSynergy", "P8 Pure0_CascSynergy", "#9467bd", "-.", 1.9),
    ]
    for k, lb, col, ls, lw in eq_cfg:
        rm = raw_metrics[k]
        ax4a.plot(dt_ds, all_eq_1m[k][sl], color=col, ls=ls, lw=lw, label=f"{lb} (Cal {rm['mtm_calmar']:.2f}, B26 {rm['b26_oos']['calmar']:.2f}, DD {rm['mtm_mdd']:.1f}%)")
    ax4a.axvline(pd.Timestamp("2022-01-01 00:00:00+00:00"), color="black", ls=":", lw=1.0)
    ax4a.set_ylabel("Cumulative 1m MTM Net (%)")
    ax4a.set_title("A. CS-23 Portfolio Equity Curves (1m MTM)", fontweight="bold")
    ax4a.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    ax4a.grid(alpha=0.25)

    x_blk = np.arange(len(bids))
    w_b = 0.13
    for idx_k, (k, lb, col, _, _) in enumerate(eq_cfg):
        vals = [raw_metrics[k]["blocks"][b]["mtm_tot_40"] for b in bids]
        off = (idx_k - (len(eq_cfg) - 1) / 2.0) * w_b
        ax4b.bar(x_blk + off, vals, width=w_b, label=lb.split(" ")[0], color=col)
    ax4b.axhline(0.0, color="black", lw=0.8)
    ax4b.set_xticks(x_blk)
    ax4b.set_xticklabels([b.split("_")[0] for b in bids])
    ax4b.set_ylabel("Block 40bps MTM (%)")
    ax4b.set_title("B. Per-Block B1..B6 Comparison", fontweight="bold")
    ax4b.legend(loc="upper right", ncol=6, fontsize=8.0, frameon=True, facecolor="white")
    ax4b.grid(axis="y", alpha=0.25)
    fig4.tight_layout()
    fig4.savefig(PLOTS_DIR / "obs_cs23_equity_and_blocks.png", bbox_inches="tight")
    plt.close(fig4)


# ==============================================================================
# 7. MAIN ENTRYPOINT
# ==============================================================================

def main() -> None:
    t0 = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("CS-23 (#226): Fractal Cascade Cross-Scale Vol x Direction & Pyramid Audit")
    print("=" * 72)

    df_1h, df_1m = load_sealed_wf_universe()
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    print("[Stage 1] Running H1..H4 on sealed BTCUSD Dev Universe (< 2026-04-01)...")
    core = run_cs23_core(df_1h, df_1m, include_full_analysis=True)
    base_ctx = core["base_ctx"]
    df_1d = core["df_1d"]

    raw_metrics: dict[str, Any] = {}
    all_eq_1m: dict[str, np.ndarray] = {}
    scorecard: list[dict[str, Any]] = []
    max_align_err = 0.0

    ts_1m_sec = base_ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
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
    i_b2_1m = int(np.searchsorted(ts_1m_sec, block_bounds[1]["s_sec"], side="left"))
    purge_sec = int(WF_DEFAULT_PURGE_HOURS) * 3600

    for sname, tr_list in core["trades"].items():
        s40 = _summarize_subset(tr_list, use_60bps=False)
        s60 = _summarize_subset(tr_list, use_60bps=True)
        s_lg = _summarize_subset([t for t in tr_list if t["side"] == "long"], use_60bps=False)
        s_sh = _summarize_subset([t for t in tr_list if t["side"] == "short"], use_60bps=False)

        eq_1m, mtm_mdd, peak_lev, term_mtm_adj, daily_r = _build_1m_mtm_and_daily(tr_list, ts_1m_sec, c_1m, df_1d.index)
        align_err = abs(term_mtm_adj - float(sum(float(t["net_ret_40"]) * 100.0 for t in tr_list)))
        max_align_err = max(max_align_err, align_err)
        assert align_err < 1e-4, f"1m MTM alignment error in {sname}: {align_err}"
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

        pval = _stationary_bootstrap_pvalue(daily_r.to_numpy(dtype=float))
        all_eq_1m[sname] = eq_1m
        raw_metrics[sname] = {
            "full_40bps": s40, "full_60bps": s60,
            "mtm_mdd": round(float(mtm_mdd), 2), "mtm_calmar": mtm_calmar,
            "peak_lev": round(float(peak_lev), 2),
            "b26_oos": {"tot40": tot_b26, "mdd": mdd_b26, "calmar": cal_b26},
            "long_40bps": s_lg, "short_40bps": s_sh,
            "pos_blocks_purged": pos_blocks_purged, "bootstrap_p": round(float(pval), 6),
            "align_err": float(align_err), "blocks": blocks_out,
        }
        scorecard.append({
            "strategy": sname,
            "n": s40["n"],
            "wr": s40["wr"],
            "pf_40": s40["pf"],
            "tot_40": s40["tot"],
            "tot_60": s60["tot"],
            "mdd_1m": round(float(mtm_mdd), 2),
            "calmar": mtm_calmar,
            "long_tot": s_lg["tot"],
            "short_tot": s_sh["tot"],
            "b1_tot": blocks_out["B1_HighVol_Bull"]["mtm_tot_40"],
            "b4_tot": blocks_out["B4_PostHalving_ChopBull"]["mtm_tot_40"],
            "b26_tot": tot_b26,
            "b26_dd": mdd_b26,
            "b26_calmar": cal_b26,
            "purged_pos_blocks": pos_blocks_purged,
            "p_value": round(float(pval), 6),
        })

    print("\n--- CS-23 1m MTM Portfolio Scorecard ---")
    for r in scorecard:
        print(
            f"  {r['strategy']:<30} N={r['n']:>3} WR={r['wr']:>4.1f}% PF={r['pf_40']:>4.2f} "
            f"Tot40={r['tot_40']:>+7.2f}% DD={r['mdd_1m']:>+6.2f}% Cal={r['calmar']:>5.2f} "
            f"B26={r['b26_tot']:>+6.2f}% B26DD={r['b26_dd']:>+6.2f}% B26Cal={r['b26_calmar']:>4.2f} "
            f"Purg={r['purged_pos_blocks']}/6 p={r['p_value']:.4f}"
        )

    e4_ref = raw_metrics["CS22_E4_Combo_M1ChopDamper"]
    beats_both = sum(1 for c in core["plateau_4x4"] if c["calmar"] > e4_ref["mtm_calmar"] and c["calmar_b26"] > e4_ref["b26_oos"]["calmar"])
    beats_cal = sum(1 for c in core["plateau_4x4"] if c["calmar"] > e4_ref["mtm_calmar"])
    beats_b26 = sum(1 for c in core["plateau_4x4"] if c["calmar_b26"] > e4_ref["b26_oos"]["calmar"])
    print(f"\n  [H4 Plateau 4x4 vs CS22_E4] beats_both={beats_both}/16, beats_cal={beats_cal}/16, beats_b26={beats_b26}/16")

    print("\n[Stage 2] Running Mandatory Invariants (Causality Shock + Dual Symmetry)...")
    inv_res = run_invariants_audit(df_1h, df_1m, core)
    inv_res["max_1m_mtm_align_err"] = max_align_err

    print("\n[Stage 3] Generating 4 Visualization Plots...")
    _plot_cs23_figures(core, raw_metrics, all_eq_1m)

    out_payload = {
        "issue": 226,
        "experiment_id": "CS-23",
        "holdout_sealed_after": HOLDOUT_START,
        "dataset": {
            "symbol": "BTCUSD",
            "dev_start": str(df_1h.index.min()),
            "dev_end": str(df_1h.index.max()),
            "n_1h": len(df_1h),
            "n_1m": len(df_1m),
        },
        "scale_ladder": {
            "cascade_ladder": list(CASCADE_LADDER),
            "focal_ks": list(FOCAL_KS),
            "cond_target_ks": list(COND_TARGET_KS),
        },
        "invariants": inv_res,
        "h1_fractal_offset_and_pyramid": core["h1_data"],
        "h2_upgraded_i2_cascade_pyramid": core["h2_data"],
        "h3_universal_i1_cond": core["h3_data"],
        "h4_portfolio": {
            "scorecard": scorecard,
            "raw_metrics": raw_metrics,
            "standalone_sep_diag": core["sep_diag"],
            "plateau_4x4": core["plateau_4x4"],
            "plateau_summary_vs_cs22_e4": {
                "ref_calmar": e4_ref["mtm_calmar"],
                "ref_b26_calmar": e4_ref["b26_oos"]["calmar"],
                "beats_both": beats_both,
                "beats_cal": beats_cal,
                "beats_b26": beats_b26,
                "verdict": "Supported" if beats_both >= 9 else ("Constrained" if beats_both >= 1 else "Refuted"),
            },
        },
    }
    mpath = EXP_DIR / "metrics.json"
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(_clean_json(out_payload), f, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"\n[DONE] CS-23 saved to {mpath} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
