#!/usr/bin/env python3
"""CS-25 (#230): Decoupled S4 Plateau, 4H-R3 AFS / PyrShear / S1-S5 Causal Calibration,
Longer-Scale (k+1..k+4) Loss Counterfactual Audit & Comprehensive Unused Feature Scan.

Strictly sealed BTCUSD Dev Universe (2020-01-01..2026-03-31, Holdout >= 2026-04-01 SEALED).
ZERO SA_1DShield, ZERO 4h_sa_flip, ZERO hardcoded 144h/233h anchors in library primitives.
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

# Configure clean Japanese-capable fonts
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


exp171 = _load_mod("exp171_cs25", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp181 = _load_mod("exp181_cs25", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs25", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs25", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs25", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs25", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp214 = _load_mod("exp214_cs25", "03_KNOWLEDGE/experiments/214-cs17-sleeve-matched-scale-and-mor212-structure/run.py")
exp216 = _load_mod("exp216_cs25", "03_KNOWLEDGE/experiments/216-cs18-hocap-coil-frontier-and-universal-i4v2/run.py")
exp220 = _load_mod("exp220_cs25", "03_KNOWLEDGE/experiments/220-cs20-mor212h2-ix-s2box-i2rv/run.py")
exp222 = _load_mod("exp222_cs25", "03_KNOWLEDGE/experiments/222-cs21-r3-ixcap-s2box-and-s1vol/run.py")
exp224 = _load_mod("exp224_cs25", "03_KNOWLEDGE/experiments/224-cs22-1m-microstructure-utility/run.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)
SPEC_KS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
S4_KS: tuple[int, ...] = (5, 6)
STATE_NAMES: tuple[str, ...] = ("S1_Trend", "S2_MacroBox", "S3_Exhaust", "S4_Turbulence", "S5_CounterTide")

load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
to_unix_sec = exp171.to_unix_sec
_make_trade = exp171._make_trade
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
_lookup_causal = exp216._lookup_causal
_clean_json = exp216._clean_json


# ==============================================================================
# 1. HELPERS & FAST DECOUPLED S4 SIMULATOR
# ==============================================================================

def _safe_nanmean_rows(mat: np.ndarray) -> np.ndarray:
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    s = np.sum(np.where(fin, mat, 0.0), axis=1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def _expanding_causal_median(x: np.ndarray, min_samples: int = 720) -> np.ndarray:
    """Strictly causal expanding median (computed via hourly step updates)."""
    s = pd.Series(x, dtype=float)
    med = s.expanding(min_periods=min_samples).median().to_numpy(dtype=float)
    return med


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    q = np.full(m, np.nan, dtype=float)
    fin = np.isfinite(p)
    if not np.any(fin):
        return q
    idx = np.where(fin)[0]
    pf = p[idx]
    order = np.argsort(pf)
    ps = pf[order]
    n_f = len(ps)
    raw_q = ps * n_f / np.arange(1, n_f + 1, dtype=float)
    adj_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    adj_q = np.clip(adj_q, 0.0, 1.0)
    q_sub = np.empty(n_f, dtype=float)
    q_sub[order] = adj_q
    q[idx] = q_sub
    return q


def _residualize_against_weight(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Linear residual y - (a + b * w) using finite pairs only."""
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


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    m = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 15:
        return float("nan"), float("nan")
    xv, yv = x[m], y[m]
    if float(np.std(xv)) <= 1e-12 or float(np.std(yv)) <= 1e-12:
        return float("nan"), float("nan")
    r = spearmanr(xv, yv)
    ic = float(r.statistic) if np.isfinite(r.statistic) else float("nan")
    pv = float(r.pvalue) if np.isfinite(r.pvalue) else float("nan")
    return ic, pv


def _safe_auc(x: np.ndarray, y_bin: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y_bin)
    if int(np.sum(m)) < 15 or len(np.unique(y_bin[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y_bin[m], x[m]))


def _daily_corr_with_ref(
    d_ref: np.ndarray,
    tr_b: list[dict[str, Any]],
    ts_1m_sec: np.ndarray,
    c_1m: np.ndarray,
    d_idx: pd.DatetimeIndex,
) -> float:
    _, _, _, _, d_b_ser = _build_1m_mtm_and_daily(tr_b, ts_1m_sec, c_1m, d_idx)
    d_b = d_b_ser.to_numpy(dtype=float)
    if float(np.std(d_ref)) <= 1e-12 or float(np.std(d_b)) <= 1e-12:
        return 0.0
    c = float(np.corrcoef(d_ref, d_b)[0, 1])
    return c if np.isfinite(c) else 0.0


def _scan_1m_chandelier_fast(
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    i0: int,
    i1: int,
    side: int,
    ext_log: float,
    k_mult: float,
    entry_atr: float,
) -> tuple[bool, int, float, float]:
    """Strictly causal & exact dual-symmetric 1m Chandelier stop scan using precomputed indices."""
    if i0 >= i1:
        return False, -1, 0.0, ext_log
    dist = float(k_mult) * float(entry_atr)
    for m in range(i0, i1):
        if side == 1:
            stp_log = ext_log - dist
            if ll_1m[m] <= stp_log:
                return True, int(ts_1m_sec[m]) + 60, min(float(o_1m[m]), float(np.exp(stp_log))), ext_log
            if lh_1m[m] > ext_log:
                ext_log = float(lh_1m[m])
        else:
            stp_log = ext_log + dist
            if lh_1m[m] >= stp_log:
                return True, int(ts_1m_sec[m]) + 60, max(float(o_1m[m]), float(np.exp(stp_log))), ext_log
            if ll_1m[m] < ext_log:
                ext_log = float(ll_1m[m])
    return False, -1, 0.0, ext_log


def simulate_s4_decoupled(
    mode: str,
    slp_band: np.ndarray,
    pos_band: np.ndarray,
    z_par_rv: np.ndarray,
    atr_exec: np.ndarray,
    ts_1h_open: np.ndarray,
    ts_1h_close: np.ndarray,
    idx_1m_open: np.ndarray,
    idx_1m_close: np.ndarray,
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    lc_1m: np.ndarray,
    tau_slp: float = 0.45,
    tau_z: float = 0.50,
    tau_pos: float = 0.75,
    min_hold_bars: int = 12,
    cooldown_bars: int = 12,
) -> list[dict[str, Any]]:
    """Decoupled direction x parent-vol gate S4 sleeve (eliminates slope*tanh(z) interference)."""
    n1h = len(ts_1h_close)
    n1m = len(ts_1m_sec)
    trades: list[dict[str, Any]] = []
    pos = 0
    pos_kind = 0  # +1 mom, -1 mr
    ent_bar = -1
    ent_sec = 0
    t0_sec = 0
    p_ent = 0.0
    ext_log = 0.0
    entry_atr = 0.0
    next_free_bar = 100

    for t in range(100, n1h - 1):
        slp = float(slp_band[t])
        pk = float(pos_band[t])
        zrv = float(z_par_rv[t])
        at = float(atr_exec[t])
        if not (np.isfinite(slp) and np.isfinite(pk) and np.isfinite(zrv) and np.isfinite(at) and at > 1e-8):
            continue

        b_open = int(ts_1h_open[t])
        b_close = int(ts_1h_close[t])
        i0 = int(idx_1m_open[t])
        i1 = int(idx_1m_close[t])

        if pos != 0:
            k_mult = 4.0 if pos_kind == -1 else 4.5
            stopped, ex_sec, fill_px, ext_log = _scan_1m_chandelier_fast(
                ts_1m_sec, o_1m, lh_1m, ll_1m, i0, i1, pos, ext_log, k_mult, entry_atr
            )
            if stopped:
                trades.append(_make_trade(t0_sec, ent_sec, ex_sec, pos, p_ent, fill_px, weight=1.0, reason="1m_chand"))
                pos = 0
                pos_kind = 0
                next_free_bar = t + cooldown_bars
                continue

            if t - ent_bar >= min_hold_bars:
                if pos_kind == -1:  # low-vol MR
                    do_exit = (float(pos) * pk >= 0.0) or (zrv > 0.0)
                else:  # high-vol Mom
                    do_exit = (float(pos) * slp <= 0.0) or (zrv < -0.10)
                if do_exit and i1 < n1m:
                    trades.append(_make_trade(t0_sec, ent_sec, b_close, pos, p_ent, float(o_1m[i1]), weight=1.0, reason="dec_exit"))
                    pos = 0
                    pos_kind = 0
                    next_free_bar = t + cooldown_bars
                    continue

        if pos == 0 and t >= next_free_bar:
            want = 0
            kind = 0
            if mode == "dual":
                if zrv >= tau_z and abs(slp) >= tau_slp:
                    want = 1 if slp > 0.0 else -1
                    kind = 1
                elif zrv <= -tau_z and abs(pk) >= tau_pos and abs(slp) >= 0.5 * tau_slp:
                    want = -1 if pk > 0.0 else 1
                    kind = -1
            elif mode == "lowvol_mr":
                if zrv <= -tau_z and abs(pk) >= tau_pos and abs(pk) > 1e-12:
                    want = -1 if pk > 0.0 else 1
                    kind = -1
            else:  # highvol_mom
                if zrv >= tau_z and abs(slp) >= tau_slp:
                    want = 1 if slp > 0.0 else -1
                    kind = 1

            if want != 0 and i1 < n1m:
                pos = want
                pos_kind = kind
                ent_bar = t
                t0_sec = b_open
                ent_sec = b_close
                p_ent = float(o_1m[i1])
                ext_log = math.log(p_ent)
                entry_atr = at

    if pos != 0:
        ex_s = int(ts_1m_sec[-1]) + 60
        trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, float(np.exp(lc_1m[-1])), weight=1.0, reason="eod_flat"))
    return trades


def extract_extra_1m_features(
    es: int,
    d_val: int,
    ts_1m_close: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    m1_arrs: dict[str, np.ndarray],
    ts_1h_close: np.ndarray,
    atr20_1h: np.ndarray,
) -> dict[str, float]:
    """Extended strictly causal & dual-EVEN 1m entry feature extractor."""
    base = exp224.extract_1m_entry_features(es, d_val, ts_1m_close, lh_1m, ll_1m, m1_arrs, ts_1h_close, atr20_1h)
    m_end = int(np.searchsorted(ts_1m_close, es, side="right")) - 1
    if m_end < 240:
        return {
            **base,
            "m1_range_accel": 0.0,
            "m1_clv_dir": 0.0,
            "m1_spike_cnt_60": 0.0,
            "m1_eff_15": 0.5,
            "m1_eff_240": 0.5,
        }
    lc_1m = m1_arrs["lc_1m"]
    csum_r = m1_arrs["csum_r"]
    csum_dc = m1_arrs["csum_abs_dc"]
    sp25 = m1_arrs["is_spike25"]

    mean15 = float(csum_r[m_end + 1] - csum_r[m_end - 14]) / 15.0
    mean60 = float(csum_r[m_end + 1] - csum_r[m_end - 59]) / 60.0
    m1_range_accel = (mean15 / max(mean60, 1e-8)) - 1.0

    hi15 = float(np.max(lh_1m[m_end - 14 : m_end + 1]))
    lo15 = float(np.min(ll_1m[m_end - 14 : m_end + 1]))
    rng15 = max(hi15 - lo15, 1e-12)
    # Cancellation-free symmetric CLV * direction -> strictly EVEN under dual log-inversion
    clv_odd = ((float(lc_1m[m_end]) - lo15) - (hi15 - float(lc_1m[m_end]))) / rng15
    m1_clv_dir = float(d_val) * clv_odd

    m1_spike_cnt_60 = float(np.mean(sp25[m_end - 59 : m_end + 1]))

    net15 = abs(float(lc_1m[m_end] - lc_1m[m_end - 15]))
    path15 = float(csum_dc[m_end + 1] - csum_dc[m_end - 14])
    m1_eff_15 = net15 / max(path15, 1e-12)

    net240 = abs(float(lc_1m[m_end] - lc_1m[m_end - 240]))
    path240 = float(csum_dc[m_end + 1] - csum_dc[m_end - 239])
    m1_eff_240 = net240 / max(path240, 1e-12)

    return {
        **base,
        "m1_range_accel": float(m1_range_accel),
        "m1_clv_dir": float(m1_clv_dir),
        "m1_spike_cnt_60": float(m1_spike_cnt_60),
        "m1_eff_15": float(m1_eff_15),
        "m1_eff_240": float(m1_eff_240),
    }


# ==============================================================================
# 2. CORE CS-25 SUITE
# ==============================================================================

def run_cs25_core(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_full_analysis: bool = True,
    h4_top1_spec: dict[str, Any] | None = None,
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

    # Scale-relative ladder, stencils, targets, universal OOS audits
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

    # 9-scale 5-layer recursive pyramid
    pyr_ch = {
        "z_rv": z_rv_v2,
        "z_eff": z_eff,
        "slope_mid": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["slope_mid"] for k in EXTENDED_FOCAL_INDICES},
        "pos": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["pos"] for k in EXTENDED_FOCAL_INDICES},
        "afs": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["afs"] for k in EXTENDED_FOCAL_INDICES},
        "box_chop": {k: ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["box_chop"] for k in EXTENDED_FOCAL_INDICES},
    }
    pyr_9 = compute_scale_ladder_pyramid(ladder, pyr_ch, focal_ks=EXTENDED_FOCAL_INDICES)

    # Causal Price-vs-AFS divergence across k in (2..11) for H2/H3/H4
    afs_div_by_k: dict[int, dict[str, np.ndarray]] = {}
    for k in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        S_k = EXTENDED_CASCADE_LADDER[k]
        sd = ladder["scales"][S_k]
        afs_div_by_k[k] = compute_causal_afs_price_divergence(
            ladder["lh"], ladder["ll"], ladder["lc"],
            sd["afs"], sd["afs_slope"], sd["afs_curv"],
            sd["pos"], sd["slope_mid"], sd["curv_mid"], sd["sigma"], S_k,
        )

    # H2c: Calibrated & Raw 5-state situation spectrum across k in (2..11)
    sit_raw: dict[int, dict[str, np.ndarray]] = {}
    sit_cal: dict[int, dict[str, np.ndarray]] = {}
    for k in EXTENDED_FOCAL_INDICES:
        S_k = EXTENDED_CASCADE_LADDER[k]
        ps = {
            "I2": pred_rv_v2[k],
            "I5": i5_audit["per_scale"][k]["oos_preds"],
        }
        if k in i4_exh_audit["per_scale"]:
            ps["I4_exhaust"] = i4_exh_audit["per_scale"][k]["oos_preds"]
        sit_raw[k] = classify_scale_k_situation(stencils_base[k], ps, ladder["scales"][S_k]["sigma"], calibrate_causal=False)
        sit_cal[k] = classify_scale_k_situation(stencils_base[k], ps, ladder["scales"][S_k]["sigma"], calibrate_causal=True, min_calib_samples=720)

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
    o_1m, lh_1m, ll_1m, lc_1m = base_ctx["o_1m"], base_ctx["lh_1m"], base_ctx["ll_1m"], base_ctx["lc_1m"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    ts_4h_close = base_ctx["ts_4h_close"]
    ts_1d_close = sf_ctx["ts_1d_open"] + 86400
    atr20_1h = np.asarray(univ_std["ladder"]["atr20"], dtype=float)

    # Precomputed 1m bar boundaries for fast H1 grid scanning
    idx_1m_open = np.searchsorted(ts_1m_sec, ts_1h_open, side="left")
    idx_1m_close = np.searchsorted(ts_1m_sec, ts_1h_close, side="left")

    pos_c1h, slp_c1h = sf_ctx["pos_cont_1h"], sf_ctx["slp_cont_1h"]
    cliff_d = sf_ctx["sf_cliff_density"]
    opp_lg, opp_sh = wall_sig["opp_wall_long"], wall_sig["opp_wall_short"]
    mc_z = macro_chop["sf_macro_chop_z"]

    fz_i3, fz_i4_rev, fz_i4_exh = ideal_sig["z_i3_hold"], ideal_sig["z_i4_rev"], ideal_sig["z_i4_exhaust"]
    fz_i4_haz, fz_i5_eff = ideal_sig["z_i4_haz"], ideal_sig["z_i5_eff"]
    b45, b78 = univ_std["bands"]["k45"], univ_std["bands"]["k78"]

    # Pyramid macro & shear
    pyr_slp_macro = pyr_9["slope_mid"]["macro"]
    pyr_slp_fast = pyr_9["slope_mid"]["fast"]
    pyr_slp_shear = pyr_9["slope_mid"]["shear"]

    # R3 AFS signals (k in {4, 5} = 34h, 55h)
    afs_div_turn_r3 = _safe_nanmean_rows(np.column_stack([afs_div_by_k[4]["div_reg_turn_signed"], afs_div_by_k[5]["div_reg_turn_signed"]]))
    afs_lead_r3 = _safe_nanmean_rows(np.column_stack([afs_div_by_k[4]["afs_lead_bars_norm"], afs_div_by_k[5]["afs_lead_bars_norm"]]))
    pos_r3_mean = _safe_nanmean_rows(np.column_stack([ladder["scales"][EXTENDED_CASCADE_LADDER[4]]["pos"], ladder["scales"][EXTENDED_CASCADE_LADDER[5]]["pos"]]))

    # Longer-scale k+2 slopes (R3: k=5->7 (144h); 1D: k=7->9 (377h))
    slp_r3_kp2 = ladder["scales"][EXTENDED_CASCADE_LADDER[7]]["slope_mid"]
    slp_1d_kp2 = ladder["scales"][EXTENDED_CASCADE_LADDER[9]]["slope_mid"]

    # S4 decoupled series (k in {5,6}, parent k+4 in {9,10})
    slp_s4 = _safe_nanmean_rows(np.column_stack([ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["slope_mid"] for k in S4_KS]))
    pos_s4 = _safe_nanmean_rows(np.column_stack([ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["pos"] for k in S4_KS]))
    z_par_rv_s4 = _safe_nanmean_rows(np.column_stack([z_rv_v2[k + 4] for k in S4_KS]))
    atr_s4 = ladder["scales"][EXTENDED_CASCADE_LADDER[5]]["atr_s"]

    # Exact CS-22 base sleeve definitions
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

    def _r3_trail_dyn_afs(h4p: int, _mfe: float) -> float:
        if h4p >= 0:
            ts = int(ts_4h_close[h4p])
            ad_abs = abs(_lookup_causal(ts_1h_close, afs_div_turn_r3, ts))
            pos_abs = abs(_lookup_causal(ts_1h_close, pos_r3_mean, ts))
            ld_v = _lookup_causal(ts_1h_close, afs_lead_r3, ts)
            if ad_abs > 1e-12 or (pos_abs >= 0.85 and ld_v > 0.10):
                return 3.5
        return _r3_trail_dyn_i2i5(h4p, _mfe)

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

    def _apply_cs25_sleeve(
        tr_list: list[dict[str, Any]],
        is_r3: bool = False,
        d_chop: float = 0.35,
        r3_afs_mode: str = "none",  # none | soft_damp | hard_veto
        pyr_mode: str = "none",     # none | hard_veto | veto_shear_rescue | asym_shear
        kp2_damp: bool = False,
        top1_spec: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        kept = tr_list
        if r3_afs_mode == "hard_veto" and is_r3:
            kept = [
                t for t in kept
                if float(1 if t["side"] == "long" else -1) * _lookup_causal(ts_1h_close, afs_div_turn_r3, int(t["entry_sec"])) >= 0.0
            ]
        if pyr_mode == "hard_veto":
            kept = [
                t for t in kept
                if float(1 if t["side"] == "long" else -1) * _lookup_causal(ts_1h_close, pyr_slp_macro, int(t["entry_sec"])) > 0.0
            ]
        elif pyr_mode == "veto_shear_rescue":
            new_kept = []
            for t in kept:
                es = int(t["entry_sec"])
                dv = float(1 if t["side"] == "long" else -1)
                pm = dv * _lookup_causal(ts_1h_close, pyr_slp_macro, es)
                psh = dv * _lookup_causal(ts_1h_close, pyr_slp_shear, es)
                pfa = dv * _lookup_causal(ts_1h_close, pyr_slp_fast, es)
                if (np.isfinite(pm) and pm > 0.0) or (np.isfinite(psh) and np.isfinite(pfa) and psh > 0.15 and pfa > 0.0):
                    new_kept.append(t)
            kept = new_kept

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
            # H2a: 4H R3 surgical AFS soft damp
            if r3_afs_mode == "soft_damp" and is_r3:
                ad = float(d_val) * _lookup_causal(ts_1h_close, afs_div_turn_r3, es)
                dp = float(d_val) * _lookup_causal(ts_1h_close, pos_r3_mean, es)
                ld = _lookup_causal(ts_1h_close, afs_lead_r3, es)
                if ad < 0.0 or (dp >= 0.85 and ld > 0.10):
                    mult *= 0.55
            # H2b: PyrMacro + Shear asymmetric continuous weighting
            if pyr_mode == "asym_shear":
                pm = float(d_val) * _lookup_causal(ts_1h_close, pyr_slp_macro, es)
                psh = float(d_val) * _lookup_causal(ts_1h_close, pyr_slp_shear, es)
                if pm > 0.0 and psh >= 0.0:
                    mult *= 1.0 + 0.12 * math.tanh(pm)
                elif pm <= 0.0 and psh < 0.0:
                    mult *= 0.70
                # If pm <= 0 but psh >= 0 (early reversal turning), exempt from damping!
            # H3: Longer-scale k+2 counter-trend damping
            if kp2_damp:
                slp_l = float(d_val) * _lookup_causal(ts_1h_close, slp_r3_kp2 if is_r3 else slp_1d_kp2, es)
                if np.isfinite(slp_l) and slp_l < 0.0:
                    mult *= 0.70
            # H4: Fixed Discovery Top-1 unused feature damp (passed explicitly for strict 0.0 causality)
            if top1_spec is not None:
                arr_src = top1_spec["arr_r3"] if is_r3 else top1_spec["arr_1d"]
                sgn = float(top1_spec["sign"])
                is_odd = bool(top1_spec["is_odd"])
                med_v = float(top1_spec["median"])
                raw_v = _lookup_causal(ts_1h_close, arr_src, es)
                if np.isfinite(raw_v):
                    v = (float(d_val) * raw_v) if is_odd else raw_v
                    # Damp when feature is in unfavorable half relative to Discovery median
                    if sgn * (v - med_v) < 0.0:
                        mult *= 0.65
            return float(np.clip(mult, 0.30, 1.45))

        return exp196.scale_trades_by_entry_sec(kept, _fn)

    # Base simulated trades
    tr_c1_base, tr_s1_base, _ = exp224._sim_1d_sleeves_m1_exit(df_1d, base_ctx, m1_arrs, w_har_1d, "none")
    tr_r3_p2_dyn, _ = exp224._sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_weight_fixed, _r3_trail_dyn_i2i5, "none")
    tr_r3_p2_afs, _ = exp224._sim_4h_r3_m1_exit(base_ctx, m1_arrs, slp_cont_1d, pos_cont_1d, ts_1d_close, _veto_r3, _r3_weight_fixed, _r3_trail_dyn_afs, "none")

    def _combine(
        d_chop: float = 0.35,
        r3_afs_mode: str = "none",
        r3_afs_trail: bool = False,
        pyr_mode: str = "none",
        kp2_r3: bool = False,
        kp2_1d: bool = False,
        top1_spec: dict[str, Any] | None = None,
        extra_s4: tuple[str, list[dict[str, Any]], float] | None = None,
    ) -> list[dict[str, Any]]:
        c1_v = _scale_1d_fixed_mc(tr_c1_base, extra_vol="none")
        s1_v = _scale_1d_fixed_mc(tr_s1_base, extra_vol="har_rv")
        r3_src = tr_r3_p2_afs if r3_afs_trail else tr_r3_p2_dyn
        bs = 1.0 - (extra_s4[2] if extra_s4 is not None else 0.0)
        parts = [
            ("C1", _apply_cs25_sleeve(c1_v, False, d_chop, "none", pyr_mode, kp2_1d, top1_spec), 0.40 * bs),
            ("S1", _apply_cs25_sleeve(s1_v, False, d_chop, "none", pyr_mode, kp2_1d, top1_spec), 0.35 * bs),
            ("R3", _apply_cs25_sleeve(r3_src, True, d_chop, r3_afs_mode, pyr_mode, kp2_r3, top1_spec), 0.25 * bs),
        ]
        if extra_s4 is not None:
            parts.append((extra_s4[0], extra_s4[1], extra_s4[2]))
        return exp181._combine_weighted_sleeves(parts)

    # H1 representative decoupled S4 sleeves
    tr_s4a_dec = simulate_s4_decoupled("dual", slp_s4, pos_s4, z_par_rv_s4, atr_s4, ts_1h_open, ts_1h_close, idx_1m_open, idx_1m_close, ts_1m_sec, o_1m, lh_1m, ll_1m, lc_1m, tau_slp=0.45, tau_z=0.50, tau_pos=0.75)
    tr_s4b_dec = simulate_s4_decoupled("lowvol_mr", slp_s4, pos_s4, z_par_rv_s4, atr_s4, ts_1h_open, ts_1h_close, idx_1m_open, idx_1m_close, ts_1m_sec, o_1m, lh_1m, ll_1m, lc_1m, tau_slp=0.45, tau_z=0.50, tau_pos=0.85)
    tr_s4c_dec = simulate_s4_decoupled("highvol_mom", slp_s4, pos_s4, z_par_rv_s4, atr_s4, ts_1h_open, ts_1h_close, idx_1m_open, idx_1m_close, ts_1m_sec, o_1m, lh_1m, ll_1m, lc_1m, tau_slp=0.45, tau_z=0.50, tau_pos=0.75)

    trades: dict[str, list[dict[str, Any]]] = {
        "CS22_Base_Combo": _combine(d_chop=0.0),
        "CS22_E4_Combo_M1ChopDamper": _combine(d_chop=0.35),
        "CS24_M4_E4_PyrHardVeto": _combine(d_chop=0.35, pyr_mode="hard_veto"),
        # H1: Decoupled S4 standalone & 85/15 blends
        "CS25_S4a_DecDual": tr_s4a_dec,
        "CS25_S4b_DecLowVolMR": tr_s4b_dec,
        "CS25_S4c_DecHiVolMom": tr_s4c_dec,
        "CS25_B1_E4_Plus_DecDual": _combine(d_chop=0.35, extra_s4=("S4a", tr_s4a_dec, 0.15)),
        "CS25_B2_E4_Plus_DecLowVolMR": _combine(d_chop=0.35, extra_s4=("S4b", tr_s4b_dec, 0.15)),
        "CS25_B3_E4_Plus_DecHiVolMom": _combine(d_chop=0.35, extra_s4=("S4c", tr_s4c_dec, 0.15)),
        # H2a: 4H R3 surgical AFS
        "CS25_H2a1_R3_AFSSoftDamp": _combine(d_chop=0.35, r3_afs_mode="soft_damp"),
        "CS25_H2a2_R3_AFSHardVeto": _combine(d_chop=0.35, r3_afs_mode="hard_veto"),
        "CS25_H2a3_R3_AFSDynTrail": _combine(d_chop=0.35, r3_afs_trail=True),
        # H2b: PyrMacro + Shear
        "CS25_H2b1_PyrVetoShearRescue": _combine(d_chop=0.35, pyr_mode="veto_shear_rescue"),
        "CS25_H2b2_PyrAsymShear": _combine(d_chop=0.35, pyr_mode="asym_shear"),
        # H3: Longer-scale k+2 damping tests
        "CS25_H3a_R3_LongerKp2Damp": _combine(d_chop=0.35, kp2_r3=True),
        "CS25_H3b_1D_LongerKp2Damp": _combine(d_chop=0.35, kp2_1d=True),
        "CS25_H3c_Both_LongerKp2Damp": _combine(d_chop=0.35, kp2_r3=True, kp2_1d=True),
    }
    if h4_top1_spec is not None:
        trades["CS25_H4_UnusedTop1_Damp"] = _combine(d_chop=0.35, top1_spec=h4_top1_spec)

    # Full analysis outputs
    h1_s4a_grid: list[dict[str, Any]] = []
    h1_s4b_grid: list[dict[str, Any]] = []
    h2c_calib: dict[str, Any] = {}
    h3_audit: dict[str, Any] = {}
    h4_scan: dict[str, Any] = {}
    resolved_top1_spec: dict[str, Any] | None = None

    if include_full_analysis:
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        b5_sec = int((pd.Timestamp("2025-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2_1m = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))
        e4_tr = trades["CS22_E4_Combo_M1ChopDamper"]

        # --- H1: 4x4 Plateaus for S4a_DecDual and S4b_DecLowVolMR ---
        print("  [H1] Running S4a & S4b decoupled 4x4 plateau grids...")
        _, _, _, _, d_e4_ser = _build_1m_mtm_and_daily(e4_tr, ts_1m_sec, c_1m, df_1d.index)
        d_e4_arr = d_e4_ser.to_numpy(dtype=float)
        for tslp in (0.25, 0.35, 0.45, 0.55):
            for tz in (0.25, 0.50, 0.75, 1.00):
                tr_g = simulate_s4_decoupled("dual", slp_s4, pos_s4, z_par_rv_s4, atr_s4, ts_1h_open, ts_1h_close, idx_1m_open, idx_1m_close, ts_1m_sec, o_1m, lh_1m, ll_1m, lc_1m, tau_slp=tslp, tau_z=tz, tau_pos=0.75)
                mg = exp220._grid_stats(tr_g, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
                sub_g = _summarize_subset(tr_g, use_60bps=False) if tr_g else {"n": 0, "wr": 0.0, "pf": 0.0, "tot": 0.0}
                r_e4 = _daily_corr_with_ref(d_e4_arr, tr_g, ts_1m_sec, c_1m, df_1d.index) if tr_g else 0.0
                bl = _combine(d_chop=0.35, extra_s4=("S4a", tr_g, 0.15))
                mb = exp220._grid_stats(bl, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
                h1_s4a_grid.append({
                    "tau_slp": tslp, "tau_z": tz,
                    "n": int(sub_g["n"]), "wr": round(float(sub_g["wr"]), 2), "pf": round(float(sub_g["pf"]), 2),
                    "tot40": round(float(mg["tot40"]), 2), "calmar": round(float(mg["calmar"]), 2),
                    "r_e4": round(float(r_e4), 4),
                    "blend_calmar": round(float(mb["calmar"]), 2),
                    "blend_b26_cal": round(float(mb["calmar_b26"]), 2),
                    "blend_mdd": round(float(mb["mdd"]), 2),
                })

        for tpos in (0.65, 0.75, 0.85, 0.95):
            for tz in (0.25, 0.50, 0.75, 1.00):
                tr_g = simulate_s4_decoupled("lowvol_mr", slp_s4, pos_s4, z_par_rv_s4, atr_s4, ts_1h_open, ts_1h_close, idx_1m_open, idx_1m_close, ts_1m_sec, o_1m, lh_1m, ll_1m, lc_1m, tau_slp=0.45, tau_z=tz, tau_pos=tpos)
                mg = exp220._grid_stats(tr_g, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
                sub_g = _summarize_subset(tr_g, use_60bps=False) if tr_g else {"n": 0, "wr": 0.0, "pf": 0.0, "tot": 0.0}
                r_e4 = _daily_corr_with_ref(d_e4_arr, tr_g, ts_1m_sec, c_1m, df_1d.index) if tr_g else 0.0
                bl = _combine(d_chop=0.35, extra_s4=("S4b", tr_g, 0.15))
                mb = exp220._grid_stats(bl, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
                h1_s4b_grid.append({
                    "tau_pos": tpos, "tau_z": tz,
                    "n": int(sub_g["n"]), "wr": round(float(sub_g["wr"]), 2), "pf": round(float(sub_g["pf"]), 2),
                    "tot40": round(float(mg["tot40"]), 2), "calmar": round(float(mg["calmar"]), 2),
                    "r_e4": round(float(r_e4), 4),
                    "blend_calmar": round(float(mb["calmar"]), 2),
                    "blend_b26_cal": round(float(mb["calmar_b26"]), 2),
                    "blend_mdd": round(float(mb["mdd"]), 2),
                })

        # --- H2c: S1..S5 Causal Calibration Audit ---
        print("  [H2c] Auditing raw vs causally-calibrated S1..S5 spectrum...")
        shares_rows = []
        for k in SPEC_KS:
            dr = sit_raw[k]["dominant_state"][all_b26]
            dc = sit_cal[k]["dominant_state"][all_b26]
            vr = dr[dr >= 0]
            vc = dc[dc >= 0]
            shares_rows.append({
                "k": k, "scale_k": EXTENDED_CASCADE_LADDER[k],
                "raw_shares_pct": {STATE_NAMES[i]: round(float(np.mean(vr == i) * 100.0), 2) if len(vr) else 0.0 for i in range(5)},
                "cal_shares_pct": {STATE_NAMES[i]: round(float(np.mean(vc == i) * 100.0), 2) if len(vc) else 0.0 for i in range(5)},
            })
        # Target separation across calibrated states (pooled k in 2..8, B2..B6)
        tgt_sep: dict[str, dict[str, float]] = {}
        for tgt_nm in ("Y_I2_log_rv", "Y_I4_exhaust", "Y_I5_eff_ratio"):
            tgt_sep[tgt_nm] = {}
            for si, sn in enumerate(STATE_NAMES):
                vals = []
                for k in SPEC_KS:
                    m_st = all_b26 & (sit_cal[k]["dominant_state"] == si) & np.isfinite(targets[k][tgt_nm])
                    if np.any(m_st):
                        vals.append(targets[k][tgt_nm][m_st])
                tgt_sep[tgt_nm][sn] = round(float(np.mean(np.concatenate(vals))), 4) if vals else float("nan")
        # CS22_E4 B26 trades by calibrated state at sleeve-matched k (5 for R3, 7 for 1D)
        tr_by_cal_state: dict[str, Any] = {}
        for si, sn in enumerate(STATE_NAMES):
            sub_t = []
            for t in e4_tr:
                if int(t["entry_sec"]) < b2_sec:
                    continue
                is_r3 = str(t["reason"]).startswith("R3:")
                k_m = 5 if is_r3 else 7
                ii = int(np.searchsorted(ts_1h_close, int(t["entry_sec"]), side="right")) - 1
                if ii >= 0 and int(sit_cal[k_m]["dominant_state"][ii]) == si:
                    sub_t.append(t)
            st_s = _summarize_subset(sub_t, use_60bps=False) if sub_t else {"n": 0, "wr": 0.0, "pf": 0.0, "tot": 0.0}
            tr_by_cal_state[sn] = {"n": st_s["n"], "wr": round(st_s["wr"], 2), "pf": round(st_s["pf"], 2), "tot40": round(st_s["tot"], 2)}
        h2c_calib = {"state_shares_by_k": shares_rows, "target_means_by_cal_state": tgt_sep, "e4_b26_by_cal_state": tr_by_cal_state}

        # --- H3: Longer-Scale (k+1..k+4) Loss Counterfactual Audit ---
        print("  [H3] Running longer-scale (k+0..k+4) loss counterfactual audit...")
        # Causal expanding median of box_chop for each scale
        bc_med_by_k = {
            k: _expanding_causal_median(ladder["scales"][EXTENDED_CASCADE_LADDER[k]]["box_chop"], min_samples=720)
            for k in range(2, 13)
        }

        def _agg_lst(lst: list[dict[str, Any]]) -> dict[str, Any]:
            if not lst:
                return {"n": 0, "wr": 0.0, "pf": 0.0, "tot40": 0.0}
            s = _summarize_subset(lst, use_60bps=False)
            return {"n": int(s["n"]), "wr": round(float(s["wr"]), 2), "pf": round(float(s["pf"]), 2), "tot40": round(float(s["tot"]), 2)}

        e4_b26_r3 = [t for t in e4_tr if int(t["entry_sec"]) >= b2_sec and str(t["reason"]).startswith("R3:")]
        e4_b26_1d = [t for t in e4_tr if int(t["entry_sec"]) >= b2_sec and (str(t["reason"]).startswith("C1:") or str(t["reason"]).startswith("S1:"))]
        s4a_b26 = [t for t in tr_s4a_dec if int(t["entry_sec"]) >= b2_sec]

        for grp_name, tr_grp, k_base in (
            ("4H_R3", e4_b26_r3, 5),
            ("1D_C1S1", e4_b26_1d, 7),
            ("S4a_DecDual", s4a_b26, 6),
        ):
            tot_losers = [t for t in tr_grp if t["net_ret_40"] < 0.0]
            tot_winners = [t for t in tr_grp if t["net_ret_40"] >= 0.0]
            tot_loss_sum = -sum(t["net_ret_40"] for t in tot_losers)
            tot_win_sum = sum(t["net_ret_40"] for t in tot_winners)
            rows_d = []
            for dlt in (0, 1, 2, 3, 4):
                kk = k_base + dlt
                Sk = EXTENDED_CASCADE_LADDER[kk]
                sd = ladder["scales"][Sk]
                dv = afs_div_by_k[kk] if kk in afs_div_by_k else None
                bc_m = bc_med_by_k[kk]

                aligned_t, opposed_t = [], []
                pos_ext_t, pos_ok_t = [], []
                afs_opp_t, afs_ok_t = [], []
                div_opp_t, div_ok_t = [], []
                box_hi_t, box_lo_t = [], []
                cal_counts = {sn: {"n": 0, "losses": 0, "tot40": 0.0} for sn in STATE_NAMES}

                for t in tr_grp:
                    es = int(t["entry_sec"])
                    side_s = 1.0 if t["side"] == "long" else -1.0
                    sv = side_s * _lookup_causal(ts_1h_close, sd["slope_mid"], es)
                    pv = side_s * _lookup_causal(ts_1h_close, sd["pos"], es)
                    av = side_s * _lookup_causal(ts_1h_close, sd["afs_slope"], es)
                    bv = _lookup_causal(ts_1h_close, sd["box_chop"], es)
                    bm = _lookup_causal(ts_1h_close, bc_m, es)
                    (opposed_t if sv < 0.0 else aligned_t).append(t)
                    (pos_ext_t if pv >= 0.85 else pos_ok_t).append(t)
                    (afs_opp_t if av < 0.0 else afs_ok_t).append(t)
                    if dv is not None:
                        dvv = side_s * _lookup_causal(ts_1h_close, dv["div_reg_turn_signed"], es)
                        (div_opp_t if dvv < 0.0 else div_ok_t).append(t)
                    (box_hi_t if bv > bm else box_lo_t).append(t)
                    if kk in sit_cal:
                        ii = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
                        if ii >= 0:
                            st_i = int(sit_cal[kk]["dominant_state"][ii])
                            if 0 <= st_i < 5:
                                sn = STATE_NAMES[st_i]
                                cal_counts[sn]["n"] += 1
                                if t["net_ret_40"] < 0.0:
                                    cal_counts[sn]["losses"] += 1
                                cal_counts[sn]["tot40"] += t["net_ret_40"] * 100.0

                def _rule_cf(bad_list: list[dict[str, Any]], good_list: list[dict[str, Any]]) -> dict[str, Any]:
                    bl_l = [x for x in bad_list if x["net_ret_40"] < 0.0]
                    bl_w = [x for x in bad_list if x["net_ret_40"] >= 0.0]
                    sa = _agg_lst(good_list)
                    sb = _agg_lst(bad_list)
                    return {
                        "opposed": sb,
                        "aligned": sa,
                        "pf_gap": round(sa["pf"] - sb["pf"], 3),
                        "losers_avoided_pct": round(100.0 * len(bl_l) / max(len(tot_losers), 1), 1),
                        "loss_amt_saved_pct": round(100.0 * (-sum(x["net_ret_40"] for x in bl_l)) / max(tot_loss_sum, 1e-12), 1),
                        "winners_sacrificed_pct": round(100.0 * len(bl_w) / max(len(tot_winners), 1), 1),
                        "win_amt_missed_pct": round(100.0 * sum(x["net_ret_40"] for x in bl_w) / max(tot_win_sum, 1e-12), 1),
                    }

                rows_d.append({
                    "delta": dlt, "k": kk, "scale_k": Sk,
                    "trend_align": _rule_cf(opposed_t, aligned_t),
                    "pos_overext": _rule_cf(pos_ext_t, pos_ok_t),
                    "afs_slope_opp": _rule_cf(afs_opp_t, afs_ok_t),
                    "afs_reg_div_turn": _rule_cf(div_opp_t, div_ok_t) if dv is not None else None,
                    "high_box_chop": _rule_cf(box_hi_t, box_lo_t),
                    "calib_states": {sn: {**v, "tot40": round(v["tot40"], 2)} for sn, v in cal_counts.items()},
                })
            h3_audit[grp_name] = {"n_total": len(tr_grp), "n_losers": len(tot_losers), "n_winners": len(tot_winners), "base_k": k_base, "by_delta": rows_d}

        # --- H4: Comprehensive Unused Feature Forensic Scan ---
        print("  [H4] Running comprehensive unused feature forensic scan (Discovery B2..B4 -> Confirm B5..B6)...")
        e4_b26 = [t for t in e4_tr if int(t["entry_sec"]) >= b2_sec]
        n_tr = len(e4_b26)
        gross_y = np.array([float(t["gross_ret"]) for t in e4_b26], dtype=float)
        win_y = (gross_y > 0.0).astype(float)
        w_e4 = np.array([float(t["weight"]) for t in e4_b26], dtype=float)
        ent_secs = np.array([int(t["entry_sec"]) for t in e4_b26], dtype=np.int64)
        d_vals = np.array([1.0 if t["side"] == "long" else -1.0 for t in e4_b26], dtype=float)
        is_r3_tr = np.array([str(t["reason"]).startswith("R3:") for t in e4_b26], dtype=bool)

        # Block assignment for each trade
        blk_of_tr = []
        for es in ent_secs:
            ts_e = pd.Timestamp(int(es), unit="s", tz="UTC")
            b_hit = "B6"
            for bname, bs, be in WF_DEV_BLOCKS:
                if bname.startswith("B1"):
                    continue
                if pd.Timestamp(bs, tz="UTC") <= ts_e <= pd.Timestamp(be, tz="UTC") + pd.Timedelta(hours=23):
                    b_hit = bname[:2]
                    break
            blk_of_tr.append(b_hit)
        blk_arr = np.array(blk_of_tr)
        m_disc = np.isin(blk_arr, ["B2", "B3", "B4"])
        m_conf = np.isin(blk_arr, ["B5", "B6"])
        gross_res = np.full(n_tr, np.nan, dtype=float)
        gross_res[m_disc] = _residualize_against_weight(gross_y[m_disc], w_e4[m_disc])
        gross_res[m_conf] = _residualize_against_weight(gross_y[m_conf], w_e4[m_conf])
        gross_res_all = _residualize_against_weight(gross_y, w_e4)

        # Define features already explicitly used by CS22_E4 so we can separate Used vs Unused
        used_names = {
            "band_cliff_density", "band_opp_wall_sym", "band_macro_box_chop",
            "band_ix_urgency", "self_abs_pos", "self_abs_slope",
            "m1_eff_60", "triad_curv_diff_signed",
        }

        # Build feature catalog: list of (feat_name, family, arr_r3, arr_1d, is_odd, is_used, direct_vec_or_None)
        cand_specs: list[tuple[str, str, np.ndarray | None, np.ndarray | None, bool, bool, np.ndarray | None]] = []

        # A) All 97 EVEN features from F1..F6 at sleeve-matched focal scale (k=5 R3, k=7 1D)
        st5, st7 = stencils_f6[5], stencils_f6[7]
        fam_of_even = {}
        for fn, cols in st5["families"].items():
            for c in cols:
                fam_of_even[c] = fn
        for j, nm in enumerate(st5["even_names"]):
            cand_specs.append((nm, fam_of_even.get(nm, "F1..F6"), st5["even_mat"][:, j], st7["even_mat"][:, j], False, nm in used_names, None))

        # B) All 20 ODD features (multiplied by d -> strictly EVEN)
        for j, nm in enumerate(st5["odd_names"]):
            cand_specs.append((f"d*{nm}", "ODD_Signed", st5["odd_mat"][:, j], st7["odd_mat"][:, j], True, nm in used_names, None))

        # C) AFS & Causal Divergence features at sleeve-matched k (5 R3, 7 1D)
        for kk_nm, is_odd_f in (
            ("afs", True), ("afs_slope", True), ("afs_curv", True),
        ):
            cand_specs.append((f"d*{kk_nm}", "AFS_Geom", ladder["scales"][EXTENDED_CASCADE_LADDER[5]][kk_nm], ladder["scales"][EXTENDED_CASCADE_LADDER[7]][kk_nm], is_odd_f, False, None))
        for dv_nm, is_odd_f in (
            ("div_reg_realtime_signed", True), ("div_reg_turn_signed", True),
            ("div_hidden_signed", True), ("afs_turn_sync_signed", True),
            ("div_reg_intensity", False), ("div_reg_turn_intensity", False),
            ("div_hidden_intensity", False), ("afs_lead_bars_norm", False),
            ("price_afs_slope_agree", False), ("price_afs_curv_agree", False),
            ("is_new_price_ext", False), ("is_afs_confirm_ext", False),
        ):
            pref = "d*" if is_odd_f else ""
            cand_specs.append((f"{pref}{dv_nm}", "F7_AFS_Div", afs_div_by_k[5][dv_nm], afs_div_by_k[7][dv_nm], is_odd_f, False, None))

        # D) 6-channel 5-layer pyramid channels
        for ch_nm, ch_d in pyr_9.items():
            is_odd_ch = ch_nm in ("slope_mid", "pos", "afs")
            for key_p in ("root", "macro", "meso", "fast", "shear", "lap_01", "lap_12", "lap_23", "lap_34"):
                if key_p in ch_d:
                    pref = "d*" if is_odd_ch else ""
                    cand_specs.append((f"{pref}pyr_{ch_nm}_{key_p}", "Pyr_6ch", ch_d[key_p], ch_d[key_p], is_odd_ch, False, None))

        # E) Longer-scale k+2 equivalents (k=7 for R3, k=9 for 1D)
        for nm_l, is_odd_l in (
            ("slope_mid", True), ("pos", True), ("curv_mid", True),
            ("afs", True), ("afs_slope", True),
            ("box_chop", False), ("ker", False), ("sq_pct", False), ("width_norm", False),
        ):
            pref = "d*" if is_odd_l else ""
            cand_specs.append((f"{pref}kp2_{nm_l}", "Longer_kp2", ladder["scales"][EXTENDED_CASCADE_LADDER[7]][nm_l], ladder["scales"][EXTENDED_CASCADE_LADDER[9]][nm_l], is_odd_l, False, None))
        cand_specs.append(("kp2_z_rv_v2", "Longer_kp2", z_rv_v2[7], z_rv_v2[9], False, False, None))
        cand_specs.append(("kp2_z_eff", "Longer_kp2", z_eff[7], z_eff[9], False, False, None))
        cand_specs.append(("kp2_afs_lead_norm", "Longer_kp2", afs_div_by_k[7]["afs_lead_bars_norm"], afs_div_by_k[9]["afs_lead_bars_norm"], False, False, None))
        cand_specs.append(("d*kp2_div_reg_turn", "Longer_kp2", afs_div_by_k[7]["div_reg_turn_signed"], afs_div_by_k[9]["div_reg_turn_signed"], True, False, None))

        # F) Calibrated S1..S5 affinities (k and k+2)
        for sn in STATE_NAMES:
            cand_specs.append((f"cal_{sn}", "Calib_S1S5", sit_cal[5][sn], sit_cal[7][sn], False, False, None))
            cand_specs.append((f"kp2_cal_{sn}", "Calib_S1S5", sit_cal[7][sn], sit_cal[9][sn], False, False, None))

        # G) 1m microstructure features (existing unused + new dual-EVEN)
        m1_feats = [extract_extra_1m_features(int(es), int(dv), ts_1m_close, lh_1m, ll_1m, m1_arrs, ts_1h_close, atr20_1h) for es, dv in zip(ent_secs, d_vals)]
        for m1_nm in ("m1_chase_30", "m1_fade_30", "m1_burst_vol", "m1_wick_rej", "m1_eff_60", "m1_range_accel", "m1_clv_dir", "m1_spike_cnt_60", "m1_eff_15", "m1_eff_240"):
            vec_m1 = np.array([float(fd[m1_nm]) for fd in m1_feats], dtype=float)
            cand_specs.append((m1_nm, "1m_Micro", None, None, False, m1_nm in used_names, vec_m1))

        # Evaluate every feature across Discovery / Confirmation / All / R3 / 1D
        scan_rows = []
        raw_lookup_map: dict[str, dict[str, Any]] = {}
        for nm, fam, arr_r3, arr_1d, is_odd, is_used, direct_vec in cand_specs:
            if direct_vec is not None:
                fv = direct_vec
            else:
                fv = np.full(n_tr, np.nan, dtype=float)
                for ii in range(n_tr):
                    src = arr_r3 if is_r3_tr[ii] else arr_1d
                    rv = _lookup_causal(ts_1h_close, src, int(ent_secs[ii]))
                    fv[ii] = (d_vals[ii] * rv) if is_odd else rv
            if int(np.sum(np.isfinite(fv))) < 60 or float(np.nanstd(fv)) <= 1e-12:
                continue

            d_ic, d_p = _safe_spearman(fv[m_disc], gross_y[m_disc])
            dr_ic, dr_p = _safe_spearman(fv[m_disc], gross_res[m_disc])
            c_ic, c_p = _safe_spearman(fv[m_conf], gross_y[m_conf])
            cr_ic, cr_p = _safe_spearman(fv[m_conf], gross_res[m_conf])
            a_ic, a_p = _safe_spearman(fv, gross_y)
            ar_ic, ar_p = _safe_spearman(fv, gross_res_all)
            auc_v = _safe_auc(fv, win_y)
            r3_ic, _ = _safe_spearman(fv[is_r3_tr], gross_y[is_r3_tr])
            d1_ic, _ = _safe_spearman(fv[~is_r3_tr], gross_y[~is_r3_tr])

            # Block sign stability relative to Discovery residual IC sign
            sgn_ref = 1.0 if (np.isfinite(dr_ic) and dr_ic >= 0.0) else -1.0
            b_pos = 0
            for bb in ("B2", "B3", "B4", "B5", "B6"):
                mb = blk_arr == bb
                bic, _ = _safe_spearman(fv[mb], gross_res_all[mb])
                if np.isfinite(bic) and sgn_ref * bic > 0.0:
                    b_pos += 1
            same_sign_conf = bool(np.isfinite(dr_ic) and np.isfinite(cr_ic) and (dr_ic * cr_ic > 0.0))

            scan_rows.append({
                "name": nm,
                "family": fam,
                "is_used": bool(is_used),
                "is_odd_signed": bool(is_odd),
                "disc_ic": d_ic, "disc_res_ic": dr_ic, "disc_res_p": dr_p,
                "conf_ic": c_ic, "conf_res_ic": cr_ic, "conf_res_p": cr_p,
                "all_ic": a_ic, "all_res_ic": ar_ic, "all_res_p": ar_p,
                "all_auc": auc_v,
                "r3_ic": r3_ic, "d1_ic": d1_ic,
                "b_pos": int(b_pos),
                "same_sign_conf": same_sign_conf,
                "disc_score": abs(dr_ic) if np.isfinite(dr_ic) else 0.0,
            })
            if not is_used and arr_r3 is not None and arr_1d is not None:
                med_d = float(np.nanmedian(fv[m_disc]))
                raw_lookup_map[nm] = {
                    "name": nm,
                    "arr_r3": arr_r3,
                    "arr_1d": arr_1d,
                    "is_odd": is_odd,
                    "sign": 1.0 if (np.isfinite(dr_ic) and dr_ic >= 0.0) else -1.0,
                    "median": med_d,
                }

        # Apply BH-FDR across ALL scanned features
        q_disc = _bh_fdr(np.array([r["disc_res_p"] for r in scan_rows], dtype=float))
        q_all = _bh_fdr(np.array([r["all_res_p"] for r in scan_rows], dtype=float))
        for r, qd, qa in zip(scan_rows, q_disc, q_all):
            r["disc_res_q"] = float(qd)
            r["all_res_q"] = float(qa)

        unused_rows = [r for r in scan_rows if not r["is_used"]]
        unused_rows_sorted_disc = sorted(unused_rows, key=lambda x: x["disc_score"], reverse=True)
        top10_disc = unused_rows_sorted_disc[:10]
        top10_rep_cnt = int(sum(1 for r in top10_disc if r["same_sign_conf"]))
        top10_all_sorted = sorted(unused_rows, key=lambda x: (abs(x["all_res_ic"]) if np.isfinite(x["all_res_ic"]) else 0.0), reverse=True)[:10]

        # Select Top-1 orthogonal unused series feature strictly from Discovery (B2..B4)
        for r in unused_rows_sorted_disc:
            if r["name"] in raw_lookup_map:
                resolved_top1_spec = raw_lookup_map[r["name"]]
                break

        # Clean rounding for JSON serialization
        def _clean_row(r: dict[str, Any]) -> dict[str, Any]:
            out_r = {}
            for k_r, v_r in r.items():
                if isinstance(v_r, float):
                    out_r[k_r] = None if not np.isfinite(v_r) else round(v_r, 4)
                else:
                    out_r[k_r] = v_r
            return out_r

        # Family summary (mean |all_res_ic| and confirmation replication rate)
        fam_sum: dict[str, Any] = {}
        for fam in sorted({r["family"] for r in unused_rows}):
            fr = [r for r in unused_rows if r["family"] == fam]
            fdr_05 = int(sum(1 for r in fr if np.isfinite(r["all_res_q"]) and r["all_res_q"] < 0.05))
            rep_rt = float(np.mean([1.0 if r["same_sign_conf"] else 0.0 for r in fr]))
            max_r = max(fr, key=lambda x: abs(x["all_res_ic"]) if np.isfinite(x["all_res_ic"]) else 0.0)
            fam_sum[fam] = {
                "n_features": len(fr),
                "fdr_q05_count": fdr_05,
                "same_sign_conf_rate": round(rep_rt, 3),
                "best_feature": max_r["name"],
                "best_all_res_ic": None if not np.isfinite(max_r["all_res_ic"]) else round(max_r["all_res_ic"], 4),
            }

        h4_scan = {
            "n_total_scanned": len(scan_rows),
            "n_unused_scanned": len(unused_rows),
            "n_disc_trades": int(np.sum(m_disc)),
            "n_conf_trades": int(np.sum(m_conf)),
            "n_all_fdr_q05": int(sum(1 for r in unused_rows if np.isfinite(r["all_res_q"]) and r["all_res_q"] < 0.05)),
            "n_disc_fdr_q05": int(sum(1 for r in unused_rows if np.isfinite(r["disc_res_q"]) and r["disc_res_q"] < 0.05)),
            "top10_disc_same_sign_conf": top10_rep_cnt,
            "top1_selected_from_disc": None if resolved_top1_spec is None else {
                "name": resolved_top1_spec["name"],
                "is_odd": resolved_top1_spec["is_odd"],
                "sign": resolved_top1_spec["sign"],
                "median": round(resolved_top1_spec["median"], 4),
            },
            "family_summary": fam_sum,
            "top10_discovery": [_clean_row(r) for r in top10_disc],
            "top10_all_period": [_clean_row(r) for r in top10_all_sorted],
            "all_points_compact": [
                {
                    "name": r["name"], "family": r["family"], "is_used": r["is_used"],
                    "disc_res_ic": None if not np.isfinite(r["disc_res_ic"]) else round(r["disc_res_ic"], 4),
                    "conf_res_ic": None if not np.isfinite(r["conf_res_ic"]) else round(r["conf_res_ic"], 4),
                    "all_res_q": None if not np.isfinite(r["all_res_q"]) else round(r["all_res_q"], 4),
                }
                for r in scan_rows
            ],
        }

        if resolved_top1_spec is not None:
            trades["CS25_H4_UnusedTop1_Damp"] = _combine(d_chop=0.35, top1_spec=resolved_top1_spec)

    return {
        "df_1d": df_1d,
        "base_ctx": base_ctx,
        "sit_cal": sit_cal,
        "trades": trades,
        "h1_s4a_grid": h1_s4a_grid,
        "h1_s4b_grid": h1_s4b_grid,
        "h2c_calib": h2c_calib,
        "h3_audit": h3_audit,
        "h4_scan": h4_scan,
        "resolved_top1_spec": resolved_top1_spec,
    }


# ==============================================================================
# 3. MANDATORY INVARIANTS
# ==============================================================================

def _max_abs_diff_strict(a: np.ndarray, b: np.ndarray, sl: slice) -> float:
    x, y = a[sl], b[sl]
    fx, fy = np.isfinite(x), np.isfinite(y)
    if np.any(fx ^ fy):
        return float("inf")
    both = fx & fy
    return float(np.max(np.abs(x[both] - y[both]))) if np.any(both) else 0.0


def run_invariants_audit(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    core_ref: dict[str, Any],
    top1_spec: dict[str, Any] | None,
) -> dict[str, Any]:
    t0 = time.time()
    shock_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    shock_sec = int(shock_ts.timestamp())
    i_cut = int(np.searchsorted(pd.DatetimeIndex(df_1h.index), shock_ts, side="left"))
    sl_pre = slice(0, i_cut)

    # Rebuild top1_spec cleanly on shocked/dual frames by name lookup via small helper?
    # Note: for strict invariance audit on the fixed strategy list, we pass top1_spec=None if unavailable
    # OR recompute only the shocked/dual core & audit calibrated S1..S5 + all structural CS-25 strategies.
    df_1h_s = df_1h.copy()
    df_1h_s.loc[pd.DatetimeIndex(df_1h_s.index) >= shock_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_s = df_1m.copy()
    df_1m_s.loc[pd.DatetimeIndex(df_1m_s.index) >= shock_ts, ["open", "high", "low", "close"]] *= 1.45
    core_sh = run_cs25_core(df_1h_s, df_1m_s, include_full_analysis=False, h4_top1_spec=None)

    cal_caus = 0.0
    for k in EXTENDED_FOCAL_INDICES:
        for sn in STATE_NAMES:
            cal_caus = max(cal_caus, _max_abs_diff_strict(core_ref["sit_cal"][k][sn], core_sh["sit_cal"][k][sn], sl_pre))

    strat_caus = 0.0
    audit_strats = [sn for sn in core_ref["trades"] if sn != "CS25_H4_UnusedTop1_Damp"]
    for sn in audit_strats:
        ta = [t for t in core_ref["trades"][sn] if int(t["exit_sec"]) < shock_sec]
        tb = [t for t in core_sh["trades"][sn] if int(t["exit_sec"]) < shock_sec]
        assert len(ta) == len(tb), f"Causality trade count mismatch {sn}: {len(ta)} vs {len(tb)}"
        for a, b in zip(ta, tb):
            strat_caus = max(strat_caus, abs(a["weight"] - b["weight"]), abs(a["net_ret_40"] - b["net_ret_40"]))
    assert max(cal_caus, strat_caus) == 0.0, f"Causality failed: cal={cal_caus}, strat={strat_caus}"

    p0 = float(df_1h["close"].iloc[0])
    df_1h_d = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_d = invert_ohlc_log_dual(df_1m, p0=p0)
    core_du = run_cs25_core(df_1h_d, df_1m_d, include_full_analysis=False, h4_top1_spec=None)

    cal_even_err = 0.0
    for k in EXTENDED_FOCAL_INDICES:
        for sn in STATE_NAMES:
            cal_even_err = max(cal_even_err, _max_abs_diff_strict(core_ref["sit_cal"][k][sn], core_du["sit_cal"][k][sn], slice(None)))
    assert cal_even_err < 1e-10, f"Calibrated S1..S5 dual symmetry failed: {cal_even_err}"

    strat_sym: dict[str, Any] = {}
    for sn in (
        "CS22_E4_Combo_M1ChopDamper",
        "CS25_S4a_DecDual",
        "CS25_S4b_DecLowVolMR",
        "CS25_S4c_DecHiVolMom",
        "CS25_B1_E4_Plus_DecDual",
        "CS25_B2_E4_Plus_DecLowVolMR",
        "CS25_H2a1_R3_AFSSoftDamp",
        "CS25_H2a2_R3_AFSHardVeto",
        "CS25_H2a3_R3_AFSDynTrail",
        "CS25_H2b1_PyrVetoShearRescue",
        "CS25_H2b2_PyrAsymShear",
        "CS25_H3a_R3_LongerKp2Damp",
        "CS25_H3b_1D_LongerKp2Damp",
        "CS25_H3c_Both_LongerKp2Damp",
    ):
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
        f"  [PASS] CS-25 Causality == 0.0 (CalS1S5={cal_caus:.1e}, Strat={strat_caus:.1e}) | "
        f"Dual < 1e-10 (CalS1S5={cal_even_err:.2e}, Strat {len(strat_sym)}/{len(strat_sym)}) in {time.time() - t0:.1f}s"
    )
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "cal_s1s5_causality_max_diff": cal_caus,
        "strategy_causality_max_diff": strat_caus,
        "cal_s1s5_dual_even_max_err": cal_even_err,
        "strategy_dual_symmetry": strat_sym,
        "all_invariants_passed": True,
    }


# ==============================================================================
# 4. PLOTTING (4 FIGURES)
# ==============================================================================

def _plot_cs25_figures(core: dict[str, Any], raw_metrics: dict[str, Any]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Fig 1: H1 S4a & S4b Decoupled 4x4 Plateau Heatmaps + 85/15 Blend Comparison
    fig1, (ax1a, ax1b, ax1c) = plt.subplots(1, 3, figsize=(17.2, 5.0), gridspec_kw={"width_ratios": [1.0, 1.0, 1.05]})
    for ax, grid, r_key, title in (
        (ax1a, core["h1_s4a_grid"], "tau_slp", "A. S4a_DecDual 4x4 (PF / N / r_E4)"),
        (ax1b, core["h1_s4b_grid"], "tau_pos", "B. S4b_DecLowVolMR 4x4 (PF / N / r_E4)"),
    ):
        rs = sorted({r[r_key] for r in grid})
        zs = sorted({r["tau_z"] for r in grid})
        mat = np.zeros((len(rs), len(zs)))
        txt = [["" for _ in zs] for _ in rs]
        for r in grid:
            i, j = rs.index(r[r_key]), zs.index(r["tau_z"])
            mat[i, j] = r["blend_b26_cal"]
            txt[i][j] = f"N={r['n']}\nPF {r['pf']:.2f}\nB26 {r['blend_b26_cal']:.2f}\nr={r['r_e4']:+.2f}"
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(np.arange(len(zs))); ax.set_xticklabels([f"z={z:.2f}" for z in zs])
        ax.set_yticks(np.arange(len(rs))); ax.set_yticklabels([f"{r_key}={rv:.2f}" for rv in rs])
        ax.set_title(title, fontweight="bold")
        for i in range(len(rs)):
            for j in range(len(zs)):
                ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=6.6, color="#111111")
        fig1.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    bkeys = ["CS22_E4_Combo_M1ChopDamper", "CS25_B1_E4_Plus_DecDual", "CS25_B2_E4_Plus_DecLowVolMR", "CS25_B3_E4_Plus_DecHiVolMom"]
    blbls = ["E4基準", "E4+DecDual", "E4+DecMR", "E4+DecMom"]
    xb = np.arange(len(bkeys))
    ax1c.bar(xb - 0.18, [raw_metrics[k]["mtm_calmar"] for k in bkeys], width=0.34, color="#1f77b4", label="Full Calmar")
    ax1c.bar(xb + 0.18, [raw_metrics[k]["b26_oos"]["calmar"] for k in bkeys], width=0.34, color="#d62728", label="B26 OOS Calmar")
    ax1c.set_xticks(xb); ax1c.set_xticklabels(blbls, rotation=12)
    ax1c.set_ylabel("Calmar Ratio")
    ax1c.set_title("C. 85/15 ブレンド比較", fontweight="bold")
    ax1c.legend(loc="best"); ax1c.grid(axis="y", alpha=0.25)
    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs25_h1_s4_decoupled_plateau.png", bbox_inches="tight")
    plt.close(fig1)

    # Fig 2: H2a/H2b Frontier + S1..S5 Raw vs Calibrated State Shares + Calibrated State PF
    fig2, (ax2a, ax2b, ax2c) = plt.subplots(1, 3, figsize=(17.2, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15, 0.95]})
    for sk in ("CS22_E4_Combo_M1ChopDamper", "CS24_M4_E4_PyrHardVeto", "CS25_H2a1_R3_AFSSoftDamp", "CS25_H2a2_R3_AFSHardVeto", "CS25_H2a3_R3_AFSDynTrail", "CS25_H2b1_PyrVetoShearRescue", "CS25_H2b2_PyrAsymShear", "CS25_H3a_R3_LongerKp2Damp", "CS25_H3b_1D_LongerKp2Damp"):
        if sk not in raw_metrics:
            continue
        rm = raw_metrics[sk]
        col = "#7f7f7f" if sk.startswith("CS22") else ("#d62728" if "H2a" in sk else ("#1f77b4" if "H2b" in sk else ("#2ca02c" if "H3" in sk else "#9467bd")))
        ax2a.scatter(rm["mtm_calmar"], rm["b26_oos"]["calmar"], color=col, s=68)
        ax2a.annotate(sk.replace("CS25_", "").replace("CS24_", "").replace("CS22_", "")[:16], (rm["mtm_calmar"], rm["b26_oos"]["calmar"]), fontsize=6.4, xytext=(4, 3), textcoords="offset points")
    e4 = raw_metrics["CS22_E4_Combo_M1ChopDamper"]
    ax2a.axvline(e4["mtm_calmar"], color="red", ls="--", lw=0.8)
    ax2a.axhline(e4["b26_oos"]["calmar"], color="red", ls="--", lw=0.8)
    ax2a.set_xlabel("Full Calmar"); ax2a.set_ylabel("B26 OOS Calmar")
    ax2a.set_title("A. H2a/H2b/H3 フロンティア", fontweight="bold"); ax2a.grid(alpha=0.25)

    sr = core["h2c_calib"]["state_shares_by_k"]
    x_sc = np.arange(len(sr))
    st_cols = ["#2563eb", "#f59e0b", "#ef4444", "#7c3aed", "#10b981"]
    bot = np.zeros(len(sr))
    for si, sn in enumerate(STATE_NAMES):
        vals = np.array([r["cal_shares_pct"][sn] for r in sr])
        ax2b.bar(x_sc, vals, bottom=bot, color=st_cols[si], label=sn.split("_")[0])
        bot += vals
    ax2b.set_xticks(x_sc); ax2b.set_xticklabels([f"{r['scale_k']}h" for r in sr])
    ax2b.set_ylabel("占有率 (%)")
    ax2b.set_title("B. 因果較正後 S1..S5 スケール別占有率", fontweight="bold")
    ax2b.legend(loc="upper center", ncol=5, fontsize=6.8, bbox_to_anchor=(0.5, -0.10))

    eb = core["h2c_calib"]["e4_b26_by_cal_state"]
    xs = np.arange(len(STATE_NAMES))
    ax2c.bar(xs, [eb[sn]["pf"] for sn in STATE_NAMES], color=st_cols)
    ax2c.axhline(1.0, color="black", ls="--", lw=0.8)
    for i, sn in enumerate(STATE_NAMES):
        ax2c.text(i, eb[sn]["pf"] + 0.08, f"n={eb[sn]['n']}\nPF {eb[sn]['pf']:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax2c.set_xticks(xs); ax2c.set_xticklabels([sn.split("_")[0] for sn in STATE_NAMES])
    ax2c.set_ylabel("B26 Profit Factor")
    ax2c.set_title("C. 較正状態別 CS22_E4 B26 PF", fontweight="bold"); ax2c.grid(axis="y", alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs25_h2_r3_afs_shear_and_spectrum.png", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: H3 Longer-Scale (k+0..k+4) Loss Counterfactual
    fig3, axes3 = plt.subplots(2, 2, figsize=(14.4, 8.6))
    for r_i, gname in enumerate(("4H_R3", "1D_C1S1")):
        rows = core["h3_audit"][gname]["by_delta"]
        xd = np.arange(len(rows))
        dlbls = [f"k+{r['delta']}\n({r['scale_k']}h)" for r in rows]
        ax_l, ax_r = axes3[r_i, 0], axes3[r_i, 1]
        ax_l.bar(xd - 0.18, [r["trend_align"]["aligned"]["pf"] for r in rows], width=0.35, color="#1f77b4", label="順潮 Aligned PF")
        ax_l.bar(xd + 0.18, [r["trend_align"]["opposed"]["pf"] for r in rows], width=0.35, color="#d62728", label="逆潮 Opposed PF")
        ax_l.axhline(1.0, color="black", ls="--", lw=0.8)
        ax_l.set_xticks(xd); ax_l.set_xticklabels(dlbls)
        ax_l.set_ylabel("Profit Factor")
        ax_l.set_title(f"{gname}: 上位スケール順潮 vs 逆潮 PF (base k={core['h3_audit'][gname]['base_k']})", fontweight="bold")
        ax_l.legend(loc="best"); ax_l.grid(axis="y", alpha=0.25)

        ax_r.plot(xd, [r["trend_align"]["losers_avoided_pct"] for r in rows], "o-", color="#d62728", lw=1.8, label="逆潮で回避できる負け率 (%)")
        ax_r.plot(xd, [r["trend_align"]["winners_sacrificed_pct"] for r in rows], "s--", color="#ff7f0e", lw=1.8, label="逆潮で犠牲になる勝ち率 (%)")
        ax_r.plot(xd, [r["afs_slope_opp"]["losers_avoided_pct"] for r in rows], "^:", color="#7c3aed", lw=1.4, label="AFS逆傾きの負け回避率 (%)")
        ax_r.set_xticks(xd); ax_r.set_xticklabels(dlbls)
        ax_r.set_ylabel("比率 (%)")
        ax_r.set_title(f"{gname}: 負け回避率 vs 勝ち犠牲率（逆潮判定）", fontweight="bold")
        ax_r.legend(loc="best", fontsize=7.2); ax_r.grid(alpha=0.25)
    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs25_h3_longer_scale_loss_counterfactual.png", bbox_inches="tight")
    plt.close(fig3)

    # Fig 4: H4 Unused Feature Forensic Scan (Discovery vs Confirmation + Top-10 Residual IC)
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(15.4, 5.4), gridspec_kw={"width_ratios": [1.05, 1.15]})
    pts = [p for p in core["h4_scan"]["all_points_compact"] if p["disc_res_ic"] is not None and p["conf_res_ic"] is not None]
    un_pts = [p for p in pts if not p["is_used"]]
    us_pts = [p for p in pts if p["is_used"]]
    sig_pts = [p for p in un_pts if p["all_res_q"] is not None and p["all_res_q"] < 0.05]
    ax4a.scatter([p["disc_res_ic"] for p in un_pts], [p["conf_res_ic"] for p in un_pts], s=20, alpha=0.45, color="#3b82f6", label=f"未使用 (n={len(un_pts)})")
    if us_pts:
        ax4a.scatter([p["disc_res_ic"] for p in us_pts], [p["conf_res_ic"] for p in us_pts], s=48, marker="D", color="#6b7280", label=f"既存使用中 (n={len(us_pts)})")
    if sig_pts:
        ax4a.scatter([p["disc_res_ic"] for p in sig_pts], [p["conf_res_ic"] for p in sig_pts], s=58, marker="*", color="#dc2626", label=f"FDR q<0.05 (n={len(sig_pts)})")
    ax4a.axhline(0.0, color="black", lw=0.7, ls="--"); ax4a.axvline(0.0, color="black", lw=0.7, ls="--")
    ax4a.set_xlabel("Discovery (B2..B4) Residual IC")
    ax4a.set_ylabel("Confirmation (B5..B6) Residual IC")
    ax4a.set_title(f"A. 未使用全数スキャン (Top10同符号再現: {core['h4_scan']['top10_disc_same_sign_conf']}/10)", fontweight="bold")
    ax4a.legend(loc="best", fontsize=7.6); ax4a.grid(alpha=0.25)

    t10 = core["h4_scan"]["top10_discovery"][::-1]
    y10 = np.arange(len(t10))
    d_vals = [r["disc_res_ic"] or 0.0 for r in t10]
    c_vals = [r["conf_res_ic"] or 0.0 for r in t10]
    ax4b.barh(y10 + 0.18, d_vals, height=0.35, color="#2563eb", label="Discovery (B2..B4)")
    ax4b.barh(y10 - 0.18, c_vals, height=0.35, color="#dc2626", label="Confirmation (B5..B6)")
    ax4b.axvline(0.0, color="black", lw=0.8)
    ax4b.set_yticks(y10); ax4b.set_yticklabels([f"{r['name'][:26]} ({r['b_pos']}/5)" for r in t10], fontsize=7.2)
    ax4b.set_xlabel("Residual Spearman IC (vs gross_ret | w_e4)")
    ax4b.set_title("B. Discovery Top-10 未使用特徴量の Confirmation 再現性", fontweight="bold")
    ax4b.legend(loc="best"); ax4b.grid(axis="x", alpha=0.25)
    fig4.tight_layout()
    fig4.savefig(PLOTS_DIR / "obs_cs25_h4_unused_feature_forensic_scan.png", bbox_inches="tight")
    plt.close(fig4)


# ==============================================================================
# 5. MAIN
# ==============================================================================

def main() -> None:
    t_start = time.time()
    print("[CS-25] Loading strictly sealed BTCUSD Dev Universe...")
    df_1h, df_1m = load_sealed_wf_universe()
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    print("[CS-25] Running core suite (H1..H4)...")
    core = run_cs25_core(df_1h, df_1m, include_full_analysis=True)

    print("[CS-25] Running mandatory causality & dual log-symmetry invariants...")
    inv = run_invariants_audit(df_1h, df_1m, core, core["resolved_top1_spec"])

    print("[CS-25] Scoring all strategies on exact 1m MTM...")
    ts_1m_sec = core["base_ctx"]["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    d_idx = core["df_1d"].index
    e4_tr = core["trades"]["CS22_E4_Combo_M1ChopDamper"]
    _, _, _, _, d_e4_ref_ser = _build_1m_mtm_and_daily(e4_tr, ts_1m_sec, c_1m, d_idx)
    d_e4_ref = d_e4_ref_ser.to_numpy(dtype=float)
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
        eq, mdd, _peak_lev, term_mtm_adj, d_ret_ser = _build_1m_mtm_and_daily(tr_l, ts_1m_sec, c_1m, d_idx)
        d_ret = d_ret_ser.to_numpy(dtype=float)
        s40 = _summarize_subset(tr_l, use_60bps=False) if tr_l else {"n": 0, "wr": 0.0, "pf": 0.0, "tot": 0.0}
        s60 = _summarize_subset(tr_l, use_60bps=True) if tr_l else {"n": 0, "wr": 0.0, "pf": 0.0, "tot": 0.0}
        exact_sum_pct = float(sum(float(t["net_ret_40"]) * 100.0 for t in tr_l))
        max_align_err = max(max_align_err, abs(float(term_mtm_adj) - exact_sum_pct))
        cal = (float(s40["tot"]) / max(abs(float(mdd)), 1e-6)) if (tr_l and mdd < 0.0) else 0.0
        pv = _stationary_bootstrap_pvalue(d_ret) if tr_l else 1.0

        b_eq: dict[str, float] = {}
        b_pos = 0
        for bb in block_bounds:
            bid = bb["id"][:2]
            b_sum = float(d_ret_ser.loc[bb["start"] : bb["end"]].sum())
            b_eq[bid] = round(b_sum, 4)
            p_tr = [t for t in tr_l if (bb["s_sec"] + purge_sec) <= int(t["entry_sec"]) < bb["e_sec"] and int(t["exit_sec"]) <= bb["e_sec"]]
            if p_tr and float(sum(float(t["net_ret_40"]) for t in p_tr)) > 0.0:
                b_pos += 1

        b2_tr = [t for t in tr_l if int(t["entry_sec"]) >= b2_sec]
        mb = exp220._grid_stats(tr_l, ts_1m_sec, c_1m, d_idx, i_b2_1m)
        s_b26 = _summarize_subset(b2_tr, use_60bps=False) if b2_tr else {"n": 0, "wr": 0.0, "pf": 0.0, "tot": 0.0}
        if sn == "CS22_E4_Combo_M1ChopDamper":
            r_e4 = 1.0
        elif tr_l and float(np.std(d_ret)) > 1e-12 and float(np.std(d_e4_ref)) > 1e-12:
            r_e4 = float(np.corrcoef(d_e4_ref, d_ret)[0, 1])
            if not np.isfinite(r_e4):
                r_e4 = 0.0
        else:
            r_e4 = 0.0

        raw_metrics[sn] = {
            "full_40bps": s40,
            "full_60bps": s60,
            "mtm_mdd": round(float(mdd), 4),
            "mtm_calmar": round(float(cal), 4),
            "block_mtm_pct": b_eq,
            "purg_pos_blocks": b_pos,
            "p_value": round(float(pv), 4),
            "r_vs_e4": round(float(r_e4), 4),
            "b26_oos": {
                "n": s_b26["n"], "wr": round(float(s_b26["wr"]), 2), "pf": round(float(s_b26["pf"]), 2),
                "tot40": round(float(s_b26["tot"]), 2), "mdd": round(float(mb["mdd_b26"]), 2),
                "calmar": round(float(mb["calmar_b26"]), 4),
            },
        }
        b4_v = float(b_eq.get("B4", 0.0))
        print(
            f"  {sn:30s} N={s40['n']:3d} WR={s40['wr']:4.1f}% PF={s40['pf']:4.2f} "
            f"Tot40={s40['tot']:+7.2f}% DD={mdd:+6.2f}% Cal={cal:4.2f} "
            f"B4={b4_v:+6.2f}% B26={s_b26['tot']:+7.2f}% B26Cal={mb['calmar_b26']:4.2f} "
            f"Purg={b_pos}/6 r={r_e4:+.2f} p={pv:.4f}"
        )

    assert max_align_err < 1e-4, f"1m MTM alignment failed: {max_align_err}"
    inv["max_1m_mtm_align_err"] = float(max_align_err)

    print("[CS-25] Generating 4 plots...")
    _plot_cs25_figures(core, raw_metrics)

    # Save metrics.json with strict allow_nan=False
    h1_s4a_active = sum(1 for r in core["h1_s4a_grid"] if r["n"] >= 20)
    h1_s4b_active = sum(1 for r in core["h1_s4b_grid"] if r["n"] >= 20)
    h1_s4a_beats = sum(1 for r in core["h1_s4a_grid"] if r["blend_calmar"] > raw_metrics["CS22_E4_Combo_M1ChopDamper"]["mtm_calmar"] and r["blend_b26_cal"] > raw_metrics["CS22_E4_Combo_M1ChopDamper"]["b26_oos"]["calmar"])
    h1_s4b_beats = sum(1 for r in core["h1_s4b_grid"] if r["blend_calmar"] > raw_metrics["CS22_E4_Combo_M1ChopDamper"]["mtm_calmar"] and r["blend_b26_cal"] > raw_metrics["CS22_E4_Combo_M1ChopDamper"]["b26_oos"]["calmar"])

    payload = _clean_json({
        "issue": 230,
        "experiment_id": "CS-25",
        "holdout_sealed_after": str(HOLDOUT_START),
        "dataset": {
            "n_1h": len(df_1h), "n_1m": len(df_1m),
            "start_1h": str(df_1h.index.min()), "end_1h": str(df_1h.index.max()),
        },
        "invariants": inv,
        "strategies": raw_metrics,
        "h1_decoupled_s4": {
            "s4a_grid": core["h1_s4a_grid"],
            "s4b_grid": core["h1_s4b_grid"],
            "s4a_active_cells_n20": h1_s4a_active,
            "s4b_active_cells_n20": h1_s4b_active,
            "s4a_beats_both_cells": h1_s4a_beats,
            "s4b_beats_both_cells": h1_s4b_beats,
        },
        "h2c_s1s5_calibration": core["h2c_calib"],
        "h3_longer_scale_loss_audit": core["h3_audit"],
        "h4_unused_feature_scan": core["h4_scan"],
        "elapsed_sec": round(time.time() - t_start, 1),
    })

    out_json = EXP_DIR / "metrics.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[CS-25] DONE in {time.time() - t_start:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
