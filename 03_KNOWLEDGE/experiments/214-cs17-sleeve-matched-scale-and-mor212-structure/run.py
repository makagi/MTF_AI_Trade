#!/usr/bin/env python3
"""CS-17 (#214): Sleeve-Matched Universal Scales (K-149) & MOR-212-H1/H3 Structural Operators.

Tests three pre-registered tracks on the strictly sealed BTCUSD Dev Universe (< 2026-04-01):
  - Track 1 (K-149 Resolution): Sleeve-matched universal pooled bands (`k in {3,4}`/`{4,5}` for 4H R3;
    `k in {7,8}` for 1D C1/S1; chop-conditioned `S4_Turb` only when `u78_z_i5_trnd < 0`).
  - Track 2 (MOR-212-H1): Exact dual-symmetric proximity to opposing-slope higher-order macro scales
    `S in {377, 610, 987, 1597}` (`ho_cap_risk`) — soft de-leveraging vs hard veto.
  - Track 3 (MOR-212-H3): Meso squeeze (`S in {34..233}`) coiled atop aligned macro support
    `S in {610, 987, 1597}` (`coil_score`) — standalone 1H forward edge & bounded soft portfolio boost.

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
from src.scale_relative import (
    DEFAULT_FOCAL_INDICES,
    DEFAULT_SCALE_LADDER,
    FIVE_STATE_NAMES,
    FRICTION_MIN_MARGIN,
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


exp171 = _load_mod("exp171_cs17", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp173 = _load_mod("exp173_cs17", "03_KNOWLEDGE/experiments/173-cs03-pyramid-convolution-and-core-evolution/run.py")
exp181 = _load_mod("exp181_cs17", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs17", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs17", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs17", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs17", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp200 = _load_mod("exp200_cs17", "03_KNOWLEDGE/experiments/200-cs14-parent-tide-structural-exit/run.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)
TEST_BAND_KS: tuple[int, ...] = (3, 4, 5, 7, 8)
BAND_DEF: dict[str, tuple[int, ...]] = {
    "k34": (3, 4),   # 21h, 34h
    "k45": (4, 5),   # 34h, 55h
    "k78": (7, 8),   # 144h, 233h
}
UNIV_TARGETS: tuple[str, ...] = (
    "Y_I2_log_rv",
    "Y_I3_lvl_hold",
    "Y_I4_rev_near",
    "Y_I4_exhaust",
    "Y_I5_macro_trend",
)
HO_CEIL_SCALES: tuple[int, ...] = (377, 610, 987, 1597)
COIL_MAC_SCALES: tuple[int, ...] = (610, 987, 1597)
COIL_MESO_SCALES: tuple[int, ...] = (34, 55, 89, 144, 233)

load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
_sim_tsmom_with_overlay = exp173._sim_tsmom_with_overlay
_build_blend_trades = exp173._build_blend_trades


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    return obj


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 30:
        return float("nan")
    xs, ys = x[m], y[m]
    if np.std(xs) <= 1e-12 or np.std(ys) <= 1e-12:
        return float("nan")
    val = float(np.corrcoef(xs, ys)[0, 1])
    return val if math.isfinite(val) else float("nan")


def _mean_cols_nan(arrs: list[np.ndarray]) -> np.ndarray:
    mat = np.column_stack(arrs)
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    return np.where(cnt > 0, np.sum(np.where(fin, mat, 0.0), axis=1) / np.maximum(cnt, 1), np.nan)


# ==============================================================================
# SECTION 1: SLEEVE-MATCHED UNIVERSAL SPECTRUM & MOR-212 OPERATORS
# ==============================================================================

def build_sleeve_matched_universal_1h(
    df_1h: pd.DataFrame,
    min_bar_1h: int = 2880,
    step_1h: int = 2160,
    welford_min_samples: int = 720,
    clip_abs: float = 3.0,
) -> dict[str, Any]:
    """Compute strictly causal quarterly-pooled CONC-SCL-001 bands for k34, k45, k78."""
    n_1h = len(df_1h)
    ladder = compute_scale_ladder_state(df_1h, ladder=DEFAULT_SCALE_LADDER, sigma_mode="covariant")
    stencils = {k: build_scale_relative_stencil(ladder, k) for k in DEFAULT_FOCAL_INDICES}
    targets = {k: build_scale_covariant_targets(df_1h, ladder, k) for k in DEFAULT_FOCAL_INDICES}
    q_bounds = [(b0, min(n_1h, b0 + step_1h)) for b0 in range(min_bar_1h, n_1h, step_1h)]

    pooled_audits: dict[str, dict[str, Any]] = {}
    for tgt_name in UNIV_TARGETS:
        pooled_audits[tgt_name] = run_universal_cross_scale_audit(
            stencils,
            targets,
            tgt_name,
            mode="pooled",
            train_ks=DEFAULT_FOCAL_INDICES,
            test_ks=TEST_BAND_KS,
            fold_bounds=q_bounds,
            scale_reg_by_pool=True,
        )

    sit_by_k: dict[int, dict[str, np.ndarray]] = {}
    preds_by_k: dict[int, dict[str, np.ndarray]] = {}
    for k in TEST_BAND_KS:
        S_k = DEFAULT_SCALE_LADDER[k]
        sig_k = ladder["scales"][S_k]["sigma"]
        pk = {t: pooled_audits[t]["per_scale"][k]["oos_preds"] for t in UNIV_TARGETS}
        preds_by_k[k] = pk
        sit_by_k[k] = classify_scale_k_situation(
            stencils[k], pk, sig_k, friction_cost=FEE_40, min_friction_margin=FRICTION_MIN_MARGIN
        )

    bands: dict[str, dict[str, np.ndarray]] = {}
    for b_name, ks in BAND_DEF.items():
        i3_raw = _mean_cols_nan([preds_by_k[k]["Y_I3_lvl_hold"] for k in ks])
        i4r_raw = _mean_cols_nan([preds_by_k[k]["Y_I4_rev_near"] for k in ks])
        i4e_raw = _mean_cols_nan([preds_by_k[k]["Y_I4_exhaust"] for k in ks])
        i5_raw = _mean_cols_nan([preds_by_k[k]["Y_I5_macro_trend"] for k in ks])
        s1_raw = _mean_cols_nan([sit_by_k[k]["S1_Trend"] for k in ks])
        s4_raw = _mean_cols_nan([sit_by_k[k]["S4_Turbulence"] for k in ks])

        z_i3 = exp192._expanding_causal_z(i3_raw, min_samples=welford_min_samples, clip_abs=clip_abs)
        z_i4r = exp192._expanding_causal_z(i4r_raw, min_samples=welford_min_samples, clip_abs=clip_abs)
        z_i4e = exp192._expanding_causal_z(i4e_raw, min_samples=welford_min_samples, clip_abs=clip_abs)
        z_i5 = exp192._expanding_causal_z(i5_raw, min_samples=welford_min_samples, clip_abs=clip_abs)
        z_haz = np.clip(0.5 * z_i4r + 0.5 * z_i4e, -clip_abs, clip_abs)
        z_s1 = exp192._expanding_causal_z(s1_raw, min_samples=welford_min_samples, clip_abs=clip_abs)
        z_s4 = exp192._expanding_causal_z(s4_raw, min_samples=welford_min_samples, clip_abs=clip_abs)

        bands[b_name] = {
            "z_i3_hold": z_i3,
            "z_i4_rev": z_i4r,
            "z_i4_exh": z_i4e,
            "z_i4_haz": z_haz,
            "z_i5_trnd": z_i5,
            "z_s1_trend": z_s1,
            "z_s4_turb": z_s4,
        }

    return {"ladder": ladder, "bands": bands, "pooled_audits": pooled_audits}


def compute_mor212_structural_operators(ladder: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute strictly causal, exact dual-symmetric MOR-212-H1/H3 structural fields on 1H.

    - `ho_cap_risk_long` / `ho_cap_risk_short` (MOR-212-H1): mean normalized proximity [0, 1]
      to opposing-slope macro SMAs `S in {377, 610, 987, 1597}` within 3.0 log-ATR overhead/below.
    - `coil_long` / `coil_short` (MOR-212-H3): `macro_support_align * meso_compression` in [0, 1].
    """
    lc = np.asarray(ladder["lc"], dtype=float)
    atr20 = np.maximum(np.asarray(ladder["atr20"], dtype=float), 1e-8)
    n = len(lc)
    scales = ladder["scales"]

    # MOR-212-H1: Opposing Higher-Order Ceiling Proximity
    def _calc_cap(d_val: float) -> np.ndarray:
        cols: list[np.ndarray] = []
        for s in HO_CEIL_SCALES:
            mid = np.asarray(scales[s]["mid"], dtype=float)
            slp = np.asarray(scales[s]["slope_mid"], dtype=float)
            dist_atr = d_val * (mid - lc) / atr20
            valid = np.isfinite(dist_atr) & np.isfinite(slp)
            opp = valid & (d_val * slp < 0.0) & (dist_atr >= 0.0) & (dist_atr <= 3.0)
            score = np.where(opp, np.clip(1.0 - dist_atr / 3.0, 0.0, 1.0), 0.0)
            cols.append(score)
        return np.mean(np.column_stack(cols), axis=1)

    ho_cap_long = _calc_cap(1.0)
    ho_cap_short = _calc_cap(-1.0)

    # MOR-212-H3: Meso Squeeze Coiled Atop Aligned Macro Support
    sq_cols = [np.asarray(scales[s]["sq_pct"], dtype=float) for s in COIL_MESO_SCALES]
    sq_mean = _mean_cols_nan(sq_cols)
    comp = np.where(np.isfinite(sq_mean), np.clip(1.0 - sq_mean / 0.35, 0.0, 1.0), 0.0)

    def _calc_coil(d_val: float) -> np.ndarray:
        sup_cols: list[np.ndarray] = []
        for s in COIL_MAC_SCALES:
            mid = np.asarray(scales[s]["mid"], dtype=float)
            slp = np.asarray(scales[s]["slope_mid"], dtype=float)
            aligned = np.isfinite(mid) & np.isfinite(slp) & (d_val * (lc - mid) > 0.0) & (d_val * slp > 0.0)
            sup_cols.append(np.where(aligned, 1.0, 0.0))
        sup_score = np.mean(np.column_stack(sup_cols), axis=1)
        return np.clip(sup_score * comp, 0.0, 1.0)

    coil_long = _calc_coil(1.0)
    coil_short = _calc_coil(-1.0)

    # Gate before long warmup (min valid macro scale 1597 + 20)
    ok_ho = np.isfinite(scales[HO_CEIL_SCALES[-1]]["mid"]) & np.isfinite(ladder["atr20"])
    ho_cap_long = np.where(ok_ho, ho_cap_long, 0.0)
    ho_cap_short = np.where(ok_ho, ho_cap_short, 0.0)
    coil_long = np.where(ok_ho, coil_long, 0.0)
    coil_short = np.where(ok_ho, coil_short, 0.0)

    return {
        "ho_cap_risk_long": ho_cap_long,
        "ho_cap_risk_short": ho_cap_short,
        "coil_long": coil_long,
        "coil_short": coil_short,
        "meso_comp": np.where(np.isfinite(comp), comp, 0.0),
    }


def _evaluate_mor212_conditional_diagnostics(
    df_1h: pd.DataFrame,
    base_ctx: dict[str, Any],
    ops: dict[str, np.ndarray],
    tr_r3_base: list[dict[str, Any]],
    tr_p2_base: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate standalone MOR-212-H1 trade separation & MOR-212-H3 1H forward edge."""
    ts_1h_close = base_ctx["ts_1h_close"]
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())

    def _cap_split(tr_list: list[dict[str, Any]], start_sec: int = 0) -> dict[str, Any]:
        sub = [t for t in tr_list if int(t["entry_sec"]) >= start_sec]
        low, high = [], []
        for t in sub:
            d_val = 1 if t["side"] == "long" else -1
            h1i = int(np.searchsorted(ts_1h_close, int(t["entry_sec"]), side="right")) - 1
            rv = float(ops["ho_cap_risk_long"][h1i] if d_val == 1 else ops["ho_cap_risk_short"][h1i]) if h1i >= 0 else 0.0
            (high if rv >= 0.25 else low).append(t)

        def _st(lst: list[dict[str, Any]]) -> dict[str, Any]:
            if not lst:
                return {"n": 0, "wr": 0.0, "pf": 0.0, "mean_net40_pct": 0.0, "tot40": 0.0}
            s = _summarize_subset(lst, use_60bps=False)
            return {
                "n": s["n"],
                "wr": s["wr"],
                "pf": s["pf"],
                "mean_net40_pct": round(s["tot"] / max(s["n"], 1), 4),
                "tot40": s["tot"],
            }

        return {"ho_cap_lt_025": _st(low), "ho_cap_ge_025": _st(high)}

    # Standalone 1H directional Coil forward edge (72h declustered, symmetric L+S)
    lc = np.log(df_1h["close"].to_numpy(dtype=float))
    lh = np.log(df_1h["high"].to_numpy(dtype=float))
    ll = np.log(df_1h["low"].to_numpy(dtype=float))
    # Strictly causal 1H log-ATR (without wrap-around)
    lo = np.log(df_1h["open"].to_numpy(dtype=float))
    tr_l = np.empty(len(lc), dtype=float)
    tr_l[0] = lh[0] - ll[0]
    tr_l[1:] = np.maximum(lh[1:] - ll[1:], np.maximum(np.abs(lh[1:] - lc[:-1]), np.abs(ll[1:] - lc[:-1])))
    atr1h = pd.Series(tr_l).rolling(24, min_periods=24).mean().to_numpy(dtype=float)

    def _coil_1h_edge(start_idx: int, end_idx: int) -> dict[str, Any]:
        ev_hi: list[dict[str, float]] = []
        ev_lo: list[dict[str, float]] = []
        next_l, next_s = start_idx, start_idx
        for i in range(max(1620, start_idx), end_idx - 169):
            a = float(atr1h[i])
            if not np.isfinite(a) or a <= 1e-8:
                continue
            for side_d, cl_arr in ((1, ops["coil_long"]), (-1, ops["coil_short"])):
                if side_d == 1 and i < next_l:
                    continue
                if side_d == -1 and i < next_s:
                    continue
                cv = float(cl_arr[i])
                ent = float(lo[i + 1])
                raw_72 = float(np.exp(lc[i + 72] - ent) - 1.0) if side_d == 1 else float(1.0 - np.exp(lc[i + 72] - ent))
                raw_168 = float(np.exp(lc[i + 168] - ent) - 1.0) if side_d == 1 else float(1.0 - np.exp(lc[i + 168] - ent))
                ret72 = raw_72 - FEE_40
                ret168 = raw_168 - FEE_40
                mfe72 = float(np.max(lh[i + 1 : i + 73]) - ent) / a if side_d == 1 else float(ent - np.min(ll[i + 1 : i + 73])) / a
                mae72 = float(ent - np.min(ll[i + 1 : i + 73])) / a if side_d == 1 else float(np.max(lh[i + 1 : i + 73]) - ent) / a
                rec = {"ret72": ret72 * 100.0, "ret168": ret168 * 100.0, "mfe72_atr": mfe72, "mae72_atr": mae72}
                if cv >= 0.40:
                    ev_hi.append(rec)
                    if side_d == 1:
                        next_l = i + 72
                    else:
                        next_s = i + 72
                elif cv < 0.15 and ((i % 72) == 0):
                    ev_lo.append(rec)

        def _agg(evs: list[dict[str, float]]) -> dict[str, Any]:
            if not evs:
                return {"n": 0, "mean_net72_pct": 0.0, "mean_net168_pct": 0.0, "wr72": 0.0, "mfe72_atr": 0.0, "mae72_atr": 0.0}
            r72 = np.array([e["ret72"] for e in evs])
            r168 = np.array([e["ret168"] for e in evs])
            return {
                "n": len(evs),
                "mean_net72_pct": round(float(np.mean(r72)), 4),
                "mean_net168_pct": round(float(np.mean(r168)), 4),
                "wr72": round(float(np.mean(r72 > 0.0) * 100.0), 1),
                "mfe72_atr": round(float(np.mean([e["mfe72_atr"] for e in evs])), 3),
                "mae72_atr": round(float(np.mean([e["mae72_atr"] for e in evs])), 3),
            }

        return {"coil_ge_040": _agg(ev_hi), "coil_lt_015_ctrl": _agg(ev_lo)}

    b2_1h = int(np.searchsorted(df_1h.index, pd.Timestamp("2022-01-01 00:00:00+00:00"), side="left"))
    return {
        "mor_h1_hocap_on_r3_full": _cap_split(tr_r3_base, 0),
        "mor_h1_hocap_on_r3_b26": _cap_split(tr_r3_base, b2_sec),
        "mor_h1_hocap_on_p2_full": _cap_split(tr_p2_base, 0),
        "mor_h1_hocap_on_p2_b26": _cap_split(tr_p2_base, b2_sec),
        "mor_h3_coil_1h_full": _coil_1h_edge(0, len(df_1h)),
        "mor_h3_coil_1h_b26": _coil_1h_edge(b2_1h, len(df_1h)),
    }


def _compute_band_corr_diagnostics(
    df_1h: pd.DataFrame,
    base_ctx: dict[str, Any],
    ideal_sig: dict[str, np.ndarray],
    univ_res: dict[str, Any],
) -> dict[str, Any]:
    """Check causal 4H B2..B6 correlation vs legacy fixed-32f for k34, k45, k78 bands."""
    ts_1h_close = base_ctx["ts_1h_close"]
    ts_4h_close = base_ctx["ts_4h_close"]
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
    h1_at_4h = np.searchsorted(ts_1h_close, ts_4h_close, side="right") - 1
    m4_ok = (ts_4h_close >= b2_sec) & (h1_at_4h >= 0)
    h1_idx_safe = np.maximum(h1_at_4h, 0)

    f_map = {
        "f_z_i3_hold": ideal_sig["z_i3_hold"],
        "f_z_i4_rev": ideal_sig["z_i4_rev"],
        "f_z_i4_exh": ideal_sig["z_i4_exhaust"],
        "f_z_i4_haz": ideal_sig["z_i4_haz"],
        "f_z_i5_eff": ideal_sig["z_i5_eff"],
    }
    out: dict[str, dict[str, dict[str, float | None]]] = {}
    for b_name, b_dict in univ_res["bands"].items():
        b_out: dict[str, dict[str, float | None]] = {}
        for uk, u_arr in b_dict.items():
            u_4h = u_arr[h1_idx_safe]
            b_out[uk] = {}
            for fk, f_arr in f_map.items():
                rv = _safe_pearson(u_4h[m4_ok], f_arr[m4_ok])
                b_out[uk][fk] = round(rv, 4) if np.isfinite(rv) else None
        out[b_name] = b_out
    return out


# ==============================================================================
# SECTION 2: PORTFOLIO SUITE (BASELINES + TRACKS 1, 2, 3 + 4x4 PLATEAU)
# ==============================================================================

def _lookup_causal(ts_close: np.ndarray, arr: np.ndarray, ref_sec: int) -> float:
    idx = int(np.searchsorted(ts_close, ref_sec, side="right")) - 1
    if idx < 0:
        return 0.0
    val = float(arr[idx])
    return val if math.isfinite(val) else 0.0


def run_cs17_suite(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_plateau: bool = False,
    include_diag: bool = False,
) -> dict[str, Any]:
    """Run all CS-17 strategies cleanly with ZERO SA_1DShield and ZERO 4h_sa_flip."""
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wall_sig = exp194.compute_scalefree_opposing_wall(sf_ctx["lc_1h"], sf_ctx["atr_1h"])
    univ_res = build_sleeve_matched_universal_1h(df_1h)
    ops = compute_mor212_structural_operators(univ_res["ladder"])

    slp_cont_1d = base_ctx["pyr_1d"]["channels"]["slope_mid"]["continuum"]
    pos_cont_1d = base_ctx["pyr_1d"]["channels"]["pos"]["continuum"]
    macro_chop = exp196.compute_scalefree_macro_chop_1d(df_1d, slp_cont_1d)

    ts_1m_sec = base_ctx["ts_1m_sec"]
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

    fz_i3 = ideal_sig["z_i3_hold"]
    fz_i4_rev = ideal_sig["z_i4_rev"]
    fz_i4_exh = ideal_sig["z_i4_exhaust"]
    fz_i4_haz = ideal_sig["z_i4_haz"]
    fz_i5_eff = ideal_sig["z_i5_eff"]

    b34 = univ_res["bands"]["k34"]
    b45 = univ_res["bands"]["k45"]
    b78 = univ_res["bands"]["k78"]

    def veto_cliff50_oppwall(h1_idx: int, h4_ent: int, d_val: int) -> bool:
        pc, sc = pos_c1h[h1_idx], slp_c1h[h1_idx]
        if np.isfinite(pc) and np.isfinite(sc) and (float(d_val) * pc < -0.25) and (float(d_val) * sc < 0.0):
            return True
        cd = cliff_d[h1_idx]
        if np.isfinite(cd) and cd > 0.50:
            return True
        ow = float(opp_lg[h1_idx] if d_val == 1 else opp_sh[h1_idx])
        return bool(np.isfinite(ow) and ow >= 0.375)

    def _r3_weight_fixed(h1_idx: int, h4_ent: int, _d: int) -> float:
        w0 = float(np.clip(1.0 + 0.25 * float(fz_i3[h4_ent]) - 0.30 * float(fz_i4_rev[h4_ent]), 0.40, 1.40))
        mc = float(np.clip(1.0 + 0.30 * min(0.0, float(fz_i5_eff[h4_ent])), 0.40, 1.00))
        return float(np.clip(w0 * mc, 0.30, 1.40))

    def _r3_trail_fixed(h4p: int, _mfe: float) -> float:
        if h4p >= 0 and (float(fz_i4_rev[h4p]) > 0.75 or float(fz_i4_exh[h4p]) > 1.0):
            return 3.5
        return 6.0

    def _make_r3_band_fns(band: dict[str, np.ndarray]):
        z3, z4r, z4e, z5 = band["z_i3_hold"], band["z_i4_rev"], band["z_i4_exh"], band["z_i5_trnd"]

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

    def _scale_1d_k78_mc(tr_base: list[dict[str, Any]]) -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            uh = _lookup_causal(ts_1h_close, b78["z_i4_haz"], es)
            ut = _lookup_causal(ts_1h_close, b78["z_i5_trnd"], es)
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, uh)) * (1.0 + 0.20 * ut), 0.45, 1.25))
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            return m_info * float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _apply_overlay(
        tr_list: list[dict[str, Any]],
        band_i3: dict[str, np.ndarray],
        beta_i3: float = 0.0,
        beta_s1: float = 0.0,
        chop_turb_k78: float = 0.0,
        alpha_cap: float = 0.0,
        beta_coil: float = 0.0,
    ) -> list[dict[str, Any]]:
        def _fn(es: int, d_val: int) -> float:
            mult = 1.0
            if beta_i3 != 0.0:
                mult *= (1.0 + float(beta_i3) * _lookup_causal(ts_1h_close, band_i3["z_i3_hold"], es))
            if beta_s1 != 0.0:
                mult *= (1.0 + float(beta_s1) * _lookup_causal(ts_1h_close, band_i3["z_s1_trend"], es))
            if chop_turb_k78 != 0.0:
                trnd78 = _lookup_causal(ts_1h_close, b78["z_i5_trnd"], es)
                if trnd78 < 0.0:
                    tb78 = _lookup_causal(ts_1h_close, b78["z_s4_turb"], es)
                    mult *= (1.0 - float(chop_turb_k78) * max(0.0, tb78))
            if alpha_cap != 0.0:
                cap_arr = ops["ho_cap_risk_long"] if d_val == 1 else ops["ho_cap_risk_short"]
                cv = _lookup_causal(ts_1h_close, cap_arr, es)
                mult *= max(0.35, 1.0 - float(alpha_cap) * cv)
            if beta_coil != 0.0:
                coil_arr = ops["coil_long"] if d_val == 1 else ops["coil_short"]
                clv = _lookup_causal(ts_1h_close, coil_arr, es)
                mult *= (1.0 + float(beta_coil) * clv)
            return float(np.clip(mult, 0.35, 1.35))
        return exp196.scale_trades_by_entry_sec(tr_list, _fn)

    # 1D sleepers
    tr_c1_mc, tr_s1_mc = _scale_1d_fixed_mc(tr_c1), _scale_1d_fixed_mc(tr_s1)
    tr_c1_k78, tr_s1_k78 = _scale_1d_k78_mc(tr_c1), _scale_1d_k78_mc(tr_s1)

    # Baselines (CS14_R3_P2, CS14_P1, CS14_P2)
    tr_r3_p1, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=_r3_weight_fixed, k_chand_fn=_r3_trail_fixed,
        use_sa_flip=False, l_swing_buf_atr=1.0, tide_cond="slp", curv_mode="all", curv_roll_k=3.5,
    )
    tr_r3_p2, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=_r3_weight_fixed, k_chand_fn=_r3_trail_fixed,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_cs14_p1 = exp181._combine_weighted_sleeves([("C1_MC", tr_c1_mc, 0.40), ("S1_MC", tr_s1_mc, 0.35), ("R3_P1", tr_r3_p1, 0.25)])
    tr_cs14_p2 = exp181._combine_weighted_sleeves([("C1_MC", tr_c1_mc, 0.40), ("S1_MC", tr_s1_mc, 0.35), ("R3_P2", tr_r3_p2, 0.25)])

    # Track 1: Sleeve-Matched Universal Scales (k34 / k45 on R3, k78 on 1D)
    w34, k34 = _make_r3_band_fns(b34)
    w45, k45 = _make_r3_band_fns(b45)
    tr_t1a_r3, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w34, k_chand_fn=k34,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_t1b_r3, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w45, k_chand_fn=k45,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_t1c_p2 = exp181._combine_weighted_sleeves([("C1_78", tr_c1_k78, 0.40), ("S1_78", tr_s1_k78, 0.35), ("R3_34", tr_t1a_r3, 0.25)])
    tr_t1d_p2 = exp181._combine_weighted_sleeves([("C1_78", tr_c1_k78, 0.40), ("S1_78", tr_s1_k78, 0.35), ("R3_45", tr_t1b_r3, 0.25)])

    tr_t1e_p2 = exp181._combine_weighted_sleeves([
        ("C1_M", _apply_overlay(tr_c1_mc, b78, beta_i3=0.12, chop_turb_k78=0.15), 0.40),
        ("S1_M", _apply_overlay(tr_s1_mc, b78, beta_i3=0.12, chop_turb_k78=0.15), 0.35),
        ("R3_M", _apply_overlay(tr_r3_p2, b45, beta_i3=0.12, beta_s1=0.10, chop_turb_k78=0.15), 0.25),
    ])
    tr_t1f_p1 = exp181._combine_weighted_sleeves([
        ("C1_M", _apply_overlay(tr_c1_mc, b78, beta_i3=0.12, chop_turb_k78=0.15), 0.40),
        ("S1_M", _apply_overlay(tr_s1_mc, b78, beta_i3=0.12, chop_turb_k78=0.15), 0.35),
        ("R3_M", _apply_overlay(tr_r3_p1, b45, beta_i3=0.12, beta_s1=0.10, chop_turb_k78=0.15), 0.25),
    ])

    # Track 2: MOR-212-H1 Higher-Order Opposing Ceiling (Soft vs Hard Veto)
    tr_t2a_r3 = _apply_overlay(tr_r3_p2, b45, alpha_cap=0.70)
    tr_t2b_p2 = exp181._combine_weighted_sleeves([
        ("C1_C", _apply_overlay(tr_c1_mc, b78, alpha_cap=0.70), 0.40),
        ("S1_C", _apply_overlay(tr_s1_mc, b78, alpha_cap=0.70), 0.35),
        ("R3_C", tr_t2a_r3, 0.25),
    ])

    def veto_with_hocap_025(h1_idx: int, h4_ent: int, d_val: int) -> bool:
        if veto_cliff50_oppwall(h1_idx, h4_ent, d_val):
            return True
        rv = float(ops["ho_cap_risk_long"][h1_idx] if d_val == 1 else ops["ho_cap_risk_short"][h1_idx])
        return bool(rv >= 0.25)

    tr_t2c_r3, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_with_hocap_025, weight_fn=_r3_weight_fixed, k_chand_fn=_r3_trail_fixed,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_t2c_p2 = exp181._combine_weighted_sleeves([("C1_MC", tr_c1_mc, 0.40), ("S1_MC", tr_s1_mc, 0.35), ("R3_HV", tr_t2c_r3, 0.25)])

    # Track 3: MOR-212-H3 Macro Support Coil + Clean Integrated Combination
    tr_t3a_p2 = exp181._combine_weighted_sleeves([
        ("C1_Cl", _apply_overlay(tr_c1_mc, b78, beta_coil=0.25), 0.40),
        ("S1_Cl", _apply_overlay(tr_s1_mc, b78, beta_coil=0.25), 0.35),
        ("R3_Cl", _apply_overlay(tr_r3_p2, b45, beta_coil=0.25), 0.25),
    ])
    tr_t3b_p2 = exp181._combine_weighted_sleeves([
        ("C1_Int", _apply_overlay(tr_c1_mc, b78, beta_i3=0.12, chop_turb_k78=0.12, alpha_cap=0.50, beta_coil=0.20), 0.40),
        ("S1_Int", _apply_overlay(tr_s1_mc, b78, beta_i3=0.12, chop_turb_k78=0.12, alpha_cap=0.50, beta_coil=0.20), 0.35),
        ("R3_Int", _apply_overlay(tr_r3_p2, b45, beta_i3=0.12, beta_s1=0.08, chop_turb_k78=0.12, alpha_cap=0.50, beta_coil=0.20), 0.25),
    ])
    tr_t3c_p1 = exp181._combine_weighted_sleeves([
        ("C1_Int", _apply_overlay(tr_c1_mc, b78, beta_i3=0.12, chop_turb_k78=0.12, alpha_cap=0.50, beta_coil=0.20), 0.40),
        ("S1_Int", _apply_overlay(tr_s1_mc, b78, beta_i3=0.12, chop_turb_k78=0.12, alpha_cap=0.50, beta_coil=0.20), 0.35),
        ("R3_Int", _apply_overlay(tr_r3_p1, b45, beta_i3=0.12, beta_s1=0.08, chop_turb_k78=0.12, alpha_cap=0.50, beta_coil=0.20), 0.25),
    ])

    res: dict[str, list[dict[str, Any]]] = {
        "CS14_R3_P2_Base": tr_r3_p2,
        "CS14_P1_Base": tr_cs14_p1,
        "CS14_P2_Base": tr_cs14_p2,
        "CS17_T1a_R3_Matched_k34": tr_t1a_r3,
        "CS17_T1b_R3_Matched_k45": tr_t1b_r3,
        "CS17_T1c_P2_MatchedRep_34_78": tr_t1c_p2,
        "CS17_T1d_P2_MatchedRep_45_78": tr_t1d_p2,
        "CS17_T1e_P2_MatchedSoft_Chop": tr_t1e_p2,
        "CS17_T1f_P1_MatchedSoft_Chop": tr_t1f_p1,
        "CS17_T2a_R3_HOCapSoft": tr_t2a_r3,
        "CS17_T2b_P2_HOCapSoft": tr_t2b_p2,
        "CS17_T2c_P2_HOCapHardVeto": tr_t2c_p2,
        "CS17_T3a_P2_CoilSoftBoost": tr_t3a_p2,
        "CS17_T3b_P2_Matched_Cap_Coil": tr_t3b_p2,
        "CS17_T3c_P1_Matched_Cap_Coil": tr_t3c_p1,
    }

    plateau_rows: list[dict[str, Any]] = []
    if include_plateau:
        c_1m = df_1m["close"].to_numpy(dtype=float)
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2 = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))

        def _grid_stats(tr_l: list[dict[str, Any]]) -> dict[str, float]:
            eq_g, mdd_full, _, _, daily_g = _build_1m_mtm_and_daily(tr_l, ts_1m_sec, c_1m, df_1d.index)
            s40_g = _summarize_subset(tr_l, use_60bps=False)
            s60_g = _summarize_subset(tr_l, use_60bps=True)
            cal_full = round(s40_g["tot"] / abs(mdd_full), 2) if mdd_full < 0.0 else 0.0
            sub = eq_g[i_b2:] - (eq_g[i_b2 - 1] if i_b2 > 0 else 0.0)
            tot_b26 = round(float(daily_g.loc["2022-01-01":].sum()), 2)
            pk = np.maximum.accumulate(np.concatenate([[0.0], sub]))[1:]
            mdd_b26 = round(float(np.min(np.concatenate([[0.0], sub - pk]))), 2) if len(sub) else 0.0
            cal_b26 = round(tot_b26 / abs(mdd_b26), 2) if mdd_b26 < 0.0 else 0.0
            return {
                "tot40": float(s40_g["tot"]),
                "tot60": float(s60_g["tot"]),
                "mdd": round(float(mdd_full), 2),
                "calmar": float(cal_full),
                "tot40_b26": float(tot_b26),
                "mdd_b26": float(mdd_b26),
                "calmar_b26": float(cal_b26),
            }

        base_p2 = _grid_stats(tr_cs14_p2)
        for ac in (0.30, 0.50, 0.70, 0.90):
            for bi3 in (0.06, 0.12, 0.18, 0.24):
                tr_g = exp181._combine_weighted_sleeves([
                    ("C1_G", _apply_overlay(tr_c1_mc, b78, beta_i3=bi3, chop_turb_k78=0.12, alpha_cap=ac), 0.40),
                    ("S1_G", _apply_overlay(tr_s1_mc, b78, beta_i3=bi3, chop_turb_k78=0.12, alpha_cap=ac), 0.35),
                    ("R3_G", _apply_overlay(tr_r3_p2, b45, beta_i3=bi3, chop_turb_k78=0.12, alpha_cap=ac), 0.25),
                ])
                gs = _grid_stats(tr_g)
                plateau_rows.append({
                    "alpha_cap": ac,
                    "beta_i3_matched": bi3,
                    "chop_turb_k78": 0.12,
                    **gs,
                    "beats_p2_b26_calmar": bool(gs["calmar_b26"] > base_p2["calmar_b26"]),
                    "beats_p2_full_calmar": bool(gs["calmar"] > base_p2["calmar"]),
                    "tightens_full_mdd": bool(abs(gs["mdd"]) < abs(base_p2["mdd"])),
                })

    band_corr: dict[str, Any] = {}
    mor_diag: dict[str, Any] = {}
    if include_diag:
        band_corr = _compute_band_corr_diagnostics(df_1h, base_ctx, ideal_sig, univ_res)
        mor_diag = _evaluate_mor212_conditional_diagnostics(df_1h, base_ctx, ops, tr_r3_p2, tr_cs14_p2)

    return {
        "res": res,
        "base_ctx": base_ctx,
        "univ_res": univ_res,
        "ops": ops,
        "plateau": plateau_rows,
        "band_corr": band_corr,
        "mor_diag": mor_diag,
        "df_1d": df_1d,
    }


# ==============================================================================
# SECTION 3: HARD INVARIANTS (CAUSALITY SHOCK == 0.0 & DUAL SYMMETRY)
# ==============================================================================

def run_cs17_invariants(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    base_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Verify 0.0 causality shock & <1e-10 dual symmetry for bands, MOR operators & portfolios."""
    t0 = time.time()
    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - epoch).total_seconds())
    t_cut_1h = int(np.searchsorted(df_1h.index, t_cut_ts, side="left"))

    # 1) Causality Shock (>= 2024-06-01 x 1.45)
    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    pert_bundle = run_cs17_suite(df_1h_p, df_1m_p, include_plateau=False, include_diag=False)

    sig_caus_max = 0.0
    for b_nm in BAND_DEF:
        for fk in base_bundle["univ_res"]["bands"][b_nm]:
            va = base_bundle["univ_res"]["bands"][b_nm][fk][:t_cut_1h]
            vb = pert_bundle["univ_res"]["bands"][b_nm][fk][:t_cut_1h]
            d = float(np.max(np.abs(va - vb)))
            sig_caus_max = max(sig_caus_max, d)
            assert d == 0.0, f"Band causality leak {b_nm}.{fk}: {d}"

    for ok in ("ho_cap_risk_long", "ho_cap_risk_short", "coil_long", "coil_short", "meso_comp"):
        va = base_bundle["ops"][ok][:t_cut_1h]
        vb = pert_bundle["ops"][ok][:t_cut_1h]
        d = float(np.max(np.abs(va - vb)))
        sig_caus_max = max(sig_caus_max, d)
        assert d == 0.0, f"MOR op causality leak {ok}: {d}"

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

    # 2) Exact Dual Log-Inversion Symmetry
    p0 = float(df_1h["close"].iloc[0])
    df_1h_inv = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_inv = invert_ohlc_log_dual(df_1m, p0=p0)
    inv_bundle = run_cs17_suite(df_1h_inv, df_1m_inv, include_plateau=False, include_diag=False)

    sig_sym_max = 0.0
    for b_nm in BAND_DEF:
        for fk in base_bundle["univ_res"]["bands"][b_nm]:
            va = base_bundle["univ_res"]["bands"][b_nm][fk]
            vb = inv_bundle["univ_res"]["bands"][b_nm][fk]
            d = float(np.max(np.abs(va - vb)))
            sig_sym_max = max(sig_sym_max, d)
            assert d < 1e-10, f"Band dual sym fail {b_nm}.{fk}: {d}"

    # Directional L<->S mirror checks on MOR operators
    op_sym_max = max(
        float(np.max(np.abs(base_bundle["ops"]["ho_cap_risk_long"] - inv_bundle["ops"]["ho_cap_risk_short"]))),
        float(np.max(np.abs(base_bundle["ops"]["ho_cap_risk_short"] - inv_bundle["ops"]["ho_cap_risk_long"]))),
        float(np.max(np.abs(base_bundle["ops"]["coil_long"] - inv_bundle["ops"]["coil_short"]))),
        float(np.max(np.abs(base_bundle["ops"]["coil_short"] - inv_bundle["ops"]["coil_long"]))),
        float(np.max(np.abs(base_bundle["ops"]["meso_comp"] - inv_bundle["ops"]["meso_comp"]))),
    )
    assert op_sym_max < 1e-10, f"MOR op dual sym fail: {op_sym_max}"

    check_names = (
        "CS14_P2_Base",
        "CS17_T1d_P2_MatchedRep_45_78",
        "CS17_T1e_P2_MatchedSoft_Chop",
        "CS17_T2b_P2_HOCapSoft",
        "CS17_T3a_P2_CoilSoftBoost",
        "CS17_T3b_P2_Matched_Cap_Coil",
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

    print(f"  [PASS] CS-17 Causality (< 2024-06-01): sig={sig_caus_max:.1e}, strat={strat_caus_max:.1e}")
    print(f"  [PASS] CS-17 Dual Symmetry: band={sig_sym_max:.2e}, mor_op={op_sym_max:.2e}, exact_flip 6/6 in {time.time() - t0:.1f}s")
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "signal_causality_max_diff": sig_caus_max,
        "strategy_causality_max_diff": strat_caus_max,
        "band_dual_sym_max_err": sig_sym_max,
        "mor_op_dual_sym_max_err": op_sym_max,
        "strategy_dual_symmetry": strat_sym,
        "all_invariants_passed": bool(sig_caus_max == 0.0 and strat_caus_max == 0.0 and sig_sym_max < 1e-10 and op_sym_max < 1e-10),
    }


# ==============================================================================
# SECTION 4: PLOTTING (3 DIAGNOSTIC FIGURES)
# ==============================================================================

def _plot_cs17_figures(
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    band_corr: dict[str, Any],
    mor_diag: dict[str, Any],
    plateau_rows: list[dict[str, Any]],
) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Fig 1: Sleeve-Matched Correlations & Track 1 Replace Lift ---
    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(18.5, 6.4), dpi=150)
    bands = ("k34", "k45", "k78")
    f_cols = ("f_z_i3_hold", "f_z_i4_rev", "f_z_i4_exh", "f_z_i5_eff")
    u_pairs = [("z_i3_hold", "f_z_i3_hold"), ("z_i4_rev", "f_z_i4_rev"), ("z_i4_exh", "f_z_i4_exh"), ("z_i5_trnd", "f_z_i5_eff")]
    xb = np.arange(len(u_pairs))
    wb = 0.25
    colors = ("#1f77b4", "#2ca02c", "#ff7f0e")
    labels = ("k34 (21h,34h)", "k45 (34h,55h)", "k78 (144h,233h)")
    for bi, (bn, col, lb) in enumerate(zip(bands, colors, labels)):
        vals = [float(band_corr[bn][uk][fk] or 0.0) for uk, fk in u_pairs]
        ax1a.bar(xb + (bi - 1) * wb, vals, width=wb, color=col, label=lb)
        for xi, v in enumerate(vals):
            ax1a.text(xb[xi] + (bi - 1) * wb, v + (0.02 if v >= 0 else -0.05), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, fontweight="bold")
    ax1a.axhline(0.0, color="black", lw=0.8)
    ax1a.set_xticks(xb)
    ax1a.set_xticklabels(["I3_hold", "I4_rev", "I4_exhaust", "I5_trnd vs eff"], fontsize=9.0)
    ax1a.set_ylim(-0.25, 1.05)
    ax1a.set_ylabel("Causal Pearson r vs Legacy 4H Fixed-32f (B2..B6)")
    ax1a.set_title("A. Band-Specific Correlation vs Fixed-32f (K-149 Check)", fontweight="bold")
    ax1a.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white")
    ax1a.grid(axis="y", alpha=0.25)

    t1_items = [
        ("R3 Base\n(CS14 P2)", "CS14_R3_P2_Base"),
        ("R3 Univ\nk34", "CS17_T1a_R3_Matched_k34"),
        ("R3 Univ\nk45", "CS17_T1b_R3_Matched_k45"),
        ("P2 Base\n(CS14)", "CS14_P2_Base"),
        ("P2 Rep\nk34+k78", "CS17_T1c_P2_MatchedRep_34_78"),
        ("P2 Rep\nk45+k78", "CS17_T1d_P2_MatchedRep_45_78"),
        ("P2 Soft\nChopTurb", "CS17_T1e_P2_MatchedSoft_Chop"),
    ]
    x1b = np.arange(len(t1_items))
    cf = [raw_metrics[k]["mtm_calmar"] for _, k in t1_items]
    cb = [raw_metrics[k]["b26_oos"]["calmar"] for _, k in t1_items]
    ax1b.bar(x1b - 0.18, cf, width=0.36, color="#1f77b4", label="Full 75M Calmar")
    ax1b.bar(x1b + 0.18, cb, width=0.36, color="#2ca02c", label="B2..B6 OOS Calmar")
    for i in range(len(t1_items)):
        ax1b.text(x1b[i] - 0.18, cf[i] + 0.06, f"{cf[i]:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax1b.text(x1b[i] + 0.18, cb[i] + 0.06, f"{cb[i]:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1b.axvline(2.5, color="gray", ls="--", lw=1.0)
    ax1b.set_xticks(x1b)
    ax1b.set_xticklabels([lb for lb, _ in t1_items], fontsize=8.0)
    ax1b.set_ylim(0, max(max(cf), max(cb)) + 0.75)
    ax1b.set_ylabel("1m MTM Calmar Ratio")
    ax1b.set_title("B. Track 1: Sleeve-Matched Scales (k34/k45 -> R3, k78 -> 1D)", fontweight="bold")
    ax1b.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white")
    ax1b.grid(axis="y", alpha=0.25)
    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs17_sleeve_matched_corr_and_replace.png", bbox_inches="tight")
    plt.close(fig1)

    # --- Fig 2: MOR-212-H1 HOCap & MOR-212-H3 Coil Anatomy ---
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(17.5, 6.2), dpi=150)
    h1_lbls = ["R3 Full\nCap<0.25", "R3 Full\nCap>=0.25", "R3 B26\nCap<0.25", "R3 B26\nCap>=0.25", "P2 B26\nCap<0.25", "P2 B26\nCap>=0.25"]
    h1_vals = [
        mor_diag["mor_h1_hocap_on_r3_full"]["ho_cap_lt_025"]["mean_net40_pct"],
        mor_diag["mor_h1_hocap_on_r3_full"]["ho_cap_ge_025"]["mean_net40_pct"],
        mor_diag["mor_h1_hocap_on_r3_b26"]["ho_cap_lt_025"]["mean_net40_pct"],
        mor_diag["mor_h1_hocap_on_r3_b26"]["ho_cap_ge_025"]["mean_net40_pct"],
        mor_diag["mor_h1_hocap_on_p2_b26"]["ho_cap_lt_025"]["mean_net40_pct"],
        mor_diag["mor_h1_hocap_on_p2_b26"]["ho_cap_ge_025"]["mean_net40_pct"],
    ]
    h1_ns = [
        mor_diag["mor_h1_hocap_on_r3_full"]["ho_cap_lt_025"]["n"],
        mor_diag["mor_h1_hocap_on_r3_full"]["ho_cap_ge_025"]["n"],
        mor_diag["mor_h1_hocap_on_r3_b26"]["ho_cap_lt_025"]["n"],
        mor_diag["mor_h1_hocap_on_r3_b26"]["ho_cap_ge_025"]["n"],
        mor_diag["mor_h1_hocap_on_p2_b26"]["ho_cap_lt_025"]["n"],
        mor_diag["mor_h1_hocap_on_p2_b26"]["ho_cap_ge_025"]["n"],
    ]
    x2a = np.arange(len(h1_lbls))
    c2a = ["#2ca02c" if i % 2 == 0 else "#d62728" for i in range(len(h1_lbls))]
    ax2a.bar(x2a, h1_vals, width=0.55, color=c2a)
    for i, (v, nv) in enumerate(zip(h1_vals, h1_ns)):
        ax2a.text(x2a[i], max(v, 0) + 0.04, f"{v:+.2f}%\n(N={nv})", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2a.axhline(0.0, color="black", lw=0.8)
    ax2a.set_xticks(x2a)
    ax2a.set_xticklabels(h1_lbls, fontsize=8.2)
    ax2a.set_ylabel("Mean Weighted Trade Net40 (%)")
    ax2a.set_title("A. MOR-212-H1 Higher-Order Opposing Ceiling Separation", fontweight="bold")
    ax2a.grid(axis="y", alpha=0.25)

    t23_items = [
        ("P2 Base", "CS14_P2_Base"),
        ("T2b P2\nHOCapSoft", "CS17_T2b_P2_HOCapSoft"),
        ("T2c P2\nHOCapVeto", "CS17_T2c_P2_HOCapHardVeto"),
        ("T3a P2\nCoilBoost", "CS17_T3a_P2_CoilSoftBoost"),
        ("T1e P2\nMatchedSoft", "CS17_T1e_P2_MatchedSoft_Chop"),
        ("T3b P2\nIntegrated", "CS17_T3b_P2_Matched_Cap_Coil"),
    ]
    x2b = np.arange(len(t23_items))
    v_fc = [raw_metrics[k]["mtm_calmar"] for _, k in t23_items]
    v_bc = [raw_metrics[k]["b26_oos"]["calmar"] for _, k in t23_items]
    ax2b.bar(x2b - 0.18, v_fc, width=0.36, color="#1f77b4", label="Full Calmar")
    ax2b.bar(x2b + 0.18, v_bc, width=0.36, color="#2ca02c", label="B2..B6 Calmar")
    for i in range(len(t23_items)):
        ax2b.text(x2b[i] - 0.18, v_fc[i] + 0.06, f"{v_fc[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax2b.text(x2b[i] + 0.18, v_bc[i] + 0.06, f"{v_bc[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2b.axhline(raw_metrics["CS14_P2_Base"]["b26_oos"]["calmar"], color="#2ca02c", ls="--", lw=1.0, alpha=0.65)
    ax2b.set_xticks(x2b)
    ax2b.set_xticklabels([lb for lb, _ in t23_items], fontsize=8.0)
    ax2b.set_ylim(0, max(max(v_fc), max(v_bc)) + 0.75)
    ax2b.set_ylabel("1m MTM Calmar Ratio")
    ax2b.set_title("B. Track 2 (HOCap Soft/Hard) & Track 3 (Coil + Integrated)", fontweight="bold")
    ax2b.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white")
    ax2b.grid(axis="y", alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs17_mor212_hocap_and_coil_anatomy.png", bbox_inches="tight")
    plt.close(fig2)

    # --- Fig 3: Equity Curves + 4x4 Plateau Heatmap ---
    dt_1m = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = np.arange(0, len(dt_1m), 60)
    if sl[-1] != len(dt_1m) - 1:
        sl = np.append(sl, len(dt_1m) - 1)
    dt_ds = dt_1m[sl]

    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(20, 6.6), dpi=150)
    eq_cfg = [
        ("CS14_P2_Base", "CS14_P2 Base", "#1f77b4", "-", 2.0),
        ("CS17_T1d_P2_MatchedRep_45_78", "T1d MatchedReplace (45+78)", "#ff7f0e", "-.", 1.9),
        ("CS17_T1e_P2_MatchedSoft_Chop", "T1e MatchedSoft+ChopTurb", "#2ca02c", "-", 2.0),
        ("CS17_T2b_P2_HOCapSoft", "T2b HOCapSoft", "#d62728", "--", 1.8),
        ("CS17_T3a_P2_CoilSoftBoost", "T3a CoilSoftBoost", "#9467bd", ":", 2.0),
        ("CS17_T3b_P2_Matched_Cap_Coil", "T3b Integrated", "#8c564b", "-", 1.9),
    ]
    for k, lb, col, ls, lw in eq_cfg:
        rm = raw_metrics[k]
        ax3a.plot(dt_ds, all_eq_1m[k][sl], color=col, ls=ls, lw=lw, label=f"{lb} (Cal {rm['mtm_calmar']:.2f}, B26 {rm['b26_oos']['calmar']:.2f}, DD {rm['mtm_mdd']:.1f}%)")
    ax3a.axvline(pd.Timestamp("2022-01-01 00:00:00+00:00"), color="black", ls=":", lw=1.0)
    ax3a.set_ylabel("Cumulative 1m MTM Net (%)")
    ax3a.set_title("A. CS-17 1m MTM Equity Frontier vs CS14_P2 Base", fontweight="bold")
    ax3a.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.95, facecolor="white")
    ax3a.grid(alpha=0.25)

    ac_vals = sorted(set(r["alpha_cap"] for r in plateau_rows))
    bi_vals = sorted(set(r["beta_i3_matched"] for r in plateau_rows))
    mat_b26 = np.zeros((len(ac_vals), len(bi_vals)))
    mat_full = np.zeros((len(ac_vals), len(bi_vals)))
    mat_mdd = np.zeros((len(ac_vals), len(bi_vals)))
    for r in plateau_rows:
        i = ac_vals.index(r["alpha_cap"])
        j = bi_vals.index(r["beta_i3_matched"])
        mat_b26[i, j] = r["calmar_b26"]
        mat_full[i, j] = r["calmar"]
        mat_mdd[i, j] = r["mdd"]
    im_p = ax3b.imshow(mat_b26, cmap="YlGn", aspect="auto")
    ax3b.grid(False)
    ax3b.set_xticks(range(len(bi_vals)))
    ax3b.set_xticklabels([f"beta_i3={v:.2f}" for v in bi_vals], fontsize=8.5)
    ax3b.set_yticks(range(len(ac_vals)))
    ax3b.set_yticklabels([f"alpha_cap={v:.2f}" for v in ac_vals], fontsize=8.5)
    mid_v = float(np.min(mat_b26) + 0.58 * (np.max(mat_b26) - np.min(mat_b26)))
    for i in range(len(ac_vals)):
        for j in range(len(bi_vals)):
            tc = "white" if mat_b26[i, j] >= mid_v else "black"
            ax3b.text(j, i, f"B26 {mat_b26[i,j]:.2f}\nFull {mat_full[i,j]:.2f}\nDD {mat_mdd[i,j]:.1f}%", ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc)
    fig3.colorbar(im_p, ax=ax3b, shrink=0.84, pad=0.02, label="B2..B6 Calmar")
    ax3b.set_title("B. 4x4 Plateau: alpha_cap x beta_i3_matched (+ chop_turb=0.12)", fontweight="bold")
    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs17_portfolio_equity_and_4x4_plateau.png", bbox_inches="tight")
    plt.close(fig3)


def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()
    exp171.assert_holdout_sealed(df_1h.index)
    exp171.assert_holdout_sealed(df_1m.index)
    assert str(df_1h.index.max()) < HOLDOUT_START

    print(f"[CS-17] Loaded sealed Dev universe 1H={len(df_1h):,} 1M={len(df_1m):,} (< {HOLDOUT_START})")
    bundle = run_cs17_suite(df_1h, df_1m, include_plateau=True, include_diag=True)
    invariants = run_cs17_invariants(df_1h, df_1m, bundle)

    res = bundle["res"]
    base_ctx = bundle["base_ctx"]
    plateau_rows = bundle["plateau"]
    band_corr = bundle["band_corr"]
    mor_diag = bundle["mor_diag"]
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

    _plot_cs17_figures(ts_1m_sec, all_eq_1m, raw_metrics, band_corr, mor_diag, plateau_rows)

    port_keys = [k for k in raw_metrics if k.startswith("CS17_") and "_R3_" not in k]
    best_cs17 = max(port_keys, key=lambda k: (raw_metrics[k]["b26_oos"]["calmar"], raw_metrics[k]["mtm_calmar"]))
    best_rm = raw_metrics[best_cs17]
    plat_b26 = sum(1 for r in plateau_rows if r["beats_p2_b26_calmar"])
    plat_full = sum(1 for r in plateau_rows if r["beats_p2_full_calmar"])
    plat_mdd = sum(1 for r in plateau_rows if r["tightens_full_mdd"])

    print(f"\n=== CS-17 (#214) SCORECARD (Full 75M B1..B6 + OOS B2..B6 | BTC B&H: {btc_full_bh:+.2f}%) ===")
    for nm, m in raw_metrics.items():
        s40, s60, b26 = m["full_40bps"], m["full_60bps"], m["b26_oos"]
        sl, ss = m["long_40bps"]["tot"], m["short_40bps"]["tot"]
        print(
            f"  {nm:32s}: N={s40['n']:3d} WR={s40['wr']:4.1f}% PF={s40['pf']:4.2f} "
            f"Tot40={s40['tot']:+7.2f}% Tot60={s60['tot']:+7.2f}% 1mDD={m['mtm_mdd']:+7.2f}% Cal={m['mtm_calmar']:4.2f} "
            f"[L={sl:+6.1f} S={ss:+6.1f}] | B26={b26['tot40']:+6.2f}% B26DD={b26['mdd']:+6.2f}% B26Cal={b26['calmar']:5.2f} "
            f"({b26['pos_blocks']}/5) p={m['bootstrap_p']:.4f}"
        )

    payload = {
        "issue": 214,
        "experiment_id": "CS-17",
        "concept_doc": "01_CONCEPTS/scale-relative-universal-model.md (CONC-SCL-001)",
        "spec": "SPEC-EVAL-001 v1.0.0",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "best_cs17_portfolio": best_cs17,
        "best_cs17_calmar": best_rm["mtm_calmar"],
        "best_cs17_b26_calmar": best_rm["b26_oos"]["calmar"],
        "cs14_p1_calmar": raw_metrics["CS14_P1_Base"]["mtm_calmar"],
        "cs14_p1_b26_calmar": raw_metrics["CS14_P1_Base"]["b26_oos"]["calmar"],
        "cs14_p2_calmar": raw_metrics["CS14_P2_Base"]["mtm_calmar"],
        "cs14_p2_b26_calmar": raw_metrics["CS14_P2_Base"]["b26_oos"]["calmar"],
        "total_trades": int(best_rm["full_40bps"]["n"]),
        "friction_cost_applied": float(FEE_40),
        "gross_mean_return": round(float(best_rm["full_40bps"]["gross_tot"] / max(best_rm["full_40bps"]["n"], 1) / 100.0), 6),
        "net_mean_return": round(float(best_rm["full_40bps"]["tot"] / max(best_rm["full_40bps"]["n"], 1) / 100.0), 6),
        "win_rate": round(float(best_rm["full_40bps"]["wr"]) / 100.0, 4),
        "profit_factor": float(best_rm["full_40bps"]["pf"]),
        "max_drawdown": round(abs(float(best_rm["mtm_mdd"])) / 100.0, 4),
        "max_1m_mtm_align_err": max(m["align_err"] for m in raw_metrics.values()),
        "plateau_beats_p2_b26_count": plat_b26,
        "plateau_beats_p2_full_count": plat_full,
        "plateau_tightens_mdd_count": plat_mdd,
        "plateau_total_cells": len(plateau_rows),
        "invariants": invariants,
        "band_correlations_4h_b26": band_corr,
        "mor212_conditional_diagnostics": mor_diag,
        "block_bounds": block_bounds,
        "plateau_4x4": plateau_rows,
        "strategies": raw_metrics,
        "runtime_sec": round(time.time() - t_all, 1),
    }
    clean_payload = _clean_json(payload)
    (EXP_DIR / "metrics.json").write_text(json.dumps(clean_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] CS-17 complete in {time.time() - t_all:.1f}s -> {EXP_DIR / 'metrics.json'}")
    print(f"Best CS-17: {best_cs17} | Calmar={best_rm['mtm_calmar']} B26Cal={best_rm['b26_oos']['calmar']} | Plateau B26={plat_b26}/{len(plateau_rows)}, Full={plat_full}/{len(plateau_rows)}, MDD={plat_mdd}/{len(plateau_rows)}")


if __name__ == "__main__":
    main()
