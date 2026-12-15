#!/usr/bin/env python3
"""CS-16 (#212): Universal Scale-Relative Spectrum Portfolio Integration (CONC-SCL-001 vs CS-14) & Blind MOR.

Integrates strictly causal quarterly-expanding pooled `CONC-SCL-001` universal OOS
signals aggregated over the non-fractal executable band `k in {4, 5, 6, 7, 8}` (`34h..233h`):
  - Track A (Clean Replacement): replace legacy 4H fixed-32f (`z_i3_hold`, `z_i4_*`, `z_i5_eff`)
    in `CS14_P1 / CS14_P2` with universal executable-band causal z-scores (`Y_I5_macro_trend`
    replacing drifting `Y_I5_eff_ratio`).
  - Track B (Complementary Soft Spectrum Overlay): add continuous bounded soft modulation
    (`u_z_s4_turb` damper, `u_z_i3_hold` quality scaling, `R3 u_z_s1_trend` boost) onto `CS14_P1/P2`.
  - Track C (50/50 Orthogonal Hybrid): `0.5 * fixed32_z + 0.5 * univ_z` ensemble.

Verifies exact 1m MTM (`40bps` & `60bps`), Full `B1..B6` & Post-Bubble `B2..B6` (`SPEC-EVAL-001`),
`4x4` geometric sensitivity plateau, `0.0` causality shock, exact dual log-inversion symmetry,
and generates the 10-case Blind MOR suite strictly restricted to Discovery (`< 2025-05-01`).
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
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
PLOTS_DIR = EXP_DIR / "plots"
REVIEW_DIR = EXP_DIR / "review"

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


exp171 = _load_mod("exp171_cs16", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp173 = _load_mod("exp173_cs16", "03_KNOWLEDGE/experiments/173-cs03-pyramid-convolution-and-core-evolution/run.py")
exp181 = _load_mod("exp181_cs16", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs16", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs16", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs16", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs16", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp200 = _load_mod("exp200_cs16", "03_KNOWLEDGE/experiments/200-cs14-parent-tide-structural-exit/run.py")
mor_tool = _load_mod("mor_tool_cs16", "tools/missed_opportunity_review.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)
EXEC_BAND_KS: tuple[int, ...] = (4, 5, 6, 7, 8)  # 34h..233h (>=8x friction boundary)
UNIV_TARGETS: tuple[str, ...] = (
    "Y_I2_log_rv",
    "Y_I3_lvl_hold",
    "Y_I4_rev_near",
    "Y_I4_exhaust",
    "Y_I5_macro_trend",
)

load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
to_unix_sec = exp171.to_unix_sec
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


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 30:
        return float("nan")
    xs, ys = x[m], y[m]
    if np.std(xs) <= 1e-12 or np.std(ys) <= 1e-12:
        return float("nan")
    val = float(spearmanr(xs, ys).statistic)
    return val if math.isfinite(val) else float("nan")


def _mean_cols_nan(arrs: list[np.ndarray]) -> np.ndarray:
    mat = np.column_stack(arrs)
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    return np.where(cnt > 0, np.sum(np.where(fin, mat, 0.0), axis=1) / np.maximum(cnt, 1), np.nan)


# ==============================================================================
# SECTION 1: STRICTLY CAUSAL QUARTERLY UNIVERSAL SPECTRUM (1H)
# ==============================================================================

def build_causal_universal_spectrum_1h(
    df_1h: pd.DataFrame,
    exec_ks: tuple[int, ...] = EXEC_BAND_KS,
    min_bar_1h: int = 2880,
    step_1h: int = 2160,
    welford_min_samples: int = 720,
    clip_abs: float = 3.0,
) -> dict[str, Any]:
    """Compute strictly causal quarterly-expanding pooled CONC-SCL-001 signals on 1H."""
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
            test_ks=exec_ks,
            fold_bounds=q_bounds,
            scale_reg_by_pool=True,
        )

    sit_by_k: dict[int, dict[str, np.ndarray]] = {}
    tgt_stacks: dict[str, list[np.ndarray]] = {t: [] for t in UNIV_TARGETS}
    state_stacks: dict[str, list[np.ndarray]] = {nm: [] for nm in FIVE_STATE_NAMES}
    for k in exec_ks:
        S_k = DEFAULT_SCALE_LADDER[k]
        sig_k = ladder["scales"][S_k]["sigma"]
        preds_k = {t: pooled_audits[t]["per_scale"][k]["oos_preds"] for t in UNIV_TARGETS}
        sit_k = classify_scale_k_situation(
            stencils[k],
            preds_k,
            sig_k,
            friction_cost=FEE_40,
            min_friction_margin=FRICTION_MIN_MARGIN,
        )
        sit_by_k[k] = sit_k
        for t in UNIV_TARGETS:
            tgt_stacks[t].append(preds_k[t])
        for nm in FIVE_STATE_NAMES:
            state_stacks[nm].append(sit_k[nm])

    spec_i2_rv = _mean_cols_nan(tgt_stacks["Y_I2_log_rv"])
    spec_i3_hold = _mean_cols_nan(tgt_stacks["Y_I3_lvl_hold"])
    spec_i4_rev = _mean_cols_nan(tgt_stacks["Y_I4_rev_near"])
    spec_i4_exh = _mean_cols_nan(tgt_stacks["Y_I4_exhaust"])
    spec_i5_trnd = _mean_cols_nan(tgt_stacks["Y_I5_macro_trend"])
    spec_s1 = _mean_cols_nan(state_stacks["S1_Trend"])
    spec_s2 = _mean_cols_nan(state_stacks["S2_MacroBox"])
    spec_s3 = _mean_cols_nan(state_stacks["S3_Exhaust"])
    spec_s4 = _mean_cols_nan(state_stacks["S4_Turbulence"])
    spec_s5 = _mean_cols_nan(state_stacks["S5_CounterTide"])

    u_z_i2_rv = exp192._expanding_causal_z(spec_i2_rv, min_samples=welford_min_samples, clip_abs=clip_abs)
    u_z_i3_hold = exp192._expanding_causal_z(spec_i3_hold, min_samples=welford_min_samples, clip_abs=clip_abs)
    u_z_i4_rev = exp192._expanding_causal_z(spec_i4_rev, min_samples=welford_min_samples, clip_abs=clip_abs)
    u_z_i4_exh = exp192._expanding_causal_z(spec_i4_exh, min_samples=welford_min_samples, clip_abs=clip_abs)
    u_z_i5_trnd = exp192._expanding_causal_z(spec_i5_trnd, min_samples=welford_min_samples, clip_abs=clip_abs)
    u_z_i4_haz = np.clip(0.5 * u_z_i4_rev + 0.5 * u_z_i4_exh, -clip_abs, clip_abs)
    u_z_s1_trend = exp192._expanding_causal_z(spec_s1, min_samples=welford_min_samples, clip_abs=clip_abs)
    u_z_s4_turb = exp192._expanding_causal_z(spec_s4, min_samples=welford_min_samples, clip_abs=clip_abs)

    return {
        "ladder": ladder,
        "stencils": stencils,
        "targets": targets,
        "q_bounds": q_bounds,
        "pooled_audits": pooled_audits,
        "spec_i2_log_rv": spec_i2_rv,
        "spec_i3_hold": spec_i3_hold,
        "spec_i4_rev": spec_i4_rev,
        "spec_i4_exhaust": spec_i4_exh,
        "spec_i5_trnd": spec_i5_trnd,
        "spec_S1_Trend": spec_s1,
        "spec_S2_MacroBox": spec_s2,
        "spec_S3_Exhaust": spec_s3,
        "spec_S4_Turbulence": spec_s4,
        "spec_S5_CounterTide": spec_s5,
        "u_z_i2_rv": u_z_i2_rv,
        "u_z_i3_hold": u_z_i3_hold,
        "u_z_i4_rev": u_z_i4_rev,
        "u_z_i4_exh": u_z_i4_exh,
        "u_z_i4_haz": u_z_i4_haz,
        "u_z_i5_trnd": u_z_i5_trnd,
        "u_z_s1_trend": u_z_s1_trend,
        "u_z_s4_turb": u_z_s4_turb,
    }


def _compute_signal_diagnostics(
    df_1h: pd.DataFrame,
    base_ctx: dict[str, Any],
    ideal_sig: dict[str, np.ndarray],
    univ_sig: dict[str, Any],
) -> dict[str, Any]:
    """Check Pooled vs LOSO OOS parity on B2..B6 and correlation vs legacy 4H fixed-32f."""
    idx_1h = pd.DatetimeIndex(df_1h.index)
    b26_bounds: list[tuple[int, int]] = []
    for _, s_str, e_str in WF_DEV_BLOCKS[1:]:
        s_ts = pd.Timestamp(f"{s_str} 00:00:00+00:00")
        e_ts = pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1)
        b26_bounds.append((int(np.searchsorted(idx_1h, s_ts, side="left")), int(np.searchsorted(idx_1h, e_ts, side="left"))))

    stencils, targets = univ_sig["stencils"], univ_sig["targets"]
    b2_idx = int(b26_bounds[0][0])

    # Pooled vs LOSO parity across core targets on B2..B6 executable band
    pooled_vs_loso: dict[str, Any] = {}
    for tgt in ("Y_I3_lvl_hold", "Y_I4_exhaust", "Y_I5_macro_trend"):
        aud_loso = run_universal_cross_scale_audit(
            stencils, targets, tgt, mode="loso", test_ks=EXEC_BAND_KS, fold_bounds=b26_bounds, scale_reg_by_pool=True
        )
        aud_pool = run_universal_cross_scale_audit(
            stencils, targets, tgt, mode="pooled", train_ks=DEFAULT_FOCAL_INDICES, test_ks=EXEC_BAND_KS, fold_bounds=b26_bounds, scale_reg_by_pool=True
        )
        loso_band = _mean_cols_nan([aud_loso["per_scale"][k]["oos_preds"] for k in EXEC_BAND_KS])
        pool_band = _mean_cols_nan([aud_pool["per_scale"][k]["oos_preds"] for k in EXEC_BAND_KS])
        r_b26 = _safe_pearson(loso_band[b2_idx:], pool_band[b2_idx:])
        rho_b26 = _safe_spearman(loso_band[b2_idx:], pool_band[b2_idx:])
        pooled_vs_loso[tgt] = {
            "loso_mean_ic": round(float(aud_loso["summary"]["mean_ic"]), 5),
            "pooled_mean_ic": round(float(aud_pool["summary"]["mean_ic"]), 5),
            "loso_mean_auroc": round(float(aud_loso["summary"]["mean_auroc"]), 5),
            "pooled_mean_auroc": round(float(aud_pool["summary"]["mean_auroc"]), 5),
            "b26_band_pearson_r": round(r_b26, 5) if np.isfinite(r_b26) else None,
            "b26_band_spearman_rho": round(rho_b26, 5) if np.isfinite(rho_b26) else None,
        }

    # Causal correlation matrix at closed 4H timestamps (B2..B6) vs legacy 4H fixed-32f
    ts_1h_close = base_ctx["ts_1h_close"]
    ts_4h_close = base_ctx["ts_4h_close"]
    b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())
    h1_at_4h = np.searchsorted(ts_1h_close, ts_4h_close, side="right") - 1
    m4_ok = (ts_4h_close >= b2_sec) & (h1_at_4h >= 0)

    u_map = {
        "u_z_i3_hold": univ_sig["u_z_i3_hold"][np.maximum(h1_at_4h, 0)],
        "u_z_i4_rev": univ_sig["u_z_i4_rev"][np.maximum(h1_at_4h, 0)],
        "u_z_i4_exh": univ_sig["u_z_i4_exh"][np.maximum(h1_at_4h, 0)],
        "u_z_i4_haz": univ_sig["u_z_i4_haz"][np.maximum(h1_at_4h, 0)],
        "u_z_i5_trnd": univ_sig["u_z_i5_trnd"][np.maximum(h1_at_4h, 0)],
        "u_z_s1_trend": univ_sig["u_z_s1_trend"][np.maximum(h1_at_4h, 0)],
        "u_z_s4_turb": univ_sig["u_z_s4_turb"][np.maximum(h1_at_4h, 0)],
    }
    f_map = {
        "f_z_i3_hold": ideal_sig["z_i3_hold"],
        "f_z_i4_rev": ideal_sig["z_i4_rev"],
        "f_z_i4_exh": ideal_sig["z_i4_exhaust"],
        "f_z_i4_haz": ideal_sig["z_i4_haz"],
        "f_z_i5_eff": ideal_sig["z_i5_eff"],
    }
    corr_matrix: dict[str, dict[str, float | None]] = {}
    for uk, uv in u_map.items():
        corr_matrix[uk] = {}
        for fk, fv in f_map.items():
            rv = _safe_pearson(uv[m4_ok], fv[m4_ok])
            corr_matrix[uk][fk] = round(rv, 4) if np.isfinite(rv) else None

    return {"pooled_vs_loso_b26": pooled_vs_loso, "univ_vs_fixed32_corr_4h_b26": corr_matrix}


# ==============================================================================
# SECTION 2: PORTFOLIO SUITE (BASELINES + TRACK A + TRACK B + TRACK C + 4x4)
# ==============================================================================

def _lookup_causal(ts_close: np.ndarray, arr: np.ndarray, ref_sec: int) -> float:
    idx = int(np.searchsorted(ts_close, ref_sec, side="right")) - 1
    if idx < 0:
        return 0.0
    val = float(arr[idx])
    return val if math.isfinite(val) else 0.0


def run_cs16_suite(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_plateau: bool = False,
    precomputed_univ: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all CS-16 strategies cleanly with ZERO SA_1DShield and ZERO 4h_sa_flip."""
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wall_sig = exp194.compute_scalefree_opposing_wall(sf_ctx["lc_1h"], sf_ctx["atr_1h"])
    univ_sig = precomputed_univ if precomputed_univ is not None else build_causal_universal_spectrum_1h(df_1h)

    slp_cont_1d = base_ctx["pyr_1d"]["channels"]["slope_mid"]["continuum"]
    pos_cont_1d = base_ctx["pyr_1d"]["channels"]["pos"]["continuum"]
    macro_chop = exp196.compute_scalefree_macro_chop_1d(df_1d, slp_cont_1d)

    ts_1m_sec = base_ctx["ts_1m_sec"]
    o_1m = base_ctx["o_1m"]
    lh_1m = base_ctx["lh_1m"]
    ll_1m = base_ctx["ll_1m"]
    ts_1h_close = base_ctx["ts_1h_close"]
    ts_4h_close = base_ctx["ts_4h_close"]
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

    uz_i3 = univ_sig["u_z_i3_hold"]
    uz_i4_rev = univ_sig["u_z_i4_rev"]
    uz_i4_exh = univ_sig["u_z_i4_exh"]
    uz_i4_haz = univ_sig["u_z_i4_haz"]
    uz_i5_trnd = univ_sig["u_z_i5_trnd"]
    uz_s1_trnd = univ_sig["u_z_s1_trend"]
    uz_s4_turb = univ_sig["u_z_s4_turb"]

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

    def _r3_weight_univ(h1_idx: int, h4_ent: int, _d: int) -> float:
        w0 = float(np.clip(1.0 + 0.25 * float(uz_i3[h1_idx]) - 0.30 * float(uz_i4_rev[h1_idx]), 0.40, 1.40))
        mc = float(np.clip(1.0 + 0.30 * min(0.0, float(uz_i5_trnd[h1_idx])), 0.40, 1.00))
        return float(np.clip(w0 * mc, 0.30, 1.40))

    def _r3_trail_univ(h4p: int, _mfe: float) -> float:
        if h4p < 0:
            return 6.0
        t_sec = int(ts_4h_close[h4p])
        if _lookup_causal(ts_1h_close, uz_i4_rev, t_sec) > 0.75 or _lookup_causal(ts_1h_close, uz_i4_exh, t_sec) > 1.0:
            return 3.5
        return 6.0

    def _r3_weight_hybrid5050(h1_idx: int, h4_ent: int, _d: int) -> float:
        zi3 = 0.5 * float(fz_i3[h4_ent]) + 0.5 * float(uz_i3[h1_idx])
        zi4r = 0.5 * float(fz_i4_rev[h4_ent]) + 0.5 * float(uz_i4_rev[h1_idx])
        zi5 = 0.5 * float(fz_i5_eff[h4_ent]) + 0.5 * float(uz_i5_trnd[h1_idx])
        w0 = float(np.clip(1.0 + 0.25 * zi3 - 0.30 * zi4r, 0.40, 1.40))
        mc = float(np.clip(1.0 + 0.30 * min(0.0, zi5), 0.40, 1.00))
        return float(np.clip(w0 * mc, 0.30, 1.40))

    def _r3_trail_hybrid5050(h4p: int, _mfe: float) -> float:
        if h4p < 0:
            return 6.0
        t_sec = int(ts_4h_close[h4p])
        r_v = 0.5 * float(fz_i4_rev[h4p]) + 0.5 * _lookup_causal(ts_1h_close, uz_i4_rev, t_sec)
        e_v = 0.5 * float(fz_i4_exh[h4p]) + 0.5 * _lookup_causal(ts_1h_close, uz_i4_exh, t_sec)
        return 3.5 if (r_v > 0.75 or e_v > 1.0) else 6.0

    def _scale_1d_fixed_mc(tr_base: list[dict[str, Any]]) -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            h4i = int(np.searchsorted(ts_4h_close, es, side="right")) - 1
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, float(fz_i4_haz[h4i]))) * (1.0 + 0.20 * float(fz_i5_eff[h4i])), 0.45, 1.25)) if h4i >= 0 else 1.0
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            m_mc = float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
            return m_info * m_mc
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _scale_1d_univ_mc(tr_base: list[dict[str, Any]]) -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            uh = _lookup_causal(ts_1h_close, uz_i4_haz, es)
            ut = _lookup_causal(ts_1h_close, uz_i5_trnd, es)
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, uh)) * (1.0 + 0.20 * ut), 0.45, 1.25))
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            m_mc = float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
            return m_info * m_mc
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _scale_1d_hybrid_mc(tr_base: list[dict[str, Any]]) -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            h4i = int(np.searchsorted(ts_4h_close, es, side="right")) - 1
            fh = float(fz_i4_haz[h4i]) if h4i >= 0 else 0.0
            fe = float(fz_i5_eff[h4i]) if h4i >= 0 else 0.0
            hz = 0.5 * fh + 0.5 * _lookup_causal(ts_1h_close, uz_i4_haz, es)
            tz = 0.5 * fe + 0.5 * _lookup_causal(ts_1h_close, uz_i5_trnd, es)
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, hz)) * (1.0 + 0.20 * tz), 0.45, 1.25))
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            m_mc = float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
            return m_info * m_mc
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _apply_soft_overlay(
        tr_list: list[dict[str, Any]],
        beta_turb: float,
        beta_i3: float,
        beta_s1: float,
    ) -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            tb = _lookup_causal(ts_1h_close, uz_s4_turb, es)
            h3 = _lookup_causal(ts_1h_close, uz_i3, es)
            s1 = _lookup_causal(ts_1h_close, uz_s1_trnd, es)
            m_t = 1.0 - float(beta_turb) * max(0.0, tb)
            m_3 = 1.0 + float(beta_i3) * h3
            m_1 = 1.0 + float(beta_s1) * s1
            return float(np.clip(m_t * m_3 * m_1, 0.45, 1.35))
        return exp196.scale_trades_by_entry_sec(tr_list, _fn)

    # 1D sleepers across modes
    tr_c1_mc = _scale_1d_fixed_mc(tr_c1)
    tr_s1_mc = _scale_1d_fixed_mc(tr_s1)
    tr_c1_umc = _scale_1d_univ_mc(tr_c1)
    tr_s1_umc = _scale_1d_univ_mc(tr_s1)
    tr_c1_hmc = _scale_1d_hybrid_mc(tr_c1)
    tr_s1_hmc = _scale_1d_hybrid_mc(tr_s1)

    # CS-14 Exact Baselines (P1 & P2)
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

    # Track A: Clean Universal Replacement (ZERO fixed-4H 32f)
    tr_a1_r3, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=_r3_weight_univ, k_chand_fn=_r3_trail_univ,
        use_sa_flip=False, l_swing_buf_atr=1.0, tide_cond="slp", curv_mode="all", curv_roll_k=3.5,
    )
    tr_a2_r3, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=_r3_weight_univ, k_chand_fn=_r3_trail_univ,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_a3_p1 = exp181._combine_weighted_sleeves([("C1_UMC", tr_c1_umc, 0.40), ("S1_UMC", tr_s1_umc, 0.35), ("A1_R3", tr_a1_r3, 0.25)])
    tr_a4_p2 = exp181._combine_weighted_sleeves([("C1_UMC", tr_c1_umc, 0.40), ("S1_UMC", tr_s1_umc, 0.35), ("A2_R3", tr_a2_r3, 0.25)])

    # Track B: Complementary Universal Soft Spectrum Overlay on CS14_P1 / P2
    tr_b1_p2 = exp181._combine_weighted_sleeves([
        ("C1_Turb", _apply_soft_overlay(tr_c1_mc, 0.20, 0.0, 0.0), 0.40),
        ("S1_Turb", _apply_soft_overlay(tr_s1_mc, 0.20, 0.0, 0.0), 0.35),
        ("R3_Turb", _apply_soft_overlay(tr_r3_p2, 0.20, 0.0, 0.0), 0.25),
    ])
    tr_b2_p2 = exp181._combine_weighted_sleeves([
        ("C1_I3", _apply_soft_overlay(tr_c1_mc, 0.0, 0.15, 0.0), 0.40),
        ("S1_I3", _apply_soft_overlay(tr_s1_mc, 0.0, 0.15, 0.0), 0.35),
        ("R3_I3", _apply_soft_overlay(tr_r3_p2, 0.0, 0.15, 0.0), 0.25),
    ])
    tr_b3_r3 = _apply_soft_overlay(tr_r3_p2, 0.18, 0.12, 0.12)
    tr_b3_p2 = exp181._combine_weighted_sleeves([
        ("C1_Soft", _apply_soft_overlay(tr_c1_mc, 0.18, 0.12, 0.0), 0.40),
        ("S1_Soft", _apply_soft_overlay(tr_s1_mc, 0.18, 0.12, 0.0), 0.35),
        ("R3_Soft", tr_b3_r3, 0.25),
    ])
    tr_b4_p1 = exp181._combine_weighted_sleeves([
        ("C1_Soft", _apply_soft_overlay(tr_c1_mc, 0.18, 0.12, 0.0), 0.40),
        ("S1_Soft", _apply_soft_overlay(tr_s1_mc, 0.18, 0.12, 0.0), 0.35),
        ("R3_Soft", _apply_soft_overlay(tr_r3_p1, 0.18, 0.12, 0.12), 0.25),
    ])

    # Track C: 50/50 Orthogonal Hybrid (Fixed-32f + Universal)
    tr_c1_r3, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=_r3_weight_hybrid5050, k_chand_fn=_r3_trail_hybrid5050,
        use_sa_flip=False, l_swing_buf_atr=1.0, tide_cond="slp", curv_mode="all", curv_roll_k=3.5,
    )
    tr_c2_r3, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=_r3_weight_hybrid5050, k_chand_fn=_r3_trail_hybrid5050,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_c1_p1 = exp181._combine_weighted_sleeves([("C1_H", tr_c1_hmc, 0.40), ("S1_H", tr_s1_hmc, 0.35), ("R3_H1", tr_c1_r3, 0.25)])
    tr_c2_p2 = exp181._combine_weighted_sleeves([("C1_H", tr_c1_hmc, 0.40), ("S1_H", tr_s1_hmc, 0.35), ("R3_H2", tr_c2_r3, 0.25)])
    tr_c3_p2 = exp181._combine_weighted_sleeves([
        ("C1_HS", _apply_soft_overlay(tr_c1_hmc, 0.15, 0.0, 0.0), 0.40),
        ("S1_HS", _apply_soft_overlay(tr_s1_hmc, 0.15, 0.0, 0.0), 0.35),
        ("R3_HS", _apply_soft_overlay(tr_c2_r3, 0.15, 0.0, 0.10), 0.25),
    ])

    res: dict[str, list[dict[str, Any]]] = {
        "CS14_R3_P1_Base": tr_r3_p1,
        "CS14_R3_P2_Base": tr_r3_p2,
        "CS14_P1_Base": tr_cs14_p1,
        "CS14_P2_Base": tr_cs14_p2,
        "CS16_A1_R3_Univ_P1": tr_a1_r3,
        "CS16_A2_R3_Univ_P2": tr_a2_r3,
        "CS16_A3_P1_UnivFullReplace": tr_a3_p1,
        "CS16_A4_P2_UnivFullReplace": tr_a4_p2,
        "CS16_B1_P2_TurbDamper": tr_b1_p2,
        "CS16_B2_P2_I3HoldQuality": tr_b2_p2,
        "CS16_B3_P2_FullSpectrumSoft": tr_b3_p2,
        "CS16_B4_P1_FullSpectrumSoft": tr_b4_p1,
        "CS16_C1_P1_Hybrid5050": tr_c1_p1,
        "CS16_C2_P2_Hybrid5050": tr_c2_p2,
        "CS16_C3_P2_Hybrid5050_SpecSoft": tr_c3_p2,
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

        base_p2_stats = _grid_stats(tr_cs14_p2)
        for bt in (0.08, 0.14, 0.20, 0.26):
            for bi3 in (0.06, 0.12, 0.18, 0.24):
                tr_g = exp181._combine_weighted_sleeves([
                    ("C1_G", _apply_soft_overlay(tr_c1_mc, bt, bi3, 0.0), 0.40),
                    ("S1_G", _apply_soft_overlay(tr_s1_mc, bt, bi3, 0.0), 0.35),
                    ("R3_G", _apply_soft_overlay(tr_r3_p2, bt, bi3, 0.10), 0.25),
                ])
                gs = _grid_stats(tr_g)
                plateau_rows.append({
                    "beta_turb": bt,
                    "beta_i3": bi3,
                    "r3_beta_s1": 0.10,
                    **gs,
                    "beats_p2_b26_calmar": bool(gs["calmar_b26"] > base_p2_stats["calmar_b26"]),
                    "beats_p2_full_calmar": bool(gs["calmar"] > base_p2_stats["calmar"]),
                })

    return {
        "res": res,
        "base_ctx": base_ctx,
        "ideal_sig": ideal_sig,
        "univ_sig": univ_sig,
        "plateau": plateau_rows,
        "df_1d": df_1d,
    }


# ==============================================================================
# SECTION 3: HARD INVARIANT AUDITS (CAUSALITY SHOCK == 0.0 & DUAL LOG SYMMETRY)
# ==============================================================================

def run_cs16_invariants(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    base_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact 0.0 causality shock and < 1e-10 dual log-inversion symmetry end-to-end."""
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

    pert_bundle = run_cs16_suite(df_1h_p, df_1m_p, include_plateau=False)
    uz_keys = ("u_z_i2_rv", "u_z_i3_hold", "u_z_i4_rev", "u_z_i4_exh", "u_z_i4_haz", "u_z_i5_trnd", "u_z_s1_trend", "u_z_s4_turb")
    uz_caus_max = 0.0
    for uk in uz_keys:
        va = base_bundle["univ_sig"][uk][:t_cut_1h]
        vb = pert_bundle["univ_sig"][uk][:t_cut_1h]
        assert np.array_equal(np.isfinite(va), np.isfinite(vb)), f"NaN shift on {uk}"
        d = float(np.max(np.abs(va - vb)))
        uz_caus_max = max(uz_caus_max, d)
        assert d == 0.0, f"Causality leak on {uk}: {d}"

    base_res = base_bundle["res"]
    pert_res = pert_bundle["res"]
    strat_caus_max = 0.0
    for name in base_res:
        pre_a = [t for t in base_res[name] if t["exit_sec"] < t_cut_sec]
        pre_b = [t for t in pert_res[name] if t["exit_sec"] < t_cut_sec]
        assert len(pre_a) == len(pre_b), f"Causality count diff on {name}: {len(pre_a)} vs {len(pre_b)}"
        for ta, tb in zip(pre_a, pre_b):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] == tb["side"]
            diff = max(abs(ta["net_ret_40"] - tb["net_ret_40"]), abs(ta["weight"] - tb["weight"]), abs(ta["p_ent"] - tb["p_ent"]))
            strat_caus_max = max(strat_caus_max, diff)
            assert diff == 0.0, f"Strategy causality leak on {name}: {diff}"

    # 2) Exact Dual Log-Inversion Symmetry
    p0 = float(df_1h["close"].iloc[0])
    df_1h_inv = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_inv = invert_ohlc_log_dual(df_1m, p0=p0)
    inv_bundle = run_cs16_suite(df_1h_inv, df_1m_inv, include_plateau=False)

    uz_sym_max = 0.0
    for uk in uz_keys:
        va = base_bundle["univ_sig"][uk]
        vb = inv_bundle["univ_sig"][uk]
        assert np.array_equal(np.isfinite(va), np.isfinite(vb)), f"Dual NaN mismatch on {uk}"
        fin = np.isfinite(va)
        d = float(np.max(np.abs(va[fin] - vb[fin])))
        uz_sym_max = max(uz_sym_max, d)
        assert d < 1e-10, f"Dual sym error on {uk}: {d}"

    inv_res = inv_bundle["res"]
    sym_check_names = (
        "CS14_P2_Base",
        "CS16_A4_P2_UnivFullReplace",
        "CS16_B3_P2_FullSpectrumSoft",
        "CS16_C2_P2_Hybrid5050",
        "CS16_C3_P2_Hybrid5050_SpecSoft",
    )
    strat_sym: dict[str, Any] = {}
    for name in sym_check_names:
        ta_l, tb_l = base_res[name], inv_res[name]
        assert len(ta_l) == len(tb_l), f"Dual trade count mismatch on {name}: {len(ta_l)} vs {len(tb_l)}"
        mw, ml = 0.0, 0.0
        for ta, tb in zip(ta_l, tb_l):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] != tb["side"]
            mw = max(mw, abs(ta["weight"] - tb["weight"]))
            da = 1.0 if ta["side"] == "long" else -1.0
            db = 1.0 if tb["side"] == "long" else -1.0
            la = da * math.log(ta["p_ex"] / ta["p_ent"])
            lb = db * math.log(tb["p_ex"] / tb["p_ent"])
            ml = max(ml, abs(la - lb))
        assert mw < 1e-10 and ml < 1e-10, f"Dual parity fail on {name}: mw={mw}, ml={ml}"
        strat_sym[name] = {
            "n": len(ta_l),
            "max_weight_diff": round(mw, 14),
            "max_log_ret_diff": round(ml, 14),
            "exact_flip": True,
        }

    print(f"  [PASS] CS-16 Causality (< 2024-06-01): u_z={uz_caus_max:.1e}, strat={strat_caus_max:.1e}")
    print(f"  [PASS] CS-16 Dual Symmetry: u_z={uz_sym_max:.2e}, exact_flip 5/5 in {time.time() - t0:.1f}s")
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "u_z_causality_max_diff": uz_caus_max,
        "strategy_causality_max_diff": strat_caus_max,
        "u_z_dual_sym_max_err": uz_sym_max,
        "strategy_dual_symmetry": strat_sym,
        "all_invariants_passed": bool(uz_caus_max == 0.0 and strat_caus_max == 0.0 and uz_sym_max < 1e-10),
    }


# ==============================================================================
# SECTION 4: PLOTTING (3 DIAGNOSTIC FIGURES)
# ==============================================================================

def _plot_cs16_figures(
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    plateau_rows: list[dict[str, Any]],
    diag: dict[str, Any],
) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    dt_1m = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = np.arange(0, len(dt_1m), 60)
    if sl[-1] != len(dt_1m) - 1:
        sl = np.append(sl, len(dt_1m) - 1)
    dt_ds = dt_1m[sl]

    # --- Fig 1: Equity Curves + B1..B6 Block Heatmap ---
    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(21, 6.8), dpi=150)
    eq_cfg = [
        ("CS14_P1_Base", "CS14_P1 Base", "#7f7f7f", "--", 1.6),
        ("CS14_P2_Base", "CS14_P2 Base", "#1f77b4", "-", 2.0),
        ("CS16_A4_P2_UnivFullReplace", "A4 UnivFullReplace (P2)", "#ff7f0e", "-.", 1.9),
        ("CS16_B3_P2_FullSpectrumSoft", "B3 FullSpectrumSoft (P2)", "#2ca02c", "-", 2.1),
        ("CS16_C2_P2_Hybrid5050", "C2 Hybrid 50/50 (P2)", "#d62728", "-", 2.0),
        ("CS16_C3_P2_Hybrid5050_SpecSoft", "C3 Hybrid5050+SpecSoft", "#9467bd", ":", 2.0),
    ]
    for k, lb, col, ls, lw in eq_cfg:
        rm = raw_metrics[k]
        ax1a.plot(
            dt_ds, all_eq_1m[k][sl], color=col, ls=ls, lw=lw,
            label=f"{lb} (Cal {rm['mtm_calmar']:.2f}, B26 {rm['b26_oos']['calmar']:.2f}, DD {rm['mtm_mdd']:.1f}%)",
        )
    ax1a.axvline(pd.Timestamp("2022-01-01 00:00:00+00:00"), color="black", ls=":", lw=1.0)
    ax1a.set_ylabel("Cumulative 1m MTM Net (%)")
    ax1a.set_title("A. CS-16 Portfolio 1m MTM Equity: CS-14 Baselines vs Track A / B / C", fontweight="bold")
    ax1a.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.95, facecolor="white")
    ax1a.grid(alpha=0.25)

    blk_ids = [b[0] for b in WF_DEV_BLOCKS]
    blk_short = ["B1\nBull1", "B2\nBear1", "B3\nETF", "B4\nChop", "B5\nBull2", "B6\nBear2"]
    hm_keys = [
        ("CS14_P1 Base", "CS14_P1_Base"),
        ("CS14_P2 Base", "CS14_P2_Base"),
        ("A3 UnivReplace P1", "CS16_A3_P1_UnivFullReplace"),
        ("A4 UnivReplace P2", "CS16_A4_P2_UnivFullReplace"),
        ("B1 P2 TurbDamper", "CS16_B1_P2_TurbDamper"),
        ("B2 P2 I3Quality", "CS16_B2_P2_I3HoldQuality"),
        ("B3 P2 FullSpecSoft", "CS16_B3_P2_FullSpectrumSoft"),
        ("B4 P1 FullSpecSoft", "CS16_B4_P1_FullSpectrumSoft"),
        ("C2 P2 Hybrid5050", "CS16_C2_P2_Hybrid5050"),
        ("C3 P2 Hyb+SpecSoft", "CS16_C3_P2_Hybrid5050_SpecSoft"),
    ]
    mat_b = np.array([[raw_metrics[k]["blocks"][bid]["mtm_tot_40"] for bid in blk_ids] for _, k in hm_keys], dtype=float)
    im_b = ax1b.imshow(mat_b, cmap="RdYlGn", vmin=-20.0, vmax=80.0, aspect="auto")
    ax1b.grid(False)
    ax1b.set_xticks(range(len(blk_short)))
    ax1b.set_xticklabels(blk_short, fontsize=8.5)
    ax1b.set_yticks(range(len(hm_keys)))
    ax1b.set_yticklabels([lb for lb, _ in hm_keys], fontsize=8.0)
    for ri in range(len(hm_keys)):
        for ci in range(len(blk_ids)):
            v = mat_b[ri, ci]
            tc = "white" if (v < -10.0 or v > 65.0) else "black"
            ax1b.text(ci, ri, f"{v:+.1f}%", ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc)
    fig1.colorbar(im_b, ax=ax1b, shrink=0.84, pad=0.02, label="Block 40bps MTM Net (%)")
    ax1b.set_title("B. Purged WF Regime Block Consistency (B1..B6)", fontweight="bold")
    fig1.savefig(PLOTS_DIR / "obs_cs16_portfolio_equity_and_blocks.png", bbox_inches="tight")
    plt.close(fig1)

    # --- Fig 2: Track A/B/C Ablation Bar Chart + 4x4 Sensitivity Plateau ---
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(21, 6.8), dpi=150)
    bar_items = [
        ("CS14_P1\nBase", "CS14_P1_Base"),
        ("CS14_P2\nBase", "CS14_P2_Base"),
        ("A3 Univ\nP1", "CS16_A3_P1_UnivFullReplace"),
        ("A4 Univ\nP2", "CS16_A4_P2_UnivFullReplace"),
        ("B1 Turb\nDamper", "CS16_B1_P2_TurbDamper"),
        ("B2 I3\nQual", "CS16_B2_P2_I3HoldQuality"),
        ("B3 Spec\nSoft P2", "CS16_B3_P2_FullSpectrumSoft"),
        ("B4 Spec\nSoft P1", "CS16_B4_P1_FullSpectrumSoft"),
        ("C2 Hyb\n50/50", "CS16_C2_P2_Hybrid5050"),
        ("C3 Hyb+\nSoft", "CS16_C3_P2_Hybrid5050_SpecSoft"),
    ]
    xb = np.arange(len(bar_items))
    cal_full = [raw_metrics[k]["mtm_calmar"] for _, k in bar_items]
    cal_b26 = [raw_metrics[k]["b26_oos"]["calmar"] for _, k in bar_items]
    ax2a.bar(xb - 0.18, cal_full, width=0.36, color="#1f77b4", label="Full 75M Calmar (B1..B6)")
    ax2a.bar(xb + 0.18, cal_b26, width=0.36, color="#2ca02c", label="Post-Bubble OOS Calmar (B2..B6)")
    for i in range(len(bar_items)):
        ax2a.text(xb[i] - 0.18, cal_full[i] + 0.05, f"{cal_full[i]:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax2a.text(xb[i] + 0.18, cal_b26[i] + 0.05, f"{cal_b26[i]:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2a.axhline(raw_metrics["CS14_P2_Base"]["b26_oos"]["calmar"], color="#2ca02c", ls="--", lw=1.0, alpha=0.65)
    ax2a.axhline(raw_metrics["CS14_P2_Base"]["mtm_calmar"], color="#1f77b4", ls="--", lw=1.0, alpha=0.65)
    ax2a.set_xticks(xb)
    ax2a.set_xticklabels([lb for lb, _ in bar_items], fontsize=7.8)
    ax2a.set_ylim(0, max(max(cal_full), max(cal_b26)) + 0.65)
    ax2a.set_ylabel("1m MTM Calmar Ratio")
    ax2a.set_title("A. Full 75M vs Post-Bubble B2..B6 Calmar Across Tracks A, B, C", fontweight="bold")
    ax2a.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    ax2a.grid(axis="y", alpha=0.25)

    bt_vals = sorted(set(r["beta_turb"] for r in plateau_rows))
    bi_vals = sorted(set(r["beta_i3"] for r in plateau_rows))
    mat_b26 = np.zeros((len(bt_vals), len(bi_vals)))
    mat_full = np.zeros((len(bt_vals), len(bi_vals)))
    mat_mdd = np.zeros((len(bt_vals), len(bi_vals)))
    for r in plateau_rows:
        i = bt_vals.index(r["beta_turb"])
        j = bi_vals.index(r["beta_i3"])
        mat_b26[i, j] = r["calmar_b26"]
        mat_full[i, j] = r["calmar"]
        mat_mdd[i, j] = r["mdd"]
    im_p = ax2b.imshow(mat_b26, cmap="YlGn", aspect="auto")
    ax2b.grid(False)
    ax2b.set_xticks(range(len(bi_vals)))
    ax2b.set_xticklabels([f"beta_i3={v:.2f}" for v in bi_vals], fontsize=8.5)
    ax2b.set_yticks(range(len(bt_vals)))
    ax2b.set_yticklabels([f"beta_turb={v:.2f}" for v in bt_vals], fontsize=8.5)
    mid_v = float(np.min(mat_b26) + 0.58 * (np.max(mat_b26) - np.min(mat_b26)))
    for i in range(len(bt_vals)):
        for j in range(len(bi_vals)):
            tc = "white" if mat_b26[i, j] >= mid_v else "black"
            ax2b.text(j, i, f"B26 {mat_b26[i,j]:.2f}\nFull {mat_full[i,j]:.2f}\nDD {mat_mdd[i,j]:.1f}%", ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc)
    fig2.colorbar(im_p, ax=ax2b, shrink=0.84, pad=0.02, label="B2..B6 Calmar")
    ax2b.set_title("B. 4x4 Sensitivity Plateau (Track B Soft Spectrum on CS14_P2)", fontweight="bold")
    fig2.savefig(PLOTS_DIR / "obs_cs16_ablation_and_4x4_plateau.png", bbox_inches="tight")
    plt.close(fig2)

    # --- Fig 3: Correlation Matrix (Universal vs Fixed-32f) + Pooled vs LOSO Parity ---
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(17, 6.2), dpi=150)
    cmat_d = diag["univ_vs_fixed32_corr_4h_b26"]
    u_cols = list(cmat_d.keys())
    f_cols = list(next(iter(cmat_d.values())).keys())
    cmat = np.array([[float(cmat_d[u][f] or 0.0) for f in f_cols] for u in u_cols], dtype=float)
    im_c = ax3a.imshow(cmat, cmap="coolwarm", vmin=-0.8, vmax=0.8, aspect="auto")
    ax3a.grid(False)
    ax3a.set_xticks(range(len(f_cols)))
    ax3a.set_xticklabels(f_cols, fontsize=8.2, rotation=18)
    ax3a.set_yticks(range(len(u_cols)))
    ax3a.set_yticklabels(u_cols, fontsize=8.2)
    for i in range(len(u_cols)):
        for j in range(len(f_cols)):
            tc = "white" if abs(cmat[i, j]) > 0.48 else "black"
            ax3a.text(j, i, f"{cmat[i,j]:+.2f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color=tc)
    fig3.colorbar(im_c, ax=ax3a, shrink=0.84, pad=0.02, label="Pearson r (4H Closed B2..B6)")
    ax3a.set_title("A. Causal Orthogonal Structure: Universal (k4..8) vs Legacy Fixed-32f", fontweight="bold")

    pl = diag["pooled_vs_loso_b26"]
    p_tgts = list(pl.keys())
    xp = np.arange(len(p_tgts))
    v_loso_ic = [pl[t]["loso_mean_ic"] for t in p_tgts]
    v_pool_ic = [pl[t]["pooled_mean_ic"] for t in p_tgts]
    v_loso_auc = [pl[t]["loso_mean_auroc"] for t in p_tgts]
    v_pool_auc = [pl[t]["pooled_mean_auroc"] for t in p_tgts]
    ax3b.bar(xp - 0.16, v_loso_ic, width=0.30, color="#1f77b4", label="LOSO Mean IC (B2..B6)")
    ax3b.bar(xp + 0.16, v_pool_ic, width=0.30, color="#2ca02c", label="Pooled Mean IC (B2..B6)")
    for i, t in enumerate(p_tgts):
        r_par = pl[t]["b26_band_pearson_r"]
        ax3b.text(xp[i], max(v_loso_ic[i], v_pool_ic[i]) + 0.008, f"r={r_par:.3f}\nAUC {v_pool_auc[i]:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax3b.set_xticks(xp)
    ax3b.set_xticklabels(["I3_lvl_hold", "I4_exhaust", "I5_macro_trend"], fontsize=9.0)
    ax3b.set_ylim(0.0, max(max(v_loso_ic), max(v_pool_ic)) + 0.07)
    ax3b.set_ylabel("B2..B6 OOS Spearman IC")
    ax3b.set_title("B. Executable Band (k4..8) LOSO vs Pooled Universal Model Parity", fontweight="bold")
    ax3b.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white")
    ax3b.grid(axis="y", alpha=0.25)

    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs16_universal_vs_fixed32_and_invariants.png", bbox_inches="tight")
    plt.close(fig3)


def generate_mor_suite_for_cs16(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    target_trades: list[dict[str, Any]],
    signal_label: str,
) -> dict[str, Any]:
    """Generate 10-case blind Stage A / Stage B MOR suite strictly on Discovery (< 2025-05-01)."""
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    disc_end = pd.Timestamp("2025-04-30 23:59:59+00:00")
    df_1h_disc = df_1h.loc[:disc_end].copy()
    df_1m_disc = df_1m.loc[:disc_end].copy()
    assert df_1h_disc.index.max() < pd.Timestamp("2025-05-01 00:00:00+00:00")

    df_1h_feat = mor_tool.calculate_features_1h(df_1h_disc.copy())
    sig_mask = pd.Series(False, index=df_1h_feat.index)
    ts_1h_sec = to_unix_sec(pd.DatetimeIndex(df_1h_feat.index))
    disc_cut_sec = int((pd.Timestamp("2025-05-01 00:00:00+00:00") - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())
    for tr in target_trades:
        ent_s = int(tr["entry_sec"])
        if ent_s < disc_cut_sec:
            idx = int(np.searchsorted(ts_1h_sec, ent_s, side="right")) - 1
            if 0 <= idx < len(sig_mask):
                sig_mask.iloc[idx] = True

    cases = mor_tool.extract_mor_candidates(df_1h_feat, sig_mask, seed=42, mfe_th=4.0)
    cases_meta = []
    for c in cases:
        meta = mor_tool.render_case_charts(df_1h_feat, df_1m_disc, c, REVIEW_DIR, mvc_mask=sig_mask, signal_label=signal_label)
        cases_meta.append(meta)
    mor_tool.generate_review_documents(cases_meta, REVIEW_DIR, experiment_id="212", signal_label=signal_label)
    return {
        "n_discovery_1h_bars": int(len(df_1h_feat)),
        "n_signal_1h_bars": int(sig_mask.sum()),
        "n_mor_cases": int(len(cases_meta)),
        "signal_label": signal_label,
        "review_dir": str(REVIEW_DIR.relative_to(REPO_ROOT)),
    }


def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()
    exp171.assert_holdout_sealed(df_1h.index)
    exp171.assert_holdout_sealed(df_1m.index)
    assert str(df_1h.index.max()) < HOLDOUT_START

    print(f"[CS-16] Loaded sealed Dev universe 1H={len(df_1h):,} 1M={len(df_1m):,} (< {HOLDOUT_START})")
    bundle = run_cs16_suite(df_1h, df_1m, include_plateau=True)
    invariants = run_cs16_invariants(df_1h, df_1m, bundle)
    diag = _compute_signal_diagnostics(df_1h, bundle["base_ctx"], bundle["ideal_sig"], bundle["univ_sig"])

    res = bundle["res"]
    base_ctx = bundle["base_ctx"]
    plateau_rows = bundle["plateau"]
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
            "id": b_id,
            "start": s_str,
            "end": e_str,
            "s_sec": int((s_ts - epoch).total_seconds()),
            "e_sec": int((e_ts - epoch).total_seconds()),
            "btc_bh_pct": round(bh_pct, 2),
        })

    i_b2_1m = int(np.searchsorted(ts_1m_sec, block_bounds[1]["s_sec"], side="left"))
    btc_full_bh = round((float(df_1d["close"].iloc[-1]) - float(df_1d["open"].iloc[0])) / float(df_1d["open"].iloc[0]) * 100.0, 2)
    purge_sec = int(WF_DEFAULT_PURGE_HOURS) * 3600

    all_eq_1m: dict[str, np.ndarray] = {}
    all_daily_rets: dict[str, pd.Series] = {}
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
                "mtm_tot_40": mtm_blk_tot,
                "mtm_mdd": blk_mtm_mdd,
                "purged_n": sub_purg_40["n"],
                "purged_pf": sub_purg_40["pf"],
                "purged_tot_40": sub_purg_40["tot"],
            }

        pos_b26_blks = sum(1 for blk in block_bounds[1:] if blocks_out[blk["id"]]["mtm_tot_40"] > 0.0)
        pval = _stationary_bootstrap_pvalue(daily_r.to_numpy(dtype=float))
        all_eq_1m[name] = eq_1m
        all_daily_rets[name] = daily_r
        raw_metrics[name] = {
            "full_40bps": s40,
            "full_60bps": s60,
            "mtm_mdd": round(float(mtm_mdd), 2),
            "mtm_calmar": mtm_calmar,
            "peak_lev": round(float(peak_lev), 2),
            "b26_oos": {"tot40": tot_b26, "mdd": mdd_b26, "calmar": cal_b26, "pos_blocks": pos_b26_blks},
            "long_40bps": slg,
            "short_40bps": ssh,
            "pos_blocks_purged": pos_blocks_purged,
            "bootstrap_p": round(float(pval), 6),
            "align_err": float(align_err),
            "blocks": blocks_out,
        }

    p2_daily = all_daily_rets["CS14_P2_Base"]
    for nm, rm in raw_metrics.items():
        rm["corr_cs14_p2"] = round(float(all_daily_rets[nm].corr(p2_daily)), 4)

    _plot_cs16_figures(ts_1m_sec, all_eq_1m, raw_metrics, plateau_rows, diag)

    port_keys = [k for k in raw_metrics if k.startswith("CS16_") and "_R3_" not in k]
    best_cs16 = max(port_keys, key=lambda k: (raw_metrics[k]["b26_oos"]["calmar"], raw_metrics[k]["mtm_calmar"]))
    best_rm = raw_metrics[best_cs16]
    mor_info = generate_mor_suite_for_cs16(df_1h, df_1m, res[best_cs16], signal_label=best_cs16)

    plateau_pass_b26 = sum(1 for r in plateau_rows if r["beats_p2_b26_calmar"])
    plateau_pass_full = sum(1 for r in plateau_rows if r["beats_p2_full_calmar"])

    print(f"\n=== CS-16 (#212) SCORECARD (Full 75M B1..B6 + OOS B2..B6 | BTC B&H: {btc_full_bh:+.2f}%) ===")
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
        "issue": 212,
        "experiment_id": "CS-16",
        "concept_doc": "01_CONCEPTS/scale-relative-universal-model.md (CONC-SCL-001)",
        "spec": "SPEC-EVAL-001 v1.0.0",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "best_cs16_portfolio": best_cs16,
        "best_cs16_calmar": best_rm["mtm_calmar"],
        "best_cs16_b26_calmar": best_rm["b26_oos"]["calmar"],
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
        "plateau_beats_p2_b26_count": plateau_pass_b26,
        "plateau_beats_p2_full_count": plateau_pass_full,
        "plateau_total_cells": len(plateau_rows),
        "invariants": invariants,
        "signal_diagnostics": diag,
        "mor_suite": mor_info,
        "block_bounds": block_bounds,
        "plateau_4x4": plateau_rows,
        "strategies": raw_metrics,
        "runtime_sec": round(time.time() - t_all, 1),
    }
    clean_payload = _clean_json(payload)
    (EXP_DIR / "metrics.json").write_text(json.dumps(clean_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] CS-16 complete in {time.time() - t_all:.1f}s -> {EXP_DIR / 'metrics.json'}")
    print(f"Best CS-16: {best_cs16} | Calmar={best_rm['mtm_calmar']} B26Cal={best_rm['b26_oos']['calmar']} | Plateau B26={plateau_pass_b26}/{len(plateau_rows)}, Full={plateau_pass_full}/{len(plateau_rows)}")


if __name__ == "__main__":
    main()
