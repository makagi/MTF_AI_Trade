#!/usr/bin/env python3
"""CS-20 (#220): MOR-212-H2 Overextension/Fade, Future Intersection Urgency, S2_MacroBox & Y_I2_log_rv Audit.

Executes Candidate A across 4 pre-registered hypotheses on the strictly sealed BTCUSD Dev Universe (< 2026-04-01):
  - H1: Unverified F5/Odd operators `ix_cap_risk(d)` (future opposite-slope intersection urgency) and
        `mor_h2_overext(d)` (MOR-212-H2 directional ribbon overextension + boundary + 1m fade + flat macro).
  - H2: Pure scale-relative `S2_MacroBox` (`z_s2_box > 0`) as a zero-fixed-1D chop gate replacement.
  - H3: `Coil / S1_Trend` priority release of `MCGate` whipsaw damping on `CS19_T1d` (+ 4x4 grid).
  - H4: High-accuracy `Y_I2_log_rv` predicted volatility + `Y_I5_eff_ratio` trend efficiency sizing.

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


exp171 = _load_mod("exp171_cs20", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp173 = _load_mod("exp173_cs20", "03_KNOWLEDGE/experiments/173-cs03-pyramid-convolution-and-core-evolution/run.py")
exp181 = _load_mod("exp181_cs20", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs20", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs20", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs20", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs20", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp200 = _load_mod("exp200_cs20", "03_KNOWLEDGE/experiments/200-cs14-parent-tide-structural-exit/run.py")
exp214 = _load_mod("exp214_cs20", "03_KNOWLEDGE/experiments/214-cs17-sleeve-matched-scale-and-mor212-structure/run.py")
exp216 = _load_mod("exp216_cs20", "03_KNOWLEDGE/experiments/216-cs18-hocap-coil-frontier-and-universal-i4v2/run.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)
EXEC_BAND_KS: tuple[int, ...] = (4, 5, 6, 7, 8)
BAND_DEF: dict[str, tuple[int, ...]] = {
    "k45": (4, 5),
    "k78": (7, 8),
    "k48": (4, 5, 6, 7, 8),
}
UNIV_CS20_TARGETS: tuple[str, ...] = (
    "Y_I2_log_rv",
    "Y_I3_lvl_hold",
    "Y_I4_exhaust",
    "Y_I4_swing_rev",
    "Y_I4_whipsaw",
    "Y_I5_eff_ratio",
    "Y_I5_macro_trend",
)

load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
_sim_tsmom_with_overlay = exp173._sim_tsmom_with_overlay
_build_blend_trades = exp173._build_blend_trades
_safe_pearson = exp216._safe_pearson
_mean_cols_nan = exp216._mean_cols_nan
_lookup_causal = exp216._lookup_causal
_clean_json = exp216._clean_json


def _stencil_col(stencil: dict[str, Any], name: str, is_odd: bool = False) -> np.ndarray:
    names_key = "odd_names" if is_odd else "even_names"
    mat_key = "odd_mat" if is_odd else "even_mat"
    idx = stencil[names_key].index(name)
    return stencil[mat_key][:, idx]


def build_universal_cs20_1h(
    df_1h: pd.DataFrame,
    min_bar_1h: int = 2880,
    step_1h: int = 2160,
    welford_min_samples: int = 720,
    clip_abs: float = 3.0,
) -> dict[str, Any]:
    """Build causal pooled predictions (incl. Y_I2_log_rv & Y_I5_eff_ratio), S1..S5 situations & F5/Odd ops."""
    n_1h = len(df_1h)
    ladder = compute_scale_ladder_state(df_1h, ladder=DEFAULT_SCALE_LADDER, sigma_mode="covariant")
    stencils = {k: build_scale_relative_stencil(ladder, k) for k in DEFAULT_FOCAL_INDICES}
    targets = {k: build_scale_covariant_targets(df_1h, ladder, k) for k in DEFAULT_FOCAL_INDICES}
    q_bounds = [(b0, min(n_1h, b0 + step_1h)) for b0 in range(min_bar_1h, n_1h, step_1h)]

    pooled_audits: dict[str, dict[str, Any]] = {}
    for tgt_name in UNIV_CS20_TARGETS:
        pooled_audits[tgt_name] = run_universal_cross_scale_audit(
            stencils,
            targets,
            tgt_name,
            mode="pooled",
            train_ks=DEFAULT_FOCAL_INDICES,
            test_ks=EXEC_BAND_KS,
            fold_bounds=q_bounds,
            scale_reg_by_pool=True,
        )

    sit_by_k: dict[int, dict[str, np.ndarray]] = {}
    preds_by_k: dict[int, dict[str, np.ndarray]] = {}
    for k in EXEC_BAND_KS:
        S_k = DEFAULT_SCALE_LADDER[k]
        sig_k = ladder["scales"][S_k]["sigma"]
        pk = {t: pooled_audits[t]["per_scale"][k]["oos_preds"] for t in UNIV_CS20_TARGETS}
        preds_by_k[k] = pk
        sit_by_k[k] = classify_scale_k_situation(
            stencils[k],
            {
                "Y_I2_log_rv": pk["Y_I2_log_rv"],
                "Y_I3_lvl_hold": pk["Y_I3_lvl_hold"],
                "Y_I4_rev_near": pk["Y_I4_swing_rev"],
                "Y_I4_exhaust": pk["Y_I4_exhaust"],
                "Y_I5_eff_ratio": pk["Y_I5_eff_ratio"],
            },
            sig_k,
            friction_cost=FEE_40,
            min_friction_margin=FRICTION_MIN_MARGIN,
        )

    bands: dict[str, dict[str, np.ndarray]] = {}
    for b_name, ks in BAND_DEF.items():
        b_dict: dict[str, np.ndarray] = {}
        for src_map, key_pairs in (
            (
                preds_by_k,
                (
                    ("Y_I2_log_rv", "z_i2_rv"),
                    ("Y_I3_lvl_hold", "z_i3_hold"),
                    ("Y_I4_exhaust", "z_i4_exh"),
                    ("Y_I4_swing_rev", "z_i4_swrev"),
                    ("Y_I4_whipsaw", "z_i4_whipsaw"),
                    ("Y_I5_eff_ratio", "z_i5_eff"),
                    ("Y_I5_macro_trend", "z_i5_trnd"),
                ),
            ),
            (
                sit_by_k,
                (
                    ("S1_Trend", "z_s1_trend"),
                    ("S2_MacroBox", "z_s2_box"),
                    ("S3_Exhaust", "z_s3_exh"),
                    ("S4_Turbulence", "z_s4_turb"),
                    ("S5_CounterTide", "z_s5_cnt"),
                ),
            ),
        ):
            for src_key, z_key in key_pairs:
                raw_b = _mean_cols_nan([src_map[k][src_key] for k in ks])
                b_dict[z_key] = exp192._expanding_causal_z(raw_b, min_samples=welford_min_samples, clip_abs=clip_abs)
        b_dict["z_i4_haz_whip"] = np.clip(0.5 * b_dict["z_i4_whipsaw"] + 0.5 * b_dict["z_i4_exh"], -clip_abs, clip_abs)
        b_dict["z_i4_haz_swing"] = np.clip(0.5 * b_dict["z_i4_swrev"] + 0.5 * b_dict["z_i4_exh"], -clip_abs, clip_abs)
        bands[b_name] = b_dict

    return {"ladder": ladder, "stencils": stencils, "targets": targets, "bands": bands}


def compute_candidate_a_1h_ops(stencils: dict[int, dict[str, Any]]) -> dict[str, np.ndarray]:
    """Build strictly causal, dual-even relational F5 / Odd structural operators on 1H.

    - `ix_cap_risk_long/short`: opposite-slope adjacent intersection urgency * directional headroom proximity.
    - `rib_over_long/short`: directional ribbon overextension max(0, (d * asym - 0.75) / 1.50).
    - `bnd_top_long/short`: directional range-extreme proximity in [0, 1].
    - `flat_macro`: macro inefficiency / flat slope proxy in [0, 1].
    All operators are strictly invariant under dual log-inversion (`long <-> short`, `d -> -d`).
    """
    def _calc_ix(d_val: float) -> np.ndarray:
        cols = []
        for k in (4, 5, 6, 7):
            urg = _stencil_col(stencils[k], "band_ix_urgency", is_odd=False)
            room = d_val * _stencil_col(stencils[k], "band_ix_room_signed", is_odd=True)
            ok = np.isfinite(urg) & np.isfinite(room)
            in_zone = ok & (room >= -0.15) & (room <= 0.65)
            prox = np.where(in_zone, np.clip(1.0 - np.abs(room - 0.10) / 0.55, 0.0, 1.0), 0.0)
            cols.append(np.where(ok, np.clip(2.5 * urg * prox, 0.0, 1.0), 0.0))
        return np.mean(np.column_stack(cols), axis=1)

    def _calc_h2_components(d_val: float) -> tuple[np.ndarray, np.ndarray]:
        rib_cols, top_cols = [], []
        for k in (5, 6, 7):
            asym = d_val * _stencil_col(stencils[k], "band_ribbon_asym", is_odd=True)
            bias = d_val * _stencil_col(stencils[k], "band_bnd_bias", is_odd=True)
            rib_cols.append(np.where(np.isfinite(asym), np.clip((asym - 0.75) / 1.50, 0.0, 1.0), 0.0))
            top_cols.append(np.where(np.isfinite(bias), np.clip(0.5 * (1.0 - bias), 0.0, 1.0), 0.0))
        return np.mean(np.column_stack(rib_cols), axis=1), np.mean(np.column_stack(top_cols), axis=1)

    flat_cols = []
    for k in (5, 6, 7):
        ker = _stencil_col(stencils[k], "band_macro_ker", is_odd=False)
        flat_cols.append(np.where(np.isfinite(ker), np.clip((0.35 - ker) / 0.35, 0.0, 1.0), 0.0))

    rib_lg, top_lg = _calc_h2_components(1.0)
    rib_sh, top_sh = _calc_h2_components(-1.0)
    return {
        "ix_cap_risk_long": _calc_ix(1.0),
        "ix_cap_risk_short": _calc_ix(-1.0),
        "rib_over_long": rib_lg,
        "rib_over_short": rib_sh,
        "bnd_top_long": top_lg,
        "bnd_top_short": top_sh,
        "flat_macro": np.mean(np.column_stack(flat_cols), axis=1),
    }


def _causal_1m_fade_and_mor_h2(
    ts_1m_close: np.ndarray,
    lc_1m: np.ndarray,
    ts_1h_close: np.ndarray,
    atr20_1h: np.ndarray,
    ca_ops: dict[str, np.ndarray],
    es: int,
    d_val: int,
) -> float:
    """Compute strictly causal & dual-even MOR-212-H2 composite score in [0, 1] at entry_sec `es`."""
    h1_i = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
    if h1_i < 0:
        return 0.0
    rib = float(ca_ops["rib_over_long"][h1_i] if d_val == 1 else ca_ops["rib_over_short"][h1_i])
    if rib <= 1e-12:
        return 0.0
    top = float(ca_ops["bnd_top_long"][h1_i] if d_val == 1 else ca_ops["bnd_top_short"][h1_i])
    flt = float(ca_ops["flat_macro"][h1_i])
    atr_v = max(float(atr20_1h[h1_i]), 1e-8)

    m1_end = int(np.searchsorted(ts_1m_close, es, side="right")) - 1
    fade_1m = 0.0
    if m1_end >= 30 and np.isfinite(atr_v):
        ret_30 = float(lc_1m[m1_end] - lc_1m[m1_end - 30])
        fade_1m = float(np.clip((-float(d_val) * ret_30 / atr_v - 0.15) / 0.85, 0.0, 1.0))

    return float(np.clip(rib * (0.45 * top + 0.30 * fade_1m + 0.25 * flt), 0.0, 1.0))


def _evaluate_trade_separation(
    tr_list: list[dict[str, Any]],
    ts_1h_close: np.ndarray,
    ts_1m_close: np.ndarray,
    lc_1m: np.ndarray,
    atr20_1h: np.ndarray,
    ca_ops: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Audit standalone PF separation for ix_cap_risk >= 0.25 and mor_h2_overext >= 0.25."""
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())

    def _run_split(sub: list[dict[str, Any]]) -> dict[str, Any]:
        ix_lo, ix_hi, h2_lo, h2_hi = [], [], [], []
        for t in sub:
            d_val = 1 if t["side"] == "long" else -1
            es = int(t["entry_sec"])
            ix_v = _lookup_causal(ts_1h_close, ca_ops["ix_cap_risk_long"] if d_val == 1 else ca_ops["ix_cap_risk_short"], es)
            h2_v = _causal_1m_fade_and_mor_h2(ts_1m_close, lc_1m, ts_1h_close, atr20_1h, ca_ops, es, d_val)
            (ix_hi if ix_v >= 0.25 else ix_lo).append(t)
            (h2_hi if h2_v >= 0.25 else h2_lo).append(t)

        def _agg(lst: list[dict[str, Any]]) -> dict[str, Any]:
            if not lst:
                return {"n": 0, "wr": 0.0, "pf": 0.0, "tot40": 0.0, "mean_net40": 0.0}
            s = _summarize_subset(lst, use_60bps=False)
            return {
                "n": s["n"],
                "wr": s["wr"],
                "pf": s["pf"],
                "tot40": s["tot"],
                "mean_net40": round(s["tot"] / max(s["n"], 1), 4),
            }

        return {
            "ix_cap_lt_025": _agg(ix_lo),
            "ix_cap_ge_025": _agg(ix_hi),
            "mor_h2_lt_025": _agg(h2_lo),
            "mor_h2_ge_025": _agg(h2_hi),
        }

    return {
        "full": _run_split(tr_list),
        "b26": _run_split([t for t in tr_list if int(t["entry_sec"]) >= b2_sec]),
    }


def _compute_s2_regime_diag(
    df_1h: pd.DataFrame,
    ts_1h_close: np.ndarray,
    ts_1d_close: np.ndarray,
    b78: dict[str, np.ndarray],
    mc_z: np.ndarray,
) -> dict[str, Any]:
    """Compare B1..B6 firing rates and correlation of pure S2_MacroBox (z_s2_box) vs fixed-1D mc_z."""
    s2_arr = b78["z_s2_box"]
    s1_arr = b78["z_s1_trend"]
    i2_arr = b78["z_i2_rv"]
    i5e_arr = b78["z_i5_eff"]
    idx_mc = np.searchsorted(ts_1d_close, ts_1h_close, side="right") - 1
    mc_1h = np.where(idx_mc >= 0, mc_z[np.maximum(idx_mc, 0)], 0.0)
    mc_1h = np.where(np.isfinite(mc_1h), mc_1h, 0.0)

    blocks_out: dict[str, Any] = {}
    idx_1h = pd.DatetimeIndex(df_1h.index)
    for b_id, s_str, e_str in WF_DEV_BLOCKS:
        s_ts = pd.Timestamp(f"{s_str} 00:00:00+00:00")
        e_ts = pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1)
        m = (idx_1h >= s_ts) & (idx_1h < e_ts)
        blocks_out[b_id] = {
            "n_1h": int(np.sum(m)),
            "z_s2_box_mean": round(float(np.nanmean(s2_arr[m])), 4),
            "z_s2_box_pos_pct": round(float(np.mean((s2_arr[m] > 0.0)) * 100.0), 2),
            "mc_z_mean": round(float(np.mean(mc_1h[m])), 4),
            "mc_z_pos_pct": round(float(np.mean(mc_1h[m] > 0.0) * 100.0), 2),
            "z_s1_trend_mean": round(float(np.nanmean(s1_arr[m])), 4),
            "z_i2_rv_mean": round(float(np.nanmean(i2_arr[m])), 4),
            "z_i5_eff_mean": round(float(np.nanmean(i5e_arr[m])), 4),
        }

    corr_s2_mc = _safe_pearson(s2_arr, mc_1h)
    return {
        "corr_z_s2_box_vs_mc_z": round(float(corr_s2_mc), 4) if math.isfinite(corr_s2_mc) else None,
        "blocks": blocks_out,
    }


def _grid_stats(
    tr_l: list[dict[str, Any]],
    ts_1m_sec: np.ndarray,
    c_1m: np.ndarray,
    idx_1d: pd.DatetimeIndex,
    i_b2: int,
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
    b4_tot = round(float(daily_g.loc[WF_DEV_BLOCKS[3][1]:WF_DEV_BLOCKS[3][2]].sum()), 2)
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


def run_cs20_suite(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_diag_and_plateau: bool = False,
) -> dict[str, Any]:
    """Run all 16 CS-20 Candidate A strategies cleanly with ZERO SA_1DShield and ZERO 4h_sa_flip."""
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wall_sig = exp194.compute_scalefree_opposing_wall(sf_ctx["lc_1h"], sf_ctx["atr_1h"])
    univ_res = build_universal_cs20_1h(df_1h)
    ops = exp214.compute_mor212_structural_operators(univ_res["ladder"])
    ca_ops = compute_candidate_a_1h_ops(univ_res["stencils"])

    slp_cont_1d = base_ctx["pyr_1d"]["channels"]["slope_mid"]["continuum"]
    pos_cont_1d = base_ctx["pyr_1d"]["channels"]["pos"]["continuum"]
    macro_chop = exp196.compute_scalefree_macro_chop_1d(df_1d, slp_cont_1d)

    ts_1m_sec = base_ctx["ts_1m_sec"]
    ts_1m_close = ts_1m_sec + 60
    c_1m = df_1m["close"].to_numpy(dtype=float)
    lc_1m = np.log(c_1m)
    o_1m, lh_1m, ll_1m = base_ctx["o_1m"], base_ctx["lh_1m"], base_ctx["ll_1m"]
    ts_1h_close, ts_4h_close = base_ctx["ts_1h_close"], base_ctx["ts_4h_close"]
    ts_1d_close = sf_ctx["ts_1d_open"] + 86400
    atr20_1h = np.asarray(univ_res["ladder"]["atr20"], dtype=float)

    # Clean 1D sleepers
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

    def _scale_1d_v2_whip(tr_base: list[dict[str, Any]]) -> list[dict[str, Any]]:
        def _fn(es: int, _d: int) -> float:
            uh = _lookup_causal(ts_1h_close, b78["z_i4_haz_whip"], es)
            ut = _lookup_causal(ts_1h_close, b78["z_i5_trnd"], es)
            m_info = float(np.clip((1.0 - 0.25 * max(0.0, uh)) * (1.0 + 0.20 * ut), 0.45, 1.25))
            k1d = int(np.searchsorted(ts_1d_close, es, side="right")) - 1
            mv = float(mc_z[k1d]) if k1d >= 0 else 0.0
            return m_info * float(np.clip(1.0 - 0.25 * max(0.0, mv), 0.45, 1.00))
        return exp196.scale_trades_by_entry_sec(tr_base, _fn)

    def _apply_cs20_overlay(
        tr_list: list[dict[str, Any]],
        alpha_cap: float = 0.0,
        beta_coil: float = 0.0,
        beta_whip: float = 0.0,
        whip_gate: str = "mc_gate",
        lam_coil: float = 0.0,
        lam_s1: float = 0.0,
        eta_ix: float = 0.0,
        eta_h2: float = 0.0,
        eta_i2rv: float = 0.0,
        eta_i5eff: float = 0.0,
    ) -> list[dict[str, Any]]:
        def _fn(es: int, d_val: int) -> float:
            mult = 1.0
            coil_v = _lookup_causal(ts_1h_close, ops["coil_long"] if d_val == 1 else ops["coil_short"], es)
            if alpha_cap != 0.0:
                cap_arr = ops["ho_cap_risk_long"] if d_val == 1 else ops["ho_cap_risk_short"]
                mult *= max(0.35, 1.0 - float(alpha_cap) * _lookup_causal(ts_1h_close, cap_arr, es))
            if beta_coil != 0.0:
                mult *= (1.0 + float(beta_coil) * coil_v)
            if beta_whip != 0.0:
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
                if lam_coil != 0.0 or lam_s1 != 0.0:
                    s1v = _lookup_causal(ts_1h_close, b78["z_s1_trend"], es)
                    rel = float(np.clip(1.0 - float(lam_coil) * coil_v - float(lam_s1) * max(0.0, s1v), 0.0, 1.0))
                    eff_w *= rel
                mult *= max(0.65, 1.0 - float(beta_whip) * eff_w)
            if eta_ix != 0.0:
                ix_v = _lookup_causal(ts_1h_close, ca_ops["ix_cap_risk_long"] if d_val == 1 else ca_ops["ix_cap_risk_short"], es)
                mult *= max(0.45, 1.0 - float(eta_ix) * ix_v)
            if eta_h2 != 0.0:
                h2_v = _causal_1m_fade_and_mor_h2(ts_1m_close, lc_1m, ts_1h_close, atr20_1h, ca_ops, es, d_val)
                mult *= max(0.45, 1.0 - float(eta_h2) * h2_v)
            if eta_i2rv != 0.0 or eta_i5eff != 0.0:
                i2v = _lookup_causal(ts_1h_close, b78["z_i2_rv"], es)
                i5v = _lookup_causal(ts_1h_close, b78["z_i5_eff"], es)
                m_vol = float(np.clip(1.0 - float(eta_i2rv) * max(0.0, i2v) + float(eta_i5eff) * i5v, 0.55, 1.30))
                mult *= m_vol
            return float(np.clip(mult, 0.35, 1.40))
        return exp196.scale_trades_by_entry_sec(tr_list, _fn)

    def _combine(
        c1_tr, s1_tr, r3_tr,
        ac: float = 0.70, bc: float = 0.25,
        beta_whip_1d: float = 0.0, whip_gate: str = "mc_gate",
        lam_coil: float = 0.0, lam_s1: float = 0.0,
        eta_ix: float = 0.0, eta_h2: float = 0.0,
        eta_i2rv: float = 0.0, eta_i5eff: float = 0.0,
    ) -> list[dict[str, Any]]:
        return exp181._combine_weighted_sleeves([
            ("C1", _apply_cs20_overlay(c1_tr, ac, bc, beta_whip_1d, whip_gate, lam_coil, lam_s1, eta_ix, eta_h2, eta_i2rv, eta_i5eff), 0.40),
            ("S1", _apply_cs20_overlay(s1_tr, ac, bc, beta_whip_1d, whip_gate, lam_coil, lam_s1, eta_ix, eta_h2, eta_i2rv, eta_i5eff), 0.35),
            ("R3", _apply_cs20_overlay(r3_tr, ac, bc, 0.0, whip_gate, 0.0, 0.0, eta_ix, eta_h2, eta_i2rv, eta_i5eff), 0.25),
        ])

    tr_c1_mc, tr_s1_mc = _scale_1d_fixed_mc(tr_c1), _scale_1d_fixed_mc(tr_s1)
    tr_c1_v2w, tr_s1_v2w = _scale_1d_v2_whip(tr_c1), _scale_1d_v2_whip(tr_s1)

    tr_r3_p2, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=_r3_weight_fixed, k_chand_fn=_r3_trail_fixed,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    w_sw, k_sw = _make_r3_v2_swinghaz()
    tr_r3_v2s, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_sw, k_chand_fn=k_sw,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )

    res: dict[str, list[dict[str, Any]]] = {
        # Benchmarks
        "CS14_P2_Base": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, ac=0.0, bc=0.0),
        "CS18_A1_P2_HOCapSoft_Coil": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, ac=0.70, bc=0.25),
        "CS19_T1d_A1_Whip1D_MCGate": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, ac=0.70, bc=0.25, beta_whip_1d=0.20, whip_gate="mc_gate"),
        "CS19_P3_Pure_RoleMatch_CapCoil": _combine(tr_c1_v2w, tr_s1_v2w, tr_r3_v2s, ac=0.70, bc=0.25),
        # H1: Structural F5 / Odd operators (IxCap & MOR-212-H2 Overext+1mFade)
        "CS20_S1_A1_IxCapSoft": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, eta_ix=0.45),
        "CS20_S2_A1_MorH2OverextSoft": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, eta_h2=0.50),
        "CS20_S3_A1_IxCap_MorH2": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, eta_ix=0.35, eta_h2=0.40),
        "CS20_S4_PureP3_IxCap_MorH2": _combine(tr_c1_v2w, tr_s1_v2w, tr_r3_v2s, eta_ix=0.35, eta_h2=0.40),
        # H2: Scale-relative S2_MacroBox Chop Gate replacement
        "CS20_B1_A1_Whip1D_S2BoxGate": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.20, whip_gate="s2_gate"),
        "CS20_B2_PureP3_Whip1D_S2BoxGate": _combine(tr_c1_v2w, tr_s1_v2w, tr_r3_v2s, beta_whip_1d=0.20, whip_gate="s2_gate"),
        # H3: Coil / S1_Trend priority release of MCGate whipsaw damping
        "CS20_R1_T1d_CoilRelease": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.20, whip_gate="mc_gate", lam_coil=1.50),
        "CS20_R2_T1d_S1TrendRelease": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.20, whip_gate="mc_gate", lam_s1=0.80),
        "CS20_R3_T1d_CoilAndS1Release": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.20, whip_gate="mc_gate", lam_coil=1.20, lam_s1=0.60),
        # H4: Y_I2_log_rv Predicted-Vol & Y_I5_eff_ratio Efficiency Ratio
        "CS20_V1_A1_I2PredVol_I5Eff": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, eta_i2rv=0.15, eta_i5eff=0.12),
        "CS20_V2_PureP3_I2PredVol_I5Eff": _combine(tr_c1_v2w, tr_s1_v2w, tr_r3_v2s, eta_i2rv=0.15, eta_i5eff=0.12),
        "CS20_V3_T1d_CoilRel_I2RV_Struct": _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=0.20, whip_gate="mc_gate", lam_coil=1.50, eta_ix=0.35, eta_h2=0.40, eta_i2rv=0.15, eta_i5eff=0.12),
    }

    trade_sep_diag: dict[str, Any] = {}
    s2_regime_diag: dict[str, Any] = {}
    plateau_h3_4x4: list[dict[str, Any]] = []
    if include_diag_and_plateau:
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2 = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))

        trade_sep_diag = {
            "cs14_r3_p2_base": _evaluate_trade_separation(tr_r3_p2, ts_1h_close, ts_1m_close, lc_1m, atr20_1h, ca_ops),
            "cs14_p2_base": _evaluate_trade_separation(res["CS14_P2_Base"], ts_1h_close, ts_1m_close, lc_1m, atr20_1h, ca_ops),
        }
        s2_regime_diag = _compute_s2_regime_diag(df_1h, ts_1h_close, ts_1d_close, b78, mc_z)

        for lc_val in (0.0, 0.75, 1.50, 2.25):
            for bw_val in (0.10, 0.15, 0.20, 0.25):
                tr_g = _combine(tr_c1_mc, tr_s1_mc, tr_r3_p2, beta_whip_1d=bw_val, whip_gate="mc_gate", lam_coil=lc_val)
                gs = _grid_stats(tr_g, ts_1m_sec, c_1m, df_1d.index, i_b2)
                beats_p2 = bool(gs["calmar"] > 5.07 and gs["calmar_b26"] > 3.65)
                beats_a1 = bool(gs["calmar"] > 5.14 and gs["calmar_b26"] > 3.70)
                recovers = bool(gs["mtm_b1"] >= 88.0 and gs["calmar_b26"] >= 4.00)
                plateau_h3_4x4.append({
                    "lam_coil": lc_val,
                    "beta_whip_1d": bw_val,
                    **gs,
                    "beats_p2_both": beats_p2,
                    "beats_a1_both": beats_a1,
                    "recovers_b1_88_and_b26_400": recovers,
                })

    return {
        "res": res,
        "base_ctx": base_ctx,
        "univ_res": univ_res,
        "trade_sep_diag": trade_sep_diag,
        "s2_regime_diag": s2_regime_diag,
        "plateau_h3_4x4": plateau_h3_4x4,
        "df_1d": df_1d,
    }


def run_cs20_invariants(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    base_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact 0.0 causality shock & <1e-10 dual log-symmetry across all CS-20 Candidate A operators."""
    t0 = time.time()
    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - epoch).total_seconds())
    t_cut_1h = int(np.searchsorted(df_1h.index, t_cut_ts, side="left"))

    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    pert_bundle = run_cs20_suite(df_1h_p, df_1m_p, include_diag_and_plateau=False)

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
    inv_bundle = run_cs20_suite(df_1h_inv, df_1m_inv, include_diag_and_plateau=False)

    check_names = (
        "CS20_S3_A1_IxCap_MorH2",
        "CS20_S4_PureP3_IxCap_MorH2",
        "CS20_B1_A1_Whip1D_S2BoxGate",
        "CS20_R1_T1d_CoilRelease",
        "CS20_V1_A1_I2PredVol_I5Eff",
        "CS20_V3_T1d_CoilRel_I2RV_Struct",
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

    print(f"  [PASS] CS-20 Causality (< 2024-06-01): sig={sig_caus_max:.1e}, strat={strat_caus_max:.1e}")
    print(f"  [PASS] CS-20 Dual Symmetry: exact_flip 6/6 in {time.time() - t0:.1f}s")
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "signal_causality_max_diff": sig_caus_max,
        "strategy_causality_max_diff": strat_caus_max,
        "strategy_dual_symmetry": strat_sym,
        "all_invariants_passed": bool(sig_caus_max == 0.0 and strat_caus_max == 0.0),
    }


def _plot_cs20_figures(
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    trade_sep: dict[str, Any],
    s2_diag: dict[str, Any],
    plateau_h3: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({"figure.dpi": 140, "font.size": 9})

    # Fig 1: Standalone PF separation (IxCap & MOR-212-H2) + B1..B6 S2_MacroBox vs MC_z firing rate
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.1]})
    p2s = trade_sep["cs14_p2_base"]["full"]
    r3s = trade_sep["cs14_r3_p2_base"]["full"]
    cats = ["R3 Ix<0.25", "R3 Ix>=0.25", "P2 Ix<0.25", "P2 Ix>=0.25", "P2 H2<0.25", "P2 H2>=0.25"]
    pfs = [
        r3s["ix_cap_lt_025"]["pf"], r3s["ix_cap_ge_025"]["pf"],
        p2s["ix_cap_lt_025"]["pf"], p2s["ix_cap_ge_025"]["pf"],
        p2s["mor_h2_lt_025"]["pf"], p2s["mor_h2_ge_025"]["pf"],
    ]
    cols = ["#1f77b4", "#d62728", "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
    xb = np.arange(len(cats))
    ax1.bar(xb, pfs, width=0.58, color=cols)
    ax1.axhline(1.0, color="black", ls="--", lw=0.9)
    for i, v in enumerate(pfs):
        ax1.text(i, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(xb)
    ax1.set_xticklabels(cats, rotation=18, fontsize=8.0)
    ax1.set_ylabel("Closed Trade Profit Factor (40bps)")
    ax1.set_title("A. Standalone Structural Risk Separation (IxCap & MOR-212-H2)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    bids = [b[0] for b in WF_DEV_BLOCKS]
    x = np.arange(len(bids))
    s2_pct = [s2_diag["blocks"][b]["z_s2_box_pos_pct"] for b in bids]
    mc_pct = [s2_diag["blocks"][b]["mc_z_pos_pct"] for b in bids]
    ax2.bar(x - 0.18, mc_pct, width=0.36, color="#7f7f7f", label="Fixed-1D mc_z > 0 (%)")
    ax2.bar(x + 0.18, s2_pct, width=0.36, color="#9467bd", label=f"Scale-Rel S2_MacroBox > 0 (r={s2_diag['corr_z_s2_box_vs_mc_z']})")
    ax2.set_xticks(x)
    ax2.set_xticklabels([b.split("_")[0] for b in bids])
    ax2.set_ylabel("1H Bar Active Rate (%)")
    ax2.set_title("B. B1..B6 Active Rate: S2_MacroBox vs Fixed-1D MC_z", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    ax2.grid(axis="y", alpha=0.25)
    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs20_mor_h2_ix_and_s2box_diag.png", bbox_inches="tight")
    plt.close(fig1)

    # Fig 2: 4x4 Coil-Release Grid Heatmap + Full vs B26 Calmar Frontier
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15]})
    lcs = sorted({r["lam_coil"] for r in plateau_h3})
    bws = sorted({r["beta_whip_1d"] for r in plateau_h3})
    mat = np.zeros((len(lcs), len(bws)))
    txt = [["" for _ in bws] for _ in lcs]
    for r in plateau_h3:
        i = lcs.index(r["lam_coil"])
        j = bws.index(r["beta_whip_1d"])
        mat[i, j] = r["calmar"]
        txt[i][j] = f"Cal {r['calmar']:.2f}\nB26 {r['calmar_b26']:.2f}\nB1 {r['mtm_b1']:+.0f}%\nB4 {r['mtm_b4']:+.1f}%"
    im = ax2a.imshow(mat, cmap="YlGnBu", aspect="auto")
    ax2a.set_xticks(np.arange(len(bws)))
    ax2a.set_xticklabels([f"β={b:.2f}" for b in bws])
    ax2a.set_yticks(np.arange(len(lcs)))
    ax2a.set_yticklabels([f"λ_coil={l:.2f}" for l in lcs])
    ax2a.set_title("A. H3 4x4 Plateau: Coil Priority Release on T1d", fontweight="bold")
    for i in range(len(lcs)):
        for j in range(len(bws)):
            ax2a.text(j, i, txt[i][j], ha="center", va="center", fontsize=7.2, color="#111111")
    fig2.colorbar(im, ax=ax2a, fraction=0.046, pad=0.04, label="Full 75M Calmar")

    for sk, rm in raw_metrics.items():
        if "_S" in sk[:8] or sk.startswith("CS20_S"):
            col, mk = "#e377c2", "^"
        elif sk.startswith("CS20_B"):
            col, mk = "#17becf", "s"
        elif sk.startswith("CS20_R"):
            col, mk = "#2ca02c", "o"
        elif sk.startswith("CS20_V"):
            col, mk = "#ff7f0e", "D"
        else:
            col, mk = "#1f77b4", "X"
        ax2b.scatter(rm["mtm_calmar"], rm["b26_oos"]["calmar"], color=col, marker=mk, s=58, alpha=0.9)
        short = sk.replace("CS20_", "").replace("CS19_", "").replace("CS18_", "").replace("CS14_", "")[:16]
        ax2b.annotate(short, (rm["mtm_calmar"], rm["b26_oos"]["calmar"]), fontsize=6.6, xytext=(4, 3), textcoords="offset points")
    ax2b.axvline(raw_metrics["CS18_A1_P2_HOCapSoft_Coil"]["mtm_calmar"], color="gray", ls="--", lw=0.9)
    ax2b.axhline(raw_metrics["CS18_A1_P2_HOCapSoft_Coil"]["b26_oos"]["calmar"], color="gray", ls="--", lw=0.9)
    ax2b.set_xlabel("Full 75M Calmar")
    ax2b.set_ylabel("B2..B6 OOS Calmar")
    ax2b.set_title("B. Full vs OOS B26 Calmar Frontier (All 16 CS-20 Variants)", fontweight="bold")
    ax2b.grid(alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs20_coil_release_plateau_and_frontier.png", bbox_inches="tight")
    plt.close(fig2)

    # Fig 3: Key 1m MTM Equity Curves & B1..B6 Comparison
    fig3, (ax3a, ax3b) = plt.subplots(2, 1, figsize=(13.8, 8.6), gridspec_kw={"height_ratios": [1.35, 1.0]})
    dt_idx = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = slice(None, None, 240)
    dt_ds = dt_idx[sl]
    eq_cfg = [
        ("CS18_A1_P2_HOCapSoft_Coil", "CS18_A1 (Baseline)", "#1f77b4", "--", 2.0),
        ("CS19_T1d_A1_Whip1D_MCGate", "CS19_T1d MCGate", "#7f7f7f", ":", 2.0),
        ("CS20_S3_A1_IxCap_MorH2", "S3 A1+IxCap+MorH2", "#e377c2", "-", 1.9),
        ("CS20_R1_T1d_CoilRelease", "R1 T1d+CoilRelease", "#2ca02c", "-", 2.1),
        ("CS20_V1_A1_I2PredVol_I5Eff", "V1 A1+I2RV+I5Eff", "#ff7f0e", "-.", 2.0),
        ("CS20_B2_PureP3_Whip1D_S2BoxGate", "B2 PureZero32f+S2BoxGate", "#9467bd", "-", 2.0),
    ]
    for k, lb, col, ls, lw in eq_cfg:
        rm = raw_metrics[k]
        ax3a.plot(dt_ds, all_eq_1m[k][sl], color=col, ls=ls, lw=lw, label=f"{lb} (Cal {rm['mtm_calmar']:.2f}, B26 {rm['b26_oos']['calmar']:.2f}, DD {rm['mtm_mdd']:.1f}%)")
    ax3a.axvline(pd.Timestamp("2022-01-01 00:00:00+00:00"), color="black", ls=":", lw=1.0)
    ax3a.set_ylabel("Cumulative 1m MTM Net (%)")
    ax3a.set_title("A. CS-20 Candidate A Equity Curves", fontweight="bold")
    ax3a.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    ax3a.grid(alpha=0.25)

    w_b = 0.13
    for idx_k, (k, lb, col, _, _) in enumerate(eq_cfg):
        vals = [raw_metrics[k]["blocks"][b]["mtm_tot_40"] for b in bids]
        off = (idx_k - (len(eq_cfg) - 1) / 2.0) * w_b
        ax3b.bar(x + off, vals, width=w_b, label=lb.split(" ")[0], color=col)
    ax3b.axhline(0.0, color="black", lw=0.8)
    ax3b.set_xticks(x)
    ax3b.set_xticklabels([b.split("_")[0] for b in bids])
    ax3b.set_ylabel("Block 40bps MTM (%)")
    ax3b.set_title("B. Per-Block B1..B6 Comparison", fontweight="bold")
    ax3b.legend(loc="upper right", ncol=6, fontsize=8.0, frameon=True, facecolor="white")
    ax3b.grid(axis="y", alpha=0.25)
    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs20_equity_and_blocks.png", bbox_inches="tight")
    plt.close(fig3)


def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()
    exp171.assert_holdout_sealed(df_1h.index)
    exp171.assert_holdout_sealed(df_1m.index)
    assert str(df_1h.index.max()) < HOLDOUT_START

    print(f"[CS-20] Loaded sealed Dev universe 1H={len(df_1h):,} 1M={len(df_1m):,} (< {HOLDOUT_START})")
    bundle = run_cs20_suite(df_1h, df_1m, include_diag_and_plateau=True)
    invariants = run_cs20_invariants(df_1h, df_1m, bundle)

    res = bundle["res"]
    base_ctx = bundle["base_ctx"]
    trade_sep = bundle["trade_sep_diag"]
    s2_diag = bundle["s2_regime_diag"]
    plateau_h3 = bundle["plateau_h3_4x4"]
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

    _plot_cs20_figures(ts_1m_sec, all_eq_1m, raw_metrics, trade_sep, s2_diag, plateau_h3)

    port_keys = [k for k in raw_metrics if k.startswith("CS20_")]
    best_cs20 = max(port_keys, key=lambda k: (raw_metrics[k]["mtm_calmar"], raw_metrics[k]["b26_oos"]["calmar"]))
    best_rm = raw_metrics[best_cs20]

    print(f"\n=== CS-20 (#220) SCORECARD (Full 75M B1..B6 + OOS B2..B6 | BTC B&H: {btc_full_bh:+.2f}%) ===")
    for nm, m in raw_metrics.items():
        s40, s60, b26 = m["full_40bps"], m["full_60bps"], m["b26_oos"]
        sl, ss = m["long_40bps"]["tot"], m["short_40bps"]["tot"]
        b1t, b4t = m["blocks"]["B1_HighVol_Bull"]["mtm_tot_40"], m["blocks"]["B4_PostHalving_ChopBull"]["mtm_tot_40"]
        print(
            f"  {nm:34s}: N={s40['n']:3d} WR={s40['wr']:4.1f}% PF={s40['pf']:4.2f} "
            f"Tot40={s40['tot']:+7.2f}% Tot60={s60['tot']:+7.2f}% 1mDD={m['mtm_mdd']:+7.2f}% Cal={m['mtm_calmar']:4.2f} "
            f"[L={sl:+6.1f} S={ss:+6.1f}] B1={b1t:+6.2f}% B4={b4t:+6.2f}% | "
            f"B26={b26['tot40']:+6.2f}% B26DD={b26['mdd']:+6.2f}% B26Cal={b26['calmar']:5.2f} ({m['pos_blocks_purged']}/6) p={m['bootstrap_p']:.4f}"
        )

    h3_p2 = sum(1 for r in plateau_h3 if r["beats_p2_both"])
    h3_a1 = sum(1 for r in plateau_h3 if r["beats_a1_both"])
    h3_rec = sum(1 for r in plateau_h3 if r["recovers_b1_88_and_b26_400"])
    print(f"\n  H3 Coil-Release 4x4 Grid: beats_p2_both={h3_p2}/16, beats_a1_both={h3_a1}/16, recovers_b1_88_b26_400={h3_rec}/16")

    payload = {
        "issue": 220,
        "experiment_id": "CS-20",
        "concept_doc": "01_CONCEPTS/scale-relative-universal-model.md (CONC-SCL-001)",
        "spec": "SPEC-EVAL-001 v1.0.0",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "best_cs20_portfolio": best_cs20,
        "best_cs20_calmar": best_rm["mtm_calmar"],
        "best_cs20_b26_calmar": best_rm["b26_oos"]["calmar"],
        "total_trades": int(best_rm["full_40bps"]["n"]),
        "friction_cost_applied": float(FEE_40),
        "gross_mean_return": round(float(best_rm["full_40bps"]["gross_tot"] / max(best_rm["full_40bps"]["n"], 1) / 100.0), 6),
        "net_mean_return": round(float(best_rm["full_40bps"]["tot"] / max(best_rm["full_40bps"]["n"], 1) / 100.0), 6),
        "win_rate": round(float(best_rm["full_40bps"]["wr"]) / 100.0, 4),
        "profit_factor": float(best_rm["full_40bps"]["pf"]),
        "max_drawdown": round(abs(float(best_rm["mtm_mdd"])) / 100.0, 4),
        "max_1m_mtm_align_err": max(m["align_err"] for m in raw_metrics.values()),
        "h3_grid_beats_p2_both_count": h3_p2,
        "h3_grid_beats_a1_both_count": h3_a1,
        "h3_grid_recovers_b1_88_b26_400_count": h3_rec,
        "invariants": invariants,
        "trade_sep_diag": trade_sep,
        "s2_regime_diag": s2_diag,
        "block_bounds": block_bounds,
        "plateau_h3_4x4": plateau_h3,
        "strategies": raw_metrics,
        "runtime_sec": round(time.time() - t_all, 1),
    }
    clean_payload = _clean_json(payload)
    (EXP_DIR / "metrics.json").write_text(json.dumps(clean_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] CS-20 complete in {time.time() - t_all:.1f}s -> {EXP_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
