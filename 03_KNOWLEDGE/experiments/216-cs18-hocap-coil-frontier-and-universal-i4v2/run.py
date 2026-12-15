#!/usr/bin/env python3
"""CS-18 (#216): Clean HOCap x Coil Frontier & B4 Chop Audit + CONC-SCL-001 Y_I4_swing_rev / Y_I4_whipsaw.

Executes two pre-registered advances on the strictly sealed BTCUSD Dev Universe (< 2026-04-01):
  - Part 1 (Option 1): Clean `HOCap x Coil` frontier & 4x4 sensitivity plateau on `CS14_P2` & `CS14_P1`
    (with ZERO `I3_matched` interference) + per-sleeve (`C1_MC`, `S1_MC`, `R3_P2`) `B4` chop anatomy.
  - Part 2 (Option 3): Cross-scale LOSO transfer audit of new EVEN covariant local-reversal targets
    `Y_I4_swing_rev` (`2.0 * sigma_k` ZigZag within `H_k`) and `Y_I4_whipsaw` (`sym_mae >= 0.75 * sigma_k`),
    zero-fixed32f Universal V2 replacement portfolios (with/without pure scale-relative `HOCap + Coil`),
    and bounded causal whipsaw damper test on `B4`.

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
    build_scale_covariant_targets,
    build_scale_relative_stencil,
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


exp171 = _load_mod("exp171_cs18", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp173 = _load_mod("exp173_cs18", "03_KNOWLEDGE/experiments/173-cs03-pyramid-convolution-and-core-evolution/run.py")
exp181 = _load_mod("exp181_cs18", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs18", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs18", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp194 = _load_mod("exp194_cs18", "03_KNOWLEDGE/experiments/194-cs11-failure-taxonomy-and-synergy/run.py")
exp196 = _load_mod("exp196_cs18", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp200 = _load_mod("exp200_cs18", "03_KNOWLEDGE/experiments/200-cs14-parent-tide-structural-exit/run.py")
exp214 = _load_mod("exp214_cs18", "03_KNOWLEDGE/experiments/214-cs17-sleeve-matched-scale-and-mor212-structure/run.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)
EXEC_BAND_KS: tuple[int, ...] = (4, 5, 6, 7, 8)
BAND_DEF: dict[str, tuple[int, ...]] = {
    "k45": (4, 5),
    "k78": (7, 8),
    "k48": (4, 5, 6, 7, 8),
}
UNIV_V2_TARGETS: tuple[str, ...] = (
    "Y_I3_lvl_hold",
    "Y_I4_exhaust",
    "Y_I4_swing_rev",
    "Y_I4_whipsaw",
    "Y_I5_macro_trend",
)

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
# SECTION 1: UNIVERSAL V2 BUILDER & LOSO TRANSFER AUDIT (Y_I4_swing_rev / whipsaw)
# ==============================================================================

def build_universal_v2_1h(
    df_1h: pd.DataFrame,
    min_bar_1h: int = 2880,
    step_1h: int = 2160,
    welford_min_samples: int = 720,
    clip_abs: float = 3.0,
) -> dict[str, Any]:
    """Build strictly causal quarterly-pooled Universal V2 bands on 1H."""
    n_1h = len(df_1h)
    ladder = compute_scale_ladder_state(df_1h, ladder=DEFAULT_SCALE_LADDER, sigma_mode="covariant")
    stencils = {k: build_scale_relative_stencil(ladder, k) for k in DEFAULT_FOCAL_INDICES}
    targets = {k: build_scale_covariant_targets(df_1h, ladder, k) for k in DEFAULT_FOCAL_INDICES}
    q_bounds = [(b0, min(n_1h, b0 + step_1h)) for b0 in range(min_bar_1h, n_1h, step_1h)]

    pooled_audits: dict[str, dict[str, Any]] = {}
    for tgt_name in UNIV_V2_TARGETS:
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

    bands: dict[str, dict[str, np.ndarray]] = {}
    for b_name, ks in BAND_DEF.items():
        b_dict: dict[str, np.ndarray] = {}
        for tgt_name, z_key in (
            ("Y_I3_lvl_hold", "z_i3_hold"),
            ("Y_I4_exhaust", "z_i4_exh"),
            ("Y_I4_swing_rev", "z_i4_swrev"),
            ("Y_I4_whipsaw", "z_i4_whipsaw"),
            ("Y_I5_macro_trend", "z_i5_trnd"),
        ):
            raw_b = _mean_cols_nan([pooled_audits[tgt_name]["per_scale"][k]["oos_preds"] for k in ks])
            b_dict[z_key] = exp192._expanding_causal_z(raw_b, min_samples=welford_min_samples, clip_abs=clip_abs)
        b_dict["z_i4_haz_whip"] = np.clip(0.5 * b_dict["z_i4_whipsaw"] + 0.5 * b_dict["z_i4_exh"], -clip_abs, clip_abs)
        b_dict["z_i4_haz_swing"] = np.clip(0.5 * b_dict["z_i4_swrev"] + 0.5 * b_dict["z_i4_exh"], -clip_abs, clip_abs)
        bands[b_name] = b_dict

    return {"ladder": ladder, "stencils": stencils, "targets": targets, "bands": bands}


def run_loso_and_corr_audit_v2(
    df_1h: pd.DataFrame,
    base_ctx: dict[str, Any],
    ideal_sig: dict[str, np.ndarray],
    univ_res: dict[str, Any],
) -> dict[str, Any]:
    """Run calendar B2..B6 LOSO audit for Y_I4_swing_rev & Y_I4_whipsaw + 4H correlation vs fixed-32f."""
    idx_1h = pd.DatetimeIndex(df_1h.index)
    b26_meta, b26_bounds = [], []
    for f_idx, (b_id, s_str, e_str) in enumerate(WF_DEV_BLOCKS[1:]):
        s_ts = pd.Timestamp(f"{s_str} 00:00:00+00:00")
        e_ts = pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1)
        te0 = int(np.searchsorted(idx_1h, s_ts, side="left"))
        te1 = int(np.searchsorted(idx_1h, e_ts, side="left"))
        b26_meta.append({"fold": f_idx, "block_id": b_id, "te0": te0, "te1": te1})
        b26_bounds.append((te0, te1))

    loso_out: dict[str, Any] = {}
    for tgt_name in ("Y_I4_swing_rev", "Y_I4_whipsaw", "Y_I4_rev_near"):
        aud = run_universal_cross_scale_audit(
            univ_res["stencils"],
            univ_res["targets"],
            tgt_name,
            mode="loso",
            fold_bounds=b26_bounds,
            scale_reg_by_pool=True,
        )
        per_k: dict[str, Any] = {}
        bs_vals: list[float] = []
        for k in DEFAULT_FOCAL_INDICES:
            ps = aud["per_scale"][k]
            bs = round(float(ps["brier_skill_pct"]), 4)
            bs_vals.append(bs)
            per_k[str(k)] = {
                "scale_k": int(ps["scale_k"]),
                "n_oos": int(ps["n_oos"]),
                "ic": round(float(ps["ic"]), 5),
                "auroc": round(float(ps["auroc"]), 5),
                "brier_skill_pct": bs,
                "pos_ic_folds": int(ps["pos_ic_folds"]),
                "n_valid_folds": int(ps["n_valid_folds"]),
            }
        loso_out[tgt_name] = {
            "mean_ic": round(float(aud["summary"]["mean_ic"]), 5),
            "mean_auroc": round(float(aud["summary"]["mean_auroc"]), 5),
            "mean_brier_skill_pct": round(float(np.mean(bs_vals)), 4),
            "min_pos_folds": int(min(per_k[str(k)]["pos_ic_folds"] for k in DEFAULT_FOCAL_INDICES)),
            "per_scale": per_k,
        }

    # Causal correlation vs fixed-32f on closed 4H B2..B6
    ts_1h_close = base_ctx["ts_1h_close"]
    ts_4h_close = base_ctx["ts_4h_close"]
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
    h1_at_4h = np.searchsorted(ts_1h_close, ts_4h_close, side="right") - 1
    m4_ok = (ts_4h_close >= b2_sec) & (h1_at_4h >= 0)
    h1_safe = np.maximum(h1_at_4h, 0)

    f_map = {
        "f_z_i3_hold": ideal_sig["z_i3_hold"],
        "f_z_i4_rev": ideal_sig["z_i4_rev"],
        "f_z_i4_exh": ideal_sig["z_i4_exhaust"],
        "f_z_i4_haz": ideal_sig["z_i4_haz"],
        "f_z_i5_eff": ideal_sig["z_i5_eff"],
    }
    corr_out: dict[str, Any] = {}
    for bn in ("k45", "k78", "k48"):
        bd = univ_res["bands"][bn]
        sub_c: dict[str, Any] = {}
        for uk in ("z_i4_swrev", "z_i4_whipsaw", "z_i4_haz_whip", "z_i4_haz_swing"):
            u4 = bd[uk][h1_safe]
            sub_c[uk] = {fk: round(_safe_pearson(u4[m4_ok], fv[m4_ok]), 4) for fk, fv in f_map.items()}
        corr_out[bn] = sub_c

    return {"loso_b26": loso_out, "corr_4h_b26": corr_out}


# ==============================================================================
# SECTION 2: PORTFOLIO SUITE (PART 1 HOCap*Coil + B4 AUDIT + PART 2 UNIV V2)
# ==============================================================================

def _lookup_causal(ts_close: np.ndarray, arr: np.ndarray, ref_sec: int) -> float:
    idx = int(np.searchsorted(ts_close, ref_sec, side="right")) - 1
    if idx < 0:
        return 0.0
    val = float(arr[idx])
    return val if math.isfinite(val) else 0.0


def run_cs18_suite(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_plateau_and_diag: bool = False,
) -> dict[str, Any]:
    """Run all CS-18 strategies cleanly with ZERO SA_1DShield and ZERO 4h_sa_flip."""
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    wall_sig = exp194.compute_scalefree_opposing_wall(sf_ctx["lc_1h"], sf_ctx["atr_1h"])
    univ_res = build_universal_v2_1h(df_1h)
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

    def _make_r3_v2_fns(rev_key: str):
        z3, z4r, z4e, z5 = b45["z_i3_hold"], b45[rev_key], b45["z_i4_exh"], b45["z_i5_trnd"]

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

    def _apply_struct_overlay(
        tr_list: list[dict[str, Any]],
        alpha_cap: float = 0.0,
        beta_coil: float = 0.0,
        beta_whip: float = 0.0,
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
                mult *= max(0.65, 1.0 - float(beta_whip) * max(0.0, wz))
            return float(np.clip(mult, 0.35, 1.40))
        return exp196.scale_trades_by_entry_sec(tr_list, _fn)

    # Sleepers
    tr_c1_mc, tr_s1_mc = _scale_1d_fixed_mc(tr_c1), _scale_1d_fixed_mc(tr_s1)
    tr_c1_v2w, tr_s1_v2w = _scale_1d_v2_mc(tr_c1, "z_i4_haz_whip"), _scale_1d_v2_mc(tr_s1, "z_i4_haz_whip")
    tr_c1_v2s, tr_s1_v2s = _scale_1d_v2_mc(tr_c1, "z_i4_haz_swing"), _scale_1d_v2_mc(tr_s1, "z_i4_haz_swing")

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
    tr_r3_p1_hv, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall_hocap, weight_fn=_r3_weight_fixed, k_chand_fn=_r3_trail_fixed,
        use_sa_flip=False, l_swing_buf_atr=1.0, tide_cond="slp", curv_mode="all", curv_roll_k=3.5,
    )
    tr_r3_p2_hv, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall_hocap, weight_fn=_r3_weight_fixed, k_chand_fn=_r3_trail_fixed,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_cs14_p1 = exp181._combine_weighted_sleeves([("C1_MC", tr_c1_mc, 0.40), ("S1_MC", tr_s1_mc, 0.35), ("R3_P1", tr_r3_p1, 0.25)])
    tr_cs14_p2 = exp181._combine_weighted_sleeves([("C1_MC", tr_c1_mc, 0.40), ("S1_MC", tr_s1_mc, 0.35), ("R3_P2", tr_r3_p2, 0.25)])

    # Part 1 (Option 1): Clean HOCap x Coil on CS14_P2 & CS14_P1
    def _build_cap_coil(c1_tr, s1_tr, r3_tr, ac_1d: float, ac_r3: float, bc: float, beta_whip: float = 0.0):
        return exp181._combine_weighted_sleeves([
            ("C1", _apply_struct_overlay(c1_tr, alpha_cap=ac_1d, beta_coil=bc, beta_whip=beta_whip), 0.40),
            ("S1", _apply_struct_overlay(s1_tr, alpha_cap=ac_1d, beta_coil=bc, beta_whip=beta_whip), 0.35),
            ("R3", _apply_struct_overlay(r3_tr, alpha_cap=ac_r3, beta_coil=bc, beta_whip=beta_whip), 0.25),
        ])

    tr_a1 = _build_cap_coil(tr_c1_mc, tr_s1_mc, tr_r3_p2, 0.70, 0.70, 0.25)
    tr_a2 = _build_cap_coil(tr_c1_mc, tr_s1_mc, tr_r3_p2_hv, 0.0, 0.0, 0.25)
    tr_a3 = _build_cap_coil(tr_c1_mc, tr_s1_mc, tr_r3_p2, 0.0, 0.70, 0.25)
    tr_a4 = _build_cap_coil(tr_c1_mc, tr_s1_mc, tr_r3_p1, 0.70, 0.70, 0.25)
    tr_a5 = _build_cap_coil(tr_c1_mc, tr_s1_mc, tr_r3_p1_hv, 0.0, 0.0, 0.25)

    # Part 2 (Option 3): Zero-Fixed32f Universal V2 + Whipsaw
    w_whip, k_whip = _make_r3_v2_fns("z_i4_whipsaw")
    w_sw, k_sw = _make_r3_v2_fns("z_i4_haz_swing")
    tr_b1_r3, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_whip, k_chand_fn=k_whip,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_b2_r3, _ = exp200.sim_4h_sleeve_cs14(
        base_ctx, slp_cont_1d, pos_cont_1d, ts_1d_close,
        entry_veto_fn=veto_cliff50_oppwall, weight_fn=w_sw, k_chand_fn=k_sw,
        use_sa_flip=False, l_swing_buf_atr=None, tide_cond="slp", curv_mode="with_tide", curv_roll_k=3.5,
    )
    tr_b3 = exp181._combine_weighted_sleeves([("C1_V2W", tr_c1_v2w, 0.40), ("S1_V2W", tr_s1_v2w, 0.35), ("R3_V2W", tr_b1_r3, 0.25)])
    tr_b4 = exp181._combine_weighted_sleeves([("C1_V2S", tr_c1_v2s, 0.40), ("S1_V2S", tr_s1_v2s, 0.35), ("R3_V2S", tr_b2_r3, 0.25)])
    tr_b5 = _build_cap_coil(tr_c1_v2w, tr_s1_v2w, tr_b1_r3, 0.70, 0.70, 0.25)
    tr_b6 = _build_cap_coil(tr_c1_mc, tr_s1_mc, tr_r3_p2, 0.0, 0.0, 0.0, beta_whip=0.15)
    tr_b7 = _build_cap_coil(tr_c1_mc, tr_s1_mc, tr_r3_p2, 0.70, 0.70, 0.25, beta_whip=0.15)

    res: dict[str, list[dict[str, Any]]] = {
        "CS14_R3_P2_Base": tr_r3_p2,
        "CS14_P1_Base": tr_cs14_p1,
        "CS14_P2_Base": tr_cs14_p2,
        "CS18_A1_P2_HOCapSoft_Coil": tr_a1,
        "CS18_A2_P2_HOCapHardVeto_Coil": tr_a2,
        "CS18_A3_P2_HOCapR3Soft_Coil": tr_a3,
        "CS18_A4_P1_HOCapSoft_Coil": tr_a4,
        "CS18_A5_P1_HOCapHardVeto_Coil": tr_a5,
        "CS18_B1_R3_UnivV2_Whipsaw": tr_b1_r3,
        "CS18_B2_R3_UnivV2_SwingHaz": tr_b2_r3,
        "CS18_B3_P2_UnivV2_FullRep": tr_b3,
        "CS18_B4_P2_UnivV2_SwingRep": tr_b4,
        "CS18_B5_P2_UnivV2_PureCapCoil": tr_b5,
        "CS18_B6_P2_Base_WhipsawSoft": tr_b6,
        "CS18_B7_P2_A1_WhipsawSoft": tr_b7,
    }

    plateau_rows: list[dict[str, Any]] = []
    b4_anatomy: dict[str, Any] = {}
    loso_corr_diag: dict[str, Any] = {}
    if include_plateau_and_diag:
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
                "mdd_b26": round(float(mdd_b26), 2),
                "calmar_b26": float(cal_b26),
            }

        base_p2 = _grid_stats(tr_cs14_p2)
        for ac in (0.30, 0.50, 0.70, 0.90):
            for bc in (0.10, 0.20, 0.30, 0.40):
                tr_g = _build_cap_coil(tr_c1_mc, tr_s1_mc, tr_r3_p2, ac, ac, bc)
                gs = _grid_stats(tr_g)
                beats_f = bool(gs["calmar"] > base_p2["calmar"])
                beats_b = bool(gs["calmar_b26"] > base_p2["calmar_b26"])
                plateau_rows.append({
                    "alpha_cap": ac,
                    "beta_coil": bc,
                    **gs,
                    "beats_p2_full_calmar": beats_f,
                    "beats_p2_b26_calmar": beats_b,
                    "beats_both": bool(beats_f and beats_b),
                })

        # B4_PostHalving_ChopBull per-sleeve anatomy
        b4_s, b4_e = WF_DEV_BLOCKS[3][1], WF_DEV_BLOCKS[3][2]
        sleeve_sets = {
            "C1_MC_Base (w0.40)": (tr_c1_mc, 0.40),
            "S1_MC_Base (w0.35)": (tr_s1_mc, 0.35),
            "R3_P2_Base (w0.25)": (tr_r3_p2, 0.25),
            "C1_MC_A1 (Cap0.70+Coil0.25, w0.40)": (_apply_struct_overlay(tr_c1_mc, 0.70, 0.25), 0.40),
            "S1_MC_A1 (Cap0.70+Coil0.25, w0.35)": (_apply_struct_overlay(tr_s1_mc, 0.70, 0.25), 0.35),
            "R3_P2_A1 (Cap0.70+Coil0.25, w0.25)": (_apply_struct_overlay(tr_r3_p2, 0.70, 0.25), 0.25),
            "C1_MC_B6 (Whip0.15, w0.40)": (_apply_struct_overlay(tr_c1_mc, beta_whip=0.15), 0.40),
            "S1_MC_B6 (Whip0.15, w0.35)": (_apply_struct_overlay(tr_s1_mc, beta_whip=0.15), 0.35),
            "R3_P2_B6 (Whip0.15, w0.25)": (_apply_struct_overlay(tr_r3_p2, beta_whip=0.15), 0.25),
        }
        for s_lbl, (s_tr, wt) in sleeve_sets.items():
            _, _, _, _, d_s = _build_1m_mtm_and_daily(s_tr, ts_1m_sec, c_1m, df_1d.index)
            unw = float(d_s.loc[b4_s:b4_e].sum())
            b4_anatomy[s_lbl] = {
                "raw_b4_mtm_40": round(unw, 2),
                "weighted_contrib_b4_pct": round(unw * wt, 2),
            }

        loso_corr_diag = run_loso_and_corr_audit_v2(df_1h, base_ctx, ideal_sig, univ_res)

    return {
        "res": res,
        "base_ctx": base_ctx,
        "univ_res": univ_res,
        "ops": ops,
        "plateau": plateau_rows,
        "b4_anatomy": b4_anatomy,
        "loso_corr_diag": loso_corr_diag,
        "df_1d": df_1d,
    }


# ==============================================================================
# SECTION 3: HARD INVARIANT AUDITS (CAUSALITY SHOCK == 0.0 & DUAL SYMMETRY)
# ==============================================================================

def run_cs18_invariants(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    base_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact 0.0 causality shock & <1e-10 dual symmetry across new targets, bands & portfolios."""
    t0 = time.time()
    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - epoch).total_seconds())
    t_cut_1h = int(np.searchsorted(df_1h.index, t_cut_ts, side="left"))

    # 1) Causality shock (>= 2024-06-01 x 1.45)
    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    pert_bundle = run_cs18_suite(df_1h_p, df_1m_p, include_plateau_and_diag=False)

    sig_caus_max = 0.0
    for b_nm in BAND_DEF:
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

    # 2) Exact dual log-inversion symmetry
    p0 = float(df_1h["close"].iloc[0])
    df_1h_inv = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_inv = invert_ohlc_log_dual(df_1m, p0=p0)
    inv_bundle = run_cs18_suite(df_1h_inv, df_1m_inv, include_plateau_and_diag=False)

    label_mismatches = 0
    for k in DEFAULT_FOCAL_INDICES:
        for tk in ("Y_I4_swing_rev", "Y_I4_whipsaw"):
            ya = base_bundle["univ_res"]["targets"][k][tk]
            yb = inv_bundle["univ_res"]["targets"][k][tk]
            assert np.array_equal(np.isfinite(ya), np.isfinite(yb)), f"NaN diff on {tk} k={k}"
            fin = np.isfinite(ya)
            label_mismatches += int(np.sum(ya[fin] != yb[fin]))
    assert label_mismatches == 0, f"New I4_v2 target label mismatches: {label_mismatches}"

    band_sym_max = 0.0
    for b_nm in BAND_DEF:
        for fk in base_bundle["univ_res"]["bands"][b_nm]:
            va = base_bundle["univ_res"]["bands"][b_nm][fk]
            vb = inv_bundle["univ_res"]["bands"][b_nm][fk]
            d = float(np.max(np.abs(va - vb)))
            band_sym_max = max(band_sym_max, d)
            assert d < 1e-10, f"Band dual sym fail {b_nm}.{fk}: {d}"

    check_names = (
        "CS14_P2_Base",
        "CS18_A1_P2_HOCapSoft_Coil",
        "CS18_A2_P2_HOCapHardVeto_Coil",
        "CS18_B3_P2_UnivV2_FullRep",
        "CS18_B5_P2_UnivV2_PureCapCoil",
        "CS18_B7_P2_A1_WhipsawSoft",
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

    print(f"  [PASS] CS-18 Causality (< 2024-06-01): sig={sig_caus_max:.1e}, strat={strat_caus_max:.1e}")
    print(f"  [PASS] CS-18 Dual Symmetry: label_err=0, band={band_sym_max:.2e}, exact_flip 6/6 in {time.time() - t0:.1f}s")
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "signal_causality_max_diff": sig_caus_max,
        "strategy_causality_max_diff": strat_caus_max,
        "new_i4v2_label_mismatches": label_mismatches,
        "band_dual_sym_max_err": band_sym_max,
        "strategy_dual_symmetry": strat_sym,
        "all_invariants_passed": bool(sig_caus_max == 0.0 and strat_caus_max == 0.0 and label_mismatches == 0 and band_sym_max < 1e-10),
    }


# ==============================================================================
# SECTION 4: PLOTTING (3 DIAGNOSTIC FIGURES)
# ==============================================================================

def _plot_cs18_figures(
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    plateau_rows: list[dict[str, Any]],
    b4_anatomy: dict[str, Any],
    loso_corr_diag: dict[str, Any],
) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Fig 1: Clean 4x4 HOCap x Coil Plateau + B4 Sleeve Anatomy ---
    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(18.5, 6.4), dpi=150)
    ac_vals = sorted(set(r["alpha_cap"] for r in plateau_rows))
    bc_vals = sorted(set(r["beta_coil"] for r in plateau_rows))
    mat_b26 = np.zeros((len(ac_vals), len(bc_vals)))
    mat_full = np.zeros((len(ac_vals), len(bc_vals)))
    mat_mdd = np.zeros((len(ac_vals), len(bc_vals)))
    for r in plateau_rows:
        i = ac_vals.index(r["alpha_cap"])
        j = bc_vals.index(r["beta_coil"])
        mat_b26[i, j] = r["calmar_b26"]
        mat_full[i, j] = r["calmar"]
        mat_mdd[i, j] = r["mdd"]
    im_p = ax1a.imshow(mat_b26, cmap="YlGn", aspect="auto")
    ax1a.grid(False)
    ax1a.set_xticks(range(len(bc_vals)))
    ax1a.set_xticklabels([f"beta_coil={v:.2f}" for v in bc_vals], fontsize=8.5)
    ax1a.set_yticks(range(len(ac_vals)))
    ax1a.set_yticklabels([f"alpha_cap={v:.2f}" for v in ac_vals], fontsize=8.5)
    mid_v = float(np.min(mat_b26) + 0.50 * (np.max(mat_b26) - np.min(mat_b26)))
    for i in range(len(ac_vals)):
        for j in range(len(bc_vals)):
            tc = "white" if mat_b26[i, j] >= mid_v else "black"
            ax1a.text(j, i, f"B26 {mat_b26[i,j]:.2f}\nFull {mat_full[i,j]:.2f}\nDD {mat_mdd[i,j]:.1f}%", ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc)
    fig1.colorbar(im_p, ax=ax1a, shrink=0.84, pad=0.02, label="B2..B6 Calmar")
    ax1a.set_title("A. Clean 4x4 Plateau: HOCap (alpha_cap) x Coil (beta_coil) on CS14_P2", fontweight="bold")

    b4_keys = list(b4_anatomy.keys())
    b4_vals = [b4_anatomy[k]["weighted_contrib_b4_pct"] for k in b4_keys]
    y_b4 = np.arange(len(b4_keys))
    c_b4 = ["#2ca02c" if v >= 0 else "#d62728" for v in b4_vals]
    ax1b.barh(y_b4, b4_vals, color=c_b4, height=0.58)
    ax1b.axvline(0.0, color="black", lw=0.8)
    for i, v in enumerate(b4_vals):
        ax1b.text(v + (0.25 if v >= 0 else -0.25), y_b4[i], f"{v:+.2f}%", va="center", ha="left" if v >= 0 else "right", fontsize=8.2, fontweight="bold")
    ax1b.set_yticks(y_b4)
    ax1b.set_yticklabels(b4_keys, fontsize=8.0)
    ax1b.invert_yaxis()
    ax1b.set_xlabel("Weighted Portfolio Contribution in B4_PostHalving_ChopBull (%)")
    ax1b.set_title("B. B4 Chop Attribution by Sleeve (Base vs A1 HOCap+Coil vs B6 Whip)", fontweight="bold")
    ax1b.grid(axis="x", alpha=0.25)
    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs18_hocap_coil_4x4_plateau_and_b4_audit.png", bbox_inches="tight")
    plt.close(fig1)

    # --- Fig 2: I4_v2 Cross-Scale LOSO & Correlation vs Fixed-32f ---
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(17.5, 6.0), dpi=150)
    loso = loso_corr_diag["loso_b26"]
    x_k = np.arange(len(DEFAULT_FOCAL_INDICES))
    lbl_k = [f"k{k}\n({DEFAULT_SCALE_LADDER[k]}h)" for k in DEFAULT_FOCAL_INDICES]
    for tk, nm, col, fmt in (
        ("Y_I4_whipsaw", "Y_I4_whipsaw (New I4_v2)", "#2ca02c", "-o"),
        ("Y_I4_swing_rev", "Y_I4_swing_rev (New I4_v2)", "#1f77b4", "-s"),
        ("Y_I4_rev_near", "Y_I4_rev_near (CS-15 Legacy)", "#ff7f0e", "--^"),
    ):
        aucs = [loso[tk]["per_scale"][str(k)]["auroc"] for k in DEFAULT_FOCAL_INDICES]
        ax2a.plot(x_k, aucs, fmt, color=col, lw=1.9, ms=5.5, label=f"{nm} (mean AUC {loso[tk]['mean_auroc']:.3f})")
    ax2a.axhline(0.50, color="gray", ls=":", lw=1.0)
    ax2a.set_xticks(x_k)
    ax2a.set_xticklabels(lbl_k, fontsize=8.4)
    ax2a.set_ylabel("Purged B2..B6 LOSO OOS AUROC")
    ax2a.set_title("A. Cross-Scale LOSO Generalization: I4_whipsaw vs I4_swing_rev vs I4_rev_near", fontweight="bold")
    ax2a.legend(loc="best", fontsize=8.0, frameon=True, facecolor="white")
    ax2a.grid(alpha=0.25)

    c48 = loso_corr_diag["corr_4h_b26"]["k45"]
    u_rows = list(c48.keys())
    f_cols = list(next(iter(c48.values())).keys())
    cmat = np.array([[float(c48[u][f] or 0.0) for f in f_cols] for u in u_rows], dtype=float)
    im_c = ax2b.imshow(cmat, cmap="coolwarm", vmin=-0.8, vmax=0.8, aspect="auto")
    ax2b.grid(False)
    ax2b.set_xticks(range(len(f_cols)))
    ax2b.set_xticklabels(f_cols, fontsize=8.4, rotation=15)
    ax2b.set_yticks(range(len(u_rows)))
    ax2b.set_yticklabels([f"k45.{u}" for u in u_rows], fontsize=8.4)
    for i in range(len(u_rows)):
        for j in range(len(f_cols)):
            tc = "white" if abs(cmat[i, j]) > 0.45 else "black"
            ax2b.text(j, i, f"{cmat[i,j]:+.2f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=tc)
    fig2.colorbar(im_c, ax=ax2b, shrink=0.84, pad=0.02, label="Pearson r (4H B2..B6)")
    ax2b.set_title("B. Universal I4_v2 (k45) Correlation vs Legacy 4H Fixed-32f", fontweight="bold")
    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs18_i4v2_loso_and_correlations.png", bbox_inches="tight")
    plt.close(fig2)

    # --- Fig 3: Portfolio Equity Curves + Scorecard Bars ---
    dt_1m = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = np.arange(0, len(dt_1m), 60)
    if sl[-1] != len(dt_1m) - 1:
        sl = np.append(sl, len(dt_1m) - 1)
    dt_ds = dt_1m[sl]

    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(20, 6.6), dpi=150)
    eq_cfg = [
        ("CS14_P2_Base", "CS14_P2 Base", "#1f77b4", "-", 2.0),
        ("CS18_A1_P2_HOCapSoft_Coil", "A1 P2 HOCapSoft+Coil", "#2ca02c", "-", 2.1),
        ("CS18_A2_P2_HOCapHardVeto_Coil", "A2 P2 HOCapVeto+Coil", "#d62728", "--", 1.9),
        ("CS18_B3_P2_UnivV2_FullRep", "B3 Zero32f UnivV2", "#ff7f0e", "-.", 1.9),
        ("CS18_B5_P2_UnivV2_PureCapCoil", "B5 PureScaleRel UnivV2+CapCoil", "#9467bd", "-", 2.0),
        ("CS18_B7_P2_A1_WhipsawSoft", "B7 A1+WhipsawSoft", "#8c564b", ":", 2.0),
    ]
    for k, lb, col, ls, lw in eq_cfg:
        rm = raw_metrics[k]
        ax3a.plot(dt_ds, all_eq_1m[k][sl], color=col, ls=ls, lw=lw, label=f"{lb} (Cal {rm['mtm_calmar']:.2f}, B26 {rm['b26_oos']['calmar']:.2f}, DD {rm['mtm_mdd']:.1f}%)")
    ax3a.axvline(pd.Timestamp("2022-01-01 00:00:00+00:00"), color="black", ls=":", lw=1.0)
    ax3a.set_ylabel("Cumulative 1m MTM Net (%)")
    ax3a.set_title("A. CS-18 Equity Frontier: Clean HOCap+Coil & Pure Scale-Relative V2", fontweight="bold")
    ax3a.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.95, facecolor="white")
    ax3a.grid(alpha=0.25)

    bar_cfg = [
        ("P1\nBase", "CS14_P1_Base"),
        ("P2\nBase", "CS14_P2_Base"),
        ("A1 P2\nCap+Coil", "CS18_A1_P2_HOCapSoft_Coil"),
        ("A2 P2\nVeto+Coil", "CS18_A2_P2_HOCapHardVeto_Coil"),
        ("A4 P1\nCap+Coil", "CS18_A4_P1_HOCapSoft_Coil"),
        ("B3 P2\nUnivV2", "CS18_B3_P2_UnivV2_FullRep"),
        ("B5 P2\nPureV2", "CS18_B5_P2_UnivV2_PureCapCoil"),
        ("B6 P2\n+Whip", "CS18_B6_P2_Base_WhipsawSoft"),
        ("B7 A1\n+Whip", "CS18_B7_P2_A1_WhipsawSoft"),
    ]
    xb = np.arange(len(bar_cfg))
    cf = [raw_metrics[k]["mtm_calmar"] for _, k in bar_cfg]
    cb = [raw_metrics[k]["b26_oos"]["calmar"] for _, k in bar_cfg]
    ax3b.bar(xb - 0.18, cf, width=0.36, color="#1f77b4", label="Full 75M Calmar")
    ax3b.bar(xb + 0.18, cb, width=0.36, color="#2ca02c", label="B2..B6 OOS Calmar")
    for i in range(len(bar_cfg)):
        ax3b.text(xb[i] - 0.18, cf[i] + 0.06, f"{cf[i]:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax3b.text(xb[i] + 0.18, cb[i] + 0.06, f"{cb[i]:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax3b.axhline(raw_metrics["CS14_P2_Base"]["b26_oos"]["calmar"], color="#2ca02c", ls="--", lw=1.0, alpha=0.65)
    ax3b.axhline(raw_metrics["CS14_P2_Base"]["mtm_calmar"], color="#1f77b4", ls="--", lw=1.0, alpha=0.65)
    ax3b.set_xticks(xb)
    ax3b.set_xticklabels([lb for lb, _ in bar_cfg], fontsize=8.0)
    ax3b.set_ylim(0, max(max(cf), max(cb)) + 0.80)
    ax3b.set_ylabel("1m MTM Calmar Ratio")
    ax3b.set_title("B. Full 75M & Post-Bubble B2..B6 Calmar Comparison", fontweight="bold")
    ax3b.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    ax3b.grid(axis="y", alpha=0.25)
    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs18_portfolio_frontier_and_univ_v2.png", bbox_inches="tight")
    plt.close(fig3)


def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()
    exp171.assert_holdout_sealed(df_1h.index)
    exp171.assert_holdout_sealed(df_1m.index)
    assert str(df_1h.index.max()) < HOLDOUT_START

    print(f"[CS-18] Loaded sealed Dev universe 1H={len(df_1h):,} 1M={len(df_1m):,} (< {HOLDOUT_START})")
    bundle = run_cs18_suite(df_1h, df_1m, include_plateau_and_diag=True)
    invariants = run_cs18_invariants(df_1h, df_1m, bundle)

    res = bundle["res"]
    base_ctx = bundle["base_ctx"]
    plateau_rows = bundle["plateau"]
    b4_anatomy = bundle["b4_anatomy"]
    loso_corr_diag = bundle["loso_corr_diag"]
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

    _plot_cs18_figures(ts_1m_sec, all_eq_1m, raw_metrics, plateau_rows, b4_anatomy, loso_corr_diag)

    port_keys = [k for k in raw_metrics if k.startswith("CS18_") and "_R3_" not in k]
    best_cs18 = max(port_keys, key=lambda k: (raw_metrics[k]["b26_oos"]["calmar"], raw_metrics[k]["mtm_calmar"]))
    best_rm = raw_metrics[best_cs18]
    plat_b26 = sum(1 for r in plateau_rows if r["beats_p2_b26_calmar"])
    plat_full = sum(1 for r in plateau_rows if r["beats_p2_full_calmar"])
    plat_both = sum(1 for r in plateau_rows if r["beats_both"])

    print(f"\n=== CS-18 (#216) SCORECARD (Full 75M B1..B6 + OOS B2..B6 | BTC B&H: {btc_full_bh:+.2f}%) ===")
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
        "issue": 216,
        "experiment_id": "CS-18",
        "concept_doc": "01_CONCEPTS/scale-relative-universal-model.md (CONC-SCL-001)",
        "spec": "SPEC-EVAL-001 v1.0.0",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "best_cs18_portfolio": best_cs18,
        "best_cs18_calmar": best_rm["mtm_calmar"],
        "best_cs18_b26_calmar": best_rm["b26_oos"]["calmar"],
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
        "plateau_beats_p2_full_count": plat_full,
        "plateau_beats_p2_b26_count": plat_b26,
        "plateau_beats_both_count": plat_both,
        "plateau_total_cells": len(plateau_rows),
        "invariants": invariants,
        "b4_sleeve_anatomy": b4_anatomy,
        "loso_corr_diag": loso_corr_diag,
        "block_bounds": block_bounds,
        "plateau_4x4": plateau_rows,
        "strategies": raw_metrics,
        "runtime_sec": round(time.time() - t_all, 1),
    }
    clean_payload = _clean_json(payload)
    (EXP_DIR / "metrics.json").write_text(json.dumps(clean_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] CS-18 complete in {time.time() - t_all:.1f}s -> {EXP_DIR / 'metrics.json'}")
    print(f"Best CS-18: {best_cs18} | Calmar={best_rm['mtm_calmar']} B26Cal={best_rm['b26_oos']['calmar']} | Clean 4x4 Plateau Both={plat_both}/{len(plateau_rows)}, Full={plat_full}/{len(plateau_rows)}, B26={plat_b26}/{len(plateau_rows)}")


if __name__ == "__main__":
    main()
