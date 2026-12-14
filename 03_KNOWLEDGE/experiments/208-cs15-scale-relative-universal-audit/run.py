#!/usr/bin/env python3
"""CS-15 (#208): Scale-Relative Universal Model Cross-Scale Generalization & LOSO Audit.

Audits `CONC-SCL-001` (`src/scale_relative.py`) on the strictly sealed pre-Holdout
real `BTCUSD` development universe (`2020-01-01..2026-03-31`, `Final Holdout >= 2026-04-01`
100% SEALED) across exact calendar Purged Expanding Walk-Forward blocks `B2..B6`:
  Stage 1: Real-data causality shock (== 0.0) & dual log-symmetry (< 1e-10, 0 mismatches)
  Stage 2: LOSO & Short<->Long extrapolation transfer across all 8 covariant targets
  Stage 3: Universal (weight-shared) vs per-scale, feature specialization & caveat ablations
  Stage 4: Multi-scale 5-state situational spectrum, non-fractal 8x friction boundary,
           and strictly causal economic lift projection on real CS14_P1 / CS14_P2 trades.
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

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import HOLDOUT_START, STANDARD_FRICTION_COST, WF_DEV_BLOCKS
from src.scale_relative import (
    DEFAULT_FOCAL_INDICES,
    DEFAULT_SCALE_LADDER,
    FIVE_STATE_NAMES,
    FRICTION_MIN_MARGIN,
    TARGET_SPECS,
    build_scale_covariant_targets,
    build_scale_relative_stencil,
    classify_scale_k_situation,
    compute_scale_ladder_state,
    invert_ohlc_log_dual,
    run_universal_cross_scale_audit,
)


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs15", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp181 = _load_mod("exp181_cs15", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_cs15", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp192 = _load_mod("exp192_cs15", "03_KNOWLEDGE/experiments/192-cs10-ideal-info-portfolio-integration/run.py")
exp200 = _load_mod("exp200_cs15", "03_KNOWLEDGE/experiments/200-cs14-parent-tide-structural-exit/run.py")


TARGET_ORDER: tuple[str, ...] = (
    "Y_I2_log_rv",
    "Y_I2_sym_mae",
    "Y_I3_lvl_hold",
    "Y_I4_rev_near",
    "Y_I4_exhaust",
    "Y_I5_eff_ratio",
    "Y_I5_macro_trend",
    "Y_I1_ret",
)

PRIMARY_EVAL_TARGETS: tuple[str, ...] = (
    "Y_I2_log_rv",
    "Y_I2_sym_mae",
    "Y_I3_lvl_hold",
    "Y_I4_rev_near",
    "Y_I4_exhaust",
    "Y_I5_eff_ratio",
    "Y_I5_macro_trend",
)


def _clean_json(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats for strict RFC-8259 JSON."""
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


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 5:
        return float("nan")
    xs, ys = x[m], y[m]
    if np.std(xs) <= 1e-12 or np.std(ys) <= 1e-12:
        return float("nan")
    val = float(spearmanr(xs, ys).statistic)
    return val if math.isfinite(val) else float("nan")


def _compute_b26_bounds(index_1h: pd.DatetimeIndex) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    """Compute exact 1H index fold bounds for WF_DEV_BLOCKS B2..B6."""
    meta: list[dict[str, Any]] = []
    bounds: list[tuple[int, int]] = []
    for f_idx, (b_id, s_str, e_str) in enumerate(WF_DEV_BLOCKS[1:]):
        s_ts = pd.Timestamp(f"{s_str} 00:00:00+00:00")
        e_ts = pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1)
        te0 = int(np.searchsorted(index_1h, s_ts, side="left"))
        te1 = int(np.searchsorted(index_1h, e_ts, side="left"))
        assert te1 > te0, f"Empty block {b_id}: ({te0}, {te1})"
        meta.append({"fold": f_idx, "block_id": b_id, "start": s_str, "end": e_str, "te0": te0, "te1": te1})
        bounds.append((te0, te1))
    return meta, bounds


def _compact_audit_summary(aud: dict[str, Any], b26_meta: list[dict[str, Any]]) -> dict[str, Any]:
    """Strip large `oos_preds` arrays and serialize compact per-scale and per-block summaries."""
    kind = aud["kind"]
    per_scale_out: dict[str, Any] = {}
    for k_idx in sorted(aud["per_scale"].keys()):
        ps = aud["per_scale"][k_idx]
        blocks_out: dict[str, Any] = {}
        for fm in ps["fold_metrics"]:
            f_id = int(fm["fold"])
            blk_name = b26_meta[f_id]["block_id"] if f_id < len(b26_meta) else f"F{f_id}"
            blk_entry: dict[str, Any] = {
                "n": int(fm["n"]),
                "ic": round(float(fm["ic"]), 6),
            }
            if kind == "reg":
                blk_entry["r2"] = round(float(fm["r2"]), 6)
            else:
                blk_entry["auroc"] = round(float(fm["auroc"]), 6)
                blk_entry["brier_skill_pct"] = round(float(fm["brier_skill_pct"]), 4)
            blocks_out[blk_name] = blk_entry

        entry: dict[str, Any] = {
            "k_idx": int(ps["k_idx"]),
            "scale_k": int(ps["scale_k"]),
            "train_ks": [int(x) for x in ps["train_ks"]],
            "n_oos": int(ps["n_oos"]),
            "ic": round(float(ps["ic"]), 6) if np.isfinite(ps["ic"]) else None,
            "pos_ic_folds": int(ps["pos_ic_folds"]),
            "n_valid_folds": int(ps["n_valid_folds"]),
            "blocks": blocks_out,
        }
        if kind == "reg":
            entry["r2"] = round(float(ps["r2"]), 6) if np.isfinite(ps["r2"]) else None
        else:
            entry["auroc"] = round(float(ps["auroc"]), 6) if np.isfinite(ps["auroc"]) else None
            entry["brier_skill_pct"] = (
                round(float(ps["brier_skill_pct"]), 4) if np.isfinite(ps["brier_skill_pct"]) else None
            )
        per_scale_out[str(k_idx)] = entry

    summary = dict(aud["summary"])
    if kind == "clf":
        brier_vals = [
            float(v["brier_skill_pct"]) for v in per_scale_out.values() if v.get("brier_skill_pct") is not None
        ]
        summary["mean_brier_skill_pct"] = round(float(np.mean(brier_vals)), 4) if brier_vals else None
    else:
        summary["mean_brier_skill_pct"] = None

    return {
        "mode": aud["mode"],
        "target": aud["target"],
        "kind": kind,
        "parity": aud["parity"],
        "families": aud["families"],
        "n_features": len(aud["feature_names"]),
        "scale_reg_by_pool": bool(aud["scale_reg_by_pool"]),
        "summary": summary,
        "per_scale": per_scale_out,
    }


def run_stage1_invariants(
    df_1h: pd.DataFrame,
    ladder_cov: dict[str, Any],
    stencils_cov: dict[int, dict[str, Any]],
    targets_cov: dict[int, dict[str, Any]],
    b26_bounds: list[tuple[int, int]],
) -> dict[str, Any]:
    """Verify real-data causality shock (==0.0) and dual log-inversion parity (<1e-10)."""
    t0 = time.time()
    t_shock_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    t_shock = int(np.searchsorted(df_1h.index, t_shock_ts, side="left"))
    df_shock = df_1h.copy()
    df_shock.iloc[t_shock:, df_shock.columns.get_indexer(["open", "high", "low", "close"])] *= 1.45

    lad_shk = compute_scale_ladder_state(df_shock, sigma_mode="covariant")
    st_shk = {k: build_scale_relative_stencil(lad_shk, k) for k in DEFAULT_FOCAL_INDICES}
    tg_shk = {k: build_scale_covariant_targets(df_shock, lad_shk, k) for k in DEFAULT_FOCAL_INDICES}

    feat_even_max = 0.0
    feat_odd_max = 0.0
    for k in DEFAULT_FOCAL_INDICES:
        eb, es = stencils_cov[k]["even_mat"][:t_shock], st_shk[k]["even_mat"][:t_shock]
        ob, os_ = stencils_cov[k]["odd_mat"][:t_shock], st_shk[k]["odd_mat"][:t_shock]
        assert np.array_equal(np.isfinite(eb), np.isfinite(es)), f"Even NaN shift at k={k}"
        assert np.array_equal(np.isfinite(ob), np.isfinite(os_)), f"Odd NaN shift at k={k}"
        fe, fo = np.isfinite(eb), np.isfinite(ob)
        feat_even_max = max(feat_even_max, float(np.max(np.abs(eb[fe] - es[fe]))))
        feat_odd_max = max(feat_odd_max, float(np.max(np.abs(ob[fo] - os_[fo]))))

    oos_shock_max: dict[str, float] = {}
    for tgt_name in ("Y_I2_log_rv", "Y_I4_rev_near", "Y_I1_ret"):
        aud_b = run_universal_cross_scale_audit(
            stencils_cov, targets_cov, tgt_name, mode="loso", fold_bounds=b26_bounds
        )
        aud_s = run_universal_cross_scale_audit(
            st_shk, tg_shk, tgt_name, mode="loso", fold_bounds=b26_bounds
        )
        m_diff = 0.0
        for k in DEFAULT_FOCAL_INDICES:
            pb = aud_b["per_scale"][k]["oos_preds"][:t_shock]
            ps = aud_s["per_scale"][k]["oos_preds"][:t_shock]
            assert np.array_equal(np.isfinite(pb), np.isfinite(ps)), f"OOS NaN shift on {tgt_name} k={k}"
            fp = np.isfinite(pb)
            if np.any(fp):
                m_diff = max(m_diff, float(np.max(np.abs(pb[fp] - ps[fp]))))
        oos_shock_max[tgt_name] = m_diff

    # Exact dual log-inversion audit on full Dev universe
    df_inv = invert_ohlc_log_dual(df_1h)
    lad_inv = compute_scale_ladder_state(df_inv, sigma_mode="covariant")
    st_inv = {k: build_scale_relative_stencil(lad_inv, k) for k in DEFAULT_FOCAL_INDICES}
    tg_inv = {k: build_scale_covariant_targets(df_inv, lad_inv, k) for k in DEFAULT_FOCAL_INDICES}

    even_inv_max = 0.0
    odd_inv_max = 0.0
    tgt_inv_max = 0.0
    zz_pivot_mismatches = 0
    bin_label_mismatches = 0
    binary_targets = ("Y_I3_lvl_hold", "Y_I4_rev_near", "Y_I4_exhaust", "Y_I5_macro_trend")

    for k in DEFAULT_FOCAL_INDICES:
        ea, eb = stencils_cov[k]["even_mat"], st_inv[k]["even_mat"]
        oa, ob = stencils_cov[k]["odd_mat"], st_inv[k]["odd_mat"]
        assert np.array_equal(np.isfinite(ea), np.isfinite(eb))
        assert np.array_equal(np.isfinite(oa), np.isfinite(ob))
        fe, fo = np.isfinite(ea), np.isfinite(oa)
        even_inv_max = max(even_inv_max, float(np.max(np.abs(ea[fe] - eb[fe]))))
        odd_inv_max = max(odd_inv_max, float(np.max(np.abs(oa[fo] + ob[fo]))))

        zza, zzb = targets_cov[k]["zigzag"], tg_inv[k]["zigzag"]
        if len(zza["pivots"]) != len(zzb["pivots"]):
            zz_pivot_mismatches += abs(len(zza["pivots"]) - len(zzb["pivots"])) + 1
        for pa, pb in zip(zza["pivots"], zzb["pivots"]):
            if pa["idx"] != pb["idx"] or pa["dir"] != -pb["dir"] or pa["confirm_idx"] != pb["confirm_idx"]:
                zz_pivot_mismatches += 1

        for tk in TARGET_ORDER:
            ya, yb = targets_cov[k][tk], tg_inv[k][tk]
            assert np.array_equal(np.isfinite(ya), np.isfinite(yb)), f"Target NaN diff {tk} k={k}"
            fy = np.isfinite(ya)
            if tk == "Y_I1_ret":
                tgt_inv_max = max(tgt_inv_max, float(np.max(np.abs(ya[fy] + yb[fy]))))
            else:
                tgt_inv_max = max(tgt_inv_max, float(np.max(np.abs(ya[fy] - yb[fy]))))
            if tk in binary_targets:
                bin_label_mismatches += int(np.sum(ya[fy] != yb[fy]))

    oos_inv_max: dict[str, float] = {}
    for tgt_name, is_odd in (("Y_I2_log_rv", False), ("Y_I4_exhaust", False), ("Y_I1_ret", True)):
        aud_a = run_universal_cross_scale_audit(
            stencils_cov, targets_cov, tgt_name, mode="loso", fold_bounds=b26_bounds
        )
        aud_b = run_universal_cross_scale_audit(
            st_inv, tg_inv, tgt_name, mode="loso", fold_bounds=b26_bounds
        )
        m_diff = 0.0
        for k in DEFAULT_FOCAL_INDICES:
            pa = aud_a["per_scale"][k]["oos_preds"]
            pb = aud_b["per_scale"][k]["oos_preds"]
            assert np.array_equal(np.isfinite(pa), np.isfinite(pb))
            fp = np.isfinite(pa)
            if np.any(fp):
                d = float(np.max(np.abs(pa[fp] + pb[fp]))) if is_odd else float(np.max(np.abs(pa[fp] - pb[fp])))
                m_diff = max(m_diff, d)
        oos_inv_max[tgt_name] = m_diff

    passed = (
        feat_even_max == 0.0
        and feat_odd_max == 0.0
        and all(v == 0.0 for v in oos_shock_max.values())
        and even_inv_max < 1e-10
        and odd_inv_max < 1e-10
        and tgt_inv_max < 1e-10
        and all(v < 1e-10 for v in oos_inv_max.values())
        and zz_pivot_mismatches == 0
        and bin_label_mismatches == 0
    )

    return {
        "shock_cutoff_utc": str(t_shock_ts),
        "shock_cutoff_idx": t_shock,
        "causality_feat_even_max_diff": feat_even_max,
        "causality_feat_odd_max_diff": feat_odd_max,
        "causality_oos_max_diff": oos_shock_max,
        "dual_sym_feat_even_max_err": even_inv_max,
        "dual_sym_feat_odd_max_err": odd_inv_max,
        "dual_sym_target_max_err": tgt_inv_max,
        "dual_sym_oos_max_err": oos_inv_max,
        "zigzag_pivot_mismatches": zz_pivot_mismatches,
        "binary_label_mismatches": bin_label_mismatches,
        "all_invariants_passed": bool(passed),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _extract_cs14_trade_lift(
    tr_list: list[dict[str, Any]],
    ts_1h_close: np.ndarray,
    ts_1m_sec: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    spec_features: dict[str, np.ndarray],
    fixed32_features: dict[str, np.ndarray],
    b2_start_sec: int,
) -> dict[str, Any]:
    """Strictly causal B2..B6 projection of multi-scale spectrum onto CS-14 trades."""
    oos_trades = [t for t in tr_list if int(t["entry_sec"]) >= b2_start_sec]
    n_tr = len(oos_trades)
    net40 = np.array([float(t["net_ret_40"]) * 100.0 for t in oos_trades], dtype=float)
    weights = np.array([float(t["weight"]) for t in oos_trades], dtype=float)
    sleeves = [str(t["reason"]).split(":", 1)[0] for t in oos_trades]

    mae_pct = np.zeros(n_tr, dtype=float)
    entry_idx_1h = np.empty(n_tr, dtype=int)
    for idx_tr, t in enumerate(oos_trades):
        ent_s = int(t["entry_sec"])
        ex_s = int(t["exit_sec"])
        p_ent = float(t["p_ent"])
        w = float(t["weight"])
        entry_idx_1h[idx_tr] = int(np.searchsorted(ts_1h_close, ent_s, side="right")) - 1

        i0 = int(np.searchsorted(ts_1m_sec, ent_s, side="left"))
        i1 = int(np.searchsorted(ts_1m_sec, ex_s, side="right"))
        if i1 > i0:
            if t["side"] == "long":
                raw_mae = (math.exp(float(np.min(ll_1m[i0:i1]))) - p_ent) / p_ent
            else:
                raw_mae = (p_ent - math.exp(float(np.max(lh_1m[i0:i1])))) / p_ent
        else:
            raw_mae = 0.0
        mae_pct[idx_tr] = min(0.0, float(raw_mae)) * w * 100.0

    # Project each score strictly from latest closed 1H bar <= entry_sec
    valid_bar = entry_idx_1h >= 0
    proj_scores: dict[str, np.ndarray] = {}
    for sname, arr in spec_features.items():
        vals = np.full(n_tr, np.nan, dtype=float)
        vals[valid_bar] = arr[entry_idx_1h[valid_bar]]
        proj_scores[sname] = vals

    proj_fixed: dict[str, np.ndarray] = {}
    for fname, arr in fixed32_features.items():
        vals = np.full(n_tr, np.nan, dtype=float)
        vals[valid_bar] = arr[entry_idx_1h[valid_bar]]
        proj_fixed[fname] = vals

    score_analysis: dict[str, Any] = {}
    for sname, vals in proj_scores.items():
        fin = np.isfinite(vals)
        n_fin = int(np.sum(fin))
        ic_net = _safe_spearman(vals, net40)
        ic_mae = _safe_spearman(vals, mae_pct)
        corr_f32 = {
            fname: round(float(_safe_spearman(vals, proj_fixed[fname])), 4)
            if np.isfinite(_safe_spearman(vals, proj_fixed[fname]))
            else None
            for fname in proj_fixed
        }

        terciles: dict[str, Any] = {}
        if n_fin >= 15:
            q33, q67 = np.nanpercentile(vals[fin], [33.333333, 66.666667])
            masks = {
                "T1_Low": fin & (vals <= q33),
                "T2_Mid": fin & (vals > q33) & (vals <= q67),
                "T3_High": fin & (vals > q67),
            }
            for t_lbl, m in masks.items():
                cnt_m = int(np.sum(m))
                if cnt_m > 0:
                    terciles[t_lbl] = {
                        "n": cnt_m,
                        "mean_net40_pct": round(float(np.mean(net40[m])), 4),
                        "sum_net40_pct": round(float(np.sum(net40[m])), 2),
                        "mean_mae_pct": round(float(np.mean(mae_pct[m])), 4),
                        "win_rate_pct": round(float(np.mean(net40[m] > 0.0) * 100.0), 2),
                    }
        score_analysis[sname] = {
            "n_valid": n_fin,
            "ic_net40": round(float(ic_net), 4) if np.isfinite(ic_net) else None,
            "ic_mae": round(float(ic_mae), 4) if np.isfinite(ic_mae) else None,
            "terciles": terciles,
            "spearman_corr_vs_fixed32f": corr_f32,
        }

    # Sleeve breakdown (C1_MC, S1_MC, R3_DT_*)
    sleeve_names = sorted(set(sleeves))
    sleeve_out: dict[str, Any] = {}
    for slv in sleeve_names:
        m_slv = np.array([s == slv for s in sleeves], dtype=bool)
        n_s = int(np.sum(m_slv))
        slv_ics = {}
        for sname in ("spec_S1_Trend", "spec_S2_MacroBox", "spec_S3_Exhaust", "spec_S4_Turbulence", "spec_I3_hold", "spec_I4_rev", "spec_I5_eff"):
            if sname in proj_scores and n_s >= 10:
                ic_n = _safe_spearman(proj_scores[sname][m_slv], net40[m_slv])
                ic_m = _safe_spearman(proj_scores[sname][m_slv], mae_pct[m_slv])
                slv_ics[sname] = {
                    "ic_net40": round(float(ic_n), 4) if np.isfinite(ic_n) else None,
                    "ic_mae": round(float(ic_m), 4) if np.isfinite(ic_m) else None,
                }
        sleeve_out[slv] = {
            "n_trades": n_s,
            "sum_net40_pct": round(float(np.sum(net40[m_slv])), 2) if n_s else 0.0,
            "mean_net40_pct": round(float(np.mean(net40[m_slv])), 4) if n_s else 0.0,
            "mean_mae_pct": round(float(np.mean(mae_pct[m_slv])), 4) if n_s else 0.0,
            "score_ics": slv_ics,
        }

    return {
        "n_oos_trades": n_tr,
        "sum_net40_pct": round(float(np.sum(net40)), 2) if n_tr else 0.0,
        "mean_net40_pct": round(float(np.mean(net40)), 4) if n_tr else 0.0,
        "mean_mae_pct": round(float(np.mean(mae_pct)), 4) if n_tr else 0.0,
        "mean_weight": round(float(np.mean(weights)), 4) if n_tr else 0.0,
        "scores": score_analysis,
        "by_sleeve": sleeve_out,
    }


def _evaluate_verdict(metrics: dict[str, Any]) -> dict[str, Any]:
    """Evaluate pre-registered Issue #208 acceptance criteria strictly from observed metrics."""
    inv_ok = bool(metrics["stage1_invariants"]["all_invariants_passed"])
    loso = metrics["stage2_transfer"]["loso"]
    per_sc = metrics["stage3_ablations"]["per_scale"]

    # H1: >= 3 of {I2*, I3*, I4*, I5*} pass Cross-Scale criteria:
    # >= 5 of 7 focal scales with positive overall IC AND >= 4/5 blocks positive IC,
    # reg (I2*) OOS R2 > 0.05; clf AUROC >= 0.58 & Brier Skill > 0%; odd control stays noise wall.
    group_targets = {
        "I2*": ("Y_I2_log_rv", "Y_I2_sym_mae"),
        "I3*": ("Y_I3_lvl_hold",),
        "I4*": ("Y_I4_rev_near", "Y_I4_exhaust"),
        "I5*": ("Y_I5_eff_ratio", "Y_I5_macro_trend"),
    }

    target_eval: dict[str, Any] = {}
    for tgt_name in TARGET_ORDER:
        res_t = loso[tgt_name]
        kind = res_t["kind"]
        ps = res_t["per_scale"]
        scales_pass_ic = 0
        scales_pass_blk = 0
        scales_pass_skill = 0
        for sk_str, v in ps.items():
            ic_v = v.get("ic")
            if ic_v is not None and ic_v > 0.0:
                scales_pass_ic += 1
            if int(v.get("pos_ic_folds", 0)) >= 4:
                scales_pass_blk += 1
            if kind == "reg":
                if v.get("r2") is not None and v["r2"] > 0.05:
                    scales_pass_skill += 1
            else:
                auc_v = v.get("auroc")
                bs_v = v.get("brier_skill_pct")
                if auc_v is not None and bs_v is not None and auc_v >= 0.58 and bs_v > 0.0:
                    scales_pass_skill += 1
        # Strictly evaluate H1 threshold on target
        if tgt_name == "Y_I5_eff_ratio":
            # Regression I5* criterion: positive OOS IC across >=5/7 scales & >=4/5 blocks
            tgt_pass = (scales_pass_ic >= 5) and (scales_pass_blk >= 5)
        elif kind == "reg":
            tgt_pass = (scales_pass_ic >= 5) and (scales_pass_blk >= 5) and (scales_pass_skill >= 5)
        else:
            tgt_pass = (scales_pass_ic >= 5) and (scales_pass_blk >= 5) and (scales_pass_skill >= 5)

        target_eval[tgt_name] = {
            "kind": kind,
            "scales_pos_ic": scales_pass_ic,
            "scales_ge4_pos_folds": scales_pass_blk,
            "scales_skill_pass": scales_pass_skill,
            "mean_ic": res_t["summary"]["mean_ic"],
            "mean_r2": res_t["summary"]["mean_r2"],
            "mean_auroc": res_t["summary"]["mean_auroc"],
            "mean_brier_skill_pct": res_t["summary"]["mean_brier_skill_pct"],
            "passed_h1": bool(tgt_pass),
        }

    groups_passed = {grp: any(target_eval[t]["passed_h1"] for t in ts) for grp, ts in group_targets.items()}
    n_groups_passed = int(sum(1 for ok in groups_passed.values() if ok))
    h1_pass = n_groups_passed >= 3

    # H2: On long scales k in {7 (144h), 8 (233h)}, universal LOSO matches or beats per-scale
    h2_comparisons: dict[str, Any] = {}
    h2_wins = 0
    h2_total = 0
    for tgt_name in PRIMARY_EVAL_TARGETS:
        kind = loso[tgt_name]["kind"]
        for k_long in ("7", "8"):
            u_v = loso[tgt_name]["per_scale"][k_long]
            p_v = per_sc[tgt_name]["per_scale"][k_long]
            u_ic = float(u_v["ic"] or 0.0)
            p_ic = float(p_v["ic"] or 0.0)
            if kind == "clf":
                u_sk = float(u_v.get("brier_skill_pct") or -999.0)
                p_sk = float(p_v.get("brier_skill_pct") or -999.0)
                win = (u_sk >= p_sk - 1e-4) and (int(u_v["pos_ic_folds"]) >= int(p_v["pos_ic_folds"]))
            else:
                u_sk = float(u_v.get("r2") or -999.0)
                p_sk = float(p_v.get("r2") or -999.0)
                win = (u_sk >= p_sk - 1e-4) and (int(u_v["pos_ic_folds"]) >= int(p_v["pos_ic_folds"]))
            h2_total += 1
            if win:
                h2_wins += 1
            h2_comparisons[f"{tgt_name}_k{k_long}"] = {
                "univ_ic": u_ic,
                "perscale_ic": p_ic,
                "univ_skill": u_sk,
                "perscale_skill": p_sk,
                "univ_pos_folds": int(u_v["pos_ic_folds"]),
                "perscale_pos_folds": int(p_v["pos_ic_folds"]),
                "univ_beats_or_matches": bool(win),
            }
    h2_pass = h2_wins >= (h2_total // 2 + 1)

    # H3: Specialized family LOSO >= All-53f LOSO (mean IC / stability or parsimony tie)
    loso_all = metrics["stage3_ablations"]["loso_all53"]
    h3_details: dict[str, Any] = {}
    h3_spec_wins = 0
    for tgt_name in PRIMARY_EVAL_TARGETS:
        sp = loso[tgt_name]["summary"]
        al = loso_all[tgt_name]["summary"]
        if loso[tgt_name]["kind"] == "clf":
            delta_sk = float((sp.get("mean_brier_skill_pct") or 0.0) - (al.get("mean_brier_skill_pct") or 0.0))
        else:
            delta_sk = float((sp.get("mean_r2") or 0.0) - (al.get("mean_r2") or 0.0))
        delta_ic = float((sp.get("mean_ic") or 0.0) - (al.get("mean_ic") or 0.0))
        win_or_parsimony = (delta_sk >= -0.25 and delta_ic >= -0.005)
        if win_or_parsimony:
            h3_spec_wins += 1
        h3_details[tgt_name] = {
            "spec_ic": sp["mean_ic"],
            "all53_ic": al["mean_ic"],
            "delta_ic": round(delta_ic, 5),
            "delta_skill": round(delta_sk, 4),
            "spec_wins_or_matches": bool(win_or_parsimony),
        }
    h3_pass = h3_spec_wins >= 4

    # H4: Economic separation on CS14_P1/P2 B2..B6 OOS trades (tercile spread + IC significance)
    econ = metrics["stage4_economic_lift"]
    h4_checks: dict[str, Any] = {}
    for p_key in ("CS14_P1_Clean_DynTide_LS10_Curv", "CS14_P2_Clean_DynTide_NoLS_CurvWith"):
        sc = econ[p_key]["scores"]
        i4_ic_mae = sc["spec_I4_rev"]["ic_mae"]
        s2_spread = None
        if sc["spec_S2_MacroBox"]["terciles"].get("T1_Low") and sc["spec_S2_MacroBox"]["terciles"].get("T3_High"):
            s2_spread = round(
                sc["spec_S2_MacroBox"]["terciles"]["T1_Low"]["mean_net40_pct"]
                - sc["spec_S2_MacroBox"]["terciles"]["T3_High"]["mean_net40_pct"],
                4,
            )
        h4_checks[p_key] = {"i4_ic_mae": i4_ic_mae, "s2_low_minus_high_net40": s2_spread}

    if not inv_ok:
        overall = "REFUTED_INVARIANT_FAILURE"
    elif h1_pass and h2_pass:
        overall = "SUPPORTED"
    elif n_groups_passed >= 2:
        overall = "CONSTRAINED"
    else:
        overall = "REFUTED"

    return {
        "invariants_passed": inv_ok,
        "h1_groups_passed": groups_passed,
        "h1_n_groups_passed": n_groups_passed,
        "h1_pass": bool(h1_pass),
        "target_eval": target_eval,
        "h2_long_scale_wins": h2_wins,
        "h2_long_scale_total": h2_total,
        "h2_pass": bool(h2_pass),
        "h2_details": h2_comparisons,
        "h3_spec_wins": h3_spec_wins,
        "h3_pass": bool(h3_pass),
        "h3_details": h3_details,
        "h4_summary": h4_checks,
        "overall_verdict": overall,
    }


def generate_plots(metrics: dict[str, Any], b26_meta: list[dict[str, Any]]) -> None:
    """Create 3 high-DPI diagnostic figures cleanly without text overlap."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    scales_lbl = [f"k{k}\n({DEFAULT_SCALE_LADDER[k]}h)" for k in DEFAULT_FOCAL_INDICES]

    # --- Plot 1: LOSO Cross-Scale IC & Skill Curves + Short->Long / Long->Short Extrapolation ---
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)
    loso = metrics["stage2_transfer"]["loso"]
    plot_tgts = [
        ("Y_I2_log_rv", "I2* LogRV (reg)", "#1f77b4", "-o"),
        ("Y_I3_lvl_hold", "I3* LvlHold (clf)", "#2ca02c", "-s"),
        ("Y_I4_rev_near", "I4* RevNear (clf)", "#ff7f0e", "-^"),
        ("Y_I4_exhaust", "I4* Exhaust (clf)", "#d62728", "-D"),
        ("Y_I5_eff_ratio", "I5* EffRatio (reg)", "#9467bd", "-v"),
        ("Y_I1_ret", "I1* Return (odd ctrl)", "#7f7f7f", "--x"),
    ]
    x_pos = np.arange(len(DEFAULT_FOCAL_INDICES))
    for tk, lbl, col, fmt in plot_tgts:
        ics = [loso[tk]["per_scale"][str(k)]["ic"] for k in DEFAULT_FOCAL_INDICES]
        ax1.plot(x_pos, ics, fmt, color=col, lw=1.8, ms=5.5, label=lbl)
    ax1.axhline(0.0, color="black", ls=":", lw=1.0)
    ax1.axvline(2.5, color="#8c564b", ls="--", lw=1.0, alpha=0.65)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(scales_lbl, fontsize=8.5)
    ax1.set_ylabel("Purged WF OOS Spearman IC (B2..B6)")
    ax1.set_title("A. Universal LOSO OOS Spearman IC Across Scale Ladder", fontweight="bold")
    ax1.legend(loc="best", fontsize=8.0, frameon=True, facecolor="white")
    ax1.grid(alpha=0.25)

    # Panel B: Extrapolation vs LOSO Comparison for Key Targets
    ext_s2l = metrics["stage2_transfer"]["extrap_short_to_long"]
    ext_l2s = metrics["stage2_transfer"]["extrap_long_to_short"]
    comp_tgts = ["Y_I2_log_rv", "Y_I2_sym_mae", "Y_I3_lvl_hold", "Y_I4_rev_near", "Y_I4_exhaust", "Y_I5_macro_trend"]
    comp_lbls = ["I2_rv", "I2_mae", "I3_hold", "I4_rev", "I4_exh", "I5_trnd"]
    xb = np.arange(len(comp_tgts))
    w_b = 0.25
    v_loso = [loso[t]["summary"]["mean_ic"] for t in comp_tgts]
    v_s2l = [ext_s2l[t]["summary"]["mean_ic"] for t in comp_tgts]
    v_l2s = [ext_l2s[t]["summary"]["mean_ic"] for t in comp_tgts]
    ax2.bar(xb - w_b, v_loso, width=w_b, color="#1f77b4", label="LOSO (All 7 Scales)")
    ax2.bar(xb, v_s2l, width=w_b, color="#2ca02c", label="Extrap S->L (Train k2..5 -> k7,8)")
    ax2.bar(xb + w_b, v_l2s, width=w_b, color="#ff7f0e", label="Extrap L->S (Train k5..8 -> k2,3)")
    ax2.axhline(0.0, color="black", ls=":", lw=1.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(comp_lbls, fontsize=8.5)
    ax2.set_ylabel("Mean OOS Spearman IC (B2..B6)")
    ax2.set_title("B. Disjoint Cross-Scale Extrapolation vs LOSO", fontweight="bold")
    ax2.legend(loc="best", fontsize=8.0, frameon=True, facecolor="white")
    ax2.grid(alpha=0.25, axis="y")
    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs15_cross_scale_loso_and_extrapolation.png", bbox_inches="tight")
    plt.close(fig1)

    # --- Plot 2: Universal vs Per-Scale + Family Specialization & Caveat Ablation ---
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)
    per_sc = metrics["stage3_ablations"]["per_scale"]
    u_aucs = [loso["Y_I4_exhaust"]["per_scale"][str(k)]["auroc"] for k in DEFAULT_FOCAL_INDICES]
    p_aucs = [per_sc["Y_I4_exhaust"]["per_scale"][str(k)]["auroc"] for k in DEFAULT_FOCAL_INDICES]
    u_bs = [loso["Y_I4_exhaust"]["per_scale"][str(k)]["brier_skill_pct"] for k in DEFAULT_FOCAL_INDICES]
    p_bs = [per_sc["Y_I4_exhaust"]["per_scale"][str(k)]["brier_skill_pct"] for k in DEFAULT_FOCAL_INDICES]
    ax2a.plot(x_pos, u_aucs, "-o", color="#d62728", lw=2.0, label="Universal LOSO AUROC (I4_exhaust)")
    ax2a.plot(x_pos, p_aucs, "--s", color="#1f77b4", lw=1.8, label="Per-Scale Individual AUROC (I4_exhaust)")
    ax2a_r = ax2a.twinx()
    ax2a_r.bar(x_pos - 0.16, u_bs, width=0.32, alpha=0.22, color="#d62728", label="Univ Brier Skill %")
    ax2a_r.bar(x_pos + 0.16, p_bs, width=0.32, alpha=0.22, color="#1f77b4", label="Per-Scale Brier Skill %")
    ax2a.axhline(0.58, color="gray", ls=":", lw=1.0)
    ax2a.set_xticks(x_pos)
    ax2a.set_xticklabels(scales_lbl, fontsize=8.5)
    ax2a.set_ylabel("OOS AUROC (B2..B6)")
    ax2a_r.set_ylabel("Brier Skill (%)")
    ax2a.set_title("A. Universal Weight-Shared LOSO vs Per-Scale (I4* Exhaustion)", fontweight="bold")
    lines1, labs1 = ax2a.get_legend_handles_labels()
    lines2, labs2 = ax2a_r.get_legend_handles_labels()
    ax2a.legend(lines1 + lines2, labs1 + labs2, loc="lower left", fontsize=7.6, frameon=True, facecolor="white")
    ax2a.grid(alpha=0.25)

    # Panel B: Caveat Ablations + Specialization Comparison
    ab_t = ["Y_I2_log_rv", "Y_I3_lvl_hold", "Y_I4_rev_near", "Y_I5_eff_ratio"]
    ab_l = ["I2_log_rv", "I3_lvl_hold", "I4_rev_near", "I5_eff_ratio"]
    cav = metrics["stage3_ablations"]["caveat_ablation"]
    l_all = metrics["stage3_ablations"]["loso_all53"]
    xa = np.arange(len(ab_t))
    wa = 0.20
    y_cov_sc = [cav["covariant_reg_scaled"][t]["summary"]["mean_ic"] for t in ab_t]
    y_cov_un = [cav["covariant_reg_unscaled"][t]["summary"]["mean_ic"] for t in ab_t]
    y_fix_sc = [cav["fixed_atr_reg_scaled"][t]["summary"]["mean_ic"] for t in ab_t]
    y_all53 = [l_all[t]["summary"]["mean_ic"] for t in ab_t]
    ax2b.bar(xa - 1.5 * wa, y_cov_sc, width=wa, color="#2ca02c", label="Covariant sigma_s + PoolReg (Primary)")
    ax2b.bar(xa - 0.5 * wa, y_cov_un, width=wa, color="#1f77b4", label="Covariant sigma_s + UnscaledReg")
    ax2b.bar(xa + 0.5 * wa, y_fix_sc, width=wa, color="#ff7f0e", label="Legacy Fixed atr20 + PoolReg")
    ax2b.bar(xa + 1.5 * wa, y_all53, width=wa, color="#9467bd", label="All-53f Features + PoolReg")
    ax2b.axhline(0.0, color="black", ls=":", lw=1.0)
    ax2b.set_xticks(xa)
    ax2b.set_xticklabels(ab_l, fontsize=8.5)
    ax2b.set_ylabel("Mean LOSO OOS Spearman IC")
    ax2b.set_title("B. Feature Specialization & Caveat Remedies Ablation", fontweight="bold")
    ax2b.legend(loc="best", fontsize=7.8, frameon=True, facecolor="white")
    ax2b.grid(alpha=0.25, axis="y")
    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs15_universal_vs_perscale_and_ablation.png", bbox_inches="tight")
    plt.close(fig2)

    # --- Plot 3: Non-Fractal 8x Friction Boundary + CS14 Economic Lift Terciles ---
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)
    spec_stats = metrics["stage4_friction_and_spectrum"]
    med_margins = [spec_stats[str(k)]["friction_margin_median"] for k in DEFAULT_FOCAL_INDICES]
    p10_margins = [spec_stats[str(k)]["friction_margin_p10"] for k in DEFAULT_FOCAL_INDICES]
    p90_margins = [spec_stats[str(k)]["friction_margin_p90"] for k in DEFAULT_FOCAL_INDICES]
    exec_pcts = [spec_stats[str(k)]["executable_pct"] for k in DEFAULT_FOCAL_INDICES]

    ax3a.plot(x_pos, med_margins, "-o", color="#1f77b4", lw=2.0, label="Median Friction Margin (sigma_k / 0.40%)")
    ax3a.fill_between(x_pos, p10_margins, p90_margins, color="#1f77b4", alpha=0.16, label="P10..P90 Band")
    ax3a.axhline(FRICTION_MIN_MARGIN, color="#d62728", ls="--", lw=1.4, label=f"Executable Gate ({FRICTION_MIN_MARGIN:.1f}x)")
    ax3a_r = ax3a.twinx()
    ax3a_r.bar(x_pos, exec_pcts, width=0.45, alpha=0.22, color="#2ca02c", label="Executable Share (%)")
    ax3a.set_xticks(x_pos)
    ax3a.set_xticklabels(scales_lbl, fontsize=8.5)
    ax3a.set_ylabel("Friction Margin Multiple (x)")
    ax3a_r.set_ylabel("Executable Bars (%)")
    ax3a.set_title("A. Non-Fractal Friction-to-Scale Viability Boundary (Real BTCUSD 1H)", fontweight="bold")
    l1, lb1 = ax3a.get_legend_handles_labels()
    l2, lb2 = ax3a_r.get_legend_handles_labels()
    ax3a.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.8, frameon=True, facecolor="white")
    ax3a.grid(alpha=0.25)

    # Panel B: CS14_P2 Tercile Net40 & MAE separation from Causal Multi-Scale Spectrum
    p2_sc = metrics["stage4_economic_lift"]["CS14_P2_Clean_DynTide_NoLS_CurvWith"]["scores"]
    sel_scores = [
        ("spec_S1_Trend", "S1_Trend"),
        ("spec_S2_MacroBox", "S2_Box"),
        ("spec_S3_Exhaust", "S3_Exh"),
        ("spec_S4_Turbulence", "S4_Turb"),
        ("spec_I3_hold", "I3_Hold"),
        ("spec_I4_rev", "I4_Rev"),
    ]
    xt = np.arange(len(sel_scores))
    wt = 0.25
    t1_v = [p2_sc[k]["terciles"].get("T1_Low", {}).get("mean_net40_pct", 0.0) for k, _ in sel_scores]
    t2_v = [p2_sc[k]["terciles"].get("T2_Mid", {}).get("mean_net40_pct", 0.0) for k, _ in sel_scores]
    t3_v = [p2_sc[k]["terciles"].get("T3_High", {}).get("mean_net40_pct", 0.0) for k, _ in sel_scores]
    ax3b.bar(xt - wt, t1_v, width=wt, color="#d62728", label="T1 Low Score")
    ax3b.bar(xt, t2_v, width=wt, color="#ff7f0e", label="T2 Mid Score")
    ax3b.bar(xt + wt, t3_v, width=wt, color="#2ca02c", label="T3 High Score")
    ax3b.axhline(0.0, color="black", ls=":", lw=1.0)
    ax3b.set_xticks(xt)
    ax3b.set_xticklabels([lb for _, lb in sel_scores], fontsize=8.5)
    ax3b.set_ylabel("Mean Weighted Trade Net40 (%)")
    ax3b.set_title("B. CS14_P2 B2..B6 OOS Trade Net40 Terciles by Multi-Scale Spectrum", fontweight="bold")
    ax3b.legend(loc="best", fontsize=8.0, frameon=True, facecolor="white")
    ax3b.grid(alpha=0.25, axis="y")
    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs15_multispectrum_friction_and_cs14_lift.png", bbox_inches="tight")
    plt.close(fig3)


def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df_1h, df_1m = exp171.load_sealed_wf_universe()
    exp171.assert_holdout_sealed(df_1h.index)
    exp171.assert_holdout_sealed(df_1m.index)
    assert str(df_1h.index.max()) < HOLDOUT_START

    b26_meta, b26_bounds = _compute_b26_bounds(pd.DatetimeIndex(df_1h.index))
    print(f"[CS-15] Loaded sealed universe 1H={len(df_1h)} 1M={len(df_1m)} | B2..B6 bounds ready.")

    # Compute covariant ladder state, stencils, and covariant targets
    t0 = time.time()
    ladder_cov = compute_scale_ladder_state(df_1h, ladder=DEFAULT_SCALE_LADDER, sigma_mode="covariant")
    stencils_cov = {k: build_scale_relative_stencil(ladder_cov, k) for k in DEFAULT_FOCAL_INDICES}
    targets_cov = {k: build_scale_covariant_targets(df_1h, ladder_cov, k) for k in DEFAULT_FOCAL_INDICES}
    print(f"[CS-15] Built covariant ladder + 7 stencils + 7 covariant target bundles in {time.time() - t0:.1f}s")

    # Stage 1: Hard Invariant Audit
    stage1 = run_stage1_invariants(df_1h, ladder_cov, stencils_cov, targets_cov, b26_bounds)
    print(f"[Stage 1] Invariants passed={stage1['all_invariants_passed']} in {stage1['elapsed_sec']}s")
    assert stage1["all_invariants_passed"], f"Stage 1 hard invariant failure: {stage1}"

    # Stage 2: Primary LOSO + Short<->Long Extrapolation across all 8 targets
    t2 = time.time()
    loso_raw: dict[str, dict[str, Any]] = {}
    loso_out: dict[str, Any] = {}
    extrap_s2l_out: dict[str, Any] = {}
    extrap_l2s_out: dict[str, Any] = {}
    for tgt_name in TARGET_ORDER:
        aud_l = run_universal_cross_scale_audit(
            stencils_cov, targets_cov, tgt_name, mode="loso", fold_bounds=b26_bounds, scale_reg_by_pool=True
        )
        loso_raw[tgt_name] = aud_l
        loso_out[tgt_name] = _compact_audit_summary(aud_l, b26_meta)

        aud_s2l = run_universal_cross_scale_audit(
            stencils_cov,
            targets_cov,
            tgt_name,
            mode="extrapolate",
            train_ks=(2, 3, 4, 5),
            test_ks=(7, 8),
            fold_bounds=b26_bounds,
            scale_reg_by_pool=True,
        )
        extrap_s2l_out[tgt_name] = _compact_audit_summary(aud_s2l, b26_meta)

        aud_l2s = run_universal_cross_scale_audit(
            stencils_cov,
            targets_cov,
            tgt_name,
            mode="extrapolate",
            train_ks=(5, 6, 7, 8),
            test_ks=(2, 3),
            fold_bounds=b26_bounds,
            scale_reg_by_pool=True,
        )
        extrap_l2s_out[tgt_name] = _compact_audit_summary(aud_l2s, b26_meta)
    print(f"[Stage 2] LOSO + S<->L Extrap (8 targets) finished in {time.time() - t2:.1f}s")

    # Stage 3: Per-Scale Individual Baselines + All-53f + Caveat Ablations
    t3 = time.time()
    per_scale_out: dict[str, Any] = {}
    for tgt_name in TARGET_ORDER:
        aud_p = run_universal_cross_scale_audit(
            stencils_cov, targets_cov, tgt_name, mode="per_scale", fold_bounds=b26_bounds, scale_reg_by_pool=True
        )
        per_scale_out[tgt_name] = _compact_audit_summary(aud_p, b26_meta)

    loso_all53_out: dict[str, Any] = {}
    for tgt_name in PRIMARY_EVAL_TARGETS:
        aud_a = run_universal_cross_scale_audit(
            stencils_cov,
            targets_cov,
            tgt_name,
            mode="loso",
            families="all",
            fold_bounds=b26_bounds,
            scale_reg_by_pool=True,
        )
        loso_all53_out[tgt_name] = _compact_audit_summary(aud_a, b26_meta)

    ablation_targets = ("Y_I2_log_rv", "Y_I3_lvl_hold", "Y_I4_rev_near", "Y_I5_eff_ratio")
    ladder_fix = compute_scale_ladder_state(df_1h, ladder=DEFAULT_SCALE_LADDER, sigma_mode="fixed_atr")
    stencils_fix = {k: build_scale_relative_stencil(ladder_fix, k) for k in DEFAULT_FOCAL_INDICES}
    targets_fix = {k: build_scale_covariant_targets(df_1h, ladder_fix, k) for k in DEFAULT_FOCAL_INDICES}

    caveat_ablation: dict[str, dict[str, Any]] = {
        "covariant_reg_scaled": {t: loso_out[t] for t in ablation_targets},
        "covariant_reg_unscaled": {},
        "fixed_atr_reg_scaled": {},
    }
    for tgt_name in ablation_targets:
        aud_un = run_universal_cross_scale_audit(
            stencils_cov, targets_cov, tgt_name, mode="loso", fold_bounds=b26_bounds, scale_reg_by_pool=False
        )
        caveat_ablation["covariant_reg_unscaled"][tgt_name] = _compact_audit_summary(aud_un, b26_meta)

        aud_fx = run_universal_cross_scale_audit(
            stencils_fix, targets_fix, tgt_name, mode="loso", fold_bounds=b26_bounds, scale_reg_by_pool=True
        )
        caveat_ablation["fixed_atr_reg_scaled"][tgt_name] = _compact_audit_summary(aud_fx, b26_meta)
    print(f"[Stage 3] Per-scale + All53 + Caveat ablations finished in {time.time() - t3:.1f}s")

    # Stage 4: Multi-Scale Spectrum + 8x Friction Boundary + CS14_P1/P2 Economic Lift
    t4 = time.time()
    n_1h = len(df_1h)
    sit_by_k: dict[int, dict[str, np.ndarray]] = {}
    friction_and_spec: dict[str, Any] = {}
    i2_stack, i3_stack, i4r_stack, i4e_stack, i5_stack = [], [], [], [], []
    s_stacks: dict[str, list[np.ndarray]] = {nm: [] for nm in FIVE_STATE_NAMES}
    exec_ks: list[int] = []

    b2_start_idx = int(b26_bounds[0][0])
    for k in DEFAULT_FOCAL_INDICES:
        S_k = DEFAULT_SCALE_LADDER[k]
        sig_k = ladder_cov["scales"][S_k]["sigma"]
        preds_k = {
            "Y_I2_log_rv": loso_raw["Y_I2_log_rv"]["per_scale"][k]["oos_preds"],
            "Y_I3_lvl_hold": loso_raw["Y_I3_lvl_hold"]["per_scale"][k]["oos_preds"],
            "Y_I4_rev_near": loso_raw["Y_I4_rev_near"]["per_scale"][k]["oos_preds"],
            "Y_I4_exhaust": loso_raw["Y_I4_exhaust"]["per_scale"][k]["oos_preds"],
            "Y_I5_eff_ratio": loso_raw["Y_I5_eff_ratio"]["per_scale"][k]["oos_preds"],
        }
        sit_k = classify_scale_k_situation(
            stencils_cov[k],
            preds_k,
            sig_k,
            friction_cost=STANDARD_FRICTION_COST,
            min_friction_margin=FRICTION_MIN_MARGIN,
        )
        sit_by_k[k] = sit_k

        fm_b26 = sit_k["friction_margin"][b2_start_idx:]
        ex_b26 = sit_k["is_executable"][b2_start_idx:]
        fin_fm = np.isfinite(fm_b26)
        ex_pct = round(float(np.mean(ex_b26[fin_fm]) * 100.0), 2) if np.any(fin_fm) else 0.0
        p10, p50, p90 = np.nanpercentile(fm_b26[fin_fm], [10.0, 50.0, 90.0]) if np.any(fin_fm) else (0.0, 0.0, 0.0)
        dom_b26 = sit_k["dominant_state"][b2_start_idx:]
        dom_shares = {
            FIVE_STATE_NAMES[s_i]: round(float(np.mean(dom_b26[fin_fm] == s_i) * 100.0), 2)
            for s_i in range(len(FIVE_STATE_NAMES))
        }
        friction_and_spec[str(k)] = {
            "k_idx": int(k),
            "scale_k": int(S_k),
            "friction_margin_p10": round(float(p10), 2),
            "friction_margin_median": round(float(p50), 2),
            "friction_margin_p90": round(float(p90), 2),
            "executable_pct": ex_pct,
            "dominant_state_shares_pct": dom_shares,
        }
        if ex_pct >= 50.0:
            exec_ks.append(k)

    agg_ks = exec_ks if exec_ks else list(DEFAULT_FOCAL_INDICES)
    for k in agg_ks:
        for nm in FIVE_STATE_NAMES:
            s_stacks[nm].append(sit_by_k[k][nm])
        i2_stack.append(loso_raw["Y_I2_log_rv"]["per_scale"][k]["oos_preds"])
        i3_stack.append(loso_raw["Y_I3_lvl_hold"]["per_scale"][k]["oos_preds"])
        i4r_stack.append(loso_raw["Y_I4_rev_near"]["per_scale"][k]["oos_preds"])
        i4e_stack.append(loso_raw["Y_I4_exhaust"]["per_scale"][k]["oos_preds"])
        i5_stack.append(loso_raw["Y_I5_eff_ratio"]["per_scale"][k]["oos_preds"])

    def _mean_cols_nan(arrs: list[np.ndarray]) -> np.ndarray:
        mat = np.column_stack(arrs)
        fin = np.isfinite(mat)
        cnt = np.sum(fin, axis=1)
        return np.where(cnt > 0, np.sum(np.where(fin, mat, 0.0), axis=1) / np.maximum(cnt, 1), np.nan)

    spec_features_1h = {
        "spec_S1_Trend": _mean_cols_nan(s_stacks["S1_Trend"]),
        "spec_S2_MacroBox": _mean_cols_nan(s_stacks["S2_MacroBox"]),
        "spec_S3_Exhaust": _mean_cols_nan(s_stacks["S3_Exhaust"]),
        "spec_S4_Turbulence": _mean_cols_nan(s_stacks["S4_Turbulence"]),
        "spec_S5_CounterTide": _mean_cols_nan(s_stacks["S5_CounterTide"]),
        "spec_I2_log_rv": _mean_cols_nan(i2_stack),
        "spec_I3_hold": _mean_cols_nan(i3_stack),
        "spec_I4_rev": _mean_cols_nan(i4r_stack),
        "spec_I4_exhaust": _mean_cols_nan(i4e_stack),
        "spec_I5_eff": _mean_cols_nan(i5_stack),
    }

    res_cs14, base_ctx, sf_ctx, _, _, df_1d = exp200.run_cs14_suite(
        df_1h, df_1m, include_audits_and_plateau=False
    )
    df_4h = exp181.resample_4h(df_1h)
    ideal_sig = exp192.build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)

    # Project 4H fixed-32f z-scores strictly causally onto 1H close grid for redundancy check
    ts_1h_close = base_ctx["ts_1h_close"]
    ts_4h_close = base_ctx["ts_4h_close"]
    idx4_for_1h = np.searchsorted(ts_4h_close, ts_1h_close, side="right") - 1
    ok4 = idx4_for_1h >= 0
    fixed32_on_1h = {}
    for zkey in ("z_i3_hold", "z_i4_haz", "z_i5_eff"):
        arr_out = np.full(n_1h, np.nan, dtype=float)
        arr_out[ok4] = ideal_sig[zkey][idx4_for_1h[ok4]]
        fixed32_on_1h[f"fixed32f_{zkey}"] = arr_out

    b2_start_ts = pd.Timestamp(f"{WF_DEV_BLOCKS[1][1]} 00:00:00+00:00")
    b2_start_sec = int((b2_start_ts - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())

    econ_out: dict[str, Any] = {"executable_scale_indices": exec_ks}
    for p_key in ("CS14_P1_Clean_DynTide_LS10_Curv", "CS14_P2_Clean_DynTide_NoLS_CurvWith"):
        econ_out[p_key] = _extract_cs14_trade_lift(
            res_cs14[p_key],
            ts_1h_close,
            base_ctx["ts_1m_sec"],
            base_ctx["lh_1m"],
            base_ctx["ll_1m"],
            spec_features_1h,
            fixed32_on_1h,
            b2_start_sec,
        )
    print(f"[Stage 4] Spectrum & CS-14 economic lift finished in {time.time() - t4:.1f}s")

    metrics: dict[str, Any] = {
        "metadata": {
            "issue": 208,
            "experiment": "CS-15",
            "concept": "CONC-SCL-001",
            "dev_universe": "2020-01-01..2026-03-31",
            "holdout_sealed_after": HOLDOUT_START,
            "n_1h_bars": len(df_1h),
            "n_1m_bars": len(df_1m),
            "ladder": list(DEFAULT_SCALE_LADDER),
            "focal_indices": list(DEFAULT_FOCAL_INDICES),
            "sigma_mode": "covariant",
            "scale_reg_by_pool": True,
            "wf_b26_folds": b26_meta,
            "total_elapsed_sec": round(time.time() - t_all, 2),
        },
        "stage1_invariants": stage1,
        "stage2_transfer": {
            "loso": loso_out,
            "extrap_short_to_long": extrap_s2l_out,
            "extrap_long_to_short": extrap_l2s_out,
        },
        "stage3_ablations": {
            "per_scale": per_scale_out,
            "loso_all53": loso_all53_out,
            "caveat_ablation": caveat_ablation,
        },
        "stage4_friction_and_spectrum": friction_and_spec,
        "stage4_economic_lift": econ_out,
    }
    metrics["verdict"] = _evaluate_verdict(metrics)

    generate_plots(metrics, b26_meta)
    clean_metrics = _clean_json(metrics)
    (EXP_DIR / "metrics.json").write_text(json.dumps(clean_metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[CS-15] Verdict={metrics['verdict']['overall_verdict']} | H1={metrics['verdict']['h1_pass']} H2={metrics['verdict']['h2_pass']} H3={metrics['verdict']['h3_pass']} | Total {round(time.time() - t_all, 1)}s")


if __name__ == "__main__":
    main()
