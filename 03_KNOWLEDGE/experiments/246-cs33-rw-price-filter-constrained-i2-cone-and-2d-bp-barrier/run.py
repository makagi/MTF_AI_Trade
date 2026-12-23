#!/usr/bin/env python3
"""CS-33 (Issue #246): True-Null RW_Price_Filter, MinT Constrained Latent-Price Reconciliation,
Causal I2* Heteroskedastic Distributional Reach Cone & 2D Multi-Scale First-Passage Barrier Audit.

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
from scipy.special import erf
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
PLOTS_DIR = EXP_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPO_ROOT = EXP_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import HOLDOUT_START, WF_DEV_BLOCKS
from src.mtf_bb_field import invert_ohlc_log_dual
from src.scale_relative import (
    EXTENDED_CASCADE_LADDER,
    compute_scale_ladder_state,
)
from src.zlema_sr_field import (
    ZLEMA_ULTRA_LADDER,
    compute_rw_price_deterministic_ladder,
    compute_rw_price_filter_zlema,
    compute_zlema_cascade_state,
    compute_zlema_log,
    compute_zlema_pair_ladder,
    compute_zlema_projected_reach_field,
    compute_zlema_sr_ladder,
    reconcile_zlema_mint_latent_price,
    zlema_innovation_response,
)

plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 145,
    "font.size": 8.2,
})


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs33", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp196 = _load_mod("exp196_cs33", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp220 = _load_mod("exp220_cs33", "03_KNOWLEDGE/experiments/220-cs20-mor212h2-ix-s2box-i2rv/run.py")
exp236 = _load_mod("exp236_cs33", "03_KNOWLEDGE/experiments/236-cs28-sitpyr-fast-s3-surgical-audit/run.py")
exp244 = _load_mod("exp244_cs33", "03_KNOWLEDGE/experiments/244-cs32-2branch-iterative-zlema-and-ignition-audit/run.py")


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
        v = float(obj)
        return None if not np.isfinite(v) else v
    return obj


def _block_ids(ts_idx: pd.DatetimeIndex) -> np.ndarray:
    out = np.full(len(ts_idx), 6, dtype=np.int8)
    for bi, (_, bs, be) in enumerate(WF_DEV_BLOCKS, start=1):
        m = (ts_idx >= pd.Timestamp(bs, tz="UTC")) & (ts_idx <= pd.Timestamp(be, tz="UTC") + pd.Timedelta(hours=23, minutes=59))
        out[m] = bi
    return out


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def crps_gaussian(y: np.ndarray, mu: np.ndarray, sig: np.ndarray) -> np.ndarray:
    s = np.maximum(sig, 1e-9)
    z = (y - mu) / s
    return s * (z * (2.0 * _norm_cdf(z) - 1.0) + 2.0 * _norm_pdf(z) - 1.0 / math.sqrt(math.pi))


def build_odd_innovation_features(
    k: int,
    z_lad: dict[str, Any],
    z_pair: dict[int, dict[str, np.ndarray]],
    sr_lad: dict[str, Any],
    enh_k: dict[str, np.ndarray],
) -> np.ndarray:
    """Strictly causal, strictly ODD 12-feature matrix for pure future-price innovation."""
    S_k = int(ZLEMA_ULTRA_LADDER[k])
    S_m1 = int(ZLEMA_ULTRA_LADDER[k - 1])
    S_p1 = int(ZLEMA_ULTRA_LADDER[k + 1])
    S_p4 = int(ZLEMA_ULTRA_LADDER[min(len(EXTENDED_CASCADE_LADDER) - 1, k + 4)])
    zsd = z_lad["scales"][S_k]
    sd = sr_lad["scales"][S_k]
    sd_p1 = sr_lad["scales"][S_p1]
    sd_p4 = sr_lad["scales"][S_p4]
    sig_s = np.where(np.isfinite(zsd["sigma"]) & (zsd["sigma"] > 1e-8), zsd["sigma"], np.nan)
    return np.column_stack([
        zsd["dist"], zsd["vel"], zsd["acc"],
        z_pair[k]["gap_signed"],
        (z_lad["scales"][S_m1]["z"] - zsd["z"]) / sig_s,
        sd["pos"], sd_p1["pos"], enh_k["enh_z_in_bb_raw"],
        sd["stoch_d"], enh_k["enh_stoch_slope_raw"], sd["afs_slope"], sd_p4["slope_mid"],
    ])


def build_even_vol_features(
    k: int,
    z_lad: dict[str, Any],
    z_pair: dict[int, dict[str, np.ndarray]],
    sr_lad: dict[str, Any],
    enh_k: dict[str, np.ndarray],
) -> np.ndarray:
    """Strictly causal, strictly EVEN 17-feature matrix for I2* heteroskedastic scale & 80% Reach Cone."""
    S_k = int(ZLEMA_ULTRA_LADDER[k])
    S_m1 = int(ZLEMA_ULTRA_LADDER[k - 1])
    S_p1 = int(ZLEMA_ULTRA_LADDER[k + 1])
    S_p4 = int(ZLEMA_ULTRA_LADDER[min(len(EXTENDED_CASCADE_LADDER) - 1, k + 4)])
    sd, sd_m1, sd_p1, sd_p4 = sr_lad["scales"][S_k], sr_lad["scales"][S_m1], sr_lad["scales"][S_p1], sr_lad["scales"][S_p4]
    zsd = z_lad["scales"][S_k]
    vr_f = np.log(np.maximum(sd_m1["sigma"], 1e-8) / np.maximum(sd["sigma"], 1e-8))
    vr_s = np.log(np.maximum(sd_p1["sigma"], 1e-8) / np.maximum(sd["sigma"], 1e-8))
    vr_m = np.log(np.maximum(sd_p4["sigma"], 1e-8) / np.maximum(sd["sigma"], 1e-8))
    return np.column_stack([
        sd["sq_pct"], sd["exp_rate"], sd["width_norm"], sd["vol_z"], sd["box_chop"], sd["ker"],
        sd_p1["sq_pct"], sd_p1["vol_z"], sd_p4["sq_pct"], sd_p4["vol_z"],
        vr_f, vr_s, vr_m,
        z_pair[k]["abs_gap"], np.abs(zsd["dist"]), enh_k["enh_z_in_bb_abs"], enh_k["enh_stoch_abs_ext"],
    ])


BP_FEAT_NAMES: list[str] = [
    "rw_room", "abs_gap", "d_abs_gap", "co_ch", "co_pa", "ub_ch",
    "ch_div", "ch_brk", "pa_div", "pa_brk", "rw_opp",
    "z_in_bb_dir", "z_in_bb_abs", "bb_pos_dir", "bb_pos_p1_dir",
    "stoch_dir", "stoch_slp", "stoch_gap", "afs_slp", "afs_div",
    "sq_pct", "sq_p4", "slope_p4_dir",
]


def extract_bp_feature_row(
    k: int,
    ti: int,
    rw_room: float,
    z_pair: dict[int, dict[str, np.ndarray]],
    z_casc: dict[int, dict[str, np.ndarray]],
    z_reach: dict[int, dict[str, np.ndarray]],
    sr_lad: dict[str, Any],
    enh_k: dict[str, np.ndarray],
) -> list[float]:
    """Strictly causal, strictly EVEN 23-feature 2D multi-scale message vector at (k, ti)."""
    S_k = int(ZLEMA_ULTRA_LADDER[k])
    S_p4 = int(ZLEMA_ULTRA_LADDER[min(len(EXTENDED_CASCADE_LADDER) - 1, k + 4)])
    os_v = float(z_pair[k]["order_sign"][ti])
    st_ch = int(z_pair[k - 1]["state_id"][ti])
    st_pa = int(z_pair[k + 1]["state_id"][ti])
    rw_opp = float((z_reach[k]["runway_opp_long"] if os_v > 0 else z_reach[k]["runway_opp_short"])[ti]) if os_v != 0 else float("nan")
    sd = sr_lad["scales"][S_k]
    sd_p4 = sr_lad["scales"][S_p4]
    return [
        float(rw_room),
        float(z_pair[k]["abs_gap"][ti]),
        float(z_pair[k]["d_abs_gap"][ti]),
        float(z_casc[k - 1]["co_aligned"][ti]),
        float(z_casc[k]["co_aligned"][ti]),
        float(z_casc[k - 1]["upward_breakdown_level"][ti]),
        1.0 if st_ch == 1 else 0.0,
        1.0 if st_ch in (3, 4) else 0.0,
        1.0 if st_pa == 1 else 0.0,
        1.0 if st_pa in (3, 4) else 0.0,
        rw_opp,
        float(enh_k["enh_z_in_bb_dir"][ti]),
        float(enh_k["enh_z_in_bb_abs"][ti]),
        float(os_v * sd["pos"][ti]),
        float(enh_k["enh_bb_pos_p1_dir"][ti]),
        float(os_v * sd["stoch_d"][ti]),
        float(enh_k["enh_stoch_slope"][ti]),
        float(enh_k["enh_stoch_phase_gap"][ti]),
        float(os_v * sd["afs_slope"][ti]),
        float(enh_k["enh_afs_div_turn"][ti]),
        float(sd["sq_pct"][ti]),
        float(sd_p4["sq_pct"][ti]),
        float(os_v * sd_p4["slope_mid"][ti]),
    ]


def _fp_barrier_label(
    lc: np.ndarray, lh: np.ndarray, ll: np.ndarray,
    ti: int, h_p: int, os_k: int, sig_k: float,
    up_mult: float = 1.0, dn_mult: float = 1.0,
) -> int:
    """First-passage barrier label along `os_k`: 1 if +up_mult*sig hit first, 0 if -dn_mult*sig hit first, -1 neither."""
    p0 = float(lc[ti])
    hi_s = lh[ti + 1 : ti + h_p + 1]
    lo_s = ll[ti + 1 : ti + h_p + 1]
    if os_k > 0:
        tu = np.flatnonzero((hi_s - p0) >= up_mult * sig_k)
        td = np.flatnonzero((p0 - lo_s) >= dn_mult * sig_k)
    else:
        tu = np.flatnonzero((p0 - lo_s) >= up_mult * sig_k)
        td = np.flatnonzero((hi_s - p0) >= dn_mult * sig_k)
    uf = int(tu[0]) if len(tu) > 0 else 999999
    df_i = int(td[0]) if len(td) > 0 else 999999
    return 1 if uf < df_i else (0 if df_i < uf else -1)


def _wf_clf_eval(
    X_all: np.ndarray,
    y_all: np.ndarray,
    blk_all: np.ndarray,
    k_all: np.ndarray,
    eval_ks: tuple[int, ...],
    purge_mask_fn=None,
    C_val: float = 0.15,
) -> tuple[dict[str, Any], dict[int, tuple[StandardScaler, LogisticRegression]]]:
    ps, ys, b_o, k_o, b0s = [], [], [], [], []
    models_by_blk: dict[int, tuple[StandardScaler, LogisticRegression]] = {}
    for b in range(2, 7):
        mtr = (blk_all < b) if purge_mask_fn is None else purge_mask_fn(b)
        mte = blk_all == b
        if int(np.sum(mtr)) < 120 or int(np.sum(mte)) < 30 or len(np.unique(y_all[mtr])) < 2:
            continue
        sc = StandardScaler()
        clf = LogisticRegression(C=C_val, max_iter=300).fit(sc.fit_transform(X_all[mtr]), y_all[mtr])
        models_by_blk[b] = (sc, clf)
        pr = clf.predict_proba(sc.transform(X_all[mte]))[:, 1]
        ps.extend(pr); ys.extend(y_all[mte]); b_o.extend(blk_all[mte]); k_o.extend(k_all[mte])
        b0s.extend(np.full(int(np.sum(mte)), float(np.mean(y_all[mtr]))))
    ya, pa, b0a, ba, ka = np.asarray(ys), np.asarray(ps), np.asarray(b0s), np.asarray(b_o), np.asarray(k_o)
    bs, bs0 = float(brier_score_loss(ya, pa)), float(brier_score_loss(ya, b0a))
    per_k = {
        int(k): round(float(roc_auc_score(ya[ka == k], pa[ka == k])), 4)
        for k in eval_ks if np.sum(ka == k) >= 20 and len(np.unique(ya[ka == k])) == 2
    }
    res = {
        "n": int(len(ya)),
        "base_rate_pct": round(100.0 * float(np.mean(ya)), 2),
        "auroc_b26": round(float(roc_auc_score(ya, pa)), 4),
        "auroc_disc": round(float(roc_auc_score(ya[ba <= 4], pa[ba <= 4])), 4) if len(np.unique(ya[ba <= 4])) == 2 else None,
        "auroc_conf": round(float(roc_auc_score(ya[ba >= 5], pa[ba >= 5])), 4) if len(np.unique(ya[ba >= 5])) == 2 else None,
        "brier": round(bs, 5),
        "brier_skill_pct": round(100.0 * (1.0 - bs / bs0), 2),
        "per_scale_auroc": per_k,
    }
    return res, models_by_blk


def _eval_cross_tf_2d_bp(
    df_tf: pd.DataFrame,
    eval_ks: tuple[int, ...],
    stride_bars: int,
    h_max_bars: int,
    purge_bars: int,
) -> dict[str, Any]:
    """Run exact same causal S2-D 2D multi-scale BP barrier & wall audit on 4H or 1D."""
    ts_tf = pd.DatetimeIndex(df_tf.index)
    blk_tf = _block_ids(ts_tf)
    n_tf = len(df_tf)
    max_k_need = max(eval_ks) + 4
    lad_slice = ZLEMA_ULTRA_LADDER[: max_k_need + 2]
    sr_slice = EXTENDED_CASCADE_LADDER[: max_k_need + 2]
    pair_ks = tuple(range(min(eval_ks) - 1, max(eval_ks) + 2))

    zl = compute_zlema_sr_ladder(df_tf, ladder=lad_slice)
    zp = compute_zlema_pair_ladder(zl, pair_ks=pair_ks)
    zc = {k: compute_zlema_cascade_state(zp, k) for k in range(min(eval_ks) - 1, max(eval_ks) + 1)}
    zr = {k: compute_zlema_projected_reach_field(zl, k) for k in eval_ks}
    srl = compute_scale_ladder_state(df_tf, ladder=sr_slice, sigma_mode="covariant")
    enh = {k: exp244.compute_enhanced_bb_afs_stoch_k(k, zl, zp, srl) for k in eval_ks}

    lc, lh, ll = zl["lc"], zl["lh"], zl["ll"]
    solve_ks_tf = (*eval_ks, max(eval_ks) + 1)
    start_bar = max(400, 2 * int(lad_slice[max(eval_ks)]))
    ts_grid = np.arange(start_bar, n_tf - h_max_bars - 1, stride_bars)

    X_fp, y_fp, b_fp, k_fp, t_fp = [], [], [], [], []
    X_wl, y_wl, b_wl, k_wl, t_wl = [], [], [], [], []
    for ti in ts_grid:
        det = compute_rw_price_deterministic_ladder(zl, zp, solve_ks_tf, int(ti), horizon_max=h_max_bars)
        for j, k in enumerate(eval_ks):
            S_k = int(lad_slice[k])
            S_p1 = int(lad_slice[k + 1])
            os_k = int(zp[k]["order_sign"][ti])
            sig_k = float(zl["scales"][S_k]["sigma"][ti])
            if os_k == 0 or not (np.isfinite(sig_k) and sig_k > 1e-8):
                continue
            rw_rm = float(det["rw_parent_room"][j])
            row = extract_bp_feature_row(k, int(ti), rw_rm, zp, zc, zr, srl, enh[k])
            if not all(np.isfinite(v) for v in row):
                continue
            h_p = min(h_max_bars, max(4, int(round(0.5 * S_k))))
            zk_a, zp_a = zl["scales"][S_k]["z"], zl["scales"][S_p1]["z"]
            wh = 1 if float(np.min(os_k * (zk_a[ti + 1 : ti + h_p + 1] - zp_a[ti + 1 : ti + h_p + 1]) / sig_k)) > 0.0 else 0
            X_wl.append(row); y_wl.append(wh); b_wl.append(int(blk_tf[ti])); k_wl.append(k); t_wl.append(int(ti))
            fp1 = _fp_barrier_label(lc, lh, ll, int(ti), h_p, os_k, sig_k, 1.0, 1.0)
            if fp1 >= 0:
                X_fp.append(row); y_fp.append(fp1); b_fp.append(int(blk_tf[ti])); k_fp.append(k); t_fp.append(int(ti))

    Xfp, yfp, bfp, kfp, tfp = np.asarray(X_fp), np.asarray(y_fp), np.asarray(b_fp), np.asarray(k_fp), np.asarray(t_fp)
    Xwl, ywl, bwl, kwl, twl = np.asarray(X_wl), np.asarray(y_wl), np.asarray(b_wl), np.asarray(k_wl), np.asarray(t_wl)

    def _p_fn(t_arr, b_arr):
        def _fn(b: int) -> np.ndarray:
            te0 = int(np.min(t_arr[b_arr == b]))
            return (b_arr < b) & (t_arr <= te0 - purge_bars)
        return _fn

    fp_b0, _ = _wf_clf_eval(Xfp[:, :1], yfp, bfp, kfp, eval_ks, purge_mask_fn=_p_fn(tfp, bfp))
    fp_s2, _ = _wf_clf_eval(Xfp, yfp, bfp, kfp, eval_ks, purge_mask_fn=_p_fn(tfp, bfp))
    wl_b1, _ = _wf_clf_eval(Xwl[:, :1], ywl, bwl, kwl, eval_ks, purge_mask_fn=_p_fn(twl, bwl))
    wl_s2, _ = _wf_clf_eval(Xwl, ywl, bwl, kwl, eval_ks, purge_mask_fn=_p_fn(twl, bwl))
    return {
        "fp_1sigma": {"B0_RW_Price_Room": fp_b0, "S2D_2D_BP": fp_s2},
        "wall_survival": {"B1_RW_Price_Room": wl_b1, "S2D_2D_BP": wl_s2},
    }


def _eval_portfolio_1m(
    tr_list: list[dict[str, Any]],
    ts_1m_sec: np.ndarray,
    c_1m: np.ndarray,
    df_1d_index: pd.DatetimeIndex,
    i_b2_1m: int,
) -> dict[str, Any]:
    g = exp220._grid_stats(tr_list, ts_1m_sec, c_1m, df_1d_index, i_b2_1m)
    s40 = exp171._summarize_subset(tr_list, use_60bps=False)
    s60 = exp171._summarize_subset(tr_list, use_60bps=True)
    _, _, _, _, daily_g = exp171._build_1m_mtm_and_daily(tr_list, ts_1m_sec, c_1m, df_1d_index)
    pval = float(exp171._stationary_bootstrap_pvalue(daily_g.to_numpy(dtype=float))) if len(daily_g) >= 30 else 1.0
    b2_ts = pd.Timestamp(WF_DEV_BLOCKS[1][1], tz="UTC")
    b26_tr = [t for t in tr_list if pd.Timestamp(int(t["entry_sec"]), unit="s", tz="UTC") >= b2_ts]
    s_b26 = exp171._summarize_subset(b26_tr, use_60bps=False)
    pos_blks = 0
    blk_tot = {}
    for bname, bs, be in WF_DEV_BLOCKS:
        t0_s = int(pd.Timestamp(bs, tz="UTC").timestamp())
        t1_s = int((pd.Timestamp(be, tz="UTC") + pd.Timedelta(hours=23, minutes=59)).timestamp())
        sub = [t for t in tr_list if t0_s <= int(t["entry_sec"]) <= t1_s]
        tot_b = 100.0 * sum(float(t["net_ret_40"]) for t in sub)
        blk_tot[bname[:2]] = round(tot_b, 2)
        if tot_b > 0:
            pos_blks += 1
    return {
        "n": int(len(tr_list)),
        "pf40": round(float(s40["pf"]), 2),
        "wr40": round(float(s40["wr"]), 1),
        "tot40": round(float(g["tot40"]), 2),
        "tot60": round(float(s60["tot"]), 2),
        "mdd_1m": round(float(g["mdd"]), 2),
        "calmar": round(float(g["calmar"]), 2),
        "b26_pf40": round(float(s_b26["pf"]), 2),
        "b26_tot40": round(float(g["tot40_b26"]), 2),
        "b26_mdd_1m": round(float(g["mdd_b26"]), 2),
        "b26_calmar": round(float(g["calmar_b26"]), 2),
        "pos_blocks_of_6": pos_blks,
        "blocks_tot40": blk_tot,
        "p_value": round(pval, 4),
    }


def main() -> None:
    t0 = time.time()
    print("[1/7] Loading strictly sealed BTCUSD Dev Universe & running CS-28 core...")
    df_1h, df_1m = exp171.load_sealed_wf_universe()
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    ts_1h = pd.DatetimeIndex(df_1h.index)
    ts_1h_close = exp171.to_unix_sec(ts_1h) + 3600
    blk_id = _block_ids(ts_1h)
    n_1h = len(df_1h)

    cs28 = exp236.run_cs28_core(df_1h, df_1m, include_full_analysis=False)
    sr_lad = cs28["ladder"]
    df_1d_core = cs28["df_1d"]
    base_ctx = cs28["base_ctx"]
    ts_1m_sec = base_ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    i_b2_1m = int(np.searchsorted(ts_1m_sec, int(pd.Timestamp(WF_DEV_BLOCKS[1][1], tz="UTC").timestamp()), side="left"))

    solve_ks = (3, 4, 5, 6, 7, 8, 9)  # 21h .. 377h
    eval_ks = solve_ks[:-1]           # 21h .. 233h
    pair_ks = tuple(range(2, 13))
    H_max = 144

    print("[2/7] Computing Pure-ZLEMA ladder, pairs, cascade, reach & enhanced BB/AFS/Stoch_d...")
    z_lad = compute_zlema_sr_ladder(df_1h, ladder=ZLEMA_ULTRA_LADDER)
    z_pair = compute_zlema_pair_ladder(z_lad, pair_ks=pair_ks)
    z_casc = {k: compute_zlema_cascade_state(z_pair, k) for k in range(2, 12)}
    z_reach = {k: compute_zlema_projected_reach_field(z_lad, k) for k in range(3, 10)}
    enh_by_k = {k: exp244.compute_enhanced_bb_afs_stoch_k(k, z_lad, z_pair, sr_lad) for k in solve_ks}
    lc, lh, ll = z_lad["lc"], z_lad["lh"], z_lad["ll"]

    # --- Real-Data Strict Invariants on Production APIs ---
    print("[3/7] Verifying real-data exactness (<1e-12), causality (0.0) & log-dual symmetry (<1e-10)...")
    t_inv = 25000
    taus_chk = np.arange(0, H_max + 1, dtype=float)
    dp_chk = 0.02 * (1.0 - np.exp(-taus_chk / 12.0)) - 0.01 * (taus_chk / float(H_max))
    lc_syn = lc[: t_inv + H_max + 1].copy()
    lc_syn[t_inv + 1 :] = lc[t_inv] + dp_chk[1:]
    id_err = 0.0
    for k in solve_ks:
        S_k = int(ZLEMA_ULTRA_LADDER[k])
        z_ex = compute_zlema_log(lc_syn, S_k)[t_inv : t_inv + H_max + 1]
        z_dc = compute_rw_price_filter_zlema(lc, z_lad["scales"][S_k]["z"], t_inv, S_k, H_max) + zlema_innovation_response(dp_chk, S_k)
        id_err = max(id_err, float(np.max(np.abs(z_ex - z_dc))))

    det_ref = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, t_inv, horizon_max=H_max)
    base_odd_ref = {(k, min(H_max, max(4, int(ZLEMA_ULTRA_LADDER[k]) // 2))): float(z_lad["scales"][int(ZLEMA_ULTRA_LADDER[k])]["dist"][t_inv] * 0.04) for k in solve_ks}
    mint_ref = reconcile_zlema_mint_latent_price(z_lad, solve_ks, t_inv, base_odd_ref, horizon_max=H_max)

    # Causality shock after t_inv
    t_sh = t_inv + 500
    df_s = df_1h.iloc[: t_sh + 400].copy()
    df_s.iloc[t_sh:, :] *= 1.45
    z_lad_s = compute_zlema_sr_ladder(df_s, ladder=ZLEMA_ULTRA_LADDER[:12])
    z_pair_s = compute_zlema_pair_ladder(z_lad_s, pair_ks=tuple(range(2, 11)))
    det_s = compute_rw_price_deterministic_ladder(z_lad_s, z_pair_s, solve_ks, t_inv, horizon_max=H_max)
    base_odd_s = {(k, min(H_max, max(4, int(ZLEMA_ULTRA_LADDER[k]) // 2))): float(z_lad_s["scales"][int(ZLEMA_ULTRA_LADDER[k])]["dist"][t_inv] * 0.04) for k in solve_ks}
    mint_s = reconcile_zlema_mint_latent_price(z_lad_s, solve_ks, t_inv, base_odd_s, horizon_max=H_max)
    caus_err = max(
        float(np.max(np.abs(det_ref["Z_rwp"] - det_s["Z_rwp"]))),
        float(np.max(np.abs(det_ref["rw_parent_room"] - det_s["rw_parent_room"]))),
        float(np.max(np.abs(mint_ref["Z_reconciled"] - mint_s["Z_reconciled"]))),
    )

    # Log-dual symmetry on real BTCUSD 1H slice
    p0 = float(df_1h["close"].iloc[0]); lp0 = math.log(p0)
    df_d = invert_ohlc_log_dual(df_1h.iloc[: t_sh + 400], p0=p0)
    z_lad_d = compute_zlema_sr_ladder(df_d, ladder=ZLEMA_ULTRA_LADDER[:12])
    z_pair_d = compute_zlema_pair_ladder(z_lad_d, pair_ks=tuple(range(2, 11)))
    det_d = compute_rw_price_deterministic_ladder(z_lad_d, z_pair_d, solve_ks, t_inv, horizon_max=H_max)
    base_odd_d = {(k, min(H_max, max(4, int(ZLEMA_ULTRA_LADDER[k]) // 2))): float(z_lad_d["scales"][int(ZLEMA_ULTRA_LADDER[k])]["dist"][t_inv] * 0.04) for k in solve_ks}
    mint_d = reconcile_zlema_mint_latent_price(z_lad_d, solve_ks, t_inv, base_odd_d, horizon_max=H_max)

    dual_rwp = float(np.max(np.abs((2.0 * lp0 - det_d["Z_rwp"]) - det_ref["Z_rwp"])))
    dual_rm = float(np.max(np.abs(det_d["rw_parent_room"] - det_ref["rw_parent_room"])))
    dual_mint = float(np.max(np.abs((2.0 * lp0 - mint_d["Z_reconciled"]) - mint_ref["Z_reconciled"])))
    dual_mm = int(np.sum(det_d["rw_wall_cross_tau"] != det_ref["rw_wall_cross_tau"]))
    invariants = {
        "exact_latent_price_identity_err": id_err,
        "causality_max_diff": caus_err,
        "dual_rwp_max_err": dual_rwp,
        "dual_room_max_err": dual_rm,
        "dual_mint_max_err": dual_mint,
        "dual_discrete_mismatches": dual_mm,
        "all_passed": (id_err < 1e-12) and (caus_err == 0.0) and (max(dual_rwp, dual_rm, dual_mint) < 1e-10) and (dual_mm == 0),
    }
    print(f"  Real-Data Invariants: {invariants}")
    assert invariants["all_passed"]

    # ==========================================================================
    # [4/7] H1 (TRUE-NULL & MinT) + H2 (CAUSAL I2* DISTRIBUTIONAL CONE & 6D ES)
    # ==========================================================================
    print("[4/7] Running H1 (True-Null RW_Price_Filter & MinT) + H2 (Causal I2* CRPS, 80% Cone & 6D ES)...")
    X_odd = {k: build_odd_innovation_features(k, z_lad, z_pair, sr_lad, enh_by_k[k]) for k in solve_ks}
    X_vol = {k: build_even_vol_features(k, z_lad, z_pair, sr_lad, enh_by_k[k]) for k in eval_ks}

    grid_ts = np.arange(2000, n_1h - H_max - 1, 12)
    n_g = len(grid_ts)
    blk_g = blk_id[grid_ts]
    h_fracs = (0.2, 0.5, 1.0)
    h_names = ("0.2*S_k", "0.5*S_k", "1.0*S_k")

    flat_err_grid: dict[int, dict[str, np.ndarray]] = {k: {hn: np.full(n_g, np.nan) for hn in h_names} for k in eval_ks}
    inn_true_grid: dict[int, dict[str, np.ndarray]] = {k: {hn: np.full(n_g, np.nan) for hn in (*h_names, "h48")} for k in solve_ks}
    sig_grid = {k: z_lad["scales"][int(ZLEMA_ULTRA_LADDER[k])]["sigma"][grid_ts].astype(float) for k in solve_ks}
    rw_room_grid = {k: np.full(n_g, np.nan) for k in eval_ks}
    wall_held_grid = {k: np.full(n_g, -1, dtype=np.int8) for k in eval_ks}
    fp10_grid = {k: np.full(n_g, -1, dtype=np.int8) for k in eval_ks}
    fp15_grid = {k: np.full(n_g, -1, dtype=np.int8) for k in eval_ks}
    fp20_grid = {k: np.full(n_g, -1, dtype=np.int8) for k in eval_ks}

    for gi, t in enumerate(grid_ts):
        ti = int(t)
        det = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, ti, horizon_max=H_max)
        Z_rwp = det["Z_rwp"]
        for j, k in enumerate(solve_ks):
            S_k = int(ZLEMA_ULTRA_LADDER[k])
            zk = z_lad["scales"][S_k]["z"]
            s_val = sig_grid[k][gi]
            if not (np.isfinite(s_val) and s_val > 1e-8 and np.isfinite(zk[ti])):
                continue
            for hn, hm in zip(h_names, h_fracs):
                h = min(H_max, max(2, int(round(hm * S_k))))
                rc = float(zk[ti + h])
                inn_true_grid[k][hn][gi] = (rc - float(Z_rwp[j, h])) / s_val
                if k in eval_ks:
                    flat_err_grid[k][hn][gi] = abs(rc - float(zk[ti])) / s_val
            inn_true_grid[k]["h48"][gi] = (float(zk[ti + 48]) - float(Z_rwp[j, 48])) / s_val

        for j, k in enumerate(eval_ks):
            S_k, S_p1 = int(ZLEMA_ULTRA_LADDER[k]), int(ZLEMA_ULTRA_LADDER[k + 1])
            os_k = int(z_pair[k]["order_sign"][ti])
            s_val = sig_grid[k][gi]
            if os_k == 0 or not (np.isfinite(s_val) and s_val > 1e-8):
                continue
            h_p = min(H_max, max(4, int(round(0.5 * S_k))))
            rw_room_grid[k][gi] = float(det["rw_parent_room"][j])
            zk, zp = z_lad["scales"][S_k]["z"], z_lad["scales"][S_p1]["z"]
            wall_held_grid[k][gi] = 1 if float(np.min(os_k * (zk[ti + 1 : ti + h_p + 1] - zp[ti + 1 : ti + h_p + 1]) / s_val)) > 0.0 else 0
            fp10_grid[k][gi] = _fp_barrier_label(lc, lh, ll, ti, h_p, os_k, s_val, 1.0, 1.0)
            fp15_grid[k][gi] = _fp_barrier_label(lc, lh, ll, ti, h_p, os_k, s_val, 1.5, 1.0)
            fp20_grid[k][gi] = _fp_barrier_label(lc, lh, ll, ti, h_p, os_k, s_val, 2.0, 1.0)

    # Expanding Purged WF (B1..B(m-1) -> B(m), purge = 12*12h = 144h)
    s2a_pred = {k: {hn: np.full(n_g, np.nan) for hn in (*h_names, "h48")} for k in solve_ks}
    s2b_pred = {k: {hn: np.full(n_g, np.nan) for hn in (*h_names, "h48")} for k in solve_ks}
    s2c_sig_05 = {k: np.full(n_g, np.nan) for k in eval_ks}
    s2c_sig_48 = {k: np.full(n_g, np.nan) for k in eval_ks}
    s2c_q80_05 = {k: np.full(n_g, np.nan) for k in eval_ks}
    rwp_sig_05 = {k: np.full(n_g, np.nan) for k in eval_ks}
    rwp_q80_05 = {k: np.full(n_g, np.nan) for k in eval_ks}
    # Save causal I2* volatility models by block (for H4 trade scoring!)
    vol_models_by_blk: dict[int, dict[int, tuple[StandardScaler, Ridge, float, float]]] = {}

    purge_g = 12
    for b in range(2, 7):
        te_g = np.flatnonzero(blk_g == b)
        if len(te_g) == 0:
            continue
        tr_end_g = int(te_g[0]) - 1 - purge_g
        if tr_end_g < 100:
            continue
        tr_sl = np.arange(0, tr_end_g + 1)
        prec_map: dict[tuple[int, int], float] = {}

        for k in solve_ks:
            S_k = int(ZLEMA_ULTRA_LADDER[k])
            Xk = X_odd[k][grid_ts]
            ok_x = np.all(np.isfinite(Xk), axis=1)
            for hn, hm in ((*zip(h_names, h_fracs), ("h48", -1.0))):
                yk = inn_true_grid[k][hn]
                m_tr = tr_sl[ok_x[tr_sl] & np.isfinite(yk[tr_sl])]
                m_te = te_g[ok_x[te_g]]
                if len(m_tr) < 100 or len(m_te) == 0:
                    continue
                rms = np.sqrt(np.mean(Xk[m_tr] ** 2, axis=0))
                rms = np.where(rms > 1e-8, rms, 1.0)
                reg = Ridge(alpha=2000.0, fit_intercept=False).fit(Xk[m_tr] / rms, yk[m_tr])
                s2a_pred[k][hn][m_te] = reg.predict(Xk[m_te] / rms)
                if hm > 0:
                    h = min(H_max, max(2, int(round(hm * S_k))))
                    prec_map[(k, h)] = 1.0 / max(float(np.var(yk[m_tr])), 1e-4)

        # Production MinT Latent-Price Reconciliation (0.0 algebraic error!)
        for gi in te_g:
            ti = int(grid_ts[gi])
            base_kh = {}
            for k in solve_ks:
                S_k = int(ZLEMA_ULTRA_LADDER[k])
                for hn, hm in zip(h_names, h_fracs):
                    yh = s2a_pred[k][hn][gi]
                    if np.isfinite(yh):
                        h = min(H_max, max(2, int(round(hm * S_k))))
                        base_kh[(k, h)] = float(yh)
            mint = reconcile_zlema_mint_latent_price(
                z_lad, solve_ks, ti, base_kh, precision_by_k_h=prec_map, horizon_max=H_max, ridge_lambda=15.0
            )
            Z_in = mint["Z_innov"]
            for j, k in enumerate(solve_ks):
                S_k = int(ZLEMA_ULTRA_LADDER[k])
                s_val = sig_grid[k][gi]
                if not (np.isfinite(s_val) and s_val > 1e-8):
                    continue
                for hn, hm in zip(h_names, h_fracs):
                    h = min(H_max, max(2, int(round(hm * S_k))))
                    s2b_pred[k][hn][gi] = float(Z_in[j, h] / s_val)
                s2b_pred[k]["h48"][gi] = float(Z_in[j, 48] / s_val)

        # S2-C: Causal I2* Heteroskedastic Scale Predictor
        vol_models_by_blk[b] = {}
        for k in eval_ks:
            Xv = X_vol[k][grid_ts]
            ok_v = np.all(np.isfinite(Xv), axis=1)
            for hn, out_sig, out_q80, out_rs, out_rq in (
                ("0.5*S_k", s2c_sig_05[k], s2c_q80_05[k], rwp_sig_05[k], rwp_q80_05[k]),
                ("h48", s2c_sig_48[k], None, None, None),
            ):
                y_err = np.abs(inn_true_grid[k][hn])
                m_tr = tr_sl[ok_v[tr_sl] & np.isfinite(y_err[tr_sl])]
                m_te = te_g[ok_v[te_g]]
                if len(m_tr) < 120 or len(m_te) == 0:
                    continue
                sc_v = StandardScaler()
                Xv_tr, Xv_te = sc_v.fit_transform(Xv[m_tr]), sc_v.transform(Xv[m_te])
                reg_v = Ridge(alpha=500.0).fit(Xv_tr, np.log(y_err[m_tr] + 0.05))
                raw_tr = np.exp(np.clip(reg_v.predict(Xv_tr), -3.0, 2.0))
                raw_te = np.exp(np.clip(reg_v.predict(Xv_te), -3.0, 2.0))
                cal_std = float(np.std(inn_true_grid[k][hn][m_tr] / np.maximum(raw_tr, 1e-4)))
                out_sig[m_te] = raw_te * cal_std
                if out_q80 is not None:
                    cal_q80 = float(np.quantile(y_err[m_tr] / np.maximum(raw_tr, 1e-4), 0.80))
                    base_q80 = float(np.quantile(y_err[m_tr], 0.80))
                    out_q80[m_te] = raw_te * cal_q80
                    out_rs[m_te] = float(np.std(inn_true_grid[k][hn][m_tr]))
                    out_rq[m_te] = base_q80
                    vol_models_by_blk[b][k] = (sc_v, reg_v, cal_q80, base_q80)

    # Summarize H1 (1H per-scale + Cross-TF 1M/1H/4H/1D filter inertia)
    h1_1h: dict[str, Any] = {}
    for hn in h_names:
        per_k = []
        ef_a, er_a, ea_a, eb_a, er_d, eb_d, er_c, eb_c = [], [], [], [], [], [], [], []
        for k in eval_ks:
            m = (blk_g >= 2) & np.isfinite(inn_true_grid[k][hn]) & np.isfinite(s2a_pred[k][hn]) & np.isfinite(s2b_pred[k][hn])
            ef = flat_err_grid[k][hn][m]
            yt = inn_true_grid[k][hn][m]
            er = np.abs(yt)
            ea = np.abs(yt - s2a_pred[k][hn][m])
            eb = np.abs(yt - s2b_pred[k][hn][m])
            bl = blk_g[m]
            mf, mr, ma, mb = float(np.mean(ef)), float(np.mean(er)), float(np.mean(ea)), float(np.mean(eb))
            per_k.append({
                "k": k, "scale": int(ZLEMA_ULTRA_LADDER[k]), "n": int(len(yt)),
                "mae_rw_flat": round(mf, 4), "mae_rw_price": round(mr, 4),
                "mae_s2a": round(ma, 4), "mae_s2b_mint": round(mb, 4),
                "inertia_gain_pct": round(100.0 * (1.0 - mr / mf), 2),
                "ss_s2b_b26_pct": round(100.0 * (1.0 - mb / mr), 3),
                "ss_s2b_disc_pct": round(100.0 * (1.0 - float(np.mean(eb[bl <= 4])) / float(np.mean(er[bl <= 4]))), 3),
                "ss_s2b_conf_pct": round(100.0 * (1.0 - float(np.mean(eb[bl >= 5])) / float(np.mean(er[bl >= 5]))), 3),
            })
            ef_a.extend(ef); er_a.extend(er); ea_a.extend(ea); eb_a.extend(eb)
            er_d.extend(er[bl <= 4]); eb_d.extend(eb[bl <= 4])
            er_c.extend(er[bl >= 5]); eb_c.extend(eb[bl >= 5])
        mf, mr, ma, mb = float(np.mean(ef_a)), float(np.mean(er_a)), float(np.mean(ea_a)), float(np.mean(eb_a))
        h1_1h[hn] = {
            "pooled": {
                "mae_rw_flat": round(mf, 4), "mae_rw_price": round(mr, 4),
                "mae_s2a": round(ma, 4), "mae_s2b_mint": round(mb, 4),
                "inertia_gain_pct": round(100.0 * (1.0 - mr / mf), 2),
                "ss_s2a_pct": round(100.0 * (1.0 - ma / mr), 3),
                "ss_s2b_b26_pct": round(100.0 * (1.0 - mb / mr), 3),
                "ss_s2b_disc_pct": round(100.0 * (1.0 - float(np.mean(eb_d)) / float(np.mean(er_d))), 3),
                "ss_s2b_conf_pct": round(100.0 * (1.0 - float(np.mean(eb_c)) / float(np.mean(er_c))), 3),
            },
            "per_scale": per_k,
        }

    # Cross-TF inertia (1M/1H/4H/1D)
    ohlc_agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    df_4h = df_1h.resample("4h").agg(ohlc_agg).dropna()
    df_1d = df_1h.resample("1D").agg(ohlc_agg).dropna()
    df_1m_sub = df_1m.iloc[-90000:].copy()
    cross_tf_inertia = []
    for tf_name, dtf, ks_tf, st_tf in (
        ("1M (62d)", df_1m_sub, (4, 5, 6, 7, 8), 240),
        ("1H (Full)", df_1h, (3, 4, 5, 6, 7, 8), 48),
        ("4H (Full)", df_4h, (3, 4, 5, 6, 7, 8), 12),
        ("1D (Full)", df_1d, (3, 4, 5, 6), 4),
    ):
        zl = compute_zlema_sr_ladder(dtf, ladder=ZLEMA_ULTRA_LADDER[:12])
        lct = zl["lc"]
        nt = len(lct)
        ef02, er02, ef05, er05, ef10, er10 = [], [], [], [], [], []
        for k in ks_tf:
            S_k = int(ZLEMA_ULTRA_LADDER[k])
            zk, sg = zl["scales"][S_k]["z"], zl["scales"][S_k]["sigma"]
            hm_t = min(200, S_k)
            for ti in np.arange(max(600, 3 * S_k), nt - hm_t - 1, st_tf):
                sv = float(sg[ti])
                if not (np.isfinite(sv) and sv > 1e-8 and np.isfinite(zk[ti])):
                    continue
                rwp = compute_rw_price_filter_zlema(lct, zk, int(ti), S_k, hm_t)
                for mul, lf, lr_l in ((0.2, ef02, er02), (0.5, ef05, er05), (1.0, ef10, er10)):
                    h = min(hm_t, max(2, int(round(mul * S_k))))
                    rc = float(zk[ti + h])
                    if np.isfinite(rc):
                        lf.append(abs(float(zk[ti]) - rc) / sv)
                        lr_l.append(abs(float(rwp[h]) - rc) / sv)
        cross_tf_inertia.append({
            "tf": tf_name,
            "inertia_02_pct": round(100.0 * (1.0 - float(np.mean(er02)) / float(np.mean(ef02))), 2),
            "inertia_05_pct": round(100.0 * (1.0 - float(np.mean(er05)) / float(np.mean(ef05))), 2),
            "inertia_10_pct": round(100.0 * (1.0 - float(np.mean(er10)) / float(np.mean(ef10))), 2),
        })

    # Summarize H2 (Distributional CRPS, 80% Cone Winkler, 6D Energy Score)
    crps_per_k = []
    cr_r, cr_s, cr_rd, cr_sd, cr_rc, cr_sc = [], [], [], [], [], []
    wk_r, wk_s, wk_rd, wk_sd, wk_rc, wk_sc = [], [], [], [], [], []
    cv_r, cv_s, cv_sd, cv_sc = [], [], [], []
    for k in eval_ks:
        m = (blk_g >= 2) & np.isfinite(inn_true_grid[k]["0.5*S_k"]) & np.isfinite(s2b_pred[k]["0.5*S_k"]) & np.isfinite(s2c_sig_05[k]) & np.isfinite(rwp_sig_05[k])
        yt = inn_true_grid[k]["0.5*S_k"][m]
        mb_k = s2b_pred[k]["0.5*S_k"][m]
        sr_k, sc_k = rwp_sig_05[k][m], s2c_sig_05[k][m]
        qr_k, qc_k = rwp_q80_05[k][m], s2c_q80_05[k][m]
        bl = blk_g[m]
        c0 = crps_gaussian(yt, np.zeros_like(yt), sr_k)
        c1 = crps_gaussian(yt, mb_k, sc_k)
        er0, er1 = np.abs(yt), np.abs(yt - mb_k)
        w0 = 2.0 * qr_k + 10.0 * np.maximum(0.0, er0 - qr_k)
        w1 = 2.0 * qc_k + 10.0 * np.maximum(0.0, er1 - qc_k)
        v0 = (er0 <= qr_k).astype(float)
        v1 = (er1 <= qc_k).astype(float)
        crps_per_k.append({
            "k": k, "scale": int(ZLEMA_ULTRA_LADDER[k]),
            "crps_rwp": round(float(np.mean(c0)), 4), "crps_s2c": round(float(np.mean(c1)), 4),
            "crps_skill_b26_pct": round(100.0 * (1.0 - float(np.mean(c1)) / float(np.mean(c0))), 2),
            "crps_skill_disc_pct": round(100.0 * (1.0 - float(np.mean(c1[bl <= 4])) / float(np.mean(c0[bl <= 4]))), 2),
            "crps_skill_conf_pct": round(100.0 * (1.0 - float(np.mean(c1[bl >= 5])) / float(np.mean(c0[bl >= 5]))), 2),
            "winkler_rwp": round(float(np.mean(w0)), 4), "winkler_s2c": round(float(np.mean(w1)), 4),
            "winkler_gain_pct": round(100.0 * (1.0 - float(np.mean(w1)) / float(np.mean(w0))), 2),
            "cov_s2c_pct": round(100.0 * float(np.mean(v1)), 2),
        })
        cr_r.extend(c0); cr_s.extend(c1); cr_rd.extend(c0[bl <= 4]); cr_sd.extend(c1[bl <= 4]); cr_rc.extend(c0[bl >= 5]); cr_sc.extend(c1[bl >= 5])
        wk_r.extend(w0); wk_s.extend(w1); wk_rd.extend(w0[bl <= 4]); wk_sd.extend(w1[bl <= 4]); wk_rc.extend(w0[bl >= 5]); wk_sc.extend(w1[bl >= 5])
        cv_r.extend(v0); cv_s.extend(v1); cv_sd.extend(v1[bl <= 4]); cv_sc.extend(v1[bl >= 5])

    # 6D Joint Energy Score at 48h
    rng = np.random.default_rng(42)
    Y48 = np.column_stack([inn_true_grid[k]["h48"] for k in eval_ks])
    M48 = np.column_stack([s2b_pred[k]["h48"] for k in eval_ks])
    S48 = np.column_stack([s2c_sig_48[k] for k in eval_ks])
    ok48 = np.all(np.isfinite(Y48), axis=1) & np.all(np.isfinite(M48), axis=1) & np.all(np.isfinite(S48), axis=1)
    es_r, es_s, es_rd, es_sd, es_rc, es_sc = [], [], [], [], [], []
    for b in range(2, 7):
        te_g = np.flatnonzero((blk_g == b) & ok48)
        tr_end = int(np.flatnonzero(blk_g == b)[0]) - 1 - purge_g
        tr_g = np.flatnonzero((np.arange(n_g) <= tr_end) & np.all(np.isfinite(Y48), axis=1))
        if len(tr_g) < 100 or len(te_g) == 0:
            continue
        cov_r = np.cov(Y48[tr_g].T) + 1e-4 * np.eye(6)
        L_r = np.linalg.cholesky(cov_r)
        std_tr = np.sqrt(np.diag(cov_r))
        L_corr = np.linalg.cholesky(cov_r / np.outer(std_tr, std_tr) + 1e-4 * np.eye(6))
        for gi in te_g:
            yv = Y48[gi]
            e1, e2 = rng.standard_normal((48, 6)), rng.standard_normal((48, 6))
            Xr1, Xr2 = e1 @ L_r.T, e2 @ L_r.T
            er = float(np.mean(np.linalg.norm(Xr1 - yv, axis=1)) - 0.5 * np.mean(np.linalg.norm(Xr1 - Xr2, axis=1)))
            Ds = S48[gi]
            Xc1, Xc2 = M48[gi] + (e1 @ L_corr.T) * Ds[None, :], M48[gi] + (e2 @ L_corr.T) * Ds[None, :]
            ec = float(np.mean(np.linalg.norm(Xc1 - yv, axis=1)) - 0.5 * np.mean(np.linalg.norm(Xc1 - Xc2, axis=1)))
            es_r.append(er); es_s.append(ec)
            if b <= 4:
                es_rd.append(er); es_sd.append(ec)
            else:
                es_rc.append(er); es_sc.append(ec)

    h2_summary = {
        "pooled_crps_b26": {
            "rwp_homosk": round(float(np.mean(cr_r)), 4), "s2c_constrained_i2": round(float(np.mean(cr_s)), 4),
            "crps_skill_b26_pct": round(100.0 * (1.0 - float(np.mean(cr_s)) / float(np.mean(cr_r))), 2),
            "crps_skill_disc_pct": round(100.0 * (1.0 - float(np.mean(cr_sd)) / float(np.mean(cr_rd))), 2),
            "crps_skill_conf_pct": round(100.0 * (1.0 - float(np.mean(cr_sc)) / float(np.mean(cr_rc))), 2),
            "scales_beating_rwp": f"{sum(1 for r in crps_per_k if r['crps_skill_b26_pct'] > 0)}/{len(crps_per_k)}",
        },
        "cone_80pct_b26": {
            "rwp_static_winkler": round(float(np.mean(wk_r)), 4), "s2c_i2_winkler": round(float(np.mean(wk_s)), 4),
            "winkler_gain_b26_pct": round(100.0 * (1.0 - float(np.mean(wk_s)) / float(np.mean(wk_r))), 2),
            "winkler_gain_disc_pct": round(100.0 * (1.0 - float(np.mean(wk_sd)) / float(np.mean(wk_rd))), 2),
            "winkler_gain_conf_pct": round(100.0 * (1.0 - float(np.mean(wk_sc)) / float(np.mean(wk_rc))), 2),
            "winkler_gain_vs_cs32_pct": round(100.0 * (1.0 - float(np.mean(wk_s)) / 1.9231), 2),
            "s2c_cov_b26_pct": round(100.0 * float(np.mean(cv_s)), 2),
            "s2c_cov_disc_pct": round(100.0 * float(np.mean(cv_sd)), 2),
            "s2c_cov_conf_pct": round(100.0 * float(np.mean(cv_sc)), 2),
            "scales_beating_rwp": f"{sum(1 for r in crps_per_k if r['winkler_gain_pct'] > 0)}/{len(crps_per_k)}",
        },
        "joint_6scale_energy_score_48h": {
            "rwp_homosk": round(float(np.mean(es_r)), 4), "s2c_constrained_i2": round(float(np.mean(es_s)), 4),
            "es_skill_b26_pct": round(100.0 * (1.0 - float(np.mean(es_s)) / float(np.mean(es_r))), 2),
            "es_skill_disc_pct": round(100.0 * (1.0 - float(np.mean(es_sd)) / float(np.mean(es_rd))), 2),
            "es_skill_conf_pct": round(100.0 * (1.0 - float(np.mean(es_sc)) / float(np.mean(es_rc))), 2),
        },
        "per_scale": crps_per_k,
    }

    # ==========================================================================
    # [5/7] H3: S2-D 2D MULTI-SCALE BP (1H SYMMETRIC/ASYMMETRIC + ABLATION + 4H/1D)
    # ==========================================================================
    print("[5/7] Running H3 (S2-D 2D BP First-Passage 1:1 / 1.5:1 / 2:1, Ablation & Cross-TF 4H/1D)...")
    rows_bp, blks_bp, ks_bp, gis_bp = [], [], [], []
    y_fp10, y_fp15, y_fp20, y_wh = [], [], [], []
    for k in eval_ks:
        for gi in range(n_g):
            ti = int(grid_ts[gi])
            if blk_g[gi] < 1 or int(z_pair[k]["order_sign"][ti]) == 0 or wall_held_grid[k][gi] < 0:
                continue
            r_bp = extract_bp_feature_row(k, ti, float(rw_room_grid[k][gi]), z_pair, z_casc, z_reach, sr_lad, enh_by_k[k])
            if not all(np.isfinite(v) for v in r_bp):
                continue
            rows_bp.append(r_bp); blks_bp.append(int(blk_g[gi])); ks_bp.append(k); gis_bp.append(gi)
            y_fp10.append(int(fp10_grid[k][gi])); y_fp15.append(int(fp15_grid[k][gi])); y_fp20.append(int(fp20_grid[k][gi])); y_wh.append(int(wall_held_grid[k][gi]))

    X_bp = np.asarray(rows_bp, dtype=float)
    B_bp = np.asarray(blks_bp, dtype=int)
    K_bp = np.asarray(ks_bp, dtype=int)
    G_bp = np.asarray(gis_bp, dtype=int)
    Y10, Y15, Y20, YWH = np.asarray(y_fp10), np.asarray(y_fp15), np.asarray(y_fp20), np.asarray(y_wh)

    def _p_mask(g_arr: np.ndarray, b_arr: np.ndarray):
        def _fn(b: int) -> np.ndarray:
            te0 = int(np.min(g_arr[b_arr == b]))
            return (b_arr < b) & (g_arr <= te0 - purge_g)
        return _fn

    # Symmetric 1:1 First-Passage + Ablation + Causal models saved for H4!
    m10 = Y10 >= 0
    X10, y10, b10, k10, g10 = X_bp[m10], Y10[m10], B_bp[m10], K_bp[m10], G_bp[m10]
    pm10 = _p_mask(g10, b10)
    fp10_g0, _ = _wf_clf_eval(X10[:, [0]], y10, b10, k10, eval_ks, purge_mask_fn=pm10)
    fp10_g1, _ = _wf_clf_eval(X10[:, :11], y10, b10, k10, eval_ks, purge_mask_fn=pm10)
    fp10_g2, _ = _wf_clf_eval(X10[:, :21], y10, b10, k10, eval_ks, purge_mask_fn=pm10)
    fp10_full, fp10_models_by_blk = _wf_clf_eval(X10, y10, b10, k10, eval_ks, purge_mask_fn=pm10)

    # Asymmetric 1.5:1 and 2:1 First-Passage Barriers
    m15 = Y15 >= 0
    fp15_b0, _ = _wf_clf_eval(X_bp[m15][:, [0]], Y15[m15], B_bp[m15], K_bp[m15], eval_ks, purge_mask_fn=_p_mask(G_bp[m15], B_bp[m15]))
    fp15_full, _ = _wf_clf_eval(X_bp[m15], Y15[m15], B_bp[m15], K_bp[m15], eval_ks, purge_mask_fn=_p_mask(G_bp[m15], B_bp[m15]))
    m20 = Y20 >= 0
    fp20_b0, _ = _wf_clf_eval(X_bp[m20][:, [0]], Y20[m20], B_bp[m20], K_bp[m20], eval_ks, purge_mask_fn=_p_mask(G_bp[m20], B_bp[m20]))
    fp20_full, _ = _wf_clf_eval(X_bp[m20], Y20[m20], B_bp[m20], K_bp[m20], eval_ks, purge_mask_fn=_p_mask(G_bp[m20], B_bp[m20]))

    # Parent Wall Survival
    pm_wh = _p_mask(G_bp, B_bp)
    wh_b1, _ = _wf_clf_eval(X_bp[:, [0]], YWH, B_bp, K_bp, eval_ks, purge_mask_fn=pm_wh)
    wh_full, wh_models_by_blk = _wf_clf_eval(X_bp, YWH, B_bp, K_bp, eval_ks, purge_mask_fn=pm_wh)

    # Top feature weights of S2-D FP 1:1 model (from B6 model trained on B1..B5)
    sc_b6, clf_b6 = fp10_models_by_blk[6]
    top_fp_coefs = sorted(
        [{"feature": fn, "std_coef": round(float(c), 4)} for fn, c in zip(BP_FEAT_NAMES, clf_b6.coef_[0])],
        key=lambda r: abs(r["std_coef"]), reverse=True,
    )[:10]

    # Cross-TF 4H & 1D verification of S2-D 2D BP
    ct_4h = _eval_cross_tf_2d_bp(df_4h, (3, 4, 5, 6, 7, 8), stride_bars=6, h_max_bars=72, purge_bars=72)
    ct_1d = _eval_cross_tf_2d_bp(df_1d, (3, 4, 5, 6), stride_bars=2, h_max_bars=45, purge_bars=45)

    h3_summary = {
        "h1_1h_first_passage_1to1": {
            "G0_RW_Price_Room_Only": fp10_g0,
            "G1_Plus_ZLEMA_Cascade": fp10_g1,
            "G2_Plus_BB_AFS_Stoch": fp10_g2,
            "G3_Full_S2D_Plus_MacroP4": fp10_full,
        },
        "h1_1h_asymmetric_barriers": {
            "FP_1.5_to_1_B0": fp15_b0, "FP_1.5_to_1_S2D": fp15_full,
            "FP_2.0_to_1_B0": fp20_b0, "FP_2.0_to_1_S2D": fp20_full,
        },
        "h1_1h_parent_wall_survival": {
            "B1_RW_Price_Deterministic_Room": wh_b1,
            "S2D_Full_2D_BP": wh_full,
        },
        "top_fp_1to1_std_coefs": top_fp_coefs,
        "cross_tf_4h": ct_4h,
        "cross_tf_1d": ct_1d,
    }

    # ==========================================================================
    # [6/7] H4: ORTHOGONAL FUSION ONTO CS28_C3, CS32_F6 & PURE0 (EXACT 1m MTM!)
    # ==========================================================================
    print("[6/7] Running H4 (CS28_C3 & CS32_F6 & Pure0 Orthogonal Fusion with S2-D First-Passage & I2* Cone)...")
    tr_c3 = cs28["trades"]["CS28_C3_Plus_FastS3Damp"]
    tr_p0 = cs28["trades"]["CS28_P2_Pure0_Lap12_Plus_FastS3Damp"]
    FEE_40 = float(exp196.FEE_40)
    FEE_60 = float(exp196.FEE_60)

    def _annotate_cs33_trades(tr_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for t in tr_list:
            es = int(t["entry_sec"])
            ii = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
            d_val = 1 if t["side"] == "long" else -1
            is_r3 = str(t.get("reason", "")).startswith("R3:")
            k_slv = 5 if is_r3 else 7  # 55h for 4H_R3, 144h for 1D_C1/S1
            j_slv = solve_ks.index(k_slv)
            b = int(blk_id[ii]) if ii >= 0 else 1

            # CS-32 F6 sensors (strictly causal on ALL blocks B1..B6)
            z_in_bb_al = float(d_val * enh_by_k[k_slv]["enh_z_in_bb_raw"][ii]) if ii >= 0 else float("nan")
            stoch_slp_al = float(d_val * enh_by_k[k_slv]["enh_stoch_slope_raw"][ii]) if ii >= 0 else float("nan")
            os_k = int(z_pair[k_slv]["order_sign"][ii]) if ii >= 0 else 0

            # Deterministic RW_Price_Room (causal on ALL blocks B1..B6!)
            rw_room_trade = float("nan")
            p_fp_trade = float("nan")
            p_wall_trade = float("nan")
            i2_cone_ratio = float("nan")
            if ii >= 400 and os_k != 0:
                det_t = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, ii, horizon_max=H_max)
                rw_rm_os = float(det_t["rw_parent_room"][j_slv])
                rw_room_trade = rw_rm_os if os_k == d_val else -rw_rm_os
                # Strictly OOS B2..B6 causal S2-D & I2* predictions (B1 stays NaN -> neutral mult=1.0!)
                if b >= 2 and b in fp10_models_by_blk:
                    row_bp = extract_bp_feature_row(k_slv, ii, rw_rm_os, z_pair, z_casc, z_reach, sr_lad, enh_by_k[k_slv])
                    if all(np.isfinite(v) for v in row_bp):
                        x_v = np.asarray(row_bp, dtype=float)[None, :]
                        sc_f, clf_f = fp10_models_by_blk[b]
                        p_os = float(clf_f.predict_proba(sc_f.transform(x_v))[0, 1])
                        # Exact log-dual symmetry: if trade opposes os_k, +1σ along d_val == -1σ along os_k -> 1 - p_os!
                        p_fp_trade = p_os if os_k == d_val else (1.0 - p_os)
                        sc_w, clf_w = wh_models_by_blk[b]
                        pw_os = float(clf_w.predict_proba(sc_w.transform(x_v))[0, 1])
                        p_wall_trade = pw_os if os_k == d_val else (1.0 - pw_os)
                if b >= 2 and b in vol_models_by_blk and k_slv in vol_models_by_blk[b]:
                    xv_row = X_vol[k_slv][ii]
                    if np.all(np.isfinite(xv_row)):
                        sc_v, reg_v, cal_q80, base_q80 = vol_models_by_blk[b][k_slv]
                        q_hat = float(np.exp(np.clip(reg_v.predict(sc_v.transform(xv_row[None, :]))[0], -3.0, 2.0))) * cal_q80
                        i2_cone_ratio = q_hat / max(base_q80, 1e-6)

            rows.append({
                "t": t, "blk": b, "k_slv": k_slv, "d_val": d_val,
                "z_in_bb_al": z_in_bb_al, "stoch_slp_al": stoch_slp_al,
                "rw_room_trade": rw_room_trade, "p_fp_trade": p_fp_trade,
                "p_wall_trade": p_wall_trade, "i2_cone_ratio": i2_cone_ratio,
                "net_ret": float(t["net_ret_40"]),
            })
        return rows

    ann_c3 = _annotate_cs33_trades(tr_c3)
    ann_p0 = _annotate_cs33_trades(tr_p0)

    # Winner vs Loser separation audit on CS28_C3 OOS B2..B6
    c3_b26 = [r for r in ann_c3 if r["blk"] >= 2]
    y_ret = np.array([r["net_ret"] for r in c3_b26], dtype=float)
    y_win = y_ret > 0.0
    b_arr = np.array([r["blk"] for r in c3_b26], dtype=int)
    h4_sep_audit = []
    for fk, flbl in (
        ("p_fp_trade", "S2-D 純価格 First-Passage ±1σ 先達確率 (順方向)"),
        ("rw_room_trade", "決定論 RW_Price_Room (順方向)"),
        ("p_wall_trade", "S2-D 親壁維持確率 (順方向)"),
        ("i2_cone_ratio", "S2-C 因果 I2* 到達コーン拡大倍率"),
        ("z_in_bb_al", "参考: CS-32 ZLEMA-in-BB過伸長"),
    ):
        v = np.array([float(r[fk]) for r in c3_b26], dtype=float)
        ok = np.isfinite(v)
        ok_d, ok_c = ok & (b_arr <= 4), ok & (b_arr >= 5)
        def _smd(m: np.ndarray) -> float | None:
            w, l = v[m & y_win], v[m & (~y_win)]
            if len(w) < 5 or len(l) < 5:
                return None
            return round((float(np.mean(w)) - float(np.mean(l))) / max(math.sqrt(0.5 * (float(np.var(w)) + float(np.var(l)))), 1e-8), 3)
        h4_sep_audit.append({
            "feature": fk, "label": flbl,
            "ic_b26": round(float(spearmanr(v[ok], y_ret[ok]).statistic), 4) if np.sum(ok) >= 15 else None,
            "ic_disc": round(float(spearmanr(v[ok_d], y_ret[ok_d]).statistic), 4) if np.sum(ok_d) >= 10 else None,
            "ic_conf": round(float(spearmanr(v[ok_c], y_ret[ok_c]).statistic), 4) if np.sum(ok_c) >= 10 else None,
            "smd_b26": _smd(ok), "smd_disc": _smd(ok_d), "smd_conf": _smd(ok_c),
        })

    # Exact synchronized weight + net_ret_40/60 1m MTM portfolio builder
    def _apply_cs33_overlay(
        ann_rows: list[dict[str, Any]],
        *,
        use_f6: bool = False,
        fp_lo: float | None = None,
        fp_damp: float = 0.65,
        fp_hi: float | None = None,
        fp_boost: float = 1.15,
        use_i2_invvol: bool = False,
        use_rw_room_damp: bool = False,
    ) -> list[dict[str, Any]]:
        out = []
        for r in ann_rows:
            t = r["t"]
            mult = 1.0
            if use_f6:
                if np.isfinite(r["z_in_bb_al"]) and r["z_in_bb_al"] > 0.50 and np.isfinite(r["stoch_slp_al"]) and r["stoch_slp_al"] < 0.0:
                    mult *= 0.65
            if fp_lo is not None and np.isfinite(r["p_fp_trade"]) and r["p_fp_trade"] < fp_lo:
                mult *= fp_damp
            if fp_hi is not None and np.isfinite(r["p_fp_trade"]) and r["p_fp_trade"] > fp_hi:
                mult *= fp_boost
            if use_i2_invvol and np.isfinite(r["i2_cone_ratio"]) and r["i2_cone_ratio"] > 0.1:
                mult *= float(np.clip(1.0 / r["i2_cone_ratio"], 0.75, 1.25))
            if use_rw_room_damp and np.isfinite(r["rw_room_trade"]) and r["rw_room_trade"] > 0.25:
                # Over-extended positive rw_room (far ahead of parent wall) dampened
                mult *= 0.70

            w_new = float(t["weight"]) * mult
            raw_r = float(t["gross_ret"])
            out.append({
                **t, "weight": w_new,
                "net_ret_40": float(raw_r - FEE_40) * w_new,
                "net_ret_60": float(raw_r - FEE_60) * w_new,
            })
        return out

    strat_books = {
        "CS28_C3_Baseline": tr_c3,
        "CS32_F6_StochExhaustDamp": _apply_cs33_overlay(ann_c3, use_f6=True),
        "CS33_G1_FP_LowDamp": _apply_cs33_overlay(ann_c3, fp_lo=0.48, fp_damp=0.65),
        "CS33_G2_FP_TwoTierSize": _apply_cs33_overlay(ann_c3, fp_lo=0.46, fp_damp=0.65, fp_hi=0.58, fp_boost=1.15),
        "CS33_G3_I2Cone_InvVolSize": _apply_cs33_overlay(ann_c3, use_i2_invvol=True),
        "CS33_G4_F6_Plus_FP_LowDamp": _apply_cs33_overlay(ann_c3, use_f6=True, fp_lo=0.48, fp_damp=0.65),
        "CS33_G5_F6_Plus_FP_TwoTier": _apply_cs33_overlay(ann_c3, use_f6=True, fp_lo=0.46, fp_damp=0.65, fp_hi=0.58, fp_boost=1.15),
        "CS33_G6_F6_Plus_I2ConeSize": _apply_cs33_overlay(ann_c3, use_f6=True, use_i2_invvol=True),
        "CS28_Pure0_Baseline": tr_p0,
        "CS32_Pure0_F6_Baseline": _apply_cs33_overlay(ann_p0, use_f6=True),
        "CS33_Pure0_F6_Plus_FP_LowDamp": _apply_cs33_overlay(ann_p0, use_f6=True, fp_lo=0.48, fp_damp=0.65),
        "CS33_Pure0_F6_Plus_FP_TwoTier": _apply_cs33_overlay(ann_p0, use_f6=True, fp_lo=0.46, fp_damp=0.65, fp_hi=0.58, fp_boost=1.15),
        "CS33_Pure0_F6_Plus_I2ConeSize": _apply_cs33_overlay(ann_p0, use_f6=True, use_i2_invvol=True),
    }
    h4_portfolios = {
        sn: _eval_portfolio_1m(tb, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
        for sn, tb in strat_books.items()
    }

    # 4x4 sensitivity plateau for F6 + FP_LowDamp (fp_thr x fp_damp)
    plateau_fp = []
    for thr in (0.42, 0.46, 0.50, 0.54):
        for dm in (0.50, 0.60, 0.70, 0.80):
            tb = _apply_cs33_overlay(ann_c3, use_f6=True, fp_lo=thr, fp_damp=dm)
            mg = exp220._grid_stats(tb, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            sg = exp171._summarize_subset(tb, use_60bps=False)
            plateau_fp.append({
                "fp_thr": thr, "damp": dm,
                "pf40": round(float(sg["pf"]), 2), "tot40": round(float(mg["tot40"]), 2),
                "mdd_1m": round(float(mg["mdd"]), 2), "calmar": round(float(mg["calmar"]), 2),
                "b26_calmar": round(float(mg["calmar_b26"]), 2),
            })

    # ==========================================================================
    # [7/7] SAVE METRICS.JSON & GENERATE 4 PUBLICATION-GRADE PLOTS
    # ==========================================================================
    print("[7/7] Saving metrics.json & generating 4 verified plots...")
    metrics = {
        "experiment": "246-cs33-rw-price-filter-constrained-i2-cone-and-2d-bp-barrier",
        "issue": 246,
        "runtime_sec": round(time.time() - t0, 1),
        "dev_universe": f"{df_1h.index.min()} .. {df_1h.index.max()}",
        "holdout_sealed": True,
        "invariants": invariants,
        "H1_true_null_and_mint": {
            "h1_1h_by_horizon": h1_1h,
            "cross_tf_inertia": cross_tf_inertia,
            "algebraic_consistency": {
                "cs32_previous_sigma": 0.0515,
                "s2b_mint_exact_identity_err": id_err,
            },
        },
        "H2_i2_distributional_and_cone": h2_summary,
        "H3_2d_bp_first_passage_and_wall": h3_summary,
        "H4_orthogonal_portfolio_fusion": {
            "residual_sensor_separation": h4_sep_audit,
            "portfolios_1m_mtm": h4_portfolios,
            "plateau_4x4_f6_plus_fp_damp": plateau_fp,
        },
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(_clean_json(metrics), indent=2, ensure_ascii=False), encoding="utf-8")

    xk = np.arange(len(eval_ks))
    klbls = [f"k={k}\n({ZLEMA_ULTRA_LADDER[k]}h)" for k in eval_ks]

    # --- PLOT 1: H1 True-Null RW_Price_Filter Inertia, MinT Consistency & Cross-TF ---
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))
    xh = np.arange(3)

    ax = axes[0, 0]
    in_g = [h1_1h[hn]["pooled"]["inertia_gain_pct"] for hn in h_names]
    cs32_ss = [-25.97, -9.09, -2.86]
    s2b_ss = [h1_1h[hn]["pooled"]["ss_s2b_b26_pct"] for hn in h_names]
    ax.bar(xh - 0.25, in_g, 0.25, label="RW_Price_Filter 既知慣性 (vs Flat)", color="#7f8c8d", alpha=0.9)
    ax.bar(xh, cs32_ss, 0.25, label="旧 CS-32 真のSkill (vs RW_Price)", color="#e74c3c", alpha=0.88)
    ax.bar(xh + 0.25, s2b_ss, 0.25, label="S2-B 潜在価格MinT (vs RW_Price)", color="#27ae60", alpha=0.92)
    ax.axhline(0.0, color="#2c3e50", lw=1.0)
    for i, (vi, vc, vb) in enumerate(zip(in_g, cs32_ss, s2b_ss)):
        ax.text(i - 0.25, vi + 1.0, f"+{vi:.1f}%", ha="center", va="bottom", fontsize=7.2)
        ax.text(i, vc - 1.5, f"{vc:+.1f}%", ha="center", va="top", fontsize=7.0)
        ax.text(i + 0.25, vb + 1.0, f"{vb:+.2f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xh); ax.set_xticklabels(h_names)
    ax.set_ylabel("MAE 削減率 / 真の Skill Score (%)")
    ax.set_title("(A) 決定論的フィルタ慣性 vs 真のイノベーション Skill (1H OOS B2..B6)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.2, loc="upper right")

    ax = axes[0, 1]
    xtf = np.arange(len(cross_tf_inertia))
    for off, (ck, lbl, col) in enumerate([("inertia_02_pct", "0.2*S_k", "#2980b9"), ("inertia_05_pct", "0.5*S_k", "#16a085"), ("inertia_10_pct", "1.0*S_k", "#8e44ad")]):
        vs = [r[ck] for r in cross_tf_inertia]
        bs = ax.bar(xtf + (off - 1) * 0.25, vs, 0.25, label=lbl, color=col, alpha=0.9)
        for bi, v in zip(bs, vs):
            ax.text(bi.get_x() + bi.get_width() / 2, v + 0.8, f"+{v:.1f}%", ha="center", va="bottom", fontsize=6.7)
    ax.set_xticks(xtf); ax.set_xticklabels([r["tf"] for r in cross_tf_inertia])
    ax.set_ylabel("RW_Price_Filter 決定論的慣性削減率 (%)")
    ax.set_ylim(0, 56)
    ax.set_title("(B) 全4時間足横断 (1M/1H/4H/1D): ZLEMA 決定論的フィルタ慣性の普遍性", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.3)

    ax = axes[1, 0]
    for off, (hn, col) in enumerate([("0.2*S_k", "#2980b9"), ("0.5*S_k", "#27ae60"), ("1.0*S_k", "#8e44ad")]):
        vs = [r["ss_s2b_b26_pct"] for r in h1_1h[hn]["per_scale"]]
        ax.bar(xk + (off - 1) * 0.26, vs, 0.26, label=f"S2-B MinT ({hn})", color=col, alpha=0.88)
    ax.axhline(0.0, color="#2c3e50", lw=1.0, ls="--")
    ax.set_xticks(xk); ax.set_xticklabels(klbls)
    ax.set_ylabel("真のイノベーション Skill Score (%)")
    ax.set_ylim(-1.6, 0.6)
    ax.set_title("(C) 個別スケール k 別 S2-B MinT: 無条件平均点予測のマルチンゲール境界 (-0.01..-1.1%)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.3)

    ax = axes[1, 1]
    ax.bar([0, 1], [0.0515, 0.0], 0.45, color=["#e74c3c", "#27ae60"], alpha=0.9)
    ax.text(0, 0.053, "0.0515 σ\n(旧 CS-32 軟結合)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.text(1, 0.004, f"{id_err:.1e} σ\n(S2-B 共通潜在価格 MinT: 厳密ゼロ!)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1e8449")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["旧 CS-32\n(軟らかい加重平均)", "S2-B 共通潜在価格\nMinT 制約射影"])
    ax.set_ylabel("階層間フィルタ整合違反誤差 (σ 単位)")
    ax.set_ylim(0, 0.072)
    ax.set_title("(D) 階層間代数整合性: 同一潜在価格制約による完全整合化", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"CS-33 H1: 真の帰無仮説 RW_Price_Filter・全4時間足慣性普遍性 ＆ 共通潜在価格 MinT 制約 (Causality=0.0, Dual={dual_mint:.1e})", fontsize=10.8, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOTS_DIR / "obs_cs33_h1_true_null_and_mint_consistency.png", dpi=145)
    plt.close(fig)

    # --- PLOT 2: H2 Causal I2* Heteroskedastic CRPS, 80% Cone & 6D Energy Score ---
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.0))

    ax = axes[0, 0]
    cd = [r["crps_skill_disc_pct"] for r in crps_per_k]
    cc = [r["crps_skill_conf_pct"] for r in crps_per_k]
    b1 = ax.bar(xk - 0.18, cd, 0.36, label="CRPS Skill Disc (B2..B4)", color="#2980b9", alpha=0.9)
    b2 = ax.bar(xk + 0.18, cc, 0.36, label="CRPS Skill Conf (B5..B6)", color="#16a085", alpha=0.9)
    ax.axhline(0.0, color="#2c3e50", lw=1.0)
    for bi, v in zip(b1, cd):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 0.04, f"{v:+.2f}%", ha="center", va="bottom", fontsize=6.8)
    for bi, v in zip(b2, cc):
        ax.text(bi.get_x() + bi.get_width() / 2, v + (0.04 if v >= 0 else -0.09), f"{v:+.2f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.8, fontweight="bold")
    ax.set_xticks(xk); ax.set_xticklabels(klbls)
    ax.set_ylabel("CRPS Skill vs RW_Price (%)")
    ax.set_ylim(-0.35, max(max(cd), max(cc)) * 1.28)
    ax.set_title(f"(A) 個別スケール周辺分布 CRPS Skill (全6/6勝: 全体 {h2_summary['pooled_crps_b26']['crps_skill_b26_pct']:+.2f}%)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.3)

    ax = axes[0, 1]
    wg = [r["winkler_gain_pct"] for r in crps_per_k]
    cv = [r["cov_s2c_pct"] for r in crps_per_k]
    bars = ax.bar(xk, wg, 0.50, color="#8e44ad", alpha=0.9)
    ax.axhline(0.0, color="#2c3e50", lw=1.0)
    for bi, v, c_v in zip(bars, wg, cv):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 0.08, f"{v:+.2f}%\n(Cov {c_v:.1f}%)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xk); ax.set_xticklabels(klbls)
    ax.set_ylabel("80% 到達コーン Winkler 改善率 vs RW_Price (%)")
    ax.set_ylim(0, max(wg) * 1.32)
    ax.set_title(f"(B) 因果 I2* 適応 80% 到達コーン (全6/6勝: vs RWP {h2_summary['cone_80pct_b26']['winkler_gain_b26_pct']:+.2f}%, vs 旧CS32 {h2_summary['cone_80pct_b26']['winkler_gain_vs_cs32_pct']:+.2f}%)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 0]
    w_cmp = [1.9231, h2_summary["cone_80pct_b26"]["rwp_static_winkler"], h2_summary["cone_80pct_b26"]["s2c_i2_winkler"]]
    b_cmp = ax.bar([0, 1, 2], w_cmp, 0.48, color=["#e74c3c", "#7f8c8d", "#27ae60"], alpha=0.9)
    for bi, v in zip(b_cmp, w_cmp):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 0.025, f"{v:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["旧 CS-32 コーン\n(非RW_Price中心)", "RW_Price 静的コーン\n(等分散基準)", "CS-33 S2-C 適応コーン\n(MinT + 因果I2*異分散)"])
    ax.set_ylabel("80% 区間 Winkler Score (低いほど高精度・鋭敏)")
    ax.set_ylim(1.4, 2.08)
    ax.set_title("(C) 80% 到達コーンの段階的進化 (旧CS-32 → RW_Price → S2-C 異分散)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    es_s2 = h2_summary["joint_6scale_energy_score_48h"]
    x3 = np.arange(3)
    v_es = [es_s2["es_skill_disc_pct"], es_s2["es_skill_conf_pct"], es_s2["es_skill_b26_pct"]]
    b_es = ax.bar(x3, v_es, 0.48, color=["#2980b9", "#16a085", "#27ae60"], alpha=0.9)
    for bi, v in zip(b_es, v_es):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 0.06, f"{v:+.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x3); ax.set_xticklabels(["Discovery\n(B2..B4)", "Confirmation\n(B5..B6)", "OOS 全体\n(B2..B6)"])
    ax.set_ylabel("6次元同時 Energy Score 改善率 (%)")
    ax.set_ylim(0, max(v_es) * 1.30)
    ax.set_title(f"(D) 6スケール同時分布 Energy Score (48h): RWP {es_s2['rwp_homosk']:.4f} → S2-C {es_s2['s2c_constrained_i2']:.4f}", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("CS-33 H2: 因果 I2* 異分散アンサンブル・CRPS・80% 到達コーン ＆ 6次元同時 Energy Score (BTCUSD 1H OOS)", fontsize=10.8, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOTS_DIR / "obs_cs33_h2_i2_distributional_crps_es_cone.png", dpi=145)
    plt.close(fig)

    # --- PLOT 3: H3 S2-D 2D BP First-Passage Barriers (1:1, 1.5:1, 2:1), Ablation & Cross-TF ---
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))

    ax = axes[0, 0]
    a0 = [fp10_g0["per_scale_auroc"].get(k, 0.5) for k in eval_ks]
    a1 = [fp10_full["per_scale_auroc"].get(k, 0.5) for k in eval_ks]
    ax.bar(xk - 0.18, a0, 0.36, label=f"G0 RW_Price_Room (全体 {fp10_g0['auroc_b26']:.3f})", color="#95a5a6", alpha=0.9)
    b2 = ax.bar(xk + 0.18, a1, 0.36, label=f"S2-D 2D伝播 (全体 {fp10_full['auroc_b26']:.3f}, Conf {fp10_full['auroc_conf']:.3f})", color="#d35400", alpha=0.9)
    ax.axhline(0.50, color="#2c3e50", ls="--", lw=1.0)
    for bi, v in zip(b2, a1):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xk); ax.set_xticklabels(klbls)
    ax.set_ylim(0.45, max(a1) + 0.06)
    ax.set_ylabel("First-Passage ±1σ AUROC")
    ax.set_title("(A) 1H 個別スケール別 純未来価格 First-Passage ±1σ バリア予測 (全6/6圧勝)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.2, loc="upper left")

    ax = axes[0, 1]
    ab_names = ["G0\nRW_Price\nRoomのみ", "G1\n+ZLEMA\nカスケード", "G2\n+BB/AFS\n/Stoch呼吸", "G3 (Full)\n+マクロ\nΔ=+4共鳴"]
    ab_d = [fp10_g0["auroc_disc"], fp10_g1["auroc_disc"], fp10_g2["auroc_disc"], fp10_full["auroc_disc"]]
    ab_c = [fp10_g0["auroc_conf"], fp10_g1["auroc_conf"], fp10_g2["auroc_conf"], fp10_full["auroc_conf"]]
    xab = np.arange(4)
    ax.bar(xab - 0.18, ab_d, 0.36, label="Discovery (B2..B4)", color="#3498db", alpha=0.9)
    b2 = ax.bar(xab + 0.18, ab_c, 0.36, label="Confirmation (B5..B6)", color="#27ae60", alpha=0.9)
    for i, (vd, vc) in enumerate(zip(ab_d, ab_c)):
        ax.text(i - 0.18, vd + 0.005, f"{vd:.3f}", ha="center", va="bottom", fontsize=7.2)
        ax.text(i + 0.18, vc + 0.005, f"{vc:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xab); ax.set_xticklabels(ab_names, fontsize=7.5)
    ax.set_ylim(0.48, max(max(ab_d), max(ab_c)) + 0.06)
    ax.set_ylabel("AUROC")
    ax.set_title("(B) 特徴グループ累積アブレーション: 呼吸・多階層カスケードが純価格経路を牽引", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.3, loc="upper left")

    ax = axes[1, 0]
    bar_lbls = ["1.0σ : 1.0σ\n(対称)", "1.5σ : 1.0σ\n(リスクリワード1.5)", "2.0σ : 1.0σ\n(リスクリワード2.0)"]
    b0_as = [fp10_g0["auroc_b26"], fp15_b0["auroc_b26"], fp20_b0["auroc_b26"]]
    s2_as = [fp10_full["auroc_b26"], fp15_full["auroc_b26"], fp20_full["auroc_b26"]]
    s2_cf = [fp10_full["auroc_conf"], fp15_full["auroc_conf"], fp20_full["auroc_conf"]]
    xas = np.arange(3)
    ax.bar(xas - 0.24, b0_as, 0.24, label="RW_Price_Room (B2..B6)", color="#95a5a6", alpha=0.9)
    ax.bar(xas, s2_as, 0.24, label="S2-D 2D伝播 (B2..B6)", color="#e67e22", alpha=0.9)
    ax.bar(xas + 0.24, s2_cf, 0.24, label="S2-D 2D伝播 (Conf B5..B6)", color="#16a085", alpha=0.9)
    for i, (v0, v1, v2) in enumerate(zip(b0_as, s2_as, s2_cf)):
        ax.text(i - 0.24, v0 + 0.005, f"{v0:.3f}", ha="center", va="bottom", fontsize=7.0)
        ax.text(i, v1 + 0.005, f"{v1:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.text(i + 0.24, v2 + 0.005, f"{v2:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xas); ax.set_xticklabels(bar_lbls)
    ax.set_ylim(0.48, max(max(s2_as), max(s2_cf)) + 0.06)
    ax.set_ylabel("AUROC")
    ax.set_title("(C) 非対称リスクリワード First-Passage バリア予測 (1:1 / 1.5:1 / 2:1)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.1, loc="upper left")

    ax = axes[1, 1]
    tf_lbls = ["1H\n(k=3..8)", "4H\n(k=3..8)", "1D\n(k=3..6)"]
    tf_fp0 = [fp10_g0["auroc_b26"], ct_4h["fp_1sigma"]["B0_RW_Price_Room"]["auroc_b26"], ct_1d["fp_1sigma"]["B0_RW_Price_Room"]["auroc_b26"]]
    tf_fp2 = [fp10_full["auroc_b26"], ct_4h["fp_1sigma"]["S2D_2D_BP"]["auroc_b26"], ct_1d["fp_1sigma"]["S2D_2D_BP"]["auroc_b26"]]
    tf_wl2 = [wh_full["auroc_b26"], ct_4h["wall_survival"]["S2D_2D_BP"]["auroc_b26"], ct_1d["wall_survival"]["S2D_2D_BP"]["auroc_b26"]]
    xt = np.arange(3)
    ax.bar(xt - 0.24, tf_fp0, 0.24, label="FP ±1σ: RW_Price_Room", color="#95a5a6", alpha=0.9)
    ax.bar(xt, tf_fp2, 0.24, label="FP ±1σ: S2-D 2D伝播", color="#d35400", alpha=0.9)
    ax.bar(xt + 0.24, tf_wl2, 0.24, label="親壁維持: S2-D 2D伝播", color="#2980b9", alpha=0.9)
    for i, (v0, v1, v2) in enumerate(zip(tf_fp0, tf_fp2, tf_wl2)):
        ax.text(i - 0.24, v0 + 0.008, f"{v0:.3f}", ha="center", va="bottom", fontsize=7.0)
        ax.text(i, v1 + 0.008, f"{v1:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.text(i + 0.24, v2 + 0.008, f"{v2:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xt); ax.set_xticklabels(tf_lbls)
    ax.set_ylim(0.32, 0.96)
    ax.set_ylabel("OOS AUROC (B2..B6)")
    ax.set_title("(D) 時間足横断検証 (1H / 4H / 1D): 2D 多階層伝播の普遍性", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.2, loc="upper left")

    fig.suptitle("CS-33 H3: 2D 多階層メッセージ伝播による純価格 First-Passage バリア ＆ 親壁維持予測 (1H/4H/1D OOS)", fontsize=10.8, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOTS_DIR / "obs_cs33_h3_2d_bp_first_passage_and_cross_tf.png", dpi=145)
    plt.close(fig)

    # --- PLOT 4: H4 Portfolio Fusion onto CS28_C3 & CS32_F6 + 4x4 Plateau + Pure0 ---
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))

    ax = axes[0, 0]
    ys = np.arange(len(h4_sep_audit))
    sd_v = [r["smd_disc"] or 0.0 for r in h4_sep_audit]
    sc_v = [r["smd_conf"] or 0.0 for r in h4_sep_audit]
    ax.barh(ys - 0.18, sd_v, 0.35, label="Win-Loss SMD (Disc B2..B4)", color="#3498db", alpha=0.9)
    ax.barh(ys + 0.18, sc_v, 0.35, label="Win-Loss SMD (Conf B5..B6)", color="#e67e22", alpha=0.9)
    ax.axvline(0.0, color="#2c3e50", lw=1.0)
    ax.set_yticks(ys); ax.set_yticklabels([r["label"] for r in h4_sep_audit], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("標準化平均差 SMD (Win - Loss)")
    ax.set_title("(A) CS28_C3 残余勝敗に対する CS-33 新センサー分離力 (Disc vs Conf)", fontweight="bold")
    ax.grid(axis="x", alpha=0.25); ax.legend(fontsize=7.2)

    ax = axes[0, 1]
    show_s = [
        ("CS28_C3_Baseline", "C3\n基準"),
        ("CS32_F6_StochExhaustDamp", "CS32_F6\n最上位"),
        ("CS33_G1_FP_LowDamp", "G1\nFP低確率抑制"),
        ("CS33_G3_I2Cone_InvVolSize", "G3\nI2*逆ボラ"),
        ("CS33_G4_F6_Plus_FP_LowDamp", "G4\nF6+FP抑制"),
        ("CS33_G5_F6_Plus_FP_TwoTier", "G5\nF6+FP2段"),
        ("CS33_G6_F6_Plus_I2ConeSize", "G6\nF6+I2*"),
    ]
    xs4 = np.arange(len(show_s))
    cf = [h4_portfolios[k]["calmar"] for k, _ in show_s]
    cb = [h4_portfolios[k]["b26_calmar"] for k, _ in show_s]
    pf = [h4_portfolios[k]["pf40"] for k, _ in show_s]
    ax.bar(xs4 - 0.18, cf, 0.36, label="Full Calmar (1m MTM)", color="#2980b9", alpha=0.9)
    ax.bar(xs4 + 0.18, cb, 0.36, label="OOS B2..B6 Calmar (1m MTM)", color="#27ae60", alpha=0.9)
    for i_s, (v1, v2, vp) in enumerate(zip(cf, cb, pf)):
        ax.text(i_s - 0.18, v1 + 0.12, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.8)
        ax.text(i_s + 0.18, v2 + 0.12, f"{v2:.2f}\nPF{vp:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(xs4); ax.set_xticklabels([l for _, l in show_s], fontsize=7.2)
    ax.set_ylabel("Calmar Ratio (Exact 1m MTM @40bps)")
    ax.set_ylim(0, max(max(cf), max(cb)) * 1.25)
    ax.set_title("(B) CS-33 直交融合ポートフォリオ比較 (vs C3 ＆ CS32_F6)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.2, loc="upper left")

    ax = axes[1, 0]
    thrs = [0.42, 0.46, 0.50, 0.54]
    dms = [0.50, 0.60, 0.70, 0.80]
    mat_c = np.zeros((4, 4)); mat_p = np.zeros((4, 4))
    for r in plateau_fp:
        ri, ci = thrs.index(r["fp_thr"]), dms.index(r["damp"])
        mat_c[ri, ci] = r["b26_calmar"]; mat_p[ri, ci] = r["pf40"]
    im = ax.imshow(mat_c, cmap="YlGn", aspect="auto")
    mid_c = 0.5 * (float(np.min(mat_c)) + float(np.max(mat_c)))
    for ri in range(4):
        for ci in range(4):
            tc = "white" if mat_c[ri, ci] >= mid_c else "#1a252f"
            ax.text(ci, ri, f"B26Cal {mat_c[ri, ci]:.2f}\nPF {mat_p[ri, ci]:.2f}", ha="center", va="center", fontsize=7.5, fontweight="bold", color=tc)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"damp={d:.2f}" for d in dms])
    ax.set_yticks(range(4)); ax.set_yticklabels([f"p_FP<{t:.2f}" for t in thrs])
    ax.set_title(f"(C) F6 + S2-D FP低確率抑制 4x4 プラトー (F6基準 B26Cal={h4_portfolios['CS32_F6_StochExhaustDamp']['b26_calmar']:.2f}, PF={h4_portfolios['CS32_F6_StochExhaustDamp']['pf40']:.2f})", fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="OOS B2..B6 Calmar")

    ax = axes[1, 1]
    p_specs = [
        ("CS28_C3_Baseline", "C3基準", "#7f8c8d", (12, -16)),
        ("CS32_F6_StochExhaustDamp", "C3+F6", "#27ae60", (-12, 28)),
        ("CS33_G4_F6_Plus_FP_LowDamp", "G4(F6+FP)", "#2980b9", (12, -8)),
        ("CS33_G6_F6_Plus_I2ConeSize", "G6(F6+I2*)", "#8e44ad", (38, 12)),
        ("CS28_Pure0_Baseline", "Pure0基準", "#95a5a6", (-80, -20)),
        ("CS32_Pure0_F6_Baseline", "Pure0+F6", "#e67e22", (-80, 10)),
        ("CS33_Pure0_F6_Plus_FP_LowDamp", "Pure0+G4", "#d35400", (-82, -16)),
    ]
    xs_d, ys_d = [], []
    for pk, pl, col, off_xy in p_specs:
        mm = h4_portfolios[pk]
        xv, yv = abs(mm["mdd_1m"]), mm["tot40"]
        xs_d.append(xv); ys_d.append(yv)
        ax.scatter(xv, yv, s=110, color=col, edgecolors="#2c3e50", zorder=4)
        ax.annotate(f"{pl}\n(PF{mm['pf40']:.2f}, Cal{mm['calmar']:.2f})", (xv, yv), xytext=off_xy, textcoords="offset points", fontsize=6.9, arrowprops={"arrowstyle": "-", "color": "#95a5a6", "lw": 0.7})
    ax.set_xlim(min(xs_d) - 1.8, max(xs_d) + 2.5)
    ax.set_ylim(min(ys_d) - 5.0, max(ys_d) + 10.0)
    ax.set_xlabel("1m MTM 最大ドローダウン |1mDD| (%) — 左ほど低リスク")
    ax.set_ylabel("Full Tot40 (%) — 上ほど高リターン")
    ax.set_title("(D) C3 / F6 ＆ Pure0 転移マップ (1m MTM リターン vs DD)", fontweight="bold")
    ax.grid(alpha=0.25)

    fig.suptitle("CS-33 H4: S2-D First-Passage ＆ I2* 到達コーンの CS-28 / CS-32 F6 / Pure0 直交融合監査", fontsize=10.8, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOTS_DIR / "obs_cs33_h4_portfolio_fusion_and_plateau.png", dpi=145)
    plt.close(fig)

    print(f"\nDone in {time.time() - t0:.1f}s! Metrics & 4 plots saved under {EXP_DIR}")
    print("=== CS-33 QUICK VERIFICATION SUMMARY ===")
    for hn in h_names:
        print(f"  H1 [{hn:7s}]", h1_1h[hn]["pooled"])
    print("  H2 CRPS:", h2_summary["pooled_crps_b26"])
    print("  H2 Cone:", h2_summary["cone_80pct_b26"])
    print("  H2 6D ES:", h2_summary["joint_6scale_energy_score_48h"])
    print(f"  H3 1H FP 1:1  : G0={fp10_g0['auroc_b26']} -> S2D={fp10_full['auroc_b26']} (Disc {fp10_full['auroc_disc']} / Conf {fp10_full['auroc_conf']}, BSS {fp10_full['brier_skill_pct']:+.2f}%)")
    print(f"  H3 1H FP 1.5:1: B0={fp15_b0['auroc_b26']} -> S2D={fp15_full['auroc_b26']} (Conf {fp15_full['auroc_conf']})")
    print(f"  H3 1H FP 2.0:1: B0={fp20_b0['auroc_b26']} -> S2D={fp20_full['auroc_b26']} (Conf {fp20_full['auroc_conf']})")
    print(f"  H3 4H FP 1:1  : B0={ct_4h['fp_1sigma']['B0_RW_Price_Room']['auroc_b26']} -> S2D={ct_4h['fp_1sigma']['S2D_2D_BP']['auroc_b26']} | Wall: {ct_4h['wall_survival']['S2D_2D_BP']['auroc_b26']}")
    print(f"  H3 1D FP 1:1  : B0={ct_1d['fp_1sigma']['B0_RW_Price_Room']['auroc_b26']} -> S2D={ct_1d['fp_1sigma']['S2D_2D_BP']['auroc_b26']} | Wall: {ct_1d['wall_survival']['S2D_2D_BP']['auroc_b26']}")
    for sname, pm in h4_portfolios.items():
        print(f"  H4 [{sname:31s}] N={pm['n']:3d} PF40={pm['pf40']:.2f} Tot40={pm['tot40']:+.2f}% 1mDD={pm['mdd_1m']:.2f}% Cal={pm['calmar']:.2f} B26Cal={pm['b26_calmar']:.2f} Blks={pm['pos_blocks_of_6']}/6")


if __name__ == "__main__":
    main()
