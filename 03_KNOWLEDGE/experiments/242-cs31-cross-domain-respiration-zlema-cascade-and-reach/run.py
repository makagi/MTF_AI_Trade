#!/usr/bin/env python3
"""CS-31 (Issue #242): Cross-Domain Synthesis — Scale-k Respiration & Timing for
Pure-ZLEMA 6-State Transitions, ZLEMA Projected Reach/Wall Physics, and
Orthogonal Fusion onto the CS-28 Champion Portfolio.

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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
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
    _expanding_causal_z,
    build_scale_relative_stencil,
    compute_scale_ladder_state,
)
from src.zlema_sr_field import (
    PAIR_STATES,
    ZLEMA_ULTRA_LADDER,
    compute_zlema_cascade_state,
    compute_zlema_pair_ladder,
    compute_zlema_projected_reach_field,
    compute_zlema_sr_ladder,
)

plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 140,
    "font.size": 8.2,
})


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs31", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp196 = _load_mod("exp196_cs31", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp216 = _load_mod("exp216_cs31", "03_KNOWLEDGE/experiments/216-cs18-hocap-coil-frontier-and-universal-i4v2/run.py")
exp220 = _load_mod("exp220_cs31", "03_KNOWLEDGE/experiments/220-cs20-mor212h2-ix-s2box-i2rv/run.py")
exp236 = _load_mod("exp236_cs31", "03_KNOWLEDGE/experiments/236-cs28-sitpyr-fast-s3-surgical-audit/run.py")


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
    """Map each timestamp to integer WF block 1..6."""
    out = np.full(len(ts_idx), 6, dtype=np.int8)
    for bi, (_, bs, be) in enumerate(WF_DEV_BLOCKS, start=1):
        m = (ts_idx >= pd.Timestamp(bs, tz="UTC")) & (ts_idx <= pd.Timestamp(be, tz="UTC") + pd.Timedelta(hours=23, minutes=59))
        out[m] = bi
    return out


def _max_abs_diff_strict(a: np.ndarray, b: np.ndarray, sl: slice) -> float:
    x, y = a[sl], b[sl]
    fx, fy = np.isfinite(x), np.isfinite(y)
    if np.any(fx ^ fy):
        return float("inf")
    both = fx & fy
    return float(np.max(np.abs(x[both] - y[both]))) if np.any(both) else 0.0


def _build_cross_domain_features_k(
    k: int,
    z_lad: dict[str, Any],
    z_pair: dict[int, dict[str, np.ndarray]],
    z_casc: dict[int, dict[str, np.ndarray]],
    z_reach: dict[int, dict[str, np.ndarray]],
    sr_lad: dict[str, Any],
    sit_pyr: dict[str, Any],
    fast_s3_margin: np.ndarray,
    z_lap12_map: dict[int, np.ndarray],
) -> dict[str, dict[str, np.ndarray]]:
    """Build strictly causal, strictly EVEN cross-domain feature groups at scale `k`.

    All directional (ODD) quantities are multiplied by `order_sign_k` (ODD) so that
    every resulting feature is strictly EVEN under exact log-dual reflection.
    """
    S_k = int(ZLEMA_ULTRA_LADDER[k])
    zsd = z_lad["scales"][S_k]
    pk = z_pair[k]
    pk_ch = z_pair[k - 1]
    pk_pa = z_pair[k + 1]
    ck_ch = z_casc[k - 1]  # child P_{k-1} -> P_k
    ck_pa = z_casc[k]      # P_k -> parent P_{k+1}
    rk = z_reach[k]
    os_k = pk["order_sign"].astype(float)
    st_k = pk["state_id"]
    st_ch = pk_ch["state_id"]
    st_pa = pk_pa["state_id"]

    # Directional wall/room aligned with pair stack direction os_k (strictly EVEN!)
    runway_opp_dir = np.where(os_k > 0, rk["runway_opp_long"], np.where(os_k < 0, rk["runway_opp_short"], np.nan))
    runway_any_dir = np.where(os_k > 0, rk["runway_any_long"], np.where(os_k < 0, rk["runway_any_short"], np.nan))
    ix_room_dir = np.where(os_k > 0, rk["ix_room_long"], np.where(os_k < 0, rk["ix_room_short"], np.nan))
    proj_lin_dir = os_k * rk["proj_linear_delta"]
    proj_curv_dir = os_k * rk["proj_curv_delta"]
    proj_rail_dir = os_k * rk["proj_rail_gap"]

    # Group 0: ZLEMA Self kinematics
    f_self = {
        "z_st_par": (st_k == 0).astype(float),
        "z_st_div": (st_k == 1).astype(float),
        "z_st_conv": (st_k == 2).astype(float),
        "z_st_ctrx": (st_k == 3).astype(float),
        "z_st_ctrdiv": (st_k == 4).astype(float),
        "z_abs_gap": pk["abs_gap"],
        "z_d_abs_gap": pk["d_abs_gap"],
        "z_vel_dir": os_k * zsd["vel"],
        "z_acc_dir": os_k * zsd["acc"],
        "z_dist_dir": os_k * zsd["dist"],
        "z_cross_cnt": pk["cross_cnt"],
        "z_vflip_cnt": pk["vel_flip_cnt"],
    }

    # Group 1: ZLEMA Cascade + Projected Rail / Wall
    f_casc = {
        "z_ch_div": (st_ch == 1).astype(float),
        "z_ch_conv": (st_ch == 2).astype(float),
        "z_ch_ctrx": (st_ch == 3).astype(float),
        "z_ch_ctrdiv": (st_ch == 4).astype(float),
        "z_ch_co": ck_ch["co_aligned"].astype(float),
        "z_ch_ubrk": ck_ch["upward_breakdown_level"].astype(float),
        "z_ch_abs_gap": pk_ch["abs_gap"],
        "z_ch_d_gap": pk_ch["d_abs_gap"],
        "z_pa_div": (st_pa == 1).astype(float),
        "z_pa_conv": (st_pa == 2).astype(float),
        "z_pa_co": ck_pa["co_aligned"].astype(float),
        "z_pa_trap": ck_pa["cascade_collapse_trap"].astype(float),
        "z_proj_lin_dir": proj_lin_dir,
        "z_proj_curv_dir": proj_curv_dir,
        "z_proj_rail_dir": proj_rail_dir,
        "z_runway_opp_dir": runway_opp_dir,
        "z_runway_any_dir": runway_any_dir,
        "z_ix_room_dir": ix_room_dir,
    }

    # Group 2: Cross-Domain Scale-k Respiration & Timing (from scale_relative.py)
    sd_sr = sr_lad["scales"][S_k]
    sd_sr_p1 = sr_lad["scales"][int(ZLEMA_ULTRA_LADDER[k + 1])]
    f_resp_time = {
        # Respiration (呼吸)
        "sr_sq_pct": sd_sr["sq_pct"],
        "sr_exp_rate": sd_sr["exp_rate"],
        "sr_width_norm": sd_sr["width_norm"],
        "sr_vol_z": sd_sr["vol_z"],
        "sr_box_chop": sd_sr["box_chop"],
        "sr_ker": sd_sr["ker"],
        "sr_cliff_mag": sd_sr["cliff_mag"],
        "sr_sq_pct_p1": sd_sr_p1["sq_pct"],
        "sr_z_lap12": z_lap12_map[k],
        # Timing (タイミング・勢い・枯渇時計)
        "sr_pos_dir": os_k * sd_sr["pos"],
        "sr_abs_pos": np.abs(sd_sr["pos"]),
        "sr_stoch_dir": os_k * (sd_sr["stoch_d"] - 0.5),
        "sr_afs_dir": os_k * sd_sr["afs"],
        "sr_afs_slope_dir": os_k * sd_sr["afs_slope"],
        "sr_afs_curv_dir": os_k * sd_sr["afs_curv"],
        "sr_slope_mid_dir": os_k * sd_sr["slope_mid"],
        "sr_curv_mid_dir": os_k * sd_sr["curv_mid"],
        "sr_fast_s3_margin": fast_s3_margin,
        "sr_sit_shear_s1": sit_pyr["channels"]["S1_Trend"]["shear"],
        "sr_sit_shear_s3": sit_pyr["channels"]["S3_Exhaust"]["shear"],
    }

    return {"self": f_self, "casc": f_casc, "resp_time": f_resp_time}


def _pack_mat(dicts: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, list[str]]:
    names: list[str] = []
    cols: list[np.ndarray] = []
    for d in dicts:
        for k, v in d.items():
            names.append(k)
            cols.append(np.asarray(v, dtype=float))
    return np.column_stack(cols), names


def _purged_wf_binary(
    X: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    blk_id: np.ndarray,
    purge_bars: int,
    stride: int,
) -> dict[str, Any]:
    """Strictly causal expanding purged WF LogisticRegression across B2..B6."""
    n = len(y)
    idx_all = np.arange(0, n, max(1, int(stride)))
    valid = mask & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    idx_v = idx_all[valid[idx_all]]

    oos_p = np.full(len(idx_v), np.nan, dtype=float)
    oos_y = y[idx_v].astype(int)
    oos_b = blk_id[idx_v]
    clim_p = np.full(len(idx_v), np.nan, dtype=float)

    for b in range(2, 7):
        te_loc = np.flatnonzero(oos_b == b)
        if len(te_loc) < 20:
            continue
        te_first_t = int(idx_v[te_loc[0]])
        tr_loc = np.flatnonzero((oos_b < b) & (idx_v <= te_first_t - 1 - purge_bars))
        if len(tr_loc) < 80 or len(np.unique(oos_y[tr_loc])) < 2:
            continue
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[idx_v[tr_loc]])
        Xte = sc.transform(X[idx_v[te_loc]])
        clf = LogisticRegression(C=0.25, max_iter=300)
        clf.fit(Xtr, oos_y[tr_loc])
        oos_p[te_loc] = clf.predict_proba(Xte)[:, 1]
        clim_p[te_loc] = float(np.mean(oos_y[tr_loc]))

    m_ok = np.isfinite(oos_p)
    if int(np.sum(m_ok)) < 50 or len(np.unique(oos_y[m_ok])) < 2:
        return {"n": 0, "auc": None, "auc_disc": None, "auc_conf": None, "brier_skill_pct": None, "per_block": {}}

    auc_all = float(roc_auc_score(oos_y[m_ok], oos_p[m_ok]))
    md = m_ok & np.isin(oos_b, [2, 3, 4])
    mc = m_ok & np.isin(oos_b, [5, 6])
    auc_d = float(roc_auc_score(oos_y[md], oos_p[md])) if (int(np.sum(md)) >= 30 and len(np.unique(oos_y[md])) == 2) else None
    auc_c = float(roc_auc_score(oos_y[mc], oos_p[mc])) if (int(np.sum(mc)) >= 30 and len(np.unique(oos_y[mc])) == 2) else None
    bs_mod = float(np.mean((oos_p[m_ok] - oos_y[m_ok]) ** 2))
    bs_clm = float(np.mean((clim_p[m_ok] - oos_y[m_ok]) ** 2))
    bss = 100.0 * (1.0 - bs_mod / max(bs_clm, 1e-12))

    per_blk = {}
    for b in range(2, 7):
        mb = m_ok & (oos_b == b)
        if int(np.sum(mb)) >= 20 and len(np.unique(oos_y[mb])) == 2:
            per_blk[f"B{b}"] = round(float(roc_auc_score(oos_y[mb], oos_p[mb])), 4)
        else:
            per_blk[f"B{b}"] = None

    return {
        "n": int(np.sum(m_ok)),
        "auc": round(auc_all, 4),
        "auc_disc": round(auc_d, 4) if auc_d is not None else None,
        "auc_conf": round(auc_c, 4) if auc_c is not None else None,
        "brier_skill_pct": round(bss, 2),
        "per_block": per_blk,
    }


def _purged_wf_reg(
    X: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    blk_id: np.ndarray,
    purge_bars: int,
    stride: int,
) -> dict[str, Any]:
    """Strictly causal expanding purged WF Ridge regression across B2..B6."""
    n = len(y)
    idx_all = np.arange(0, n, max(1, int(stride)))
    valid = mask & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    idx_v = idx_all[valid[idx_all]]

    oos_p = np.full(len(idx_v), np.nan, dtype=float)
    oos_y = y[idx_v].astype(float)
    oos_b = blk_id[idx_v]
    clim_y = np.full(len(idx_v), np.nan, dtype=float)

    for b in range(2, 7):
        te_loc = np.flatnonzero(oos_b == b)
        if len(te_loc) < 20:
            continue
        te_first_t = int(idx_v[te_loc[0]])
        tr_loc = np.flatnonzero((oos_b < b) & (idx_v <= te_first_t - 1 - purge_bars))
        if len(tr_loc) < 80:
            continue
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[idx_v[tr_loc]])
        Xte = sc.transform(X[idx_v[te_loc]])
        reg = Ridge(alpha=50.0)
        reg.fit(Xtr, oos_y[tr_loc])
        oos_p[te_loc] = reg.predict(Xte)
        clim_y[te_loc] = float(np.mean(oos_y[tr_loc]))

    m_ok = np.isfinite(oos_p)
    if int(np.sum(m_ok)) < 50:
        return {"n": 0, "ic": None, "ic_disc": None, "ic_conf": None, "r2": None, "per_block_ic": {}}

    ic_all = float(spearmanr(oos_p[m_ok], oos_y[m_ok]).statistic)
    md = m_ok & np.isin(oos_b, [2, 3, 4])
    mc = m_ok & np.isin(oos_b, [5, 6])
    ic_d = float(spearmanr(oos_p[md], oos_y[md]).statistic) if int(np.sum(md)) >= 30 else None
    ic_c = float(spearmanr(oos_p[mc], oos_y[mc]).statistic) if int(np.sum(mc)) >= 30 else None
    mse = float(np.mean((oos_p[m_ok] - oos_y[m_ok]) ** 2))
    var = float(np.mean((oos_y[m_ok] - clim_y[m_ok]) ** 2))
    r2 = 1.0 - mse / max(var, 1e-12)

    per_blk = {}
    for b in range(2, 7):
        mb = m_ok & (oos_b == b)
        per_blk[f"B{b}"] = round(float(spearmanr(oos_p[mb], oos_y[mb]).statistic), 4) if int(np.sum(mb)) >= 20 else None

    return {
        "n": int(np.sum(m_ok)),
        "ic": round(ic_all, 4),
        "ic_disc": round(ic_d, 4) if ic_d is not None else None,
        "ic_conf": round(ic_c, 4) if ic_c is not None else None,
        "r2": round(r2, 4),
        "per_block_ic": per_blk,
    }


def _agg_subset(lst: list[dict[str, Any]]) -> dict[str, Any]:
    if not lst:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "tot40": 0.0, "avg_bps": 0.0}
    s = exp171._summarize_subset(lst, use_60bps=False)
    tot = sum(float(t["net_ret_40"]) for t in lst)
    avg_bps = 10000.0 * tot / max(sum(float(t["weight"]) for t in lst), 1e-9)
    return {
        "n": int(len(lst)),
        "wr": round(float(s["wr"]), 1),
        "pf": round(min(float(s["pf"]), 99.99), 2),
        "tot40": round(float(tot) * 100.0, 2),
        "avg_bps": round(float(avg_bps), 1),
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
    # Block breakdown B1..B6 (exact WF_DEV_BLOCKS boundary)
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
    print("[1/6] Loading strictly sealed BTCUSD Dev Universe & running CS-28 Champion core...")
    df_1h, df_1m = exp171.load_sealed_wf_universe()
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    ts_1h = pd.DatetimeIndex(df_1h.index)
    ts_1h_close = exp171.to_unix_sec(ts_1h) + 3600
    blk_id = _block_ids(ts_1h)
    n_1h = len(df_1h)

    # Reuse exact CS-28 core (gives scale_relative ladder, sit_pyr, fast_s3_margin, exact CS-28 trade books!)
    cs28 = exp236.run_cs28_core(df_1h, df_1m, include_full_analysis=False)
    sr_lad = cs28["ladder"]
    sit_pyr = cs28["sit_pyr"]
    fast_s3_margin = cs28["fast_s3_margin"]
    df_1d = cs28["df_1d"]
    base_ctx = cs28["base_ctx"]
    ts_1m_sec = base_ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    i_b2_1m = int(np.searchsorted(ts_1m_sec, int(pd.Timestamp(WF_DEV_BLOCKS[1][1], tz="UTC").timestamp()), side="left"))

    # Causal expanding-Z pyr_logrv_lap12 for k in 3..9 (exact same definition as CS-26/CS-28)
    z_lap12_map: dict[int, np.ndarray] = {}
    for k in range(3, 10):
        st_f6 = build_scale_relative_stencil(sr_lad, k, include_f6=True)
        j_lap = st_f6["even_names"].index("pyr_logrv_lap12")
        z_lap12_map[k] = _expanding_causal_z(st_f6["even_mat"][:, j_lap], min_samples=720, clip_abs=3.0)

    print("[2/6] Computing Pure-ZLEMA ladder (..17711), pair kinematics, cascade & projected reach field...")
    pair_ks = tuple(range(2, 16))
    coupled_ks = tuple(range(2, 15))
    reach_ks = tuple(range(3, 11))
    z_lad = compute_zlema_sr_ladder(df_1h, ladder=ZLEMA_ULTRA_LADDER)
    z_pair = compute_zlema_pair_ladder(z_lad, pair_ks=pair_ks)
    z_casc = {k: compute_zlema_cascade_state(z_pair, k) for k in coupled_ks}
    z_reach = {k: compute_zlema_projected_reach_field(z_lad, k) for k in reach_ks}

    # --- Real-data Invariants for compute_zlema_projected_reach_field ---
    print("[3/6] Verifying real-data causality (0.0) & exact log-dual symmetry (<1e-10) for ZLEMA Reach Field...")
    t_sh = int(n_1h * 0.72)
    df_1h_s = df_1h.copy()
    df_1h_s.iloc[t_sh:, :] *= 1.45
    z_lad_s = compute_zlema_sr_ladder(df_1h_s, ladder=ZLEMA_ULTRA_LADDER)
    z_reach_s = {k: compute_zlema_projected_reach_field(z_lad_s, k) for k in (5, 7)}
    c_err = 0.0
    for k in (5, 7):
        for fk in ("proj_linear_delta", "proj_curv_delta", "proj_rail_gap", "runway_opp_long", "runway_opp_short", "ix_room_long", "ix_room_short"):
            c_err = max(c_err, _max_abs_diff_strict(z_reach[k][fk], z_reach_s[k][fk], slice(0, t_sh)))

    p0 = float(df_1h["close"].iloc[0])
    df_1h_d = invert_ohlc_log_dual(df_1h, p0=p0)
    z_lad_d = compute_zlema_sr_ladder(df_1h_d, ladder=ZLEMA_ULTRA_LADDER)
    z_reach_d = {k: compute_zlema_projected_reach_field(z_lad_d, k) for k in (5, 7)}
    d_odd, d_mir, d_mm = 0.0, 0.0, 0
    for k in (5, 7):
        for ok in ("proj_linear_delta", "proj_curv_delta", "proj_rail_gap", "wall_cap_asymmetry"):
            d_odd = max(d_odd, _max_abs_diff_strict(z_reach[k][ok], -z_reach_d[k][ok], slice(None)))
        for kl, ks in (("runway_any_long", "runway_any_short"), ("runway_opp_long", "runway_opp_short"), ("ix_room_long", "ix_room_short")):
            d_mir = max(d_mir, _max_abs_diff_strict(z_reach[k][kl], z_reach_d[k][ks], slice(None)))
        d_mm += int(np.sum(z_reach[k]["is_open_sky_long"] != z_reach_d[k]["is_open_sky_short"]))
    inv_out = {
        "causality_t_shock": t_sh,
        "reach_causality_max_diff": c_err,
        "reach_dual_odd_max_err": d_odd,
        "reach_dual_mirror_max_err": d_mir,
        "reach_dual_discrete_mismatches": d_mm,
        "all_passed": (c_err == 0.0) and (d_odd < 1e-10) and (d_mir < 1e-10) and (d_mm == 0),
    }
    print(f"  Reach Field Invariants: {inv_out}")
    assert inv_out["all_passed"]

    # ==========================================================================
    # [4/6] H1: SCALE-k RESPIRATION & TIMING -> PURE-ZLEMA 6-STATE TRANSITIONS
    # ==========================================================================
    print("[4/6] Running H1 (Respiration/Timing -> ZLEMA 6-State Transitions) & H2 (ZLEMA Wall/Proj -> Reach_k)...")
    h1_ks = (3, 4, 5, 6, 7, 8, 9)
    h1_brk_rows, h1_ign_rows = [], []
    uni_ic_brk: dict[str, list[float]] = {}
    uni_ic_ign: dict[str, list[float]] = {}

    f_groups_by_k = {
        k: _build_cross_domain_features_k(k, z_lad, z_pair, z_casc, z_reach, sr_lad, sit_pyr, fast_s3_margin, z_lap12_map)
        for k in h1_ks
    }

    for k in h1_ks:
        S_k = int(ZLEMA_ULTRA_LADDER[k])
        d_k = int(z_lad["scales"][S_k]["d_k"])
        st_k = z_pair[k]["state_id"]
        fg = f_groups_by_k[k]

        X0, _ = _pack_mat([fg["self"]])
        X1, _ = _pack_mat([fg["self"], fg["casc"]])
        X2, n2 = _pack_mat([fg["resp_time"]])
        X3, _ = _pack_mat([fg["self"], fg["casc"], fg["resp_time"]])

        st_nxt = np.full(n_1h, -1, dtype=np.int8)
        st_nxt[:-d_k] = st_k[d_k:]

        # Transition A: TREND (0,1) -> BREAKDOWN (2,3,4,5) at t + d_k
        m_tr = (np.isin(st_k, [0, 1])) & (st_nxt >= 0)
        y_brk = np.where(m_tr, np.isin(st_nxt, [2, 3, 4, 5]).astype(float), np.nan)
        r0 = _purged_wf_binary(X0, y_brk, m_tr, blk_id, purge_bars=d_k, stride=d_k)
        r1 = _purged_wf_binary(X1, y_brk, m_tr, blk_id, purge_bars=d_k, stride=d_k)
        r2 = _purged_wf_binary(X2, y_brk, m_tr, blk_id, purge_bars=d_k, stride=d_k)
        r3 = _purged_wf_binary(X3, y_brk, m_tr, blk_id, purge_bars=d_k, stride=d_k)
        h1_brk_rows.append({
            "k": k, "scale": S_k, "horizon_dk": d_k,
            "M0_ZLEMA_Self": r0, "M1_ZLEMA_Cascade": r1, "M2_Resp_Timing": r2, "M3_Combined": r3,
            "delta_auc_M3_minus_M1": round(r3["auc"] - r1["auc"], 4) if (r3["auc"] and r1["auc"]) else None,
            "delta_auc_disc": round(r3["auc_disc"] - r1["auc_disc"], 4) if (r3["auc_disc"] and r1["auc_disc"]) else None,
            "delta_auc_conf": round(r3["auc_conf"] - r1["auc_conf"], 4) if (r3["auc_conf"] and r1["auc_conf"]) else None,
        })

        # Transition B: STALL (2,3,5) -> IGNITION (0,1) at t + d_k
        m_st = (np.isin(st_k, [2, 3, 5])) & (st_nxt >= 0)
        y_ign = np.where(m_st, np.isin(st_nxt, [0, 1]).astype(float), np.nan)
        i0 = _purged_wf_binary(X0, y_ign, m_st, blk_id, purge_bars=d_k, stride=d_k)
        i1 = _purged_wf_binary(X1, y_ign, m_st, blk_id, purge_bars=d_k, stride=d_k)
        i2 = _purged_wf_binary(X2, y_ign, m_st, blk_id, purge_bars=d_k, stride=d_k)
        i3 = _purged_wf_binary(X3, y_ign, m_st, blk_id, purge_bars=d_k, stride=d_k)
        h1_ign_rows.append({
            "k": k, "scale": S_k, "horizon_dk": d_k,
            "M0_ZLEMA_Self": i0, "M1_ZLEMA_Cascade": i1, "M2_Resp_Timing": i2, "M3_Combined": i3,
            "delta_auc_M3_minus_M1": round(i3["auc"] - i1["auc"], 4) if (i3["auc"] and i1["auc"]) else None,
            "delta_auc_disc": round(i3["auc_disc"] - i1["auc_disc"], 4) if (i3["auc_disc"] and i1["auc_disc"]) else None,
            "delta_auc_conf": round(i3["auc_conf"] - i1["auc_conf"], 4) if (i3["auc_conf"] and i1["auc_conf"]) else None,
        })

        # Univariate Spearman IC of each Respiration/Timing feature on OOS B2..B6
        idx_s = np.arange(0, n_1h - d_k, d_k)
        mb_u = idx_s[(blk_id[idx_s] >= 2) & m_tr[idx_s]]
        mi_u = idx_s[(blk_id[idx_s] >= 2) & m_st[idx_s]]
        for j, fname in enumerate(n2):
            v_b = X2[mb_u, j]
            ok_b = np.isfinite(v_b)
            if int(np.sum(ok_b)) >= 50:
                uni_ic_brk.setdefault(fname, []).append(float(spearmanr(v_b[ok_b], y_brk[mb_u[ok_b]]).statistic))
            v_i = X2[mi_u, j]
            ok_i = np.isfinite(v_i)
            if int(np.sum(ok_i)) >= 50:
                uni_ic_ign.setdefault(fname, []).append(float(spearmanr(v_i[ok_i], y_ign[mi_u[ok_i]]).statistic))

    h1_top_brk = sorted(
        [{"feature": fn, "mean_ic": round(float(np.mean(vs)), 4), "sign_agree": f"{sum(1 for x in vs if x * np.mean(vs) > 0)}/{len(vs)}"} for fn, vs in uni_ic_brk.items()],
        key=lambda r: abs(r["mean_ic"]), reverse=True,
    )[:10]
    h1_top_ign = sorted(
        [{"feature": fn, "mean_ic": round(float(np.mean(vs)), 4), "sign_agree": f"{sum(1 for x in vs if x * np.mean(vs) > 0)}/{len(vs)}"} for fn, vs in uni_ic_ign.items()],
        key=lambda r: abs(r["mean_ic"]), reverse=True,
    )[:10]

    h1_summary = {
        "breakdown_mean_auc": {
            m: round(float(np.mean([r[m]["auc"] for r in h1_brk_rows if r[m]["auc"] is not None])), 4)
            for m in ("M0_ZLEMA_Self", "M1_ZLEMA_Cascade", "M2_Resp_Timing", "M3_Combined")
        },
        "breakdown_m3_beats_m1_scales": f"{sum(1 for r in h1_brk_rows if (r['delta_auc_M3_minus_M1'] or 0) > 0)}/{len(h1_brk_rows)}",
        "breakdown_mean_delta_disc": round(float(np.mean([r["delta_auc_disc"] for r in h1_brk_rows if r["delta_auc_disc"] is not None])), 4),
        "breakdown_mean_delta_conf": round(float(np.mean([r["delta_auc_conf"] for r in h1_brk_rows if r["delta_auc_conf"] is not None])), 4),
        "ignition_mean_auc": {
            m: round(float(np.mean([r[m]["auc"] for r in h1_ign_rows if r[m]["auc"] is not None])), 4)
            for m in ("M0_ZLEMA_Self", "M1_ZLEMA_Cascade", "M2_Resp_Timing", "M3_Combined")
        },
        "ignition_m3_beats_m1_scales": f"{sum(1 for r in h1_ign_rows if (r['delta_auc_M3_minus_M1'] or 0) > 0)}/{len(h1_ign_rows)}",
        "ignition_mean_delta_disc": round(float(np.mean([r["delta_auc_disc"] for r in h1_ign_rows if r["delta_auc_disc"] is not None])), 4),
        "ignition_mean_delta_conf": round(float(np.mean([r["delta_auc_conf"] for r in h1_ign_rows if r["delta_auc_conf"] is not None])), 4),
        "top_resp_timing_ic_breakdown": h1_top_brk,
        "top_resp_timing_ic_ignition": h1_top_ign,
        "per_scale_breakdown": h1_brk_rows,
        "per_scale_ignition": h1_ign_rows,
    }

    # ==========================================================================
    # H2: ZLEMA PROJECTED RAIL & OPPOSING WALL -> REACH_k / MFE PHYSICS
    # ==========================================================================
    h2_ks = (4, 5, 6, 7, 8, 9)
    lc, lh, ll = z_lad["lc"], z_lad["lh"], z_lad["ll"]
    wall_bins = {b: {"d_mfe": [], "c_mfe": [], "d_net": [], "c_net": [], "d_rat": [], "c_rat": [], "d_big": [], "c_big": []} for b in ("Capped_<0.5σ", "Mid_0.5..1.5σ", "OpenSky_>=1.5σ")}
    ix_bins = {b: {"d_mfe": [], "c_mfe": [], "d_rat": [], "c_rat": []} for b in ("TightIX_<0.4σ", "MidIX_0.4..1.2σ", "OpenIX_>=1.2σ")}
    h2_reg_mfe_rows, h2_reg_rat_rows = [], []

    for k in h2_ks:
        S_k = int(ZLEMA_ULTRA_LADDER[k])
        sig_k = z_lad["scales"][S_k]["sigma"]
        os_k = z_pair[k]["order_sign"].astype(float)
        fg = f_groups_by_k[k]
        rw_opp = fg["casc"]["z_runway_opp_dir"]
        ix_rm = fg["casc"]["z_ix_room_dir"]

        # Exact forward max favorable excursion (Reach_k) & MAE_k over next S_k bars
        win_hi = np.max(np.lib.stride_tricks.sliding_window_view(lh[1:], S_k), axis=1)
        win_lo = np.min(np.lib.stride_tricks.sliding_window_view(ll[1:], S_k), axis=1)
        m_len = len(win_hi)
        sig_s = np.where(np.isfinite(sig_k[:m_len]) & (sig_k[:m_len] > 1e-8), sig_k[:m_len], np.nan)
        mfe_k = np.full(n_1h, np.nan)
        mae_k = np.full(n_1h, np.nan)
        net_k = np.full(n_1h, np.nan)
        mfe_k[:m_len] = np.where(os_k[:m_len] > 0, (win_hi - lc[:m_len]) / sig_s, np.where(os_k[:m_len] < 0, (lc[:m_len] - win_lo) / sig_s, np.nan))
        mae_k[:m_len] = np.where(os_k[:m_len] > 0, (lc[:m_len] - win_lo) / sig_s, np.where(os_k[:m_len] < 0, (win_hi - lc[:m_len]) / sig_s, np.nan))
        mfe_k = np.maximum(0.0, mfe_k)
        mae_k = np.maximum(0.0, mae_k)
        net_k[:m_len] = os_k[:m_len] * (lc[S_k : S_k + m_len] - lc[:m_len]) / sig_s
        rat_k = mfe_k / np.maximum(mfe_k + mae_k, 1e-8)

        stride = max(2, S_k // 5)
        idx = np.arange(0, m_len, stride)
        idx = idx[(blk_id[idx] >= 2) & (os_k[idx] != 0) & np.isfinite(mfe_k[idx]) & np.isfinite(rw_opp[idx]) & np.isfinite(ix_rm[idx])]
        for ii in idx:
            is_d = blk_id[ii] <= 4
            rw = float(rw_opp[ii])
            b_rw = "Capped_<0.5σ" if rw < 0.5 else ("Mid_0.5..1.5σ" if rw < 1.5 else "OpenSky_>=1.5σ")
            wall_bins[b_rw]["d_mfe" if is_d else "c_mfe"].append(float(mfe_k[ii]))
            wall_bins[b_rw]["d_net" if is_d else "c_net"].append(float(net_k[ii]))
            wall_bins[b_rw]["d_rat" if is_d else "c_rat"].append(float(rat_k[ii]))
            wall_bins[b_rw]["d_big" if is_d else "c_big"].append(1.0 if mfe_k[ii] >= 1.2 else 0.0)

            ixv = float(ix_rm[ii])
            b_ix = "TightIX_<0.4σ" if ixv < 0.4 else ("MidIX_0.4..1.2σ" if ixv < 1.2 else "OpenIX_>=1.2σ")
            ix_bins[b_ix]["d_mfe" if is_d else "c_mfe"].append(float(mfe_k[ii]))
            ix_bins[b_ix]["d_rat" if is_d else "c_rat"].append(float(rat_k[ii]))

        # Purged WF Ridge regression for Reach_k (MFE) & Reach_Ratio_k
        f_proj_only = {k2: fg["casc"][k2] for k2 in ("z_proj_lin_dir", "z_proj_curv_dir", "z_proj_rail_dir", "z_runway_opp_dir", "z_runway_any_dir", "z_ix_room_dir")}
        XR0, _ = _pack_mat([f_proj_only])
        XR1, _ = _pack_mat([fg["self"], fg["casc"]])
        XR2, _ = _pack_mat([fg["resp_time"]])
        XR3, _ = _pack_mat([fg["self"], fg["casc"], fg["resp_time"]])
        m_reg = (os_k != 0) & np.isfinite(mfe_k)
        h2_reg_mfe_rows.append({
            "k": k, "scale": S_k,
            "R0_ZLEMA_Proj_Wall": _purged_wf_reg(XR0, mfe_k, m_reg, blk_id, purge_bars=S_k, stride=stride),
            "R1_ZLEMA_Full": _purged_wf_reg(XR1, mfe_k, m_reg, blk_id, purge_bars=S_k, stride=stride),
            "R2_Resp_Timing": _purged_wf_reg(XR2, mfe_k, m_reg, blk_id, purge_bars=S_k, stride=stride),
            "R3_Unified": _purged_wf_reg(XR3, mfe_k, m_reg, blk_id, purge_bars=S_k, stride=stride),
        })
        h2_reg_rat_rows.append({
            "k": k, "scale": S_k,
            "R0_ZLEMA_Proj_Wall": _purged_wf_reg(XR0, rat_k, m_reg, blk_id, purge_bars=S_k, stride=stride),
            "R1_ZLEMA_Full": _purged_wf_reg(XR1, rat_k, m_reg, blk_id, purge_bars=S_k, stride=stride),
            "R2_Resp_Timing": _purged_wf_reg(XR2, rat_k, m_reg, blk_id, purge_bars=S_k, stride=stride),
            "R3_Unified": _purged_wf_reg(XR3, rat_k, m_reg, blk_id, purge_bars=S_k, stride=stride),
        })

    h2_wall_summary = []
    for bn, bv in wall_bins.items():
        all_mfe = bv["d_mfe"] + bv["c_mfe"]
        all_net = bv["d_net"] + bv["c_net"]
        all_rat = bv["d_rat"] + bv["c_rat"]
        all_big = bv["d_big"] + bv["c_big"]
        h2_wall_summary.append({
            "bin": bn, "n": len(all_mfe),
            "mfe_b26": round(float(np.mean(all_mfe)), 4),
            "mfe_disc": round(float(np.mean(bv["d_mfe"])), 4),
            "mfe_conf": round(float(np.mean(bv["c_mfe"])), 4),
            "net_b26": round(float(np.mean(all_net)), 4),
            "net_disc": round(float(np.mean(bv["d_net"])), 4),
            "net_conf": round(float(np.mean(bv["c_net"])), 4),
            "ratio_b26": round(float(np.mean(all_rat)), 4),
            "ratio_disc": round(float(np.mean(bv["d_rat"])), 4),
            "ratio_conf": round(float(np.mean(bv["c_rat"])), 4),
            "big_runner_pct": round(100.0 * float(np.mean(all_big)), 2),
        })

    h2_ix_summary = []
    for bn, bv in ix_bins.items():
        h2_ix_summary.append({
            "bin": bn, "n": len(bv["d_mfe"]) + len(bv["c_mfe"]),
            "mfe_b26": round(float(np.mean(bv["d_mfe"] + bv["c_mfe"])), 4),
            "ratio_b26": round(float(np.mean(bv["d_rat"] + bv["c_rat"])), 4),
            "ratio_disc": round(float(np.mean(bv["d_rat"])), 4),
            "ratio_conf": round(float(np.mean(bv["c_rat"])), 4),
        })

    h2_out = {
        "wall_runway_anatomy": h2_wall_summary,
        "ix_room_anatomy": h2_ix_summary,
        "mean_ic_reach_mfe": {
            m: round(float(np.mean([r[m]["ic"] for r in h2_reg_mfe_rows if r[m]["ic"] is not None])), 4)
            for m in ("R0_ZLEMA_Proj_Wall", "R1_ZLEMA_Full", "R2_Resp_Timing", "R3_Unified")
        },
        "mean_ic_reach_ratio": {
            m: round(float(np.mean([r[m]["ic"] for r in h2_reg_rat_rows if r[m]["ic"] is not None])), 4)
            for m in ("R0_ZLEMA_Proj_Wall", "R1_ZLEMA_Full", "R2_Resp_Timing", "R3_Unified")
        },
        "per_scale_reach_mfe": h2_reg_mfe_rows,
        "per_scale_reach_ratio": h2_reg_rat_rows,
    }

    # ==========================================================================
    # [5/6] H3: ORTHOGONAL FUSION ONTO CS-28 CHAMPION + 4x4 PLATEAU + RESIDUALS
    # ==========================================================================
    print("[5/6] Running H3 (CS-28 Orthogonal Pure-ZLEMA Fusion, 1m MTM, 4x4 Plateau & Residual Audit)...")
    tr_e4 = cs28["trades"]["CS22_E4_Combo_M1ChopDamper"]
    tr_c3 = cs28["trades"]["CS28_C3_Plus_FastS3Damp"]
    tr_p0 = cs28["trades"]["CS28_P2_Pure0_Lap12_Plus_FastS3Damp"]

    def _annotate_zlema(tr_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for t in tr_list:
            es = int(t["entry_sec"])
            ii = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
            d_val = 1 if t["side"] == "long" else -1
            is_r3 = str(t.get("reason", "")).startswith("R3:")
            k_slv = 5 if is_r3 else 7  # 55h for 4H_R3, 144h for 1D_C1/S1
            rk = z_reach[k_slv]
            pk = z_pair[k_slv]
            pk_ch = z_pair[k_slv - 1]
            ck_ch = z_casc[k_slv - 1]
            ck_pa = z_casc[k_slv]
            sd_sr = sr_lad["scales"][int(ZLEMA_ULTRA_LADDER[k_slv])]

            rw_opp = float((rk["runway_opp_long"] if d_val == 1 else rk["runway_opp_short"])[ii]) if ii >= 0 else float("nan")
            rw_any = float((rk["runway_any_long"] if d_val == 1 else rk["runway_any_short"])[ii]) if ii >= 0 else float("nan")
            ix_rm = float((rk["ix_room_long"] if d_val == 1 else rk["ix_room_short"])[ii]) if ii >= 0 else float("nan")
            proj_al = float(d_val * rk["proj_linear_delta"][ii]) if ii >= 0 else float("nan")
            st_k = int(pk["state_id"][ii]) if ii >= 0 else -1
            os_k = int(pk["order_sign"][ii]) if ii >= 0 else 0
            st_ch = int(pk_ch["state_id"][ii]) if ii >= 0 else -1
            os_ch = int(pk_ch["order_sign"][ii]) if ii >= 0 else 0
            ubrk_ch = int(ck_ch["upward_breakdown_level"][ii]) if ii >= 0 else -1
            trap_pa = int(ck_pa["cascade_collapse_trap"][ii]) if ii >= 0 else 0
            # Counter-trade child cascade wave: child P_{k-1} opposing trade direction OR child sending severe breakdown
            child_opp = (os_ch == -d_val) or (st_ch in (3, 4) and os_ch != d_val)
            stack_opp = (os_k == -d_val)
            # Also capture cross-domain features for residual missing-info audit
            rows.append({
                "t": t, "blk": int(blk_id[ii]) if ii >= 0 else 6, "slv": "4H_R3" if is_r3 else ("1D_C1" if "C1" in str(t.get("reason", "")) else "1D_S1"),
                "k_slv": k_slv, "ii": ii, "d_val": d_val,
                "rw_opp": rw_opp, "rw_any": rw_any, "ix_rm": ix_rm, "proj_al": proj_al,
                "st_k": st_k, "os_k": os_k, "st_ch": st_ch, "os_ch": os_ch,
                "ubrk_ch": ubrk_ch, "trap_pa": trap_pa, "child_opp": child_opp, "stack_opp": stack_opp,
                "fast_s3_m": float(fast_s3_margin[ii]) if ii >= 0 else float("nan"),
                "z_lap12": float(z_lap12_map[k_slv][ii]) if ii >= 0 else float("nan"),
                "sq_pct": float(sd_sr["sq_pct"][ii]) if ii >= 0 else float("nan"),
                "afs_slope_al": float(d_val * sd_sr["afs_slope"][ii]) if ii >= 0 else float("nan"),
                "afs_curv_al": float(d_val * sd_sr["afs_curv"][ii]) if ii >= 0 else float("nan"),
                "pos_al": float(d_val * sd_sr["pos"][ii]) if ii >= 0 else float("nan"),
                "box_chop": float(sd_sr["box_chop"][ii]) if ii >= 0 else float("nan"),
                "cliff_mag": float(sd_sr["cliff_mag"][ii]) if ii >= 0 else float("nan"),
                "net_ret": float(t["net_ret_40"]),
            })
        return rows

    ann_e4 = _annotate_zlema(tr_e4)
    ann_c3 = _annotate_zlema(tr_c3)

    # Dissect Pure-ZLEMA sensors on CS22_E4 & CS28_C3 (Full, B26, Disc, Conf)
    sensor_defs = [
        ("WallCap_rwOpp<1.0", lambda r: np.isfinite(r["rw_opp"]) and r["rw_opp"] < 1.0),
        ("WallCap_ixRoom<0.8", lambda r: np.isfinite(r["ix_rm"]) and r["ix_rm"] < 0.8),
        ("ZLEMA_ChildOpp", lambda r: bool(r["child_opp"])),
        ("ZLEMA_StackOpp", lambda r: bool(r["stack_opp"])),
        ("ZLEMA_ProjOverext>1.5", lambda r: np.isfinite(r["proj_al"]) and r["proj_al"] > 1.5),
        ("ZLEMA_ChildFullStretch", lambda r: int(r["ubrk_ch"]) == 0 and np.isfinite(r["pos_al"]) and r["pos_al"] > 1.20),
        ("ZLEMA_CascTrap", lambda r: int(r["trap_pa"]) == 1),
    ]
    h3_dissect: dict[str, list[dict[str, Any]]] = {}
    for bname, ann in (("CS22_E4", ann_e4), ("CS28_C3", ann_c3)):
        rows_d = []
        for sname, sfn in sensor_defs:
            rec_s = {"sensor": sname}
            for plbl, pfn in (("Full", lambda r: True), ("B26", lambda r: r["blk"] >= 2), ("Disc", lambda r: 2 <= r["blk"] <= 4), ("Conf", lambda r: r["blk"] >= 5)):
                sub = [r for r in ann if pfn(r)]
                hit = [r["t"] for r in sub if sfn(r)]
                clr = [r["t"] for r in sub if not sfn(r)]
                rec_s[plbl] = {"hit": _agg_subset(hit), "clear": _agg_subset(clr)}
            rows_d.append(rec_s)
        h3_dissect[bname] = rows_d

    # Portfolio-level 1m MTM fusion candidates on CS28_C3 & CS28_Pure0 (EXACT weight + net_ret_40/60 scaling!)
    FEE_40 = float(exp196.FEE_40)
    FEE_60 = float(exp196.FEE_60)

    def _apply_zlema_overlay(tr_base: list[dict[str, Any]], mode: str, thr: float = 1.5, damp: float = 0.65) -> list[dict[str, Any]]:
        out = []
        for t in tr_base:
            es = int(t["entry_sec"])
            ii = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
            d_val = 1 if t["side"] == "long" else -1
            is_r3 = str(t.get("reason", "")).startswith("R3:")
            k_slv = 5 if is_r3 else 7
            rk = z_reach[k_slv]
            pk = z_pair[k_slv]
            pk_ch = z_pair[k_slv - 1]
            ck_ch = z_casc[k_slv - 1]
            sd_sr = sr_lad["scales"][int(ZLEMA_ULTRA_LADDER[k_slv])]

            rw_opp = float((rk["runway_opp_long"] if d_val == 1 else rk["runway_opp_short"])[ii]) if ii >= 0 else float("nan")
            proj_al = float(d_val * rk["proj_linear_delta"][ii]) if ii >= 0 else float("nan")
            pos_al = float(d_val * sd_sr["pos"][ii]) if ii >= 0 else float("nan")
            cliff_v = float(sd_sr["cliff_mag"][ii]) if ii >= 0 else float("nan")
            os_ch = int(pk_ch["order_sign"][ii]) if ii >= 0 else 0
            st_ch = int(pk_ch["state_id"][ii]) if ii >= 0 else -1
            os_k = int(pk["order_sign"][ii]) if ii >= 0 else 0
            ubrk_ch = int(ck_ch["upward_breakdown_level"][ii]) if ii >= 0 else -1
            child_opp = (os_ch == -d_val) or (st_ch in (3, 4) and os_ch != d_val)
            stack_opp = (os_k == -d_val)

            mult = 1.0
            drop = False
            if mode == "wall_opp_damp":
                if np.isfinite(rw_opp) and rw_opp < thr:
                    mult *= damp
            elif mode == "wall_opp_veto":
                if np.isfinite(rw_opp) and rw_opp < thr:
                    drop = True
            elif mode == "stack_opp_damp":
                if stack_opp:
                    mult *= damp
            elif mode == "proj_overext_damp":
                if np.isfinite(proj_al) and proj_al > thr:
                    mult *= damp
            elif mode == "stretch_combo_damp":
                # Cross-domain late-chase damper: ZLEMA projected rail stretched + child zero pullback + BB overextended
                if (np.isfinite(proj_al) and proj_al > thr) and (ubrk_ch == 0):
                    mult *= damp
                elif np.isfinite(pos_al) and pos_al > 1.35 and (ubrk_ch == 0):
                    mult *= max(0.75, damp)
            elif mode == "fresh_boost_overext_damp":
                # Boost fresh early-ignition ZLEMA (StackOpp/ChildOpp), dampen overextended late chase
                if stack_opp or child_opp:
                    mult *= 1.15
                elif np.isfinite(proj_al) and proj_al > thr:
                    mult *= damp
            elif mode == "proj_plus_cliff_damp":
                if np.isfinite(proj_al) and proj_al > thr:
                    mult *= damp
                if np.isfinite(cliff_v) and cliff_v > 0.75:
                    mult *= 0.80

            if drop:
                continue
            w_new = float(t["weight"]) * mult
            raw_r = float(t["gross_ret"])
            nt = {
                **t,
                "weight": w_new,
                "net_ret_40": float(raw_r - FEE_40) * w_new,
                "net_ret_60": float(raw_r - FEE_60) * w_new,
            }
            out.append(nt)
        return out

    strat_books = {
        "CS28_C3_Baseline": tr_c3,
        "CS31_Z1_WallOppDamp": _apply_zlema_overlay(tr_c3, "wall_opp_damp", thr=1.0, damp=0.60),
        "CS31_Z2_WallOppVeto": _apply_zlema_overlay(tr_c3, "wall_opp_veto", thr=0.75, damp=0.0),
        "CS31_Z3_StackOppDamp": _apply_zlema_overlay(tr_c3, "stack_opp_damp", thr=0.0, damp=0.60),
        "CS31_Z4_ProjOverextDamp": _apply_zlema_overlay(tr_c3, "proj_overext_damp", thr=1.50, damp=0.65),
        "CS31_Z5_StretchComboDamp": _apply_zlema_overlay(tr_c3, "stretch_combo_damp", thr=1.40, damp=0.65),
        "CS31_Z6_FreshBoostOverext": _apply_zlema_overlay(tr_c3, "fresh_boost_overext_damp", thr=1.50, damp=0.65),
        "CS31_Z7_ProjPlusCliffDamp": _apply_zlema_overlay(tr_c3, "proj_plus_cliff_damp", thr=1.50, damp=0.65),
        "CS28_Pure0_Baseline": tr_p0,
        "CS31_Pure0_ProjOverextDamp": _apply_zlema_overlay(tr_p0, "proj_overext_damp", thr=1.50, damp=0.65),
        "CS31_Pure0_StretchCombo": _apply_zlema_overlay(tr_p0, "stretch_combo_damp", thr=1.40, damp=0.65),
    }
    h3_portfolios = {
        sname: _eval_portfolio_1m(tbook, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
        for sname, tbook in strat_books.items()
    }

    # 4x4 sensitivity plateau for ZLEMA Projected Rail Overextension Dampening (proj_thr x damp) on CS28_C3
    plateau_proj = []
    for thr in (1.20, 1.40, 1.60, 1.80):
        for dm in (0.50, 0.65, 0.75, 0.85):
            tb = _apply_zlema_overlay(tr_c3, "proj_overext_damp", thr=thr, damp=dm)
            mg = exp220._grid_stats(tb, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
            sg = exp171._summarize_subset(tb, use_60bps=False)
            plateau_proj.append({
                "proj_thr": thr, "damp": dm,
                "pf40": round(float(sg["pf"]), 2),
                "tot40": round(float(mg["tot40"]), 2),
                "mdd_1m": round(float(mg["mdd"]), 2),
                "calmar": round(float(mg["calmar"]), 2),
                "b26_calmar": round(float(mg["calmar_b26"]), 2),
            })

    # Residual Missing-Info Audit on CS28_C3 B26 trades (what still separates winners vs remaining losers?)
    c3_b26 = [r for r in ann_c3 if r["blk"] >= 2]
    res_keys = [
        ("rw_opp", "ZLEMA逆傾き壁距離 (σ_k)"),
        ("ix_rm", "ZLEMA交差天井余白 (σ_k)"),
        ("rw_any", "ZLEMA任意壁距離 (σ_k)"),
        ("proj_al", "ZLEMA線形予測軌道 (σ_k)"),
        ("ubrk_ch", "子ペア上向崩壊レベル"),
        ("fast_s3_m", "SitPyr Fast=S3マージン"),
        ("z_lap12", "ピラミッド曲率 z_lap12"),
        ("sq_pct", "スケールk ボラ圧縮 sq_pct"),
        ("afs_slope_al", "スケールk AFS傾き (順方向)"),
        ("afs_curv_al", "スケールk AFS曲率 (順方向)"),
        ("pos_al", "スケールk BB位置 (順方向)"),
        ("box_chop", "スケールk Box-Chop度"),
        ("cliff_mag", "スケールk 窓切れ目崖強度"),
    ]
    res_audit = []
    y_ret = np.array([r["net_ret"] for r in c3_b26], dtype=float)
    y_win = y_ret > 0.0
    b_arr = np.array([r["blk"] for r in c3_b26], dtype=int)
    for fk, flbl in res_keys:
        v = np.array([float(r[fk]) for r in c3_b26], dtype=float)
        ok = np.isfinite(v)
        if int(np.sum(ok)) < 30:
            continue
        ic_all = float(spearmanr(v[ok], y_ret[ok]).statistic)
        md = ok & (b_arr <= 4)
        mc = ok & (b_arr >= 5)
        ic_d = float(spearmanr(v[md], y_ret[md]).statistic) if int(np.sum(md)) >= 15 else None
        ic_c = float(spearmanr(v[mc], y_ret[mc]).statistic) if int(np.sum(mc)) >= 15 else None
        res_audit.append({
            "feature": fk, "ja": flbl, "n": int(np.sum(ok)),
            "ic_b26": round(ic_all, 4),
            "ic_disc": round(ic_d, 4) if ic_d is not None else None,
            "ic_conf": round(ic_c, 4) if ic_c is not None else None,
            "win_mean": round(float(np.mean(v[ok & y_win])), 4),
            "loss_mean": round(float(np.mean(v[ok & (~y_win)])), 4),
            "sign_consistent_dc": bool(ic_d is not None and ic_c is not None and (ic_d * ic_c > 0)),
        })
    res_audit.sort(key=lambda r: abs(r["ic_b26"]), reverse=True)

    # Print crisp audit summary
    print("\n=== H1: RESPIRATION/TIMING -> PURE-ZLEMA 6-STATE TRANSITIONS (PURGED WF OOS B2..B6) ===")
    print("  Breakdown AUROC:", h1_summary["breakdown_mean_auc"], "| M3>M1:", h1_summary["breakdown_m3_beats_m1_scales"],
          f"| Disc dAUC={h1_summary['breakdown_mean_delta_disc']:+.4f}, Conf dAUC={h1_summary['breakdown_mean_delta_conf']:+.4f}")
    print("  Ignition  AUROC:", h1_summary["ignition_mean_auc"], "| M3>M1:", h1_summary["ignition_m3_beats_m1_scales"],
          f"| Disc dAUC={h1_summary['ignition_mean_delta_disc']:+.4f}, Conf dAUC={h1_summary['ignition_mean_delta_conf']:+.4f}")
    print("  Top Resp/Timing ICs (Breakdown):", [(r["feature"], r["mean_ic"], r["sign_agree"]) for r in h1_top_brk[:5]])
    print("  Top Resp/Timing ICs (Ignition) :", [(r["feature"], r["mean_ic"], r["sign_agree"]) for r in h1_top_ign[:5]])

    print("\n=== H2: ZLEMA WALL/PROJ -> REACH_k PHYSICS (OOS B2..B6) ===")
    for r in h2_wall_summary:
        print(f"  {r['bin']:16s}: n={r['n']:5d} MFE={r['mfe_b26']:.3f}σ (D={r['mfe_disc']:.3f} C={r['mfe_conf']:.3f}) | Net={r['net_b26']:+.3f}σ | Ratio={r['ratio_b26']:.3f} (D={r['ratio_disc']:.3f} C={r['ratio_conf']:.3f}) | Big>=1.2σ={r['big_runner_pct']:.1f}%")
    print("  Purged WF IC (Reach MFE)  :", h2_out["mean_ic_reach_mfe"])
    print("  Purged WF IC (Reach Ratio):", h2_out["mean_ic_reach_ratio"])

    print("\n=== H3: CS-28 ORTHOGONAL PURE-ZLEMA FUSION (1m MTM, 40bps) ===")
    for sname, mp in h3_portfolios.items():
        print(f"  {sname:26s}: n={mp['n']:3d} PF={mp['pf40']:.2f} Tot40={mp['tot40']:+6.2f}% 1mDD={mp['mdd_1m']:6.2f}% Cal={mp['calmar']:.2f} | B26Cal={mp['b26_calmar']:.2f} B26PF={mp['b26_pf40']:.2f} Blk={mp['pos_blocks_of_6']}/6 p={mp['p_value']:.4f}")
    print("  Top Residual Missing-Info ICs on CS28_C3 B26:")
    for r in res_audit[:6]:
        print(f"    {r['feature']:14s}: IC={r['ic_b26']:+.4f} (Disc={r['ic_disc']}, Conf={r['ic_conf']}, DC_same={r['sign_consistent_dc']}) | Win={r['win_mean']} vs Loss={r['loss_mean']}")

    # ==========================================================================
    # [6/6] GENERATE 4 PUBLICATION-GRADE CS-31 PLOTS
    # ==========================================================================
    print("\n[6/6] Generating 4 CS-31 plots...")

    # --- PLOT 1: H1 Respiration & Timing Predicting Pure-ZLEMA 6-State Transitions ---
    fig1, axes1 = plt.subplots(2, 2, figsize=(16.6, 9.4))
    xk1 = np.arange(len(h1_ks))
    xl1 = [f"k={k}\n({ZLEMA_ULTRA_LADDER[k]}h)" for k in h1_ks]

    for ax, rows_h1, ttl in [
        (axes1[0, 0], h1_brk_rows, "A. 上向崩壊遷移 (TREND→BREAKDOWN) Purged OOS AUROC"),
        (axes1[0, 1], h1_ign_rows, "B. 上向点火遷移 (STALL→IGNITION) Purged OOS AUROC"),
    ]:
        ax.plot(xk1, [r["M0_ZLEMA_Self"]["auc"] for r in rows_h1], "o--", color="#6b7280", lw=1.6, label="M0: ZLEMA単体")
        ax.plot(xk1, [r["M1_ZLEMA_Cascade"]["auc"] for r in rows_h1], "s-", color="#2563eb", lw=2.0, label="M1: ZLEMAカスケード+予測壁")
        ax.plot(xk1, [r["M2_Resp_Timing"]["auc"] for r in rows_h1], "^:", color="#f59e0b", lw=1.7, label="M2: 呼吸+タイミング単体")
        ax.plot(xk1, [r["M3_Combined"]["auc"] for r in rows_h1], "D-", color="#16a34a", lw=2.2, label="M3: 異種統合 (M1+M2)")
        ax.set_xticks(xk1); ax.set_xticklabels(xl1, fontsize=7.6)
        ax.set_ylabel("Purged WF OOS AUROC (B2..B6)")
        ax.set_title(ttl, fontweight="bold")
        ax.legend(loc="best", fontsize=7.2); ax.grid(alpha=0.22)

    for ax, top_l, col_p, col_n, ttl in [
        (axes1[1, 0], h1_top_brk[:8], "#dc2626", "#2563eb", "C. ZLEMA崩壊遷移に先行する呼吸・タイミング特徴 Top-8 (平均IC)"),
        (axes1[1, 1], h1_top_ign[:8], "#16a34a", "#7c3aed", "D. ZLEMA点火遷移に先行する呼吸・タイミング特徴 Top-8 (平均IC)"),
    ]:
        yt = np.arange(len(top_l))
        vals = [r["mean_ic"] for r in top_l][::-1]
        lbls = [f"{r['feature']} ({r['sign_agree']})" for r in top_l][::-1]
        cols = [col_p if v >= 0 else col_n for v in vals]
        ax.barh(yt, vals, color=cols, alpha=0.88)
        ax.axvline(0.0, color="black", lw=0.8)
        for i, v in enumerate(vals):
            ax.text(v + (0.004 if v >= 0 else -0.004), i, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=6.9, fontweight="bold")
        ax.set_yticks(yt); ax.set_yticklabels(lbls, fontsize=7.4)
        lim = max(abs(min(vals)), abs(max(vals)), 0.05) * 1.28
        ax.set_xlim(-lim, lim); ax.set_xlabel("Mean Spearman IC across 7 scales (OOS B2..B6)")
        ax.set_title(ttl, fontweight="bold"); ax.grid(axis="x", alpha=0.22)

    fig1.tight_layout()
    p1 = PLOTS_DIR / "obs_cs31_h1_respiration_timing_predict_zlema_transitions.png"
    fig1.savefig(p1, bbox_inches="tight")
    plt.close(fig1)

    # --- PLOT 2: H2 ZLEMA Projected Rail & Wall -> Reach_k Physics ---
    fig2, axes2 = plt.subplots(2, 2, figsize=(16.4, 9.2))
    xw = np.arange(len(h2_wall_summary))
    wl = [r["bin"] for r in h2_wall_summary]

    ax = axes2[0, 0]
    ax.bar(xw - 0.18, [r["mfe_disc"] for r in h2_wall_summary], width=0.35, color="#2563eb", label="Disc (B2..B4)")
    ax.bar(xw + 0.18, [r["mfe_conf"] for r in h2_wall_summary], width=0.35, color="#dc2626", label="Conf (B5..B6)")
    for i, r in enumerate(h2_wall_summary):
        ax.text(i, max(r["mfe_disc"], r["mfe_conf"]) + 0.02, f"{r['mfe_b26']:.3f}σ\n(Big {r['big_runner_pct']:.0f}%)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xw); ax.set_xticklabels(wl, fontsize=8.0)
    ax.set_ylim(0, max(r["mfe_b26"] for r in h2_wall_summary) * 1.32)
    ax.set_ylabel("Forward Max Favorable Reach (σ_k)")
    ax.set_title("A. 前方逆傾きZLEMA壁距離別: 実測最大到達距離 Reach_k (σ_k)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.4); ax.grid(axis="y", alpha=0.22)

    ax = axes2[0, 1]
    ax.bar(xw - 0.18, [r["ratio_disc"] for r in h2_wall_summary], width=0.35, color="#16a34a", label="Disc (B2..B4)")
    ax.bar(xw + 0.18, [r["ratio_conf"] for r in h2_wall_summary], width=0.35, color="#0d9488", label="Conf (B5..B6)")
    ax.axhline(0.50, color="black", ls="--", lw=0.8)
    for i, r in enumerate(h2_wall_summary):
        ax.text(i, max(r["ratio_disc"], r["ratio_conf"]) + 0.008, f"{r['ratio_b26']:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xw); ax.set_xticklabels(wl, fontsize=8.0)
    ax.set_ylim(0.40, max(r["ratio_b26"] for r in h2_wall_summary) + 0.07)
    ax.set_ylabel("Reach Asymmetry MFE / (MFE + MAE)")
    ax.set_title("B. 前方逆傾きZLEMA壁距離別: 到達非対称比 MFE/(MFE+MAE)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.4); ax.grid(axis="y", alpha=0.22)

    xk2 = np.arange(len(h2_ks))
    xl2 = [f"k={k}\n({ZLEMA_ULTRA_LADDER[k]}h)" for k in h2_ks]
    for ax, rows_h2, ttl in [
        (axes2[1, 0], h2_reg_mfe_rows, "C. 到達距離 Reach_k (MFE) Purged OOS Spearman IC"),
        (axes2[1, 1], h2_reg_rat_rows, "D. 到達非対称比 MFE/(MFE+MAE) Purged OOS Spearman IC"),
    ]:
        ax.plot(xk2, [r["R0_ZLEMA_Proj_Wall"]["ic"] for r in rows_h2], "o--", color="#6b7280", lw=1.6, label="R0: ZLEMA予測線+壁のみ")
        ax.plot(xk2, [r["R1_ZLEMA_Full"]["ic"] for r in rows_h2], "s-", color="#2563eb", lw=1.9, label="R1: ZLEMA全情報")
        ax.plot(xk2, [r["R2_Resp_Timing"]["ic"] for r in rows_h2], "^:", color="#f59e0b", lw=1.7, label="R2: 呼吸+タイミングのみ")
        ax.plot(xk2, [r["R3_Unified"]["ic"] for r in rows_h2], "D-", color="#16a34a", lw=2.2, label="R3: 異種統合 (R1+R2)")
        ax.axhline(0.0, color="black", lw=0.7)
        ax.set_xticks(xk2); ax.set_xticklabels(xl2, fontsize=7.6)
        ax.set_ylabel("Purged WF OOS Spearman IC (B2..B6)")
        ax.set_title(ttl, fontweight="bold")
        ax.legend(loc="best", fontsize=7.2); ax.grid(alpha=0.22)

    fig2.tight_layout()
    p2 = PLOTS_DIR / "obs_cs31_h2_zlema_wall_and_reach_physics.png"
    fig2.savefig(p2, bbox_inches="tight")
    plt.close(fig2)

    # --- PLOT 3: H3 CS-28 Orthogonal Fusion & 4x4 Plateau ---
    fig3, axes3 = plt.subplots(1, 3, figsize=(17.6, 5.4))

    # A. Sensor PF dissection on CS28_C3 B26
    ax = axes3[0]
    ds_c3 = h3_dissect["CS28_C3"]
    xs3 = np.arange(len(ds_c3))
    pf_h = [min(r["B26"]["hit"]["pf"], 6.0) for r in ds_c3]
    pf_c = [min(r["B26"]["clear"]["pf"], 6.0) for r in ds_c3]
    ax.barh(xs3 + 0.18, pf_h, height=0.35, color="#dc2626", label="センサー発火 (Hit)")
    ax.barh(xs3 - 0.18, pf_c, height=0.35, color="#2563eb", label="クリア (Clear)")
    ax.axvline(1.0, color="black", ls="--", lw=0.8)
    for i, r in enumerate(ds_c3):
        ax.text(pf_h[i] + 0.08, i + 0.18, f"{r['B26']['hit']['pf']:.2f} (n={r['B26']['hit']['n']})", va="center", fontsize=6.2, color="#991b1b")
        ax.text(pf_c[i] + 0.08, i - 0.18, f"{r['B26']['clear']['pf']:.2f} (n={r['B26']['clear']['n']})", va="center", fontsize=6.2, color="#1e3a8a")
    ax.set_yticks(xs3); ax.set_yticklabels([r["sensor"] for r in ds_c3], fontsize=6.9)
    ax.set_xlim(0, 7.8); ax.set_xlabel("OOS B2..B6 PF (cap=6.0)")
    ax.set_title("A. CS28_C3 B26上のPure-ZLEMAセンサー別 PF分離", fontweight="bold")
    ax.legend(loc="lower right", fontsize=6.8); ax.grid(axis="x", alpha=0.22)

    # B. Portfolio Full Calmar vs B26 Calmar
    ax = axes3[1]
    p_show = ["CS28_C3_Baseline", "CS31_Z1_WallOppDamp", "CS31_Z3_StackOppDamp", "CS31_Z4_ProjOverextDamp", "CS31_Z5_StretchComboDamp", "CS31_Z6_FreshBoostOverext", "CS31_Z7_ProjPlusCliffDamp"]
    xp3 = np.arange(len(p_show))
    cal_f = [h3_portfolios[k]["calmar"] for k in p_show]
    cal_b = [h3_portfolios[k]["b26_calmar"] for k in p_show]
    ax.bar(xp3 - 0.18, cal_f, width=0.35, color="#2563eb", label="Full Calmar (B1..B6)")
    ax.bar(xp3 + 0.18, cal_b, width=0.35, color="#16a34a", label="OOS B26 Calmar")
    ax.axhline(h3_portfolios["CS28_C3_Baseline"]["b26_calmar"], color="#16a34a", ls=":", lw=1.0)
    for i, (cf, cb) in enumerate(zip(cal_f, cal_b)):
        ax.text(i - 0.18, cf + 0.10, f"{cf:.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
        ax.text(i + 0.18, cb + 0.10, f"{cb:.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax.set_xticks(xp3); ax.set_xticklabels([s.replace("CS31_", "").replace("CS28_", "") for s in p_show], fontsize=6.1, rotation=24)
    ax.set_ylim(0, max(max(cal_f), max(cal_b)) * 1.24); ax.set_ylabel("Calmar Ratio (1m MTM)")
    ax.set_title("B. CS28_C3 × Pure-ZLEMA オーバーレイ Calmar 比較", fontweight="bold")
    ax.legend(loc="lower right", fontsize=6.8); ax.grid(axis="y", alpha=0.22)

    # C. 4x4 Plateau (ProjOverext thr x damp) B26 Calmar
    ax = axes3[2]
    thrs = [1.20, 1.40, 1.60, 1.80]
    dms = [0.50, 0.65, 0.75, 0.85]
    mat_pl = np.zeros((4, 4))
    for r in plateau_proj:
        mat_pl[thrs.index(r["proj_thr"]), dms.index(r["damp"])] = r["b26_calmar"]
    base_b26c = h3_portfolios["CS28_C3_Baseline"]["b26_calmar"]
    im = ax.imshow(mat_pl, cmap="RdYlGn", vmin=base_b26c - 0.45, vmax=base_b26c + 0.45, aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"damp={d}" for d in dms], fontsize=7.2)
    ax.set_yticks(range(4)); ax.set_yticklabels([f"proj>{t}σ" for t in thrs], fontsize=7.2)
    for i in range(4):
        for j in range(4):
            v = mat_pl[i, j]
            ax.text(j, i, f"{v:.2f}\n({v - base_b26c:+.2f})", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#111111")
    ax.set_title(f"C. 4×4 感度プラトー (ZLEMA過伸長減量 B26Cal, 基準={base_b26c:.2f})", fontweight="bold")
    fig3.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fig3.tight_layout()
    p3 = PLOTS_DIR / "obs_cs31_h3_cs28_orthogonal_fusion_and_plateau.png"
    fig3.savefig(p3, bbox_inches="tight")
    plt.close(fig3)

    # --- PLOT 4: Residual Missing-Info Audit on CS28_C3 B26 ---
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(16.2, 5.6))
    xr = np.arange(len(res_audit))
    ic_d = [r["ic_disc"] or 0.0 for r in res_audit][::-1]
    ic_c = [r["ic_conf"] or 0.0 for r in res_audit][::-1]
    lbl_r = [f"{r['ja']} ({r['feature']})" for r in res_audit][::-1]
    ax4a.barh(xr + 0.18, ic_d, height=0.35, color="#2563eb", label="Disc (B2..B4) IC")
    ax4a.barh(xr - 0.18, ic_c, height=0.35, color="#dc2626", label="Conf (B5..B6) IC")
    ax4a.axvline(0.0, color="black", lw=0.8)
    ax4a.set_yticks(xr); ax4a.set_yticklabels(lbl_r, fontsize=7.0)
    ax4a.set_xlabel("Spearman IC with CS28_C3 Trade Net Return")
    ax4a.set_title("A. CS28_C3 残存勝敗を分離する全領域特徴 (Disc vs Conf IC)", fontweight="bold")
    ax4a.legend(loc="best", fontsize=7.3); ax4a.grid(axis="x", alpha=0.22)

    # B. Pure0 transfer comparison
    p0_names = ["CS28_Pure0_Baseline", "CS31_Pure0_ProjOverextDamp", "CS31_Pure0_StretchCombo"]
    xp0 = np.arange(len(p0_names))
    ax4b.bar(xp0 - 0.18, [h3_portfolios[k]["calmar"] for k in p0_names], width=0.34, color="#2563eb", label="Full Calmar")
    ax4b.bar(xp0 + 0.18, [h3_portfolios[k]["b26_calmar"] for k in p0_names], width=0.34, color="#16a34a", label="OOS B26 Calmar")
    for i, k in enumerate(p0_names):
        mp = h3_portfolios[k]
        ax4b.text(i - 0.18, mp["calmar"] + 0.08, f"{mp['calmar']:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax4b.text(i + 0.18, mp["b26_calmar"] + 0.08, f"{mp['b26_calmar']:.2f}\n(PF {mp['b26_pf40']:.2f})", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax4b.set_xticks(xp0); ax4b.set_xticklabels(["Pure0 基準", "Pure0 + ZLEMA過伸長減量", "Pure0 + 異種過伸長コンボ"], fontsize=7.8)
    ax4b.set_ylim(0, max(h3_portfolios[k]["calmar"] for k in p0_names) * 1.28)
    ax4b.set_ylabel("Calmar Ratio (1m MTM)")
    ax4b.set_title("B. Zero-32f (Pure0) への Pure-ZLEMA 転移検証", fontweight="bold")
    ax4b.legend(loc="upper right", fontsize=7.4); ax4b.grid(axis="y", alpha=0.22)

    fig4.tight_layout()
    p4 = PLOTS_DIR / "obs_cs31_h3_residual_failure_and_pure0_transfer.png"
    fig4.savefig(p4, bbox_inches="tight")
    plt.close(fig4)

    payload = _clean_json({
        "experiment_id": "242-cs31-cross-domain-respiration-zlema-cascade-and-reach",
        "issue": 242,
        "holdout_sealed_after": str(HOLDOUT_START),
        "invariants_real_1h": inv_out,
        "h1_respiration_timing_to_zlema_transitions": h1_summary,
        "h2_zlema_wall_and_reach_physics": h2_out,
        "h3_cs28_orthogonal_fusion": {
            "sensor_dissection": h3_dissect,
            "portfolios_1m_mtm": h3_portfolios,
            "plateau_4x4_proj_overext_c3": plateau_proj,
            "residual_missing_info_audit_c3_b26": res_audit,
        },
        "plots": [p.name for p in (p1, p2, p3, p4)],
        "elapsed_sec": round(time.time() - t0, 1),
    })
    out_json = EXP_DIR / "metrics.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\n[DONE] CS-31 completed in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
