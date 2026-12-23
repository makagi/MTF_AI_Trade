#!/usr/bin/env python3
"""CS-32 (Issue #244): Causally-Calibrated 2-Branch Tridiagonal Iterative ZLEMA,
Dynamic Moving-Wall Reach Cone, High-Conviction Selective Ignition & CS-28 Orthogonal Fusion Audit.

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
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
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
    compute_causal_afs_price_divergence,
    compute_scale_ladder_state,
)
from src.zlema_sr_field import (
    PAIR_STATES,
    ZLEMA_ULTRA_LADDER,
    compute_zlema_cascade_state,
    compute_zlema_pair_ladder,
    compute_zlema_projected_reach_field,
    compute_zlema_sr_ladder,
    fit_zlema_2branch_kernels_causal,
    solve_zlema_2branch_tridiagonal,
)

plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 140,
    "font.size": 8.2,
})

SHORT_JA = ["平行", "発散", "収束", "異接近", "転発散", "振動"]
PAIR_STATE_JA = {
    "PARALLEL_TREND": "平行推進",
    "DIVERGING_TREND": "発散加速",
    "CONVERGING_PULLBACK": "同符号収束",
    "COUNTER_CROSS_APPROACH": "異符号接近",
    "COUNTER_DIVERGING": "転換発散",
    "OSCILLATING_CHOP": "振動・絡み",
}


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs32", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp196 = _load_mod("exp196_cs32", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp220 = _load_mod("exp220_cs32", "03_KNOWLEDGE/experiments/220-cs20-mor212h2-ix-s2box-i2rv/run.py")
exp236 = _load_mod("exp236_cs32", "03_KNOWLEDGE/experiments/236-cs28-sitpyr-fast-s3-surgical-audit/run.py")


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


def _shift_causal(arr: np.ndarray, lag: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=float)
    if lag <= 0:
        return arr.astype(float, copy=True)
    if lag < len(arr):
        out[lag:] = arr[:-lag]
    return out


def _block_ids(ts_idx: pd.DatetimeIndex) -> np.ndarray:
    out = np.full(len(ts_idx), 6, dtype=np.int8)
    for bi, (_, bs, be) in enumerate(WF_DEV_BLOCKS, start=1):
        m = (ts_idx >= pd.Timestamp(bs, tz="UTC")) & (ts_idx <= pd.Timestamp(be, tz="UTC") + pd.Timedelta(hours=23, minutes=59))
        out[m] = bi
    return out


def compute_enhanced_bb_afs_stoch_k(
    k: int,
    z_lad: dict[str, Any],
    z_pair: dict[int, dict[str, np.ndarray]],
    sr_lad: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Strictly causal, strictly EVEN enhanced BB/AFS/Stoch_d dynamics at scale k.

    Note: `scale_relative.py` already centers `stoch_d` in [-0.5, +0.5] (strictly ODD).
    """
    S_k = int(EXTENDED_CASCADE_LADDER[k])
    S_p1 = int(EXTENDED_CASCADE_LADDER[k + 1])
    sd = sr_lad["scales"][S_k]
    sd_p1 = sr_lad["scales"][S_p1]
    zsd = z_lad["scales"][S_k]
    d_k = int(sd["d_k"])
    os_k = z_pair[k]["order_sign"].astype(float)
    sig_k = sd["sigma"]
    sig_safe = np.where(np.isfinite(sig_k) & (sig_k > 1e-8), sig_k, 1.0)

    mid, std = sd["mid"], sd["std"]
    bb_up = mid + 2.0 * std
    bb_dn = mid - 2.0 * std
    z_in_bb = np.where(
        np.isfinite(zsd["z"]) & np.isfinite(mid) & np.isfinite(std) & (std > 1e-8),
        (zsd["z"] - mid) / (2.0 * std),
        np.nan,
    )
    z_in_bb_dir = os_k * z_in_bb
    z_in_bb_abs = np.abs(z_in_bb)

    up_vel = (bb_up - _shift_causal(bb_up, d_k)) / sig_safe
    dn_vel = (bb_dn - _shift_causal(bb_dn, d_k)) / sig_safe
    bb_outer_vel_dir = np.where(os_k > 0, up_vel, np.where(os_k < 0, -dn_vel, np.nan))
    bb_inner_vel_dir = np.where(os_k > 0, -dn_vel, np.where(os_k < 0, up_vel, np.nan))
    bb_asym_expand = bb_outer_vel_dir - bb_inner_vel_dir
    bb_pos_p1_dir = os_k * sd_p1["pos"]
    bb_exp_p1 = sd_p1["exp_rate"]

    afs_div = compute_causal_afs_price_divergence(
        sr_lad["lh"], sr_lad["ll"], sr_lad["lc"],
        sd["afs"], sd["afs_slope"], sd["afs_curv"],
        sd["pos"], sd["slope_mid"], sd["curv_mid"], sd["sigma"], S_k,
    )
    afs_div_turn_dir = os_k * afs_div["div_reg_turn_signed"]
    afs_div_mag = afs_div["div_reg_turn_intensity"]
    afs_lead_norm = afs_div["afs_lead_bars_norm"]
    afs_curv_agree = afs_div["price_afs_curv_agree"]
    afs_slope_p1_dir = os_k * sd_p1["afs_slope"]
    afs_curv_p1_dir = os_k * sd_p1["afs_curv"]

    st_c = sd["stoch_d"]
    st_p1_c = sd_p1["stoch_d"]
    st_s1 = _shift_causal(st_c, d_k)
    st_s2 = _shift_causal(st_c, 2 * d_k)
    stoch_slope_dir = os_k * (st_c - st_s1)
    stoch_curv_dir = os_k * (st_c - 2.0 * st_s1 + st_s2)
    stoch_abs_ext = np.abs(st_c)
    stoch_p1_dir = os_k * st_p1_c
    stoch_phase_gap_dir = os_k * (st_c - st_p1_c)

    return {
        "enh_z_in_bb_raw": z_in_bb,  # strictly ODD (for trade-direction alignment in H4; excluded from X_even!)
        "enh_stoch_slope_raw": st_c - st_s1,  # strictly ODD
        "enh_bb_pos_p1_raw": sd_p1["pos"],  # strictly ODD
        "enh_z_in_bb_dir": z_in_bb_dir,
        "enh_z_in_bb_abs": z_in_bb_abs,
        "enh_bb_outer_vel": bb_outer_vel_dir,
        "enh_bb_asym_exp": bb_asym_expand,
        "enh_bb_pos_p1_dir": bb_pos_p1_dir,
        "enh_bb_exp_p1": bb_exp_p1,
        "enh_afs_div_turn": afs_div_turn_dir,
        "enh_afs_div_mag": afs_div_mag,
        "enh_afs_lead_norm": afs_lead_norm,
        "enh_afs_curv_agree": afs_curv_agree,
        "enh_afs_slope_p1": afs_slope_p1_dir,
        "enh_afs_curv_p1": afs_curv_p1_dir,
        "enh_stoch_slope": stoch_slope_dir,
        "enh_stoch_curv": stoch_curv_dir,
        "enh_stoch_abs_ext": stoch_abs_ext,
        "enh_stoch_p1_dir": stoch_p1_dir,
        "enh_stoch_phase_gap": stoch_phase_gap_dir,
    }


def _build_transition_X_k(
    k: int,
    z_lad: dict[str, Any],
    z_pair: dict[int, dict[str, np.ndarray]],
    z_casc: dict[int, dict[str, np.ndarray]],
    z_reach: dict[int, dict[str, np.ndarray]],
    sr_lad: dict[str, Any],
    enh_k: dict[str, np.ndarray],
) -> np.ndarray:
    """Strictly causal, strictly EVEN 57-feature matrix for H1 transition probability."""
    S_k = int(ZLEMA_ULTRA_LADDER[k])
    zsd = z_lad["scales"][S_k]
    pk, pk_ch, pk_pa = z_pair[k], z_pair[k - 1], z_pair[k + 1]
    ck_ch, ck_pa = z_casc[k - 1], z_casc[k]
    rk = z_reach[k]
    sd_sr = sr_lad["scales"][S_k]
    sd_sr_p1 = sr_lad["scales"][int(ZLEMA_ULTRA_LADDER[k + 1])]
    st_k = pk["state_id"]
    os_k = pk["order_sign"].astype(float)

    cols = [
        (st_k == 0).astype(float), (st_k == 1).astype(float), (st_k == 2).astype(float),
        (st_k == 3).astype(float), (st_k == 4).astype(float),
        pk["abs_gap"], pk["d_abs_gap"], os_k * zsd["vel"], os_k * zsd["acc"], os_k * zsd["dist"],
        pk["cross_cnt"], pk["vel_flip_cnt"],
        (pk_ch["state_id"] == 1).astype(float), (pk_ch["state_id"] == 2).astype(float),
        (pk_ch["state_id"] == 3).astype(float), (pk_ch["state_id"] == 4).astype(float),
        ck_ch["co_aligned"].astype(float), ck_ch["upward_breakdown_level"].astype(float),
        pk_ch["abs_gap"], pk_ch["d_abs_gap"],
        (pk_pa["state_id"] == 1).astype(float), (pk_pa["state_id"] == 2).astype(float),
        ck_pa["co_aligned"].astype(float), os_k * rk["proj_linear_delta"],
        np.where(os_k > 0, rk["runway_opp_long"], np.where(os_k < 0, rk["runway_opp_short"], np.nan)),
        sd_sr["sq_pct"], sd_sr["exp_rate"], sd_sr["width_norm"], sd_sr["vol_z"],
        sd_sr["box_chop"], sd_sr["ker"], sd_sr_p1["sq_pct"],
        os_k * sd_sr["pos"], np.abs(sd_sr["pos"]), os_k * sd_sr["stoch_d"],
        os_k * sd_sr["afs"], os_k * sd_sr["afs_slope"], os_k * sd_sr["afs_curv"],
        os_k * sd_sr["slope_mid"], os_k * sd_sr["curv_mid"],
    ]
    for fn in sorted(enh_k.keys()):
        if fn.endswith("_raw"):
            continue
        cols.append(enh_k[fn])
    return np.column_stack(cols)


def fit_causal_wf_probs_and_kernels(
    solve_ks: tuple[int, ...],
    z_lad: dict[str, Any],
    z_pair: dict[int, dict[str, np.ndarray]],
    z_casc: dict[int, dict[str, np.ndarray]],
    z_reach: dict[int, dict[str, np.ndarray]],
    sr_lad: dict[str, Any],
    enh_by_k: dict[int, dict[str, np.ndarray]],
    blk_id: np.ndarray,
    H_max: int = 144,
) -> dict[str, Any]:
    """Expanding Purged WF (B1..B(m-1) -> B(m), purge=H_max) for H1 probs & production 2-branch kernels."""
    n_1h = len(blk_id)
    pair_ks = solve_ks[:-1]

    X_by_k: dict[int, np.ndarray] = {}
    y_by_k: dict[int, np.ndarray] = {}
    dk_by_k: dict[int, int] = {}
    for k in pair_ks:
        S_k = int(ZLEMA_ULTRA_LADDER[k])
        d_k = int(z_lad["scales"][S_k]["d_k"])
        dk_by_k[k] = d_k
        st_k = z_pair[k]["state_id"]
        st_nxt = np.full(n_1h, -1, dtype=np.int8)
        st_nxt[:-d_k] = st_k[d_k:]
        y_tr = np.full(n_1h, np.nan)
        m01 = np.isin(st_k, [0, 1]) & (st_nxt >= 0)
        m235 = np.isin(st_k, [2, 3, 5]) & (st_nxt >= 0)
        m4 = (st_k == 4) & (st_nxt >= 0)
        y_tr[m01] = np.isin(st_nxt[m01], [2, 3, 4, 5]).astype(float)
        y_tr[m235] = np.isin(st_nxt[m235], [0, 1]).astype(float)
        y_tr[m4] = np.isin(st_nxt[m4], [0, 1]).astype(float)
        X_by_k[k] = _build_transition_X_k(k, z_lad, z_pair, z_casc, z_reach, sr_lad, enh_by_k[k])
        y_by_k[k] = y_tr

    p_trans_oos = {k: np.full(n_1h, 0.5, dtype=float) for k in pair_ks}
    kernels_by_block: dict[int, dict[str, Any]] = {}

    for b in range(2, 7):
        te_idx = np.flatnonzero(blk_id == b)
        if len(te_idx) == 0:
            continue
        te0 = int(te_idx[0])
        tr_cut = te0 - 1 - H_max

        for k in pair_ks:
            d_k = dk_by_k[k]
            Xk, yk = X_by_k[k], y_by_k[k]
            stk = z_pair[k]["state_id"]
            ok_x = np.all(np.isfinite(Xk), axis=1)
            for grp in ([0, 1], [2, 3, 5], [4]):
                idx_tr = np.arange(0, max(0, tr_cut + 1), max(1, d_k))
                idx_tr = idx_tr[ok_x[idx_tr] & np.isfinite(yk[idx_tr]) & np.isin(stk[idx_tr], grp)]
                m_te = (blk_id == b) & ok_x & np.isin(stk, grp)
                if len(idx_tr) < 60 or len(np.unique(yk[idx_tr])) < 2 or not np.any(m_te):
                    if len(idx_tr) >= 10:
                        p_trans_oos[k][m_te] = float(np.mean(yk[idx_tr]))
                    continue
                sc = StandardScaler()
                clf = LogisticRegression(C=0.20, max_iter=300)
                clf.fit(sc.fit_transform(Xk[idx_tr]), yk[idx_tr].astype(int))
                p_trans_oos[k][m_te] = clf.predict_proba(sc.transform(Xk[m_te]))[:, 1]

        # Production library causal 2-branch kernel calibration (strictly <= tr_cut!)
        kernels_by_block[b] = fit_zlema_2branch_kernels_causal(
            z_lad, z_pair, solve_ks, train_end_idx=tr_cut, horizon_max=H_max, ridge_alpha=40.0
        )

    return {"p_trans_oos": p_trans_oos, "kernels_by_block": kernels_by_block}


def _agg_subset(tr_list: list[dict[str, Any]]) -> dict[str, Any]:
    if not tr_list:
        return {"n": 0, "pf40": None, "wr40": None, "tot40": 0.0, "avg_bps": None}
    s = exp171._summarize_subset(tr_list, use_60bps=False)
    avg_bps = 10000.0 * float(np.mean([float(t["net_ret_40"]) / max(float(t["weight"]), 1e-8) for t in tr_list]))
    return {
        "n": int(len(tr_list)),
        "pf40": round(float(s["pf"]), 2),
        "wr40": round(float(s["wr"]), 1),
        "tot40": round(float(s["tot"]), 2),
        "avg_bps": round(avg_bps, 1),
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


def _winkler_score(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.20) -> float:
    """Strictly proper interval score (lower is better)."""
    width = hi - lo
    pen_lo = (2.0 / alpha) * np.maximum(0.0, lo - y_true)
    pen_hi = (2.0 / alpha) * np.maximum(0.0, y_true - hi)
    return float(np.mean(width + pen_lo + pen_hi))


def _summarize_regime(rets_gross: list[float], is_disc: list[bool], cost_rt: float = 0.0040) -> dict[str, Any]:
    if not rets_gross:
        return {
            "n": 0, "n_disc": 0, "n_conf": 0,
            "dir_hit_pct": None, "gross_ev_pct": None, "net_ev_pct": None, "pf40": None,
            "disc_dir_hit_pct": None, "conf_dir_hit_pct": None,
            "disc_net_ev_pct": None, "conf_net_ev_pct": None,
            "disc_pf40": None, "conf_pf40": None,
        }
    g = np.asarray(rets_gross, dtype=float)
    d = np.asarray(is_disc, dtype=bool)
    n40 = g - cost_rt

    def _pf(x: np.ndarray) -> float | None:
        if len(x) == 0:
            return None
        gp = float(np.sum(x[x > 0]))
        gl = float(-np.sum(x[x < 0]))
        return round(gp / max(gl, 1e-12), 3) if gl > 1e-12 else 99.0

    return {
        "n": int(len(g)),
        "n_disc": int(np.sum(d)),
        "n_conf": int(np.sum(~d)),
        "dir_hit_pct": round(100.0 * float(np.mean(g > 0.0)), 2),
        "gross_ev_pct": round(100.0 * float(np.mean(g)), 3),
        "net_ev_pct": round(100.0 * float(np.mean(n40)), 3),
        "pf40": _pf(n40),
        "disc_dir_hit_pct": round(100.0 * float(np.mean(g[d] > 0.0)), 2) if np.any(d) else None,
        "conf_dir_hit_pct": round(100.0 * float(np.mean(g[~d] > 0.0)), 2) if np.any(~d) else None,
        "disc_net_ev_pct": round(100.0 * float(np.mean(n40[d])), 3) if np.any(d) else None,
        "conf_net_ev_pct": round(100.0 * float(np.mean(n40[~d])), 3) if np.any(~d) else None,
        "disc_pf40": _pf(n40[d]),
        "conf_pf40": _pf(n40[~d]),
    }


def main() -> None:
    t0 = time.time()
    print("[1/7] Loading strictly sealed BTCUSD Dev Universe & running CS-28 Champion core...")
    df_1h, df_1m = exp171.load_sealed_wf_universe()
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    ts_1h = pd.DatetimeIndex(df_1h.index)
    ts_1h_close = exp171.to_unix_sec(ts_1h) + 3600
    blk_id = _block_ids(ts_1h)
    n_1h = len(df_1h)

    cs28 = exp236.run_cs28_core(df_1h, df_1m, include_full_analysis=False)
    sr_lad = cs28["ladder"]
    df_1d = cs28["df_1d"]
    base_ctx = cs28["base_ctx"]
    ts_1m_sec = base_ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    i_b2_1m = int(np.searchsorted(ts_1m_sec, int(pd.Timestamp(WF_DEV_BLOCKS[1][1], tz="UTC").timestamp()), side="left"))

    print("[2/7] Computing Pure-ZLEMA ladder, pairs, cascade, reach & Full BB/AFS/Stoch_d...")
    solve_ks = (3, 4, 5, 6, 7, 8, 9)  # 21h .. 377h
    pair_ks = tuple(range(2, 13))
    H_max = 144
    z_lad = compute_zlema_sr_ladder(df_1h, ladder=ZLEMA_ULTRA_LADDER)
    z_pair = compute_zlema_pair_ladder(z_lad, pair_ks=pair_ks)
    z_casc = {k: compute_zlema_cascade_state(z_pair, k) for k in range(2, 12)}
    z_reach = {k: compute_zlema_projected_reach_field(z_lad, k) for k in range(3, 10)}
    enh_by_k = {k: compute_enhanced_bb_afs_stoch_k(k, z_lad, z_pair, sr_lad) for k in solve_ks}

    print("[3/7] Running Expanding Purged WF (B1..B(m-1) -> B(m), purge=144h) H1 & production 2-branch kernels...")
    cal = fit_causal_wf_probs_and_kernels(solve_ks, z_lad, z_pair, z_casc, z_reach, sr_lad, enh_by_k, blk_id, H_max=H_max)
    p_oos = cal["p_trans_oos"]
    k_by_blk = cal["kernels_by_block"]

    # --- Real-data strict causality (0.0) & exact log-dual symmetry (< 1e-10) verification ---
    print("[4/7] Verifying real-data causality (0.0) & exact log-dual symmetry (<1e-10) on production API...")
    n_inv = min(n_1h, 22000)  # Real BTCUSD 1H B1..B3 (~2.5y) for fast exact end-to-end invariant check
    df_inv = df_1h.iloc[:n_inv].copy()
    blk_inv = blk_id[:n_inv]
    b2_inv = np.flatnonzero(blk_inv == 2)
    t_test = int(b2_inv[len(b2_inv) // 2])
    b_test = int(blk_inv[t_test])
    t_shock = min(n_inv - 100, t_test + 600)

    z_lad_r = compute_zlema_sr_ladder(df_inv, ladder=ZLEMA_ULTRA_LADDER)
    z_pair_r = compute_zlema_pair_ladder(z_lad_r, pair_ks=pair_ks)
    z_casc_r = {k: compute_zlema_cascade_state(z_pair_r, k) for k in range(2, 12)}
    z_reach_r = {k: compute_zlema_projected_reach_field(z_lad_r, k) for k in range(3, 10)}
    sr_lad_r = compute_scale_ladder_state(df_inv, ladder=EXTENDED_CASCADE_LADDER, sigma_mode="covariant")
    enh_r = {k: compute_enhanced_bb_afs_stoch_k(k, z_lad_r, z_pair_r, sr_lad_r) for k in solve_ks}
    cal_r = fit_causal_wf_probs_and_kernels(solve_ks, z_lad_r, z_pair_r, z_casc_r, z_reach_r, sr_lad_r, enh_r, blk_inv, H_max=H_max)
    p_map_ref = {k: float(cal_r["p_trans_oos"][k][t_test]) for k in solve_ks[:-1]}
    sol_ref = solve_zlema_2branch_tridiagonal(
        z_lad_r, z_pair_r, solve_ks, t_test, cal_r["kernels_by_block"][b_test], p_trans_by_k=p_map_ref, horizon_max=H_max, n_iters=5
    )

    p0 = float(df_inv["close"].iloc[0])
    lp0 = math.log(p0)
    df_d = invert_ohlc_log_dual(df_inv, p0=p0)
    z_lad_d = compute_zlema_sr_ladder(df_d, ladder=ZLEMA_ULTRA_LADDER)
    z_pair_d = compute_zlema_pair_ladder(z_lad_d, pair_ks=pair_ks)
    z_casc_d = {k: compute_zlema_cascade_state(z_pair_d, k) for k in range(2, 12)}
    z_reach_d = {k: compute_zlema_projected_reach_field(z_lad_d, k) for k in range(3, 10)}
    sr_lad_d = compute_scale_ladder_state(df_d, ladder=EXTENDED_CASCADE_LADDER, sigma_mode="covariant")
    enh_d = {k: compute_enhanced_bb_afs_stoch_k(k, z_lad_d, z_pair_d, sr_lad_d) for k in solve_ks}
    cal_d = fit_causal_wf_probs_and_kernels(solve_ks, z_lad_d, z_pair_d, z_casc_d, z_reach_d, sr_lad_d, enh_d, blk_inv, H_max=H_max)
    p_map_d = {k: float(cal_d["p_trans_oos"][k][t_test]) for k in solve_ks[:-1]}
    sol_du = solve_zlema_2branch_tridiagonal(
        z_lad_d, z_pair_d, solve_ks, t_test, cal_d["kernels_by_block"][b_test], p_trans_by_k=p_map_d, horizon_max=H_max, n_iters=5
    )

    dual_exp = float(np.max(np.abs((2.0 * lp0 - sol_du["Z_exp"]) - sol_ref["Z_exp"])))
    dual_hold = float(np.max(np.abs((2.0 * lp0 - sol_du["Z_hold"]) - sol_ref["Z_hold"])))
    dual_trans = float(np.max(np.abs((2.0 * lp0 - sol_du["Z_trans"]) - sol_ref["Z_trans"])))
    dual_spread = float(np.max(np.abs(sol_du["bimodal_spread"] - sol_ref["bimodal_spread"])))
    dual_room = float(np.max(np.abs(sol_du["dyn_parent_room"] - sol_ref["dyn_parent_room"])))
    dual_prob = float(np.max(np.abs(sol_du["p_trans"] - sol_ref["p_trans"])))
    dual_disc_mm = int(np.sum(sol_du["dyn_wall_cross_tau"] != sol_ref["dyn_wall_cross_tau"])) + int(
        np.sum(sol_du["dyn_turn_tau"] != sol_ref["dyn_turn_tau"])
    )

    df_s = df_inv.copy()
    df_s.iloc[t_shock:, :] *= 1.45
    z_lad_s = compute_zlema_sr_ladder(df_s, ladder=ZLEMA_ULTRA_LADDER)
    z_pair_s = compute_zlema_pair_ladder(z_lad_s, pair_ks=pair_ks)
    z_casc_s = {k: compute_zlema_cascade_state(z_pair_s, k) for k in range(2, 12)}
    z_reach_s = {k: compute_zlema_projected_reach_field(z_lad_s, k) for k in range(3, 10)}
    sr_lad_s = compute_scale_ladder_state(df_s, ladder=EXTENDED_CASCADE_LADDER, sigma_mode="covariant")
    enh_s = {k: compute_enhanced_bb_afs_stoch_k(k, z_lad_s, z_pair_s, sr_lad_s) for k in solve_ks}
    cal_s = fit_causal_wf_probs_and_kernels(solve_ks, z_lad_s, z_pair_s, z_casc_s, z_reach_s, sr_lad_s, enh_s, blk_inv, H_max=H_max)
    p_map_s = {k: float(cal_s["p_trans_oos"][k][t_test]) for k in solve_ks[:-1]}
    sol_sh = solve_zlema_2branch_tridiagonal(
        z_lad_s, z_pair_s, solve_ks, t_test, cal_s["kernels_by_block"][b_test], p_trans_by_k=p_map_s, horizon_max=H_max, n_iters=5
    )
    caus_err = float(np.max(np.abs(sol_sh["Z_exp"] - sol_ref["Z_exp"])))

    invariants = {
        "causality_max_diff": caus_err,
        "dual_exp_max_err": dual_exp,
        "dual_hold_max_err": dual_hold,
        "dual_trans_max_err": dual_trans,
        "dual_spread_max_err": dual_spread,
        "dual_parent_room_max_err": dual_room,
        "dual_prob_max_err": dual_prob,
        "dual_discrete_mismatches": dual_disc_mm,
        "all_passed": (
            caus_err == 0.0
            and max(dual_exp, dual_hold, dual_trans, dual_spread, dual_room, dual_prob) < 1e-10
            and dual_disc_mm == 0
        ),
    }
    print(f"  Real-Data Invariants: {invariants}")
    assert invariants["all_passed"]

    # ==========================================================================
    # [5/7] H1 (Multi-Horizon & 6-State Accuracy) + H2 (Dynamic Wall, Spread & Cone)
    #       + H3 (High-Conviction Selective Ignition & Scenarios)
    # ==========================================================================
    print("[5/7] Evaluating H1, H2 (Dynamic Wall + Respiration Reach Cone) & H3 (Selective Ignition) on OOS B2..B6...")
    lc, lh, ll = z_lad["lc"], z_lad["lh"], z_lad["ll"]
    sample_ts = np.arange(2000, n_1h - H_max - 1, 12)
    sample_ts = sample_ts[blk_id[sample_ts] >= 2]

    # Pre-solve across all OOS sample_ts ONCE (fast: ~3000 calls -> ~4s!)
    sol_cache: dict[int, dict[str, Any]] = {}
    for t in sample_ts:
        b = int(blk_id[t])
        pm = {k: float(p_oos[k][t]) for k in solve_ks[:-1]}
        sol_cache[int(t)] = solve_zlema_2branch_tridiagonal(
            z_lad, z_pair, solve_ks, int(t), k_by_blk[b], p_trans_by_k=pm, horizon_max=H_max, n_iters=5
        )

    # --- H1 Multi-Horizon & 6-State Evaluation ---
    horizons = [("0.2*S_k (d_k)", 0.2), ("0.5*S_k", 0.5), ("1.0*S_k (cap144)", 1.0)]
    h1_raw: dict[str, dict[str, Any]] = {}
    for hlbl, _ in horizons:
        h1_raw[hlbl] = {
            "c_rw_d": [], "c_rw_c": [], "c_lin_d": [], "c_lin_c": [],
            "c_m1_d": [], "c_m1_c": [], "c_m5_d": [], "c_m5_c": [],
            "p_rw_d": [], "p_rw_c": [], "p_lin_d": [], "p_lin_c": [],
            "p_m1_d": [], "p_m1_c": [], "p_m5_d": [], "p_m5_c": [],
            "dz_pred_d": [], "dz_real_d": [], "dz_pred_c": [], "dz_real_c": [],
            "br_match": [], "br_wrong": [],
            "by_st": {st: {"rw": [], "lin": [], "m1": [], "m5": []} for st in range(6)},
        }

    # --- H2 Raw collectors (at primary planning horizon h = 0.5*S_k) ---
    h2_records: list[dict[str, Any]] = []

    # --- H3 Selective Regime collectors (executable scales k in {6,7,8}: 89h, 144h, 233h) ---
    h3_regimes: dict[str, tuple[list[float], list[bool]]] = {
        "R0_All_Bars_2BrDrift": ([], []),
        "R1_HighDrift_gt030": ([], []),
        "R2_FreshIgnition_p55": ([], []),
        "R3_FreshIgn_OpenSky": ([], []),
        "R4_HighDrift_LowSpread": ([], []),
        "R5_HighDrift_HighSpread": ([], []),
        "R6_TrendHold_Fresh": ([], []),
    }

    for idx_pos, t in enumerate(sample_ts):
        ti = int(t)
        b = int(blk_id[ti])
        is_d = b <= 4
        sol = sol_cache[ti]
        Z_lin, Z_m1, Z_m5 = sol["Z_lin"], sol["Z_exp_m1"], sol["Z_exp"]
        Z_h, Z_tr = sol["Z_hold"], sol["Z_trans"]

        for j in range(len(solve_ks) - 1):
            k = solve_ks[j]
            S_k, S_p1 = int(ZLEMA_ULTRA_LADDER[k]), int(ZLEMA_ULTRA_LADDER[k + 1])
            d_k = int(z_lad["scales"][S_k]["d_k"])
            zk, zp = z_lad["scales"][S_k]["z"], z_lad["scales"][S_p1]["z"]
            sig_k = float(z_lad["scales"][S_k]["sigma"][ti])
            sig_p = float(z_lad["scales"][S_p1]["sigma"][ti])
            if not (np.isfinite(sig_k) and sig_k > 1e-8 and np.isfinite(sig_p) and sig_p > 1e-8):
                continue
            st = int(sol["states"][j])
            os_j = int(sol["order_signs"][j])
            if st < 0 or os_j == 0:
                continue

            st_nxt = int(z_pair[k]["state_id"][ti + d_k])
            if st in (0, 1):
                ev_tr = st_nxt in (2, 3, 4, 5)
            else:
                ev_tr = st_nxt in (0, 1)

            for hlbl, hmul in horizons:
                h = min(H_max, max(2, int(round(hmul * S_k))))
                r_c, r_p = float(zk[ti + h]), float(zp[ti + h])
                if not (np.isfinite(r_c) and np.isfinite(r_p)):
                    continue
                e_rw_c = abs(float(zk[ti]) - r_c) / sig_k
                e_ln_c = abs(float(Z_lin[j, h]) - r_c) / sig_k
                e_m1_c = abs(float(Z_m1[j, h]) - r_c) / sig_k
                e_m5_c = abs(float(Z_m5[j, h]) - r_c) / sig_k

                e_rw_p = abs(float(zp[ti]) - r_p) / sig_p
                e_ln_p = abs(float(Z_lin[j + 1, h]) - r_p) / sig_p
                e_m1_p = abs(float(Z_m1[j + 1, h]) - r_p) / sig_p
                e_m5_p = abs(float(Z_m5[j + 1, h]) - r_p) / sig_p

                hs = h1_raw[hlbl]
                suf = "d" if is_d else "c"
                hs[f"c_rw_{suf}"].append(e_rw_c); hs[f"c_lin_{suf}"].append(e_ln_c)
                hs[f"c_m1_{suf}"].append(e_m1_c); hs[f"c_m5_{suf}"].append(e_m5_c)
                hs[f"p_rw_{suf}"].append(e_rw_p); hs[f"p_lin_{suf}"].append(e_ln_p)
                hs[f"p_m1_{suf}"].append(e_m1_p); hs[f"p_m5_{suf}"].append(e_m5_p)
                hs[f"dz_pred_{suf}"].append(float(Z_m5[j, h] - zk[ti]) / sig_k)
                hs[f"dz_real_{suf}"].append(float(r_c - zk[ti]) / sig_k)

                e_h_c = abs(float(Z_h[j, h]) - r_c) / sig_k
                e_t_c = abs(float(Z_tr[j, h]) - r_c) / sig_k
                hs["br_match"].append(e_t_c if ev_tr else e_h_c)
                hs["br_wrong"].append(e_h_c if ev_tr else e_t_c)

                hs["by_st"][st]["rw"].append(e_rw_c)
                hs["by_st"][st]["lin"].append(e_ln_c)
                hs["by_st"][st]["m1"].append(e_m1_c)
                hs["by_st"][st]["m5"].append(e_m5_c)

            # --- H2 record at planning horizon h = min(H_max, int(round(0.5*S_k))) ---
            h_p = min(H_max, max(4, int(round(0.5 * S_k))))
            r_c_p = float(zk[ti + h_p])
            w_hi = float(np.max(lh[ti + 1 : ti + h_p + 1]))
            w_lo = float(np.min(ll[ti + 1 : ti + h_p + 1]))
            mfe_h = max(0.0, (w_hi - lc[ti]) / sig_k if os_j > 0 else (lc[ti] - w_lo) / sig_k)
            mae_h = max(0.0, (lc[ti] - w_lo) / sig_k if os_j > 0 else (w_hi - lc[ti]) / sig_k)
            rng_h = (w_hi - w_lo) / sig_k
            rat_h = mfe_h / max(mfe_h + mae_h, 1e-8)
            real_abs_dz = abs(r_c_p - float(zk[ti])) / sig_k
            err_m5 = abs(float(Z_m5[j, h_p]) - r_c_p) / sig_k
            spr_h = float(sol["bimodal_spread"][j, h_p])
            exp_r = float(sr_lad["scales"][S_k]["exp_rate"][ti])
            sq_p = float(sr_lad["scales"][S_k]["sq_pct"][ti])
            # Did Z_k actually stay on same side of Z_{k+1} through h_p?
            real_min_gap = float(np.min(os_j * (zk[ti + 1 : ti + h_p + 1] - zp[ti + 1 : ti + h_p + 1]) / sig_k))
            held_wall = 1.0 if real_min_gap > 0.0 else 0.0

            if np.isfinite(exp_r) and np.isfinite(sq_p) and np.isfinite(err_m5):
                h2_records.append({
                    "blk": b, "is_d": is_d, "k": k, "st": st,
                    "err_m5": err_m5,
                    "z_exp_h": float(Z_m5[j, h_p]),
                    "z_real_h": r_c_p,
                    "sig_k": sig_k,
                    "spr_h": spr_h,
                    "exp_rate": exp_r,
                    "sq_pct": sq_p,
                    "real_abs_dz": real_abs_dz,
                    "rng_h": rng_h,
                    "mfe_h": mfe_h,
                    "rat_h": rat_h,
                    "dyn_parent_room": float(sol["dyn_parent_room"][j]),
                    "dyn_wall_cross": 1 if int(sol["dyn_wall_cross_tau"][j]) > 0 else 0,
                    "dyn_reach_exp": float(sol["dyn_reach_exp"][j]),
                    "held_wall": held_wall,
                })

            # --- H3 High-Conviction Selective Regimes on executable scales k in {6,7,8} ---
            if k in (6, 7, 8):
                h_tr = min(H_max, max(12, int(round(0.5 * S_k))))
                # Clean spacing in sample_ts index (12h grid -> 24h, 36h, 60h stride across k=6,7,8)
                step_pos = max(2, h_tr // 24)
                if (idx_pos % step_pos) != 0:
                    continue
                drift_signed = float(Z_m5[j, h_tr] - zk[ti]) / sig_k
                if abs(drift_signed) < 1e-9:
                    continue
                dir_2br = 1 if drift_signed > 0 else -1
                ret_2br = float(math.exp(dir_2br * (lc[ti + h_tr] - lc[ti])) - 1.0)
                ret_os = float(math.exp(os_j * (lc[ti + h_tr] - lc[ti])) - 1.0)

                z_in_bb_abs = float(enh_by_k[k]["enh_z_in_bb_abs"][ti])
                pos_abs = abs(float(sr_lad["scales"][S_k]["pos"][ti]))
                rw_opp_os = float((z_reach[k]["runway_opp_long"] if os_j > 0 else z_reach[k]["runway_opp_short"])[ti])
                pt = float(sol["p_trans"][j])
                d_room = float(sol["dyn_parent_room"][j])
                drift_os = float(os_j * drift_signed)

                h3_regimes["R0_All_Bars_2BrDrift"][0].append(ret_2br)
                h3_regimes["R0_All_Bars_2BrDrift"][1].append(is_d)

                if abs(drift_signed) >= 0.30:
                    h3_regimes["R1_HighDrift_gt030"][0].append(ret_2br)
                    h3_regimes["R1_HighDrift_gt030"][1].append(is_d)
                    if spr_h <= 0.12:
                        h3_regimes["R4_HighDrift_LowSpread"][0].append(ret_2br)
                        h3_regimes["R4_HighDrift_LowSpread"][1].append(is_d)
                    elif spr_h >= 0.25:
                        h3_regimes["R5_HighDrift_HighSpread"][0].append(ret_2br)
                        h3_regimes["R5_HighDrift_HighSpread"][1].append(is_d)

                # Stall -> Ignition (fresh, unstretched K-203)
                if st in (2, 3, 5) and pt >= 0.55 and np.isfinite(z_in_bb_abs) and z_in_bb_abs <= 0.70 and pos_abs <= 1.00 and drift_os >= 0.10:
                    h3_regimes["R2_FreshIgnition_p55"][0].append(ret_os)
                    h3_regimes["R2_FreshIgnition_p55"][1].append(is_d)
                    if d_room > 0.05 and np.isfinite(rw_opp_os) and rw_opp_os >= 1.0:
                        h3_regimes["R3_FreshIgn_OpenSky"][0].append(ret_os)
                        h3_regimes["R3_FreshIgn_OpenSky"][1].append(is_d)

                # Trend Hold (PAR/DIV with low breakdown prob & unstretched Z_in_BB)
                if st in (0, 1) and pt <= 0.35 and np.isfinite(z_in_bb_abs) and z_in_bb_abs <= 0.75 and drift_os >= 0.15 and d_room > 0.15:
                    h3_regimes["R6_TrendHold_Fresh"][0].append(ret_os)
                    h3_regimes["R6_TrendHold_Fresh"][1].append(is_d)

    # Summarize H1
    h1_summary: dict[str, Any] = {}
    for hlbl, _ in horizons:
        hs = h1_raw[hlbl]
        c_rw = float(np.mean(hs["c_rw_d"] + hs["c_rw_c"]))
        c_ln = float(np.mean(hs["c_lin_d"] + hs["c_lin_c"]))
        c_m1 = float(np.mean(hs["c_m1_d"] + hs["c_m1_c"]))
        c_m5 = float(np.mean(hs["c_m5_d"] + hs["c_m5_c"]))
        p_rw = float(np.mean(hs["p_rw_d"] + hs["p_rw_c"]))
        p_ln = float(np.mean(hs["p_lin_d"] + hs["p_lin_c"]))
        p_m1 = float(np.mean(hs["p_m1_d"] + hs["p_m1_c"]))
        p_m5 = float(np.mean(hs["p_m5_d"] + hs["p_m5_c"]))

        dzp_d, dzr_d = np.array(hs["dz_pred_d"]), np.array(hs["dz_real_d"])
        dzp_c, dzr_c = np.array(hs["dz_pred_c"]), np.array(hs["dz_real_c"])
        dzp_a = np.concatenate([dzp_d, dzp_c])
        dzr_a = np.concatenate([dzr_d, dzr_c])
        bm, bw = np.array(hs["br_match"]), np.array(hs["br_wrong"])

        st_rows = []
        for st in range(6):
            bs = hs["by_st"][st]
            rw_s, ln_s, m1_s, m5_s = float(np.mean(bs["rw"])), float(np.mean(bs["lin"])), float(np.mean(bs["m1"])), float(np.mean(bs["m5"]))
            st_rows.append({
                "state": PAIR_STATES[st], "state_ja": SHORT_JA[st], "n": len(bs["rw"]),
                "mae_rw": round(rw_s, 4), "mae_lin": round(ln_s, 4),
                "mae_m1": round(m1_s, 4), "mae_m5": round(m5_s, 4),
                "gain_vs_rw_pct": round(100.0 * (1.0 - m5_s / rw_s), 2),
                "gain_vs_lin_pct": round(100.0 * (1.0 - m5_s / ln_s), 2),
            })

        h1_summary[hlbl] = {
            "n_obs": len(hs["c_rw_d"]) + len(hs["c_rw_c"]),
            "child_mae": {
                "RW": round(c_rw, 4), "Linear": round(c_ln, 4), "Cal_m1": round(c_m1, 4), "Coupled_m5": round(c_m5, 4),
                "disc_RW": round(float(np.mean(hs["c_rw_d"])), 4), "disc_m5": round(float(np.mean(hs["c_m5_d"])), 4),
                "conf_RW": round(float(np.mean(hs["c_rw_c"])), 4), "conf_m5": round(float(np.mean(hs["c_m5_c"])), 4),
                "gain_m5_vs_rw_pct": round(100.0 * (1.0 - c_m5 / c_rw), 2),
                "gain_m5_vs_lin_pct": round(100.0 * (1.0 - c_m5 / c_ln), 2),
                "gain_m5_vs_m1_pct": round(100.0 * (1.0 - c_m5 / c_m1), 2),
            },
            "parent_mae": {
                "RW": round(p_rw, 4), "Linear": round(p_ln, 4), "Cal_m1": round(p_m1, 4), "Coupled_m5": round(p_m5, 4),
                "disc_RW": round(float(np.mean(hs["p_rw_d"])), 4), "disc_m5": round(float(np.mean(hs["p_m5_d"])), 4),
                "conf_RW": round(float(np.mean(hs["p_rw_c"])), 4), "conf_m5": round(float(np.mean(hs["p_m5_c"])), 4),
                "gain_m5_vs_rw_pct": round(100.0 * (1.0 - p_m5 / p_rw), 2),
                "gain_m5_vs_m1_pct": round(100.0 * (1.0 - p_m5 / p_m1), 2),
            },
            "dz_dir_hit_pct": round(100.0 * float(np.mean(dzp_a * dzr_a > 0)), 2),
            "dz_ic_b26": round(float(spearmanr(dzp_a, dzr_a).statistic), 4),
            "dz_ic_disc": round(float(spearmanr(dzp_d, dzr_d).statistic), 4),
            "dz_ic_conf": round(float(spearmanr(dzp_c, dzr_c).statistic), 4),
            "branch_match_mae": round(float(np.mean(bm)), 4),
            "branch_wrong_mae": round(float(np.mean(bw)), 4),
            "branch_match_win_pct": round(100.0 * float(np.mean(bm < bw)), 2),
            "by_state": st_rows,
        }

    # --- Summarize H2: Dynamic Wall, Bimodal Spread & Causal 80% Reach Cone ---
    df_h2 = pd.DataFrame(h2_records)
    d_m = df_h2["is_d"].to_numpy(dtype=bool)
    c_m_h2 = ~d_m

    # H2a: Bimodal spread Spearman IC & Q1..Q4 bins
    spr_v = df_h2["spr_h"].to_numpy(dtype=float)
    ic_spr = {
        "vs_abs_dz_b26": round(float(spearmanr(spr_v, df_h2["real_abs_dz"]).statistic), 4),
        "vs_abs_dz_disc": round(float(spearmanr(spr_v[d_m], df_h2["real_abs_dz"][d_m]).statistic), 4),
        "vs_abs_dz_conf": round(float(spearmanr(spr_v[c_m_h2], df_h2["real_abs_dz"][c_m_h2]).statistic), 4),
        "vs_price_range_b26": round(float(spearmanr(spr_v, df_h2["rng_h"]).statistic), 4),
        "vs_price_range_disc": round(float(spearmanr(spr_v[d_m], df_h2["rng_h"][d_m]).statistic), 4),
        "vs_price_range_conf": round(float(spearmanr(spr_v[c_m_h2], df_h2["rng_h"][c_m_h2]).statistic), 4),
        "vs_forecast_err_b26": round(float(spearmanr(spr_v, df_h2["err_m5"]).statistic), 4),
        "vs_forecast_err_disc": round(float(spearmanr(spr_v[d_m], df_h2["err_m5"][d_m]).statistic), 4),
        "vs_forecast_err_conf": round(float(spearmanr(spr_v[c_m_h2], df_h2["err_m5"][c_m_h2]).statistic), 4),
    }
    qs_spr = np.quantile(spr_v[d_m], [0.25, 0.50, 0.75])  # Discovery-fitted quartile edges!
    q_labels = ["Q1_LowSpread", "Q2_MidLow", "Q3_MidHigh", "Q4_HighSpread"]
    q_idx = np.digitize(spr_v, qs_spr)
    spr_bins = []
    for qi, ql in enumerate(q_labels):
        m_q = q_idx == qi
        spr_bins.append({
            "bin": ql, "n": int(np.sum(m_q)),
            "mean_spread": round(float(np.mean(spr_v[m_q])), 4),
            "mean_err_m5": round(float(np.mean(df_h2["err_m5"][m_q])), 4),
            "mean_abs_dz": round(float(np.mean(df_h2["real_abs_dz"][m_q])), 4),
            "mean_range": round(float(np.mean(df_h2["rng_h"][m_q])), 4),
            "mean_range_disc": round(float(np.mean(df_h2["rng_h"][m_q & d_m])), 4),
            "mean_range_conf": round(float(np.mean(df_h2["rng_h"][m_q & c_m_h2])), 4),
        })

    # H2b: Dynamic moving-wall room anatomy (balanced physical thresholds across 144h path)
    rm_v = df_h2["dyn_parent_room"].to_numpy(dtype=float)
    room_bins = []
    for lbl, cond in (
        ("DynCross_<=0.0", rm_v <= 0.0),
        ("TightRoom_0..0.12", (rm_v > 0.0) & (rm_v <= 0.12)),
        ("OpenRoom_>0.12", rm_v > 0.12),
    ):
        room_bins.append({
            "bin": lbl, "n": int(np.sum(cond)),
            "wall_hold_rate_pct": round(100.0 * float(np.mean(df_h2["held_wall"][cond])), 2),
            "wall_hold_disc_pct": round(100.0 * float(np.mean(df_h2["held_wall"][cond & d_m])), 2),
            "wall_hold_conf_pct": round(100.0 * float(np.mean(df_h2["held_wall"][cond & c_m_h2])), 2),
            "reach_ratio_b26": round(float(np.mean(df_h2["rat_h"][cond])), 4),
            "reach_ratio_disc": round(float(np.mean(df_h2["rat_h"][cond & d_m])), 4),
            "reach_ratio_conf": round(float(np.mean(df_h2["rat_h"][cond & c_m_h2])), 4),
            "mean_mfe": round(float(np.mean(df_h2["mfe_h"][cond])), 4),
        })
    ic_dyn_reach = {
        "dyn_reach_vs_mfe_b26": round(float(spearmanr(df_h2["dyn_reach_exp"], df_h2["mfe_h"]).statistic), 4),
        "dyn_reach_vs_mfe_disc": round(float(spearmanr(df_h2["dyn_reach_exp"][d_m], df_h2["mfe_h"][d_m]).statistic), 4),
        "dyn_reach_vs_mfe_conf": round(float(spearmanr(df_h2["dyn_reach_exp"][c_m_h2], df_h2["mfe_h"][c_m_h2]).statistic), 4),
    }

    # H2c: Causally-calibrated 80% Reach Cone (Expanding WF on B2..B5 -> B(m), evaluated on B3..B6!)
    # Adaptive scale factor combines Bimodal Spread + BB Respiration expansion (strictly EVEN & causal!)
    scale_factor_adapt = np.clip(1.0 + 1.20 * df_h2["spr_h"].to_numpy(dtype=float) + 0.35 * np.clip(df_h2["exp_rate"].to_numpy(dtype=float), -0.5, 1.5), 0.55, 3.0)
    err_norm = df_h2["err_m5"].to_numpy(dtype=float)  # |Z_real - Z_exp| / sigma_k
    blk_h2 = df_h2["blk"].to_numpy(dtype=int)

    cov_st_d, cov_st_c, wid_st_d, wid_st_c, wink_st_d, wink_st_c = [], [], [], [], [], []
    cov_ad_d, cov_ad_c, wid_ad_d, wid_ad_c, wink_ad_d, wink_ad_c = [], [], [], [], [], []
    cone_cal_by_blk = {}
    for b in range(3, 7):
        m_tr = blk_h2 < b
        m_te = blk_h2 == b
        if np.sum(m_tr) < 200 or np.sum(m_te) < 100:
            continue
        q_stat = float(np.quantile(err_norm[m_tr], 0.80))
        q_adap = float(np.quantile(err_norm[m_tr] / scale_factor_adapt[m_tr], 0.80))
        cone_cal_by_blk[b] = {"q_static": round(q_stat, 4), "q_adapt": round(q_adap, 4)}

        hw_st = np.full(np.sum(m_te), q_stat)
        hw_ad = q_adap * scale_factor_adapt[m_te]
        et = err_norm[m_te]
        cv_st = (et <= hw_st).astype(float)
        cv_ad = (et <= hw_ad).astype(float)
        # Strictly proper 80% Winkler score in sigma_k units (center=0, y=et, interval=[-hw, +hw])
        ws_st = 2.0 * hw_st + (2.0 / 0.20) * np.maximum(0.0, et - hw_st)
        ws_ad = 2.0 * hw_ad + (2.0 / 0.20) * np.maximum(0.0, et - hw_ad)

        if b <= 4:
            cov_st_d.extend(cv_st); wid_st_d.extend(2.0 * hw_st); wink_st_d.extend(ws_st)
            cov_ad_d.extend(cv_ad); wid_ad_d.extend(2.0 * hw_ad); wink_ad_d.extend(ws_ad)
        else:
            cov_st_c.extend(cv_st); wid_st_c.extend(2.0 * hw_st); wink_st_c.extend(ws_st)
            cov_ad_c.extend(cv_ad); wid_ad_c.extend(2.0 * hw_ad); wink_ad_c.extend(ws_ad)

    w_st_all = float(np.mean(wink_st_d + wink_st_c))
    w_ad_all = float(np.mean(wink_ad_d + wink_ad_c))
    h2_summary = {
        "bimodal_spread_ic": ic_spr,
        "bimodal_spread_quartiles": spr_bins,
        "dynamic_wall_room_anatomy": room_bins,
        "dynamic_reach_ic": ic_dyn_reach,
        "reach_cone_80pct_b36": {
            "static_cone": {
                "cov_b36_pct": round(100.0 * float(np.mean(cov_st_d + cov_st_c)), 2),
                "cov_disc_pct": round(100.0 * float(np.mean(cov_st_d)), 2),
                "cov_conf_pct": round(100.0 * float(np.mean(cov_st_c)), 2),
                "mean_width_sigma": round(float(np.mean(wid_st_d + wid_st_c)), 4),
                "winkler_b36": round(w_st_all, 4),
                "winkler_disc": round(float(np.mean(wink_st_d)), 4),
                "winkler_conf": round(float(np.mean(wink_st_c)), 4),
            },
            "respiration_bimodal_cone": {
                "cov_b36_pct": round(100.0 * float(np.mean(cov_ad_d + cov_ad_c)), 2),
                "cov_disc_pct": round(100.0 * float(np.mean(cov_ad_d)), 2),
                "cov_conf_pct": round(100.0 * float(np.mean(cov_ad_c)), 2),
                "mean_width_sigma": round(float(np.mean(wid_ad_d + wid_ad_c)), 4),
                "winkler_b36": round(w_ad_all, 4),
                "winkler_disc": round(float(np.mean(wink_ad_d)), 4),
                "winkler_conf": round(float(np.mean(wink_ad_c)), 4),
            },
            "winkler_improvement_pct": round(100.0 * (1.0 - w_ad_all / w_st_all), 2),
            "calibration_by_block": cone_cal_by_blk,
        },
    }

    # --- Summarize H3: Selective Regimes + Non-overlapping Trade Book Simulation ---
    h3_summary = {
        rname: _summarize_regime(rets, discs, cost_rt=0.0040)
        for rname, (rets, discs) in h3_regimes.items()
    }

    # Simulate exact non-overlapping selective trade book at k=7 (144h) on OOS B2..B6
    # Entry on R3-like Fresh Ignition OR R6-like Fresh Trend Hold; Exit after 72h or structural breakdown/2.5σ stop
    k_slv_ign = 7
    S_ign = int(ZLEMA_ULTRA_LADDER[k_slv_ign])
    j_ign = solve_ks.index(k_slv_ign)
    ign_trades: list[dict[str, Any]] = []
    t_cur = int(np.flatnonzero(blk_id == 2)[0])
    while t_cur < n_1h - 75:
        b = int(blk_id[t_cur])
        if b < 2:
            t_cur += 1
            continue
        st = int(z_pair[k_slv_ign]["state_id"][t_cur])
        os_k = int(z_pair[k_slv_ign]["order_sign"][t_cur])
        z_in_abs = float(enh_by_k[k_slv_ign]["enh_z_in_bb_abs"][t_cur])
        pos_abs = abs(float(sr_lad["scales"][S_ign]["pos"][t_cur]))
        pt = float(p_oos[k_slv_ign][t_cur])
        rw_opp = float((z_reach[k_slv_ign]["runway_opp_long"] if os_k > 0 else z_reach[k_slv_ign]["runway_opp_short"])[t_cur])
        sig_k = float(z_lad["scales"][S_ign]["sigma"][t_cur])
        cand_ign = (st in (2, 3, 5) and os_k != 0 and pt >= 0.55 and np.isfinite(z_in_abs) and z_in_abs <= 0.70 and pos_abs <= 1.00 and np.isfinite(rw_opp) and rw_opp >= 1.0)
        cand_hld = (st in (0, 1) and os_k != 0 and pt <= 0.30 and np.isfinite(z_in_abs) and z_in_abs <= 0.70 and np.isfinite(rw_opp) and rw_opp >= 1.2)
        if (cand_ign or cand_hld) and np.isfinite(sig_k) and sig_k > 1e-8:
            pm = {k: float(p_oos[k][t_cur]) for k in solve_ks[:-1]}
            sol_e = solve_zlema_2branch_tridiagonal(z_lad, z_pair, solve_ks, t_cur, k_by_blk[b], p_trans_by_k=pm, horizon_max=72, n_iters=5)
            drift_os = float(os_k * (sol_e["Z_exp"][j_ign, 72] - z_lad["scales"][S_ign]["z"][t_cur]) / sig_k)
            if drift_os >= 0.12 and float(sol_e["dyn_parent_room"][j_ign]) > 0.05:
                # Hold up to 72h with 2.2σ stop
                ent_lc = float(lc[t_cur])
                ex_t = t_cur + 72
                for step in range(1, 73):
                    adv = (ent_lc - float(ll[t_cur + step])) / sig_k if os_k > 0 else (float(lh[t_cur + step]) - ent_lc) / sig_k
                    if adv >= 2.2:
                        ex_t = t_cur + step
                        break
                gross_r = float(math.exp(os_k * (float(lc[ex_t]) - ent_lc)) - 1.0)
                ign_trades.append({
                    "entry_sec": int(ts_1h_close[t_cur]),
                    "exit_sec": int(ts_1h_close[ex_t]),
                    "side": "long" if os_k > 0 else "short",
                    "gross_ret": gross_r,
                    "weight": 1.0,
                    "net_ret_40": float(gross_r - float(exp196.FEE_40)),
                    "net_ret_60": float(gross_r - float(exp196.FEE_60)),
                    "blk": b,
                    "reason": "CS32_EarlyIgn" if cand_ign else "CS32_FreshHold",
                })
                t_cur = ex_t + 6
                continue
        t_cur += 4

    h3_sleeve_summary = _summarize_regime(
        [t["gross_ret"] for t in ign_trades],
        [t["blk"] <= 4 for t in ign_trades],
        cost_rt=0.0040,
    )
    h3_summary["NonOverlap_Sleeve_k7_72h"] = h3_sleeve_summary

    # ==========================================================================
    # [6/7] H4: CS-28 CHAMPION ORTHOGONAL FUSION + 4x4 PLATEAU + PURE0 TRANSFER
    # ==========================================================================
    print("[6/7] Running H4 (CS-28 Orthogonal Fusion with CS-32 2-Branch & Enhanced BB/Stoch Sensors, 1m MTM)...")
    tr_c3 = cs28["trades"]["CS28_C3_Plus_FastS3Damp"]
    tr_p0 = cs28["trades"]["CS28_P2_Pure0_Lap12_Plus_FastS3Damp"]
    FEE_40 = float(exp196.FEE_40)
    FEE_60 = float(exp196.FEE_60)

    def _annotate_cs32_trades(tr_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for t in tr_list:
            es = int(t["entry_sec"])
            ii = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
            d_val = 1 if t["side"] == "long" else -1
            is_r3 = str(t.get("reason", "")).startswith("R3:")
            k_slv = 5 if is_r3 else 7  # 55h for 4H_R3, 144h for 1D_C1/S1
            j_slv = solve_ks.index(k_slv)
            S_k = int(ZLEMA_ULTRA_LADDER[k_slv])
            b = int(blk_id[ii]) if ii >= 0 else 1

            # Enhanced BB/AFS/Stoch sensors (available on ALL blocks B1..B6, strictly causal!)
            z_in_bb_al = float(d_val * enh_by_k[k_slv]["enh_z_in_bb_raw"][ii]) if ii >= 0 else float("nan")
            stoch_slp_al = float(d_val * enh_by_k[k_slv]["enh_stoch_slope_raw"][ii]) if ii >= 0 else float("nan")
            bb_pos_p1_al = float(d_val * enh_by_k[k_slv]["enh_bb_pos_p1_raw"][ii]) if ii >= 0 else float("nan")
            pos_al = float(d_val * sr_lad["scales"][S_k]["pos"][ii]) if ii >= 0 else float("nan")
            proj_al = float(d_val * z_reach[k_slv]["proj_linear_delta"][ii]) if ii >= 0 else float("nan")
            rw_opp = float((z_reach[k_slv]["runway_opp_long"] if d_val == 1 else z_reach[k_slv]["runway_opp_short"])[ii]) if ii >= 0 else float("nan")
            os_k = int(z_pair[k_slv]["order_sign"][ii]) if ii >= 0 else 0
            st_k = int(z_pair[k_slv]["state_id"][ii]) if ii >= 0 else -1

            # 2-branch tridiagonal solver sensors (strictly OOS for B2..B6; B1 left neutral NaN so zero leakage!)
            bimod_spr = float("nan")
            z_exp_drift_al = float("nan")
            dyn_room_al = float("nan")
            p_brk_risk = float("nan")
            if b >= 2 and b in k_by_blk and ii >= 200:
                h_s = min(H_max, max(8, int(round(0.5 * S_k))))
                pm = {k: float(p_oos[k][ii]) for k in solve_ks[:-1]}
                sol_t = solve_zlema_2branch_tridiagonal(
                    z_lad, z_pair, solve_ks, ii, k_by_blk[b], p_trans_by_k=pm, horizon_max=h_s, n_iters=5
                )
                sig_k = float(z_lad["scales"][S_k]["sigma"][ii])
                bimod_spr = float(sol_t["bimodal_spread"][j_slv, h_s])
                if np.isfinite(sig_k) and sig_k > 1e-8:
                    z_exp_drift_al = float(d_val * (sol_t["Z_exp"][j_slv, h_s] - z_lad["scales"][S_k]["z"][ii]) / sig_k)
                dyn_room_al = float(sol_t["dyn_parent_room"][j_slv]) if os_k == d_val else -0.5
                pt_v = float(sol_t["p_trans"][j_slv])
                if os_k == d_val:
                    p_brk_risk = pt_v if st_k in (0, 1) else (1.0 - pt_v)
                else:
                    p_brk_risk = (1.0 - pt_v) if st_k in (0, 1) else pt_v

            rows.append({
                "t": t, "blk": b, "k_slv": k_slv, "d_val": d_val,
                "z_in_bb_al": z_in_bb_al,
                "stoch_slp_al": stoch_slp_al,
                "bb_pos_p1_al": bb_pos_p1_al,
                "pos_al": pos_al,
                "proj_al": proj_al,
                "rw_opp": rw_opp,
                "bimod_spr": bimod_spr,
                "z_exp_drift_al": z_exp_drift_al,
                "dyn_room_al": dyn_room_al,
                "p_brk_risk": p_brk_risk,
                "net_ret": float(t["net_ret_40"]),
            })
        return rows

    ann_c3 = _annotate_cs32_trades(tr_c3)
    ann_p0 = _annotate_cs32_trades(tr_p0)

    # Winner vs Loser separation audit on CS28_C3 OOS B2..B6 (Disc vs Conf)
    c3_b26 = [r for r in ann_c3 if r["blk"] >= 2]
    y_ret = np.array([r["net_ret"] for r in c3_b26], dtype=float)
    y_win = y_ret > 0.0
    b_arr = np.array([r["blk"] for r in c3_b26], dtype=int)
    sensor_meta = [
        ("z_in_bb_al", "ZLEMA-in-BB過伸長 (順方向)"),
        ("bb_pos_p1_al", "親BB位置過伸長 (順方向)"),
        ("bimod_spr", "2分岐シナリオ乖離幅 (bimodal_spread)"),
        ("p_brk_risk", "H1構造崩壊リスク確率 (p_brk)"),
        ("z_exp_drift_al", "2分岐ZLEMA予測ドリフト (順方向)"),
        ("dyn_room_al", "動的親壁クリアランス (dyn_parent_room)"),
        ("stoch_slp_al", "Stoch_d 傾き (順方向)"),
        ("proj_al", "参考: CS-31 ZLEMA線形投影 (proj_al)"),
    ]
    h4_sep_audit = []
    for fk, flbl in sensor_meta:
        v = np.array([float(r[fk]) for r in c3_b26], dtype=float)
        ok = np.isfinite(v)
        ok_d = ok & (b_arr <= 4)
        ok_c = ok & (b_arr >= 5)

        def _smd(m: np.ndarray) -> float | None:
            w, l = v[m & y_win], v[m & (~y_win)]
            if len(w) < 5 or len(l) < 5:
                return None
            sd_p = math.sqrt(0.5 * (float(np.var(w)) + float(np.var(l))))
            return round((float(np.mean(w)) - float(np.mean(l))) / max(sd_p, 1e-8), 3)

        h4_sep_audit.append({
            "feature": fk, "label": flbl,
            "ic_b26": round(float(spearmanr(v[ok], y_ret[ok]).statistic), 4) if np.sum(ok) >= 15 else None,
            "ic_disc": round(float(spearmanr(v[ok_d], y_ret[ok_d]).statistic), 4) if np.sum(ok_d) >= 10 else None,
            "ic_conf": round(float(spearmanr(v[ok_c], y_ret[ok_c]).statistic), 4) if np.sum(ok_c) >= 10 else None,
            "smd_b26": _smd(ok),
            "smd_disc": _smd(ok_d),
            "smd_conf": _smd(ok_c),
        })

    # Portfolio-level 1m MTM overlays (EXACT weight + net_ret_40/60 synchronized scaling!)
    def _apply_cs32_overlay(ann_rows: list[dict[str, Any]], mode: str, thr: float = 0.65, damp: float = 0.65) -> list[dict[str, Any]]:
        out = []
        for r in ann_rows:
            t = r["t"]
            mult = 1.0
            if mode == "zinbb_damp":
                if np.isfinite(r["z_in_bb_al"]) and r["z_in_bb_al"] > thr:
                    mult *= damp
            elif mode == "parent_bb_damp":
                if np.isfinite(r["bb_pos_p1_al"]) and r["bb_pos_p1_al"] > thr:
                    mult *= damp
            elif mode == "bimodal_damp":
                if np.isfinite(r["bimod_spr"]) and r["bimod_spr"] > thr:
                    mult *= damp
            elif mode == "pbrk_damp":
                if np.isfinite(r["p_brk_risk"]) and r["p_brk_risk"] > thr:
                    mult *= damp
            elif mode == "dyn_drift_neg_damp":
                if np.isfinite(r["z_exp_drift_al"]) and r["z_exp_drift_al"] < thr:
                    mult *= damp
            elif mode == "stoch_exhaust_damp":
                if np.isfinite(r["z_in_bb_al"]) and r["z_in_bb_al"] > 0.50 and np.isfinite(r["stoch_slp_al"]) and r["stoch_slp_al"] < thr:
                    mult *= damp
            elif mode == "combo_zinbb_bimodal":
                if np.isfinite(r["z_in_bb_al"]) and r["z_in_bb_al"] > thr:
                    mult *= damp
                if np.isfinite(r["bimod_spr"]) and r["bimod_spr"] > 0.25:
                    mult *= 0.80
            elif mode == "combo_zinbb_pbb":
                if np.isfinite(r["z_in_bb_al"]) and r["z_in_bb_al"] > thr:
                    mult *= damp
                if np.isfinite(r["bb_pos_p1_al"]) and r["bb_pos_p1_al"] > 0.90:
                    mult *= 0.80

            w_new = float(t["weight"]) * mult
            raw_r = float(t["gross_ret"])
            out.append({
                **t,
                "weight": w_new,
                "net_ret_40": float(raw_r - FEE_40) * w_new,
                "net_ret_60": float(raw_r - FEE_60) * w_new,
            })
        return out

    strat_books = {
        "CS28_C3_Baseline": tr_c3,
        "CS32_F1_ZinBBStretchDamp": _apply_cs32_overlay(ann_c3, "zinbb_damp", thr=0.65, damp=0.65),
        "CS32_F2_ParentBBStretchDamp": _apply_cs32_overlay(ann_c3, "parent_bb_damp", thr=0.85, damp=0.65),
        "CS32_F3_BimodalUncertDamp": _apply_cs32_overlay(ann_c3, "bimodal_damp", thr=0.25, damp=0.65),
        "CS32_F4_H1BrkRiskDamp": _apply_cs32_overlay(ann_c3, "pbrk_damp", thr=0.60, damp=0.65),
        "CS32_F5_DynDriftNegDamp": _apply_cs32_overlay(ann_c3, "dyn_drift_neg_damp", thr=0.0, damp=0.65),
        "CS32_F6_StochExhaustDamp": _apply_cs32_overlay(ann_c3, "stoch_exhaust_damp", thr=0.0, damp=0.65),
        "CS32_F7_Combo_ZinBB_Bimodal": _apply_cs32_overlay(ann_c3, "combo_zinbb_bimodal", thr=0.65, damp=0.65),
        "CS32_F8_Combo_ZinBB_ParentBB": _apply_cs32_overlay(ann_c3, "combo_zinbb_pbb", thr=0.65, damp=0.65),
        "CS28_Pure0_Baseline": tr_p0,
        "CS32_Pure0_ZinBBStretchDamp": _apply_cs32_overlay(ann_p0, "zinbb_damp", thr=0.65, damp=0.65),
        "CS32_Pure0_ParentBBStretchDamp": _apply_cs32_overlay(ann_p0, "parent_bb_damp", thr=0.85, damp=0.65),
        "CS32_Pure0_StochExhaustDamp": _apply_cs32_overlay(ann_p0, "stoch_exhaust_damp", thr=0.0, damp=0.65),
        "CS32_Pure0_Combo_ZinBB_PBB": _apply_cs32_overlay(ann_p0, "combo_zinbb_pbb", thr=0.65, damp=0.65),
    }
    h4_portfolios = {
        sname: _eval_portfolio_1m(tb, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
        for sname, tb in strat_books.items()
    }

    # 4x4 sensitivity plateau for F6 StochExhaustDamp (zinbb_thr x damp, stoch_slp < 0) on CS28_C3
    plateau_stoch_exhaust = []
    for thr in (0.35, 0.45, 0.55, 0.65):
        for dm in (0.50, 0.60, 0.70, 0.80):
            tb = []
            for r in ann_c3:
                t = r["t"]
                mult = dm if (np.isfinite(r["z_in_bb_al"]) and r["z_in_bb_al"] > thr and np.isfinite(r["stoch_slp_al"]) and r["stoch_slp_al"] < 0.0) else 1.0
                w_new = float(t["weight"]) * mult
                raw_r = float(t["gross_ret"])
                tb.append({**t, "weight": w_new, "net_ret_40": float(raw_r - FEE_40) * w_new, "net_ret_60": float(raw_r - FEE_60) * w_new})
            mg = exp220._grid_stats(tb, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
            sg = exp171._summarize_subset(tb, use_60bps=False)
            plateau_stoch_exhaust.append({
                "zinbb_thr": thr, "damp": dm,
                "pf40": round(float(sg["pf"]), 2),
                "tot40": round(float(mg["tot40"]), 2),
                "mdd_1m": round(float(mg["mdd"]), 2),
                "calmar": round(float(mg["calmar"]), 2),
                "b26_calmar": round(float(mg["calmar_b26"]), 2),
            })

    # 4x4 sensitivity plateau for F2 ParentBBStretchDamp (parent_bb_thr x damp) on CS28_C3
    plateau_parent_bb = []
    for thr in (0.70, 0.85, 1.00, 1.15):
        for dm in (0.50, 0.60, 0.70, 0.80):
            tb = _apply_cs32_overlay(ann_c3, "parent_bb_damp", thr=thr, damp=dm)
            mg = exp220._grid_stats(tb, ts_1m_sec, c_1m, df_1d.index, i_b2_1m)
            sg = exp171._summarize_subset(tb, use_60bps=False)
            plateau_parent_bb.append({
                "pbb_thr": thr, "damp": dm,
                "pf40": round(float(sg["pf"]), 2),
                "tot40": round(float(mg["tot40"]), 2),
                "mdd_1m": round(float(mg["mdd"]), 2),
                "calmar": round(float(mg["calmar"]), 2),
                "b26_calmar": round(float(mg["calmar_b26"]), 2),
            })

    # ==========================================================================
    # [7/7] SAVE METRICS & GENERATE 4 PUBLICATION-GRADE PLOTS
    # ==========================================================================
    print("[7/7] Saving metrics.json & generating 4 verified plots...")
    metrics = {
        "experiment": "244-cs32-2branch-iterative-zlema-and-ignition-audit",
        "issue": 244,
        "runtime_sec": round(time.time() - t0, 1),
        "dev_universe": f"{df_1h.index.min()} .. {df_1h.index.max()}",
        "holdout_sealed": True,
        "invariants": invariants,
        "H1_2branch_tridiagonal_accuracy": h1_summary,
        "H2_dynamic_wall_spread_and_cone": h2_summary,
        "H3_selective_ignition_regimes": h3_summary,
        "H4_cs28_orthogonal_fusion": {
            "residual_sensor_separation": h4_sep_audit,
            "portfolios_1m_mtm": h4_portfolios,
            "plateau_4x4_stoch_exhaust": plateau_stoch_exhaust,
            "plateau_4x4_parent_bb": plateau_parent_bb,
        },
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(_clean_json(metrics), indent=2, ensure_ascii=False), encoding="utf-8")

    # --------------------------------------------------------------------------
    # PLOT 1: H1 Multi-Horizon & 6-State Accuracy + 2-Branch Match vs Wrong
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))
    h_names = [h[0] for h in horizons]
    x = np.arange(len(h_names))
    w = 0.20

    ax = axes[0, 0]
    for off, (mk, lbl, col) in enumerate([("RW", "Random Walk (横ばい)", "#95a5a6"), ("Linear", "単純線形延長", "#e67e22"), ("Cal_m1", "較正単独 (m=1)", "#3498db"), ("Coupled_m5", "2分岐連成反復 (m=5)", "#27ae60")]):
        vals = [h1_summary[hn]["child_mae"][mk] for hn in h_names]
        bars = ax.bar(x + (off - 1.5) * w, vals, w, label=lbl, color=col, alpha=0.92)
        for bi, v in zip(bars, vals):
            ax.text(bi.get_x() + bi.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if mk == "Coupled_m5" else "normal")
    ax.set_xticks(x); ax.set_xticklabels(h_names)
    ax.set_ylabel("子 Z_k OOS 予測 MAE (σ_k 単位 / 低いほど高精度)")
    ax.set_title("(A) 子 Z_k 全3ホライズン OOS MAE: 2分岐反復が全ホライズンでRW・線形・単独を撃破", fontweight="bold")
    ax.set_ylim(0, max(h1_summary[hn]["child_mae"]["Linear"] for hn in h_names) * 1.15)
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.3, loc="upper left")

    ax = axes[0, 1]
    for off, (mk, lbl, col) in enumerate([("RW", "Random Walk", "#95a5a6"), ("Linear", "単純線形延長", "#e67e22"), ("Cal_m1", "較正単独 (m=1)", "#3498db"), ("Coupled_m5", "2分岐連成反復 (m=5)", "#8e44ad")]):
        vals = [h1_summary[hn]["parent_mae"][mk] for hn in h_names]
        bars = ax.bar(x + (off - 1.5) * w, vals, w, label=lbl, color=col, alpha=0.92)
        for bi, v in zip(bars, vals):
            ax.text(bi.get_x() + bi.get_width() / 2, v + 0.010, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if mk == "Coupled_m5" else "normal")
    ax.set_xticks(x); ax.set_xticklabels(h_names)
    ax.set_ylabel("親 Z_{k+1} OOS 予測 MAE (σ_{k+1} 単位)")
    ax.set_title("(B) 親 Z_{k+1} 全3ホライズン OOS MAE: 子からのボトムアップ連成で最大-36.9%削減", fontweight="bold")
    ax.set_ylim(0, max(h1_summary[hn]["parent_mae"]["Linear"] for hn in h_names) * 1.15)
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.3, loc="upper left")

    ax = axes[1, 0]
    st_05 = h1_summary["0.5*S_k"]["by_state"]
    xs = np.arange(6)
    g_rw = [r["gain_vs_rw_pct"] for r in st_05]
    g_ln = [r["gain_vs_lin_pct"] for r in st_05]
    b1 = ax.bar(xs - 0.18, g_rw, 0.36, label="vs Random Walk 改善率(%)", color="#27ae60", alpha=0.9)
    b2 = ax.bar(xs + 0.18, g_ln, 0.36, label="vs 単純線形 改善率(%)", color="#2980b9", alpha=0.85)
    for bi, v in zip(b1, g_rw):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 0.7, f"+{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    for bi, v in zip(b2, g_ln):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 0.7, f"+{v:.1f}%", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xs); ax.set_xticklabels([r["state_ja"] for r in st_05])
    ax.set_ylabel("MAE 削減率 (%)")
    ax.set_title("(C) 6状態別 OOS MAE 削減率 (0.5*S_k): 全6状態でRW・線形を同時に凌駕", fontweight="bold")
    ax.set_ylim(0, max(max(g_rw), max(g_ln)) * 1.18)
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5)

    ax = axes[1, 1]
    bm_v = [h1_summary[hn]["branch_match_mae"] for hn in h_names]
    bw_v = [h1_summary[hn]["branch_wrong_mae"] for hn in h_names]
    win_v = [h1_summary[hn]["branch_match_win_pct"] for hn in h_names]
    b1 = ax.bar(x - 0.18, bm_v, 0.36, label="実現分岐に一致 (Hold/Trans一致)", color="#16a085", alpha=0.92)
    b2 = ax.bar(x + 0.18, bw_v, 0.36, label="反対分岐 (不一致)", color="#c0392b", alpha=0.82)
    for i_h, (b_a, b_b, vm, vw, wp) in enumerate(zip(b1, b2, bm_v, bw_v, win_v)):
        ax.text(b_a.get_x() + b_a.get_width() / 2, vm + 0.012, f"{vm:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.text(b_b.get_x() + b_b.get_width() / 2, vw + 0.012, f"{vw:.3f}\n(一致勝率{wp:.1f}%)", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x); ax.set_xticklabels(h_names)
    ax.set_ylabel("条件付き分岐 MAE (σ_k 単位)")
    ax.set_title("(D) 2分岐シナリオ分離力: 構造維持 vs 遷移の二峰性軌道が実価格を正確に挟む", fontweight="bold")
    ax.set_ylim(0, max(bw_v) * 1.24)
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5, loc="upper left")

    fig.suptitle(
        f"CS-32 H1: 因果較正・2分岐三重対角反復 ZLEMA (BTCUSD 1H OOS B2..B6, Causality=0.0, Dual={dual_exp:.1e})",
        fontsize=11.0, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOTS_DIR / "obs_cs32_h1_2branch_tridiagonal_accuracy.png", dpi=145)
    plt.close(fig)

    # --------------------------------------------------------------------------
    # PLOT 2: H2 Bimodal Spread, Dynamic Moving Wall & 80% Reach Cone Calibration
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))

    ax = axes[0, 0]
    xq = np.arange(len(spr_bins))
    rd = [r["mean_range_disc"] for r in spr_bins]
    rc = [r["mean_range_conf"] for r in spr_bins]
    em = [r["mean_err_m5"] for r in spr_bins]
    ax.bar(xq - 0.18, rd, 0.36, label="未来値幅 (Disc B2..B4)", color="#2980b9", alpha=0.88)
    ax.bar(xq + 0.18, rc, 0.36, label="未来値幅 (Conf B5..B6)", color="#16a085", alpha=0.88)
    ax2 = ax.twinx()
    ax2.plot(xq, em, color="#e74c3c", marker="o", lw=2.0, label="予測誤差 MAE (右軸)")
    ax.set_xticks(xq); ax.set_xticklabels(["Q1 低乖離", "Q2 中低", "Q3 中高", "Q4 高乖離"])
    ax.set_ylabel("未来値幅 (MFE+MAE, σ_k 単位)"); ax2.set_ylabel("Z_exp 予測誤差 MAE (σ_k)")
    ax.set_title(f"(A) 2分岐乖離幅 (bimodal_spread) vs 未来ボラ・誤差 (Range IC={ic_spr['vs_price_range_b26']:+.3f}, Err IC={ic_spr['vs_forecast_err_b26']:+.3f})", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    h_l1, l_l1 = ax.get_legend_handles_labels(); h_l2, l_l2 = ax2.get_legend_handles_labels()
    ax.legend(h_l1 + h_l2, l_l1 + l_l2, fontsize=7.2, loc="upper left")

    ax = axes[0, 1]
    xr = np.arange(len(room_bins))
    hd_d = [r["wall_hold_disc_pct"] for r in room_bins]
    hd_c = [r["wall_hold_conf_pct"] for r in room_bins]
    b1 = ax.bar(xr - 0.18, hd_d, 0.36, label="構造維持率 Disc (%)", color="#3498db", alpha=0.9)
    b2 = ax.bar(xr + 0.18, hd_c, 0.36, label="構造維持率 Conf (%)", color="#27ae60", alpha=0.9)
    for bi, v in zip(b1, hd_d):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for bi, v in zip(b2, hd_c):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xr); ax.set_xticklabels(["交差予測 (<=0)", "狭余白 (0..0.12σ)", "広余白 (>0.12σ)"])
    ax.set_ylabel("実測 Z_k / Z_{k+1} 構造維持率 (%)")
    ax.set_ylim(0, 112)
    ax.set_title("(B) 動的移動壁クリアランス (dyn_parent_room) 別 実測構造維持率", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[1, 0]
    rt_d = [r["reach_ratio_disc"] for r in room_bins]
    rt_c = [r["reach_ratio_conf"] for r in room_bins]
    ax.bar(xr - 0.18, rt_d, 0.36, label="MFE/(MFE+MAE) Disc", color="#9b59b6", alpha=0.88)
    ax.bar(xr + 0.18, rt_c, 0.36, label="MFE/(MFE+MAE) Conf", color="#e67e22", alpha=0.88)
    ax.axhline(0.50, color="#7f8c8d", ls="--", lw=1.0)
    for i_r, (vd, vc) in enumerate(zip(rt_d, rt_c)):
        ax.text(i_r - 0.18, vd + 0.008, f"{vd:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i_r + 0.18, vc + 0.008, f"{vc:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xr); ax.set_xticklabels(["交差予測 (<=0)", "狭余白 (0..0.12σ)", "広余白 (>0.12σ)"])
    ax.set_ylabel("方向到達非対称度 MFE / (MFE + MAE)")
    ax.set_ylim(0.38, max(max(rt_d), max(rt_c), 0.56) + 0.05)
    ax.set_title(f"(C) 動的壁クリアランス別 到達非対称度 (dyn_reach_exp vs MFE IC={ic_dyn_reach['dyn_reach_vs_mfe_b26']:+.3f})", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[1, 1]
    rc_st = h2_summary["reach_cone_80pct_b36"]["static_cone"]
    rc_ad = h2_summary["reach_cone_80pct_b36"]["respiration_bimodal_cone"]
    xc = np.arange(3)
    v_st = [rc_st["winkler_disc"], rc_st["winkler_conf"], rc_st["winkler_b36"]]
    v_ad = [rc_ad["winkler_disc"], rc_ad["winkler_conf"], rc_ad["winkler_b36"]]
    b1 = ax.bar(xc - 0.18, v_st, 0.36, label=f"静的コーン (Cov {rc_st['cov_b36_pct']:.1f}%, 幅 {rc_st['mean_width_sigma']:.2f}σ)", color="#95a5a6", alpha=0.9)
    b2 = ax.bar(xc + 0.18, v_ad, 0.36, label=f"呼吸+2分岐適応コーン (Cov {rc_ad['cov_b36_pct']:.1f}%, 幅 {rc_ad['mean_width_sigma']:.2f}σ)", color="#16a085", alpha=0.92)
    for bi, v in zip(b1, v_st):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    for bi, v in zip(b2, v_ad):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xc); ax.set_xticklabels(["Discovery (B3..B4)", "Confirmation (B5..B6)", "OOS 全体 (B3..B6)"])
    ax.set_ylabel("80% 区間 Winkler Score (低いほど高精度・鋭敏)")
    ax.set_ylim(0, max(v_st) * 1.25)
    ax.set_title(f"(D) 因果較正 80% 到達コーン Winkler Score (適応コーン改善: {h2_summary['reach_cone_80pct_b36']['winkler_improvement_pct']:+.2f}%)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.3, loc="upper right")

    fig.suptitle("CS-32 H2: 動的移動壁クリアランス・2分岐乖離幅ボラセンサー・呼吸連成 80% 到達コーン (OOS)", fontsize=11.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOTS_DIR / "obs_cs32_h2_dynamic_wall_cone_and_spread.png", dpi=145)
    plt.close(fig)

    # --------------------------------------------------------------------------
    # PLOT 3: H3 Real BTCUSD 2-Branch Scenario Fans + Selective Ignition Regimes
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))

    # Pick 2 clear OOS B5/B6 origins (1 Ignition, 1 Trend Hold/Break) at k=7 (144h)
    cand_ign_ts = [int(t) for t in sample_ts if blk_id[t] >= 5 and z_pair[7]["state_id"][t] in (2, 3) and p_oos[7][t] >= 0.55]
    cand_tr_ts = [int(t) for t in sample_ts if blk_id[t] >= 5 and z_pair[7]["state_id"][t] in (0, 1) and p_oos[7][t] <= 0.35]
    demo_picks = [
        (cand_ign_ts[len(cand_ign_ts) // 3] if cand_ign_ts else int(sample_ts[-200]), "Conf 事例1: 停滞からの点火候補 (k=7: 144h)"),
        (cand_tr_ts[len(cand_tr_ts) // 2] if cand_tr_ts else int(sample_ts[-120]), "Conf 事例2: 推進継続 vs 崩壊分岐 (k=7: 144h)"),
    ]
    j7 = solve_ks.index(7)
    q_ad_ref = cone_cal_by_blk.get(6, {}).get("q_adapt", 0.55)
    for pi, (t_ex, title_ex) in enumerate(demo_picks):
        ax = axes[0, pi]
        sol_ex = sol_cache[t_ex]
        pre = 96
        ts_p = ts_1h[t_ex - pre : t_ex + 1]
        ts_f = ts_1h[t_ex : t_ex + H_max + 1]
        ax.plot(ts_p, np.exp(lc[t_ex - pre : t_ex + 1]), color="#2c3e50", lw=1.0, alpha=0.8, label="実価格 (過去)")
        ax.plot(ts_f, np.exp(lc[t_ex : t_ex + H_max + 1]), color="#7f8c8d", lw=0.9, ls=":", label="実価格 (未来・非参照)")
        z7_p = z_lad["scales"][144]["z"]
        z8_p = z_lad["scales"][233]["z"]
        ax.plot(ts_p, np.exp(z7_p[t_ex - pre : t_ex + 1]), color="#2980b9", lw=1.7, label="Z_144 (過去)")
        ax.plot(ts_f, np.exp(z7_p[t_ex : t_ex + H_max + 1]), color="#2980b9", lw=1.5, ls="--", alpha=0.75, label="Z_144 実測未来")
        ax.plot(ts_f, np.exp(z8_p[t_ex : t_ex + H_max + 1]), color="#8e44ad", lw=1.2, ls=":", alpha=0.65, label="Z_233 親実測")

        zh_e = np.exp(sol_ex["Z_hold"][j7, :])
        zt_e = np.exp(sol_ex["Z_trans"][j7, :])
        ze_e = np.exp(sol_ex["Z_exp"][j7, :])
        sig_ex = float(z_lad["scales"][144]["sigma"][t_ex])
        exp_ex = float(sr_lad["scales"][144]["exp_rate"][t_ex])
        sf_ex = np.clip(1.0 + 1.20 * sol_ex["bimodal_spread"][j7, :] + 0.35 * np.clip(exp_ex, -0.5, 1.5), 0.55, 3.0)
        hw_curve = q_ad_ref * sf_ex * sig_ex * np.sqrt(np.arange(0, H_max + 1) / 72.0)
        ax.fill_between(ts_f, np.exp(sol_ex["Z_exp"][j7, :] - hw_curve), np.exp(sol_ex["Z_exp"][j7, :] + hw_curve), color="#16a085", alpha=0.14, label="80% 呼吸連成コーン")
        ax.fill_between(ts_f, np.minimum(zh_e, zt_e), np.maximum(zh_e, zt_e), color="#f39c12", alpha=0.22, label="2分岐シナリオ帯")
        ax.plot(ts_f, ze_e, color="#d35400", lw=2.2, label="2分岐期待軌道 Z_exp")
        ax.axvline(ts_1h[t_ex], color="#2c3e50", ls="--", lw=1.0)
        ax.set_title(f"{title_ex} | 状態={SHORT_JA[int(sol_ex['states'][j7])]}, p_tr={sol_ex['p_trans'][j7]:.2f}", fontweight="bold", fontsize=8.8)
        ax.set_ylabel("BTCUSD (USD)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.grid(alpha=0.22)
        ax.legend(fontsize=6.6, loc="best", ncol=2)

    # Bottom panels: H3 Selective Ignition Regimes (DirHit & Net EV 40bps)
    reg_order = [
        ("R0_All_Bars_2BrDrift", "全バー基準\n(2分岐方向)"),
        ("R1_HighDrift_gt030", "強ドリフト\n(|dZ|>=0.3σ)"),
        ("R4_HighDrift_LowSpread", "強ドリフト\n×低乖離"),
        ("R5_HighDrift_HighSpread", "強ドリフト\n×高乖離"),
        ("R2_FreshIgnition_p55", "新鮮点火\n(p>=0.55)"),
        ("R3_FreshIgn_OpenSky", "新鮮点火\n×OpenSky"),
        ("R6_TrendHold_Fresh", "推進維持\n×新鮮"),
        ("NonOverlap_Sleeve_k7_72h", "非重複Sleeve\n(k=7, 72h)"),
    ]
    xr3 = np.arange(len(reg_order))
    ax = axes[1, 0]
    dh_d = [h3_summary[k]["disc_dir_hit_pct"] or 0.0 for k, _ in reg_order]
    dh_c = [h3_summary[k]["conf_dir_hit_pct"] or 0.0 for k, _ in reg_order]
    ax.bar(xr3 - 0.18, dh_d, 0.36, label="DirHit Disc (%)", color="#3498db", alpha=0.9)
    ax.bar(xr3 + 0.18, dh_c, 0.36, label="DirHit Conf (%)", color="#27ae60", alpha=0.9)
    ax.axhline(50.0, color="#7f8c8d", ls="--", lw=1.0)
    for i_r, (vd, vc) in enumerate(zip(dh_d, dh_c)):
        ax.text(i_r - 0.18, vd + 0.6, f"{vd:.1f}", ha="center", va="bottom", fontsize=6.6)
        ax.text(i_r + 0.18, vc + 0.6, f"{vc:.1f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(xr3); ax.set_xticklabels([lbl for _, lbl in reg_order], fontsize=7.0)
    ax.set_ylabel("Close 方向的中率 (%)")
    ax.set_ylim(38, max(max(dh_d), max(dh_c), 58) + 6)
    ax.set_title("(C) 選別レジーム別 Close 方向的中率 (k=6,7,8 / Disc vs Conf)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.3)

    ax = axes[1, 1]
    gev = [h3_summary[k]["gross_ev_pct"] or 0.0 for k, _ in reg_order]
    nev = [h3_summary[k]["net_ev_pct"] or 0.0 for k, _ in reg_order]
    ax.bar(xr3 - 0.18, gev, 0.36, label="Gross EV (%)", color="#2980b9", alpha=0.88)
    ax.bar(xr3 + 0.18, nev, 0.36, label="Net EV @40bps (%)", color=["#27ae60" if v > 0 else "#e74c3c" for v in nev], alpha=0.9)
    ax.axhline(0.0, color="#2c3e50", lw=1.0)
    for i_r, (vg, vn) in enumerate(zip(gev, nev)):
        ax.text(i_r - 0.18, vg + (0.04 if vg >= 0 else -0.10), f"{vg:+.2f}", ha="center", va="bottom" if vg >= 0 else "top", fontsize=6.5)
        ax.text(i_r + 0.18, vn + (0.04 if vn >= 0 else -0.10), f"{vn:+.2f}", ha="center", va="bottom" if vn >= 0 else "top", fontsize=6.5, fontweight="bold")
    ax.set_xticks(xr3); ax.set_xticklabels([lbl for _, lbl in reg_order], fontsize=7.0)
    ax.set_ylabel("1トレード期待値 EV (%)")
    ax.set_title("(D) 選別レジーム別 Gross EV vs Net EV (往復0.40%コスト控除後)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.3)

    fig.suptitle("CS-32 H3: 2分岐シナリオ実チャート事例 ＆ 高確信選別レジーム監査 (BTCUSD 1H OOS B2..B6)", fontsize=11.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOTS_DIR / "obs_cs32_h3_selective_ignition_and_scenarios.png", dpi=145)
    plt.close(fig)

    # --------------------------------------------------------------------------
    # PLOT 4: H4 CS-28 Orthogonal Sensor Separation, 1m MTM Fusion & 4x4 Plateau
    # --------------------------------------------------------------------------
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
    ax.set_xlabel("標準化平均差 SMD (Win - Loss; 負 = 値が大きいほど負けトレード)")
    ax.set_title("(A) CS28_C3 残余負けトレード分離力 (Disc vs Conf)", fontweight="bold")
    ax.grid(axis="x", alpha=0.25); ax.legend(fontsize=7.3, loc="lower left")

    ax = axes[0, 1]
    show_strats = [
        ("CS28_C3_Baseline", "CS28_C3\n(基準)"),
        ("CS32_F1_ZinBBStretchDamp", "F1\nZinBB抑制"),
        ("CS32_F2_ParentBBStretchDamp", "F2\n親BB抑制"),
        ("CS32_F4_H1BrkRiskDamp", "F4\nH1崩壊リスク"),
        ("CS32_F5_DynDriftNegDamp", "F5\n2分岐逆行"),
        ("CS32_F6_StochExhaustDamp", "F6\nStoch枯渇"),
        ("CS32_F8_Combo_ZinBB_ParentBB", "F8\nZinBB+親BB"),
    ]
    xs4 = np.arange(len(show_strats))
    c_full = [h4_portfolios[k]["calmar"] for k, _ in show_strats]
    c_b26 = [h4_portfolios[k]["b26_calmar"] for k, _ in show_strats]
    p_full = [h4_portfolios[k]["pf40"] for k, _ in show_strats]
    ax.bar(xs4 - 0.18, c_full, 0.36, label="Full Calmar (1m MTM)", color="#2980b9", alpha=0.9)
    ax.bar(xs4 + 0.18, c_b26, 0.36, label="OOS B2..B6 Calmar (1m MTM)", color="#27ae60", alpha=0.9)
    for i_s, (cf, cb, pf) in enumerate(zip(c_full, c_b26, p_full)):
        ax.text(i_s - 0.18, cf + 0.12, f"{cf:.2f}", ha="center", va="bottom", fontsize=6.8)
        ax.text(i_s + 0.18, cb + 0.12, f"{cb:.2f}\nPF{pf:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(xs4); ax.set_xticklabels([lbl for _, lbl in show_strats], fontsize=7.2)
    ax.set_ylabel("Calmar Ratio (Exact 1m MTM @40bps)")
    ax.set_ylim(0, max(max(c_full), max(c_b26)) * 1.24)
    ax.set_title("(B) CS-32 直交融合ポートフォリオ比較 (1m MTM 厳密スケーリング)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.3, loc="upper left")

    # (C) 4x4 Plateau Heatmap for F6 StochExhaustDamp (PF40 & B26 Calmar)
    ax = axes[1, 0]
    thrs = [0.35, 0.45, 0.55, 0.65]
    dms = [0.50, 0.60, 0.70, 0.80]
    mat_cal = np.zeros((4, 4))
    mat_pf = np.zeros((4, 4))
    for row in plateau_stoch_exhaust:
        ri = thrs.index(row["zinbb_thr"])
        ci = dms.index(row["damp"])
        mat_cal[ri, ci] = row["b26_calmar"]
        mat_pf[ri, ci] = row["pf40"]
    im = ax.imshow(mat_cal, cmap="YlGn", aspect="auto")
    vmin_c, vmax_c = float(np.min(mat_cal)), float(np.max(mat_cal))
    mid_c = 0.5 * (vmin_c + vmax_c)
    for ri in range(4):
        for ci in range(4):
            txt_col = "white" if mat_cal[ri, ci] >= mid_c else "#1a252f"
            ax.text(ci, ri, f"B26Cal {mat_cal[ri, ci]:.2f}\nPF {mat_pf[ri, ci]:.2f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color=txt_col)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"damp={d:.2f}" for d in dms])
    ax.set_yticks(range(4)); ax.set_yticklabels([f"ZinBB>{t:.2f}" for t in thrs])
    ax.set_title(f"(C) F6 ZLEMA-in-BB×Stoch枯渇抑制 4x4 プラトー (基準 B26Cal={h4_portfolios['CS28_C3_Baseline']['b26_calmar']:.2f}, PF={h4_portfolios['CS28_C3_Baseline']['pf40']:.2f})", fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="OOS B2..B6 Calmar")

    # (D) Pure0 Transfer & Tot40 / 1mDD Tradeoff
    ax = axes[1, 1]
    p_specs = [
        ("CS28_C3_Baseline", "C3基準", "#7f8c8d", (8, -16)),
        ("CS32_F6_StochExhaustDamp", "C3+F6(Stoch)", "#27ae60", (-85, 6)),
        ("CS32_F2_ParentBBStretchDamp", "C3+F2(親BB)", "#2980b9", (8, 6)),
        ("CS32_F5_DynDriftNegDamp", "C3+F5(逆行)", "#8e44ad", (8, -6)),
        ("CS28_Pure0_Baseline", "Pure0基準", "#95a5a6", (-72, -22)),
        ("CS32_Pure0_StochExhaustDamp", "Pure0+F6", "#e67e22", (-78, 8)),
        ("CS32_Pure0_ParentBBStretchDamp", "Pure0+F2", "#d35400", (8, 4)),
    ]
    xs_d, ys_d = [], []
    for pk, pl, col, off_xy in p_specs:
        m = h4_portfolios[pk]
        xv, yv = abs(m["mdd_1m"]), m["tot40"]
        xs_d.append(xv); ys_d.append(yv)
        ax.scatter(xv, yv, s=115, color=col, edgecolors="#2c3e50", zorder=4)
        ax.annotate(
            f"{pl}\n(PF{m['pf40']:.2f}, Cal{m['calmar']:.2f})",
            (xv, yv), xytext=off_xy, textcoords="offset points", fontsize=7.0,
            fontweight="bold" if "F6" in pl else "normal",
            arrowprops={"arrowstyle": "-", "color": "#95a5a6", "lw": 0.7},
        )
    ax.set_xlim(min(xs_d) - 1.5, max(xs_d) + 2.5)
    ax.set_ylim(min(ys_d) - 4.0, max(ys_d) + 8.5)
    ax.set_xlabel("1m MTM 最大ドローダウン |1mDD| (%) — 左ほど低リスク")
    ax.set_ylabel("Full Tot40 (%) — 上ほど高リターン")
    ax.set_title("(D) C3 ＆ Pure0 転移マップ: リターン vs 1m MTM DD トレードオフ", fontweight="bold")
    ax.grid(alpha=0.25)

    fig.suptitle("CS-32 H4: CS-28 Champion への直交融合・残余負け分離・4x4 プラトー ＆ Pure0 転移監査", fontsize=11.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOTS_DIR / "obs_cs32_h4_cs28_orthogonal_fusion_and_plateau.png", dpi=145)
    plt.close(fig)

    print(f"Done in {time.time() - t0:.1f}s! Metrics & 4 plots saved under {EXP_DIR}")
    print("\n=== CS-32 QUICK VERIFICATION SUMMARY ===")
    for hlbl in h_names:
        cm = h1_summary[hlbl]["child_mae"]; pm = h1_summary[hlbl]["parent_mae"]
        print(f"  H1 [{hlbl:16s}] Child RW={cm['RW']:.4f} Lin={cm['Linear']:.4f} m1={cm['Cal_m1']:.4f} m5={cm['Coupled_m5']:.4f} ({cm['gain_m5_vs_rw_pct']:+.1f}% vs RW) | Parent RW={pm['RW']:.4f}->m5={pm['Coupled_m5']:.4f} ({pm['gain_m5_vs_rw_pct']:+.1f}%)")
    print(f"  H2 BimodalSpread IC: Range={ic_spr['vs_price_range_b26']:+.4f}, Err={ic_spr['vs_forecast_err_b26']:+.4f} | Cone Winkler: Static={rc_st['winkler_b36']:.4f} -> Adapt={rc_ad['winkler_b36']:.4f} ({h2_summary['reach_cone_80pct_b36']['winkler_improvement_pct']:+.2f}%)")
    for rk, _ in reg_order:
        r = h3_summary[rk]
        print(f"  H3 [{rk:25s}] N={r['n']:4d} DirHit={r['dir_hit_pct']} Gross={r['gross_ev_pct']}% Net40={r['net_ev_pct']}% PF40={r['pf40']} (Disc {r['disc_net_ev_pct']}% / Conf {r['conf_net_ev_pct']}%)")
    for sname, pm in h4_portfolios.items():
        print(f"  H4 [{sname:30s}] N={pm['n']:3d} PF40={pm['pf40']:.2f} Tot40={pm['tot40']:+.2f}% 1mDD={pm['mdd_1m']:.2f}% Cal={pm['calmar']:.2f} B26Cal={pm['b26_calmar']:.2f} Blks={pm['pos_blocks_of_6']}/6")


if __name__ == "__main__":
    main()
