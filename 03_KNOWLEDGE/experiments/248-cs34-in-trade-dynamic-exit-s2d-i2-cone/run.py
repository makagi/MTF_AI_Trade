#!/usr/bin/env python3
"""CS-34 (Issue #248): In-Trade Dynamic Exit & Profit-Lock Control via
Trade-Aligned Directional S2-D 2.0:1 First-Passage, Deterministic RW_Price_Room,
Causal I2* 80% Reach Cone (S2-C), and In-Trade F6 Exhaustion.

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
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
from src.scale_relative import EXTENDED_CASCADE_LADDER
from src.zlema_sr_field import (
    ZLEMA_ULTRA_LADDER,
    compute_rw_price_deterministic_ladder,
    compute_zlema_cascade_state,
    compute_zlema_pair_ladder,
    compute_zlema_projected_reach_field,
    compute_zlema_sr_ladder,
)

plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 145,
    "font.size": 8.3,
})


def _install_exp_import_memo() -> None:
    """Memoize nested 03_KNOWLEDGE run.py imports by canonical path to avoid exponential re-execution."""
    orig_spec_from_file = importlib.util.spec_from_file_location
    cache: dict[str, dict[str, Any]] = {}

    class _MemoLoader:
        def __init__(self, orig_loader: Any, canon: str) -> None:
            self._orig = orig_loader
            self._canon = canon

        def create_module(self, spec: Any) -> Any:
            return self._orig.create_module(spec) if hasattr(self._orig, "create_module") else None

        def exec_module(self, module: Any) -> None:
            if self._canon in cache:
                module.__dict__.update(cache[self._canon])
                return
            self._orig.exec_module(module)
            cache[self._canon] = dict(module.__dict__)

    def _memo_spec_from_file(name: str, location: Any = None, *args: Any, **kwargs: Any):
        spec = orig_spec_from_file(name, location, *args, **kwargs)
        if spec is not None and spec.loader is not None and location is not None:
            loc_str = str(location)
            if "03_KNOWLEDGE" in loc_str and loc_str.endswith(".py"):
                canon = str(Path(loc_str).resolve()).lower()
                spec.loader = _MemoLoader(spec.loader, canon)
        return spec

    importlib.util.spec_from_file_location = _memo_spec_from_file  # type: ignore[assignment]


_install_exp_import_memo()


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs34", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp196 = _load_mod("exp196_cs34", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp220 = _load_mod("exp220_cs34", "03_KNOWLEDGE/experiments/220-cs20-mor212h2-ix-s2box-i2rv/run.py")
exp236 = _load_mod("exp236_cs34", "03_KNOWLEDGE/experiments/236-cs28-sitpyr-fast-s3-surgical-audit/run.py")
exp244 = _load_mod("exp244_cs34", "03_KNOWLEDGE/experiments/244-cs32-2branch-iterative-zlema-and-ignition-audit/run.py")
exp246 = _load_mod("exp246_cs34", "03_KNOWLEDGE/experiments/246-cs33-rw-price-filter-constrained-i2-cone-and-2d-bp-barrier/run.py")

FEE_40 = float(exp196.FEE_40)
FEE_60 = float(exp196.FEE_60)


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


ALIGNED_BP_FEAT_NAMES: list[str] = [
    "stack_al", "rw_room_dir", "abs_gap", "d_abs_gap", "co_ch", "co_pa", "ub_ch",
    "ch_div", "ch_brk", "pa_div", "pa_brk", "rw_opp_dir",
    "z_in_bb_dir", "z_in_bb_abs", "bb_pos_dir", "bb_pos_p1_dir",
    "stoch_dir", "stoch_slp_dir", "stoch_gap_dir", "afs_slp_dir", "afs_div_dir",
    "sq_pct", "sq_p4", "slope_p4_dir",
]


def extract_bp_feature_row_aligned(
    k: int,
    ti: int,
    d_val: int,
    rw_room_os: float,
    z_pair: dict[int, dict[str, np.ndarray]],
    z_casc: dict[int, dict[str, np.ndarray]],
    z_reach: dict[int, dict[str, np.ndarray]],
    sr_lad: dict[str, Any],
    enh_k: dict[str, np.ndarray],
) -> list[float]:
    """24-feature strictly causal, strictly EVEN vector under (ohlc, d_val) -> (dual_ohlc, -d_val)."""
    S_k = int(ZLEMA_ULTRA_LADDER[k])
    S_p1 = int(ZLEMA_ULTRA_LADDER[k + 1])
    S_p4 = int(ZLEMA_ULTRA_LADDER[min(len(EXTENDED_CASCADE_LADDER) - 1, k + 4)])
    dv = float(d_val)
    os_v = float(z_pair[k]["order_sign"][ti])
    stack_al = dv * os_v
    rw_room_dir = stack_al * float(rw_room_os)
    st_ch = int(z_pair[k - 1]["state_id"][ti])
    st_pa = int(z_pair[k + 1]["state_id"][ti])
    rw_opp_dir = float((z_reach[k]["runway_opp_long"] if d_val > 0 else z_reach[k]["runway_opp_short"])[ti])
    sd = sr_lad["scales"][S_k]
    sd_p1 = sr_lad["scales"][S_p1]
    sd_p4 = sr_lad["scales"][S_p4]
    return [
        stack_al,
        rw_room_dir,
        float(z_pair[k]["abs_gap"][ti]),
        float(z_pair[k]["d_abs_gap"][ti]),
        float(z_casc[k - 1]["co_aligned"][ti]),
        float(z_casc[k]["co_aligned"][ti]),
        float(z_casc[k - 1]["upward_breakdown_level"][ti]),
        1.0 if st_ch == 1 else 0.0,
        1.0 if st_ch in (3, 4) else 0.0,
        1.0 if st_pa == 1 else 0.0,
        1.0 if st_pa in (3, 4) else 0.0,
        rw_opp_dir,
        dv * float(enh_k["enh_z_in_bb_raw"][ti]),
        float(enh_k["enh_z_in_bb_abs"][ti]),
        dv * float(sd["pos"][ti]),
        dv * float(sd_p1["pos"][ti]),
        dv * float(sd["stoch_d"][ti]),
        dv * float(enh_k["enh_stoch_slope_raw"][ti]),
        dv * float(sd["stoch_d"][ti] - sd_p1["stoch_d"][ti]),
        dv * float(sd["afs_slope"][ti]),
        stack_al * float(enh_k["enh_afs_div_turn"][ti]),
        float(sd["sq_pct"][ti]),
        float(sd_p4["sq_pct"][ti]),
        dv * float(sd_p4["slope_mid"][ti]),
    ]


def replay_trade_1m_dynamic_exit(
    trade: dict[str, Any],
    parent_id: int,
    h_snaps: list[dict[str, Any]],
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    *,
    mode: str = "none",
    unr_gate: float = 1.5,
    edge_thr: float = -0.05,
    trail_sigma: float = 1.25,
    cone_mult: float = 2.0,
    i2_ratio_thr: float = 1.25,
    lock_frac: float = 0.35,
    use_rw_broken: bool = False,
    use_f6_intrade: bool = False,
    use_fp_edge: bool = False,
    use_i2_blowoff: bool = False,
    use_i2_adaptive_trail: bool = False,
) -> list[dict[str, Any]]:
    """Strictly causal 1m intrabar replay for trailing stops & single partial profit lock.

    - Snapshots are strictly closed 1H bars inside [entry_sec, exit_sec).
    - Extreme `ext_log` is updated ONLY using completed 1m bars prior to stop checks.
    - Partial scale-out fills at next 1m bar open `o_1m[m0]` (`ts_1m_sec[m0] >= h_close_sec`).
    - Every emitted sub-leg carries `parent_id` and pays full proportional FEE_40/FEE_60.
    """
    ent_sec = int(trade["entry_sec"])
    ex_sec = int(trade["exit_sec"])
    d_val = 1 if trade["side"] == "long" else -1
    p_ent = float(trade["p_ent"])
    p_ex = float(trade["p_ex"])
    w_tot = float(trade["weight"])
    lp_ent = math.log(max(p_ent, 1e-12))

    if mode == "none" or not h_snaps or w_tot <= 0.0:
        return [{**trade, "parent_id": parent_id, "exit_tag": "orig"}]

    def _emit_leg(w: float, leg_ex_sec: int, leg_px: float, tag: str) -> dict[str, Any]:
        raw_r = ((leg_px - p_ent) / p_ent) if d_val == 1 else ((p_ent - leg_px) / p_ent)
        return {
            **trade,
            "parent_id": parent_id,
            "exit_sec": int(leg_ex_sec),
            "p_ex": float(leg_px),
            "weight": float(w),
            "gross_ret": float(raw_r),
            "net_ret_40": float(raw_r - FEE_40) * float(w),
            "net_ret_60": float(raw_r - FEE_60) * float(w),
            "exit_tag": tag,
        }

    legs: list[dict[str, Any]] = []
    w_rem = w_tot
    locked = False
    trail_active = False
    trail_dist = float("inf")
    ext_log = lp_ent
    cur_sec = ent_sec

    # Pre-advance ext_log up to first snapshot close time
    for s in h_snaps:
        h_close = int(s["h_close_sec"])
        if h_close >= ex_sec:
            break
        # Advance 1m extreme from cur_sec -> h_close (if trail was already active, scan stops!)
        if h_close > cur_sec:
            i0 = int(np.searchsorted(ts_1m_sec, cur_sec, side="left"))
            i1 = int(np.searchsorted(ts_1m_sec, h_close, side="left"))
            if trail_active and np.isfinite(trail_dist):
                for m in range(i0, i1):
                    if d_val == 1:
                        stp_log = ext_log - trail_dist
                        if ll_1m[m] <= stp_log:
                            fill_px = min(float(o_1m[m]), math.exp(stp_log))
                            legs.append(_emit_leg(w_rem, int(ts_1m_sec[m]) + 60, fill_px, "dyn_trail"))
                            return legs
                        if lh_1m[m] > ext_log:
                            ext_log = float(lh_1m[m])
                    else:
                        stp_log = ext_log + trail_dist
                        if lh_1m[m] >= stp_log:
                            fill_px = max(float(o_1m[m]), math.exp(stp_log))
                            legs.append(_emit_leg(w_rem, int(ts_1m_sec[m]) + 60, fill_px, "dyn_trail"))
                            return legs
                        if ll_1m[m] < ext_log:
                            ext_log = float(ll_1m[m])
            elif i0 < i1:
                if d_val == 1:
                    ext_log = max(ext_log, float(np.max(lh_1m[i0:i1])))
                else:
                    ext_log = min(ext_log, float(np.min(ll_1m[i0:i1])))
            cur_sec = h_close

        sig_k = float(s["sigma_k"])
        if not (np.isfinite(sig_k) and sig_k > 1e-8):
            continue
        unr_sig = float(s["unr_sigma"])
        if unr_sig < unr_gate:
            continue

        edge_v = float(s["net_fp_edge"])
        i2_rat = float(s["i2_cone_ratio"])
        q80_v = float(s["q80_s2c"])
        rw_dir = float(s["rw_room_dir"])
        zinbb = float(s["z_in_bb_dir"])
        stslp = float(s["stoch_slp_dir"])

        trig_lock = False
        if mode == "lock" or mode == "combo":
            if use_fp_edge and np.isfinite(edge_v) and edge_v < edge_thr:
                trig_lock = True
            if use_i2_blowoff and np.isfinite(i2_rat) and i2_rat > i2_ratio_thr:
                trig_lock = True
            if use_rw_broken and np.isfinite(rw_dir) and rw_dir < 0.0:
                trig_lock = True
            if use_f6_intrade and np.isfinite(zinbb) and zinbb > 0.50 and np.isfinite(stslp) and stslp < 0.0:
                trig_lock = True

        if trig_lock and not locked and lock_frac > 0.0:
            m0 = int(np.searchsorted(ts_1m_sec, h_close, side="left"))
            if m0 < len(ts_1m_sec) and int(ts_1m_sec[m0]) < ex_sec:
                fill_px = float(o_1m[m0])
                w_lock = w_rem * float(lock_frac)
                legs.append(_emit_leg(w_lock, int(ts_1m_sec[m0]), fill_px, "partial_lock"))
                w_rem -= w_lock
                locked = True

        if mode == "trail" or mode == "combo":
            if use_i2_adaptive_trail and np.isfinite(q80_v) and q80_v > 0.05:
                d_new = max(0.8 * sig_k, float(cone_mult) * q80_v * sig_k)
                trail_dist = min(trail_dist, d_new) if trail_active else d_new
                trail_active = True
            if use_fp_edge and np.isfinite(edge_v) and edge_v < edge_thr:
                d_new = float(trail_sigma) * sig_k
                trail_dist = min(trail_dist, d_new) if trail_active else d_new
                trail_active = True
            if use_rw_broken and np.isfinite(rw_dir) and rw_dir < 0.0:
                d_new = float(trail_sigma) * sig_k
                trail_dist = min(trail_dist, d_new) if trail_active else d_new
                trail_active = True

    # Final window cur_sec -> ex_sec
    if trail_active and np.isfinite(trail_dist) and ex_sec > cur_sec:
        i0 = int(np.searchsorted(ts_1m_sec, cur_sec, side="left"))
        i1 = int(np.searchsorted(ts_1m_sec, ex_sec, side="left"))
        for m in range(i0, i1):
            if d_val == 1:
                stp_log = ext_log - trail_dist
                if ll_1m[m] <= stp_log:
                    fill_px = min(float(o_1m[m]), math.exp(stp_log))
                    legs.append(_emit_leg(w_rem, int(ts_1m_sec[m]) + 60, fill_px, "dyn_trail"))
                    return legs
                if lh_1m[m] > ext_log:
                    ext_log = float(lh_1m[m])
            else:
                stp_log = ext_log + trail_dist
                if lh_1m[m] >= stp_log:
                    fill_px = max(float(o_1m[m]), math.exp(stp_log))
                    legs.append(_emit_leg(w_rem, int(ts_1m_sec[m]) + 60, fill_px, "dyn_trail"))
                    return legs
                if ll_1m[m] < ext_log:
                    ext_log = float(ll_1m[m])

    legs.append(_emit_leg(w_rem, ex_sec, p_ex, "orig_rem" if locked else "orig"))
    return legs


def _aggregate_parent_stats(legs: list[dict[str, Any]], use_60bps: bool = False) -> dict[str, float]:
    """Aggregate sub-legs by parent_id so partial scale-out never distorts N, WR, or PF."""
    key = "net_ret_60" if use_60bps else "net_ret_40"
    by_pid: dict[int, float] = {}
    for x in legs:
        pid = int(x.get("parent_id", id(x)))
        by_pid[pid] = by_pid.get(pid, 0.0) + float(x[key])
    arr = np.array(list(by_pid.values()), dtype=float)
    wins = float(np.sum(arr[arr > 0.0]))
    loss = float(-np.sum(arr[arr <= 0.0]))
    pf = wins / loss if loss > 1e-12 else 999.0
    wr = 100.0 * float(np.mean(arr > 0.0)) if len(arr) > 0 else 0.0
    return {"n": int(len(arr)), "wr": wr, "pf": pf, "tot": 100.0 * float(np.sum(arr))}


def _eval_portfolio_1m_parent_safe(
    legs: list[dict[str, Any]],
    ts_1m_sec: np.ndarray,
    c_1m: np.ndarray,
    df_1d_index: pd.DatetimeIndex,
    i_b2_1m: int,
) -> dict[str, Any]:
    g = exp220._grid_stats(legs, ts_1m_sec, c_1m, df_1d_index, i_b2_1m)
    s40 = _aggregate_parent_stats(legs, use_60bps=False)
    s60 = _aggregate_parent_stats(legs, use_60bps=True)
    _, _, _, _, daily_g = exp171._build_1m_mtm_and_daily(legs, ts_1m_sec, c_1m, df_1d_index)
    pval = float(exp171._stationary_bootstrap_pvalue(daily_g.to_numpy(dtype=float))) if len(daily_g) >= 30 else 1.0
    b2_ts = pd.Timestamp(WF_DEV_BLOCKS[1][1], tz="UTC")
    b26_legs = [t for t in legs if pd.Timestamp(int(t["entry_sec"]), unit="s", tz="UTC") >= b2_ts]
    s_b26 = _aggregate_parent_stats(b26_legs, use_60bps=False)

    pos_blks = 0
    blk_tot: dict[str, float] = {}
    for bname, bs, be in WF_DEV_BLOCKS:
        t0_s = int(pd.Timestamp(bs, tz="UTC").timestamp())
        t1_s = int((pd.Timestamp(be, tz="UTC") + pd.Timedelta(hours=23, minutes=59)).timestamp())
        sub = [t for t in legs if t0_s <= int(t["entry_sec"]) <= t1_s]
        tot_b = 100.0 * sum(float(t["net_ret_40"]) for t in sub)
        blk_tot[bname[:2]] = round(tot_b, 2)
        if tot_b > 0.0:
            pos_blks += 1

    n_trail = len({int(x["parent_id"]) for x in legs if x.get("exit_tag") == "dyn_trail"})
    n_lock = len({int(x["parent_id"]) for x in legs if x.get("exit_tag") == "partial_lock"})
    return {
        "n": int(s40["n"]),
        "n_legs": int(len(legs)),
        "n_trailed": n_trail,
        "n_locked": n_lock,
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


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 20 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    v = float(spearmanr(x, y).statistic)
    return None if not np.isfinite(v) else round(v, 4)


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float | None:
    if len(y) < 20 or len(np.unique(y)) < 2:
        return None
    return round(float(roc_auc_score(y, s)), 4)


def main() -> None:
    t0_all = time.time()
    print("[1/7] Loading strictly sealed BTCUSD Dev Universe (< 2026-04-01) & CS-28 core...")
    df_1h, df_1m = exp171.load_sealed_wf_universe()
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)

    ts_1h = pd.DatetimeIndex(df_1h.index)
    ts_1h_close = exp171.to_unix_sec(ts_1h) + 3600
    blk_id = exp246._block_ids(ts_1h)
    n_1h = len(df_1h)

    cs28 = exp236.run_cs28_core(df_1h, df_1m, include_full_analysis=False)
    sr_lad = cs28["ladder"]
    df_1d_core = cs28["df_1d"]
    base_ctx = cs28["base_ctx"]
    ts_1m_sec = base_ctx["ts_1m_sec"]
    o_1m = base_ctx["o_1m"]
    lh_1m = base_ctx["lh_1m"]
    ll_1m = base_ctx["ll_1m"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    i_b2_1m = int(np.searchsorted(ts_1m_sec, int(pd.Timestamp(WF_DEV_BLOCKS[1][1], tz="UTC").timestamp()), side="left"))

    tr_c3 = cs28["trades"]["CS28_C3_Plus_FastS3Damp"]
    tr_p0 = cs28["trades"]["CS28_P2_Pure0_Lap12_Plus_FastS3Damp"]

    solve_ks = (3, 4, 5, 6, 7, 8, 9)
    eval_ks = solve_ks[:-1]  # (3,4,5,6,7,8)
    pair_ks = tuple(range(2, 13))
    H_max = 144

    print("[2/7] Computing Pure-ZLEMA ladder, pair kinematics, cascade, reach & BB/AFS/Stoch...")
    z_lad = compute_zlema_sr_ladder(df_1h, ladder=ZLEMA_ULTRA_LADDER)
    z_pair = compute_zlema_pair_ladder(z_lad, pair_ks=pair_ks)
    z_casc = {k: compute_zlema_cascade_state(z_pair, k) for k in range(2, 12)}
    z_reach = {k: compute_zlema_projected_reach_field(z_lad, k) for k in range(3, 10)}
    enh_by_k = {k: exp244.compute_enhanced_bb_afs_stoch_k(k, z_lad, z_pair, sr_lad) for k in solve_ks}
    X_vol = {k: exp246.build_even_vol_features(k, z_lad, z_pair, sr_lad, enh_by_k[k]) for k in eval_ks}
    lc, lh, ll = z_lad["lc"], z_lad["lh"], z_lad["ll"]

    print("[3/7] Fitting causal I2* cone models & symmetric two-sided S2-D 2.0:1 models (B2..B6, purge=144h)...")
    grid_ts = np.arange(2000, n_1h - H_max - 1, 12)
    n_g = len(grid_ts)
    blk_g = blk_id[grid_ts]
    purge_g = 12  # 144h

    inn_05_grid = {k: np.full(n_g, np.nan) for k in eval_ks}
    sig_grid = {k: z_lad["scales"][int(ZLEMA_ULTRA_LADDER[k])]["sigma"][grid_ts].astype(float) for k in eval_ks}
    rows_2s, ys_2s, blks_2s, ks_2s, gis_2s, ds_2s = [], [], [], [], [], []

    for gi, t in enumerate(grid_ts):
        ti = int(t)
        det = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, ti, horizon_max=H_max)
        Z_rwp = det["Z_rwp"]
        for j, k in enumerate(eval_ks):
            S_k = int(ZLEMA_ULTRA_LADDER[k])
            zk = z_lad["scales"][S_k]["z"]
            s_val = sig_grid[k][gi]
            if not (np.isfinite(s_val) and s_val > 1e-8 and np.isfinite(zk[ti])):
                continue
            h_p = min(H_max, max(4, int(round(0.5 * S_k))))
            inn_05_grid[k][gi] = (float(zk[ti + h_p]) - float(Z_rwp[j, h_p])) / s_val
            if blk_g[gi] < 1:
                continue
            rw_rm_os = float(det["rw_parent_room"][j])
            for d_tr in (1, -1):
                lbl = exp246._fp_barrier_label(lc, lh, ll, ti, h_p, d_tr, s_val, 2.0, 1.0)
                if lbl < 0:
                    continue
                r_al = extract_bp_feature_row_aligned(k, ti, d_tr, rw_rm_os, z_pair, z_casc, z_reach, sr_lad, enh_by_k[k])
                if all(np.isfinite(v) for v in r_al):
                    rows_2s.append(r_al); ys_2s.append(int(lbl)); blks_2s.append(int(blk_g[gi]))
                    ks_2s.append(k); gis_2s.append(gi); ds_2s.append(d_tr)

    X_2s = np.asarray(rows_2s, dtype=float)
    Y_2s = np.asarray(ys_2s, dtype=int)
    B_2s = np.asarray(blks_2s, dtype=int)
    K_2s = np.asarray(ks_2s, dtype=int)
    G_2s = np.asarray(gis_2s, dtype=int)

    # Expanding Purged WF I2* vol models (EXACT exp246 parity)
    vol_models_by_blk: dict[int, dict[int, tuple[StandardScaler, Ridge, float, float]]] = {}
    for b in range(2, 7):
        te_g = np.flatnonzero(blk_g == b)
        if len(te_g) == 0:
            continue
        tr_end_g = int(te_g[0]) - 1 - purge_g
        if tr_end_g < 100:
            continue
        tr_sl = np.arange(0, tr_end_g + 1)
        vol_models_by_blk[b] = {}
        for k in eval_ks:
            Xv = X_vol[k][grid_ts]
            ok_v = np.all(np.isfinite(Xv), axis=1)
            y_err = np.abs(inn_05_grid[k])
            m_tr = tr_sl[ok_v[tr_sl] & np.isfinite(y_err[tr_sl])]
            if len(m_tr) < 120:
                continue
            sc_v = StandardScaler()
            Xv_tr = sc_v.fit_transform(Xv[m_tr])
            reg_v = Ridge(alpha=500.0).fit(Xv_tr, np.log(y_err[m_tr] + 0.05))
            raw_tr = np.exp(np.clip(reg_v.predict(Xv_tr), -3.0, 2.0))
            cal_q80 = float(np.quantile(y_err[m_tr] / np.maximum(raw_tr, 1e-4), 0.80))
            base_q80 = float(np.quantile(y_err[m_tr], 0.80))
            vol_models_by_blk[b][k] = (sc_v, reg_v, cal_q80, base_q80)

    # Expanding Purged WF symmetric two-sided S2-D 2.0:1 models
    fp20_models_by_blk: dict[int, tuple[StandardScaler, LogisticRegression]] = {}
    oos_p_all, oos_y_all, oos_b_all, oos_k_all = [], [], [], []
    for b in range(2, 7):
        te_m = B_2s == b
        if not np.any(te_m):
            continue
        te0 = int(np.min(G_2s[te_m]))
        tr_m = (B_2s < b) & (G_2s <= te0 - purge_g)
        sc_f = StandardScaler()
        clf_f = LogisticRegression(C=0.25, max_iter=1000).fit(sc_f.fit_transform(X_2s[tr_m]), Y_2s[tr_m])
        fp20_models_by_blk[b] = (sc_f, clf_f)
        pr = clf_f.predict_proba(sc_f.transform(X_2s[te_m]))[:, 1]
        oos_p_all.append(pr); oos_y_all.append(Y_2s[te_m]); oos_b_all.append(B_2s[te_m]); oos_k_all.append(K_2s[te_m])

    op = np.concatenate(oos_p_all); oy = np.concatenate(oos_y_all); ob = np.concatenate(oos_b_all); ok_a = np.concatenate(oos_k_all)
    s2d_2s_summary = {
        "n_oos": int(len(oy)),
        "base_rate_pct": round(100.0 * float(np.mean(oy)), 2),
        "auroc_b26": _safe_auc(oy, op),
        "auroc_disc": _safe_auc(oy[ob <= 4], op[ob <= 4]),
        "auroc_conf": _safe_auc(oy[ob >= 5], op[ob >= 5]),
        "brier": round(float(brier_score_loss(oy, op)), 5),
        "per_scale_auroc": {str(k): _safe_auc(oy[ok_a == k], op[ok_a == k]) for k in eval_ks},
        "top_coefs_b6": sorted(
            [{"feature": fn, "std_coef": round(float(c), 4)} for fn, c in zip(ALIGNED_BP_FEAT_NAMES, fp20_models_by_blk[6][1].coef_[0])],
            key=lambda r: abs(r["std_coef"]), reverse=True,
        )[:10],
    }
    print(f"  Two-sided S2-D 2.0:1 OOS: n={s2d_2s_summary['n_oos']}, AUROC B2..B6={s2d_2s_summary['auroc_b26']} (Disc={s2d_2s_summary['auroc_disc']} / Conf={s2d_2s_summary['auroc_conf']})")

    # --- Strict Real-Data Invariants (Causality 0.0 + Log-Dual Symmetry < 1e-10 + 0 Mismatches) ---
    print("[4/7] Verifying real-data causality (0.0), log-dual symmetry (<1e-10) & 1m replay invariants...")
    t_inv = 25000
    t_sh = t_inv + 300
    det_ref = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, t_inv, horizon_max=H_max)
    r_ref_p = np.asarray(extract_bp_feature_row_aligned(6, t_inv, 1, float(det_ref["rw_parent_room"][solve_ks.index(6)]), z_pair, z_casc, z_reach, sr_lad, enh_by_k[6]), dtype=float)
    sc_i, clf_i = fp20_models_by_blk[6]
    p_ref_c = float(clf_i.predict_proba(sc_i.transform(r_ref_p[None, :]))[0, 1])

    # Causality shock after t_sh
    df_s = df_1h.iloc[: t_sh + 300].copy()
    df_s.iloc[t_sh:, :] *= 1.45
    z_lad_s = compute_zlema_sr_ladder(df_s, ladder=ZLEMA_ULTRA_LADDER)
    z_pair_s = compute_zlema_pair_ladder(z_lad_s, pair_ks=pair_ks)
    z_casc_s = {k: compute_zlema_cascade_state(z_pair_s, k) for k in range(2, 12)}
    z_reach_s = {k: compute_zlema_projected_reach_field(z_lad_s, k) for k in range(3, 10)}
    from src.scale_relative import compute_scale_ladder_state
    sr_lad_s = compute_scale_ladder_state(df_s, ladder=EXTENDED_CASCADE_LADDER, sigma_mode="covariant")
    enh_s6 = exp244.compute_enhanced_bb_afs_stoch_k(6, z_lad_s, z_pair_s, sr_lad_s)
    det_s = compute_rw_price_deterministic_ladder(z_lad_s, z_pair_s, solve_ks, t_inv, horizon_max=H_max)
    r_sh_p = np.asarray(extract_bp_feature_row_aligned(6, t_inv, 1, float(det_s["rw_parent_room"][solve_ks.index(6)]), z_pair_s, z_casc_s, z_reach_s, sr_lad_s, enh_s6), dtype=float)
    p_sh_c = float(clf_i.predict_proba(sc_i.transform(r_sh_p[None, :]))[0, 1])
    caus_err = max(float(np.max(np.abs(r_ref_p - r_sh_p))), abs(p_ref_c - p_sh_c))

    # Log-dual symmetry: compare (df_1h, d=+1) vs (invert_ohlc_log_dual(df_1h), d=-1)
    p0 = float(df_1h["close"].iloc[0]); lp0 = math.log(p0)
    df_d = invert_ohlc_log_dual(df_1h.iloc[: t_sh + 300], p0=p0)
    z_lad_d = compute_zlema_sr_ladder(df_d, ladder=ZLEMA_ULTRA_LADDER)
    z_pair_d = compute_zlema_pair_ladder(z_lad_d, pair_ks=pair_ks)
    z_casc_d = {k: compute_zlema_cascade_state(z_pair_d, k) for k in range(2, 12)}
    z_reach_d = {k: compute_zlema_projected_reach_field(z_lad_d, k) for k in range(3, 10)}
    sr_lad_d = compute_scale_ladder_state(df_d, ladder=EXTENDED_CASCADE_LADDER, sigma_mode="covariant")
    enh_d6 = exp244.compute_enhanced_bb_afs_stoch_k(6, z_lad_d, z_pair_d, sr_lad_d)
    det_d = compute_rw_price_deterministic_ladder(z_lad_d, z_pair_d, solve_ks, t_inv, horizon_max=H_max)
    r_dl_m = np.asarray(extract_bp_feature_row_aligned(6, t_inv, -1, float(det_d["rw_parent_room"][solve_ks.index(6)]), z_pair_d, z_casc_d, z_reach_d, sr_lad_d, enh_d6), dtype=float)
    p_dl_c = float(clf_i.predict_proba(sc_i.transform(r_dl_m[None, :]))[0, 1])
    dual_feat_err = float(np.max(np.abs(r_ref_p - r_dl_m)))
    dual_prob_err = abs(p_ref_c - p_dl_c)

    # 1m replay dual symmetry test on a real trade slice
    t_orig_s = int(ts_1h_close[t_inv])
    t_end_s = int(ts_1h_close[t_inv + 60])
    m_sl = (ts_1m_sec >= t_orig_s) & (ts_1m_sec <= t_end_s + 60)
    ts_m_s = ts_1m_sec[m_sl]
    o_m_s, lh_m_s, ll_m_s = o_1m[m_sl], lh_1m[m_sl], ll_1m[m_sl]
    o_m_d = np.exp(2.0 * lp0 - np.log(o_m_s))
    lh_m_d = 2.0 * lp0 - ll_m_s
    ll_m_d = 2.0 * lp0 - lh_m_s
    p_ent_s, p_ex_s = float(o_m_s[0]), float(o_m_s[-1])
    p_ent_d, p_ex_d = math.exp(2.0 * lp0 - math.log(p_ent_s)), math.exp(2.0 * lp0 - math.log(p_ex_s))
    syn_tr_l = {"entry_sec": t_orig_s, "exit_sec": t_end_s, "side": "long", "p_ent": p_ent_s, "p_ex": p_ex_s, "weight": 1.0, "gross_ret": (p_ex_s - p_ent_s) / p_ent_s, "net_ret_40": 0.0, "net_ret_60": 0.0}
    syn_tr_s = {"entry_sec": t_orig_s, "exit_sec": t_end_s, "side": "short", "p_ent": p_ent_d, "p_ex": p_ex_d, "weight": 1.0, "gross_ret": (p_ent_d - p_ex_d) / p_ent_d, "net_ret_40": 0.0, "net_ret_60": 0.0}
    sn_syn = [{"h_close_sec": int(ts_1h_close[t_inv + j]), "sigma_k": 0.015, "unr_sigma": 2.0, "net_fp_edge": -0.20, "i2_cone_ratio": 1.35, "q80_s2c": 0.50, "rw_room_dir": -0.10, "z_in_bb_dir": 0.65, "stoch_slp_dir": -0.05} for j in (4, 16, 32)]
    l_rep = replay_trade_1m_dynamic_exit(syn_tr_l, 0, sn_syn, ts_m_s, o_m_s, lh_m_s, ll_m_s, mode="combo", use_fp_edge=True, lock_frac=0.35, trail_sigma=1.25)
    s_rep = replay_trade_1m_dynamic_exit(syn_tr_s, 0, sn_syn, ts_m_s, o_m_d, lh_m_d, ll_m_d, mode="combo", use_fp_edge=True, lock_frac=0.35, trail_sigma=1.25)
    dual_replay_mm = int(len(l_rep) != len(s_rep) or any(int(a["exit_sec"]) != int(b["exit_sec"]) or a["exit_tag"] != b["exit_tag"] for a, b in zip(l_rep, s_rep)))
    dual_replay_log_err = max(
        abs((math.log(a["p_ex"]) - math.log(p_ent_s)) + (math.log(b["p_ex"]) - math.log(p_ent_d)))
        for a, b in zip(l_rep, s_rep)
    ) if dual_replay_mm == 0 else 999.0

    invariants = {
        "causality_max_diff": caus_err,
        "dual_aligned_feat_max_err": dual_feat_err,
        "dual_aligned_prob_max_err": dual_prob_err,
        "dual_replay_log_err": float(dual_replay_log_err),
        "dual_replay_discrete_mismatches": dual_replay_mm,
        "all_passed": (caus_err == 0.0) and (max(dual_feat_err, dual_prob_err, dual_replay_log_err) < 1e-10) and (dual_replay_mm == 0),
    }
    print(f"  Invariants: {invariants}")
    assert invariants["all_passed"], f"Invariant failure: {invariants}"

    # --- Build Exact CS-33 Entry Weights (F6 + I2* Inverse Cone) & In-Trade Hourly Snapshots ---
    print("[5/7] Building exact CS33_G6 / CS32_F6 / Pure0_F6 books & causal in-trade snapshots...")
    det_bar_cache: dict[int, dict[str, Any]] = {}

    def _get_det(ti: int) -> dict[str, Any]:
        if ti not in det_bar_cache:
            det_bar_cache[ti] = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, ti, horizon_max=H_max)
        return det_bar_cache[ti]

    def _prepare_book_and_snaps(tr_list: list[dict[str, Any]], use_f6: bool, use_i2_size: bool) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
        out_trades: list[dict[str, Any]] = []
        snaps_by_pid: dict[int, list[dict[str, Any]]] = {}
        for pid, t in enumerate(tr_list):
            es = int(t["entry_sec"])
            ex_s = int(t["exit_sec"])
            ii_en = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
            d_val = 1 if t["side"] == "long" else -1
            is_r3 = str(t.get("reason", "")).startswith("R3:")
            k_slv = 5 if is_r3 else 7
            S_k = int(ZLEMA_ULTRA_LADDER[k_slv])
            b_en = int(blk_id[ii_en]) if ii_en >= 0 else 1

            # Entry overlay weights (EXACT exp246 CS-33 parity)
            mult = 1.0
            if use_f6 and ii_en >= 0:
                zib = float(d_val * enh_by_k[k_slv]["enh_z_in_bb_raw"][ii_en])
                ssl = float(d_val * enh_by_k[k_slv]["enh_stoch_slope_raw"][ii_en])
                if np.isfinite(zib) and zib > 0.50 and np.isfinite(ssl) and ssl < 0.0:
                    mult *= 0.65
            if use_i2_size and ii_en >= 400 and int(z_pair[k_slv]["order_sign"][ii_en]) != 0 and b_en >= 2 and b_en in vol_models_by_blk and k_slv in vol_models_by_blk[b_en]:
                xv_row = X_vol[k_slv][ii_en]
                if np.all(np.isfinite(xv_row)):
                    sc_v, reg_v, cal_q80, base_q80 = vol_models_by_blk[b_en][k_slv]
                    q_hat = float(np.exp(np.clip(reg_v.predict(sc_v.transform(xv_row[None, :]))[0], -3.0, 2.0))) * cal_q80
                    rat = q_hat / max(base_q80, 1e-6)
                    if rat > 0.1:
                        mult *= float(np.clip(1.0 / rat, 0.75, 1.25))
            w_new = float(t["weight"]) * mult
            raw_r = float(t["gross_ret"])
            tr_new = {
                **t, "parent_id": pid, "weight": w_new,
                "net_ret_40": float(raw_r - FEE_40) * w_new,
                "net_ret_60": float(raw_r - FEE_60) * w_new,
                "exit_tag": "orig",
            }
            out_trades.append(tr_new)

            # In-trade closed 1H bar snapshots strictly inside [es, ex_s)
            i_start = int(np.searchsorted(ts_1h_close, es, side="left"))
            i_end = int(np.searchsorted(ts_1h_close, ex_s, side="left"))
            lp_ent = math.log(max(float(t["p_ent"]), 1e-12))
            p_ex_f = float(t["p_ex"])
            lp_ex = math.log(max(p_ex_f, 1e-12))
            sn_list: list[dict[str, Any]] = []
            j_slv = solve_ks.index(k_slv)
            zk_sig = z_lad["scales"][S_k]["sigma"]
            for h in range(i_start, i_end):
                sig_h = float(zk_sig[h])
                if not (np.isfinite(sig_h) and sig_h > 1e-8):
                    continue
                b_h = int(blk_id[h])
                unr_sig = float(d_val) * (float(lc[h]) - lp_ent) / sig_h
                rem_ret_log = float(d_val) * (lp_ex - float(lc[h]))
                zinbb = float(d_val) * float(enh_by_k[k_slv]["enh_z_in_bb_raw"][h])
                stslp = float(d_val) * float(enh_by_k[k_slv]["enh_stoch_slope_raw"][h])
                os_h = int(z_pair[k_slv]["order_sign"][h])
                rw_room_dir = float("nan")
                p_cont = float("nan"); p_adv = float("nan"); net_edge = float("nan")
                q80_s2c = float("nan"); i2_rat = float("nan")

                if h >= 400:
                    det_h = _get_det(h)
                    rw_rm_os = float(det_h["rw_parent_room"][j_slv])
                    rw_room_dir = float(d_val * os_h) * rw_rm_os
                    # Strictly OOS B2..B6 learned predictions (B1 stays NaN!)
                    if b_h >= 2 and b_h in fp20_models_by_blk:
                        sc_f, clf_f = fp20_models_by_blk[b_h]
                        r_c = extract_bp_feature_row_aligned(k_slv, h, d_val, rw_rm_os, z_pair, z_casc, z_reach, sr_lad, enh_by_k[k_slv])
                        r_a = extract_bp_feature_row_aligned(k_slv, h, -d_val, rw_rm_os, z_pair, z_casc, z_reach, sr_lad, enh_by_k[k_slv])
                        if all(np.isfinite(v) for v in r_c) and all(np.isfinite(v) for v in r_a):
                            X_pair = np.vstack([r_c, r_a])
                            probs = clf_f.predict_proba(sc_f.transform(X_pair))[:, 1]
                            p_cont = float(probs[0]); p_adv = float(probs[1]); net_edge = p_cont - p_adv
                    if b_h >= 2 and b_h in vol_models_by_blk and k_slv in vol_models_by_blk[b_h]:
                        xv_r = X_vol[k_slv][h]
                        if np.all(np.isfinite(xv_r)):
                            sc_v, reg_v, cal_q80, base_q80 = vol_models_by_blk[b_h][k_slv]
                            q80_s2c = float(np.exp(np.clip(reg_v.predict(sc_v.transform(xv_r[None, :]))[0], -3.0, 2.0))) * cal_q80
                            i2_rat = q80_s2c / max(base_q80, 1e-6)

                sn_list.append({
                    "h_idx": h, "h_close_sec": int(ts_1h_close[h]), "blk": b_h, "k_slv": k_slv,
                    "sigma_k": sig_h, "unr_sigma": unr_sig, "rem_ret_log": rem_ret_log,
                    "rw_room_dir": rw_room_dir, "p_cont": p_cont, "p_adverse": p_adv, "net_fp_edge": net_edge,
                    "q80_s2c": q80_s2c, "i2_cone_ratio": i2_rat,
                    "z_in_bb_dir": zinbb, "stoch_slp_dir": stslp,
                })
            snaps_by_pid[pid] = sn_list
        return out_trades, snaps_by_pid

    tb_f6, snaps_c3 = _prepare_book_and_snaps(tr_c3, use_f6=True, use_i2_size=False)
    tb_g6, _ = _prepare_book_and_snaps(tr_c3, use_f6=True, use_i2_size=True)
    tb_p0_f6, snaps_p0 = _prepare_book_and_snaps(tr_p0, use_f6=True, use_i2_size=False)

    # Exact CS-33 Parity Check
    eval_g6_base = _eval_portfolio_1m_parent_safe(tb_g6, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    eval_f6_base = _eval_portfolio_1m_parent_safe(tb_f6, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    eval_p0_base = _eval_portfolio_1m_parent_safe(tb_p0_f6, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    print(f"  Parity G6: PF40={eval_g6_base['pf40']} Tot40={eval_g6_base['tot40']}% DD={eval_g6_base['mdd_1m']}% B26Cal={eval_g6_base['b26_calmar']}")
    assert abs(eval_g6_base["pf40"] - 3.91) <= 0.02 and abs(eval_g6_base["tot40"] - 152.47) <= 0.15, f"Parity mismatch: {eval_g6_base}"

    # --- H1: In-Trade Remaining-Outcome Diagnostic (every 4th open hour, B2..B6) ---
    print("[6/7] Running H1 (In-Trade Diagnostic), H2 (Dynamic Exit X0..X7) & H3 (4x4 Plateau + Pure0)...")
    diag_rows = []
    for pid, sn_list in snaps_c3.items():
        for idx_s, s in enumerate(sn_list):
            if (idx_s % 4) != 0 or s["blk"] < 2:
                continue
            diag_rows.append(s)
    df_diag = pd.DataFrame(diag_rows)
    h1_sensor_table = []
    sensor_cols = [
        ("net_fp_edge", "S2-D 2:1 純エッジ (P順 - P逆)"),
        ("p_cont", "S2-D 2:1 継続確率 P(+2σ先達)"),
        ("p_adverse", "S2-D 2:1 逆行確率 P(-2σ先達)"),
        ("rw_room_dir", "決定論 RW_Price_Room (保有方向)"),
        ("i2_cone_ratio", "因果 I2* 到達コーン拡大倍率"),
        ("z_in_bb_dir", "BB内ZLEMA過伸長 (保有方向)"),
        ("stoch_slp_dir", "Stoch_d 傾き (保有方向)"),
    ]
    for col, lbl in sensor_cols:
        sub_all = df_diag[[col, "rem_ret_log", "blk", "unr_sigma"]].dropna()
        sub_prof = sub_all[sub_all["unr_sigma"] >= 1.5]
        sub_und = sub_all[sub_all["unr_sigma"] < 1.5]
        def _stats(dsub: pd.DataFrame) -> dict[str, Any]:
            x = dsub[col].to_numpy(float); y = dsub["rem_ret_log"].to_numpy(float)
            yb = (y > 0.0).astype(int)
            q_spread = None
            if len(x) >= 50:
                qs = pd.qcut(pd.Series(x).rank(method="first"), 5, labels=False).to_numpy()
                q_spread = round(100.0 * (float(np.mean(y[qs == 4])) - float(np.mean(y[qs == 0]))), 2)
            return {
                "n": int(len(x)),
                "ic": _safe_spearman(x, y),
                "auc_rem_pos": _safe_auc(yb, x),
                "q5_minus_q1_pct": q_spread,
            }
        h1_sensor_table.append({
            "feature": col, "label": lbl,
            "all_b26": _stats(sub_all),
            "disc_b24": _stats(sub_all[sub_all["blk"] <= 4]),
            "conf_b56": _stats(sub_all[sub_all["blk"] >= 5]),
            "in_profit_b26": _stats(sub_prof),
            "in_profit_disc": _stats(sub_prof[sub_prof["blk"] <= 4]),
            "in_profit_conf": _stats(sub_prof[sub_prof["blk"] >= 5]),
            "underwater_b26": _stats(sub_und),
        })

    # --- H2: Dynamic Exit Replay Variants X0..X7 on CS33_G6 ---
    def _run_variant(tb: list[dict[str, Any]], snaps: dict[int, list[dict[str, Any]]], **kw) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        legs: list[dict[str, Any]] = []
        for t in tb:
            pid = int(t["parent_id"])
            legs.extend(replay_trade_1m_dynamic_exit(t, pid, snaps[pid], ts_1m_sec, o_1m, lh_1m, ll_1m, **kw))
        return legs, _eval_portfolio_1m_parent_safe(legs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)

    variant_specs: dict[str, dict[str, Any]] = {
        "CS34_X0_UnderwaterCut_Ctrl": dict(mode="trail", unr_gate=-99.0, edge_thr=-0.05, trail_sigma=1.25, use_fp_edge=True),
        "CS34_X1_FP20_ProfitTrail": dict(mode="trail", unr_gate=1.5, edge_thr=-0.05, trail_sigma=1.25, use_fp_edge=True),
        "CS34_X2_FP20_PartialLock": dict(mode="lock", unr_gate=1.5, edge_thr=-0.05, lock_frac=0.35, use_fp_edge=True),
        "CS34_X3_I2Cone_AdaptTrail": dict(mode="trail", unr_gate=2.0, cone_mult=2.0, use_i2_adaptive_trail=True),
        "CS34_X4_I2Cone_BlowoffLock": dict(mode="lock", unr_gate=2.0, i2_ratio_thr=1.25, lock_frac=0.35, use_i2_blowoff=True),
        "CS34_X5_RWWall_BrokenLock": dict(mode="lock", unr_gate=1.5, lock_frac=0.35, use_rw_broken=True),
        "CS34_X5b_RWWall_BrokenTrail": dict(mode="trail", unr_gate=1.5, trail_sigma=1.25, use_rw_broken=True),
        "CS34_X6_InTrade_F6_Lock": dict(mode="lock", unr_gate=1.5, lock_frac=0.35, use_f6_intrade=True),
        "CS34_X7_Combo_FP20_Plus_I2": dict(mode="combo", unr_gate=1.75, edge_thr=-0.05, i2_ratio_thr=1.25, cone_mult=2.2, lock_frac=0.35, trail_sigma=1.5, use_fp_edge=True, use_i2_blowoff=True, use_i2_adaptive_trail=True),
    }

    h2_results: dict[str, Any] = {
        "CS33_G6_Baseline": eval_g6_base,
        "CS32_F6_Baseline": eval_f6_base,
    }
    legs_by_name: dict[str, list[dict[str, Any]]] = {"CS33_G6_Baseline": tb_g6}
    for vn, kw in variant_specs.items():
        lgs, res = _run_variant(tb_g6, snaps_c3, **kw)
        h2_results[vn] = res
        legs_by_name[vn] = lgs
        print(f"  {vn:28s}: PF={res['pf40']:.2f} Tot={res['tot40']:+.2f}% DD={res['mdd_1m']:.2f}% Cal={res['calmar']:.2f} B26Cal={res['b26_calmar']:.2f} Blk={res['pos_blocks_of_6']}/6 (L={res['n_locked']}, T={res['n_trailed']})")

    # --- H3: 4x4 Sensitivity Plateau (S2-D 2:1 Partial Lock: unr_gate x edge_thr) + Pure0 Transfer ---
    unr_grid = (1.0, 1.5, 2.0, 2.5)
    edge_grid = (-0.10, -0.05, 0.00, 0.05)
    plateau_fp_lock = []
    beat_pf, beat_cal, beat_b26, beat_both, all6_ok = 0, 0, 0, 0, 0
    for ug in unr_grid:
        for et in edge_grid:
            _, res = _run_variant(tb_g6, snaps_c3, mode="lock", unr_gate=ug, edge_thr=et, lock_frac=0.35, use_fp_edge=True)
            b_pf = res["pf40"] > eval_g6_base["pf40"]
            b_fc = res["calmar"] > eval_g6_base["calmar"]
            b_bc = res["b26_calmar"] > eval_g6_base["b26_calmar"]
            b_6 = res["pos_blocks_of_6"] == 6
            beat_pf += int(b_pf); beat_cal += int(b_fc); beat_b26 += int(b_bc)
            beat_both += int(b_fc and b_bc and b_6); all6_ok += int(b_6)
            plateau_fp_lock.append({
                "unr_gate": ug, "edge_thr": et,
                "pf40": res["pf40"], "tot40": res["tot40"], "mdd_1m": res["mdd_1m"],
                "calmar": res["calmar"], "b26_calmar": res["b26_calmar"],
                "pos_blocks_of_6": res["pos_blocks_of_6"], "n_locked": res["n_locked"],
            })

    # Secondary 4x4 plateau for I2* Blowoff Partial Lock (unr_gate x i2_ratio_thr)
    i2_thr_grid = (1.10, 1.20, 1.30, 1.40)
    plateau_i2_lock = []
    i2_beat_both = 0
    for ug in unr_grid:
        for it in i2_thr_grid:
            _, res = _run_variant(tb_g6, snaps_c3, mode="lock", unr_gate=ug, i2_ratio_thr=it, lock_frac=0.35, use_i2_blowoff=True)
            if res["calmar"] > eval_g6_base["calmar"] and res["b26_calmar"] > eval_g6_base["b26_calmar"] and res["pos_blocks_of_6"] == 6:
                i2_beat_both += 1
            plateau_i2_lock.append({
                "unr_gate": ug, "i2_ratio_thr": it,
                "pf40": res["pf40"], "tot40": res["tot40"], "mdd_1m": res["mdd_1m"],
                "calmar": res["calmar"], "b26_calmar": res["b26_calmar"],
                "pos_blocks_of_6": res["pos_blocks_of_6"], "n_locked": res["n_locked"],
            })

    # Pure0 (CS32_Pure0_F6) transfer check
    pure0_results: dict[str, Any] = {"CS32_Pure0_F6_Baseline": eval_p0_base}
    for vn in ("CS34_X1_FP20_ProfitTrail", "CS34_X2_FP20_PartialLock", "CS34_X3_I2Cone_AdaptTrail",
               "CS34_X4_I2Cone_BlowoffLock", "CS34_X5_RWWall_BrokenLock", "CS34_X6_InTrade_F6_Lock", "CS34_X7_Combo_FP20_Plus_I2"):
        _, res = _run_variant(tb_p0_f6, snaps_p0, **variant_specs[vn])
        pure0_results[f"P0_{vn}"] = res

    metrics = {
        "experiment": "248-cs34-in-trade-dynamic-exit-s2d-i2-cone",
        "issue": 248,
        "runtime_sec": round(time.time() - t0_all, 1),
        "dev_universe": f"{df_1h.index[0]} .. {df_1h.index[-1]}",
        "holdout_sealed": True,
        "invariants": invariants,
        "two_sided_s2d_2to1": s2d_2s_summary,
        "H1_in_trade_sensor_diagnostic": h1_sensor_table,
        "H2_dynamic_exit_portfolios": h2_results,
        "H3_plateaus_and_pure0": {
            "fp20_lock_4x4_summary": {
                "beats_pf": f"{beat_pf}/16",
                "beats_full_calmar": f"{beat_cal}/16",
                "beats_b26_calmar": f"{beat_b26}/16",
                "beats_both_and_6of6": f"{beat_both}/16",
                "all_6of6": f"{all6_ok}/16",
            },
            "fp20_lock_4x4_cells": plateau_fp_lock,
            "i2_blowoff_lock_4x4_beats_both_and_6of6": f"{i2_beat_both}/16",
            "i2_blowoff_lock_4x4_cells": plateau_i2_lock,
            "pure0_transfer": pure0_results,
        },
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(_clean_json(metrics), indent=2, ensure_ascii=False), encoding="utf-8")

    # ==========================================================================
    # [7/7] GENERATE 4 PUBLICATION-GRADE PLOTS
    # ==========================================================================
    print("[7/7] Generating 4 CS-34 plots...")

    # --- Plot 1: H1 In-Trade Sensor Diagnostic (Disc vs Conf IC + In-Profit Q5-Q1) ---
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig1.subplots_adjust(left=0.20, right=0.97, top=0.84, bottom=0.14, wspace=0.26)
    fig1.suptitle("CS-34 H1: 保有中残余リターンに対する各センサーの予測力（B2–B6 / 4時間間隔サンプル）", fontsize=12.8, fontweight="bold", y=0.955)
    fig1.text(0.5, 0.90, "利益圏 (unr_sigma >= 1.5) と全保有時間帯での OOS Spearman IC および Q5 − Q1 残余リターン差", ha="center", fontsize=9.0, color="#424949")

    lbls_1 = [r["label"] for r in h1_sensor_table][::-1]
    ic_disc = [r["in_profit_disc"]["ic"] or 0.0 for r in h1_sensor_table][::-1]
    ic_conf = [r["in_profit_conf"]["ic"] or 0.0 for r in h1_sensor_table][::-1]
    y1 = np.arange(len(lbls_1))
    ax1.barh(y1 + 0.19, ic_disc, height=0.35, color="#2e86c1", label="利益圏 Disc (B2–B4)")
    ax1.barh(y1 - 0.19, ic_conf, height=0.35, color="#e67e22", label="利益圏 Conf (B5–B6)")
    ax1.axvline(0.0, color="#17202a", linewidth=1.0)
    for yi, vd, vc in zip(y1, ic_disc, ic_conf):
        ax1.text(vd + (0.004 if vd >= 0 else -0.004), yi + 0.19, f"{vd:+.3f}", va="center", ha="left" if vd >= 0 else "right", fontsize=7.2, color="#1b4f72")
        ax1.text(vc + (0.004 if vc >= 0 else -0.004), yi - 0.19, f"{vc:+.3f}", va="center", ha="left" if vc >= 0 else "right", fontsize=7.2, color="#a04000")
    ax1.set_yticks(y1); ax1.set_yticklabels(lbls_1, fontsize=8.0)
    ax1.set_xlim(-0.245, 0.225)
    ax1.set_xlabel("Spearman IC (残余対数リターン)", fontsize=8.4)
    ax1.set_title("A. 利益圏 (unr_sigma >= 1.5) OOS IC 時代一貫性", loc="left", fontsize=9.8, fontweight="bold")
    ax1.grid(True, axis="x", linestyle=":", alpha=0.45); ax1.legend(loc="best", fontsize=7.6)

    q_prof = [r["in_profit_b26"]["q5_minus_q1_pct"] or 0.0 for r in h1_sensor_table][::-1]
    q_und = [r["underwater_b26"]["q5_minus_q1_pct"] or 0.0 for r in h1_sensor_table][::-1]
    ax2.barh(y1 + 0.19, q_prof, height=0.35, color="#1e8449", label="利益圏 (unr >= 1.5σ)")
    ax2.barh(y1 - 0.19, q_und, height=0.35, color="#95a5a6", label="初期/含み損 (unr < 1.5σ)")
    ax2.axvline(0.0, color="#17202a", linewidth=1.0)
    for yi, vp, vu in zip(y1, q_prof, q_und):
        ax2.text(vp + (0.08 if vp >= 0 else -0.08), yi + 0.19, f"{vp:+.2f}%", va="center", ha="left" if vp >= 0 else "right", fontsize=7.2, color="#145a32")
        ax2.text(vu + (0.08 if vu >= 0 else -0.08), yi - 0.19, f"{vu:+.2f}%", va="center", ha="left" if vu >= 0 else "right", fontsize=7.2, color="#424949")
    ax2.set_yticks(y1); ax2.set_yticklabels([""] * len(lbls_1))
    ax2.set_xlabel("Q5 − Q1 残余リターン差 (%)", fontsize=8.4)
    ax2.set_title("B. 利益圏 vs 含み損・初期の Q5−Q1 分離幅 (B2–B6)", loc="left", fontsize=9.8, fontweight="bold")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.45); ax2.legend(loc="best", fontsize=7.6)
    fig1.savefig(PLOTS_DIR / "obs_cs34_h1_in_trade_sensor_giveback_audit.png", dpi=145)
    plt.close(fig1)

    # --- Plot 2: Real-Chart Trade Exit Anatomy (Best Saved Case vs Early-Cut Case on X2 / X4) ---
    # Compare parent-level PnL delta for CS34_X2_FP20_PartialLock vs CS33_G6_Baseline
    def _parent_pnl_map(legs: list[dict[str, Any]]) -> dict[int, float]:
        mp: dict[int, float] = {}
        for x in legs:
            pid = int(x["parent_id"])
            mp[pid] = mp.get(pid, 0.0) + float(x["net_ret_40"])
        return mp

    pnl_base = _parent_pnl_map(tb_g6)
    pnl_x2 = _parent_pnl_map(legs_by_name["CS34_X2_FP20_PartialLock"])
    deltas_x2 = sorted([(pnl_x2[p] - pnl_base[p], p) for p in pnl_base if abs(pnl_x2[p] - pnl_base[p]) > 1e-5])
    pick_save_pid = deltas_x2[-1][1] if deltas_x2 else 0
    pick_miss_pid = deltas_x2[0][1] if deltas_x2 else 1

    fig2, axes2 = plt.subplots(2, 2, figsize=(15.6, 9.8), gridspec_kw={"height_ratios": [2.4, 1.0], "hspace": 0.14, "wspace": 0.20})
    fig2.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.08)
    fig2.suptitle("CS-34 H2: 実トレード動的利確（CS34_X2_FP20_PartialLock）の解剖（利益防衛成功 vs 機会損失）", fontsize=12.6, fontweight="bold", y=0.95)
    fig2.text(0.5, 0.905, "保有中の S2-D 2.0:1 純エッジ (P順 − P逆) が -0.05 を下回った利益圏で 35% 部分利確した場合の実チャート検証", ha="center", fontsize=9.0, color="#424949")

    for col_i, (pid, tag, tcol) in enumerate([
        (pick_save_pid, "A. 最大利益防衛ケース (Giveback 回避)", "#1e8449"),
        (pick_miss_pid, "B. 最大機会損失ケース (早期部分利確)", "#c0392b"),
    ]):
        ax_p = axes2[0, col_i]; ax_e = axes2[1, col_i]
        t_b = tb_g6[pid]
        sn_l = snaps_c3[pid]
        lgs_t = [x for x in legs_by_name["CS34_X2_FP20_PartialLock"] if int(x["parent_id"]) == pid]
        lock_leg = next((x for x in lgs_t if x.get("exit_tag") == "partial_lock"), None)
        i0 = max(0, int(np.searchsorted(ts_1h_close, int(t_b["entry_sec"]), side="left")) - 24)
        i1 = min(n_1h, int(np.searchsorted(ts_1h_close, int(t_b["exit_sec"]), side="left")) + 24)
        xs_t = np.arange(i0, i1)
        c_arr = df_1h["close"].to_numpy(float)
        S_slv = int(ZLEMA_ULTRA_LADDER[5 if str(t_b.get("reason", "")).startswith("R3:") else 7])
        S_p1 = int(ZLEMA_ULTRA_LADDER[(5 if str(t_b.get("reason", "")).startswith("R3:") else 7) + 1])
        ax_p.plot(xs_t, c_arr[i0:i1], color="#2c3e50", linewidth=1.25, label="BTCUSD 終値")
        ax_p.plot(xs_t, np.exp(z_lad["scales"][S_slv]["z"][i0:i1]), color="#2e86c1", linewidth=1.2, label=f"Z_{S_slv}h")
        ax_p.plot(xs_t, np.exp(z_lad["scales"][S_p1]["z"][i0:i1]), color="#d35400", linewidth=1.1, linestyle="--", label=f"Z_{S_p1}h")
        en_i = int(np.searchsorted(ts_1h_close, int(t_b["entry_sec"]), side="right")) - 1
        ex_i = int(np.searchsorted(ts_1h_close, int(t_b["exit_sec"]), side="right")) - 1
        ax_p.scatter([en_i], [float(t_b["p_ent"])], color="#f39c12", s=85, marker="^" if t_b["side"] == "long" else "v", edgecolor="#17202a", zorder=6, label="Entry")
        ax_p.scatter([ex_i], [float(t_b["p_ex"])], color="#566573", s=75, marker="o", edgecolor="#17202a", zorder=6, label="Orig Exit")
        if lock_leg is not None:
            lk_i = int(np.searchsorted(ts_1h_close, int(lock_leg["exit_sec"]), side="right")) - 1
            ax_p.scatter([lk_i], [float(lock_leg["p_ex"])], color=tcol, s=110, marker="s", edgecolor="#17202a", zorder=7, label="35% 部分利確")
            ax_p.axvline(lk_i, color=tcol, linestyle="--", linewidth=1.1, alpha=0.8)
            ax_e.axvline(lk_i, color=tcol, linestyle="--", linewidth=1.1, alpha=0.8)
        dlt_pct = 100.0 * (pnl_x2[pid] - pnl_base[pid])
        ax_p.set_title(f"{tag}\n{df_1h.index[en_i].strftime('%Y-%m-%d')} {t_b['side'].upper()} | 損益差: {dlt_pct:+.2f}%", loc="left", fontsize=9.2, fontweight="bold", color=tcol)
        ax_p.set_ylabel("BTCUSD (USD)", fontsize=8.0)
        ax_p.grid(True, linestyle=":", alpha=0.4); ax_p.legend(loc="best", fontsize=7.0, ncol=2)
        plt.setp(ax_p.get_xticklabels(), visible=False)

        hx = [int(s["h_idx"]) for s in sn_l if np.isfinite(s["net_fp_edge"])]
        hy = [float(s["net_fp_edge"]) for s in sn_l if np.isfinite(s["net_fp_edge"])]
        if hx:
            ax_e.plot(hx, hy, color="#2e86c1", linewidth=1.4, label="S2-D 2:1 純エッジ (P順−P逆)")
        ax_e.axhline(-0.05, color="#c0392b", linestyle="--", linewidth=1.0, label="閾値 -0.05")
        ax_e.axhline(0.0, color="#7f8c8d", linestyle=":", linewidth=0.9)
        ax_e.set_xlim(i0, i1)
        tk = np.linspace(i0, i1 - 1, 6, dtype=int)
        ax_e.set_xticks(tk); ax_e.set_xticklabels([df_1h.index[int(j)].strftime("%m/%d") for j in tk], fontsize=7.5)
        ax_e.set_ylabel("FP純エッジ", fontsize=7.9); ax_e.grid(True, linestyle=":", alpha=0.4)
        ax_e.legend(loc="best", fontsize=6.9)
    fig2.savefig(PLOTS_DIR / "obs_cs34_h2_real_trade_exit_anatomy.png", dpi=145)
    plt.close(fig2)

    # --- Plot 3: H2 Portfolio Scorecard & Pure0 Transfer ---
    fig3, (axp1, axp2) = plt.subplots(1, 2, figsize=(15.8, 6.4), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig3.subplots_adjust(left=0.14, right=0.97, top=0.83, bottom=0.14, wspace=0.25)
    fig3.suptitle("CS-34 H2/H3: 動的イグジット変種 1m MTM スコアカード & ブロック別/Pure0 転移比較", fontsize=12.6, fontweight="bold", y=0.955)
    fig3.text(0.5, 0.90, "CS33_G6 基準（PF 3.91 / Tot +152.5% / DD -22.6% / Cal 6.74 / B26Cal 5.74）に対する各動的撤退・部分利確の比較（40bps控除）", ha="center", fontsize=8.8, color="#424949")

    ord_names = [
        "CS33_G6_Baseline", "CS34_X0_UnderwaterCut_Ctrl", "CS34_X1_FP20_ProfitTrail",
        "CS34_X2_FP20_PartialLock", "CS34_X3_I2Cone_AdaptTrail", "CS34_X4_I2Cone_BlowoffLock",
        "CS34_X5_RWWall_BrokenLock", "CS34_X5b_RWWall_BrokenTrail", "CS34_X6_InTrade_F6_Lock", "CS34_X7_Combo_FP20_Plus_I2",
    ]
    short_n = [
        "G6 基準", "X0 含み損Cut(対照)", "X1 FP20 Trail", "X2 FP20 Lock35%",
        "X3 I2* AdaptTrail", "X4 I2* BlowoffLock", "X5 RW壁割 Lock35%", "X5b RW壁割 Trail",
        "X6 InTrade F6 Lock", "X7 Combo FP20+I2*",
    ][::-1]
    fc_vals = [h2_results[k]["calmar"] for k in ord_names][::-1]
    bc_vals = [h2_results[k]["b26_calmar"] for k in ord_names][::-1]
    yp = np.arange(len(short_n))
    axp1.barh(yp + 0.19, fc_vals, height=0.35, color="#1e8449", label="Full Calmar (B1–B6)")
    axp1.barh(yp - 0.19, bc_vals, height=0.35, color="#2e86c1", label="B26 Calmar (B2–B6)")
    axp1.axvline(eval_g6_base["calmar"], color="#145a32", linestyle="--", linewidth=1.0, alpha=0.8)
    axp1.axvline(eval_g6_base["b26_calmar"], color="#1b4f72", linestyle="--", linewidth=1.0, alpha=0.8)
    for yi, vf, vb, nm in zip(yp, fc_vals, bc_vals, ord_names[::-1]):
        pf_v = h2_results[nm]["pf40"]; tot_v = h2_results[nm]["tot40"]
        axp1.text(max(vf, vb) + 0.08, yi, f"PF {pf_v:.2f} | {tot_v:+.1f}%", va="center", fontsize=6.9, color="#17202a")
    axp1.set_yticks(yp); axp1.set_yticklabels(short_n, fontsize=7.8)
    axp1.set_xlim(0, max(max(fc_vals), max(bc_vals)) * 1.33)
    axp1.set_xlabel("Calmar Ratio (1m MTM)", fontsize=8.3)
    axp1.set_title("A. CS33_G6 上の全変種 Calmar / PF / Tot40 比較", loc="left", fontsize=9.6, fontweight="bold")
    axp1.grid(True, axis="x", linestyle=":", alpha=0.45); axp1.legend(loc="upper right", fontsize=7.4)

    p0_keys = list(pure0_results.keys())
    p0_lbls = ["Pure0_F6 基準", "X1 FP20 Trail", "X2 FP20 Lock", "X3 I2* Trail", "X4 I2* Lock", "X5 RW壁 Lock", "X6 F6 Lock", "X7 Combo"]
    xp = np.arange(len(p0_keys))
    p0_pf = [pure0_results[k]["pf40"] for k in p0_keys]
    p0_cal = [pure0_results[k]["calmar"] for k in p0_keys]
    p0_bcal = [pure0_results[k]["b26_calmar"] for k in p0_keys]
    axp2.bar(xp - 0.20, p0_cal, width=0.38, color="#148f77", label="Pure0 Full Calmar")
    axp2.bar(xp + 0.20, p0_bcal, width=0.38, color="#5dade2", label="Pure0 B26 Calmar")
    axp2.axhline(eval_p0_base["calmar"], color="#0e6251", linestyle="--", linewidth=0.95)
    axp2.axhline(eval_p0_base["b26_calmar"], color="#1b4f72", linestyle="--", linewidth=0.95)
    for xi, c_v, pf_v in zip(xp, p0_cal, p0_pf):
        axp2.text(xi - 0.20, c_v + 0.08, f"{c_v:.2f}\n({pf_v:.2f})", ha="center", va="bottom", fontsize=6.4, color="#17202a")
    axp2.set_xticks(xp); axp2.set_xticklabels(p0_lbls, rotation=24, ha="right", fontsize=7.5)
    axp2.set_ylabel("Calmar Ratio (括弧内=PF40)", fontsize=8.2)
    axp2.set_ylim(0, max(max(p0_cal), max(p0_bcal)) * 1.24)
    axp2.set_title("B. Zero-32f (CS32_Pure0_F6) 転移検証", loc="left", fontsize=9.6, fontweight="bold")
    axp2.grid(True, axis="y", linestyle=":", alpha=0.45); axp2.legend(loc="upper right", fontsize=7.5)
    fig3.savefig(PLOTS_DIR / "obs_cs34_h3_portfolio_frontier_and_blocks.png", dpi=145)
    plt.close(fig3)

    # --- Plot 4: H3 4x4 Sensitivity Plateau Heatmaps (FP20 Lock & I2* Blowoff Lock) ---
    fig4, axes4 = plt.subplots(2, 2, figsize=(13.6, 9.6))
    fig4.subplots_adjust(left=0.08, right=0.94, top=0.86, bottom=0.09, wspace=0.28, hspace=0.34)
    fig4.suptitle("CS-34 H3: 4×4 感度プラトーヒートマップ（基準 CS33_G6: PF 3.91 / Cal 6.74 / B26Cal 5.74）", fontsize=12.4, fontweight="bold", y=0.95)
    fig4.text(0.5, 0.905, f"上段: S2-D 2:1 部分利確 (両軸＆6/6勝利 {beat_both}/16) ｜ 下段: I2* 膨張部分利確 (両軸＆6/6勝利 {i2_beat_both}/16)", ha="center", fontsize=9.0, color="#424949")

    def _draw_hm(ax: plt.Axes, cells: list[dict[str, Any]], row_key: str, col_key: str, val_key: str, rows_v: tuple[float, ...], cols_v: tuple[float, ...], ref_v: float, title: str, fmt: str) -> None:
        mat = np.zeros((len(rows_v), len(cols_v)), dtype=float)
        for c in cells:
            ri = rows_v.index(c[row_key]); ci = cols_v.index(c[col_key])
            mat[ri, ci] = float(c[val_key])
        im = ax.imshow(mat, cmap="RdYlGn", aspect="auto", vmin=min(float(mat.min()), ref_v - 0.15), vmax=max(float(mat.max()), ref_v + 0.15))
        mid = 0.5 * (float(im.get_clim()[0]) + float(im.get_clim()[1]))
        for ri in range(len(rows_v)):
            for ci in range(len(cols_v)):
                v = mat[ri, ci]
                txt_col = "#17202a" if (mid - 0.28 * (im.get_clim()[1] - im.get_clim()[0]) <= v <= mid + 0.35 * (im.get_clim()[1] - im.get_clim()[0])) else "#ffffff"
                mark = "★" if v > ref_v else ""
                ax.text(ci, ri, f"{v:{fmt}}{mark}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=txt_col)
        ax.set_xticks(range(len(cols_v))); ax.set_xticklabels([str(x) for x in cols_v], fontsize=8.2)
        ax.set_yticks(range(len(rows_v))); ax.set_yticklabels([f"{x:.1f}σ" for x in rows_v], fontsize=8.2)
        ax.set_xlabel(col_key, fontsize=8.3); ax.set_ylabel(row_key, fontsize=8.3)
        ax.set_title(title, loc="left", fontsize=9.4, fontweight="bold")
        fig4.colorbar(im, ax=ax, shrink=0.86)

    _draw_hm(axes4[0, 0], plateau_fp_lock, "unr_gate", "edge_thr", "calmar", unr_grid, edge_grid, eval_g6_base["calmar"], "A. FP20 部分利確: Full Calmar", ".2f")
    _draw_hm(axes4[0, 1], plateau_fp_lock, "unr_gate", "edge_thr", "b26_calmar", unr_grid, edge_grid, eval_g6_base["b26_calmar"], "B. FP20 部分利確: B26 Calmar", ".2f")
    _draw_hm(axes4[1, 0], plateau_i2_lock, "unr_gate", "i2_ratio_thr", "calmar", unr_grid, i2_thr_grid, eval_g6_base["calmar"], "C. I2* 膨張部分利確: Full Calmar", ".2f")
    _draw_hm(axes4[1, 1], plateau_i2_lock, "unr_gate", "i2_ratio_thr", "b26_calmar", unr_grid, i2_thr_grid, eval_g6_base["b26_calmar"], "D. I2* 膨張部分利確: B26 Calmar", ".2f")
    fig4.savefig(PLOTS_DIR / "obs_cs34_h4_4x4_plateau_heatmaps.png", dpi=145)
    plt.close(fig4)

    print(f"CS-34 COMPLETED cleanly in {time.time() - t0_all:.1f}s")


if __name__ == "__main__":
    main()
