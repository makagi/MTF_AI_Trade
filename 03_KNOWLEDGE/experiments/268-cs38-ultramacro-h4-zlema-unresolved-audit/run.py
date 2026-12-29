#!/usr/bin/env python3
"""CS-38 (Issue #268): Ultra-Macro H4 ZLEMA (610..17711) Support/Resistance,
Symmetric Axis & Cross Audit on Unresolved Cases.

Final Holdout >= 2026-04-01 00:00Z STRICTLY SEALED.
"""

from __future__ import annotations

import csv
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
from sklearn.linear_model import Ridge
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
from src.zlema_sr_field import (
    ZLEMA_ULTRA_LADDER,
    compute_rw_price_deterministic_ladder,
    compute_zlema_log,
    compute_zlema_pair_ladder,
    compute_zlema_sr_ladder,
)

plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 145,
    "font.size": 8.0,
})


def _install_exp_import_memo() -> None:
    orig = importlib.util.spec_from_file_location
    cache: dict[str, dict[str, Any]] = {}

    class _MemoLoader:
        def __init__(self, loader: Any, canon: str) -> None:
            self._loader = loader
            self._canon = canon

        def create_module(self, spec: Any) -> Any:
            return self._loader.create_module(spec) if hasattr(self._loader, "create_module") else None

        def exec_module(self, module: Any) -> None:
            if self._canon in cache:
                module.__dict__.update(cache[self._canon])
                return
            self._loader.exec_module(module)
            cache[self._canon] = dict(module.__dict__)

    def _wrapped(name: str, location: Any = None, *args: Any, **kwargs: Any):
        spec = orig(name, location, *args, **kwargs)
        if spec is not None and spec.loader is not None and location is not None:
            ls = str(location)
            if "03_KNOWLEDGE" in ls and ls.endswith(".py"):
                spec.loader = _MemoLoader(spec.loader, str(Path(ls).resolve()).lower())
        return spec

    importlib.util.spec_from_file_location = _wrapped  # type: ignore[assignment]


_install_exp_import_memo()


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs38", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp196 = _load_mod("exp196_cs38", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp236 = _load_mod("exp236_cs38", "03_KNOWLEDGE/experiments/236-cs28-sitpyr-fast-s3-surgical-audit/run.py")
exp244 = _load_mod("exp244_cs38", "03_KNOWLEDGE/experiments/244-cs32-2branch-iterative-zlema-and-ignition-audit/run.py")
exp246 = _load_mod("exp246_cs38", "03_KNOWLEDGE/experiments/246-cs33-rw-price-filter-constrained-i2-cone-and-2d-bp-barrier/run.py")
exp248 = _load_mod("exp248_cs38", "03_KNOWLEDGE/experiments/248-cs34-in-trade-dynamic-exit-s2d-i2-cone/run.py")
exp250 = _load_mod("exp250_cs38", "03_KNOWLEDGE/experiments/250-cs35-vol-regime-role-switch-and-roundtrip-guard/run.py")
exp_er = _load_mod("exp_er_cs38", "mql5/scripts/export_cs35_entry_review_csv.py")

FEE_40 = float(exp196.FEE_40)
FEE_60 = float(exp196.FEE_60)

H4_UM_SCALES: tuple[int, ...] = (144, 233, 377, 610, 987, 1597, 2584, 4181, 6765, 10946, 17711)
UM_CORE: tuple[int, ...] = (610, 987, 1597, 2584, 4181, 6765, 10946, 17711)
UM_TIDE_SCALES: tuple[int, ...] = (1597, 2584, 4181, 6765, 10946, 17711)
UM_AXIS_PAIRS: tuple[tuple[int, int], ...] = ((987, 1597), (1597, 2584), (2584, 4181), (4181, 6765))
UM_CROSS_PAIRS: tuple[tuple[int, int], ...] = ((610, 987), (987, 1597), (1597, 2584), (2584, 4181), (4181, 6765))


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


def _sub_sleeve(reason: str) -> str:
    rs = str(reason or "")
    if rs.startswith("R3:"):
        return "4H_R3"
    if rs.startswith("C1:") or "C1" in rs:
        return "1D_C1"
    if rs.startswith("S1:") or "S1" in rs:
        return "1D_S1"
    return "1D_Other"


def resample_1h_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    return (
        df_1h.resample("4h", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )


def compute_h4_ultramacro_state(df_4h: pd.DataFrame) -> dict[str, Any]:
    """Strictly causal, exact log-dual-symmetric ultra-macro H4 ZLEMA field."""
    lc = np.log(np.maximum(df_4h["close"].to_numpy(dtype=float), 1e-12))
    lh = np.log(np.maximum(df_4h["high"].to_numpy(dtype=float), 1e-12))
    ll = np.log(np.maximum(df_4h["low"].to_numpy(dtype=float), 1e-12))
    n = len(lc)

    # Log True Range and ATR21 on H4
    tr = np.empty(n, dtype=float)
    tr[0] = max(0.0, float(lh[0] - ll[0]))
    if n > 1:
        pc = lc[:-1]
        tr[1:] = np.maximum(lh[1:] - ll[1:], np.maximum(np.abs(lh[1:] - pc), np.abs(ll[1:] - pc)))
    atr21 = pd.Series(tr).rolling(21, min_periods=21).mean().to_numpy(dtype=float)

    z_map: dict[int, np.ndarray] = {}
    slp_map: dict[int, np.ndarray] = {}
    for S in H4_UM_SCALES:
        z_arr = compute_zlema_log(lc, S, enforce_full_warmup=False)
        z_map[S] = z_arr
        d_s = max(6, int(round(S / 20.0)))
        slp = np.full(n, np.nan, dtype=float)
        if n > d_s:
            denom = math.sqrt(float(d_s)) * np.maximum(atr21[d_s:], 1e-8)
            slp[d_s:] = (z_arr[d_s:] - z_arr[:-d_s]) / denom
        slp_map[S] = slp

    # Macro tide (ODD): mean sign-direction across active ultra-macro scales (fallback 610,987 in early 2020)
    um_tide = np.full(n, np.nan, dtype=float)
    for t in range(n):
        vals = [math.tanh(float(slp_map[S][t])) for S in UM_TIDE_SCALES if np.isfinite(slp_map[S][t])]
        if not vals:
            vals = [math.tanh(float(slp_map[S][t])) for S in (610, 987) if np.isfinite(slp_map[S][t])]
        if vals:
            um_tide[t] = float(np.mean(vals))

    # Symmetric oscillation position around largest active axis pair (ODD)
    sym_by_pair: dict[str, np.ndarray] = {}
    for sa, sp in UM_AXIS_PAIRS:
        arr = np.full(n, np.nan, dtype=float)
        za, zp = z_map[sa], z_map[sp]
        ok = np.isfinite(za) & np.isfinite(zp) & np.isfinite(atr21) & (atr21 > 1e-8)
        amp = np.maximum(np.abs(za - zp), 0.5 * atr21)
        arr[ok] = np.clip((lc[ok] - za[ok]) / amp[ok], -3.0, 3.0)
        sym_by_pair[f"{sa}_{sp}"] = arr

    um_sym_pos = np.full(n, np.nan, dtype=float)
    um_sym_pair = np.full(n, -1, dtype=int)
    for t in range(n):
        if not (np.isfinite(atr21[t]) and atr21[t] > 1e-8):
            continue
        for idx_p in range(len(UM_AXIS_PAIRS) - 1, -1, -1):
            sa, sp = UM_AXIS_PAIRS[idx_p]
            za, zp = z_map[sa][t], z_map[sp][t]
            if np.isfinite(za) and np.isfinite(zp) and abs(za - zp) >= 1.0 * atr21[t]:
                um_sym_pos[t] = float(np.clip((lc[t] - za) / abs(za - zp), -3.0, 3.0))
                um_sym_pair[t] = sa
                break

    # Cross imminence (EVEN): min |Z_a - Z_b| / atr21 where gap is actively narrowing over 6 H4 bars (24h)
    um_cross_near = np.full(n, np.nan, dtype=float)
    for t in range(6, n):
        if not (np.isfinite(atr21[t]) and atr21[t] > 1e-8):
            continue
        best = float("inf")
        for sa, sp in UM_CROSS_PAIRS:
            ga = abs(float(z_map[sa][t] - z_map[sp][t]))
            gp = abs(float(z_map[sa][t - 6] - z_map[sp][t - 6]))
            if np.isfinite(ga) and np.isfinite(gp) and ga < gp:
                best = min(best, ga / float(atr21[t]))
        if math.isfinite(best):
            um_cross_near[t] = best

    ts_close = exp171.to_unix_sec(pd.DatetimeIndex(df_4h.index)) + 4 * 3600
    return {
        "ts_open": exp171.to_unix_sec(pd.DatetimeIndex(df_4h.index)),
        "ts_close": ts_close,
        "lc": lc,
        "lh": lh,
        "ll": ll,
        "atr21": atr21,
        "z": z_map,
        "slope": slp_map,
        "um_tide": um_tide,
        "um_sym_pos": um_sym_pos,
        "um_sym_pair": um_sym_pair,
        "sym_by_pair": sym_by_pair,
        "um_cross_near": um_cross_near,
    }


def _nearest_um_info(um: dict[str, Any], h4_idx: int, d_val: int) -> dict[str, Any]:
    """Strictly causal & exact dual-symmetric snapshot of nearest/wall ultra-macro H4 ZLEMA."""
    if h4_idx < 0 or not (np.isfinite(um["atr21"][h4_idx]) and um["atr21"][h4_idx] > 1e-8):
        return {
            "active_scales": [], "nearest_scale": None, "nearest_dist_atr": None,
            "nearest_dist_pct": None, "wall_dist_atr": None, "wall_scale": None,
            "counter_wall_dist_atr": None, "counter_wall_scale": None,
            "um_tide": None, "um_sym_pos": None, "um_sym_pair": None,
            "um_cross_near": None, "sym_4181_6765": None,
        }
    lc_t = float(um["lc"][h4_idx])
    atr_t = float(um["atr21"][h4_idx])
    act = []
    near_s, near_d = None, float("inf")
    wall_s, wall_d = None, float("inf")
    cwall_s, cwall_d = None, float("inf")
    for S in UM_CORE:
        zv = float(um["z"][S][h4_idx])
        sv = float(um["slope"][S][h4_idx])
        if not np.isfinite(zv):
            continue
        act.append(S)
        dist_dir = float(d_val) * (zv - lc_t) / atr_t
        ad = abs(dist_dir)
        if ad < near_d:
            near_d = ad
            near_s = S
        if dist_dir >= -0.5:
            if S >= 1597 or (np.isfinite(sv) and float(d_val) * sv < 0.0):
                if dist_dir < wall_d:
                    wall_d = dist_dir
                    wall_s = S
            if np.isfinite(sv) and float(d_val) * sv < 0.0:
                if dist_dir < cwall_d:
                    cwall_d = dist_dir
                    cwall_s = S

    return {
        "active_scales": act,
        "nearest_scale": near_s,
        "nearest_dist_atr": round(near_d, 3) if math.isfinite(near_d) else None,
        "nearest_dist_pct": round((math.exp(near_d * atr_t) - 1.0) * 100.0, 2) if math.isfinite(near_d) else None,
        "wall_dist_atr": round(wall_d, 3) if math.isfinite(wall_d) else None,
        "wall_scale": wall_s,
        "counter_wall_dist_atr": round(cwall_d, 3) if math.isfinite(cwall_d) else None,
        "counter_wall_scale": cwall_s,
        "um_tide": round(float(um["um_tide"][h4_idx]), 3) if np.isfinite(um["um_tide"][h4_idx]) else None,
        "um_sym_pos": round(float(um["um_sym_pos"][h4_idx]), 3) if np.isfinite(um["um_sym_pos"][h4_idx]) else None,
        "um_sym_pair": int(um["um_sym_pair"][h4_idx]) if int(um["um_sym_pair"][h4_idx]) > 0 else None,
        "um_cross_near": round(float(um["um_cross_near"][h4_idx]), 3) if np.isfinite(um["um_cross_near"][h4_idx]) else None,
        "sym_4181_6765": round(float(um["sym_by_pair"]["4181_6765"][h4_idx]), 3) if np.isfinite(um["sym_by_pair"]["4181_6765"][h4_idx]) else None,
    }


def replay_1m_um_partial_lock(
    trade: dict[str, Any],
    parent_id: int,
    snaps: list[dict[str, Any]],
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    *,
    mode: str,  # "wall" | "sym_axis"
    unr_gate: float = 1.5,
    wall_tol: float = 1.0,
    sym_thr: float = 0.85,
    lock_frac: float = 0.50,
) -> list[dict[str, Any]]:
    """Strictly causal, exact log-dual-symmetric partial profit lock using H4 ultra-macro state."""
    w_tot = float(trade["weight"])
    if w_tot <= 0.0 or not snaps or lock_frac <= 0.0 or lock_frac >= 1.0:
        return [{**trade, "parent_id": parent_id, "exit_tag": trade.get("exit_tag", "orig")}]

    ent_sec = int(trade["entry_sec"])
    ex_sec = int(trade["exit_sec"])
    d_val = 1 if trade["side"] == "long" else -1
    p_ent = float(trade["p_ent"])
    lpe = math.log(max(p_ent, 1e-12))

    trig_sec = -1
    trig_px = 0.0
    for sn in snaps:
        hc = int(sn["h_close_sec"])
        if hc <= ent_sec or hc >= ex_sec:
            continue
        sv = float(sn["sigma_k"])
        if not (np.isfinite(sv) and sv > 1e-8):
            continue
        unr_sig = float(d_val) * (float(sn["lc_h"]) - lpe) / sv
        if unr_sig < unr_gate:
            continue
        hit = False
        if mode == "wall":
            cwd = sn["counter_wall_dist"]
            if np.isfinite(cwd) and -0.5 <= cwd <= wall_tol:
                hit = True
        elif mode == "sym_axis":
            ut = sn["um_tide_dir"]
            sp = sn["um_sym_pos_dir"]
            if np.isfinite(ut) and np.isfinite(sp) and ut < 0.0 and abs(sp) >= sym_thr:
                hit = True
        if hit:
            m_idx = int(np.searchsorted(ts_1m_sec, hc, side="left"))
            if m_idx < len(ts_1m_sec) and int(ts_1m_sec[m_idx]) < ex_sec:
                trig_sec = int(ts_1m_sec[m_idx])
                trig_px = float(o_1m[m_idx])
                break

    if trig_sec < 0:
        return [{**trade, "parent_id": parent_id, "exit_tag": trade.get("exit_tag", "orig")}]

    w_lk = w_tot * lock_frac
    w_rm = w_tot - w_lk
    raw_lk = ((trig_px - p_ent) / p_ent) if d_val == 1 else ((p_ent - trig_px) / p_ent)
    raw_rm = float(trade["gross_ret"])
    return [
        {
            **trade, "parent_id": parent_id, "exit_sec": trig_sec, "p_ex": trig_px,
            "weight": w_lk, "gross_ret": float(raw_lk),
            "net_ret_40": float(raw_lk - FEE_40) * w_lk,
            "net_ret_60": float(raw_lk - FEE_60) * w_lk,
            "exit_tag": f"um_{mode}_lk",
        },
        {
            **trade, "parent_id": parent_id, "weight": w_rm,
            "net_ret_40": float(raw_rm - FEE_40) * w_rm,
            "net_ret_60": float(raw_rm - FEE_60) * w_rm,
            "exit_tag": "orig",
        },
    ]


def main() -> None:
    t0_all = time.time()
    print("[1/6] Loading strictly sealed BTCUSD Dev Universe (< 2026-04-01)...")
    df_1h, df_1m = exp171.load_sealed_wf_universe()
    assert str(df_1h.index.max()) < HOLDOUT_START
    assert str(df_1m.index.max()) < HOLDOUT_START
    df_4h = resample_1h_to_4h(df_1h)
    print(f"  H4 bars={len(df_4h)} ({df_4h.index.min()} .. {df_4h.index.max()})")

    ts_1h = pd.DatetimeIndex(df_1h.index)
    ts_1h_open = exp171.to_unix_sec(ts_1h)
    ts_1h_close = ts_1h_open + 3600
    blk_id = exp246._block_ids(ts_1h)
    n_1h = len(df_1h)

    um = compute_h4_ultramacro_state(df_4h)
    ts_4h_close = um["ts_close"]

    # Warmup transparency per block
    warmup_report: dict[str, Any] = {}
    for b_idx, (b_name, b_s, b_e) in enumerate(WF_DEV_BLOCKS, 1):
        m_b = (df_4h.index >= pd.Timestamp(b_s, tz="UTC")) & (df_4h.index <= pd.Timestamp(b_e + " 23:59:59", tz="UTC"))
        i_mid = int(np.flatnonzero(m_b)[len(np.flatnonzero(m_b)) // 2])
        act = [S for S in UM_CORE if np.isfinite(um["z"][S][i_mid])]
        conv = [S for S in UM_CORE if i_mid >= int(1.5 * S)]
        warmup_report[b_name] = {"mid_utc": str(df_4h.index[i_mid]), "h4_bar_idx": i_mid, "active_scales": act, "converged_1.5S": conv}
        print(f"  Warmup {b_name:24s} (bar {i_mid:5d}): active={act} | >=1.5S={conv}")

    cs28 = exp236.run_cs28_core(df_1h, df_1m, include_full_analysis=False)
    sr_lad = cs28["ladder"]
    df_1d_core = cs28["df_1d"]
    base_ctx = cs28["base_ctx"]
    ts_1m_sec = base_ctx["ts_1m_sec"]
    o_1m, lh_1m, ll_1m = base_ctx["o_1m"], base_ctx["lh_1m"], base_ctx["ll_1m"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    i_b2_1m = int(np.searchsorted(ts_1m_sec, int(pd.Timestamp(WF_DEV_BLOCKS[1][1], tz="UTC").timestamp()), side="left"))

    tr_c3 = cs28["trades"]["CS28_C3_Plus_FastS3Damp"]
    tr_p0 = cs28["trades"]["CS28_P2_Pure0_Lap12_Plus_FastS3Damp"]

    solve_ks = (3, 4, 5, 6, 7, 8, 9)
    eval_ks = solve_ks[:-1]
    pair_ks = tuple(range(2, 13))
    H_max = 144

    print("[2/6] Building exact CS35_V4 / CS35_V6 / P0_CS35_V4 baselines & H4 ultra-macro snapshots...")
    z_lad = compute_zlema_sr_ladder(df_1h, ladder=ZLEMA_ULTRA_LADDER)
    z_pair = compute_zlema_pair_ladder(z_lad, pair_ks=pair_ks)
    enh_by_k = {k: exp244.compute_enhanced_bb_afs_stoch_k(k, z_lad, z_pair, sr_lad) for k in solve_ks}
    X_vol = {k: exp246.build_even_vol_features(k, z_lad, z_pair, sr_lad, enh_by_k[k]) for k in eval_ks}
    lc = z_lad["lc"]
    lh_1h = np.log(np.maximum(df_1h["high"].to_numpy(float), 1e-12))
    ll_1h = np.log(np.maximum(df_1h["low"].to_numpy(float), 1e-12))

    z8 = z_lad["scales"][8]["z"] if 8 in z_lad["scales"] else compute_zlema_log(lc, 8)
    z13, z21 = z_lad["scales"][13]["z"], z_lad["scales"][21]["z"]
    v8 = np.diff(z8, prepend=np.nan)
    os144 = z_pair[7]["order_sign"].astype(float)
    z_fast_gap = z13 - z21
    sq144 = sr_lad["scales"][144]["sq_pct"]
    pos34 = sr_lad["scales"][34]["pos"]
    pos144 = sr_lad["scales"][144]["pos"]
    sig5 = math.sqrt(5.0) * sr_lad["scales"][5]["atr_s"]
    sig21 = math.sqrt(21.0) * sr_lad["scales"][21]["atr_s"]
    pre_sig5 = np.full(n_1h, np.nan); pre_sig5[5:] = (lc[5:] - lc[:-5]) / np.maximum(sig5[5:], 1e-8)
    pre_sig21 = np.full(n_1h, np.nan); pre_sig21[21:] = (lc[21:] - lc[:-21]) / np.maximum(sig21[21:], 1e-8)

    grid_ts = np.arange(2000, n_1h - H_max - 1, 12)
    n_g = len(grid_ts)
    blk_g = blk_id[grid_ts]
    purge_g = 12
    inn_05 = {k: np.full(n_g, np.nan) for k in eval_ks}
    sig_g = {k: z_lad["scales"][int(ZLEMA_ULTRA_LADDER[k])]["sigma"][grid_ts].astype(float) for k in eval_ks}
    for gi, t in enumerate(grid_ts):
        ti = int(t)
        det = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, ti, horizon_max=H_max)
        for j, k in enumerate(eval_ks):
            S_k = int(ZLEMA_ULTRA_LADDER[k])
            zk = z_lad["scales"][S_k]["z"]
            sv = sig_g[k][gi]
            if np.isfinite(sv) and sv > 1e-8 and np.isfinite(zk[ti]):
                h_p = min(H_max, max(4, int(round(0.5 * S_k))))
                inn_05[k][gi] = (float(zk[ti + h_p]) - float(det["Z_rwp"][j, h_p])) / sv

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
            ye = np.abs(inn_05[k])
            m_tr = tr_sl[ok_v[tr_sl] & np.isfinite(ye[tr_sl])]
            if len(m_tr) < 120:
                continue
            sc_v = StandardScaler()
            Xv_tr = sc_v.fit_transform(Xv[m_tr])
            reg_v = Ridge(alpha=500.0).fit(Xv_tr, np.log(ye[m_tr] + 0.05))
            raw_tr = np.exp(np.clip(reg_v.predict(Xv_tr), -3.0, 2.0))
            vol_models_by_blk[b][k] = (
                sc_v, reg_v,
                float(np.quantile(ye[m_tr] / np.maximum(raw_tr, 1e-4), 0.80)),
                float(np.quantile(ye[m_tr], 0.80)),
            )

    det_cache: dict[int, dict[str, Any]] = {}

    def _get_det(ti: int) -> dict[str, Any]:
        if ti not in det_cache:
            det_cache[ti] = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, ti, horizon_max=H_max)
        return det_cache[ti]

    def _prep_v4(tr_list: list[dict[str, Any]], use_i2: bool):
        out_tr, meta, snaps, um_snaps = [], {}, {}, {}
        for pid, t in enumerate(tr_list):
            es, ex_s = int(t["entry_sec"]), int(t["exit_sec"])
            ii_en = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
            h4_en = int(np.searchsorted(ts_4h_close, es, side="right")) - 1
            d_val = 1 if t["side"] == "long" else -1
            slv = _sub_sleeve(str(t.get("reason", "")))
            k_slv = 5 if slv == "4H_R3" else 7
            S_k = int(ZLEMA_ULTRA_LADDER[k_slv])
            b_en = int(blk_id[ii_en]) if ii_en >= 0 else 1

            f6 = 1.0
            i2 = 1.0
            if ii_en >= 0:
                zib = float(d_val * enh_by_k[k_slv]["enh_z_in_bb_raw"][ii_en])
                ssl = float(d_val * enh_by_k[k_slv]["enh_stoch_slope_raw"][ii_en])
                if np.isfinite(zib) and zib > 0.50 and np.isfinite(ssl) and ssl < 0.0:
                    f6 = 0.65
            if use_i2 and ii_en >= 400 and int(z_pair[k_slv]["order_sign"][ii_en]) != 0 and b_en >= 2 and b_en in vol_models_by_blk and k_slv in vol_models_by_blk[b_en]:
                xv = X_vol[k_slv][ii_en]
                if np.all(np.isfinite(xv)):
                    sc_v, reg_v, cal_q80, base_q80 = vol_models_by_blk[b_en][k_slv]
                    rat = (float(np.exp(np.clip(reg_v.predict(sc_v.transform(xv[None, :]))[0], -3.0, 2.0))) * cal_q80) / max(base_q80, 1e-6)
                    if rat > 0.1:
                        i2 = float(np.clip(1.0 / rat, 0.75, 1.25))

            v4 = exp250.compute_entry_role_mult(
                d_val,
                float(sq144[ii_en]) if ii_en >= 0 else float("nan"),
                float(v8[ii_en]) if ii_en >= 0 else float("nan"),
                float(os144[ii_en]) if ii_en >= 0 else float("nan"),
            )
            w_n = float(t["weight"]) * f6 * i2 * v4
            rr = float(t["gross_ret"])
            tr_n = {**t, "parent_id": pid, "weight": w_n, "net_ret_40": float(rr - FEE_40) * w_n, "net_ret_60": float(rr - FEE_60) * w_n, "exit_tag": "orig"}
            out_tr.append(tr_n)

            # 1m MFE & exact peak timestamp
            m0 = int(np.searchsorted(ts_1m_sec, es, side="left"))
            m1 = int(np.searchsorted(ts_1m_sec, ex_s, side="left"))
            lpe = math.log(max(float(t["p_ent"]), 1e-12))
            if m1 > m0:
                if d_val == 1:
                    pk_rel = int(np.argmax(lh_1m[m0:m1]))
                    mfe = math.exp(float(lh_1m[m0 + pk_rel] - lpe)) - 1.0
                else:
                    pk_rel = int(np.argmin(ll_1m[m0:m1]))
                    mfe = math.exp(float(lpe - ll_1m[m0 + pk_rel])) - 1.0
                pk_sec = int(ts_1m_sec[m0 + pk_rel])
            else:
                mfe = max(0.0, rr)
                pk_sec = es
            h4_pk = int(np.searchsorted(ts_4h_close, pk_sec, side="right")) - 1

            en_info = _nearest_um_info(um, h4_en, d_val)
            pk_info = _nearest_um_info(um, h4_pk, d_val)
            net40_pct = float(tr_n["net_ret_40"] * 100.0)
            outcome = "WIN" if net40_pct > 0.0 else ("GIVEBACK" if mfe * 100.0 >= 5.0 else "LOSS")
            sc_chased = False
            if ii_en >= 0:
                if slv in ("1D_C1", "1D_S1"):
                    sc_chased = bool(np.isfinite(pos144[ii_en]) and d_val * pos144[ii_en] >= 1.0 and ii_en >= 21 and np.isfinite(pre_sig21[ii_en]) and d_val * pre_sig21[ii_en] >= 0.65)
                elif slv == "4H_R3":
                    sc_chased = bool(np.isfinite(pos34[ii_en]) and d_val * pos34[ii_en] >= 1.0 and ii_en >= 5 and np.isfinite(pre_sig5[ii_en]) and d_val * pre_sig5[ii_en] >= 0.65)

            meta[pid] = {
                "sleeve": slv, "side": str(t["side"]), "d_val": d_val, "blk": b_en, "ii_en": ii_en,
                "entry_date": pd.Timestamp(es, unit="s", tz="UTC").strftime("%Y-%m-%d"),
                "peak_date": pd.Timestamp(pk_sec, unit="s", tz="UTC").strftime("%Y-%m-%d"),
                "p_ent": round(float(t["p_ent"]), 1), "p_ex": round(float(t["p_ex"]), 1),
                "net40_pct": net40_pct, "mfe_pct": float(max(0.0, mfe * 100.0)),
                "outcome": outcome, "sc_chased": sc_chased,
                "sq144": float(sq144[ii_en]) if ii_en >= 0 else float("nan"),
                "en_um": en_info, "pk_um": pk_info,
                "en_tide_dir": (d_val * en_info["um_tide"]) if en_info["um_tide"] is not None else float("nan"),
                "pk_tide_dir": (d_val * pk_info["um_tide"]) if pk_info["um_tide"] is not None else float("nan"),
                "en_sym_dir": (d_val * en_info["um_sym_pos"]) if en_info["um_sym_pos"] is not None else float("nan"),
                "pk_sym_dir": (d_val * pk_info["um_sym_pos"]) if pk_info["um_sym_pos"] is not None else float("nan"),
            }

            i_s = int(np.searchsorted(ts_1h_close, es, side="left"))
            i_e = int(np.searchsorted(ts_1h_close, ex_s, side="left"))
            j_slv = solve_ks.index(k_slv)
            zk_sig = z_lad["scales"][S_k]["sigma"]
            sl_list, um_list = [], []
            for h in range(i_s, i_e):
                sv = float(zk_sig[h])
                if not (np.isfinite(sv) and sv > 1e-8):
                    continue
                rw_dir = float("nan")
                if h >= 400:
                    dh = _get_det(h)
                    rw_dir = float(d_val * int(z_pair[k_slv]["order_sign"][h])) * float(dh["rw_parent_room"][j_slv])
                hc = int(ts_1h_close[h])
                sl_list.append({
                    "h_idx": h, "h_close_sec": hc, "sigma_k": sv, "lc_h": float(lc[h]),
                    "sq144": float(sq144[h]), "rw_room_dir": rw_dir, "z_fast_dir": float(d_val) * float(z_fast_gap[h]),
                })
                h4_h = int(np.searchsorted(ts_4h_close, hc, side="right")) - 1
                info_h = _nearest_um_info(um, h4_h, d_val)
                um_list.append({
                    "h_close_sec": hc, "sigma_k": sv, "lc_h": float(lc[h]),
                    "counter_wall_dist": info_h["counter_wall_dist_atr"] if info_h["counter_wall_dist_atr"] is not None else float("nan"),
                    "um_tide_dir": (d_val * info_h["um_tide"]) if info_h["um_tide"] is not None else float("nan"),
                    "um_sym_pos_dir": (d_val * info_h["um_sym_pos"]) if info_h["um_sym_pos"] is not None else float("nan"),
                })
            snaps[pid] = sl_list
            um_snaps[pid] = um_list
        return out_tr, meta, snaps, um_snaps

    tb_v4, meta_v4, snaps_v4, um_snaps_v4 = _prep_v4(tr_c3, use_i2=True)
    tb_p0_v4, meta_p0, _, um_snaps_p0 = _prep_v4(tr_p0, use_i2=False)

    ev_v4 = exp248._eval_portfolio_1m_parent_safe(tb_v4, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    ev_p0_v4 = exp248._eval_portfolio_1m_parent_safe(tb_p0_v4, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    assert abs(ev_v4["pf40"] - 3.96) <= 0.02 and abs(ev_v4["tot40"] - 166.33) <= 0.15
    assert abs(ev_p0_v4["pf40"] - 3.32) <= 0.02 and abs(ev_p0_v4["tot40"] - 147.34) <= 0.15

    legs_v6_base = []
    for t in tb_v4:
        pid = int(t["parent_id"])
        legs_v6_base.extend(exp250.replay_trade_1m_regime_exit(
            t, pid, snaps_v4[pid], ts_1m_sec, o_1m, lh_1m, ll_1m,
            use_rw_lock=True, rw_sq_thr=0.50, rw_unr_gate=1.5, rw_lock_frac=0.35,
            use_vrebound_lock=True, vr_mfe_gate=2.5, vr_retrace_frac=0.45, vr_lock_frac=0.50,
        ))
    ev_v6 = exp248._eval_portfolio_1m_parent_safe(legs_v6_base, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    assert abs(ev_v6["pf40"] - 3.57) <= 0.02 and abs(ev_v6["tot40"] - 143.59) <= 0.15

    # CS-37 E5a baseline for U7 combo
    legs_e5a = []
    for t in tb_v4:
        pid = int(t["parent_id"])
        m = meta_v4[pid]
        ii = int(m["ii_en"])
        dv = int(m["d_val"])
        if m["sc_chased"] and ii >= 0:
            S0 = 21.0 if m["sleeve"] in ("1D_C1", "1D_S1") else 5.0
            sig0 = float(sig21[ii]) if S0 == 21.0 else float(sig5[ii])
            bnd = 0.55 * sig0
            end_w = min(int(t["exit_sec"]), int(t["entry_sec"]) + int(S0 * 3600))
            i0 = int(np.searchsorted(ts_1m_sec, int(t["entry_sec"]), side="left"))
            i1 = int(np.searchsorted(ts_1m_sec, end_w, side="left"))
            lpe = math.log(max(float(t["p_ent"]), 1e-12))
            stp_log = lpe - dv * bnd
            hit_t = None
            for mm in range(i0, i1):
                if (dv == 1 and ll_1m[mm] <= stp_log) or (dv == -1 and lh_1m[mm] >= stp_log):
                    h_px = min(float(o_1m[mm]), math.exp(stp_log)) if dv == 1 else max(float(o_1m[mm]), math.exp(stp_log))
                    raw_r = ((h_px - float(t["p_ent"])) / float(t["p_ent"])) if dv == 1 else ((float(t["p_ent"]) - h_px) / float(t["p_ent"]))
                    hit_t = {**t, "exit_sec": int(ts_1m_sec[mm]) + 60, "p_ex": h_px, "gross_ret": raw_r, "net_ret_40": (raw_r - FEE_40) * float(t["weight"]), "net_ret_60": (raw_r - FEE_60) * float(t["weight"]), "exit_tag": "e5a"}
                    break
            legs_e5a.append(hit_t if hit_t is not None else t)
        else:
            legs_e5a.append(t)
    ev_e5a = exp248._eval_portfolio_1m_parent_safe(legs_e5a, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    print(f"  Parity V4: {ev_v4['pf40']:.2f}/{ev_v4['tot40']:+.2f}% | V6: {ev_v6['pf40']:.2f}/{ev_v6['tot40']:+.2f}% | E5a: {ev_e5a['pf40']:.2f}/{ev_e5a['tot40']:+.2f}% | P0: {ev_p0_v4['pf40']:.2f}/{ev_p0_v4['tot40']:+.2f}%")

    # ==========================================================================
    # [3/6] H1: Ultra-Macro H4 ZLEMA Anatomy on Key Dates & All 4 Categories
    # ==========================================================================
    print("[3/6] Running H1 (Key Dates Case Study & 4-Category Ultra-Macro Separation)...")
    target_dates = {"2024-08-05", "2024-07-28", "2025-02-26", "2025-10-11", "2024-06-25",
                    "2023-03-18", "2022-11-09", "2022-08-21", "2021-08-07", "2025-01-30", "2020-03-14"}
    key_trade_cases = []
    for pid, m in meta_v4.items():
        if m["entry_date"] in target_dates:
            key_trade_cases.append({
                "entry_date": m["entry_date"], "peak_date": m["peak_date"],
                "sleeve": m["sleeve"], "side": m["side"], "outcome": m["outcome"],
                "p_ent": m["p_ent"], "p_ex": m["p_ex"],
                "mfe_pct": round(m["mfe_pct"], 1), "net40_pct": round(m["net40_pct"], 2),
                "sq144": round(m["sq144"], 2) if np.isfinite(m["sq144"]) else None,
                "en_tide": m["en_um"]["um_tide"], "en_sym_pos": m["en_um"]["um_sym_pos"],
                "en_sym_4181_6765": m["en_um"]["sym_4181_6765"],
                "en_near_s": m["en_um"]["nearest_scale"], "en_near_atr": m["en_um"]["nearest_dist_atr"],
                "en_cwall_s": m["en_um"]["counter_wall_scale"], "en_cwall_atr": m["en_um"]["counter_wall_dist_atr"],
                "pk_tide": m["pk_um"]["um_tide"], "pk_sym_pos": m["pk_um"]["um_sym_pos"],
                "pk_near_s": m["pk_um"]["nearest_scale"], "pk_near_atr": m["pk_um"]["nearest_dist_atr"],
                "pk_cwall_s": m["pk_um"]["counter_wall_scale"], "pk_cwall_atr": m["pk_um"]["counter_wall_dist_atr"],
                "pk_cross_near": m["pk_um"]["um_cross_near"],
            })
    key_trade_cases.sort(key=lambda x: x["entry_date"], reverse=True)
    for kc in key_trade_cases[:10]:
        print(f"  CASE {kc['entry_date']} {kc['sleeve']:5s} {kc['side']:5s} {kc['outcome']:8s} | enTide={kc['en_tide']} sym={kc['en_sym_pos']} near={kc['en_near_s']}({kc['en_near_atr']}A) | pk={kc['peak_date']} pkNear={kc['pk_near_s']}({kc['pk_near_atr']}A) cw={kc['pk_cwall_s']}({kc['pk_cwall_atr']}A)")

    # Cohort comparison across all 252 trades
    def _cohort_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0}
        et = [r["en_tide_dir"] for r in rows if np.isfinite(r["en_tide_dir"])]
        es = [r["en_sym_dir"] for r in rows if np.isfinite(r["en_sym_dir"])]
        ecw = [r["en_um"]["counter_wall_dist_atr"] for r in rows if r["en_um"]["counter_wall_dist_atr"] is not None]
        pcw = [r["pk_um"]["counter_wall_dist_atr"] for r in rows if r["pk_um"]["counter_wall_dist_atr"] is not None]
        pn = [r["pk_um"]["nearest_dist_atr"] for r in rows if r["pk_um"]["nearest_dist_atr"] is not None]
        return {
            "n": len(rows),
            "sum_net40": round(sum(r["net40_pct"] for r in rows), 2),
            "mean_en_tide_dir": round(float(np.mean(et)), 3) if et else None,
            "counter_tide_pct": round(100.0 * float(np.mean([v < -0.25 for v in et])), 1) if et else None,
            "aligned_tide_pct": round(100.0 * float(np.mean([v > 0.25 for v in et])), 1) if et else None,
            "mean_en_sym_dir": round(float(np.mean(es)), 3) if es else None,
            "en_rim_ge085_pct": round(100.0 * float(np.mean([v >= 0.85 for v in es])), 1) if es else None,
            "en_cwall_le2_pct": round(100.0 * float(np.mean([v <= 2.0 for v in ecw])), 1) if ecw else None,
            "pk_cwall_le2_pct": round(100.0 * float(np.mean([v <= 2.0 for v in pcw])), 1) if pcw else None,
            "pk_near_le15_pct": round(100.0 * float(np.mean([v <= 1.5 for v in pn])), 1) if pn else None,
        }

    all_m = list(meta_v4.values())
    h1_cohorts = {
        "WIN": _cohort_stats([m for m in all_m if m["outcome"] == "WIN"]),
        "GIVEBACK_ALL": _cohort_stats([m for m in all_m if m["outcome"] == "GIVEBACK"]),
        "GIVEBACK_HIGHVOL": _cohort_stats([m for m in all_m if m["outcome"] == "GIVEBACK" and np.isfinite(m["sq144"]) and m["sq144"] > 0.70]),
        "LOSS_ALL": _cohort_stats([m for m in all_m if m["outcome"] == "LOSS"]),
        "LOSS_NONCHASED": _cohort_stats([m for m in all_m if m["outcome"] == "LOSS" and not m["sc_chased"]]),
        "WIN_NONCHASED": _cohort_stats([m for m in all_m if m["outcome"] == "WIN" and not m["sc_chased"]]),
        "WITH_UM_TIDE": _cohort_stats([m for m in all_m if np.isfinite(m["en_tide_dir"]) and m["en_tide_dir"] > 0.25]),
        "COUNTER_UM_TIDE": _cohort_stats([m for m in all_m if np.isfinite(m["en_tide_dir"]) and m["en_tide_dir"] < -0.25]),
    }

    # PF by with vs counter UM tide
    def _pf(rows):
        gp = sum(r["net40_pct"] for r in rows if r["net40_pct"] > 0)
        gl = -sum(r["net40_pct"] for r in rows if r["net40_pct"] < 0)
        return round(gp / gl, 2) if gl > 1e-8 else 99.0

    for k_t in ("WITH_UM_TIDE", "COUNTER_UM_TIDE"):
        sub = [m for m in all_m if np.isfinite(m["en_tide_dir"]) and ((m["en_tide_dir"] > 0.25) if k_t == "WITH_UM_TIDE" else (m["en_tide_dir"] < -0.25))]
        h1_cohorts[k_t]["pf40"] = _pf(sub)
        h1_cohorts[k_t]["wr_pct"] = round(100.0 * float(np.mean([r["net40_pct"] > 0 for r in sub])), 1) if sub else 0.0
    print(f"  Tide Split: WITH n={h1_cohorts['WITH_UM_TIDE']['n']} PF={h1_cohorts['WITH_UM_TIDE']['pf40']} sum={h1_cohorts['WITH_UM_TIDE']['sum_net40']:+.1f}% | COUNTER n={h1_cohorts['COUNTER_UM_TIDE']['n']} PF={h1_cohorts['COUNTER_UM_TIDE']['pf40']} sum={h1_cohorts['COUNTER_UM_TIDE']['sum_net40']:+.1f}%")

    # Missed Ideal V-turns (exact CS-35 detector) vs unconditional H4 base rates
    trade_ov = [{"entry_sec": int(t["entry_sec"]), "exit_sec": int(t["exit_sec"]), "side_int": 1 if t["side"] == "long" else -1} for t in tb_v4]
    pre24_raw = np.full(n_1h, np.nan); pre24_raw[24:] = (lc[24:] - lc[:-24]) / np.maximum(sr_lad["scales"][21]["atr_s"][24:], 1e-8)
    missed = exp_er.detect_missed_ideal_entries(
        ts_1h_open, lc, lh_1h, ll_1h, trade_ov,
        horizon=168, ideal_move_pct=12.0, max_adverse_frac=0.35,
        pos144=pos144, pre24_atr=pre24_raw, sq144=sq144,
    )
    missed_details = []
    for ms in missed:
        t_ms = int(pd.Timestamp(ms["entry_utc"].replace(".", "-"), tz="UTC").timestamp())
        h4_i = int(np.searchsorted(ts_4h_close, t_ms, side="right")) - 1
        d_m = int(ms["side"])
        info = _nearest_um_info(um, h4_i, d_m)
        missed_details.append({
            "entry_utc": ms["entry_utc"], "side": "LONG" if d_m == 1 else "SHORT",
            "mfe_pct": ms["mfe_pct"], "sq144": ms["h1_sq144"], "pos144": ms["h1_pos144"],
            "um_tide": info["um_tide"], "tide_aligned": (info["um_tide"] is not None and d_m * info["um_tide"] >= 0.25),
            "um_sym_pos": info["um_sym_pos"], "at_bounce_rim": (info["um_sym_pos"] is not None and d_m * info["um_sym_pos"] <= -0.80),
            "nearest_scale": info["nearest_scale"], "nearest_dist_atr": info["nearest_dist_atr"],
            "near_le_15atr": (info["nearest_dist_atr"] is not None and info["nearest_dist_atr"] <= 1.5),
            "cross_near": info["um_cross_near"],
        })

    # Unconditional H4 base rate (every 4th bar from bar 1600 onward where core scales exist)
    base_near15, base_tide_al, base_sym_rim = [], [], []
    for hi in range(1600, len(df_4h), 4):
        info_l = _nearest_um_info(um, hi, 1)
        if info_l["nearest_dist_atr"] is not None:
            base_near15.append(info_l["nearest_dist_atr"] <= 1.5)
        if info_l["um_tide"] is not None:
            base_tide_al.append(abs(info_l["um_tide"]) >= 0.25 and info_l["um_tide"] >= 0.25)
        if info_l["um_sym_pos"] is not None:
            base_sym_rim.append(abs(info_l["um_sym_pos"]) >= 0.80)

    ms_vturn = [x for x in missed_details if float(x["pos144"]) < 0.0]
    ms_lowvol = [x for x in missed_details if float(x["sq144"]) <= 0.30]
    def _ms_summary(sub):
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "near_le_15atr_pct": round(100.0 * float(np.mean([x["near_le_15atr"] for x in sub])), 1),
            "tide_aligned_pct": round(100.0 * float(np.mean([x["tide_aligned"] for x in sub])), 1),
            "at_bounce_rim_pct": round(100.0 * float(np.mean([x["at_bounce_rim"] for x in sub])), 1),
        }

    # Unconditional low-vol squeeze (sq144<=0.30) breakout direction accuracy of sign(um_tide)
    lv_hits_all, lv_hits_disc, lv_hits_conf = [], [], []
    last_lv = -999
    for t in range(4000, n_1h - 169):
        if t - last_lv < 168:
            continue
        if np.isfinite(sq144[t]) and sq144[t] <= 0.30:
            fwd = float(lc[t + 168] - lc[t])
            if abs(fwd) >= math.log(1.05):
                h4_t = int(np.searchsorted(ts_4h_close, int(ts_1h_close[t]), side="right")) - 1
                ut = float(um["um_tide"][h4_t]) if h4_t >= 0 else float("nan")
                if np.isfinite(ut) and abs(ut) >= 0.25:
                    ok = (ut * fwd > 0.0)
                    lv_hits_all.append(ok)
                    if int(blk_id[t]) <= 4:
                        lv_hits_disc.append(ok)
                    else:
                        lv_hits_conf.append(ok)
                    last_lv = t

    h1_missed_summary = {
        "base_rate_h4": {
            "near_le_15atr_pct": round(100.0 * float(np.mean(base_near15)), 1),
            "tide_pos_ge025_pct": round(100.0 * float(np.mean(base_tide_al)), 1),
            "sym_rim_ge080_pct": round(100.0 * float(np.mean(base_sym_rim)), 1),
        },
        "ALL_MISSED": _ms_summary(missed_details),
        "VTURN_POS_NEG": _ms_summary(ms_vturn),
        "LOWVOL_MISSED": _ms_summary(ms_lowvol),
        "lowvol_breakout_tide_acc": {
            "all": {"n": len(lv_hits_all), "acc_pct": round(100.0 * float(np.mean(lv_hits_all)), 1) if lv_hits_all else None},
            "disc": {"n": len(lv_hits_disc), "acc_pct": round(100.0 * float(np.mean(lv_hits_disc)), 1) if lv_hits_disc else None},
            "conf": {"n": len(lv_hits_conf), "acc_pct": round(100.0 * float(np.mean(lv_hits_conf)), 1) if lv_hits_conf else None},
        },
        "missed_details": missed_details,
    }
    print(f"  Missed V-Turn (n={len(ms_vturn)}): near1.5A={h1_missed_summary['VTURN_POS_NEG']['near_le_15atr_pct']}% (base {h1_missed_summary['base_rate_h4']['near_le_15atr_pct']}%), tideAl={h1_missed_summary['VTURN_POS_NEG']['tide_aligned_pct']}% | LowVol >=5% tideAcc={h1_missed_summary['lowvol_breakout_tide_acc']}")

    # ==========================================================================
    # [4/6] H2: Strictly Causal 1m MTM Portfolio Interventions (U1..U7)
    # ==========================================================================
    print("[4/6] Running H2 (Ultra-Macro H4 ZLEMA Portfolio Interventions U1..U7)...")

    def _run_u_variant(tb, meta, u_snaps, *, kind: str, wall_tol=1.0, sym_thr=0.85, lock_frac=0.50, tide_thr=0.50, damp=0.70, boost=1.10, rim_thr=0.85):
        out = []
        for t in tb:
            pid = int(t["parent_id"])
            m = meta[pid]
            if kind == "wall_lock":
                out.extend(replay_1m_um_partial_lock(t, pid, u_snaps[pid], ts_1m_sec, o_1m, mode="wall", wall_tol=wall_tol, lock_frac=lock_frac))
            elif kind == "sym_lock":
                out.extend(replay_1m_um_partial_lock(t, pid, u_snaps[pid], ts_1m_sec, o_1m, mode="sym_axis", sym_thr=sym_thr, lock_frac=lock_frac))
            elif kind in ("tide_damp", "tide_damp_boost"):
                ut = m["en_tide_dir"]
                mult = 1.0
                if np.isfinite(ut):
                    if ut <= -tide_thr:
                        mult = damp
                    elif kind == "tide_damp_boost" and ut >= tide_thr:
                        mult = boost
                wn = float(t["weight"]) * mult
                rr = float(t["gross_ret"])
                out.append({**t, "weight": wn, "net_ret_40": (rr - FEE_40) * wn, "net_ret_60": (rr - FEE_60) * wn})
            elif kind == "sym_ceil_damp":
                sd = m["en_sym_dir"]
                mult = damp if (np.isfinite(sd) and sd >= rim_thr) else 1.0
                wn = float(t["weight"]) * mult
                rr = float(t["gross_ret"])
                out.append({**t, "weight": wn, "net_ret_40": (rr - FEE_40) * wn, "net_ret_60": (rr - FEE_60) * wn})
            else:
                out.append(t)
        return out

    u_specs = [
        ("CS38_U1_UM_Wall_PartialLock", dict(kind="wall_lock", wall_tol=1.0, lock_frac=0.50)),
        ("CS38_U2_UM_SymAxis_Lock", dict(kind="sym_lock", sym_thr=0.85, lock_frac=0.50)),
        ("CS38_U3a_UM_CounterTide_Damp", dict(kind="tide_damp", tide_thr=0.50, damp=0.70)),
        ("CS38_U3b_UM_Tide_DampBoost", dict(kind="tide_damp_boost", tide_thr=0.50, damp=0.70, boost=1.10)),
        ("CS38_U4_UM_SymCeiling_Damp", dict(kind="sym_ceil_damp", rim_thr=0.85, damp=0.65)),
    ]
    h2_res: dict[str, Any] = {
        "CS35_V4_Baseline": ev_v4,
        "CS35_V6_Baseline": ev_v6,
        "CS37_E5a_Baseline": ev_e5a,
    }
    for vn, kw in u_specs:
        lgs = _run_u_variant(tb_v4, meta_v4, um_snaps_v4, **kw)
        rs = exp248._eval_portfolio_1m_parent_safe(lgs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
        h2_res[vn] = rs
        print(f"  {vn:31s}: Legs={len(lgs):3d} PF={rs['pf40']:.2f} Tot={rs['tot40']:+.2f}% DD={rs['mdd_1m']:.2f}% Cal={rs['calmar']:.2f} B26Cal={rs['b26_calmar']:.2f} B4={rs['blocks_tot40']['B4']:+.2f}% Blk={rs['pos_blocks_of_6']}/6")

    best_u_name = max([s[0] for s in u_specs], key=lambda k: (1 if h2_res[k]["pos_blocks_of_6"] == 6 else 0, h2_res[k]["b26_calmar"] + 0.5 * h2_res[k]["calmar"]))
    best_u_kw = dict(u_specs)[best_u_name]
    ev_u6 = exp248._eval_portfolio_1m_parent_safe(_run_u_variant(legs_v6_base, meta_v4, um_snaps_v4, **best_u_kw), ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    ev_u7 = exp248._eval_portfolio_1m_parent_safe(_run_u_variant(legs_e5a, meta_v4, um_snaps_v4, **best_u_kw), ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    h2_res["CS38_U6_BestU_Plus_V6"] = ev_u6
    h2_res["CS38_U7_BestU_Plus_E5a"] = ev_u7
    print(f"  Best U={best_u_name} -> U6(+V6): PF={ev_u6['pf40']:.2f} Tot={ev_u6['tot40']:+.2f}% Cal={ev_u6['calmar']:.2f} B26Cal={ev_u6['b26_calmar']:.2f} | U7(+E5a): PF={ev_u7['pf40']:.2f} Tot={ev_u7['tot40']:+.2f}% Cal={ev_u7['calmar']:.2f} B26Cal={ev_u7['b26_calmar']:.2f}")

    # U5: Honest Standalone H4 Ultra-Macro WICK_RECLAIM V-Turn (aligned with um_tide >= 0.50, 168h exit, cooldown 42 H4 bars)
    u5_trades = []
    last_u5 = -999
    for hi in range(1600, len(df_4h) - 43):
        if hi - last_u5 < 42:
            continue
        ut = float(um["um_tide"][hi])
        if not (np.isfinite(ut) and abs(ut) >= 0.50):
            continue
        dv = 1 if ut > 0.0 else -1
        hit_reclaim = False
        for S in (1597, 2584, 4181, 6765, 10946, 17711):
            zv = float(um["z"][S][hi])
            if not np.isfinite(zv):
                continue
            if dv == 1 and float(um["ll"][hi]) <= zv and float(um["lc"][hi]) > zv:
                hit_reclaim = True; break
            if dv == -1 and float(um["lh"][hi]) >= zv and float(um["lc"][hi]) < zv:
                hit_reclaim = True; break
        if hit_reclaim:
            p_ent = math.exp(float(um["lc"][hi]))
            p_ex = math.exp(float(um["lc"][hi + 42]))  # 42 H4 bars = 168h (7 days)
            gr = ((p_ex - p_ent) / p_ent) if dv == 1 else ((p_ent - p_ex) / p_ent)
            blk_u5 = int(np.searchsorted([pd.Timestamp(b[2] + " 23:59:59", tz="UTC").timestamp() for b in WF_DEV_BLOCKS], int(ts_4h_close[hi]), side="left")) + 1
            u5_trades.append({"date": str(df_4h.index[hi]), "side": "L" if dv == 1 else "S", "blk": blk_u5, "gross": gr, "net40": gr - FEE_40, "net60": gr - FEE_60})
            last_u5 = hi

    u5_gp = sum(x["net40"] for x in u5_trades if x["net40"] > 0)
    u5_gl = -sum(x["net40"] for x in u5_trades if x["net40"] < 0)
    u5_conf = [x for x in u5_trades if x["blk"] >= 5]
    u5_summary = {
        "n": len(u5_trades),
        "gross_mean_pct": round(100.0 * float(np.mean([x["gross"] for x in u5_trades])), 3) if u5_trades else 0.0,
        "net40_mean_pct": round(100.0 * float(np.mean([x["net40"] for x in u5_trades])), 3) if u5_trades else 0.0,
        "net60_mean_pct": round(100.0 * float(np.mean([x["net60"] for x in u5_trades])), 3) if u5_trades else 0.0,
        "sum_net40_pct": round(100.0 * sum(x["net40"] for x in u5_trades), 2),
        "pf40": round(u5_gp / u5_gl, 2) if u5_gl > 1e-8 else 99.0,
        "wr40_pct": round(100.0 * float(np.mean([x["net40"] > 0 for x in u5_trades])), 1) if u5_trades else 0.0,
        "conf_n": len(u5_conf),
        "conf_net40_mean_pct": round(100.0 * float(np.mean([x["net40"] for x in u5_conf])), 3) if u5_conf else None,
        "long_net40_mean_pct": round(100.0 * float(np.mean([x["net40"] for x in u5_trades if x["side"] == "L"])), 3) if any(x["side"] == "L" for x in u5_trades) else None,
        "short_net40_mean_pct": round(100.0 * float(np.mean([x["net40"] for x in u5_trades if x["side"] == "S"])), 3) if any(x["side"] == "S" for x in u5_trades) else None,
    }
    print(f"  U5 Standalone WICK_RECLAIM (7d): n={u5_summary['n']} Gross={u5_summary['gross_mean_pct']:+.3f}% Net40={u5_summary['net40_mean_pct']:+.3f}% PF={u5_summary['pf40']} Conf={u5_summary['conf_net40_mean_pct']}%")

    # ==========================================================================
    # [5/6] H3: Strict Invariants, 4x4 Plateaus & Zero-32f Transfer
    # ==========================================================================
    print("[5/6] Running H3 (Causality 0.0, Log-Dual Symmetry, 4x4 Plateaus & Pure0 Transfer)...")
    t_h4 = 10000
    t_sh4 = t_h4 + 120
    df_4h_s = df_4h.iloc[: t_sh4 + 60].copy()
    df_4h_s.iloc[t_sh4:, :] *= 1.45
    um_s = compute_h4_ultramacro_state(df_4h_s)
    caus_err = max(
        abs(float(um["um_tide"][t_h4]) - float(um_s["um_tide"][t_h4])),
        abs(float(um["um_sym_pos"][t_h4]) - float(um_s["um_sym_pos"][t_h4])),
        abs(float(um["z"][6765][t_h4]) - float(um_s["z"][6765][t_h4])),
    )

    p0_px = float(df_4h["close"].iloc[0])
    lp0 = math.log(p0_px)
    df_4h_d = invert_ohlc_log_dual(df_4h.iloc[: t_sh4 + 60], p0=p0_px)
    um_d = compute_h4_ultramacro_state(df_4h_d)
    dual_feat_err = max(
        abs(float(um["um_tide"][t_h4]) + float(um_d["um_tide"][t_h4])),
        abs(float(um["um_sym_pos"][t_h4]) + float(um_d["um_sym_pos"][t_h4])),
        abs(float(um["z"][6765][t_h4]) + float(um_d["z"][6765][t_h4]) - 2.0 * lp0),
        abs(float(um["um_cross_near"][t_h4]) - float(um_d["um_cross_near"][t_h4])) if (np.isfinite(um["um_cross_near"][t_h4]) and np.isfinite(um_d["um_cross_near"][t_h4])) else 0.0,
    )

    # Dual replay check on synthetic triggered snapshot
    m_sl = (ts_1m_sec >= int(ts_4h_close[t_h4])) & (ts_1m_sec <= int(ts_4h_close[t_h4 + 10]))
    t_ms, o_ms = ts_1m_sec[m_sl], o_1m[m_sl]
    o_md = np.exp(2.0 * lp0 - np.log(o_ms))
    tl = {"entry_sec": int(t_ms[0]), "exit_sec": int(t_ms[-1]), "side": "long", "p_ent": float(o_ms[0]), "p_ex": float(o_ms[-1]), "weight": 0.40, "gross_ret": (float(o_ms[-1]) - float(o_ms[0])) / float(o_ms[0])}
    ts = {"entry_sec": int(t_ms[0]), "exit_sec": int(t_ms[-1]), "side": "short", "p_ent": float(o_md[0]), "p_ex": float(o_md[-1]), "weight": 0.40, "gross_ret": (float(o_md[0]) - float(o_md[-1])) / float(o_md[0])}
    sn_syn = [{"h_close_sec": int(t_ms[120]), "sigma_k": 0.01, "lc_h": math.log(float(o_ms[0])) + 0.025, "counter_wall_dist": 0.4, "um_tide_dir": -0.7, "um_sym_pos_dir": 1.1}]
    snd_syn = [{"h_close_sec": int(t_ms[120]), "sigma_k": 0.01, "lc_h": 2.0 * lp0 - (math.log(float(o_ms[0])) + 0.025), "counter_wall_dist": 0.4, "um_tide_dir": -0.7, "um_sym_pos_dir": 1.1}]
    rl = replay_1m_um_partial_lock(tl, 0, sn_syn, t_ms, o_ms, mode="wall", wall_tol=1.0, lock_frac=0.50)
    rs_d = replay_1m_um_partial_lock(ts, 0, snd_syn, t_ms, o_md, mode="wall", wall_tol=1.0, lock_frac=0.50)
    dual_rp_mm = int(len(rl) != len(rs_d) or any(a["exit_sec"] != b["exit_sec"] or a["exit_tag"] != b["exit_tag"] for a, b in zip(rl, rs_d)))
    dual_rp_err = max(abs(math.log(a["p_ex"]) + math.log(b["p_ex"]) - 2.0 * lp0) for a, b in zip(rl, rs_d))

    # Grid A: U1 Wall PartialLock (wall_tol x lock_frac)
    wt_g = (0.5, 1.0, 1.5, 2.0)
    lf_g = (0.35, 0.50, 0.65, 0.80)
    grid_a, ga_win = [], 0
    for wt in wt_g:
        for lf in lf_g:
            rs = exp248._eval_portfolio_1m_parent_safe(_run_u_variant(tb_v4, meta_v4, um_snaps_v4, kind="wall_lock", wall_tol=wt, lock_frac=lf), ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok = (rs["calmar"] > ev_v4["calmar"]) and (rs["b26_calmar"] > ev_v4["b26_calmar"]) and (rs["pos_blocks_of_6"] == 6)
            if ok: ga_win += 1
            grid_a.append({"wall_tol": wt, "lock_frac": lf, "calmar": rs["calmar"], "b26_calmar": rs["b26_calmar"], "tot40": rs["tot40"], "pf40": rs["pf40"], "blk": rs["pos_blocks_of_6"], "beat_both": ok})

    # Grid B: U3a CounterTide DampOnly (tide_thr x damp)
    tt_g = (0.25, 0.50, 0.75, 1.00)
    dm_g = (0.55, 0.65, 0.75, 0.85)
    grid_b, gb_win = [], 0
    for tt in tt_g:
        for dm in dm_g:
            rs = exp248._eval_portfolio_1m_parent_safe(_run_u_variant(tb_v4, meta_v4, um_snaps_v4, kind="tide_damp", tide_thr=tt, damp=dm), ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok = (rs["calmar"] > ev_v4["calmar"]) and (rs["b26_calmar"] > ev_v4["b26_calmar"]) and (rs["pos_blocks_of_6"] == 6)
            if ok: gb_win += 1
            grid_b.append({"tide_thr": tt, "damp": dm, "calmar": rs["calmar"], "b26_calmar": rs["b26_calmar"], "tot40": rs["tot40"], "pf40": rs["pf40"], "blk": rs["pos_blocks_of_6"], "beat_both": ok})

    # Grid C: U2 SymAxis Lock (sym_thr x lock_frac)
    st_g = (0.70, 0.85, 1.00, 1.15)
    grid_c, gc_win = [], 0
    for st in st_g:
        for lf in lf_g:
            rs = exp248._eval_portfolio_1m_parent_safe(_run_u_variant(tb_v4, meta_v4, um_snaps_v4, kind="sym_lock", sym_thr=st, lock_frac=lf), ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok = (rs["calmar"] > ev_v4["calmar"]) and (rs["b26_calmar"] > ev_v4["b26_calmar"]) and (rs["pos_blocks_of_6"] == 6)
            if ok: gc_win += 1
            grid_c.append({"sym_thr": st, "lock_frac": lf, "calmar": rs["calmar"], "b26_calmar": rs["b26_calmar"], "tot40": rs["tot40"], "pf40": rs["pf40"], "blk": rs["pos_blocks_of_6"], "beat_both": ok})

    print(f"  Grid A (U1 WallLock): {ga_win}/16 | Grid B (U3a TideDamp): {gb_win}/16 | Grid C (U2 SymLock): {gc_win}/16")

    # Zero-32f transfer
    p0_res = {"P0_CS35_V4_Baseline": ev_p0_v4}
    for vn, kw in (
        ("P0_U1_UM_Wall_PartialLock", dict(kind="wall_lock", wall_tol=1.0, lock_frac=0.50)),
        ("P0_U2_UM_SymAxis_Lock", dict(kind="sym_lock", sym_thr=0.85, lock_frac=0.50)),
        ("P0_U3a_UM_CounterTide_Damp", dict(kind="tide_damp", tide_thr=0.50, damp=0.70)),
        ("P0_U3b_UM_Tide_DampBoost", dict(kind="tide_damp_boost", tide_thr=0.50, damp=0.70, boost=1.10)),
        ("P0_U4_UM_SymCeiling_Damp", dict(kind="sym_ceil_damp", rim_thr=0.85, damp=0.65)),
    ):
        p0_res[vn] = exp248._eval_portfolio_1m_parent_safe(_run_u_variant(tb_p0_v4, meta_p0, um_snaps_p0, **kw), ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
        r = p0_res[vn]
        print(f"  {vn:31s}: PF={r['pf40']:.2f} Tot={r['tot40']:+.2f}% Cal={r['calmar']:.2f} B26Cal={r['b26_calmar']:.2f} Blk={r['pos_blocks_of_6']}/6")

    # ==========================================================================
    # [6/6] Plots & metrics.json
    # ==========================================================================
    print("[6/6] Saving plots & metrics.json...")
    # Plot 1: H1 Cohort Separation + Missed V-turn Lift vs Base Rate + Tide PF
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))
    ckeys = ["WIN", "GIVEBACK_ALL", "LOSS_NONCHASED"]
    clbls = [f"WIN\n(n={h1_cohorts['WIN']['n']})", f"GIVEBACK\n(n={h1_cohorts['GIVEBACK_ALL']['n']})", f"非追撃LOSS\n(n={h1_cohorts['LOSS_NONCHASED']['n']})"]
    xc = np.arange(3)
    axes[0].bar(xc - 0.24, [h1_cohorts[k]["counter_tide_pct"] or 0.0 for k in ckeys], 0.22, label="逆潮 (dir×tide<-0.25)", color="#d64550")
    axes[0].bar(xc,        [h1_cohorts[k]["en_cwall_le2_pct"] or 0.0 for k in ckeys], 0.22, label="入口で逆傾き壁<=2A", color="#e67e22")
    axes[0].bar(xc + 0.24, [h1_cohorts[k]["en_rim_ge085_pct"] or 0.0 for k in ckeys], 0.22, label="対称外縁>=0.85", color="#805ad5")
    axes[0].set_xticks(xc); axes[0].set_xticklabels(clbls)
    axes[0].set_ylabel("該当率 (%)"); axes[0].set_ylim(0, max(65, max(h1_cohorts[k]["counter_tide_pct"] or 0 for k in ckeys) + 20))
    axes[0].set_title("トレード類型別の超長期 H4 状態", fontweight="bold")
    axes[0].legend(fontsize=6.9, loc="upper left"); axes[0].grid(axis="y", alpha=0.25)

    # Panel 1: Missed V-turn lift vs H4 unconditional base rate
    m_lbls = ["H4無条件\n基準率", f"見送り全件\n(n={len(missed_details)})", f"V字1波\n(n={len(ms_vturn)})", f"低ボラ起点\n(n={len(ms_lowvol)})"]
    xm = np.arange(4)
    br = h1_missed_summary["base_rate_h4"]
    near_vals = [br["near_le_15atr_pct"], h1_missed_summary["ALL_MISSED"]["near_le_15atr_pct"], h1_missed_summary["VTURN_POS_NEG"]["near_le_15atr_pct"], h1_missed_summary["LOWVOL_MISSED"]["near_le_15atr_pct"]]
    tide_vals = [br["tide_pos_ge025_pct"], h1_missed_summary["ALL_MISSED"]["tide_aligned_pct"], h1_missed_summary["VTURN_POS_NEG"]["tide_aligned_pct"], h1_missed_summary["LOWVOL_MISSED"]["tide_aligned_pct"]]
    axes[1].bar(xm - 0.18, near_vals, 0.34, label="H4 ZLEMA <=1.5A 近接", color="#1f9d6b")
    axes[1].bar(xm + 0.18, tide_vals, 0.34, label="超長期 tide と同方向", color="#2b6cb0")
    axes[1].set_xticks(xm); axes[1].set_xticklabels(m_lbls, fontsize=7.4)
    axes[1].set_ylabel("該当率 (%)"); axes[1].set_ylim(0, 100)
    axes[1].set_title("見送り大相場 vs 無条件基準率", fontweight="bold")
    axes[1].legend(fontsize=7.0, loc="upper left"); axes[1].grid(axis="y", alpha=0.25)

    # Panel 2: PF40 & Sum Net40 by UM tide alignment
    tk = ["WITH_UM_TIDE", "COUNTER_UM_TIDE"]
    tl_b = [f"順潮 (n={h1_cohorts['WITH_UM_TIDE']['n']})", f"逆潮 (n={h1_cohorts['COUNTER_UM_TIDE']['n']})"]
    xt = np.arange(2)
    b_pf = axes[2].bar(xt, [h1_cohorts[k]["pf40"] for k in tk], 0.48, color=["#1f9d6b", "#d64550"], alpha=0.9)
    for br_i, k in zip(b_pf, tk):
        v = h1_cohorts[k]["pf40"]
        axes[2].text(br_i.get_x() + br_i.get_width() / 2.0, v + 0.12, f"PF {v:.2f}\n({h1_cohorts[k]['sum_net40']:+.1f}%)", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    axes[2].set_xticks(xt); axes[2].set_xticklabels(tl_b)
    axes[2].set_ylabel("PF40"); axes[2].set_ylim(0, max(h1_cohorts[k]["pf40"] for k in tk) * 1.28)
    axes[2].set_title("超長期 H4 tide 順逆別の成績", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("CS-38 H1: 超長期 H4 ZLEMA (610..17711) による未解決4類型の分離力監査", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "obs_cs38_h1_ultramacro_case_anatomy.png")
    plt.close(fig)

    # Plot 2: H2 Portfolio Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.2))
    show_k = ["CS35_V4_Baseline", "CS38_U1_UM_Wall_PartialLock", "CS38_U2_UM_SymAxis_Lock",
              "CS38_U3a_UM_CounterTide_Damp", "CS38_U3b_UM_Tide_DampBoost", "CS38_U4_UM_SymCeiling_Damp",
              "CS35_V6_Baseline", "CS38_U6_BestU_Plus_V6", "CS37_E5a_Baseline", "CS38_U7_BestU_Plus_E5a"]
    show_l = ["CS35_V4 (基準)", "U1 逆傾き壁ロック", "U2 逆潮×外縁ロック", "U3a 逆潮減額のみ",
              "U3b 逆潮減額+順潮増額", "U4 対称外縁減額", "CS35_V6 (基準)", "U6 BestU+V6",
              "CS37_E5a (基準)", "U7 BestU+E5a"]
    yp = np.arange(len(show_k))
    axes[0].barh(yp - 0.18, [h2_res[k]["calmar"] for k in show_k], 0.34, label="Full Calmar", color="#2b6cb0")
    axes[0].barh(yp + 0.18, [h2_res[k]["b26_calmar"] for k in show_k], 0.34, label="B26 Calmar", color="#1f9d6b")
    axes[0].axvline(ev_v4["calmar"], color="#2b6cb0", linestyle="--", linewidth=0.9, alpha=0.6)
    axes[0].axvline(ev_v4["b26_calmar"], color="#1f9d6b", linestyle="--", linewidth=0.9, alpha=0.6)
    axes[0].set_yticks(yp); axes[0].set_yticklabels(show_l, fontsize=7.4)
    axes[0].invert_yaxis(); axes[0].set_xlim(0, max(max(h2_res[k]["calmar"], h2_res[k]["b26_calmar"]) for k in show_k) * 1.15)
    axes[0].set_xlabel("Calmar Ratio"); axes[0].set_title("Full / B26 Calmar 比較", fontweight="bold")
    axes[0].legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False); axes[0].grid(axis="x", alpha=0.25)

    tots = [h2_res[k]["tot40"] for k in show_k]
    cols = ["#718096" if "Baseline" in k else ("#1f9d6b" if h2_res[k]["tot40"] >= ev_v4["tot40"] else "#e67e22") for k in show_k]
    bars = axes[1].barh(yp, tots, 0.56, color=cols, alpha=0.9)
    axes[1].axvline(ev_v4["tot40"], color="#222222", linestyle="--", linewidth=1.0, label=f"V4基準 {ev_v4['tot40']:+.1f}%")
    for br_i, v in zip(bars, tots):
        axes[1].text(v + 2.0, br_i.get_y() + br_i.get_height() / 2.0, f"{v:+.1f}%", va="center", fontsize=7.2)
    axes[1].set_yticks(yp); axes[1].set_yticklabels(show_l, fontsize=7.4)
    axes[1].invert_yaxis(); axes[1].set_xlim(0, max(tots) * 1.18)
    axes[1].set_xlabel("累積 Net40 (%)"); axes[1].set_title("累積リターン Tot40 比較", fontweight="bold")
    axes[1].legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False); axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("CS-38 H2: 超長期 H4 ZLEMA 介入バリアント 1m MTM 比較", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(PLOTS_DIR / "obs_cs38_h2_ultramacro_portfolios.png")
    plt.close(fig)

    # Plot 3: Three 4x4 Plateaus
    def _draw_p(ax, rows, x_lbls, y_lbls, xt, yt, title):
        mat = np.array([[c["calmar"] for c in rows[i * 4 : (i + 1) * 4]] for i in range(4)])
        vmin, vmax = float(np.min(mat)), float(np.max(mat))
        span = max(vmax - vmin, 1e-8)
        im = ax.imshow(mat, cmap="YlGn", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(4)); ax.set_xticklabels(x_lbls)
        ax.set_yticks(range(4)); ax.set_yticklabels(y_lbls)
        ax.set_xlabel(xt); ax.set_ylabel(yt); ax.set_title(title, fontweight="bold", fontsize=9.1)
        for i in range(4):
            for j in range(4):
                c = rows[i * 4 + j]
                tcol = "#ffffff" if ((mat[i, j] - vmin) / span) >= 0.56 else "#1a202c"
                ax.text(j, i, f"{c['calmar']:.2f}\nB26:{c['b26_calmar']:.2f}{'★' if c['beat_both'] else ''}",
                        ha="center", va="center", fontsize=6.9, color=tcol, fontweight="bold" if c["beat_both"] else "normal")
        return im

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))
    im_a = _draw_p(axes[0], grid_a, [f"{f:.2f}" for f in lf_g], [f"{w:.1f}A" for w in wt_g], "部分利確率 (lock_frac)", "壁距離閾値 (ATR_4h)", f"Grid A (U1 逆傾き壁): 両軸 {ga_win}/16")
    fig.colorbar(im_a, ax=axes[0], shrink=0.80)
    im_b = _draw_p(axes[1], grid_b, [f"{d:.2f}" for d in dm_g], [f"{t:.2f}" for t in tt_g], "減額倍率 (damp)", "逆潮閾値 (tide_thr)", f"Grid B (U3a 逆潮減額): 両軸 {gb_win}/16")
    fig.colorbar(im_b, ax=axes[1], shrink=0.80)
    im_c = _draw_p(axes[2], grid_c, [f"{f:.2f}" for f in lf_g], [f"{s:.2f}" for s in st_g], "部分利確率 (lock_frac)", "対称外縁閾値 (|sym|)", f"Grid C (U2 対称外縁): 両軸 {gc_win}/16")
    fig.colorbar(im_c, ax=axes[2], shrink=0.80)

    fig.suptitle(f"CS-38 H3: 超長期 H4 ZLEMA 4×4 感度プラトー (基準 CS35_V4: Cal {ev_v4['calmar']:.2f} / B26Cal {ev_v4['b26_calmar']:.2f})", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "obs_cs38_h3_ultramacro_plateaus.png")
    plt.close(fig)

    metrics = {
        "experiment_id": "268-cs38-ultramacro-h4-zlema-unresolved-audit",
        "issue": 268,
        "holdout_max_utc": str(df_1h.index.max()),
        "warmup_report": warmup_report,
        "invariants": {
            "causality_max_diff": float(caus_err),
            "dual_feat_err": float(dual_feat_err),
            "dual_replay_log_err": float(dual_rp_err),
            "dual_replay_discrete_mismatches": int(dual_rp_mm),
        },
        "h1_key_trade_cases": key_trade_cases,
        "h1_cohorts": h1_cohorts,
        "h1_missed_summary": h1_missed_summary,
        "h2_portfolios": h2_res,
        "best_u_name": best_u_name,
        "h2_u5_standalone": u5_summary,
        "h3_grid_a_u1_wins_of_16": ga_win,
        "h3_grid_a_u1": grid_a,
        "h3_grid_b_u3a_wins_of_16": gb_win,
        "h3_grid_b_u3a": grid_b,
        "h3_grid_c_u2_wins_of_16": gc_win,
        "h3_grid_c_u2": grid_c,
        "h3_p0_transfer": p0_res,
        "elapsed_s": round(time.time() - t0_all, 1),
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(_clean_json(metrics), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE CS-38 in {metrics['elapsed_s']}s | inv={metrics['invariants']} | GA={ga_win}/16 | GB={gb_win}/16 | GC={gc_win}/16")


if __name__ == "__main__":
    main()
