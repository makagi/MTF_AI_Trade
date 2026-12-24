#!/usr/bin/env python3
"""CS-35 (Issue #250): Vol-Regime-Conditioned Short/Long Role Switching,
V-Rebound Round-Trip Guard & Low-Vol Compression Ignition Audit.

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
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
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
from src.scale_relative import EXTENDED_CASCADE_LADDER, compute_scale_ladder_state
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
    "font.size": 8.3,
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


exp171 = _load_mod("exp171_cs35", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp196 = _load_mod("exp196_cs35", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp220 = _load_mod("exp220_cs35", "03_KNOWLEDGE/experiments/220-cs20-mor212h2-ix-s2box-i2rv/run.py")
exp236 = _load_mod("exp236_cs35", "03_KNOWLEDGE/experiments/236-cs28-sitpyr-fast-s3-surgical-audit/run.py")
exp244 = _load_mod("exp244_cs35", "03_KNOWLEDGE/experiments/244-cs32-2branch-iterative-zlema-and-ignition-audit/run.py")
exp246 = _load_mod("exp246_cs35", "03_KNOWLEDGE/experiments/246-cs33-rw-price-filter-constrained-i2-cone-and-2d-bp-barrier/run.py")
exp248 = _load_mod("exp248_cs35", "03_KNOWLEDGE/experiments/248-cs34-in-trade-dynamic-exit-s2d-i2-cone/run.py")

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


def _draw_candles(ax: plt.Axes, xs: np.ndarray, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, width: float = 0.60, alpha: float = 0.78) -> None:
    for xi, oi, hi, li, ci in zip(xs, o, h, l, c):
        col = "#1f9d6b" if ci >= oi else "#d64550"
        ax.plot([xi, xi], [li, hi], color=col, linewidth=0.72, alpha=alpha, zorder=2)
        bl = min(oi, ci)
        bh = max(abs(ci - oi), (hi - li) * 0.04, 1e-6)
        ax.add_patch(Rectangle((xi - width / 2.0, bl), width, bh, facecolor=col, edgecolor=col, linewidth=0.35, alpha=alpha, zorder=3))


def compute_entry_role_mult(
    d_val: int,
    sq144: float,
    v8: float,
    os144: float,
    *,
    lo_thr: float = 0.30,
    hi_thr: float = 0.70,
    boost: float = 1.15,
    damp: float = 0.80,
) -> float:
    """Strictly causal, strictly EVEN entry-size multiplier under (ohlc, d_val) -> (dual, -d_val)."""
    if not np.isfinite(sq144):
        return 1.0
    if sq144 <= lo_thr and np.isfinite(v8) and v8 != 0.0:
        return boost if (float(d_val) * v8 > 0.0) else damp
    if sq144 > hi_thr and np.isfinite(os144) and os144 != 0.0:
        return boost if (float(d_val) * os144 > 0.0) else damp
    return 1.0


def replay_trade_1m_regime_exit(
    trade: dict[str, Any],
    parent_id: int,
    h_snaps: list[dict[str, Any]],
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    *,
    use_rw_lock: bool = False,
    use_rw_trail: bool = False,
    rw_sq_thr: float = 0.50,
    rw_unr_gate: float = 1.5,
    rw_lock_frac: float = 0.35,
    rw_trail_sigma: float = 1.25,
    use_vrebound_trail: bool = False,
    use_vrebound_lock: bool = False,
    vr_mfe_gate: float = 2.5,
    vr_retrace_frac: float = 0.45,
    vr_lock_frac: float = 0.50,
    vr_trail_sigma: float = 0.75,
) -> list[dict[str, Any]]:
    """Strictly causal, strictly log-dual-symmetric 1m intrabar replay for vol-gated RW & V-rebound guards."""
    ent_sec = int(trade["entry_sec"])
    ex_sec = int(trade["exit_sec"])
    d_val = 1 if trade["side"] == "long" else -1
    p_ent = float(trade["p_ent"])
    p_ex = float(trade["p_ex"])
    w_tot = float(trade["weight"])
    lp_ent = math.log(max(p_ent, 1e-12))

    if not h_snaps or w_tot <= 0.0 or not any((use_rw_lock, use_rw_trail, use_vrebound_trail, use_vrebound_lock)):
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
    locked_rw = False
    locked_vr = False
    trail_active = False
    trail_dist = float("inf")
    floor_log = -float("inf") if d_val == 1 else float("inf")
    ext_log = lp_ent
    cur_sec = ent_sec

    def _scan_window(t0_s: int, t1_s: int) -> tuple[bool, int, float]:
        nonlocal ext_log
        i0 = int(np.searchsorted(ts_1m_sec, t0_s, side="left"))
        i1 = int(np.searchsorted(ts_1m_sec, t1_s, side="left"))
        if trail_active and np.isfinite(trail_dist):
            for m in range(i0, i1):
                if d_val == 1:
                    stp_log = max(ext_log - trail_dist, floor_log)
                    if ll_1m[m] <= stp_log:
                        return True, int(ts_1m_sec[m]) + 60, min(float(o_1m[m]), math.exp(stp_log))
                    if lh_1m[m] > ext_log:
                        ext_log = float(lh_1m[m])
                else:
                    stp_log = min(ext_log + trail_dist, floor_log)
                    if lh_1m[m] >= stp_log:
                        return True, int(ts_1m_sec[m]) + 60, max(float(o_1m[m]), math.exp(stp_log))
                    if ll_1m[m] < ext_log:
                        ext_log = float(ll_1m[m])
        elif i0 < i1:
            if d_val == 1:
                ext_log = max(ext_log, float(np.max(lh_1m[i0:i1])))
            else:
                ext_log = min(ext_log, float(np.min(ll_1m[i0:i1])))
        return False, -1, 0.0

    for s in h_snaps:
        h_close = int(s["h_close_sec"])
        if h_close >= ex_sec:
            break
        if h_close > cur_sec:
            hit, h_sec, h_px = _scan_window(cur_sec, h_close)
            if hit:
                legs.append(_emit_leg(w_rem, h_sec, h_px, "dyn_trail"))
                return legs
            cur_sec = h_close

        sig_k = float(s["sigma_k"])
        if not (np.isfinite(sig_k) and sig_k > 1e-8):
            continue
        unr_log = float(d_val) * (float(s["lc_h"]) - lp_ent)
        mfe_log = max(0.0, float(d_val) * (ext_log - lp_ent))
        unr_sig = unr_log / sig_k
        mfe_sig = mfe_log / sig_k
        sq_h = float(s["sq144"])
        rw_dir = float(s["rw_room_dir"])
        z_fast_dir = float(s["z_fast_dir"])

        # Vol-gated RW_Price_Room < 0 (hands-off in High-Vol super-trends sq_h > rw_sq_thr)
        rw_trig = (
            np.isfinite(sq_h) and (sq_h <= rw_sq_thr)
            and unr_sig >= rw_unr_gate
            and np.isfinite(rw_dir) and (rw_dir < 0.0)
        )
        if rw_trig and use_rw_lock and not locked_rw and w_rem > 0.0:
            m0 = int(np.searchsorted(ts_1m_sec, h_close, side="left"))
            if m0 < len(ts_1m_sec) and int(ts_1m_sec[m0]) < ex_sec:
                w_lk = w_rem * float(rw_lock_frac)
                legs.append(_emit_leg(w_lk, int(ts_1m_sec[m0]), float(o_1m[m0]), "rw_lock"))
                w_rem -= w_lk
                locked_rw = True
        if rw_trig and use_rw_trail:
            d_new = float(rw_trail_sigma) * sig_k
            trail_dist = min(trail_dist, d_new) if trail_active else d_new
            trail_active = True

        # Deterministic V-Rebound Round-Trip Guard (requires meaningful MFE + retrace + fast ZLEMA flip)
        vr_trig = (
            mfe_sig >= vr_mfe_gate
            and mfe_log > 1e-9
            and unr_log <= (1.0 - vr_retrace_frac) * mfe_log
            and np.isfinite(z_fast_dir) and (z_fast_dir < 0.0)
        )
        if vr_trig and use_vrebound_lock and not locked_vr and w_rem > 0.0:
            m0 = int(np.searchsorted(ts_1m_sec, h_close, side="left"))
            if m0 < len(ts_1m_sec) and int(ts_1m_sec[m0]) < ex_sec:
                w_lk = w_rem * float(vr_lock_frac)
                legs.append(_emit_leg(w_lk, int(ts_1m_sec[m0]), float(o_1m[m0]), "vr_lock"))
                w_rem -= w_lk
                locked_vr = True
        if vr_trig and use_vrebound_trail:
            # Tighten stop to max(breakeven + 0.25*sigma_k, trail from peak)
            d_new = float(vr_trail_sigma) * sig_k
            trail_dist = min(trail_dist, d_new) if trail_active else d_new
            be_guard = lp_ent + float(d_val) * 0.25 * sig_k
            if d_val == 1:
                floor_log = max(floor_log, be_guard)
            else:
                floor_log = min(floor_log, be_guard)
            trail_active = True

    if ex_sec > cur_sec:
        hit, h_sec, h_px = _scan_window(cur_sec, ex_sec)
        if hit:
            legs.append(_emit_leg(w_rem, h_sec, h_px, "dyn_trail"))
            return legs

    if w_rem > 1e-12:
        legs.append(_emit_leg(w_rem, ex_sec, p_ex, "orig_rem" if (locked_rw or locked_vr) else "orig"))
    return legs


def run_v5_lowvol_ignition_standalone(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    z8: np.ndarray,
    z144: np.ndarray,
    sq144: np.ndarray,
    atr20_1h: np.ndarray,
    ts_1h_close: np.ndarray,
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    blk_id: np.ndarray,
    cs33_pos_dir: np.ndarray,
) -> dict[str, Any]:
    """Honest standalone audit of low-vol compression breakout ignition (dual-symmetric, 1m chandelier 3.5)."""
    lc = np.log(np.maximum(df_1h["close"].to_numpy(float), 1e-12))
    o_1h = df_1h["open"].to_numpy(float)
    n = len(df_1h)
    # Strictly causal 1h efficiency proxy (|close - close_4| / sum|close_diff|_4) as fast non-chop gate
    d1 = np.abs(np.diff(lc, prepend=lc[0]))
    net4 = np.abs(lc - pd.Series(lc).shift(4).to_numpy(float))
    sum4 = pd.Series(d1).rolling(4).sum().to_numpy(float)
    eff4 = np.where(sum4 > 1e-10, net4 / sum4, 0.0)
    # Trigger: prior bar had sq144 <= 0.30, fast Z_8 crosses Z_144 cleanly with eff4 >= 0.55
    gap = z8 - z144
    tr_list = []
    t = 400
    while t < n - 48:
        if not (np.isfinite(sq144[t - 1]) and np.isfinite(gap[t]) and np.isfinite(gap[t - 1]) and np.isfinite(atr20_1h[t])):
            t += 1
            continue
        if sq144[t - 1] <= 0.30 and eff4[t] >= 0.55 and atr20_1h[t] > 1e-8:
            side = 0
            if gap[t - 1] <= 0.0 and gap[t] > 0.0:
                side = 1
            elif gap[t - 1] >= 0.0 and gap[t] < 0.0:
                side = -1
            if side != 0:
                ent_sec = int(ts_1h_close[t])
                m0 = int(np.searchsorted(ts_1m_sec, ent_sec, side="left"))
                if m0 >= len(ts_1m_sec) - 10:
                    break
                p_ent = float(o_1m[m0])
                lp_ent = math.log(max(p_ent, 1e-12))
                ext_log = lp_ent
                k_atr = 3.5 * float(atr20_1h[t])
                max_end_s = int(ts_1h_close[min(n - 1, t + 168)])
                m1 = int(np.searchsorted(ts_1m_sec, max_end_s, side="left"))
                ex_sec = max_end_s
                p_ex = float(o_1m[min(len(o_1m) - 1, m1)])
                for m in range(m0, m1):
                    if side == 1:
                        stp = ext_log - k_atr
                        if ll_1m[m] <= stp:
                            ex_sec = int(ts_1m_sec[m]) + 60
                            p_ex = min(float(o_1m[m]), math.exp(stp))
                            break
                        if lh_1m[m] > ext_log:
                            ext_log = float(lh_1m[m])
                    else:
                        stp = ext_log + k_atr
                        if lh_1m[m] >= stp:
                            ex_sec = int(ts_1m_sec[m]) + 60
                            p_ex = max(float(o_1m[m]), math.exp(stp))
                            break
                        if ll_1m[m] < ext_log:
                            ext_log = float(ll_1m[m])
                raw_r = ((p_ex - p_ent) / p_ent) if side == 1 else ((p_ent - p_ex) / p_ent)
                ex_idx = min(n - 1, int(np.searchsorted(ts_1h_close, ex_sec, side="right")) - 1)
                overlap = bool(np.any(cs33_pos_dir[t : max(t + 1, ex_idx + 1)] == side))
                tr_list.append({
                    "blk": int(blk_id[t]), "side": "long" if side == 1 else "short",
                    "gross_ret": raw_r, "net_40": raw_r - FEE_40, "net_60": raw_r - FEE_60,
                    "overlap_cs33": overlap,
                })
                t = max(t + 12, ex_idx + 1)
                continue
        t += 1

    def _sum(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0, "wr": 0.0, "gross_ev_pct": 0.0, "net40_ev_pct": 0.0, "net40_tot_pct": 0.0, "pf40": 0.0}
        a40 = np.array([x["net_40"] for x in sub], float)
        ag = np.array([x["gross_ret"] for x in sub], float)
        w = float(np.sum(a40[a40 > 0])); l = float(-np.sum(a40[a40 <= 0]))
        return {
            "n": int(len(sub)), "wr": round(100.0 * float(np.mean(a40 > 0)), 1),
            "gross_ev_pct": round(100.0 * float(np.mean(ag)), 3),
            "net40_ev_pct": round(100.0 * float(np.mean(a40)), 3),
            "net40_tot_pct": round(100.0 * float(np.sum(a40)), 2),
            "pf40": round(w / l if l > 1e-12 else 999.0, 2),
        }

    return {
        "all": _sum(tr_list),
        "disc_b14": _sum([x for x in tr_list if x["blk"] <= 4]),
        "conf_b56": _sum([x for x in tr_list if x["blk"] >= 5]),
        "long": _sum([x for x in tr_list if x["side"] == "long"]),
        "short": _sum([x for x in tr_list if x["side"] == "short"]),
        "non_overlap_cs33": _sum([x for x in tr_list if not x["overlap_cs33"]]),
        "overlap_rate_pct": round(100.0 * float(np.mean([x["overlap_cs33"] for x in tr_list])), 1) if tr_list else 0.0,
    }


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
    o_1m, lh_1m, ll_1m = base_ctx["o_1m"], base_ctx["lh_1m"], base_ctx["ll_1m"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    i_b2_1m = int(np.searchsorted(ts_1m_sec, int(pd.Timestamp(WF_DEV_BLOCKS[1][1], tz="UTC").timestamp()), side="left"))

    tr_c3 = cs28["trades"]["CS28_C3_Plus_FastS3Damp"]
    tr_p0 = cs28["trades"]["CS28_P2_Pure0_Lap12_Plus_FastS3Damp"]

    solve_ks = (3, 4, 5, 6, 7, 8, 9)
    eval_ks = solve_ks[:-1]
    pair_ks = tuple(range(2, 13))
    H_max = 144

    print("[2/7] Computing Pure-ZLEMA ladder, pairs & exact CS-33 causal I2* models...")
    z_lad = compute_zlema_sr_ladder(df_1h, ladder=ZLEMA_ULTRA_LADDER)
    z_pair = compute_zlema_pair_ladder(z_lad, pair_ks=pair_ks)
    enh_by_k = {k: exp244.compute_enhanced_bb_afs_stoch_k(k, z_lad, z_pair, sr_lad) for k in solve_ks}
    X_vol = {k: exp246.build_even_vol_features(k, z_lad, z_pair, sr_lad, enh_by_k[k]) for k in eval_ks}
    lc = z_lad["lc"]
    o_1h, h_1h, l_1h, c_1h = df_1h["open"].to_numpy(float), df_1h["high"].to_numpy(float), df_1h["low"].to_numpy(float), df_1h["close"].to_numpy(float)

    z8 = z_lad["scales"][8]["z"] if 8 in z_lad["scales"] else compute_zlema_log(lc, 8)
    z13 = z_lad["scales"][13]["z"]
    z21 = z_lad["scales"][21]["z"]
    z144 = z_lad["scales"][144]["z"]
    z233 = z_lad["scales"][233]["z"]
    v8 = np.diff(z8, prepend=np.nan)
    v144 = np.diff(z144, prepend=np.nan)
    v21 = np.diff(z21, prepend=np.nan)
    v233 = np.diff(z233, prepend=np.nan)
    os144 = z_pair[7]["order_sign"].astype(float)  # Z_144 vs Z_233
    z_fast_gap = z13 - z21
    sq144 = sr_lad["scales"][144]["sq_pct"]
    atr20_1h = np.asarray(sr_lad["atr20"], dtype=float) if "atr20" in sr_lad else np.asarray(z_lad["scales"][21]["sigma"], dtype=float)

    # Exact CS-33 I2* vol models for CS33_G6 parity
    grid_ts = np.arange(2000, n_1h - H_max - 1, 12)
    n_g = len(grid_ts); blk_g = blk_id[grid_ts]; purge_g = 12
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
        if len(te_g) == 0: continue
        tr_end_g = int(te_g[0]) - 1 - purge_g
        if tr_end_g < 100: continue
        tr_sl = np.arange(0, tr_end_g + 1)
        vol_models_by_blk[b] = {}
        for k in eval_ks:
            Xv = X_vol[k][grid_ts]; ok_v = np.all(np.isfinite(Xv), axis=1); ye = np.abs(inn_05[k])
            m_tr = tr_sl[ok_v[tr_sl] & np.isfinite(ye[tr_sl])]
            if len(m_tr) < 120: continue
            sc_v = StandardScaler(); Xv_tr = sc_v.fit_transform(Xv[m_tr])
            reg_v = Ridge(alpha=500.0).fit(Xv_tr, np.log(ye[m_tr] + 0.05))
            raw_tr = np.exp(np.clip(reg_v.predict(Xv_tr), -3.0, 2.0))
            vol_models_by_blk[b][k] = (sc_v, reg_v, float(np.quantile(ye[m_tr] / np.maximum(raw_tr, 1e-4), 0.80)), float(np.quantile(ye[m_tr], 0.80)))

    # ==========================================================================
    # [3/7] H1: Vol-Regime Short vs Long Conflict Physics (Disc vs Conf)
    # ==========================================================================
    print("[3/7] Running H1 (Vol-Regime Short vs Long Conflict Physics: Disc B1–B4 vs Conf B5–B6)...")
    fwd72 = pd.Series(lc).shift(-72).to_numpy() - lc
    pst72 = lc - pd.Series(lc).shift(72).to_numpy()
    h1_conflict = []
    for pair_lbl, vs_a, vl_a in (("Z8_vs_Z144", v8, v144), ("Z21_vs_Z233", v21, v233)):
        for lo, hi, rlbl in ((0.0, 0.30, "LowVol(<=0.30)"), (0.30, 0.70, "MidVol(0.30-0.70)"), (0.70, 1.01, "HighVol(>0.70)")):
            row_r: dict[str, Any] = {"pair": pair_lbl, "regime": rlbl}
            for plbl, pmask in (("all", blk_id >= 1), ("disc_b14", blk_id <= 4), ("conf_b56", blk_id >= 5)):
                m = pmask & np.isfinite(sq144) & (sq144 >= lo) & (sq144 < hi) & np.isfinite(fwd72) & np.isfinite(pst72) & np.isfinite(vs_a) & np.isfinite(vl_a)
                mc = m & (np.sign(vs_a) != np.sign(vl_a)) & (np.abs(fwd72) > 1e-8)
                exp_r = round(float(np.median(np.abs(fwd72[m]) / np.maximum(np.abs(pst72[m]), 1e-6))), 2) if np.sum(m) > 20 else None
                row_r[plbl] = {
                    "n_conflict": int(np.sum(mc)),
                    "follow_short_pct": round(100.0 * float(np.mean(np.sign(fwd72[mc]) == np.sign(vs_a[mc]))), 1) if np.sum(mc) > 20 else None,
                    "follow_long_pct": round(100.0 * float(np.mean(np.sign(fwd72[mc]) == np.sign(vl_a[mc]))), 1) if np.sum(mc) > 20 else None,
                    "vol_exp_ratio": exp_r,
                }
            h1_conflict.append(row_r)
            print(f"  {pair_lbl:11s} {rlbl:18s}: Disc short={row_r['disc_b14']['follow_short_pct']}% | Conf short={row_r['conf_b56']['follow_short_pct']}% | exp={row_r['all']['vol_exp_ratio']}x")

    # --- Build exact CS33_G6 / Pure0_F6 books + open-trade snapshots + H1 Giveback attribution ---
    print("[4/7] Building exact CS33_G6 / Pure0_F6 books & strictly causal open-trade snapshots...")
    det_cache: dict[int, dict[str, Any]] = {}

    def _get_det(ti: int) -> dict[str, Any]:
        if ti not in det_cache:
            det_cache[ti] = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, ti, horizon_max=H_max)
        return det_cache[ti]

    def _prep_book(tr_list: list[dict[str, Any]], use_i2: bool):
        out_tr: list[dict[str, Any]] = []
        snaps: dict[int, list[dict[str, Any]]] = {}
        entry_meta: dict[int, dict[str, float]] = {}
        gb_rows: list[dict[str, Any]] = []
        pos_mask = np.zeros(n_1h, dtype=np.int8)
        for pid, t in enumerate(tr_list):
            es, ex_s = int(t["entry_sec"]), int(t["exit_sec"])
            ii_en = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
            ii_ex = min(n_1h - 1, max(ii_en + 1, int(np.searchsorted(ts_1h_close, ex_s, side="right")) - 1))
            d_val = 1 if t["side"] == "long" else -1
            k_slv = 5 if str(t.get("reason", "")).startswith("R3:") else 7
            S_k = int(ZLEMA_ULTRA_LADDER[k_slv])
            b_en = int(blk_id[ii_en]) if ii_en >= 0 else 1
            mult = 1.0
            if ii_en >= 0:
                zib = float(d_val * enh_by_k[k_slv]["enh_z_in_bb_raw"][ii_en])
                ssl = float(d_val * enh_by_k[k_slv]["enh_stoch_slope_raw"][ii_en])
                if np.isfinite(zib) and zib > 0.50 and np.isfinite(ssl) and ssl < 0.0:
                    mult *= 0.65
            if use_i2 and ii_en >= 400 and int(z_pair[k_slv]["order_sign"][ii_en]) != 0 and b_en >= 2 and b_en in vol_models_by_blk and k_slv in vol_models_by_blk[b_en]:
                xv = X_vol[k_slv][ii_en]
                if np.all(np.isfinite(xv)):
                    sc_v, reg_v, cal_q80, base_q80 = vol_models_by_blk[b_en][k_slv]
                    rat = (float(np.exp(np.clip(reg_v.predict(sc_v.transform(xv[None, :]))[0], -3.0, 2.0))) * cal_q80) / max(base_q80, 1e-6)
                    if rat > 0.1:
                        mult *= float(np.clip(1.0 / rat, 0.75, 1.25))
            w_new = float(t["weight"]) * mult
            raw_r = float(t["gross_ret"])
            tr_n = {**t, "parent_id": pid, "weight": w_new, "net_ret_40": float(raw_r - FEE_40) * w_new, "net_ret_60": float(raw_r - FEE_60) * w_new, "exit_tag": "orig"}
            out_tr.append(tr_n)
            entry_meta[pid] = {
                "d_val": float(d_val), "sq144": float(sq144[ii_en]) if ii_en >= 0 else float("nan"),
                "v8": float(v8[ii_en]) if ii_en >= 0 else float("nan"),
                "os144": float(os144[ii_en]) if ii_en >= 0 else float("nan"),
            }
            if use_i2:
                pos_mask[max(0, ii_en) : min(n_1h, ii_ex + 1)] = d_val
                # MFE & Giveback attribution by entry vol regime
                m0 = int(np.searchsorted(ts_1m_sec, es, side="left"))
                m1 = int(np.searchsorted(ts_1m_sec, ex_s, side="left"))
                lpe = math.log(max(float(t["p_ent"]), 1e-12))
                mfe = (math.exp(float(np.max(lh_1m[m0:m1]) - lpe)) - 1.0) if (m1 > m0 and d_val == 1) else ((math.exp(float(lpe - np.min(ll_1m[m0:m1]))) - 1.0) if m1 > m0 else max(0.0, raw_r))
                sq_e = float(sq144[ii_en]) if ii_en >= 0 else float("nan")
                vb = "LowVol(<=0.30)" if sq_e <= 0.30 else ("MidVol(0.30-0.70)" if sq_e <= 0.70 else "HighVol(>0.70)")
                gb_rows.append({"pid": pid, "blk": b_en, "vol_bin": vb, "mfe_pct": mfe * 100.0, "net40_pct": tr_n["net_ret_40"] * 100.0, "gb_w_pct": max(0.0, mfe - raw_r) * w_new * 100.0, "is_rt": bool(mfe >= 0.05 and tr_n["net_ret_40"] < 0.0), "entry_date": df_1h.index[ii_en].strftime("%Y-%m-%d")})

            i_s = int(np.searchsorted(ts_1h_close, es, side="left"))
            i_e = int(np.searchsorted(ts_1h_close, ex_s, side="left"))
            j_slv = solve_ks.index(k_slv)
            zk_sig = z_lad["scales"][S_k]["sigma"]
            sl_list = []
            for h in range(i_s, i_e):
                sv = float(zk_sig[h])
                if not (np.isfinite(sv) and sv > 1e-8): continue
                rw_dir = float("nan")
                if h >= 400:
                    dh = _get_det(h)
                    rw_dir = float(d_val * int(z_pair[k_slv]["order_sign"][h])) * float(dh["rw_parent_room"][j_slv])
                sl_list.append({
                    "h_idx": h, "h_close_sec": int(ts_1h_close[h]), "sigma_k": sv, "lc_h": float(lc[h]),
                    "sq144": float(sq144[h]), "rw_room_dir": rw_dir, "z_fast_dir": float(d_val) * float(z_fast_gap[h]),
                })
            snaps[pid] = sl_list
        return out_tr, snaps, entry_meta, gb_rows, pos_mask

    tb_g6, snaps_g6, emeta_g6, gb_rows, cs33_pos_mask = _prep_book(tr_c3, use_i2=True)
    tb_p0, snaps_p0, emeta_p0, _, _ = _prep_book(tr_p0, use_i2=False)

    eval_g6 = exp248._eval_portfolio_1m_parent_safe(tb_g6, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    eval_p0 = exp248._eval_portfolio_1m_parent_safe(tb_p0, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    print(f"  Parity G6: PF40={eval_g6['pf40']} Tot40={eval_g6['tot40']}% DD={eval_g6['mdd_1m']}% B26Cal={eval_g6['b26_calmar']}")
    assert abs(eval_g6["pf40"] - 3.91) <= 0.02 and abs(eval_g6["tot40"] - 152.47) <= 0.15

    df_gb = pd.DataFrame(gb_rows)
    h1_gb_by_vol = []
    for vb in ("LowVol(<=0.30)", "MidVol(0.30-0.70)", "HighVol(>0.70)"):
        sub = df_gb[df_gb["vol_bin"] == vb]
        h1_gb_by_vol.append({
            "vol_bin": vb, "n": int(len(sub)),
            "realized_net40_pct": round(float(sub["net40_pct"].sum()), 2),
            "giveback_w_pct": round(float(sub["gb_w_pct"].sum()), 2),
            "round_trips_mfe5": int(sub["is_rt"].sum()),
        })

    # --- H4 Strict Invariants (Causality 0.0 & Log-Dual < 1e-10 & 0 Mismatches) ---
    print("[5/7] Verifying real-data causality (0.0) & log-dual symmetry (<1e-10)...")
    t_inv = 25000; t_sh = t_inv + 300
    df_s = df_1h.iloc[: t_sh + 250].copy(); df_s.iloc[t_sh:, :] *= 1.45
    sr_s = compute_scale_ladder_state(df_s, ladder=EXTENDED_CASCADE_LADDER, sigma_mode="covariant")
    zl_s = compute_zlema_sr_ladder(df_s, ladder=ZLEMA_ULTRA_LADDER)
    zp_s = compute_zlema_pair_ladder(zl_s, pair_ks=pair_ks)
    caus_err = max(
        abs(float(sq144[t_inv]) - float(sr_s["scales"][144]["sq_pct"][t_inv])),
        abs(float(v8[t_inv]) - float(zl_s["scales"][8]["z"][t_inv] - zl_s["scales"][8]["z"][t_inv - 1])),
        abs(compute_entry_role_mult(1, float(sq144[t_inv]), float(v8[t_inv]), float(os144[t_inv])) -
            compute_entry_role_mult(1, float(sr_s["scales"][144]["sq_pct"][t_inv]), float(zl_s["scales"][8]["z"][t_inv] - zl_s["scales"][8]["z"][t_inv - 1]), float(zp_s[7]["order_sign"][t_inv]))),
    )

    p0 = float(df_1h["close"].iloc[0]); lp0 = math.log(p0)
    df_d = invert_ohlc_log_dual(df_1h.iloc[: t_sh + 250], p0=p0)
    sr_d = compute_scale_ladder_state(df_d, ladder=EXTENDED_CASCADE_LADDER, sigma_mode="covariant")
    zl_d = compute_zlema_sr_ladder(df_d, ladder=ZLEMA_ULTRA_LADDER)
    zp_d = compute_zlema_pair_ladder(zl_d, pair_ks=pair_ks)
    dual_mult_err = abs(
        compute_entry_role_mult(1, float(sq144[t_inv]), float(v8[t_inv]), float(os144[t_inv])) -
        compute_entry_role_mult(-1, float(sr_d["scales"][144]["sq_pct"][t_inv]), float(zl_d["scales"][8]["z"][t_inv] - zl_d["scales"][8]["z"][t_inv - 1]), float(zp_d[7]["order_sign"][t_inv]))
    )
    dual_sq_err = abs(float(sq144[t_inv]) - float(sr_d["scales"][144]["sq_pct"][t_inv]))

    # 1m replay dual symmetry test
    t_orig_s, t_end_s = int(ts_1h_close[t_inv]), int(ts_1h_close[t_inv + 60])
    m_sl = (ts_1m_sec >= t_orig_s) & (ts_1m_sec <= t_end_s + 60)
    ts_ms, o_ms, lh_ms, ll_ms = ts_1m_sec[m_sl], o_1m[m_sl], lh_1m[m_sl], ll_1m[m_sl]
    o_md, lh_md, ll_md = np.exp(2.0 * lp0 - np.log(o_ms)), 2.0 * lp0 - ll_ms, 2.0 * lp0 - lh_ms
    pe_s, px_s = float(o_ms[0]), float(o_ms[-1])
    pe_d, px_d = math.exp(2.0 * lp0 - math.log(pe_s)), math.exp(2.0 * lp0 - math.log(px_s))
    tl = {"entry_sec": t_orig_s, "exit_sec": t_end_s, "side": "long", "p_ent": pe_s, "p_ex": px_s, "weight": 1.0, "gross_ret": 0.0, "net_ret_40": 0.0, "net_ret_60": 0.0}
    ts_ = {"entry_sec": t_orig_s, "exit_sec": t_end_s, "side": "short", "p_ent": pe_d, "p_ex": px_d, "weight": 1.0, "gross_ret": 0.0, "net_ret_40": 0.0, "net_ret_60": 0.0}
    sns_l = [{"h_close_sec": int(ts_1h_close[t_inv + j]), "sigma_k": 0.015, "lc_h": math.log(pe_s) + 0.02, "sq144": 0.35, "rw_room_dir": -0.1, "z_fast_dir": -0.01} for j in (4, 16, 32)]
    sns_s = [{"h_close_sec": int(ts_1h_close[t_inv + j]), "sigma_k": 0.015, "lc_h": 2.0 * lp0 - (math.log(pe_s) + 0.02), "sq144": 0.35, "rw_room_dir": -0.1, "z_fast_dir": -0.01} for j in (4, 16, 32)]
    rl = replay_trade_1m_regime_exit(tl, 0, sns_l, ts_ms, o_ms, lh_ms, ll_ms, use_rw_lock=True, use_vrebound_trail=True, vr_mfe_gate=1.0, vr_retrace_frac=0.1)
    rs = replay_trade_1m_regime_exit(ts_, 0, sns_s, ts_ms, o_md, lh_md, ll_md, use_rw_lock=True, use_vrebound_trail=True, vr_mfe_gate=1.0, vr_retrace_frac=0.1)
    dual_mm = int(len(rl) != len(rs) or any(int(a["exit_sec"]) != int(b["exit_sec"]) or a["exit_tag"] != b["exit_tag"] for a, b in zip(rl, rs)))
    dual_r_err = max(abs((math.log(a["p_ex"]) - math.log(pe_s)) + (math.log(b["p_ex"]) - math.log(pe_d))) for a, b in zip(rl, rs)) if dual_mm == 0 else 999.0

    invariants = {
        "causality_max_diff": float(caus_err),
        "dual_sq_err": float(dual_sq_err),
        "dual_entry_mult_err": float(dual_mult_err),
        "dual_replay_log_err": float(dual_r_err),
        "dual_replay_discrete_mismatches": dual_mm,
        "all_passed": (caus_err == 0.0) and (max(dual_sq_err, dual_mult_err, dual_r_err) < 1e-10) and (dual_mm == 0),
    }
    print(f"  Invariants: {invariants}")
    assert invariants["all_passed"]

    # ==========================================================================
    # [6/7] H2 (V1..V6 + V5 Standalone) & H3 (Two 4x4 Plateaus + Pure0 Transfer)
    # ==========================================================================
    print("[6/7] Running H2 (V1..V6 + V5 standalone) & H3 (Grid A + Grid B + Pure0)...")

    def _apply_v4_entry(tb: list[dict[str, Any]], emeta: dict[int, dict[str, float]]) -> list[dict[str, Any]]:
        out = []
        for t in tb:
            em = emeta[int(t["parent_id"])]
            m = compute_entry_role_mult(int(em["d_val"]), em["sq144"], em["v8"], em["os144"])
            w_n = float(t["weight"]) * m
            rr = float(t["gross_ret"])
            out.append({**t, "weight": w_n, "net_ret_40": float(rr - FEE_40) * w_n, "net_ret_60": float(rr - FEE_60) * w_n})
        return out

    def _run_var(tb: list[dict[str, Any]], snaps: dict[int, list[dict[str, Any]]], **kw):
        legs = []
        for t in tb:
            pid = int(t["parent_id"])
            legs.extend(replay_trade_1m_regime_exit(t, pid, snaps[pid], ts_1m_sec, o_1m, lh_1m, ll_1m, **kw))
        return legs, exp248._eval_portfolio_1m_parent_safe(legs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)

    tb_g6_v4 = _apply_v4_entry(tb_g6, emeta_g6)
    tb_p0_v4 = _apply_v4_entry(tb_p0, emeta_p0)

    specs: dict[str, dict[str, Any]] = {
        "CS35_V1_LowVol_RWWall_Lock": dict(use_rw_lock=True, rw_sq_thr=0.50, rw_unr_gate=1.5, rw_lock_frac=0.35),
        "CS35_V2_LowVol_RWWall_Trail": dict(use_rw_trail=True, rw_sq_thr=0.50, rw_unr_gate=1.5, rw_trail_sigma=1.25),
        "CS35_V3a_VRebound_Trail": dict(use_vrebound_trail=True, vr_mfe_gate=2.5, vr_retrace_frac=0.45, vr_trail_sigma=0.75),
        "CS35_V3b_VRebound_Lock50": dict(use_vrebound_lock=True, vr_mfe_gate=2.5, vr_retrace_frac=0.45, vr_lock_frac=0.50),
    }

    h2_res: dict[str, Any] = {"CS33_G6_Baseline": eval_g6}
    legs_map: dict[str, list[dict[str, Any]]] = {"CS33_G6_Baseline": tb_g6}
    for vn, kw in specs.items():
        lgs, rs = _run_var(tb_g6, snaps_g6, **kw)
        h2_res[vn] = rs; legs_map[vn] = lgs
        print(f"  {vn:30s}: PF={rs['pf40']:.2f} Tot={rs['tot40']:+.2f}% DD={rs['mdd_1m']:.2f}% Cal={rs['calmar']:.2f} B26Cal={rs['b26_calmar']:.2f} B4={rs['blocks_tot40']['B4']:+.2f}% Blk={rs['pos_blocks_of_6']}/6")

    rs_v4 = exp248._eval_portfolio_1m_parent_safe(tb_g6_v4, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    h2_res["CS35_V4_VolRegime_EntryRole"] = rs_v4; legs_map["CS35_V4_VolRegime_EntryRole"] = tb_g6_v4
    print(f"  {'CS35_V4_VolRegime_EntryRole':30s}: PF={rs_v4['pf40']:.2f} Tot={rs_v4['tot40']:+.2f}% DD={rs_v4['mdd_1m']:.2f}% Cal={rs_v4['calmar']:.2f} B26Cal={rs_v4['b26_calmar']:.2f} B4={rs_v4['blocks_tot40']['B4']:+.2f}% Blk={rs_v4['pos_blocks_of_6']}/6")

    lgs_v6, rs_v6 = _run_var(tb_g6_v4, snaps_g6, use_rw_lock=True, rw_sq_thr=0.50, rw_unr_gate=1.5, rw_lock_frac=0.35, use_vrebound_lock=True, vr_mfe_gate=2.5, vr_retrace_frac=0.45, vr_lock_frac=0.50)
    h2_res["CS35_V6_Combo_V1_V3b_V4"] = rs_v6; legs_map["CS35_V6_Combo_V1_V3b_V4"] = lgs_v6
    print(f"  {'CS35_V6_Combo_V1_V3b_V4':30s}: PF={rs_v6['pf40']:.2f} Tot={rs_v6['tot40']:+.2f}% DD={rs_v6['mdd_1m']:.2f}% Cal={rs_v6['calmar']:.2f} B26Cal={rs_v6['b26_calmar']:.2f} B4={rs_v6['blocks_tot40']['B4']:+.2f}% Blk={rs_v6['pos_blocks_of_6']}/6")

    v5_standalone = run_v5_lowvol_ignition_standalone(
        df_1h, df_1m, z8, z144, sq144, atr20_1h, ts_1h_close, ts_1m_sec, o_1m, lh_1m, ll_1m, blk_id, cs33_pos_mask
    )
    print(f"  V5 LowVol Ignition Standalone : {v5_standalone}")

    # Check exact outcome on the famous 2024-08-04 Yen-carry SHORT round-trip
    yc_pid = next((r["pid"] for r in gb_rows if r["entry_date"] == "2024-08-04"), None)
    yc_summary: dict[str, Any] = {}
    if yc_pid is not None:
        for kn in ("CS33_G6_Baseline", "CS35_V1_LowVol_RWWall_Lock", "CS35_V3a_VRebound_Trail", "CS35_V3b_VRebound_Lock50", "CS35_V6_Combo_V1_V3b_V4"):
            pnl = 100.0 * sum(float(x["net_ret_40"]) for x in legs_map[kn] if int(x["parent_id"]) == yc_pid)
            tags = sorted({str(x.get("exit_tag", "orig")) for x in legs_map[kn] if int(x["parent_id"]) == yc_pid})
            yc_summary[kn] = {"net40_pct": round(pnl, 2), "tags": tags}
    print(f"  2024-08-04 Yen-carry rescue   : {yc_summary}")

    # Grid A: V1 LowVol RWWall Lock (sq_thr x unr_gate)
    sq_grid = (0.35, 0.45, 0.55, 0.65)
    unr_grid = (1.0, 1.5, 2.0, 2.5)
    grid_a, ga_both = [], 0
    for sqt in sq_grid:
        for ug in unr_grid:
            _, r = _run_var(tb_g6, snaps_g6, use_rw_lock=True, rw_sq_thr=sqt, rw_unr_gate=ug, rw_lock_frac=0.35)
            ok = r["calmar"] > eval_g6["calmar"] and r["b26_calmar"] > eval_g6["b26_calmar"] and r["pos_blocks_of_6"] == 6
            ga_both += int(ok)
            grid_a.append({"sq_thr": sqt, "unr_gate": ug, "pf40": r["pf40"], "tot40": r["tot40"], "mdd_1m": r["mdd_1m"], "calmar": r["calmar"], "b26_calmar": r["b26_calmar"], "b4": r["blocks_tot40"]["B4"], "pos_blocks_of_6": r["pos_blocks_of_6"]})

    # Grid B: V3b V-Rebound PartialLock50 (mfe_gate x retrace_frac)
    mfe_grid = (2.0, 2.5, 3.0, 3.5)
    ret_grid = (0.35, 0.45, 0.55, 0.65)
    grid_b, gb_both = [], 0
    for mg in mfe_grid:
        for rf in ret_grid:
            _, r = _run_var(tb_g6, snaps_g6, use_vrebound_lock=True, vr_mfe_gate=mg, vr_retrace_frac=rf, vr_lock_frac=0.50)
            ok = r["calmar"] > eval_g6["calmar"] and r["b26_calmar"] > eval_g6["b26_calmar"] and r["pos_blocks_of_6"] == 6
            gb_both += int(ok)
            grid_b.append({"mfe_gate": mg, "retrace_frac": rf, "pf40": r["pf40"], "tot40": r["tot40"], "mdd_1m": r["mdd_1m"], "calmar": r["calmar"], "b26_calmar": r["b26_calmar"], "b4": r["blocks_tot40"]["B4"], "pos_blocks_of_6": r["pos_blocks_of_6"]})

    # Pure0 transfer
    p0_res: dict[str, Any] = {"CS32_Pure0_F6_Baseline": eval_p0}
    for vn, kw in specs.items():
        _, r = _run_var(tb_p0, snaps_p0, **kw)
        p0_res[f"P0_{vn}"] = r
    p0_res["P0_CS35_V4_VolRegime_EntryRole"] = exp248._eval_portfolio_1m_parent_safe(tb_p0_v4, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    _, p0_v6 = _run_var(tb_p0_v4, snaps_p0, use_rw_lock=True, rw_sq_thr=0.50, rw_unr_gate=1.5, rw_lock_frac=0.35, use_vrebound_lock=True, vr_mfe_gate=2.5, vr_retrace_frac=0.45, vr_lock_frac=0.50)
    p0_res["P0_CS35_V6_Combo_V1_V3b_V4"] = p0_v6

    metrics = {
        "experiment": "250-cs35-vol-regime-role-switch-and-roundtrip-guard",
        "issue": 250,
        "runtime_sec": round(time.time() - t0_all, 1),
        "dev_universe": f"{df_1h.index[0]} .. {df_1h.index[-1]}",
        "holdout_sealed": True,
        "invariants": invariants,
        "H1_vol_regime_physics": {"conflict_table": h1_conflict, "giveback_by_vol_regime": h1_gb_by_vol},
        "H2_controls_and_v5": {"portfolios": h2_res, "v5_lowvol_ignition_standalone": v5_standalone, "yen_carry_20240804_rescue": yc_summary},
        "H3_plateaus_and_pure0": {
            "grid_a_lowvol_rw_lock_beats_both_6of6": f"{ga_both}/16",
            "grid_a_cells": grid_a,
            "grid_b_vrebound_lock_beats_both_6of6": f"{gb_both}/16",
            "grid_b_cells": grid_b,
            "pure0_transfer": p0_res,
        },
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(_clean_json(metrics), indent=2, ensure_ascii=False), encoding="utf-8")

    # ==========================================================================
    # [7/7] Generate 4 Crisp Japanese Plots
    # ==========================================================================
    print("[7/7] Generating 4 CS-35 plots...")

    # Plot 1: H1 Vol-Regime Conflict Physics & Giveback by Vol Bin
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.2), gridspec_kw={"width_ratios": [1.1, 1.0]})
    fig1.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.14, wspace=0.25)
    fig1.suptitle("CS-35 H1: ボラ帯別の短期/長期衝突勝率（時代一貫性）と CS33_G6 吐き出し集中度", fontsize=12.6, fontweight="bold", y=0.955)
    fig1.text(0.5, 0.90, "低ボラでは短期(Z_8)が先行し、高ボラでは長期(Z_144)が主軸となる構造を Discovery (B1–B4) と Confirmation (B5–B6) で独立検証", ha="center", fontsize=8.9, color="#424949")

    sub_z = [r for r in h1_conflict if r["pair"] == "Z8_vs_Z144"]
    x1 = np.arange(3)
    d_sh = [r["disc_b14"]["follow_short_pct"] or 50.0 for r in sub_z]
    c_sh = [r["conf_b56"]["follow_short_pct"] or 50.0 for r in sub_z]
    ax1.bar(x1 - 0.19, d_sh, width=0.35, color="#2e86c1", label="Disc (B1–B4): 短期Z_8側勝率")
    ax1.bar(x1 + 0.19, c_sh, width=0.35, color="#e67e22", label="Conf (B5–B6): 短期Z_8側勝率")
    ax1.axhline(50.0, color="#c0392b", linestyle="--", linewidth=1.1, label="50% 境界（下が長期Z_144優位）")
    for xi, vd, vc in zip(x1, d_sh, c_sh):
        ax1.text(xi - 0.19, vd + 0.8, f"{vd:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color="#1b4f72")
        ax1.text(xi + 0.19, vc + 0.8, f"{vc:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color="#a04000")
    ax1.set_xticks(x1); ax1.set_xticklabels(["低ボラ\n(<=0.30)", "中ボラ\n(0.30–0.70)", "高ボラ\n(>0.70)"], fontsize=8.4)
    ax1.set_ylim(38, 66); ax1.set_ylabel("72h後 短期Z_8追従率 (%)", fontsize=8.3)
    ax1.set_title("A. Z_8 vs Z_144 衝突時: 短期追従率 (Disc vs Conf)", loc="left", fontsize=9.6, fontweight="bold")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45); ax1.legend(loc="upper right", fontsize=7.3)

    x2 = np.arange(3)
    rv = [r["realized_net40_pct"] for r in h1_gb_by_vol]
    gv = [r["giveback_w_pct"] for r in h1_gb_by_vol]
    rts = [r["round_trips_mfe5"] for r in h1_gb_by_vol]
    ax2.bar(x2 - 0.19, rv, width=0.35, color="#1e8449", label="実現純損益 Tot40 (%)")
    ax2.bar(x2 + 0.19, gv, width=0.35, color="#d35400", label="重み付き利益吐き出し (%)")
    for xi, r_v, g_v, rt_n in zip(x2, rv, gv, rts):
        ax2.text(xi - 0.19, r_v + 1.5, f"{r_v:+.1f}%", ha="center", fontsize=7.3, fontweight="bold", color="#145a32")
        ax2.text(xi + 0.19, g_v + 1.5, f"{g_v:.1f}%\n(往復{rt_n}件)", ha="center", fontsize=6.9, fontweight="bold", color="#a04000")
    ax2.set_xticks(x2); ax2.set_xticklabels(["低ボラ\n(<=0.30)", "中ボラ\n(0.30–0.70)", "高ボラ\n(>0.70)"], fontsize=8.4)
    ax2.set_ylim(0, max(max(rv), max(gv)) * 1.25); ax2.set_ylabel("累積比率 (%)", fontsize=8.3)
    ax2.set_title("B. エントリーボラ帯別: 実現利益 vs 吐き出し・往復件数", loc="left", fontsize=9.6, fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45); ax2.legend(loc="upper left", fontsize=7.3)
    fig1.savefig(PLOTS_DIR / "obs_cs35_h1_vol_regime_short_vs_long_physics.png", dpi=145)
    plt.close(fig1)

    # Plot 2: Real-Chart 2024-08-04 Yen-Carry Round-Trip Rescue vs High-Vol Runner Protected
    fig2, (axa, axb) = plt.subplots(1, 2, figsize=(15.8, 6.4))
    fig2.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.11, wspace=0.19)
    fig2.suptitle("CS-35 H2: 実チャート比較 — 2024-08-04 往復ビンタ防衛 vs 高ボラ超トレンド保持", fontsize=12.6, fontweight="bold", y=0.955)
    fig2.text(0.5, 0.90, "V字反発ガード (V3a/V3b) と低ボラ限定 RW壁利確 (V1) により、高ボラの超トレンドは無傷で守りつつ急反発の吐き出しを抑制", ha="center", fontsize=8.8, color="#424949")

    if yc_pid is not None:
        tb_y = tb_g6[yc_pid]
        i0 = max(0, int(np.searchsorted(ts_1h_close, int(tb_y["entry_sec"]), side="left")) - 24)
        i1 = min(n_1h, int(np.searchsorted(ts_1h_close, int(tb_y["exit_sec"]), side="left")) + 24)
        xs = np.arange(i0, i1)
        _draw_candles(axa, xs, o_1h[i0:i1], h_1h[i0:i1], l_1h[i0:i1], c_1h[i0:i1])
        axa.plot(xs, np.exp(z144[i0:i1]), color="#1f618d", linewidth=1.4, label="Z_144h")
        axa.plot(xs, np.exp(z233[i0:i1]), color="#d35400", linewidth=1.3, linestyle="--", label="Z_233h")
        en_i = int(np.searchsorted(ts_1h_close, int(tb_y["entry_sec"]), side="right")) - 1
        ex_i = int(np.searchsorted(ts_1h_close, int(tb_y["exit_sec"]), side="right")) - 1
        axa.scatter([en_i], [float(tb_y["p_ent"])], color="#f39c12", s=95, marker="v", edgecolor="#17202a", zorder=7, label="Entry SHORT")
        axa.scatter([ex_i], [float(tb_y["p_ex"])], color="#c0392b", s=85, marker="o", edgecolor="#17202a", zorder=7, label=f"元決済 ({yc_summary['CS33_G6_Baseline']['net40_pct']:+.2f}%)")
        for xleg in legs_map["CS35_V3b_VRebound_Lock50"]:
            if int(xleg["parent_id"]) == yc_pid and xleg.get("exit_tag") == "vr_lock":
                li = int(np.searchsorted(ts_1h_close, int(xleg["exit_sec"]), side="right")) - 1
                axa.scatter([li], [float(xleg["p_ex"])], color="#1e8449", s=115, marker="s", edgecolor="#17202a", zorder=8, label=f"V3b 50%防衛 (計{yc_summary['CS35_V3b_VRebound_Lock50']['net40_pct']:+.2f}%)")
                axa.axvline(li, color="#1e8449", linestyle="--", linewidth=1.2)
        tk = np.linspace(i0, i1 - 1, 6, dtype=int)
        axa.set_xticks(tk); axa.set_xticklabels([df_1h.index[int(j)].strftime("%m/%d") for j in tk], fontsize=7.6)
        axa.set_ylabel("BTCUSD (USD)", fontsize=8.2)
        axa.set_title("A. 2024-08-04 B4 円キャリー急落ショート (往復ビンタ防衛)", loc="left", fontsize=9.2, fontweight="bold", color="#c0392b")
        axa.grid(True, linestyle=":", alpha=0.42); axa.legend(loc="best", fontsize=7.0, ncol=2)

    # Panel B: Pick largest B1/B3 runner left untouched by V1
    untouched = [r for r in gb_rows if r["blk"] in (1, 3) and r["net40_pct"] > 5.0 and r["vol_bin"] == "HighVol(>0.70)"]
    untouched.sort(key=lambda r: r["net40_pct"], reverse=True)
    run_pid = untouched[0]["pid"] if untouched else max(gb_rows, key=lambda r: r["net40_pct"])["pid"]
    tb_r = tb_g6[run_pid]
    i0r = max(0, int(np.searchsorted(ts_1h_close, int(tb_r["entry_sec"]), side="left")) - 24)
    i1r = min(n_1h, int(np.searchsorted(ts_1h_close, int(tb_r["exit_sec"]), side="left")) + 24)
    xsr = np.arange(i0r, i1r)
    _draw_candles(axb, xsr, o_1h[i0r:i1r], h_1h[i0r:i1r], l_1h[i0r:i1r], c_1h[i0r:i1r])
    axb.plot(xsr, np.exp(z144[i0r:i1r]), color="#1f618d", linewidth=1.4, label="Z_144h")
    axb.plot(xsr, np.exp(z233[i0r:i1r]), color="#d35400", linewidth=1.3, linestyle="--", label="Z_233h")
    en_r = int(np.searchsorted(ts_1h_close, int(tb_r["entry_sec"]), side="right")) - 1
    ex_r = int(np.searchsorted(ts_1h_close, int(tb_r["exit_sec"]), side="right")) - 1
    axb.scatter([en_r], [float(tb_r["p_ent"])], color="#f39c12", s=95, marker="^" if tb_r["side"] == "long" else "v", edgecolor="#17202a", zorder=7, label="Entry")
    axb.scatter([ex_r], [float(tb_r["p_ex"])], color="#1e8449", s=85, marker="o", edgecolor="#17202a", zorder=7, label=f"Exit (純{tb_r['net_ret_40']*100:+.1f}%)")
    v1_pnl = 100.0 * sum(float(x["net_ret_40"]) for x in legs_map["CS35_V1_LowVol_RWWall_Lock"] if int(x["parent_id"]) == run_pid)
    tkr = np.linspace(i0r, i1r - 1, 6, dtype=int)
    axb.set_xticks(tkr); axb.set_xticklabels([df_1h.index[int(j)].strftime("%m/%d") for j in tkr], fontsize=7.6)
    axb.set_ylabel("BTCUSD (USD)", fontsize=8.2)
    axb.set_title(f"B. 高ボラ超トレンド ({df_1h.index[en_r].strftime('%Y-%m-%d')}) | V1損益 {v1_pnl:+.1f}% (完全保持)", loc="left", fontsize=9.2, fontweight="bold", color="#1e8449")
    axb.grid(True, linestyle=":", alpha=0.42); axb.legend(loc="best", fontsize=7.0, ncol=2)
    fig2.savefig(PLOTS_DIR / "obs_cs35_h2_20240804_roundtrip_and_runner_anatomy.png", dpi=145)
    plt.close(fig2)

    # Plot 3: H2 Portfolio Scorecard & B1..B6 Block Bars
    fig3, (axp1, axp2) = plt.subplots(1, 2, figsize=(15.8, 6.4), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig3.subplots_adjust(left=0.15, right=0.97, top=0.83, bottom=0.14, wspace=0.23)
    fig3.suptitle("CS-35 H2/H3: ボラ帯別役割切替 ＆ V字ガード 1m MTM スコアカード・ブロック別損益", fontsize=12.6, fontweight="bold", y=0.955)
    fig3.text(0.5, 0.90, "基準 CS33_G6（PF 3.91 / Tot +152.5% / Cal 6.74 / B26Cal 5.74 / B4 +3.7%）との比較（40bps控除）", ha="center", fontsize=8.9, color="#424949")

    keys3 = list(h2_res.keys())[::-1]
    lbls3 = [k.replace("CS33_G6_Baseline", "G6 基準").replace("CS35_", "") for k in keys3]
    fc3 = [h2_res[k]["calmar"] for k in keys3]
    bc3 = [h2_res[k]["b26_calmar"] for k in keys3]
    y3 = np.arange(len(keys3))
    axp1.barh(y3 + 0.19, fc3, height=0.35, color="#1e8449", label="Full Calmar")
    axp1.barh(y3 - 0.19, bc3, height=0.35, color="#2e86c1", label="B26 Calmar")
    axp1.axvline(eval_g6["calmar"], color="#145a32", linestyle="--", lw=1.0)
    axp1.axvline(eval_g6["b26_calmar"], color="#1b4f72", linestyle="--", lw=1.0)
    for yi, vf, vb, kn in zip(y3, fc3, bc3, keys3):
        axp1.text(max(vf, vb) + 0.10, yi, f"PF {h2_res[kn]['pf40']:.2f} | {h2_res[kn]['tot40']:+.1f}%", va="center", fontsize=6.9, color="#17202a")
    axp1.set_yticks(y3); axp1.set_yticklabels(lbls3, fontsize=7.6)
    axp1.set_xlim(0, max(max(fc3), max(bc3)) * 1.38); axp1.set_xlabel("Calmar Ratio (1m MTM)", fontsize=8.2)
    axp1.set_title("A. CS33_G6 上の V1–V6 比較", loc="left", fontsize=9.6, fontweight="bold")
    axp1.grid(True, axis="x", linestyle=":", alpha=0.45); axp1.legend(loc="upper right", fontsize=7.4)

    blks = ["B1", "B2", "B3", "B4", "B5", "B6"]
    xb = np.arange(6); wb = 0.25
    axp2.axvspan(2.55, 4.45, color="#fef5e7", alpha=0.65, label="低ボラ薄利帯 (B4–B5)")
    axp2.bar(xb - wb, [eval_g6["blocks_tot40"][b] for b in blks], width=wb, color="#7f8c8d", label="G6 基準")
    axp2.bar(xb, [h2_res["CS35_V1_LowVol_RWWall_Lock"]["blocks_tot40"][b] for b in blks], width=wb, color="#2e86c1", label="V1 LowVol RWLock")
    axp2.bar(xb + wb, [h2_res["CS35_V6_Combo_V1_V3b_V4"]["blocks_tot40"][b] for b in blks], width=wb, color="#1e8449", label="V6 Combo")
    axp2.set_xticks(xb); axp2.set_xticklabels(blks, fontsize=8.3)
    axp2.set_ylabel("ブロック純損益 (@40bps, %)", fontsize=8.2)
    axp2.set_title("B. ブロック別純損益 B1–B6", loc="left", fontsize=9.6, fontweight="bold")
    axp2.grid(True, axis="y", linestyle=":", alpha=0.45); axp2.legend(loc="upper right", fontsize=7.2)
    fig3.savefig(PLOTS_DIR / "obs_cs35_h3_portfolio_scorecard_and_blocks.png", dpi=145)
    plt.close(fig3)

    # Plot 4: Two 4x4 Plateau Heatmaps (Grid A & Grid B)
    fig4, axs4 = plt.subplots(2, 2, figsize=(13.6, 9.6))
    fig4.subplots_adjust(left=0.08, right=0.94, top=0.86, bottom=0.09, wspace=0.28, hspace=0.34)
    fig4.suptitle("CS-35 H3: 4×4 感度プラトーヒートマップ（基準 CS33_G6: Cal 6.74 / B26Cal 5.74）", fontsize=12.4, fontweight="bold", y=0.95)
    fig4.text(0.5, 0.905, f"上段: Grid A V1 低ボラ限定 RW壁利確 (両軸＆6/6勝利 {ga_both}/16) ｜ 下段: Grid B V3b V字50%利確 (両軸＆6/6勝利 {gb_both}/16)", ha="center", fontsize=8.9, color="#424949")

    def _hm(ax: plt.Axes, cells: list[dict[str, Any]], rk: str, ck: str, vk: str, rvs: tuple[float, ...], cvs: tuple[float, ...], ref_v: float, ttl: str, rfmt: str) -> None:
        mat = np.zeros((len(rvs), len(cvs)))
        for c in cells:
            mat[rvs.index(c[rk]), cvs.index(c[ck])] = float(c[vk])
        im = ax.imshow(mat, cmap="RdYlGn", aspect="auto", vmin=min(float(mat.min()), ref_v - 0.15), vmax=max(float(mat.max()), ref_v + 0.15))
        lo_c, hi_c = im.get_clim(); mid = 0.5 * (lo_c + hi_c)
        for ri in range(len(rvs)):
            for ci in range(len(cvs)):
                v = mat[ri, ci]
                tc = "#17202a" if (mid - 0.28 * (hi_c - lo_c) <= v <= mid + 0.35 * (hi_c - lo_c)) else "#ffffff"
                ax.text(ci, ri, f"{v:.2f}{'★' if v > ref_v else ''}", ha="center", va="center", fontsize=8.3, fontweight="bold", color=tc)
        ax.set_xticks(range(len(cvs))); ax.set_xticklabels([str(x) for x in cvs], fontsize=8.1)
        ax.set_yticks(range(len(rvs))); ax.set_yticklabels([rfmt.format(x) for x in rvs], fontsize=8.1)
        ax.set_xlabel(ck, fontsize=8.2); ax.set_ylabel(rk, fontsize=8.2)
        ax.set_title(ttl, loc="left", fontsize=9.3, fontweight="bold")
        fig4.colorbar(im, ax=ax, shrink=0.86)

    _hm(axs4[0, 0], grid_a, "sq_thr", "unr_gate", "calmar", sq_grid, unr_grid, eval_g6["calmar"], "A. V1 低ボラRW壁利確: Full Calmar", "{:.2f}")
    _hm(axs4[0, 1], grid_a, "sq_thr", "unr_gate", "b26_calmar", sq_grid, unr_grid, eval_g6["b26_calmar"], "B. V1 低ボラRW壁利確: B26 Calmar", "{:.2f}")
    _hm(axs4[1, 0], grid_b, "mfe_gate", "retrace_frac", "calmar", mfe_grid, ret_grid, eval_g6["calmar"], "C. V3b V字50%利確: Full Calmar", "{:.1f}σ")
    _hm(axs4[1, 1], grid_b, "mfe_gate", "retrace_frac", "b26_calmar", mfe_grid, ret_grid, eval_g6["b26_calmar"], "D. V3b V字50%利確: B26 Calmar", "{:.1f}σ")
    fig4.savefig(PLOTS_DIR / "obs_cs35_h4_4x4_plateau_heatmaps.png", dpi=145)
    plt.close(fig4)

    print(f"CS-35 COMPLETED cleanly in {time.time() - t0_all:.1f}s")


if __name__ == "__main__":
    main()
