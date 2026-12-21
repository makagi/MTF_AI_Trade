#!/usr/bin/env python3
"""CS-30 (Issue #240): Pure-ZLEMA Ultra-Macro (..17711), Adjacent Pair 6-State
Kinematics & Multi-Scale Cascade Chain Audit (1m/1h/4h/1d + Decision Utility).

Strictly independent of SMA-based indicators (`scale_relative.py` / `mtf_bb_field.py`).
Final Holdout >= 2026-04-01 00:00Z STRICTLY SEALED.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
    HANDOFF_ARCHETYPES,
    PAIR_STATES,
    PRICE_POSITIONS,
    ZLEMA_ULTRA_LADDER,
    analyze_zlema_handoffs,
    compute_causal_active_sr_scale,
    compute_conditional_transfer_entropy,
    compute_zlema_cascade_state,
    compute_zlema_pair_ladder,
    compute_zlema_sr_ladder,
    detect_zlema_sr_touches,
)

plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 140,
    "font.size": 8.2,
})

PAIR_STATE_JA: dict[str, str] = {
    "PARALLEL_TREND": "平行推進",
    "DIVERGING_TREND": "発散加速",
    "CONVERGING_PULLBACK": "同符号収束",
    "COUNTER_CROSS_APPROACH": "異符号接近",
    "COUNTER_DIVERGING": "転換発散",
    "OSCILLATING_CHOP": "振動・絡み",
}
PAIR_STATE_COLORS: dict[str, str] = {
    "PARALLEL_TREND": "#16a34a",
    "DIVERGING_TREND": "#2563eb",
    "CONVERGING_PULLBACK": "#0d9488",
    "COUNTER_CROSS_APPROACH": "#f59e0b",
    "COUNTER_DIVERGING": "#7c3aed",
    "OSCILLATING_CHOP": "#dc2626",
}
SHORT_JA = ["平行", "発散", "収束", "異接近", "転発散", "振動"]
ROUND_TRIP_COST = 0.0040
FRICTION_8X = 8.0 * ROUND_TRIP_COST


def _load_exp171():
    p = REPO_ROOT / "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py"
    spec = importlib.util.spec_from_file_location("exp171_cs30", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def _block_labels(ts_idx: pd.DatetimeIndex) -> np.ndarray:
    n = len(ts_idx)
    out = np.full(n, "B6", dtype=object)
    for bname, bs, be in WF_DEV_BLOCKS:
        m = (ts_idx >= pd.Timestamp(bs, tz="UTC")) & (ts_idx <= pd.Timestamp(be, tz="UTC") + pd.Timedelta(hours=23, minutes=59))
        out[m] = bname[:2]
    return out


def _max_abs_diff_strict(a: np.ndarray, b: np.ndarray, sl: slice) -> float:
    x, y = a[sl], b[sl]
    fx, fy = np.isfinite(x), np.isfinite(y)
    if np.any(fx ^ fy):
        return float("inf")
    both = fx & fy
    return float(np.max(np.abs(x[both] - y[both]))) if np.any(both) else 0.0


def verify_real_1h_invariants(
    df_1h: pd.DataFrame,
    lad_ref: dict[str, Any],
    pair_ref: dict[int, dict[str, np.ndarray]],
    casc_ref: dict[int, dict[str, np.ndarray]],
    pair_ks: tuple[int, ...],
    coupled_ks: tuple[int, ...],
) -> dict[str, Any]:
    """Verify strict causality (0.0) and exact log-dual symmetry (<1e-10, 0 mismatches) on real BTCUSD 1H."""
    t_shock = int(len(df_1h) * 0.72)
    df_s = df_1h.copy()
    df_s.iloc[t_shock:, :] *= 1.45
    lad_s = compute_zlema_sr_ladder(df_s, ladder=ZLEMA_ULTRA_LADDER)
    pair_s = compute_zlema_pair_ladder(lad_s, pair_ks=pair_ks)
    casc_s = {k: compute_zlema_cascade_state(pair_s, k) for k in coupled_ks}
    sl_pre = slice(0, t_shock)

    c_max_diff = 0.0
    c_mm = 0
    for k in pair_ks:
        for fk in ("gap_signed", "abs_gap", "d_abs_gap", "cross_cnt", "vel_flip_cnt"):
            c_max_diff = max(c_max_diff, _max_abs_diff_strict(pair_ref[k][fk], pair_s[k][fk], sl_pre))
        for ik in ("order_sign", "state_id", "price_pos_id"):
            c_mm += int(np.sum(pair_ref[k][ik][sl_pre] != pair_s[k][ik][sl_pre]))
    for k in coupled_ks:
        for ck in ("co_aligned", "coupled_id", "upward_breakdown_level", "upward_ignition_flag", "cascade_collapse_trap", "two_hop_breakdown_front"):
            c_mm += int(np.sum(casc_ref[k][ck][sl_pre] != casc_s[k][ck][sl_pre]))

    p0 = float(df_1h["close"].iloc[0])
    df_d = invert_ohlc_log_dual(df_1h, p0=p0)
    lad_d = compute_zlema_sr_ladder(df_d, ladder=ZLEMA_ULTRA_LADDER)
    pair_d = compute_zlema_pair_ladder(lad_d, pair_ks=pair_ks)
    casc_d = {k: compute_zlema_cascade_state(pair_d, k) for k in coupled_ks}
    sl_all = slice(None)

    d_even = 0.0
    d_odd = 0.0
    d_mm = 0
    for k in pair_ks:
        d_odd = max(d_odd, _max_abs_diff_strict(pair_ref[k]["gap_signed"], -pair_d[k]["gap_signed"], sl_all))
        for ek in ("abs_gap", "d_abs_gap", "cross_cnt", "vel_flip_cnt"):
            d_even = max(d_even, _max_abs_diff_strict(pair_ref[k][ek], pair_d[k][ek], sl_all))
        d_mm += int(np.sum(pair_ref[k]["order_sign"] != -pair_d[k]["order_sign"]))
        d_mm += int(np.sum(pair_ref[k]["state_id"] != pair_d[k]["state_id"]))
        d_mm += int(np.sum(pair_ref[k]["price_pos_id"] != pair_d[k]["price_pos_id"]))
    for k in coupled_ks:
        for ck in ("co_aligned", "coupled_id", "upward_breakdown_level", "upward_ignition_flag", "cascade_collapse_trap", "two_hop_breakdown_front"):
            d_mm += int(np.sum(casc_ref[k][ck] != casc_d[k][ck]))

    return {
        "causality_t_shock": t_shock,
        "causality_max_abs_diff": c_max_diff,
        "causality_discrete_mismatches": c_mm,
        "dual_max_even_err": d_even,
        "dual_max_odd_err": d_odd,
        "dual_discrete_mismatches": d_mm,
        "all_passed": (c_max_diff == 0.0) and (c_mm == 0) and (d_even < 1e-10) and (d_odd < 1e-10) and (d_mm == 0),
    }


def _scan_touches_fast_1m(
    lc: np.ndarray,
    lh: np.ndarray,
    ll: np.ndarray,
    sd: dict[str, Any],
    k: int,
    tol_mult: float = 0.08,
    barrier_mult: float = 0.50,
    cooldown_frac: float = 0.25,
) -> list[dict[str, Any]]:
    """Vectorized candidate filter + exact barrier scan (100% parity with src/zlema_sr_field.py) for 3.28M 1m bars."""
    n = len(lc)
    S_k = int(sd["scale"])
    z_arr, sig_arr, ov_arr = sd["z"], sd["sigma"], sd["self_overshoot"]
    cd_k = max(2, int(round(cooldown_frac * float(S_k))))
    eps = 1e-11
    fin_cur = np.isfinite(z_arr) & np.isfinite(sig_arr) & (sig_arr > 1e-8)
    fin_prev = np.zeros(n, dtype=bool); fin_prev[1:] = np.isfinite(z_arr[:-1])
    valid = fin_cur & fin_prev
    prev_diff = np.zeros(n, dtype=float); prev_diff[1:] = lc[:-1] - z_arr[:-1]
    sup_mask = valid & (prev_diff > eps) & (ll <= z_arr + tol_mult * sig_arr)
    res_mask = valid & (prev_diff < -eps) & (lh >= z_arr - tol_mult * sig_arr)
    cand_ts = np.flatnonzero(sup_mask | res_mask)

    events: list[dict[str, Any]] = []
    last_t = -10**9
    for t_np in cand_ts:
        t = int(t_np)
        if (t - last_t) < cd_k:
            continue
        last_t = t
        side = 1 if sup_mask[t] else -1
        zt, sig = float(z_arr[t]), float(sig_arr[t])
        h_end = min(n - 1, t + S_k)
        outcome: int | None = None
        mfe = mae = 0.0
        if t + 1 <= h_end:
            sl_h, sl_l = lh[t + 1 : h_end + 1], ll[t + 1 : h_end + 1]
            fav_arr = (sl_h - zt) / sig if side == 1 else (zt - sl_l) / sig
            adv_arr = (zt - sl_l) / sig if side == 1 else (sl_h - zt) / sig
            mfe = float(max(0.0, np.max(fav_arr)))
            mae = float(max(0.0, np.max(adv_arr)))
            hf = np.flatnonzero(fav_arr >= barrier_mult)
            ha = np.flatnonzero(adv_arr >= barrier_mult)
            i_f = int(hf[0]) if len(hf) > 0 else 10**9
            i_a = int(ha[0]) if len(ha) > 0 else 10**9
            if i_f < i_a and i_f < 10**9:
                outcome = 1
            elif i_a < i_f and i_a < 10**9:
                outcome = 0
        o_al = float(side * ov_arr[t]) if np.isfinite(ov_arr[t]) else float("nan")
        events.append({"t": t, "k": k, "side": side, "self_overshoot_aligned": o_al, "outcome_hold": outcome, "mfe_sr": mfe, "mae_sr": mae})
    return events


def _scan_handoffs_fast_1m(
    lc: np.ndarray,
    lh: np.ndarray,
    ll: np.ndarray,
    sd0: dict[str, Any],
    sd1: dict[str, Any],
    sd2: dict[str, Any],
    k: int,
    brk_atr_mult: float = 0.35,
    tol_mult: float = 0.08,
    barrier_mult: float = 0.50,
) -> list[dict[str, Any]]:
    """Vectorized candidate break filter + exact k->k+1->k+2 handoff classification for 3.28M 1m bars."""
    n = len(lc)
    S_k, S_kp1 = int(sd0["scale"]), int(sd1["scale"])
    z0, atr0, sig0 = sd0["z"], sd0["atr_s"], sd0["sigma"]
    z1, sig1 = sd1["z"], sd1["sigma"]
    z2, sig2 = sd2["z"], sd2["sigma"]
    cd_k = max(3, int(round(0.50 * float(S_k))))
    eps = 1e-11
    valid = (
        np.isfinite(z0) & np.isfinite(z1) & np.isfinite(z2)
        & np.isfinite(atr0) & np.isfinite(sig0) & np.isfinite(sig1)
        & (atr0 > 1e-8) & (sig0 > 1e-8) & (sig1 > 1e-8)
    )
    fin_prev = np.zeros(n, dtype=bool); fin_prev[1:] = np.isfinite(z0[:-1])
    valid &= fin_prev
    prev_diff = np.zeros(n, dtype=float); prev_diff[1:] = lc[:-1] - z0[:-1]
    d_arr = np.where(prev_diff > eps, 1, np.where(prev_diff < -eps, -1, 0))
    brk_pen = np.where(valid & (d_arr != 0), -d_arr * (lc - z0) / np.where(valid, atr0, 1.0), -1.0)
    gap_arr = np.where(valid & (d_arr != 0), d_arr * (z0 - z1) / np.where(valid, sig0, 1.0), -1.0)
    cand_ts = np.flatnonzero(valid & (d_arr != 0) & (brk_pen >= brk_atr_mult) & (gap_arr > 1e-6))

    events: list[dict[str, Any]] = []
    last_brk = -10**9
    for t_np in cand_ts:
        t = int(t_np)
        if (t - last_brk) < cd_k:
            continue
        last_brk = t
        d = int(d_arr[t])
        z0_brk = float(z0[t])
        reclaim_thr = brk_atr_mult * float(atr0[t])
        h_end = min(n - 1, t + 2 * S_kp1)
        archetype = "E_UNRESOLVED"
        u_kp1 = -1
        if t + 1 <= h_end:
            sl = slice(t + 1, h_end + 1)
            z0_s, z1_s, s1_s = z0[sl], z1[sl], sig1[sl]
            ok_s = np.isfinite(z0_s) & np.isfinite(z1_s) & np.isfinite(s1_s)
            rec_m = ok_s & (float(d) * (lc[sl] - z0_s) >= reclaim_thr)
            hit1_m = ok_s & ((ll[sl] <= z1_s + tol_mult * s1_s) if d == 1 else (lh[sl] >= z1_s - tol_mult * s1_s))
            i_rec = int(np.flatnonzero(rec_m)[0]) if np.any(rec_m) else 10**9
            i_hit1 = int(np.flatnonzero(hit1_m)[0]) if np.any(hit1_m) else 10**9
            if i_hit1 <= i_rec and i_hit1 < 10**9:
                u_kp1 = t + 1 + i_hit1
            elif i_rec < i_hit1 and i_rec < 10**9:
                archetype = "A_FAKEOUT_RECLAIM"
        if u_kp1 > 0 and u_kp1 < h_end:
            z1_ref, s1_ref = float(z1[u_kp1]), float(sig1[u_kp1])
            sl1 = slice(u_kp1 + 1, h_end + 1)
            hf1 = np.flatnonzero(((lh[sl1] - z1_ref) if d == 1 else (z1_ref - ll[sl1])) / s1_ref >= barrier_mult)
            ha1 = np.flatnonzero(((z1_ref - ll[sl1]) if d == 1 else (lh[sl1] - z1_ref)) / s1_ref >= barrier_mult)
            j_f = int(hf1[0]) if len(hf1) > 0 else 10**9
            j_a = int(ha1[0]) if len(ha1) > 0 else 10**9
            if j_f < j_a and j_f < 10**9:
                u_res = u_kp1 + 1 + j_f
                resumed = bool(np.any(float(d) * (lc[u_kp1 + 1 : min(h_end, u_res + S_kp1) + 1] - z0_brk) > eps))
                archetype = "B1_HANDOFF_KP1_RESUME" if resumed else "B2_HANDOFF_KP1_SANDWICH"
            elif j_a < j_f and j_a < 10**9:
                u_res = u_kp1 + 1 + j_a
                sl2 = slice(u_res, h_end + 1)
                z2_s, s2_s = z2[sl2], sig2[sl2]
                ok2 = np.isfinite(z2_s) & np.isfinite(s2_s) & (s2_s > 1e-8)
                hit2_m = ok2 & ((ll[sl2] <= z2_s + tol_mult * s2_s) if d == 1 else (lh[sl2] >= z2_s - tol_mult * s2_s))
                kp2_held = False
                if np.any(hit2_m):
                    u_kp2 = u_res + int(np.flatnonzero(hit2_m)[0])
                    if u_kp2 < h_end:
                        z2_ref, s2_ref = float(z2[u_kp2]), float(sig2[u_kp2])
                        sl2b = slice(u_kp2 + 1, h_end + 1)
                        hf2 = np.flatnonzero(((lh[sl2b] - z2_ref) if d == 1 else (z2_ref - ll[sl2b])) / s2_ref >= barrier_mult)
                        ha2 = np.flatnonzero(((z2_ref - ll[sl2b]) if d == 1 else (lh[sl2b] - z2_ref)) / s2_ref >= barrier_mult)
                        if (int(hf2[0]) if len(hf2) > 0 else 10**9) < (int(ha2[0]) if len(ha2) > 0 else 10**9):
                            kp2_held = True
                archetype = "C_CASCADE_KP2_HOLD" if kp2_held else "D_DEEP_BREAKDOWN"
        events.append({"t_brk": t, "k": k, "archetype": archetype, "gap_k_kp1": float(gap_arr[t])})
    return events


def audit_tf_ultra_and_cascade(
    tf_name: str,
    df_tf: pd.DataFrame,
    bar_hours: float,
    *,
    lad_pre: dict[str, Any] | None = None,
    pair_pre: dict[int, dict[str, np.ndarray]] | None = None,
    compute_sr_handoff: bool = True,
) -> dict[str, Any]:
    """Run H1 (ultra-macro ..17711 physics) + H3 (cross-TF cascade chain) on a given timeframe."""
    ts = pd.DatetimeIndex(df_tf.index)
    blk = _block_labels(ts)
    b26 = blk != "B1"
    disc = np.isin(blk, ["B2", "B3", "B4"])
    conf = np.isin(blk, ["B5", "B6"])
    n = len(df_tf)

    lad = compute_zlema_sr_ladder(df_tf, ladder=ZLEMA_ULTRA_LADDER) if lad_pre is None else lad_pre
    valid_ks = [k for k in range(2, len(ZLEMA_ULTRA_LADDER) - 2) if int(np.sum(np.isfinite(lad["scales"][ZLEMA_ULTRA_LADDER[k]]["z"]) & b26)) >= 200]
    if pair_pre is not None:
        pair_ks = tuple(sorted(pair_pre.keys()))
        pair = pair_pre
    else:
        pair_ks = tuple(k for k in range(2, len(ZLEMA_ULTRA_LADDER) - 1) if int(np.sum(np.isfinite(lad["scales"][ZLEMA_ULTRA_LADDER[k + 1]]["z"]) & b26)) >= 200)
        pair = compute_zlema_pair_ladder(lad, pair_ks=pair_ks)
    coupled_ks = tuple(k for k in pair_ks if (k + 1) in pair_ks)

    # --- H1: Scale-by-scale volatility, S/R hold, self-overshoot & gap_{k,k+1} handoff law ---
    scale_rows = []
    ov_penalties = []
    gap_all: list[tuple[float, int]] = []
    if compute_sr_handoff and valid_ks:
        if n > 200_000:
            tch = {k: _scan_touches_fast_1m(lad["lc"], lad["lh"], lad["ll"], lad["scales"][ZLEMA_ULTRA_LADDER[k]], k) for k in valid_ks}
            hnd = {
                k: _scan_handoffs_fast_1m(
                    lad["lc"], lad["lh"], lad["ll"],
                    lad["scales"][ZLEMA_ULTRA_LADDER[k]],
                    lad["scales"][ZLEMA_ULTRA_LADDER[k + 1]],
                    lad["scales"][ZLEMA_ULTRA_LADDER[k + 2]],
                    k,
                )
                for k in valid_ks
            }
        else:
            tch = detect_zlema_sr_touches(df_tf, lad, focal_ks=tuple(valid_ks))
            hnd = analyze_zlema_handoffs(df_tf, lad, focal_ks=tuple(valid_ks))
    else:
        tch = {}
        hnd = {}

    for k in valid_ks:
        S = int(ZLEMA_ULTRA_LADDER[k])
        sd = lad["scales"][S]
        sig = sd["sigma"]
        m_v = b26 & np.isfinite(sig)
        med_sig = float(np.median(sig[m_v])) if np.any(m_v) else float("nan")
        ev_t = [e for e in tch.get(k, []) if b26[int(e["t"])] and e["outcome_hold"] is not None]
        ev_h = [e for e in hnd.get(k, []) if b26[int(e["t_brk"])] and e["archetype"] in HANDOFF_ARCHETYPES]
        hold_pct = 100.0 * float(np.mean([e["outcome_hold"] for e in ev_t])) if ev_t else None
        mm_vals = [e["mfe_sr"] / max(e["mae_sr"], 1e-6) for e in ev_t]
        med_mm = float(np.median(mm_vals)) if mm_vals else None

        ov_y = [e["outcome_hold"] for e in ev_t if np.isfinite(e["self_overshoot_aligned"]) and e["self_overshoot_aligned"] > 0.5]
        ov_n = [e["outcome_hold"] for e in ev_t if np.isfinite(e["self_overshoot_aligned"]) and e["self_overshoot_aligned"] <= 0.5]
        ov_diff = (100.0 * float(np.mean(ov_y)) - 100.0 * float(np.mean(ov_n))) if (len(ov_y) >= 10 and len(ov_n) >= 10) else None
        if ov_diff is not None:
            ov_penalties.append(ov_diff)

        for e in ev_h:
            is_col = 1 if e["archetype"] in ("C_CASCADE_KP2_HOLD", "D_DEEP_BREAKDOWN") else 0
            gap_all.append((float(e["gap_k_kp1"]), is_col))

        scale_rows.append({
            "k": k, "scale": S,
            "phys_hours": round(S * bar_hours, 2),
            "phys_days": round(S * bar_hours / 24.0, 2),
            "med_sigma_pct": round(100.0 * med_sig, 3) if np.isfinite(med_sig) else None,
            "clears_8x_friction": bool(np.isfinite(med_sig) and med_sig >= FRICTION_8X),
            "n_touches": len(ev_t),
            "hold_pct": round(hold_pct, 2) if hold_pct is not None else None,
            "med_mfe_mae": round(med_mm, 3) if med_mm is not None else None,
            "overshoot_penalty_pt": round(ov_diff, 2) if ov_diff is not None else None,
            "n_handoffs": len(ev_h),
        })

    gap_law = None
    if len(gap_all) >= 60:
        g_arr = np.array([x[0] for x in gap_all], dtype=float)
        c_arr = np.array([x[1] for x in gap_all], dtype=float)
        q1, q3 = float(np.quantile(g_arr, 0.25)), float(np.quantile(g_arr, 0.75))
        tight_col = 100.0 * float(np.mean(c_arr[g_arr <= q1]))
        wide_col = 100.0 * float(np.mean(c_arr[g_arr >= q3]))
        gap_law = {
            "n_handoffs": len(gap_all),
            "tight_q1_collapse_pct": round(tight_col, 2),
            "wide_q4_collapse_pct": round(wide_col, 2),
            "spread_wide_minus_tight_pt": round(wide_col - tight_col, 2),
        }

    # --- H3: Cross-TF Cascade Transfer Entropy, 1-Hop Waves & 2-Hop Breakdown ---
    te_rows = []
    brk_w = {si: {"d_n": 0, "d_y": 0, "c_n": 0, "c_y": 0} for si in range(6)}
    ign_w = {si: {"d_n": 0, "d_y": 0, "c_n": 0, "c_y": 0} for si in range(6)}
    brk_al = {True: {si: [0, 0] for si in range(6)}, False: {si: [0, 0] for si in range(6)}}
    ign_al = {True: {si: [0, 0] for si in range(6)}, False: {si: [0, 0] for si in range(6)}}
    pb_abs = {kname: {"d_n": 0, "d_y": 0, "c_n": 0, "c_y": 0} for kname in ("child_CONV_co", "child_CTRX_any", "child_CTRDIV_any")}
    two_brk = {kname: {"d_n": 0, "d_y": 0, "c_n": 0, "c_y": 0} for kname in ("both_trend", "child_only_disrupt", "parent_conv_front", "both_broken")}
    two_ign = {kname: {"d_n": 0, "d_y": 0, "c_n": 0, "c_y": 0} for kname in ("both_div_par", "child_div_parent_stall", "both_stalled", "both_counter")}

    # For 1m (3.28M bars), stride TE lightly for speed without bias
    te_stride = 5 if n > 500_000 else 1

    for k in coupled_ks:
        S_k = int(ZLEMA_ULTRA_LADDER[k])
        S_kp1 = int(ZLEMA_ULTRA_LADDER[k + 1])
        d_k = int(lad["scales"][S_k]["d_k"])
        d_kp1 = int(lad["scales"][S_kp1]["d_k"])
        st_k = pair[k]["state_id"]
        st_p = pair[k + 1]["state_id"]
        os_k = pair[k]["order_sign"]
        os_p = pair[k + 1]["order_sign"]
        h_up = d_kp1
        h_dn = d_k
        if n <= max(h_up, h_dn) + 80:
            continue

        # Transfer entropy on B2..B6
        idx_te = np.arange(0, n - h_up, te_stride)
        idx_te = idx_te[b26[idx_te]]
        te_up = compute_conditional_transfer_entropy(st_k[idx_te], st_p[idx_te], st_p[idx_te + h_up], min_samples=80)
        te_dn_sameh = compute_conditional_transfer_entropy(st_p[idx_te], st_k[idx_te], st_k[idx_te + h_up], min_samples=80)
        if np.isfinite(te_up) and np.isfinite(te_dn_sameh):
            te_rows.append({
                "k": k, "pair_k": f"{S_k}/{S_kp1}", "pair_kp1": f"{S_kp1}/{ZLEMA_ULTRA_LADDER[k+2]}",
                "h_up": h_up, "te_bottom_up_bits": round(te_up, 5),
                "te_top_down_sameh_bits": round(te_dn_sameh, 5),
                "ratio_up_over_dn": round(te_up / max(te_dn_sameh, 1e-9), 3),
            })

        # Subsample every max(d_k, stride_floor) bars so all scales have balanced weight
        stride = max(1, d_k)
        if n > 500_000:
            stride = max(stride, 15)
        idx_u = np.arange(0, n - h_up, stride)
        idx_u = idx_u[b26[idx_u] & (st_k[idx_u] >= 0) & (st_p[idx_u] >= 0) & (st_p[idx_u + h_up] >= 0)]
        sk_u, sp_u, sp_nxt = st_k[idx_u], st_p[idx_u], st_p[idx_u + h_up]
        co_u = (os_k[idx_u] == os_p[idx_u]) & (os_k[idx_u] != 0)
        md_u, mc_u = disc[idx_u], conf[idx_u]

        m_ptr = np.isin(sp_u, [0, 1])
        y_brk = np.isin(sp_nxt, [2, 3, 4, 5])
        m_pst = np.isin(sp_u, [2, 3, 5])
        y_ign = np.isin(sp_nxt, [0, 1])
        for si in range(6):
            msb = m_ptr & (sk_u == si)
            brk_w[si]["d_n"] += int(np.sum(msb & md_u))
            brk_w[si]["d_y"] += int(np.sum(msb & md_u & y_brk))
            brk_w[si]["c_n"] += int(np.sum(msb & mc_u))
            brk_w[si]["c_y"] += int(np.sum(msb & mc_u & y_brk))
            msi = m_pst & (sk_u == si)
            ign_w[si]["d_n"] += int(np.sum(msi & md_u))
            ign_w[si]["d_y"] += int(np.sum(msi & md_u & y_ign))
            ign_w[si]["c_n"] += int(np.sum(msi & mc_u))
            ign_w[si]["c_y"] += int(np.sum(msi & mc_u & y_ign))
            for fl in (True, False):
                mab = msb & (co_u == fl)
                brk_al[fl][si][0] += int(np.sum(mab))
                brk_al[fl][si][1] += int(np.sum(mab & y_brk))
                mai = msi & (co_u == fl)
                ign_al[fl][si][0] += int(np.sum(mai))
                ign_al[fl][si][1] += int(np.sum(mai & y_ign))

        # Pullback absorption by trending parent within child d_k
        idx_dn = np.arange(0, n - h_dn, stride)
        idx_dn = idx_dn[b26[idx_dn] & (st_k[idx_dn] >= 0) & (st_p[idx_dn] >= 0) & (st_k[idx_dn + h_dn] >= 0)]
        mp_dn = np.isin(st_p[idx_dn], [0, 1])
        y_snap = np.isin(st_k[idx_dn + h_dn], [0, 1]) & (os_k[idx_dn + h_dn] == os_p[idx_dn])
        for kn, ma in [
            ("child_CONV_co", mp_dn & (st_k[idx_dn] == 2) & (os_k[idx_dn] == os_p[idx_dn])),
            ("child_CTRX_any", mp_dn & (st_k[idx_dn] == 3)),
            ("child_CTRDIV_any", mp_dn & (st_k[idx_dn] == 4)),
        ]:
            pb_abs[kn]["d_n"] += int(np.sum(ma & disc[idx_dn]))
            pb_abs[kn]["d_y"] += int(np.sum(ma & disc[idx_dn] & y_snap))
            pb_abs[kn]["c_n"] += int(np.sum(ma & conf[idx_dn]))
            pb_abs[kn]["c_y"] += int(np.sum(ma & conf[idx_dn] & y_snap))

        # 2-Hop Cascade Chain: P_k x P_{k+1} -> Grandparent P_{k+2}
        if (k + 2) in pair:
            S_kp2 = int(ZLEMA_ULTRA_LADDER[k + 2])
            d_kp2 = int(lad["scales"][S_kp2]["d_k"])
            if n > d_kp2 + 80:
                st_g = pair[k + 2]["state_id"]
                st2 = max(1, d_kp1)
                if n > 500_000:
                    st2 = max(st2, 25)
                idx_g = np.arange(0, n - d_kp2, st2)
                idx_g = idx_g[b26[idx_g] & (st_k[idx_g] >= 0) & (st_p[idx_g] >= 0) & (st_g[idx_g] >= 0) & (st_g[idx_g + d_kp2] >= 0)]
                sk_g, sp_g, sg_0, sg_1 = st_k[idx_g], st_p[idx_g], st_g[idx_g], st_g[idx_g + d_kp2]
                md_g, mc_g = disc[idx_g], conf[idx_g]
                co_kp = (os_k[idx_g] == os_p[idx_g]) & (os_k[idx_g] != 0)
                m_gtr = np.isin(sg_0, [0, 1])
                y_gb = np.isin(sg_1, [2, 3, 4, 5])
                for kn, m2 in [
                    ("both_trend", m_gtr & np.isin(sk_g, [0, 1]) & np.isin(sp_g, [0, 1])),
                    ("child_only_disrupt", m_gtr & np.isin(sk_g, [3, 4]) & np.isin(sp_g, [0, 1])),
                    ("parent_conv_front", m_gtr & np.isin(sk_g, [2, 3, 4]) & (sp_g == 2)),
                    ("both_broken", m_gtr & np.isin(sk_g, [3, 4]) & np.isin(sp_g, [3, 4])),
                ]:
                    two_brk[kn]["d_n"] += int(np.sum(m2 & md_g))
                    two_brk[kn]["d_y"] += int(np.sum(m2 & md_g & y_gb))
                    two_brk[kn]["c_n"] += int(np.sum(m2 & mc_g))
                    two_brk[kn]["c_y"] += int(np.sum(m2 & mc_g & y_gb))
                m_gst = np.isin(sg_0, [2, 3, 5])
                y_gi = np.isin(sg_1, [0, 1])
                for kn, m2 in [
                    ("both_div_par", m_gst & np.isin(sk_g, [0, 1]) & np.isin(sp_g, [0, 1]) & co_kp),
                    ("child_div_parent_stall", m_gst & (sk_g == 1) & np.isin(sp_g, [2, 5])),
                    ("both_stalled", m_gst & np.isin(sk_g, [2, 5]) & np.isin(sp_g, [2, 5])),
                    ("both_counter", m_gst & np.isin(sk_g, [3, 4]) & np.isin(sp_g, [3, 4])),
                ]:
                    two_ign[kn]["d_n"] += int(np.sum(m2 & md_g))
                    two_ign[kn]["d_y"] += int(np.sum(m2 & md_g & y_gi))
                    two_ign[kn]["c_n"] += int(np.sum(m2 & mc_g))
                    two_ign[kn]["c_y"] += int(np.sum(m2 & mc_g & y_gi))

    def _fmt_list(dmap):
        out = []
        for si, sn in enumerate(PAIR_STATES):
            v = dmap[si]
            nt, yt = v["d_n"] + v["c_n"], v["d_y"] + v["c_y"]
            out.append({
                "state": sn, "ja": PAIR_STATE_JA[sn], "n": nt,
                "b26_pct": round(100.0 * yt / max(nt, 1), 2) if nt > 0 else None,
                "disc_pct": round(100.0 * v["d_y"] / max(v["d_n"], 1), 2) if v["d_n"] > 0 else None,
                "conf_pct": round(100.0 * v["c_y"] / max(v["c_n"], 1), 2) if v["c_n"] > 0 else None,
            })
        return out

    def _fmt_dict(dmap):
        out = {}
        for kn, v in dmap.items():
            nt, yt = v["d_n"] + v["c_n"], v["d_y"] + v["c_y"]
            out[kn] = {
                "n": nt,
                "b26_pct": round(100.0 * yt / max(nt, 1), 2) if nt > 0 else None,
                "disc_pct": round(100.0 * v["d_y"] / max(v["d_n"], 1), 2) if v["d_n"] > 0 else None,
                "conf_pct": round(100.0 * v["c_y"] / max(v["c_n"], 1), 2) if v["c_n"] > 0 else None,
            }
        return out

    mean_te_up = round(float(np.mean([r["te_bottom_up_bits"] for r in te_rows])), 5) if te_rows else None
    mean_te_dn = round(float(np.mean([r["te_top_down_sameh_bits"] for r in te_rows])), 5) if te_rows else None

    return {
        "timeframe": tf_name,
        "n_bars": n,
        "valid_scales_count": len(scale_rows),
        "scale_rows": scale_rows,
        "overshoot_negative_ratio": f"{sum(1 for x in ov_penalties if x < 0)}/{len(ov_penalties)}",
        "overshoot_median_penalty_pt": round(float(np.median(ov_penalties)), 2) if ov_penalties else None,
        "gap_law": gap_law,
        "cascade": {
            "n_coupled_pairs": len(te_rows),
            "mean_te_bottom_up_bits": mean_te_up,
            "mean_te_top_down_sameh_bits": mean_te_dn,
            "te_ratio_up_over_dn": round(mean_te_up / max(mean_te_dn, 1e-9), 3) if (mean_te_up and mean_te_dn) else None,
            "transfer_entropy_per_k": te_rows,
            "breakdown_wave_by_child": _fmt_list(brk_w),
            "ignition_wave_by_child": _fmt_list(ign_w),
            "breakdown_by_align": {
                ("co_aligned" if fl else "counter_aligned"): {
                    PAIR_STATES[si]: round(100.0 * brk_al[fl][si][1] / max(brk_al[fl][si][0], 1), 2)
                    for si in range(6)
                }
                for fl in (True, False)
            },
            "ignition_by_align": {
                ("co_aligned" if fl else "counter_aligned"): {
                    PAIR_STATES[si]: round(100.0 * ign_al[fl][si][1] / max(ign_al[fl][si][0], 1), 2)
                    for si in range(6)
                }
                for fl in (True, False)
            },
            "pullback_absorption": _fmt_dict(pb_abs),
            "two_hop_breakdown": _fmt_dict(two_brk),
            "two_hop_ignition": _fmt_dict(two_ign),
        },
        "_tch": tch,
        "_hnd": hnd,
    }


def _eval_trade_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    if not recs:
        return {"n": 0}
    net = np.array([r["net_ret"] for r in recs], dtype=float)
    grs = np.array([r["gross_ret"] for r in recs], dtype=float)
    mae = np.array([r["mae"] for r in recs], dtype=float)
    mfe = np.array([r["mfe"] for r in recs], dtype=float)
    hld = np.array([r["hold_bars"] for r in recs], dtype=float)
    blks = np.array([r["block"] for r in recs], dtype=object)
    sides = np.array([r["side"] for r in recs], dtype=int)

    def _pf(arr: np.ndarray) -> float | None:
        if len(arr) == 0:
            return None
        gp = float(np.sum(arr[arr > 0]))
        gl = float(-np.sum(arr[arr < 0]))
        return round(gp / max(gl, 1e-12), 3) if gl > 0 else (99.0 if gp > 0 else 0.0)

    disc_m = np.isin(blks, ["B2", "B3", "B4"])
    conf_m = np.isin(blks, ["B5", "B6"])
    pos_blks = 0
    blk_ev = {}
    for b in ("B2", "B3", "B4", "B5", "B6"):
        mb = blks == b
        if np.any(mb):
            ev_b = 100.0 * float(np.mean(net[mb]))
            blk_ev[b] = {"n": int(np.sum(mb)), "net_ev_pct": round(ev_b, 3), "pf": _pf(net[mb])}
            if ev_b > 0:
                pos_blks += 1
        else:
            blk_ev[b] = {"n": 0, "net_ev_pct": None, "pf": None}

    return {
        "n": len(recs),
        "n_long": int(np.sum(sides == 1)),
        "n_short": int(np.sum(sides == -1)),
        "gross_ev_pct": round(100.0 * float(np.mean(grs)), 3),
        "net_ev_pct": round(100.0 * float(np.mean(net)), 3),
        "pf_net": _pf(net),
        "win_rate_net_pct": round(100.0 * float(np.mean(net > 0)), 2),
        "avg_mae_pct": round(100.0 * float(np.mean(mae)), 3),
        "avg_mfe_pct": round(100.0 * float(np.mean(mfe)), 3),
        "worst_trade_net_pct": round(100.0 * float(np.min(net)), 2),
        "median_hold_bars": round(float(np.median(hld)), 1),
        "disc_n": int(np.sum(disc_m)),
        "disc_net_ev_pct": round(100.0 * float(np.mean(net[disc_m])), 3) if np.any(disc_m) else None,
        "disc_pf": _pf(net[disc_m]),
        "conf_n": int(np.sum(conf_m)),
        "conf_net_ev_pct": round(100.0 * float(np.mean(net[conf_m])), 3) if np.any(conf_m) else None,
        "conf_pf": _pf(net[conf_m]),
        "pos_blocks_of_5": pos_blks,
        "blocks": blk_ev,
    }


def audit_h5_decision_utility(
    df_1h: pd.DataFrame,
    lad: dict[str, Any],
    pair: dict[int, dict[str, np.ndarray]],
    casc: dict[int, dict[str, np.ndarray]],
    tch: dict[int, list[dict[str, Any]]],
    blk_1h: np.ndarray,
    exec_ks: tuple[int, ...] = (6, 7, 8, 9),
) -> dict[str, Any]:
    """H5: Strictly causal, exact dual-symmetric Pure-ZLEMA decision utility audit (0.40% RT cost).

    Evaluates 3 practical trading roles on executable scales k in {6,7,8,9} (89h..377h, sigma >= 8x friction):
      1. Pullback / S/R Touch Entry filtering (U0 Raw -> U1 Cascade Aligned -> U2 Strict Aligned vs U_Trap)
      2. Dynamic Cascade Exit vs Fixed-Horizon Structural-Stop Exit (MAE compression & Net PF lift)
      3. 1-Hop / 2-Hop Upward Ignition Breakout Entry (U3_Ignition)
    """
    lc, lh, ll = lad["lc"], lad["lh"], lad["ll"]
    n = len(lc)
    b26 = blk_1h != "B1"

    def _sim_trade(t0: int, k: int, side: int, mode: str) -> dict[str, Any]:
        S_k = int(ZLEMA_ULTRA_LADDER[k])
        S_kp1 = int(ZLEMA_ULTRA_LADDER[k + 1])
        z1 = lad["scales"][S_kp1]["z"]
        atr1 = lad["scales"][S_kp1]["atr_s"]
        st_k = pair[k]["state_id"]
        os_k = pair[k]["order_sign"]
        ubrk = casc[k]["upward_breakdown_level"]

        max_u = min(n - 1, t0 + S_k)
        p_ent = float(lc[t0])
        u_exit = max_u
        reason = "TIME"
        mae = 0.0
        mfe = 0.0

        for u in range(t0 + 1, max_u + 1):
            fav = float(side) * (lh[u] - p_ent) if side == 1 else float(side) * (ll[u] - p_ent)
            adv = float(side) * (ll[u] - p_ent) if side == 1 else float(side) * (lh[u] - p_ent)
            if fav > mfe:
                mfe = float(fav)
            if -adv > mae:
                mae = float(-adv)

            # Structural Z_{k+1} close break stop (strictly dual-symmetric & Pure-ZLEMA)
            if np.isfinite(z1[u]) and np.isfinite(atr1[u]) and (float(side) * (lc[u] - z1[u]) < -0.35 * atr1[u]):
                u_exit = u
                reason = "ZKP1_STOP"
                break

            if mode == "dynamic_cascade":
                # Exit on upward breakdown wave against trade direction (after >= max(3, d_k//2) bars)
                if (u - t0) >= max(3, int(lad["scales"][S_k]["d_k"]) // 2):
                    sk_u = int(st_k[u])
                    if (sk_u in (3, 4) and int(os_k[u]) != side) or (int(ubrk[u]) >= 3) or (sk_u == 3 and float(side) * (lc[u] - lad["scales"][S_k]["z"][u]) < 0.0):
                        u_exit = u
                        reason = "CASCADE_BREAK"
                        break

        gross = float(side) * (float(lc[u_exit]) - p_ent)
        return {
            "t": t0, "k": k, "side": side, "block": str(blk_1h[t0]),
            "gross_ret": gross, "net_ret": gross - ROUND_TRIP_COST,
            "mae": mae, "mfe": mfe, "hold_bars": u_exit - t0, "reason": reason,
        }

    cohorts_fixed: dict[str, list[dict[str, Any]]] = {
        "U0_Raw_SR_Touch": [],
        "U1_Cascade_Aligned": [],
        "U2_Strict_Pullback_Aligned": [],
        "U_Trap_Or_Counter": [],
        "U3_Cascade_Ignition": [],
    }
    cohorts_dyn: dict[str, list[dict[str, Any]]] = {k: [] for k in cohorts_fixed}

    for k in exec_ks:
        S_k = int(ZLEMA_ULTRA_LADDER[k])
        st_k = pair[k]["state_id"]
        pos_k = pair[k]["price_pos_id"]
        os_k = pair[k]["order_sign"]
        st_p = pair[k + 1]["state_id"]
        os_p = pair[k + 1]["order_sign"]
        trap_k = casc[k]["cascade_collapse_trap"]
        ign_k = casc[k]["upward_ignition_flag"]
        os_g = pair[k + 2]["order_sign"] if (k + 2) in pair else np.zeros(n, dtype=np.int8)

        # Non-overlapping per scale & cohort
        last_exit_fix = {c: -1 for c in cohorts_fixed}
        last_exit_dyn = {c: -1 for c in cohorts_dyn}

        for e in tch[k]:
            t = int(e["t"])
            if not b26[t] or t + S_k >= n:
                continue
            if e["subtype"] not in ("CLEAN_TOUCH", "WICK_RECLAIM"):
                continue
            side = int(e["side"])
            if int(st_k[t]) < 0 or int(st_p[t]) < 0:
                continue

            is_ov = bool(np.isfinite(e["self_overshoot_aligned"]) and e["self_overshoot_aligned"] > 0.5)
            is_trap = bool(trap_k[t] == 1) or (int(pos_k[t]) == 1 and int(st_k[t]) == 4)
            p_aligned = (int(os_p[t]) == side) and (int(st_p[t]) in (0, 1))
            c_healthy = (int(st_k[t]) in (0, 1, 2)) and (int(os_k[t]) == side)

            flags = {
                "U0_Raw_SR_Touch": True,
                "U1_Cascade_Aligned": (not is_ov) and (not is_trap) and p_aligned,
                "U2_Strict_Pullback_Aligned": (not is_ov) and (not is_trap) and p_aligned and c_healthy,
                "U_Trap_Or_Counter": is_trap or is_ov or (int(os_p[t]) == -side),
            }
            for cname, ok_c in flags.items():
                if not ok_c:
                    continue
                if t > last_exit_fix[cname]:
                    rec_f = _sim_trade(t, k, side, "fixed_struct")
                    cohorts_fixed[cname].append(rec_f)
                    last_exit_fix[cname] = t + rec_f["hold_bars"]
                if t > last_exit_dyn[cname]:
                    rec_d = _sim_trade(t, k, side, "dynamic_cascade")
                    cohorts_dyn[cname].append(rec_d)
                    last_exit_dyn[cname] = t + rec_d["hold_bars"]

        # U3: Pure-ZLEMA Upward Ignition Breakout (on rising edge of ign_k == 1)
        last_ign_f, last_ign_d = -1, -1
        for t in range(2, n - S_k):
            if not b26[t]:
                continue
            if ign_k[t] == 1 and ign_k[t - 1] == 0:
                side = int(os_k[t])
                if side == 0 or (int(os_g[t]) == -side):
                    continue
                if t > last_ign_f:
                    rec_f = _sim_trade(t, k, side, "fixed_struct")
                    cohorts_fixed["U3_Cascade_Ignition"].append(rec_f)
                    last_ign_f = t + rec_f["hold_bars"]
                if t > last_ign_d:
                    rec_d = _sim_trade(t, k, side, "dynamic_cascade")
                    cohorts_dyn["U3_Cascade_Ignition"].append(rec_d)
                    last_ign_d = t + rec_d["hold_bars"]

    out_rows = {}
    for cname in cohorts_fixed:
        out_rows[cname] = {
            "fixed_struct_exit": _eval_trade_records(cohorts_fixed[cname]),
            "dynamic_cascade_exit": _eval_trade_records(cohorts_dyn[cname]),
        }
    return {
        "executable_ks": list(exec_ks),
        "executable_scales_hours": [int(ZLEMA_ULTRA_LADDER[k]) for k in exec_ks],
        "round_trip_cost_pct": round(100.0 * ROUND_TRIP_COST, 2),
        "cohorts": out_rows,
    }


def main() -> None:
    t0 = time.time()
    print("[1/6] Loading strictly sealed BTCUSD Dev Universe (1H & 1M -> 4H & 1D)...")
    exp171 = _load_exp171()
    df_1h, df_1m = exp171.load_sealed_wf_universe()
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    assert df_1m.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1m.index.tz)
    df_4h = df_1h.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    df_1d = df_1h.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    print(f"  1M={len(df_1m):,} | 1H={len(df_1h):,} | 4H={len(df_4h):,} | 1D={len(df_1d):,}")

    ts_1h = pd.DatetimeIndex(df_1h.index)
    blk_1h = _block_labels(ts_1h)
    b26_1h = blk_1h != "B1"
    disc_1h = np.isin(blk_1h, ["B2", "B3", "B4"])
    conf_1h = np.isin(blk_1h, ["B5", "B6"])
    n_1h = len(df_1h)

    print("[2/6] Computing 1H Pure-ZLEMA ladder (5..17711), pair kinematics & cascade states...")
    pair_ks_1h = tuple(range(2, 16))
    coupled_ks_1h = tuple(range(2, 15))
    lad_1h = compute_zlema_sr_ladder(df_1h, ladder=ZLEMA_ULTRA_LADDER)
    pair_1h = compute_zlema_pair_ladder(lad_1h, pair_ks=pair_ks_1h)
    casc_1h = {k: compute_zlema_cascade_state(pair_1h, k) for k in coupled_ks_1h}

    print("[3/6] Verifying strict causality (0.0) & exact log-dual symmetry (<1e-10) on real BTCUSD 1H...")
    inv_1h = verify_real_1h_invariants(df_1h, lad_1h, pair_1h, casc_1h, pair_ks_1h, coupled_ks_1h)
    print(f"  Invariants: {inv_1h}")
    assert inv_1h["all_passed"], f"Invariant check failed: {inv_1h}"

    print("[4/6] Running H1 & H3 across ALL 4 timeframes (1D / 4H / 1H / 1M up to 17711)...")
    res_1h = audit_tf_ultra_and_cascade("1h", df_1h, 1.0, lad_pre=lad_1h, pair_pre=pair_1h, compute_sr_handoff=True)
    res_4h = audit_tf_ultra_and_cascade("4h", df_4h, 4.0, compute_sr_handoff=True)
    res_1d = audit_tf_ultra_and_cascade("1d", df_1d, 24.0, compute_sr_handoff=True)
    # On 1m (3.28M bars), run full ultra-ladder + cross-TF cascade waves + full S/R & handoff gap law!
    res_1m = audit_tf_ultra_and_cascade("1m", df_1m, 1.0 / 60.0, compute_sr_handoff=True)

    tch_1h = res_1h.pop("_tch")
    hnd_1h = res_1h.pop("_hnd")
    for r in (res_4h, res_1d, res_1m):
        r.pop("_tch", None)
        r.pop("_hnd", None)

    print("[5/6] Running H2 (3x6 pair geometry), H4 (6x6 coupled matrices) & H5 (Decision Utility, 0.40% RT cost) on 1H...")
    # --- H2: 1H Pair 6-State Occupancy & 3x6 PricePos x PairState Forward Drift ---
    lc = lad_1h["lc"]
    st_occ = np.zeros(6, dtype=np.int64)
    cell_3x6: dict[tuple[int, int], dict[str, list[float]]] = {(p, s): {"d": [], "c": []} for p in range(3) for s in range(6)}
    for k in range(2, 13):
        S_k = int(ZLEMA_ULTRA_LADDER[k])
        sig_k = lad_1h["scales"][S_k]["sigma"]
        st_k = pair_1h[k]["state_id"]
        pos_k = pair_1h[k]["price_pos_id"]
        os_k = pair_1h[k]["order_sign"]
        m_v = b26_1h & (st_k >= 0)
        for si in range(6):
            st_occ[si] += int(np.sum(m_v & (st_k == si)))
        m_len = n_1h - S_k
        fwd = np.full(n_1h, np.nan)
        fwd[:m_len] = (lc[S_k:] - lc[:m_len]) / np.where(np.isfinite(sig_k[:m_len]) & (sig_k[:m_len] > 1e-8), sig_k[:m_len], 1.0)
        idx = np.arange(0, m_len, max(1, S_k // 6))
        idx = idx[b26_1h[idx] & (st_k[idx] >= 0) & (pos_k[idx] >= 0) & (os_k[idx] != 0) & np.isfinite(fwd[idx])]
        al_r = os_k[idx].astype(float) * fwd[idx]
        for ii, rv, is_d in zip(idx, al_r, disc_1h[idx]):
            cell_3x6[(int(pos_k[ii]), int(st_k[ii]))]["d" if is_d else "c"].append(float(rv))

    h2_occ = [
        {"state": PAIR_STATES[i], "ja": PAIR_STATE_JA[PAIR_STATES[i]], "share_pct": round(100.0 * int(st_occ[i]) / max(int(st_occ.sum()), 1), 2)}
        for i in range(6)
    ]
    h2_3x6 = []
    for pi, pname in enumerate(PRICE_POSITIONS):
        for si, sname in enumerate(PAIR_STATES):
            dd, dc = cell_3x6[(pi, si)]["d"], cell_3x6[(pi, si)]["c"]
            da = dd + dc
            h2_3x6.append({
                "price_pos": pname, "state": sname, "n": len(da),
                "drift_b26": round(float(np.mean(da)), 4) if da else None,
                "drift_disc": round(float(np.mean(dd)), 4) if dd else None,
                "drift_conf": round(float(np.mean(dc)), 4) if dc else None,
            })

    # --- H4: 1H 6x6 Coupled Matrix (Drift, Z_k Hold%, k->k+1 Collapse%) ---
    drift_6x6: dict[tuple[int, int], dict[str, list[float]]] = {(i, j): {"d": [], "c": []} for i in range(6) for j in range(6)}
    sr_6x6: dict[tuple[int, int], list[int]] = {(i, j): [] for i in range(6) for j in range(6)}
    hnd_6x6: dict[tuple[int, int], dict[str, list[int]]] = {(i, j): {"d": [], "c": []} for i in range(6) for j in range(6)}

    for k in coupled_ks_1h:
        S_k = int(ZLEMA_ULTRA_LADDER[k])
        st_k, st_p = pair_1h[k]["state_id"], pair_1h[k + 1]["state_id"]
        os_k, os_p = pair_1h[k]["order_sign"], pair_1h[k + 1]["order_sign"]
        if S_k <= 2584 and n_1h > S_k + 10:
            sig_k = lad_1h["scales"][S_k]["sigma"]
            m_len = n_1h - S_k
            fwd = np.full(n_1h, np.nan)
            fwd[:m_len] = (lc[S_k:] - lc[:m_len]) / np.where(np.isfinite(sig_k[:m_len]) & (sig_k[:m_len] > 1e-8), sig_k[:m_len], 1.0)
            idx = np.arange(0, m_len, max(1, S_k // 6))
            idx = idx[b26_1h[idx] & (st_k[idx] >= 0) & (st_p[idx] >= 0) & (os_p[idx] != 0) & (os_k[idx] != 0) & np.isfinite(fwd[idx])]
            for ii, rv, is_d in zip(idx, os_p[idx].astype(float) * fwd[idx], disc_1h[idx]):
                drift_6x6[(int(st_k[ii]), int(st_p[ii]))]["d" if is_d else "c"].append(float(rv))
        for e in tch_1h.get(k, []):
            t = int(e["t"])
            if b26_1h[t] and e["outcome_hold"] is not None and st_k[t] >= 0 and st_p[t] >= 0:
                sr_6x6[(int(st_k[t]), int(st_p[t]))].append(int(e["outcome_hold"]))
        for e in hnd_1h.get(k, []):
            t = int(e["t_brk"])
            if b26_1h[t] and e["archetype"] in HANDOFF_ARCHETYPES and st_k[t] >= 0 and st_p[t] >= 0:
                is_col = 1 if e["archetype"] in ("C_CASCADE_KP2_HOLD", "D_DEEP_BREAKDOWN") else 0
                hnd_6x6[(int(st_k[t]), int(st_p[t]))]["d" if disc_1h[t] else "c"].append(is_col)

    mat_drift, mat_sr, mat_hnd = [], [], []
    for si in range(6):
        for sj in range(6):
            dd, dc = drift_6x6[(si, sj)]["d"], drift_6x6[(si, sj)]["c"]
            da = dd + dc
            mat_drift.append({
                "child": PAIR_STATES[si], "parent": PAIR_STATES[sj], "n": len(da),
                "drift_b26": round(float(np.mean(da)), 4) if da else None,
                "drift_disc": round(float(np.mean(dd)), 4) if dd else None,
                "drift_conf": round(float(np.mean(dc)), 4) if dc else None,
            })
            srl = sr_6x6[(si, sj)]
            mat_sr.append({
                "child": PAIR_STATES[si], "parent": PAIR_STATES[sj], "n": len(srl),
                "hold_pct": round(100.0 * float(np.mean(srl)), 2) if len(srl) >= 20 else None,
            })
            hd, hc = hnd_6x6[(si, sj)]["d"], hnd_6x6[(si, sj)]["c"]
            ha = hd + hc
            mat_hnd.append({
                "child": PAIR_STATES[si], "parent": PAIR_STATES[sj], "n": len(ha),
                "collapse_b26_pct": round(100.0 * float(np.mean(ha)), 2) if len(ha) >= 15 else None,
                "collapse_disc_pct": round(100.0 * float(np.mean(hd)), 2) if len(hd) >= 10 else None,
                "collapse_conf_pct": round(100.0 * float(np.mean(hc)), 2) if len(hc) >= 5 else None,
            })

    hnd_by_parent = []
    for sj, sn in enumerate(PAIR_STATES):
        hd = [x for si in range(6) for x in hnd_6x6[(si, sj)]["d"]]
        hc = [x for si in range(6) for x in hnd_6x6[(si, sj)]["c"]]
        ha = hd + hc
        hnd_by_parent.append({
            "parent": sn, "ja": PAIR_STATE_JA[sn], "n": len(ha),
            "collapse_b26_pct": round(100.0 * float(np.mean(ha)), 2) if ha else None,
            "collapse_disc_pct": round(100.0 * float(np.mean(hd)), 2) if hd else None,
            "collapse_conf_pct": round(100.0 * float(np.mean(hc)), 2) if hc else None,
        })

    # --- H5: Practical Pure-ZLEMA Decision Utility (0.40% RT cost, Dual-Symmetric Long/Short) ---
    h5_out = audit_h5_decision_utility(df_1h, lad_1h, pair_1h, casc_1h, tch_1h, blk_1h, exec_ks=(6, 7, 8, 9))

    # Print crisp audit summary
    print("\n=== CROSS-TF CASCADE UNIVERSALITY (1M / 1H / 4H / 1D) ===")
    for rtf in (res_1m, res_1h, res_4h, res_1d):
        c = rtf["cascade"]
        gl = rtf["gap_law"]
        b_co_div = c["breakdown_by_align"]["co_aligned"]["DIVERGING_TREND"]
        b_ct_x = c["breakdown_by_align"]["counter_aligned"]["COUNTER_CROSS_APPROACH"]
        i_co_div = c["ignition_by_align"]["co_aligned"]["DIVERGING_TREND"]
        i_ct_cd = c["ignition_by_align"]["counter_aligned"]["COUNTER_DIVERGING"]
        tb0 = c["two_hop_breakdown"]["both_trend"]["b26_pct"]
        tb2 = c["two_hop_breakdown"]["parent_conv_front"]["b26_pct"]
        tb3 = c["two_hop_breakdown"]["both_broken"]["b26_pct"]
        print(
            f"  {rtf['timeframe']:2s}: TE_up={c['mean_te_bottom_up_bits']:.4f} / TE_dn={c['mean_te_top_down_sameh_bits']:.4f} ({c['te_ratio_up_over_dn']:.2f}x) | "
            f"Brk(coDIV={b_co_div:.1f}% vs ctCTRX={b_ct_x:.1f}%) | Ign(coDIV={i_co_div:.1f}% vs ctCTRD={i_ct_cd:.1f}%) | "
            f"2Hop({tb0}%->{tb2}%->{tb3}%) | GapLaw={gl['spread_wide_minus_tight_pt'] if gl else None}pt"
        )

    print("\n=== H5: PURE-ZLEMA DECISION UTILITY (BTCUSD 1H, k=6..9, 0.40% RT COST) ===")
    for cname, res_c in h5_out["cohorts"].items():
        fx, dy = res_c["fixed_struct_exit"], res_c["dynamic_cascade_exit"]
        print(
            f"  {cname:26s} | FIX: n={fx.get('n',0):4d} NetEV={fx.get('net_ev_pct')}% PF={fx.get('pf_net')} MAE={fx.get('avg_mae_pct')}% (D={fx.get('disc_net_ev_pct')}% C={fx.get('conf_net_ev_pct')}%) | "
            f"DYN: n={dy.get('n',0):4d} NetEV={dy.get('net_ev_pct')}% PF={dy.get('pf_net')} MAE={dy.get('avg_mae_pct')}% (D={dy.get('disc_net_ev_pct')}% C={dy.get('conf_net_ev_pct')}%)"
        )

    # ==========================================================================
    # [6/6] GENERATE 4 PUBLICATION-GRADE CS-30 PLOTS
    # ==========================================================================
    print("\n[6/6] Generating 4 CS-30 plots...")
    xs = np.arange(6)

    # --- PLOT 1: Cross-TF (1M / 1H / 4H / 1D) Fractal Cascade Universality ---
    fig1, axes1 = plt.subplots(2, 2, figsize=(16.4, 9.4))
    tf_list = [res_1m, res_1h, res_4h, res_1d]
    tf_lbls = ["1M\n(13m..12d)", "1H\n(13h..1.2y)", "4H\n(2d..4.9y)", "1D\n(13d..1.7y)"]
    xtf = np.arange(4)

    ax = axes1[0, 0]
    ax.bar(xtf - 0.18, [r["cascade"]["mean_te_bottom_up_bits"] for r in tf_list], width=0.35, color="#2563eb", label="上向連鎖 TE(P_k → P_{k+1})")
    ax.bar(xtf + 0.18, [r["cascade"]["mean_te_top_down_sameh_bits"] for r in tf_list], width=0.35, color="#dc2626", label="下向重力 TE(P_{k+1} → P_k, 同h)")
    for i, r in enumerate(tf_list):
        c = r["cascade"]
        ax.text(i, max(c["mean_te_bottom_up_bits"], c["mean_te_top_down_sameh_bits"]) + 0.015, f"{c['te_ratio_up_over_dn']:.2f}×", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xtf); ax.set_xticklabels(tf_lbls, fontsize=8.0)
    ax.set_ylim(0, max(r["cascade"]["mean_te_bottom_up_bits"] for r in tf_list) * 1.25)
    ax.set_ylabel("Mean Transfer Entropy (bits)")
    ax.set_title("A. 4時間足横断: 上向連鎖 vs 下向重力 Transfer Entropy", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.4); ax.grid(axis="y", alpha=0.22)

    ax = axes1[0, 1]
    ax.bar(xtf - 0.18, [r["cascade"]["breakdown_by_align"]["co_aligned"]["DIVERGING_TREND"] for r in tf_list], width=0.35, color="#0284c7", label="子:同向・発散加速 → 親崩壊")
    ax.bar(xtf + 0.18, [r["cascade"]["breakdown_by_align"]["counter_aligned"]["COUNTER_CROSS_APPROACH"] for r in tf_list], width=0.35, color="#e11d48", label="子:逆向・異符号接近 → 親崩壊")
    for i, r in enumerate(tf_list):
        v1 = r["cascade"]["breakdown_by_align"]["co_aligned"]["DIVERGING_TREND"]
        v2 = r["cascade"]["breakdown_by_align"]["counter_aligned"]["COUNTER_CROSS_APPROACH"]
        ax.text(i - 0.18, v1 + 1.5, f"{v1:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0369a1")
        ax.text(i + 0.18, v2 + 1.5, f"{v2:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#be123c")
    ax.set_xticks(xtf); ax.set_xticklabels(tf_lbls, fontsize=8.0)
    ax.set_ylim(0, 108); ax.set_ylabel("親 P_{k+1} 失速・転換確率 (%)")
    ax.set_title("B. 4時間足横断: 1ホップ上向崩壊波のフラクタル普遍性", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.3); ax.grid(axis="y", alpha=0.22)

    ax = axes1[1, 0]
    w2 = 0.25
    ax.bar(xtf - w2, [r["cascade"]["two_hop_breakdown"]["both_trend"]["b26_pct"] or 0 for r in tf_list], width=w2, color="#16a34a", label="① 子・親とも推進")
    ax.bar(xtf, [r["cascade"]["two_hop_breakdown"]["parent_conv_front"]["b26_pct"] or 0 for r in tf_list], width=w2, color="#f59e0b", label="② 親が同符号収束へ波及")
    ax.bar(xtf + w2, [r["cascade"]["two_hop_breakdown"]["both_broken"]["b26_pct"] or 0 for r in tf_list], width=w2, color="#dc2626", label="③ 子・親とも異接近/転発散")
    for i, r in enumerate(tf_list):
        tb = r["cascade"]["two_hop_breakdown"]
        for dx, key in [(-w2, "both_trend"), (0.0, "parent_conv_front"), (w2, "both_broken")]:
            v = tb[key]["b26_pct"]
            if v is not None:
                ax.text(i + dx, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(xtf); ax.set_xticklabels(tf_lbls, fontsize=8.0)
    ax.set_ylim(0, 108); ax.set_ylabel("祖父 P_{k+2} 失速・転換確率 (%)")
    ax.set_title("C. 4時間足横断: 2ホップ連鎖波 (P_k × P_{k+1} → P_{k+2})", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.2); ax.grid(axis="y", alpha=0.22)

    ax = axes1[1, 1]
    ax.bar(xtf - 0.18, [r["gap_law"]["tight_q1_collapse_pct"] for r in tf_list], width=0.35, color="#dc2626", label="狭ギャップ Q1 (貫通崩壊)")
    ax.bar(xtf + 0.18, [r["gap_law"]["wide_q4_collapse_pct"] for r in tf_list], width=0.35, color="#16a34a", label="広ギャップ Q4 (貫通崩壊)")
    for i, r in enumerate(tf_list):
        gl = r["gap_law"]
        ax.text(i, max(gl["tight_q1_collapse_pct"], gl["wide_q4_collapse_pct"]) + 1.4, f"{gl['spread_wide_minus_tight_pt']:+.1f}pt", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xtf); ax.set_xticklabels(tf_lbls, fontsize=8.0)
    ax.set_ylim(0, 74); ax.set_ylabel("Z_{k+1} 貫通崩壊率 (%)")
    ax.set_title("D. 4時間足横断 (..17711): gap_{k,k+1} 貫通崩壊則の普遍性", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.3); ax.grid(axis="y", alpha=0.22)

    fig1.tight_layout()
    p1 = PLOTS_DIR / "obs_cs30_h1h3_cross_tf_fractal_cascade_universality.png"
    fig1.savefig(p1, bbox_inches="tight")
    plt.close(fig1)

    # --- PLOT 2: 1H 6x6 Coupled Matrices (Drift, Z_k S/R Hold%, k->k+1 Collapse%) ---
    fig2, axes2 = plt.subplots(1, 3, figsize=(17.6, 5.5))

    def _draw_6x6(ax, rows, val_key, cmap, vmin, vmax, fmt_str, ttl, is_seq=False):
        mat = np.full((6, 6), np.nan)
        for r in rows:
            mat[PAIR_STATES.index(r["child"]), PAIR_STATES.index(r["parent"])] = np.nan if r[val_key] is None else float(r[val_key])
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(xs); ax.set_xticklabels([f"親:{s}" for s in SHORT_JA], fontsize=6.8, rotation=22)
        ax.set_yticks(xs); ax.set_yticklabels([f"子:{s}" for s in SHORT_JA], fontsize=7.0)
        for i in range(6):
            for j in range(6):
                v = mat[i, j]
                if np.isfinite(v):
                    nv = np.clip((v - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
                    col_t = ("white" if nv >= 0.60 else "#111111") if is_seq else ("#111111" if 0.24 <= nv <= 0.78 else "white")
                    ax.text(j, i, format(v, fmt_str), ha="center", va="center", fontsize=6.6, fontweight="bold", color=col_t)
                else:
                    ax.text(j, i, "—", ha="center", va="center", fontsize=6.5, color="#6b7280")
        ax.set_title(ttl, fontweight="bold", fontsize=8.5)
        fig2.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    _draw_6x6(axes2[0], mat_drift, "drift_b26", "RdYlGn", -0.07, 0.07, "+.3f", "A. 6×6 親方向 S_k リターン (σ単位)", is_seq=False)
    _draw_6x6(axes2[1], mat_sr, "hold_pct", "YlGnBu", 48.0, 68.0, ".1f", "B. 6×6 Z_k サポレジ保持率 (%)", is_seq=True)
    _draw_6x6(axes2[2], mat_hnd, "collapse_b26_pct", "RdYlGn_r", 25.0, 68.0, ".0f", "C. 6×6 k→k+1 貫通崩壊率 (%)", is_seq=False)
    fig2.tight_layout()
    p2 = PLOTS_DIR / "obs_cs30_h4_6x6_coupled_matrices.png"
    fig2.savefig(p2, bbox_inches="tight")
    plt.close(fig2)

    # --- PLOT 3: H5 Pure-ZLEMA Decision Utility (Net EV, PF, MAE Compression) ---
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(16.4, 5.4))
    c_order = ["U0_Raw_SR_Touch", "U1_Cascade_Aligned", "U2_Strict_Pullback_Aligned", "U3_Cascade_Ignition", "U_Trap_Or_Counter"]
    c_lbls = ["U0:全S/R反発\n(基底)", "U1:親順行\n+罠除外", "U2:親子同向\n健全押し目", "U3:上向点火\nブレイク", "除外群:\n罠・逆行"]
    xc = np.arange(len(c_order))

    ev_fix = [h5_out["cohorts"][c]["fixed_struct_exit"].get("net_ev_pct") or 0.0 for c in c_order]
    ev_dyn = [h5_out["cohorts"][c]["dynamic_cascade_exit"].get("net_ev_pct") or 0.0 for c in c_order]
    ax3a.bar(xc - 0.18, ev_fix, width=0.35, color="#2563eb", label="固定構造ストップ撤退 (Net EV%, 0.40%控除)")
    ax3a.bar(xc + 0.18, ev_dyn, width=0.35, color="#16a34a", label="動的カスケード崩壊撤退 (Net EV%, 0.40%控除)")
    ax3a.axhline(0.0, color="black", lw=0.9)
    for i, (vf, vd) in enumerate(zip(ev_fix, ev_dyn)):
        ax3a.text(i - 0.18, vf + (0.04 if vf >= 0 else -0.06), f"{vf:+.2f}%", ha="center", va="bottom" if vf >= 0 else "top", fontsize=6.7, fontweight="bold")
        ax3a.text(i + 0.18, vd + (0.04 if vd >= 0 else -0.06), f"{vd:+.2f}%", ha="center", va="bottom" if vd >= 0 else "top", fontsize=6.7, fontweight="bold")
    ax3a.set_xticks(xc); ax3a.set_xticklabels(c_lbls, fontsize=7.6)
    min_ev = min(min(ev_fix), min(ev_dyn), -0.05)
    max_ev = max(max(ev_fix), max(ev_dyn), 0.02)
    ax3a.set_ylim(min_ev * 1.24, max_ev + 0.05)
    ax3a.set_ylabel("Net Expected Value per Trade (%)")
    ax3a.set_title("A. H5 Pure-ZLEMA 独立判断: 0.40%往復コスト控除後 Net EV", fontweight="bold")
    ax3a.legend(loc="lower right", fontsize=7.2); ax3a.grid(axis="y", alpha=0.22)

    mae_fix = [h5_out["cohorts"][c]["fixed_struct_exit"].get("avg_mae_pct") or 0.0 for c in c_order]
    mae_dyn = [h5_out["cohorts"][c]["dynamic_cascade_exit"].get("avg_mae_pct") or 0.0 for c in c_order]
    ax3b.bar(xc - 0.18, mae_fix, width=0.35, color="#f59e0b", label="固定構造ストップ撤退 平均MAE (%)")
    ax3b.bar(xc + 0.18, mae_dyn, width=0.35, color="#7c3aed", label="動的カスケード崩壊撤退 平均MAE (%)")
    for i, (mf, md) in enumerate(zip(mae_fix, mae_dyn)):
        ax3b.text(i - 0.18, mf + 0.05, f"{mf:.2f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
        ax3b.text(i + 0.18, md + 0.05, f"{md:.2f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax3b.set_xticks(xc); ax3b.set_xticklabels(c_lbls, fontsize=7.6)
    ax3b.set_ylim(0, max(max(mae_fix), max(mae_dyn)) * 1.26)
    ax3b.set_ylabel("Average Adverse Excursion MAE (%)")
    ax3b.set_title("B. H5 動的カスケード撤退による平均逆行幅 (MAE) 圧縮効果", fontweight="bold")
    ax3b.legend(loc="upper right", fontsize=7.2); ax3b.grid(axis="y", alpha=0.22)

    fig3.tight_layout()
    p3 = PLOTS_DIR / "obs_cs30_h5_pure_zlema_decision_utility.png"
    fig3.savefig(p3, bbox_inches="tight")
    plt.close(fig3)

    # --- PLOT 4: Space-Time Cascade Hovmoller Map (BTCUSD 1H, P2..P15) ---
    fig4, axes4 = plt.subplots(4, 1, figsize=(17.0, 12.0), gridspec_kw={"height_ratios": [1.0, 1.35, 1.0, 1.35]})
    cmap_st = matplotlib.colors.ListedColormap([PAIR_STATE_COLORS[sn] for sn in PAIR_STATES])
    patches = [mpatches.Patch(color=PAIR_STATE_COLORS[sn], label=PAIR_STATE_JA[sn]) for sn in PAIR_STATES]
    full_st_mat = np.vstack([pair_1h[k]["state_id"] for k in pair_ks_1h])
    pair_ylbls = [f"P{k}({ZLEMA_ULTRA_LADDER[k]}/{ZLEMA_ULTRA_LADDER[k+1]})" for k in pair_ks_1h]
    c_usd = df_1h["close"].to_numpy(dtype=float)

    hov_wins = [
        (0, "2023-09-15 00:00:00+00:00", "2024-04-01 00:00:00+00:00", "① 2023-09 〜 2024-04：下位から上位へ駆け上がる強気点火カスケード波"),
        (2, "2024-06-01 00:00:00+00:00", "2025-04-01 00:00:00+00:00", "② 2024-06 〜 2025-04：B4 振動→11月大点火→2025年初天井崩壊カスケード波"),
    ]
    for row_top, ws, we, ttl in hov_wins:
        i0 = int(ts_1h.searchsorted(pd.Timestamp(ws), side="left"))
        i1 = int(ts_1h.searchsorted(pd.Timestamp(we), side="right"))
        sl = slice(i0, i1, 4)
        dt_w = ts_1h[sl]
        ax_p, ax_h = axes4[row_top], axes4[row_top + 1]
        ax_p.plot(dt_w, c_usd[sl], color="#111827", lw=1.15, label="BTCUSD 1H Close (USD)")
        ax_p.plot(dt_w, np.exp(lad_1h["scales"][233]["z"][sl]), color="#2563eb", lw=1.0, alpha=0.85, label="Z(233h)")
        ax_p.plot(dt_w, np.exp(lad_1h["scales"][987]["z"][sl]), color="#dc2626", lw=1.1, alpha=0.85, label="Z(987h)")
        ax_p.set_ylabel("Price (USD)")
        ax_p.set_title(ttl, fontweight="bold")
        ax_p.legend(loc="upper left", fontsize=7.0, ncol=3); ax_p.grid(alpha=0.22); ax_p.set_xticklabels([])
        ax_h.imshow(
            full_st_mat[:, sl], aspect="auto", origin="lower", cmap=cmap_st, vmin=0, vmax=5,
            extent=[mdates.date2num(dt_w[0]), mdates.date2num(dt_w[-1]), -0.5, len(pair_ks_1h) - 0.5],
        )
        ax_h.set_yticks(np.arange(0, len(pair_ks_1h), 2))
        ax_h.set_yticklabels([pair_ylbls[i] for i in range(0, len(pair_ks_1h), 2)], fontsize=6.6)
        ax_h.xaxis_date(); ax_h.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax_h.set_ylabel("Pair Scale (k / k+1)")
        if row_top == 0:
            ax_h.legend(handles=patches, loc="upper right", fontsize=6.8, ncol=6, framealpha=0.92)

    fig4.tight_layout()
    p4 = PLOTS_DIR / "obs_cs30_h3_spacetime_hovmoller_maps.png"
    fig4.savefig(p4, bbox_inches="tight")
    plt.close(fig4)

    payload = _clean_json({
        "experiment_id": "240-cs30-zlema-pair-kinematics-and-cascade-chain",
        "issue": 240,
        "holdout_sealed_after": str(HOLDOUT_START),
        "invariants_real_1h": inv_1h,
        "h1_h3_by_timeframe": {"1m": res_1m, "1h": res_1h, "4h": res_4h, "1d": res_1d},
        "h2_1h_pair_kinematics": {"occupancy": h2_occ, "matrix_3x6": h2_3x6},
        "h4_1h_6x6_coupled": {
            "drift_6x6": mat_drift,
            "sr_hold_6x6": mat_sr,
            "handoff_collapse_6x6": mat_hnd,
            "handoff_by_parent": hnd_by_parent,
        },
        "h5_decision_utility": h5_out,
        "plots": [p.name for p in (p1, p2, p3, p4)],
        "elapsed_sec": round(time.time() - t0, 1),
    })
    out_json = EXP_DIR / "metrics.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\n[DONE] CS-30 completed in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
