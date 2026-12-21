#!/usr/bin/env python3
"""CS-29 (#238): Independent Pure-ZLEMA S/R Physics, Active Scale k* & k -> k+1 Handoffs.

Constructs a completely independent knowledge base for Pure-ZLEMA (zero SMA
assumptions transferred) under SPEC-EVAL-001 v1.0.0:
  - H1: Price <-> Z_k S/R Hold anatomy across k=2..12 (13h..1597h): touch subtypes
        (CLEAN_TOUCH / WICK_RECLAIM / CLOSE_BREAK), slope alignment, touch fatigue,
        self-overshoot scale polarity, parent cushion, and post-break polarity flip.
  - H2: Active scale k*(t) identification — empirical active-scale distribution across
        regimes + strictly causal online `sr_health(t, k)` Hold% & MFE/MAE lift (Disc->Conf, 5/5).
  - H3: `k -> k+1` handoff mechanics when Z_k loses S/R effect: 5-archetype transition
        matrix (A_FAKEOUT / B1_RESUME / B2_SANDWICH / C_CASCADE_KP2 / D_DEEP_BREAK),
        scale-normalized travel time `tau / S_k`, and structural determinants at `t_brk`
        (`parent_vel_{k+1}` x `gap_{k,k+1}`, `break_impulse`, `parent_respect_ema`).
  - H4: Real BTCUSD 1H 4-archetype chart anatomy + mandatory real-data causality (0.0)
        and log-dual symmetry (< 1e-10, 0 event/index mismatches) invariants.

Final Holdout >= 2026-04-01 00:00Z STRICTLY SEALED.
"""

from __future__ import annotations

import json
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

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
PLOTS_DIR = EXP_DIR / "plots"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import HOLDOUT_START, WF_DEV_BLOCKS, WF_DEV_END, WF_DEV_START
from src.data_loader import load_ohlcv
from src.mtf_bb_field import invert_ohlc_log_dual
from src.zlema_sr_field import (
    HANDOFF_ARCHETYPES,
    TOUCH_SUBTYPES,
    ZLEMA_FOCAL_KS,
    ZLEMA_SR_LADDER,
    analyze_zlema_handoffs,
    compute_causal_active_sr_scale,
    compute_zlema_sr_ladder,
    detect_zlema_sr_touches,
)

plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 140,
    "font.size": 8.4,
})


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
        m = (ts_idx >= pd.Timestamp(bs, tz="UTC")) & (ts_idx <= pd.Timestamp(be, tz="UTC") + pd.Timedelta(hours=23))
        out[m] = bname[:2]
    return out


def _agg_touches(ev_list: list[dict[str, Any]]) -> dict[str, Any]:
    res = [e for e in ev_list if e["outcome_hold"] is not None]
    n_tot = len(ev_list)
    n_res = len(res)
    if n_res == 0:
        return {"n_total": n_tot, "n_resolved": 0, "hold_pct": None, "mfe": None, "mae": None, "mfe_mae": None}
    hold_pct = 100.0 * float(np.mean([e["outcome_hold"] for e in res]))
    mfe = float(np.mean([e["mfe_sr"] for e in res]))
    mae = float(np.mean([e["mae_sr"] for e in res]))
    ratio = mfe / max(mae, 1e-8)
    pf_ev = [e["polarity_flip_hold"] for e in res if e["outcome_hold"] == 0 and e["polarity_flip_hold"] is not None]
    pflip_pct = (100.0 * float(np.mean(pf_ev))) if pf_ev else None
    return {
        "n_total": n_tot,
        "n_resolved": n_res,
        "hold_pct": round(hold_pct, 2),
        "mfe": round(mfe, 4),
        "mae": round(mae, 4),
        "mfe_mae": round(ratio, 3),
        "n_pflip": len(pf_ev),
        "pflip_hold_pct": None if pflip_pct is None else round(pflip_pct, 2),
    }


def _agg_handoffs(ev_list: list[dict[str, Any]]) -> dict[str, Any]:
    n_tot = len(ev_list)
    res = [e for e in ev_list if e["archetype"] in HANDOFF_ARCHETYPES]
    n_res = len(res)
    counts = {a: sum(1 for e in res if e["archetype"] == a) for a in HANDOFF_ARCHETYPES}
    pcts = {a: (round(100.0 * counts[a] / n_res, 2) if n_res > 0 else 0.0) for a in HANDOFF_ARCHETYPES}
    taus = [e["tau_kp1_norm"] for e in res if e["tau_kp1_norm"] is not None]
    b_tot = pcts["B1_HANDOFF_KP1_RESUME"] + pcts["B2_HANDOFF_KP1_SANDWICH"]
    cd_tot = pcts["C_CASCADE_KP2_HOLD"] + pcts["D_DEEP_BREAKDOWN"]
    return {
        "n_total": n_tot,
        "n_resolved": n_res,
        "unresolved_pct": round(100.0 * (n_tot - n_res) / max(n_tot, 1), 2),
        "counts": counts,
        "pcts": pcts,
        "clean_handoff_kp1_pct": round(b_tot, 2),
        "cascade_fail_kp1_pct": round(cd_tot, 2),
        "tau_norm_med": None if not taus else round(float(np.median(taus)), 3),
        "tau_norm_p25": None if not taus else round(float(np.percentile(taus, 25)), 3),
        "tau_norm_p75": None if not taus else round(float(np.percentile(taus, 75)), 3),
    }


def _max_abs_diff_strict(a: np.ndarray, b: np.ndarray, sl: slice) -> float:
    x, y = a[sl], b[sl]
    fx, fy = np.isfinite(x), np.isfinite(y)
    if np.any(fx ^ fy):
        return float("inf")
    both = fx & fy
    return float(np.max(np.abs(x[both] - y[both]))) if np.any(both) else 0.0


def run_real_data_invariants(
    df_1h: pd.DataFrame,
    lad_ref: dict[str, Any],
    tch_ref: dict[int, list[dict[str, Any]]],
    act_ref: dict[str, Any],
    hnd_ref: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    t0 = time.time()
    shock_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    i_cut = int(np.searchsorted(pd.DatetimeIndex(df_1h.index), shock_ts, side="left"))
    sl_pre = slice(0, i_cut)

    df_s = df_1h.copy()
    df_s.loc[pd.DatetimeIndex(df_s.index) >= shock_ts, ["open", "high", "low", "close"]] *= 1.45
    lad_s = compute_zlema_sr_ladder(df_s, ladder=ZLEMA_SR_LADDER)
    tch_s = detect_zlema_sr_touches(df_s, lad_s, focal_ks=ZLEMA_FOCAL_KS)
    act_s = compute_causal_active_sr_scale(df_s, lad_s, tch_s, focal_ks=ZLEMA_FOCAL_KS)
    hnd_s = analyze_zlema_handoffs(df_s, lad_s, focal_ks=ZLEMA_FOCAL_KS)

    lad_caus = 0.0
    for S in ZLEMA_SR_LADDER:
        for key in ("z", "atr_s", "sigma", "z_rms", "dist", "vel", "acc", "self_overshoot", "gap_next", "gap_prev"):
            lad_caus = max(lad_caus, _max_abs_diff_strict(lad_ref["scales"][S][key], lad_s["scales"][S][key], sl_pre))
    act_caus = max(
        _max_abs_diff_strict(act_ref["respect_ema"], act_s["respect_ema"], sl_pre),
        _max_abs_diff_strict(act_ref["sr_health"], act_s["sr_health"], sl_pre),
    )
    act_k_caus_mm = int(np.sum(act_ref["active_k_causal"][sl_pre] != act_s["active_k_causal"][sl_pre]))
    tch_caus_mm = 0
    hnd_caus_mm = 0
    for k in ZLEMA_FOCAL_KS:
        ta = [e for e in tch_ref[k] if e["t"] < i_cut]
        tb = [e for e in tch_s[k] if e["t"] < i_cut]
        if len(ta) != len(tb):
            tch_caus_mm += abs(len(ta) - len(tb)) + 1
        else:
            for a, b in zip(ta, tb):
                if a["t"] != b["t"] or a["side"] != b["side"] or a["subtype"] != b["subtype"]:
                    tch_caus_mm += 1
                if a["confirm_idx"] < i_cut and a["outcome_hold"] != b["outcome_hold"]:
                    tch_caus_mm += 1
        ha = [e for e in hnd_ref[k] if e["t_brk"] < i_cut]
        hb = [e for e in hnd_s[k] if e["t_brk"] < i_cut]
        if len(ha) != len(hb):
            hnd_caus_mm += abs(len(ha) - len(hb)) + 1
        else:
            for a, b in zip(ha, hb):
                if a["t_brk"] != b["t_brk"] or a["side"] != b["side"]:
                    hnd_caus_mm += 1
                if a["confirm_idx"] < i_cut and a["archetype"] != b["archetype"]:
                    hnd_caus_mm += 1
    assert max(lad_caus, act_caus) == 0.0 and act_k_caus_mm == 0 and tch_caus_mm == 0 and hnd_caus_mm == 0, (
        f"Causality failed: lad={lad_caus}, act={act_caus}, act_k_mm={act_k_caus_mm}, tch_mm={tch_caus_mm}, hnd_mm={hnd_caus_mm}"
    )

    # Exact log-dual symmetry on real BTCUSD 1H
    p0 = float(df_1h["close"].iloc[0])
    df_d = invert_ohlc_log_dual(df_1h, p0=p0)
    lad_d = compute_zlema_sr_ladder(df_d, ladder=ZLEMA_SR_LADDER)
    tch_d = detect_zlema_sr_touches(df_d, lad_d, focal_ks=ZLEMA_FOCAL_KS)
    act_d = compute_causal_active_sr_scale(df_d, lad_d, tch_d, focal_ks=ZLEMA_FOCAL_KS)
    hnd_d = analyze_zlema_handoffs(df_d, lad_d, focal_ks=ZLEMA_FOCAL_KS)

    even_err, odd_err = 0.0, 0.0
    for S in ZLEMA_SR_LADDER:
        for ek in ("atr_s", "sigma", "z_rms"):
            even_err = max(even_err, _max_abs_diff_strict(lad_ref["scales"][S][ek], lad_d["scales"][S][ek], slice(None)))
        for ok in ("dist", "vel", "acc", "self_overshoot", "gap_next", "gap_prev"):
            odd_err = max(odd_err, _max_abs_diff_strict(lad_ref["scales"][S][ok], -lad_d["scales"][S][ok], slice(None)))
    even_err = max(
        even_err,
        _max_abs_diff_strict(act_ref["respect_ema"], act_d["respect_ema"], slice(None)),
        _max_abs_diff_strict(act_ref["sr_health"], act_d["sr_health"], slice(None)),
    )
    act_k_dual_mm = int(np.sum(act_ref["active_k_causal"] != act_d["active_k_causal"])) + int(
        np.sum(act_ref["nearest_defended_k"] != act_d["nearest_defended_k"])
    )
    tch_dual_mm = 0
    hnd_dual_mm = 0
    for k in ZLEMA_FOCAL_KS:
        if len(tch_ref[k]) != len(tch_d[k]):
            tch_dual_mm += abs(len(tch_ref[k]) - len(tch_d[k])) + 1
        else:
            for a, b in zip(tch_ref[k], tch_d[k]):
                if (
                    a["t"] != b["t"]
                    or a["side"] != -b["side"]
                    or a["subtype"] != b["subtype"]
                    or a["outcome_hold"] != b["outcome_hold"]
                    or a["polarity_flip_hold"] != b["polarity_flip_hold"]
                ):
                    tch_dual_mm += 1
        if len(hnd_ref[k]) != len(hnd_d[k]):
            hnd_dual_mm += abs(len(hnd_ref[k]) - len(hnd_d[k])) + 1
        else:
            for a, b in zip(hnd_ref[k], hnd_d[k]):
                if (
                    a["t_brk"] != b["t_brk"]
                    or a["side"] != -b["side"]
                    or a["archetype"] != b["archetype"]
                    or a["tau_kp1"] != b["tau_kp1"]
                ):
                    hnd_dual_mm += 1
    assert even_err < 1e-10 and odd_err < 1e-10 and act_k_dual_mm == 0 and tch_dual_mm == 0 and hnd_dual_mm == 0, (
        f"Dual failed: even={even_err}, odd={odd_err}, act_mm={act_k_dual_mm}, tch_mm={tch_dual_mm}, hnd_mm={hnd_dual_mm}"
    )

    print(
        f"  [PASS] CS-29 Real-Data Invariants: Causality == 0.0 (lad={lad_caus:.1e}, act={act_caus:.1e}, mm=0) | "
        f"Dual < 1e-10 (even={even_err:.2e}, odd={odd_err:.2e}, act_mm=0, tch_mm=0, hnd_mm=0) in {time.time() - t0:.1f}s"
    )
    return {
        "shock_cutoff_utc": "2024-06-01T00:00:00Z",
        "ladder_causality_max_diff": lad_caus,
        "active_sr_causality_max_diff": act_caus,
        "causality_event_mismatches": act_k_caus_mm + tch_caus_mm + hnd_caus_mm,
        "dual_even_max_err": even_err,
        "dual_odd_max_err": odd_err,
        "dual_active_k_mismatches": act_k_dual_mm,
        "dual_touch_mismatches": tch_dual_mm,
        "dual_handoff_mismatches": hnd_dual_mm,
        "all_invariants_passed": True,
    }


def _plot_cs29_figures(
    df_1h: pd.DataFrame,
    z_ladder: dict[str, Any],
    h1: dict[str, Any],
    h2: dict[str, Any],
    h3: dict[str, Any],
    h4_cases: dict[str, Any],
) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    ks = [r["k"] for r in h1["per_k_b26"]]
    k_lbls = [f"k={r['k']}\n({r['scale_k']}h)" for r in h1["per_k_b26"]]
    xk = np.arange(len(ks))

    # --- Fig 1: H1 Pure-ZLEMA S/R Hold Anatomy by k ---
    fig1, axes1 = plt.subplots(2, 2, figsize=(16.4, 9.6))

    # A. Per-k overall Hold% (Disc vs Conf) & Polarity-Flip Hold%
    ax = axes1[0, 0]
    ax.plot(xk, [r["disc"]["hold_pct"] or np.nan for r in h1["per_k_b26"]], "o-", color="#2563eb", lw=1.8, label="Disc (B2..B4) Hold%")
    ax.plot(xk, [r["conf"]["hold_pct"] or np.nan for r in h1["per_k_b26"]], "s--", color="#dc2626", lw=1.8, label="Conf (B5..B6) Hold%")
    ax.plot(xk, [r["b26"]["pflip_hold_pct"] or np.nan for r in h1["per_k_b26"]], "^:", color="#7c3aed", lw=1.6, label="ブレイク後ロールリバーサル Hold% (B26)")
    ax.axhline(50.0, color="black", ls=":", lw=0.9)
    ax.set_xticks(xk); ax.set_xticklabels(k_lbls, fontsize=6.9)
    ax.set_ylim(25, 80); ax.set_ylabel("S/R Hold Rate (%)")
    ax.set_title("A. k別 Pure-ZLEMA サポレジ保持率 (Disc vs Conf) & ロールリバーサル", fontweight="bold")
    ax.legend(loc="best", fontsize=7.2); ax.grid(alpha=0.22)

    # B. Touch Subtype (CLEAN_TOUCH / WICK_RECLAIM / CLOSE_BREAK) & Slope Alignment (Disc vs Conf)
    ax = axes1[0, 1]
    sub_keys = [("CLEAN_TOUCH", "CLEAN\n接触"), ("WICK_RECLAIM", "ヒゲ貫通\n復帰"), ("CLOSE_BREAK", "終値\n貫通")]
    slp_keys = [("vel_with", "傾き順行\n(d*vel>0)"), ("vel_against", "傾き逆行\n(d*vel<=0)")]
    fat_keys = [("touch_1", "1回目\n接触"), ("touch_2", "2回目\n接触"), ("touch_3p", "3回目+\n疲労")]
    all_cats = [(k, lbl, h1["by_subtype"][k]) for k, lbl in sub_keys] + [(k, lbl, h1["by_slope"][k]) for k, lbl in slp_keys] + [(k, lbl, h1["by_fatigue"][k]) for k, lbl in fat_keys]
    xc = np.arange(len(all_cats))
    vd = [c[2]["disc"]["hold_pct"] or 0.0 for c in all_cats]
    vc = [c[2]["conf"]["hold_pct"] or 0.0 for c in all_cats]
    ax.bar(xc - 0.19, vd, width=0.36, color="#2563eb", label="Disc (B2..B4)")
    ax.bar(xc + 0.19, vc, width=0.36, color="#dc2626", label="Conf (B5..B6)")
    ax.axhline(50.0, color="black", ls="--", lw=0.8)
    ax.axvline(2.5, color="#9ca3af", ls=":", lw=1.0)
    ax.axvline(4.5, color="#9ca3af", ls=":", lw=1.0)
    for i in range(len(all_cats)):
        ax.text(i - 0.19, vd[i] + 0.8, f"{vd[i]:.1f}", ha="center", va="bottom", fontsize=6.0, color="#1e3a8a")
        ax.text(i + 0.19, vc[i] + 0.8, f"{vc[i]:.1f}", ha="center", va="bottom", fontsize=6.0, color="#991b1b")
    ax.set_xticks(xc); ax.set_xticklabels([c[1] for c in all_cats], fontsize=6.8)
    ax.set_ylim(25, 76); ax.set_ylabel("S/R Hold Rate (%)")
    ax.set_title("B. 接触形状・傾き整合・接触疲労別の保持率 (Disc → Conf 再現)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.3); ax.grid(axis="y", alpha=0.22)

    # C. Self-Overshoot scale-dependent polarity (B26 Hold% & MFE/MAE by k)
    ax = axes1[1, 0]
    ov_pos = [r["ov_pos_hold_pct"] if r["ov_pos_hold_pct"] is not None else np.nan for r in h1["self_overshoot_by_k"]]
    ov_zero = [r["ov_zero_hold_pct"] if r["ov_zero_hold_pct"] is not None else np.nan for r in h1["self_overshoot_by_k"]]
    ax.plot(xk, ov_pos, "D-", color="#dc2626", lw=1.8, label="自己オーバーシュートあり (残像中の接触)")
    ax.plot(xk, ov_zero, "o--", color="#16a34a", lw=1.6, label="通常接触 (オーバーシュートなし)")
    ax.axhline(50.0, color="black", ls=":", lw=0.9)
    ax.set_xticks(xk); ax.set_xticklabels(k_lbls, fontsize=6.9)
    ax.set_ylim(20, 82); ax.set_ylabel("S/R Hold Rate (%, B26)")
    ax.set_title("C. ZLEMA 固有「自己オーバーシュート（残像）」のスケール別保持率", fontweight="bold")
    ax.legend(loc="best", fontsize=7.2); ax.grid(alpha=0.22)

    # D. Parent cushion (Z_{k+1} behind Z_k vs overhead) by k (B26)
    ax = axes1[1, 1]
    cb = [r["cushion_behind_hold"] if r["cushion_behind_hold"] is not None else np.nan for r in h1["parent_cushion_by_k"]]
    co = [r["parent_overhead_hold"] if r["parent_overhead_hold"] is not None else np.nan for r in h1["parent_cushion_by_k"]]
    ax.bar(xk - 0.19, cb, width=0.36, color="#0d9488", label="親 Z_{k+1} が背後で下支え (gap>0)")
    ax.bar(xk + 0.19, co, width=0.36, color="#f59e0b", label="親 Z_{k+1} が逆側で頭上抵抗 (gap<=0)")
    ax.axhline(50.0, color="black", ls="--", lw=0.8)
    ax.set_xticks(xk); ax.set_xticklabels(k_lbls, fontsize=6.9)
    ax.set_ylim(25, 76); ax.set_ylabel("S/R Hold Rate (%, B26)")
    ax.set_title("D. 親スケール Z_{k+1} の配置（背後支持 vs 逆側圧力）による保持率差", fontweight="bold")
    ax.legend(loc="best", fontsize=7.2); ax.grid(axis="y", alpha=0.22)

    fig1.tight_layout()
    fig1.savefig(PLOTS_DIR / "obs_cs29_h1_zlema_sr_hold_anatomy_by_k.png", bbox_inches="tight")
    plt.close(fig1)

    # --- Fig 2: H2 Active Scale k* Distribution & Causal Resonance Lift ---
    fig2, axes2 = plt.subplots(1, 3, figsize=(17.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})

    # A. Active k* share heatmap across blocks B1..B6
    blks = ["B1", "B2", "B3", "B4", "B5", "B6"]
    mat_ak = np.zeros((len(blks), len(ks)))
    for bi, bn in enumerate(blks):
        dist_b = h2["active_k_share_by_block"][bn]
        for ki, k in enumerate(ks):
            mat_ak[bi, ki] = dist_b.get(str(k), 0.0)
    im = axes2[0].imshow(mat_ak, cmap="YlGnBu", aspect="auto")
    axes2[0].set_xticks(xk); axes2[0].set_xticklabels([f"{ZLEMA_SR_LADDER[k]}h" for k in ks], fontsize=6.6, rotation=30)
    axes2[0].set_yticks(np.arange(len(blks))); axes2[0].set_yticklabels(blks)
    vmax = float(np.max(mat_ak)) if np.max(mat_ak) > 0 else 1.0
    for bi in range(len(blks)):
        for ki in range(len(ks)):
            v = mat_ak[bi, ki]
            axes2[0].text(ki, bi, f"{v:.1f}", ha="center", va="center", fontsize=6.1, color=("white" if v / vmax > 0.58 else "#111111"))
    axes2[0].set_title("A. 因果活性スケール k*(t) のブロック別占有率 (%)", fontweight="bold")
    fig2.colorbar(im, ax=axes2[0], fraction=0.046, pad=0.03)

    # B. Causal sr_health quintiles Q1..Q5 Hold% (Disc vs Conf)
    qs_rows = h2["sr_health_quintiles"]
    xq = np.arange(5)
    axes2[1].bar(xq - 0.18, [r["disc"]["hold_pct"] or 0.0 for r in qs_rows], width=0.34, color="#2563eb", label="Disc (B2..B4)")
    axes2[1].bar(xq + 0.18, [r["conf"]["hold_pct"] or 0.0 for r in qs_rows], width=0.34, color="#dc2626", label="Conf (B5..B6)")
    axes2[1].axhline(50.0, color="black", ls="--", lw=0.8)
    for i, r in enumerate(qs_rows):
        axes2[1].text(i - 0.18, (r["disc"]["hold_pct"] or 0) + 0.8, f"{r['disc']['hold_pct']:.1f}", ha="center", va="bottom", fontsize=6.5)
        axes2[1].text(i + 0.18, (r["conf"]["hold_pct"] or 0) + 0.8, f"{r['conf']['hold_pct']:.1f}", ha="center", va="bottom", fontsize=6.5)
    axes2[1].set_xticks(xq); axes2[1].set_xticklabels([f"Q{i+1}\n({'低' if i==0 else ('高' if i==4 else '')})" for i in range(5)])
    axes2[1].set_ylim(25, 76); axes2[1].set_ylabel("S/R Hold Rate (%)")
    axes2[1].set_title("B. 因果 S/R 共鳴スコア sr_health 5分位別 保持率", fontweight="bold")
    axes2[1].legend(loc="upper left", fontsize=7.3); axes2[1].grid(axis="y", alpha=0.22)

    # C. Block-by-block Q5 vs Q1 Hold% lift (5/5 consistency check)
    b26_blks = ["B2", "B3", "B4", "B5", "B6"]
    xb = np.arange(len(b26_blks))
    q5_b = [h2["sr_health_q5_vs_q1_by_block"][bn]["q5_hold_pct"] or 0.0 for bn in b26_blks]
    q1_b = [h2["sr_health_q5_vs_q1_by_block"][bn]["q1_hold_pct"] or 0.0 for bn in b26_blks]
    axes2[2].bar(xb - 0.18, q1_b, width=0.34, color="#9ca3af", label="Q1 (低 sr_health)")
    axes2[2].bar(xb + 0.18, q5_b, width=0.34, color="#16a34a", label="Q5 (高 sr_health)")
    axes2[2].axhline(50.0, color="black", ls="--", lw=0.8)
    for i in range(len(b26_blks)):
        axes2[2].text(i + 0.18, q5_b[i] + 0.8, f"{q5_b[i]-q1_b[i]:+.1f}pt", ha="center", va="bottom", fontsize=6.5, color="#14532d", fontweight="bold")
    axes2[2].set_xticks(xb); axes2[2].set_xticklabels(b26_blks)
    axes2[2].set_ylim(25, 78); axes2[2].set_ylabel("S/R Hold Rate (%)")
    axes2[2].set_title(f"C. ブロック別 Q5 vs Q1 リフト ({h2['q5_beats_q1_blocks']}/5 勝)", fontweight="bold")
    axes2[2].legend(loc="upper left", fontsize=7.2); axes2[2].grid(axis="y", alpha=0.22)

    fig2.tight_layout()
    fig2.savefig(PLOTS_DIR / "obs_cs29_h2_active_scale_k_distribution_and_resonance.png", bbox_inches="tight")
    plt.close(fig2)

    # --- Fig 3: H3 k -> k+1 Handoff Transition Matrix & Structural Determinants ---
    fig3, axes3 = plt.subplots(1, 3, figsize=(17.6, 5.4), gridspec_kw={"width_ratios": [1.25, 0.95, 1.05]})

    # A. Stacked bar of 5 handoff archetypes across k=2..12 (B26)
    arch_cols = {
        "A_FAKEOUT_RECLAIM": ("#f59e0b", "A: 騙し復帰 (Z_k回復)"),
        "B1_HANDOFF_KP1_RESUME": ("#16a34a", "B1: k+1保持→Z_k奪還再開"),
        "B2_HANDOFF_KP1_SANDWICH": ("#0d9488", "B2: k+1保持→[k+1,k]挟み"),
        "C_CASCADE_KP2_HOLD": ("#3b82f6", "C: k+1失効→k+2保持"),
        "D_DEEP_BREAKDOWN": ("#dc2626", "D: k+2超え深部崩壊"),
    }
    bottom = np.zeros(len(ks))
    for arch in HANDOFF_ARCHETYPES:
        vals = np.array([r["b26"]["pcts"][arch] for r in h3["per_k_handoffs"]])
        col, lbl = arch_cols[arch]
        axes3[0].bar(xk, vals, bottom=bottom, color=col, width=0.70, label=lbl)
        bottom += vals
    axes3[0].set_xticks(xk); axes3[0].set_xticklabels(k_lbls, fontsize=6.6)
    axes3[0].set_ylim(0, 108); axes3[0].set_ylabel("Transition Probability (%)")
    axes3[0].set_title("A. Z_k 失効後の 5 類型遷移確率 (k=2..12, B26)", fontweight="bold")
    axes3[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=6.8, ncol=2)
    axes3[0].grid(axis="y", alpha=0.22)

    # B. Scale-normalized travel time tau_kp1 / S_k across k
    med_t = [r["b26"]["tau_norm_med"] or np.nan for r in h3["per_k_handoffs"]]
    p25_t = [r["b26"]["tau_norm_p25"] or np.nan for r in h3["per_k_handoffs"]]
    p75_t = [r["b26"]["tau_norm_p75"] or np.nan for r in h3["per_k_handoffs"]]
    axes3[1].fill_between(xk, p25_t, p75_t, color="#2563eb", alpha=0.22, label="IQR (p25..p75)")
    axes3[1].plot(xk, med_t, "o-", color="#1e3a8a", lw=1.8, label="中央値 τ(k→k+1) / S_k")
    axes3[1].set_xticks(xk); axes3[1].set_xticklabels([f"{ZLEMA_SR_LADDER[k]}h" for k in ks], fontsize=6.5, rotation=30)
    axes3[1].set_ylabel("Normalized Travel Time (τ / S_k)")
    axes3[1].set_title("B. Z_k 失効→Z_{k+1} 到達時間のスケール共変性", fontweight="bold")
    axes3[1].legend(loc="upper right", fontsize=7.2); axes3[1].grid(alpha=0.22)

    # C. 2x2 Structural Determinants (parent_vel x gap_k_kp1) -> Clean Handoff B1+B2% vs Cascade C+D%
    det_rows = h3["determinants_2x2_b26"]
    mat_b = np.zeros((2, 2))
    txt_b = [["", ""], ["", ""]]
    for r in det_rows:
        ri = 0 if r["parent_vel"] == "vel_{k+1}>0" else 1
        ci = 0 if r["gap"] == "tight_gap" else 1
        mat_b[ri, ci] = r["b26"]["clean_handoff_kp1_pct"]
        txt_b[ri][ci] = (
            f"n={r['b26']['n_resolved']}\n"
            f"k+1保持 {r['b26']['clean_handoff_kp1_pct']:.1f}%\n"
            f"(Disc {r['disc']['clean_handoff_kp1_pct']:.0f}/Conf {r['conf']['clean_handoff_kp1_pct']:.0f})\n"
            f"崩壊 {r['b26']['cascade_fail_kp1_pct']:.1f}%"
        )
    im3 = axes3[2].imshow(mat_b, cmap="YlGn", vmin=10, vmax=65, aspect="auto")
    axes3[2].set_xticks([0, 1]); axes3[2].set_xticklabels(["狭ギャップ (近接支持)", "広ギャップ (真空あり)"], fontsize=7.6)
    axes3[2].set_yticks([0, 1]); axes3[2].set_yticklabels(["親 vel_{k+1}>0\n(順行支持)", "親 vel_{k+1}<=0\n(平坦/逆行)"], fontsize=7.6)
    for ri in range(2):
        for ci in range(2):
            nv = np.clip((mat_b[ri, ci] - 10.0) / 55.0, 0.0, 1.0)
            axes3[2].text(ci, ri, txt_b[ri][ci], ha="center", va="center", fontsize=7.2, fontweight="bold", color=("white" if nv > 0.62 else "#111111"))
    axes3[2].set_title("C. t_brk 時点の構造条件別 k+1 受け止め率 (%)", fontweight="bold")
    fig3.colorbar(im3, ax=axes3[2], fraction=0.046, pad=0.03)

    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs29_h3_k_to_kp1_handoff_matrix_and_determinants.png", bbox_inches="tight")
    plt.close(fig3)

    # --- Fig 4: H4 Real BTCUSD 1H 4-Archetype Chart Anatomy ---
    fig4, axes4 = plt.subplots(2, 2, figsize=(17.2, 10.4))
    ts_idx = pd.DatetimeIndex(df_1h.index)
    close_usd = df_1h["close"].to_numpy(dtype=float)
    line_styles = [
        (-1, "#f59e0b", ":", 1.0, "Z_{k-1}"),
        (0, "#dc2626", "-", 1.7, "Z_k (対象)"),
        (1, "#2563eb", "-", 1.8, "Z_{k+1} (親)"),
        (2, "#7c3aed", "--", 1.3, "Z_{k+2} (祖父)"),
    ]
    panels = [
        ("active_k_ride", "① 単一スケール Z_k の連続サポレジ機能 (Active Ride)"),
        ("b1_handoff_resume", "② B1: Z_k 失効 → Z_{k+1} 受け止め → Z_k 奪還再開"),
        ("b2_handoff_sandwich", "③ B2: Z_k 失効 → Z_{k+1} 受け止め → [Z_{k+1}, Z_k] 挟み込み"),
        ("cd_cascade_collapse", "④ C/D: Z_k 失効 → Z_{k+1} も貫通するカスケード崩壊"),
    ]
    for ax, (ck, pttl) in zip(axes4.flat, panels):
        info = h4_cases[ck]
        k = int(info["k"])
        S_k = int(ZLEMA_SR_LADDER[k])
        t_ev = int(info["t_event"])
        w0 = max(0, t_ev - int(round(1.6 * S_k)))
        w1 = min(len(df_1h), t_ev + int(round(2.4 * S_k)))
        dt_w = ts_idx[w0:w1]
        ax.plot(dt_w, close_usd[w0:w1], color="#111827", lw=1.25, label="BTCUSD 1H Close (USD)")
        for off, col, ls, lw, tag in line_styles:
            kk = k + off
            if 0 <= kk < len(ZLEMA_SR_LADDER):
                Skk = int(ZLEMA_SR_LADDER[kk])
                z_usd = np.exp(z_ladder["scales"][Skk]["z"][w0:w1])
                ax.plot(dt_w, z_usd, color=col, ls=ls, lw=lw, label=f"{tag} ({Skk}h)")
        ax.axvline(ts_idx[t_ev], color="#dc2626", lw=1.2, ls="-", alpha=0.8)
        ax.scatter([ts_idx[t_ev]], [close_usd[t_ev]], color="#dc2626", s=55, zorder=7, label="基準イベント t")
        if info.get("u_kp1") is not None and w0 <= int(info["u_kp1"]) < w1:
            u1 = int(info["u_kp1"])
            ax.axvline(ts_idx[u1], color="#2563eb", lw=1.1, ls=":", alpha=0.9)
            ax.scatter([ts_idx[u1]], [close_usd[u1]], color="#2563eb", marker="D", s=55, zorder=7, label="Z_{k+1} 接触")
        side_str = "SUPPORT" if info["side"] == 1 else "RESIST"
        ax.set_title(
            f"{pttl}\n"
            f"{info['block']} | k={k} ({S_k}h) → k+1 ({ZLEMA_SR_LADDER[k+1]}h) | {side_str} | "
            f"t={ts_idx[t_ev].strftime('%Y-%m-%d %H:%MZ')} ({close_usd[t_ev]:,.0f} USD) | {info['note']}",
            fontweight="bold", fontsize=8.1,
        )
        ax.set_ylabel("Price (USD)")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m-%d"))
        ax.legend(loc="best", fontsize=6.4, ncol=2, framealpha=0.88)
        ax.grid(alpha=0.22)

    fig4.tight_layout()
    fig4.savefig(PLOTS_DIR / "obs_cs29_h4_real_chart_zlema_sr_and_handoff_cases.png", bbox_inches="tight")
    plt.close(fig4)


def main() -> None:
    t0 = time.time()
    print("[CS-29] Loading strictly sealed BTCUSD 1H Dev Universe...")
    df_1h = load_ohlcv("BTCUSD", "1h", include_holdout=False)
    df_1h = (
        df_1h.loc[f"{WF_DEV_START} 00:00:00+00:00":f"{WF_DEV_END} 23:59:59+00:00", ["open", "high", "low", "close"]]
        .astype(float)
        .copy()
    )
    assert len(df_1h) == 54767, f"Unexpected 1h len: {len(df_1h)}"
    assert df_1h.index.max() < pd.Timestamp(HOLDOUT_START, tz=df_1h.index.tz)
    ts_idx = pd.DatetimeIndex(df_1h.index)
    blk_arr = _block_labels(ts_idx)
    print(f"        1H={len(df_1h)} ({ts_idx.min()} .. {ts_idx.max()})")

    print("[CS-29] Computing Pure-ZLEMA ladder, S/R touches, causal active k*, and k->k+1 handoffs...")
    z_ladder = compute_zlema_sr_ladder(df_1h, ladder=ZLEMA_SR_LADDER)
    touches = detect_zlema_sr_touches(df_1h, z_ladder, focal_ks=ZLEMA_FOCAL_KS)
    active = compute_causal_active_sr_scale(df_1h, z_ladder, touches, focal_ks=ZLEMA_FOCAL_KS)
    handoffs = analyze_zlema_handoffs(df_1h, z_ladder, focal_ks=ZLEMA_FOCAL_KS)

    print("[CS-29] Running mandatory real-data causality & log-dual symmetry invariants...")
    inv = run_real_data_invariants(df_1h, z_ladder, touches, active, handoffs)

    # Flatten & annotate touches with block & causal sr_health
    all_touches_b26: list[dict[str, Any]] = []
    per_k_h1 = []
    ov_by_k = []
    cush_by_k = []
    for ki, k in enumerate(ZLEMA_FOCAL_KS):
        S_k = int(ZLEMA_SR_LADDER[k])
        evs_k = []
        for e in touches[k]:
            t = int(e["t"])
            bn = str(blk_arr[t])
            e_aug = {
                **e,
                "blk": bn,
                "is_disc": bn in ("B2", "B3", "B4"),
                "is_conf": bn in ("B5", "B6"),
                "is_b26": bn != "B1",
                "sr_health": float(active["sr_health"][t, ki]),
                "respect_ema": float(active["respect_ema"][t, ki]),
                "is_active_k": bool(int(active["active_k_causal"][t]) == k),
            }
            evs_k.append(e_aug)
            if e_aug["is_b26"]:
                all_touches_b26.append(e_aug)

        e_b26 = [e for e in evs_k if e["is_b26"]]
        e_disc = [e for e in evs_k if e["is_disc"]]
        e_conf = [e for e in evs_k if e["is_conf"]]
        per_k_h1.append({"k": k, "scale_k": S_k, "b26": _agg_touches(e_b26), "disc": _agg_touches(e_disc), "conf": _agg_touches(e_conf)})

        ov_p = _agg_touches([e for e in e_b26 if np.isfinite(e["self_overshoot_aligned"]) and e["self_overshoot_aligned"] > 0.5])
        ov_0 = _agg_touches([e for e in e_b26 if np.isfinite(e["self_overshoot_aligned"]) and abs(e["self_overshoot_aligned"]) < 0.5])
        ov_by_k.append({"k": k, "scale_k": S_k, "ov_pos_n": ov_p["n_resolved"], "ov_pos_hold_pct": ov_p["hold_pct"], "ov_zero_n": ov_0["n_resolved"], "ov_zero_hold_pct": ov_0["hold_pct"]})

        cb = _agg_touches([e for e in e_b26 if np.isfinite(e["gap_next_aligned"]) and e["gap_next_aligned"] > 0.0])
        co = _agg_touches([e for e in e_b26 if np.isfinite(e["gap_next_aligned"]) and e["gap_next_aligned"] <= 0.0])
        cush_by_k.append({"k": k, "scale_k": S_k, "cushion_behind_n": cb["n_resolved"], "cushion_behind_hold": cb["hold_pct"], "parent_overhead_n": co["n_resolved"], "parent_overhead_hold": co["hold_pct"]})

    # H1 pooled breakdowns (Disc vs Conf vs B26)
    def _split_agg(pred_fn) -> dict[str, Any]:
        sub = [e for e in all_touches_b26 if pred_fn(e)]
        return {
            "b26": _agg_touches(sub),
            "disc": _agg_touches([e for e in sub if e["is_disc"]]),
            "conf": _agg_touches([e for e in sub if e["is_conf"]]),
        }

    by_subtype = {st: _split_agg(lambda e, s=st: e["subtype"] == s) for st in TOUCH_SUBTYPES}
    by_slope = {
        "vel_with": _split_agg(lambda e: np.isfinite(e["vel_aligned"]) and e["vel_aligned"] > 0.0),
        "vel_against": _split_agg(lambda e: np.isfinite(e["vel_aligned"]) and e["vel_aligned"] <= 0.0),
    }
    by_fatigue = {
        "touch_1": _split_agg(lambda e: e["touch_num"] == 1),
        "touch_2": _split_agg(lambda e: e["touch_num"] == 2),
        "touch_3p": _split_agg(lambda e: e["touch_num"] >= 3),
    }
    by_cushion = {
        "parent_behind": _split_agg(lambda e: np.isfinite(e["gap_next_aligned"]) and e["gap_next_aligned"] > 0.0),
        "parent_overhead": _split_agg(lambda e: np.isfinite(e["gap_next_aligned"]) and e["gap_next_aligned"] <= 0.0),
    }
    slope_beats_blocks = sum(
        1 for bn in ("B2", "B3", "B4", "B5", "B6")
        if (_agg_touches([e for e in all_touches_b26 if e["blk"] == bn and np.isfinite(e["vel_aligned"]) and e["vel_aligned"] > 0.0])["hold_pct"] or 0.0)
        > (_agg_touches([e for e in all_touches_b26 if e["blk"] == bn and np.isfinite(e["vel_aligned"]) and e["vel_aligned"] <= 0.0])["hold_pct"] or 0.0)
    )

    h1_out = {
        "pooled_b26": _agg_touches(all_touches_b26),
        "per_k_b26": per_k_h1,
        "by_subtype": by_subtype,
        "by_slope": by_slope,
        "slope_with_beats_against_blocks": slope_beats_blocks,
        "by_fatigue": by_fatigue,
        "by_cushion": by_cushion,
        "self_overshoot_by_k": ov_by_k,
        "parent_cushion_by_k": cush_by_k,
    }

    # --- H2: Active Scale k* Distribution & Causal Resonance ---
    active_share_by_blk: dict[str, dict[str, float]] = {}
    for bn in ("B1", "B2", "B3", "B4", "B5", "B6"):
        m_b = (blk_arr == bn) & (active["active_k_causal"] >= 0)
        tot_b = max(int(np.sum(m_b)), 1)
        active_share_by_blk[bn] = {
            str(k): round(100.0 * int(np.sum(m_b & (active["active_k_causal"] == k))) / tot_b, 2)
            for k in ZLEMA_FOCAL_KS
        }

    # Freeze quintile edges strictly on Discovery (B2..B4) touches!
    disc_sh = np.array([e["sr_health"] for e in all_touches_b26 if e["is_disc"] and np.isfinite(e["sr_health"])], dtype=float)
    q_edges = np.percentile(disc_sh, [20, 40, 60, 80])
    sh_quintiles = []
    for qi in range(5):
        lo = -np.inf if qi == 0 else float(q_edges[qi - 1])
        hi = np.inf if qi == 4 else float(q_edges[qi])
        sub_q = [e for e in all_touches_b26 if np.isfinite(e["sr_health"]) and (lo <= e["sr_health"] < hi if qi < 4 else lo <= e["sr_health"] <= hi)]
        sh_quintiles.append({
            "quintile": f"Q{qi + 1}",
            "b26": _agg_touches(sub_q),
            "disc": _agg_touches([e for e in sub_q if e["is_disc"]]),
            "conf": _agg_touches([e for e in sub_q if e["is_conf"]]),
        })

    q5_vs_q1_blk: dict[str, dict[str, Any]] = {}
    q5_wins = 0
    for bn in ("B2", "B3", "B4", "B5", "B6"):
        q1_b = _agg_touches([e for e in all_touches_b26 if e["blk"] == bn and np.isfinite(e["sr_health"]) and e["sr_health"] < float(q_edges[0])])
        q5_b = _agg_touches([e for e in all_touches_b26 if e["blk"] == bn and np.isfinite(e["sr_health"]) and e["sr_health"] >= float(q_edges[3])])
        if (q5_b["hold_pct"] or 0.0) > (q1_b["hold_pct"] or 0.0):
            q5_wins += 1
        q5_vs_q1_blk[bn] = {"q1_hold_pct": q1_b["hold_pct"], "q5_hold_pct": q5_b["hold_pct"], "q1_n": q1_b["n_resolved"], "q5_n": q5_b["n_resolved"]}

    active_vs_non = {
        "is_active_k": _split_agg(lambda e: e["is_active_k"]),
        "not_active_k": _split_agg(lambda e: not e["is_active_k"]),
    }

    h2_out = {
        "active_k_share_by_block": active_share_by_blk,
        "disc_sr_health_quintile_edges": [round(float(x), 4) for x in q_edges],
        "sr_health_quintiles": sh_quintiles,
        "sr_health_q5_vs_q1_by_block": q5_vs_q1_blk,
        "q5_beats_q1_blocks": q5_wins,
        "active_k_vs_non": active_vs_non,
    }

    # --- H3: k -> k+1 Handoff Mechanics ---
    all_hnd_b26: list[dict[str, Any]] = []
    per_k_h3 = []
    for ki, k in enumerate(ZLEMA_FOCAL_KS):
        S_k = int(ZLEMA_SR_LADDER[k])
        evs_h = []
        for e in handoffs[k]:
            t = int(e["t_brk"])
            bn = str(blk_arr[t])
            p_resp = float(active["respect_ema"][t, ki + 1]) if (ki + 1) < len(ZLEMA_FOCAL_KS) else float("nan")
            e_aug = {
                **e,
                "blk": bn,
                "is_disc": bn in ("B2", "B3", "B4"),
                "is_conf": bn in ("B5", "B6"),
                "is_b26": bn != "B1",
                "parent_respect_ema": p_resp,
            }
            evs_h.append(e_aug)
            if e_aug["is_b26"]:
                all_hnd_b26.append(e_aug)
        per_k_h3.append({
            "k": k, "scale_k": S_k, "scale_kp1": int(ZLEMA_SR_LADDER[k + 1]),
            "b26": _agg_handoffs([e for e in evs_h if e["is_b26"]]),
            "disc": _agg_handoffs([e for e in evs_h if e["is_disc"]]),
            "conf": _agg_handoffs([e for e in evs_h if e["is_conf"]]),
        })

    # Freeze Disc thresholds for structural determinants (zero leakage into Conf!)
    disc_h = [e for e in all_hnd_b26 if e["is_disc"] and e["archetype"] in HANDOFF_ARCHETYPES]
    gap_med_disc = float(np.median([e["gap_k_kp1"] for e in disc_h]))
    imp_med_disc = float(np.median([e["break_impulse"] for e in disc_h]))

    det_2x2 = []
    for pv_pos, pv_lbl in ((True, "vel_{k+1}>0"), (False, "vel_{k+1}<=0")):
        for tight, g_lbl in ((True, "tight_gap"), (False, "wide_gap")):
            sub = [
                e for e in all_hnd_b26
                if np.isfinite(e["parent_vel_aligned"])
                and ((e["parent_vel_aligned"] > 0.0) == pv_pos)
                and ((e["gap_k_kp1"] < gap_med_disc) == tight)
            ]
            det_2x2.append({
                "parent_vel": pv_lbl, "gap": g_lbl,
                "b26": _agg_handoffs(sub),
                "disc": _agg_handoffs([e for e in sub if e["is_disc"]]),
                "conf": _agg_handoffs([e for e in sub if e["is_conf"]]),
            })

    det_impulse = {
        "soft_break": {
            "b26": _agg_handoffs([e for e in all_hnd_b26 if e["break_impulse"] < imp_med_disc]),
            "disc": _agg_handoffs([e for e in all_hnd_b26 if e["is_disc"] and e["break_impulse"] < imp_med_disc]),
            "conf": _agg_handoffs([e for e in all_hnd_b26 if e["is_conf"] and e["break_impulse"] < imp_med_disc]),
        },
        "hard_break": {
            "b26": _agg_handoffs([e for e in all_hnd_b26 if e["break_impulse"] >= imp_med_disc]),
            "disc": _agg_handoffs([e for e in all_hnd_b26 if e["is_disc"] and e["break_impulse"] >= imp_med_disc]),
            "conf": _agg_handoffs([e for e in all_hnd_b26 if e["is_conf"] and e["break_impulse"] >= imp_med_disc]),
        },
    }

    # Check 5/5 block consistency of parent_vel > 0 boosting clean handoff B1+B2%
    pv_beats_blocks = 0
    pv_by_blk = {}
    for bn in ("B2", "B3", "B4", "B5", "B6"):
        a_pos = _agg_handoffs([e for e in all_hnd_b26 if e["blk"] == bn and np.isfinite(e["parent_vel_aligned"]) and e["parent_vel_aligned"] > 0.0])
        a_neg = _agg_handoffs([e for e in all_hnd_b26 if e["blk"] == bn and np.isfinite(e["parent_vel_aligned"]) and e["parent_vel_aligned"] <= 0.0])
        if a_pos["clean_handoff_kp1_pct"] > a_neg["clean_handoff_kp1_pct"]:
            pv_beats_blocks += 1
        pv_by_blk[bn] = {"vel_pos_kp1_hold_pct": a_pos["clean_handoff_kp1_pct"], "vel_neg_kp1_hold_pct": a_neg["clean_handoff_kp1_pct"], "vel_pos_collapse_pct": a_pos["cascade_fail_kp1_pct"], "vel_neg_collapse_pct": a_neg["cascade_fail_kp1_pct"]}

    h3_out = {
        "pooled_b26": _agg_handoffs(all_hnd_b26),
        "pooled_disc": _agg_handoffs([e for e in all_hnd_b26 if e["is_disc"]]),
        "pooled_conf": _agg_handoffs([e for e in all_hnd_b26 if e["is_conf"]]),
        "per_k_handoffs": per_k_h3,
        "disc_gap_median": round(gap_med_disc, 4),
        "disc_impulse_median": round(imp_med_disc, 4),
        "determinants_2x2_b26": det_2x2,
        "determinants_impulse": det_impulse,
        "parent_vel_by_block": pv_by_blk,
        "parent_vel_beats_blocks": pv_beats_blocks,
    }

    # --- H4: Auto-select 4 clean real-chart cases (prefer k in {5,6,7} in B2..B6) ---
    n_1h = len(df_1h)

    def _pick_ride() -> dict[str, Any]:
        cands = [
            e for e in all_touches_b26
            if e["k"] in (5, 6, 7) and e["outcome_hold"] == 1 and e["touch_num"] >= 2
            and np.isfinite(e["vel_aligned"]) and e["vel_aligned"] > 0.15
            and 400 <= e["t"] <= n_1h - 400
        ]
        cands.sort(key=lambda e: -(e["mfe_sr"] - 0.5 * e["mae_sr"] + 0.3 * e["touch_num"]))
        c = cands[0]
        return {"k": c["k"], "t_event": c["t"], "u_kp1": None, "side": c["side"], "block": c["blk"], "note": f"touch#{c['touch_num']} MFE={c['mfe_sr']:.2f}σ"}

    def _pick_handoff(arch_set: tuple[str, ...], want_vel_pos: bool | None = None) -> dict[str, Any]:
        cands = [
            e for e in all_hnd_b26
            if e["k"] in (5, 6, 7) and e["archetype"] in arch_set
            and e["u_kp1"] is not None and 400 <= e["t_brk"] <= n_1h - 500
            and (want_vel_pos is None or (np.isfinite(e["parent_vel_aligned"]) and ((e["parent_vel_aligned"] > 0.0) == want_vel_pos)))
        ]
        if not cands:
            cands = [e for e in all_hnd_b26 if e["archetype"] in arch_set and e["u_kp1"] is not None and 400 <= e["t_brk"] <= n_1h - 500]
        # Prefer moderate, clearly visible travel time tau_norm in [0.10, 0.80]
        cands.sort(key=lambda e: abs((e["tau_kp1_norm"] or 0.3) - 0.30) + 0.1 * abs(e["k"] - 6))
        c = cands[0]
        return {
            "k": c["k"], "t_event": c["t_brk"], "u_kp1": c["u_kp1"], "side": c["side"], "block": c["blk"],
            "note": f"τ={c['tau_kp1']}h ({c['tau_kp1_norm']:.2f}S_k), vel_p={c['parent_vel_aligned']:+.2f}",
        }

    h4_cases = {
        "active_k_ride": _pick_ride(),
        "b1_handoff_resume": _pick_handoff(("B1_HANDOFF_KP1_RESUME",), want_vel_pos=True),
        "b2_handoff_sandwich": _pick_handoff(("B2_HANDOFF_KP1_SANDWICH",)),
        "cd_cascade_collapse": _pick_handoff(("C_CASCADE_KP2_HOLD", "D_DEEP_BREAKDOWN"), want_vel_pos=False),
    }

    print("[CS-29] Generating 4 plots...")
    _plot_cs29_figures(df_1h, z_ladder, h1_out, h2_out, h3_out, h4_cases)

    # Print crisp console summary
    print("\n=== CS-29 SUMMARY (OOS B2..B6) ===")
    print(f"H1 Pooled Touches B26: n={h1_out['pooled_b26']['n_resolved']} Hold={h1_out['pooled_b26']['hold_pct']}% MFE/MAE={h1_out['pooled_b26']['mfe_mae']} PFlip={h1_out['pooled_b26']['pflip_hold_pct']}%")
    for st in TOUCH_SUBTYPES:
        r = h1_out["by_subtype"][st]
        print(f"   Subtype {st:13s}: B26 {r['b26']['hold_pct']}% (n={r['b26']['n_resolved']}) | Disc {r['disc']['hold_pct']}% -> Conf {r['conf']['hold_pct']}%")
    print(f"   Slope WITH vs AGAINST: Disc {h1_out['by_slope']['vel_with']['disc']['hold_pct']}% vs {h1_out['by_slope']['vel_against']['disc']['hold_pct']}% | Conf {h1_out['by_slope']['vel_with']['conf']['hold_pct']}% vs {h1_out['by_slope']['vel_against']['conf']['hold_pct']}% ({slope_beats_blocks}/5 blks)")
    print(f"H2 sr_health Q5 vs Q1: Disc {sh_quintiles[4]['disc']['hold_pct']}% vs {sh_quintiles[0]['disc']['hold_pct']}% | Conf {sh_quintiles[4]['conf']['hold_pct']}% vs {sh_quintiles[0]['conf']['hold_pct']}% ({q5_wins}/5 blks)")
    print(f"H3 Pooled Handoffs B26 (n={h3_out['pooled_b26']['n_resolved']}): {h3_out['pooled_b26']['pcts']} | Clean k+1={h3_out['pooled_b26']['clean_handoff_kp1_pct']}% | Collapse={h3_out['pooled_b26']['cascade_fail_kp1_pct']}% | med tau/S_k={h3_out['pooled_b26']['tau_norm_med']}")
    print(f"   parent_vel>0 boosts k+1 hold in {pv_beats_blocks}/5 blocks")

    payload = _clean_json({
        "issue": 238,
        "experiment_id": "CS-29",
        "holdout_sealed_after": str(HOLDOUT_START),
        "dataset": {"n_1h": n_1h, "start_1h": str(ts_idx.min()), "end_1h": str(ts_idx.max())},
        "invariants": inv,
        "h1_sr_anatomy": h1_out,
        "h2_active_scale": h2_out,
        "h3_handoff_mechanics": h3_out,
        "h4_real_chart_cases": h4_cases,
        "elapsed_sec": round(time.time() - t0, 1),
    })
    out_json = EXP_DIR / "metrics.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[CS-29] DONE in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
