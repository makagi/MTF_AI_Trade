#!/usr/bin/env python3
"""CS-10 (#192): End-to-End Portfolio Integration of Causal OOS Ideal-Information Proxies.

Integrates strictly causal quarterly-refit `CONC-INF-001` / `CS-09` proxies:
  - `z_i4_rev` & `z_i4_exhaust` (`I4` reversal hazard) -> soft sizing, brake, dynamic trail tighten
  - `z_i3_hold` (`I3` multi-scale boundary hold probability) -> 4H swing quality weighting
  - `z_i5_eff` (`I5` path efficiency ratio) -> 1D trend core efficiency modulation
  - `sf_cliff_density <= 0.50` plateau test from `CS-08`

Reports BOTH Full 75M (`B1..B6`, 2020-01..2026-03) and Post-Bubble OOS (`B2..B6`, 2022-01..2026-03)
under `SPEC-EVAL-001 v1.0.0`, with `Final Holdout (>= 2026-04-01 00:00Z)` 100% SEALED.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
PLOTS_DIR = EXP_DIR / "plots"
REVIEW_DIR = EXP_DIR / "review"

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


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_mod", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp173 = _load_mod("exp173_mod", "03_KNOWLEDGE/experiments/173-cs03-pyramid-convolution-and-core-evolution/run.py")
exp175 = _load_mod("exp175_mod", "03_KNOWLEDGE/experiments/175-cs05-4layer-situational-awareness-program/run.py")
exp177 = _load_mod("exp177_mod", "03_KNOWLEDGE/experiments/177-cs05d-dynamic-trail-retrace-and-compact-4layer/run.py")
exp181 = _load_mod("exp181_mod", "03_KNOWLEDGE/experiments/181-cs06-4layer-sa-portfolio-integration/run.py")
exp186 = _load_mod("exp186_mod", "03_KNOWLEDGE/experiments/186-cs08-scalefree-mor181-and-shallow-wave2/run.py")
exp190 = _load_mod("exp190_mod", "03_KNOWLEDGE/experiments/190-cs09-ideal-information-predictability-map/run.py")
mor_tool = _load_mod("mor_tool", "tools/missed_opportunity_review.py")

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)
assert_holdout_sealed = exp171.assert_holdout_sealed
load_sealed_wf_universe = exp171.load_sealed_wf_universe
resample_1d = exp171.resample_1d
to_unix_sec = exp171.to_unix_sec
_make_trade = exp171._make_trade
_scan_1m_chandelier_bar = exp171._scan_1m_chandelier_bar
_build_1m_mtm_and_daily = exp171._build_1m_mtm_and_daily
_summarize_subset = exp171._summarize_subset
_stationary_bootstrap_pvalue = exp171._stationary_bootstrap_pvalue
sim_bm1_donchian = exp171.sim_bm1_donchian
sim_cs2_donch_log = exp171.sim_cs2_donch_log
sim_cs2_consensus_hysteresis = exp171.sim_cs2_consensus_hysteresis

_sim_tsmom_with_overlay = exp173._sim_tsmom_with_overlay
_build_blend_trades = exp173._build_blend_trades
fit_predict_even_ridge = exp175.fit_predict_even_ridge
simulate_trail_retrace_1m = exp177.simulate_trail_retrace_1m
fit_predict_even_logreg = exp190.fit_predict_even_logreg


# ==============================================================================
# SECTION 1: STRICTLY CAUSAL QUARTERLY OOS IDEAL-INFO SIGNALS (CONC-INF-001)
# ==============================================================================

def _expanding_causal_z(arr: np.ndarray, min_samples: int = 180, clip_abs: float = 3.0) -> np.ndarray:
    """Online Welford z-score over finite causal observations (returns 0.0 during warmup)."""
    n = len(arr)
    out = np.zeros(n, dtype=float)
    cnt = 0
    mean = 0.0
    m2 = 0.0
    for i in range(n):
        v = arr[i]
        if not np.isfinite(v):
            continue
        cnt += 1
        d1 = v - mean
        mean += d1 / float(cnt)
        d2 = v - mean
        m2 += d1 * d2
        if cnt >= min_samples:
            sd = float(np.sqrt(m2 / float(cnt))) if m2 > 1e-24 else 1.0
            out[i] = float(np.clip((v - mean) / max(sd, 1e-12), -clip_abs, clip_abs))
    return out


def _causal_quarterly_even_scores(
    x_even: np.ndarray,
    y_arr: np.ndarray,
    kind: str,
    hor: int,
    conf_arr: np.ndarray | None = None,
    min_bar: int = 720,
    refit_step: int = 540,
    purge: int = 42,
    min_train_n: int = 120,
    l2: float = 25.0,
) -> np.ndarray:
    """Strictly causal quarterly-expanding OOS predictor on EVEN scale-free features."""
    n = len(y_arr)
    preds = np.full(n, np.nan, dtype=float)
    x_ok = np.all(np.isfinite(x_even), axis=1)
    y_ok = np.isfinite(y_arr)
    row_ok = x_ok & y_ok
    idx_all = np.arange(n)

    for b0 in range(min_bar, n, refit_step):
        b1 = min(n, b0 + refit_step)
        cut_tr = b0 - purge
        if cut_tr < min_train_n:
            continue
        if conf_arr is not None:
            tr_mask = (idx_all < b0) & row_ok & (conf_arr >= 0) & (conf_arr <= cut_tr)
        else:
            tr_mask = (idx_all + hor <= cut_tr) & row_ok
        if int(np.sum(tr_mask)) < min_train_n:
            continue
        te_mask = (idx_all >= b0) & (idx_all < b1) & x_ok
        if not np.any(te_mask):
            continue

        x_tr = x_even[tr_mask]
        y_tr = y_arr[tr_mask]
        x_te = x_even[te_mask]

        if kind == "clf_even":
            if len(np.unique(y_tr)) < 2:
                continue
            probs, _ = fit_predict_even_logreg(x_tr, y_tr, x_te, l2=l2)
            preds[te_mask] = probs
        else:
            preds[te_mask] = fit_predict_even_ridge(x_tr, y_tr, x_te, lam=l2)

    return preds


def build_causal_ideal_info_signals(
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
    base_ctx: dict[str, Any],
    sf_ctx: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Compute strictly causal, exact EVEN dual-symmetric OOS proxies on 4H timeline."""
    targets = exp190.build_oracle_targets_4h(df_4h, base_ctx["pyr_4h"], sf_ctx)
    feat_mats = exp190.build_scalefree_feature_families_4h(df_1h, df_4h, df_1d, base_ctx, sf_ctx)
    x_even = feat_mats["F_All_ScaleFree"]["even_mat"]

    p_i3 = _causal_quarterly_even_scores(
        x_even, targets["Y_I3_lvl_hold"], kind="clf_even", hor=24, conf_arr=None,
        min_bar=720, refit_step=540, purge=42, min_train_n=120, l2=25.0,
    )
    p_i4_rev = _causal_quarterly_even_scores(
        x_even, targets["Y_I4_rev_near"], kind="clf_even", hor=42, conf_arr=targets["Y_I4_confirm_idx"],
        min_bar=720, refit_step=540, purge=42, min_train_n=120, l2=25.0,
    )
    p_i4_exh = _causal_quarterly_even_scores(
        x_even, targets["Y_I4_exhaust"], kind="clf_even", hor=42, conf_arr=targets["Y_I4_confirm_idx"],
        min_bar=720, refit_step=540, purge=42, min_train_n=120, l2=25.0,
    )
    p_i5_eff = _causal_quarterly_even_scores(
        x_even, targets["Y_I5_eff_ratio"], kind="reg", hor=42, conf_arr=None,
        min_bar=720, refit_step=540, purge=42, min_train_n=120, l2=25.0,
    )

    z_i3 = _expanding_causal_z(p_i3, min_samples=180, clip_abs=3.0)
    z_i4_rev = _expanding_causal_z(p_i4_rev, min_samples=180, clip_abs=3.0)
    z_i4_exh = _expanding_causal_z(p_i4_exh, min_samples=180, clip_abs=3.0)
    z_i5_eff = _expanding_causal_z(p_i5_eff, min_samples=180, clip_abs=3.0)
    z_i4_haz = 0.5 * z_i4_rev + 0.5 * z_i4_exh

    return {
        "raw_p_i3_hold": p_i3,
        "raw_p_i4_rev": p_i4_rev,
        "raw_p_i4_exhaust": p_i4_exh,
        "raw_p_i5_eff": p_i5_eff,
        "z_i3_hold": z_i3,
        "z_i4_rev": z_i4_rev,
        "z_i4_exhaust": z_i4_exh,
        "z_i4_haz": z_i4_haz,
        "z_i5_eff": z_i5_eff,
    }


# ==============================================================================
# SECTION 2: STATEFUL SIMULATORS WITH IDEAL-INFO MODULATION (EXACT PARITY BASE)
# ==============================================================================

def sim_4h_sleeve_cs10(
    base_ctx: dict[str, Any],
    entry_veto_fn: Callable[[int, int, int], bool] | None = None,
    weight_fn: Callable[[int], float] | None = None,
    k_chand_fn: Callable[[int], float] | None = None,
    delta_conf: float = 0.75,
    d_trail: float = 0.50,
    k_chand_base: float = 6.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """4H N55 L_swing + 1M dynamic trail-retrace + h1_vol_z brake with causal I3/I4 controls."""
    ts_4h_close = base_ctx["ts_4h_close"]
    cand_dir_4h = base_ctx["cand_dir_4h"]
    l_rev_4h = base_ctx["l_rev_4h"]
    atr_4h = base_ctx["atr_4h"]
    h4_sa = base_ctx["h4_sa_score"]
    ts_1h_close = base_ctx["ts_1h_close"]
    h1_vol_z = base_ctx["h1_vol_z"]

    ts_1m_sec = base_ctx["ts_1m_sec"]
    o_1m = base_ctx["o_1m"]
    lo_1m = base_ctx["lo_1m"]
    lh_1m = base_ctx["lh_1m"]
    ll_1m = base_ctx["ll_1m"]
    n4 = len(ts_4h_close)
    n1 = len(ts_1m_sec)

    trades: list[dict[str, Any]] = []
    stats = {"candidates": 0, "filled": 0, "volz_braked": 0, "custom_vetoed": 0}
    next_free_sec = 0

    for t in range(70, n4 - 2):
        t_close_sec = int(ts_4h_close[t])
        if t_close_sec < next_free_sec:
            continue
        d_val = int(cand_dir_4h[t])
        if d_val == 0:
            continue
        sa_v = float(h4_sa[t])
        if not np.isfinite(sa_v) or (float(d_val) * sa_v <= 0.0):
            continue

        stats["candidates"] += 1
        i0 = int(np.searchsorted(ts_1m_sec, t_close_sec, side="left"))
        i_brk_lim = int(np.searchsorted(ts_1m_sec, t_close_sec + 86400, side="left"))
        if i0 >= n1 or i_brk_lim <= i0:
            continue

        res_tr = simulate_trail_retrace_1m(
            lh_1m, ll_1m, lo_1m,
            float(l_rev_4h[t]), float(atr_4h[t]), d_val,
            delta_conf, d_trail, i0, i_brk_lim, max_ret_bars=1440,
        )
        if not res_tr["broken"] or not res_tr["filled"]:
            continue
        stats["filled"] += 1

        u_fill = int(res_tr["u_fill"])
        ent_sec = int(ts_1m_sec[u_fill]) + 60
        h1_fill = int(np.searchsorted(ts_1h_close, ent_sec, side="right")) - 1
        h4_ent = int(np.searchsorted(ts_4h_close, ent_sec, side="right")) - 1
        if h1_fill < 0 or h4_ent < 0:
            continue

        vz_fill = float(h1_vol_z[h1_fill])
        if np.isfinite(vz_fill) and vz_fill > 0.50:
            stats["volz_braked"] += 1
            next_free_sec = ent_sec + 14400
            continue

        if entry_veto_fn is not None and entry_veto_fn(h1_fill, h4_ent, d_val):
            stats["custom_vetoed"] += 1
            next_free_sec = ent_sec + 14400
            continue

        w_trade = float(weight_fn(h4_ent)) if weight_fn is not None else 1.0
        p_ent = float(np.exp(res_tr["px_fill"]))
        ext_log = float(res_tr["px_fill"])
        entry_atr = float(atr_4h[t])
        t0_sec = int(base_ctx["ts_4h_open"][t])

        ex_sec = 0
        p_ex = 0.0
        reason = "eod_flat"
        t_start_4h = max(t + 1, int(np.searchsorted(ts_4h_close, ent_sec, side="right")) - 1)
        for k4 in range(t_start_4h, n4 - 1):
            b_start = max(ent_sec, int(base_ctx["ts_4h_open"][k4]))
            b_end = int(ts_4h_close[k4])
            # Strictly prior closed 4H bar k4-1 before [b_start, b_end) begins
            k_cur = float(k_chand_fn(k4 - 1)) if k_chand_fn is not None else k_chand_base
            if b_end > b_start:
                stopped, s_sec, fill_px, ext_log = _scan_1m_chandelier_bar(
                    ts_1m_sec, o_1m, lh_1m, ll_1m, b_start, b_end, d_val, ext_log, k_cur, entry_atr
                )
                if stopped:
                    ex_sec = s_sec
                    p_ex = fill_px
                    reason = "1m_chand"
                    break
            if b_end >= ent_sec:
                sa_cur = float(h4_sa[k4])
                if np.isfinite(sa_cur) and (float(d_val) * sa_cur < 0.0):
                    i_ex = int(np.searchsorted(ts_1m_sec, b_end, side="left"))
                    if i_ex < n1:
                        ex_sec = b_end
                        p_ex = float(o_1m[i_ex])
                        reason = "4h_sa_flip"
                        break

        if ex_sec == 0:
            ex_sec = int(ts_1m_sec[-1]) + 60
            p_ex = float(np.exp(base_ctx["lc_1m"][-1]))
            reason = "eod_flat"

        trades.append(_make_trade(t0_sec, ent_sec, ex_sec, d_val, p_ent, p_ex, weight=w_trade, reason=reason))
        next_free_sec = ex_sec

    return trades, stats


def sim_c1_with_sizing(
    tr_c1: list[dict[str, Any]],
    ts_4h_close: np.ndarray,
    weight_fn: Callable[[int], float],
) -> list[dict[str, Any]]:
    """Scale CS6_C1 entry weights strictly causally at latest closed 4H bar <= entry_sec."""
    out: list[dict[str, Any]] = []
    for tr in tr_c1:
        es = int(tr["entry_sec"])
        h4_ent = int(np.searchsorted(ts_4h_close, es, side="right")) - 1
        mult = float(weight_fn(h4_ent)) if h4_ent >= 0 else 1.0
        w_new = float(tr["weight"]) * mult
        raw_r = float(tr["gross_ret"])
        out.append({
            **tr,
            "weight": w_new,
            "net_ret_40": float(raw_r - FEE_40) * w_new,
            "net_ret_60": float(raw_r - FEE_60) * w_new,
        })
    return out


def sim_s1_with_i4_trail(
    df_1d: pd.DataFrame,
    base_ctx: dict[str, Any],
    z_i4_exhaust: np.ndarray,
    k_base: float = 4.5,
    k_tight: float = 3.0,
) -> list[dict[str, Any]]:
    """Reproduce CS3_S1_E3_PyrShield_Ch45 with strictly causal I4 unshielded trail tighten."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    pyr = base_ctx["pyr_1d"]
    lc = pyr["lc"]
    s_lc = pd.Series(lc)
    atr20 = pyr["atr20"]
    c_crv = pyr["channels"]["curv_mid"]["continuum"]
    mat = np.column_stack([np.sign(lc - s_lc.shift(h).to_numpy(dtype=float)) for h in (21, 55, 89)])
    score = np.where(np.all(np.isfinite(mat), axis=1), np.mean(mat, axis=1), np.nan)
    w_vol = exp171.compute_entry_vol_weight(lc, target_ann_vol=0.45, lookback=20, min_w=0.35, max_w=1.50)

    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))
    ts_4h_close = base_ctx["ts_4h_close"]
    ts_1m_sec = base_ctx["ts_1m_sec"]
    o_1m = base_ctx["o_1m"]
    lh_1m = base_ctx["lh_1m"]
    ll_1m = base_ctx["ll_1m"]

    trades: list[dict[str, Any]] = []
    pos = 0
    p_ent = 0.0
    ent_sec = 0
    t0_sec = 0
    ent_w = 1.0
    entry_atr = 0.0
    ext_log = 0.0

    def _update_extreme_only(start_s: int, end_s: int, side: int, cur_ext: float) -> float:
        i0 = int(np.searchsorted(ts_1m_sec, start_s, side="left"))
        i1 = int(np.searchsorted(ts_1m_sec, end_s, side="left"))
        if i0 >= i1:
            return cur_ext
        return max(cur_ext, float(np.max(lh_1m[i0:i1]))) if side == 1 else min(cur_ext, float(np.min(ll_1m[i0:i1])))

    def _k_for_day(day_start_sec: int) -> float:
        h4_prev = int(np.searchsorted(ts_4h_close, day_start_sec, side="right")) - 1
        if h4_prev >= 0 and float(z_i4_exhaust[h4_prev]) > 1.0:
            return k_tight
        return k_base

    for t in range(90, len(df_1d) - 1):
        cur_day_start = int(ts_sec[t])
        cur_day_end = cur_day_start + 86400

        if pos != 0:
            prev_crv = c_crv[t - 1]
            shield_active = np.isfinite(prev_crv) and (float(pos) * float(prev_crv) > 0.0)
            if shield_active:
                ext_log = _update_extreme_only(max(ent_sec, cur_day_start), cur_day_end, pos, ext_log)
            else:
                k_now = _k_for_day(cur_day_start)
                stopped, ex_s, fill_px, ext_log = _scan_1m_chandelier_bar(
                    ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, cur_day_start), cur_day_end, pos, ext_log, k_now, entry_atr
                )
                if stopped:
                    trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_unshielded_chand"))
                    pos = 0

        sc_t = score[t]
        if not np.isfinite(sc_t) or not np.isfinite(w_vol[t]):
            continue

        px = float(o[t + 1])
        next_open = int(ts_sec[t + 1])
        if pos == 1 and sc_t <= 0.0:
            trades.append(_make_trade(t0_sec, ent_sec, next_open, 1, p_ent, px, weight=ent_w, reason="cons_lost"))
            pos = 0
        elif pos == -1 and sc_t >= 0.0:
            trades.append(_make_trade(t0_sec, ent_sec, next_open, -1, p_ent, px, weight=ent_w, reason="cons_lost"))
            pos = 0

        if pos == 0 and np.isfinite(atr20[t]):
            if sc_t >= 0.999:
                pos = 1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                ent_w = float(w_vol[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))
            elif sc_t <= -0.999:
                pos = -1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                ent_w = float(w_vol[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))

    if pos != 0:
        last_start = int(ts_sec[-1])
        last_end = last_start + 86400
        stopped = False
        prev_crv = c_crv[-2]
        if not (np.isfinite(prev_crv) and (float(pos) * float(prev_crv) > 0.0)):
            k_now = _k_for_day(last_start)
            stopped, ex_s, fill_px, _ = _scan_1m_chandelier_bar(
                ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, last_start), last_end, pos, ext_log, k_now, entry_atr
            )
            if stopped:
                trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_unshielded_chand"))
        if not stopped:
            trades.append(_make_trade(t0_sec, ent_sec, last_end, pos, p_ent, float(c[-1]), weight=ent_w, reason="eod_flat"))
    return trades


# ==============================================================================
# SECTION 3: FULL CS-10 SUITE + 4x4 SENSITIVITY PLATEAU
# ==============================================================================

def run_cs10_suite(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    include_plateau: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    df_1d = resample_1d(df_1h)
    df_4h = exp181.resample_4h(df_1h)
    base_ctx = exp181.build_4layer_context(df_1d, df_4h, df_1h, df_1m)
    sf_ctx = exp186.compute_scalefree_extended_context(df_1h, df_1d, base_ctx)
    ideal_sig = build_causal_ideal_info_signals(df_1h, df_4h, df_1d, base_ctx, sf_ctx)

    ts_1m_sec = base_ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    o_1m = base_ctx["o_1m"]
    lh_1m = base_ctx["lh_1m"]
    ll_1m = base_ctx["ll_1m"]
    ts_4h_close = base_ctx["ts_4h_close"]

    # Baselines (identical to exp181 / exp186)
    tr_bm1 = sim_bm1_donchian(df_1d, 55, 20)
    tr_e3 = sim_cs2_consensus_hysteresis(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, "tsmom", vol_norm=False, k_trail=None)
    tr_a3 = sim_cs2_donch_log(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, n_in=55, n_out=20, k_trail=4.5, vol_norm=False)
    tr_s1 = _sim_tsmom_with_overlay(df_1d, base_ctx["pyr_1d"], ts_1m_sec, o_1m, lh_1m, ll_1m, overlay="shield_ch45", vol_cap125=False)
    tr_m2 = _build_blend_trades(tr_e3, tr_a3)

    tr_r3, _ = sim_4h_sleeve_cs10(base_ctx)
    tr_e3_har = exp181._sim_tsmom_har_rv(df_1d, base_ctx, base_ctx["w_har_1d"], use_shield=False)
    tr_a3_har = exp181._sim_donch_har_rv(df_1d, base_ctx, base_ctx["w_har_1d"])
    tr_c1 = _build_blend_trades(tr_e3_har, tr_a3_har)
    tr_p2 = exp181._combine_weighted_sleeves([("M2", tr_m2, 0.75), ("R3", tr_r3, 0.25)])
    tr_p3 = exp181._combine_weighted_sleeves([("C1", tr_c1, 0.40), ("S1", tr_s1, 0.35), ("R3", tr_r3, 0.25)])

    # Scale-free 13-scale continuum veto from CS-08
    pos_c1h = sf_ctx["pos_cont_1h"]
    slp_c1h = sf_ctx["slp_cont_1h"]
    cliff_d = sf_ctx["sf_cliff_density"]
    z_i3 = ideal_sig["z_i3_hold"]
    z_i4_rev = ideal_sig["z_i4_rev"]
    z_i4_exh = ideal_sig["z_i4_exhaust"]
    z_i4_haz = ideal_sig["z_i4_haz"]
    z_i5_eff = ideal_sig["z_i5_eff"]

    def veto_sf_cont(h1_idx: int, h4_ent: int, d_val: int) -> bool:
        pc = pos_c1h[h1_idx]
        sc = slp_c1h[h1_idx]
        return bool(np.isfinite(pc) and np.isfinite(sc) and (float(d_val) * pc < -0.25) and (float(d_val) * sc < 0.0))

    def veto_sf_cont_and_i4brake(h1_idx: int, h4_ent: int, d_val: int) -> bool:
        if veto_sf_cont(h1_idx, h4_ent, d_val):
            return True
        return bool(float(z_i4_rev[h4_ent]) > 0.75)

    def veto_sf_cont_and_cliff50(h1_idx: int, h4_ent: int, d_val: int) -> bool:
        if veto_sf_cont(h1_idx, h4_ent, d_val):
            return True
        cd = cliff_d[h1_idx]
        return bool(np.isfinite(cd) and cd > 0.50)

    tr_r3_sfcont, _ = sim_4h_sleeve_cs10(base_ctx, entry_veto_fn=veto_sf_cont)
    tr_cs8_p1 = exp181._combine_weighted_sleeves([("C1", tr_c1, 0.40), ("S1", tr_s1, 0.35), ("R3_SFCont", tr_r3_sfcont, 0.25)])

    # Group A: I4 Reversal Hazard Controls
    tr_r3_i4_soft, _ = sim_4h_sleeve_cs10(
        base_ctx, entry_veto_fn=veto_sf_cont,
        weight_fn=lambda h4i: float(np.clip(1.0 - 0.35 * float(z_i4_rev[h4i]), 0.40, 1.35)),
    )
    tr_r3_i4_brake, _ = sim_4h_sleeve_cs10(base_ctx, entry_veto_fn=veto_sf_cont_and_i4brake)
    tr_r3_i4_trail, _ = sim_4h_sleeve_cs10(
        base_ctx, entry_veto_fn=veto_sf_cont,
        k_chand_fn=lambda h4p: 3.5 if (h4p >= 0 and (float(z_i4_rev[h4p]) > 0.75 or float(z_i4_exh[h4p]) > 1.0)) else 6.0,
    )
    tr_c1_i4_delev = sim_c1_with_sizing(
        tr_c1, ts_4h_close, lambda h4i: float(np.clip(1.0 - 0.25 * max(0.0, float(z_i4_haz[h4i])), 0.50, 1.00))
    )
    tr_s1_i4_trail = sim_s1_with_i4_trail(df_1d, base_ctx, z_i4_exh, k_base=4.5, k_tight=3.0)

    # Group B: I3 Boundary Hold + I5 Efficiency + Cliff<=0.50 Plateau
    tr_r3_i3_hold, _ = sim_4h_sleeve_cs10(
        base_ctx, entry_veto_fn=veto_sf_cont,
        weight_fn=lambda h4i: float(np.clip(1.0 + 0.35 * float(z_i3[h4i]), 0.50, 1.40)),
    )
    tr_r3_i3i4, _ = sim_4h_sleeve_cs10(
        base_ctx, entry_veto_fn=veto_sf_cont,
        weight_fn=lambda h4i: float(np.clip(1.0 + 0.25 * float(z_i3[h4i]) - 0.30 * float(z_i4_rev[h4i]), 0.40, 1.40)),
    )
    tr_r3_i3i4_cl50, _ = sim_4h_sleeve_cs10(
        base_ctx, entry_veto_fn=veto_sf_cont_and_cliff50,
        weight_fn=lambda h4i: float(np.clip(1.0 + 0.25 * float(z_i3[h4i]) - 0.30 * float(z_i4_rev[h4i]), 0.40, 1.40)),
    )
    tr_c1_i5_eff = sim_c1_with_sizing(
        tr_c1, ts_4h_close, lambda h4i: float(np.clip(1.0 + 0.20 * float(z_i5_eff[h4i]), 0.65, 1.25))
    )

    # Group C: Unified Portfolios
    tr_cs10_p1 = exp181._combine_weighted_sleeves([("C1", tr_c1, 0.40), ("S1", tr_s1, 0.35), ("R3_I3I4", tr_r3_i3i4, 0.25)])
    tr_cs10_p2 = exp181._combine_weighted_sleeves([("C1_I4", tr_c1_i4_delev, 0.40), ("S1", tr_s1, 0.35), ("R3_I3I4", tr_r3_i3i4, 0.25)])
    tr_cs10_p3 = exp181._combine_weighted_sleeves([("C1_I4", tr_c1_i4_delev, 0.40), ("S1", tr_s1, 0.35), ("R3_Cl50", tr_r3_i3i4_cl50, 0.25)])
    tr_cs10_p4 = exp181._combine_weighted_sleeves([("C1_I4", tr_c1_i4_delev, 0.40), ("S1", tr_s1, 0.35), ("R3_Brk", tr_r3_i4_brake, 0.25)])
    tr_cs10_p5 = exp181._combine_weighted_sleeves([("M2", tr_m2, 0.75), ("R3_I3I4", tr_r3_i3i4, 0.25)])

    res: dict[str, list[dict[str, Any]]] = {
        "BM1_1d_Donch_55_20": tr_bm1,
        "CS3_M2_Blend_50E3_50A3": tr_m2,
        "CS3_S1_E3_PyrShield_Ch45": tr_s1,
        "CS6_R3_4HSwing_dc75_dt50_VolZBrake": tr_r3,
        "CS6_C1_M2_HarRv_VolSize": tr_c1,
        "CS6_P2_Blend_M2_75_R3_25": tr_p2,
        "CS6_P3_4Layer_Unified_C1_S1_R3": tr_p3,
        "CS8_R3_SF_ContVeto": tr_r3_sfcont,
        "CS8_P1_Unified_C1_S1_SFR3Cont": tr_cs8_p1,
        # CS-10 Group A
        "CS10_R3_I4_SoftSize": tr_r3_i4_soft,
        "CS10_R3_I4_Brake": tr_r3_i4_brake,
        "CS10_R3_I4_TrailTight": tr_r3_i4_trail,
        "CS10_C1_I4_SoftDelev": tr_c1_i4_delev,
        "CS10_S1_I4_TrailTight": tr_s1_i4_trail,
        # CS-10 Group B
        "CS10_R3_I3_HoldWeight": tr_r3_i3_hold,
        "CS10_R3_I3I4_JointSize": tr_r3_i3i4,
        "CS10_R3_I3I4_Cliff50": tr_r3_i3i4_cl50,
        "CS10_C1_I5_EffSize": tr_c1_i5_eff,
        # CS-10 Group C Portfolios
        "CS10_P1_Unified_C1_S1_R3I3I4": tr_cs10_p1,
        "CS10_P2_Unified_C1I4_S1_R3I3I4": tr_cs10_p2,
        "CS10_P3_Unified_C1I4_S1_R3Cliff50": tr_cs10_p3,
        "CS10_P4_Unified_C1I4_S1_R3Brake": tr_cs10_p4,
        "CS10_P5_Blend_M2_75_R3I3I4_25": tr_cs10_p5,
    }

    plateau_rows: list[dict[str, Any]] = []
    if include_plateau:
        epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
        b2_sec = int((pd.Timestamp("2022-01-01 00:00:00+00:00") - epoch).total_seconds())
        i_b2 = int(np.searchsorted(ts_1m_sec, b2_sec, side="left"))

        def _b26_stats(tr_l: list[dict[str, Any]]) -> dict[str, Any]:
            eq_g, mdd_full, _, _, _ = _build_1m_mtm_and_daily(tr_l, ts_1m_sec, c_1m, df_1d.index)
            s40_g = _summarize_subset(tr_l, use_60bps=False)
            cal_full = round(s40_g["tot"] / abs(mdd_full), 2) if mdd_full < 0.0 else 0.0
            sub = eq_g[i_b2:] - (eq_g[i_b2 - 1] if i_b2 > 0 else 0.0)
            tot_b26 = round(float(sub[-1]), 2) if len(sub) else 0.0
            pk = np.maximum.accumulate(np.concatenate([[0.0], sub]))[1:]
            mdd_b26 = round(float(np.min(np.concatenate([[0.0], sub - pk]))), 2) if len(sub) else 0.0
            cal_b26 = round(tot_b26 / abs(mdd_b26), 2) if mdd_b26 < 0.0 else 0.0
            return {
                "n": s40_g["n"], "pf": s40_g["pf"], "tot40": s40_g["tot"],
                "mdd": round(mdd_full, 2), "calmar": cal_full,
                "tot40_b26": tot_b26, "mdd_b26": mdd_b26, "calmar_b26": cal_b26,
            }

        for a4 in (0.0, 0.20, 0.35, 0.50):
            for a3 in (0.0, 0.15, 0.25, 0.40):
                tr_r_g, _ = sim_4h_sleeve_cs10(
                    base_ctx, entry_veto_fn=veto_sf_cont,
                    weight_fn=lambda h4i, _a4=a4, _a3=a3: float(np.clip(1.0 + _a3 * float(z_i3[h4i]) - _a4 * float(z_i4_rev[h4i]), 0.40, 1.40)),
                )
                tr_p_g = exp181._combine_weighted_sleeves([("C1", tr_c1, 0.40), ("S1", tr_s1, 0.35), ("R3", tr_r_g, 0.25)])
                rs = _b26_stats(tr_r_g)
                ps = _b26_stats(tr_p_g)
                plateau_rows.append({
                    "alpha_i4": a4, "alpha_i3": a3,
                    "r3_tot40": rs["tot40"], "r3_pf": rs["pf"], "r3_mdd": rs["mdd"],
                    "r3_tot40_b26": rs["tot40_b26"],
                    "p1_tot40": ps["tot40"], "p1_mdd": ps["mdd"], "p1_calmar": ps["calmar"],
                    "p1_tot40_b26": ps["tot40_b26"], "p1_mdd_b26": ps["mdd_b26"], "p1_calmar_b26": ps["calmar_b26"],
                })

    return res, base_ctx, sf_ctx, ideal_sig, plateau_rows, df_1d


# ==============================================================================
# SECTION 4: MANDATORY PRE-RESULT CAUSALITY & DUAL LOG-SYMMETRY AUDITS
# ==============================================================================

def run_cs10_invariant_audits(df_1h: pd.DataFrame, df_1m: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    print("\n" + "=" * 116)
    print("CS-10 PRE-RESULT INVARIANT AUDITS: 1) STRICT CAUSALITY  2) DUAL LOG-SYMMETRY (ALL 23 STRATEGIES + I3/I4/I5)")
    print("=" * 116)

    base_res, base_ctx, base_sf, base_sig, plateau_rows, df_1d = run_cs10_suite(df_1h, df_1m, include_plateau=True)

    # 1. Causality shock >= 2024-06-01
    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())
    pre_4h = np.asarray(base_ctx["ts_4h_open"] < t_cut_sec)

    df_1h_p = df_1h.copy()
    df_1h_p.loc[df_1h_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_p = df_1m.copy()
    df_1m_p.loc[df_1m_p.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    pert_res, _, _, pert_sig, _, _ = run_cs10_suite(df_1h_p, df_1m_p, include_plateau=False)

    max_sig_caus = 0.0
    for sk in ("z_i3_hold", "z_i4_rev", "z_i4_exhaust", "z_i5_eff"):
        d = float(np.max(np.abs(base_sig[sk][pre_4h] - pert_sig[sk][pre_4h])))
        max_sig_caus = max(max_sig_caus, d)
        assert d == 0.0, f"Signal causality leak on {sk}: {d}"

    max_strat_caus = 0.0
    for name in base_res:
        pre_a = [t for t in base_res[name] if t["exit_sec"] < t_cut_sec]
        pre_b = [t for t in pert_res[name] if t["exit_sec"] < t_cut_sec]
        assert len(pre_a) == len(pre_b), f"Causality trade count mismatch on {name}: {len(pre_a)} vs {len(pre_b)}"
        for ta, tb in zip(pre_a, pre_b):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] == tb["side"]
            diff = max(abs(ta["net_ret_40"] - tb["net_ret_40"]), abs(ta["weight"] - tb["weight"]), abs(ta["p_ent"] - tb["p_ent"]))
            max_strat_caus = max(max_strat_caus, diff)
            assert diff == 0.0, f"Strategy causality leak on {name}: {diff}"

    # 2. Exact Dual Log-Symmetry
    p0 = float(df_1h["close"].iloc[0])
    df_1h_inv = invert_ohlc_log_dual(df_1h, p0=p0)
    df_1m_inv = invert_ohlc_log_dual(df_1m, p0=p0)
    inv_res, _, _, inv_sig, _, _ = run_cs10_suite(df_1h_inv, df_1m_inv, include_plateau=False)

    sig_sym_errs = {}
    for sk in ("z_i3_hold", "z_i4_rev", "z_i4_exhaust", "z_i5_eff"):
        err = float(np.max(np.abs(base_sig[sk] - inv_sig[sk])))
        sig_sym_errs[sk] = err
        assert err < 1e-10, f"Signal dual symmetry fail on {sk}: {err}"

    audit_strats = [k for k in base_res if k.startswith("CS10_") or k in ("CS8_R3_SF_ContVeto", "CS8_P1_Unified_C1_S1_SFR3Cont")]
    strat_sym: dict[str, Any] = {}
    for name in audit_strats:
        ta_list = base_res[name]
        tb_list = inv_res[name]
        assert len(ta_list) == len(tb_list), f"DualSym trade count mismatch on {name}: {len(ta_list)} vs {len(tb_list)}"
        max_w_diff = 0.0
        for ta, tb in zip(ta_list, tb_list):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] != tb["side"]
            dw = abs(ta["weight"] - tb["weight"])
            max_w_diff = max(max_w_diff, dw)
            assert dw < 1e-10, f"DualSym weight mismatch on {name}: {dw}"
        strat_sym[name] = {"n": len(ta_list), "max_weight_diff": float(round(max_w_diff, 14)), "exact_flip": True}

    print(f"  [PASS] Strategy & Signal Causality (23/23 strategies + 4 OOS z-signals < 2024-06-01): max_diff = {max(max_sig_caus, max_strat_caus):.2e}")
    print(f"  [PASS] Dual Log-Symmetry ({len(audit_strats)}/{len(audit_strats)} strategies exact flip, 0 mismatches; max_z_err={max(sig_sym_errs.values()):.2e}) in {time.time()-t0:.1f}s")

    audit = {
        "signal_causality_max_diff": float(max_sig_caus),
        "strategy_causality_max_diff": float(max_strat_caus),
        "signal_dual_sym_errs": sig_sym_errs,
        "strategy_dual_symmetry": strat_sym,
    }
    return audit, {
        "res": base_res, "ctx": base_ctx, "sf_ctx": base_sf,
        "ideal_sig": base_sig, "plateau": plateau_rows, "df_1d": df_1d,
    }


# ==============================================================================
# SECTION 5: PLOTTING (3 PUBLICATION FIGURES)
# ==============================================================================

def _plot_cs10_figures(
    df_4h: pd.DataFrame,
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    plateau_rows: list[dict[str, Any]],
    ideal_sig: dict[str, np.ndarray],
    res_trades: dict[str, list[dict[str, Any]]],
    block_bounds: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({"font.size": 9.0, "axes.edgecolor": "#444444"})

    # --- Fig 1: Group A & B Sleeve Ablation (Full 75M vs OOS B2..B6) ---
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6.8), dpi=150)

    r3_items = [
        ("CS6_R3\nBase", "CS6_R3_4HSwing_dc75_dt50_VolZBrake"),
        ("CS8_R3\nSF_Cont", "CS8_R3_SF_ContVeto"),
        ("R3_I4\nSoftSize", "CS10_R3_I4_SoftSize"),
        ("R3_I4\nBrake", "CS10_R3_I4_Brake"),
        ("R3_I4\nTrailTight", "CS10_R3_I4_TrailTight"),
        ("R3_I3\nHoldWt", "CS10_R3_I3_HoldWeight"),
        ("R3_I3I4\nJoint", "CS10_R3_I3I4_JointSize"),
        ("R3_I3I4\nCliff50", "CS10_R3_I3I4_Cliff50"),
    ]
    x1 = np.arange(len(r3_items))
    full_t1 = [raw_metrics[k]["full_40bps"]["tot"] for _, k in r3_items]
    b26_t1 = [raw_metrics[k]["b26_oos"]["tot40"] for _, k in r3_items]
    mdd_1 = [raw_metrics[k]["mtm_mdd"] for _, k in r3_items]
    pf_1 = [raw_metrics[k]["full_40bps"]["pf"] for _, k in r3_items]

    ax1.bar(x1 - 0.26, full_t1, width=0.25, color="#1f77b4", label="Full 75M Tot40%")
    ax1.bar(x1, b26_t1, width=0.25, color="#2ca02c", label="B2..B6 OOS Tot40%")
    ax1.bar(x1 + 0.26, mdd_1, width=0.25, color="#d62728", alpha=0.75, label="Full 1m MaxDD%")
    for i, pf_v in enumerate(pf_1):
        ax1.text(x1[i] - 0.26, max(full_t1[i], 0) + 2.5, f"PF\n{pf_v:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"{lb}\n(N={raw_metrics[k]['full_40bps']['n']})" for lb, k in r3_items], fontsize=7.6)
    ax1.set_ylim(min(min(mdd_1), min(b26_t1)) - 14.0, max(full_t1) + 22.0)
    ax1.set_ylabel("Percent (%)")
    ax1.set_title("A. 4H Reversal Sleeve: Causal I3 / I4 / Cliff50 Ablation (75M & B2..B6 OOS)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.0)
    ax1.grid(alpha=0.25)

    p_items = [
        ("CS6_P3", "CS6_P3_4Layer_Unified_C1_S1_R3"),
        ("CS8_P1", "CS8_P1_Unified_C1_S1_SFR3Cont"),
        ("CS10_P1\n(R3_I3I4)", "CS10_P1_Unified_C1_S1_R3I3I4"),
        ("CS10_P2\n(+C1_I4)", "CS10_P2_Unified_C1I4_S1_R3I3I4"),
        ("CS10_P3\n(+Cliff50)", "CS10_P3_Unified_C1I4_S1_R3Cliff50"),
        ("CS10_P4\n(R3_Brk)", "CS10_P4_Unified_C1I4_S1_R3Brake"),
        ("CS10_P5\n(M2+R3)", "CS10_P5_Blend_M2_75_R3I3I4_25"),
    ]
    x2 = np.arange(len(p_items))
    cal_full = [raw_metrics[k]["mtm_calmar"] for _, k in p_items]
    cal_b26 = [raw_metrics[k]["b26_oos"]["calmar"] for _, k in p_items]
    ax2.bar(x2 - 0.18, cal_full, width=0.35, color="#1f77b4", label="Full 75M MTM Calmar")
    ax2.bar(x2 + 0.18, cal_b26, width=0.35, color="#ff7f0e", label="B2..B6 OOS Calmar (Post-Bubble)")
    for i in range(len(p_items)):
        ax2.text(x2[i] - 0.18, cal_full[i] + 0.08, f"{cal_full[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax2.text(x2[i] + 0.18, cal_b26[i] + 0.08, f"{cal_b26[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lb for lb, _ in p_items], fontsize=8.0)
    ax2.set_ylim(0.0, max(max(cal_full), max(cal_b26)) + 0.85)
    ax2.set_ylabel("Calmar Ratio (1m MTM)")
    ax2.set_title("B. Unified Portfolios: Full 75M vs B2..B6 OOS Calmar Comparison", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.2)
    ax2.grid(alpha=0.25)

    fig1.savefig(PLOTS_DIR / "obs_cs10_i3_i4_i5_sleeve_ablation.png", bbox_inches="tight")
    plt.close(fig1)

    # --- Fig 2: Portfolio Frontier & 4x4 Plateau Heatmap & B1..B6 Consistency ---
    dt_1m = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = np.arange(0, len(dt_1m), 60)
    if sl[-1] != len(dt_1m) - 1:
        sl = np.append(sl, len(dt_1m) - 1)
    dt_ds = dt_1m[sl]

    fig2 = plt.figure(figsize=(21, 12.5), dpi=150)
    gs2 = gridspec.GridSpec(2, 2, figure=fig2, hspace=0.34, wspace=0.38)
    ax_eq = fig2.add_subplot(gs2[0, :])
    pal = {
        "BM1_1d_Donch_55_20": ("#222222", "--", 1.6),
        "CS3_M2_Blend_50E3_50A3": ("#e377c2", "-", 1.9),
        "CS8_P1_Unified_C1_S1_SFR3Cont": ("#1f77b4", "-", 2.2),
        "CS10_P1_Unified_C1_S1_R3I3I4": ("#2ca02c", "-", 2.3),
        "CS10_P2_Unified_C1I4_S1_R3I3I4": ("#d62728", "-", 2.3),
        "CS10_P3_Unified_C1I4_S1_R3Cliff50": ("#ff7f0e", "-.", 2.2),
        "CS10_P5_Blend_M2_75_R3I3I4_25": ("#17becf", ":", 2.0),
    }
    for nm, (col, ls, lw) in pal.items():
        rm = raw_metrics[nm]
        ax_eq.plot(
            dt_ds, all_eq_1m[nm][sl], color=col, ls=ls, lw=lw,
            label=f"{nm} (75M {rm['full_40bps']['tot']:+.1f}%/Cal {rm['mtm_calmar']:.2f} | B26 Cal {rm['b26_oos']['calmar']:.2f})",
        )
    ax_eq.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax_eq.set_ylim(-40.0, 560.0)
    ax_eq.set_title("A. CS-10 (#192) Full 75M 1m MTM Equity: Anchors vs Causal I3/I4/Cliff50 Unified Portfolios (40bps)", fontweight="bold")
    ax_eq.set_ylabel("Cumulative Net PnL (%)")
    ax_eq.legend(loc="upper left", fontsize=7.8, ncol=2)
    ax_eq.grid(alpha=0.25)

    ax_pl = fig2.add_subplot(gs2[1, 0])
    a4_vals = sorted({r["alpha_i4"] for r in plateau_rows})
    a3_vals = sorted({r["alpha_i3"] for r in plateau_rows})
    pmat = np.zeros((len(a4_vals), len(a3_vals)), dtype=float)
    b26mat = np.zeros((len(a4_vals), len(a3_vals)), dtype=float)
    r3mat = np.zeros((len(a4_vals), len(a3_vals)), dtype=float)
    for r in plateau_rows:
        ri = a4_vals.index(r["alpha_i4"])
        ci = a3_vals.index(r["alpha_i3"])
        pmat[ri, ci] = r["p1_calmar"]
        b26mat[ri, ci] = r["p1_calmar_b26"]
        r3mat[ri, ci] = r["r3_tot40"]
    im_pl = ax_pl.imshow(pmat, cmap="RdYlGn", vmin=3.8, vmax=4.5, aspect="auto")
    ax_pl.grid(False)
    ax_pl.set_xticks(range(len(a3_vals)))
    ax_pl.set_xticklabels([f"alpha_I3 = {v:.2f}" for v in a3_vals], fontsize=8.5)
    ax_pl.set_yticks(range(len(a4_vals)))
    ax_pl.set_yticklabels([f"alpha_I4 = {v:.2f}" for v in a4_vals], fontsize=8.5)
    for ri in range(len(a4_vals)):
        for ci in range(len(a3_vals)):
            tc = "white" if pmat[ri, ci] > 4.42 else "black"
            ax_pl.text(
                ci, ri,
                f"Cal {pmat[ri, ci]:.2f}\nB26 {b26mat[ri, ci]:.2f}\nR3 {r3mat[ri, ci]:+.1f}%",
                ha="center", va="center", fontsize=7.6, color=tc, fontweight="bold",
            )
    fig2.colorbar(im_pl, ax=ax_pl, label="CS10_P1 Full 75M Calmar")
    ax_pl.set_title("B. 4x4 Sizing Plateau: alpha_I4 (Hazard) x alpha_I3 (Hold)", fontweight="bold")

    ax_hm = fig2.add_subplot(gs2[1, 1])
    hm_items = [
        ("CS6_P3", "CS6_P3_4Layer_Unified_C1_S1_R3"),
        ("CS8_P1", "CS8_P1_Unified_C1_S1_SFR3Cont"),
        ("CS10_P1 (I3I4)", "CS10_P1_Unified_C1_S1_R3I3I4"),
        ("CS10_P2 (+C1I4)", "CS10_P2_Unified_C1I4_S1_R3I3I4"),
        ("CS10_P3 (+Cl50)", "CS10_P3_Unified_C1I4_S1_R3Cliff50"),
        ("CS10_P4 (R3Brk)", "CS10_P4_Unified_C1I4_S1_R3Brake"),
        ("CS10_P5 (M2+R3)", "CS10_P5_Blend_M2_75_R3I3I4_25"),
        ("R3_I3I4_Cl50", "CS10_R3_I3I4_Cliff50"),
    ]
    blk_ids = [b["id"] for b in block_bounds]
    hmat = np.array([[raw_metrics[nm]["blocks"][bid]["mtm_tot_40"] for bid in blk_ids] for _, nm in hm_items], dtype=float)
    im_hm = ax_hm.imshow(hmat, cmap="RdYlGn", vmin=-25.0, vmax=80.0, aspect="auto")
    ax_hm.grid(False)
    ax_hm.set_xticks(range(len(blk_ids)))
    ax_hm.set_xticklabels([b[:2] for b in blk_ids], fontsize=8.5)
    ax_hm.set_yticks(range(len(hm_items)))
    ax_hm.set_yticklabels([lb for lb, _ in hm_items], fontsize=8.2)
    for ri in range(hmat.shape[0]):
        for ci in range(hmat.shape[1]):
            tc = "white" if (hmat[ri, ci] < -15.0 or hmat[ri, ci] > 68.0) else "black"
            ax_hm.text(ci, ri, f"{hmat[ri, ci]:+.1f}", ha="center", va="center", fontsize=7.6, color=tc)
    fig2.colorbar(im_hm, ax=ax_hm, label="Block Net PnL 40bps (%)")
    ax_hm.set_title("C. Purged WF Block Consistency (B1..B6)", fontweight="bold")

    fig2.savefig(PLOTS_DIR / "obs_cs10_portfolio_frontier_and_plateau.png", bbox_inches="tight")
    plt.close(fig2)

    # --- Fig 3: Timeline Case Anatomy of Causal I4 Hazard & I3 Hold Sizing on B2..B6 ---
    fig3, axes3 = plt.subplots(2, 1, figsize=(19, 9.2), dpi=150, sharex=True)
    dt4 = df_4h.index
    m_b26 = dt4 >= pd.Timestamp("2022-01-01 00:00:00+00:00")
    dt_sub = dt4[m_b26]
    c_sub = df_4h["close"].to_numpy(dtype=float)[m_b26]

    axes3[0].plot(dt_sub, c_sub, color="#222222", lw=1.1, label="BTCUSD 4H Close (2022..2026-03)")
    tr_r3_joint = res_trades["CS10_R3_I3I4_JointSize"]
    tr_b26 = [t for t in tr_r3_joint if int(t["entry_sec"]) >= 1640995200]
    win_hi = [t for t in tr_b26 if t["net_ret_40"] > 0.0 and t["weight"] >= 1.15]
    cut_lo = [t for t in tr_b26 if t["net_ret_40"] < 0.0 and t["weight"] <= 0.70]
    axes3[0].scatter(
        [pd.to_datetime(t["entry_sec"], unit="s", utc=True) for t in win_hi],
        [t["p_ent"] for t in win_hi],
        color="#2ca02c", s=42, marker="^", zorder=5, label=f"Up-Weighted Winners (w>=1.15, n={len(win_hi)})",
    )
    axes3[0].scatter(
        [pd.to_datetime(t["entry_sec"], unit="s", utc=True) for t in cut_lo],
        [t["p_ent"] for t in cut_lo],
        color="#d62728", s=42, marker="v", zorder=5, label=f"Hazard-Cut Losers (w<=0.70, n={len(cut_lo)})",
    )
    axes3[0].set_yscale("log")
    axes3[0].set_ylabel("BTCUSD Price (log)")
    axes3[0].set_title("A. Post-Bubble OOS (B2..B6): Dynamic Weighting Decisions on 4H Reversal Entries", fontweight="bold")
    axes3[0].legend(loc="upper left", fontsize=8.5, ncol=3)
    axes3[0].grid(alpha=0.25)

    axes3[1].plot(dt_sub, ideal_sig["z_i3_hold"][m_b26], color="#1f77b4", lw=1.2, label="Causal OOS z_I3_hold (Boundary Hold Quality)")
    axes3[1].plot(dt_sub, ideal_sig["z_i4_rev"][m_b26], color="#ff7f0e", lw=1.1, alpha=0.85, label="Causal OOS z_I4_rev (<=72h Reversal Hazard)")
    axes3[1].axhline(0.75, color="#d62728", lw=0.9, ls="--", label="I4 Brake Threshold (+0.75 sigma)")
    axes3[1].axhline(0.0, color="#666666", lw=0.7, ls=":")
    axes3[1].set_ylabel("Causal OOS z-Score")
    axes3[1].set_title("B. Causal OOS Ideal-Information Signals Driving Sizing, Braking & Trail Control", fontweight="bold")
    axes3[1].legend(loc="upper right", fontsize=8.2, ncol=2)
    axes3[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes3[1].grid(alpha=0.25)

    fig3.tight_layout()
    fig3.savefig(PLOTS_DIR / "obs_cs10_hazard_sizing_and_exit_cases.png", bbox_inches="tight")
    plt.close(fig3)


def generate_mor_suite_for_cs10(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    target_trades: list[dict[str, Any]],
    signal_label: str,
) -> dict[str, Any]:
    """Generate 10-case blind Stage A / Stage B MOR suite restricted to Discovery (< 2025-05-01)."""
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    disc_end = pd.Timestamp("2025-04-30 23:59:59+00:00")
    df_1h_disc = df_1h.loc[:disc_end].copy()
    df_1m_disc = df_1m.loc[:disc_end].copy()

    df_1h_feat = mor_tool.calculate_features_1h(df_1h_disc.copy())
    sig_mask = pd.Series(False, index=df_1h_feat.index)
    ts_1h_sec = to_unix_sec(pd.DatetimeIndex(df_1h_feat.index))
    disc_cut_sec = int((pd.Timestamp("2025-05-01 00:00:00+00:00") - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())
    for tr in target_trades:
        ent_s = int(tr["entry_sec"])
        if ent_s < disc_cut_sec:
            idx = int(np.searchsorted(ts_1h_sec, ent_s, side="right")) - 1
            if 0 <= idx < len(sig_mask):
                sig_mask.iloc[idx] = True

    cases = mor_tool.extract_mor_candidates(df_1h_feat, sig_mask, seed=42, mfe_th=4.0)
    cases_meta = []
    for c in cases:
        meta = mor_tool.render_case_charts(df_1h_feat, df_1m_disc, c, REVIEW_DIR, mvc_mask=sig_mask, signal_label=signal_label)
        cases_meta.append(meta)
    mor_tool.generate_review_documents(cases_meta, REVIEW_DIR, experiment_id="192", signal_label=signal_label)
    return {
        "n_discovery_1h_bars": int(len(df_1h_feat)),
        "n_signal_1h_bars": int(sig_mask.sum()),
        "n_mor_cases": int(len(cases_meta)),
        "review_dir": str(REVIEW_DIR.relative_to(REPO_ROOT)),
    }


# ==============================================================================
# SECTION 6: MAIN ENTRYPOINT
# ==============================================================================

def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()

    audit, bundle = run_cs10_invariant_audits(df_1h, df_1m)
    res = bundle["res"]
    ctx = bundle["ctx"]
    ideal_sig = bundle["ideal_sig"]
    plateau_rows = bundle["plateau"]
    df_1d = bundle["df_1d"]

    ts_1m_sec = ctx["ts_1m_sec"]
    c_1m = df_1m["close"].to_numpy(dtype=float)

    block_bounds = []
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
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
    all_daily_rets: dict[str, pd.Series] = {}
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

        # Post-bubble B2..B6 (2022-01..2026-03) exact 1m MTM metrics
        sub_b26 = eq_1m[i_b2_1m:] - (eq_1m[i_b2_1m - 1] if i_b2_1m > 0 else 0.0)
        tot_b26 = round(float(daily_r.loc["2022-01-01":].sum()), 2)
        pk_b26 = np.maximum.accumulate(np.concatenate([[0.0], sub_b26]))[1:]
        mdd_b26 = round(float(np.min(np.concatenate([[0.0], sub_b26 - pk_b26]))), 2) if len(sub_b26) else 0.0
        cal_b26 = round(tot_b26 / abs(mdd_b26), 2) if mdd_b26 < 0.0 else 0.0

        win_gross = [abs(t["gross_ret"]) for t in tr_list if t["net_ret_40"] > 0.0]
        med_win_mult = round((float(np.median(win_gross)) / FEE_40), 2) if win_gross else 0.0

        blocks_out = {}
        pos_blocks_cont = 0
        pos_blocks_purged = 0
        for blk in block_bounds:
            bid = blk["id"]
            sb_purged = [t for t in tr_list if t["entry_sec"] >= blk["s_sec"] + purge_sec and t["exit_sec"] <= blk["e_sec"]]
            d_sub = daily_r.loc[blk["start"]:blk["end"]]
            mtm_blk_tot = round(float(d_sub.sum()), 2)
            i0 = int(np.searchsorted(ts_1m_sec, blk["s_sec"], side="left"))
            i1 = int(np.searchsorted(ts_1m_sec, blk["e_sec"], side="left"))
            sub_eq = eq_1m[i0:i1] - (eq_1m[i0 - 1] if i0 > 0 else 0.0)
            pk_b = np.maximum.accumulate(np.concatenate([[0.0], sub_eq]))[1:]
            blk_mtm_mdd = round(float(np.min(np.concatenate([[0.0], sub_eq - pk_b]))), 2) if len(sub_eq) else 0.0
            sub_purg_40 = _summarize_subset(sb_purged, use_60bps=False)
            if mtm_blk_tot > 0.0:
                pos_blocks_cont += 1
            if sub_purg_40["tot"] > 0.0:
                pos_blocks_purged += 1
            blocks_out[bid] = {
                "mtm_tot_40": mtm_blk_tot, "mtm_mdd": blk_mtm_mdd,
                "purged_n": sub_purg_40["n"], "purged_pf": sub_purg_40["pf"], "purged_tot_40": sub_purg_40["tot"],
            }

        pos_b26_blks = sum(1 for blk in block_bounds[1:] if blocks_out[blk["id"]]["mtm_tot_40"] > 0.0)
        pval = _stationary_bootstrap_pvalue(daily_r.to_numpy(dtype=float))
        all_eq_1m[name] = eq_1m
        all_daily_rets[name] = daily_r
        raw_metrics[name] = {
            "full_40bps": s40, "full_60bps": s60,
            "mtm_mdd": round(mtm_mdd, 2), "mtm_calmar": mtm_calmar, "peak_lev": round(peak_lev, 2),
            "b26_oos": {"tot40": tot_b26, "mdd": mdd_b26, "calmar": cal_b26, "pos_blks": f"{pos_b26_blks}/5"},
            "long_40bps": slg, "short_40bps": ssh, "med_win_friction_mult": med_win_mult,
            "pos_blocks_mtm": pos_blocks_cont, "pos_blocks_purged": pos_blocks_purged,
            "bootstrap_p": pval, "align_err": float(align_err), "blocks": blocks_out,
        }

    bm1_d = all_daily_rets["BM1_1d_Donch_55_20"]
    m2_d = all_daily_rets["CS3_M2_Blend_50E3_50A3"]
    max_align_err = max(rm["align_err"] for rm in raw_metrics.values())

    print("\n" + "=" * 158)
    print(f"CS-10 (#192) PORTFOLIO SCORECARD (Full 75M 2020..2026-03 & OOS B2..B6 2022..2026-03 | BTC B&H: {btc_full_bh:+.2f}%)")
    print("=" * 158)
    hdr = f"{'Strategy':35s} | {'N':>4} {'WR%':>5} {'PF':>5} {'Tot40%':>8} {'Tot60%':>8} {'1mDD%':>8} {'Calmar':>6} | {'B26_40%':>8} {'B26_DD%':>8} {'B26Cal':>6} {'B26Blk':>6} | {'B5%':>7} {'B6%':>7} {'pVal':>6} {'rM2':>5}"
    print(hdr)
    print("-" * len(hdr))
    for name, rm in raw_metrics.items():
        rm["corr_bm1"] = round(float(all_daily_rets[name].corr(bm1_d)), 2)
        rm["corr_m2"] = round(float(all_daily_rets[name].corr(m2_d)), 2)
        s40 = rm["full_40bps"]
        s60 = rm["full_60bps"]
        b26 = rm["b26_oos"]
        b5 = rm["blocks"]["B5_LowVol_Bull"]["mtm_tot_40"]
        b6 = rm["blocks"]["B6_Sharp_Bear"]["mtm_tot_40"]
        print(
            f"{name:35s} | {s40['n']:4d} {s40['wr']:4.1f}% {s40['pf']:5.2f} {s40['tot']:+7.2f}% {s60['tot']:+7.2f}% "
            f"{rm['mtm_mdd']:+7.2f}% {rm['mtm_calmar']:6.2f} | {b26['tot40']:+7.2f}% {b26['mdd']:+7.2f}% {b26['calmar']:6.2f} {b26['pos_blks']:>6s} | "
            f"{b5:+6.2f}% {b6:+6.2f}% {rm['bootstrap_p']:6.4f} {rm['corr_m2']:+5.2f}"
        )

    _plot_cs10_figures(ctx["df_4h"], ts_1m_sec, all_eq_1m, raw_metrics, plateau_rows, ideal_sig, res, block_bounds)

    best_cs10 = max([k for k in raw_metrics if k.startswith("CS10_P")], key=lambda k: raw_metrics[k]["mtm_calmar"])
    best_tr = res[best_cs10]
    best_rm = raw_metrics[best_cs10]
    mor_info = generate_mor_suite_for_cs10(df_1h, df_1m, best_tr, signal_label=best_cs10)

    summary_payload = {
        "issue": 192,
        "experiment_id": "CS-10",
        "concept_doc": "01_CONCEPTS/ideal-information-hierarchy.md (CONC-INF-001)",
        "spec": "SPEC-EVAL-001 v1.0.0",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "best_cs10_portfolio": best_cs10,
        "best_cs10_calmar": best_rm["mtm_calmar"],
        "best_cs10_b26_calmar": best_rm["b26_oos"]["calmar"],
        "cs8_p1_calmar": raw_metrics["CS8_P1_Unified_C1_S1_SFR3Cont"]["mtm_calmar"],
        "cs8_p1_b26_calmar": raw_metrics["CS8_P1_Unified_C1_S1_SFR3Cont"]["b26_oos"]["calmar"],
        "cs6_p3_calmar": raw_metrics["CS6_P3_4Layer_Unified_C1_S1_R3"]["mtm_calmar"],
        "total_trades": int(best_rm["full_40bps"]["n"]),
        "friction_cost_applied": float(FEE_40),
        "gross_mean_return": round(float(np.mean([t["gross_ret"] for t in best_tr])), 6),
        "net_mean_return": round(float(np.mean([t["net_ret_40"] for t in best_tr])), 6),
        "win_rate": round(float(best_rm["full_40bps"]["wr"]) / 100.0, 4),
        "profit_factor": float(best_rm["full_40bps"]["pf"]),
        "max_drawdown": round(abs(float(best_rm["mtm_mdd"])) / 100.0, 4),
        "max_1m_mtm_align_err": float(max_align_err),
        "invariants": audit,
        "mor_suite": mor_info,
        "plateau_4x4": plateau_rows,
        "block_bounds": block_bounds,
        "strategies": raw_metrics,
        "runtime_sec": round(time.time() - t_all, 2),
    }
    metrics_path = EXP_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] EXP-192 (CS-10) completed in {time.time() - t_all:.1f}s -> {metrics_path}")
    print(json.dumps({
        "status": "OK",
        "issue": 192,
        "holdout_sealed_after": HOLDOUT_START,
        "best_cs10_portfolio": best_cs10,
        "best_cs10_calmar": best_rm["mtm_calmar"],
        "cs8_p1_calmar": raw_metrics["CS8_P1_Unified_C1_S1_SFR3Cont"]["mtm_calmar"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
