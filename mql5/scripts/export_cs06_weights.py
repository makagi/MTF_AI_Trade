#!/usr/bin/env python3
"""Export strictly Holdout-sealed (< 2026-04-01) 4-Layer SA & 1M weights to MQL5 JSON.

Exports three vetted parameter files into ``mql5/MQL5/Files/MTF_AI_Trade/``:
  - ``weights_4h_fs5.json``      (MODEL_LINEAR_ODD, 5 features, Global_4H_FS5)
  - ``weights_1h_volinter.json`` (MODEL_LINEAR_ODD, 10 features, 1H VolInter)
  - ``weights_1m_19f.json``      (MODEL_LOGREG, 19 features, CS-05D/CS-06)

All training data is strictly confined to ``< HOLDOUT_START`` (``2026-04-01``).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "mql5" / "MQL5" / "Files" / "MTF_AI_Trade"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import HOLDOUT_START, WF_DEFAULT_PURGE_HOURS
from src.mtf_bb_field import (
    DEFAULT_PYRAMID_SCALES,
    calc_log_atr,
    compute_mtf_bb_pyramid,
)


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_mod", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp175 = _load_mod("exp175_mod", "03_KNOWLEDGE/experiments/175-cs05-4layer-situational-awareness-program/run.py")
exp177 = _load_mod("exp177_mod", "03_KNOWLEDGE/experiments/177-cs05d-dynamic-trail-retrace-and-compact-4layer/run.py")

assert_holdout_sealed = exp171.assert_holdout_sealed
load_sealed_wf_universe = exp171.load_sealed_wf_universe
to_unix_sec = exp171.to_unix_sec

compute_dropout_level = exp175.compute_dropout_level
fit_predict_odd_ridge = exp175.fit_predict_odd_ridge
simulate_trail_retrace_1m = exp177.simulate_trail_retrace_1m


def _expanding_vol_z(atr20: np.ndarray, min_samples: int = 720, clip_abs: float = 3.0) -> np.ndarray:
    """Causal expanding-window log-ATR z-score matching MQL5 ComputeH1VolZSeries."""
    n = len(atr20)
    out = np.full(n, np.nan, dtype=float)
    cnt = 0
    mean = 0.0
    m2 = 0.0
    for i in range(n):
        a = atr20[i]
        if not np.isfinite(a):
            continue
        lv = float(np.log(max(a, 1e-6)))
        cnt += 1
        delta = lv - mean
        mean += delta / float(cnt)
        delta2 = lv - mean
        m2 += delta * delta2
        if cnt >= min_samples:
            sd = float(np.sqrt(m2 / float(cnt))) if m2 > 1e-24 else 1.0
            out[i] = float(np.clip((lv - mean) / max(sd, 1e-12), -clip_abs, clip_abs))
    return out


def _fit_odd_ridge_params(x_tr: np.ndarray, y_tr: np.ndarray, lam: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Fit zero-intercept RMS-scaled Ridge matching fit_predict_odd_ridge."""
    x_tr_a = np.asarray(x_tr, dtype=float)
    y_tr_a = np.asarray(y_tr, dtype=float)
    rms = np.sqrt(np.mean(x_tr_a * x_tr_a, axis=0))
    rms = np.where(rms > 1e-12, rms, 1.0)
    x_tr_s = x_tr_a / rms
    p = x_tr_s.shape[1]
    gram = x_tr_s.T @ x_tr_s + lam * np.eye(p)
    w = np.linalg.solve(gram, x_tr_s.T @ y_tr_a)
    return rms, w


def _fit_logreg_even_params(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    l2: float = 15.0,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit L2-regularized logistic regression matching fit_predict_logreg_even_with_w."""
    x_tr_a = np.asarray(x_tr, dtype=float)
    y_tr_a = np.asarray(y_tr, dtype=float)
    mu = np.mean(x_tr_a, axis=0)
    sd = np.std(x_tr_a, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    x_tr_s = (x_tr_a - mu) / sd
    p = x_tr_s.shape[1]

    def _loss_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:-1]
        b = theta[-1]
        logits = np.clip(x_tr_s @ w + b, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        nll = -np.mean(y_tr_a * np.log(probs + 1e-15) + (1.0 - y_tr_a) * np.log(1.0 - probs + 1e-15))
        loss = float(nll + 0.5 * (l2 / len(y_tr_a)) * np.dot(w, w))
        diff = (probs - y_tr_a) / len(y_tr_a)
        grad_w = x_tr_s.T @ diff + (l2 / len(y_tr_a)) * w
        grad_b = float(np.sum(diff))
        return loss, np.concatenate([grad_w, [grad_b]])

    res = minimize(
        _loss_grad,
        np.zeros(p + 1, dtype=float),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter},
    )
    return mu, sd, res.x[:-1], float(res.x[-1])


def _causal_expanding_odd_ridge_scores(
    x_odd: np.ndarray,
    lc: np.ndarray,
    horizon: int,
    purge: int,
    min_train: int,
    refit_step: int,
    fallback_col: np.ndarray,
    lam: float = 10.0,
) -> np.ndarray:
    """Strictly causal quarterly-refit odd-symmetric Ridge predictor."""
    n = len(lc)
    preds = fallback_col.copy()
    y = np.full(n, np.nan, dtype=float)
    y[: n - horizon] = lc[horizon:] - lc[: n - horizon]
    row_ok = np.all(np.isfinite(x_odd), axis=1)

    for b0 in range(min_train, n, refit_step):
        b1 = min(n, b0 + refit_step)
        tr_end = b0 - horizon - purge
        if tr_end < 120:
            continue
        tr_mask = row_ok[:tr_end] & np.isfinite(y[:tr_end])
        if int(np.sum(tr_mask)) < 100:
            continue
        te_mask = row_ok[b0:b1]
        if not np.any(te_mask):
            continue
        preds_blk = fit_predict_odd_ridge(x_odd[:tr_end][tr_mask], y[:tr_end][tr_mask], x_odd[b0:b1][te_mask], lam=lam)
        idx_te = np.arange(b0, b1)[te_mask]
        preds[idx_te] = preds_blk
    return preds


def _extract_19f_exact(
    lo_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    lc_1m: np.ndarray,
    atr20_1m: np.ndarray,
    u_fill: int,
    j_brk: int,
    d_val: int,
    l_rev: float,
    atr4: float,
    h4_sa_v: float,
    h4_pos_cont: float,
    h4_width_root: float,
    h4_d_drop55: float,
    h1_vol_z_v: float,
) -> np.ndarray | None:
    """Exact 19f feature builder aligned 1:1 with Micro1mTiming.mqh + FourLayerScorer.mqh."""
    if u_fill < 96:
        return None
    atr1m = float(atr20_1m[u_fill])
    if not np.isfinite(atr1m):
        return None
    atr_safe = max(atr1m, 1e-8)
    d = float(d_val)

    lc_u = float(lc_1m[u_fill])
    vel5 = d * (lc_u - float(lc_1m[u_fill - 5])) / (np.sqrt(5.0) * atr_safe)
    vel13 = d * (lc_u - float(lc_1m[u_fill - 13])) / (np.sqrt(13.0) * atr_safe)
    decel = vel5 - vel13

    rng1 = max(float(lh_1m[u_fill] - ll_1m[u_fill]), 1e-8)
    wick1 = (
        (min(float(lo_1m[u_fill]), lc_u) - float(ll_1m[u_fill])) / rng1
        if d_val == 1
        else (float(lh_1m[u_fill]) - max(float(lo_1m[u_fill]), lc_u)) / rng1
    )

    h3 = float(np.max(lh_1m[u_fill - 2 : u_fill + 1]))
    l3 = float(np.min(ll_1m[u_fill - 2 : u_fill + 1]))
    rng3 = max(h3 - l3, 1e-8)
    wick3 = (
        (min(float(lo_1m[u_fill - 2]), lc_u) - l3) / rng3
        if d_val == 1
        else (h3 - max(float(lo_1m[u_fill - 2]), lc_u)) / rng3
    )

    def _stoch(idx: int, win: int) -> float:
        hh = float(np.max(lh_1m[idx - win + 1 : idx + 1]))
        ll = float(np.min(ll_1m[idx - win + 1 : idx + 1]))
        sp = hh - ll
        raw = 0.5 if sp <= 1e-12 else float(np.clip((float(lc_1m[idx]) - ll) / sp, 0.0, 1.0))
        return raw if d_val == 1 else (1.0 - raw)

    s13 = _stoch(u_fill, 13)
    s13_prev = _stoch(u_fill - 5, 13)
    s34 = _stoch(u_fill, 34)
    stoch13 = s13 - 0.5
    stoch34 = s34 - 0.5
    stoch_v13 = s13 - s13_prev

    do34 = d * (lc_u - float(lc_1m[u_fill - 33])) / (np.sqrt(34.0) * atr_safe)
    do89 = d * (lc_u - float(lc_1m[u_fill - 88])) / (np.sqrt(89.0) * atr_safe)

    w_now = lc_1m[u_fill - 33 : u_fill + 1]
    sd_now = max(float(np.std(w_now, ddof=0)), 1e-8)
    w_prev = lc_1m[u_fill - 40 : u_fill - 6]
    sd_prev = max(float(np.std(w_prev, ddof=0)), 1e-8)
    bb_w34 = (4.0 * sd_now) / (np.sqrt(34.0) * atr_safe)
    bb_exp34 = (4.0 * sd_now - 4.0 * sd_prev) / (4.0 * sd_prev + 1e-8)

    pb_mins = max(1, int(u_fill - j_brk))
    pb_log = float(np.log(1.0 + float(pb_mins)))

    # Match TrailRetraceState.mqh line 231: extreme_ext accumulated across j_brk .. u_fill - 1
    ext_pre = float(np.max(lh_1m[j_brk:u_fill])) if d_val == 1 else float(np.min(ll_1m[j_brk:u_fill]))
    pre_imp = float(d * (ext_pre - l_rev) / max(atr4, 1e-8))

    h4_slp = d * h4_sa_v
    h4_pos = d * h4_pos_cont
    h4_rng = h4_width_root
    h4_dom = d * h4_d_drop55 / (np.sqrt(55.0) * max(atr4, 1e-8) + 1e-8)
    vz = float(h1_vol_z_v) if np.isfinite(h1_vol_z_v) else 0.0

    vec = np.array(
        [
            vel5,
            vel13,
            decel,
            wick1,
            wick3,
            stoch13,
            stoch34,
            stoch_v13,
            do34,
            do89,
            bb_w34,
            bb_exp34,
            pb_log,
            pre_imp,
            h4_slp,
            h4_pos,
            h4_rng,
            h4_dom,
            vz,
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(vec)):
        return None
    return vec


def _assert_finite_list(arr: np.ndarray, name: str) -> list[float]:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in exported weight array: {name}")
    return [float(v) for v in arr]


def _iso_utc(ts: pd.Timestamp) -> str:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.strftime("%Y-%m-%d %H:%M:%S")


def export_all_weights() -> dict[str, Any]:
    """Train and export 4H FS5, 1H VolInter, and 1M 19f models strictly < 2026-04-01."""
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()
    assert_holdout_sealed(df_1h.index)
    assert_holdout_sealed(df_1m.index)

    # --- 1. 4H FS5 Model (MODEL_LINEAR_ODD, 5 features) ---
    df_4h = (
        df_1h.resample("4h", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    assert_holdout_sealed(df_4h.index)
    pyr_4h = compute_mtf_bb_pyramid(df_4h, scales=DEFAULT_PYRAMID_SCALES)
    lc_4h = pyr_4h["lc"]
    atr_4h = pyr_4h["atr20"]
    _, d_drop55_4h = compute_dropout_level(lc_4h, 55)
    chs4 = pyr_4h["channels"]
    x_odd_4h = np.column_stack(
        [
            chs4["pos"]["continuum"],
            chs4["slope_mid"]["continuum"],
            chs4["slope_mid"]["root"],
            chs4["curv_mid"]["continuum"],
            d_drop55_4h / (np.sqrt(55.0) * atr_4h + 1e-8),
        ]
    )
    h4_horizon = 21
    y_4h = np.full(len(lc_4h), np.nan, dtype=float)
    y_4h[: len(lc_4h) - h4_horizon] = lc_4h[h4_horizon:] - lc_4h[: len(lc_4h) - h4_horizon]
    mask_4h = np.all(np.isfinite(x_odd_4h), axis=1) & np.isfinite(y_4h)
    rms_4h, w_4h = _fit_odd_ridge_params(x_odd_4h[mask_4h], y_4h[mask_4h], lam=10.0)
    idx_4h_valid = df_4h.index[mask_4h]
    assert_holdout_sealed(idx_4h_valid)

    payload_4h = {
        "schema_version": 1,
        "model_name": "Global_4H_FS5",
        "model_type": "MODEL_LINEAR_ODD",
        "horizon_bars": h4_horizon,
        "lambda": 10.0,
        "holdout_sealed_after": str(HOLDOUT_START),
        "train_start_utc": _iso_utc(idx_4h_valid[0]),
        "train_end_utc": _iso_utc(idx_4h_valid[-1]),
        "n_samples": int(np.sum(mask_4h)),
        "features": [
            "pos_continuum",
            "slope_mid_continuum",
            "slope_mid_root",
            "curv_mid_continuum",
            "n55_d_dropout_norm",
        ],
        "intercept": 0.0,
        "mu": [0.0] * 5,
        "scale": _assert_finite_list(rms_4h, "4h_scale"),
        "w": _assert_finite_list(w_4h, "4h_w"),
    }
    (OUT_DIR / "weights_4h_fs5.json").write_text(json.dumps(payload_4h, indent=2) + "\n", encoding="utf-8")

    # --- 2. 1H VolInter Model (MODEL_LINEAR_ODD, 10 features) ---
    pyr_1h = compute_mtf_bb_pyramid(df_1h, scales=DEFAULT_PYRAMID_SCALES)
    lc_1h = pyr_1h["lc"]
    atr_1h = pyr_1h["atr20"]
    h1_vol_z = _expanding_vol_z(atr_1h, min_samples=720, clip_abs=3.0)
    _, d_drop55_1h = compute_dropout_level(lc_1h, 55)
    chs1 = pyr_1h["channels"]
    x_odd_1h = np.column_stack(
        [
            chs1["pos"]["continuum"],
            chs1["slope_mid"]["continuum"],
            chs1["slope_mid"]["root"],
            chs1["curv_mid"]["continuum"],
            d_drop55_1h / (np.sqrt(55.0) * atr_1h + 1e-8),
        ]
    )
    x_aug_1h = np.hstack([x_odd_1h, x_odd_1h * h1_vol_z.reshape(-1, 1)])
    h1_horizon = 55
    y_1h = np.full(len(lc_1h), np.nan, dtype=float)
    y_1h[: len(lc_1h) - h1_horizon] = lc_1h[h1_horizon:] - lc_1h[: len(lc_1h) - h1_horizon]
    mask_1h = np.all(np.isfinite(x_aug_1h), axis=1) & np.isfinite(y_1h)
    rms_1h, w_1h = _fit_odd_ridge_params(x_aug_1h[mask_1h], y_1h[mask_1h], lam=10.0)
    idx_1h_valid = df_1h.index[mask_1h]
    assert_holdout_sealed(idx_1h_valid)

    payload_1h = {
        "schema_version": 1,
        "model_name": "Blend_1H_VolInter",
        "model_type": "MODEL_LINEAR_ODD",
        "horizon_bars": h1_horizon,
        "lambda": 10.0,
        "holdout_sealed_after": str(HOLDOUT_START),
        "train_start_utc": _iso_utc(idx_1h_valid[0]),
        "train_end_utc": _iso_utc(idx_1h_valid[-1]),
        "n_samples": int(np.sum(mask_1h)),
        "features": [
            "pos_continuum",
            "slope_mid_continuum",
            "slope_mid_root",
            "curv_mid_continuum",
            "n55_d_dropout_norm",
            "pos_continuum_x_vol_z",
            "slope_mid_continuum_x_vol_z",
            "slope_mid_root_x_vol_z",
            "curv_mid_continuum_x_vol_z",
            "n55_d_dropout_norm_x_vol_z",
        ],
        "intercept": 0.0,
        "mu": [0.0] * 10,
        "scale": _assert_finite_list(rms_1h, "1h_scale"),
        "w": _assert_finite_list(w_1h, "1h_w"),
    }
    (OUT_DIR / "weights_1h_volinter.json").write_text(json.dumps(payload_1h, indent=2) + "\n", encoding="utf-8")

    # --- 3. 1M 19f Hold Probability Model (MODEL_LOGREG, 19 features) ---
    # Strictly causal 4H expanding SA score so event extraction & 4H feature remain leak-free
    h4_sa_causal = _causal_expanding_odd_ridge_scores(
        x_odd_4h,
        lc_4h,
        horizon=21,
        purge=42,
        min_train=720,
        refit_step=540,
        fallback_col=chs4["slope_mid"]["continuum"],
        lam=10.0,
    )
    lh_4h = np.log(df_4h["high"].to_numpy(dtype=float))
    ll_4h = np.log(df_4h["low"].to_numpy(dtype=float))
    sma55_4h = pd.Series(lc_4h).rolling(55, min_periods=55).mean().to_numpy(dtype=float)
    pers_sma_chg = (sma55_4h - pd.Series(sma55_4h).shift(13).to_numpy(dtype=float)) / (13.0 * atr_4h + 1e-8)
    l_swing_up = pd.Series(lh_4h).rolling(13, min_periods=13).max().to_numpy(dtype=float)
    l_swing_dn = pd.Series(ll_4h).rolling(13, min_periods=13).min().to_numpy(dtype=float)

    cand_dir_4h = np.zeros(len(df_4h), dtype=int)
    l_rev_4h = np.full(len(df_4h), np.nan, dtype=float)
    ok_lv = np.isfinite(pers_sma_chg) & np.isfinite(l_swing_up) & np.isfinite(l_swing_dn) & np.isfinite(atr_4h)
    long_m = ok_lv & (pers_sma_chg < 0.0) & (lc_4h < l_swing_up)
    short_m = ok_lv & (pers_sma_chg > 0.0) & (lc_4h > l_swing_dn)
    cand_dir_4h[long_m] = 1
    cand_dir_4h[short_m] = -1
    l_rev_4h[long_m] = l_swing_up[long_m]
    l_rev_4h[short_m] = l_swing_dn[short_m]

    ts_4h_open = to_unix_sec(pd.DatetimeIndex(df_4h.index))
    ts_4h_close = ts_4h_open + 14400
    ts_1h_open = to_unix_sec(pd.DatetimeIndex(df_1h.index))
    ts_1h_close = ts_1h_open + 3600
    ts_1m_sec = to_unix_sec(pd.DatetimeIndex(df_1m.index))

    lo_1m = np.log(df_1m["open"].to_numpy(dtype=float))
    lh_1m = np.log(df_1m["high"].to_numpy(dtype=float))
    ll_1m = np.log(df_1m["low"].to_numpy(dtype=float))
    lc_1m = np.log(df_1m["close"].to_numpy(dtype=float))
    atr20_1m = calc_log_atr(lh_1m, ll_1m, lc_1m, period=20)
    n1 = len(ts_1m_sec)

    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    ts_events: list[pd.Timestamp] = []
    next_free_sec = 0

    for t in range(70, len(df_4h) - 2):
        t_close_sec = int(ts_4h_close[t])
        if t_close_sec < next_free_sec:
            continue
        d_val = int(cand_dir_4h[t])
        if d_val == 0:
            continue
        sa_v = float(h4_sa_causal[t])
        if not np.isfinite(sa_v) or (float(d_val) * sa_v <= 0.0):
            continue

        i0 = int(np.searchsorted(ts_1m_sec, t_close_sec, side="left"))
        i_brk_lim = int(np.searchsorted(ts_1m_sec, t_close_sec + 86400, side="left"))
        if i0 >= n1 or i_brk_lim <= i0:
            continue

        res_tr = simulate_trail_retrace_1m(
            lh_1m,
            ll_1m,
            lo_1m,
            float(l_rev_4h[t]),
            float(atr_4h[t]),
            d_val,
            0.75,
            0.50,
            i0,
            i_brk_lim,
            max_ret_bars=1440,
        )
        if not res_tr.get("filled", False):
            continue

        u_fill = int(res_tr["u_fill"])
        j_brk = int(res_tr["j_brk"])
        t_touch_sec = int(ts_1m_sec[u_fill])
        h1_fill = int(np.searchsorted(ts_1h_close, t_touch_sec, side="right")) - 1
        if h1_fill < 0:
            continue

        # Require full 24h evaluation window strictly within < 2026-04-01
        u_24h = int(np.searchsorted(ts_1m_sec, t_touch_sec + 86400, side="left"))
        if u_24h <= u_fill + 1 or u_24h >= n1:
            next_free_sec = t_touch_sec + 14400
            continue

        l_rev_v = float(l_rev_4h[t])
        held = (
            float(np.min(ll_1m[u_fill + 1 : u_24h])) > l_rev_v
            if d_val == 1
            else float(np.max(lh_1m[u_fill + 1 : u_24h])) < l_rev_v
        )
        x19 = _extract_19f_exact(
            lo_1m,
            lh_1m,
            ll_1m,
            lc_1m,
            atr20_1m,
            u_fill=u_fill,
            j_brk=j_brk,
            d_val=d_val,
            l_rev=l_rev_v,
            atr4=float(atr_4h[t]),
            h4_sa_v=sa_v,
            h4_pos_cont=float(chs4["pos"]["continuum"][t]),
            h4_width_root=float(chs4["width_norm"]["root"][t]),
            h4_d_drop55=float(d_drop55_4h[t]),
            h1_vol_z_v=float(h1_vol_z[h1_fill]),
        )
        if x19 is not None:
            x_rows.append(x19)
            y_rows.append(1.0 if held else 0.0)
            ts_events.append(pd.Timestamp(df_1m.index[u_fill]))
        next_free_sec = t_touch_sec + 14400  # 240-min decluster cooldown parity

    assert len(x_rows) >= 100, f"Insufficient 1M touch events for 19f fit: {len(x_rows)}"
    x_1m = np.vstack(x_rows)
    y_1m = np.asarray(y_rows, dtype=float)
    assert_holdout_sealed(pd.DatetimeIndex(ts_events))
    mu_1m, sd_1m, w_1m, b_1m = _fit_logreg_even_params(x_1m, y_1m, l2=15.0, max_iter=300)

    payload_1m = {
        "schema_version": 1,
        "model_name": "HoldProb_1M_19f",
        "model_type": "MODEL_LOGREG",
        "l2": 15.0,
        "holdout_sealed_after": str(HOLDOUT_START),
        "train_start_utc": _iso_utc(ts_events[0]),
        "train_end_utc": _iso_utc(ts_events[-1]),
        "n_events": int(len(x_rows)),
        "hold_rate": float(np.mean(y_1m)),
        "features": [
            "vel5",
            "vel13",
            "decel",
            "wick1",
            "wick3",
            "stoch13",
            "stoch34",
            "stoch_v13",
            "do_margin34",
            "do_margin89",
            "bb_width34",
            "bb_exp34",
            "pullback_log_mins",
            "pre_fill_impulse",
            "h4_sa_aligned",
            "h4_pos_aligned",
            "h4_width_root",
            "h4_n55_dropout_aligned",
            "h1_vol_z",
        ],
        "intercept": float(b_1m),
        "mu": _assert_finite_list(mu_1m, "1m_mu"),
        "scale": _assert_finite_list(sd_1m, "1m_scale"),
        "w": _assert_finite_list(w_1m, "1m_w"),
    }
    (OUT_DIR / "weights_1m_19f.json").write_text(json.dumps(payload_1m, indent=2) + "\n", encoding="utf-8")

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "holdout_sealed_after": str(HOLDOUT_START),
        "weights_4h_fs5": {
            "n_samples": payload_4h["n_samples"],
            "train_end_utc": payload_4h["train_end_utc"],
        },
        "weights_1h_volinter": {
            "n_samples": payload_1h["n_samples"],
            "train_end_utc": payload_1h["train_end_utc"],
        },
        "weights_1m_19f": {
            "n_events": payload_1m["n_events"],
            "hold_rate": round(payload_1m["hold_rate"], 4),
            "train_end_utc": payload_1m["train_end_utc"],
        },
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    export_all_weights()
