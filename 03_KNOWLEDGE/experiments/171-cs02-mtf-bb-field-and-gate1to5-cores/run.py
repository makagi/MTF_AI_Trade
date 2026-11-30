#!/usr/bin/env python3
"""CS-02 (#171): Gate 1-5 Core Evolution & 8-Scale Log-Symmetric MTF BB Field Archive.

Self-contained experiment script compliant with SPEC-EVAL-001 v1.0.0:
  - Purged Walk-Forward Development Universe: 2020-01-01 .. 2026-03-31 (6 blocks)
  - Final Holdout (>= 2026-04-01 00:00Z): 100% SEALED via `assert_holdout_sealed`
  - Pre-registered trials: N_trials = 11 new log-symmetric candidates + 4 anchors
  - Uses `src.mtf_bb_field` (timeframe-agnostic, two-pass centered, strictly causal)
  - Additive uncompounded accounting (`compounding=false`, 40bps std / 60bps stress)
  - Hard pre-result invariants: causality (`0.00e+00`), exact dual log-symmetry, 1m MTM align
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
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
DATA_DIR = REPO_ROOT.parent / "Data"
PLOTS_DIR = EXP_DIR / "plots"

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
from src.data_loader import load_ohlcv
from src.mtf_bb_field import (
    DEFAULT_MTF_BB_SCALES,
    calc_log_atr,
    compute_entry_vol_weight,
    compute_mtf_bb_field_tensor,
    invert_ohlc_log_dual,
)

FEE_40 = float(STANDARD_FRICTION_COST)
FEE_60 = float(STRESS_FRICTION_COST)
HOLDOUT_TS = pd.Timestamp(HOLDOUT_START, tz="UTC")
VAL_MONTHS = [
    "202505", "202506", "202507", "202508", "202509", "202510",
    "202511", "202512", "202601", "202602", "202603",
]

MTF_SCALES: tuple[int, ...] = DEFAULT_MTF_BB_SCALES
CORE_BB_SCALES: tuple[int, ...] = (13, 21, 34, 55, 89)
EXP_BB_SCALES: tuple[int, ...] = (13, 21, 34, 55)


def assert_holdout_sealed(index: pd.DatetimeIndex) -> None:
    """Enforce zero access to Final Holdout (>= HOLDOUT_START) timestamps."""
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    if len(idx) > 0 and bool((idx >= HOLDOUT_TS).any()):
        max_ts = idx.max()
        raise ValueError(
            f"FINAL HOLDOUT VIOLATION: timestamp {max_ts} >= {HOLDOUT_TS} detected."
        )


def to_unix_sec(idx: pd.DatetimeIndex) -> np.ndarray:
    """Convert UTC DatetimeIndex to int64 Unix seconds."""
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    dt_idx = pd.DatetimeIndex(idx)
    if dt_idx.tz is None:
        dt_idx = dt_idx.tz_localize("UTC")
    else:
        dt_idx = dt_idx.tz_convert("UTC")
    return ((dt_idx - epoch) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64, copy=True)


# ==============================================================================
# SECTION 1: STRICT HOLDOUT-SEALED DATA LOADER & RESAMPLING
# ==============================================================================

def load_sealed_wf_universe() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load BTCUSD 1h & 1m strictly across WF_DEV_START..WF_DEV_END (< HOLDOUT_START)."""
    t0 = time.time()
    df_1h = load_ohlcv("BTCUSD", "1h", include_holdout=False)
    df_1h = (
        df_1h.loc[f"{WF_DEV_START} 00:00:00+00:00":f"{WF_DEV_END} 23:59:59+00:00", ["open", "high", "low", "close"]]
        .astype(float)
        .copy()
    )
    assert_holdout_sealed(df_1h.index)
    assert len(df_1h) == 54767, f"Unexpected 1h len: {len(df_1h)}"
    assert df_1h.index.is_monotonic_increasing and not df_1h.index.duplicated().any()
    assert not df_1h.isna().any().any()

    pq_path = DATA_DIR / "processed" / "BTCUSD_1m_discovery.parquet"
    df_pq = pd.read_parquet(pq_path)
    df_pq.index = pd.DatetimeIndex(df_pq.index)
    df_pq.index = df_pq.index.tz_localize("UTC") if df_pq.index.tz is None else df_pq.index.tz_convert("UTC")
    df_pq = df_pq[["open", "high", "low", "close"]].astype(float)

    parts = [df_pq]
    val_start_ts = pd.Timestamp("2025-05-01 00:00:00+00:00")
    for ym in VAL_MONTHS:
        fp = DATA_DIR / "BTCUSD_1m" / f"BTCUSD_OHLC_{ym}.csv"
        assert fp.exists(), f"Missing 1m file: {fp}"
        tmp = pd.read_csv(fp)
        tmp["datetime"] = pd.to_datetime(tmp["DateTime"], format="%Y.%m.%d %H:%M:%S", utc=True)
        tmp = tmp.set_index("datetime")[["open", "high", "low", "close"]].astype(float)
        assert (tmp.index >= val_start_ts).all() and (tmp.index < HOLDOUT_TS).all()
        parts.append(tmp)

    df_1m = pd.concat(parts)
    df_1m.index = pd.DatetimeIndex(df_1m.index, tz="UTC")
    df_1m.index.name = "datetime"
    df_1m.sort_index(inplace=True)
    df_1m = df_1m[~df_1m.index.duplicated(keep="last")]
    df_1m = df_1m.loc[f"{WF_DEV_START} 00:00:00+00:00":f"{WF_DEV_END} 23:59:59+00:00"].copy()
    assert_holdout_sealed(df_1m.index)
    assert len(df_1m) == 3284343, f"Unexpected 1m len: {len(df_1m)}"
    assert df_1m.index.is_monotonic_increasing and not df_1m.index.duplicated().any()
    assert not df_1m.isna().any().any()

    print(
        f"[Holdout Seal OK < {HOLDOUT_START}] 1H={len(df_1h)} ({df_1h.index[0]} .. {df_1h.index[-1]}) | "
        f"1M={len(df_1m)} ({df_1m.index[0]} .. {df_1m.index[-1]}) in {time.time() - t0:.1f}s"
    )
    return df_1h, df_1m


def resample_1d(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Resample 1h OHLC into strictly causal daily bars (`label='left'`, `closed='left'`)."""
    df_1d = (
        df_1h.resample("1D", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    assert_holdout_sealed(df_1d.index)
    return df_1d


# ==============================================================================
# SECTION 2: EXECUTION PRIMITIVES & STRATEGY SIMULATORS (4 ANCHORS + 11 CS-02)
# ==============================================================================

def _make_trade(
    t0_sec: int,
    ent_sec: int,
    ex_sec: int,
    side: int,
    p_ent: float,
    p_ex: float,
    weight: float = 1.0,
    reason: str = "rule",
) -> dict[str, Any]:
    """Create standardized closed-trade record with additive 40bps/60bps net returns."""
    raw_ret = ((p_ex - p_ent) / p_ent) if side == 1 else ((p_ent - p_ex) / p_ent)
    return {
        "t0_sec": int(t0_sec),
        "entry_sec": int(ent_sec),
        "exit_sec": int(ex_sec),
        "side": "long" if side == 1 else "short",
        "p_ent": float(p_ent),
        "p_ex": float(p_ex),
        "weight": float(weight),
        "gross_ret": float(raw_ret),
        "net_ret_40": float(raw_ret - FEE_40) * float(weight),
        "net_ret_60": float(raw_ret - FEE_60) * float(weight),
        "reason": reason,
    }


def _scan_1m_chandelier_bar(
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    start_sec: int,
    end_sec: int,
    pos: int,
    ext_log: float,
    k_trail: float,
    entry_atr: float,
) -> tuple[bool, int, float, float]:
    """Causal 1m intra-bar log-ATR Chandelier scan over `[start_sec, end_sec)`."""
    i0 = int(np.searchsorted(ts_1m_sec, start_sec, side="left"))
    i1 = int(np.searchsorted(ts_1m_sec, end_sec, side="left"))
    for m in range(i0, i1):
        if pos == 1:
            stp_log = ext_log - float(k_trail) * entry_atr
            if ll_1m[m] <= stp_log:
                fill_px = min(float(o_1m[m]), float(np.exp(stp_log)))
                return True, int(ts_1m_sec[m]) + 60, fill_px, ext_log
            if lh_1m[m] > ext_log:
                ext_log = float(lh_1m[m])
        else:
            stp_log = ext_log + float(k_trail) * entry_atr
            if lh_1m[m] >= stp_log:
                fill_px = max(float(o_1m[m]), float(np.exp(stp_log)))
                return True, int(ts_1m_sec[m]) + 60, fill_px, ext_log
            if ll_1m[m] < ext_log:
                ext_log = float(ll_1m[m])
    return False, -1, 0.0, ext_log


def sim_bm1_donchian(df_1d: pd.DataFrame, n_in: int = 55, n_out: int = 20) -> list[dict[str, Any]]:
    """Anchor BM1: Canonical Daily Donchian (55/20) in raw price space."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    hi_in = df_1d["high"].rolling(n_in).max().shift(1).to_numpy(dtype=float)
    lo_in = df_1d["low"].rolling(n_in).min().shift(1).to_numpy(dtype=float)
    lo_out = df_1d["low"].rolling(n_out).min().shift(1).to_numpy(dtype=float)
    hi_out = df_1d["high"].rolling(n_out).max().shift(1).to_numpy(dtype=float)
    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))

    trades: list[dict[str, Any]] = []
    pos = 0
    p_ent = 0.0
    ent_sec = 0
    t0_sec = 0
    for t in range(max(n_in, n_out) + 1, len(df_1d) - 1):
        px = float(o[t + 1])
        next_open_sec = int(ts_sec[t + 1])
        if pos == 1:
            ex = np.isfinite(lo_out[t]) and c[t] < lo_out[t]
            fl = np.isfinite(lo_in[t]) and c[t] < lo_in[t]
            if ex or fl:
                trades.append(_make_trade(t0_sec, ent_sec, next_open_sec, 1, p_ent, px, reason="donch_flip" if fl else "donch_out"))
                pos = 0
                if fl:
                    pos = -1; p_ent = px; ent_sec = next_open_sec; t0_sec = int(ts_sec[t])
                continue
        elif pos == -1:
            ex = np.isfinite(hi_out[t]) and c[t] > hi_out[t]
            fl = np.isfinite(hi_in[t]) and c[t] > hi_in[t]
            if ex or fl:
                trades.append(_make_trade(t0_sec, ent_sec, next_open_sec, -1, p_ent, px, reason="donch_flip" if fl else "donch_out"))
                pos = 0
                if fl:
                    pos = 1; p_ent = px; ent_sec = next_open_sec; t0_sec = int(ts_sec[t])
                continue
        if pos == 0:
            if np.isfinite(hi_in[t]) and c[t] > hi_in[t]:
                pos = 1; p_ent = px; ent_sec = next_open_sec; t0_sec = int(ts_sec[t])
            elif np.isfinite(lo_in[t]) and c[t] < lo_in[t]:
                pos = -1; p_ent = px; ent_sec = next_open_sec; t0_sec = int(ts_sec[t])
    if pos != 0:
        trades.append(_make_trade(t0_sec, ent_sec, int(ts_sec[-1]) + 86400, pos, p_ent, float(c[-1]), reason="eod_flat"))
    return trades


def sim_bm2_sma_cross(df_1d: pd.DataFrame, n_fast: int = 20, n_slow: int = 50) -> list[dict[str, Any]]:
    """Anchor BM2: Canonical Daily SMA (20/50) Crossover."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    f = df_1d["close"].rolling(n_fast).mean().to_numpy(dtype=float)
    s = df_1d["close"].rolling(n_slow).mean().to_numpy(dtype=float)
    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))

    trades: list[dict[str, Any]] = []
    pos = 0
    p_ent = 0.0
    ent_sec = 0
    t0_sec = 0
    for t in range(n_slow, len(df_1d) - 1):
        want = 1 if f[t] > s[t] else (-1 if f[t] < s[t] else 0)
        if want != pos:
            px = float(o[t + 1])
            next_open_sec = int(ts_sec[t + 1])
            if pos != 0:
                trades.append(_make_trade(t0_sec, ent_sec, next_open_sec, pos, p_ent, px, reason="sma_flip"))
                pos = 0
            if want != 0:
                pos = want; p_ent = px; ent_sec = next_open_sec; t0_sec = int(ts_sec[t])
    if pos != 0:
        trades.append(_make_trade(t0_sec, ent_sec, int(ts_sec[-1]) + 86400, pos, p_ent, float(c[-1]), reason="eod_flat"))
    return trades


def sim_family_e_tsmom(df_1d: pd.DataFrame) -> list[dict[str, Any]]:
    """Anchor RC_E1: Equal-weight 3-horizon (21/55/89d) TSMOM continuous rebalancer."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    lc = np.log(c)
    s_lc = pd.Series(lc)
    signs = [np.sign(lc - s_lc.shift(h).to_numpy(dtype=float)) for h in (21, 55, 89)]
    mat = np.column_stack(signs)
    valid = np.all(np.isfinite(mat), axis=1)
    score = np.where(valid, np.mean(mat, axis=1), np.nan)
    ann_vol = (s_lc.diff().rolling(20, min_periods=20).std() * np.sqrt(365.0)).to_numpy(dtype=float)
    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))

    segments: list[dict[str, Any]] = []
    sw_cur = 0.0
    score_prev = np.nan
    p_ent = 0.0
    ent_sec = 0
    t0_sec = 0
    pending_40 = 0.0
    pending_60 = 0.0

    for t in range(90, len(df_1d) - 1):
        sc_t = score[t]
        if not np.isfinite(sc_t) or not np.isfinite(ann_vol[t]):
            continue
        sw_tgt = float(sc_t)
        if not np.isfinite(score_prev) or abs(sc_t - score_prev) > 1e-9:
            px = float(o[t + 1])
            next_open = int(ts_sec[t + 1])
            turnover = abs(sw_tgt - sw_cur)
            if abs(sw_cur) > 1e-12:
                side_i = 1 if sw_cur > 0 else -1
                w_abs = abs(sw_cur)
                raw_r = ((px - p_ent) / p_ent) if side_i == 1 else ((p_ent - px) / p_ent)
                segments.append({
                    "t0_sec": t0_sec,
                    "entry_sec": ent_sec,
                    "exit_sec": next_open,
                    "side": "long" if side_i == 1 else "short",
                    "p_ent": p_ent,
                    "p_ex": px,
                    "weight": w_abs,
                    "gross_ret": float(raw_r),
                    "net_ret_40": float(w_abs * raw_r - (pending_40 + turnover * FEE_40 / 2.0)),
                    "net_ret_60": float(w_abs * raw_r - (pending_60 + turnover * FEE_60 / 2.0)),
                    "reason": "tsmom_rebal",
                })
                pending_40 = 0.0
                pending_60 = 0.0
            else:
                pending_40 = turnover * (FEE_40 / 2.0)
                pending_60 = turnover * (FEE_60 / 2.0)
            sw_cur = sw_tgt
            score_prev = sc_t
            p_ent = px
            ent_sec = next_open
            t0_sec = int(ts_sec[t])

    if abs(sw_cur) > 1e-12:
        side_i = 1 if sw_cur > 0 else -1
        w_abs = abs(sw_cur)
        raw_r = ((float(c[-1]) - p_ent) / p_ent) if side_i == 1 else ((p_ent - float(c[-1])) / p_ent)
        segments.append({
            "t0_sec": t0_sec,
            "entry_sec": ent_sec,
            "exit_sec": int(ts_sec[-1]) + 86400,
            "side": "long" if side_i == 1 else "short",
            "p_ent": p_ent,
            "p_ex": float(c[-1]),
            "weight": w_abs,
            "gross_ret": float(raw_r),
            "net_ret_40": float(w_abs * raw_r - (pending_40 + w_abs * FEE_40 / 2.0)),
            "net_ret_60": float(w_abs * raw_r - (pending_60 + w_abs * FEE_60 / 2.0)),
            "reason": "eod_flat",
        })
    return segments


def sim_cs2_donch_log(
    df_1d: pd.DataFrame,
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    n_in: int = 55,
    n_out: int | None = None,
    k_trail: float | None = None,
    vol_norm: bool = False,
) -> list[dict[str, Any]]:
    """Axis 1 simulator: Daily log-Donch(n_in) + D20 cross and/or 1m Chandelier + optional VolNorm."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    lh = np.log(df_1d["high"].to_numpy(dtype=float))
    ll = np.log(df_1d["low"].to_numpy(dtype=float))
    lc = np.log(c)
    atr20 = calc_log_atr(lh, ll, lc, 20)
    w_vol = compute_entry_vol_weight(lc) if vol_norm else np.ones(len(lc), dtype=float)

    hi_in = pd.Series(lh).rolling(n_in).max().shift(1).to_numpy(dtype=float)
    lo_in = pd.Series(ll).rolling(n_in).min().shift(1).to_numpy(dtype=float)
    hi_out = pd.Series(lh).rolling(n_out).max().shift(1).to_numpy(dtype=float) if n_out else None
    lo_out = pd.Series(ll).rolling(n_out).min().shift(1).to_numpy(dtype=float) if n_out else None
    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))

    trades: list[dict[str, Any]] = []
    pos = 0
    p_ent = 0.0
    ent_sec = 0
    t0_sec = 0
    ent_w = 1.0
    entry_atr = 0.0
    ext_log = 0.0
    start_t = max(n_in, n_out or 0, 20) + 1

    for t in range(start_t, len(df_1d) - 1):
        cur_day_start = int(ts_sec[t])
        cur_day_end = cur_day_start + 86400

        if pos != 0 and k_trail is not None:
            stopped, ex_s, fill_px, ext_log = _scan_1m_chandelier_bar(
                ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, cur_day_start), cur_day_end, pos, ext_log, k_trail, entry_atr
            )
            if stopped:
                trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_chand"))
                pos = 0

        if pos != 0 and n_out is not None:
            px_next = float(o[t + 1])
            next_open = int(ts_sec[t + 1])
            if pos == 1:
                assert lo_out is not None
                ex = np.isfinite(lo_out[t]) and lc[t] < lo_out[t]
                fl = np.isfinite(lo_in[t]) and lc[t] < lo_in[t]
                if ex or fl:
                    trades.append(_make_trade(t0_sec, ent_sec, next_open, 1, p_ent, px_next, weight=ent_w, reason="donch_flip" if fl else "donch_out"))
                    pos = 0
                    if fl and np.isfinite(w_vol[t]) and np.isfinite(atr20[t]):
                        pos = -1; p_ent = px_next; ent_sec = next_open; t0_sec = cur_day_start
                        ent_w = float(w_vol[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(p_ent))
                    continue
            elif pos == -1:
                assert hi_out is not None
                ex = np.isfinite(hi_out[t]) and lc[t] > hi_out[t]
                fl = np.isfinite(hi_in[t]) and lc[t] > hi_in[t]
                if ex or fl:
                    trades.append(_make_trade(t0_sec, ent_sec, next_open, -1, p_ent, px_next, weight=ent_w, reason="donch_flip" if fl else "donch_out"))
                    pos = 0
                    if fl and np.isfinite(w_vol[t]) and np.isfinite(atr20[t]):
                        pos = 1; p_ent = px_next; ent_sec = next_open; t0_sec = cur_day_start
                        ent_w = float(w_vol[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(p_ent))
                    continue

        if pos == 0 and np.isfinite(atr20[t]) and np.isfinite(w_vol[t]):
            sig = 0
            if np.isfinite(hi_in[t]) and lc[t] > hi_in[t]:
                sig = 1
            elif np.isfinite(lo_in[t]) and lc[t] < lo_in[t]:
                sig = -1
            if sig != 0:
                pos = sig
                ent_sec = int(ts_sec[t + 1])
                t0_sec = cur_day_start
                p_ent = float(o[t + 1])
                ent_w = float(w_vol[t])
                entry_atr = float(atr20[t])
                ext_log = float(np.log(p_ent))

    if pos != 0:
        last_start = int(ts_sec[-1])
        last_end = last_start + 86400
        stopped = False
        if k_trail is not None:
            stopped, ex_s, fill_px, _ = _scan_1m_chandelier_bar(
                ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, last_start), last_end, pos, ext_log, k_trail, entry_atr
            )
            if stopped:
                trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_chand"))
                pos = 0
        if not stopped and pos != 0:
            trades.append(_make_trade(t0_sec, ent_sec, last_end, pos, p_ent, float(c[-1]), weight=ent_w, reason="eod_flat"))

    return trades


def sim_cs2_consensus_hysteresis(
    df_1d: pd.DataFrame,
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    mode: str,
    vol_norm: bool = False,
    k_trail: float | None = None,
) -> list[dict[str, Any]]:
    """Axis 2 simulator: TSMOM [21,55,89] Deadzone or Fib5 SMA Consensus [13..89]."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    lh = np.log(df_1d["high"].to_numpy(dtype=float))
    ll = np.log(df_1d["low"].to_numpy(dtype=float))
    lc = np.log(c)
    s_lc = pd.Series(lc)
    atr20 = calc_log_atr(lh, ll, lc, 20)
    w_vol = compute_entry_vol_weight(lc) if vol_norm else np.ones(len(lc), dtype=float)

    if mode == "tsmom":
        mats = [np.sign(lc - s_lc.shift(h).to_numpy(dtype=float)) for h in (21, 55, 89)]
    elif mode == "fib5_sma":
        mats = [
            np.where(
                np.isfinite(ma := s_lc.rolling(sc, min_periods=sc).mean().to_numpy(dtype=float)),
                np.sign(lc - ma),
                np.nan,
            )
            for sc in (13, 21, 34, 55, 89)
        ]
    else:
        raise ValueError(mode)

    mat = np.column_stack(mats)
    valid = np.all(np.isfinite(mat), axis=1)
    score = np.where(valid, np.mean(mat, axis=1), np.nan)
    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))

    trades: list[dict[str, Any]] = []
    pos = 0
    p_ent = 0.0
    ent_sec = 0
    t0_sec = 0
    ent_w = 1.0
    entry_atr = 0.0
    ext_log = 0.0

    for t in range(90, len(df_1d) - 1):
        cur_day_start = int(ts_sec[t])
        cur_day_end = cur_day_start + 86400

        if pos != 0 and k_trail is not None:
            stopped, ex_s, fill_px, ext_log = _scan_1m_chandelier_bar(
                ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, cur_day_start), cur_day_end, pos, ext_log, k_trail, entry_atr
            )
            if stopped:
                trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_chand"))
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
        if k_trail is not None:
            stopped, ex_s, fill_px, _ = _scan_1m_chandelier_bar(
                ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, last_start), last_end, pos, ext_log, k_trail, entry_atr
            )
            if stopped:
                trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_chand"))
                pos = 0
        if not stopped and pos != 0:
            trades.append(_make_trade(t0_sec, ent_sec, last_end, pos, p_ent, float(c[-1]), weight=ent_w, reason="eod_flat"))
    return trades


def sim_cs2_mtf_bb_field_core(
    df_1d: pd.DataFrame,
    tensor: dict[str, Any],
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    lh_1m: np.ndarray,
    ll_1m: np.ndarray,
    vol_norm: bool = False,
    k_trail: float = 4.5,
) -> list[dict[str, Any]]:
    """Axis 3 Pure MTF BB Field Core (<= 3 structural conditions, exact log-symmetric)."""
    o = df_1d["open"].to_numpy(dtype=float)
    c = df_1d["close"].to_numpy(dtype=float)
    lc = tensor["lc"]
    atr20 = tensor["atr20"]
    w_vol = compute_entry_vol_weight(lc) if vol_norm else np.ones(len(lc), dtype=float)
    scales = tensor["scales"]

    pos_mat = np.column_stack([scales[k]["pos"] for k in CORE_BB_SCALES])
    slope_mat = np.column_stack([scales[k]["slope_mid"] for k in CORE_BB_SCALES])
    exp_mat = np.column_stack([scales[k]["exp_rate"] for k in EXP_BB_SCALES])

    valid_f = (
        np.all(np.isfinite(pos_mat), axis=1)
        & np.all(np.isfinite(slope_mat), axis=1)
        & np.all(np.isfinite(exp_mat), axis=1)
        & np.isfinite(atr20)
    )
    pos_m = np.where(valid_f, np.mean(pos_mat, axis=1), np.nan)
    slope_m = np.where(valid_f, np.mean(slope_mat, axis=1), np.nan)
    exp_m = np.where(valid_f, np.mean(exp_mat, axis=1), np.nan)
    ts_sec = to_unix_sec(pd.DatetimeIndex(df_1d.index))

    trades: list[dict[str, Any]] = []
    pos = 0
    p_ent = 0.0
    ent_sec = 0
    t0_sec = 0
    ent_w = 1.0
    entry_atr = 0.0
    ext_log = 0.0

    for t in range(1, len(df_1d) - 1):
        cur_day_start = int(ts_sec[t])
        cur_day_end = cur_day_start + 86400

        if pos != 0:
            stopped, ex_s, fill_px, ext_log = _scan_1m_chandelier_bar(
                ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, cur_day_start), cur_day_end, pos, ext_log, k_trail, entry_atr
            )
            if stopped:
                trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_chand"))
                pos = 0

        if not valid_f[t] or not np.isfinite(w_vol[t]):
            continue

        pm = float(pos_m[t])
        sm = float(slope_m[t])
        em = float(exp_m[t])
        px = float(o[t + 1])
        next_open = int(ts_sec[t + 1])

        if pos == 1 and pm <= 0.0:
            trades.append(_make_trade(t0_sec, ent_sec, next_open, 1, p_ent, px, weight=ent_w, reason="bb_pos_cross"))
            pos = 0
        elif pos == -1 and pm >= 0.0:
            trades.append(_make_trade(t0_sec, ent_sec, next_open, -1, p_ent, px, weight=ent_w, reason="bb_pos_cross"))
            pos = 0

        if pos == 0:
            if (pm > 0.50) and (sm > 0.0) and (em > 0.0):
                pos = 1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                ent_w = float(w_vol[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))
            elif (pm < -0.50) and (sm < 0.0) and (em > 0.0):
                pos = -1; p_ent = px; ent_sec = next_open; t0_sec = cur_day_start
                ent_w = float(w_vol[t]); entry_atr = float(atr20[t]); ext_log = float(np.log(px))

    if pos != 0:
        last_start = int(ts_sec[-1])
        last_end = last_start + 86400
        stopped, ex_s, fill_px, _ = _scan_1m_chandelier_bar(
            ts_1m_sec, o_1m, lh_1m, ll_1m, max(ent_sec, last_start), last_end, pos, ext_log, k_trail, entry_atr
        )
        if stopped:
            trades.append(_make_trade(t0_sec, ent_sec, ex_s, pos, p_ent, fill_px, weight=ent_w, reason="1m_chand"))
        else:
            trades.append(_make_trade(t0_sec, ent_sec, last_end, pos, p_ent, float(c[-1]), weight=ent_w, reason="eod_flat"))
    return trades


def run_cs02_suite(
    df_1d: pd.DataFrame, df_1m: pd.DataFrame
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run all 4 CS-01 anchors + 11 pre-registered CS-02 candidates and MTF BB tensor."""
    ts_1m_sec = to_unix_sec(pd.DatetimeIndex(df_1m.index))
    o_1m = df_1m["open"].to_numpy(dtype=float)
    lh_1m = np.log(df_1m["high"].to_numpy(dtype=float))
    ll_1m = np.log(df_1m["low"].to_numpy(dtype=float))

    tensor = compute_mtf_bb_field_tensor(df_1d, scales=MTF_SCALES)
    res = {
        "BM1_1d_Donch_55_20": sim_bm1_donchian(df_1d, 55, 20),
        "BM2_1d_SMA_20_50": sim_bm2_sma_cross(df_1d, 20, 50),
        "RC_A1_1d_Donch55_Chand30A": sim_cs2_donch_log(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, n_in=55, n_out=None, k_trail=3.0, vol_norm=False),
        "RC_E1_1d_TSMOM_EqualWt": sim_family_e_tsmom(df_1d),
        "CS2_A1_D55_Chand45A": sim_cs2_donch_log(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, n_in=55, n_out=None, k_trail=4.5, vol_norm=False),
        "CS2_A2_D55_Chand60A": sim_cs2_donch_log(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, n_in=55, n_out=None, k_trail=6.0, vol_norm=False),
        "CS2_A3_D55_Hybrid_D20_Ch45": sim_cs2_donch_log(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, n_in=55, n_out=20, k_trail=4.5, vol_norm=False),
        "CS2_A4_VolNorm_D55_D20": sim_cs2_donch_log(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, n_in=55, n_out=20, k_trail=None, vol_norm=True),
        "CS2_A5_VolNorm_D55_Ch45": sim_cs2_donch_log(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, n_in=55, n_out=None, k_trail=4.5, vol_norm=True),
        "CS2_E3_TSMOM_Deadzone": sim_cs2_consensus_hysteresis(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, "tsmom", vol_norm=False, k_trail=None),
        "CS2_E4_TSMOM_Deadzone_VolNorm": sim_cs2_consensus_hysteresis(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, "tsmom", vol_norm=True, k_trail=None),
        "CS2_B3_Fib5_SMA_VolNorm": sim_cs2_consensus_hysteresis(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, "fib5_sma", vol_norm=True, k_trail=None),
        "CS2_B4_Fib5_SMA_Ch45": sim_cs2_consensus_hysteresis(df_1d, ts_1m_sec, o_1m, lh_1m, ll_1m, "fib5_sma", vol_norm=False, k_trail=4.5),
        "CS2_F1_MTF_BB_Field_Core": sim_cs2_mtf_bb_field_core(df_1d, tensor, ts_1m_sec, o_1m, lh_1m, ll_1m, vol_norm=False, k_trail=4.5),
        "CS2_F2_MTF_BB_Field_VolNorm": sim_cs2_mtf_bb_field_core(df_1d, tensor, ts_1m_sec, o_1m, lh_1m, ll_1m, vol_norm=True, k_trail=4.5),
    }
    return res, tensor, ts_1m_sec, o_1m, lh_1m, ll_1m


# ==============================================================================
# SECTION 3: MANDATORY PRE-RESULT CAUSALITY & DUAL LOG-SYMMETRY AUDITS
# ==============================================================================

def run_cs02_invariant_audits(df_1h: pd.DataFrame, df_1m: pd.DataFrame) -> dict[str, Any]:
    """Assert strict causality and exact dual log-symmetry on all strategies & tensor channels."""
    t0 = time.time()
    print("\n" + "=" * 110)
    print("PRE-RESULT INVARIANT AUDITS: 1) STRICT CAUSALITY  2) DUAL LOG-SYMMETRY (11 CS2 CORES + 8x10 MTF BB TENSOR)")
    print("=" * 110)

    df_1d = resample_1d(df_1h)
    base_res, base_tensor, _, _, _, _ = run_cs02_suite(df_1d, df_1m)

    t_cut_ts = pd.Timestamp("2024-06-01 00:00:00+00:00")
    t_cut_sec = int((t_cut_ts - pd.Timestamp("1970-01-01 00:00:00+00:00")).total_seconds())
    df_1h_pert = df_1h.copy()
    df_1h_pert.loc[df_1h_pert.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1m_pert = df_1m.copy()
    df_1m_pert.loc[df_1m_pert.index >= t_cut_ts, ["open", "high", "low", "close"]] *= 1.45
    df_1d_p = resample_1d(df_1h_pert)
    pert_res, pert_tensor, _, _, _, _ = run_cs02_suite(df_1d_p, df_1m_pert)

    max_strat_causality_diff = 0.0
    for name in base_res:
        pre_a = [t for t in base_res[name] if t["exit_sec"] < t_cut_sec]
        pre_b = [t for t in pert_res[name] if t["exit_sec"] < t_cut_sec]
        assert len(pre_a) == len(pre_b), f"Causality count mismatch on {name}: {len(pre_a)} vs {len(pre_b)}"
        for ta, tb in zip(pre_a, pre_b):
            assert ta["t0_sec"] == tb["t0_sec"] and ta["entry_sec"] == tb["entry_sec"] and ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] == tb["side"]
            diff = max(
                abs(ta["net_ret_40"] - tb["net_ret_40"]),
                abs(ta["weight"] - tb["weight"]),
                abs(ta["p_ent"] - tb["p_ent"]),
            )
            max_strat_causality_diff = max(max_strat_causality_diff, diff)
            assert diff == 0.0, f"Causality leak in {name}: {diff}"

    pre_mask = np.asarray(df_1d.index < t_cut_ts)
    bb_channels = ("width_raw", "width_norm", "sq_pct", "exp_rate", "pos", "slope_mid", "slope_up", "slope_lo", "curv_mid", "mode")
    max_bb_causality_diff = 0.0
    for k in MTF_SCALES:
        for ch in bb_channels:
            a = base_tensor["scales"][k][ch][pre_mask]
            b = pert_tensor["scales"][k][ch][pre_mask]
            assert np.array_equal(np.isfinite(a), np.isfinite(b)), f"BB NaN mismatch on k={k} {ch}"
            fin = np.isfinite(a)
            if np.any(fin):
                d = float(np.max(np.abs(a[fin] - b[fin])))
                max_bb_causality_diff = max(max_bb_causality_diff, d)
                assert d == 0.0, f"BB causality leak on k={k} {ch}: {d}"

    p0_anchor = float(df_1h["close"].iloc[0])
    df_1h_inv = invert_ohlc_log_dual(df_1h, p0=p0_anchor)
    df_1m_inv = invert_ohlc_log_dual(df_1m, p0=p0_anchor)
    df_1d_inv = resample_1d(df_1h_inv)
    inv_res, inv_tensor, _, _, _, _ = run_cs02_suite(df_1d_inv, df_1m_inv)

    cs2_names = [k for k in base_res if k.startswith("CS2_")]
    strat_sym: dict[str, Any] = {}
    for name in cs2_names:
        ta_list = base_res[name]
        tb_list = inv_res[name]
        assert len(ta_list) == len(tb_list), f"DualSym trade count mismatch on {name}: {len(ta_list)} vs {len(tb_list)}"
        max_w_diff = 0.0
        for ta, tb in zip(ta_list, tb_list):
            assert ta["t0_sec"] == tb["t0_sec"], f"DualSym t0 mismatch on {name}"
            assert ta["entry_sec"] == tb["entry_sec"], f"DualSym entry mismatch on {name}"
            assert ta["exit_sec"] == tb["exit_sec"], f"DualSym exit mismatch on {name}"
            assert ta["side"] != tb["side"], f"DualSym side failed to invert on {name}"
            dw = abs(ta["weight"] - tb["weight"])
            max_w_diff = max(max_w_diff, dw)
            assert dw < 1e-10, f"DualSym weight mismatch on {name}: {dw}"
        strat_sym[name] = {"n": len(ta_list), "max_weight_diff": float(round(max_w_diff, 14)), "exact_flip": True}

    even_chs = ("width_raw", "width_norm", "sq_pct", "exp_rate")
    odd_chs = ("pos", "slope_mid", "curv_mid")
    max_even_err = 0.0
    max_odd_err = 0.0
    max_up_lo_err = 0.0
    mode_mismatches = 0
    for k in MTF_SCALES:
        sa = base_tensor["scales"][k]
        sb = inv_tensor["scales"][k]
        for ch in even_chs:
            fin = np.isfinite(sa[ch]) & np.isfinite(sb[ch])
            assert np.array_equal(np.isfinite(sa[ch]), np.isfinite(sb[ch])), f"Sym NaN mismatch {k} {ch}"
            err = float(np.max(np.abs(sb[ch][fin] - sa[ch][fin])))
            max_even_err = max(max_even_err, err)
            assert err < 1e-11, f"Even symmetry violation k={k} {ch}: {err}"
        for ch in odd_chs:
            fin = np.isfinite(sa[ch]) & np.isfinite(sb[ch])
            assert np.array_equal(np.isfinite(sa[ch]), np.isfinite(sb[ch])), f"Sym NaN mismatch {k} {ch}"
            err = float(np.max(np.abs(sb[ch][fin] + sa[ch][fin])))
            max_odd_err = max(max_odd_err, err)
            assert err < 1e-11, f"Odd symmetry violation k={k} {ch}: {err}"
        fin_ul = np.isfinite(sa["slope_up"]) & np.isfinite(sb["slope_lo"])
        err_u = float(np.max(np.abs(sb["slope_up"][fin_ul] + sa["slope_lo"][fin_ul])))
        err_l = float(np.max(np.abs(sb["slope_lo"][fin_ul] + sa["slope_up"][fin_ul])))
        max_up_lo_err = max(max_up_lo_err, err_u, err_l)
        assert max(err_u, err_l) < 1e-11, f"slope_up/lo swap violation k={k}: {err_u}, {err_l}"

        fin_m = np.isfinite(sa["mode"]) & np.isfinite(sb["mode"])
        expected_b = np.where(np.abs(sa["mode"][fin_m]) == 2.0, -sa["mode"][fin_m], sa["mode"][fin_m])
        mm = int(np.sum(sb["mode"][fin_m] != expected_b))
        mode_mismatches += mm
        assert mm == 0, f"Mode symmetry violation k={k}: {mm} mismatches"

    print(f"  [PASS] Strategy Causality (15/15 strategies < 2024-06-01): max_diff = {max_strat_causality_diff:.2e}")
    print(f"  [PASS] MTF BB Tensor Causality (8 scales x 10 arrays): max_diff = {max_bb_causality_diff:.2e}")
    print("  [PASS] Strategy Dual Log-Symmetry (11/11 CS2_* exact Long<->Short flip, 0 mismatches)")
    print(
        f"  [PASS] MTF BB Tensor Dual Log-Symmetry (8/8 scales): "
        f"even_err={max_even_err:.2e}, odd_err={max_odd_err:.2e}, up/lo_swap_err={max_up_lo_err:.2e}, mode_mismatch={mode_mismatches} "
        f"in {time.time() - t0:.1f}s"
    )
    return {
        "strategy_causality_max_diff": float(max_strat_causality_diff),
        "bb_tensor_causality_max_diff": float(max_bb_causality_diff),
        "strategy_dual_symmetry": strat_sym,
        "bb_tensor_even_max_err": float(max_even_err),
        "bb_tensor_odd_max_err": float(max_odd_err),
        "bb_tensor_up_lo_swap_max_err": float(max_up_lo_err),
        "bb_tensor_mode_mismatches": int(mode_mismatches),
    }


# ==============================================================================
# SECTION 4: 1M MTM METRICS, BOOTSTRAP & PART B EMPIRICAL ANALYSIS TABLES
# ==============================================================================

def _build_1m_mtm_and_daily(
    trades: list[dict[str, Any]],
    ts_1m_sec: np.ndarray,
    c_1m: np.ndarray,
    df_1d_index: pd.DatetimeIndex,
) -> tuple[np.ndarray, float, float, float, pd.Series]:
    n1m = len(ts_1m_sec)
    closed_pnl_1m = np.zeros(n1m, dtype=float)
    open_pnl_1m = np.zeros(n1m, dtype=float)
    lev_1m = np.zeros(n1m, dtype=float)

    for tr in trades:
        side_s = 1.0 if tr["side"] == "long" else -1.0
        w = float(tr["weight"])
        p_ent = float(tr["p_ent"])
        i0 = int(np.searchsorted(ts_1m_sec, int(tr["entry_sec"]), side="left"))
        i1 = int(np.searchsorted(ts_1m_sec, int(tr["exit_sec"]), side="left"))
        if i0 < i1:
            open_pnl_1m[i0:i1] += w * side_s * (c_1m[i0:i1] - p_ent) / p_ent * 100.0
            lev_1m[i0:i1] += w
        if i1 < n1m:
            closed_pnl_1m[i1] += float(tr["net_ret_40"]) * 100.0

    cum_closed = np.cumsum(closed_pnl_1m)
    eq_1m = cum_closed + open_pnl_1m
    peak_eq = np.maximum.accumulate(np.concatenate([[0.0], eq_1m]))[1:]
    mtm_mdd = float(np.min(np.concatenate([[0.0], eq_1m - peak_eq])))
    peak_lev = float(np.max(lev_1m)) if len(lev_1m) else 0.0

    eod_adj_pct = 0.0
    for tr in trades:
        i1 = int(np.searchsorted(ts_1m_sec, int(tr["exit_sec"]), side="left"))
        if i1 >= n1m:
            side_s = 1.0 if tr["side"] == "long" else -1.0
            mtm_last = float(tr["weight"]) * side_s * (c_1m[-1] - float(tr["p_ent"])) / float(tr["p_ent"]) * 100.0
            eod_adj_pct += float(tr["net_ret_40"]) * 100.0 - mtm_last

    term_mtm_adjusted = float(eq_1m[-1]) + eod_adj_pct
    day_end_secs = to_unix_sec(pd.DatetimeIndex(df_1d_index) + pd.Timedelta(days=1))
    day_idxs = np.clip(np.searchsorted(ts_1m_sec, day_end_secs, side="left") - 1, 0, n1m - 1)
    eq_daily_arr = eq_1m[day_idxs].copy()
    if len(eq_daily_arr) > 0:
        eq_daily_arr[-1] = term_mtm_adjusted
    daily_rets = pd.Series(np.diff(np.concatenate([[0.0], eq_daily_arr])), index=df_1d_index)
    return eq_1m, mtm_mdd, peak_lev, term_mtm_adjusted, daily_rets


def _summarize_subset(trades: list[dict[str, Any]], use_60bps: bool = False) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"n": 0, "wins": 0, "losses": 0, "wr": 0.0, "pf": 0.0, "ev": 0.0, "tot": 0.0, "gross_tot": 0.0, "closed_mdd": 0.0}
    key = "net_ret_60" if use_60bps else "net_ret_40"
    arr = np.array([float(t[key]) for t in trades], dtype=float)
    gr_arr = np.array([float(t["gross_ret"]) * float(t["weight"]) for t in trades], dtype=float)
    wins = int(np.sum(arr > 0.0))
    losses = int(np.sum(arr <= 0.0))
    gp = float(np.sum(arr[arr > 0.0]))
    gl = float(abs(np.sum(arr[arr < 0.0])))
    pf = (gp / gl) if gl > 0.0 else (99.99 if gp > 0.0 else 0.0)
    cum = np.cumsum(arr) * 100.0
    pk = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    mdd = float(np.min(np.concatenate([[0.0], cum - pk])))
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "wr": round(wins / n * 100.0, 2),
        "pf": round(min(pf, 99.99), 2),
        "ev": round(float(np.mean(arr)) * 100.0, 2),
        "tot": round(float(np.sum(arr)) * 100.0, 2),
        "gross_tot": round(float(np.sum(gr_arr)) * 100.0, 2),
        "closed_mdd": round(mdd, 2),
    }


def _stationary_bootstrap_pvalue(daily_series: np.ndarray, block_len: int = 10, n_boot: int = 2000, seed: int = 168) -> float:
    x = np.asarray(daily_series, dtype=float)
    obs_mean = float(np.mean(x))
    if len(x) < block_len:
        return 1.0
    xc = x - obs_mean
    rng = np.random.default_rng(seed)
    n = len(xc)
    p_stop = 1.0 / float(block_len)
    cnt_ge = 0
    for _ in range(n_boot):
        idx = np.empty(n, dtype=np.int64)
        cur = int(rng.integers(0, n))
        u_arr = rng.random(n)
        jumps = rng.integers(0, n, size=n)
        for k in range(n):
            idx[k] = cur
            cur = int(jumps[k]) if u_arr[k] < p_stop else (cur + 1) % n
        if float(np.mean(xc[idx])) >= obs_mean:
            cnt_ge += 1
    return round((cnt_ge + 1.0) / (n_boot + 1.0), 4)


def compute_part_b_tables(
    tensor: dict[str, Any],
    res: dict[str, list[dict[str, Any]]],
    top_names: list[str],
) -> dict[str, Any]:
    """Compute 6-block MTF BB fingerprints, 5-archetype forward returns, and W/L profiles."""
    scales = tensor["scales"]
    idx = tensor["index"]
    lc = tensor["lc"]
    atr20 = tensor["atr20"]

    blk_fingerprints: dict[str, Any] = {}
    core_modes = np.column_stack([scales[k]["mode"] for k in CORE_BB_SCALES])
    for bid, s_str, e_str in WF_DEV_BLOCKS:
        mask = np.asarray((idx >= pd.Timestamp(f"{s_str} 00:00:00+00:00")) & (idx <= pd.Timestamp(f"{e_str} 23:59:59+00:00")))
        sub_21 = {ch: scales[21][ch][mask] for ch in ("width_norm", "sq_pct", "pos", "slope_mid", "curv_mid")}
        sub_55 = {ch: scales[55][ch][mask] for ch in ("width_norm", "sq_pct", "pos", "slope_mid", "curv_mid")}
        sub_modes = core_modes[mask]
        m_fin = sub_modes[np.isfinite(sub_modes)]

        def _med(a: np.ndarray) -> float:
            f = a[np.isfinite(a)]
            return round(float(np.median(f)), 3) if len(f) else 0.0

        def _abs_med(a: np.ndarray) -> float:
            f = a[np.isfinite(a)]
            return round(float(np.median(np.abs(f))), 3) if len(f) else 0.0

        def _pct(val: float) -> float:
            return round(float(np.mean(m_fin == val) * 100.0), 1) if len(m_fin) else 0.0

        blk_fingerprints[bid] = {
            "n_days": int(np.sum(mask)),
            "width_norm_21_med": _med(sub_21["width_norm"]),
            "width_norm_55_med": _med(sub_55["width_norm"]),
            "sq_pct_21_med": _med(sub_21["sq_pct"]),
            "sq_pct_55_med": _med(sub_55["sq_pct"]),
            "abs_pos_21_med": _abs_med(sub_21["pos"]),
            "abs_pos_55_med": _abs_med(sub_55["pos"]),
            "slope_mid_21_med": _med(sub_21["slope_mid"]),
            "slope_mid_55_med": _med(sub_55["slope_mid"]),
            "abs_curv_21_med": _abs_med(sub_21["curv_mid"]),
            "abs_curv_55_med": _abs_med(sub_55["curv_mid"]),
            "pct_bull_walk": _pct(2.0),
            "pct_bear_walk": _pct(-2.0),
            "pct_open_expand": _pct(1.0),
            "pct_pinch_squeeze": _pct(-1.0),
            "pct_neutral": _pct(0.0),
        }

    sq_4 = np.column_stack([scales[k]["sq_pct"] for k in EXP_BB_SCALES])
    pos_4 = np.column_stack([scales[k]["pos"] for k in EXP_BB_SCALES])
    exp_4 = np.column_stack([scales[k]["exp_rate"] for k in EXP_BB_SCALES])
    curv_4 = np.column_stack([scales[k]["curv_mid"] for k in EXP_BB_SCALES])
    mode_4 = np.column_stack([scales[k]["mode"] for k in EXP_BB_SCALES])

    valid_arch = (
        np.all(np.isfinite(sq_4), axis=1)
        & np.all(np.isfinite(pos_4), axis=1)
        & np.all(np.isfinite(exp_4), axis=1)
        & np.all(np.isfinite(curv_4), axis=1)
        & np.all(np.isfinite(mode_4), axis=1)
        & np.isfinite(atr20)
    )
    sq_m = np.where(valid_arch, np.mean(sq_4, axis=1), np.nan)
    pos_m = np.where(valid_arch, np.mean(pos_4, axis=1), np.nan)
    exp_m = np.where(valid_arch, np.mean(exp_4, axis=1), np.nan)
    curv_m = np.where(valid_arch, np.mean(curv_4, axis=1), np.nan)
    n_bull_w = np.where(valid_arch, np.sum(mode_4 == 2.0, axis=1), 0)
    n_bear_w = np.where(valid_arch, np.sum(mode_4 == -2.0, axis=1), 0)

    n = len(lc)
    fwd10 = np.full(n, np.nan, dtype=float)
    fwd20 = np.full(n, np.nan, dtype=float)
    vol_exp20 = np.full(n, np.nan, dtype=float)
    d1_ret = np.diff(lc, prepend=np.nan)
    for t in range(n - 20):
        fwd10[t] = (lc[t + 10] - lc[t]) * 100.0
        fwd20[t] = (lc[t + 20] - lc[t]) * 100.0
        rv20 = float(np.std(d1_ret[t + 1 : t + 21], ddof=1))
        if np.isfinite(atr20[t]) and atr20[t] > 1e-8:
            vol_exp20[t] = rv20 / float(atr20[t])

    state = np.full(n, "Other", dtype=object)
    pol = np.zeros(n, dtype=float)
    for t in range(n - 20):
        if not valid_arch[t]:
            state[t] = "Warmup"
            continue
        pm = float(pos_m[t]); sm = float(sq_m[t]); em = float(exp_m[t]); cm = float(curv_m[t])
        if abs(pm) > 0.80 and np.sign(pm) * cm < -0.05:
            state[t] = "S5_Curv_Exhaust_Pinch"
            pol[t] = float(np.sign(pm))
        elif sm < 0.35 and pm > 0.75 and em > 0.0:
            state[t] = "S1_Squeeze_Break_Up"
            pol[t] = 1.0
        elif sm < 0.35 and pm < -0.75 and em > 0.0:
            state[t] = "S2_Squeeze_Break_Dn"
            pol[t] = -1.0
        elif n_bull_w[t] >= 3 and cm >= -0.05:
            state[t] = "S3_Parallel_Bull_Walk"
            pol[t] = 1.0
        elif n_bear_w[t] >= 3 and cm <= 0.05:
            state[t] = "S4_Parallel_Bear_Walk"
            pol[t] = -1.0

    b5_start = pd.Timestamp("2025-01-01 00:00:00+00:00")
    era_masks = {
        "Full_2020_2026": np.ones(n, dtype=bool),
        "B1_B4_2020_2024": np.asarray(idx < b5_start),
        "B5_B6_2025_2026": np.asarray(idx >= b5_start),
    }
    arch_names = [
        "S1_Squeeze_Break_Up",
        "S2_Squeeze_Break_Dn",
        "S3_Parallel_Bull_Walk",
        "S4_Parallel_Bear_Walk",
        "S5_Curv_Exhaust_Pinch",
        "Other",
    ]
    arch_stats: dict[str, dict[str, Any]] = {}
    for era_k, emask in era_masks.items():
        arch_stats[era_k] = {}
        for aname in arch_names:
            m = emask & (state == aname) & np.isfinite(fwd20)
            cnt = int(np.sum(m))
            if cnt == 0:
                arch_stats[era_k][aname] = {"n": 0}
                continue
            r10 = fwd10[m]
            r20 = fwd20[m]
            p_arr = pol[m]
            s10 = np.where(p_arr != 0.0, r10 * p_arr, r10)
            s20 = np.where(p_arr != 0.0, r20 * p_arr, r20)
            arch_stats[era_k][aname] = {
                "n": cnt,
                "raw_10d_mean": round(float(np.mean(r10)), 2),
                "raw_20d_mean": round(float(np.mean(r20)), 2),
                "dir_10d_mean": round(float(np.mean(s10)), 2),
                "dir_20d_mean": round(float(np.mean(s20)), 2),
                "dir_20d_hit_pct": round(float(np.mean(s20 > 0.0) * 100.0), 1),
                "vol_exp20_med": round(float(np.median(vol_exp20[m])), 2),
            }

    ts_sec = to_unix_sec(idx)
    sec_to_idx = {int(s): i for i, s in enumerate(ts_sec)}
    wn_4 = np.column_stack([scales[k]["width_norm"] for k in EXP_BB_SCALES])
    slope_4 = np.column_stack([scales[k]["slope_mid"] for k in EXP_BB_SCALES])

    wl_profiles: dict[str, Any] = {}
    for cname in top_names:
        win_rows = []
        los_rows = []
        for tr in res[cname]:
            t_i = sec_to_idx.get(int(tr["t0_sec"]))
            if t_i is None or not valid_arch[t_i]:
                continue
            sgn = 1.0 if tr["side"] == "long" else -1.0
            feat = {
                "width_norm": float(np.mean(wn_4[t_i])),
                "sq_pct": float(sq_m[t_i]),
                "exp_rate": float(exp_m[t_i]),
                "dir_pos": float(sgn * pos_m[t_i]),
                "dir_slope": float(sgn * np.mean(slope_4[t_i])),
                "dir_curv": float(sgn * curv_m[t_i]),
                "n_aligned_walk": float(n_bull_w[t_i] if sgn > 0 else n_bear_w[t_i]),
            }
            (win_rows if tr["net_ret_40"] > 0.0 else los_rows).append(feat)

        def _agg(rows: list[dict[str, float]]) -> dict[str, Any]:
            if not rows:
                return {"n": 0}
            df_r = pd.DataFrame(rows)
            return {"n": int(len(rows)), **{c_name: round(float(df_r[c_name].median()), 3) for c_name in df_r.columns}}

        wl_profiles[cname] = {"winners": _agg(win_rows), "losers": _agg(los_rows)}

    return {
        "block_fingerprints": blk_fingerprints,
        "archetype_forward_returns": arch_stats,
        "winner_vs_loser_entry_profiles": wl_profiles,
    }


# ==============================================================================
# SECTION 5: 3 PUBLICATION-GRADE FIGURES
# ==============================================================================

def _plot_fig1_scorecard(
    out_path: Path,
    ts_1m_sec: np.ndarray,
    all_eq_1m: dict[str, np.ndarray],
    raw_metrics: dict[str, Any],
    block_bounds: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#444444"})
    fig = plt.figure(figsize=(21, 13), dpi=150)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.1], width_ratios=[1.15, 1.0], hspace=0.30, wspace=0.22)

    dt_1m = pd.to_datetime(ts_1m_sec, unit="s", utc=True)
    sl = np.arange(0, len(dt_1m), 60)
    if sl[-1] != len(dt_1m) - 1:
        sl = np.append(sl, len(dt_1m) - 1)
    dt_ds = dt_1m[sl]

    anchors = ["BM1_1d_Donch_55_20", "BM2_1d_SMA_20_50", "RC_E1_1d_TSMOM_EqualWt"]
    cs2_cands = [k for k in raw_metrics if k.startswith("CS2_")]
    cs2_sorted = sorted(cs2_cands, key=lambda k: raw_metrics[k]["mtm_calmar"], reverse=True)
    show_curves = anchors + cs2_sorted[:4]
    if "CS2_F1_MTF_BB_Field_Core" not in show_curves and "CS2_F2_MTF_BB_Field_VolNorm" not in show_curves:
        f_best = max(["CS2_F1_MTF_BB_Field_Core", "CS2_F2_MTF_BB_Field_VolNorm"], key=lambda k: raw_metrics[k]["mtm_calmar"])
        show_curves.append(f_best)

    palette = {
        "BM1_1d_Donch_55_20": ("#222222", "-", 2.2),
        "BM2_1d_SMA_20_50": ("#7f7f7f", "--", 1.5),
        "RC_E1_1d_TSMOM_EqualWt": ("#9467bd", ":", 1.8),
        "CS2_A1_D55_Chand45A": ("#1f77b4", "-", 1.9),
        "CS2_A2_D55_Chand60A": ("#17becf", "-", 1.9),
        "CS2_A3_D55_Hybrid_D20_Ch45": ("#2ca02c", "-", 2.0),
        "CS2_A4_VolNorm_D55_D20": ("#d62728", "-", 2.2),
        "CS2_A5_VolNorm_D55_Ch45": ("#ff7f0e", "-", 2.1),
        "CS2_E3_TSMOM_Deadzone": ("#8c564b", "-.", 1.9),
        "CS2_E4_TSMOM_Deadzone_VolNorm": ("#e377c2", "-", 2.1),
        "CS2_B3_Fib5_SMA_VolNorm": ("#bcbd22", "-", 2.1),
        "CS2_B4_Fib5_SMA_Ch45": ("#006d2c", "-.", 1.9),
        "CS2_F1_MTF_BB_Field_Core": ("#08519c", "--", 1.9),
        "CS2_F2_MTF_BB_Field_VolNorm": ("#a50f15", "--", 2.0),
    }

    def _shade_blocks(ax: Any, x0_clip: pd.Timestamp | None = None) -> None:
        fills = ["#eef5ff", "#fff1f0", "#f0fff4", "#fff9e6", "#f4efff", "#ffe6e6"]
        for i, blk in enumerate(block_bounds):
            s = pd.Timestamp(f"{blk['start']} 00:00:00+00:00")
            e = pd.Timestamp(f"{blk['end']} 23:59:59+00:00")
            if x0_clip is not None and e < x0_clip:
                continue
            s_draw = max(s, x0_clip) if x0_clip is not None else s
            ax.axvspan(s_draw, e, color=fills[i % len(fills)], alpha=0.55, zorder=0)
            mid_x = s_draw + (e - s_draw) / 2
            ax.text(
                mid_x, 0.03, blk["id"][:2], transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#333333",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#bbbbbb", alpha=0.82),
            )

    ax1 = fig.add_subplot(gs[0, 0])
    _shade_blocks(ax1)
    for name in show_curves:
        col, ls, lw = palette.get(name, ("#333333", "-", 1.6))
        rm = raw_metrics[name]
        lbl = f"{name} (Tot {rm['full_40bps']['tot']:+.0f}%, Cal {rm['mtm_calmar']:.2f})"
        ax1.plot(dt_ds, all_eq_1m[name][sl], color=col, ls=ls, lw=lw, label=lbl, zorder=3)
    ax1.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax1.set_title("A. Full 75M Additive 1m MTM Equity (2020-01..2026-03 | 40bps | Uncompounded)", fontweight="bold", pad=10)
    ax1.set_ylabel("Cumulative Net PnL (%)")
    ax1.grid(alpha=0.25)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.legend(loc="upper left", fontsize=7.5, framealpha=0.90, ncol=1)

    ax2 = fig.add_subplot(gs[0, 1])
    bm1_cal = raw_metrics["BM1_1d_Donch_55_20"]["mtm_calmar"]
    max_x = max(abs(raw_metrics[k]["mtm_mdd"]) for k in raw_metrics) * 1.10
    xs_ray = np.linspace(0, max_x, 100)
    for cal_v, ls_r, clr_r, lbl_r in [
        (2.0, ":", "#aaaaaa", "Calmar 2.0"),
        (bm1_cal, "--", "#d62728", f"BM1 Calmar {bm1_cal:.2f}"),
        (3.5, "-.", "#2ca02c", "Calmar 3.5"),
    ]:
        ax2.plot(xs_ray, cal_v * xs_ray, ls=ls_r, lw=1.2, color=clr_r, alpha=0.85, label=lbl_r)

    names_list = list(raw_metrics.keys())
    manual_offsets = {
        "RC_E1_1d_TSMOM_EqualWt": (-10, 18),
        "CS2_F2_MTF_BB_Field_VolNorm": (-10, 4),
        "CS2_A3_D55_Hybrid_D20_Ch45": (-4, -22),
        "CS2_B4_Fib5_SMA_Ch45": (12, 8),
        "CS2_F1_MTF_BB_Field_Core": (12, -8),
        "RC_A1_1d_Donch55_Chand30A": (12, -4),
        "CS2_A5_VolNorm_D55_Ch45": (10, 14),
        "BM1_1d_Donch_55_20": (-12, -14),
        "CS2_A4_VolNorm_D55_D20": (12, 14),
        "CS2_E3_TSMOM_Deadzone": (-12, 18),
        "CS2_B3_Fib5_SMA_VolNorm": (12, -16),
        "CS2_A1_D55_Chand45A": (10, 10),
        "BM2_1d_SMA_20_50": (10, 12),
        "CS2_A2_D55_Chand60A": (10, 10),
        "CS2_E4_TSMOM_Deadzone_VolNorm": (-12, 8),
    }
    for nm in names_list:
        rm = raw_metrics[nm]
        xv = abs(rm["mtm_mdd"])
        yv = rm["full_40bps"]["tot"]
        mk, sz = ("s", 95) if nm.startswith("BM") else (("^", 90) if nm.startswith("RC_") else (("D", 90) if ("F1" in nm or "F2" in nm) else ("o", 85)))
        g_ok = (rm["mtm_calmar"] >= bm1_cal) and (rm["bootstrap_p"] < 0.05) and (rm["pos_blocks_mtm"] >= 5)
        fc = "#1b9e77" if g_ok else ("#377eb8" if rm["bootstrap_p"] < 0.05 else "#999999")
        ax2.scatter(xv, yv, s=sz, marker=mk, facecolor=fc, edgecolor="#111111", lw=1.0, zorder=5)
        short_nm = nm.replace("_1d_", "_").replace("CS2_", "").replace("VolNorm", "VN").replace("Deadzone", "DZ").replace("MTF_BB_Field", "BBFld")
        dx, dy = manual_offsets.get(nm, (8, 8))
        ax2.annotate(
            f"{short_nm} ({rm['mtm_calmar']:.2f})",
            (xv, yv), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, ha="left" if dx >= 0 else "right", va="center", color="#111111",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.7),
        )

    ax2.set_xlim(-15, max_x + 15)
    ax2.set_ylim(min(raw_metrics[k]["full_40bps"]["tot"] for k in names_list) - 45, max(raw_metrics[k]["full_40bps"]["tot"] for k in names_list) + 55)
    ax2.set_title("B. Gate 4 Frontier: 1m MTM MaxDD% vs Total Return (Green = Beats BM1 Calmar + p<0.05 + >=5/6 Blks)", fontweight="bold", pad=10)
    ax2.set_xlabel("|1m MTM Max Drawdown| (%)")
    ax2.set_ylabel("Full Net 40bps Total Return (%)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.9)

    ax3 = fig.add_subplot(gs[1, 0])
    ordered_names = list(raw_metrics.keys())
    blk_ids = [b["id"] for b in block_bounds]
    hm_vals = np.array([[raw_metrics[nm]["blocks"][bid]["mtm_tot_40"] for bid in blk_ids] for nm in ordered_names], dtype=float)
    im = ax3.imshow(hm_vals, aspect="auto", cmap="RdYlGn", vmin=-40.0, vmax=120.0)
    ax3.set_yticks(np.arange(len(ordered_names)))
    ax3.set_yticklabels([f"{n} [{raw_metrics[n]['pos_blocks_mtm']}/6, P:{raw_metrics[n]['pos_blocks_purged']}/6]" for n in ordered_names], fontsize=7.8)
    ax3.set_xticks(np.arange(len(blk_ids)))
    ax3.set_xticklabels([f"{b['id'][:2]}\n({b['btc_bh_pct']:+.0f}%)" for b in block_bounds], fontsize=8.2)
    for r in range(len(ordered_names)):
        for c_i in range(len(blk_ids)):
            v = hm_vals[r, c_i]
            txt_c = "#ffffff" if (v < -25.0 or v > 95.0) else "#111111"
            ax3.text(c_i, r, f"{v:+.1f}%", ha="center", va="center", fontsize=7.5, color=txt_c, fontweight="bold" if v > 0 else "normal")
    cbar3 = fig.colorbar(im, ax=ax3, fraction=0.032, pad=0.02)
    cbar3.set_label("Block Net 40bps MTM %", fontsize=8.2)
    ax3.set_title("C. 6-Block WF Net 40bps MTM Return (%) vs BTC B&H [MTM Blocks / Purged Blocks]", fontweight="bold", pad=10)

    ax4 = fig.add_subplot(gs[1, 1])
    z_start = pd.Timestamp("2024-03-01 00:00:00+00:00")
    z_mask = dt_ds >= z_start
    z_idx0 = int(np.searchsorted(ts_1m_sec, int(z_start.timestamp()), side="left"))
    _shade_blocks(ax4, x0_clip=z_start)
    for name in show_curves:
        col, ls, lw = palette.get(name, ("#333333", "-", 1.6))
        base0 = float(all_eq_1m[name][z_idx0 - 1]) if z_idx0 > 0 else 0.0
        rebased = all_eq_1m[name][sl][z_mask] - base0
        short_nm = name.replace("_1d_", "_").replace("CS2_", "")
        ax4.plot(dt_ds[z_mask], rebased, color=col, ls=ls, lw=lw, label=f"{short_nm} ({rebased[-1]:+.1f}%)", zorder=3)
    ax4.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax4.set_title("D. Recent 2-Year Battleground Zoom (B4–B6: 2024-03..2026-03, Rebased = 0%)", fontweight="bold", pad=10)
    ax4.set_ylabel("Rebased Cumulative Net PnL (%)")
    ax4.grid(alpha=0.25)
    ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax4.legend(loc="upper left", fontsize=7.5, framealpha=0.90, ncol=1)

    fig.suptitle("CS-02 Part A: Gate 1–5 Candidate Evolution Across Axes 1–3 (SPEC-EVAL-001 v1.0.0 | Holdout Sealed < 2026-04-01)", fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_bb_field_anatomy(out_path: Path, tensor: dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 9.2})
    idx = tensor["index"]
    scales = tensor["scales"]
    w_start = pd.Timestamp("2024-04-01 00:00:00+00:00")
    mask = np.asarray(idx >= w_start)
    dt_w = idx[mask]
    close_w = tensor["close"][mask]
    x_nums = mdates.date2num(dt_w.to_pydatetime())

    fig = plt.figure(figsize=(21, 16), dpi=150)
    gs = gridspec.GridSpec(6, 2, figure=fig, width_ratios=[42.0, 1.0], height_ratios=[2.3, 1.2, 1.2, 1.2, 1.2, 1.25], hspace=0.28, wspace=0.025)

    ax0 = fig.add_subplot(gs[0, 0])
    b_spans = [
        ("B4: Chop Bull", "2024-04-01", "2024-12-31", "#fff9e6"),
        ("B5: LowVol Bull", "2025-01-01", "2025-12-31", "#f4efff"),
        ("B6: Sharp Bear", "2026-01-01", "2026-03-31", "#ffe6e6"),
    ]
    for blbl, bs, be, bcol in b_spans:
        s_t = pd.Timestamp(f"{bs} 00:00:00+00:00")
        e_t = pd.Timestamp(f"{be} 23:59:59+00:00")
        ax0.axvspan(s_t, e_t, color=bcol, alpha=0.50, zorder=0)
        ax0.text(
            s_t + (e_t - s_t) / 2, 0.04, blbl, transform=ax0.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#333333",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#bbbbbb", alpha=0.88),
        )

    for rk, rcol, ralpha, rlbl in [
        (89, "#6a51a3", 0.14, "BB(89d) Macro Ribbon ±2σ"),
        (34, "#1f78b4", 0.18, "BB(34d) Meso Ribbon ±2σ"),
        (13, "#ff7f00", 0.22, "BB(13d) Swing Ribbon ±2σ"),
    ]:
        ax0.fill_between(dt_w, scales[rk]["px_lo"][mask], scales[rk]["px_up"][mask], color=rcol, alpha=ralpha, label=rlbl, zorder=2)
        ax0.plot(dt_w, scales[rk]["px_mid"][mask], color=rcol, lw=1.0, ls="--", alpha=0.8, zorder=3)
    ax0.plot(dt_w, close_w, color="#111111", lw=1.6, label="BTCUSD Daily Close (Log Scale)", zorder=4)

    for c_date, c_lbl, c_off in [
        ("2024-07-29", "Case1 Chop\n24-07-29", (0, 24)),
        ("2024-11-06", "Case2 SqOpen\n24-11-06", (-24, 28)),
        ("2025-07-10", "Case3 Grind\n25-07-10", (0, 20)),
        ("2026-01-29", "Case4 Crash\n26-01-29", (-32, -26)),
    ]:
        c_ts = pd.Timestamp(f"{c_date} 00:00:00+00:00")
        c_i = int(np.searchsorted(dt_w, c_ts))
        if 0 <= c_i < len(dt_w):
            px_v = float(close_w[c_i])
            ax0.scatter([dt_w[c_i]], [px_v], color="#d62728", s=55, zorder=6, edgecolor="white", lw=0.8)
            ax0.annotate(
                c_lbl, (dt_w[c_i], px_v), xytext=c_off, textcoords="offset points", fontsize=8.0, fontweight="bold",
                ha="center", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#d62728", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
            )

    ax0.set_yscale("log")
    ax0.set_ylim(42000, 152000)
    ax0.set_yticks([45000, 60000, 75000, 90000, 110000, 130000])
    ax0.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"${int(x/1000)}k"))
    ax0.set_ylabel("Price (USD, Log)")
    ax0.set_xlim(dt_w[0], dt_w[-1])
    ax0.grid(alpha=0.25)
    ax0.legend(loc="upper left", fontsize=8.2, ncol=2, framealpha=0.9)
    ax0.set_title("1. BTCUSD Physical MTF BB Ribbons (k = 13d, 34d, 89d) & Regime Case Anchors (2024-04..2026-03)", fontweight="bold", loc="left")
    ax0.tick_params(labelbottom=False)

    hm_specs = [
        (1, "pos", "2. Band Position Pos_k(t) = (ln C - Mid) / 2σ   [+1 = Upper +2σ | -1 = Lower -2σ]", "RdBu", -2.0, 2.0, "Pos (σ)"),
        (2, "sq_pct", "3. Squeeze-Expansion Percentile Sq_pct_k(t)   [0.0 = Squeeze | 1.0 = Extreme Wide]", "viridis", 0.0, 1.0, "Sq Pct"),
        (3, "slope_mid", "4. Mid-Band Slope Slope_mid_k(t) = ΔMid_k / (d_k·ATR20)   [+ = Uptrend | - = Downtrend]", "RdYlGn", -0.60, 0.60, "Slope"),
        (4, "curv_mid", "5. Mid-Band Curvature Curv_mid_k(t) = Δ²Mid_k / (d_k·ATR20)   [+ = Convex Up | - = Exhaust/Roll]", "PuOr", -0.35, 0.35, "Curv"),
    ]
    scale_labels = [f"{k}d" for k in MTF_SCALES]
    for row_i, ch_name, r_title, cmap_n, vmin, vmax, cb_lbl in hm_specs:
        ax = fig.add_subplot(gs[row_i, 0], sharex=ax0)
        z_mat = np.vstack([scales[k][ch_name][mask] for k in MTF_SCALES])
        im = ax.imshow(
            z_mat, aspect="auto", origin="lower", cmap=cmap_n, vmin=vmin, vmax=vmax,
            extent=[x_nums[0], x_nums[-1], -0.5, len(MTF_SCALES) - 0.5], interpolation="nearest",
        )
        ax.set_yticks(np.arange(len(MTF_SCALES)))
        ax.set_yticklabels(scale_labels, fontsize=8.0)
        ax.set_ylabel("Scale k")
        ax.set_title(r_title, fontweight="bold", loc="left", fontsize=9.8)
        ax.tick_params(labelbottom=False)
        for bs_line in ("2025-01-01", "2026-01-01"):
            ax.axvline(pd.Timestamp(f"{bs_line} 00:00:00+00:00"), color="#111111", lw=1.0, ls="--", alpha=0.65)
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[row_i, 1]))
        cb.set_label(cb_lbl, fontsize=8.2)

    ax5 = fig.add_subplot(gs[5, 0], sharex=ax0)
    modes_mat = np.vstack([scales[k]["mode"][mask] for k in MTF_SCALES])
    mode_order = [
        (2.0, "#2ca02c", "Bull Parallel Walk (+2)"),
        (1.0, "#3182bd", "Open Expand (+1)"),
        (0.0, "#d9d9d9", "Neutral Drift (0)"),
        (-1.0, "#fd8d3c", "Pinch Squeeze (-1)"),
        (-2.0, "#d62728", "Bear Parallel Walk (-2)"),
    ]
    ax5.stackplot(dt_w, [np.mean(modes_mat == mv, axis=0) * 100.0 for mv, _, _ in mode_order], labels=[ml for _, _, ml in mode_order], colors=[mc for _, mc, _ in mode_order], alpha=0.88)
    ax5.set_ylim(0.0, 100.0)
    ax5.set_ylabel("Share (%)")
    ax5.set_title("6. 8-Scale Band Regime Mode Composition (% of 8 Fib Scales in BullWalk / OpenExpand / PinchSqueeze / BearWalk)", fontweight="bold", loc="left", fontsize=9.8)
    ax5.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax5.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax5.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=5, fontsize=8.5, frameon=True)
    ax5.grid(alpha=0.2)

    fig.suptitle("CS-02 Part B: 8-Scale MTF BB Space-Time Field Anatomy (B4–B6: 2024-04..2026-03 | Strictly Causal & Log-Symmetric)", fontsize=13.5, fontweight="bold", y=0.992)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_case_snapshots(out_path: Path, tensor: dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 8.8})
    idx = tensor["index"]
    scales = tensor["scales"]
    close = tensor["close"]

    cases = [
        ("2024-07-29", "Case 1 [B4 Chop Fakeout | 2024-07-29]\nWide Lower / Curv Negative Exhaustion"),
        ("2024-11-06", "Case 2 [B4 Squeeze-Open Ignition | 2024-11-06]\nLow Sq% Eruption into Aligned Walk"),
        ("2025-07-10", "Case 3 [B5 LowVol Grind | 2025-07-10]\nLow Width Drift vs Weak Open-Expansion"),
        ("2026-01-29", "Case 4 [B6 Bear Crash Ignition | 2026-01-29]\nSqueeze-to-Open Bear Parallel Walk"),
    ]
    fig = plt.figure(figsize=(21, 13.5), dpi=150)
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.20)
    ch_keys = ["width_norm", "sq_pct", "pos", "slope_mid", "curv_mid"]
    ch_labels = ["Width_n", "Sq%", "Pos(σ)", "Slope", "Curv"]
    scale_labels = [f"{k}d" for k in MTF_SCALES]

    for c_idx, (c_date, c_title) in enumerate(cases):
        inner = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[c_idx // 2, c_idx % 2], width_ratios=[1.35, 1.0], wspace=0.22)
        ax_p = fig.add_subplot(inner[0, 0])
        ax_m = fig.add_subplot(inner[0, 1])

        t_pos = int(np.searchsorted(idx, pd.Timestamp(f"{c_date} 00:00:00+00:00")))
        w0 = max(0, t_pos - 45)
        w1 = min(len(idx), t_pos + 16)
        dt_sub = idx[w0:w1]

        for rk, rcol, ralpha, rlbl in [(89, "#6a51a3", 0.14, "89d"), (34, "#1f78b4", 0.18, "34d"), (13, "#ff7f00", 0.22, "13d")]:
            ax_p.fill_between(dt_sub, scales[rk]["px_lo"][w0:w1], scales[rk]["px_up"][w0:w1], color=rcol, alpha=ralpha, label=f"BB({rlbl})")
            ax_p.plot(dt_sub, scales[rk]["px_mid"][w0:w1], color=rcol, lw=1.0, ls="--", alpha=0.8)

        ax_p.plot(dt_sub, close[w0:w1], color="#111111", lw=1.7, label="Close")
        ax_p.axvline(idx[t_pos], color="#d62728", lw=1.4, ls="-", label="Signal t0")
        ax_p.scatter([idx[t_pos]], [close[t_pos]], color="#d62728", s=48, zorder=6)

        fwd10 = (np.log(close[min(len(idx) - 1, t_pos + 10)]) - np.log(close[t_pos])) * 100.0
        ax_p.text(0.03, 0.04, f"t0 Close: ${close[t_pos]:,.0f}\n+10d log ret: {fwd10:+.1f}%", transform=ax_p.transAxes,
                  fontsize=8.0, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#888888", alpha=0.9))
        ax_p.set_title(c_title, fontsize=9.8, fontweight="bold", loc="left")
        ax_p.xaxis.set_major_locator(mdates.DayLocator(interval=15))
        ax_p.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax_p.set_ylabel("USD")
        ax_p.grid(alpha=0.25)
        ax_p.legend(loc="upper left", fontsize=7.2, ncol=2, framealpha=0.88)

        raw_mat = np.zeros((len(MTF_SCALES), len(ch_keys)), dtype=float)
        color_mat = np.zeros_like(raw_mat)
        for ri, k in enumerate(MTF_SCALES):
            for ci, ck in enumerate(ch_keys):
                v = float(scales[k][ck][t_pos])
                raw_mat[ri, ci] = v
                if ck == "width_norm":
                    color_mat[ri, ci] = np.clip((v - 1.5) / 1.5, -1.0, 1.0)
                elif ck == "sq_pct":
                    color_mat[ri, ci] = (v - 0.5) * 2.0
                elif ck == "pos":
                    color_mat[ri, ci] = np.clip(v / 1.5, -1.0, 1.0)
                elif ck == "slope_mid":
                    color_mat[ri, ci] = np.clip(v / 0.5, -1.0, 1.0)
                elif ck == "curv_mid":
                    color_mat[ri, ci] = np.clip(v / 0.3, -1.0, 1.0)

        ax_m.imshow(color_mat, aspect="auto", origin="lower", cmap="RdBu", vmin=-1.0, vmax=1.0)
        ax_m.set_yticks(np.arange(len(MTF_SCALES)))
        ax_m.set_yticklabels(scale_labels, fontsize=7.8)
        ax_m.set_xticks(np.arange(len(ch_keys)))
        ax_m.set_xticklabels(ch_labels, fontsize=7.8, rotation=20, ha="right")
        for ri in range(len(MTF_SCALES)):
            for ci in range(len(ch_keys)):
                v = raw_mat[ri, ci]
                txt = f"{v:.2f}" if ci < 2 else f"{v:+.2f}"
                tc = "#ffffff" if abs(color_mat[ri, ci]) > 0.62 else "#111111"
                ax_m.text(ci, ri, txt, ha="center", va="center", fontsize=7.2, color=tc, fontweight="bold")
        ax_m.set_title(f"8-Scale State Vector @ {c_date}", fontsize=9.2, fontweight="bold")

    fig.suptitle("CS-02 Part B: 4 Archetypal Regime Case Snapshots (-45d..+15d Ribbon Zoom vs 8-Scale State Vector)", fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# SECTION 6: MAIN ENTRYPOINT
# ==============================================================================

def main() -> None:
    t_all = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_1h, df_1m = load_sealed_wf_universe()
    audit = run_cs02_invariant_audits(df_1h, df_1m)

    df_1d = resample_1d(df_1h)
    res, tensor, ts_1m_sec, _, _, _ = run_cs02_suite(df_1d, df_1m)
    c_1m = df_1m["close"].to_numpy(dtype=float)

    block_bounds = []
    epoch = pd.Timestamp("1970-01-01 00:00:00+00:00")
    for b_id, s_str, e_str in WF_DEV_BLOCKS:
        s_ts = pd.Timestamp(f"{s_str} 00:00:00+00:00")
        e_ts = pd.Timestamp(f"{e_str} 23:59:59+00:00") + pd.Timedelta(seconds=1)
        sub_1d = df_1d.loc[s_str:e_str]
        bh_pct = (float(sub_1d["close"].iloc[-1]) - float(sub_1d["open"].iloc[0])) / float(sub_1d["open"].iloc[0]) * 100.0
        block_bounds.append({
            "id": b_id,
            "start": s_str,
            "end": e_str,
            "s_sec": int((s_ts - epoch).total_seconds()),
            "e_sec": int((e_ts - epoch).total_seconds()),
            "btc_bh_pct": round(bh_pct, 2),
        })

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

        win_gross = [abs(t["gross_ret"]) for t in tr_list if t["net_ret_40"] > 0.0]
        med_win_mult = round((float(np.median(win_gross)) / FEE_40), 2) if win_gross else 0.0

        blocks_out = {}
        pos_blocks_cont = 0
        pos_blocks_purged = 0
        for blk in block_bounds:
            bid = blk["id"]
            sb_exit = [t for t in tr_list if blk["s_sec"] < t["exit_sec"] <= blk["e_sec"]]
            sb_purged = [t for t in tr_list if t["entry_sec"] >= blk["s_sec"] + purge_sec and t["exit_sec"] <= blk["e_sec"]]
            d_sub = daily_r.loc[blk["start"]:blk["end"]]
            mtm_blk_tot = round(float(d_sub.sum()), 2)

            i0 = int(np.searchsorted(ts_1m_sec, blk["s_sec"], side="left"))
            i1 = int(np.searchsorted(ts_1m_sec, blk["e_sec"], side="left"))
            sub_eq = eq_1m[i0:i1] - (eq_1m[i0 - 1] if i0 > 0 else 0.0)
            pk_b = np.maximum.accumulate(np.concatenate([[0.0], sub_eq]))[1:]
            blk_mtm_mdd = round(float(np.min(np.concatenate([[0.0], sub_eq - pk_b]))), 2) if len(sub_eq) else 0.0

            sub_exit_40 = _summarize_subset(sb_exit, use_60bps=False)
            sub_purg_40 = _summarize_subset(sb_purged, use_60bps=False)
            if mtm_blk_tot > 0.0:
                pos_blocks_cont += 1
            if sub_purg_40["tot"] > 0.0:
                pos_blocks_purged += 1
            blocks_out[bid] = {
                "mtm_tot_40": mtm_blk_tot,
                "mtm_mdd": blk_mtm_mdd,
                "exit_n": sub_exit_40["n"],
                "exit_pf": sub_exit_40["pf"],
                "exit_tot_40": sub_exit_40["tot"],
                "purged_n": sub_purg_40["n"],
                "purged_pf": sub_purg_40["pf"],
                "purged_tot_40": sub_purg_40["tot"],
            }

        pval = _stationary_bootstrap_pvalue(daily_r.to_numpy(dtype=float))
        all_eq_1m[name] = eq_1m
        all_daily_rets[name] = daily_r
        raw_metrics[name] = {
            "full_40bps": s40,
            "full_60bps": s60,
            "mtm_mdd": round(mtm_mdd, 2),
            "mtm_calmar": mtm_calmar,
            "peak_lev": round(peak_lev, 2),
            "long_40bps": slg,
            "short_40bps": ssh,
            "med_win_friction_mult": med_win_mult,
            "pos_blocks_mtm": pos_blocks_cont,
            "pos_blocks_purged": pos_blocks_purged,
            "bootstrap_p": pval,
            "align_err": float(align_err),
            "blocks": blocks_out,
        }

    bm1_d = all_daily_rets["BM1_1d_Donch_55_20"]
    bm1_cal = raw_metrics["BM1_1d_Donch_55_20"]["mtm_calmar"]
    bm2_cal = raw_metrics["BM2_1d_SMA_20_50"]["mtm_calmar"]
    bm1_tot = raw_metrics["BM1_1d_Donch_55_20"]["full_40bps"]["tot"]
    bm2_tot = raw_metrics["BM2_1d_SMA_20_50"]["full_40bps"]["tot"]

    print("\n" + "=" * 144)
    print(f"CS-02 (#171) PART A SCORECARD (2020-01-01..2026-03-31 | BTC B&H: {btc_full_bh:+.2f}% | N_trials = 11 + 4 Anchors | SPEC-EVAL-001 v1.0.0)")
    print("=" * 144)
    hdr = f"{'Strategy':30s} | {'N':>4} {'WR%':>6} {'PF':>5} {'Tot40%':>8} {'Tot60%':>8} {'1mDD%':>8} {'Calmar':>6} | {'Long%':>8} {'Shrt%':>8} | {'Blks':>4} {'Purg':>4} {'B4%':>7} {'B5%':>7} {'B6%':>7} | {'WinX':>5} {'pVal':>6} {'rBM1':>5}"
    print(hdr)
    print("-" * len(hdr))

    for name, rm in raw_metrics.items():
        corr_bm1 = round(float(all_daily_rets[name].corr(bm1_d)), 2)
        rm["corr_bm1"] = corr_bm1
        s40 = rm["full_40bps"]
        s60 = rm["full_60bps"]
        b4 = rm["blocks"]["B4_PostHalving_ChopBull"]["mtm_tot_40"]
        b5 = rm["blocks"]["B5_LowVol_Bull"]["mtm_tot_40"]
        b6 = rm["blocks"]["B6_Sharp_Bear"]["mtm_tot_40"]
        rm["gates"] = {
            "G1_positive_ev_60bps": bool(s40["ev"] > 0.0 and s60["ev"] > 0.0),
            "G2_complexity_budget_le3": True,
            "G3_wf_5plus_blocks_b5_b6": bool(rm["pos_blocks_mtm"] >= 5 and b5 > 0.0 and b6 > 0.0),
            "G4_beats_both_bm_calmar": bool(rm["mtm_calmar"] > max(bm1_cal, bm2_cal)),
            "G4_beats_both_bm_tot": bool(s40["tot"] > max(bm1_tot, bm2_tot)),
            "G5_med_win_ge_8x": bool(rm["med_win_friction_mult"] >= 8.0),
            "G5_bootstrap_p_lt_05": bool(rm["bootstrap_p"] < 0.05),
            "G5_dual_sym_exact": bool(name.startswith("CS2_")),
        }
        print(
            f"{name:30s} | {s40['n']:4d} {s40['wr']:5.1f}% {s40['pf']:5.2f} {s40['tot']:+7.2f}% {s60['tot']:+7.2f}% "
            f"{rm['mtm_mdd']:+7.2f}% {rm['mtm_calmar']:6.2f} | {rm['long_40bps']['tot']:+7.2f}% {rm['short_40bps']['tot']:+7.2f}% | "
            f" {rm['pos_blocks_mtm']}/6  {rm['pos_blocks_purged']}/6 {b4:+6.2f}% {b5:+6.2f}% {b6:+6.2f}% | "
            f"{rm['med_win_friction_mult']:5.1f}x {rm['bootstrap_p']:6.4f} {corr_bm1:+5.2f}"
        )

    cs2_sorted = sorted([k for k in raw_metrics if k.startswith("CS2_")], key=lambda k: raw_metrics[k]["mtm_calmar"], reverse=True)
    top_for_wl = cs2_sorted[:2]
    for f_nm in ("CS2_F1_MTF_BB_Field_Core", "CS2_F2_MTF_BB_Field_VolNorm"):
        if f_nm not in top_for_wl:
            top_for_wl.append(f_nm)

    part_b = compute_part_b_tables(tensor, res, top_for_wl)

    metrics_path = EXP_DIR / "metrics.json"
    summary_payload = {
        "issue": 171,
        "spec": "SPEC-EVAL-001 v1.0.0",
        "experiment": "CS-02",
        "universe": f"{WF_DEV_START}..{WF_DEV_END}",
        "holdout_sealed_after": HOLDOUT_START,
        "btc_full_bh_pct": btc_full_bh,
        "block_bounds": block_bounds,
        "invariants": audit,
        "strategies": raw_metrics,
        "part_b_mtf_bb_analysis": part_b,
        "runtime_sec": round(time.time() - t_all, 2),
    }
    metrics_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    _plot_fig1_scorecard(PLOTS_DIR / "obs_cs02_gate1_to_gate5_scorecard.png", ts_1m_sec, all_eq_1m, raw_metrics, block_bounds)
    _plot_fig2_bb_field_anatomy(PLOTS_DIR / "obs_cs02_mtf_bb_field_anatomy_2024_2026.png", tensor)
    _plot_fig3_case_snapshots(PLOTS_DIR / "obs_cs02_mtf_bb_ribbon_case_snapshots.png", tensor)

    print(f"\n[DONE] EXP-171 (CS-02) completed in {time.time() - t_all:.1f}s -> {metrics_path}")


if __name__ == "__main__":
    main()
