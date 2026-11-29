"""VAL-001 (#166): One-Shot Validation Gate OOS Refutation (2025-05..2026-03) &
6-Module Root-Cause Post-Mortem Audit Module.

Provides repo-portable causal verification and deterministic accounting helpers for:
  1. Strict Final Holdout (>= 2026-04-01) isolation guard (`assert_holdout_sealed`).
  2. Strict additive OOS summary accounting (`compute_additive_oos_summary`).
  3. 5-state trade failure taxonomy (`classify_trade_failure_bucket`, `K-112`).
  4. Causal volatility-to-friction compression metrics (`compute_causal_vol_friction_regime`, `K-113`).
  5. Zero-parameter daily textbook horizon benchmark (`evaluate_zero_param_daily_benchmark`, `K-113`).
  6. Deterministic JSON parity & invariant auditor (`audit_val001_metrics`, `K-111..K-113`).

Zero retuning, zero compounding (`np.prod` free), zero host paths, Final Holdout sealed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    DISCOVERY_END,
    DISCOVERY_START,
    HOLDOUT_START,
    STANDARD_FRICTION_COST,
    VALIDATION_END,
    VALIDATION_START,
)


def assert_holdout_sealed(index: pd.DatetimeIndex) -> None:
    """Assert that a DatetimeIndex strictly precedes Final Holdout (`HOLDOUT_START`)."""
    if len(index) == 0:
        raise ValueError("Index must not be empty when verifying Final Holdout seal")
    dt_idx = pd.DatetimeIndex(index)
    if dt_idx.tz is None:
        dt_idx = dt_idx.tz_localize("UTC")
    else:
        dt_idx = dt_idx.tz_convert("UTC")
    holdout_ts = pd.Timestamp(HOLDOUT_START, tz="UTC")
    if dt_idx.max() >= holdout_ts:
        raise ValueError(
            f"FINAL HOLDOUT VIOLATION: max timestamp {dt_idx.max()} >= sealed {holdout_ts}"
        )


def compute_additive_oos_summary(
    net_rets: np.ndarray,
    weights: Optional[np.ndarray] = None,
    friction_delta: float = 0.0,
) -> dict[str, float | int]:
    """Compute strictly additive OOS summary metrics in percentage points.

    Args:
        net_rets: Trade net returns as decimal fractions (e.g. +0.02 = +2.0%).
        weights: Optional non-negative position weights (defaults to 1.0).
        friction_delta: Additional round-trip friction adjustment as decimal (e.g. 0.002 for +20 bps).
    """
    r_arr = np.asarray(net_rets, dtype=float)
    if weights is None:
        w_arr = np.ones_like(r_arr, dtype=float)
    else:
        w_arr = np.asarray(weights, dtype=float)
        if len(w_arr) != len(r_arr):
            raise ValueError("weights and net_rets must have identical length")

    mask = w_arr > 0.0
    r_active = (r_arr[mask] - float(friction_delta)) * w_arr[mask]
    n = int(len(r_active))
    if n == 0:
        return {
            "n": 0,
            "wins": 0,
            "losses": 0,
            "wr": 0.0,
            "pf": 0.0,
            "ev": 0.0,
            "tot": 0.0,
            "closed_mdd": 0.0,
        }

    wins = int(np.sum(r_active > 0.0))
    losses = int(np.sum(r_active <= 0.0))
    gp = float(np.sum(r_active[r_active > 0.0]))
    gl = float(abs(np.sum(r_active[r_active < 0.0])))
    pf = (gp / gl) if gl > 0.0 else (99.99 if gp > 0.0 else 0.0)
    cum = np.cumsum(r_active) * 100.0
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    closed_mdd = float(np.min(np.concatenate([[0.0], cum - peak])))

    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "wr": round(wins / n * 100.0, 2),
        "pf": round(min(pf, 99.99), 2),
        "ev": round(float(np.mean(r_active)) * 100.0, 2),
        "tot": round(float(np.sum(r_active)) * 100.0, 2),
        "closed_mdd": round(closed_mdd, 2),
    }


def classify_trade_failure_bucket(
    gross_ret: float,
    net_ret: float,
    mfe_ret: float,
    fwd_168h_ret: float,
    min_dir_move: float = 0.02,
    post_dir_move: float = 0.03,
    fwd_72h_ret: Optional[float] = None,
) -> str:
    """Classify a closed trade into the 5-bucket forensic failure taxonomy (`K-112`).

    All return arguments use decimal fractions (e.g., 0.02 == 2.0%).
    """
    if net_ret > 0.0:
        return "W_Winner"
    if gross_ret > 0.0:
        return "A_Friction_Killed"
    max_post = float(fwd_168h_ret)
    if fwd_72h_ret is not None:
        max_post = max(max_post, float(fwd_72h_ret))
    if mfe_ret < float(min_dir_move) and max_post >= float(post_dir_move):
        return "B_Premature_WickStop"
    if mfe_ret >= float(min_dir_move):
        return "C_RightDir_Fade"
    return "D_Wrong_Direction"


def compute_causal_vol_friction_regime(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    atr_period: int = 24,
    friction_rt: float = STANDARD_FRICTION_COST,
) -> pd.DataFrame:
    """Compute strictly causal 1h ATR%, fee-to-ATR drag, and 168h annualized volatility.

    Uses only backward rolling windows with `min_periods=atr_period` / `24`, never calling
    future-referencing methods.
    """
    c = pd.Series(close, dtype=float)
    h = pd.Series(high, dtype=float)
    l = pd.Series(low, dtype=float)
    prev_c = c.shift(1)
    tr_hl = h - l
    tr_hc = (h - prev_c).abs()
    tr_lc = (l - prev_c).abs()
    tr = pd.concat([tr_hl, tr_hc, tr_lc], axis=1).max(axis=1)
    tr.iloc[0] = tr_hl.iloc[0]

    atr = tr.rolling(int(atr_period), min_periods=int(atr_period)).mean()
    atr_pct = atr / np.maximum(c.abs(), 1e-8)
    fee_to_atr = float(friction_rt) / np.maximum(atr_pct, 1e-8)
    log_ret = np.log(np.maximum(c, 1e-8) / np.maximum(prev_c, 1e-8))
    ann_vol_168h = log_ret.rolling(168, min_periods=24).std() * np.sqrt(8760.0) * 100.0
    is_sub_friction = atr_pct < float(friction_rt)

    return pd.DataFrame(
        {
            "atr": atr,
            "atr_pct": atr_pct,
            "fee_to_atr": fee_to_atr,
            "is_sub_friction_atr": is_sub_friction,
            "ann_vol_168h": ann_vol_168h,
        },
        index=c.index,
    )


def evaluate_zero_param_daily_benchmark(
    df_daily: pd.DataFrame,
    mode: str = "donch_55_20",
    friction_rt: float = STANDARD_FRICTION_COST,
) -> dict[str, object]:
    """Simulate a strictly causal zero-parameter daily trend benchmark (`K-113`).

    Signals are evaluated on bar `t` close using shifted rolling channels/SMAs, and executed
    at next bar `t + 1` open with strictly additive friction deduction.
    """
    assert_holdout_sealed(pd.DatetimeIndex(df_daily.index))
    o = df_daily["open"].to_numpy(dtype=float)
    h = df_daily["high"].to_numpy(dtype=float)
    l = df_daily["low"].to_numpy(dtype=float)
    c = df_daily["close"].to_numpy(dtype=float)
    ts = df_daily.index
    n_bars = len(df_daily)

    trades: list[dict[str, object]] = []
    pos = 0
    p_ent = 0.0
    t_ent = None
    t0_sig = None

    if mode == "donch_55_20":
        hi_in = pd.Series(h, index=ts).rolling(55).max().shift(1).to_numpy(dtype=float)
        lo_in = pd.Series(l, index=ts).rolling(55).min().shift(1).to_numpy(dtype=float)
        lo_out = pd.Series(l, index=ts).rolling(20).min().shift(1).to_numpy(dtype=float)
        hi_out = pd.Series(h, index=ts).rolling(20).max().shift(1).to_numpy(dtype=float)
        for t in range(56, n_bars - 1):
            if pos == 1:
                exit_lg = np.isfinite(lo_out[t]) and c[t] < lo_out[t]
                flip_sh = np.isfinite(lo_in[t]) and c[t] < lo_in[t]
                if exit_lg or flip_sh:
                    px = float(o[t + 1])
                    trades.append(
                        {
                            "t0": t0_sig,
                            "entry_time": t_ent,
                            "exit_time": ts[t + 1],
                            "side": "long",
                            "net_ret": (px - p_ent) / p_ent - float(friction_rt),
                        }
                    )
                    pos = 0
                    if flip_sh:
                        pos = -1
                        p_ent = px
                        t_ent = ts[t + 1]
                        t0_sig = ts[t]
                    continue
            elif pos == -1:
                exit_sh = np.isfinite(hi_out[t]) and c[t] > hi_out[t]
                flip_lg = np.isfinite(hi_in[t]) and c[t] > hi_in[t]
                if exit_sh or flip_lg:
                    px = float(o[t + 1])
                    trades.append(
                        {
                            "t0": t0_sig,
                            "entry_time": t_ent,
                            "exit_time": ts[t + 1],
                            "side": "short",
                            "net_ret": (p_ent - px) / p_ent - float(friction_rt),
                        }
                    )
                    pos = 0
                    if flip_lg:
                        pos = 1
                        p_ent = px
                        t_ent = ts[t + 1]
                        t0_sig = ts[t]
                    continue
            if pos == 0:
                if np.isfinite(hi_in[t]) and c[t] > hi_in[t]:
                    pos = 1
                    p_ent = float(o[t + 1])
                    t_ent = ts[t + 1]
                    t0_sig = ts[t]
                elif np.isfinite(lo_in[t]) and c[t] < lo_in[t]:
                    pos = -1
                    p_ent = float(o[t + 1])
                    t_ent = ts[t + 1]
                    t0_sig = ts[t]
    elif mode == "sma_20_50":
        fast = pd.Series(c, index=ts).rolling(20).mean().to_numpy(dtype=float)
        slow = pd.Series(c, index=ts).rolling(50).mean().to_numpy(dtype=float)
        for t in range(50, n_bars - 1):
            if not (np.isfinite(fast[t]) and np.isfinite(slow[t])):
                continue
            want = 1 if fast[t] > slow[t] else (-1 if fast[t] < slow[t] else 0)
            if want != pos:
                px = float(o[t + 1])
                if pos != 0:
                    raw_r = (px - p_ent) / p_ent if pos == 1 else (p_ent - px) / p_ent
                    trades.append(
                        {
                            "t0": t0_sig,
                            "entry_time": t_ent,
                            "exit_time": ts[t + 1],
                            "side": "long" if pos == 1 else "short",
                            "net_ret": raw_r - float(friction_rt),
                        }
                    )
                    pos = 0
                if want != 0:
                    pos = want
                    p_ent = px
                    t_ent = ts[t + 1]
                    t0_sig = ts[t]
    else:
        raise ValueError(f"Unsupported daily benchmark mode: {mode}")

    net_arr = np.array([float(tr["net_ret"]) for tr in trades], dtype=float)
    summary = compute_additive_oos_summary(net_arr)
    return {
        "mode": mode,
        "summary": summary,
        "trades": trades,
    }


def audit_val001_metrics(metrics_path: Optional[Path] = None) -> dict[str, object]:
    """Verify VAL-001 `metrics.json` internal invariants, holdout seals, and K-111..K-113 facts."""
    path = Path(metrics_path) if metrics_path is not None else (EXP_DIR / "metrics.json")
    raw_text = path.read_text(encoding="utf-8")
    forbidden_prefixes = tuple(f"{drv}:{sep}" for drv in ("C", "D") for sep in ("\\", "/"))
    for pat in forbidden_prefixes:
        if pat in raw_text:
            raise AssertionError(f"Host path `{pat}` leaked into {path}")

    data = json.loads(raw_text)
    meta = data["experiment_metadata"]
    assert meta["issue"] == 166
    assert meta["holdout_isolated"] is True
    assert meta["compounding"] is False
    assert meta["wl"] == 0
    assert meta["external_data_count"] == 0
    assert meta["zero_retuning_verified"] is True
    assert meta["oos_candidates_evaluated"] == 19
    assert meta["oos_candidates_positive"] == 0
    assert meta["holdout_window"] == f">={HOLDOUT_START}"

    val = data["validation_gate_oos"]
    assert val["window"]["discovery"] == f"{DISCOVERY_START}..{DISCOVERY_END}"
    assert val["window"]["validation"] == f"{VALIDATION_START}..{VALIDATION_END}"
    assert val["window"]["holdout_sealed"] == f">={HOLDOUT_START}"
    assert len(val["discovery_parity_gate"]) == 6
    assert float(val["causal_continuity_pre_may_max_ret_diff"]) == 0.0

    for key, bnd in val["boundary_log"].items():
        assert len(bnd["carry_in"]) == 0, f"Unexpected carry_in for {key}"
        assert len(bnd["open_at_val_end"]) == 0, f"Unexpected open_at_val_end for {key}"

    oos = val["validation_oos_results"]
    assert len(oos) == 19
    for cfg_name, cfg_res in oos.items():
        assert float(cfg_res["tot"]) < 0.0, f"Expected OOS failure for {cfg_name}, got {cfg_res['tot']}"
        assert cfg_res["reg1_bull"]["n"] + cfg_res["reg2_bear"]["n"] == cfg_res["n"]

    pm = data["forensic_postmortem"]
    seam = pm["module0_data_plumbing"]["seam_1h_vs_1m"]
    assert float(seam["Disc_Late_202401_202504"]["close_max_rel_diff"]) == 0.0
    assert float(seam["Val_OOS_202505_202603"]["close_max_rel_diff"]) == 0.0
    assert float(seam["Val_OOS_202505_202603"]["open_max_rel_diff"]) == 0.0

    trades_34 = pm["module3_trade_forensics"]["trades"]
    assert len(trades_34) == 34
    bucket_total = sum(v["n"] for v in pm["module3_trade_forensics"]["bucket_summary"].values())
    assert bucket_total == 34

    bench_map = {row["label"]: row for row in pm["module5_textbook_horizons"]}
    donch_1d = bench_map["Trend_1d_Donch_55_20"]
    sma_1d = bench_map["Trend_1d_SMA_20_50"]
    assert float(donch_1d["net"]["val"]["tot"]) > 0.0
    assert float(donch_1d["net"]["val_60"]["tot"]) > 0.0
    assert float(sma_1d["net"]["val"]["tot"]) > 0.0
    assert float(sma_1d["net"]["val_60"]["tot"]) > 0.0

    return {
        "passed": True,
        "oos_candidates_evaluated": len(oos),
        "oos_candidates_positive": meta["oos_candidates_positive"],
        "parity_baselines": len(val["discovery_parity_gate"]),
        "forensic_trades_count": len(trades_34),
        "daily_donch55_val_tot": donch_1d["net"]["val"]["tot"],
        "daily_sma2050_val_tot": sma_1d["net"]["val"]["tot"],
    }


if __name__ == "__main__":
    summary = audit_val001_metrics()
    print(f"VAL-001 AUDIT PASSED: {json.dumps(summary)}")
