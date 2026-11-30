"""Unit tests for CS-02 (#171): MTF BB Space-Time Field library & Gate 1-5 cores."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP171_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "171-cs02-mtf-bb-field-and-gate1to5-cores"
RUN_PATH = EXP171_DIR / "run.py"
CONFIG_PATH = EXP171_DIR / "config.yaml"
METRICS_PATH = EXP171_DIR / "metrics.json"
RECORD_PATH = EXP171_DIR / "record.md"
PLOTS_DIR = EXP171_DIR / "plots"

_spec = importlib.util.spec_from_file_location("exp171_cs02_mod", str(RUN_PATH))
assert _spec is not None and _spec.loader is not None
exp171 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp171)

from src.mtf_bb_field import (
    DEFAULT_MTF_BB_SCALES,
    compute_mtf_bb_field_tensor,
    invert_ohlc_log_dual,
)


def _make_synthetic_1d_and_1m(n_days: int = 420, seed: int = 171) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate coherent synthetic daily and intrabar-1m-grid OHLC series."""
    rng = np.random.default_rng(seed)
    subs_per_day = 12
    idx_1m = pd.date_range("2024-01-01", periods=n_days * subs_per_day, freq="2h", tz="UTC")
    log_rets = rng.normal(0.0002, 0.011, size=len(idx_1m))
    close_1m = 50000.0 * np.exp(np.cumsum(log_rets))
    open_1m = np.concatenate([[50000.0], close_1m[:-1]])
    wick_hi = np.exp(np.abs(rng.normal(0.0, 0.004, size=len(idx_1m))))
    wick_lo = np.exp(-np.abs(rng.normal(0.0, 0.004, size=len(idx_1m))))
    high_1m = np.maximum(open_1m, close_1m) * wick_hi
    low_1m = np.minimum(open_1m, close_1m) * wick_lo

    df_1m = pd.DataFrame(
        {"open": open_1m, "high": high_1m, "low": low_1m, "close": close_1m},
        index=idx_1m,
    )
    df_1d = (
        df_1m.resample("1D", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    return df_1d, df_1m


def test_mtf_bb_field_tensor_causality_and_dual_symmetry():
    df_1d, _ = _make_synthetic_1d_and_1m(n_days=520, seed=171)
    base = compute_mtf_bb_field_tensor(df_1d)

    # 1. Causality: perturb tail bars >= idx[440] (beyond k=144 + win_sq=252 warmup at 394)
    cut_idx = 440
    df_pert = df_1d.copy()
    df_pert.iloc[cut_idx:, :] *= 1.45
    pert = compute_mtf_bb_field_tensor(df_pert)

    channels = ("width_raw", "width_norm", "sq_pct", "exp_rate", "pos", "slope_mid", "slope_up", "slope_lo", "curv_mid", "mode")
    for k in DEFAULT_MTF_BB_SCALES:
        for ch in channels:
            a = base["scales"][k][ch][:cut_idx]
            b = pert["scales"][k][ch][:cut_idx]
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            fin = np.isfinite(a)
            assert np.any(fin), f"Expected finite values before cut_idx for k={k} ch={ch}"
            assert np.max(np.abs(a[fin] - b[fin])) == 0.0

    # 2. Exact Dual Log-Symmetry across all 8 scales
    inv = compute_mtf_bb_field_tensor(invert_ohlc_log_dual(df_1d))
    for k in DEFAULT_MTF_BB_SCALES:
        sa = base["scales"][k]
        sb = inv["scales"][k]
        for ch in ("width_raw", "width_norm", "sq_pct", "exp_rate"):
            fin = np.isfinite(sa[ch]) & np.isfinite(sb[ch])
            assert np.max(np.abs(sb[ch][fin] - sa[ch][fin])) < 1e-11
        for ch in ("pos", "slope_mid", "curv_mid"):
            fin = np.isfinite(sa[ch]) & np.isfinite(sb[ch])
            assert np.max(np.abs(sb[ch][fin] + sa[ch][fin])) < 1e-11
        fin_ul = np.isfinite(sa["slope_up"]) & np.isfinite(sb["slope_lo"])
        assert np.max(np.abs(sb["slope_up"][fin_ul] + sa["slope_lo"][fin_ul])) < 1e-11
        assert np.max(np.abs(sb["slope_lo"][fin_ul] + sa["slope_up"][fin_ul])) < 1e-11

        fin_m = np.isfinite(sa["mode"]) & np.isfinite(sb["mode"])
        expected_b = np.where(np.abs(sa["mode"][fin_m]) == 2.0, -sa["mode"][fin_m], sa["mode"][fin_m])
        assert int(np.sum(sb["mode"][fin_m] != expected_b)) == 0


def test_mtf_bb_field_timeframe_agnostic_custom_scales():
    rng = np.random.default_rng(77)
    idx_4h = pd.date_range("2025-01-01", periods=600, freq="4h", tz="UTC")
    close = 80000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=len(idx_4h))))
    open_p = np.concatenate([[80000.0], close[:-1]])
    high = np.maximum(open_p, close) * 1.003
    low = np.minimum(open_p, close) * 0.997
    df_4h = pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close}, index=idx_4h)

    custom_scales = (8, 21, 55)
    t_a = compute_mtf_bb_field_tensor(df_4h, scales=custom_scales, atr_period=14)
    t_b = compute_mtf_bb_field_tensor(invert_ohlc_log_dual(df_4h), scales=custom_scales, atr_period=14)

    assert tuple(t_a["scales"].keys()) == custom_scales
    for k in custom_scales:
        fin_w = np.isfinite(t_a["scales"][k]["width_norm"])
        fin_p = np.isfinite(t_a["scales"][k]["pos"])
        assert np.max(np.abs(t_b["scales"][k]["width_norm"][fin_w] - t_a["scales"][k]["width_norm"][fin_w])) < 1e-11
        assert np.max(np.abs(t_b["scales"][k]["pos"][fin_p] + t_a["scales"][k]["pos"][fin_p])) < 1e-11


def test_cs02_core_strategies_causality_and_dual_symmetry():
    df_1d, df_1m = _make_synthetic_1d_and_1m(n_days=420, seed=2026)
    ts_1m_sec = exp171.to_unix_sec(pd.DatetimeIndex(df_1m.index))
    o_1m = df_1m["open"].to_numpy(dtype=float)
    lh_1m = np.log(df_1m["high"].to_numpy(dtype=float))
    ll_1m = np.log(df_1m["low"].to_numpy(dtype=float))
    tensor = compute_mtf_bb_field_tensor(df_1d)

    def _run_subset(d1d, d1m, tens):
        ts_m = exp171.to_unix_sec(pd.DatetimeIndex(d1m.index))
        om = d1m["open"].to_numpy(dtype=float)
        lhm = np.log(d1m["high"].to_numpy(dtype=float))
        llm = np.log(d1m["low"].to_numpy(dtype=float))
        return {
            "CS2_E3": exp171.sim_cs2_consensus_hysteresis(d1d, ts_m, om, lhm, llm, "tsmom", vol_norm=True),
            "CS2_A3": exp171.sim_cs2_donch_log(d1d, ts_m, om, lhm, llm, n_in=55, n_out=20, k_trail=4.5),
            "CS2_F1": exp171.sim_cs2_mtf_bb_field_core(d1d, tens, ts_m, om, lhm, llm, vol_norm=False, k_trail=4.5),
        }

    base = _run_subset(df_1d, df_1m, tensor)

    # Causality check before day 340
    cut_ts = df_1d.index[340]
    cut_sec = int(exp171.to_unix_sec(pd.DatetimeIndex([cut_ts]))[0])
    df_1d_p = df_1d.copy()
    df_1m_p = df_1m.copy()
    df_1d_p.loc[df_1d_p.index >= cut_ts] *= 1.45
    df_1m_p.loc[df_1m_p.index >= cut_ts] *= 1.45
    pert = _run_subset(df_1d_p, df_1m_p, compute_mtf_bb_field_tensor(df_1d_p))
    for k_name in base:
        pre_a = [t for t in base[k_name] if t["exit_sec"] < cut_sec]
        pre_b = [t for t in pert[k_name] if t["exit_sec"] < cut_sec]
        assert len(pre_a) == len(pre_b)
        for ta, tb in zip(pre_a, pre_b):
            assert ta["side"] == tb["side"]
            assert abs(ta["net_ret_40"] - tb["net_ret_40"]) == 0.0

    # Dual symmetry check
    p0 = float(df_1d["close"].iloc[0])
    df_1d_inv = invert_ohlc_log_dual(df_1d, p0=p0)
    df_1m_inv = invert_ohlc_log_dual(df_1m, p0=p0)
    inv = _run_subset(df_1d_inv, df_1m_inv, compute_mtf_bb_field_tensor(df_1d_inv))
    for k_name in base:
        assert len(base[k_name]) == len(inv[k_name]) > 0
        for ta, tb in zip(base[k_name], inv[k_name]):
            assert ta["t0_sec"] == tb["t0_sec"]
            assert ta["entry_sec"] == tb["entry_sec"]
            assert ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] != tb["side"]
            assert abs(ta["weight"] - tb["weight"]) < 1e-10


def test_holdout_seal_enforced():
    ok_idx = pd.date_range("2026-03-30", "2026-03-31 23:00:00", freq="1h", tz="UTC")
    exp171.assert_holdout_sealed(ok_idx)

    bad_idx = pd.date_range("2026-03-31 23:00:00", "2026-04-01 00:00:00", freq="1h", tz="UTC")
    with pytest.raises(ValueError, match="FINAL HOLDOUT VIOLATION"):
        exp171.assert_holdout_sealed(bad_idx)


def test_exp171_archived_artifacts_and_audited_metrics():
    assert CONFIG_PATH.exists()
    assert METRICS_PATH.exists()
    assert RECORD_PATH.exists()
    for pname in (
        "obs_cs02_gate1_to_gate5_scorecard.png",
        "obs_cs02_mtf_bb_field_anatomy_2024_2026.png",
        "obs_cs02_mtf_bb_ribbon_case_snapshots.png",
    ):
        p = PLOTS_DIR / pname
        assert p.exists() and p.stat().st_size > 10000

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["issue"] == 171
    assert cfg["holdout_partition"].startswith("Final Holdout (>= 2026-04-01)")

    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert m["holdout_sealed_after"] == "2026-04-01"
    inv = m["invariants"]
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["bb_tensor_causality_max_diff"] == 0.0
    assert inv["bb_tensor_mode_mismatches"] == 0
    assert inv["bb_tensor_even_max_err"] < 1e-11
    assert inv["bb_tensor_odd_max_err"] < 1e-11

    e3 = m["strategies"]["CS2_E3_TSMOM_Deadzone"]
    assert e3["full_40bps"]["n"] == 43
    assert e3["full_40bps"]["pf"] == 3.53
    assert e3["full_40bps"]["tot"] == 447.68
    assert e3["mtm_calmar"] == 2.96
    assert e3["bootstrap_p"] == 0.0415
    assert e3["pos_blocks_mtm"] == 5
    assert e3["pos_blocks_purged"] == 5
    assert all(e3["gates"].values())

    a3 = m["strategies"]["CS2_A3_D55_Hybrid_D20_Ch45"]
    assert a3["mtm_mdd"] == -61.59
    assert a3["mtm_calmar"] == 3.36
    assert a3["bootstrap_p"] == 0.0485

    arch = m["part_b_mtf_bb_analysis"]["archetype_forward_returns"]["Full_2020_2026"]
    assert arch["S1_Squeeze_Break_Up"]["n"] == 33
    assert arch["S1_Squeeze_Break_Up"]["dir_20d_mean"] == -7.75
    assert arch["S3_Parallel_Bull_Walk"]["n"] == 101
    assert arch["S3_Parallel_Bull_Walk"]["dir_20d_mean"] == 6.79
