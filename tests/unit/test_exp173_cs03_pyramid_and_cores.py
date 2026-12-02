"""Unit tests for CS-03 (#173): 5-Layer MTF BB Pyramid Convolution & Core Evolution."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP173_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "173-cs03-pyramid-convolution-and-core-evolution"
RUN_PATH = EXP173_DIR / "run.py"
CONFIG_PATH = EXP173_DIR / "config.yaml"
METRICS_PATH = EXP173_DIR / "metrics.json"
RECORD_PATH = EXP173_DIR / "record.md"
PLOTS_DIR = EXP173_DIR / "plots"

_spec = importlib.util.spec_from_file_location("exp173_cs03_mod", str(RUN_PATH))
assert _spec is not None and _spec.loader is not None
exp173 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp173)

from src.mtf_bb_field import (
    DEFAULT_PYRAMID_SCALES,
    PYRAMID_CHANNELS,
    compute_mtf_bb_pyramid,
    invert_ohlc_log_dual,
)


def _make_synthetic_1d_and_1m(n_days: int = 520, seed: int = 173) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate coherent synthetic daily and intrabar OHLC series."""
    rng = np.random.default_rng(seed)
    subs_per_day = 12
    idx_1m = pd.date_range("2024-01-01", periods=n_days * subs_per_day, freq="2h", tz="UTC")
    log_rets = rng.normal(0.0002, 0.011, size=len(idx_1m))
    close_1m = 55000.0 * np.exp(np.cumsum(log_rets))
    open_1m = np.concatenate([[55000.0], close_1m[:-1]])
    wick_hi = np.exp(np.abs(rng.normal(0.0, 0.004, size=len(idx_1m))))
    wick_lo = np.exp(-np.abs(rng.normal(0.0, 0.004, size=len(idx_1m))))
    high_1m = np.maximum(open_1m, close_1m) * wick_hi
    low_1m = np.minimum(open_1m, close_1m) * wick_lo

    df_1m = pd.DataFrame({"open": open_1m, "high": high_1m, "low": low_1m, "close": close_1m}, index=idx_1m)
    df_1d = (
        df_1m.resample("1D", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    return df_1d, df_1m


def test_mtf_bb_pyramid_geometry_causality_and_dual_symmetry():
    df_1d, _ = _make_synthetic_1d_and_1m(n_days=520, seed=173)
    base = compute_mtf_bb_pyramid(df_1d, scales=DEFAULT_PYRAMID_SCALES)

    # Geometry: 9 -> 7 -> 5 -> 3 -> 1
    assert [ly.shape[1] for ly in base["channels"]["pos"]["layers"]] == [9, 7, 5, 3, 1]

    # Causality: perturb >= idx[440] (past k=144 + win_sq=252 warmup)
    cut_idx = 440
    df_pert = df_1d.copy()
    df_pert.iloc[cut_idx:, :] *= 1.45
    pert = compute_mtf_bb_pyramid(df_pert, scales=DEFAULT_PYRAMID_SCALES)

    for ch in PYRAMID_CHANNELS:
        for l_idx in range(5):
            a = base["channels"][ch]["layers"][l_idx][:cut_idx]
            b = pert["channels"][ch]["layers"][l_idx][:cut_idx]
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            fin = np.isfinite(a)
            assert np.any(fin)
            assert np.max(np.abs(a[fin] - b[fin])) == 0.0
        for vec_k in ("continuum", "root", "fast", "meso", "macro", "shear"):
            a = base["channels"][ch][vec_k][:cut_idx]
            b = pert["channels"][ch][vec_k][:cut_idx]
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            fin = np.isfinite(a)
            assert np.any(fin)
            assert np.max(np.abs(a[fin] - b[fin])) == 0.0

    # Dual Log-Symmetry
    inv = compute_mtf_bb_pyramid(invert_ohlc_log_dual(df_1d), scales=DEFAULT_PYRAMID_SCALES)
    even_chs = {"width_norm", "sq_pct", "exp_rate"}
    for ch in PYRAMID_CHANNELS:
        sgn = -1.0 if ch in even_chs else 1.0
        tol = 1e-10 if ch == "exp_rate" else 1e-11
        for l_idx in range(5):
            a = base["channels"][ch]["layers"][l_idx]
            b = inv["channels"][ch]["layers"][l_idx]
            fin = np.isfinite(a) & np.isfinite(b)
            assert np.max(np.abs(b[fin] + sgn * a[fin])) < tol
        for vec_k in ("continuum", "root", "fast", "meso", "macro", "shear"):
            a = base["channels"][ch][vec_k]
            b = inv["channels"][ch][vec_k]
            fin = np.isfinite(a) & np.isfinite(b)
            assert np.max(np.abs(b[fin] + sgn * a[fin])) < tol


def test_mtf_bb_pyramid_timeframe_agnostic_and_validation():
    rng = np.random.default_rng(1730)
    idx_4h = pd.date_range("2025-01-01", periods=500, freq="4h", tz="UTC")
    close = 70000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=len(idx_4h))))
    open_p = np.concatenate([[70000.0], close[:-1]])
    df_4h = pd.DataFrame(
        {"open": open_p, "high": np.maximum(open_p, close) * 1.004, "low": np.minimum(open_p, close) * 0.996, "close": close},
        index=idx_4h,
    )

    with pytest.raises(ValueError, match="odd length >= 3"):
        compute_mtf_bb_pyramid(df_4h, scales=(5, 8, 13, 21))

    pyr4h = compute_mtf_bb_pyramid(df_4h, scales=(5, 13, 21, 55, 89), atr_period=14)
    assert [ly.shape[1] for ly in pyr4h["channels"]["pos"]["layers"]] == [5, 3, 1]


def test_cs03_strategies_causality_and_dual_symmetry():
    df_1d, df_1m = _make_synthetic_1d_and_1m(n_days=420, seed=99)

    def _run_subset(d1d: pd.DataFrame, d1m: pd.DataFrame) -> dict[str, list[dict]]:
        ts_m = exp173.to_unix_sec(pd.DatetimeIndex(d1m.index))
        om = d1m["open"].to_numpy(dtype=float)
        lhm = np.log(d1m["high"].to_numpy(dtype=float))
        llm = np.log(d1m["low"].to_numpy(dtype=float))
        pyr = compute_mtf_bb_pyramid(d1d)
        tr_e3 = exp173.sim_cs2_consensus_hysteresis(d1d, ts_m, om, lhm, llm, "tsmom", vol_norm=False)
        tr_a3 = exp173.sim_cs2_donch_log(d1d, ts_m, om, lhm, llm, n_in=55, n_out=20, k_trail=4.5)
        return {
            "P1": exp173._sim_pyramid_core(d1d, pyr, ts_m, om, lhm, llm, "P1", k_trail=4.5),
            "S1": exp173._sim_tsmom_with_overlay(d1d, pyr, ts_m, om, lhm, llm, overlay="shield_ch45"),
            "M1": exp173._sim_tsmom_with_overlay(d1d, pyr, ts_m, om, lhm, llm, vol_cap125=True),
            "M2": exp173._build_blend_trades(tr_e3, tr_a3),
        }

    base = _run_subset(df_1d, df_1m)

    cut_ts = df_1d.index[340]
    cut_sec = int(exp173.to_unix_sec(pd.DatetimeIndex([cut_ts]))[0])
    df_1d_p = df_1d.copy()
    df_1m_p = df_1m.copy()
    df_1d_p.loc[df_1d_p.index >= cut_ts] *= 1.45
    df_1m_p.loc[df_1m_p.index >= cut_ts] *= 1.45
    pert = _run_subset(df_1d_p, df_1m_p)
    for nm in base:
        pre_a = [t for t in base[nm] if t["exit_sec"] < cut_sec]
        pre_b = [t for t in pert[nm] if t["exit_sec"] < cut_sec]
        assert len(pre_a) == len(pre_b)
        for ta, tb in zip(pre_a, pre_b):
            assert ta["side"] == tb["side"]
            assert abs(ta["net_ret_40"] - tb["net_ret_40"]) == 0.0

    p0 = float(df_1d["close"].iloc[0])
    inv = _run_subset(invert_ohlc_log_dual(df_1d, p0=p0), invert_ohlc_log_dual(df_1m, p0=p0))
    for nm in base:
        assert len(base[nm]) == len(inv[nm]) > 0
        for ta, tb in zip(base[nm], inv[nm]):
            assert ta["t0_sec"] == tb["t0_sec"]
            assert ta["entry_sec"] == tb["entry_sec"]
            assert ta["exit_sec"] == tb["exit_sec"]
            assert ta["side"] != tb["side"]
            assert abs(ta["weight"] - tb["weight"]) < 1e-10


def test_exp173_archived_artifacts_and_audited_metrics():
    assert CONFIG_PATH.exists() and METRICS_PATH.exists() and RECORD_PATH.exists()
    for pname in (
        "obs_cs03_pyramid_cores_scorecard.png",
        "obs_cs03_pyramid_field_anatomy_2024_2026.png",
        "obs_cs03_pyramid_case_decomposition.png",
    ):
        p = PLOTS_DIR / pname
        assert p.exists() and p.stat().st_size > 10000

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["issue"] == 173
    assert cfg["holdout_partition"].startswith("Final Holdout (>= 2026-04-01)")
    assert len(cfg["open_challenges"]) == 5

    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert m["holdout_sealed_after"] == "2026-04-01"
    inv = m["invariants"]
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["pyramid_causality_max_diff"] == 0.0
    assert inv["pyramid_odd_max_err"] < 1e-11
    assert inv["pyramid_even_max_err"] < 1e-10

    m2 = m["strategies"]["CS3_M2_Blend_50E3_50A3"]
    assert m2["full_40bps"]["n"] == 78
    assert m2["full_40bps"]["tot"] == 327.38
    assert m2["mtm_mdd"] == -92.35
    assert m2["mtm_calmar"] == 3.55
    assert m2["pos_blocks_purged"] == 6
    assert m2["bootstrap_p"] == 0.033

    m1 = m["strategies"]["CS3_M1_E3_VolNorm_Cap125"]
    assert m1["full_40bps"]["tot"] == 541.09
    assert m1["mtm_calmar"] == 2.95
    assert all(m1["gates"].values())

    s1 = m["strategies"]["CS3_S1_E3_PyrShield_Ch45"]
    assert s1["mtm_calmar"] == 3.78
    assert s1["mtm_mdd"] == -71.32

    pstates = m["part_b_pyramid_analysis"]["pyramid_states_forward"]["Full_2020_2026"]
    assert pstates["P3_Aligned_Pyramid_Walk"]["n"] == 474
    assert pstates["P3_Aligned_Pyramid_Walk"]["dir_20d_mean"] == 3.98
    assert pstates["P4_FastShear_Exhaustion"]["n"] == 0
