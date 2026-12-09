"""Unit & archived-invariant regression tests for CS-12 (Issue #196)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "196-cs12-info-usage-vs-missing-info"


def _load_exp196():
    spec = importlib.util.spec_from_file_location("exp196_run", str(EXP_DIR / "run.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_1d(n_bars: int = 420, seed: int = 196) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01 00:00:00+00:00", periods=n_bars, freq="1D")
    t_arr = np.linspace(0.0, 12.0 * np.pi, n_bars)
    rets = 0.015 * np.sin(t_arr) + rng.normal(0.0, 0.02, size=n_bars)
    close = 30000.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[30000.0], close[:-1]])
    spread = np.abs(rng.normal(0.015, 0.006, size=n_bars)) + 0.001
    high = np.maximum(open_, close) * np.exp(spread)
    low = np.minimum(open_, close) * np.exp(-spread)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def test_archived_cs12_metrics_invariants_diagnostics_and_plots() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 196
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert metrics["max_1m_mtm_align_err"] < 1e-4

    inv = metrics["invariants"]
    assert inv["macro_chop_causality_max_diff"] == 0.0
    assert inv["sa_sd_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["macro_chop_dual_sym_err"] < 1e-10
    assert inv["sa_sd_dual_sym_err"] < 1e-10
    assert len(inv["strategy_dual_symmetry"]) == 12
    for nm, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"Dual-symmetry flip failed on {nm}"
        assert info["max_weight_diff"] < 1e-10, f"Dual-symmetry weight diff on {nm}"

    strats = metrics["strategies"]
    assert strats["CS12_P3_Usage_Plus_MacroBox"]["mtm_calmar"] >= 5.0
    assert strats["CS12_P3_Usage_Plus_MacroBox"]["mtm_mdd"] > -38.5
    assert strats["CS12_P2_Usage_Full"]["b26_oos"]["calmar"] >= 2.15
    assert strats["CS12_R3_CurvRollTrail"]["b26_oos"]["pos_blocks"] == 5
    assert strats["CS12_R3_BestUsage"]["full_60bps"]["tot"] > 20.0
    assert len(metrics["plateau_4x4"]) == 16

    diag = metrics["diagnostics"]
    assert diag["missing_info_block_profiles"]["B4_PostHalving_ChopBull"]["mean_sf_macro_chop_z"] > 0.5
    assert (
        diag["shakeout_conversion"]["CS12_R3_SA_1DShield"]["shakeout_count"]
        < diag["shakeout_conversion"]["CS11_R3_Cliff50_TrailTight"]["shakeout_count"]
    )

    for fname in (
        "obs_cs12_4h_shakeout_fix_and_1d_sizing.png",
        "obs_cs12_missing_info_macro_box_anatomy.png",
        "obs_cs12_portfolio_frontier_and_plateau.png",
    ):
        assert (EXP_DIR / "plots" / fname).is_file(), f"Missing plot {fname}"


def test_scalefree_macro_chop_1d_causality_and_even_symmetry() -> None:
    mod = _load_exp196()
    df_1d = _make_synthetic_1d(n_bars=420, seed=196)
    p0 = float(df_1d["close"].iloc[0])
    df_inv = mod.invert_ohlc_log_dual(df_1d, p0=p0)

    lc_a = np.log(df_1d["close"].to_numpy(dtype=float))
    slp_a = pd.Series(lc_a).diff(13).to_numpy(dtype=float)
    mc_a = mod.compute_scalefree_macro_chop_1d(df_1d, slp_a)

    # Future-shock causality
    cut = 280
    df_p = df_1d.copy()
    df_p.iloc[cut:] = df_p.iloc[cut:] * 1.45
    lc_p = np.log(df_p["close"].to_numpy(dtype=float))
    slp_p = pd.Series(lc_p).diff(13).to_numpy(dtype=float)
    mc_p = mod.compute_scalefree_macro_chop_1d(df_p, slp_p)
    assert float(np.max(np.abs(mc_a["sf_macro_chop_z"][:cut] - mc_p["sf_macro_chop_z"][:cut]))) == 0.0

    # Exact EVEN dual log-symmetry (slp flips sign under inversion)
    lc_i = np.log(df_inv["close"].to_numpy(dtype=float))
    slp_i = pd.Series(lc_i).diff(13).to_numpy(dtype=float)
    mc_i = mod.compute_scalefree_macro_chop_1d(df_inv, slp_i)
    assert float(np.max(np.abs(mc_a["sf_macro_chop_z"] - mc_i["sf_macro_chop_z"]))) < 1e-10
    assert float(np.nanmax(np.abs(mc_a["box_in_macro"] - mc_i["box_in_macro"]))) < 1e-10
