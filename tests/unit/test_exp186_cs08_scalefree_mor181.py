"""Unit & archived-invariant regression tests for CS-08 (Issue #186)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "186-cs08-scalefree-mor181-and-shallow-wave2"


def _load_exp186():
    spec = importlib.util.spec_from_file_location("exp186_run", str(EXP_DIR / "run.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_ohlc(n_bars: int = 2400, seed: int = 186) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx_1h = pd.date_range("2022-01-01 00:00:00+00:00", periods=n_bars, freq="1h")
    rets = rng.normal(0.0001, 0.008, size=n_bars)
    rets[400] -= 0.12
    rets[900] += 0.10
    close = 30000.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[30000.0], close[:-1]])
    spread = np.abs(rng.normal(0.004, 0.002, size=n_bars)) + 0.0005
    high = np.maximum(open_, close) * np.exp(spread)
    low = np.minimum(open_, close) * np.exp(-spread)
    df_1h = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx_1h)
    df_4h = (
        df_1h.resample("4h", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    return df_1h, df_4h


def test_archived_cs08_metrics_invariants_and_baseline_repro() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 186
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    inv = metrics["invariants"]
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["feature_causality_max_diff"] == 0.0
    assert inv["episode_mirror_mismatch"] == 0
    assert inv["feature_dual_sym_max_err"] < 1e-10
    assert metrics["max_1m_mtm_align_err"] < 1e-4

    # Verify CS6_P3 exact reproduction inside CS-08 (< 1e-2 tolerance)
    p3 = metrics["strategies"]["CS6_P3_4Layer_Unified_C1_S1_R3"]
    assert abs(p3["mtm_calmar"] - 4.08) < 1e-2
    assert abs(p3["full_40bps"]["tot"] - 246.08) < 1e-2

    # Verify 100% dual symmetry across all 14 audited strategies
    for nm, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"Mirror flip failed on {nm}"
        assert info["max_weight_diff"] < 1e-10, f"Mirror weight mismatch on {nm}"

    for fname in (
        "obs_cs08_scalefree_vs_fixed_and_shallow_wave2.png",
        "obs_cs08_portfolio_scorecard_and_plateau.png",
        "obs_cs08_real_market_cases_scalefree.png",
    ):
        assert (EXP_DIR / "plots" / fname).is_file()


def test_scalefree_cliff_density_and_4h_anchor_causality_and_symmetry() -> None:
    mod = _load_exp186()
    df_1h, df_4h = _make_synthetic_ohlc(n_bars=2400, seed=186)
    p0 = float(df_1h["close"].iloc[0])
    df_1h_inv = mod.invert_ohlc_log_dual(df_1h, p0=p0)
    df_4h_inv = mod.invert_ohlc_log_dual(df_4h, p0=p0)

    # Causality on 1H cliff density + extended pyramid
    cut = int(0.70 * len(df_1h))
    df_1h_p = df_1h.copy()
    df_1h_p.iloc[cut:] = df_1h_p.iloc[cut:] * 1.45

    def _calc_1h(d: pd.DataFrame):
        pyr = mod.compute_mtf_bb_pyramid(d, scales=mod.EXT_1H_SCALES)
        cl = mod.compute_multiscale_cliff_density(pyr["lc"], pyr["atr20"], cliff_scales=mod.CLIFF_1H_SCALES)
        return pyr, cl

    pyr_a, cl_a = _calc_1h(df_1h)
    pyr_p, cl_p = _calc_1h(df_1h_p)
    assert np.nanmax(np.abs(cl_a["sf_cliff_density"][:cut] - cl_p["sf_cliff_density"][:cut])) == 0.0
    assert np.nanmax(np.abs(pyr_a["channels"]["pos"]["continuum"][:cut] - pyr_p["channels"]["pos"]["continuum"][:cut])) == 0.0

    # Symmetry on 1H cliff density & extended pyramid
    pyr_i, cl_i = _calc_1h(df_1h_inv)
    assert np.nanmax(np.abs(cl_a["sf_cliff_density"] - cl_i["sf_cliff_density"])) < 1e-10
    assert np.nanmax(np.abs(cl_a["sf_cliff_max_mag"] - cl_i["sf_cliff_max_mag"])) < 1e-10
    assert np.nanmax(np.abs(pyr_a["channels"]["pos"]["continuum"] + pyr_i["channels"]["pos"]["continuum"])) < 1e-10

    # Causality & Symmetry on 4H scale-free anchor
    cut4 = int(0.70 * len(df_4h))
    df_4h_p = df_4h.copy()
    df_4h_p.iloc[cut4:] = df_4h_p.iloc[cut4:] * 1.45
    pyr4_a = mod.compute_mtf_bb_pyramid(df_4h)
    pyr4_p = mod.compute_mtf_bb_pyramid(df_4h_p)
    pyr4_i = mod.compute_mtf_bb_pyramid(df_4h_inv)
    anc_a = mod.build_scalefree_4h_anchor(df_4h, pyr4_a)
    anc_p = mod.build_scalefree_4h_anchor(df_4h_p, pyr4_p)
    anc_i = mod.build_scalefree_4h_anchor(df_4h_inv, pyr4_i)

    assert np.nanmax(np.abs(anc_a["l_swing_up_sf"][:cut4] - anc_p["l_swing_up_sf"][:cut4])) == 0.0
    assert np.array_equal(anc_a["cand_dir_sf"][:cut4], anc_p["cand_dir_sf"][:cut4])
    assert np.array_equal(anc_a["cand_dir_sf"], -anc_i["cand_dir_sf"])
    assert np.nanmax(np.abs(anc_a["l_swing_up_sf"] + anc_i["l_swing_dn_sf"] - 2.0 * np.log(p0))) < 1e-10
