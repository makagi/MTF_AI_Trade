"""Unit & archived-invariant regression tests for CS-09 (Issue #190)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "190-cs09-ideal-information-predictability-map"


def _load_exp190():
    spec = importlib.util.spec_from_file_location("exp190_run", str(EXP_DIR / "run.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_ohlc(n_bars: int = 800, seed: int = 190) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01 00:00:00+00:00", periods=n_bars, freq="4h")
    t_arr = np.linspace(0.0, 14.0 * np.pi, n_bars)
    rets = 0.008 * np.sin(t_arr) + rng.normal(0.0, 0.009, size=n_bars)
    close = 30000.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[30000.0], close[:-1]])
    spread = np.abs(rng.normal(0.005, 0.002, size=n_bars)) + 0.0005
    high = np.maximum(open_, close) * np.exp(spread)
    low = np.minimum(open_, close) * np.exp(-spread)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def test_archived_cs09_metrics_invariants_and_plots() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 190
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    inv = metrics["invariants"]
    assert inv["feature_causality_max_diff"] == 0.0
    assert inv["oos_pred_causality_max_diff"] == 0.0
    assert inv["zigzag_pivot_mismatch"] == 0
    assert inv["feature_dual_sym_max_err"] < 1e-10
    assert inv["oos_pred_dual_sym_max_err"] < 1e-10
    for tk, err in inv["target_dual_sym_errs"].items():
        assert err < 1e-10, f"Target dual-symmetry failed on {tk}: {err}"

    # Verify structural hierarchy result in archived predictability_map
    pm = {(r["target"], r["family"]): r for r in metrics["predictability_map"]}
    assert pm[("Y_I2_log_rv7d", "F_All_ScaleFree")]["pos_ic_blocks"] == 5
    assert pm[("Y_I4_exhaust", "F_All_ScaleFree")]["oos_auroc"] > 0.70
    assert pm[("Y_I3_lvl_hold", "F_All_ScaleFree")]["oos_auroc"] > 0.60
    assert pm[("Y_I1_fp3_pm", "F_All_ScaleFree")]["oos_brier_skill_pct"] < 0.0

    for fname in (
        "obs_cs09_oracle_predictability_map.png",
        "obs_cs09_block_stability_and_econ_lift.png",
        "obs_cs09_oracle_vs_proxy_timeline_cases.png",
    ):
        assert (EXP_DIR / "plots" / fname).is_file()


def test_symmetric_log_zigzag_and_newton_logreg_dual_symmetry() -> None:
    mod = _load_exp190()
    df = _make_synthetic_ohlc(n_bars=800, seed=190)
    p0 = float(df["close"].iloc[0])
    df_inv = mod.invert_ohlc_log_dual(df, p0=p0)

    zz_a = mod.compute_symmetric_log_zigzag(
        np.log(df["high"].to_numpy()), np.log(df["low"].to_numpy()), np.log(df["close"].to_numpy()), delta_log=0.06
    )
    zz_b = mod.compute_symmetric_log_zigzag(
        np.log(df_inv["high"].to_numpy()), np.log(df_inv["low"].to_numpy()), np.log(df_inv["close"].to_numpy()), delta_log=0.06
    )
    assert len(zz_a["pivots"]) > 5
    assert len(zz_a["pivots"]) == len(zz_b["pivots"])
    for pa, pb in zip(zz_a["pivots"], zz_b["pivots"]):
        assert pa["idx"] == pb["idx"]
        assert pa["dir"] == -pb["dir"]
        assert pa["confirm_idx"] == pb["confirm_idx"]
    assert np.nanmax(np.abs(zz_a["time_to_rev"] - zz_b["time_to_rev"])) == 0.0
    assert np.nanmax(np.abs(zz_a["rem_amp_frac"] - zz_b["rem_amp_frac"])) < 1e-12

    # Zero-intercept odd logistic symmetry under (x, y) -> (-x, -y)
    rng = np.random.default_rng(7)
    x_tr = rng.normal(size=(300, 6))
    y_tr = np.where(rng.uniform(size=300) > 0.5, 1.0, -1.0)
    x_te = rng.normal(size=(80, 6))
    p_a, _ = mod.fit_predict_odd_logreg(x_tr, y_tr, x_te, l2=15.0)
    p_b, _ = mod.fit_predict_odd_logreg(-x_tr, -y_tr, -x_te, l2=15.0)
    assert np.max(np.abs(p_a + p_b - 1.0)) < 1e-12
