"""Unit tests for CS-07 (#184): Post-Squeeze Floor-Tap & Ultra-Long SMA Drop-Out Cliff."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP184_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "184-cs07-squeeze-wave2-floor-tap-and-dropout-cliff"
RUN_PATH = EXP184_DIR / "run.py"
CONFIG_PATH = EXP184_DIR / "config.yaml"
METRICS_PATH = EXP184_DIR / "metrics.json"
RECORD_PATH = EXP184_DIR / "record.md"
PLOTS_DIR = EXP184_DIR / "plots"

_spec = importlib.util.spec_from_file_location("exp184_cs07_mod", str(RUN_PATH))
assert _spec is not None and _spec.loader is not None
exp184 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp184)

from src.mtf_bb_field import calc_log_atr, invert_ohlc_log_dual


def _make_synthetic_1h(n_bars: int = 1500, seed: int = 184) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n_bars, freq="1h", tz="UTC")
    rets = rng.normal(0.0, 0.008, size=n_bars)
    # Inject a tight low-vol squeeze, initial expansion, and deep pullback
    rets[700:740] = rng.normal(0.0, 0.0012, size=40)
    rets[740:748] = 0.015
    rets[749:757] = -0.018
    rets[758:770] = 0.012
    close = 30000.0 * np.exp(np.cumsum(rets))
    open_p = np.concatenate([[30000.0], close[:-1]])
    wick_hi = np.exp(np.abs(rng.normal(0.0, 0.0025, size=n_bars)))
    wick_lo = np.exp(-np.abs(rng.normal(0.0, 0.0025, size=n_bars)))
    return pd.DataFrame(
        {
            "open": open_p,
            "high": np.maximum(open_p, close) * wick_hi,
            "low": np.minimum(open_p, close) * wick_lo,
            "close": close,
        },
        index=idx,
    )


def test_ultralong_dropout_cliff_causality_and_dual_symmetry():
    df = _make_synthetic_1h(n_bars=1200, seed=184)
    lh = np.log(df["high"].to_numpy(dtype=float))
    ll = np.log(df["low"].to_numpy(dtype=float))
    lc = np.log(df["close"].to_numpy(dtype=float))
    atr = calc_log_atr(lh, ll, lc, period=20)

    cliffs_base = exp184.compute_ultralong_dropout_cliff(lc, atr, windows=(144, 233, 377))

    # Tail shock >= cut_idx -> history < cut_idx must be 0.0 diff
    cut_idx = 900
    df_s = df.copy()
    df_s.iloc[cut_idx:, :] *= 1.55
    lh_s = np.log(df_s["high"].to_numpy(dtype=float))
    ll_s = np.log(df_s["low"].to_numpy(dtype=float))
    lc_s = np.log(df_s["close"].to_numpy(dtype=float))
    atr_s = calc_log_atr(lh_s, ll_s, lc_s, period=20)
    cliffs_s = exp184.compute_ultralong_dropout_cliff(lc_s, atr_s, windows=(144, 233, 377))

    for w_n in (144, 233, 377):
        for key in ("post_cliff", "pre_cliff", "do_margin"):
            a = cliffs_base[w_n][key][:cut_idx]
            b = cliffs_s[w_n][key][:cut_idx]
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            fin = np.isfinite(a)
            assert np.any(fin)
            assert np.max(np.abs(a[fin] - b[fin])) == 0.0

    # Dual log-inversion -> every signed cliff and margin flips sign (< 1e-11)
    df_d = invert_ohlc_log_dual(df)
    lh_d = np.log(df_d["high"].to_numpy(dtype=float))
    ll_d = np.log(df_d["low"].to_numpy(dtype=float))
    lc_d = np.log(df_d["close"].to_numpy(dtype=float))
    atr_d = calc_log_atr(lh_d, ll_d, lc_d, period=20)
    cliffs_d = exp184.compute_ultralong_dropout_cliff(lc_d, atr_d, windows=(144, 233, 377))

    for w_n in (144, 233, 377):
        for key in ("post_cliff", "pre_cliff", "do_margin", "gap_past_atr", "gap_after_atr"):
            a = cliffs_base[w_n][key]
            b = cliffs_d[w_n][key]
            fin = np.isfinite(a) & np.isfinite(b)
            assert np.max(np.abs(a[fin] + b[fin])) < 1e-11


def test_squeeze_wave2_detector_causality_and_dual_symmetry():
    df = _make_synthetic_1h(n_bars=1500, seed=1840)
    eps = exp184.detect_squeeze_wave2_floor_taps(df)
    assert len(eps) > 0

    cut_idx = 1000
    df_s = df.copy()
    df_s.iloc[cut_idx:, :] *= 1.45
    eps_s = exp184.detect_squeeze_wave2_floor_taps(df_s)
    pre_a = [e for e in eps if e["u_tap"] < cut_idx and (e["v_reig"] < 0 or e["v_reig"] < cut_idx)]
    pre_b = [e for e in eps_s if e["u_tap"] < cut_idx and (e["v_reig"] < 0 or e["v_reig"] < cut_idx)]
    assert len(pre_a) == len(pre_b)
    for ea, eb in zip(pre_a, pre_b):
        assert ea["dir"] == eb["dir"] and ea["u_tap"] == eb["u_tap"]
        assert abs(ea["above_sq_floor_atr"] - eb["above_sq_floor_atr"]) == 0.0

    eps_d = exp184.detect_squeeze_wave2_floor_taps(invert_ohlc_log_dual(df))
    assert len(eps) == len(eps_d)
    for ea, ed in zip(eps, eps_d):
        assert ea["u_tap"] == ed["u_tap"]
        assert ea["dir"] == -ed["dir"]
        assert ea["v_reig"] == ed["v_reig"]
        assert abs(ea["above_sq_floor_atr"] - ed["above_sq_floor_atr"]) < 1e-11


def test_exp184_archived_artifacts_and_audited_metrics():
    assert CONFIG_PATH.exists() and METRICS_PATH.exists() and RECORD_PATH.exists() and RUN_PATH.exists()

    for pname in (
        "obs_cs07_episode_vs_s1_and_factor_ic.png",
        "obs_cs07_4factor_ablation_and_cliff_mechanics.png",
        "obs_cs07_real_market_cases_anatomy.png",
    ):
        p = PLOTS_DIR / pname
        assert p.exists() and p.stat().st_size > 10000

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["issue"] == 184
    assert cfg["experiment_id"] == "CS-07"
    assert cfg["holdout_partition"].startswith("Final Holdout (>= 2026-04-01)")
    assert len(cfg["hypotheses"]) == 2

    verified = exp184.verify_archived_metrics(METRICS_PATH)
    assert verified["status"] == "OK"

    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert m["n_s1_total"] == 653
    assert m["n_s2_total"] == 660
    assert m["n_s2_complete_14d"] == 657
    assert m["stage_comparison"]["S1_FirstExp_All"]["ret_14d_mean_atr"] == -0.053
    assert m["stage_comparison"]["S2_FloorTap_All"]["ret_14d_mean_atr"] == -0.627
    assert m["cliff_and_floor_slices"]["No_Cliff_d2_eq_0"]["ret_14d_mean_atr"] == 0.903
    assert m["cliff_and_floor_slices"]["Has_Cliff_d2_ge_1"]["ret_14d_mean_atr"] == -1.568
    assert m["cliff_and_floor_slices"]["ML_Floor_Hit_a2_ge_1"]["ret_7d_mean_atr"] == 0.846
    assert m["wf_oos_ablation"]["ABCD_Unified"]["auroc"] == 0.4939
