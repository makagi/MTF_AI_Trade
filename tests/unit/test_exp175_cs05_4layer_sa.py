"""Unit tests for CS-05 (#175): 4-Layer Situational Awareness Program (K-120..K-124)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP175_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "175-cs05-4layer-situational-awareness-program"
RUN_PATH = EXP175_DIR / "run.py"
CONFIG_PATH = EXP175_DIR / "config.yaml"
METRICS_PATH = EXP175_DIR / "metrics.json"
RECORD_PATH = EXP175_DIR / "record.md"
PLOTS_DIR = EXP175_DIR / "plots"

_spec = importlib.util.spec_from_file_location("exp175_cs05_mod", str(RUN_PATH))
assert _spec is not None and _spec.loader is not None
exp175 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp175)

from src.mtf_bb_field import invert_ohlc_log_dual


def _make_synthetic_ohlc(n_bars: int = 320, seed: int = 175) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_bars, freq="1h", tz="UTC")
    log_rets = rng.normal(0.0001, 0.009, size=n_bars)
    close = 60000.0 * np.exp(np.cumsum(log_rets))
    open_p = np.concatenate([[60000.0], close[:-1]])
    wick_hi = np.exp(np.abs(rng.normal(0.0, 0.003, size=n_bars)))
    wick_lo = np.exp(-np.abs(rng.normal(0.0, 0.003, size=n_bars)))
    high = np.maximum(open_p, close) * wick_hi
    low = np.minimum(open_p, close) * wick_lo
    return pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close}, index=idx)


def test_har_rv_and_dropout_causality_and_dual_symmetry():
    df = _make_synthetic_ohlc(n_bars=320, seed=175)
    har_base = exp175.build_har_rv_matrix(df)
    l_drop_base, d_drop_base = exp175.compute_dropout_level(np.log(df["close"].to_numpy()), window=55)

    # Strict causality: shock future bars >= cut_idx and check history < cut_idx is bit-identical.
    cut_idx = 220
    df_pert = df.copy()
    df_pert.iloc[cut_idx:, :] *= 1.55
    har_pert = exp175.build_har_rv_matrix(df_pert)
    l_drop_pert, d_drop_pert = exp175.compute_dropout_level(np.log(df_pert["close"].to_numpy()), window=55)

    for col in har_base.columns:
        a = har_base[col].to_numpy()[:cut_idx]
        b = har_pert[col].to_numpy()[:cut_idx]
        assert np.array_equal(np.isfinite(a), np.isfinite(b))
        fin = np.isfinite(a)
        assert np.any(fin)
        assert np.max(np.abs(a[fin] - b[fin])) == 0.0

    fin_d = np.isfinite(l_drop_base[:cut_idx])
    assert np.any(fin_d)
    assert np.max(np.abs(l_drop_base[:cut_idx][fin_d] - l_drop_pert[:cut_idx][fin_d])) == 0.0
    assert np.max(np.abs(d_drop_base[:cut_idx][fin_d] - d_drop_pert[:cut_idx][fin_d])) == 0.0

    # Dual log-symmetry: HAR-RV features are strictly even; d_dropout is strictly odd.
    df_dual = invert_ohlc_log_dual(df)
    har_dual = exp175.build_har_rv_matrix(df_dual)
    for col in har_base.columns:
        a = har_base[col].to_numpy()
        b = har_dual[col].to_numpy()
        fin = np.isfinite(a) & np.isfinite(b)
        assert np.max(np.abs(a[fin] - b[fin])) < 1e-11

    _, d_drop_dual = exp175.compute_dropout_level(np.log(df_dual["close"].to_numpy()), window=55)
    fin_dd = np.isfinite(d_drop_base) & np.isfinite(d_drop_dual)
    assert np.max(np.abs(d_drop_base[fin_dd] + d_drop_dual[fin_dd])) < 1e-11


def test_vol_inter_odd_ridge_and_even_logreg_symmetry():
    rng = np.random.default_rng(1751)
    n_tr, n_te, p = 240, 80, 5
    x_tr = rng.normal(size=(n_tr, p))
    vz_tr = rng.normal(size=n_tr)
    y_tr = 0.4 * x_tr[:, 0] - 0.25 * x_tr[:, 1] * vz_tr + rng.normal(scale=0.3, size=n_tr)
    x_te = rng.normal(size=(n_te, p))
    vz_te = rng.normal(size=n_te)

    pred = exp175.fit_predict_vol_inter_odd_ridge(x_tr, vz_tr, y_tr, x_te, vz_te, lam=10.0)
    pred_neg = exp175.fit_predict_vol_inter_odd_ridge(-x_tr, vz_tr, -y_tr, -x_te, vz_te, lam=10.0)
    assert np.max(np.abs(pred + pred_neg)) < 1e-11

    y_bin = (y_tr > 0.0).astype(float)
    probs1, w1 = exp175.fit_predict_logreg_even_with_w(np.abs(x_tr), y_bin, np.abs(x_te), l2=10.0)
    probs2, w2 = exp175.fit_predict_logreg_even_with_w(np.abs(-x_tr), y_bin, np.abs(-x_te), l2=10.0)
    assert np.all((probs1 > 0.0) & (probs1 < 1.0))
    assert np.max(np.abs(probs1 - probs2)) < 1e-12
    assert np.max(np.abs(w1 - w2)) < 1e-12


def test_exp175_archived_artifacts_and_audited_metrics():
    assert CONFIG_PATH.exists() and METRICS_PATH.exists() and RECORD_PATH.exists() and RUN_PATH.exists()

    expected_plots = (
        "obs_cs05c_unified_1d_conformal_and_4h_projection.png",
        "obs_cs05c_1m_reversal_level_and_trail_retrace.png",
        "obs_cs05c_1m_micro_timing_audit.png",
        "obs_cs05c_viz1_tf_k_feature_importance_map.png",
        "obs_cs05c_viz2_level_geometry_and_role_by_tf_k.png",
        "obs_cs05c_viz3_live_multiscale_levels_2025_case.png",
        "obs_cs05t_1h_macro_timeseries_regime_map.png",
        "obs_cs05t_1h_intraday_and_structural_transitions.png",
        "obs_cs05e_high_vol_inversion_anatomy.png",
        "obs_cs05e_vol_adaptive_timeseries_recovery.png",
        "obs_cs05e_1m_4layer_context_ablation.png",
    )
    for pname in expected_plots:
        p = PLOTS_DIR / pname
        assert p.exists() and p.stat().st_size > 10000

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["issue"] == 175
    assert cfg["experiment_id"] == "CS-05"
    assert cfg["holdout_partition"].startswith("Final Holdout (>= 2026-04-01)")
    assert len(cfg["hypotheses"]) == 5

    verified = exp175.verify_archived_metrics(METRICS_PATH)
    assert verified["status"] == "OK"

    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    c = m["stages"]["cs05c"]
    t = m["stages"]["cs05t"]
    e = m["stages"]["cs05e"]

    # K-120
    assert c["part1a_1d_conformal"]["HAR_RV_Scaled_Conformal"]["21"]["q90"]["pinball_skill_pct"] == 14.48
    assert c["part1a_1d_conformal"]["FS3_Scaled_Conformal"]["34"]["q90"]["pinball_skill_pct"] == -10.75
    assert t["native_1h_har_rv_box_by_k"]["89"]["q90"]["pinball_skill_pct"] == 14.77
    assert t["rolling_90d_stability"]["roll_skill21_frac_pos_pct"] == 99.0

    # K-121
    assert e["part2_4h_vol_audit"]["34"]["Global_4H_FS5"]["slope_ic"] == 0.125
    assert e["part2_4h_vol_audit"]["34"]["Global_4H_FS5"]["slope_n_blk_pos"] == 5
    assert c["part1b_4h_to_1d_proj"]["5"]["Proj_4H_Slp34"]["slope_ic"] == 0.1073

    # K-122
    assert e["part1_1h_vol_adaptive"]["55"]["Global_1H_FS5"]["vol_regimes"]["High_Vol"]["slope_ic"] == -0.0487
    assert e["part1_1h_vol_adaptive"]["55"]["Blend_VolInter_Plus_4H"]["slope_ic"] == 0.0729
    assert e["part1_1h_vol_adaptive"]["55"]["Blend_VolInter_Plus_4H"]["vol_regimes"]["High_Vol"]["slope_ic"] == 0.0445
    assert e["part1_1h_vol_adaptive"]["89"]["Blend_VolInter_Plus_4H"]["slope_ic"] == 0.0927

    # K-123
    assert c["part2_reversal_retrace"]["N55_L_swing_d50"]["sa_aligned"]["fp15_win_pct"] == 56.74
    assert c["part2_reversal_retrace"]["N55_L_swing_d50"]["sa_opposed"]["fp15_win_pct"] == 47.1

    # K-124
    assert c["part3_1m_micro_timing"]["models"]["Unified_H4_Plus_M1"]["auroc"] == 0.5838
    assert e["part3_1m_4layer"]["models"]["Unified_4Layer_Compact"]["auroc"] == 0.5763
