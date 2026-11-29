"""Unit tests for EXP-164: Causal Vol-Target + GrossCap Overlay, 12-Scale MTF BB Heading Vector Field, and MRH Composite Forensics."""

import importlib.util
import json
import os
import numpy as np
import pandas as pd
import yaml

EXP164_DIR = os.path.join(
    os.path.dirname(__file__),
    "../../03_KNOWLEDGE/experiments/164-volcap-overlay-and-mtf-bb-forensics",
)
RUN_PATH = os.path.join(EXP164_DIR, "run.py")
CONFIG_PATH = os.path.join(EXP164_DIR, "config.yaml")
METRICS_PATH = os.path.join(EXP164_DIR, "metrics.json")
RECORD_PATH = os.path.join(EXP164_DIR, "record.md")

spec = importlib.util.spec_from_file_location("exp164_mod", RUN_PATH)
exp164 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp164)


def test_vol_target_weights_and_causal_gross_cap():
    vol = np.array([0.0040, 0.0120, 0.0480, np.nan], dtype=float)
    bw = np.array([1.0, 0.75, 1.0, 1.0], dtype=float)
    w = exp164.compute_vol_target_weights(vol, bw, target_val=0.0120, w_min=0.50, w_max=2.50)
    np.testing.assert_allclose(w, [2.50, 0.75, 0.50, 1.0], rtol=1e-12, atol=1e-12)

    # Overlapping intervals: [0, 3600], [600, 3600], [1200, 3600], [1800, 3600], [3600, 7200]
    e_sec = np.array([0, 600, 1200, 1800, 3600], dtype=np.int64)
    x_sec = np.array([3600, 3600, 3600, 3600, 7200], dtype=np.int64)
    des_w = np.array([1.20, 1.02, 0.50, 0.80, 1.50], dtype=float)
    eff = exp164.apply_causal_gross_leverage_cap(e_sec, x_sec, des_w, gross_cap=2.25, min_take=0.05)
    # t=0: take 1.20 (open=1.20); t=600: take 1.02 (open=2.22); t=1200: avail=0.03 < 0.05 -> skip 0.0;
    # t=1800: avail=0.03 < 0.05 -> skip 0.0; t=3600: previous exited -> take 1.50
    np.testing.assert_allclose(eff, [1.20, 1.02, 0.0, 0.0, 1.50], rtol=1e-12, atol=1e-12)


def test_vol_overlay_causality_and_1m_mtm_alignment():
    idx_1h = pd.date_range("2024-01-01", periods=300, freq="1h", tz="UTC")
    rng = np.random.default_rng(163)
    close_1h = 50000.0 + np.cumsum(rng.normal(5.0, 120.0, size=len(idx_1h)))
    df_1h = pd.DataFrame({"close": close_1h, "atr_24": np.full(len(idx_1h), 300.0)}, index=idx_1h)

    idx_1m = pd.date_range("2024-01-01", periods=300 * 60, freq="1min", tz="UTC")
    c_1m = np.repeat(close_1h, 60)
    ts_1m_sec = exp164.to_unix_sec(idx_1m)

    trades_df = pd.DataFrame(
        {
            "t0": [idx_1h[180], idx_1h[190], idx_1h[250]],
            "entry_time": [idx_1h[181], idx_1h[191], idx_1h[251]],
            "exit_time": [idx_1h[205], idx_1h[200], idx_1h[270]],
            "p0": [close_1h[181], close_1h[191], close_1h[251]],
            "net_ret": [0.04, -0.02, 0.03],
            "side": ["long", "long", "long"],
            "sub_book": ["EXP145", "ZB1", "EXP145"],
            "base_w": [1.0, 0.75, 1.0],
        }
    )

    cau = exp164.verify_vol_overlay_causality(df_1h, trades_df, t_cut_ts=idx_1h[220])
    assert cau["passed"] is True
    assert cau["n_pre"] == 2
    assert cau["max_weight_diff"] == 0.0

    mtm = exp164.compute_1m_mtm_and_leverage_overlay(
        trades_df, desired_weights=np.array([1.2, 0.8, 1.0]), ts_1m_sec=ts_1m_sec, close_1m=c_1m, gross_cap=2.25
    )
    assert mtm["n"] == 3
    assert mtm["peak_gross_lev"] <= 2.25 + 1e-12
    assert mtm["max_exit_align_err"] == 0.0


def test_mtf_bb_12scale_range_heading_invariants():
    rng = np.random.default_rng(165)
    n = 1500
    close = 44000.0 + np.cumsum(rng.normal(6.0, 190.0, size=n))
    spread = np.abs(rng.normal(125.0, 40.0, size=n))
    high = close + spread
    low = close - spread
    atr = np.full(n, 230.0, dtype=float)

    inv = exp164.verify_exp164_invariants(close, high, low, atr, t_cut=1100)
    assert inv["passed"] is True
    assert inv["heading_exact_odd_sym"] is True
    assert inv["max_dual_signflip_err"] < 1e-12
    assert inv["max_lookahead_diff"] == 0.0


def test_mrh_composite_gate_boundaries_and_nan_safety():
    pm = np.array([0.0, -0.01, 0.25, np.nan, 0.15, 0.10], dtype=float)
    wa = np.array([10.0, 8.0, 10.01, 7.0, np.nan, 9.5], dtype=float)
    ss = np.array([0.15, 0.0, 0.0, 0.0, 0.05, 0.16], dtype=float)
    gate = exp164.compute_mrh_composite_gate(pm, wa, ss)
    assert list(gate) == [True, False, False, False, False, False]


def test_exp164_artifacts_and_metrics_integrity():
    assert os.path.exists(RECORD_PATH)
    for src_p in (RUN_PATH, CONFIG_PATH, METRICS_PATH, RECORD_PATH):
        txt = open(src_p, "r", encoding="utf-8").read()
        assert "C:\\" not in txt and "D:\\" not in txt, f"Host path leaked in {src_p}"

    run_src = open(RUN_PATH, "r", encoding="utf-8").read()
    assert "include_holdout=True" not in run_src
    assert "np.prod(" not in run_src

    expected_plots = [
        "obs_exp163_vol_target_sizing_overlay.png",
        "obs_exp164_bb_triplet_physics_and_scale_map.png",
        "obs_exp164_mtf_bb_case_guide_lower_rebound_vs_walk.png",
        "obs_exp164_mtf_bb_case_guide_zlbb_vs_smabb_and_ceiling.png",
        "obs_exp165_multiscale_range_heading_physics.png",
        "obs_exp165_mrh_hybrid_and_volcap_plateau.png",
        "obs_exp166_mrh_win_loss_forensics.png",
        "obs_exp166_mrh_purified_audit.png",
    ]
    for pname in expected_plots:
        assert os.path.exists(os.path.join(EXP164_DIR, "plots", pname)), f"Missing plot: {pname}"

    cfg = yaml.safe_load(open(CONFIG_PATH, "r", encoding="utf-8"))
    assert cfg["issue"] == 164
    assert cfg["parameters"]["hardcoded_whitelist_count"] == 0
    assert cfg["parameters"]["external_data_count"] == 0

    m = json.loads(open(METRICS_PATH, "r", encoding="utf-8").read())
    assert m["experiment_metadata"]["wl"] == 0
    assert m["experiment_metadata"]["holdout_isolated"] is True
    assert m["experiment_metadata"]["compounding"] is False
    np.testing.assert_allclose(m["baselines"]["exp145_champion"]["tot"], 752.07, atol=0.05)
    np.testing.assert_allclose(m["baselines"]["exp145_plus_d3_075x_inc6h"]["tot"], 838.83, atol=0.05)

    # K-108: 16/16 VolCap cells simultaneously beat fixed 1x on Era2 & 1m MTM Calmar
    assert m["track1_vol_target_grosscap_overlay"]["plateau_all_beat_fixed_era2_and_calmar_count"] == 16

    # K-109: Anti-Premature-TP refutation on saturated ceiling
    sat3 = next(v for v in m["track2_mtf_bb_triplets_and_heading"]["audit1_anti_premature_tp_zl"] if v["variant"] == "Sat_up0_dn3_k34_mfe3_t50")
    assert sat3["top10_clipped"] == 8
    assert sat3["full_179"]["tot"] < 752.07

    # K-110: MRH forensics parity, P3a purification & 16/16 plateau + 0.0 Lookahead
    f166 = m["exp166_mrh_win_loss_forensics"]
    assert f166["p0_core"]["n"] == 208
    np.testing.assert_allclose(f166["p0_core"]["tot"], 48.37, atol=0.1)
    assert f166["selected_best"]["label"] == "P3a_ParMid0_Watr10_StSh15"
    assert f166["selected_best"]["n"] == 59
    np.testing.assert_allclose(f166["selected_best"]["pf"], 2.49, atol=0.02)
    assert f166["plateau_4x4"]["pass_dual"] == 16
    assert f166["invariants"]["max_feat_la"] == 0.0
    assert f166["invariants"]["max_trade_la"] == 0.0
    np.testing.assert_allclose(f166["spec_eval_001_integration"]["0.75"]["Std_Isolated"]["mdd"], -9.30, atol=0.02)
