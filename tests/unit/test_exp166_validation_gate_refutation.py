"""Unit tests for VAL-001 (#166): Validation Gate OOS Refutation & 6-Module Post-Mortem."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP166_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "166-validation-gate-oos-refutation-and-postmortem"
RUN_PATH = EXP166_DIR / "run.py"
CONFIG_PATH = EXP166_DIR / "config.yaml"
METRICS_PATH = EXP166_DIR / "metrics.json"
RECORD_PATH = EXP166_DIR / "record.md"

_spec = importlib.util.spec_from_file_location("exp166_mod", str(RUN_PATH))
exp166 = importlib.util.module_from_spec(_spec)
assert _spec is not None and _spec.loader is not None
_spec.loader.exec_module(exp166)


def test_assert_holdout_sealed_blocks_202604_onwards():
    ok_idx = pd.date_range("2026-03-30", "2026-03-31 23:00:00", freq="1h", tz="UTC")
    exp166.assert_holdout_sealed(ok_idx)

    bad_utc = pd.date_range("2026-03-31 22:00:00", "2026-04-01 00:00:00", freq="1h", tz="UTC")
    with pytest.raises(ValueError, match="FINAL HOLDOUT VIOLATION"):
        exp166.assert_holdout_sealed(bad_utc)

    bad_naive = pd.date_range("2026-04-01", periods=3, freq="1D")
    with pytest.raises(ValueError, match="FINAL HOLDOUT VIOLATION"):
        exp166.assert_holdout_sealed(bad_naive)


def test_compute_additive_oos_summary_and_weights():
    rets = np.array([0.02, -0.01, -0.015, 0.03], dtype=float)
    base = exp166.compute_additive_oos_summary(rets)
    assert base["n"] == 4
    assert base["wins"] == 2
    assert base["losses"] == 2
    assert base["wr"] == 50.0
    assert base["tot"] == 2.5
    assert base["ev"] == 0.62
    assert base["pf"] == 2.0
    assert base["closed_mdd"] == -2.5

    # Weighted with skipped slot (weight=0.0) and extra +20 bps (60bps stress)
    w = np.array([2.0, 1.0, 0.0, 1.5], dtype=float)
    stressed = exp166.compute_additive_oos_summary(rets, weights=w, friction_delta=0.002)
    assert stressed["n"] == 3
    # (0.018*2.0) + (-0.012*1.0) + (0.028*1.5) = 0.036 - 0.012 + 0.042 = 0.066 -> 6.60%
    assert stressed["tot"] == 6.6
    assert stressed["closed_mdd"] == -1.2


def test_classify_trade_failure_bucket_all_states_and_recorded_trades():
    assert exp166.classify_trade_failure_bucket(0.015, 0.011, 0.025, 0.04) == "W_Winner"
    assert exp166.classify_trade_failure_bucket(0.002, -0.002, 0.013, 0.065) == "A_Friction_Killed"
    assert exp166.classify_trade_failure_bucket(-0.004, -0.008, 0.006, 0.055) == "B_Premature_WickStop"
    assert exp166.classify_trade_failure_bucket(-0.0055, -0.0095, 0.0374, 0.0841) == "C_RightDir_Fade"
    assert exp166.classify_trade_failure_bucket(-0.015, -0.019, 0.005, 0.008) == "D_Wrong_Direction"

    # Cross-check against all 34 observed OOS trades stored in metrics.json
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    for tr in m["forensic_postmortem"]["module3_trade_forensics"]["trades"]:
        recomputed = exp166.classify_trade_failure_bucket(
            gross_ret=float(tr["gross_pct"]) / 100.0,
            net_ret=float(tr["net_pct"]) / 100.0,
            mfe_ret=float(tr["mfe_pct"]) / 100.0,
            fwd_168h_ret=float(tr["post168_p0_pct"]) / 100.0,
            fwd_72h_ret=float(tr["post72_p0_pct"]) / 100.0,
        )
        assert recomputed == tr["bucket"], f"Bucket mismatch on trade {tr['t0']} {tr['sub_book']}"


def test_causal_vol_friction_and_daily_benchmark_no_lookahead():
    rng = np.random.default_rng(166)
    n_1h = 400
    idx_1h = pd.date_range("2025-05-01", periods=n_1h, freq="1h", tz="UTC")
    close_1h = 95000.0 + np.cumsum(rng.normal(2.0, 250.0, size=n_1h))
    spread = np.abs(rng.normal(180.0, 60.0, size=n_1h))
    high_1h = close_1h + spread
    low_1h = close_1h - spread

    df_a = exp166.compute_causal_vol_friction_regime(
        pd.Series(close_1h, index=idx_1h),
        pd.Series(high_1h, index=idx_1h),
        pd.Series(low_1h, index=idx_1h),
    )

    t_cut = 250
    close_b = close_1h.copy()
    high_b = high_1h.copy()
    low_b = low_1h.copy()
    close_b[t_cut:] *= 1.45
    high_b[t_cut:] *= 1.50
    low_b[t_cut:] *= 1.40

    df_b = exp166.compute_causal_vol_friction_regime(
        pd.Series(close_b, index=idx_1h),
        pd.Series(high_b, index=idx_1h),
        pd.Series(low_b, index=idx_1h),
    )
    for col in ("atr", "atr_pct", "fee_to_atr", "ann_vol_168h"):
        va = df_a[col].iloc[:t_cut].dropna()
        vb = df_b[col].iloc[:t_cut].dropna()
        np.testing.assert_allclose(va.to_numpy(), vb.to_numpy(), rtol=0.0, atol=0.0)
    assert bool((df_a["is_sub_friction_atr"].iloc[:t_cut] == df_b["is_sub_friction_atr"].iloc[:t_cut]).all())

    # Daily zero-parameter benchmark causality across 240 days strictly before HOLDOUT_START
    n_1d = 240
    idx_1d = pd.date_range("2025-05-01", periods=n_1d, freq="1D", tz="UTC")
    c_1d = 90000.0 + np.cumsum(rng.normal(40.0, 1200.0, size=n_1d))
    o_1d = np.concatenate([[c_1d[0]], c_1d[:-1]])
    h_1d = np.maximum(o_1d, c_1d) + np.abs(rng.normal(600.0, 200.0, size=n_1d))
    l_1d = np.minimum(o_1d, c_1d) - np.abs(rng.normal(600.0, 200.0, size=n_1d))
    d_base = pd.DataFrame({"open": o_1d, "high": h_1d, "low": l_1d, "close": c_1d}, index=idx_1d)

    d_cut = 160
    d_pert = d_base.copy()
    d_pert.iloc[d_cut:, d_pert.columns.get_loc("close")] *= 0.65
    d_pert.iloc[d_cut:, d_pert.columns.get_loc("open")] *= 0.65
    d_pert.iloc[d_cut:, d_pert.columns.get_loc("high")] *= 0.68
    d_pert.iloc[d_cut:, d_pert.columns.get_loc("low")] *= 0.62

    cutoff_ts = idx_1d[d_cut]
    for mode in ("donch_55_20", "sma_20_50"):
        res_a = exp166.evaluate_zero_param_daily_benchmark(d_base, mode=mode)
        res_b = exp166.evaluate_zero_param_daily_benchmark(d_pert, mode=mode)
        pre_a = [tr for tr in res_a["trades"] if tr["exit_time"] < cutoff_ts]
        pre_b = [tr for tr in res_b["trades"] if tr["exit_time"] < cutoff_ts]
        assert len(pre_a) == len(pre_b)
        for ta, tb in zip(pre_a, pre_b):
            assert ta["t0"] == tb["t0"]
            assert ta["side"] == tb["side"]
            assert np.isclose(float(ta["net_ret"]), float(tb["net_ret"]), atol=0.0)


def test_val001_artifacts_parity_and_governance_links():
    forbidden_prefixes = tuple(f"{drv}:{sep}" for drv in ("C", "D") for sep in ("\\", "/"))
    for src_p in (RUN_PATH, CONFIG_PATH, METRICS_PATH, RECORD_PATH):
        assert src_p.exists(), f"Missing artifact: {src_p}"
        txt = src_p.read_text(encoding="utf-8")
        for pat in forbidden_prefixes:
            assert pat not in txt, f"Host path `{pat}` leaked in {src_p.name}"

    run_src = RUN_PATH.read_text(encoding="utf-8")
    assert "include_holdout=True" not in run_src
    assert "np.prod(" not in run_src
    assert ".bfill(" not in run_src

    expected_plots = (
        "obs_val_oos_202505_202603_equity_and_regimes.png",
        "obs_val_oos_202505_202603_attribution_and_trades.png",
        "obs_val_postmortem_overfitting_and_physics.png",
        "obs_val_postmortem_trade_forensics_and_swings.png",
    )
    for pname in expected_plots:
        assert (EXP166_DIR / "plots" / pname).exists(), f"Missing plot: {pname}"

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["issue"] == 166
    assert cfg["verdict"] == "REFUTED / NO-GO"
    assert cfg["parameters"]["hardcoded_whitelist_count"] == 0
    assert cfg["parameters"]["external_data_count"] == 0
    assert cfg["parameters"]["zero_retuning"] is True

    audit_res = exp166.audit_val001_metrics(METRICS_PATH)
    assert audit_res["passed"] is True
    assert audit_res["oos_candidates_evaluated"] == 19
    assert audit_res["oos_candidates_positive"] == 0

    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    rec_text = RECORD_PATH.read_text(encoding="utf-8")
    for cfg_name, cfg_val in m["validation_gate_oos"]["validation_oos_results"].items():
        assert f"`{cfg_name}`" in rec_text, f"Missing OOS config `{cfg_name}` in record.md"
        assert f"{cfg_val['tot']:.2f}%" in rec_text, f"Missing exact 2-dec tot for {cfg_name} in record.md"

    lineage_txt = (REPO_ROOT / "03_KNOWLEDGE" / "knowledge-lineage.md").read_text(encoding="utf-8")
    for kid in ("K-111", "K-112", "K-113"):
        assert kid in lineage_txt, f"Missing {kid} in knowledge-lineage.md"

    adr_txt = (REPO_ROOT / "99_HISTORY" / "decision-log.md").read_text(encoding="utf-8")
    assert "### D024:" in adr_txt
