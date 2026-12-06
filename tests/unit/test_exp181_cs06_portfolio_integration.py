"""Unit tests for CS-06 (#181): End-to-End 4-Layer SA Portfolio Integration & MOR."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP181_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "181-cs06-4layer-sa-portfolio-integration"
CONFIG_PATH = EXP181_DIR / "config.yaml"
RUN_PATH = EXP181_DIR / "run.py"
METRICS_PATH = EXP181_DIR / "metrics.json"
RECORD_PATH = EXP181_DIR / "record.md"
PLOTS_DIR = EXP181_DIR / "plots"
REVIEW_DIR = EXP181_DIR / "review"


def test_exp181_artifacts_and_holdout_seal():
    assert CONFIG_PATH.is_file()
    assert RUN_PATH.is_file()
    assert METRICS_PATH.is_file()
    assert RECORD_PATH.is_file()

    for pname in (
        "obs_cs06_portfolio_scorecard_and_frontier.png",
        "obs_cs06_4layer_ablation_and_volz_brake.png",
        "obs_cs06_sleeve_correlation_and_cases.png",
    ):
        p = PLOTS_DIR / pname
        assert p.is_file() and p.stat().st_size > 10000

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["issue"] == 181
    assert cfg["experiment_id"] == "CS-06"
    assert cfg["symbol"] == "BTCUSD"
    assert cfg["holdout_start_sealed"] == "2026-04-01"


def test_exp181_invariants_and_scorecard_contract():
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert m["issue"] == 181
    assert m["holdout_sealed_after"] == "2026-04-01"
    assert m["friction_cost_applied"] == 0.0040
    assert m["total_trades"] > 0

    inv = m["invariants"]
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["signal_4h_sa_odd_max_err"] < 1e-10
    assert inv["signal_1h_vol_z_even_max_err"] < 1e-10
    assert inv["signal_1h_blend_odd_max_err"] < 1e-10
    assert len(inv["strategy_dual_symmetry"]) == 10
    for name, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"DualSym failed on {name}"
        assert info["max_weight_diff"] < 1e-10

    strats = m["strategies"]
    assert strats["CS6_P3_4Layer_Unified_C1_S1_R3"]["mtm_calmar"] > strats["CS3_M2_Blend_50E3_50A3"]["mtm_calmar"]
    assert strats["CS6_P2_Blend_M2_75_R3_25"]["pos_blocks_mtm"] >= 5
    assert strats["CS6_R3_4HSwing_dc75_dt50_VolZBrake"]["full_40bps"]["tot"] > strats["CS6_R1_4HSwing_dc75_dt50_Raw"]["full_40bps"]["tot"]
    assert strats["CS6_C1_M2_HarRv_VolSize"]["full_40bps"]["tot"] > strats["CS3_M2_Blend_50E3_50A3"]["full_40bps"]["tot"]


def test_exp181_mor_review_completeness():
    obs_path = REVIEW_DIR / "observations.yaml"
    assert obs_path.is_file()
    obs = yaml.safe_load(obs_path.read_text(encoding="utf-8"))
    assert len(obs["cases"]) == 10
    for item in obs["cases"]:
        assert item["stage_a_call"] in ("long", "skip")
        assert len(str(item["stage_a_rationale"]).strip()) > 0
        assert item["revealed_label"] in ("M1", "C1", "C2")
        assert len(str(item["stage_b_comment"]).strip()) > 0
    assert obs["summary"]["stage_a_accuracy_score"] == 0.7
    assert len(obs["summary"]["candidate_hypotheses"]) >= 3
