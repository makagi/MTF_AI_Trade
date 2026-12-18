"""Regression & integrity tests for CS-23 (#226): Fractal Cascade Cross-Scale Vol x Direction & Pyramid Audit."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "226-cs23-fractal-cascade-cross-scale-vol-direction"


def test_cs23_artifacts_and_holdout_seal() -> None:
    for rel in (
        "config.yaml",
        "run.py",
        "metrics.json",
        "record.md",
        "plots/obs_cs23_fractal_offset_and_pyramid_map.png",
        "plots/obs_cs23_i2v2_and_i1cond_loso.png",
        "plots/obs_cs23_portfolio_frontier_and_4x4.png",
        "plots/obs_cs23_equity_and_blocks.png",
    ):
        p = EXP_DIR / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing CS-23 artifact: {p}"

    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 226
    assert metrics["experiment_id"] == "CS-23"
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert metrics["scale_ladder"]["cascade_ladder"] == [5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181]
    assert metrics["scale_ladder"]["focal_ks"] == [2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert len(metrics["h4_portfolio"]["plateau_4x4"]) == 16
    assert len(metrics["h4_portfolio"]["scorecard"]) == 12


def test_cs23_invariants_and_findings() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    inv = metrics["invariants"]
    assert inv["all_invariants_passed"] is True
    assert inv["f6_causality_max_diff"] == 0.0
    assert inv["i2v2_causality_max_diff"] == 0.0
    assert inv["i1cond_causality_max_diff"] == 0.0
    assert inv["pyr_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["f6_dual_even_max_err"] < 1e-10
    assert inv["i2v2_dual_even_max_err"] < 1e-10
    assert inv["cond_odd_dual_max_err"] < 1e-10
    assert inv["i1cond_dual_odd_max_err"] < 1e-10
    assert inv["pyr_dual_odd_max_err"] < 1e-10
    assert inv["max_1m_mtm_align_err"] < 1e-4

    assert len(inv["strategy_dual_symmetry"]) == 7
    for name, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"Dual flip failed on {name}"
        assert info["max_w_err"] < 1e-10
        assert info["max_log_pnl_err"] < 1e-10

    # H1: Fractal offset law Delta=+4/+5 beats adjacent Delta=+1
    off_rows = metrics["h1_fractal_offset_and_pyramid"]["offset_profile"]
    ic_d1 = statistics.mean(r["slp_k_x_zrv_v2"]["ic"] for r in off_rows if r["delta"] == 1)
    ic_d4 = statistics.mean(r["slp_k_x_zrv_v2"]["ic"] for r in off_rows if r["delta"] == 4)
    ic_d5 = statistics.mean(r["slp_k_x_zrv_v2"]["ic"] for r in off_rows if r["delta"] == 5)
    assert ic_d4 > 0.035 and ic_d5 > 0.035 and ic_d4 > ic_d1 + 0.04

    # H2: F6_Cascade_Pyramid improves mean Y_I2_log_rv Pooled & LOSO
    h2_rows = metrics["h2_upgraded_i2_cascade_pyramid"]["per_scale"]
    m0_p = statistics.mean(r["m0_pooled_b26_ic"] for r in h2_rows)
    m1_p = statistics.mean(r["m1_pooled_b26_ic"] for r in h2_rows)
    m2_p = statistics.mean(r["m2_pooled_b26_ic"] for r in h2_rows)
    m0_l = statistics.mean(r["m0_loso_b26_ic"] for r in h2_rows)
    m1_l = statistics.mean(r["m1_loso_b26_ic"] for r in h2_rows)
    assert m1_p > m0_p + 0.02
    assert m2_p > m1_p
    assert m1_l > m0_l + 0.015

    # H3: Universal I1_cond* beats Base Linear on 4/5 scales in Pooled & transfers in LOSO
    h3_rows = metrics["h3_universal_i1_cond"]["per_scale"]
    wins = sum(1 for r in h3_rows if r["cond_pooled"]["ic"] > r["base_linear_pooled"]["ic"])
    assert wins >= 4

    # H4: Benchmark parity with CS-22 + PyrMacroAlign Calmar lift + Pure0 E4 B26Cal > 4.0 + Honest VolSw 0/16 Refutation
    sc = {r["strategy"]: r for r in metrics["h4_portfolio"]["scorecard"]}
    assert sc["CS22_Base_Combo"]["calmar"] == 6.07
    assert sc["CS22_E4_Combo_M1ChopDamper"]["calmar"] == 6.21
    assert sc["CS22_E4_Combo_M1ChopDamper"]["b26_calmar"] == 4.72
    assert sc["CS22_Base_Pure0"]["calmar"] == 4.15
    assert sc["CS23_Pure0_E4_M1Chop"]["b26_calmar"] > 4.0
    assert sc["CS23_P6_E4_PyrMacroAlign"]["calmar"] > sc["CS22_E4_Combo_M1ChopDamper"]["calmar"]
    assert sc["CS23_P6_E4_PyrMacroAlign"]["tot_40"] > sc["CS22_E4_Combo_M1ChopDamper"]["tot_40"]
    assert metrics["h4_portfolio"]["plateau_summary_vs_cs22_e4"]["beats_both"] == 0
    assert metrics["h4_portfolio"]["plateau_summary_vs_cs22_e4"]["verdict"] == "Refuted"

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-168", "K-169", "K-170", "K-171", "6.26", "4.13", "210.52", "0.4190", "2026-04-01"):
        assert tok in rec_txt, f"Missing audited figure '{tok}' in CS-23 record.md"
