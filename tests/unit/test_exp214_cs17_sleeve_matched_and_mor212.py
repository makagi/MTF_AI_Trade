"""Regression & integrity tests for CS-17 (#214): Sleeve-Matched Scales & MOR-212-H1/H3 Validation."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "214-cs17-sleeve-matched-scale-and-mor212-structure"


def test_cs17_artifacts_and_holdout_seal() -> None:
    for rel in (
        "config.yaml",
        "run.py",
        "metrics.json",
        "record.md",
        "plots/obs_cs17_sleeve_matched_corr_and_replace.png",
        "plots/obs_cs17_mor212_hocap_and_coil_anatomy.png",
        "plots/obs_cs17_portfolio_equity_and_4x4_plateau.png",
    ):
        p = EXP_DIR / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing CS-17 artifact: {p}"

    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 214
    assert metrics["experiment_id"] == "CS-17"
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert metrics["max_1m_mtm_align_err"] < 1e-4
    assert len(metrics["plateau_4x4"]) == 16
    assert len(metrics["strategies"]) == 15


def test_cs17_invariants_and_audited_results() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    inv = metrics["invariants"]
    assert inv["all_invariants_passed"] is True
    assert inv["signal_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["band_dual_sym_max_err"] < 1e-10
    assert inv["mor_op_dual_sym_max_err"] < 1e-10
    assert len(inv["strategy_dual_symmetry"]) == 6
    for name, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"Dual flip failed on {name}"
        assert info["max_weight_diff"] < 1e-10
        assert info["max_log_ret_diff"] < 1e-10

    # Verify MOR-212-H1 separation & Track 2/3 lift over CS14_P2_Base
    r3_full = metrics["mor212_conditional_diagnostics"]["mor_h1_hocap_on_r3_full"]
    assert r3_full["ho_cap_ge_025"]["pf"] < 0.30
    assert r3_full["ho_cap_lt_025"]["pf"] > 1.50
    p2_b26_cal = metrics["cs14_p2_b26_calmar"]
    assert metrics["strategies"]["CS17_T2b_P2_HOCapSoft"]["b26_oos"]["calmar"] > p2_b26_cal
    assert metrics["strategies"]["CS17_T3a_P2_CoilSoftBoost"]["b26_oos"]["calmar"] > p2_b26_cal
    assert metrics["strategies"]["CS17_T2c_P2_HOCapHardVeto"]["mtm_calmar"] > metrics["cs14_p2_calmar"]

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-150", "K-151", "K-152", "5.24", "3.68", "3.67", "2026-04-01"):
        assert tok in rec_txt, f"Missing audited figure '{tok}' in CS-17 record.md"
