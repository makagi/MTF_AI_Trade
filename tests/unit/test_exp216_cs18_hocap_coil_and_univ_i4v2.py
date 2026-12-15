"""Regression & integrity tests for CS-18 (#216): Clean HOCap x Coil Frontier, B4 Audit & Universal I4 v2."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "216-cs18-hocap-coil-frontier-and-universal-i4v2"


def test_cs18_artifacts_and_holdout_seal() -> None:
    for rel in (
        "config.yaml",
        "run.py",
        "metrics.json",
        "record.md",
        "plots/obs_cs18_hocap_coil_4x4_plateau_and_b4_audit.png",
        "plots/obs_cs18_i4v2_loso_and_correlations.png",
        "plots/obs_cs18_portfolio_frontier_and_univ_v2.png",
    ):
        p = EXP_DIR / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing CS-18 artifact: {p}"

    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 216
    assert metrics["experiment_id"] == "CS-18"
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert metrics["max_1m_mtm_align_err"] < 1e-4
    assert len(metrics["plateau_4x4"]) == 16
    assert len(metrics["strategies"]) == 15


def test_cs18_invariants_plateau_and_audited_results() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    inv = metrics["invariants"]
    assert inv["all_invariants_passed"] is True
    assert inv["signal_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["new_i4v2_label_mismatches"] == 0
    assert inv["band_dual_sym_max_err"] < 1e-10
    assert len(inv["strategy_dual_symmetry"]) == 6
    for name, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"Dual flip failed on {name}"
        assert info["max_weight_diff"] < 1e-10
        assert info["max_log_ret_diff"] < 1e-10

    # Option 1: Clean 4x4 plateau unanimous win (16/16) & B4 sleeve anatomy
    assert metrics["plateau_beats_p2_full_count"] == 16
    assert metrics["plateau_beats_p2_b26_count"] == 16
    assert metrics["plateau_beats_both_count"] == 16
    assert metrics["strategies"]["CS18_A1_P2_HOCapSoft_Coil"]["mtm_calmar"] > 5.07
    assert metrics["strategies"]["CS18_A1_P2_HOCapSoft_Coil"]["b26_oos"]["calmar"] > 3.65
    assert metrics["strategies"]["CS18_A2_P2_HOCapHardVeto_Coil"]["mtm_calmar"] > 5.20

    # Option 3: Y_I4_whipsaw all 7 scales 5/5 & R3 SwingHaz beats CS14_R3_P2_Base on B26 Calmar
    whip_summary = metrics["loso_corr_diag"]["loso_b26"]["Y_I4_whipsaw"]
    assert whip_summary["min_pos_folds"] == 5
    assert whip_summary["mean_auroc"] > 0.60
    r3_base_b26_cal = metrics["strategies"]["CS14_R3_P2_Base"]["b26_oos"]["calmar"]
    r3_sw_b26_cal = metrics["strategies"]["CS18_B2_R3_UnivV2_SwingHaz"]["b26_oos"]["calmar"]
    assert r3_sw_b26_cal > r3_base_b26_cal

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-153", "K-154", "K-155", "16 / 16", "5.28", "3.75", "3.70", "3.42", "2026-04-01"):
        assert tok in rec_txt, f"Missing audited figure '{tok}' in CS-18 record.md"
