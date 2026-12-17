"""Regression & integrity tests for CS-21 (#222): 4H-Surgical IxCap, 1D S1 Vol/Exit & Remaining Operators."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "222-cs21-r3-ixcap-s2box-and-s1vol"


def test_cs21_artifacts_and_holdout_seal() -> None:
    for rel in (
        "config.yaml",
        "run.py",
        "metrics.json",
        "record.md",
        "plots/obs_cs21_remaining_ops_and_h1_plateau.png",
        "plots/obs_cs21_frontier_all_variants.png",
        "plots/obs_cs21_equity_and_blocks.png",
    ):
        p = EXP_DIR / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing CS-21 artifact: {p}"

    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 222
    assert metrics["experiment_id"] == "CS-21"
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert metrics["max_1m_mtm_align_err"] < 1e-4
    assert len(metrics["plateau_h1_4x4"]) == 16
    assert len(metrics["strategies"]) == 18


def test_cs21_invariants_and_findings() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    inv = metrics["invariants"]
    assert inv["all_invariants_passed"] is True
    assert inv["signal_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    assert len(inv["strategy_dual_symmetry"]) == 6
    for name, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"Dual flip failed on {name}"
        assert info["max_weight_diff"] < 1e-10
        assert info["max_log_ret_diff"] < 1e-10

    # H1: Honest IxCap R3 hard-veto constraint/refutation (re-entry displacement drops B26)
    assert metrics["r3_diag"]["r3_p2_ixveto"]["b26_tot40"] < metrics["r3_diag"]["r3_p2_base"]["b26_tot40"]
    assert metrics["h1_grid_beats_b1_both_count"] == 0

    # H2: S1 HAR-RV reaches all-time high Calmar & DynExit R3 achieves strict Pareto lift over CS20_B1
    v1 = metrics["strategies"]["CS21_V1_B1_S1HarRV"]
    v3 = metrics["strategies"]["CS21_V3_B1_R3DynExit_I2I5"]
    v4 = metrics["strategies"]["CS21_V4_B1_R3Ix_S1Har_DynEx"]
    b1 = metrics["strategies"]["CS20_B1_S2BoxGate"]
    assert v1["mtm_calmar"] > 5.80
    assert abs(v4["mtm_mdd"]) < 31.0
    assert v3["mtm_calmar"] > b1["mtm_calmar"] and v3["b26_oos"]["calmar"] > b1["b26_oos"]["calmar"]
    assert metrics["r3_diag"]["r3_p2_dynex"]["b26_tot40"] > metrics["r3_diag"]["r3_p2_base"]["b26_tot40"]

    # H3: TriadCurvDamper double improvement over CS20_B1 & standalone stoch_dir/s3_exh separation
    o4 = metrics["strategies"]["CS21_O4_B1_TriadCurvDamper"]
    assert o4["mtm_calmar"] > b1["mtm_calmar"] and o4["b26_oos"]["calmar"] > b1["b26_oos"]["calmar"]
    assert metrics["rem_sep_diag"]["cs14_r3_p2_base"]["b26"]["stoch_dir_k45"]["pf_gap"] > 3.0
    assert metrics["rem_sep_diag"]["cs14_r3_p2_base"]["b26"]["z_s3_exh_k45"]["pf_gap"] > 1.0

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-162", "K-163", "K-164", "5.92", "-30.32", "4.03", "5.14", "2026-04-01"):
        assert tok in rec_txt, f"Missing audited figure '{tok}' in CS-21 record.md"
