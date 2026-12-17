"""Regression & integrity tests for CS-22 (#224): 1-Minute Microstructure Utility Audit & CS-21 Synergy."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "224-cs22-1m-microstructure-utility"


def test_cs22_artifacts_and_holdout_seal() -> None:
    for rel in (
        "config.yaml",
        "run.py",
        "metrics.json",
        "record.md",
        "plots/obs_cs22_1m_entry_sep_and_cascade_diag.png",
        "plots/obs_cs22_4x4_plateau_and_frontier.png",
        "plots/obs_cs22_equity_and_blocks.png",
    ):
        p = EXP_DIR / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing CS-22 artifact: {p}"

    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 224
    assert metrics["experiment_id"] == "CS-22"
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert metrics["max_1m_mtm_align_err"] < 1e-4
    assert len(metrics["plateau_h3_4x4"]) == 16
    assert len(metrics["strategies"]) == 16


def test_cs22_invariants_and_findings() -> None:
    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    inv = metrics["invariants"]
    assert inv["all_invariants_passed"] is True
    assert inv["m1_signal_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    assert len(inv["strategy_dual_symmetry"]) == 6
    for name, info in inv["strategy_dual_symmetry"].items():
        assert info["exact_flip"] is True, f"Dual flip failed on {name}"
        assert info["max_weight_diff"] < 1e-10
        assert info["max_log_ret_diff"] < 1e-10

    # H0: CS22_Base_Combo synergy lifts Calmar > 6.0 over CS21_V1 (5.92) & CS20_B1 (5.03)
    combo = metrics["strategies"]["CS22_Base_Combo"]
    v1 = metrics["strategies"]["CS21_V1_S1HarRV"]
    assert combo["mtm_calmar"] > v1["mtm_calmar"]
    assert combo["mtm_calmar"] > 6.0

    # H1: m1_eff_60 < 0.15 cleanly isolates OOS losing trades & E4 M1ChopDamper strictly beats Base_Combo
    e4 = metrics["strategies"]["CS22_E4_Combo_M1ChopDamper"]
    assert e4["mtm_calmar"] > combo["mtm_calmar"]
    assert e4["b26_oos"]["calmar"] > combo["b26_oos"]["calmar"]
    assert e4["b26_oos"]["calmar"] >= 4.70
    assert e4["full_40bps"]["tot"] > combo["full_40bps"]["tot"]
    sep_cb = metrics["m1_entry_sep_diag"]["CS22_Base_Combo"]
    assert sep_cb["b26"]["m1_eff_60"]["chop_lt_015"]["pf"] < 1.0
    assert sep_cb["b26"]["m1_eff_60"]["clean_ge_015"]["pf"] > 3.5

    # H2/H3: Honest refutation of intra-trade liquidation cascade tightening (0/16 grid beats)
    assert metrics["h3_grid_beats_combo_both_count"] == 0
    assert metrics["h3_grid_beats_combo_calmar_count"] == 0

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-165", "K-166", "K-167", "6.07", "6.21", "4.72", "7.07", "-26.38", "2026-04-01"):
        assert tok in rec_txt, f"Missing audited figure '{tok}' in CS-22 record.md"
