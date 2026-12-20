"""Integrity and regression checks for CS-27 (#234) Situation Pyramid artifacts."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE/experiments/234-cs27-situation-pyramid-hierarchical-convolution"
LINEAGE_PATH = REPO_ROOT / "03_KNOWLEDGE/knowledge-lineage.md"


def test_cs27_invariants_and_benchmark_parity() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert data["issue"] == 234
    assert data["experiment_id"] == "CS-27"
    assert data["holdout_sealed_after"].startswith("2026-04-01")
    assert data["dataset"]["end_1h"] < "2026-04-01"

    inv = data["invariants"]
    assert inv["all_invariants_passed"] is True
    assert inv["sitpyr_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["sitpyr_dual_even_max_err"] < 1e-10
    assert inv["sitpyr_dom_mismatches"] == 0
    assert inv["max_1m_mtm_align_err"] < 1e-4
    assert len(inv["strategy_dual_symmetry"]) == 12
    for sn, sd in inv["strategy_dual_symmetry"].items():
        assert sd["exact_flip"] is True, f"Dual flip missing for {sn}"
        assert sd["max_w_err"] < 1e-10
        assert sd["max_log_pnl_err"] < 1e-10

    # Benchmark parity against CS-22/CS-26
    assert round(data["strategies"]["CS22_E4_Combo_M1ChopDamper"]["mtm_calmar"], 2) == 6.21
    assert round(data["strategies"]["CS26_C1_Lap12_Plus_R3AFS"]["mtm_calmar"], 2) == 6.66
    assert round(data["strategies"]["CS26_C3_Lap12_R3AFS_ShearRescue"]["b26_oos"]["calmar"], 2) == 5.53


def test_cs27_h1_h4_schema_and_lineage_sync() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))

    # H1 5x5 matrix & 5-state phase transition lead
    h1 = data["h1_situation_pyramid_physics"]
    assert len(h1["matrix_5x5"]) == 25
    assert len(h1["phase_transition_lead"]) == 5
    for r in h1["phase_transition_lead"]:
        assert r["bpos_144h"] == 5

    # H2 F8_SitPyr audits
    assert len(data["h2_f8_sitpyr_lift"]) == 4

    # H3 nonlinear MI exceeds single scale
    for bn in ("CS22_E4", "CS26_C1"):
        h3 = data["h3_sitpyr_vs_single_scale"][bn]
        assert h3["sitpyr_max_mi"] > h3["single_max_mi"]

    # H4 plateau
    assert data["h4_plateaus"]["e4_m3_beats_both"] >= 9
    assert data["strategies"]["CS27_C1_Plus_SitPyrM2"]["mtm_mdd"] > -20.0
    assert data["strategies"]["CS27_C3_Plus_SitPyrM3"]["full_40bps"]["pf"] > 3.0

    for png in (
        "obs_cs27_h1_5x5_fast_macro_situation_matrix.png",
        "obs_cs27_h2_f8_sitpyr_universal_lift.png",
        "obs_cs27_h3_sitpyr_vs_single_scale_disc_conf.png",
        "obs_cs27_h4_portfolio_frontier_and_plateau.png",
    ):
        p = EXP_DIR / "plots" / png
        assert p.exists() and p.stat().st_size > 10_000

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-184", "K-185", "K-186", "K-187", "2026-04-01"):
        assert tok in rec_txt

    lin_txt = LINEAGE_PATH.read_text(encoding="utf-8")
    for tok in ("7.5.0", "CS-27 (#234)", "K-184", "K-185", "K-186", "K-187"):
        assert tok in lin_txt
