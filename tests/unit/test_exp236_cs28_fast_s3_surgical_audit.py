"""Integrity and regression checks for CS-28 (#236) Fast=S3_Exhaust surgical audit."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE/experiments/236-cs28-sitpyr-fast-s3-surgical-audit"
LINEAGE_PATH = REPO_ROOT / "03_KNOWLEDGE/knowledge-lineage.md"


def test_cs28_invariants_and_benchmark_parity() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert data["issue"] == 236
    assert data["experiment_id"] == "CS-28"
    assert data["holdout_sealed_after"].startswith("2026-04-01")
    assert data["dataset"]["end_1h"] < "2026-04-01"

    inv = data["invariants"]
    assert inv["all_invariants_passed"] is True
    assert inv["fast_s3_margin_causality_max_diff"] == 0.0
    assert inv["sitpyr_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["fast_s3_margin_dual_even_max_err"] < 1e-10
    assert inv["sitpyr_dual_even_max_err"] < 1e-10
    assert inv["sitpyr_dom_mismatches"] == 0
    assert inv["max_1m_mtm_align_err"] < 1e-4
    assert inv["exact_flip_count"] == 15
    assert len(inv["strategy_dual_symmetry"]) == 15
    for sn, sd in inv["strategy_dual_symmetry"].items():
        assert sd["exact_flip"] is True, f"Dual flip missing for {sn}"
        assert sd["max_w_err"] < 1e-10
        assert sd["max_log_pnl_err"] < 1e-10

    # Exact parity against all 6 CS-22 / CS-23 / CS-26 benchmarks
    st = data["strategies"]
    assert round(st["CS22_E4_Combo_M1ChopDamper"]["mtm_calmar"], 2) == 6.21
    assert round(st["CS26_C1_Lap12_Plus_R3AFS"]["mtm_calmar"], 2) == 6.66
    assert round(st["CS26_C4_Lap12_R3AFS_AsymShear"]["b26_oos"]["calmar"], 2) == 5.27
    assert round(st["CS26_C3_Lap12_R3AFS_ShearRescue"]["b26_oos"]["calmar"], 2) == 5.53
    assert round(st["CS23_Pure0_E4_M1Chop"]["b26_oos"]["calmar"], 2) == 4.13
    assert round(st["CS26_P1_Pure0_CausalLap12"]["b26_oos"]["calmar"], 2) == 4.55


def test_cs28_findings_plots_and_lineage_sync() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))

    # H1: Disc->Conf reproduction & orthogonality
    h1 = data["h1_dissection"]
    e4_p = {r["period"]: r for r in h1["by_period"]["CS22_E4"]}
    assert e4_p["Disc_B2_B4"]["fast_s3"]["pf"] < 1.0 < e4_p["Disc_B2_B4"]["fast_not_s3"]["pf"]
    assert e4_p["Conf_B5_B6"]["fast_s3"]["pf"] < 1.0 < e4_p["Conf_B5_B6"]["fast_not_s3"]["pf"]
    assert h1["overlap_stats_e4_b26"]["margin_gt0_dom_s3_agreement_bars"] == "53942/53942"

    # H2: representative real-chart cases
    h2 = data["h2_real_chart_cases"]
    assert h2["fast_s3_loser"]["net_ret_40_pct"] < 0.0
    assert h2["fast_s3_loser"]["fast_dom"] == "S3"
    assert h2["f_s1_m_s3_winner"]["net_ret_40_pct"] > 0.0
    assert h2["f_s1_m_s3_winner"]["fast_dom"] == "S1"
    assert h2["f_s1_m_s3_winner"]["macro_dom"] == "S3"

    # H3: frontier & plateaus
    st = data["strategies"]
    assert st["CS28_F2_E4_FastS3HardVeto"]["full_40bps"]["pf"] > 4.0
    assert st["CS28_C3_Plus_FastS3Damp"]["b26_oos"]["calmar"] > 5.53
    assert st["CS28_P2_Pure0_Lap12_Plus_FastS3Damp"]["b26_oos"]["calmar"] > 4.55
    assert data["h3_plateaus"]["h3a_beats_both"] >= 9
    assert data["h3_plateaus"]["h3b_beats_both"] >= 6

    for png in (
        "obs_cs28_h1_fast_s3_dissection_periods_and_sleeves.png",
        "obs_cs28_h2_fast_s3_real_chart_cases.png",
        "obs_cs28_h3_fast_s3_4x4_plateaus_and_frontier.png",
        "obs_cs28_h3_equity_and_block_comparison.png",
    ):
        p = EXP_DIR / "plots" / png
        assert p.exists() and p.stat().st_size > 10_000

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-188", "K-189", "K-190", "K-191", "2026-04-01"):
        assert tok in rec_txt

    lin_txt = LINEAGE_PATH.read_text(encoding="utf-8")
    for tok in ("7.6.0", "CS-28 (#236)", "K-188", "K-189", "K-190", "K-191"):
        assert tok in lin_txt
