"""Regression & integrity tests for CS-19 (#218): Trend-Gated 1D Whipsaw Defense & Pure Role-Matched Universal V2."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "218-cs19-trend-gated-whipsaw-and-pure-univ-v2"


def test_cs19_artifacts_and_holdout_seal() -> None:
    for rel in (
        "config.yaml",
        "run.py",
        "metrics.json",
        "record.md",
        "plots/obs_cs19_regime_gating_and_h1_plateau.png",
        "plots/obs_cs19_hybrid_and_pure_role_match_equity.png",
        "plots/obs_cs19_frontier_and_h3_plateau.png",
    ):
        p = EXP_DIR / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing CS-19 artifact: {p}"

    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 218
    assert metrics["experiment_id"] == "CS-19"
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert metrics["max_1m_mtm_align_err"] < 1e-4
    assert len(metrics["plateau_h1_4x4"]) == 16
    assert len(metrics["plateau_h3_4x4"]) == 16
    assert len(metrics["strategies"]) == 16


def test_cs19_invariants_plateaus_and_audited_results() -> None:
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

    # H1 honest plateau outcome & T1d MCGate B26Cal record
    assert metrics["h1_plateau_recovers_b1_b4_count"] == 0
    t1d = metrics["strategies"]["CS19_T1d_A1_Whip1D_MCGate"]
    assert t1d["b26_oos"]["calmar"] > 4.20
    assert t1d["blocks"]["B4_PostHalving_ChopBull"]["mtm_tot_40"] > -3.0

    # H3 Pure Zero-32f Role-Matched 4x4 plateau beats CS18_B5 (4.17 / 3.23)
    assert metrics["h3_plateau_beats_cs18_b5_full_count"] == 16
    assert metrics["h3_plateau_beats_cs18_b5_both_count"] == 12
    p3 = metrics["strategies"]["CS19_P3_Pure_RoleMatch_CapCoil"]
    assert p3["mtm_calmar"] > 4.17 and p3["b26_oos"]["calmar"] > 3.23

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-156", "K-157", "K-158", "4.26", "4.42", "4.52", "16 / 16", "12 / 16", "2026-04-01"):
        assert tok in rec_txt, f"Missing audited figure '{tok}' in CS-19 record.md"
