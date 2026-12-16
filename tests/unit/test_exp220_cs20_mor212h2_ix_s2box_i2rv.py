"""Regression & integrity tests for CS-20 (#220): Candidate A (MOR-212-H2, IxCap, S2_MacroBox, CoilRelease & I2_log_rv)."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE" / "experiments" / "220-cs20-mor212h2-ix-s2box-i2rv"


def test_cs20_artifacts_and_holdout_seal() -> None:
    for rel in (
        "config.yaml",
        "run.py",
        "metrics.json",
        "record.md",
        "plots/obs_cs20_mor_h2_ix_and_s2box_diag.png",
        "plots/obs_cs20_coil_release_plateau_and_frontier.png",
        "plots/obs_cs20_equity_and_blocks.png",
    ):
        p = EXP_DIR / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing CS-20 artifact: {p}"

    metrics = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["issue"] == 220
    assert metrics["experiment_id"] == "CS-20"
    assert metrics["holdout_sealed_after"] == "2026-04-01"
    assert metrics["max_1m_mtm_align_err"] < 1e-4
    assert len(metrics["plateau_h3_4x4"]) == 16
    assert len(metrics["strategies"]) == 16


def test_cs20_invariants_and_candidate_a_findings() -> None:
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

    # H1: IxCap isolates losing OOS 4H R3 trades
    r3_b26 = metrics["trade_sep_diag"]["cs14_r3_p2_base"]["b26"]
    assert r3_b26["ix_cap_lt_025"]["pf"] > 2.0
    assert r3_b26["ix_cap_ge_025"]["pf"] < 1.0

    # H2: Scale-relative S2_MacroBox beats CS18_A1 B26Cal while keeping B1 intact & lifts PureP3
    b1_s = metrics["strategies"]["CS20_B1_A1_Whip1D_S2BoxGate"]
    b2_s = metrics["strategies"]["CS20_B2_PureP3_Whip1D_S2BoxGate"]
    assert b1_s["b26_oos"]["calmar"] > metrics["strategies"]["CS18_A1_P2_HOCapSoft_Coil"]["b26_oos"]["calmar"]
    assert b1_s["blocks"]["B1_HighVol_Bull"]["mtm_tot_40"] > 95.0
    assert b2_s["b26_oos"]["calmar"] > metrics["strategies"]["CS19_P3_Pure_RoleMatch_CapCoil"]["b26_oos"]["calmar"]

    # H3: Honest CoilRelease refutation count on B1 recovery
    assert metrics["h3_grid_recovers_b1_88_b26_400_count"] == 0

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-159", "K-160", "K-161", "0.81", "3.88", "3.38", "3.71", "-33.58%", "2026-04-01"):
        assert tok in rec_txt, f"Missing audited figure '{tok}' in CS-20 record.md"
