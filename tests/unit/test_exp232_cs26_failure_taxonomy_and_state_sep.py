"""Integrity and regression checks for CS-26 (#232) experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE/experiments/232-cs26-failure-taxonomy-state-separation-and-surgical-controls"
LINEAGE_PATH = REPO_ROOT / "03_KNOWLEDGE/knowledge-lineage.md"


def test_cs26_invariants_and_benchmark_parity() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert data["issue"] == 232
    assert data["experiment_id"] == "CS-26"
    assert data["holdout_sealed_after"].startswith("2026-04-01")
    assert data["dataset"]["end_1h"] < "2026-04-01"

    inv = data["invariants"]
    assert inv["all_invariants_passed"] is True
    assert inv["z_lap12_causality_max_diff"] == 0.0
    assert inv["strategy_causality_max_diff"] == 0.0
    assert inv["z_lap12_dual_even_max_err"] < 1e-10
    assert inv["max_1m_mtm_align_err"] < 1e-4
    assert len(inv["strategy_dual_symmetry"]) == 13
    for sn, sd in inv["strategy_dual_symmetry"].items():
        assert sd["exact_flip"] is True, f"Dual flip missing for {sn}"
        assert sd["max_w_err"] < 1e-10
        assert sd["max_log_pnl_err"] < 1e-10

    # Benchmark parity against CS-22/CS-24/CS-25
    e4 = data["strategies"]["CS22_E4_Combo_M1ChopDamper"]
    assert e4["full_40bps"]["n"] == 307
    assert round(e4["full_40bps"]["pf"], 2) == 2.60
    assert round(e4["mtm_calmar"], 2) == 6.21
    assert round(e4["b26_oos"]["calmar"], 2) == 4.72

    p0 = data["strategies"]["CS23_Pure0_E4_M1Chop"]
    assert round(p0["mtm_calmar"], 2) == 4.27
    assert round(p0["b26_oos"]["calmar"], 2) == 4.13


def test_cs26_h1_h3_schema_and_lineage_sync() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))

    # H1 taxonomy covers 4H_R3 & 1D_C1S1
    for grp in ("4H_R3", "1D_C1S1"):
        assert grp in data["h1_failure_taxonomy"]
        assert len(data["h1_failure_taxonomy"][grp]["k0_blind_spots_revealed"]) > 0

    # H2 conditional 2D & nonlinear MI
    h2 = data["h2_conditional_state_separation"]
    assert len(h2["tables_2d_disc_vs_conf"]) == 5
    assert h2["nonlinear_hidden_count"] > 0

    # H3 plateaus & flagship improvements
    assert len(data["h3a_causal_lap12_plateau"]["grid"]) == 16
    assert data["h3a_causal_lap12_plateau"]["beats_b26"] >= 9
    assert data["h3c_joint_plateau"]["beats_both"] >= 9

    c3 = data["strategies"]["CS26_C3_Lap12_R3AFS_ShearRescue"]
    assert c3["b26_oos"]["calmar"] > 5.0
    assert c3["block_mtm_pct"]["B4"] > 0.0
    assert c3["purg_pos_blocks"] == 6

    p1 = data["strategies"]["CS26_P1_Pure0_CausalLap12"]
    assert p1["b26_oos"]["calmar"] > 4.13
    assert p1["purg_pos_blocks"] == 6

    for png in (
        "obs_cs26_h1_failure_taxonomy_scale_visibility.png",
        "obs_cs26_h2_2d_state_separation_disc_vs_conf.png",
        "obs_cs26_h3_causal_lap12_and_joint_plateaus.png",
        "obs_cs26_h3_equity_and_block_comparison.png",
    ):
        p = EXP_DIR / "plots" / png
        assert p.exists() and p.stat().st_size > 10_000

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-180", "K-181", "K-182", "K-183", "2026-04-01"):
        assert tok in rec_txt

    lin_txt = LINEAGE_PATH.read_text(encoding="utf-8")
    for tok in ("7.4.0", "CS-26 (#232)", "K-180", "K-181", "K-182", "K-183"):
        assert tok in lin_txt
