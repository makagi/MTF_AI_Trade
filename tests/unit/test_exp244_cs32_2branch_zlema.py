"""Integrity and regression checks for CS-32 (#244) 2-Branch Tridiagonal Iterative ZLEMA & Fusion Audit."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE/experiments/244-cs32-2branch-iterative-zlema-and-ignition-audit"
LINEAGE_PATH = REPO_ROOT / "03_KNOWLEDGE/knowledge-lineage.md"


def test_cs32_invariants_and_holdout_seal() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert data["issue"] == 244
    assert data["experiment"] == "244-cs32-2branch-iterative-zlema-and-ignition-audit"
    assert data["holdout_sealed"] is True
    assert "2026-03-31" in data["dev_universe"]

    inv = data["invariants"]
    assert inv["all_passed"] is True
    assert inv["causality_max_diff"] == 0.0
    assert inv["dual_exp_max_err"] < 1e-10
    assert inv["dual_hold_max_err"] < 1e-10
    assert inv["dual_trans_max_err"] < 1e-10
    assert inv["dual_spread_max_err"] < 1e-10
    assert inv["dual_parent_room_max_err"] < 1e-10
    assert inv["dual_prob_max_err"] < 1e-10
    assert inv["dual_discrete_mismatches"] == 0


def test_cs32_four_pillars_plots_and_lineage_sync() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))

    # H1: 2-branch tridiagonal iterative solver beats RW, Linear, and m=1 across ALL 3 horizons & 6/6 states
    h1 = data["H1_2branch_tridiagonal_accuracy"]
    for hlbl in ("0.2*S_k (d_k)", "0.5*S_k", "1.0*S_k (cap144)"):
        cm = h1[hlbl]["child_mae"]
        pm = h1[hlbl]["parent_mae"]
        assert cm["Coupled_m5"] < cm["Cal_m1"] < cm["RW"]
        assert cm["Coupled_m5"] < cm["Linear"]
        assert cm["disc_m5"] < cm["disc_RW"] and cm["conf_m5"] < cm["conf_RW"]
        assert pm["Coupled_m5"] < pm["Cal_m1"] < pm["RW"]
        assert h1[hlbl]["branch_match_mae"] < h1[hlbl]["branch_wrong_mae"]
    assert all(r["mae_m5"] < r["mae_rw"] and r["mae_m5"] < r["mae_lin"] for r in h1["0.5*S_k"]["by_state"])

    # H2: Dynamic moving-wall +50pt structural hold cliff & 80% Reach Cone calibration
    h2 = data["H2_dynamic_wall_spread_and_cone"]
    rmap = {r["bin"]: r for r in h2["dynamic_wall_room_anatomy"]}
    assert rmap["OpenRoom_>0.12"]["wall_hold_rate_pct"] - rmap["DynCross_<=0.0"]["wall_hold_rate_pct"] > 45.0
    cone = h2["reach_cone_80pct_b36"]["static_cone"]
    assert 77.0 <= cone["cov_b36_pct"] <= 83.0

    # H3: Honest refutation of standalone sleeve in Confirmation despite Discovery lift
    h3 = data["H3_selective_ignition_regimes"]
    assert h3["R0_All_Bars_2BrDrift"]["n"] >= 3000
    assert h3["NonOverlap_Sleeve_k7_72h"]["conf_net_ev_pct"] < 0.0

    # H4: Exact CS28_C3 & Pure0 parity + CS32_F6_StochExhaustDamp full Pareto dominance on BOTH + 16/16 plateau
    h4 = data["H4_cs28_orthogonal_fusion"]
    p = h4["portfolios_1m_mtm"]
    c3, f6 = p["CS28_C3_Baseline"], p["CS32_F6_StochExhaustDamp"]
    assert abs(c3["pf40"] - 3.57) < 0.02 and abs(c3["b26_calmar"] - 5.62) < 0.02
    assert f6["pf40"] > c3["pf40"] and f6["tot40"] > c3["tot40"]
    assert f6["mdd_1m"] > c3["mdd_1m"] and f6["calmar"] > c3["calmar"] and f6["b26_calmar"] > c3["b26_calmar"]
    p0, p0_f6 = p["CS28_Pure0_Baseline"], p["CS32_Pure0_StochExhaustDamp"]
    assert p0_f6["pf40"] > p0["pf40"] and p0_f6["tot40"] > p0["tot40"]
    assert p0_f6["calmar"] > p0["calmar"] and p0_f6["b26_calmar"] > p0["b26_calmar"]

    plat = h4["plateau_4x4_stoch_exhaust"]
    assert len(plat) == 16
    assert all(r["pf40"] > c3["pf40"] for r in plat)
    assert sum(1 for r in plat if r["tot40"] > c3["tot40"] and r["calmar"] > c3["calmar"] and r["b26_calmar"] > c3["b26_calmar"]) >= 12

    for png in (
        "obs_cs32_h1_2branch_tridiagonal_accuracy.png",
        "obs_cs32_h2_dynamic_wall_cone_and_spread.png",
        "obs_cs32_h3_selective_ignition_and_scenarios.png",
        "obs_cs32_h4_cs28_orthogonal_fusion_and_plateau.png",
    ):
        fp = EXP_DIR / "plots" / png
        assert fp.exists() and fp.stat().st_size > 10_000

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-204", "K-205", "K-206", "K-207", "2026-04-01"):
        assert tok in rec_txt

    lin_txt = LINEAGE_PATH.read_text(encoding="utf-8")
    for tok in ("8.0.0", "CS-32 (#244)", "K-204", "K-205", "K-206", "K-207"):
        assert tok in lin_txt
