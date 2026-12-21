"""Integrity and regression checks for CS-31 (#242) Cross-Domain Respiration, ZLEMA Cascade & Reach Synthesis."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "03_KNOWLEDGE/experiments/242-cs31-cross-domain-respiration-zlema-cascade-and-reach"
LINEAGE_PATH = REPO_ROOT / "03_KNOWLEDGE/knowledge-lineage.md"


def test_cs31_invariants_and_holdout_seal() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert data["issue"] == 242
    assert data["experiment_id"] == "242-cs31-cross-domain-respiration-zlema-cascade-and-reach"
    assert data["holdout_sealed_after"].startswith("2026-04-01")

    inv = data["invariants_real_1h"]
    assert inv["all_passed"] is True
    assert inv["reach_causality_max_diff"] == 0.0
    assert inv["reach_dual_odd_max_err"] < 1e-10
    assert inv["reach_dual_mirror_max_err"] < 1e-10
    assert inv["reach_dual_discrete_mismatches"] == 0


def test_cs31_three_pillars_plots_and_lineage_sync() -> None:
    data = json.loads((EXP_DIR / "metrics.json").read_text(encoding="utf-8"))

    # H1: Respiration/Timing lifts ZLEMA Ignition transition AUROC on >= 6/7 scales & Disc/Conf
    h1 = data["h1_respiration_timing_to_zlema_transitions"]
    assert h1["ignition_mean_auc"]["M3_Combined"] > h1["ignition_mean_auc"]["M1_ZLEMA_Cascade"] + 0.01
    assert h1["ignition_m3_beats_m1_scales"] in ("6/7", "7/7")
    assert h1["ignition_mean_delta_disc"] > 0.0
    assert h1["ignition_mean_delta_conf"] > 0.02

    # H2: Orthogonal division of labor on Reach_k (Resp dominates MFE; ZLEMA Proj/Wall dominates Asymmetry)
    h2 = data["h2_zlema_wall_and_reach_physics"]
    assert h2["mean_ic_reach_mfe"]["R2_Resp_Timing"] > 2.0 * h2["mean_ic_reach_mfe"]["R1_ZLEMA_Full"]
    assert h2["mean_ic_reach_ratio"]["R0_ZLEMA_Proj_Wall"] > 1.8 * h2["mean_ic_reach_ratio"]["R2_Resp_Timing"]
    wmap = {r["bin"]: r for r in h2["wall_runway_anatomy"]}
    assert wmap["OpenSky_>=1.5σ"]["mfe_b26"] > wmap["Capped_<0.5σ"]["mfe_b26"]
    assert wmap["OpenSky_>=1.5σ"]["net_b26"] > 0.0 and wmap["Mid_0.5..1.5σ"]["net_b26"] < -0.05

    # H3: Exact CS-28 C3 baseline parity & verified Pareto plateau (16/16 PF improvement on ProjOverext)
    h3 = data["h3_cs28_orthogonal_fusion"]
    p = h3["portfolios_1m_mtm"]
    assert abs(p["CS28_C3_Baseline"]["pf40"] - 3.57) < 0.02
    assert abs(p["CS28_C3_Baseline"]["b26_calmar"] - 5.62) < 0.02
    assert p["CS31_Z6_FreshBoostOverext"]["pf40"] > p["CS28_C3_Baseline"]["pf40"]
    assert p["CS31_Z1_WallOppDamp"]["b26_calmar"] > 6.5
    assert p["CS31_Z3_StackOppDamp"]["mdd_1m"] > -16.0
    assert len(h3["plateau_4x4_proj_overext_c3"]) == 16
    assert all(r["pf40"] > p["CS28_C3_Baseline"]["pf40"] for r in h3["plateau_4x4_proj_overext_c3"])

    for png in (
        "obs_cs31_h1_respiration_timing_predict_zlema_transitions.png",
        "obs_cs31_h2_zlema_wall_and_reach_physics.png",
        "obs_cs31_h3_cs28_orthogonal_fusion_and_plateau.png",
        "obs_cs31_h3_residual_failure_and_pure0_transfer.png",
    ):
        fp = EXP_DIR / "plots" / png
        assert fp.exists() and fp.stat().st_size > 10_000

    rec_txt = (EXP_DIR / "record.md").read_text(encoding="utf-8")
    for tok in ("K-200", "K-201", "K-202", "K-203", "2026-04-01"):
        assert tok in rec_txt

    lin_txt = LINEAGE_PATH.read_text(encoding="utf-8")
    for tok in ("7.9.0", "CS-31 (#242)", "K-200", "K-201", "K-202", "K-203"):
        assert tok in lin_txt
